// The IMM smoother ([smoothing]). The IMM's propagateJoint() records mode-matched propagations; its smoother over a
// HybridGaussianHistory is the Kalman smoother with one mode, keeps a mode never entered and a fixed mode's
// probability, leaves the backward transition where no propagation has a density, matches the backward equations of
// Nadarajah (2009) by hand with two and three modes, tracks enumeration, places a maneuver where the filter lags,
// agrees between fixed-lag and fixed-interval, smooths to a latest state on another allocator, and matches the fixed
// double run on each axis. Headers: Smoothers/HybridGaussianHistory.h, Filters/ImmFilter.h,
// Models/SwitchingModel.h. The allocation cases are in allocation_mixtures.cpp.

#include "Smoothers/smoothing_problem.h"

using namespace EmrysTest::Smoothing;

namespace
{

struct Cruise
{};

struct Maneuvering
{};

struct Maneuver : Named<Cruise, Maneuvering>
{};

struct Alone : Named<Cruise>
{};

constexpr double quiet = 0.01;
constexpr double agile = 4.0;

// A chain that leaves cruise less readily than it leaves a maneuver, at rates 0.1 and 0.3 per unit
// time, so that a swapped index in the backward transition shows.
ContinuousTimeMarkovChain<Maneuver> const chain =
    ContinuousTimeMarkovChain<Maneuver>::create(Eigen::Matrix2d{{0.0, 0.1}, {0.3, 0.0}}).value();

auto
makeMotion()
{
    return byMode<Maneuver>(
        when<Cruise>(ConstantVelocity<Position, Velocity>{quiet}),
        when<Maneuvering>(ConstantVelocity<Position, Velocity>{agile})
    );
}

auto
makeImm()
{
    auto const start = Eigen::Vector2d{0.7, 0.3};
    return ImmFilter{
        chain,
        makeMotion(),
        HybridParams{CategoricalParams<Maneuver>::fromWeights(Maneuver{}, start), makeInitial()}
    };
}

// Runs the IMM over fixes at steps 0 to stepCount through one kept joint, recording each
// propagation in history.
template <typename Filter, typename History>
void
runImm(Filter & filter, History & history)
{
    EXPECT_TRUE(filter.update(makeFix(fixAt(0))));
    auto joint = filter.propagateJoint(timeStep);
    history.push(joint);
    EXPECT_TRUE(filter.update(makeFix(fixAt(1))));
    for (int k = 2; k <= stepCount; ++k)
    {
        filter.propagateJoint(timeStep, joint);
        history.push(joint);
        EXPECT_TRUE(filter.update(makeFix(fixAt(k))));
    }
}

// The density of N(mean, cov) at x, by hand.
double
normalDensity(Vector4 const & x, Vector4 const & mean, Matrix4 const & cov)
{
    Vector4 const r = x - mean;
    double const squaredDistance = r.dot(cov.inverse() * r);
    return std::exp(-0.5 * squaredDistance) / std::sqrt(std::pow(2 * std::numbers::pi, 4) * cov.determinant());
}

// One mode's smoothed Gaussian and probability, by hand.
struct HandMode
{
    Vector4 mean;
    Matrix4 cov;
    double probability = 0;
};

}  // namespace

// With one mode the IMM smoother is the Kalman smoother: the mixing is trivial and the mode keeps
// probability one, so the smoothed Gaussians agree to rounding.
TEST(Smoothing, OneModeImmSmootherIsTheKalmanSmoother)
{
    auto imm = ImmFilter{
        ContinuousTimeMarkovChain<Alone>{},
        makeModel(),
        HybridParams{CategoricalParams<Alone>{}, makeInitial()}
    };
    auto kalman = KalmanFilter{makeModel(), makeInitial()};
    auto hybrid = HybridGaussianHistory<State, Alone>{};
    auto plain = GaussianHistory<State>{};
    runImm(imm, hybrid);
    GaussianParams<State> const latest = runForward(kalman, plain);
    hybrid.smooth(imm.state());
    plain.smooth(latest);

    auto expected = plain.begin();
    for (auto const & step : hybrid)
    {
        EXPECT_NEAR(step.smoothed.modes().toDensity().value().probability(0), 1.0, 1e-15);
        EXPECT_TRUE(step.smoothed.conditional(0).mean().isApprox(expected->smoothed.mean(), 1e-12));
        EXPECT_TRUE(
            step.smoothed.conditional(0).covarianceLower().isApprox(expected->smoothed.covarianceLower(), 1e-12)
        );
        ++expected;
    }
}

// A mode the filter never enters, under a chain that never switches, has no probability at any
// step: nothing smoothed comes from it, so it keeps its filtered Gaussian, and the other mode is
// the Kalman smoother's.
TEST(Smoothing, ImmSmootherKeepsAModeNeverEntered)
{
    auto filter = ImmFilter{
        ContinuousTimeMarkovChain<Maneuver>{},
        makeMotion(),
        HybridParams{CategoricalParams<Maneuver>::fromWeights(Maneuver{}, Eigen::Vector2d{1.0, 0.0}), makeInitial()}
    };
    auto kalman = KalmanFilter{ConstantVelocity<Position, Velocity>{quiet}, makeInitial()};
    auto hybrid = HybridGaussianHistory<State, Maneuver>{};
    auto plain = GaussianHistory<State>{};
    runImm(filter, hybrid);
    GaussianParams<State> const latest = runForward(kalman, plain);
    hybrid.smooth(filter.state());
    plain.smooth(latest);

    auto expected = plain.begin();
    for (auto const & step : hybrid)
    {
        EXPECT_EQ(step.smoothed.modes().toDensity().value().probability(1), 0.0);
        EXPECT_TRUE(step.smoothed.conditional(1).mean() == step.joint.joints[1].filtered.mean());
        EXPECT_TRUE(step.smoothed.conditional(0).mean().isApprox(expected->smoothed.mean(), 1e-12));
        ++expected;
    }

    // Under a chain that leaves the mode only toward the other, nothing reaches it either, so a
    // propagation mixes it from its own Gaussian alone and leaves its probability at zero.
    auto leaving = ImmFilter{
        ContinuousTimeMarkovChain<Maneuver>::create(Eigen::Matrix2d{{0.0, 0.0}, {0.5, 0.0}}).value(),
        makeMotion(),
        HybridParams{CategoricalParams<Maneuver>::fromWeights(Maneuver{}, Eigen::Vector2d{1.0, 0.0}), makeInitial()}
    };
    leaving.propagate(timeStep);
    EXPECT_EQ(leaving.state().modes().toDensity().value().probability(1), 0.0);
    EXPECT_TRUE(
        leaving.state().conditional(1).mean().isApprox(makeInitial().mean() + Vector4{1.0, 0.5, 0.0, 0.0}, 1e-12)
    );
}

// propagateJoint() records the mode probabilities before the step and the chain over it and, for each mode, its
// filtered Gaussian moved through its own model, F m and F P F^T + Q_j with cross P F^T, not the
// IMM's propagation from the mixed Gaussian; and it moves the state exactly as propagate() does.
TEST(Smoothing, ImmPropagateJointRecordsModeMatchedPropagations)
{
    auto recording = makeImm();
    auto plain = makeImm();
    EXPECT_TRUE(recording.update(makeFix(fixAt(0))));
    EXPECT_TRUE(plain.update(makeFix(fixAt(0))));
    auto const before = recording.state();
    auto const joint = recording.propagateJoint(timeStep);
    plain.propagate(timeStep);

    EXPECT_EQ(joint.modes.logWeights().matrix(), before.modes().logWeights().matrix());
    EXPECT_EQ(joint.transitions, chain.transition(timeStep).matrix());
    ASSERT_EQ(joint.joints.size(), 2);
    Matrix4 const f = transitionMatrix();
    for (Eigen::Index j = 0; j < 2; ++j)
    {
        auto const & modeJoint = joint.joints[std::size_t(j)];
        auto const & filtered = before.conditional(j);
        Matrix4 const q =
            Emrys::FixedStepModel{
                makeModel(j == 0 ? quiet : agile),
                State{},
                timeStep,
                Emrys::stepCaches<Emrys::StepCaches::Noise>
            }
                .noise();
        EXPECT_EQ(modeJoint.filtered.mean(), filtered.mean());
        EXPECT_TRUE(modeJoint.propagated.mean().isApprox(f * filtered.mean(), 1e-14));
        EXPECT_TRUE(
            modeJoint.propagated.covarianceLower().isApprox(f * filtered.covarianceLower() * f.transpose() + q, 1e-14)
        );
        EXPECT_TRUE(modeJoint.cross.isApprox(filtered.covarianceLower() * f.transpose(), 1e-14));
        EXPECT_EQ(recording.state().conditional(j).mean(), plain.state().conditional(j).mean());
        EXPECT_EQ(recording.state().conditional(j).covarianceLower(), plain.state().conditional(j).covarianceLower());
    }
    EXPECT_EQ(
        recording.state().modes().toDensity().value().logProbabilities().matrix(),
        plain.state().modes().toDensity().value().logProbabilities().matrix()
    );

    // Fixed-step models record the same joint over their step.
    auto fixed = ImmFilter{
        chain,
        byMode<Maneuver>(
            when<Cruise>(FixedStepModel{makeModel(quiet), State{}, timeStep}),
            when<Maneuvering>(FixedStepModel{makeModel(agile), State{}, timeStep})
        ),
        before
    };
    auto const fixedJoint = fixed.propagateJoint();
    for (std::size_t j = 0; j < 2; ++j)
    {
        EXPECT_TRUE(fixedJoint.joints[j].propagated.mean().isApprox(joint.joints[j].propagated.mean(), 1e-14));
        EXPECT_TRUE(fixedJoint.joints[j].cross.isApprox(joint.joints[j].cross, 1e-14));
    }
}

// The backward pass matches the equations of Nadarajah (2009), 8.11 to 8.17, written out in plain
// Eigen over two affine modes with an asymmetric chain: backward transition and mixing, the moment
// match, and the mode-matched RTS step from each filtered Gaussian (with the plus sign of the RTS
// covariance update); and the mode probabilities by the expectation correction of Barber (2006)
// under its mean approximation, b_ij times the density of mode i's smoothed mean under mode j's
// filtered Gaussian moved through mode i's model, normalized over j and summed over i.
TEST(Smoothing, ImmSmootherMatchesTheBackwardEquationsByHand)
{
    auto filter = makeImm();
    auto history = HybridGaussianHistory<State, Maneuver>{};
    runImm(filter, history);
    history.smooth(filter.state());

    Matrix4 const f = transitionMatrix();
    auto const q = std::array<Matrix4, 2>{
        Emrys::FixedStepModel{makeModel(quiet), State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise(),
        Emrys::FixedStepModel{makeModel(agile), State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise()
    };
    Eigen::Matrix2d const p = chain.transition(timeStep).matrix();

    auto next = std::array<HandMode, 2>{};
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        auto const & latest = filter.state();
        next[std::size_t(i)] = {
            latest.conditional(i).mean(),
            latest.conditional(i).covarianceLower(),
            latest.modes().toDensity().value().probability(i)
        };
    }
    auto expected = std::vector<std::array<HandMode, 2>>(std::size_t(history.size()));
    auto step = history.end();
    for (std::size_t t = expected.size(); t-- > 0;)
    {
        --step;
        auto const & joint = step->joint;
        Eigen::Vector2d const mu = joint.modes.logWeights().exp().matrix();
        Eigen::Vector2d const e = p.transpose() * mu;
        auto b = Eigen::Matrix2d{};  // b(i, j) = p_ji mu_j / e_i
        for (int i = 0; i < 2; ++i)
        {
            for (int j = 0; j < 2; ++j)
            {
                b(i, j) = p(j, i) * mu(j) / e(i);
            }
        }
        auto smoothed = std::array<HandMode, 2>{};
        auto probabilities = Eigen::Vector2d{};
        for (int j = 0; j < 2; ++j)
        {
            auto mixing = Eigen::Vector2d{};
            for (int i = 0; i < 2; ++i)
            {
                mixing(i) = b(i, j) * next[std::size_t(i)].probability;
            }
            mixing /= mixing.sum();
            Vector4 m0 = Vector4::Zero();
            for (int i = 0; i < 2; ++i)
            {
                m0 += mixing(i) * next[std::size_t(i)].mean;
            }
            Matrix4 p0 = Matrix4::Zero();
            for (int i = 0; i < 2; ++i)
            {
                Vector4 const d = next[std::size_t(i)].mean - m0;
                p0 += mixing(i) * (next[std::size_t(i)].cov + d * d.transpose());
            }
            auto const & filtered = joint.joints[std::size_t(j)].filtered;
            Vector4 const propagatedMean = f * filtered.mean();
            Matrix4 const propagatedCov = f * filtered.covarianceLower() * f.transpose() + q[std::size_t(j)];
            Matrix4 const gain = filtered.covarianceLower() * f.transpose() * propagatedCov.inverse();
            smoothed[std::size_t(j)].mean = filtered.mean() + gain * (m0 - propagatedMean);
            smoothed[std::size_t(j)].cov = filtered.covarianceLower() + gain * (p0 - propagatedCov) * gain.transpose();
        }
        probabilities.setZero();
        for (int i = 0; i < 2; ++i)
        {
            auto given = Eigen::Vector2d{};
            for (int j = 0; j < 2; ++j)
            {
                auto const & filtered = joint.joints[std::size_t(j)].filtered;
                Vector4 const mean = f * filtered.mean();
                Matrix4 const cov = f * filtered.covarianceLower() * f.transpose() + q[std::size_t(i)];
                given(j) = b(i, j) * normalDensity(next[std::size_t(i)].mean, mean, cov);
            }
            probabilities += next[std::size_t(i)].probability * given / given.sum();
        }
        for (int j = 0; j < 2; ++j)
        {
            smoothed[std::size_t(j)].probability = probabilities(j);
        }
        expected[t] = smoothed;
        next = smoothed;
    }

    std::size_t t = 0;
    for (auto const & recorded : history)
    {
        for (Eigen::Index j = 0; j < 2; ++j)
        {
            HandMode const & hand = expected[t][std::size_t(j)];
            EXPECT_TRUE(recorded.smoothed.conditional(j).mean().isApprox(hand.mean, 1e-10)) << t << " " << j;
            EXPECT_TRUE(recorded.smoothed.conditional(j).covarianceLower().isApprox(hand.cov, 1e-10)) << t << " " << j;
            EXPECT_NEAR(recorded.smoothed.modes().toDensity().value().probability(j), hand.probability, 1e-12)
                << t << " " << j;
        }
        ++t;
    }
}

// With the identity chain, an autonomous multiple model filter, the mode is fixed for all time, so
// its exact smoothed probability at every step is the final filtered one; the backward
// transition is the identity there, and the smoother keeps it to rounding.
TEST(Smoothing, ImmSmootherKeepsAFixedModesProbability)
{
    auto filter = ImmFilter{
        ContinuousTimeMarkovChain<Maneuver>{},
        makeMotion(),
        HybridParams{CategoricalParams<Maneuver>{}, makeInitial()}
    };
    auto history = HybridGaussianHistory<State, Maneuver>{};
    runImm(filter, history);
    history.smooth(filter.state());
    double const last = filter.state().modes().toDensity().value().probability<Maneuvering>();
    for (auto const & step : history)
    {
        EXPECT_NEAR(step.smoothed.modes().toDensity().value().probability<Maneuvering>(), last, 1e-12);
    }
}

namespace
{

struct Turning
{};

struct ThreeManeuvers : Named<Cruise, Maneuvering, Turning>
{};

}  // namespace

// Under a chain that never stays in a mode, b_ij is zero for j = i, and mode j's Gaussian moved
// through every other mode's model is degenerate here, so no mode's propagation gives a smoothed
// mean a density: the mode probabilities are left at sum_i mu_{t+1|N}^i b_ij, unweighted. The
// same step with its propagations intact comes out elsewhere. No continuous-time chain leaves every
// mode surely over a step, so the models are fixed-step and the chain moves the mode once a step.
TEST(Smoothing, ImmSmootherLeavesTheBackwardTransitionWhereNoPropagationHasADensity)
{
    Eigen::Matrix3d const p{{0.0, 0.5, 0.5}, {0.6, 0.0, 0.4}, {0.3, 0.7, 0.0}};
    auto filter = ImmFilter{
        MarkovChain<ThreeManeuvers>::create(p).value(),
        byMode<ThreeManeuvers>(
            when<Cruise>(FixedStepModel{makeModel(quiet), State{}, timeStep}),
            when<Maneuvering>(FixedStepModel{makeModel(agile), State{}, timeStep}),
            when<Turning>(FixedStepModel{makeModel(1.0), State{}, timeStep})
        ),
        HybridParams{
            CategoricalParams<ThreeManeuvers>::fromWeights(ThreeManeuvers{}, Eigen::Vector3d{0.5, 0.3, 0.2}),
            makeInitial()
        }
    };
    // A step before the one recorded, so the modes' Gaussians differ and the densities matter.
    EXPECT_TRUE(filter.update(makeFix(fixAt(0))));
    filter.propagate();
    EXPECT_TRUE(filter.update(makeFix(fixAt(1))));
    auto const joint = filter.propagateJoint();
    auto degenerate = joint;
    for (auto & propagation : degenerate.throughOtherModels)
    {
        propagation.setCovariance(Matrix4::Zero());
    }
    auto history = HybridGaussianHistory<State, ThreeManeuvers>{};
    auto intact = HybridGaussianHistory<State, ThreeManeuvers>{};
    history.push(degenerate);
    intact.push(joint);
    EXPECT_TRUE(filter.update(makeFix(fixAt(2))));
    history.smooth(filter.state());
    intact.smooth(filter.state());

    Eigen::Vector3d const mu = joint.modes.toDensity().value().probabilities().matrix();
    Eigen::Vector3d const next = filter.state().modes().toDensity().value().probabilities().matrix();
    Eigen::Vector3d const e = p.transpose() * mu;
    auto expected = Eigen::Vector3d{Eigen::Vector3d::Zero()};
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            expected(j) += next(i) * p(j, i) * mu(j) / e(i);
        }
    }
    Eigen::Vector3d const smoothed = history.front().smoothed.modes().toDensity().value().probabilities().matrix();
    Eigen::Vector3d const weighed = intact.front().smoothed.modes().toDensity().value().probabilities().matrix();
    EXPECT_LT((smoothed - expected).cwiseAbs().maxCoeff(), 1e-14);
    EXPECT_GT((weighed - expected).cwiseAbs().maxCoeff(), 1e-3);
}

// The smoothed mode probabilities against the exact posterior: every sequence of the mode, r_k the
// model of the step into k, over the nine fixes of runImm(), each with its own Kalman filter for
// the likelihood of the fixes, written out in plain Eigen. The expectation correction is
// approximate; a run's largest error is 0.024, at step 7, where the filtered probability the pass
// starts from is itself 0.010 from exact. Nadarajah's Lambda gave 0.054, and Kim's 0.10.
TEST(Smoothing, ImmSmootherModeProbabilitiesTrackEnumeration)
{
    auto filter = makeImm();
    auto history = HybridGaussianHistory<State, Maneuver>{};
    runImm(filter, history);
    history.smooth(filter.state());

    Matrix4 const f = transitionMatrix();
    auto const q = std::array<Matrix4, 2>{
        Emrys::FixedStepModel{makeModel(quiet), State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise(),
        Emrys::FixedStepModel{makeModel(agile), State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise()
    };
    Eigen::Matrix2d const p = chain.transition(timeStep).matrix();
    auto const start = Eigen::Vector2d{0.7, 0.3};
    constexpr int modes = stepCount + 1;
    auto const update = [&](Vector4 & mean, Matrix4 & cov, Eigen::Vector2d const & z) {
        Eigen::Vector2d const r = z - H * mean;
        Eigen::Matrix2d const s = H * cov * H.transpose() + R;
        Eigen::Matrix<double, 4, 2> const gain = cov * H.transpose() * s.inverse();
        mean += gain * r;
        cov = (Matrix4::Identity() - gain * H) * cov;
        return -0.5 * (r.dot(s.inverse() * r) + std::log(s.determinant()) + 2 * std::log(2 * std::numbers::pi));
    };
    auto logWeights = std::vector<double>{};
    for (int sequence = 0; sequence < (1 << modes); ++sequence)
    {
        auto const mode = [&](int k) {
            return (sequence >> k) & 1;
        };
        double logWeight = std::log(start(mode(0)));
        Vector4 mean = makeInitial().mean();
        Matrix4 cov = makeInitial().covarianceLower();
        logWeight += update(mean, cov, fixAt(0));
        for (int k = 1; k < modes; ++k)
        {
            logWeight += std::log(p(mode(k - 1), mode(k)));
            mean = f * mean;
            cov = f * cov * f.transpose() + q[std::size_t(mode(k))];
            logWeight += update(mean, cov, fixAt(k));
        }
        logWeights.push_back(logWeight);
    }
    double const maxLog = *std::ranges::max_element(logWeights);
    auto exact = std::vector<double>(std::size_t(modes), 0.0);
    double total = 0;
    for (int sequence = 0; sequence < (1 << modes); ++sequence)
    {
        double const weight = std::exp(logWeights[std::size_t(sequence)] - maxLog);
        total += weight;
        for (int k = 0; k < modes; ++k)
        {
            exact[std::size_t(k)] += ((sequence >> k) & 1) * weight;
        }
    }

    // The history's step k holds the smoothed state at time k, before the step's propagation; the
    // filter's state is the last.
    auto smoothed = std::vector<double>{};
    for (auto const & step : history)
    {
        smoothed.push_back(step.smoothed.modes().toDensity().value().probability<Maneuvering>());
    }
    smoothed.push_back(filter.state().modes().toDensity().value().probability<Maneuvering>());
    ASSERT_EQ(int(smoothed.size()), modes);
    double largest = 0;
    for (int k = 0; k < modes; ++k)
    {
        largest = std::max(largest, std::abs(smoothed[std::size_t(k)] - exact[std::size_t(k)] / total));
    }
    EXPECT_LT(largest, 0.03);
}

// On a target that cruises and then turns sharply at step 20, the smoothed probability of the
// maneuvering mode rises at the turn, where the filtered one rises only once later fixes show it.
// The fixes carry a deterministic error, the same on every compiler. The thresholds come from a
// run: the smoothed probability rises over steps 17 to 22 (0.70 at 19, 0.998 at 22) and is under
// 0.01 from 23 to 39, and the filtered one peaks at 0.52 at step 22.
TEST(Smoothing, ImmSmootherPlacesAManeuverWhereTheFilterLags)
{
    constexpr int turn = 20;
    constexpr int steps = 40;
    auto const truthAt = [&](int k) {
        auto const cruise = Eigen::Vector2d{1.0, 0.0};
        auto const turned = Eigen::Vector2d{0.0, 1.5};
        return k <= turn ? Eigen::Vector2d{cruise * k} : Eigen::Vector2d{cruise * turn + turned * (k - turn)};
    };
    auto const fix = [&](int k) {
        auto const error = Eigen::Vector2d{0.3 * std::sin(1.7 * k), 0.3 * std::cos(2.3 * k)};
        return makeFix(truthAt(k) + error);
    };
    auto filter = ImmFilter{
        ContinuousTimeMarkovChain<Maneuver>::persistent(0.05),
        byMode<Maneuver>(when<Cruise>(makeModel(quiet)), when<Maneuvering>(makeModel(agile))),
        HybridParams{
            CategoricalParams<Maneuver>{},
            GaussianParams<State>{State{}, Vector4{0.0, 0.0, 1.0, 0.0}, Matrix4{Matrix4::Identity()}}
        }
    };
    auto history = HybridGaussianHistory<State, Maneuver>{};
    auto filteredManeuver = std::vector<double>{};
    EXPECT_TRUE(filter.update(fix(0)));
    auto joint = filter.propagateJoint(timeStep);
    for (int k = 1; k <= steps; ++k)
    {
        if (k > 1)
        {
            filter.propagateJoint(timeStep, joint);
        }
        history.push(joint);
        EXPECT_TRUE(filter.update(fix(k)));
        filteredManeuver.push_back(filter.state().modes().toDensity().value().probability<Maneuvering>());
    }
    history.smooth(filter.state());

    // filteredManeuver[k - 1] and the history's step k are both at time k, the step's state
    // before its propagation being at time k - 1.
    auto smoothedManeuver = std::vector<double>{};
    for (auto const & step : history)
    {
        smoothedManeuver.push_back(step.smoothed.modes().toDensity().value().probability<Maneuvering>());
    }
    smoothedManeuver.erase(smoothedManeuver.begin());
    smoothedManeuver.push_back(filter.state().modes().toDensity().value().probability<Maneuvering>());

    auto const firstAbove = [](std::vector<double> const & probabilities) {
        for (std::size_t k = 0; k < probabilities.size(); ++k)
        {
            if (probabilities[k] > 0.5)
            {
                return int(k) + 1;
            }
        }
        return 0;
    };
    int const filteredAt = firstAbove(filteredManeuver);
    int const smoothedAt = firstAbove(smoothedManeuver);
    // The smoothed probability crosses one half within a step of the corner (at 19 here), the
    // filtered one at least two steps after the smoothed one (at 22 here).
    EXPECT_GE(smoothedAt, turn - 1);
    EXPECT_LE(smoothedAt, turn + 1);
    EXPECT_GE(filteredAt, smoothedAt + 2);
    // Away from the turn the smoother is surer of cruising than the filter.
    for (int k : {5, 10, turn - 5, turn + 6, turn + 10})
    {
        EXPECT_LT(smoothedManeuver[std::size_t(k - 1)], 0.05) << "step " << k;
        EXPECT_LT(smoothedManeuver[std::size_t(k - 1)], filteredManeuver[std::size_t(k - 1)]) << "step " << k;
    }
}

// A fixed-lag IMM history of four steps gives the fixed-interval pass's estimates at the same
// steps exactly, since the backward step at t reads only the steps after it.
TEST(Smoothing, ImmFixedLagMatchesFixedIntervalOverTheWindow)
{
    auto fullFilter = makeImm();
    auto lagFilter = makeImm();
    auto full = HybridGaussianHistory<State, Maneuver>{};
    auto window = HybridGaussianHistory<State, Maneuver>{Lag{4}};
    runImm(fullFilter, full);
    runImm(lagFilter, window);
    full.smooth(fullFilter.state());
    window.smooth(lagFilter.state());
    ASSERT_EQ(window.size(), 4);
    auto expected = std::next(full.begin(), stepCount - 4);
    for (auto const & step : window)
    {
        for (Eigen::Index j = 0; j < 2; ++j)
        {
            EXPECT_EQ(step.smoothed.conditional(j).mean(), expected->smoothed.conditional(j).mean());
            EXPECT_EQ(
                step.smoothed.conditional(j).covarianceLower(),
                expected->smoothed.conditional(j).covarianceLower()
            );
        }
        EXPECT_EQ(
            step.smoothed.modes().toDensity().value().logProbabilities().matrix(),
            expected->smoothed.modes().toDensity().value().logProbabilities().matrix()
        );
        ++expected;
    }
}

namespace
{

// Expects each step of \a a to have the smoothed modes and conditionals of the same step of \a b, bit for bit.
template <typename A, typename B>
void
expectSameSmoothedHybrids(A const & a, B const & b)
{
    ASSERT_EQ(a.size(), b.size());
    auto other = b.begin();
    for (auto const & step : a)
    {
        EXPECT_TRUE((step.smoothed.modes().logWeights() == other->smoothed.modes().logWeights()).all());
        for (Eigen::Index j = 0; j < step.smoothed.size(); ++j)
        {
            EXPECT_EQ(step.smoothed.conditional(j).mean(), other->smoothed.conditional(j).mean());
            EXPECT_EQ(step.smoothed.conditional(j).covarianceLower(), other->smoothed.conditional(j).covarianceLower());
        }
        ++other;
    }
}

}  // namespace

// smooth() takes a latest state on an allocator other than the history's: a history over the default
// allocator smoothed to a pmr filter's state, and a pmr history smoothed to a default filter's, give the
// smoothed states of the same history smoothed to its own filter's state.
TEST(Smoothing, HybridSmoothsToALatestStateOnAnotherAllocator)
{
    using Pmr = std::pmr::polymorphic_allocator<>;
    auto resource = std::pmr::monotonic_buffer_resource{};
    auto const allocator = Pmr{&resource};
    auto plain = makeImm();
    auto plainHistory = HybridGaussianHistory<State, Maneuver>{};
    runImm(plain, plainHistory);
    auto pooled = ImmFilter{
        chain,
        makeMotion(),
        HybridParams{
            CategoricalParams<Maneuver>::fromWeights(Maneuver{}, Eigen::Vector2d{0.7, 0.3}),
            makeInitial(),
            allocator
        }
    };
    auto pooledHistory = HybridGaussianHistory<State, Maneuver, double, Pmr>{allocator};
    runImm(pooled, pooledHistory);

    auto reference = plainHistory;
    reference.smooth(plain.state());
    plainHistory.smooth(pooled.state());
    expectSameSmoothedHybrids(plainHistory, reference);
    pooledHistory.smooth(plain.state());
    expectSameSmoothedHybrids(pooledHistory, reference);
}

// A window of one step, Lag{1}, holds the newest step, and smoothed after each update its smoothed state is
// the fixed-interval pass's last. Before smooth() a step's smoothed state is its filtered one, also in the
// node a full window refilled after an earlier smooth(). A history over the default allocator copies,
// moves, and assigns, an assignment taking the steps and the lag; and smooth() of an empty one does nothing.
TEST(Smoothing, HybridWindowOfOneStepAndDefaultAllocatedCopies)
{
    auto filter = makeImm();
    auto all = HybridGaussianHistory<State, Maneuver>{};
    auto single = HybridGaussianHistory<State, Maneuver>{Lag{1}};
    EXPECT_TRUE(filter.update(makeFix(fixAt(0))));
    for (int k = 1; k <= stepCount; ++k)
    {
        auto const joint = filter.propagateJoint(timeStep);
        all.push(joint);
        single.push(joint);
        ASSERT_EQ(single.size(), 1);
        auto const & step = single.back();
        EXPECT_TRUE((step.smoothed.modes().logWeights() == step.joint.modes.logWeights()).all());
        for (Eigen::Index j = 0; j < step.smoothed.size(); ++j)
        {
            EXPECT_EQ(step.smoothed.conditional(j).mean(), step.joint.joints[std::size_t(j)].filtered.mean());
        }
        EXPECT_TRUE(filter.update(makeFix(fixAt(k))));
        single.smooth(filter.state());
    }
    all.smooth(filter.state());
    auto const & want = all.back().smoothed;
    EXPECT_TRUE((single.back().smoothed.modes().logWeights() == want.modes().logWeights()).all());
    for (Eigen::Index j = 0; j < want.size(); ++j)
    {
        EXPECT_EQ(single.back().smoothed.conditional(j).mean(), want.conditional(j).mean());
    }

    auto const copy = all;
    expectSameSmoothedHybrids(copy, all);
    auto source = copy;
    auto const moved = HybridGaussianHistory<State, Maneuver>{std::move(source)};
    expectSameSmoothedHybrids(moved, all);
    auto assigned = HybridGaussianHistory<State, Maneuver>{Lag{2}};
    assigned = single;
    expectSameSmoothedHybrids(assigned, single);
    EXPECT_EQ(assigned.lag(), 1);
    auto movedFrom = all;
    assigned = std::move(movedFrom);
    expectSameSmoothedHybrids(assigned, all);
    EXPECT_FALSE(assigned.lag());

    auto empty = HybridGaussianHistory<State, Maneuver>{Lag{1}};
    empty.smooth(filter.state());
    EXPECT_TRUE(empty.empty());
}

namespace
{

// A mode space of three values, with its scalar: fixed at compile time, known at run time, and known at run
// time and bounded.
template <typename Space_, typename Scalar_>
struct ModeAxis
{
    using Space = Space_;
    using Scalar = Scalar_;

    static Space
    space()
    {
        if constexpr (Emrys::FixedSizeSpace<Space_>)
        {
            return Space_{};
        }
        else
        {
            return Space_{3};
        }
    }
};

// The smoothed hybrid state of one step, in double: each mode's probability, mean, and covariance.
struct HybridStepRecord
{
    std::vector<double> probabilities;
    std::vector<Eigen::VectorXd> means;
    std::vector<Eigen::MatrixXd> covariances;
};

template <typename Gaussian>
Eigen::MatrixXd
fullCovarianceOf(Gaussian const & g)
{
    Eigen::MatrixXd const lower = g.covarianceLower().template cast<double>().template triangularView<Eigen::Lower>();
    return lower.template selfadjointView<Eigen::Lower>();
}

template <typename Hybrid>
HybridStepRecord
recordOfHybrid(Hybrid const & hybrid)
{
    auto record = HybridStepRecord{};
    auto const density = hybrid.modes().toDensity().value();
    for (Eigen::Index j = 0; j < hybrid.size(); ++j)
    {
        record.probabilities.push_back(double(density.probability(j)));
        record.means.push_back(Eigen::VectorXd{hybrid.conditional(j).mean().template cast<double>()});
        record.covariances.push_back(fullCovarianceOf(hybrid.conditional(j)));
    }
    return record;
}

// An IMM over three modes, whose motions differ in their noise density and whose chain leaves each mode at its
// own rates, in the mode space and the scalar of \a Axis, over fixes of a target turning slowly.
template <typename Axis>
struct ThreeModes
{
    using Scalar = typename Axis::Scalar;
    using Space = typename Axis::Space;
    using Chain = ContinuousTimeMarkovChain<Space, Scalar>;
    using History = HybridGaussianHistory<State, Space, Scalar>;
    using Vector2 = Eigen::Matrix<Scalar, 2, 1>;

    static Chain
    chain()
    {
        auto rates = Eigen::Matrix<Scalar, 3, 3>{};
        rates << Scalar(0), Scalar(0.1), Scalar(0.05), Scalar(0.3), Scalar(0), Scalar(0.2), Scalar(0.1), Scalar(0.4),
            Scalar(0);
        return Chain::create(rates, Axis::space()).value();
    }

    static auto
    motion()
    {
        return byMode<Space>(
            ConstantVelocity<Position, Velocity, Scalar>{Scalar(quiet)},
            ConstantVelocity<Position, Velocity, Scalar>{Scalar(0.5)},
            ConstantVelocity<Position, Velocity, Scalar>{Scalar(agile)}
        );
    }

    static auto
    initial()
    {
        auto const start = makeInitial();
        return HybridParams{
            CategoricalParams<Space, Scalar>::fromWeights(
                Axis::space(),
                Eigen::Array<Scalar, 3, 1>{Scalar(0.5), Scalar(0.3), Scalar(0.2)}
            ),
            GaussianParams<State, Scalar>{
                State{},
                Eigen::Matrix<Scalar, 4, 1>{start.mean().template cast<Scalar>()},
                Eigen::Matrix<Scalar, 4, 4>{start.covarianceLower().template cast<Scalar>()}
            }
        };
    }

    static auto
    fix(int k)
    {
        auto const position = [](auto const & inSpace, auto const &, auto const & x) {
            return Emrys::block<Position>(inSpace, x);
        };
        return observe(
            methods::linearized(),
            Emrys::measurementModel(
                position,
                Emrys::reads(Emrys::path<Position>),
                additiveNoise(
                    GaussianParams<Linear<2>, Scalar>{Vector2::Zero(), Eigen::Matrix<Scalar, 2, 2>{R.cast<Scalar>()}}
                )
            ),
            Vector2{fixAt(k).cast<Scalar>()}
        );
    }

    struct Run
    {
        History history;
        decltype(initial()) latest;
    };

    // The history of the filter over fixes at steps 0 to stepCount and its final state.
    static Run
    run()
    {
        auto filter = ImmFilter{chain(), motion(), initial()};
        auto history = History{};
        EXPECT_TRUE(filter.update(fix(0)));
        for (int k = 1; k <= stepCount; ++k)
        {
            history.push(filter.propagateJoint(Scalar(timeStep)));
            EXPECT_TRUE(filter.update(fix(k)));
        }
        return {std::move(history), filter.state()};
    }

    static std::vector<HybridStepRecord>
    smooth()
    {
        auto [history, latest] = run();
        history.smooth(latest);
        auto records = std::vector<HybridStepRecord>{};
        for (auto const & step : history)
        {
            records.push_back(recordOfHybrid(step.smoothed));
        }
        return records;
    }
};

// Expects \a actual to be \a expected to \a tolerance of the size of each quantity: each mode's probability, and
// its mean and covariance in the Frobenius norm, within tolerance * max(1, |expected|).
void
expectHybridSteps(
    std::vector<HybridStepRecord> const & actual,
    std::vector<HybridStepRecord> const & expected,
    double tolerance
)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t t = 0; t < actual.size(); ++t)
    {
        ASSERT_EQ(actual[t].probabilities.size(), expected[t].probabilities.size()) << "step " << t;
        for (std::size_t j = 0; j < actual[t].probabilities.size(); ++j)
        {
            auto const & a = actual[t];
            auto const & e = expected[t];
            EXPECT_LE(
                std::abs(a.probabilities[j] - e.probabilities[j]) / std::max(1.0, std::abs(e.probabilities[j])),
                tolerance
            ) << "probability, step "
              << t << ", mode " << j;
            EXPECT_LE((a.means[j] - e.means[j]).norm() / std::max(1.0, e.means[j].norm()), tolerance)
                << "mean, step " << t << ", mode " << j;
            EXPECT_LE((a.covariances[j] - e.covariances[j]).norm() / std::max(1.0, e.covariances[j].norm()), tolerance)
                << "covariance, step " << t << ", mode " << j;
        }
    }
}

template <typename Axis>
class HybridHistoryAxes : public ::testing::Test
{};

// Each axis once: the size kinds in double, and float on the fixed size.
using HybridAxes = ::testing::Types<
    ModeAxis<Emrys::Finite<3>, double>,
    ModeAxis<Emrys::Finite<Eigen::Dynamic>, double>,
    ModeAxis<Emrys::Finite<Eigen::Dynamic, 4>, double>,
    ModeAxis<Emrys::Finite<3>, float>>;
TYPED_TEST_SUITE(HybridHistoryAxes, HybridAxes);

}  // namespace

// The backward pass of Nadarajah (2009), 8.11 to 8.17, with the mode probabilities of Barber (2006), in plain Eigen
// over three affine modes with an asymmetric chain, as ImmSmootherMatchesTheBackwardEquationsByHand writes it over two:
// the smoothed Gaussians and mode probabilities of the history over the mode space of three values at compile time,
// in double, are those of the equations to rounding.
TEST(Smoothing, ImmSmootherOverThreeModesMatchesTheBackwardEquationsByHand)
{
    using Fixed = ThreeModes<ModeAxis<Emrys::Finite<3>, double>>;
    auto run = Fixed::run();
    run.history.smooth(run.latest);

    Matrix4 const f = transitionMatrix();
    auto const q = std::array<Matrix4, 3>{
        FixedStepModel{makeModel(quiet), State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise(),
        FixedStepModel{makeModel(0.5), State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise(),
        FixedStepModel{makeModel(agile), State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise()
    };
    Eigen::Matrix3d const p = Fixed::chain().transition(timeStep).matrix();

    auto next = std::array<HandMode, 3>{};
    for (Eigen::Index i = 0; i < 3; ++i)
    {
        next[std::size_t(i)] = {
            run.latest.conditional(i).mean(),
            run.latest.conditional(i).covarianceLower(),
            run.latest.modes().toDensity().value().probability(i)
        };
    }
    auto expected = std::vector<std::array<HandMode, 3>>(std::size_t(run.history.size()));
    auto step = run.history.end();
    for (std::size_t t = expected.size(); t-- > 0;)
    {
        --step;
        auto const & joint = step->joint;
        Eigen::Vector3d const mu = joint.modes.logWeights().exp().matrix();
        Eigen::Vector3d const e = p.transpose() * mu;
        auto b = Eigen::Matrix3d{};  // b(i, j) = p_ji mu_j / e_i
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                b(i, j) = p(j, i) * mu(j) / e(i);
            }
        }
        auto smoothed = std::array<HandMode, 3>{};
        for (int j = 0; j < 3; ++j)
        {
            auto mixing = Eigen::Vector3d{};
            for (int i = 0; i < 3; ++i)
            {
                mixing(i) = b(i, j) * next[std::size_t(i)].probability;
            }
            mixing /= mixing.sum();
            Vector4 m0 = Vector4::Zero();
            for (int i = 0; i < 3; ++i)
            {
                m0 += mixing(i) * next[std::size_t(i)].mean;
            }
            Matrix4 p0 = Matrix4::Zero();
            for (int i = 0; i < 3; ++i)
            {
                Vector4 const d = next[std::size_t(i)].mean - m0;
                p0 += mixing(i) * (next[std::size_t(i)].cov + d * d.transpose());
            }
            auto const & filtered = joint.joints[std::size_t(j)].filtered;
            Vector4 const propagatedMean = f * filtered.mean();
            Matrix4 const propagatedCov = f * filtered.covarianceLower() * f.transpose() + q[std::size_t(j)];
            Matrix4 const gain = filtered.covarianceLower() * f.transpose() * propagatedCov.inverse();
            smoothed[std::size_t(j)].mean = filtered.mean() + gain * (m0 - propagatedMean);
            smoothed[std::size_t(j)].cov = filtered.covarianceLower() + gain * (p0 - propagatedCov) * gain.transpose();
        }
        auto probabilities = Eigen::Vector3d{Eigen::Vector3d::Zero()};
        for (int i = 0; i < 3; ++i)
        {
            auto given = Eigen::Vector3d{};
            for (int j = 0; j < 3; ++j)
            {
                auto const & filtered = joint.joints[std::size_t(j)].filtered;
                Vector4 const mean = f * filtered.mean();
                Matrix4 const cov = f * filtered.covarianceLower() * f.transpose() + q[std::size_t(i)];
                given(j) = b(i, j) * normalDensity(next[std::size_t(i)].mean, mean, cov);
            }
            probabilities += next[std::size_t(i)].probability * given / given.sum();
        }
        for (int j = 0; j < 3; ++j)
        {
            smoothed[std::size_t(j)].probability = probabilities(j);
        }
        expected[t] = smoothed;
        next = smoothed;
    }

    std::size_t t = 0;
    for (auto const & recorded : run.history)
    {
        for (Eigen::Index j = 0; j < 3; ++j)
        {
            HandMode const & hand = expected[t][std::size_t(j)];
            EXPECT_TRUE(recorded.smoothed.conditional(j).mean().isApprox(hand.mean, 1e-10)) << t << " " << j;
            EXPECT_TRUE(recorded.smoothed.conditional(j).covarianceLower().isApprox(hand.cov, 1e-10)) << t << " " << j;
            EXPECT_NEAR(recorded.smoothed.modes().toDensity().value().probability(j), hand.probability, 1e-12)
                << t << " " << j;
        }
        ++t;
    }
}

// The IMM smoother over a mode space of three values whose cardinality is fixed at compile time, known at run time,
// and known at run time and bounded, in double, and the fixed one in float; the mode weights of the backward step are
// resized at run time in the run-time ones. Each run gives the smoothed Gaussians and mode probabilities of the run
// over the fixed space in double, which ImmSmootherOverThreeModesMatchesTheBackwardEquationsByHand holds to the
// equations. The run-time sizes in double run the fixed one's arithmetic in the same order, and agree with it bit for
// bit on Clang; the bound of 1e-13 of the size of each quantity allows another compiler to reorder it. A run in float
// is held to 2e-5 of the size of each probability, mean, and covariance: the worst difference from double seen is 2e-6,
// about sixteen times float's epsilon, and a wrong mode weight or mixing is of order one.
TYPED_TEST(HybridHistoryAxes, MatchTheFixedDoubleRun)
{
    using Scalar = typename TypeParam::Scalar;
    using Reference = ThreeModes<ModeAxis<Emrys::Finite<3>, double>>;
    double const tolerance = std::is_same_v<Scalar, float> ? 2e-5 : 1e-13;

    auto const reference = Reference::smooth();
    auto const record = ThreeModes<TypeParam>::smooth();
    ASSERT_EQ(record.size(), std::size_t(stepCount));
    EXPECT_EQ(record.front().probabilities.size(), 3u);
    expectHybridSteps(record, reference, tolerance);
}

// A hybrid history with no steps has nothing to smooth.
TEST(Smoothing, AnEmptyHybridHistoryHasNothingToSmooth)
{
    auto hybrid = HybridGaussianHistory<State, Maneuver>{};
    hybrid.smooth(makeImm().state());
    EXPECT_TRUE(hybrid.empty());
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// A fixed-lag history keeps at least one step, so a lag of zero is refused.
TEST(SmoothingDeathTest, AHybridHistoryRefusesALagOfZero)
{
    EXPECT_DEATH((HybridGaussianHistory<State, Maneuver>{Lag{0}}), "keeps at least one step");
}
#endif
