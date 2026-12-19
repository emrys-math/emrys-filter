// The Kalman, IMM, and particle smoothers ([smoothing]). propagateJoint() returns the prior, the propagation,
// and their cross-covariance under every method and with a fixed-step model; the fixed-interval
// smoother over a GaussianHistory matches the batch least-squares posterior on an affine model, the
// unscented smoother matches the affine one there, a model in continuous time smooths as its step does, and the
// fixed-lag window matches the fixed-interval pass over the same steps. The IMM's propagateJoint() records mode-matched
// propagations; its smoother over a HybridGaussianHistory is the Kalman smoother with one mode,
// matches the backward equations of Nadarajah (2009) by hand, places a maneuver where the filter
// lags, and agrees between fixed-lag and fixed-interval. Ancestor tracing over a ParticleHistory
// follows a genealogy written by hand, refuses two resamples between records, and on the affine
// problem is near the Kalman smoother at short lags while its paths collapse at long ones; backward
// simulation over the same record is near it at every lag, closer with more
// particles and trajectories. The
// hidden Markov model smoother over a
// CategoricalHistory ([emissions]), its transition posteriors, and its Viterbi path match
// enumeration of every value sequence, for a discrete chain and for a Markov-modulated Poisson
// process, are certain under identity emissions, and agree between fixed-lag and fixed-interval.
// Headers: Smoothers/GaussianHistory.h, Smoothers/HybridGaussianHistory.h,
// Smoothers/ParticleHistory.h, Smoothers/CategoricalHistory.h, Filters/KalmanFilter.h, Filters/ImmFilter.h,
// Filters/ParticleFilter.h, Filters/HiddenMarkovFilter.h, Distributions/ParticleSet.h,
// Models/ProcessModel.h. The quaternion case is in unequal_dimensions_filters.cpp, the allocation
// cases in allocation.cpp, allocation_mixtures.cpp, and allocation_particles.cpp, and the parallel
// tracing case in parallel.cpp.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Filters/HiddenMarkovFilter.h>
#include <EmrysFilter/Models/Emission.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Smoothers/CategoricalHistory.h>
#include <EmrysFilter/Smoothers/GaussianHistory.h>
#include <EmrysFilter/Smoothers/HybridGaussianHistory.h>
#include <EmrysFilter/Smoothers/ParticleHistory.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>
#include <EmrysFilter/Spaces/Discrete.h>

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <Eigen/QR>
#include <unsupported/Eigen/MatrixFunctions>

#include "Spaces/unit_quaternion.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iterator>
#include <memory_resource>
#include <numbers>
#include <random>
#include <set>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::additiveNoise;
using Emrys::byMode;
using Emrys::CategoricalParams;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::ContinuousTimeMarkovChain;
using Emrys::FixedStepModel;
using Emrys::GaussianHistory;
using Emrys::GaussianParams;
using Emrys::HybridGaussian;
using Emrys::HybridGaussianHistory;
using Emrys::HybridParams;
using Emrys::ImmFilter;
using Emrys::KalmanFilter;
using Emrys::Lag;
using Emrys::Linear;
using Emrys::MarkovChain;
using Emrys::Named;
using Emrys::ParticleFilter;
using Emrys::ParticleHistory;
using Emrys::ParticleSet;
using Emrys::PropagatedJoint;
using Emrys::ScalarOf;
using Emrys::when;

namespace methods = Emrys::methods;
namespace upkeep = Emrys::upkeep;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

using State = Composite<Position, Velocity>;

using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

constexpr double accelDensity = 0.1;  // white-noise acceleration spectral density
constexpr double timeStep = 1.0;
constexpr int stepCount = 8;

auto
makeModel(double density = accelDensity)
{
    return ConstantVelocity<Position, Velocity>{density};
}

GaussianParams<State>
makeInitial()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 4.0, 4.0, 1.0, 1.0;
    cov(0, 2) = cov(2, 0) = 1.2;
    return {State{}, Vector4{0.0, 0.0, 1.0, 0.5}, cov};
}

Matrix4
transitionMatrix()
{
    Matrix4 f = Matrix4::Identity();
    f.block<2, 2>(0, 2) = timeStep * Eigen::Matrix2d::Identity();
    return f;
}

Eigen::Matrix<double, 2, 4> const H{{1, 0, 0, 0}, {0, 1, 0, 0}};
Eigen::Matrix2d const R{{1.0, 0.2}, {0.2, 0.8}};

// A position fix, z = p + v.
template <typename Method = methods::Linearized>
auto
makeFix(Eigen::Vector2d const & z, Method const & method = {})
{
    auto const position = [](auto const & inSpace, auto const &, auto const & x) {
        return Emrys::block<Position>(inSpace, x);
    };
    return observe(
        method,
        Emrys::measurementModel(
            position,
            Emrys::reads(Emrys::path<Position>),
            additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), R})
        ),
        z
    );
}

// A target turning slowly, seen at step k.
Eigen::Vector2d
fixAt(int k)
{
    return Eigen::Vector2d{1.0, 0.5} * k + 0.8 * Eigen::Vector2d{std::cos(0.7 * k), std::sin(1.3 * k)};
}

// Runs the filter over fixes at steps 0 to stepCount, recording each propagation in history, and
// returns the final posterior.
template <typename Filter, typename History, typename Method = methods::Linearized>
GaussianParams<State>
runForward(Filter & filter, History & history, Method const & method = {})
{
    EXPECT_TRUE(filter.update(makeFix(fixAt(0), method)));
    for (int k = 1; k <= stepCount; ++k)
    {
        history.push(filter.propagateJoint(timeStep));
        EXPECT_TRUE(filter.update(makeFix(fixAt(k), method)));
    }
    return filter.state();
}

// The posterior of x_0 ... x_N given z_0 ... z_N by batch least squares in plain Eigen: the
// information matrix and vector of the prior on x_0, each step x_{k+1} - F x_k ~ N(0, Q), and each
// fix H x_k + v ~ N(z_k, R), solved for the mean and inverted for the covariance.
struct Batch
{
    Eigen::VectorXd mean;
    Eigen::MatrixXd cov;
};

Batch
batchPosterior()
{
    int const n = 4 * (stepCount + 1);
    Eigen::MatrixXd info = Eigen::MatrixXd::Zero(n, n);
    Eigen::VectorXd vector = Eigen::VectorXd::Zero(n);
    GaussianParams<State> const initial = makeInitial();
    Matrix4 const p0Inverse = initial.covarianceLower().inverse();
    info.topLeftCorner<4, 4>() += p0Inverse;
    vector.head<4>() += p0Inverse * initial.mean();

    Matrix4 const q =
        Emrys::FixedStepModel{makeModel(), State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise();
    Matrix4 const qInverse = q.inverse();
    auto a = Eigen::Matrix<double, 4, 8>{};
    a << -transitionMatrix(), Matrix4::Identity();
    for (int k = 0; k < stepCount; ++k)
    {
        info.block<8, 8>(4 * k, 4 * k) += a.transpose() * qInverse * a;
    }
    Eigen::Matrix2d const rInverse = R.inverse();
    for (int k = 0; k <= stepCount; ++k)
    {
        info.block<4, 4>(4 * k, 4 * k) += H.transpose() * rInverse * H;
        vector.segment<4>(4 * k) += H.transpose() * rInverse * fixAt(k);
    }
    auto const llt = Eigen::LLT<Eigen::MatrixXd>{info};
    return {llt.solve(vector), llt.solve(Eigen::MatrixXd::Identity(n, n))};
}

}  // namespace

// propagateJoint() under Linearized keeps the prior as given, propagates exactly as propagate() does, and
// gives the cross-covariance P F^T of the hand transition; under Linearized and Unscented, on this
// affine model, it gives the same joint to rounding.
TEST(Smoothing, PropagateJointHoldsThePriorThePropagationAndTheirCross)
{
    GaussianParams<State> const prior = makeInitial();
    auto const model = makeModel();
    PropagatedJoint<State> const joint = Emrys::propagateJoint(methods::linearized(), prior, model, timeStep);
    GaussianParams<State> const propagated = Emrys::propagate(methods::linearized(), prior, model, timeStep);
    EXPECT_EQ(joint.filtered.mean(), prior.mean());
    EXPECT_EQ(joint.filtered.covarianceLower(), prior.covarianceLower());
    EXPECT_EQ(joint.propagated.mean(), propagated.mean());
    EXPECT_EQ(joint.propagated.covarianceLower(), propagated.covarianceLower());
    Matrix4 const cross = prior.covarianceLower() * transitionMatrix().transpose();
    EXPECT_TRUE(joint.cross.isApprox(cross, 1e-14));

    auto const linearized = Emrys::propagateJoint(methods::linearized(), prior, model, timeStep);
    auto const unscented = Emrys::propagateJoint(methods::unscented(), prior, model, timeStep);
    for (auto const * other : {&linearized, &unscented})
    {
        EXPECT_TRUE(other->propagated.mean().isApprox(propagated.mean(), 1e-12));
        EXPECT_TRUE(other->propagated.covarianceLower().isApprox(propagated.covarianceLower(), 1e-12));
        EXPECT_TRUE(other->cross.isApprox(cross, 1e-12));
    }
}

// A fixed-step model's propagateJoint() gives the joint over its step, with the cross computed
// from its cached transition under Linearized and through the transform under Unscented, and a
// KalmanFilter's propagateJoint() moves its state exactly as propagate() does.
TEST(Smoothing, PropagateJointWithAFixedStepModelAndAFilter)
{
    GaussianParams<State> const prior = makeInitial();
    auto const reference = Emrys::propagateJoint(methods::linearized(), prior, makeModel(), timeStep);
    auto const cached = FixedStepModel{makeModel(), State{}, timeStep};
    static_assert(decltype(cached)::FixesTransition);
    auto const unscented = FixedStepModel{makeModel(), State{}, timeStep, methods::unscented()};
    for (auto const & joint : {Emrys::propagateJoint(prior, cached), Emrys::propagateJoint(prior, unscented)})
    {
        EXPECT_EQ(joint.filtered.mean(), prior.mean());
        EXPECT_TRUE(joint.propagated.mean().isApprox(reference.propagated.mean(), 1e-12));
        EXPECT_TRUE(joint.propagated.covarianceLower().isApprox(reference.propagated.covarianceLower(), 1e-12));
        EXPECT_TRUE(joint.cross.isApprox(reference.cross, 1e-12));
    }

    auto joint = KalmanFilter{makeModel(), prior};
    auto plain = KalmanFilter{makeModel(), prior};
    auto fixed = KalmanFilter{cached, prior};
    auto const recorded = joint.propagateJoint(timeStep);
    auto const fixedRecorded = fixed.propagateJoint();
    plain.propagate(timeStep);
    EXPECT_EQ(joint.state().mean(), plain.state().mean());
    EXPECT_EQ(joint.state().covarianceLower(), plain.state().covarianceLower());
    EXPECT_EQ(recorded.propagated.mean(), plain.state().mean());
    EXPECT_EQ(recorded.filtered.covarianceLower(), prior.covarianceLower());
    EXPECT_EQ(fixedRecorded.propagated.mean(), fixed.state().mean());
    EXPECT_TRUE(fixed.state().covarianceLower().isApprox(plain.state().covarianceLower(), 1e-12));
}

// The fixed-interval smoother over eight affine steps with a fix at each gives the batch
// least-squares posterior's mean and marginal covariance at every step, the final filtered
// posterior included; the tolerance allows for the batch solve's rounding on a 36-coordinate
// system.
TEST(Smoothing, FixedIntervalMatchesBatchLeastSquares)
{
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    auto history = GaussianHistory<State>{};
    GaussianParams<State> const latest = runForward(filter, history);
    EXPECT_FALSE(history.lag());
    ASSERT_EQ(history.size(), stepCount);
    history.smooth(latest);

    Batch const batch = batchPosterior();
    int k = 0;
    for (auto const & step : history)
    {
        EXPECT_TRUE(step.smoothed.mean().isApprox(batch.mean.segment<4>(4 * k), 1e-9)) << "step " << k;
        EXPECT_TRUE(step.smoothed.covarianceLower().isApprox(batch.cov.block<4, 4>(4 * k, 4 * k), 1e-9))
            << "step " << k;
        // Smoothing never adds uncertainty.
        EXPECT_LE(step.smoothed.covarianceLower().trace(), step.joint.filtered.covarianceLower().trace())
            << "step " << k;
        ++k;
    }
    EXPECT_TRUE(latest.mean().isApprox(batch.mean.tail<4>(), 1e-9));
    EXPECT_TRUE(latest.covarianceLower().isApprox(batch.cov.bottomRightCorner<4, 4>(), 1e-9));
}

// On an affine model the unscented transform is exact, so the unscented smoother's estimates are
// the affine smoother's to rounding.
TEST(Smoothing, UnscentedMatchesAffineOnAnAffineModel)
{
    auto linearizedFilter = KalmanFilter{makeModel(), makeInitial()};
    auto unscentedFilter = KalmanFilter{makeModel(), makeInitial(), methods::unscented()};
    auto linearized = GaussianHistory<State>{};
    auto unscented = GaussianHistory<State>{};
    linearized.smooth(runForward(linearizedFilter, linearized));
    unscented.smooth(runForward(unscentedFilter, unscented, methods::unscented()));
    auto expected = linearized.begin();
    for (auto const & step : unscented)
    {
        EXPECT_TRUE(step.smoothed.mean().isApprox(expected->smoothed.mean(), 1e-10));
        EXPECT_TRUE(step.smoothed.covarianceLower().isApprox(expected->smoothed.covarianceLower(), 1e-10));
        ++expected;
    }
}

// The constant-velocity model in continuous time, \dot x = A x + L w with w the white acceleration: as
// linearTimeDerivative(A, L), and as a function given returnsTimeDerivative() under the linearized method and
// under the moment equations of the unscented one. A is nilpotent, so the Runge-Kutta stages integrate its mean,
// covariance, and cross-covariance exactly, and each smoother is the batch posterior's.
TEST(Smoothing, ContinuousTimeModelsSmoothAsTheirDiscreteStep)
{
    Matrix4 a = Matrix4::Zero();
    a.block<2, 2>(0, 2) = Eigen::Matrix2d::Identity();
    Eigen::Matrix<double, 4, 2> l = Eigen::Matrix<double, 4, 2>::Zero();
    l.bottomRows<2>() = Eigen::Matrix2d::Identity();
    auto const linear = Emrys::processModel(
        Emrys::linearTimeDerivative(a, l),
        Emrys::continuousNoise(Eigen::Matrix2d{accelDensity * Eigen::Matrix2d::Identity()})
    );
    auto const derivative = Emrys::processModel(
        []<typename T>(auto const & x) {
            return Eigen::Matrix<T, 4, 1>{x(2), x(3), T(0), T(0)};
        },
        Emrys::returnsTimeDerivative(),
        Emrys::continuousNoise(Emrys::on<Velocity>(accelDensity))
    );
    Batch const batch = batchPosterior();
    auto const check = [&](auto const & model, auto const & method) {
        auto filter = KalmanFilter{model, makeInitial(), method};
        auto history = GaussianHistory<State>{};
        history.smooth(runForward(filter, history, method));
        int k = 0;
        for (auto const & step : history)
        {
            EXPECT_TRUE(step.smoothed.mean().isApprox(batch.mean.segment<4>(4 * k), 1e-9)) << "step " << k;
            EXPECT_TRUE(step.smoothed.covarianceLower().isApprox(batch.cov.block<4, 4>(4 * k, 4 * k), 1e-9))
                << "step " << k;
            ++k;
        }
    };
    check(linear, methods::linearized());
    check(derivative, methods::linearized());
    check(derivative, methods::unscented());
    check(Emrys::discretized(derivative), methods::unscented());
}

// A fixed-lag history of three steps keeps the newest three, and its smoothed estimates are the
// fixed-interval pass's at the same steps, since the backward step at k reads only the steps after
// it; it is the same arithmetic, so they agree exactly.
TEST(Smoothing, FixedLagMatchesFixedIntervalOverTheWindow)
{
    auto fullFilter = KalmanFilter{makeModel(), makeInitial()};
    auto lagFilter = KalmanFilter{makeModel(), makeInitial()};
    auto full = GaussianHistory<State>{};
    auto window = GaussianHistory<State>{Lag{3}};
    GaussianParams<State> const latest = runForward(fullFilter, full);
    full.smooth(latest);
    window.smooth(runForward(lagFilter, window));
    ASSERT_EQ(window.lag(), 3);
    ASSERT_EQ(window.size(), 3);

    auto expected = full.begin();
    std::advance(expected, stepCount - 3);
    for (auto const & step : window)
    {
        EXPECT_EQ(step.joint.filtered.mean(), expected->joint.filtered.mean());
        EXPECT_EQ(step.smoothed.mean(), expected->smoothed.mean());
        EXPECT_EQ(step.smoothed.covarianceLower(), expected->smoothed.covarianceLower());
        ++expected;
    }
    // The lagged estimate after each step: x_{k-3|k} at the window's front.
    EXPECT_EQ(window.front().smoothed.mean(), std::next(full.begin(), stepCount - 3)->smoothed.mean());
}

// A history takes its nodes from the allocator it is given, keeps it when copied or moved, and
// copies into another allocator's nodes with the allocator-extended constructor.
TEST(Smoothing, HistoryUsesItsAllocator)
{
    using Pmr = std::pmr::polymorphic_allocator<>;
    auto first = std::pmr::monotonic_buffer_resource{};
    auto second = std::pmr::monotonic_buffer_resource{};
    auto history = GaussianHistory<State, double, Pmr>{Lag{4}, Pmr{&first}};
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    static_cast<void>(runForward(filter, history));
    EXPECT_EQ(history.get_allocator(), Pmr{&first});

    auto const copy = GaussianHistory<State, double, Pmr>{history, Pmr{&second}};
    EXPECT_EQ(copy.get_allocator(), Pmr{&second});
    EXPECT_EQ(copy.lag(), 4);
    EXPECT_EQ(copy.size(), 4);
    EXPECT_EQ(copy.back().joint.propagated.mean(), history.back().joint.propagated.mean());

    GaussianHistory<State, double, Pmr> const plain = history;
    EXPECT_EQ(plain.get_allocator(), Pmr{&first});
    EXPECT_EQ(plain.size(), 4);

    auto const moved = GaussianHistory<State, double, Pmr>{std::move(history)};
    EXPECT_EQ(moved.get_allocator(), Pmr{&first});
    EXPECT_EQ(moved.size(), 4);
}

namespace
{

using Line = Linear<1>;
using Row4 = Eigen::Matrix<double, 1, 4>;

// A resampler that picks the ancestors it is given, so that a genealogy can be written by hand.
struct FixedAncestors
{
    std::array<Eigen::Index, 4> indices;

    void
    operator()(std::span<double const> /*weights*/, std::span<Eigen::Index> ancestors, auto & /*rng*/) const
    {
        std::ranges::copy(indices, ancestors.begin());
    }
};

// Four particles on a line through three recorded steps: a propagation adds ten to every particle,
// a resample with the ancestors 2 2 0 1 falls before the second record, none before the third, and
// one with the ancestors 3 3 3 0 after it. The set stores a bandwidth throughout. Returns the latest
// set, with unequal weights.
ParticleSet<Line>
recordGenealogy(auto & histories)
{
    auto rng = std::mt19937_64{1};
    auto set = ParticleSet<Line>{Line{}, Row4{0, 1, 2, 3}};
    set.setBandwidth(Eigen::Matrix<double, 1, 1>{0.5});
    auto const record = [&] {
        for (auto * history : histories)
        {
            history->push(set);
        }
    };
    auto const propagate = [&] {
        set.setStates((set.states().array() + 10.0).matrix());
    };
    record();  // step 0: 0 1 2 3
    propagate();
    EXPECT_TRUE(set.resample(rng, FixedAncestors{{2, 2, 0, 1}}));
    record();  // step 1: 12 12 10 11
    propagate();
    record();  // step 2: 22 22 20 21
    propagate();
    EXPECT_TRUE(set.resample(rng, FixedAncestors{{3, 3, 3, 0}}));  // latest: 31 31 31 32
    set.setLogWeights(Eigen::Array4d{-1.0, -2.0, -3.0, -4.0});
    return set;
}

}  // namespace

// Each particle's smoothed states are its genealogy, traced by hand: latest particle 0 (31) came
// from 21, which was 11 before the second record, which was a copy of step 0's particle 1; the
// last (32) came from 22, 12, and 2. Every step takes the latest weights and drops the filtered
// set's bandwidth, which isn't the smoothed set's. A two-step window traces the same newest two
// steps.
TEST(Smoothing, ParticleTrajectoriesFollowTheirGenealogy)
{
    auto history = ParticleHistory<Line>{};
    auto window = ParticleHistory<Line>{Lag{2}};
    auto histories = std::array<ParticleHistory<Line> *, 2>{&history, &window};
    ParticleSet<Line> const latest = recordGenealogy(histories);
    ASSERT_TRUE(history.front().particles.bandwidth());
    history.smooth(latest);
    window.smooth(latest);

    auto const expected = std::array<Row4, 3>{Row4{1, 1, 1, 2}, Row4{11, 11, 11, 12}, Row4{21, 21, 21, 22}};
    auto const resampled = std::array<bool, 3>{false, true, false};
    ASSERT_EQ(history.size(), 3);
    std::size_t k = 0;
    for (auto const & step : history)
    {
        EXPECT_EQ(step.resampled, resampled[k]) << "step " << k;
        EXPECT_EQ(step.smoothed.states(), expected[k]) << "step " << k;
        EXPECT_TRUE((step.smoothed.logWeights() == latest.logWeights()).all()) << "step " << k;
        EXPECT_FALSE(step.smoothed.bandwidth()) << "step " << k;
        ++k;
    }
    ASSERT_EQ(window.size(), 2);
    EXPECT_EQ(window.front().smoothed.states(), expected[1]);
    EXPECT_EQ(window.back().smoothed.states(), expected[2]);
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// Two resamples between records leave only the second's ancestors, so the history refuses them.
TEST(SmoothingDeathTest, ParticleHistoryRefusesTwoResamplesBetweenRecords)
{
    auto rng = std::mt19937_64{1};
    auto set = ParticleSet<Line>{Line{}, Row4{0, 1, 2, 3}};
    auto history = ParticleHistory<Line>{};
    history.push(set);
    ASSERT_TRUE(set.resample(rng));
    ASSERT_TRUE(set.resample(rng));
    EXPECT_DEATH(history.push(set), "at most one resample");
}
#endif

namespace
{

// A particle filter's run over runForward()'s fixes: the history of the particles before each
// propagation, smoothed by the latest particles, and how many times the effective sample size fell
// below half and they were resampled.
struct ParticleRun
{
    ParticleHistory<State> history;
    int resampled = 0;
};

ParticleRun
runParticles(unsigned seed, Eigen::Index count)
{
    auto rng = std::mt19937_64{seed};
    auto const initial = makeInitial();
    auto filter = ParticleFilter{
        makeModel(),
        ParticleSet<State>{State{}, Emrys::drawSamples(initial.toDensity().value(), count, rng)}
    };
    auto const resampling = upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng));
    auto run = ParticleRun{};
    static_cast<void>(filter.update(makeFix(fixAt(0))));
    run.resampled += resampling(filter.state()).value() ? 1 : 0;
    for (int k = 1; k <= stepCount; ++k)
    {
        run.history.push(filter.state());
        filter.propagate(timeStep, rng);
        static_cast<void>(filter.update(makeFix(fixAt(k))));
        run.resampled += resampling(filter.state()).value() ? 1 : 0;
    }
    run.history.smooth(filter.state());
    return run;
}

// The number of distinct states in a smoothed set: the lineages that survive back to its step.
std::size_t
distinctStates(ParticleSet<State> const & smoothed)
{
    auto distinct = std::set<std::array<double, 4>>{};
    for (Eigen::Index j = 0; j < smoothed.size(); ++j)
    {
        auto const x = smoothed.state(j);
        distinct.insert({x(0), x(1), x(2), x(3)});
    }
    return distinct.size();
}

}  // namespace

// On the affine problem of runForward(), with 20,000 particles resampled when the effective sample
// size falls below half, the smoothed sets one to three steps back have the Kalman smoother's
// moments: each mean within 0.2 of its standard deviations and the covariance's trace within 10%,
// about twice the worst seen over 30 seeds (0.093 and 4.7%; Monte Carlo error carried through the
// resamples, not one step's standard error). Further back the paths collapse: the distinct states
// never grow going back, and eight steps back fewer than a tenth of the paths are distinct (650 to
// 750 over those seeds).
TEST(Smoothing, ParticleSmootherIsNearTheKalmanSmootherAtShortLags)
{
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    auto exact = GaussianHistory<State>{};
    exact.smooth(runForward(filter, exact));
    ParticleRun const run = runParticles(7, 20000);
    EXPECT_GT(run.resampled, 2);
    ASSERT_EQ(run.history.size(), stepCount);

    auto expected = exact.begin();
    std::size_t previous = 0;
    int k = 0;
    for (auto const & step : run.history)
    {
        std::size_t const distinct = distinctStates(step.smoothed);
        EXPECT_GE(distinct, previous) << "step " << k;
        previous = distinct;
        if (k >= stepCount - 3)
        {
            auto const moments = step.smoothed.moments();
            ASSERT_TRUE(moments);
            auto const & smoothed = expected->smoothed;
            Vector4 const error = (moments->mean() - smoothed.mean()).array().abs()
                                / smoothed.covarianceLower().diagonal().array().sqrt();
            EXPECT_LT(error.maxCoeff(), 0.2) << "step " << k;
            EXPECT_NEAR(moments->covarianceLower().trace() / smoothed.covarianceLower().trace(), 1.0, 0.1)
                << "step " << k;
        }
        ++expected;
        ++k;
    }
    EXPECT_LT(distinctStates(run.history.front().smoothed), std::size_t(2000));
}

// A history pushed before each auxiliary step [particle-steps] takes the resample that the step runs
// through the filter's held upkeep as the one resample between two records: over the fully adapted
// auxiliary step of runForward()'s fixes, resampled when the effective sample size falls below half,
// the smoothed sets one to three steps back have the Kalman smoother's moments within the tolerances
// of ParticleSmootherIsNearTheKalmanSmootherAtShortLags.
TEST(Smoothing, ParticleSmootherOverAuxiliaryStepsIsNearTheKalmanSmoother)
{
    auto kalman = KalmanFilter{makeModel(), makeInitial()};
    auto exact = GaussianHistory<State>{};
    exact.smooth(runForward(kalman, exact));
    auto rng = std::mt19937_64{7};
    auto resampling = std::mt19937_64{8};
    auto const initial = makeInitial();
    auto filter = ParticleFilter{
        makeModel(),
        ParticleSet<State>{State{}, Emrys::drawSamples(initial.toDensity().value(), 20000, rng)},
        upkeep::whenEss(std::less{}, 0.5, upkeep::resample(resampling))
    };
    auto history = ParticleHistory<State>{};
    ASSERT_TRUE(filter.update(makeFix(fixAt(0))).has_value());
    for (int k = 1; k <= stepCount; ++k)
    {
        history.push(filter.state());
        ASSERT_TRUE(filter.auxiliaryStep(timeStep, makeFix(fixAt(k)), rng).has_value());
    }
    EXPECT_GT(filter.state().resampleCount(), 2);
    history.smooth(filter.state());
    ASSERT_EQ(history.size(), stepCount);

    auto expected = exact.begin();
    int k = 0;
    for (auto const & step : history)
    {
        if (k >= stepCount - 3)
        {
            auto const moments = step.smoothed.moments();
            ASSERT_TRUE(moments);
            auto const & smoothed = expected->smoothed;
            Vector4 const error = (moments->mean() - smoothed.mean()).array().abs()
                                / smoothed.covarianceLower().diagonal().array().sqrt();
            EXPECT_LT(error.maxCoeff(), 0.2) << "step " << k;
            EXPECT_NEAR(moments->covarianceLower().trace() / smoothed.covarianceLower().trace(), 1.0, 0.1)
                << "step " << k;
        }
        ++expected;
        ++k;
    }
}

namespace
{

// The log-density of the affine step x_{k+1} = F x_k + w, w ~ N(0, Q), up to a constant, by hand.
struct AffineTransition
{
    Matrix4 f = transitionMatrix();
    Eigen::LLT<Matrix4> noise{
        Emrys::FixedStepModel{makeModel(), State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise()
    };

    template <typename From, typename To>
    double
    operator()(Eigen::MatrixBase<From> const & from, Eigen::MatrixBase<To> const & to) const
    {
        Vector4 const residual = to - f * from;
        return -0.5 * noise.matrixL().solve(residual).squaredNorm();
    }
};

// The record of one particle run smoothed two ways: by ancestor tracing and by backward simulation.
struct SmoothedTwice
{
    ParticleHistory<State> traced;
    ParticleHistory<State> simulated;
};

// Runs the particle filter of runParticles() and smooths its record by ancestor tracing and by
// backward simulation with draws trajectories.
SmoothedTwice
backwardSimulated(unsigned seed, Eigen::Index count, Eigen::Index draws)
{
    auto rng = std::mt19937_64{seed};
    auto const initial = makeInitial();
    auto filter = ParticleFilter{
        makeModel(),
        ParticleSet<State>{State{}, Emrys::drawSamples(initial.toDensity().value(), count, rng)}
    };
    auto const resampling = upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng));
    auto history = ParticleHistory<State>{};
    static_cast<void>(filter.update(makeFix(fixAt(0))));
    static_cast<void>(resampling(filter.state()));
    for (int k = 1; k <= stepCount; ++k)
    {
        history.push(filter.state());
        filter.propagate(timeStep, rng);
        static_cast<void>(filter.update(makeFix(fixAt(k))));
        static_cast<void>(resampling(filter.state()));
    }
    auto traced = history;
    traced.smooth(filter.state());
    history.smoothByBackwardSimulation(rng, filter.state(), draws, AffineTransition{});
    return {std::move(traced), std::move(history)};
}

// The largest error of a smoothed set's mean from the Kalman smoother's, in its standard
// deviations, and the ratio of their covariances' traces.
std::pair<double, double>
errorFrom(ParticleSet<State> const & particles, GaussianParams<State> const & smoothed)
{
    auto const moments = particles.moments();
    EXPECT_TRUE(moments);
    Vector4 const error =
        (moments->mean() - smoothed.mean()).array().abs() / smoothed.covarianceLower().diagonal().array().sqrt();
    return {error.maxCoeff(), moments->covarianceLower().trace() / smoothed.covarianceLower().trace()};
}

}  // namespace

// Backward simulation over three particles on a line in two recorded steps and a latest set, each
// with weights of its own, draws the pair of indices at the two steps with the probability that
// enumeration over the latest index gives (Särkkä 2013, Algorithm 11.2):
// P(i0, i1) = sum_i2 w2(i2) P(i1 | i2) P(i0 | i1), with P(i | j) proportional to w(i) p(x_j | x_i).
// 40,000 trajectories put each frequency within 0.01 of it, four times the largest standard error.
TEST(Smoothing, BackwardSimulationDrawsByTheBackwardWeights)
{
    using Row3 = Eigen::Matrix<double, 1, 3>;
    auto const makeSet = [](Row3 const & states, Eigen::Array3d const & weights) {
        auto set = ParticleSet<Line>{Line{}, states};
        set.setLogWeights(weights.log());
        return set;
    };
    auto const sets = std::array<ParticleSet<Line>, 3>{
        makeSet(Row3{0.0, 0.5, 1.5}, Eigen::Array3d{0.5, 0.3, 0.2}),
        makeSet(Row3{1.0, 1.4, 2.2}, Eigen::Array3d{0.2, 0.5, 0.3}),
        makeSet(Row3{2.1, 2.5, 3.0}, Eigen::Array3d{0.6, 0.3, 0.1})
    };
    auto const logTransition = [](auto const & from, auto const & to) {
        double const r = to(0) - from(0) - 1.0;
        return -0.5 * r * r / 0.25;
    };
    auto history = ParticleHistory<Line>{};
    history.push(sets[0]);
    history.push(sets[1]);
    auto rng = std::mt19937_64{3};
    Eigen::Index const draws = 40000;
    history.smoothByBackwardSimulation(rng, sets[2], draws, logTransition);

    // P(i | j) at step k, the backward weights toward particle j of step k + 1.
    auto const backward = [&](std::size_t k, Eigen::Index i, Eigen::Index j) {
        double total = 0;
        double chosen = 0;
        for (Eigen::Index m = 0; m < 3; ++m)
        {
            double const w = std::exp(sets[k].logWeights()(m) + logTransition(sets[k].state(m), sets[k + 1].state(j)));
            total += w;
            chosen += m == i ? w : 0.0;
        }
        return chosen / total;
    };
    auto exact = Eigen::Matrix3d{Eigen::Matrix3d::Zero()};
    for (Eigen::Index i2 = 0; i2 < 3; ++i2)
    {
        for (Eigen::Index i1 = 0; i1 < 3; ++i1)
        {
            for (Eigen::Index i0 = 0; i0 < 3; ++i0)
            {
                exact(i0, i1) += std::exp(sets[2].logWeights()(i2)) * backward(1, i1, i2) * backward(0, i0, i1);
            }
        }
    }
    auto const indexOf = [](ParticleSet<Line> const & set, double x) {
        for (Eigen::Index i = 0; i < set.size(); ++i)
        {
            if (set.state(i)(0) == x)
            {
                return i;
            }
        }
        return Eigen::Index(-1);
    };
    auto frequency = Eigen::Matrix3d{Eigen::Matrix3d::Zero()};
    ParticleSet<Line> const & first = history.front().smoothed;
    ParticleSet<Line> const & second = history.back().smoothed;
    ASSERT_EQ(first.size(), draws);
    for (Eigen::Index s = 0; s < draws; ++s)
    {
        Eigen::Index const i0 = indexOf(sets[0], first.state(s)(0));
        Eigen::Index const i1 = indexOf(sets[1], second.state(s)(0));
        ASSERT_TRUE(i0 >= 0 && i1 >= 0);
        frequency(i0, i1) += 1.0 / double(draws);
    }
    EXPECT_NEAR(exact.sum(), 1.0, 1e-12);
    EXPECT_LT((frequency - exact).cwiseAbs().maxCoeff(), 0.01) << "exact\n" << exact << "\nfrequency\n" << frequency;
    EXPECT_TRUE((first.logWeights() == first.logWeights()(0)).all());
}

// Backward simulation on the affine problem of runForward(), with the transition density by hand:
// with 2000 particles and 1000 trajectories every step's smoothed set is near the Kalman
// smoother's moments, each mean within 0.4 of its standard deviations and the covariance's trace
// within 30%, eight steps back too, the bound the filter's own Monte Carlo error at this count
// allows (0.27 seen at seed 7, where ancestor tracing at 20,000 particles stays within 0.1). Eight
// steps back it draws from more distinct particles than ancestor tracing of the same record keeps.
// With 150 particles and 75 trajectories the error summed over the steps is larger: the moments
// approach the smoother's as the counts grow.
TEST(Smoothing, BackwardSimulationApproachesTheKalmanSmootherAsTheCountsGrow)
{
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    auto exact = GaussianHistory<State>{};
    exact.smooth(runForward(filter, exact));
    auto const totalError = [&](ParticleHistory<State> const & history, bool check) {
        double total = 0;
        auto expected = exact.begin();
        int k = 0;
        for (auto const & step : history)
        {
            auto const [error, traceRatio] = errorFrom(step.smoothed, expected->smoothed);
            total += error;
            if (check)
            {
                EXPECT_LT(error, 0.4) << "step " << k;
                EXPECT_NEAR(traceRatio, 1.0, 0.3) << "step " << k;
            }
            ++expected;
            ++k;
        }
        return total;
    };
    SmoothedTwice const many = backwardSimulated(7, 2000, 1000);
    ASSERT_EQ(many.simulated.size(), stepCount);
    EXPECT_EQ(many.simulated.front().smoothed.size(), 1000);
    EXPECT_GT(distinctStates(many.simulated.front().smoothed), distinctStates(many.traced.front().smoothed));
    double const manyError = totalError(many.simulated, true);
    double const fewError = totalError(backwardSimulated(7, 150, 75).simulated, false);
    EXPECT_GT(fewError, manyError);
}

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

using Emrys::ArrivalInterval;
using Emrys::CategoricalHistory;
using Emrys::EmissionTable;
using Emrys::Finite;
using Emrys::HiddenMarkovFilter;

using Hidden = Finite<3>;
using Seen = Finite<2>;

Eigen::Matrix3d const hiddenTransitions{{0.8, 0.15, 0.05}, {0.1, 0.6, 0.3}, {0.25, 0.25, 0.5}};
Eigen::Matrix<double, 3, 2> const hiddenEmissions{{0.9, 0.1}, {0.4, 0.6}, {0.15, 0.85}};
Eigen::Vector3d const hiddenInitial{0.5, 0.3, 0.2};

// The observations at each of five steps: one at most steps, two at step 2, and none at step 3, so
// that the history records propagations with any number of updates between them.
std::array<std::vector<Eigen::Index>, 5> const hiddenObservations{{{0}, {1}, {1, 0}, {}, {1}}};

// The joint probability of the values x and the observations, the product of the initial
// probability, the transitions, and every observation's emission probability.
double
hiddenJoint(std::array<Eigen::Index, 5> const & x)
{
    double p = hiddenInitial(x[0]);
    for (std::size_t k = 0; k < 5; ++k)
    {
        if (k > 0)
        {
            p *= hiddenTransitions(x[k - 1], x[k]);
        }
        for (Eigen::Index const z : hiddenObservations[k])
        {
            p *= hiddenEmissions(x[k], z);
        }
    }
    return p;
}

// Every sequence of five values in Hidden, the first varying slowest.
std::vector<std::array<Eigen::Index, 5>>
everyHiddenSequence()
{
    auto sequences = std::vector<std::array<Eigen::Index, 5>>{};
    for (int code = 0; code < 243; ++code)
    {
        auto x = std::array<Eigen::Index, 5>{};
        int rest = code;
        for (std::size_t k = 5; k > 0; --k)
        {
            x[k - 1] = rest % 3;
            rest /= 3;
        }
        sequences.push_back(x);
    }
    return sequences;
}

}  // namespace

// Over the five steps, the forward pass, the smoother, the pairwise transition posteriors, and
// Viterbi all match brute-force enumeration of the 243 value sequences: the log-evidence is the
// log of the total joint probability, each smoothed distribution is a marginal of the normalized
// joint, each transition posterior a pairwise marginal, and the most probable sequence is the
// joint's argmax with its normalized probability. The tolerances are rounding over a few dozen
// products and sums.
TEST(Smoothing, HiddenMarkovSmootherMatchesEnumeration)
{
    auto const hiddenChain = MarkovChain<Hidden>::create(hiddenTransitions).value();
    auto const table = EmissionTable<Hidden, Seen>::create(hiddenEmissions).value();
    auto filter = HiddenMarkovFilter{hiddenChain, CategoricalParams<Hidden>::fromWeights(Hidden{}, hiddenInitial)};
    auto history = CategoricalHistory<Hidden>{};
    for (std::size_t k = 0; k < 5; ++k)
    {
        if (k > 0)
        {
            history.push(filter.propagateJoint());
        }
        for (Eigen::Index const z : hiddenObservations[k])
        {
            ASSERT_TRUE(filter.update(table.observe(z)));
        }
    }
    history.smooth(filter.state());
    auto const path = mostProbableSequence(history, filter.state());

    double total = 0;
    double best = 0;
    auto argmax = std::array<Eigen::Index, 5>{};
    auto marginals = std::array<Eigen::Vector3d, 5>{};
    marginals.fill(Eigen::Vector3d::Zero());
    auto pairs = std::array<Eigen::Matrix3d, 4>{};
    pairs.fill(Eigen::Matrix3d::Zero());
    for (auto const & x : everyHiddenSequence())
    {
        double const p = hiddenJoint(x);
        total += p;
        if (p > best)
        {
            best = p;
            argmax = x;
        }
        for (std::size_t k = 0; k < 5; ++k)
        {
            marginals[k](x[k]) += p;
            if (k < 4)
            {
                pairs[k](x[k], x[k + 1]) += p;
            }
        }
    }

    EXPECT_NEAR(filter.logEvidence(), std::log(total), 1e-13);
    ASSERT_EQ(history.size(), 4);
    std::size_t k = 0;
    for (auto step = history.begin(); step != history.end(); ++step, ++k)
    {
        EXPECT_TRUE(step->smoothed.logWeights().exp().matrix().isApprox(marginals[k] / total, 1e-13)) << "step " << k;
        auto const & next = std::next(step) == history.end() ? filter.state() : std::next(step)->smoothed;
        EXPECT_TRUE(transitionPosterior(step->joint, next).isApprox(pairs[k] / total, 1e-13)) << "step " << k;
    }
    EXPECT_TRUE(filter.state().toDensity().value().probabilities().matrix().isApprox(marginals[4] / total, 1e-13));

    ASSERT_EQ(path.values.size(), 5U);
    for (std::size_t s = 0; s < 5; ++s)
    {
        EXPECT_EQ(path.values[s], argmax[s]) << "step " << s;
    }
    EXPECT_NEAR(path.logProbability, std::log(best / total), 1e-13);
}

// With an identity emission table every value is observed, so the smoothed distributions are
// certain of the true values, Viterbi returns them, and their sequence has probability one.
TEST(Smoothing, HiddenMarkovSmootherWithIdentityEmissionsIsCertain)
{
    using Space = Finite<4>;
    auto const fourChain = MarkovChain<Space>::persistent(0.6);
    auto const identity = EmissionTable<Space, Space>::create(Eigen::Matrix4d::Identity()).value();
    auto filter = HiddenMarkovFilter{fourChain};
    auto history = CategoricalHistory<Space>{};
    auto const truth = std::array<Eigen::Index, 8>{0, 0, 2, 2, 2, 1, 3, 3};
    for (std::size_t k = 0; k < truth.size(); ++k)
    {
        if (k > 0)
        {
            history.push(filter.propagateJoint());
        }
        ASSERT_TRUE(filter.update(identity.observe(truth[k])));
    }
    history.smooth(filter.state());
    std::size_t k = 0;
    for (auto const & step : history)
    {
        EXPECT_DOUBLE_EQ(step.smoothed.toDensity().value().probability(truth[k++]), 1.0);
    }
    auto const path = mostProbableSequence(history, filter.state());
    ASSERT_EQ(path.values.size(), truth.size());
    for (std::size_t s = 0; s < truth.size(); ++s)
    {
        EXPECT_EQ(path.values[s], truth[s]);
    }
    EXPECT_NEAR(path.logProbability, 0.0, 1e-15);
}

// A value the chain never enters, and which the run doesn't start in, has probability zero at every
// step, smoothed too, and the Viterbi path never passes through it.
TEST(Smoothing, AValueNeverEnteredIsNeverOnThePath)
{
    auto const closed = Eigen::Matrix3d{{0.7, 0.3, 0.0}, {0.4, 0.6, 0.0}, {0.5, 0.5, 0.0}};
    auto const table = EmissionTable<Hidden, Seen>::create(hiddenEmissions).value();
    auto filter = HiddenMarkovFilter{
        MarkovChain<Hidden>::create(closed).value(),
        CategoricalParams<Hidden>::fromWeights(Hidden{}, Eigen::Vector3d{0.5, 0.5, 0.0})
    };
    auto history = CategoricalHistory<Hidden>{};
    auto const observations = std::array<Eigen::Index, 4>{1, 1, 0, 1};
    for (std::size_t k = 0; k < observations.size(); ++k)
    {
        if (k > 0)
        {
            history.push(filter.propagateJoint());
        }
        ASSERT_TRUE(filter.update(table.observe(observations[k])));
    }
    history.smooth(filter.state());
    for (auto const & step : history)
    {
        EXPECT_EQ(step.smoothed.toDensity().value().probability(2), 0.0);
    }
    auto const path = mostProbableSequence(history, filter.state());
    ASSERT_EQ(path.values.size(), observations.size());
    for (Eigen::Index const value : path.values)
    {
        EXPECT_NE(value, 2);
    }
    EXPECT_TRUE(std::isfinite(path.logProbability));
}

// A three-step fixed-lag window ends with the same steps as an unbounded history over the same
// run, smoothed the same, so their estimates are bit-identical: the window's backward pass starts
// from the same filtered state and reads the same joints. Its Viterbi path over the window is the
// most probable one of those values alone, with the earlier ones summed out, so it need not be the
// tail of the full path; the test checks only that it has the window's length.
TEST(Smoothing, HiddenMarkovFixedLagMatchesFixedIntervalOverTheWindow)
{
    auto const hiddenChain = MarkovChain<Hidden>::create(hiddenTransitions).value();
    auto const table = EmissionTable<Hidden, Seen>::create(hiddenEmissions).value();
    auto filter = HiddenMarkovFilter{hiddenChain, CategoricalParams<Hidden>::fromWeights(Hidden{}, hiddenInitial)};
    auto full = CategoricalHistory<Hidden>{};
    auto window = CategoricalHistory<Hidden>{Lag{3}};
    auto const observations = std::array<Eigen::Index, 10>{0, 1, 1, 0, 0, 1, 0, 1, 1, 1};
    for (std::size_t k = 0; k < observations.size(); ++k)
    {
        if (k > 0)
        {
            auto joint = filter.propagateJoint();
            full.push(joint);
            window.push(std::move(joint));
        }
        ASSERT_TRUE(filter.update(table.observe(observations[k])));
    }
    full.smooth(filter.state());
    window.smooth(filter.state());
    ASSERT_EQ(window.size(), 3);
    auto fullStep = std::prev(full.end(), 3);
    for (auto const & step : window)
    {
        EXPECT_TRUE((step.smoothed.logWeights() == fullStep->smoothed.logWeights()).all());
        ++fullStep;
    }
    EXPECT_EQ(mostProbableSequence(window, filter.state()).values.size(), 4U);
}

namespace
{

// The backward step over one joint written by hand, with a value that the filtered distribution
// gives e^far, for a far below the logarithm of the scalar's smallest normal number. The filter's
// own propagation can't make such a joint: it exponentiates its weights about the largest, which
// gives that value none.
template <typename Scalar>
void
expectTheBackwardStepKeepsAnImprobableValue(Scalar far, Scalar tolerance)
{
    using Pair = Finite<2>;
    using Array2 = Eigen::Array<Scalar, 2, 1>;
    using Matrix2 = Eigen::Matrix<Scalar, 2, 2>;
    using Joint = Emrys::CategoricalPropagatedJoint<Pair, Scalar>;
    auto const categorical = [](Scalar first, Scalar second) {
        return CategoricalParams<Pair, Scalar>{Pair{}, Array2{first, second}};
    };
    Scalar const logHalf = std::log(Scalar(0.5));

    // Value 0 at the start has e^far and moves to either value; value 1 moves to value 0 alone. The
    // propagation K^T f is 1 and 0.5 e^far, and the smoothed distribution at the end is 0.5 and 0.5,
    // so value 1 at the end, which only value 0 reaches, is as likely as value 0. With every term
    // in logs, xi_01 = f_0 K_01 s_1 / p_1 = 0.5, xi_10 = f_1 K_10 s_0 / p_0 = 0.5, xi_00 =
    // 0.25 e^far, and xi_11 = 0: the smoothed distribution at the start is 0.5 and 0.5. Dividing
    // every ratio s_j / p_j by the largest, e^-far, left value 1's row with nothing.
    auto const reached = Joint{
        categorical(far, Scalar(0)),
        categorical(Scalar(0), logHalf + far),
        Matrix2{{Scalar(0.5), Scalar(0.5)}, {Scalar(1), Scalar(0)}}
    };
    auto const even = categorical(logHalf, logHalf);
    auto const smoothed = Emrys::smoothStep(reached, even);
    EXPECT_NEAR(smoothed.logWeights()(0), logHalf, tolerance);
    EXPECT_NEAR(smoothed.logWeights()(1), logHalf, tolerance);
    Matrix2 const posterior = Emrys::transitionPosterior(reached, even);
    EXPECT_TRUE(posterior.isApprox(Matrix2{{Scalar(0), Scalar(0.5)}, {Scalar(0.5), Scalar(0)}}, tolerance));

    // A value improbable at both ends of the step: value 1 has e^far at the start and stays with
    // probability 0.7, the propagation gives it 0.7 e^far, and an update leaves it 0.7 e^(far - 5).
    // Its smoothed probability at the start is f_1 (K_10 s_0 / p_0 + K_11 s_1 / p_1) =
    // e^far (0.3 + 0.7 e^-5), which no probability in the scalar holds and its logarithm does.
    Scalar const logStay = std::log(Scalar(0.7));
    auto const stayed = Joint{
        categorical(Scalar(0), far),
        categorical(Scalar(0), logStay + far),
        Matrix2{{Scalar(1), Scalar(0)}, {Scalar(0.3), Scalar(0.7)}}
    };
    auto const unlikely = categorical(Scalar(0), logStay + far - Scalar(5));
    auto const improbable = Emrys::smoothStep(stayed, unlikely);
    EXPECT_NEAR(improbable.logWeights()(0), Scalar(0), tolerance);
    EXPECT_NEAR(
        improbable.logWeights()(1),
        far + std::log(Scalar(0.3) + Scalar(0.7) * std::exp(Scalar(-5))),
        -far * tolerance
    );
    Matrix2 const certain = Emrys::transitionPosterior(stayed, unlikely);
    EXPECT_TRUE(certain.isApprox(Matrix2{{Scalar(1), Scalar(0)}, {Scalar(0), Scalar(0)}}, tolerance));
}

}  // namespace

// smoothStep() and transitionPosterior() keep a value improbable beyond the scalar's range, in
// double at e^-900 and in float at e^-100, where they once returned a smoothed distribution of 1
// and 0 for one of 0.5 and 0.5, and a transition posterior of NaN. The expected values are worked
// out by hand in the function's comments; the tolerance is rounding over a few terms.
TEST(Smoothing, HiddenMarkovBackwardStepKeepsAValueImprobableBeyondTheScalarsRange)
{
    expectTheBackwardStepKeepsAnImprobableValue<double>(-900.0, 1e-13);
    expectTheBackwardStepKeepsAnImprobableValue<float>(-100.0f, 1e-5f);
}

// Ties go to the lowest value, as mostProbableSequence() documents, in each of its two maximizations.
// Over one step with uniform transitions: with equal filtered weights at the start, the values at the
// end tie over their predecessors, and the best predecessor is value 0; with unequal ones at the
// start and equal ones at the end, the final values tie and the sequence ends at value 0. The
// log-probability of each is worked out by hand.
TEST(Smoothing, MostProbableSequenceBreaksTiesToTheLowestValue)
{
    using Pair = Finite<2>;
    using Joint = Emrys::CategoricalPropagatedJoint<Pair, double>;
    auto const categorical = [](double first, double second) {
        return CategoricalParams<Pair>::fromWeights(Pair{}, Eigen::Array2d{first, second});
    };
    auto const uniform = Eigen::Matrix2d{{0.5, 0.5}, {0.5, 0.5}};

    // The predecessors tie, the final values do not: the posterior of the end is 0.8 and 0.2.
    auto inner = CategoricalHistory<Pair>{};
    inner.push(Joint{categorical(0.5, 0.5), categorical(0.5, 0.5), uniform});
    auto const first = mostProbableSequence(inner, categorical(0.8, 0.2));
    ASSERT_EQ(first.values.size(), 2U);
    EXPECT_EQ(first.values[0], 0);
    EXPECT_EQ(first.values[1], 0);
    EXPECT_NEAR(first.logProbability, std::log(0.5 * 0.5 * (0.8 / 0.5)), 1e-14);

    // The final values tie, the predecessors do not: the start is 0.75 and 0.25.
    auto final = CategoricalHistory<Pair>{};
    final.push(Joint{categorical(0.75, 0.25), categorical(0.5, 0.5), uniform});
    auto const second = mostProbableSequence(final, categorical(0.5, 0.5));
    ASSERT_EQ(second.values.size(), 2U);
    EXPECT_EQ(second.values[0], 0);
    EXPECT_EQ(second.values[1], 0);
    EXPECT_NEAR(second.logProbability, std::log(0.75 * 0.5), 1e-14);
}

namespace
{

// A linear-Gaussian record x' = F x + w, z = x + v run in plain Eigen, recording what a history
// records at each propagation.
template <typename Scalar>
struct PlainChain
{
    using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;

    std::vector<Vector> filteredMean;
    std::vector<Matrix> filteredCov;
    std::vector<Vector> propagatedMean;
    std::vector<Matrix> propagatedCov;
    std::vector<Matrix> cross;
    Vector latestMean;
    Matrix latestCov;
};

// Runs the record over \a steps propagations, with a fix of every coordinate before each.
template <typename Scalar>
PlainChain<Scalar>
runPlainChain(
    typename PlainChain<Scalar>::Matrix const & F,
    typename PlainChain<Scalar>::Matrix const & Q,
    typename PlainChain<Scalar>::Matrix const & Rn,
    typename PlainChain<Scalar>::Vector m,
    typename PlainChain<Scalar>::Matrix P,
    int steps
)
{
    using Vector = typename PlainChain<Scalar>::Vector;
    using Matrix = typename PlainChain<Scalar>::Matrix;
    Eigen::Index const n = m.size();
    auto const update = [&](int k) {
        Vector z{n};
        for (Eigen::Index i = 0; i < n; ++i)
        {
            z(i) = Scalar(std::sin(0.7 * k + double(i)));
        }
        Matrix const gain = P * (P + Rn).inverse();
        m += gain * (z - m);
        P = ((Matrix::Identity(n, n) - gain) * P).eval();
        P = (Scalar(0.5) * (P + P.transpose())).eval();
    };
    auto record = PlainChain<Scalar>{};
    update(0);
    for (int k = 1; k <= steps; ++k)
    {
        record.filteredMean.push_back(m);
        record.filteredCov.push_back(P);
        record.cross.push_back(P * F.transpose());
        m = (F * m).eval();
        P = (F * P * F.transpose() + Q).eval();
        record.propagatedMean.push_back(m);
        record.propagatedCov.push_back(P);
        update(k);
    }
    record.latestMean = m;
    record.latestCov = P;
    return record;
}

template <typename A, typename B, typename Scalar>
void
expectNear(A const & actual, B const & expected, Scalar tolerance)
{
    EXPECT_LE((actual - expected).norm(), tolerance * (Scalar(1) + expected.norm())) << "actual\n"
                                                                                     << actual << "\nexpected\n"
                                                                                     << expected;
}

// A GaussianHistory over Space and Scalar, over the record given by the matrices, against the
// Rauch-Tung-Striebel recursion in plain Eigen with a pseudo-inverse of each propagated covariance:
// every step of the fixed-interval pass, the window of a fixed lag of three, and the one step of a
// lag of one, which holds the newest step and smooths to the fixed-interval pass's last. Before
// smooth() a step's smoothed Gaussian is the filtered one, also in a node that a full window
// recycled after a smooth(); and smooth() of an empty history does nothing.
template <typename Space, typename Scalar>
void
expectGaussianHistoryMatchesPlainSmoother(
    typename PlainChain<Scalar>::Matrix const & F,
    typename PlainChain<Scalar>::Matrix const & Q,
    typename PlainChain<Scalar>::Matrix const & Rn,
    typename PlainChain<Scalar>::Vector const & m0,
    typename PlainChain<Scalar>::Matrix const & P0,
    Scalar tolerance
)
{
    using Params = GaussianParams<Space, Scalar>;
    using Joint = PropagatedJoint<Space, Scalar>;
    using Vector = typename PlainChain<Scalar>::Vector;
    using Matrix = typename PlainChain<Scalar>::Matrix;
    constexpr int steps = 6;
    auto const record = runPlainChain<Scalar>(F, Q, Rn, m0, P0, steps);
    auto const joint = [&](int k) {
        auto const i = std::size_t(k);
        return Joint{
            Params{Space{}, record.filteredMean[i], record.filteredCov[i]},
            Params{Space{}, record.propagatedMean[i], record.propagatedCov[i]},
            typename Joint::MatrixType{record.cross[i]}
        };
    };

    std::vector<Vector> mean(steps);
    std::vector<Matrix> cov(steps);
    Vector nextMean = record.latestMean;
    Matrix nextCov = record.latestCov;
    for (int k = steps - 1; k >= 0; --k)
    {
        auto const i = std::size_t(k);
        Matrix const gain = record.cross[i] * record.propagatedCov[i].completeOrthogonalDecomposition().pseudoInverse();
        mean[i] = record.filteredMean[i] + gain * (nextMean - record.propagatedMean[i]);
        cov[i] = record.filteredCov[i] + gain * (nextCov - record.propagatedCov[i]) * gain.transpose();
        nextMean = mean[i];
        nextCov = cov[i];
    }

    auto const latest = Params{Space{}, record.latestMean, record.latestCov};
    auto full = GaussianHistory<Space, Scalar>{};
    auto window = GaussianHistory<Space, Scalar>{Lag{3}};
    auto single = GaussianHistory<Space, Scalar>{Lag{1}};
    for (int k = 0; k < steps; ++k)
    {
        full.push(joint(k));
        window.push(joint(k));
        single.push(joint(k));
    }
    // Before smooth(), each step's smoothed Gaussian is its filtered one.
    for (auto const & step : window)
    {
        EXPECT_TRUE(step.smoothed.mean() == step.joint.filtered.mean());
        EXPECT_TRUE(step.smoothed.covarianceLower() == step.joint.filtered.covarianceLower());
    }
    full.smooth(latest);
    window.smooth(latest);
    single.smooth(latest);

    auto const expectStep = [&](auto const & step, int k) {
        expectNear(Vector{step.smoothed.mean()}, mean[std::size_t(k)], tolerance);
        Matrix const lower = step.smoothed.covarianceLower().template triangularView<Eigen::Lower>();
        Matrix const symmetric = lower.template selfadjointView<Eigen::Lower>();
        expectNear(symmetric, cov[std::size_t(k)], tolerance);
        EXPECT_TRUE(step.smoothed.mean().allFinite());
    };
    ASSERT_EQ(full.size(), steps);
    int k = 0;
    for (auto const & step : full)
    {
        expectStep(step, k++);
    }
    ASSERT_EQ(window.size(), 3);
    k = steps - 3;
    for (auto const & step : window)
    {
        expectStep(step, k++);
    }
    ASSERT_EQ(single.size(), 1);
    expectStep(single.front(), steps - 1);

    // A full window reuses its oldest node, and the step in it is its filtered Gaussian again.
    window.push(joint(0));
    EXPECT_TRUE(window.back().smoothed.mean() == window.back().joint.filtered.mean());
    EXPECT_TRUE(window.back().smoothed.covarianceLower() == window.back().joint.filtered.covarianceLower());
    single.push(joint(0));
    ASSERT_EQ(single.size(), 1);
    EXPECT_TRUE(single.front().smoothed.mean() == single.front().joint.filtered.mean());

    auto empty = GaussianHistory<Space, Scalar>{};
    empty.smooth(latest);
    EXPECT_TRUE(empty.empty());
}

template <typename Space_, typename Scalar_>
struct HistoryAxis
{
    using Space = Space_;
    using Scalar = Scalar_;
};

template <typename Axis>
class GaussianHistoryAxes : public ::testing::Test
{};

// Each axis once: the size kinds in double, and float on the fixed size.
using HistoryAxes = ::testing::Types<
    HistoryAxis<Linear<3>, double>,
    HistoryAxis<Linear<Eigen::Dynamic>, double>,
    HistoryAxis<Linear<Eigen::Dynamic, 4>, double>,
    HistoryAxis<Linear<3>, float>>;
TYPED_TEST_SUITE(GaussianHistoryAxes, HistoryAxes);

}  // namespace

// The history and the backward step on a fixed, a dynamic, and a bounded linear space, and in float:
// each space's smoothed Gaussians match the plain recursion.
TYPED_TEST(GaussianHistoryAxes, MatchPlainEigenSmoothing)
{
    using Scalar = typename TypeParam::Scalar;
    using Matrix = typename PlainChain<Scalar>::Matrix;
    using Vector = typename PlainChain<Scalar>::Vector;
    Matrix F = Matrix::Identity(3, 3);
    F(0, 1) = Scalar(0.5);
    F(1, 2) = Scalar(0.25);
    Matrix const Q = Scalar(0.05) * Matrix::Identity(3, 3);
    Matrix const Rn = Scalar(0.2) * Matrix::Identity(3, 3);
    Vector const m0 = Vector::LinSpaced(3, Scalar(-1), Scalar(1));
    Matrix const P0 = Scalar(2) * Matrix::Identity(3, 3);
    expectGaussianHistoryMatchesPlainSmoother<typename TypeParam::Space, Scalar>(
        F,
        Q,
        Rn,
        m0,
        P0,
        std::is_same_v<Scalar, float> ? Scalar(2e-3) : Scalar(1e-11)
    );
}

// A propagation whose covariance is singular: the second coordinate has no prior variance and no process
// noise, so the propagated covariance is diag(p, 0). The history's gain, from an LDLT that leaves the zero
// pivot out, is the pseudo-inverse's answer here, and the smoothed Gaussians are finite and match the
// plain recursion with the pseudo-inverse; the second coordinate keeps its prior mean and no variance.
TEST(Smoothing, GaussianSmootherToleratesASemidefinitePropagation)
{
    using Matrix = PlainChain<double>::Matrix;
    Matrix F = Matrix::Identity(2, 2);
    F(0, 1) = 0.5;
    Matrix Q = Matrix::Zero(2, 2);
    Q(0, 0) = 0.1;
    Matrix P0 = Matrix::Zero(2, 2);
    P0(0, 0) = 1.0;
    Matrix const Rn = Matrix::Identity(2, 2);
    expectGaussianHistoryMatchesPlainSmoother<Linear<2>, double>(F, Q, Rn, Eigen::Vector2d{0.5, 2.0}, P0, 1e-11);
}

// A window of one step, Lag{1}, holds the newest step, and its smoothed distribution is the fixed-interval
// pass's last. Each full push() splices the list's only node onto itself and refills it, and the step in
// it is the filtered distribution until smooth() runs again. smooth() of an empty history does nothing.
TEST(Smoothing, HiddenMarkovWindowOfOneStepHoldsTheNewestStep)
{
    auto const hiddenChain = MarkovChain<Hidden>::create(hiddenTransitions).value();
    auto const table = EmissionTable<Hidden, Seen>::create(hiddenEmissions).value();
    auto filter = HiddenMarkovFilter{hiddenChain, CategoricalParams<Hidden>::fromWeights(Hidden{}, hiddenInitial)};
    auto full = CategoricalHistory<Hidden>{};
    auto single = CategoricalHistory<Hidden>{Lag{1}};
    auto const observations = std::array<Eigen::Index, 6>{0, 1, 1, 0, 0, 1};
    for (std::size_t k = 0; k < observations.size(); ++k)
    {
        if (k > 0)
        {
            auto joint = filter.propagateJoint();
            full.push(joint);
            single.push(std::move(joint));
            // Before smooth(), the newest step's smoothed distribution is its filtered one, in a node
            // that smooth() filled at an earlier step as in a new one.
            EXPECT_TRUE((single.back().smoothed.logWeights() == single.back().joint.filtered.logWeights()).all());
            EXPECT_EQ(single.size(), 1);
        }
        ASSERT_TRUE(filter.update(table.observe(observations[k])));
        if (k > 0)
        {
            single.smooth(filter.state());
        }
    }
    full.smooth(filter.state());
    single.smooth(filter.state());
    EXPECT_TRUE((single.back().smoothed.logWeights() == full.back().smoothed.logWeights()).all());
    EXPECT_TRUE((single.back().joint.filtered.logWeights() == full.back().joint.filtered.logWeights()).all());

    auto empty = CategoricalHistory<Hidden>{};
    empty.smooth(filter.state());
    EXPECT_TRUE(empty.empty());
    EXPECT_EQ(mostProbableSequence(empty, filter.state()).values.size(), 1U);
}

// transitionPosterior() of a step in which one value has no probability before or after it: the value's
// row and column are zero, the rest sums to one, and the row sums are smoothStep() and the column sums
// the smoothed distribution at the end. Its smoothed probability there is zero, which the ratios take as
// zero without reading the propagation's.
TEST(Smoothing, HiddenMarkovTransitionPosteriorOfAValueWithoutProbability)
{
    using Triple = Finite<3>;
    using Joint = Emrys::CategoricalPropagatedJoint<Triple, double>;
    auto const categorical = [](Eigen::Array3d const & weights) {
        return CategoricalParams<Triple>::fromWeights(Triple{}, weights);
    };
    auto const transitions = Eigen::Matrix3d{{0.5, 0.5, 0.0}, {0.25, 0.75, 0.0}, {0.3, 0.3, 0.4}};
    auto const filtered = Eigen::Array3d{0.5, 0.5, 0.0};
    Eigen::Array3d const propagated = (transitions.transpose() * filtered.matrix()).array();
    auto const joint = Joint{categorical(filtered), categorical(propagated), transitions};
    auto const next = categorical(Eigen::Array3d{0.2, 0.8, 0.0});

    auto const posterior = Emrys::transitionPosterior(joint, next);
    EXPECT_NEAR(posterior.sum(), 1.0, 1e-14);
    EXPECT_EQ(posterior.row(2).sum(), 0.0);
    EXPECT_EQ(posterior.col(2).sum(), 0.0);
    // xi_ij = f_i K_ij s_j / p_j with p = (0.375, 0.625, 0).
    EXPECT_NEAR(posterior(0, 0), 0.5 * 0.5 * 0.2 / 0.375, 1e-14);
    EXPECT_NEAR(posterior(1, 1), 0.5 * 0.75 * 0.8 / 0.625, 1e-14);
    auto const smoothed = Emrys::smoothStep(joint, next);
    Eigen::Array3d const rows = posterior.rowwise().sum().array();
    EXPECT_TRUE(rows.isApprox(smoothed.logWeights().exp(), 1e-13));
    Eigen::Array3d const columns = posterior.colwise().sum().transpose().array();
    EXPECT_TRUE(columns.isApprox(Eigen::Array3d{0.2, 0.8, 0.0}, 1e-13));
}

// transitionPosterior() over the sub-stochastic step of a Markov-modulated Poisson process, whose
// rows of the transitions sum to less than one: its entries still sum to one, its row sums are the
// smoothed distribution at the step's start and its column sums the one at its end, at every step.
TEST(Smoothing, ModulatedPoissonTransitionPosteriorsKeepTheirSums)
{
    struct Quiet
    {};

    struct Busy
    {};

    struct Regime : Emrys::Named<Quiet, Busy>
    {};

    auto const generator = Eigen::Matrix2d{{-0.4, 0.4}, {1.1, -1.1}};
    auto const rates = Eigen::Array2d{0.5, 6.0};
    auto const gaps = std::array<double, 5>{0.37, 1.12, 0.05, 2.4, 0.81};
    auto filter = HiddenMarkovFilter{
        ContinuousTimeMarkovChain<Regime>::create(generator).value(),
        CategoricalParams<Regime>::fromWeights(Regime{}, Eigen::Vector2d{0.7, 0.3})
    };
    auto history = CategoricalHistory<Regime>{};
    for (std::size_t k = 0; k < gaps.size(); ++k)
    {
        auto joint = filter.propagateJoint(gaps[k], ArrivalInterval<Regime>{rates, k + 1 < gaps.size()});
        ASSERT_TRUE(joint);
        EXPECT_GT(std::abs(joint->transitions.row(0).sum() - 1.0), 0.01);
        history.push(std::move(*joint));
    }
    history.smooth(filter.state());
    // Walk the steps back, each against the distribution after it.
    auto after = filter.state();
    for (auto step = history.end(); step != history.begin();)
    {
        --step;
        Eigen::Matrix2d const posterior = Emrys::transitionPosterior(step->joint, after);
        EXPECT_NEAR(posterior.sum(), 1.0, 1e-13);
        EXPECT_TRUE(
            Eigen::Vector2d{posterior.rowwise().sum()}.isApprox(step->smoothed.logWeights().exp().matrix(), 1e-12)
        );
        EXPECT_TRUE(
            Eigen::Vector2d{posterior.colwise().sum().transpose()}
                .isApprox(after.toDensity().value().probabilities().matrix(), 1e-12)
        );
        after = step->smoothed;
    }
}

namespace
{

// A resampler that picks the ancestors it is given, as many as the new set has.
struct ListedAncestors
{
    std::vector<Eigen::Index> indices;

    void
    operator()(std::span<double const> /*weights*/, std::span<Eigen::Index> ancestors, auto & /*rng*/) const
    {
        std::ranges::copy(indices, ancestors.begin());
    }
};

}  // namespace

// Particles that were not resampled since the newest record trace by the identity: the lineage starts as
// each latest particle's own index. Here the set is resampled once, before the second record, and
// propagated again after it with no resample before smooth(); the newest step is the latest particles'
// own states one propagation back, and the first is traced through the second's parents. With no
// resample at all, every step is the latest particles' own history. Before smooth() each step's smoothed
// set is its recorded one, also in the node a window of one step refills after a smooth().
TEST(Smoothing, ParticleHistoryTracesParticlesThatWereNotResampled)
{
    auto rng = std::mt19937_64{1};
    auto set = ParticleSet<Line>{Line{}, Row4{0, 1, 2, 3}};
    auto history = ParticleHistory<Line>{};
    auto single = ParticleHistory<Line>{Lag{1}};
    auto const record = [&] {
        history.push(set);
        single.push(set);
        EXPECT_EQ(single.back().smoothed.states(), set.states());
        EXPECT_TRUE((single.back().smoothed.logWeights() == set.logWeights()).all());
    };
    auto const propagate = [&] {
        set.setStates((set.states().array() + 10.0).matrix());
    };
    record();  // step 0: 0 1 2 3
    propagate();
    EXPECT_TRUE(set.resample(rng, FixedAncestors{{2, 2, 0, 1}}));
    record();  // step 1: 12 12 10 11
    single.smooth(set);
    propagate();
    set.setLogWeights(Eigen::Array4d{-1.0, -2.0, -3.0, -4.0});
    history.smooth(set);
    single.smooth(set);

    ASSERT_EQ(history.size(), 2);
    EXPECT_FALSE(history.front().resampled);
    EXPECT_TRUE(history.back().resampled);
    EXPECT_EQ(history.back().smoothed.states(), (Row4{12, 12, 10, 11}));
    EXPECT_EQ(history.front().smoothed.states(), (Row4{2, 2, 0, 1}));
    EXPECT_TRUE((history.back().smoothed.logWeights() == set.logWeights()).all());
    ASSERT_EQ(single.size(), 1);
    EXPECT_EQ(single.back().smoothed.states(), (Row4{12, 12, 10, 11}));

    // The window's one node, refilled by the next record, holds that step's own set again.
    single.push(set);
    EXPECT_EQ(single.back().smoothed.states(), set.states());
    EXPECT_FALSE(single.back().resampled);

    // No resample at all after the first record.
    auto never = ParticleHistory<Line>{};
    auto fixed = ParticleSet<Line>{Line{}, Row4{0, 1, 2, 3}};
    never.push(fixed);
    fixed.setStates((fixed.states().array() + 10.0).matrix());
    never.push(fixed);
    fixed.setStates((fixed.states().array() + 10.0).matrix());
    never.smooth(fixed);
    auto expected = std::array<Row4, 2>{Row4{0, 1, 2, 3}, Row4{10, 11, 12, 13}};
    std::size_t k = 0;
    for (auto const & step : never)
    {
        EXPECT_EQ(step.smoothed.states(), expected[k++]);
    }

    // Empty histories have nothing to smooth.
    auto empty = ParticleHistory<Line>{};
    empty.smooth(fixed);
    EXPECT_TRUE(empty.empty());
}

// A resample to another particle count between records: step 1 has six particles from step 0's four, and
// the latest set has two from step 1's six. The lineage is sized by the latest particles, the traced
// states by their count, and each step's smoothed set takes the latest weights.
TEST(Smoothing, ParticleHistoryTracesThroughResamplesToAnotherCount)
{
    auto rng = std::mt19937_64{1};
    auto set = ParticleSet<Line>{Line{}, Row4{0, 1, 2, 3}};
    auto history = ParticleHistory<Line>{};
    auto const propagate = [&] {
        set.setStates((set.states().array() + 10.0).matrix());
    };
    history.push(set);  // step 0: 0 1 2 3
    propagate();
    EXPECT_TRUE(set.resample(rng, 6, ListedAncestors{{0, 0, 1, 2, 3, 3}}));
    history.push(set);  // step 1: 10 10 11 12 13 13
    propagate();
    EXPECT_TRUE(set.resample(rng, 2, ListedAncestors{{5, 1}}));  // latest: 23 20
    set.setLogWeights(Eigen::Array2d{-1.0, -2.0});
    history.smooth(set);

    ASSERT_EQ(history.size(), 2);
    EXPECT_EQ(history.front().particles.size(), 4);
    EXPECT_EQ(history.back().particles.size(), 6);
    EXPECT_EQ(history.back().smoothed.states(), (Eigen::Matrix<double, 1, 2>{13, 10}));
    EXPECT_EQ(history.front().smoothed.states(), (Eigen::Matrix<double, 1, 2>{3, 0}));
    EXPECT_TRUE((history.front().smoothed.logWeights() == set.logWeights()).all());
    EXPECT_TRUE((history.back().smoothed.logWeights() == set.logWeights()).all());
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

namespace
{

struct Wet
{};

struct Dry
{};

struct Weather : Named<Wet, Dry>
{};

struct Hot
{};

struct Cold
{};

struct Temperature : Named<Hot, Cold>
{};

using Climate = Emrys::DiscreteProduct<Weather, Temperature>;

// A hidden space of four values, with the scalar, and whether its cardinality is known at run time.
template <typename Space_, typename Scalar_, bool Runtime_>
struct CategoricalAxis
{
    using Space = Space_;
    using Scalar = Scalar_;

    static Space
    space()
    {
        if constexpr (Runtime_)
        {
            return Space{4};
        }
        else
        {
            return Space{};
        }
    }
};

template <typename Axis>
class CategoricalHistoryAxes : public ::testing::Test
{};

// Each axis once: the size kinds and a product space in double, and float on the fixed size.
using CategoricalAxes = ::testing::Types<
    CategoricalAxis<Finite<4>, double, false>,
    CategoricalAxis<Finite<Eigen::Dynamic>, double, true>,
    CategoricalAxis<Finite<Eigen::Dynamic, 6>, double, true>,
    CategoricalAxis<Climate, double, false>,
    CategoricalAxis<Finite<4>, float, false>>;
TYPED_TEST_SUITE(CategoricalHistoryAxes, CategoricalAxes);

}  // namespace

// The history, its smoothed distributions, and mostProbableSequence() over a fixed, a run-time, a
// bounded, and a product space of four values, and in float: the smoothed distributions match the
// forward-backward recursion in plain Eigen over the chain's matrix, and the most probable sequence
// matches enumeration of the 1024 sequences.
TYPED_TEST(CategoricalHistoryAxes, MatchPlainEigenSmoothing)
{
    using Space = typename TypeParam::Space;
    using Scalar = typename TypeParam::Scalar;
    using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    auto const hidden = TypeParam::space();
    auto const transitionChain = MarkovChain<Space, Scalar>::persistent(Scalar(0.7), hidden);
    Eigen::Matrix<double, 4, 2> emissionValues;
    emissionValues << 0.9, 0.1, 0.4, 0.6, 0.15, 0.85, 0.5, 0.5;
    Matrix const emission = emissionValues.template cast<Scalar>();
    auto const table = EmissionTable<Space, Finite<2>, Scalar>::create(Matrix{emission}, hidden).value();
    Eigen::Array<double, 4, 1> initialValues;
    initialValues << 0.4, 0.3, 0.2, 0.1;
    Eigen::Array<Scalar, Eigen::Dynamic, 1> const initialWeights = initialValues.template cast<Scalar>();
    auto filter =
        HiddenMarkovFilter{transitionChain, CategoricalParams<Space, Scalar>::fromWeights(hidden, initialWeights)};
    auto history = CategoricalHistory<Space, Scalar>{};
    auto const observations = std::array<Eigen::Index, 5>{0, 1, 1, 0, 1};
    for (std::size_t k = 0; k < observations.size(); ++k)
    {
        if (k > 0)
        {
            history.push(filter.propagateJoint());
        }
        ASSERT_TRUE(filter.update(table.observe(observations[k])));
    }
    history.smooth(filter.state());
    auto const path = mostProbableSequence(history, filter.state());

    Matrix const transitions = transitionChain.matrix();
    auto const normalized = [](Vector v) {
        return Vector{v / v.sum()};
    };
    auto alphas = std::vector<Vector>{};
    alphas.push_back(normalized(Vector{initialWeights.matrix().cwiseProduct(emission.col(observations[0]))}));
    for (std::size_t k = 1; k < observations.size(); ++k)
    {
        alphas.push_back(
            normalized(Vector{(transitions.transpose() * alphas.back()).cwiseProduct(emission.col(observations[k]))})
        );
    }
    auto betas = std::vector<Vector>(observations.size(), Vector::Ones(4));
    for (std::size_t k = observations.size() - 1; k > 0; --k)
    {
        betas[k - 1] = normalized(Vector{transitions * emission.col(observations[k]).cwiseProduct(betas[k])});
    }
    Scalar const tolerance = std::is_same_v<Scalar, float> ? Scalar(1e-5) : Scalar(1e-13);
    ASSERT_EQ(history.size(), 4);
    std::size_t k = 0;
    for (auto const & step : history)
    {
        Vector const expected = normalized(Vector{alphas[k].cwiseProduct(betas[k])});
        Vector const got = step.smoothed.logWeights().exp().matrix();
        EXPECT_LT((got - expected).norm(), tolerance) << "step " << k;
        ++k;
    }
    Vector const latest = filter.state().toDensity().value().probabilities().matrix();
    EXPECT_LT((latest - alphas.back()).norm(), tolerance);

    // Enumeration of the sequences, in double.
    Eigen::MatrixXd const p = transitions.template cast<double>();
    Eigen::MatrixXd const e = emission.template cast<double>();
    Eigen::VectorXd const w0 = initialWeights.matrix().template cast<double>();
    double total = 0;
    double best = 0;
    auto argmax = std::array<Eigen::Index, 5>{};
    for (int code = 0; code < 1024; ++code)
    {
        auto x = std::array<Eigen::Index, 5>{};
        int rest = code;
        for (std::size_t s = 5; s > 0; --s)
        {
            x[s - 1] = rest % 4;
            rest /= 4;
        }
        double joint = w0(x[0]) * e(x[0], observations[0]);
        for (std::size_t s = 1; s < 5; ++s)
        {
            joint *= p(x[s - 1], x[s]) * e(x[s], observations[s]);
        }
        total += joint;
        if (joint > best)
        {
            best = joint;
            argmax = x;
        }
    }
    ASSERT_EQ(path.values.size(), 5U);
    for (std::size_t s = 0; s < 5; ++s)
    {
        EXPECT_EQ(path.values[s], argmax[s]) << "step " << s;
    }
    double const pathTolerance = std::is_same_v<Scalar, float> ? 1e-4 : 1e-12;
    EXPECT_NEAR(double(path.logProbability), std::log(best / total), pathTolerance);
}

namespace
{

// A resampler that picks the ancestors it is given, of any scalar, as many as the new set has.
struct GivenAncestors
{
    std::vector<Eigen::Index> indices;

    void
    operator()(auto const & /*weights*/, std::span<Eigen::Index> ancestors, auto & /*rng*/) const
    {
        std::ranges::copy(indices, ancestors.begin());
    }
};

// A space for the particle history, its scalar, and the value of particle j at record s: distinct for
// every pair. A value has the size of every value of the axis, two coordinates or a quaternion's
// four, even where the space's is set at run time: copied from a vector sized at run time, two floats
// go through Eigen's four-float store, which GCC 14 at -O2 warns reads past them.
template <typename Space_, typename Scalar_>
struct ParticleAxis
{
    using Space = Space_;
    using Scalar = Scalar_;
    using Vector = Eigen::Matrix<Scalar, std::is_same_v<Space, EmrysTest::UnitQuaternion<>> ? 4 : 2, 1>;

    static Space
    space()
    {
        if constexpr (std::is_same_v<Space, EmrysTest::UnitQuaternion<>>)
        {
            return Space{};
        }
        else if constexpr (Emrys::valueDimensionAtCompileTime<Space> == Eigen::Dynamic)
        {
            return Space{2};
        }
        else
        {
            return Space{};
        }
    }

    static Vector
    value(int s, int j)
    {
        if constexpr (std::is_same_v<Space, EmrysTest::UnitQuaternion<>>)
        {
            double const t = 4.0 * s + j;
            return EmrysTest::exponential(Eigen::Vector3d{0.1 * t + 0.05, 0.02 * (s + 1), -0.03 * j})
                .template cast<Scalar>();
        }
        else
        {
            return Vector{Scalar(10 * s + j), Scalar(-(10 * s + j))};
        }
    }
};

template <typename Axis>
class ParticleHistoryAxes : public ::testing::Test
{};

// Each axis once: a run-time size, float, and a manifold.
using ParticleAxes = ::testing::Types<
    ParticleAxis<Linear<2>, float>,
    ParticleAxis<Linear<Eigen::Dynamic>, double>,
    ParticleAxis<EmrysTest::UnitQuaternion<>, double>>;
TYPED_TEST_SUITE(ParticleHistoryAxes, ParticleAxes);

}  // namespace

// The genealogy of ParticleTrajectoriesFollowTheirGenealogy over a linear space of run-time size, over
// float, and over a quaternion, whose value dimension is four and difference dimension three: the
// history gathers value columns, so each smoothed state is the recorded state of the particle's
// ancestor, bit for bit, and each step takes the latest weights.
TYPED_TEST(ParticleHistoryAxes, TraceTheirGenealogy)
{
    using Axis = TypeParam;
    using Scalar = typename Axis::Scalar;
    using Space = typename Axis::Space;
    auto const space = Axis::space();
    auto const states = [&](int s) {
        auto result = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>{Axis::value(s, 0).size(), 4};
        for (int j = 0; j < 4; ++j)
        {
            result.col(j) = Axis::value(s, j);
        }
        return result;
    };
    auto rng = std::mt19937_64{1};
    auto set = ParticleSet<Space, Scalar>{space, states(0)};
    auto history = ParticleHistory<Space, Scalar>{};
    history.push(set);
    EXPECT_TRUE(set.resample(rng, GivenAncestors{{2, 2, 0, 1}}));
    set.setStates(states(1));
    history.push(set);
    set.setStates(states(2));
    history.push(set);
    EXPECT_TRUE(set.resample(rng, GivenAncestors{{3, 3, 3, 0}}));
    set.setLogWeights(Eigen::Array<Scalar, 4, 1>{Scalar(-1), Scalar(-2), Scalar(-3), Scalar(-4)});
    history.smooth(set);

    // Latest particle i came from record 2's particle {3, 3, 3, 0}[i], which is record 1's with no resample
    // between them, which is record 0's particle {2, 2, 0, 1} of that.
    auto const lineage = std::array<std::array<int, 4>, 3>{{{1, 1, 1, 2}, {3, 3, 3, 0}, {3, 3, 3, 0}}};
    ASSERT_EQ(history.size(), 3);
    int s = 0;
    for (auto const & step : history)
    {
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_TRUE(step.smoothed.states().col(i) == Axis::value(s, lineage[std::size_t(s)][std::size_t(i)]))
                << "step " << s << " particle " << i;
        }
        EXPECT_TRUE((step.smoothed.logWeights() == set.logWeights()).all());
        ++s;
    }
}

// The Markov-modulated Poisson process smoothed over a record of arrivals: the joints from
// propagateJoint(dt, interval) carry the step e^{(Q - Λ)τ} Λ divided by its total, so the smoother
// and Viterbi over them match enumeration of the chain's value at each of the ten epochs (the
// start, eight arrivals, and the end of the record), whose joint probability is
// π(x_0) Π_k M_k(x_k, x_{k+1}) with M_k the unnormalized step, evaluated with plain Eigen.
TEST(Smoothing, ModulatedPoissonSmootherMatchesEnumeration)
{
    struct Quiet
    {};

    struct Busy
    {};

    struct Regime : Emrys::Named<Quiet, Busy>
    {};

    auto const generator = Eigen::Matrix2d{{-0.4, 0.4}, {1.1, -1.1}};
    auto const rates = Eigen::Array2d{0.5, 6.0};
    auto const gaps = std::array<double, 9>{0.37, 1.12, 0.05, 2.4, 0.81, 0.3, 1.9, 0.14, 0.63};
    auto const regimeChain = ContinuousTimeMarkovChain<Regime>::create(generator).value();
    auto filter =
        HiddenMarkovFilter{regimeChain, CategoricalParams<Regime>::fromWeights(Regime{}, Eigen::Vector2d{0.7, 0.3})};
    auto history = CategoricalHistory<Regime>{};
    auto steps = std::array<Eigen::Matrix2d, 9>{};
    for (std::size_t k = 0; k < gaps.size(); ++k)
    {
        bool const arrival = k + 1 < gaps.size();
        auto joint = filter.propagateJoint(gaps[k], ArrivalInterval<Regime>{rates, arrival});
        ASSERT_TRUE(joint);
        history.push(std::move(*joint));
        steps[k] = (Eigen::Matrix2d{generator - Eigen::Matrix2d{rates.matrix().asDiagonal()}} * gaps[k]).exp();
        if (arrival)
        {
            steps[k] = steps[k] * rates.matrix().asDiagonal();
        }
    }
    history.smooth(filter.state());
    auto const path = mostProbableSequence(history, filter.state());

    double total = 0;
    double best = 0;
    int argmax = 0;
    auto marginals = std::array<Eigen::Vector2d, 10>{};
    marginals.fill(Eigen::Vector2d::Zero());
    for (int code = 0; code < 1024; ++code)
    {
        auto const value = [code](std::size_t k) {
            return Eigen::Index((code >> (9 - k)) & 1);
        };
        double p = value(0) == 0 ? 0.7 : 0.3;
        for (std::size_t k = 0; k < 9; ++k)
        {
            p *= steps[k](value(k), value(k + 1));
        }
        total += p;
        if (p > best)
        {
            best = p;
            argmax = code;
        }
        for (std::size_t k = 0; k < 10; ++k)
        {
            marginals[k](value(k)) += p;
        }
    }

    EXPECT_NEAR(filter.logEvidence(), std::log(total), 1e-11);
    std::size_t k = 0;
    for (auto const & step : history)
    {
        EXPECT_TRUE(step.smoothed.logWeights().exp().matrix().isApprox(marginals[k] / total, 1e-11)) << "epoch " << k;
        ++k;
    }
    EXPECT_TRUE(filter.state().toDensity().value().probabilities().matrix().isApprox(marginals[9] / total, 1e-11));
    ASSERT_EQ(path.values.size(), 10U);
    for (std::size_t s = 0; s < 10; ++s)
    {
        EXPECT_EQ(path.values[s], (argmax >> (9 - s)) & 1) << "epoch " << s;
    }
    EXPECT_NEAR(path.logProbability, std::log(best / total), 1e-11);
}

// A history with no steps has nothing to smooth, and the most probable sequence of no steps is the
// latest state's most probable value, with its log-probability.
TEST(Smoothing, AnEmptyHistoryHasNothingToSmooth)
{
    auto particles = ParticleHistory<State>{};
    particles.smooth(ParticleSet<State>{State{}, Matrix4::Identity()});
    EXPECT_TRUE(particles.empty());
    auto hybrid = HybridGaussianHistory<State, Maneuver>{};
    hybrid.smooth(makeImm().state());
    EXPECT_TRUE(hybrid.empty());

    auto const latest = CategoricalParams<Hidden>::fromWeights(Hidden{}, Eigen::Vector3d{0.2, 0.5, 0.3});
    auto const path = mostProbableSequence(CategoricalHistory<Hidden>{}, latest);
    ASSERT_EQ(path.values.size(), 1U);
    EXPECT_EQ(path.values[0], 1);
    EXPECT_NEAR(path.logProbability, std::log(0.5), 1e-15);
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// A fixed-lag history keeps at least one step, so a lag of zero is refused by every history.
TEST(SmoothingDeathTest, AHistoryRefusesALagOfZero)
{
    EXPECT_DEATH(GaussianHistory<State>{Lag{0}}, "keeps at least one step");
    EXPECT_DEATH(CategoricalHistory<Hidden>{Lag{0}}, "keeps at least one step");
    EXPECT_DEATH((HybridGaussianHistory<State, Maneuver>{Lag{0}}), "keeps at least one step");
    EXPECT_DEATH(ParticleHistory<Line>{Lag{0}}, "keeps at least one step");
}

// A record whose resample count is below the one before, as when a copy of a resampled set follows
// the set, is refused. A particle count that differs from the record before, or from the one the
// history smooths to, without a resample between, is refused too.
TEST(SmoothingDeathTest, ParticleHistoryRefusesACountThatChangesWithoutAResample)
{
    auto rng = std::mt19937_64{1};
    auto set = ParticleSet<Line>{Line{}, Row4{0, 1, 2, 3}};
    ASSERT_TRUE(set.resample(rng));
    auto history = ParticleHistory<Line>{};
    history.push(set);
    ParticleSet<Line> const copy = set;
    ASSERT_EQ(copy.resampleCount(), 0);
    EXPECT_DEATH(history.push(copy), "at most one resample");

    auto never = ParticleHistory<Line>{};
    auto const four = ParticleSet<Line>{Line{}, Row4{0, 1, 2, 3}};
    never.push(four);
    auto const fewer = ParticleSet<Line>{Line{}, Eigen::Matrix<double, 1, 3>{0, 1, 2}};
    EXPECT_DEATH(never.push(fewer), "must be those of the step before");
    EXPECT_DEATH(never.smooth(fewer), "must be those of the newest step");
}
#endif
