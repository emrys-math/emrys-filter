// A HybridGaussianHistory ([smoothing]; Smoothers/HybridGaussianHistory.h): the IMM smoother matches the backward
// equations of Nadarajah (2009) by hand with three modes, smooths to a latest state on another allocator, keeps a
// window of one step, copies under the default allocator, matches the fixed double run on each axis, has nothing to
// smooth when empty, and refuses a lag of zero.

#include "Smoothers/imm_smoothing_problem.h"
#include "Smoothers/smoothing_problem.h"

using namespace EmrysTest::Smoothing;
using namespace EmrysTest::ImmSmoothing;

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

    // Onto a history that holds as many steps on another resource, a copy is copied into its steps, and a move is
    // moved into them, since a polymorphic allocator stays with its history.
    auto other = std::pmr::monotonic_buffer_resource{};
    auto assigned = HybridGaussianHistory<State, Maneuver, double, Pmr>{pooledHistory, Pmr{&other}};
    assigned = pooledHistory;
    expectSameSmoothedHybrids(assigned, reference);
    auto source = HybridGaussianHistory<State, Maneuver, double, Pmr>{pooledHistory, allocator};
    assigned = std::move(source);
    expectSameSmoothedHybrids(assigned, reference);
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
