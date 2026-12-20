// A GaussianMixtureHistory ([smoothing]; Smoothers/GaussianMixtureHistory.h) smooths to a latest mixture on another
// allocator, keeps a window of one step, copies, moves, and assigns under the default allocator, matches the fixed
// double run and the Kalman smoother per component on each axis, and refuses a record whose lineage doesn't follow
// the one before and a lag of zero.

#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Smoothers/GaussianHistory.h>
#include <EmrysFilter/Smoothers/GaussianMixtureHistory.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>

#include <gtest/gtest.h>

#include "Smoothers/mixture_smoothing_problem.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <memory_resource>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::additiveNoise;
using Emrys::Composite;
using Emrys::Gaussian;
using Emrys::GaussianHistory;
using Emrys::GaussianMixtureFilter;
using Emrys::GaussianMixtureHistory;
using Emrys::GaussianMixtureParams;
using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Lag;
using Emrys::Linear;

namespace reductions = Emrys::reductions;
using namespace EmrysTest::MixtureSmoothing;

namespace
{

// Runs \a filter over \a steps fixes under Collapse, recording each propagation in \a history.
template <typename Filter, typename History>
void
runMixture(Filter & filter, History & history, int steps)
{
    for (int k = 1; k <= steps; ++k)
    {
        history.push(filter.propagateJoint(timeStep));
        EXPECT_TRUE(filter.update(makeFix(fixAt(k)), reductions::collapse()));
    }
}

// Expects each step of \a a to have the smoothed mixture of the same step of \a b, bit for bit.
template <typename A, typename B>
void
expectSameSmoothedMixtures(A const & a, B const & b)
{
    ASSERT_EQ(a.size(), b.size());
    auto other = b.begin();
    for (auto const & step : a)
    {
        ASSERT_EQ(step.smoothed.size(), other->smoothed.size());
        for (Eigen::Index n = 0; n < step.smoothed.size(); ++n)
        {
            EXPECT_EQ(step.smoothed[n].logWeight, other->smoothed[n].logWeight);
            EXPECT_EQ(step.smoothed[n].component.mean(), other->smoothed[n].component.mean());
            EXPECT_EQ(step.smoothed[n].component.covarianceLower(), other->smoothed[n].component.covarianceLower());
        }
        ++other;
    }
}

}  // namespace

// smooth() takes a latest mixture on an allocator other than the history's: a history over the
// default allocator smoothed to a pmr filter's state, and a pmr history smoothed to a default
// filter's, give the smoothed mixtures of the same history smoothed to its own filter's state.
TEST(MixtureSmoothing, SmoothsToALatestMixtureOnAnotherAllocator)
{
    using Pmr = std::pmr::polymorphic_allocator<>;
    constexpr int steps = 5;
    auto resource = std::pmr::monotonic_buffer_resource{};
    auto const allocator = Pmr{&resource};

    auto plain = GaussianMixtureFilter{makeModel(), makePrior()};
    auto plainHistory = GaussianMixtureHistory<State>{};
    runMixture(plain, plainHistory, steps);
    auto pooledPrior = GaussianMixtureParams<State, double, Pmr>{State{}, allocator};
    pooledPrior.add(std::log(0.6), Vector4{0.0, 0.0, 1.0, 0.5}, initialCov());
    pooledPrior.add(std::log(0.4), Vector4{3.0, -2.0, 0.5, 1.0}, initialCov());
    auto pooled = GaussianMixtureFilter{makeModel(), std::move(pooledPrior)};
    auto pooledHistory = GaussianMixtureHistory<State, double, Pmr>{allocator};
    runMixture(pooled, pooledHistory, steps);

    auto reference = plainHistory;
    reference.smooth(plain.state());
    plainHistory.smooth(pooled.state());
    expectSameSmoothedMixtures(plainHistory, reference);
    pooledHistory.smooth(plain.state());
    expectSameSmoothedMixtures(pooledHistory, reference);
    for (auto const & step : pooledHistory)
    {
        EXPECT_EQ(step.smoothed.get_allocator(), allocator);
    }

    // Onto a history that holds as many steps on another resource, a copy is copied into its steps, and a move is
    // moved into them, since a polymorphic allocator stays with its history.
    auto other = std::pmr::monotonic_buffer_resource{};
    auto assigned = GaussianMixtureHistory<State, double, Pmr>{pooledHistory, Pmr{&other}};
    assigned = pooledHistory;
    expectSameSmoothedMixtures(assigned, reference);
    auto source = GaussianMixtureHistory<State, double, Pmr>{pooledHistory, allocator};
    assigned = std::move(source);
    expectSameSmoothedMixtures(assigned, reference);
}

// A window of one step, Lag{1}, holds the newest step, and smoothed after each update its smoothed
// mixture is the fixed-interval pass's last. Before smooth() a step's smoothed mixture is its filtered
// one, also in the node a full window refilled after an earlier smooth().
TEST(MixtureSmoothing, WindowOfOneStepHoldsTheNewestStep)
{
    constexpr int steps = 6;
    auto filter = GaussianMixtureFilter{makeModel(), makePrior()};
    auto all = GaussianMixtureHistory<State>{};
    auto single = GaussianMixtureHistory<State>{Lag{1}};
    auto empty = GaussianMixtureHistory<State>{Lag{1}};
    for (int k = 1; k <= steps; ++k)
    {
        auto joint = filter.propagateJoint(timeStep);
        all.push(joint);
        single.push(std::move(joint));
        ASSERT_EQ(single.size(), 1);
        auto const & step = single.back();
        ASSERT_EQ(step.smoothed.size(), Eigen::Index(step.joint.joints.size()));
        for (Eigen::Index n = 0; n < step.smoothed.size(); ++n)
        {
            EXPECT_EQ(step.smoothed[n].component.mean(), step.joint.joints[std::size_t(n)].filtered.mean());
            EXPECT_EQ(step.smoothed[n].logWeight, step.joint.logWeights[std::size_t(n)]);
        }
        EXPECT_TRUE(filter.update(makeFix(fixAt(k)), reductions::collapse()));
        single.smooth(filter.state());
    }
    all.smooth(filter.state());
    ASSERT_EQ(all.size(), steps);
    auto const & want = all.back();
    ASSERT_EQ(single.back().smoothed.size(), want.smoothed.size());
    for (Eigen::Index n = 0; n < want.smoothed.size(); ++n)
    {
        EXPECT_EQ(single.back().smoothed[n].logWeight, want.smoothed[n].logWeight);
        EXPECT_EQ(single.back().smoothed[n].component.mean(), want.smoothed[n].component.mean());
    }
    empty.smooth(filter.state());
    EXPECT_TRUE(empty.empty());
}

// A history over the default allocator copies, moves, and assigns: a copy and its source smooth to the same
// mixtures, a moved-from copy's steps arrive in the new history, and an assignment takes the steps and the lag.
TEST(MixtureSmoothing, DefaultAllocatedHistoryCopiesMovesAndAssigns)
{
    auto filter = GaussianMixtureFilter{makeModel(), makePrior()};
    auto history = GaussianMixtureHistory<State>{Lag{3}};
    runMixture(filter, history, 5);
    history.smooth(filter.state());

    auto const copy = history;
    expectSameSmoothedMixtures(copy, history);
    EXPECT_EQ(copy.lag(), history.lag());
    auto source = copy;
    auto const moved = GaussianMixtureHistory<State>{std::move(source)};
    expectSameSmoothedMixtures(moved, history);
    EXPECT_EQ(moved.lag(), history.lag());

    auto assigned = GaussianMixtureHistory<State>{Lag{5}};
    assigned = history;
    expectSameSmoothedMixtures(assigned, history);
    EXPECT_EQ(assigned.lag(), history.lag());
    auto movedFrom = history;
    assigned = GaussianMixtureHistory<State>{Lag{2}};
    EXPECT_TRUE(assigned.empty());
    assigned = std::move(movedFrom);
    expectSameSmoothedMixtures(assigned, history);
    EXPECT_EQ(assigned.lag(), history.lag());
}

namespace
{

// Blocks of three coordinates: of a size fixed at compile time, known only at run time, and known
// at run time and bounded.
struct FixedMarks : Linear<3>
{};

struct RuntimeMarks : Linear<Eigen::Dynamic>
{
    using Linear::Linear;
};

struct BoundedMarks : Linear<Eigen::Dynamic, 4>
{
    using Linear::Linear;
};

template <typename Block_, typename Scalar_>
struct MarksAxis
{
    using Block = Block_;
    using Scalar = Scalar_;
    using Space = Composite<Block_>;

    static Space
    space()
    {
        if constexpr (std::is_same_v<Block_, FixedMarks>)
        {
            return Space{};
        }
        else
        {
            return Space{Block_{3}};
        }
    }
};

// The smoothed mixture of one step, in double: each component's normalized weight, mean, and covariance.
struct SmoothedStep
{
    std::vector<double> weights;
    std::vector<Eigen::VectorXd> means;
    std::vector<Eigen::MatrixXd> covariances;
};

template <typename Gaussian>
Eigen::MatrixXd
fullCovariance(Gaussian const & g)
{
    Eigen::MatrixXd const lower = g.covarianceLower().template cast<double>().template triangularView<Eigen::Lower>();
    return lower.template selfadjointView<Eigen::Lower>();
}

template <typename Mixture>
SmoothedStep
stepOf(Mixture const & mixture)
{
    auto step = SmoothedStep{};
    double const logTotal = double(mixture.logTotalWeight().value());
    for (auto const & entry : mixture)
    {
        step.weights.push_back(std::exp(double(entry.logWeight) - logTotal));
        step.means.push_back(Eigen::VectorXd{entry.component.mean().template cast<double>()});
        step.covariances.push_back(fullCovariance(entry.component));
    }
    return step;
}

// A mixture of two Gaussians over three coordinates, a motion that couples them, and a fix of two
// combinations of them, in the scalar and the space of \a Axis.
template <typename Axis>
struct MarksScenario
{
    using Scalar = typename Axis::Scalar;
    using Block = typename Axis::Block;
    using Space = typename Axis::Space;
    using Vector3 = Eigen::Matrix<Scalar, 3, 1>;
    using Matrix3 = Eigen::Matrix<Scalar, 3, 3>;
    using Vector2 = Eigen::Matrix<Scalar, 2, 1>;
    using Matrix2 = Eigen::Matrix<Scalar, 2, 2>;

    // Each coordinate drifts toward the next one, with density 0.2; the state stays within four coordinates.
    static auto
    motion()
    {
        return Emrys::processModel(
            []<typename T>(auto const & x, auto dt) {
                Eigen::Matrix<T, Eigen::Dynamic, 1, 0, 4, 1> y = x;
                for (Eigen::Index i = 0; i + 1 < x.size(); ++i)
                {
                    y(i) += x(i + 1) * (dt * decltype(dt)(0.3));
                }
                return y;
            },
            Emrys::reads(Emrys::path<Block>),
            Emrys::writes(Emrys::path<Block>),
            Emrys::continuousNoise(Scalar(0.2))
        );
    }

    static Matrix3
    priorCov()
    {
        Matrix3 cov = Scalar(0.3) * Matrix3::Ones();
        cov.diagonal() += Vector3{Scalar(2), Scalar(1.5), Scalar(1)};
        return cov;
    }

    static GaussianMixtureParams<Space, Scalar>
    prior()
    {
        auto mixture = GaussianMixtureParams<Space, Scalar>{Axis::space()};
        mixture.add(std::log(Scalar(0.6)), Vector3{Scalar(0), Scalar(1), Scalar(-1)}, priorCov());
        mixture.add(std::log(Scalar(0.4)), Vector3{Scalar(2), Scalar(-1), Scalar(0.5)}, priorCov());
        return mixture;
    }

    static Matrix2
    noiseCov()
    {
        return Matrix2{{Scalar(1), Scalar(0.2)}, {Scalar(0.2), Scalar(0.8)}};
    }

    // The fix of step k, under noise \a noise.
    template <typename Noise>
    static auto
    fix(int k, Noise noise)
    {
        auto const z = Vector2{Scalar(1) + Scalar(0.4) * Scalar(k), Scalar(0.5) - Scalar(0.3) * Scalar(k)};
        return observe(
            Emrys::methods::linearized(),
            Emrys::measurementModel(
                []<typename T>(auto const & inSpace, auto const & x) {
                    auto const b = Emrys::block<Block>(inSpace, x);
                    return Eigen::Matrix<T, 2, 1>{b(0) + T(0.5) * b(2), b(1) - T(0.25) * b(2)};
                },
                Emrys::reads(Emrys::path<Block>),
                additiveNoise(std::move(noise))
            ),
            z
        );
    }

    static auto
    fix(int k)
    {
        return fix(k, GaussianParams<Linear<2>, Scalar>{Vector2::Zero(), noiseCov()});
    }

    // The fix under noise that is an outlier one time in five.
    static auto
    robustFix(int k)
    {
        auto noise = GaussianMixtureParams<Linear<2>, Scalar>{Linear<2>{}};
        noise.add(std::log(Scalar(0.8)), Vector2::Zero(), noiseCov());
        noise.add(std::log(Scalar(0.2)), Vector2{Scalar(1.5), Scalar(-1)}, Scalar(25) * noiseCov());
        return fix(k, std::move(noise));
    }

    // The smoothed mixtures of a mixture filter and its history over \a steps fixes under \a policy,
    // oldest step first, and the filter's final mixture.
    template <typename Policy>
    static std::pair<std::vector<SmoothedStep>, SmoothedStep>
    smooth(int steps, Policy const & policy, bool robust)
    {
        auto filter = GaussianMixtureFilter{motion(), prior()};
        auto history = GaussianMixtureHistory<Space, Scalar>{};
        for (int k = 1; k <= steps; ++k)
        {
            history.push(filter.propagateJoint(Scalar(1)));
            if (robust)
            {
                EXPECT_TRUE(filter.update(robustFix(k), policy));
            }
            else
            {
                EXPECT_TRUE(filter.update(fix(k), policy));
            }
        }
        history.smooth(filter.state());
        auto smoothed = std::vector<SmoothedStep>{};
        for (auto const & step : history)
        {
            smoothed.push_back(stepOf(step.smoothed));
        }
        return {std::move(smoothed), stepOf(filter.state())};
    }

    // The smoothed Gaussians of each prior component by itself, a Kalman filter and its history over
    // \a steps fixes: one inner vector per component, oldest step first.
    static std::vector<std::vector<SmoothedStep>>
    smoothEach(int steps)
    {
        auto result = std::vector<std::vector<SmoothedStep>>{};
        auto const start = prior();
        for (Eigen::Index n = 0; n < start.size(); ++n)
        {
            auto filter = KalmanFilter{motion(), start[n].component};
            auto history = GaussianHistory<Space, Scalar>{};
            for (int k = 1; k <= steps; ++k)
            {
                history.push(filter.propagateJoint(Scalar(1)));
                EXPECT_TRUE(filter.update(fix(k)));
            }
            history.smooth(filter.state());
            auto smoothed = std::vector<SmoothedStep>{};
            for (auto const & step : history)
            {
                smoothed.push_back(
                    {{1.0},
                     {Eigen::VectorXd{step.smoothed.mean().template cast<double>()}},
                     {fullCovariance(step.smoothed)}}
                );
            }
            result.push_back(std::move(smoothed));
        }
        return result;
    }
};

// Expects \a actual to be \a expected to \a tolerance of the size of each quantity: the weights, the
// means, and the covariances, each within tolerance * max(1, |expected|), the covariances in the
// Frobenius norm.
void
expectSteps(std::vector<SmoothedStep> const & actual, std::vector<SmoothedStep> const & expected, double tolerance)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t k = 0; k < actual.size(); ++k)
    {
        ASSERT_EQ(actual[k].weights.size(), expected[k].weights.size()) << "step " << k;
        for (std::size_t n = 0; n < actual[k].weights.size(); ++n)
        {
            auto const & e = expected[k];
            auto const & a = actual[k];
            double const w = std::abs(a.weights[n] - e.weights[n]) / std::max(1.0, std::abs(e.weights[n]));
            double const m = (a.means[n] - e.means[n]).norm() / std::max(1.0, e.means[n].norm());
            double const c = (a.covariances[n] - e.covariances[n]).norm() / std::max(1.0, e.covariances[n].norm());
            EXPECT_LE(w, tolerance) << "weight, step " << k << ", component " << n;
            EXPECT_LE(m, tolerance) << "mean, step " << k << ", component " << n;
            EXPECT_LE(c, tolerance) << "covariance, step " << k << ", component " << n;
        }
    }
}

template <typename Axis>
class MixtureHistoryAxes : public ::testing::Test
{};

// Each axis once: the size kinds in double, and float on the fixed size.
using MixtureAxes = ::testing::Types<
    MarksAxis<FixedMarks, double>,
    MarksAxis<RuntimeMarks, double>,
    MarksAxis<BoundedMarks, double>,
    MarksAxis<FixedMarks, float>>;
TYPED_TEST_SUITE(MixtureHistoryAxes, MixtureAxes);

}  // namespace

// The mixture history and its backward step over a block of three coordinates of a fixed, a run-time,
// and a bounded run-time size, and in float over the fixed size, under Collapse and under Keep with mixture noise,
// which takes two components through three steps to sixteen and moment-matches the two pairs under each parent. Under
// Collapse each component's smoothed Gaussians are those of a Kalman filter and its history from that prior component
// alone, and every step's weights are the final posterior's. Under Keep the smoothed mixtures are those of the same run
// over the fixed block in double. The run-time sizes in double do the fixed one's arithmetic through other code, so
// they agree to rounding, not bit for bit: the worst difference seen, relative to the size of the quantity, is 5e-16,
// and the bound is 5e-15. A run in float is held to 5e-6 of the size of each weight, mean, and covariance: the worst
// seen is 4.5e-7, about four times float's epsilon, and a wrong weight, lineage, or pair collapse is of order one. The
// per-component runs in the same scalar agree bit for bit here.
TYPED_TEST(MixtureHistoryAxes, MatchTheFixedDoubleRunAndTheKalmanSmootherPerComponent)
{
    using Axis = TypeParam;
    using Scalar = typename Axis::Scalar;
    using Reference = MarksScenario<MarksAxis<FixedMarks, double>>;
    double const tolerance = std::is_same_v<Scalar, float> ? 5e-6 : 5e-15;

    auto const reference = Reference::smooth(3, reductions::keep(), true);
    auto const kept = MarksScenario<Axis>::smooth(3, reductions::keep(), true);
    ASSERT_EQ(kept.first.size(), 3u);
    EXPECT_EQ(kept.first.back().weights.size(), 8u);
    EXPECT_EQ(kept.second.weights.size(), 16u);
    expectSteps(kept.first, reference.first, tolerance);
    expectSteps({kept.second}, {reference.second}, tolerance);

    auto const collapsed = MarksScenario<Axis>::smooth(6, reductions::collapse(), false);
    auto const single = MarksScenario<Axis>::smoothEach(6);
    ASSERT_EQ(single.size(), 2u);
    for (std::size_t n = 0; n < 2; ++n)
    {
        auto expected = single[n];
        for (std::size_t k = 0; k < expected.size(); ++k)
        {
            expected[k].weights = {collapsed.second.weights[n]};
        }
        auto actual = std::vector<SmoothedStep>{};
        for (auto const & step : collapsed.first)
        {
            actual.push_back({{step.weights[n]}, {step.means[n]}, {step.covariances[n]}});
        }
        expectSteps(actual, expected, tolerance);
    }
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// A state replaced by a copy has no lineage, so the next record does not follow the one before,
// and the history refuses it; so does smoothing to such a state.
TEST(MixtureSmoothingDeathTest, HistoryRefusesALineageThatDoesNotFollow)
{
    auto filter = GaussianMixtureFilter{makeModel(), makePrior()};
    auto history = GaussianMixtureHistory<State>{};
    history.push(filter.propagateJoint(timeStep));
    history.push(filter.propagateJoint(timeStep));
    GaussianMixtureParams<State> const copy = filter.state();
    filter.state() = copy;
    EXPECT_DEATH(history.smooth(filter.state()), "the lineage must start");
    EXPECT_DEATH(history.push(filter.propagateJoint(timeStep)), "the lineage must start");
}
#endif

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// A fixed-lag history keeps at least one step, so a lag of zero is refused.
TEST(MixtureSmoothingDeathTest, HistoryRefusesALagOfZero)
{
    EXPECT_DEATH(GaussianMixtureHistory<State>{Lag{0}}, "keeps at least one step");
}
#endif
