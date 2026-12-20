// A batched function called across the components of a mixture filter over the square-root form of the Gaussian
// (#66; [batched-functions], [gaussian-forms]): the mixture's propagation and its update call the function once over
// every component's mean or sigma points, and each component is, to within rounding, what a square-root filter gives it
// alone, calling the function once for it; a component that cannot take the step keeps its prior and gives the mixture
// its error, as it does alone.

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include "standard_policies.h"
#include "relative_difference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <execution>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::Composite;
using Emrys::GaussianError;
using Emrys::GaussianParams;
using Emrys::Linear;
using EmrysTest::agreesToRounding;
namespace methods = Emrys::methods;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Range : Linear<1>
{};

using State = Composite<Position, Velocity>;

// A level, alone, as a state.
struct Level : Linear<1>
{};

using Held = Composite<Level>;
using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

// The calls of the batched functions below and the columns they were given.
int calls = 0;
int calledColumns = 0;

void
resetCalls()
{
    calls = 0;
    calledColumns = 0;
}

GaussianParams<Linear<1>>
rangeNoise()
{
    return {Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.25}};
}

// A velocity turning at a rate proportional to the speed, batched.
auto
turnModel(Emrys::Batched batched)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            calledColumns += int(x.cols());
            auto const v = Emrys::block<Velocity>(inSpace, x);
            auto values = Emrys::values(y);
            Emrys::block<Position>(outSpace, values) = Emrys::block<Position>(inSpace, x) + T(dt) * v;
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                T const angle = T(0.1 * dt) * Eigen::numext::sqrt(T(v.col(j).squaredNorm()));
                T const c = Eigen::numext::cos(angle);
                T const s = Eigen::numext::sin(angle);
                Emrys::block<Velocity>(outSpace, values)(0, j) = c * v(0, j) - s * v(1, j);
                Emrys::block<Velocity>(outSpace, values)(1, j) = s * v(0, j) + c * v(1, j);
            }
        },
        batched,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05))
    );
}

// A velocity slowed by quadratic drag, v' = (1 - k dt |v|) v, batched, writing each point's Jacobian.
auto
quadraticDragModel(Emrys::Batched batched)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            ++calls;
            calledColumns += int(x.cols());
            constexpr double k = 0.2;
            auto const v = Emrys::block<Velocity>(inSpace, x);
            auto values = Emrys::values(y);
            Emrys::block<Position>(outSpace, values) = Emrys::block<Position>(inSpace, x) + dt * v;
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Eigen::Vector2d const vj = v.col(j);
                double const speed = vj.norm();
                Emrys::block<Velocity>(outSpace, values).col(j) = (1.0 - k * dt * speed) * vj;
                if (Emrys::wantsJacobian<Position>(y))
                {
                    Eigen::Matrix<double, 4, 2> position = Eigen::Matrix<double, 4, 2>::Zero();
                    position.topRows<2>().setIdentity();
                    Emrys::jacobian<Position>(y, j) = position;
                }
                if (Emrys::wantsJacobian<Velocity>(y))
                {
                    Eigen::Matrix<double, 4, 2> velocity = Eigen::Matrix<double, 4, 2>::Zero();
                    velocity.topRows<2>() = dt * Eigen::Matrix2d::Identity();
                    velocity.bottomRows<2>() =
                        (1.0 - k * dt * speed) * Eigen::Matrix2d::Identity() - (k * dt / speed) * vj * vj.transpose();
                    Emrys::jacobian<Velocity>(y, j) = velocity;
                }
            }
        },
        batched,
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05))
    );
}

// The range from the origin, batched, writing each point's Jacobian.
auto
rangeModel(Emrys::Batched batched)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            ++calls;
            calledColumns += int(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                double const range = p.col(j).norm();
                Emrys::values(y)(0, j) = range;
                if (Emrys::wantsJacobian<Position>(y))
                {
                    Emrys::jacobian<Position>(y, j) = (p.col(j) / range).transpose();
                }
            }
        },
        batched,
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// A sight of the position along a fixed line plus a term in the speed, batched, with the position, in which it is
// linear, in affine().
auto
affineSightModel(Emrys::Batched batched)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            calledColumns += int(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            auto const v = Emrys::block<Velocity>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = p(0, j) - T(0.5) * p(1, j) + T(0.1) * T(v.col(j).squaredNorm());
            }
        },
        batched,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise()),
        Emrys::affine(Emrys::path<Position>)
    );
}

// Three Gaussians over the state, each moving, with the same correlated covariance.
std::array<GaussianParams<State>, 3>
makeGaussians()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 4.0, 4.0, 1.0, 1.0;
    cov(0, 2) = cov(2, 0) = 1.2;
    cov(1, 3) = cov(3, 1) = -0.8;
    return {
        GaussianParams<State>{State{}, Vector4{3.0, 1.0, 1.0, 0.5}, cov},
        GaussianParams<State>{State{}, Vector4{-2.0, 4.0, 0.0, 1.5}, cov},
        GaussianParams<State>{State{}, Vector4{1.0, -3.0, -2.0, 0.5}, cov}
    };
}

// The three Gaussians in the square-root form, as a mixture with weights 0.2, 0.3, and 0.5.
Emrys::MixtureParams<Emrys::SqrtGaussian<State>>
makeMixture()
{
    auto mixture = Emrys::MixtureParams<Emrys::SqrtGaussian<State>>{State{}};
    auto const weights = std::array{0.2, 0.3, 0.5};
    auto const gaussians = makeGaussians();
    for (std::size_t i = 0; i < gaussians.size(); ++i)
    {
        mixture.add(std::log(weights[i]), Emrys::toSqrt(gaussians[i]).value());
    }
    return mixture;
}

// Whether two square-root forms hold the same numbers, to within rounding.
void
expectSame(Emrys::SqrtGaussianParams<State> const & a, Emrys::SqrtGaussianParams<State> const & b, Eigen::Index i)
{
    EXPECT_TRUE(agreesToRounding(a.mean(), b.mean())) << i;
    EXPECT_TRUE(agreesToRounding(a.root(), b.root())) << i;
}

constexpr double timeStep = 0.5;

// Propagates the mixture of makeMixture() by \a method through \a model(batched()), and checks that it calls the
// function \a expectedCalls times over \a columns columns, and that each component is, to within rounding, what a
// square-root filter gives it alone, under Sequential and, where the library runs it, in parallel: the propagated
// component, or the prior where the filter alone fails, with the mixture then failing with that error.
template <typename Model, typename Method>
void
checkPropagation(Model const & model, Method const & method, int expectedCalls, int columns)
{
    auto const mixture = makeMixture();
    auto const check = [&](auto const & policy) {
        auto filter = Emrys::MixtureFilter{model(Emrys::batched()), mixture, method};
        resetCalls();
        auto const propagated = filter.propagate(policy, timeStep);
        EXPECT_EQ(calls, expectedCalls);
        EXPECT_EQ(calledColumns, columns);
        auto failure = std::optional<GaussianError>{};
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            auto alone = Emrys::SqrtKalmanFilter{model(Emrys::batched()), mixture[i].component, method};
            if (auto const moved = alone.propagate(timeStep); !moved && !failure)
            {
                failure = moved.error();
            }
            expectSame(filter.state()[i].component, alone.state(), i);
        }
        EXPECT_EQ(propagated.has_value(), !failure);
        if (failure && !propagated)
        {
            EXPECT_EQ(propagated.error(), *failure);
        }
    };
    check(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    check(std::execution::par);
#endif
}

// Updates the mixture of makeMixture() by \a method through \a measurement(batched), and checks that the update calls
// the function \a expectedCalls times over \a columns columns, and that each component is, to within rounding, what a
// square-root filter's update gives it alone, and the mixture's weights and log-likelihood those at batched(1), under
// Sequential and, where the library runs it, in parallel.
template <typename MeasurementModel, typename Method>
void
checkUpdate(MeasurementModel const & measurement, Method const & method, int expectedCalls, int columns)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const run = [&](Emrys::Batched batched, auto const & policy) {
        auto filter = Emrys::MixtureFilter{turnModel(batched), makeMixture(), method};
        resetCalls();
        auto const updated = filter.update(policy, observe(method, measurement(batched), z));
        EXPECT_TRUE(updated.has_value());
        return std::pair{std::move(filter), updated.has_value() ? updated->logLikelihood() : 0.0};
    };
    auto const [single, singleLogLikelihood] = run(Emrys::batched(1), Emrys::execution::sequential);
    auto const check = [&](auto const & policy) {
        auto const [whole, logLikelihood] = run(Emrys::batched(), policy);
        EXPECT_EQ(calls, expectedCalls);
        EXPECT_EQ(calledColumns, columns);
        EXPECT_TRUE(agreesToRounding(logLikelihood, singleLogLikelihood));
        for (Eigen::Index i = 0; i < whole.state().size(); ++i)
        {
            EXPECT_TRUE(agreesToRounding(whole.state()[i].logWeight, single.state()[i].logWeight)) << i;
            expectSame(whole.state()[i].component, single.state()[i].component, i);
        }
    };
    check(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    check(std::execution::par);
#endif
    auto const mixture = makeMixture();
    for (Eigen::Index i = 0; i < mixture.size(); ++i)
    {
        auto alone = Emrys::SqrtKalmanFilter{turnModel(Emrys::batched()), mixture[i].component, method};
        ASSERT_TRUE(alone.update(observe(method, measurement(Emrys::batched()), z)).has_value());
        expectSame(single.state()[i].component, alone.state(), i);
    }
}

}  // namespace

// A mixture filter over the square-root form propagates its three components by Linearized through the Jacobians a
// batched model writes in one call of a column per component, and by the unscented and cubature transforms in one
// call over every component's points, each spread from its own factor, and by DD1 and DD2 likewise, each component's
// factors stacked from its own outputs; under an unscented transform whose center weight is negative, as it is with
// alpha = 0.5 and beta = 0, the factor of a component whose covariance is not positive definite fails as it does
// alone.
TEST(BatchedForms, SqrtMixtureFilterPropagatesInOneCall)
{
    checkPropagation(quadraticDragModel, methods::linearized(), 1, 3);
    checkPropagation(turnModel, methods::unscented(), 1, 3 * 9);
    checkPropagation(turnModel, methods::cubature(), 1, 3 * 8);
    checkPropagation(turnModel, methods::unscented<0.5, 0.0>(), 1, 3 * 9);
    checkPropagation(turnModel, methods::dividedDifference<1>(), 1, 3 * 9);
    checkPropagation(turnModel, methods::dividedDifference<2>(), 1, 3 * 9);
}

// A level clamped below at zero with no noise, batched: under the unscented transform with alpha = 0.5 and beta = 0,
// whose center weight is negative, a Gaussian whose points all lie below zero moves to a covariance of zero, which has
// no factor, and one above zero keeps its own.
TEST(BatchedForms, SqrtComponentThatCannotFactorKeepsItsPrior)
{
    auto const clamp = [](Emrys::Batched batched) {
        return Emrys::processModel(
            [](auto const &, auto const &, auto const & x, double, auto & y) {
                using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
                ++calls;
                calledColumns += int(x.cols());
                for (Eigen::Index j = 0; j < x.cols(); ++j)
                {
                    Emrys::values(y)(0, j) = x(0, j) > T(0) ? x(0, j) : T(0);
                }
            },
            batched,
            Emrys::reads(Emrys::path<Level>),
            Emrys::writes(Emrys::path<Level>),
            Emrys::continuousNoise(Emrys::on<Level>(0.0))
        );
    };
    using Vector1 = Eigen::Matrix<double, 1, 1>;
    auto mixture = Emrys::MixtureParams<Emrys::SqrtGaussian<Held>>{Held{}};
    for (double const mean : {5.0, -10.0, 8.0})
    {
        mixture.add(
            std::log(1.0 / 3.0),
            Emrys::toSqrt(GaussianParams<Held>{Held{}, Vector1{mean}, Vector1{1.0}}).value()
        );
    }
    auto const method = methods::unscented<0.5, 0.0>();
    auto filter = Emrys::MixtureFilter{clamp(Emrys::batched()), mixture, method};
    resetCalls();
    auto const propagated = filter.propagate(timeStep);
    ASSERT_FALSE(propagated.has_value());
    EXPECT_EQ(propagated.error(), GaussianError::NotPositiveDefinite);
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(calledColumns, 3 * 3);
    for (Eigen::Index i = 0; i < mixture.size(); ++i)
    {
        auto alone = Emrys::SqrtKalmanFilter{clamp(Emrys::batched()), mixture[i].component, method};
        EXPECT_EQ(alone.propagate(timeStep).has_value(), i != 1) << i;
        EXPECT_TRUE(agreesToRounding(filter.state()[i].component.mean(), alone.state().mean())) << i;
        EXPECT_TRUE(agreesToRounding(filter.state()[i].component.root(), alone.state().root())) << i;
    }
    EXPECT_EQ(filter.state()[1].component.mean(), mixture[1].component.mean());
}

// Over a fixed step, a mixture filter over the square-root form propagates in one call likewise.
TEST(BatchedForms, SqrtMixtureFilterOverAFixedStepPropagatesInOneCall)
{
    auto const step = [] {
        return Emrys::fixedStep(turnModel(Emrys::batched()), timeStep, methods::unscented());
    };
    auto const mixture = makeMixture();
    auto filter = Emrys::MixtureFilter{step(), mixture};
    resetCalls();
    ASSERT_TRUE(filter.propagate().has_value());
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(calledColumns, 3 * 9);
    for (Eigen::Index i = 0; i < mixture.size(); ++i)
    {
        auto alone = Emrys::SqrtKalmanFilter{step(), mixture[i].component};
        ASSERT_TRUE(alone.propagate().has_value());
        expectSame(filter.state()[i].component, alone.state(), i);
    }
}

// A mixture filter over the square-root form updates its three components by Linearized through the Jacobians a
// batched range model writes in one call of a column per component, and by the unscented and cubature transforms,
// DD1, and DD2 in one call over every component's points, each spread from the rows of its own factor at the
// position.
TEST(BatchedForms, SqrtMixtureFilterUpdatesInOneCall)
{
    checkUpdate(rangeModel, methods::linearized(), 1, 3);
    checkUpdate(rangeModel, methods::unscented(), 1, 3 * 5);
    checkUpdate(rangeModel, methods::cubature(), 1, 3 * 4);
    checkUpdate(rangeModel, methods::dividedDifference<1>(), 1, 3 * 5);
    checkUpdate(rangeModel, methods::dividedDifference<2>(), 1, 3 * 5);
}

// With the position in affine(), the square-root form's update factors it out of the points as it does alone, its
// points over the velocity, 2 * 2 + 1 per component, in one call.
TEST(BatchedForms, SqrtMixtureFilterUpdatesWithAffineCoordinatesFactoredOut)
{
    checkUpdate(affineSightModel, methods::unscented(), 1, 3 * 5);
}

// The square-root form's Iterated update runs in rounds over the components: each round one call at the iterates of
// the components still iterating, and a last one at every component's last iterate, so as many calls as the most
// evaluations one component's update makes alone, and as many columns, times the points, as all of theirs; under
// Sequential and in parallel; at batched(1) the components and the log-likelihood agree to within rounding, and each
// component is the one a square-root Kalman filter gives it.
TEST(BatchedForms, SqrtMixtureFilterUpdatesByIteratedInRounds)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const check = [&](auto const & method, int points) {
        auto const mixture = makeMixture();
        int most = 0;
        int all = 0;
        auto alone = std::vector<Emrys::SqrtGaussianParams<State>>{};
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            auto filter =
                Emrys::SqrtKalmanFilter{turnModel(Emrys::batched()), mixture[i].component, methods::linearized()};
            resetCalls();
            ASSERT_TRUE(filter.update(observe(method, rangeModel(Emrys::batched()), z)).has_value());
            most = std::max(most, calls);
            all += calls;
            alone.push_back(filter.state());
        }
        EXPECT_GT(most, 2);
        auto const run = [&](Emrys::Batched batched, auto const & policy) {
            auto filter = Emrys::MixtureFilter{turnModel(batched), makeMixture(), methods::linearized()};
            resetCalls();
            auto const updated = filter.update(policy, observe(method, rangeModel(batched), z));
            EXPECT_TRUE(updated.has_value());
            return std::pair{std::move(filter), updated.has_value() ? updated->logLikelihood() : 0.0};
        };
        auto const [single, singleLogLikelihood] = run(Emrys::batched(1), Emrys::execution::sequential);
        EXPECT_EQ(calls, all * points);
        auto const compare = [&](auto const & policy) {
            auto const [whole, logLikelihood] = run(Emrys::batched(), policy);
            EXPECT_EQ(calls, most);
            EXPECT_EQ(calledColumns, all * points);
            EXPECT_TRUE(agreesToRounding(logLikelihood, singleLogLikelihood));
            for (Eigen::Index i = 0; i < whole.state().size(); ++i)
            {
                EXPECT_TRUE(agreesToRounding(whole.state()[i].logWeight, single.state()[i].logWeight)) << i;
                expectSame(whole.state()[i].component, single.state()[i].component, i);
            }
        };
        compare(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
        compare(std::execution::par);
#endif
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            expectSame(single.state()[i].component, alone[std::size_t(i)], i);
        }
    };
    check(methods::iterated(methods::linearized(), {.tolerance = 1e-9, .maxIterations = 8}), 1);
    check(methods::iterated(methods::unscented(), {.tolerance = 1e-9, .maxIterations = 8}), 5);
    check(methods::iterated(methods::cubature(), {.tolerance = 1e-9, .maxIterations = 3}), 4);
}
