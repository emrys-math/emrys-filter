// A batched function called across the components of a mixture filter over the square-root form of the Gaussian
// (#66; [batched-functions], [gaussian-forms]): the mixture's propagation calls the function once over every
// component's mean or sigma points, and each component is, to within rounding, what a square-root filter gives it
// alone, calling the function once for it; a component that cannot take the step keeps its prior and gives the mixture
// its error, as it does alone. The update is in batched_form_updates.cpp.

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include "standard_policies.h"
#include "relative_difference.h"
#include "Models/batched_forms_problem.h"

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
using namespace EmrysTest::BatchedForms;

namespace
{

// A level, alone, as a state.
struct Level : Linear<1>
{};

using Held = Composite<Level>;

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
