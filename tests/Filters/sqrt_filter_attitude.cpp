// The square-root filters on an attitude (decisions.md [filters-and-recursions], [gaussian-forms]): on a state with a
// unit quaternion SqrtKalmanFilter and SqrtInfoFilter equal the Kalman filter's reset; and a model that returns its
// Jacobian with its step propagates by it in all three forms as differentiation would [returned-jacobians], and so
// does a fixed-step model of it with a sure input. The other cases are in sqrt_filters.cpp and
// sqrt_filter_methods.cpp, apart because the memory a test file takes to compile follows the filters it
// instantiates. Headers under test: Filters/SqrtKalmanFilter.h, Filters/SqrtInfoFilter.h, Models/FormSteps.h,
// Models/ProcessModel.h.

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"

#include <functional>

using namespace EmrysTest::FormFilters;

using Emrys::FixedStepModel;
using Emrys::InfoFilter;
using Emrys::KalmanFilter;
using Emrys::SqrtInfoFilter;
using Emrys::SqrtKalmanFilter;
using Emrys::toInfo;
using Emrys::toSqrt;
using Emrys::toSqrtInfo;

namespace methods = Emrys::methods;

namespace
{

// Whether a propagation of Model in GyroState by Method with the inputs Inputs goes by the Jacobian
// the function returns, with no differentiation, as a propagation over a step given at each call or
// over a fixed step of Model decides.
template <typename Method, typename Model, typename... Inputs>
constexpr bool propagatesByReturnedJacobian = Emrys::internal::propagatesByJacobian<
    Method,
    Emrys::internal::ResolvedProcess<
        decltype(Emrys::internal::
                     modelWith(std::cref(std::declval<Model const &>()), std::declval<Inputs const &>()...)),
        GyroState>>;

}  // namespace

// On a state with a unit quaternion both square-root filters equal the Kalman filter, whose update
// resets the covariance to the tangent space at the moved mean [covariance-reset]: the square-root form resets
// its factor, and the square-root information form moves its reference by the inverse Jacobian.
TEST(SqrtFilters, ResetOnAnAttitude)
{
    auto kalman = KalmanFilter{makeAttitudeModel(), makeAttitudeInitial()};
    auto root = SqrtKalmanFilter{makeAttitudeModel(), toSqrt(makeAttitudeInitial()).value()};
    auto info = SqrtInfoFilter{makeAttitudeModel(), toSqrtInfo(makeAttitudeInitial()).value()};
    for (int k = 1; k <= 4; ++k)
    {
        kalman.propagate(1.0);
        ASSERT_TRUE(root.propagate(1.0));
        ASSERT_TRUE(info.propagate(1.0));
        auto const expected = kalman.update(makeDirection(k));
        auto const fromRoot = root.update(makeDirection(k));
        auto const fromInfo = info.update(makeDirection(k));
        ASSERT_TRUE(expected && fromRoot && fromInfo);
        EXPECT_NEAR(fromRoot->logLikelihood(), expected->logLikelihood(), 1e-9);
        EXPECT_NEAR(fromInfo->logLikelihood(), expected->logLikelihood(), 1e-9);
        expectSameState(root.state(), kalman.state(), 1e-9);
        expectSameState(info.state(), kalman.state(), 1e-9);
    }
    EXPECT_NEAR(root.state().mean().head<4>().norm(), 1.0, 1e-14);
}

// A model that returns its Jacobian with its step [returned-jacobians], a gyroscope turning an
// attitude by a sure rate less a bias, propagates by that Jacobian under Linearized and needs no
// differentiation: the Kalman filter equals the one that differentiates the same model without it,
// to rounding, and both square-root filters equal the Kalman filter, over four steps of large turns
// with a direction update after each. An uncertain rate goes through the transform, which with no
// uncertainty in the rate gives the same propagation, and so does any method other than Linearized.
TEST(SqrtFilters, AReturnedJacobianMatchesDifferentiation)
{
    using Rate = Eigen::Vector3d;
    using SureRate = decltype(Emrys::sure<GyroRate>(Rate{}));
    using UncertainRate = GaussianParams<GyroRate>;
    using Model = decltype(makeGyroModel<GyroTurn>());
    using Differentiated = decltype(makeGyroModel<DifferentiatedGyroTurn>());
    static_assert(propagatesByReturnedJacobian<methods::Linearized, Model, SureRate>);
    static_assert(!propagatesByReturnedJacobian<methods::Linearized, Differentiated, SureRate>);
    static_assert(!propagatesByReturnedJacobian<methods::Linearized, Model, UncertainRate>);
    static_assert(!propagatesByReturnedJacobian<methods::Unscented<>, Model, SureRate>);

    auto const expectSame = [](GaussianParams<GyroState> const & actual, GaussianParams<GyroState> const & expected) {
        EXPECT_LT(Emrys::minus(GyroState{}, actual.mean(), expected.mean()).norm(), 1e-12);
        EXPECT_LT((actual.covarianceLower() - expected.covarianceLower()).norm(), 1e-12);
    };
    auto kalman = KalmanFilter{makeGyroModel<GyroTurn>(), makeGyroInitial()};
    auto differentiated = KalmanFilter{makeGyroModel<DifferentiatedGyroTurn>(), makeGyroInitial()};
    auto root = SqrtKalmanFilter{makeGyroModel<GyroTurn>(), toSqrt(makeGyroInitial()).value()};
    auto info = SqrtInfoFilter{makeGyroModel<GyroTurn>(), toSqrtInfo(makeGyroInitial()).value()};
    for (int k = 1; k <= 4; ++k)
    {
        Rate const turning = 0.4 * k * Rate{0.6, -0.3, 0.8};
        auto const rate = Emrys::sure<GyroRate>(turning);
        auto const uncertain = UncertainRate{turning, Eigen::Matrix3d::Zero()};
        auto const throughTheTransform =
            Emrys::propagate(methods::linearized(), kalman.state(), kalman.model(), 0.5, uncertain);
        kalman.propagate(0.5, rate);
        differentiated.propagate(0.5, rate);
        ASSERT_TRUE(root.propagate(0.5, rate));
        ASSERT_TRUE(info.propagate(0.5, rate));
        expectSame(differentiated.state(), kalman.state());
        expectSame(throughTheTransform, kalman.state());
        expectSameState(root.state(), kalman.state(), 1e-9);
        expectSameState(info.state(), kalman.state(), 1e-9);

        auto const direction = makeDirection<methods::Linearized, Attitude>(k);
        auto const expected = kalman.update(direction);
        auto const fromDifferentiated = differentiated.update(direction);
        auto const fromRoot = root.update(direction);
        auto const fromInfo = info.update(direction);
        ASSERT_TRUE(expected && fromDifferentiated && fromRoot && fromInfo);
        EXPECT_NEAR(fromDifferentiated->logLikelihood(), expected->logLikelihood(), 1e-9);
        EXPECT_NEAR(fromRoot->logLikelihood(), expected->logLikelihood(), 1e-9);
        EXPECT_NEAR(fromInfo->logLikelihood(), expected->logLikelihood(), 1e-9);
    }
}

// A fixed-step model whose function returns the Jacobian of its step [returned-jacobians] propagates
// by it with a sure input, as the same model given its step at each call does: the arithmetic is
// the same, the cached process noise being the model's own over the step, so the Kalman filter
// equals that filter exactly in place. propagate() equals it to rounding, since the compiler may
// fuse its multiply-adds otherwise, as GCC does on arm64, and so does the information filter.
// The fixed step differentiates where the function returns no Jacobian, a rate is
// uncertain, or the method is not Linearized, and differentiation gives the Jacobian to rounding.
// Four steps of large turns, with a direction update after each.
TEST(SqrtFilters, AFixedStepModelPropagatesByTheJacobianItsFunctionReturns)
{
    using Rate = Eigen::Vector3d;
    using SureRate = decltype(Emrys::sure<GyroRate>(Rate{}));
    using UncertainRate = GaussianParams<GyroRate>;
    using Model = decltype(makeGyroModel<GyroTurn>());
    using Fixed = FixedStepModel<GyroState, Model>;
    using Differentiated = FixedStepModel<GyroState, decltype(makeGyroModel<DifferentiatedGyroTurn>())>;
    using Unscented = FixedStepModel<GyroState, Model, methods::Unscented<>>;
    static_assert(!Fixed::ReadsOnlyState && !Fixed::FixesTransition);
    static_assert(propagatesByReturnedJacobian<Fixed::MethodType, Fixed::ModelType, SureRate>);
    static_assert(!propagatesByReturnedJacobian<Fixed::MethodType, Fixed::ModelType, UncertainRate>);
    static_assert(!propagatesByReturnedJacobian<Differentiated::MethodType, Differentiated::ModelType, SureRate>);
    static_assert(!propagatesByReturnedJacobian<Unscented::MethodType, Unscented::ModelType, SureRate>);

    constexpr double dt = 0.5;
    auto const fixed = Fixed{makeGyroModel<GyroTurn>(), GyroState{}, dt};
    auto const differentiatedModel = Differentiated{makeGyroModel<DifferentiatedGyroTurn>(), GyroState{}, dt};
    auto kalman = KalmanFilter{makeGyroModel<GyroTurn>(), makeGyroInitial()};
    auto fixedKalman = KalmanFilter{fixed, makeGyroInitial()};
    auto differentiated = KalmanFilter{differentiatedModel, makeGyroInitial()};
    auto info = InfoFilter{fixed, toInfo(makeGyroInitial()).value()};
    for (int k = 1; k <= 4; ++k)
    {
        auto const rate = Emrys::sure<GyroRate>(Rate{0.4 * k * Rate{0.6, -0.3, 0.8}});
        auto const returned = Emrys::propagate(fixedKalman.state(), fixed, rate);
        kalman.propagate(dt, rate);
        fixedKalman.propagate(rate);
        differentiated.propagate(rate);
        ASSERT_TRUE(info.propagate(rate));
        EXPECT_EQ(fixedKalman.state().mean(), kalman.state().mean());
        EXPECT_EQ(fixedKalman.state().covarianceLower(), kalman.state().covarianceLower());
        expectSameState(returned, kalman.state(), 1e-12);
        expectSameState(differentiated.state(), kalman.state(), 1e-12);
        expectSameState(info.state(), kalman.state(), 1e-9);

        auto const direction = makeDirection<methods::Linearized, Attitude>(k);
        ASSERT_TRUE(kalman.update(direction) && fixedKalman.update(direction));
        ASSERT_TRUE(differentiated.update(direction) && info.update(direction));
    }
}
