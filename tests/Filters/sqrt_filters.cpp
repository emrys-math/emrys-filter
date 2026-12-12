// The square-root filters (decisions.md [filters-and-recursions], [gaussian-forms]): SqrtKalmanFilter
// and SqrtInfoFilter deduce their types and run the Kalman recursion's steps on their forms; on an affine model and on
// a range-bearing measurement they equal KalmanFilter under Linearized, Unscented, and the sigma-point sets
// (Cubature, SphericalSimplex, GaussHermite), spread from each form's axes ([sigma-point-axes]), with a fixed-step
// model too, in state, log-likelihood, and NIS; on a
// measurement far more precise than the prior they stay positive definite where the covariance
// form's posterior variance is exactly zero; the square-root Kalman filter equals KalmanFilter on a
// measurement with more outputs than the state has differences, with correlated noise and with a
// noiseless reading; the square-root information filter propagates from no
// information at all, where the information filter cannot, and reaches the least-squares estimate;
// an Unscented with a negative center weight propagates through the factorized covariance; and on a
// state with a unit quaternion both equal the Kalman filter's reset; and a model that returns its
// Jacobian with its step propagates by it in all three forms as differentiation would
// [returned-jacobians], and so does a fixed-step model of it with a sure input. A propagation through a
// transition with no inverse fails in each form that needs the inverse or the covariance it
// leaves, and an IMM and a mixture filter over the square-root form fail with it. Headers under
// test: Filters/SqrtKalmanFilter.h, Filters/SqrtInfoFilter.h, Models/FormSteps.h,
// Models/ProcessModel.h, Filters/ImmFilter.h, Filters/MixtureFilter.h.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Discrete.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "user_policies.h"

#include <Eigen/LU>

#include <cmath>
#include <type_traits>

using namespace EmrysTest::FormFilters;

using Emrys::FixedStepModel;
using Emrys::GaussianError;
using Emrys::InfoFilter;
using Emrys::KalmanFilter;
using Emrys::SqrtGaussianParams;
using Emrys::SqrtInfoFilter;
using Emrys::SqrtInfoGaussianParams;
using Emrys::SqrtKalmanFilter;
using Emrys::toGaussian;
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

namespace
{

template <typename Method>
class SqrtFilterMethodTest : public ::testing::Test
{};

using Methods = ::testing::Types<
    methods::Linearized,
    methods::Unscented<>,
    Emrys::methods::Cubature,
    Emrys::methods::SphericalSimplex<>,
    Emrys::methods::GaussHermite<3>>;

// Runs steps of a position fix by method on the Kalman filter and on both square-root filters,
// propagating each with propagate, and checks their states, log-likelihoods, and NIS against the
// Kalman filter's at each step.
template <typename Kalman, typename Root, typename Info, typename Method, typename Propagate>
void
expectBothMatchTheKalmanFilter(
    Kalman & kalman,
    Root & root,
    Info & info,
    Method const & method,
    Propagate propagate,
    int steps,
    double tolerance
)
{
    for (int k = 1; k <= steps; ++k)
    {
        propagate(kalman);
        ASSERT_TRUE(propagate(root));
        ASSERT_TRUE(propagate(info));
        auto const expected = kalman.update(makeFix(fixAt(k), method));
        auto const fromRoot = root.update(makeFix(fixAt(k), method));
        auto const fromInfo = info.update(makeFix(fixAt(k), method));
        ASSERT_TRUE(expected && fromRoot && fromInfo);
        EXPECT_TRUE(fromRoot->accepted && fromInfo->accepted);
        EXPECT_NEAR(fromRoot->logLikelihood(), expected->logLikelihood(), tolerance);
        EXPECT_NEAR(fromInfo->logLikelihood(), expected->logLikelihood(), tolerance);
        EXPECT_NEAR(fromRoot->branches[0].nis(), expected->branches[0].nis(), tolerance);
        EXPECT_NEAR(fromInfo->branches[0].nis(), expected->branches[0].nis(), tolerance);
        expectSameState(root.state(), kalman.state(), tolerance);
        expectSameState(info.state(), kalman.state(), tolerance);
    }
}

// expectBothMatchTheKalmanFilter() over a model that takes a step, on filters propagating by method.
template <typename Model, typename Method>
void
expectBothMatchOverTheStep(Model const & model, Method const & method, int steps, double tolerance)
{
    auto kalman = KalmanFilter{model, makeInitial(), method};
    auto root = SqrtKalmanFilter{model, toSqrt(makeInitial()).value(), method};
    auto info = SqrtInfoFilter{model, toSqrtInfo(makeInitial()).value(), method};
    expectBothMatchTheKalmanFilter(
        kalman,
        root,
        info,
        method,
        [](auto & filter) {
            return filter.propagate(timeStep);
        },
        steps,
        tolerance
    );
}

}  // namespace

TYPED_TEST_SUITE(SqrtFilterMethodTest, Methods);

// The input a measurement reads from a square-root form holds the root and forms the covariance
// S S^T only on request, which reads its lower triangle.
TEST(SqrtFilters, ARootInputFormsItsCovarianceOnRequest)
{
    Eigen::Matrix2d const root{{2.0, 0.0}, {0.5, 1.0}};
    auto const input =
        Emrys::internal::RootInput<Emrys::Linear<2>, double>{Emrys::Linear<2>{}, Eigen::Vector2d{1.0, -1.0}, root};
    EXPECT_EQ(input.root(), root);
    Eigen::Matrix2d const covariance = input.covarianceLower();
    Eigen::Matrix2d const expected = root * root.transpose();
    EXPECT_TRUE(covariance.triangularView<Eigen::Lower>().toDenseMatrix().isApprox(
        expected.triangularView<Eigen::Lower>().toDenseMatrix(),
        1e-15
    ));
}

// The deduction guides pick the space, model, and method for both filters, with a fixed-step
// model's own; the states are the forms; and the initial factor is the Gaussian's Cholesky
// factor.
TEST(SqrtFilters, DeduceTheirTypesAndHoldTheirParts)
{
    auto root = SqrtKalmanFilter{makeModel(), toSqrt(makeInitial()).value()};
    static_assert(std::is_same_v<decltype(root), SqrtKalmanFilter<State, decltype(makeModel()), methods::Linearized>>);
    static_assert(std::is_same_v<decltype(root)::StateType, SqrtGaussianParams<State>>);
    auto const unscented = SqrtKalmanFilter{makeModel(), toSqrt(makeInitial()).value(), methods::unscented<0.5>()};
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(unscented.method())>, methods::Unscented<0.5>>);
    EXPECT_EQ(root.state().root(), Eigen::Matrix4d{makeInitial().covarianceLower().llt().matrixL()});

    auto info = SqrtInfoFilter{makeModel(), toSqrtInfo(makeInitial()).value()};
    static_assert(std::is_same_v<decltype(info), SqrtInfoFilter<State, decltype(makeModel()), methods::Linearized>>);
    static_assert(std::is_same_v<decltype(info)::StateType, SqrtInfoGaussianParams<State>>);
    auto const fixed = FixedStepModel{makeModel(), State{}, timeStep, methods::unscented()};
    auto fixedFilter = SqrtInfoFilter{fixed, toSqrtInfo(makeInitial()).value()};
    static_assert(std::is_same_v<decltype(fixedFilter)::MethodType, methods::Unscented<>>);
    EXPECT_TRUE(info.state().precision()->isApprox(makeInitial().covarianceLower().inverse(), 1e-12));
}

// Over five fixes, each method's propagate() and update() in both square-root filters equal the
// Kalman filter's state, log-likelihood, and NIS to rounding: the triangularizations factor the
// same covariances the Kalman filter forms.
TYPED_TEST(SqrtFilterMethodTest, MatchTheKalmanFilterOnAnAffineModel)
{
    expectBothMatchOverTheStep(makeModel(), TypeParam{}, 5, 1e-10);
}

// Alternating a fix with a range-bearing measurement, whose innovation has a periodic bearing,
// each form filter agrees to rounding under each method with the Kalman filter spread from the form's own axes
// ([sigma-point-axes]): the square-root filter with the Kalman filter itself, both spreading from the Cholesky factor,
// which the covariance form factorizes and the square-root form holds; and the two information filters with the
// Kalman filter spread from the upper-triangular root, R^-1, which they hold. The spherical simplex, whose result turns
// with the root more than the symmetric sets' do, shows it most.
TYPED_TEST(SqrtFilterMethodTest, MatchTheKalmanFilterOnRangeBearing)
{
    double const kalmanTolerance = 1e-9;
    auto const upper = spreadAsIn<SqrtInfoGaussianParams<State>>(TypeParam{});
    auto kalman = KalmanFilter{makeModel(), makeInitial(), TypeParam{}};
    auto upperKalman = KalmanFilter{makeModel(), makeInitial(), upper};
    auto root = SqrtKalmanFilter{makeModel(), toSqrt(makeInitial()).value(), TypeParam{}};
    auto rootInfo = SqrtInfoFilter{makeModel(), toSqrtInfo(makeInitial()).value(), TypeParam{}};
    auto info = InfoFilter{makeModel(), toInfo(makeInitial()).value(), TypeParam{}};
    for (int k = 1; k <= 6; ++k)
    {
        kalman.propagate(timeStep);
        upperKalman.propagate(timeStep);
        ASSERT_TRUE(root.propagate(timeStep));
        ASSERT_TRUE(rootInfo.propagate(timeStep));
        ASSERT_TRUE(info.propagate(timeStep));
        if (k % 2 == 0)
        {
            auto const expected = kalman.update(makeRangeBearing(rangeBearingAt(k), TypeParam{}));
            auto const upperExpected = upperKalman.update(makeRangeBearing(rangeBearingAt(k), upper));
            auto const fromRoot = root.update(makeRangeBearing(rangeBearingAt(k), TypeParam{}));
            auto const fromRootInfo = rootInfo.update(makeRangeBearing(rangeBearingAt(k), TypeParam{}));
            auto const fromInfo = info.update(makeRangeBearing(rangeBearingAt(k), TypeParam{}));
            ASSERT_TRUE(expected && upperExpected && fromRoot && fromRootInfo && fromInfo);
            EXPECT_NEAR(fromRoot->logLikelihood(), expected->logLikelihood(), kalmanTolerance);
            EXPECT_NEAR(fromRootInfo->logLikelihood(), upperExpected->logLikelihood(), kalmanTolerance);
            EXPECT_NEAR(fromInfo->logLikelihood(), upperExpected->logLikelihood(), kalmanTolerance);
        }
        else
        {
            ASSERT_TRUE(kalman.update(makeFix(fixAt(k), TypeParam{})));
            ASSERT_TRUE(upperKalman.update(makeFix(fixAt(k), upper)));
            ASSERT_TRUE(root.update(makeFix(fixAt(k), TypeParam{})));
            ASSERT_TRUE(rootInfo.update(makeFix(fixAt(k), TypeParam{})));
            ASSERT_TRUE(info.update(makeFix(fixAt(k), TypeParam{})));
        }
        expectSameState(root.state(), kalman.state(), kalmanTolerance);
        expectSameState(rootInfo.state(), upperKalman.state(), kalmanTolerance);
        expectSameState(info.state(), upperKalman.state(), kalmanTolerance);
    }
}

// With a FixedStepModel both filters take the model's method and propagate over its step, matching
// the Kalman filter under the cached transition, whose factor is triangularized directly, and
// under Unscented.
TEST(SqrtFilters, AFixedStepModelMatchesTheKalmanFilter)
{
    auto const check = [](auto const & model, auto const & method) {
        auto kalman = KalmanFilter{model, makeInitial()};
        auto root = SqrtKalmanFilter{model, toSqrt(makeInitial()).value()};
        auto info = SqrtInfoFilter{model, toSqrtInfo(makeInitial()).value()};
        expectBothMatchTheKalmanFilter(
            kalman,
            root,
            info,
            method,
            [](auto & filter) {
                return filter.propagate();
            },
            4,
            1e-10
        );
    };
    check(FixedStepModel{makeModel(), State{}, timeStep}, methods::linearized());
    check(FixedStepModel{makeModel(), State{}, timeStep, methods::unscented<0.5>()}, methods::unscented<0.5>());
}

// A fix with variance 1e-12 on a prior with variance 1e6, the example of [covariance-update-forms]: the covariance
// form's standard update subtracts to a posterior variance of exactly zero, so the Gaussian has no density, while the
// square-root forms keep the posterior variance at 1e-12 to the digits the factor carries, and the information form
// adds precisions and does too.
TEST(SqrtFilters, StayPositiveDefiniteWhereTheCovarianceFormCannot)
{
    Matrix4 cov = Matrix4::Identity();
    cov(0, 0) = cov(1, 1) = 1e6;
    auto const prior = GaussianParams<State>{State{}, Vector4::Zero(), cov};
    Eigen::Matrix2d const precise = 1e-12 * Eigen::Matrix2d::Identity();
    auto const z = Eigen::Vector2d{3.0, -2.0};

    auto kalman = KalmanFilter{makeModel(), prior};
    ASSERT_TRUE(kalman.update(makeFix<Position>(z, methods::linearized(), precise)));
    EXPECT_EQ(kalman.state().covarianceLower()(0, 0), 0.0);
    EXPECT_EQ(kalman.state().toDensity().error(), GaussianError::NotPositiveDefinite);

    auto root = SqrtKalmanFilter{makeModel(), toSqrt(prior).value()};
    ASSERT_TRUE(root.update(makeFix<Position>(z, methods::linearized(), precise)));
    EXPECT_NEAR(root.state().covariance().value()(0, 0), 1e-12, 1e-15);
    EXPECT_TRUE(root.state().toDensity().has_value());
    EXPECT_TRUE(root.state().mean().head<2>().isApprox(z, 1e-12));

    auto rootInfo = SqrtInfoFilter{makeModel(), toSqrtInfo(prior).value()};
    ASSERT_TRUE(rootInfo.update(makeFix<Position>(z, methods::linearized(), precise)));
    EXPECT_NEAR(rootInfo.state().covariance().value()(0, 0), 1e-12, 1e-15);
    EXPECT_TRUE(rootInfo.state().mean()->head<2>().isApprox(z, 1e-12));

    auto info = InfoFilter{makeModel(), toInfo(prior).value()};
    ASSERT_TRUE(info.update(makeFix<Position>(z, methods::linearized(), precise)));
    EXPECT_NEAR(info.state().covariance().value()(0, 0), 1e-12, 1e-15);
}

// A measurement with more outputs than the state has differences, six readings of the whole state
// through a dense matrix, folds into the square-root form as the Kalman filter updates, the fold
// taking in one column of the noise's root at a time: with a correlated noise, rooted by its
// Cholesky factor, and with one reading noiseless, whose pivoted root is triangularized first.
TEST(SqrtFilters, MoreOutputsThanDifferencesMatchTheKalmanFilter)
{
    using Readings = Linear<6>;
    using Vector6 = Eigen::Matrix<double, 6, 1>;
    using Matrix6 = Eigen::Matrix<double, 6, 6>;
    Eigen::Matrix<double, 6, 4> const a{
        {1.0, 0.0, 0.5, 0.0},
        {0.0, 1.0, 0.0, -0.3},
        {0.7, 0.2, 0.0, 0.0},
        {0.0, 0.0, 1.0, 0.4},
        {-0.2, 0.9, 0.0, 1.0},
        {0.3, 0.3, 0.3, 0.3}
    };
    Eigen::Matrix<double, 6, 3> const
        shape{{0.5, 0.1, 0.0}, {0.2, 0.4, 0.1}, {0.0, 0.3, 0.6}, {-0.1, 0.0, 0.2}, {0.3, -0.2, 0.0}, {0.0, 0.1, 0.4}};
    Matrix6 const correlated = shape * shape.transpose() + 0.2 * Matrix6::Identity();
    // The third reading without noise: the Cholesky factorization meets a zero pivot there.
    Matrix6 semidefinite = correlated;
    semidefinite.row(2).setZero();
    semidefinite.col(2).setZero();
    ASSERT_FALSE(Emrys::roots::Cholesky{}.root(semidefinite).has_value());
    for (Matrix6 const & r : {correlated, semidefinite})
    {
        auto const model = measurementModel(
            [a]<typename T>(auto const &, auto const &, auto const & x) {
                Eigen::Matrix<T, 6, 1> y = a.template cast<T>() * x;
                return y;
            },
            outputSpace(Readings{}),
            additiveNoise(GaussianParams<Readings>{Vector6::Zero(), r})
        );
        auto kalman = KalmanFilter{makeModel(), makeInitial()};
        auto root = SqrtKalmanFilter{makeModel(), toSqrt(makeInitial()).value()};
        for (int k = 1; k <= 4; ++k)
        {
            kalman.propagate(timeStep);
            ASSERT_TRUE(root.propagate(timeStep));
            Vector6 const z = a * Vector4{fixAt(k)(0), fixAt(k)(1), 1.0, 0.5} + 0.1 * Vector6::Constant(double(k));
            auto const expected = kalman.update(observe(methods::linearized(), model, z));
            auto const fromRoot = root.update(observe(methods::linearized(), model, z));
            ASSERT_TRUE(expected && fromRoot);
            EXPECT_NEAR(fromRoot->logLikelihood(), expected->logLikelihood(), 1e-9);
            EXPECT_NEAR(fromRoot->branches[0].nis(), expected->branches[0].nis(), 1e-9);
            expectSameState(root.state(), kalman.state(), 1e-9);
        }
    }
}

// From no information at all (R = 0) and with no process noise, the square-root information
// filter propagates through the inverse transition, takes a fix, propagates, and takes another, and
// then holds the least-squares estimate of the two fixes, x_2 = (z_2, (z_2 - z_1) / dt) with
// covariance (H^T R^{-1} H)^{-1} for H = [[I, -dt I], [I, 0]], computed here in plain Eigen. The
// first innovation has infinite covariance and a zero NIS; the information filter cannot propagate
// from the same start.
TEST(SqrtFilters, TheSqrtInfoFilterPropagatesFromNoInfo)
{
    auto const first = Eigen::Vector2d{1.0, 2.0};
    auto const second = Eigen::Vector2d{2.0, 2.5};
    auto filter = SqrtInfoFilter{
        makeModel(0.0),
        SqrtInfoGaussianParams<State>{Vector4::Zero(), Matrix4::Zero(), Vector4::Zero()}
    };
    auto const flat = filter.update(makeFix<Position>(first));
    ASSERT_TRUE(flat);
    EXPECT_TRUE(std::isinf(flat->logLikelihood()) && flat->logLikelihood() < 0);
    EXPECT_NEAR(flat->branches[0].nis(), 0.0, 1e-20);
    EXPECT_EQ(filter.state().mean().error(), GaussianError::Singular);
    ASSERT_TRUE(filter.propagate(timeStep));
    EXPECT_EQ(filter.state().mean().error(), GaussianError::Singular);
    auto const determined = filter.update(makeFix<Position>(second));
    ASSERT_TRUE(determined);
    EXPECT_NEAR(determined->branches[0].nis(), 0.0, 1e-20);

    auto expected = Vector4{};
    expected << second, (second - first) / timeStep;
    Eigen::Matrix4d h = Eigen::Matrix4d::Zero();
    h.topLeftCorner<2, 2>() = Eigen::Matrix2d::Identity();
    h.topRightCorner<2, 2>() = -timeStep * Eigen::Matrix2d::Identity();
    h.bottomLeftCorner<2, 2>() = Eigen::Matrix2d::Identity();
    Matrix4 r = Matrix4::Zero();
    r.topLeftCorner<2, 2>() = fixNoise;
    r.bottomRightCorner<2, 2>() = fixNoise;
    Matrix4 const expectedCov = (h.transpose() * r.inverse() * h).inverse();
    EXPECT_TRUE(filter.state().mean()->isApprox(expected, 1e-12));
    EXPECT_TRUE(filter.state().covariance()->isApprox(expectedCov, 1e-10));

    auto info =
        InfoFilter{makeModel(0.0), Emrys::InfoGaussianParams<State>{Vector4::Zero(), Matrix4::Zero(), Vector4::Zero()}};
    ASSERT_TRUE(info.update(makeFix<Position>(first)));
    EXPECT_EQ(info.propagate(timeStep).error(), GaussianError::Singular);
}

namespace
{

struct Level : Emrys::Linear<1>
{};

using Held = Emrys::Composite<Level>;

struct Only
{};

struct Single : Emrys::Named<Only>
{};

using Vector1 = Eigen::Matrix<double, 1, 1>;

// A model that forgets its value at every step, x' = 0, with noise of spectral density
// `density`: affine in its block and returning its Jacobian, zero, so that a fixed step caches a
// transition that has no inverse.
auto
forget(double density)
{
    return Emrys::processModel(
        []<typename T>(auto const &, auto const &, auto const &, auto, auto & output) {
            Emrys::value(output) = Eigen::Matrix<T, 1, 1>{T(0)};
            if (Emrys::wantsJacobians(output))
            {
                Emrys::jacobian(output) = Vector1{0.0};
            }
        },
        Emrys::writesJacobians(),
        reads(path<Level>),
        Emrys::writes(path<Level>),
        Emrys::affine(path<Level>),
        Emrys::continuousNoise(Emrys::on<Level>(density))
    );
}

}  // namespace

// A propagation through a transition with no inverse fails where a form needs one or needs the
// covariance it leaves: the square-root information form inverts the transition, and a fixed step
// caches no inverse; without noise the propagation has no covariance, which the information forms
// cannot hold and the square-root form cannot factor under sigma points with a negative center
// weight, which form it, nor can an IMM or a mixture filter over it; and an information form
// with no information has no Gaussian for sigma points to move.
TEST(SqrtFilters, PropagationsThroughASingularTransitionFail)
{
    auto const prior = Emrys::GaussianParams<Held>{Held{}, Vector1{1.0}, Vector1{2.0}};
    auto const noisy = forget(0.5);
    auto const exact = forget(0.0);

    auto rootInfo = SqrtInfoFilter{noisy, toSqrtInfo(prior).value()};
    EXPECT_EQ(rootInfo.propagate(1.0).error(), GaussianError::Singular);
    auto fixedRootInfo = SqrtInfoFilter{FixedStepModel{noisy, Held{}, 1.0}, toSqrtInfo(prior).value()};
    EXPECT_FALSE(fixedRootInfo.model().transitionInverse());
    EXPECT_EQ(fixedRootInfo.propagate().error(), GaussianError::Singular);

    auto info = InfoFilter{exact, toInfo(prior).value(), methods::unscented()};
    EXPECT_FALSE(info.propagate(1.0));
    auto fixedInfo = InfoFilter{FixedStepModel{exact, Held{}, 1.0, methods::unscented()}, toInfo(prior).value()};
    EXPECT_FALSE(fixedInfo.propagate());
    auto unscentedRootInfo = SqrtInfoFilter{exact, toSqrtInfo(prior).value(), methods::unscented()};
    EXPECT_FALSE(unscentedRootInfo.propagate(1.0));
    auto root = SqrtKalmanFilter{exact, toSqrt(prior).value(), methods::unscented<0.5, 0.0>()};
    EXPECT_EQ(root.propagate(1.0).error(), GaussianError::NotPositiveDefinite);
    auto imm = Emrys::ImmFilter{
        Emrys::ContinuousTimeMarkovChain<Single>{},
        exact,
        Emrys::HybridParams<Emrys::SqrtGaussian<Held>, Single>{
            Emrys::CategoricalParams<Single>{},
            toSqrt(prior).value()
        },
        methods::unscented<0.5, 0.0>()
    };
    EXPECT_EQ(imm.propagate(1.0).error(), GaussianError::NotPositiveDefinite);
    auto roots = Emrys::MixtureParams<Emrys::SqrtGaussian<Held>>{Held{}};
    roots.add(0.0, toSqrt(prior).value());
    auto mixture = Emrys::MixtureFilter{exact, roots, methods::unscented<0.5, 0.0>()};
    EXPECT_EQ(mixture.propagate(1.0).error(), GaussianError::NotPositiveDefinite);

    auto const noInfo = Emrys::InfoGaussianParams<Held>{Vector1::Zero(), Vector1::Zero(), Vector1::Zero()};
    auto blind = InfoFilter{FixedStepModel{noisy, Held{}, 1.0, methods::unscented()}, noInfo};
    EXPECT_EQ(blind.propagate().error(), GaussianError::Singular);
    auto rootBlind = SqrtInfoFilter{
        noisy,
        SqrtInfoGaussianParams<Held>{Vector1::Zero(), Vector1::Zero(), Vector1::Zero()},
        methods::unscented()
    };
    EXPECT_EQ(rootBlind.propagate(1.0).error(), GaussianError::Singular);
}

// An Unscented with alpha 0.5 and beta 0 gives the center point a negative covariance weight, so
// the square-root propagation subtracts its term from the formed covariance and factorizes that;
// the result still equals the Kalman filter's under the same method.
TEST(SqrtFilters, ANegativeCenterWeightPropagatesThroughTheFactorizedCovariance)
{
    auto const method = methods::unscented<0.5, 0.0>();
    auto const weights = Emrys::internal::sigmaWeights<double, 4>(method, 4);
    ASSERT_LT(weights.centerCov, 0.0);
    expectBothMatchOverTheStep(makeModel(), method, 3, 1e-9);
}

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
    static_assert(!Fixed::ReadsOnlyState && !Fixed::CachesTransition);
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

namespace
{

// A model that doubles its value at every step, with no noise, so that the sigma points' deviations double and
// the propagated covariance is four times the prior's.
auto
doubling()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double) {
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Level>(outSpace, y) = T(2) * Emrys::block<Level>(inSpace, x);
            return y;
        },
        Emrys::reads(path<Level>),
        Emrys::writes(path<Level>),
        Emrys::continuousNoise(Emrys::on<Level>(0.0))
    );
}

// The mixture of two components, the second known exactly: its propagated covariance is zero, which an unscented step
// with a negative center weight cannot factor, while the first's is positive definite.
auto
rootsWithAKnownOne()
{
    auto roots = Emrys::MixtureParams<Emrys::SqrtGaussian<Held>>{Held{}};
    roots.add(std::log(0.4), SqrtGaussianParams<Held>{Vector1{1.0}, Vector1{std::sqrt(2.0)}});
    roots.add(std::log(0.6), SqrtGaussianParams<Held>{Vector1{3.0}, Vector1{0.0}});
    return roots;
}

}  // namespace

// A mixture of square-root components is the one whose propagation can report an error, as its recursion's propagate()
// does: a component that cannot take the step keeps its prior while the others move, under Sequential and under a
// policy that runs the components on several threads, the error returned being the one a component reported. Over a
// fixed-step model propagate(Steps{n}) stops at the first step that reports an error, so the first component has moved
// once, not n times, under each policy; where every step succeeds it takes the n steps, as n calls do.
TEST(SqrtFilters, AMixtureOfRootsPropagatesEachComponentAndStopsAtAnError)
{
    auto const method = methods::unscented<0.5, 0.0>();
    auto const expectMovedOnce = [](auto const & filter, int steps) {
        // The known component keeps its prior; the other has taken the given number of doubling steps.
        EXPECT_EQ(filter.state()[1].component.mean(), Vector1{3.0});
        EXPECT_EQ(filter.state()[1].component.root(), Vector1{0.0});
        EXPECT_NEAR(filter.state()[0].component.mean()(0), std::pow(2.0, steps), 1e-12);
        EXPECT_NEAR(std::abs(filter.state()[0].component.root()(0, 0)), std::pow(2.0, steps) * std::sqrt(2.0), 1e-12);
        EXPECT_EQ(filter.state()[0].logWeight, std::log(0.4));
        EXPECT_EQ(filter.state()[1].logWeight, std::log(0.6));
    };

    auto sequential = Emrys::MixtureFilter{doubling(), rootsWithAKnownOne(), method};
    EXPECT_EQ(sequential.propagate(1.0).error(), GaussianError::NotPositiveDefinite);
    expectMovedOnce(sequential, 1);

    auto threaded = Emrys::MixtureFilter{doubling(), rootsWithAKnownOne(), method};
    EXPECT_EQ(threaded.propagate(EmrysTest::ThreadsPolicy{}, 1.0).error(), GaussianError::NotPositiveDefinite);
    expectMovedOnce(threaded, 1);

    auto reversed = Emrys::MixtureFilter{doubling(), rootsWithAKnownOne(), method};
    EXPECT_EQ(reversed.propagate(EmrysTest::ReversedPolicy{}, 1.0).error(), GaussianError::NotPositiveDefinite);
    expectMovedOnce(reversed, 1);

    auto const fixed = FixedStepModel{doubling(), Held{}, 1.0, method};
    auto counted = Emrys::MixtureFilter{fixed, rootsWithAKnownOne()};
    EXPECT_EQ(counted.propagate(Emrys::Steps{3}).error(), GaussianError::NotPositiveDefinite);
    expectMovedOnce(counted, 1);
    auto countedThreaded = Emrys::MixtureFilter{fixed, rootsWithAKnownOne()};
    EXPECT_EQ(
        countedThreaded.propagate(EmrysTest::ThreadsPolicy{}, Emrys::Steps{3}).error(),
        GaussianError::NotPositiveDefinite
    );
    expectMovedOnce(countedThreaded, 1);

    // Where every step succeeds the count is taken whole, and the result holds no error.
    auto roots = Emrys::MixtureParams<Emrys::SqrtGaussian<Held>>{Held{}};
    roots.add(std::log(0.4), SqrtGaussianParams<Held>{Vector1{1.0}, Vector1{std::sqrt(2.0)}});
    roots.add(std::log(0.6), SqrtGaussianParams<Held>{Vector1{3.0}, Vector1{1.0}});
    auto taken = Emrys::MixtureFilter{fixed, roots};
    ASSERT_TRUE(taken.propagate(Emrys::Steps{3}));
    auto once = Emrys::MixtureFilter{fixed, roots};
    for (int k = 0; k < 3; ++k)
    {
        ASSERT_TRUE(once.propagate());
    }
    auto threadedSteps = Emrys::MixtureFilter{fixed, roots};
    ASSERT_TRUE(threadedSteps.propagate(EmrysTest::ThreadsPolicy{}, Emrys::Steps{3}));
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        EXPECT_EQ(taken.state()[i].component.mean(), once.state()[i].component.mean());
        EXPECT_EQ(taken.state()[i].component.root(), once.state()[i].component.root());
        EXPECT_EQ(threadedSteps.state()[i].component.mean(), once.state()[i].component.mean());
        EXPECT_EQ(threadedSteps.state()[i].component.root(), once.state()[i].component.root());
    }
    EXPECT_NEAR(taken.state()[0].component.mean()(0), 8.0, 1e-12);
    EXPECT_NEAR(std::abs(taken.state()[1].component.root()(0, 0)), 8.0, 1e-12);
}

namespace
{

struct Calm
{};

struct Rough
{};

struct Pace : Emrys::Named<Calm, Rough>
{};

}  // namespace

// An IMM filter of fixed-step models over square-root components propagates as the covariance form does, by propagate()
// and by propagate(Steps{3}), which equals three calls; the square-root form's propagation returns its error, so that
// the count stops at the first step that reports one, and the filter keeps what that step left, as one call does.
TEST(SqrtFilters, AnImmOfFixedStepModelsPropagatesRootsAsCovariancesAndStopsAtAnError)
{
    auto const chain = Emrys::ContinuousTimeMarkovChain<Pace>::persistent(0.2);
    auto const motion = Emrys::byMode<Pace>(
        Emrys::when<Calm>(FixedStepModel{makeModel(0.01), State{}, timeStep}),
        Emrys::when<Rough>(FixedStepModel{makeModel(4.0), State{}, timeStep})
    );
    auto const probabilities = Emrys::CategoricalParams<Pace>::fromWeights(Pace{}, Eigen::Array2d{0.7, 0.3});
    auto const calm = makeInitial();
    auto const rough =
        GaussianParams<State>{State{}, Vector4{1.0, -1.0, 0.0, 2.0}, Matrix4{2.0 * calm.covarianceLower()}};
    auto const covariances = std::vector<GaussianParams<State>>{calm, rough};
    auto const roots = std::vector<SqrtGaussianParams<State>>{toSqrt(calm).value(), toSqrt(rough).value()};

    auto const expectSame = [](auto const & root, auto const & covariance) {
        EXPECT_NEAR(
            (root.state().modes().toDensity().value().probabilities()
             - covariance.state().modes().toDensity().value().probabilities())
                .abs()
                .maxCoeff(),
            0.0,
            1e-12
        );
        for (Eigen::Index m = 0; m < 2; ++m)
        {
            expectSameState(root.state().conditional(m), toGaussian(covariance.state().conditional(m)).value(), 1e-10);
        }
    };

    auto covariance = Emrys::ImmFilter{chain, motion, Emrys::HybridParams{probabilities, covariances}};
    auto root = Emrys::ImmFilter{chain, motion, Emrys::HybridParams{probabilities, roots}};
    static_assert(
        std::is_same_v<std::remove_cvref_t<decltype(root.state().conditional(0))>, SqrtGaussianParams<State>>
    );
    covariance.propagate();
    ASSERT_TRUE(root.propagate());
    expectSame(root, covariance);

    auto counted = Emrys::ImmFilter{chain, motion, Emrys::HybridParams{probabilities, roots}};
    ASSERT_TRUE(counted.propagate(Emrys::Steps{3}));
    auto once = Emrys::ImmFilter{chain, motion, Emrys::HybridParams{probabilities, roots}};
    for (int k = 0; k < 3; ++k)
    {
        ASSERT_TRUE(once.propagate());
    }
    EXPECT_EQ(counted.state().modes().logWeights().matrix(), once.state().modes().logWeights().matrix());
    for (Eigen::Index m = 0; m < 2; ++m)
    {
        EXPECT_EQ(counted.state().conditional(m).mean(), once.state().conditional(m).mean());
        EXPECT_EQ(counted.state().conditional(m).root(), once.state().conditional(m).root());
    }
    ASSERT_TRUE(root.propagate(Emrys::Steps{0}));

    // A mode known exactly cannot take a step of the unscented method with a negative center weight: the count returns
    // the error of the first step, and the state is the one a single call leaves.
    auto const method = methods::unscented<0.5, 0.0>();
    auto const doubled = FixedStepModel{doubling(), Held{}, 1.0, method};
    auto const known = SqrtGaussianParams<Held>{Vector1{3.0}, Vector1{0.0}};
    auto const hybrid =
        Emrys::HybridParams<Emrys::SqrtGaussian<Held>, Single>{Emrys::CategoricalParams<Single>{}, known};
    auto failing = Emrys::ImmFilter{Emrys::ContinuousTimeMarkovChain<Single>{}, doubled, hybrid};
    auto single = Emrys::ImmFilter{Emrys::ContinuousTimeMarkovChain<Single>{}, doubled, hybrid};
    EXPECT_EQ(failing.propagate(Emrys::Steps{3}).error(), GaussianError::NotPositiveDefinite);
    EXPECT_EQ(single.propagate().error(), GaussianError::NotPositiveDefinite);
    EXPECT_EQ(failing.state().conditional(0).mean(), single.state().conditional(0).mean());
    EXPECT_EQ(failing.state().conditional(0).root(), single.state().conditional(0).root());
}
