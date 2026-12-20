// The square-root filters (decisions.md [filters-and-recursions], [gaussian-forms]): SqrtKalmanFilter
// and SqrtInfoFilter deduce their types and run the Kalman recursion's steps on their forms; the square-root Kalman
// filter equals KalmanFilter on a measurement with more outputs than the state has differences, with correlated noise
// and with a noiseless reading; and an Unscented with a negative center weight propagates through the factorized
// covariance. With a fixed-step model they are in sqrt_filter_fixed_step_models.cpp, their conditioning in
// sqrt_filter_conditioning.cpp, a transition with no inverse in sqrt_filter_singular.cpp, the mixtures in
// sqrt_filter_mixtures.cpp, the filters under each method in sqrt_filter_linearized.cpp, sqrt_filter_unscented.cpp, and
// sqrt_filter_cubature.cpp, and on an attitude in sqrt_filter_attitude.cpp and sqrt_info_filter_attitude.cpp, apart
// because the memory a test file takes to compile follows the filters it instantiates. Headers under test:
// Filters/SqrtKalmanFilter.h, Filters/SqrtInfoFilter.h, Models/FormSteps.h, Models/ProcessModel.h.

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
#include "Filters/sqrt_filters.h"
#include "user_policies.h"
#include "Filters/sqrt_filters_problem.h"

#include <Eigen/LU>

#include <cmath>
#include <type_traits>

using namespace EmrysTest::FormFilters;
using EmrysTest::SqrtFilters::expectBothMatchOverTheStep;
using EmrysTest::SqrtFilters::expectBothMatchTheKalmanFilter;

using Emrys::FixedStepModel;
using Emrys::KalmanFilter;
using Emrys::SqrtGaussianParams;
using Emrys::SqrtInfoFilter;
using Emrys::SqrtInfoGaussianParams;
using Emrys::SqrtKalmanFilter;
using Emrys::toSqrt;
using Emrys::toSqrtInfo;

namespace methods = Emrys::methods;
using namespace EmrysTest::SqrtFilterCases;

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
