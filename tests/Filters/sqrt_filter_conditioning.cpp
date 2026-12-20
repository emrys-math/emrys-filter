// The conditioning of the square-root filters ([gaussian-forms]): on a measurement far more precise than the prior
// they stay positive definite where the covariance form's posterior variance is exactly zero, and the square-root
// information filter propagates from no information at all, where the information filter cannot, and reaches the
// least-squares estimate. Headers under test: Filters/SqrtKalmanFilter.h, Filters/SqrtInfoFilter.h,
// Models/FormSteps.h.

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
using Emrys::GaussianError;
using Emrys::InfoFilter;
using Emrys::KalmanFilter;
using Emrys::SqrtInfoFilter;
using Emrys::SqrtInfoGaussianParams;
using Emrys::SqrtKalmanFilter;
using Emrys::toInfo;
using Emrys::toSqrt;
using Emrys::toSqrtInfo;

namespace methods = Emrys::methods;
using namespace EmrysTest::SqrtFilterCases;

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
