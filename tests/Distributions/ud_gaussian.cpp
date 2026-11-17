// The U-D form of the Gaussian (decisions.md [gaussian-forms]): that UdGaussianParams is a GaussianForm, its
// accessors against plain products and Eigen's inverse(), the failures of a singular or non-finite factor, toUd()
// from each form and the conversions back, with an information form's covariance carried from its reference by the
// reset Jacobian [covariance-reset], the density, draws, and marginals of its FormGaussian against the covariance
// form's [form-densities], and the check a density keeps. Header under test: Distributions/UdGaussian.h. The
// factorizations it is built on are tested in Core/ud_factorization.cpp, and the forms it converts to in
// gaussian_forms.cpp.

#include <EmrysFilter/Distributions/Component.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/LU>

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "Distributions/draw_stream.h"
#include "Spaces/unit_quaternion.h"

using Emrys::Composite;
using Emrys::GaussianError;
using Emrys::GaussianForm;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::RadiansPi;
using Emrys::Repeated;
using Emrys::TagPath;
using Emrys::UdGaussian;
using Emrys::UdGaussianParams;

namespace
{

struct Position : Linear<2>
{};

struct Heading : RadiansPi<>
{};

struct Attitude : EmrysTest::UnitQuaternion<>
{};

struct Offset : Linear<3>
{};

using Pose = Composite<Position, Heading>;
using Rigid = Composite<Attitude, Offset>;

static_assert(GaussianForm<UdGaussianParams<Linear<3>>>);
static_assert(GaussianForm<UdGaussianParams<Pose, float>>);
static_assert(GaussianForm<UdGaussianParams<Linear<Eigen::Dynamic>>>);
static_assert(!Emrys::isInfoForm<UdGaussianParams<Linear<3>>> && !Emrys::isSqrtForm<UdGaussianParams<Linear<3>>>);

static_assert(Emrys::rootTriangle<UdGaussianParams<Linear<3>>> == Eigen::Upper);
static_assert(std::is_nothrow_move_constructible_v<UdGaussianParams<Linear<3>>>);
static_assert(std::is_same_v<Emrys::Density<UdGaussianParams<Pose>>, UdGaussian<Pose>>);
static_assert(std::is_same_v<Emrys::Params<UdGaussian<Pose>>, UdGaussianParams<Pose>>);

// The U-D form is a Component, as the square-root form is [component-first]; its collapse and its mixtures are in
// component.cpp.
static_assert(Emrys::Component<UdGaussian<Linear<3>>>);

Eigen::Matrix3d
makeCov()
{
    return Eigen::Matrix3d{{2.0, 0.3, -0.4}, {0.3, 1.0, 0.2}, {-0.4, 0.2, 0.5}};
}

Eigen::Vector3d const mean3{1.0, -2.0, 0.5};

// A unit upper-triangular U and a positive D, chosen by hand, and the covariance U D U^T they stand for.
Eigen::Matrix3d
makeUnitUpper()
{
    return Eigen::Matrix3d{{1.0, 0.5, -0.25}, {0.0, 1.0, 2.0}, {0.0, 0.0, 1.0}};
}

Eigen::Vector3d const diagonal3{0.5, 2.0, 0.25};

Eigen::Matrix3d
productOf(Eigen::Matrix3d const & unitUpper, Eigen::Vector3d const & diagonal)
{
    return unitUpper * diagonal.asDiagonal() * unitUpper.transpose();
}

// A Gaussian over an attitude and an offset: a quaternion mean away from the identity and a covariance over the six
// differences.
GaussianParams<Rigid>
rigid()
{
    auto mean = Eigen::Matrix<double, 7, 1>{};
    mean << EmrysTest::exponential(Eigen::Vector3d{0.3, -0.2, 0.1}), 1.0, 2.0, 3.0;
    Eigen::Matrix<double, 6, 6> const a = Eigen::Matrix<double, 6, 6>::NullaryExpr([](Eigen::Index i, Eigen::Index j) {
        return std::sin(1.7 * double(i) + 0.9 * double(j) + 0.5);
    });
    Eigen::Matrix<double, 6, 6> const cov = a * a.transpose() + 0.5 * Eigen::Matrix<double, 6, 6>::Identity();
    return GaussianParams<Rigid>{mean, cov};
}

}  // namespace

// UdGaussianParams keeps only the part of U above its diagonal, with ones on the diagonal and zeros below, forms
// the covariance U D U^T, symmetric to the bit, and the moments, and gives the precision and the upper-triangular
// roots U D^{1/2} of the covariance and D^{-1/2} U^{-1} of the precision. References: plain products and Eigen's
// inverse().
TEST(UdGaussianParams, Accessors)
{
    Eigen::Matrix3d withRest = makeUnitUpper();
    withRest.triangularView<Eigen::StrictlyLower>().setConstant(7.0);
    withRest.diagonal().setConstant(-3.0);
    auto const g = UdGaussianParams<Linear<3>>{mean3, withRest, diagonal3};
    Eigen::Matrix3d const cov = productOf(makeUnitUpper(), diagonal3);

    EXPECT_EQ(g.unitUpper(), makeUnitUpper());
    EXPECT_EQ(g.diagonal(), diagonal3);
    EXPECT_EQ(g.ud().unitUpper, makeUnitUpper());
    EXPECT_EQ(g.ud().diagonal, diagonal3);
    EXPECT_EQ(g.mean(), mean3);

    auto const covariance = g.covariance();
    ASSERT_TRUE(covariance);
    EXPECT_TRUE(covariance->isApprox(cov, 1e-15));
    EXPECT_EQ(*covariance, covariance->transpose());
    EXPECT_TRUE(g.moments().covarianceLower().isApprox(cov, 1e-15));
    EXPECT_EQ(g.moments().mean(), mean3);

    auto const precision = g.precision();
    ASSERT_TRUE(precision);
    EXPECT_TRUE(precision->isApprox(cov.inverse(), 1e-13));
    EXPECT_EQ(*precision, precision->transpose());

    auto const root = g.covarianceRoot();
    ASSERT_TRUE(root);
    EXPECT_TRUE(root->triangularView<Eigen::StrictlyLower>().toDenseMatrix().isZero(0.0));
    EXPECT_TRUE(root->isApprox(makeUnitUpper() * diagonal3.cwiseSqrt().asDiagonal(), 1e-15));
    EXPECT_TRUE((*root * root->transpose()).isApprox(cov, 1e-15));

    auto const precisionRoot = g.precisionRoot();
    ASSERT_TRUE(precisionRoot);
    EXPECT_TRUE(precisionRoot->triangularView<Eigen::StrictlyLower>().toDenseMatrix().isZero(0.0));
    EXPECT_TRUE((precisionRoot->transpose() * *precisionRoot).isApprox(cov.inverse(), 1e-13));
    EXPECT_TRUE((*precisionRoot * *root).isApprox(Eigen::Matrix3d::Identity(), 1e-14));
}

// The parameters in a space alone have a zero mean and a zero covariance, U = I and D = 0; setMean() normalizes the
// mean by the space, and setUd() takes the two factors apart or together, cleaning U as the constructor does.
TEST(UdGaussianParams, DefaultsAndSetters)
{
    auto g = UdGaussianParams<Pose>{};
    EXPECT_TRUE(g.mean().isZero(0.0));
    EXPECT_EQ(g.unitUpper(), Eigen::Matrix3d::Identity());
    EXPECT_TRUE(g.diagonal().isZero(0.0));
    EXPECT_TRUE(g.covariance()->isZero(0.0));

    g.setMean(Eigen::Vector3d{1.0, 2.0, 4.0});
    EXPECT_NEAR(g.mean()(2), 4.0 - 2.0 * std::numbers::pi, 1e-15);

    Eigen::Matrix3d withRest = makeUnitUpper();
    withRest.triangularView<Eigen::StrictlyLower>().setConstant(7.0);
    g.setUd(withRest, diagonal3);
    EXPECT_EQ(g.unitUpper(), makeUnitUpper());
    EXPECT_EQ(g.diagonal(), diagonal3);

    auto factors = Emrys::udFactorize(makeCov());
    ASSERT_TRUE(factors);
    g.setUd(*factors);
    EXPECT_TRUE(g.covariance()->isApprox(makeCov(), 1e-15));
}

// A zero in D makes the covariance singular: the covariance and its roots are still there, and the precision, its
// root, and the density fail with NotPositiveDefinite. A NaN in either factor fails with NonFinite.
TEST(UdGaussianParams, Failures)
{
    auto const singular = UdGaussianParams<Linear<3>>{mean3, makeUnitUpper(), Eigen::Vector3d{0.5, 0.0, 0.25}};
    EXPECT_TRUE(singular.covariance());
    EXPECT_TRUE(singular.covarianceRoot());
    EXPECT_TRUE(
        (*singular.covarianceRoot() * singular.covarianceRoot()->transpose()).isApprox(*singular.covariance(), 1e-14)
    );
    EXPECT_EQ(singular.precision().error(), GaussianError::NotPositiveDefinite);
    EXPECT_EQ(singular.precisionRoot().error(), GaussianError::NotPositiveDefinite);
    EXPECT_EQ(singular.factorize().error(), GaussianError::NotPositiveDefinite);
    EXPECT_EQ(singular.toDensity().error(), GaussianError::NotPositiveDefinite);

    double const nan = std::numeric_limits<double>::quiet_NaN();
    Eigen::Matrix3d nonFinite = makeUnitUpper();
    nonFinite(0, 2) = nan;
    auto const g = UdGaussianParams<Linear<3>>{mean3, nonFinite, diagonal3};
    EXPECT_EQ(g.precision().error(), GaussianError::NonFinite);
    EXPECT_EQ(g.precisionRoot().error(), GaussianError::NonFinite);
    EXPECT_EQ(g.toDensity().error(), GaussianError::NonFinite);
    auto const h = UdGaussianParams<Linear<3>>{mean3, makeUnitUpper(), Eigen::Vector3d{0.5, nan, 0.25}};
    EXPECT_EQ(h.precision().error(), GaussianError::NonFinite);
    EXPECT_EQ(h.toDensity().error(), GaussianError::NonFinite);
}

// toUd() of a Gaussian gives the factors udFactorize() gives its covariance, which are unique for a positive
// definite one, and toGaussian() of them the Gaussian again, on a space with a periodic coordinate, whose mean is
// normalized. A positive semidefinite covariance, which the covariance form's Cholesky factorization refuses,
// converts with a zero in D; an indefinite one fails with NotPositiveDefinite.
TEST(UdGaussianParams, ConversionFromTheCovarianceForm)
{
    auto const g = GaussianParams<Pose>{Eigen::Vector3d{1.0, 2.0, 4.0}, makeCov()};
    auto const ud = Emrys::toUd(g);
    ASSERT_TRUE(ud);
    static_assert(std::is_same_v<decltype(*ud), UdGaussianParams<Pose> const &>);
    EXPECT_EQ(ud->mean(), g.mean());
    auto const factors = Emrys::udFactorize(makeCov());
    ASSERT_TRUE(factors);
    EXPECT_EQ(ud->unitUpper(), factors->unitUpper);
    EXPECT_EQ(ud->diagonal(), factors->diagonal);

    auto const back = Emrys::toGaussian(*ud);
    ASSERT_TRUE(back);
    EXPECT_EQ(back->mean(), g.mean());
    EXPECT_TRUE(back->covarianceLower().isApprox(makeCov(), 1e-15));

    // The marginal of the covariance form is a GaussianForm too.
    auto const position = Emrys::toUd(g.marginal<Position>());
    ASSERT_TRUE(position);
    EXPECT_TRUE(position->covariance()->isApprox(makeCov().topLeftCorner<2, 2>(), 1e-15));

    auto const semidefinite = GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Ones()};
    EXPECT_FALSE(semidefinite.toDensity());
    auto const flat = Emrys::toUd(semidefinite);
    ASSERT_TRUE(flat);
    EXPECT_EQ(flat->diagonal(), (Eigen::Vector2d{0.0, 1.0}));
    EXPECT_EQ(*flat->covariance(), Eigen::Matrix2d::Ones());

    Eigen::Matrix3d cov = makeCov();
    cov(0, 0) = -1.0;
    EXPECT_EQ(Emrys::toUd(GaussianParams<Linear<3>>{mean3, cov}).error(), GaussianError::NotPositiveDefinite);
}

// Every form converts to the U-D form with the same factors, the unique ones of the covariance, and the U-D form
// converts to every other: the square-root form's root is the lower Cholesky factor, the square-root information
// form's the upper Cholesky factor of the precision, and the information form's precision the inverse. toUd() of
// a U-D form is the argument. A conversion passes on the failure of the accessor it reads.
TEST(UdGaussianParams, ConversionsBetweenTheForms)
{
    auto const g = GaussianParams<Pose>{Eigen::Vector3d{1.0, 2.0, 3.0}, makeCov()};
    auto const factors = Emrys::udFactorize(makeCov());
    ASSERT_TRUE(factors);
    Eigen::Matrix3d const lower = makeCov().llt().matrixL();
    Eigen::Matrix3d const upper = makeCov().inverse().llt().matrixU();

    auto const check = [&](auto const & form) {
        auto const ud = Emrys::toUd(form);
        ASSERT_TRUE(ud);
        EXPECT_TRUE(ud->mean().isApprox(g.mean(), 1e-13));
        EXPECT_TRUE(ud->unitUpper().isApprox(factors->unitUpper, 1e-12));
        EXPECT_TRUE(ud->diagonal().isApprox(factors->diagonal, 1e-12));
        EXPECT_TRUE(ud->unitUpper().template triangularView<Eigen::StrictlyLower>().toDenseMatrix().isZero(0.0));
        EXPECT_EQ(ud->unitUpper().diagonal(), Eigen::Vector3d::Ones());
    };
    auto const root = Emrys::toSqrt(g);
    auto const info = Emrys::toInfo(g);
    auto const rootInfo = Emrys::toSqrtInfo(g);
    ASSERT_TRUE(root && info && rootInfo);
    check(g);
    check(*root);
    check(*info);
    check(*rootInfo);

    auto const ud = Emrys::toUd(g);
    ASSERT_TRUE(ud);
    EXPECT_TRUE(Emrys::toSqrt(*ud)->root().isApprox(lower, 1e-13));
    EXPECT_TRUE(Emrys::toSqrtInfo(*ud)->infoRoot().isApprox(upper, 1e-12));
    EXPECT_TRUE(Emrys::toSqrtInfo(*ud)->mean()->isApprox(g.mean(), 1e-13));
    EXPECT_TRUE(Emrys::toInfo(*ud)->precision()->isApprox(makeCov().inverse(), 1e-12));
    EXPECT_TRUE(Emrys::toInfo(*ud)->mean()->isApprox(g.mean(), 1e-13));

    auto const same = Emrys::toUd(*ud);
    ASSERT_TRUE(same);
    EXPECT_EQ(same->unitUpper(), ud->unitUpper());
    EXPECT_EQ(same->diagonal(), ud->diagonal());
    EXPECT_EQ(same->mean(), ud->mean());

    auto const nothing = Emrys::InfoGaussianParams<Linear<3>>{mean3, Eigen::Matrix3d::Zero(), Eigen::Vector3d::Zero()};
    EXPECT_EQ(Emrys::toUd(nothing).error(), GaussianError::Singular);
    auto const singular = UdGaussianParams<Linear<3>>{mean3, makeUnitUpper(), Eigen::Vector3d{0.5, 0.0, 0.25}};
    EXPECT_EQ(Emrys::toInfo(singular).error(), GaussianError::NotPositiveDefinite);
    EXPECT_EQ(Emrys::toSqrtInfo(singular).error(), GaussianError::NotPositiveDefinite);
    EXPECT_TRUE(Emrys::toSqrt(singular));
    EXPECT_TRUE(Emrys::toGaussian(singular));
}

// An information form's covariance lives at its reference. With the reference moved from the mean on a space with
// a unit quaternion, toUd() carries the root to the mean by the reset Jacobian, so its covariance is the one
// toGaussian() gives the same form, in both information forms.
TEST(UdGaussianParams, ConversionFromAnInformationFormCarriesTheCovarianceToTheMean)
{
    GaussianParams<Rigid> const g = rigid();
    auto const d = Eigen::Matrix<double, 6, 1>{0.2, -0.1, 0.15, 0.5, 0.0, -0.3};
    Eigen::Matrix<double, 7, 1> const moved = plus(Rigid{}, g.mean(), d);
    auto info = Emrys::toInfo(g);
    auto rootInfo = Emrys::toSqrtInfo(g);
    ASSERT_TRUE(info && rootInfo);
    info->setReference(moved);
    rootInfo->setReference(moved);
    auto const check = [&](auto const & form) {
        auto const expected = Emrys::toGaussian(form);
        auto const ud = Emrys::toUd(form);
        ASSERT_TRUE(expected && ud);
        EXPECT_LT(minus(Rigid{}, ud->mean(), expected->mean()).norm(), 1e-15);
        Eigen::Matrix<double, 6, 6> const cov = expected->covarianceLower().template selfadjointView<Eigen::Lower>();
        EXPECT_TRUE(ud->covariance()->isApprox(cov, 1e-12));
        // The reference's own covariance differs, so the reset was applied.
        EXPECT_FALSE(ud->covariance()->isApprox(*form.covariance(), 1e-3));
    };
    check(*info);
    check(*rootInfo);
}

// The U-D form's density, squared Mahalanobis distance, confidence, and log-determinant equal the covariance
// form's for the same distribution, on a space with a periodic coordinate, where the residual takes the short way
// around.
TEST(UdGaussianParams, DensityMatchesGaussian)
{
    auto const g = GaussianParams<Pose>{Eigen::Vector3d{1.0, 2.0, 4.0}, makeCov()};
    auto const ud = Emrys::toUd(g);
    ASSERT_TRUE(ud);

    auto const expected = g.toDensity();
    auto const actual = ud->toDensity();
    ASSERT_TRUE(expected && actual);
    static_assert(std::is_same_v<decltype(*actual), UdGaussian<Pose> const &>);
    EXPECT_NEAR(actual->logDeterminant(), expected->logDeterminant(), 1e-13);
    EXPECT_EQ(actual->mean(), expected->mean());
    EXPECT_TRUE(actual->moments().covarianceLower().isApprox(makeCov(), 1e-15));
    for (Eigen::Vector3d const & x :
         {Eigen::Vector3d{1.0, 2.0, 3.0}, Eigen::Vector3d{0.5, 2.5, -3.0}, Eigen::Vector3d{2.0, 1.0, 0.1}})
    {
        EXPECT_NEAR(actual->logDensity(x), expected->logDensity(x), 1e-12);
        EXPECT_NEAR(actual->squaredMahalanobisDistance(x), expected->squaredMahalanobisDistance(x), 1e-12);
        EXPECT_NEAR(actual->confidence(x), expected->confidence(x), 1e-12);
        EXPECT_EQ(actual->contains(x, 0.9), expected->contains(x, 0.9));
    }
}

// The density colors standard normals by the upper root: colorNormals(z) is U D^{1/2} z, of one column and of
// several. Draws are the mean plus colored normals, so their sample moments are the distribution's within sampling
// error (40000 draws, five standard errors on the mean, 5% on the covariance), and a single draw with its
// log-density is drawSample()'s draw with the density's own logDensity() at it, exactly off a linear space and to
// rounding on one.
TEST(UdGaussianParams, DrawsHaveTheMoments)
{
    auto const g = UdGaussianParams<Linear<3>>{mean3, makeUnitUpper(), diagonal3};
    auto const density = g.toDensity();
    ASSERT_TRUE(density);
    Eigen::Matrix3d const root = makeUnitUpper() * diagonal3.cwiseSqrt().asDiagonal();
    auto const z = Eigen::Vector3d{0.3, -1.2, 0.8};
    EXPECT_TRUE(density->colorNormals(z).isApprox(root * z, 1e-15));
    Eigen::Matrix<double, 3, 4> const many =
        Eigen::Matrix<double, 3, 4>::NullaryExpr([](Eigen::Index i, Eigen::Index j) {
            return std::cos(1.3 * double(i) - 0.7 * double(j));
        });
    EXPECT_TRUE(density->colorNormals(many).isApprox(root * many, 1e-15));

    auto rng = std::mt19937{11};
    Eigen::MatrixXd const batch = Emrys::drawSamples(*density, 40000, rng).collect();
    EmrysTest::expectSampleMoments(batch, mean3, productOf(makeUnitUpper(), diagonal3), 0.05);
    Eigen::MatrixXd const stream = EmrysTest::streamOfDraws(*density, 40000, rng);
    EmrysTest::expectSampleMoments(stream, mean3, productOf(makeUnitUpper(), diagonal3), 0.05);
    EmrysTest::expectSingleDrawsCarryTheirLogDensity(*density, 20, 9, 1e-12);

    auto const pose = Emrys::toUd(GaussianParams<Pose>{Eigen::Vector3d{1.0, 2.0, 3.0}, makeCov()});
    ASSERT_TRUE(pose);
    EmrysTest::expectSingleDrawsCarryTheirLogDensity(pose->toDensity().value(), 20, 8, 0.0);
    auto second = std::mt19937{5};
    auto const withDensity = Emrys::drawSamplesWithLogDensity(*density, 6, second).collect();
    for (Eigen::Index j = 0; j < 6; ++j)
    {
        EXPECT_NEAR(withDensity.logDensity(j), density->logDensity(withDensity.samples.col(j)), 1e-12);
    }
}

// The U-D form's marginal by tag path is parameters whose factors are those of the covariance form's marginal
// block, for a leading block, a trailing one, one repetition of a repeated block, and a list of repetitions in its
// order; the density's marginal is the parameters'.
TEST(UdGaussianParams, MarginalMatchesGaussian)
{
    auto const g = GaussianParams<Pose>{Eigen::Vector3d{1.0, 2.0, 3.0}, makeCov()};
    auto const ud = Emrys::toUd(g);
    ASSERT_TRUE(ud);

    auto const position = ud->marginal<Position>();
    static_assert(std::is_same_v<decltype(position), UdGaussianParams<Position> const>);
    auto const expectedPosition = g.marginal<Position>().copy();
    EXPECT_EQ(position.mean(), expectedPosition.mean());
    auto const expectedFactors = Emrys::udFactorize(expectedPosition.covarianceLower());
    ASSERT_TRUE(expectedFactors);
    EXPECT_TRUE(position.unitUpper().isApprox(expectedFactors->unitUpper, 1e-14));
    EXPECT_TRUE(position.diagonal().isApprox(expectedFactors->diagonal, 1e-14));
    EXPECT_EQ(position.unitUpper()(1, 0), 0.0);

    auto const heading = ud->marginal<Heading>();
    EXPECT_NEAR(heading.mean()(0), g.mean()(2), 1e-15);
    EXPECT_NEAR(heading.diagonal()(0), makeCov()(2, 2), 1e-15);
    EXPECT_EQ(heading.unitUpper()(0, 0), 1.0);

    auto const density = ud->toDensity();
    ASSERT_TRUE(density);
    auto const fromDensity = density->marginal<Position>();
    static_assert(std::is_same_v<decltype(fromDensity), UdGaussianParams<Position> const>);
    EXPECT_EQ(fromDensity.unitUpper(), position.unitUpper());
    EXPECT_EQ(fromDensity.diagonal(), position.diagonal());

    struct Fleet : Repeated<Pose, 2>
    {};

    Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Identity();
    cov.block<3, 3>(3, 3) = makeCov();
    cov.block<3, 3>(0, 3) = 0.1 * Eigen::Matrix3d::Ones();
    cov.block<3, 3>(3, 0) = 0.1 * Eigen::Matrix3d::Ones();
    auto const fleet = GaussianParams<Fleet>{Fleet{}, Eigen::Matrix<double, 6, 1>::LinSpaced(6, 0.0, 5.0), cov};
    auto const second = Emrys::toUd(fleet)->marginal<Fleet>(1);
    static_assert(std::is_same_v<decltype(second), UdGaussianParams<Pose> const>);
    EXPECT_EQ(second.mean(), fleet.marginal<Fleet>(1).copy().mean());
    EXPECT_TRUE(second.covariance()->isApprox(makeCov(), 1e-13));
    auto const secondHeading = Emrys::toUd(fleet)->marginal<TagPath<Fleet, Heading>>(1);
    EXPECT_NEAR(secondHeading.mean()(0), fleet.mean()(5), 1e-15);

    auto const swapped = Emrys::toUd(fleet)->marginal<Fleet>(std::array{1, 0});
    auto const expectedSwapped = fleet.marginal<Fleet>(std::array{1, 0}).copy();
    EXPECT_EQ(swapped.mean(), expectedSwapped.mean());
    Eigen::MatrixXd const swappedCov = expectedSwapped.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_TRUE(swapped.covariance()->isApprox(swappedCov, 1e-13));
}

// A dimension of zero has a density, with confidence zero and every point contained, as the other forms'.
TEST(UdGaussianParams, DimensionZero)
{
    using None = Linear<Eigen::Dynamic>;
    auto const empty = Eigen::VectorXd{};
    auto const g = UdGaussianParams<None>{None{0}, empty, Eigen::MatrixXd{}, Eigen::VectorXd{}};
    EXPECT_EQ(g.differenceDimension(), 0);
    auto const density = g.toDensity();
    ASSERT_TRUE(density);
    EXPECT_EQ(density->confidence(empty), 0.0);
    EXPECT_TRUE(density->contains(empty, 0.5));
    EXPECT_TRUE(Emrys::toUd(GaussianParams<None>{None{0}, empty, Eigen::MatrixXd{}}));
}

// The form over a space sized at run time with a bound, where the space is resized to the mean, and in float, from
// every other form: the covariance is the one converted, to float's rounding. The bounds are ten times the worst
// seen, 9.4e-8 relative in the covariance and 4.8e-8 in the log-determinant (Clang and GCC).
TEST(UdGaussianParams, DynamicAndFloatSpaces)
{
    using Bounded = Linear<Eigen::Dynamic, 6>;
    auto const g = GaussianParams<Bounded>{Bounded{3}, mean3, makeCov()};
    auto const ud = Emrys::toUd(g);
    ASSERT_TRUE(ud);
    EXPECT_EQ(ud->differenceDimension(), 3);
    EXPECT_TRUE(ud->covariance()->isApprox(makeCov(), 1e-14));
    ASSERT_TRUE(ud->toDensity());
    EXPECT_TRUE(Emrys::toUd(*Emrys::toSqrt(g))->covariance()->isApprox(makeCov(), 1e-14));
    auto const head = ud->marginal<Bounded>();
    EXPECT_TRUE(head.covariance()->isApprox(makeCov(), 1e-14));

    using Sized = Linear<Eigen::Dynamic>;
    Eigen::VectorXd const mean = mean3;
    Eigen::MatrixXd const unitUpper = makeUnitUpper();
    Eigen::VectorXd const diagonal = diagonal3;
    auto const sized = UdGaussianParams<Sized>{mean, unitUpper, diagonal};
    EXPECT_EQ(sized.valueDimension(), 3);
    EXPECT_EQ(sized.differenceDimension(), 3);
    EXPECT_TRUE(sized.covariance()->isApprox(productOf(makeUnitUpper(), diagonal3), 1e-15));

    auto const f = GaussianParams<Linear<3>, float>{mean3.cast<float>(), makeCov().cast<float>()};
    auto const udF = Emrys::toUd(f);
    ASSERT_TRUE(udF);
    EXPECT_TRUE(udF->covariance()->isApprox(makeCov().cast<float>(), 1e-6f));
    EXPECT_TRUE(Emrys::toUd(*Emrys::toSqrtInfo(f))->covariance()->isApprox(makeCov().cast<float>(), 1e-6f));
    EXPECT_TRUE(Emrys::toSqrt(*udF)->covariance()->isApprox(makeCov().cast<float>(), 1e-6f));
    EXPECT_NEAR(udF->toDensity()->logDeterminant(), std::log(makeCov().determinant()), 5e-7);
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)

// A UdGaussian checks its parameters: reading it after any change of them dies [view-stamp]. A negative entry of D
// is a programmer error, in the constructor and in setUd().
TEST(UdGaussianParamsDeathTest, DensityChecksItsParamsAndDIsNotNegative)
{
    Eigen::Vector3d const x = Eigen::Vector3d::Zero();
    std::string const message = "changed while a view";

    auto g = UdGaussianParams<Linear<3>>{mean3, makeUnitUpper(), diagonal3};
    auto const density = g.toDensity();
    ASSERT_TRUE(density);
    EXPECT_DEATH(
        {
            g.setMean(x);
            std::ignore = density->logDensity(x);
        },
        message
    );
    EXPECT_DEATH(
        {
            g.setUd(makeUnitUpper(), diagonal3);
            std::ignore = density->logDensity(x);
        },
        message
    );

    auto const negative = Eigen::Vector3d{0.5, -1.0, 0.25};
    EXPECT_DEATH((UdGaussianParams<Linear<3>>{mean3, makeUnitUpper(), negative}), "may be negative");
    EXPECT_DEATH(g.setUd(makeUnitUpper(), negative), "may be negative");
}

#endif
