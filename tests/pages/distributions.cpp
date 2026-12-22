// The code that docs/distributions.md shows: tools/page_snippets.py copies each
// region into its page.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

namespace {

using Residuals = Eigen::Matrix<double, 2, 3>;

void evaluate(
    Residuals const & residuals,
    Eigen::Matrix2d const & widened,
    Eigen::Vector3d & logLikelihoods) {
    // snippet: params-and-density
    auto const cov = Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}};
    auto noise =
        Emrys::GaussianParams<Emrys::Linear<2>>{Eigen::Vector2d::Zero(), cov};
    // Factorizes, or fails with a GaussianError.
    auto const density = noise.toDensity();
    if (!density) {
        return;
    }
    for (Eigen::Index j = 0; j < residuals.cols(); ++j) {
        // A triangular solve each.
        logLikelihoods(j) = density->logDensity(residuals.col(j));
    }
    // The density must not be read again; the next toDensity() factorizes.
    noise.setCovariance(widened);
    // end snippet: params-and-density
    EXPECT_TRUE(noise.covarianceLower().isApprox(widened));
}

TEST(PagesDistributions, ADensityEvaluatesManyTimesOnOneFactorization) {
    Residuals const residuals{{0.1, -0.4, 1.2}, {0.3, 0.0, -0.7}};
    Eigen::Vector3d logLikelihoods =
        Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
    evaluate(residuals, 4.0 * Eigen::Matrix2d::Identity(), logLikelihoods);

    Eigen::Matrix2d const cov{{1.0, 0.2}, {0.2, 0.8}};
    double const pi = 3.14159265358979323846;
    for (Eigen::Index j = 0; j < residuals.cols(); ++j) {
        double const expected =
            -0.5 * residuals.col(j).dot(cov.inverse() * residuals.col(j))
            - 0.5 * std::log(cov.determinant()) - std::log(2.0 * pi);
        EXPECT_NEAR(logLikelihoods(j), expected, 1e-12) << "residual " << j;
    }
}

TEST(PagesDistributions, ADensityIsHeldByValue) {
    using Space = Emrys::Linear<2>;
    auto noise = Emrys::GaussianParams<Space>{
        Eigen::Vector2d::Zero(),
        Eigen::Matrix2d::Identity()};
    auto mixture = Emrys::MixtureParams<Emrys::Gaussian<Space>>{};
    mixture.add(0.0, Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity());
    auto const moments = Emrys::Moments<Space>{
        Eigen::Vector2d::Ones(),
        Eigen::Matrix2d::Identity()};

    // snippet: held-by-value
    // A Gaussian, held by value.
    auto const density = noise.toDensity().value();
    // A reference into the temporary would dangle at the semicolon:
    // auto const & dangling = noise.toDensity().value();
    auto const first = mixture[0].component.toDensity().value();
    // May move the components; first must not be read again.
    mixture.add(0.0, moments);
    // end snippet: held-by-value

    EXPECT_NEAR(
        density.logDensity(Eigen::Vector2d::Zero()),
        -std::log(2.0 * 3.14159265358979323846),
        1e-12);
    EXPECT_EQ(mixture.size(), 2);
    static_cast<void>(first);
}


struct Position : Emrys::Linear<2> {};
struct Attitude : Emrys::UnitQuaternion<> {};
struct GyroBias : Emrys::Linear<3> {};
struct Landmark : Emrys::Linear<2> {};
struct Landmarks : Emrys::Repeated<Landmark, 8> {
    using Repeated::Repeated;
};
using State = Emrys::Composite<Position, Attitude, GyroBias, Landmarks>;

TEST(PagesDistributions, AZeroMeanGaussianIsGivenByItsSpread) {
    auto const space =
        State{Position{}, Attitude{}, GyroBias{}, Landmarks{Landmark{}, 3}};
    Eigen::Vector2d const fix{4.0, -2.0};
    Eigen::Matrix2d const landmarkCovariance{{9.0, 0.0}, {0.0, 4.0}};

    // snippet: zero-mean
    // A bias of 0.01 rad/s on each axis, with a zero mean.
    auto const bias =
        Emrys::GaussianParams<GyroBias>{Emrys::StandardDeviation{0.01}};
    auto const prior = Emrys::Product{
        space,
        // The arguments of GaussianParams: a mean, 2 m on each axis.
        Emrys::on<Position>(fix, Emrys::StandardDeviation{2.0}),
        // The identity attitude, 0.1 rad on each axis.
        Emrys::on<Attitude>(Emrys::StandardDeviation{0.1}),
        Emrys::on<GyroBias>(bias),
        // A covariance alone: every landmark at the origin.
        Emrys::onEach<Landmarks>(landmarkCovariance)};
    // end snippet: zero-mean

    auto const moments = prior.moments();
    EXPECT_EQ(moments.mean().head<2>(), fix);
    EXPECT_EQ(moments.mean().segment<4>(2), Emrys::identity(Attitude{}));
    EXPECT_TRUE(moments.mean().tail<9>().isZero());
    EXPECT_EQ(bias.mean(), Eigen::Vector3d::Zero());
    EXPECT_NEAR(moments.covarianceLower()(2, 2), 0.01, 1e-15);
    EXPECT_NEAR(moments.covarianceLower()(5, 5), 1e-4, 1e-18);
    EXPECT_EQ(moments.covarianceLower()(11, 11), 4.0);
    EXPECT_EQ(moments.covarianceLower()(0, 0), 4.0);
    EXPECT_EQ(moments.covarianceLower()(1, 0), 0.0);
}

}  // namespace
