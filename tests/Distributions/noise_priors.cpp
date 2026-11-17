// The priors of an adapted noise, InverseGamma and InverseWishart (decisions.md [adaptive-noise]): each
// log-density against its formula, the factories by mean and degrees of freedom and their checks
// [checked-factories], the moments, a one-dimensional InverseWishart as the InverseGamma it is, and the mean of
// many draws.

#include <EmrysFilter/Distributions/InverseGamma.h>
#include <EmrysFilter/Distributions/InverseWishart.h>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <type_traits>

using Emrys::InverseGamma;
using Emrys::InverseWishart;
using Emrys::Linear;
using Emrys::NumericError;

namespace
{

constexpr double inf = std::numeric_limits<double>::infinity();

// An inverse-gamma's log-density by its formula.
double
inverseGammaLogDensity(double x, double alpha, double beta)
{
    return alpha * std::log(beta) - std::lgamma(alpha) - (alpha + 1) * std::log(x) - beta / x;
}

// Built only by its factories [named-values].
static_assert(!std::is_constructible_v<InverseGamma<Linear<1>>, double, double>);

}  // namespace

TEST(InverseGamma, FromShapeAndScaleTakesTheValuesInOrder)
{
    auto const prior = InverseGamma<Linear<2>>::fromShapeAndScale(Eigen::Vector2d{3.0, 4.0}, 2.0);
    EXPECT_EQ(prior.shape(), (Eigen::Vector2d{3.0, 4.0}));
    EXPECT_EQ(prior.scale(), (Eigen::Vector2d{2.0, 2.0}));
}

TEST(InverseGamma, LogDensityMatchesTheFormula)
{
    auto const prior = InverseGamma<Linear<2>>::fromShapeAndScale(Eigen::Vector2d{3.0, 2.5}, Eigen::Vector2d{2.0, 0.5});
    Eigen::Vector2d const x{0.7, 1.9};
    double const expected = inverseGammaLogDensity(0.7, 3.0, 2.0) + inverseGammaLogDensity(1.9, 2.5, 0.5);
    EXPECT_NEAR(prior.logDensity(x), expected, 1e-13);
    EXPECT_NEAR(prior.density(x), std::exp(expected), 1e-13);
    EXPECT_EQ(prior.logDensity(Eigen::Vector2d{0.0, 1.0}), -inf);
    EXPECT_EQ(prior.logDensity(Eigen::Vector2d{-1.0, 1.0}), -inf);
}

// The mean and degrees of freedom are the scaled inverse chi-squared's: shape nu / 2, and the scale that puts the
// mean where it is given.
TEST(InverseGamma, FromMeanAndDegreesOfFreedomPutsTheMeanWhereGiven)
{
    auto const prior = InverseGamma<Linear<2>>::fromMeanAndDegreesOfFreedom(Eigen::Vector2d{0.25, 0.01}, 6.0);
    EXPECT_EQ(prior.shape(), (Eigen::Vector2d{3.0, 3.0}));
    EXPECT_NEAR(prior.scale()(0), 0.5, 1e-15);
    EXPECT_NEAR(prior.scale()(1), 0.02, 1e-15);
    auto const moments = prior.moments();
    EXPECT_NEAR(moments.mean()(0), 0.25, 1e-15);
    EXPECT_NEAR(moments.mean()(1), 0.01, 1e-15);
    // beta^2 / ((alpha - 1)^2 (alpha - 2)) = mean^2 / (alpha - 2).
    EXPECT_NEAR(moments.covarianceLower()(0, 0), 0.0625, 1e-15);
    EXPECT_EQ(moments.covarianceLower()(1, 0), 0.0);
}

TEST(InverseGamma, MomentsAreInfiniteWhereTheyDoNotExist)
{
    auto const prior = InverseGamma<Linear<2>>::fromShapeAndScale(Eigen::Vector2d{0.5, 1.5}, 1.0);
    auto const moments = prior.moments();
    EXPECT_EQ(moments.mean()(0), inf);
    EXPECT_NEAR(moments.mean()(1), 2.0, 1e-15);
    EXPECT_EQ(moments.covarianceLower()(1, 1), inf);
}

TEST(InverseGamma, DrawsAverageToTheMean)
{
    auto const prior = InverseGamma<Linear<2>>::fromMeanAndDegreesOfFreedom(Eigen::Vector2d{0.25, 2.0}, 12.0);
    auto rng = std::mt19937_64{5};
    auto const draws = drawSamples(prior, 40000, rng).collect();
    Eigen::Vector2d const mean = draws.rowwise().mean();
    EXPECT_NEAR(mean(0), 0.25, 0.005);
    EXPECT_NEAR(mean(1), 2.0, 0.04);
    EXPECT_TRUE((draws.array() > 0.0).all());
}

TEST(InverseWishart, FromMeanAndDegreesOfFreedomScalesTheMean)
{
    Eigen::Matrix2d const mean{{1.0, 0.2}, {0.2, 0.8}};
    auto const prior = InverseWishart<Linear<2>>::fromMeanAndDegreesOfFreedom(mean, 7.0);
    ASSERT_TRUE(prior);
    EXPECT_EQ(prior->degreesOfFreedom(), 7.0);
    EXPECT_LT((prior->scaleMatrix() - 4.0 * mean).norm(), 1e-14);
    EXPECT_LT((prior->mean() - mean).norm(), 1e-14);
    EXPECT_LT((prior->scaleLower() * prior->scaleLower().transpose() - 4.0 * mean).norm(), 1e-13);
}

TEST(InverseWishart, RefusesAMatrixThatIsNotPositiveDefinite)
{
    Eigen::Matrix2d const indefinite{{1.0, 2.0}, {2.0, 1.0}};
    auto const prior = InverseWishart<Linear<2>>::fromScaleAndDegreesOfFreedom(indefinite, 5.0);
    ASSERT_FALSE(prior);
    EXPECT_EQ(prior.error(), NumericError::NotPositiveDefinite);
}

// Over one coordinate it is the inverse-gamma of shape nu / 2 and scale V / 2.
TEST(InverseWishart, OverOneCoordinateIsTheInverseGamma)
{
    Eigen::Matrix<double, 1, 1> const scale{3.0};
    auto const prior = InverseWishart<Linear<1>>::fromScaleAndDegreesOfFreedom(scale, 5.0);
    ASSERT_TRUE(prior);
    for (double const x : {0.3, 1.0, 2.7})
    {
        EXPECT_NEAR(prior->logDensity(Eigen::Matrix<double, 1, 1>{x}), inverseGammaLogDensity(x, 2.5, 1.5), 1e-13);
    }
}

// The density of a 2x2 against the formula with the multivariate gamma written out.
TEST(InverseWishart, LogDensityMatchesTheFormula)
{
    Eigen::Matrix2d const v{{2.0, 0.3}, {0.3, 1.0}};
    double const nu = 6.0;
    auto const prior = InverseWishart<Linear<2>>::fromScaleAndDegreesOfFreedom(v, nu);
    ASSERT_TRUE(prior);
    Eigen::Matrix2d const x{{0.5, -0.1}, {-0.1, 0.4}};
    double const logGamma2 = 0.5 * std::log(std::numbers::pi) + std::lgamma(nu / 2) + std::lgamma(nu / 2 - 0.5);
    double const expected = nu / 2 * std::log(v.determinant()) - nu * std::log(2.0) - logGamma2
                          - (nu + 3) / 2 * std::log(x.determinant()) - 0.5 * (v * x.inverse()).trace();
    EXPECT_NEAR(prior->logDensity(x), expected, 1e-12);
    EXPECT_EQ(prior->logDensity(Eigen::Matrix2d{{1.0, 2.0}, {2.0, 1.0}}), -inf);
}

TEST(InverseWishart, DrawsAverageToTheMean)
{
    Eigen::Matrix2d const mean{{1.0, 0.3}, {0.3, 0.5}};
    auto const prior = InverseWishart<Linear<2>>::fromMeanAndDegreesOfFreedom(mean, 20.0);
    ASSERT_TRUE(prior);
    auto rng = std::mt19937_64{9};
    Eigen::Matrix2d sum = Eigen::Matrix2d::Zero();
    int const n = 20000;
    for (int i = 0; i < n; ++i)
    {
        Eigen::Matrix2d const draw = drawSample(*prior, rng);
        EXPECT_GT(draw.determinant(), 0.0);
        sum += draw;
    }
    EXPECT_LT((sum / n - mean).norm(), 0.02);
}
