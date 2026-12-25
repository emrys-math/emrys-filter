// mardia() of a particle set [mardia-statistics]: hand values in one dimension; the definition's double sum over
// pairs of particles, computed here, against the linear sum, with unequal weights, at a fixed size, a run-time size, a
// size whose third moments go on the heap, and on a manifold; a particle of twice the weight as two particles;
// invariance under an affine map; draws of a Gaussian within the published noise, and a curved cloud far outside it;
// a zero-weight particle left out; and each error. parallel_particles.cpp compares it under a policy with Sequential,
// and allocation_particles.cpp counts its allocations.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Mardia.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>

#include "Spaces/unit_quaternion.h"

using Emrys::Linear;
using Emrys::mardia;
using Emrys::NumericError;
using Emrys::ParticleSet;

namespace
{

constexpr double inf = std::numeric_limits<double>::infinity();

// Unequal log-weights that do not sum to one.
Eigen::ArrayXd
unequalLogWeights(Eigen::Index count)
{
    return Eigen::ArrayXd::NullaryExpr(count, [](Eigen::Index i) {
        return std::log(1.0 + double(i % 5));
    });
}

// Points with no symmetry, so that the skewness is not zero.
Eigen::MatrixXd
unevenPoints(Eigen::Index rows, Eigen::Index count, unsigned seed)
{
    auto rng = std::mt19937_64{seed};
    auto exponential = std::exponential_distribution<double>{1.0};
    Eigen::MatrixXd points(rows, count);
    for (Eigen::Index j = 0; j < count; ++j)
    {
        for (Eigen::Index i = 0; i < rows; ++i)
        {
            points(i, j) = exponential(rng) + (i > 0 ? 0.5 * points(i - 1, j) : 0.0);
        }
    }
    return points;
}

// The definitions, by the inverse covariance: the skewness as the double sum over pairs of particles.
template <typename Particles>
void
expectMatchesTheDefinition(Particles const & particles)
{
    auto const moments = particles.moments();
    auto const weights = particles.normalizedWeights();
    ASSERT_TRUE(moments && weights);
    Eigen::MatrixXd deviations(moments->covarianceLower().rows(), particles.size());
    for (Eigen::Index i = 0; i < particles.size(); ++i)
    {
        deviations.col(i) = Emrys::minus(particles.space(), particles.states().col(i), moments->mean());
    }
    Eigen::MatrixXd const covariance = moments->covarianceLower();
    Eigen::MatrixXd const products = deviations.transpose() * covariance.inverse() * deviations;
    double skewness = 0;
    double kurtosis = 0;
    for (Eigen::Index i = 0; i < particles.size(); ++i)
    {
        for (Eigen::Index j = 0; j < particles.size(); ++j)
        {
            skewness += (*weights)(i) * (*weights)(j)*std::pow(products(i, j), 3);
        }
        kurtosis += (*weights)(i)*products(i, i) * products(i, i);
    }
    auto const shape = mardia(particles);
    ASSERT_TRUE(shape);
    EXPECT_NEAR(shape->skewness, skewness, 1e-9 * skewness);
    EXPECT_NEAR(shape->kurtosis, kurtosis, 1e-9 * kurtosis);
}

}  // namespace

// One of four points apart from the rest is a Bernoulli variable of p = 1/4, whose squared skewness is
// (1 - 2p)^2 / (p q) = 4/3 and whose kurtosis is 1 / (p q) - 3 = 7/3. Two equal points have a skewness of zero and
// the least kurtosis there is, d^2 = 1.
TEST(Mardia, OneDimensionMatchesHandValues)
{
    auto const bernoulli = mardia(ParticleSet<Linear<1>>{Eigen::Matrix<double, 1, 4>{0.0, 0.0, 0.0, 1.0}});
    ASSERT_TRUE(bernoulli);
    EXPECT_NEAR(bernoulli->skewness, 4.0 / 3.0, 1e-12);
    EXPECT_NEAR(bernoulli->kurtosis, 7.0 / 3.0, 1e-12);

    auto const peaks = mardia(ParticleSet<Linear<1>>{Eigen::Matrix<double, 1, 2>{-3.0, 5.0}});
    ASSERT_TRUE(peaks);
    EXPECT_NEAR(peaks->skewness, 0.0, 1e-12);
    EXPECT_NEAR(peaks->kurtosis, 1.0, 1e-12);
}

// The third moments of 32 coordinates are past Eigen's limit for the stack.
TEST(Mardia, MatchesTheDoubleSumOverPairs)
{
    expectMatchesTheDefinition(ParticleSet<Linear<3>>{unevenPoints(3, 40, 1), unequalLogWeights(40)});
    expectMatchesTheDefinition(ParticleSet<Linear<Eigen::Dynamic>>{unevenPoints(4, 40, 2), unequalLogWeights(40)});
    expectMatchesTheDefinition(ParticleSet<Linear<32>>{unevenPoints(32, 90, 3), unequalLogWeights(90)});
}

// On a manifold the deviations are the differences from the mean, three for a quaternion's four coefficients.
TEST(Mardia, UsesTheDifferencesOfANonlinearSpace)
{
    Eigen::MatrixXd const rotations = 0.1 * unevenPoints(3, 40, 4);
    Eigen::Matrix4Xd states(4, rotations.cols());
    for (Eigen::Index i = 0; i < rotations.cols(); ++i)
    {
        states.col(i) = EmrysTest::exponential(Eigen::Vector3d{rotations.col(i)});
    }
    expectMatchesTheDefinition(
        ParticleSet<Emrys::UnitQuaternion<>>{Emrys::UnitQuaternion<>{}, states, unequalLogWeights(40)}
    );
}

TEST(Mardia, AParticleOfTwiceTheWeightCountsAsTwo)
{
    Eigen::Matrix2Xd const points = unevenPoints(2, 12, 5);
    Eigen::ArrayXd logWeights = Eigen::ArrayXd::Zero(12);
    logWeights(3) = std::log(2.0);
    Eigen::Matrix2Xd repeated(2, 13);
    repeated << points, points.col(3);
    auto const weighted = mardia(ParticleSet<Linear<2>>{points, logWeights});
    auto const twice = mardia(ParticleSet<Linear<2>>{repeated});
    ASSERT_TRUE(weighted && twice);
    EXPECT_NEAR(weighted->skewness, twice->skewness, 1e-11);
    EXPECT_NEAR(weighted->kurtosis, twice->kurtosis, 1e-11);
}

TEST(Mardia, IsUnchangedByAnAffineMap)
{
    Eigen::Matrix2Xd const points = unevenPoints(2, 50, 6);
    Eigen::Matrix2d const map{{100.0, -3.0}, {0.2, 0.01}};
    Eigen::Matrix2Xd const mapped = (map * points).colwise() + Eigen::Vector2d{7.0, -4.0};
    auto const before = mardia(ParticleSet<Linear<2>>{points});
    auto const after = mardia(ParticleSet<Linear<2>>{mapped});
    ASSERT_TRUE(before && after);
    EXPECT_NEAR(after->skewness, before->skewness, 1e-8);
    EXPECT_NEAR(after->kurtosis, before->kurtosis, 1e-8);
}

// Of N draws of a Gaussian, N b_1 / 6 is chi-squared with d (d + 1) (d + 2) / 6 = 4 degrees of freedom, beyond 40 with
// probability 4e-8, and b_2 has mean d (d + 2) = 8 and standard deviation sqrt(8 d (d + 2) / N), of which this allows
// six. The same draws bent along a parabola are far outside both.
TEST(Mardia, GaussianDrawsAreWithinTheNoiseAndABentCloudIsNot)
{
    constexpr Eigen::Index count = 20000;
    auto rng = std::mt19937_64{7};
    auto const gaussian =
        Emrys::GaussianParams<Linear<2>>{Eigen::Vector2d{1.0, -2.0}, Eigen::Matrix2d{{2.0, 0.6}, {0.6, 0.5}}};
    auto particles = ParticleSet<Linear<2>>{Emrys::drawSamples(gaussian.toDensity().value(), count, rng)};
    double const skewnessNoise = 6.0 * 40.0 / double(count);
    double const kurtosisNoise = 6.0 * std::sqrt(8.0 * 8.0 / double(count));
    auto const straight = mardia(particles);
    ASSERT_TRUE(straight);
    EXPECT_LT(straight->skewness, skewnessNoise);
    EXPECT_NEAR(straight->kurtosis, 8.0, kurtosisNoise);

    Eigen::Matrix2Xd bent = particles.states();
    bent.row(1).array() += (bent.row(0).array() - 1.0).square();
    auto const curved = mardia(ParticleSet<Linear<2>>{bent});
    ASSERT_TRUE(curved);
    EXPECT_GT(curved->skewness, 100.0 * skewnessNoise);
    EXPECT_GT(curved->kurtosis, 8.0 + 10.0 * kurtosisNoise);
}

TEST(Mardia, LeavesOutAParticleOfZeroWeight)
{
    Eigen::Matrix2Xd const points = unevenPoints(2, 12, 8);
    Eigen::Matrix2Xd withNan(2, 13);
    withNan << points, Eigen::Vector2d::Constant(std::numeric_limits<double>::quiet_NaN());
    Eigen::ArrayXd logWeights = Eigen::ArrayXd::Zero(13);
    logWeights(12) = -inf;
    auto const without = mardia(ParticleSet<Linear<2>>{points});
    auto const with = mardia(ParticleSet<Linear<2>>{withNan, logWeights});
    ASSERT_TRUE(without && with);
    EXPECT_NEAR(with->skewness, without->skewness, 1e-11);
    EXPECT_NEAR(with->kurtosis, without->kurtosis, 1e-11);
}

// Three points of a line in three dimensions leave a covariance that is singular, though rounding may leave every pivot
// of its factorization positive.
TEST(Mardia, ReportsEachError)
{
    using Particles = ParticleSet<Linear<3>>;
    EXPECT_EQ(mardia(Particles{}).error(), NumericError::Empty);

    Eigen::Matrix3Xd points = unevenPoints(3, 8, 9);
    EXPECT_EQ(mardia(Particles{points, Eigen::ArrayXd::Constant(8, -inf)}).error(), NumericError::ZeroSum);
    EXPECT_EQ(mardia(Particles{points.leftCols<1>()}).error(), NumericError::NotPositiveDefinite);

    Eigen::Matrix3Xd line(3, 3);
    line << 0.1 * Eigen::Vector3d{1.0, 0.3, 0.7}, 0.7 * Eigen::Vector3d{1.0, 0.3, 0.7},
        1.1 * Eigen::Vector3d{1.0, 0.3, 0.7};
    EXPECT_EQ(mardia(Particles{line}).error(), NumericError::NotPositiveDefinite);

    points(1, 4) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(mardia(Particles{points}).error(), NumericError::NonFinite);
}
