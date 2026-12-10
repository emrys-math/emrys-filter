// udFactorize(), modifiedWeightedGramSchmidt(), and biermanUpdate() from Core/UdFactorization.h, the three
// algorithms that the U-D form of the Gaussian (decisions.md [gaussian-forms]) is built on: each against the
// covariance it stands for, formed in plain Eigen; the zero pivots and the noiseless measurement, where the code
// departs from its source; and the example of Thornton (1976), Section 2.6, in which the conventional update loses
// a variance to rounding and the U-D update does not.

#include <EmrysFilter/Core/UdFactorization.h>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace
{

// A writable matrix or a temporary block is taken by the Gram-Schmidt factorization, which overwrites it; a const
// matrix is rejected rather than written through.
template <typename W>
concept Orthogonalizable =
    requires(W && w) { Emrys::modifiedWeightedGramSchmidt(std::forward<W>(w), Eigen::Vector3d{}); };

using Block = decltype(std::declval<Eigen::MatrixXd &>().block(0, 0, 2, 3));
using ConstBlock = decltype(std::declval<Eigen::MatrixXd const &>().block(0, 0, 2, 3));
static_assert(Orthogonalizable<Eigen::Matrix<double, 2, 3> &> && Orthogonalizable<Block>);
static_assert(!Orthogonalizable<Eigen::Matrix<double, 2, 3> const &> && !Orthogonalizable<ConstBlock>);

// U D U^T of the factors.
template <typename Matrix>
Matrix
product(Emrys::UdFactors<Matrix> const & factors)
{
    Matrix const result = factors.unitUpper * factors.diagonal.asDiagonal() * factors.unitUpper.transpose();
    return result;
}

// Whether u is unit upper triangular, exactly.
template <typename Matrix>
bool
isUnitUpper(Matrix const & u)
{
    Matrix const strictlyLower = u.template triangularView<Eigen::StrictlyLower>();
    return strictlyLower.isZero(0.0) && (u.diagonal().array() == 1.0).all();
}

// A symmetric positive definite matrix with eigenvalues spread over three decades.
Eigen::Matrix<double, 5, 5>
positiveDefinite()
{
    auto a = Eigen::Matrix<double, 5, 5>{};
    a << 1.0, 0.3, -0.2, 0.5, 0.1,   //
        -0.4, 2.0, 0.7, -0.1, 0.6,   //
        0.2, -0.5, 0.05, 0.3, -0.7,  //
        0.9, 0.1, -0.3, 4.0, 0.2,    //
        -0.6, 0.8, 0.4, -0.2, 0.01;
    Eigen::Matrix<double, 5, 5> const p = a * a.transpose();
    return p;
}

// The factors of [[5, 2], [2, 1]] by hand: d_2 = 1, u_12 = 2 / 1, and d_1 = 5 - 1 * 2^2 = 1.
TEST(UdFactorization, FactorsATwoByTwoByHand)
{
    auto p = Eigen::Matrix2d{};
    p << 5.0, 2.0, 2.0, 1.0;
    auto const factors = Emrys::udFactorize(p);
    ASSERT_TRUE(factors.has_value());
    EXPECT_EQ(factors->diagonal, (Eigen::Vector2d{1.0, 1.0}));
    auto expected = Eigen::Matrix2d{};
    expected << 1.0, 2.0, 0.0, 1.0;
    EXPECT_EQ(factors->unitUpper, expected);
}

// U is unit upper triangular, D is positive, and U D U^T is the matrix, to the rounding of the product. Only the
// lower triangle is read: an upper triangle of NaN changes nothing.
TEST(UdFactorization, FactorsAPositiveDefiniteMatrix)
{
    Eigen::Matrix<double, 5, 5> const p = positiveDefinite();
    auto const factors = Emrys::udFactorize(p);
    ASSERT_TRUE(factors.has_value());
    EXPECT_TRUE(isUnitUpper(factors->unitUpper));
    EXPECT_TRUE((factors->diagonal.array() > 0.0).all());
    EXPECT_TRUE(product(*factors).isApprox(p, 1e-12));

    Eigen::Matrix<double, 5, 5> lowerOnly = p;
    lowerOnly.triangularView<Eigen::StrictlyUpper>().setConstant(std::numeric_limits<double>::quiet_NaN());
    auto const fromLower = Emrys::udFactorize(lowerOnly);
    ASSERT_TRUE(fromLower.has_value());
    EXPECT_EQ(fromLower->unitUpper, factors->unitUpper);
    EXPECT_EQ(fromLower->diagonal, factors->diagonal);
}

// A matrix of run-time size, an expression, and a matrix with no rows are factorized alike.
TEST(UdFactorization, FactorsDynamicSizesAndExpressions)
{
    Eigen::MatrixXd const p = positiveDefinite();
    auto const factors = Emrys::udFactorize(p);
    ASSERT_TRUE(factors.has_value());
    EXPECT_TRUE(product(*factors).isApprox(p, 1e-12));

    auto const doubled = Emrys::udFactorize(2.0 * p);
    ASSERT_TRUE(doubled.has_value());
    EXPECT_TRUE(doubled->unitUpper.isApprox(factors->unitUpper, 1e-12));
    EXPECT_TRUE(doubled->diagonal.isApprox(2.0 * factors->diagonal, 1e-12));

    auto const empty = Emrys::udFactorize(Eigen::MatrixXd{0, 0});
    ASSERT_TRUE(empty.has_value());
    EXPECT_EQ(empty->diagonal.size(), 0);
}

// A positive semidefinite matrix whose singular direction is exact, here a coordinate with no variance, has a zero
// pivot there and a zero column of U above it, which the source's positive definite algorithm would divide by.
// By hand: d_3 = 3, u_13 = 1/3, d_2 = 0, d_1 = 2 - 3 (1/3)^2 = 5/3.
TEST(UdFactorization, ZeroPivotLeavesAZeroColumn)
{
    auto p = Eigen::Matrix3d{};
    p << 2.0, 0.0, 1.0,  //
        0.0, 0.0, 0.0,   //
        1.0, 0.0, 3.0;
    auto const factors = Emrys::udFactorize(p);
    ASSERT_TRUE(factors.has_value());
    EXPECT_TRUE(isUnitUpper(factors->unitUpper));
    EXPECT_EQ(factors->diagonal(1), 0.0);
    EXPECT_EQ(factors->unitUpper(0, 1), 0.0);
    EXPECT_DOUBLE_EQ(factors->diagonal(0), 5.0 / 3.0);
    EXPECT_DOUBLE_EQ(factors->unitUpper(0, 2), 1.0 / 3.0);
    EXPECT_TRUE(product(*factors).isApprox(p, 1e-15));
}

// An indefinite matrix has a negative pivot, and a matrix with NaN or infinity a pivot that is not finite.
TEST(UdFactorization, ReportsWhatItCannotFactorize)
{
    auto indefinite = Eigen::Matrix2d{};
    indefinite << 1.0, 2.0, 2.0, 1.0;
    auto const negative = Emrys::udFactorize(indefinite);
    ASSERT_FALSE(negative.has_value());
    EXPECT_EQ(negative.error(), Emrys::NumericError::NotPositiveDefinite);

    Eigen::Matrix<double, 5, 5> withNaN = positiveDefinite();
    withNaN(3, 1) = std::numeric_limits<double>::quiet_NaN();
    auto const nan = Emrys::udFactorize(withNaN);
    ASSERT_FALSE(nan.has_value());
    EXPECT_EQ(nan.error(), Emrys::NumericError::NonFinite);

    Eigen::Matrix<double, 5, 5> withInfinity = positiveDefinite();
    withInfinity(4, 0) = std::numeric_limits<double>::infinity();
    auto const infinite = Emrys::udFactorize(withInfinity);
    ASSERT_FALSE(infinite.has_value());
    EXPECT_EQ(infinite.error(), Emrys::NumericError::NonFinite);
}

// The factors of W D W^T from W and D are those of the formed product, to its rounding. The reference is
// udFactorize() of the product formed in plain Eigen.
TEST(UdFactorization, GramSchmidtFactorsTheWeightedProduct)
{
    auto w = Eigen::Matrix<double, 4, 7>{};
    w << 1.0, 0.2, -0.3, 0.4, 0.0, 0.5, -0.1,  //
        0.3, 2.0, 0.1, -0.2, 0.6, 0.0, 0.2,    //
        -0.5, 0.4, 0.7, 0.1, -0.3, 0.8, 0.0,   //
        0.2, -0.1, 0.5, 1.5, 0.2, -0.4, 0.9;
    auto weights = Eigen::Matrix<double, 7, 1>{};
    weights << 2.0, 0.5, 1.0, 3.0, 0.25, 4.0, 0.1;
    Eigen::Matrix4d const formed = w * weights.asDiagonal() * w.transpose();
    auto const expected = Emrys::udFactorize(formed).value();

    Eigen::Matrix<double, 4, 7> rows = w;
    auto const factors = Emrys::modifiedWeightedGramSchmidt(rows, weights);
    EXPECT_TRUE(isUnitUpper(factors.unitUpper));
    EXPECT_TRUE(factors.unitUpper.isApprox(expected.unitUpper, 1e-12));
    EXPECT_TRUE(factors.diagonal.isApprox(expected.diagonal, 1e-12));
    EXPECT_TRUE(product(factors).isApprox(formed, 1e-12));

    // A block of a larger buffer of run-time size, passed as a temporary.
    Eigen::MatrixXd buffer = Eigen::MatrixXd::Zero(6, 9);
    buffer.block(1, 1, 4, 7) = w;
    Eigen::VectorXd const dynamicWeights = weights;
    auto const fromBlock = Emrys::modifiedWeightedGramSchmidt(buffer.block(1, 1, 4, 7), dynamicWeights);
    EXPECT_TRUE(fromBlock.unitUpper.isApprox(expected.unitUpper, 1e-12));
    EXPECT_TRUE(fromBlock.diagonal.isApprox(expected.diagonal, 1e-12));
}

// The time update it is for: with W = [F U, G] and the weights (D, Q), the factors are those of
// F P F^T + G Q G^T, formed in plain Eigen. A weight of zero, a noise that drives nothing, is taken.
TEST(UdFactorization, GramSchmidtCarriesFactorsThroughAStep)
{
    Eigen::Matrix<double, 5, 5> const p = positiveDefinite();
    auto const prior = Emrys::udFactorize(p).value();
    auto f = Eigen::Matrix<double, 5, 5>{};
    f << 1.0, 0.1, 0.0, 0.0, 0.0,  //
        0.0, 1.0, 0.1, 0.0, 0.0,   //
        0.0, 0.0, 1.0, 0.0, 0.2,   //
        0.3, 0.0, 0.0, 0.9, 0.0,   //
        0.0, -0.2, 0.0, 0.0, 1.1;
    auto g = Eigen::Matrix<double, 5, 2>{};
    g << 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.2, 0.1, 0.0, 1.0;
    Eigen::Vector2d const q{0.3, 0.0};

    auto w = Eigen::Matrix<double, 5, 7>{};
    w << f * prior.unitUpper, g;
    auto weights = Eigen::Matrix<double, 7, 1>{};
    weights << prior.diagonal, q;
    auto const factors = Emrys::modifiedWeightedGramSchmidt(w, weights);

    Eigen::Matrix<double, 5, 5> const expected = f * p * f.transpose() + g * q.asDiagonal() * g.transpose();
    EXPECT_TRUE(isUnitUpper(factors.unitUpper));
    EXPECT_TRUE((factors.diagonal.array() > 0.0).all());
    EXPECT_TRUE(product(factors).isApprox(expected, 1e-12));
}

// A row that is zero has a zero pivot, and the column of U above it is left zero, as in the source's
// mechanization (Thornton 1976, Appendix D.2), so the factors are finite and their product is still W D W^T.
TEST(UdFactorization, GramSchmidtLeavesAZeroColumnAtAZeroPivot)
{
    auto w = Eigen::Matrix<double, 3, 4>{};
    w << 1.0, 0.5, 0.0, 0.2,  //
        0.0, 0.0, 0.0, 0.0,   //
        0.3, 0.0, 1.0, 0.4;
    Eigen::Vector4d const weights{1.0, 2.0, 0.5, 1.0};
    Eigen::Matrix3d const formed = w * weights.asDiagonal() * w.transpose();
    auto const factors = Emrys::modifiedWeightedGramSchmidt(w, weights);
    EXPECT_EQ(factors.diagonal(1), 0.0);
    EXPECT_EQ(factors.unitUpper(0, 1), 0.0);
    EXPECT_TRUE(factors.unitUpper.allFinite());
    EXPECT_TRUE(product(factors).isApprox(formed, 1e-14));
}

// One scalar update of the factors is the conventional update P - P a a^T P / alpha of the covariance they stand
// for, formed in plain Eigen; the unweighted gain is P a and the returned alpha is a^T P a + r.
TEST(UdFactorization, BiermanUpdateIsTheKalmanUpdate)
{
    Eigen::Matrix<double, 5, 5> const p = positiveDefinite();
    auto factors = Emrys::udFactorize(p).value();
    auto a = Eigen::Matrix<double, 5, 1>{};
    a << 0.5, -1.0, 0.25, 2.0, 0.1;
    double const r = 0.3;

    auto gain = Eigen::Matrix<double, 5, 1>{};
    double const alpha = Emrys::biermanUpdate(factors, a, r, gain);

    Eigen::Matrix<double, 5, 1> const pa = p * a;
    double const expectedAlpha = a.dot(pa) + r;
    Eigen::Matrix<double, 5, 5> const expected = p - pa * pa.transpose() / expectedAlpha;
    EXPECT_NEAR(alpha, expectedAlpha, 1e-12 * expectedAlpha);
    EXPECT_TRUE(gain.isApprox(pa, 1e-12));
    EXPECT_TRUE(isUnitUpper(factors.unitUpper));
    EXPECT_TRUE((factors.diagonal.array() > 0.0).all());
    EXPECT_TRUE(product(factors).isApprox(expected, 1e-11));

    // The coefficients as a row of a Jacobian of run-time size, and the factors of run-time size.
    Eigen::MatrixXd const dynamicP = p;
    auto dynamicFactors = Emrys::udFactorize(dynamicP).value();
    Eigen::MatrixXd const jacobian = a.transpose();
    auto dynamicGain = Eigen::VectorXd{5};
    double const dynamicAlpha = Emrys::biermanUpdate(dynamicFactors, jacobian.row(0), r, dynamicGain);
    EXPECT_EQ(dynamicAlpha, alpha);
    EXPECT_EQ(dynamicFactors.unitUpper, factors.unitUpper);
    EXPECT_EQ(dynamicFactors.diagonal, factors.diagonal);
}

// A measurement with no noise, which the source's r > 0 excludes, is taken at the limit: the updated covariance
// is P - P a a^T P / (a^T P a), singular along a, with D still free of negative entries. With the measurement of
// the first coordinate alone the first partial sum alpha_1 is the only one that grows from zero.
TEST(UdFactorization, BiermanUpdateTakesANoiselessMeasurement)
{
    Eigen::Matrix<double, 5, 5> const p = positiveDefinite();
    for (auto const & a :
         {Eigen::Matrix<double, 5, 1>{0.5, -1.0, 0.25, 2.0, 0.1},
          Eigen::Matrix<double, 5, 1>{0.0, 0.0, 1.0, 0.0, 0.0},
          Eigen::Matrix<double, 5, 1>{0.0, 0.0, 0.0, 0.0, 1.0}})
    {
        auto factors = Emrys::udFactorize(p).value();
        auto gain = Eigen::Matrix<double, 5, 1>{};
        double const alpha = Emrys::biermanUpdate(factors, a, 0.0, gain);

        Eigen::Matrix<double, 5, 1> const pa = p * a;
        Eigen::Matrix<double, 5, 5> const expected = p - pa * pa.transpose() / a.dot(pa);
        EXPECT_NEAR(alpha, a.dot(pa), 1e-12 * alpha);
        EXPECT_TRUE(factors.unitUpper.allFinite());
        EXPECT_TRUE((factors.diagonal.array() >= 0.0).all());
        EXPECT_TRUE((product(factors) - expected).isZero(1e-10));
        // The measured combination has no variance left.
        EXPECT_NEAR(a.dot(product(factors) * a), 0.0, 1e-10);
    }
}

// A noiseless measurement of a combination that already has no variance gives an innovation with no variance:
// alpha is zero, and the factors are left as they were, with no gain.
TEST(UdFactorization, BiermanUpdateLeavesTheFactorsWhenTheInnovationHasNoVariance)
{
    auto factors = Emrys::UdFactors<Eigen::Matrix3d>{};
    factors.unitUpper << 1.0, 0.5, 0.25,  //
        0.0, 1.0, -0.5,                   //
        0.0, 0.0, 1.0;
    factors.diagonal << 0.0, 2.0, 0.0;
    auto const before = factors;
    // f = U^T a is (1, 0, 0), along the direction of the first zero in D.
    Eigen::Vector3d const a{1.0, -0.5, -0.5};
    auto gain = Eigen::Vector3d{};
    double const alpha = Emrys::biermanUpdate(factors, a, 0.0, gain);
    EXPECT_EQ(alpha, 0.0);
    EXPECT_EQ(factors.unitUpper, before.unitUpper);
    EXPECT_EQ(factors.diagonal, before.diagonal);
    EXPECT_TRUE(gain.isZero(0.0));
}

// The example of Thornton (1976), Section 2.6, Eqs. (2.81) and (2.82), in float: the prior covariance is
// sigma^2 I with sigma = 1 / epsilon, the measurements are z_1 = x_1 + epsilon x_2 + nu_1 and
// z_2 = x_1 + x_2 + nu_2 with unit variances, and epsilon is small enough that 1 + epsilon^2 rounds to 1. The
// source reports that the conventional update P - K a^T P then computes a variance of zero where the exact one
// is about 2, and a negative one after the second measurement, while the U-D update computes the rounded exact
// answer. The reference is the same two updates in double, where 1 + epsilon^2 does not round to 1. The worst
// difference seen between the U-D result in float and that reference is 2.8e-8 of the covariance's norm, under
// Clang and GCC alike; the bound is ten times that, and the conventional update's error is of order one.
TEST(UdFactorization, ThorntonsExampleKeepsThePrecisionTheConventionalUpdateLoses)
{
    float const epsilon = 1e-4F;
    ASSERT_EQ(1.0F + epsilon * epsilon, 1.0F);
    float const sigma = 1.0F / epsilon;
    Eigen::Matrix<float, 2, 2> const coefficients{{1.0F, epsilon}, {1.0F, 1.0F}};

    // In double, by the conventional update, after each measurement.
    auto exact = std::array<Eigen::Matrix2d, 2>{};
    Eigen::Matrix2d running = double(sigma) * double(sigma) * Eigen::Matrix2d::Identity();
    for (std::size_t i = 0; i < 2; ++i)
    {
        Eigen::Vector2d const a = coefficients.row(Eigen::Index(i)).transpose().cast<double>();
        Eigen::Vector2d const pa = running * a;
        running -= pa * pa.transpose() / (a.dot(pa) + 1.0);
        exact[i] = running;
    }
    EXPECT_NEAR(exact[0](0, 0), 2.0, 1e-3);

    // In float, by the conventional update: the first measurement leaves no variance in x_1, and the second a
    // negative one.
    Eigen::Matrix2f conventional = sigma * sigma * Eigen::Matrix2f::Identity();
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        Eigen::Vector2f const a = coefficients.row(i).transpose();
        Eigen::Vector2f const gain = conventional * a / (a.dot(conventional * a) + 1.0F);
        conventional = conventional - gain * (a.transpose() * conventional);
        EXPECT_LE(conventional(0, 0), 0.0F);
    }
    EXPECT_LT(conventional(0, 0), 0.0F);

    // In float, by the U-D update.
    auto factors = Emrys::UdFactors<Eigen::Matrix2f>{Eigen::Matrix2f::Identity(), Eigen::Vector2f{}};
    factors.diagonal.setConstant(sigma * sigma);
    auto gain = Eigen::Vector2f{};
    for (std::size_t i = 0; i < 2; ++i)
    {
        float const alpha = Emrys::biermanUpdate(factors, coefficients.row(Eigen::Index(i)), 1.0F, gain);
        EXPECT_GT(alpha, 0.0F);
        EXPECT_TRUE((factors.diagonal.array() > 0.0F).all());
        Eigen::Matrix2d const fromFactors = product(factors).cast<double>();
        EXPECT_LT((fromFactors - exact[i]).norm(), 3e-7 * exact[i].norm())
            << (fromFactors - exact[i]).norm() / exact[i].norm();
    }
}

}  // namespace
