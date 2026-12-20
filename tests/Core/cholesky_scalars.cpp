// CholeskyFactorization ([own-cholesky]) of an expression and a block, and in an automatic-differentiation scalar.

#include <EmrysFilter/Core/Cholesky.h>
#include <EmrysFilter/Core/Solve.h>

#include <gtest/gtest.h>

#include "Core/cholesky_problem.h"

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <unsupported/Eigen/AutoDiff>

#include <algorithm>
#include <bit>
#include <complex>
#include <cstdint>
#include <limits>
#include <type_traits>

using namespace EmrysTest::Cholesky;

namespace
{

// A matrix given as an expression, here a sum, is evaluated once and factorized, and a block of a
// larger matrix, which has its coefficients in memory, is read where it is: both give the factor
// of the same matrix held as a plain one.
TEST(Cholesky, FactorizesAnExpressionAndABlock)
{
    using Matrix = Eigen::Matrix<double, 4, 4>;
    Matrix const a = positiveDefinite<Matrix>();
    Matrix const noise = Matrix::Identity();
    Matrix const sum = a + noise;
    auto const expected = CholeskyFactorization<Matrix>{sum};
    ASSERT_TRUE(expected.isPositiveDefinite());

    auto const fromExpression = CholeskyFactorization<Matrix>{a + noise};
    ASSERT_TRUE(fromExpression.isPositiveDefinite());
    EXPECT_EQ(fromExpression.lower(), expected.lower());

    Eigen::Matrix<double, 6, 6> larger = Eigen::Matrix<double, 6, 6>::Zero();
    larger.block<4, 4>(1, 1) = sum;
    auto const fromBlock = CholeskyFactorization<Matrix>{larger.block<4, 4>(1, 1)};
    ASSERT_TRUE(fromBlock.isPositiveDefinite());
    EXPECT_EQ(fromBlock.lower(), expected.lower());
}

// The factorization made here runs in an automatic-differentiation scalar, whose columns have no
// packets: the factor's values are the double factorization's, the derivative of its first
// diagonal element, sqrt(a00), with respect to a00 is 1 / (2 sqrt(a00)), and the derivative of the
// log-determinant with respect to a00 is the first diagonal element of the inverse.
TEST(Cholesky, FactorizesInAnAutoDiffScalar)
{
    using Dual = Eigen::AutoDiffScalar<Eigen::Matrix<double, 1, 1>>;
    using DualMatrix = Eigen::Matrix<Dual, 3, 3>;
    Eigen::Matrix3d const a = positiveDefinite<Eigen::Matrix3d>();
    DualMatrix dual = a.cast<Dual>();
    for (int i = 0; i < 9; ++i)
    {
        dual(i).derivatives().setZero();
    }
    dual(0, 0).derivatives()(0) = 1.0;

    auto const cholesky = CholeskyFactorization<DualMatrix>{dual};

    ASSERT_TRUE(cholesky.isPositiveDefinite());
    Eigen::Matrix3d const expected = CholeskyFactorization<Eigen::Matrix3d>{a}.lower();
    DualMatrix const factor = cholesky.lower();
    for (int j = 0; j < 3; ++j)
    {
        for (int i = j; i < 3; ++i)
        {
            EXPECT_NEAR(factor(i, j).value(), expected(i, j), 1e-14);
        }
    }
    EXPECT_NEAR(factor(0, 0).derivatives()(0), 0.5 / expected(0, 0), 1e-12);
    Dual const logDeterminant = cholesky.logDeterminant();
    Eigen::Matrix3d const inverse = a.inverse();
    EXPECT_NEAR(logDeterminant.derivatives()(0), inverse(0, 0), 1e-10);
}

}  // namespace
