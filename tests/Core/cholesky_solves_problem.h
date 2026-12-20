#pragma once

// What the tests of CholeskyFactorization's solves share (tests/Core/cholesky_solves.cpp,
// tests/Core/cholesky_solves_float.cpp).

#include <EmrysFilter/Core/Cholesky.h>
#include <EmrysFilter/Core/Solve.h>

#include <gtest/gtest.h>

#include "Core/cholesky_problem.h"

#include <Eigen/Cholesky>

namespace EmrysTest::CholeskySolves
{

using namespace EmrysTest::Cholesky;

/// Expects the solves through the factorization of a \a Size × \a Size matrix in \a Scalar to
/// agree with Eigen's LLT and to solve the system: the transposed solve with \a Count right-hand
/// sides, solve() and solveInPlace(), which are its transpose, the quadratic form of the
/// inverse, which the NIS is, and the whitening, whose columns have that form as their squared
/// length.
template <int Size, int Count, typename Scalar = double>
void
expectSolves()
{
    using Matrix = Eigen::Matrix<Scalar, Size, Size>;
    using Rhs = Eigen::Matrix<Scalar, Size, Count>;
    using Vector = Eigen::Matrix<Scalar, Size, 1>;
    using Transposed = Eigen::Matrix<Scalar, Count, Size>;
    Matrix const a = positiveDefinite<Matrix>();
    Rhs const b = Rhs::Random();
    auto const cholesky = CholeskyFactorization<Matrix>{a};
    ASSERT_TRUE(cholesky.isPositiveDefinite());
    auto const llt = Eigen::LLT<Matrix>{a};
    Rhs const expected = llt.solve(b);

    Transposed const transposed = cholesky.template transposedSolve<Transposed>(b);
    EXPECT_TRUE(transposed.isApprox(expected.transpose(), rounding<Scalar>)) << "size " << Size;
    EXPECT_TRUE((a * transposed.transpose()).isApprox(b, rounding<Scalar>)) << "size " << Size;
    EXPECT_EQ(Emrys::internal::transposedSolve<Transposed>(cholesky, b), transposed) << "size " << Size;

    EXPECT_TRUE(cholesky.solve(b).isApprox(expected, rounding<Scalar>)) << "size " << Size;
    Rhs inPlace = b;
    cholesky.solveInPlace(inPlace);
    EXPECT_EQ(inPlace, cholesky.solve(b)) << "size " << Size;
    Vector const first = b.col(0);
    EXPECT_TRUE(cholesky.solve(first).isApprox(expected.col(0), rounding<Scalar>)) << "size " << Size;

    Scalar const form = first.dot(llt.solve(first));
    double const formTolerance = double(rounding<Scalar> * form);
    EXPECT_NEAR(double(cholesky.inverseQuadraticForm(first)), double(form), formTolerance) << "size " << Size;
    EXPECT_NEAR(double(cholesky.inverseQuadraticForm(b.col(0))), double(form), formTolerance) << "size " << Size;

    Rhs whitened = b;
    cholesky.whitenInPlace(whitened);
    Rhs expectedWhitened = b;
    llt.matrixL().solveInPlace(expectedWhitened);
    EXPECT_TRUE(whitened.isApprox(expectedWhitened, rounding<Scalar>)) << "size " << Size;
    EXPECT_NEAR(double(whitened.col(0).squaredNorm()), double(form), formTolerance) << "size " << Size;
    Vector whitenedVector = first;
    cholesky.whitenInPlace(whitenedVector);
    EXPECT_EQ(whitenedVector, Vector{whitened.col(0)}) << "size " << Size;
}

}  // namespace EmrysTest::CholeskySolves
