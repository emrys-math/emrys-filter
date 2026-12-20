// CholeskyFactorization ([own-cholesky], [innovation-cholesky]): its solves and its whitening, with a fixed and a
// dynamic number of right-hand sides, and the Eigen::LLT it holds for any other matrix. The solves in float and long
// double are in cholesky_solves_float.cpp.

#include <EmrysFilter/Core/Cholesky.h>
#include <EmrysFilter/Core/Solve.h>

#include <gtest/gtest.h>

#include "Core/cholesky_problem.h"
#include "Core/cholesky_solves_problem.h"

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
using namespace EmrysTest::CholeskySolves;

namespace
{

/// Expects the factorization of a \a Matrix, \a size × \a size where that is not fixed, to be
/// Eigen's: the same factor, log-determinant, quadratic form, solve, and transposed solve, exactly.
template <typename Matrix>
void
expectFactorizesByEigen(Eigen::Index size = Matrix::RowsAtCompileTime)
{
    using Scalar = typename Matrix::Scalar;
    using Rhs = Eigen::Matrix<Scalar, Matrix::RowsAtCompileTime, Eigen::Dynamic>;
    using Vector = Eigen::Matrix<Scalar, Matrix::RowsAtCompileTime, 1>;
    using Transposed = Eigen::Matrix<Scalar, Eigen::Dynamic, Matrix::RowsAtCompileTime>;
    ASSERT_FALSE(Emrys::internal::factorizesByColumns<Matrix>);
    Matrix const a = positiveDefinite<Matrix>(size);
    Rhs const b = Rhs::Random(size, 3);

    auto const cholesky = CholeskyFactorization<Matrix>{a};

    ASSERT_TRUE(cholesky.isPositiveDefinite());
    EXPECT_EQ(cholesky.rows(), size);
    auto const llt = Eigen::LLT<Matrix>{a};
    EXPECT_EQ(cholesky.lower(), Matrix{llt.matrixL()});
    EXPECT_EQ(cholesky.logDeterminant(), Scalar(2) * llt.matrixLLT().diagonal().array().log().sum());
    Vector whitened = b.col(0);
    llt.matrixL().solveInPlace(whitened);
    EXPECT_EQ(cholesky.inverseQuadraticForm(b.col(0)), whitened.squaredNorm());
    Rhs const solved = llt.solve(b);
    EXPECT_EQ(cholesky.solve(b), solved);
    Rhs inPlace = b;
    cholesky.solveInPlace(inPlace);
    EXPECT_EQ(inPlace, solved);
    Transposed const transposed = solved.transpose();
    EXPECT_EQ(Emrys::internal::transposedSolve<Transposed>(cholesky, b), transposed);
    Rhs whitenedByEigen = b;
    llt.matrixL().solveInPlace(whitenedByEigen);
    Rhs whitenedHere = b;
    cholesky.whitenInPlace(whitenedHere);
    EXPECT_EQ(whitenedHere, whitenedByEigen);
}

// A fixed size above 24, a dynamic size, and a bounded one are factorized and solved by the
// Eigen::LLT that the factorization holds, as before it was the library's own; so are a complex
// matrix and an empty one.
TEST(Cholesky, FactorizesOtherSizesByEigen)
{
    expectFactorizesByEigen<Eigen::Matrix<double, 25, 25>>();
    expectFactorizesByEigen<Eigen::MatrixXd>(5);
    expectFactorizesByEigen<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 6, 6>>(4);
    EXPECT_FALSE((Emrys::internal::factorizesByColumns<Eigen::Matrix<std::complex<double>, 3, 3>>));
    EXPECT_FALSE((Emrys::internal::factorizesByColumns<Eigen::Matrix<double, 0, 0>>));
}

// The solves through a factorization made here agree with Eigen's, with one right-hand side, a
// few, a number that is not a multiple of a packet, and more of them than the size, in double; in
// float and in long double in cholesky_solves_float.cpp.
TEST(Cholesky, SolvesThroughTheFactorization)
{
    expectSolves<1, 1>();
    expectSolves<1, 4>();
    expectSolves<3, 1>();
    expectSolves<3, 7>();
    expectSolves<4, 4>();
    expectSolves<6, 5>();
    expectSolves<12, 6>();
    expectSolves<24, 3>();
}

// The transposed solve writes into a result whose number of right-hand sides is known only at
// run time, as the gain of a state of dynamic size is, and solveInPlace() into such a matrix.
TEST(Cholesky, SolvesWithADynamicNumberOfRightHandSides)
{
    Eigen::Matrix3d const a = positiveDefinite<Eigen::Matrix3d>();
    Eigen::Matrix<double, 3, Eigen::Dynamic> const b = Eigen::Matrix<double, 3, Eigen::Dynamic>::Random(3, 5);
    auto const cholesky = CholeskyFactorization<Eigen::Matrix3d>{a};
    ASSERT_TRUE(cholesky.isPositiveDefinite());

    auto const x = Emrys::internal::transposedSolve<Eigen::Matrix<double, Eigen::Dynamic, 3>>(cholesky, b);

    ASSERT_EQ(x.rows(), 5);
    Eigen::Matrix<double, 3, Eigen::Dynamic> const expected = Eigen::LLT<Eigen::Matrix3d>{a}.solve(b);
    EXPECT_TRUE(x.isApprox(expected.transpose(), 1e-12));
    Eigen::Matrix<double, 3, Eigen::Dynamic> inPlace = b;
    cholesky.solveInPlace(inPlace);
    EXPECT_TRUE(inPlace.isApprox(expected, 1e-12));
    Eigen::Matrix<double, 3, Eigen::Dynamic> whitened = b;
    cholesky.whitenInPlace(whitened);
    EXPECT_TRUE((whitened.transpose() * whitened).isApprox(b.transpose() * expected, 1e-12));
}

}  // namespace
