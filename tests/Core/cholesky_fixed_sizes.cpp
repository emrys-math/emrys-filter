// CholeskyFactorization's own factorization without square roots, by whole columns, of a real matrix of each fixed
// size up to 24 ([own-cholesky]), against Eigen's LLT and against the matrix itself.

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

/// Expects the factorization of a \a Size × \a Size matrix in \a Scalar to be the one made here,
/// to agree with Eigen's LLT in its factor and its log-determinant, and to give back the matrix.
/// The two differ by rounding: the factor here is the unit factor times the roots of the pivots,
/// and the log-determinant the sum of the pivots' logarithms.
template <int Size, typename Scalar = double>
void
expectFactorizes()
{
    using Matrix = Eigen::Matrix<Scalar, Size, Size>;
    ASSERT_TRUE(Emrys::internal::factorizesByColumns<Matrix>);
    Matrix const a = positiveDefinite<Matrix>();

    auto const cholesky = CholeskyFactorization<Matrix>{a};

    ASSERT_TRUE(cholesky.isPositiveDefinite()) << "size " << Size;
    EXPECT_EQ(cholesky.rows(), Size);
    auto const llt = Eigen::LLT<Matrix>{a};
    Matrix const factor = cholesky.lower();
    Matrix const expected = llt.matrixL();
    EXPECT_TRUE(factor.isApprox(expected, rounding<Scalar>)) << "size " << Size;
    EXPECT_TRUE(factor.template triangularView<Eigen::StrictlyUpper>().toDenseMatrix().isZero(Scalar(0)));
    EXPECT_TRUE((factor * factor.transpose()).isApprox(a, rounding<Scalar>)) << "size " << Size;
    Scalar const logDeterminant = Scalar(2) * expected.diagonal().array().log().sum();
    EXPECT_NEAR(double(cholesky.logDeterminant()), double(logDeterminant), double(rounding<Scalar>) * Size)
        << "size " << Size;
}

// A real matrix of a fixed size from 1 to 24 is factorized here, by whole columns: sizes that are
// a multiple of a packet of 16 bytes and sizes that are not, whose columns are padded, in double,
// float, and long double, whose columns have no packets.
TEST(Cholesky, FactorizesAFixedSizeOfAtMost24ByColumns)
{
    expectFactorizes<1>();
    expectFactorizes<2>();
    expectFactorizes<3>();
    expectFactorizes<4>();
    expectFactorizes<5>();
    expectFactorizes<6>();
    expectFactorizes<8>();
    expectFactorizes<12>();
    expectFactorizes<24>();
    expectFactorizes<1, float>();
    expectFactorizes<3, float>();
    expectFactorizes<4, float>();
    expectFactorizes<6, float>();
    expectFactorizes<7, float>();
    expectFactorizes<8, float>();
    expectFactorizes<24, float>();
    expectFactorizes<4, long double>();
}

}  // namespace
