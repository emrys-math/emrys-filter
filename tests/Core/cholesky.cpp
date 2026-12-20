// CholeskyFactorization from Core/Cholesky.h, the Cholesky factorization that the innovation covariance's gain, NIS,
// and log-determinant are taken from (decisions.md [own-cholesky], [innovation-cholesky]): that only the lower
// triangle's values are used, and what it reports for a matrix that is not positive definite. It is public:
// Gaussian::cholesky() returns one. Its solves and the Eigen::LLT it holds for any other matrix are in
// cholesky_solves.cpp and cholesky_solves_float.cpp, an expression, a block, and an automatic-differentiation scalar in
// cholesky_scalars.cpp, and its own factorization of each fixed size in cholesky_fixed_sizes.cpp.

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

// The elements above the diagonal are loaded with their columns and nothing is taken from them:
// with NaN there, with values too large to square, and with other finite values, the factor, the
// log-determinant, and the solutions are the symmetric matrix's, bit for bit.
TEST(Cholesky, UsesOnlyTheLowerTriangle)
{
    using Matrix = Eigen::Matrix<double, 6, 6>;
    using Transposed = Eigen::Matrix<double, 3, 6>;
    Matrix const a = positiveDefinite<Matrix>();
    Eigen::Matrix<double, 6, 3> const b = Eigen::Matrix<double, 6, 3>::Random();
    auto const whole = CholeskyFactorization<Matrix>{a};
    ASSERT_TRUE(whole.isPositiveDefinite());
    Matrix const expected = whole.lower();
    Transposed const expectedSolution = whole.transposedSolve<Transposed>(b);
    auto const bits = [](double x) {
        return std::bit_cast<std::uint64_t>(x);
    };
    auto const sameBits = [&](auto const & x, auto const & y) {
        return std::ranges::equal(x.reshaped(), y.reshaped(), {}, bits, bits);
    };

    for (double const above : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::max(), 3.0})
    {
        Matrix lower = a;
        lower.triangularView<Eigen::StrictlyUpper>().setConstant(above);

        auto const cholesky = CholeskyFactorization<Matrix>{lower};

        ASSERT_TRUE(cholesky.isPositiveDefinite()) << "with " << above << " above the diagonal";
        Matrix const factor = cholesky.lower();
        EXPECT_TRUE(sameBits(factor, expected)) << "with " << above << " above the diagonal";
        EXPECT_EQ(cholesky.logDeterminant(), whole.logDeterminant()) << "with " << above << " above the diagonal";
        Transposed const solution = cholesky.transposedSolve<Transposed>(b);
        EXPECT_TRUE(sameBits(solution, expectedSolution)) << "with " << above << " above the diagonal";
    }
}

/// Expects a \a Matrix, \a size × \a size where that is not fixed, to be reported positive definite
/// only when it is: not with a negative eigenvalue, not when singular, and not with a NaN in its
/// lower triangle, which Eigen's LLT alone reports as a success.
template <typename Matrix>
void
expectReportsWhatIsNotPositiveDefinite(Eigen::Index size = Matrix::RowsAtCompileTime)
{
    using Scalar = typename Matrix::Scalar;
    Matrix const a = positiveDefinite<Matrix>(size);
    EXPECT_TRUE(CholeskyFactorization<Matrix>{a}.isPositiveDefinite()) << "size " << size;

    Matrix indefinite = a;
    indefinite(size - 1, size - 1) = Scalar(-1);
    EXPECT_FALSE(CholeskyFactorization<Matrix>{indefinite}.isPositiveDefinite()) << "size " << size;

    Matrix const singular = Matrix::Zero(size, size);
    EXPECT_FALSE(CholeskyFactorization<Matrix>{singular}.isPositiveDefinite()) << "size " << size;

    Matrix notANumber = a;
    notANumber(size - 1, 0) = std::numeric_limits<Scalar>::quiet_NaN();
    EXPECT_FALSE(CholeskyFactorization<Matrix>{notANumber}.isPositiveDefinite()) << "size " << size;
}

// A matrix that is not positive definite is reported at every size, by the factorization made
// here and by the one Eigen makes: a fixed size up to 24, a larger one, a dynamic one, and a
// bounded one.
TEST(Cholesky, ReportsAMatrixThatIsNotPositiveDefinite)
{
    expectReportsWhatIsNotPositiveDefinite<Eigen::Matrix<double, 1, 1>>();
    expectReportsWhatIsNotPositiveDefinite<Eigen::Matrix<double, 4, 4>>();
    expectReportsWhatIsNotPositiveDefinite<Eigen::Matrix<float, 6, 6>>();
    expectReportsWhatIsNotPositiveDefinite<Eigen::Matrix<double, 24, 24>>();
    expectReportsWhatIsNotPositiveDefinite<Eigen::Matrix<double, 25, 25>>();
    expectReportsWhatIsNotPositiveDefinite<Eigen::MatrixXd>(5);
    expectReportsWhatIsNotPositiveDefinite<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 6, 6>>(4);
}

// A factorization made of nothing reports no positive definite matrix, and compute() replaces a
// factorization that failed, as the repair of an innovation covariance does.
TEST(Cholesky, ComputesAgainAfterAMatrixThatIsNotPositiveDefinite)
{
    auto cholesky = CholeskyFactorization<Eigen::Matrix3d>{};
    EXPECT_FALSE(cholesky.isPositiveDefinite());
    EXPECT_EQ(cholesky.rows(), 3);

    Eigen::Matrix3d const a = positiveDefinite<Eigen::Matrix3d>();
    cholesky.compute(Eigen::Matrix3d{-a});
    EXPECT_FALSE(cholesky.isPositiveDefinite());

    cholesky.compute(a);
    ASSERT_TRUE(cholesky.isPositiveDefinite());
    Eigen::Matrix3d const factor = cholesky.lower();
    EXPECT_TRUE((factor * factor.transpose()).isApprox(a, 1e-12));
}

}  // namespace
