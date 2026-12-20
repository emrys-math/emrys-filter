#pragma once

// What the tests of CholeskyFactorization share (tests/Core/cholesky*.cpp, [own-cholesky]).

#include <EmrysFilter/Core/Cholesky.h>
#include <EmrysFilter/Core/Solve.h>

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <unsupported/Eigen/AutoDiff>

#include <algorithm>
#include <bit>
#include <complex>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace EmrysTest::Cholesky
{

using Emrys::CholeskyFactorization;

/// A symmetric positive definite matrix of \a Matrix's type, \a size × \a size where that is not
/// fixed.
template <typename Matrix>
Matrix
positiveDefinite(Eigen::Index size = Matrix::RowsAtCompileTime)
{
    using Scalar = typename Matrix::Scalar;
    Matrix const spread = Matrix::Random(size, size);
    Matrix result = spread * spread.transpose();
    result.diagonal().array() += Scalar(0.5);
    return result;
}

/// The relative tolerance for a result in \a Scalar that differs from Eigen's by rounding.
template <typename Scalar>
constexpr Scalar rounding = std::is_same_v<Scalar, float> ? Scalar(1e-3) : Scalar(1e-10);

}  // namespace EmrysTest::Cholesky
