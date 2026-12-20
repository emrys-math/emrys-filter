#pragma once

// relativeDifference(), the measure that a test comparing a run in float with the same run in double
// bounds (style.md, Tests): the difference relative to the expected value's size, floored at one so
// that a quantity near zero is compared absolutely. agreesToRounding() bounds it for two paths through
// the same arithmetic in double.

#include <Eigen/Core>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace EmrysTest
{

// Returns |a - b| / max(1, |b|), in double.
template <typename A, typename B>
    requires std::is_arithmetic_v<A> && std::is_arithmetic_v<B>
double
relativeDifference(A a, B b)
{
    return std::abs(double(a) - double(b)) / std::max(1.0, std::abs(double(b)));
}

// Returns the norm of a - b over max(1, the norm of b), in double.
template <typename A, typename B>
double
relativeDifference(Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<B> const & b)
{
    auto const expected = b.template cast<double>().eval();
    return (a.template cast<double>() - expected).norm() / std::max(1.0, expected.norm());
}

// relativeDifference() of two arrays, as matrices.
template <typename A, typename B>
double
relativeDifference(Eigen::ArrayBase<A> const & a, Eigen::ArrayBase<B> const & b)
{
    return relativeDifference(a.matrix(), b.matrix());
}

// Whether two results of the same arithmetic in double by different paths agree to within rounding:
// the compiler may order or fuse the paths' operations differently (a multiply and an add into one FMA,
// under GCC's default -ffp-contract=fast), so they need not agree bitwise.
template <typename A, typename B>
::testing::AssertionResult
agreesToRounding(A const & a, B const & b)
{
    double const difference = relativeDifference(a, b);
    if (difference <= 1e-12)
    {
        return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure() << "relative difference " << difference << " over the bound 1e-12";
}

}  // namespace EmrysTest
