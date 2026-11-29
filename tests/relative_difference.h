#pragma once

// relativeDifference(), the measure that a test comparing a run in float with the same run in double
// bounds (style.md, Tests): the difference relative to the expected value's size, floored at one so
// that a quantity near zero is compared absolutely.

#include <Eigen/Core>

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

}  // namespace EmrysTest
