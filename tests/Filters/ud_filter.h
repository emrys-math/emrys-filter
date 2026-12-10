#pragma once

// The check shared by the tests of the U-D Kalman filter (tests/Filters/ud_filter*.cpp, decisions.md
// [gaussian-forms]): that a filter's state holds a U-D factorization.

#include <Eigen/Core>

#include <gtest/gtest.h>

namespace EmrysTest::UdFilters
{

// The factors of a filter's state are a U-D factorization: U has ones on its diagonal and zeros below it, and no
// entry of D is negative.
template <typename Filter>
void
expectFactors(Filter const & filter)
{
    auto const & state = filter.state();
    EXPECT_TRUE(state.unitUpper().template triangularView<Eigen::StrictlyLower>().toDenseMatrix().isZero(0.0));
    EXPECT_TRUE((state.unitUpper().diagonal().array() == 1.0).all());
    EXPECT_TRUE((state.diagonal().array() >= 0.0).all());
}

}  // namespace EmrysTest::UdFilters
