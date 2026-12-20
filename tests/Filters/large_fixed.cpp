// The filters on a state of a fixed size past Eigen's small-product threshold (decisions.md [allocation];
// the audit of fixed sizes of 2026-10-31): a ten-coordinate constant-velocity state with a five-coordinate position
// fix, whose products are all fixed in size and from eight on go through internal::multiply(), Eigen's fixed-size
// product, rather than its run-time kernels. The Kalman filter under each method is checked against the Kalman
// recursion written in plain dynamic-size Eigen, so that a product evaluated into one of its own operands would show,
// and multiply() against the run-time product. The iterated update is in large_fixed_iterated.cpp and the other forms
// in large_fixed_forms.cpp, large_fixed_unscented.cpp, large_fixed_sqrt_info.cpp, and large_fixed_info.cpp. Headers
// under test: Core/Multiply.h, Filters/KalmanFilter.h, Models/Measurement.h, Models/ProcessModel.h, Models/Transform.h.

#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>

#include <gtest/gtest.h>

#include "Filters/large_fixed_problem.h"

#include <cmath>

using Emrys::KalmanFilter;

namespace methods = Emrys::methods;
using namespace EmrysTest::LargeFixed;

namespace
{

// The shapes Eigen sends to a run-time kernel, by its product_type_selector: a fixed inner
// dimension of eight or more, or two outer ones; not the inner and outer products, nor the small
// ones, nor any with a size known only at run time.
static_assert(!Emrys::internal::isLargeFixedProduct<Eigen::Matrix3d, Eigen::Matrix3d>);
static_assert(Emrys::internal::isLargeFixedProduct<Eigen::Matrix<double, 12, 12>, Eigen::Matrix<double, 12, 1>>);
static_assert(Emrys::internal::isLargeFixedProduct<Eigen::Matrix<double, 3, 12>, Eigen::Matrix<double, 12, 3>>);
static_assert(Emrys::internal::isLargeFixedProduct<Eigen::Matrix<double, 12, 3>, Eigen::Matrix<double, 3, 12>>);
static_assert(!Emrys::internal::isLargeFixedProduct<Eigen::Matrix<double, 12, 3>, Eigen::Matrix<double, 3, 2>>);
static_assert(!Emrys::internal::isLargeFixedProduct<Eigen::Matrix<double, 1, 12>, Eigen::Matrix<double, 12, 1>>);
static_assert(!Emrys::internal::isLargeFixedProduct<Eigen::Matrix<double, 12, 1>, Eigen::Matrix<double, 1, 12>>);
static_assert(!Emrys::internal::isLargeFixedProduct<Eigen::MatrixXd, Eigen::MatrixXd>);

}  // namespace

// The covariance form under Linearized, Unscented (exact on an affine model), and the Joseph
// update of each, which takes H from the blocks read (the Jacobian, or Sigma_Sy^T P_SS^-1).
TEST(LargeFixed, KalmanFilterMatchesTheRecursion)
{
    auto linearized = KalmanFilter{makeModel(), makeInitial()};
    auto unscented = KalmanFilter{makeModel(), makeInitial(), methods::unscented()};
    auto josephLinearized = KalmanFilter{makeModel(), makeInitial()};
    auto josephUnscented = KalmanFilter{makeModel(), makeInitial(), methods::unscented()};
    for (int k = 1; k <= steps; ++k)
    {
        linearized.propagate(timeStep);
        unscented.propagate(timeStep);
        josephLinearized.propagate(timeStep);
        josephUnscented.propagate(timeStep);
        ASSERT_TRUE(linearized.update(makeFix(fixAt(k), methods::linearized())));
        ASSERT_TRUE(unscented.update(makeFix(fixAt(k), methods::unscented())));
        ASSERT_TRUE(josephLinearized.update(makeFix(fixAt(k), methods::linearized(), Emrys::updates::joseph())));
        ASSERT_TRUE(josephUnscented.update(makeFix(fixAt(k), methods::unscented(), Emrys::updates::joseph())));
    }
    expectRecursion(linearized.state(), steps, tolerance);
    expectRecursion(unscented.state(), steps, tolerance);
    expectRecursion(josephLinearized.state(), steps, tolerance);
    expectRecursion(josephUnscented.state(), steps, tolerance);
}

// multiply() of fixed operands past the threshold equals Eigen's product of the same values at
// run-time sizes; the two differ only in the order of the rounding.
TEST(LargeFixed, MultiplyMatchesTheRunTimeProduct)
{
    using Large = Eigen::Matrix<double, 12, 12>;
    Large const a = Large::Random();
    Eigen::Matrix<double, 12, 3> const b = Eigen::Matrix<double, 12, 3>::Random();
    Eigen::Matrix<double, 12, 3> const product = Emrys::internal::multiply(a, b);
    Eigen::MatrixXd const expected = Eigen::MatrixXd{a} * Eigen::MatrixXd{b};
    EXPECT_TRUE(product.isApprox(expected, 1e-14));
    Eigen::Matrix<double, 12, 1> const column = Emrys::internal::multiply(a, b.col(0).eval());
    EXPECT_TRUE(column.isApprox(expected.col(0), 1e-14));
}
