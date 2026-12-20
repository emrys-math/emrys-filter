// Linear measurement models ([linear-sensors]) in every Gaussian form: the same posterior as the function H x over
// the whole state. Over selected repetitions it is in linear_measurement_form_repeats.cpp.

#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Simulation.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>

#include <Eigen/LU>

#include <gtest/gtest.h>

#include "Models/linear_measurement_problem.h"

#include <array>
#include <cmath>
#include <numbers>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::observe;

namespace methods = Emrys::methods;
using namespace EmrysTest::LinearMeasurement;

// The square-root and information forms take the linear model as they take the function, and all
// four filters end where the Kalman filter with the function does.
TEST(LinearMeasurement, EveryFormGivesTheSamePosterior)
{
    auto const model =
        Emrys::blockwise(Emrys::ConstantVelocity<Position, Velocity>{0.1}, Emrys::RandomWalk<Bias>{0.01});
    auto reference = Emrys::KalmanFilter{model, makePrior()};
    auto kalman = Emrys::KalmanFilter{model, makePrior()};
    auto root = Emrys::SqrtKalmanFilter{model, Emrys::toSqrt(makePrior()).value()};
    auto info = Emrys::InfoFilter{model, Emrys::toInfo(makePrior()).value()};
    auto rootInfo = Emrys::SqrtInfoFilter{model, Emrys::toSqrtInfo(makePrior()).value()};
    auto const linear = makeLinear(makeNoise());
    for (int k = 0; k < 5; ++k)
    {
        Eigen::Vector3d const observed = reading + 0.3 * k * Eigen::Vector3d::Ones();
        reference.propagate(1.0);
        kalman.propagate(1.0);
        ASSERT_TRUE(root.propagate(1.0));
        ASSERT_TRUE(info.propagate(1.0));
        ASSERT_TRUE(rootInfo.propagate(1.0));
        ASSERT_TRUE(reference.update(observe(methods::linearized(), makeFunction(makeNoise()), observed)));
        ASSERT_TRUE(kalman.update(observe(methods::linearized(), linear, observed)));
        ASSERT_TRUE(root.update(observe(methods::linearized(), linear, observed)));
        ASSERT_TRUE(info.update(observe(methods::linearized(), linear, observed)));
        ASSERT_TRUE(rootInfo.update(observe(methods::linearized(), linear, observed)));
    }
    auto const expectNear = [&](auto const & form) {
        auto const gaussian = Emrys::toGaussian(form);
        ASSERT_TRUE(gaussian);
        EXPECT_LT((gaussian->mean() - reference.state().mean()).norm(), 1e-9);
        EXPECT_LT((gaussian->covarianceLower() - reference.state().covarianceLower()).norm(), 1e-9);
    };
    expectSamePosterior(kalman.state(), reference.state());
    expectNear(root.state());
    expectNear(info.state());
    expectNear(rootInfo.state());
}
