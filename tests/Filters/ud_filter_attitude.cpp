// The U-D Kalman filter on an attitude (decisions.md [filters-and-recursions], [gaussian-forms]): UdKalmanFilter
// equals KalmanFilter on a state with a unit quaternion, whose update resets the factors, and with a model that
// returns its Jacobian, a step that is differentiated, and an uncertain input. The other cases are in ud_filter.cpp
// and ud_filter_methods.cpp, apart because the memory a test file takes to compile follows the filters it
// instantiates. Headers under test: Filters/UdKalmanFilter.h and Models/UdSteps.h.

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/UdSteps.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "Filters/ud_filter.h"

using namespace EmrysTest::FormFilters;

using EmrysTest::UdFilters::expectFactors;

using Emrys::KalmanFilter;
using Emrys::toUd;
using Emrys::UdKalmanFilter;

namespace methods = Emrys::methods;

// On a state with a unit quaternion the U-D filter equals the Kalman filter, whose update resets the covariance to
// the tangent space at the moved mean [covariance-reset]: the U-D form carries U by the reset Jacobian and
// factorizes it again with the weights of D. Under Linearized and under Unscented, whose Kalman filter spreads from
// the U-D form's upper axes [sigma-point-axes].
TEST(UdFilter, ResetOnAnAttitude)
{
    auto const run = [](auto const & method) {
        auto const upper = spreadAsIn<Emrys::UdGaussianParams<Motion>>(method);
        auto kalman = KalmanFilter{makeAttitudeModel(), makeAttitudeInitial(), upper};
        auto ud = UdKalmanFilter{makeAttitudeModel(), toUd(makeAttitudeInitial()).value(), method};
        for (int k = 1; k <= 4; ++k)
        {
            kalman.propagate(1.0);
            ASSERT_TRUE(ud.propagate(1.0));
            auto const expected = kalman.update(makeDirection(k, upper));
            auto const actual = ud.update(makeDirection(k, method));
            ASSERT_TRUE(expected && actual);
            EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), 1e-9);
            expectSameState(ud.state(), kalman.state(), 1e-9);
            expectFactors(ud);
        }
        EXPECT_NEAR(ud.state().mean().template head<4>().norm(), 1.0, 1e-14);
    };
    run(methods::linearized());
    run(methods::unscented());
}

// A gyroscope turning an attitude by a rate less a bias: with a sure rate and a model that returns its Jacobian
// with its step [returned-jacobians], the U-D filter propagates by that Jacobian; with a model that does not, the
// step is differentiated and its Jacobian's block at the state multiplies U; and with an uncertain rate the
// Jacobian's block at the rate multiplies the columns of the rate's covariance, stacked beside the state's. Each
// equals the Kalman filter's propagation of the same model and input, over four steps of large turns with a
// direction update after each, and so does an Unscented propagation with the uncertain rate, spread in the Kalman
// filter from the U-D form's upper axes at the state and from the rate's own lower axes [sigma-point-axes].
TEST(UdFilter, PropagatesByAReturnedJacobianADifferentiatedStepAndAnUncertainInput)
{
    using Rate = Eigen::Vector3d;
    Eigen::Matrix3d const rateCov{{4e-3, 1e-3, 0.0}, {1e-3, 3e-3, -5e-4}, {0.0, -5e-4, 2e-3}};
    auto const run = [&](auto const & model, auto const & method, bool uncertain) {
        auto kalman = KalmanFilter{model, makeGyroInitial(), spreadAsIn<Emrys::UdGaussianParams<GyroState>>(method)};
        auto ud = UdKalmanFilter{model, toUd(makeGyroInitial()).value(), method};
        for (int k = 1; k <= 4; ++k)
        {
            Rate const turning = 0.4 * k * Rate{0.6, -0.3, 0.8};
            if (uncertain)
            {
                auto const rate = GaussianParams<GyroRate>{turning, rateCov};
                kalman.propagate(0.5, rate);
                ASSERT_TRUE(ud.propagate(0.5, rate));
            }
            else
            {
                auto const rate = Emrys::sure<GyroRate>(turning);
                kalman.propagate(0.5, rate);
                ASSERT_TRUE(ud.propagate(0.5, rate));
            }
            expectSameState(ud.state(), kalman.state(), 1e-9);
            auto const direction = makeDirection<methods::Linearized, Attitude>(k);
            auto const expected = kalman.update(direction);
            auto const actual = ud.update(direction);
            ASSERT_TRUE(expected && actual);
            EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), 1e-9);
            expectSameState(ud.state(), kalman.state(), 1e-9);
            expectFactors(ud);
        }
    };
    run(makeGyroModel<GyroTurn>(), methods::linearized(), false);
    run(makeGyroModel<DifferentiatedGyroTurn>(), methods::linearized(), false);
    run(makeGyroModel<GyroTurn>(), methods::linearized(), true);
    run(makeGyroModel<GyroTurn>(), methods::unscented(), true);
}
