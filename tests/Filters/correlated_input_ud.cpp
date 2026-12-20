// The U-D form (Filters/UdKalmanFilter.h) carries an uncertain input in its factors through
// step() (#69), and equals the references in plain Eigen that the covariance form equals in correlated_inputs.cpp.
// The other forms are in the files correlated_input_*.cpp beside it.

#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/correlated_inputs_problem.h"

using namespace EmrysTest::CorrelatedInputs;

namespace
{

auto const makeUdKalmanFilter = [](auto const & model) {
    return Emrys::UdKalmanFilter{model, *Emrys::toUd(makePrior())};
};

}  // namespace

// The shared odometry reading, and the correlated noises with the measurement noise regressed on the process noise.
TEST(CorrelatedInputs, TheUdFormCarriesTheInputs)
{
    expectFormCarriesTheInputs(makeUdKalmanFilter, "U-D");
}

// A fixed-step model whose process model reads the carried input keeps its Q, dense and diagonal.
TEST(CorrelatedInputs, TheUdFormKeepsAFixedStepsNoise)
{
    expectFixedStepKeepsItsNoise(makeUdKalmanFilter, "U-D");
}
