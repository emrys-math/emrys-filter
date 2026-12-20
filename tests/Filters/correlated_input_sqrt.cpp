// The square-root form (Filters/SqrtKalmanFilter.h) carries an uncertain input in its factor through
// step() (#69), and equals the references in plain Eigen that the covariance form equals in correlated_inputs.cpp.
// The other forms are in the files correlated_input_*.cpp beside it.

#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/correlated_inputs_problem.h"

using namespace EmrysTest::CorrelatedInputs;

namespace
{

auto const makeSqrtKalmanFilter = [](auto const & model) {
    return Emrys::SqrtKalmanFilter{model, *Emrys::toSqrt(makePrior())};
};

}  // namespace

// The shared odometry reading, and the correlated noises with the measurement noise regressed on the process noise.
TEST(CorrelatedInputs, TheSquareRootFormCarriesTheInputs)
{
    expectFormCarriesTheInputs(makeSqrtKalmanFilter, "square root");
}

// A fixed-step model whose process model reads the carried input keeps its Q, dense and diagonal.
TEST(CorrelatedInputs, TheSquareRootFormKeepsAFixedStepsNoise)
{
    expectFixedStepKeepsItsNoise(makeSqrtKalmanFilter, "square root");
}
