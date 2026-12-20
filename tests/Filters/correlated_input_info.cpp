// The information form (Filters/InfoFilter.h) carries an uncertain input in its information through
// step() (#69), and equals the references in plain Eigen that the covariance form equals in correlated_inputs.cpp.
// The other forms are in the files correlated_input_*.cpp beside it.

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/correlated_inputs_problem.h"

using namespace EmrysTest::CorrelatedInputs;

namespace
{

auto const makeInfoFilter = [](auto const & model) {
    return Emrys::InfoFilter{model, *Emrys::toInfo(makePrior())};
};

}  // namespace

// The shared odometry reading, and the correlated noises with the measurement noise regressed on the process noise.
TEST(CorrelatedInputs, TheInformationFormCarriesTheInputs)
{
    expectFormCarriesTheInputs(makeInfoFilter, "information");
}

// A fixed-step model whose process model reads the carried input keeps its Q, dense and diagonal.
TEST(CorrelatedInputs, TheInformationFormKeepsAFixedStepsNoise)
{
    expectFixedStepKeepsItsNoise(makeInfoFilter, "information");
}
