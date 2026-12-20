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

// An input known exactly has no information form, so the step fails before the state is touched.
TEST(CorrelatedInputs, TheInformationFormRefusesAnInputKnownExactly)
{
    auto filter = makeInfoFilter(driven);
    auto const before = filter.state();
    auto const exact = GaussianParams<Odometry>{Vector1{0.25}, Vector1{0.0}};
    auto const result = filter.step(timeStep, Emrys::observe(methods::linearized(), slip, reading), exact);
    ASSERT_FALSE(result);
    EXPECT_EQ(filter.state().infoVector(), before.infoVector());
    EXPECT_EQ(filter.state().infoMatrix(), before.infoMatrix());
}

// A model that sets the velocity to the odometry, with no process noise, has a carrying transition that cannot be
// inverted, which the information form's propagation needs; the step fails and leaves the state as it was.
TEST(CorrelatedInputs, TheInformationFormFailsASingularTransition)
{
    auto const replaced = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double step) {
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Position>(outSpace, y) =
                Emrys::block<Position>(inSpace, x) + step * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, y) = Emrys::block<Odometry>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Odometry>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>)
    );
    auto filter = makeInfoFilter(replaced);
    auto const before = filter.state();
    auto const result = filter.step(timeStep, Emrys::observe(methods::linearized(), slip, reading), odometry);
    ASSERT_FALSE(result);
    EXPECT_EQ(filter.state().infoVector(), before.infoVector());
    EXPECT_EQ(filter.state().infoMatrix(), before.infoMatrix());
}
