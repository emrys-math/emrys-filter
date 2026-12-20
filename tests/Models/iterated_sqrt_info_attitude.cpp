// The square-root information filter under the Iterated method of Models/Transform.h, through the form steps of
// Models/FormSteps.h, over a direction measured on a unit-quaternion attitude: with Linearized it equals the Kalman
// filter (decisions.md [iterated-update]). Each form is a file of its own (iterated_forms_attitude.cpp,
// iterated_info_attitude.cpp, and iterated_sqrt_info_attitude.cpp), and with Cubature in
// iterated_posterior*_attitude.cpp, because the memory a test file takes to compile follows the filters it
// instantiates.

#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include "Models/iterated_problem.h"

namespace methods = Emrys::methods;

using namespace EmrysTest::IteratedProblem;

// The square-root information filter under Iterated equals the Kalman filter under it, over several steps of a
// direction on an attitude, in state and log-likelihood, and reports the same iterations.
TEST(IteratedUpdate, TheSquareRootInformationFormEqualsTheKalmanFilterOnAnAttitude)
{
    auto const method = methods::iterated(methods::linearized(), {.tolerance = 1e-10, .maxIterations = 20});
    expectSqrtInfoEqualsKalman(makeAttitudeModel(), makeAttitudeInitial(), method, [](int k, auto const & by) {
        return makeDirection(k, by);
    });
}
