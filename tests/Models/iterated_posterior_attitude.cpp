// The square-root filter under the Iterated method with Cubature, over a direction measured on a unit-quaternion
// attitude, equals the Kalman filter spread from its own axes, the lower root ([iterated-update], [sigma-point-sets],
// [sigma-point-axes]). Each form is a file of its own (iterated_posterior_attitude.cpp and
// iterated_posterior_info_attitude.cpp), because the memory a test file takes to compile follows the filters it
// instantiates. The square-root information form is not run here: alone it took more than the limit to compile
// (#139), and its own code is run under Cubature in iterated_forms.cpp and on an attitude in
// iterated_sqrt_info_attitude.cpp.

#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include "Models/iterated_problem.h"

namespace methods = Emrys::methods;

using namespace EmrysTest::IteratedProblem;

// The square-root filter under Iterated<Cubature> equals the Kalman filter to rounding over several steps of a
// direction on an attitude, spread from its own axes, the lower root ([sigma-point-axes]).
TEST(IteratedPosteriorLinearization, TheSquareRootFormAgreesOnAnAttitude)
{
    auto const method = methods::iterated(methods::cubature(), {.tolerance = 1e-10, .maxIterations = 20});
    expectSqrtEqualsKalman(makeAttitudeModel(), makeAttitudeInitial(), method, [](int k, auto const & by) {
        return makeDirection(k, by);
    });
}
