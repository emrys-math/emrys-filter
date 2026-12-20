// linearizedAbout() ([linearization-reference]) in the forms' steps of Models/FormSteps.h: an update about a point on
// a unit quaternion is the iterated update's next iteration in each form.

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include "Models/iterated_problem.h"
#include "Models/linearized_about_problem.h"

using namespace EmrysTest::IteratedProblem;
using Emrys::linearizedAbout;

namespace methods = Emrys::methods;
using namespace EmrysTest::LinearizedAbout;

// On a unit quaternion the update about a point is linearized there and carried to the prior's chart,
// as an Iterated update's iterate is, so about the first posterior's mean it is again the second
// iteration; and the square-root and information forms, which carry it to their own reference, agree.
TEST(LinearizedAbout, UpdateAboutAPointOnAUnitQuaternion)
{
    GaussianParams<Motion> const prior = makeAttitudeInitial();
    auto const measurement = makeDirection(3);
    auto const once = Emrys::update(prior, measurement);
    ASSERT_TRUE(once);
    auto const & first = once->branches.front().posterior;
    auto const about = linearizedAbout(first.mean());
    auto const moved = Emrys::update(prior, measurement, about);
    auto const twice = Emrys::update(
        prior,
        makeDirection(3, methods::iterated(methods::linearized(), {.tolerance = 0.0, .maxIterations = 2}))
    );
    ASSERT_TRUE(moved && twice);
    auto const & posterior = moved->branches.front().posterior;
    EXPECT_LT(Emrys::minus(prior.space(), posterior.mean(), twice->branches.front().posterior.mean()).norm(), 1e-12);
    EXPECT_LT((posterior.covarianceLower() - twice->branches.front().posterior.covarianceLower()).norm(), 1e-12);
    // The reference moved the result: one linearization at the prior is further from it.
    EXPECT_GT(Emrys::minus(prior.space(), posterior.mean(), first.mean()).norm(), 1e-6);

    auto root = Emrys::SqrtKalmanFilter{makeAttitudeModel(), Emrys::toSqrt(prior).value()};
    auto info = Emrys::InfoFilter{makeAttitudeModel(), Emrys::toInfo(prior).value()};
    auto rootInfo = Emrys::SqrtInfoFilter{makeAttitudeModel(), Emrys::toSqrtInfo(prior).value()};
    ASSERT_TRUE(root.update(measurement, about));
    ASSERT_TRUE(info.update(measurement, about));
    ASSERT_TRUE(rootInfo.update(measurement, about));
    expectSameState(root.state(), posterior, 1e-9);
    expectSameState(info.state(), posterior, 1e-9);
    expectSameState(rootInfo.state(), posterior, 1e-9);
}
