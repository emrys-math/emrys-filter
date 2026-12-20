// linearizedAbout() ([linearization-reference]) in the forms' steps of Models/FormSteps.h: the square-root and
// information filters shadowing a main filter agree with a Kalman filter shadowing it. An update about a point on a
// unit quaternion is in linearized_about_quaternion.cpp, and cubature about the prior in
// linearized_about_cubature.cpp.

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
using Emrys::KalmanFilter;
using Emrys::linearizedAbout;

namespace methods = Emrys::methods;
using namespace EmrysTest::LinearizedAbout;

// A shadow filter in each form, propagating and updating about a main filter's state as a tracker's
// shadow does: by Linearized, the square-root and information filters equal the Kalman filter, as their
// own steps do (form_filters.h); by Cubature over the main state, every form spreads from the Cholesky
// factor of the main state's covariance, the default axes, and they agree to rounding.
TEST(LinearizedAbout, ShadowFiltersInEveryForm)
{
    auto const check = [&](auto const & method, double formTolerance, double kalmanTolerance) {
        auto const model = makeModel();
        GaussianParams<State> const initial = makeInitial();
        auto main = KalmanFilter{model, initial};
        auto kalman = KalmanFilter{model, initial};
        auto root = Emrys::SqrtKalmanFilter{model, Emrys::toSqrt(initial).value()};
        auto info = Emrys::InfoFilter{model, Emrys::toInfo(initial).value()};
        auto rootInfo = Emrys::SqrtInfoFilter{model, Emrys::toSqrtInfo(initial).value()};
        for (int k = 1; k <= 4; ++k)
        {
            GaussianParams<State> const filtered = main.state();
            auto const before = linearizedAbout(filtered);
            kalman.propagate(timeStep, before);
            ASSERT_TRUE(root.propagate(timeStep, before));
            ASSERT_TRUE(info.propagate(timeStep, before));
            ASSERT_TRUE(rootInfo.propagate(timeStep, before));
            main.propagate(timeStep);

            GaussianParams<State> const propagated = main.state();
            auto const about = linearizedAbout(propagated);
            auto const measurement = makeRangeBearing(rangeBearingAt(k), method);
            auto const expected = kalman.update(measurement, about);
            auto const fromRoot = root.update(measurement, about);
            auto const fromInfo = info.update(measurement, about);
            auto const fromRootInfo = rootInfo.update(measurement, about);
            ASSERT_TRUE(expected && fromRoot && fromInfo && fromRootInfo);
            auto const rootState = Emrys::toGaussian(root.state()).value();
            expectSameState(info.state(), rootState, formTolerance);
            expectSameState(rootInfo.state(), rootState, formTolerance);
            EXPECT_NEAR(fromInfo->logLikelihood(), fromRoot->logLikelihood(), formTolerance);
            EXPECT_NEAR(fromRootInfo->logLikelihood(), fromRoot->logLikelihood(), formTolerance);
            expectSameState(root.state(), kalman.state(), kalmanTolerance);
            EXPECT_NEAR(fromRoot->logLikelihood(), expected->logLikelihood(), kalmanTolerance);
            ASSERT_TRUE(main.update(makeRangeBearing(rangeBearingAt(k), methods::iterated(methods::linearized()))));
        }
    };
    check(methods::linearized(), 1e-9, 1e-9);
    check(methods::cubature(), 1e-8, 1e-8);
}
