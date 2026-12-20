// linearizedAbout() ([linearization-reference]) in the forms' steps of Models/FormSteps.h: cubature about the prior is
// the update in every form.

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

// In every form, a cubature update about the prior itself is the update without a reference: about a distribution the
// reference's root form gives H, N, and Omega, and each form applies them to its own prior, which is the same
// distribution, so the posteriors and log-likelihoods agree to the rounding of the regression's solve, as
// UpdateAboutThePriorIsTheUpdate's do.
TEST(LinearizedAbout, CubatureAboutThePriorIsTheUpdateInEveryForm)
{
    GaussianParams<State> const prior = makePoorPrior();
    auto const about = linearizedAbout(prior);
    auto const check = [&](auto filter, auto alsoFilter, char const * name) {
        auto const measurement = makeRangeBearing(rangeAndBearing, methods::cubature());
        auto const plain = filter.update(measurement);
        auto const moved = alsoFilter.update(measurement, about);
        ASSERT_TRUE(plain && moved) << name;
        auto const plainState = Emrys::toGaussian(filter.state()).value();
        expectSameState(alsoFilter.state(), plainState, 1e-10);
        EXPECT_NEAR(moved->logLikelihood(), plain->logLikelihood(), 1e-10) << name;
    };
    auto const model = makeModel();
    check(KalmanFilter{model, prior}, KalmanFilter{model, prior}, "covariance");
    auto const root = Emrys::toSqrt(prior).value();
    check(Emrys::SqrtKalmanFilter{model, root}, Emrys::SqrtKalmanFilter{model, root}, "square root");
    auto const info = Emrys::toInfo(prior).value();
    check(Emrys::InfoFilter{model, info}, Emrys::InfoFilter{model, info}, "information");
    auto const rootInfo = Emrys::toSqrtInfo(prior).value();
    check(Emrys::SqrtInfoFilter{model, rootInfo}, Emrys::SqrtInfoFilter{model, rootInfo}, "square-root information");
}
