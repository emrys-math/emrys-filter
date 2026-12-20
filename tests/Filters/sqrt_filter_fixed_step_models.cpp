// The square-root filters with a fixed-step model ([fixed-step-models], [gaussian-forms]): SqrtKalmanFilter and
// SqrtInfoFilter take the model's method and propagate over its step, equal to KalmanFilter under Linearized and
// Unscented. Headers under test: Filters/SqrtKalmanFilter.h, Filters/SqrtInfoFilter.h, Models/FormSteps.h.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Discrete.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "Filters/sqrt_filters.h"
#include "user_policies.h"

#include <Eigen/LU>

#include <cmath>
#include <type_traits>

using namespace EmrysTest::FormFilters;
using EmrysTest::SqrtFilters::expectBothMatchTheKalmanFilter;

using Emrys::FixedStepModel;
using Emrys::KalmanFilter;
using Emrys::SqrtInfoFilter;
using Emrys::SqrtKalmanFilter;
using Emrys::toSqrt;
using Emrys::toSqrtInfo;

namespace methods = Emrys::methods;

// With a FixedStepModel both filters take the model's method and propagate over its step, matching
// the Kalman filter under the cached transition, whose factor is triangularized directly, and
// under Unscented.
TEST(SqrtFilters, AFixedStepModelMatchesTheKalmanFilter)
{
    auto const check = [](auto const & model, auto const & method) {
        auto kalman = KalmanFilter{model, makeInitial()};
        auto root = SqrtKalmanFilter{model, toSqrt(makeInitial()).value()};
        auto info = SqrtInfoFilter{model, toSqrtInfo(makeInitial()).value()};
        expectBothMatchTheKalmanFilter(
            kalman,
            root,
            info,
            method,
            [](auto & filter) {
                return filter.propagate();
            },
            4,
            1e-10
        );
    };
    check(FixedStepModel{makeModel(), State{}, timeStep}, methods::linearized());
    check(FixedStepModel{makeModel(), State{}, timeStep, methods::unscented<0.5>()}, methods::unscented<0.5>());
}
