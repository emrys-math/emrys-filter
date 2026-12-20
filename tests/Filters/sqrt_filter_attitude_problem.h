#pragma once

// What the tests of the square-root filters on an attitude share (tests/Filters/sqrt_filter_attitude.cpp,
// tests/Filters/sqrt_info_filter_attitude.cpp, tests/Filters/sqrt_filter_returned_jacobian.cpp,
// tests/Filters/sqrt_info_filter_returned_jacobian.cpp, tests/Filters/sqrt_filter_fixed_step.cpp).

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"

#include <functional>

using namespace EmrysTest::FormFilters;

namespace EmrysTest::SqrtFilterAttitude
{

// Whether a propagation of Model in GyroState by Method with the inputs Inputs goes by the Jacobian
// the function returns, with no differentiation, as a propagation over a step given at each call or
// over a fixed step of Model decides.
template <typename Method, typename Model, typename... Inputs>
constexpr bool propagatesByReturnedJacobian = Emrys::internal::propagatesByJacobian<
    Method,
    Emrys::internal::ResolvedProcess<
        decltype(Emrys::internal::
                     modelWith(std::cref(std::declval<Model const &>()), std::declval<Inputs const &>()...)),
        GyroState>>;

}  // namespace EmrysTest::SqrtFilterAttitude
