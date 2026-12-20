#pragma once

// What the tests of a consider update in the square-root and U-D forms share
// (tests/Models/consider_root_forms.cpp, tests/Models/consider_ud_form.cpp, [consider-states]).

#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "unequal_dimensions.h"
#include "Models/consider_problem.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::additiveNoise;
using Emrys::block;
using Emrys::measurementModel;
using Emrys::path;
using Emrys::reads;
using namespace EmrysTest::Consider;

namespace EmrysTest::ConsiderRootForms
{

// A range read with a scale error, h(p, b) = e^b |p|: nonlinear in the bias too, so that an Iterated
// update's iterates of the position depend on where the bias is at each iterate, and a sigma-point
// method's fit on the bias's variance.
template <typename Noise>
auto
makeScaledRangeModel(Noise noise)
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 1, 1>{
                Eigen::numext::exp(T(block<Bias>(inSpace, x)(0)))
                * Eigen::numext::sqrt(T(block<Position>(inSpace, x).squaredNorm()))
            };
        },
        reads(path<Position>, path<Bias>),
        additiveNoise(std::move(noise))
    );
}

}  // namespace EmrysTest::ConsiderRootForms
