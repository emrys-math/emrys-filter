#pragma once

// What the tests of selections through the Kalman and Rao-Blackwellized filters share
// (tests/Filters/selected_filters.cpp, tests/Filters/selected_rb_filter.cpp).

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>
#include <EmrysFilter/Spaces/Discrete.h>

#include <gtest/gtest.h>

#include "Filters/selected_filters_problem.h"

#include <array>
#include <cmath>
#include <random>
#include <vector>

using Emrys::GaussianParams;
using namespace EmrysTest::SelectedFilters;

namespace EmrysTest::SelectedTagged
{

inline GaussianParams<Tagged>
taggedPrior()
{
    return {mapMean(), mapCovariance()};
}

}  // namespace EmrysTest::SelectedTagged
