#pragma once

// What the tests of additive noise given by its variances share (tests/Models/diagonal_noise*.cpp,
// [diagonal-noise]): the models with the noise diagonal and dense, and the comparisons of their results.

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/CramerRao.h>
#include <EmrysFilter/Models/Likelihood.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Simulation.h>
#include <EmrysFilter/Spaces/TagPath.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"

#include <functional>
#include <random>
#include <type_traits>

using namespace EmrysTest::FormFilters;

using Emrys::affine;
using Emrys::processModel;

namespace EmrysTest::DiagonalNoise
{

Eigen::Vector2d const fixVariances{1.0, 0.8};
Eigen::Vector2d const rangeBearingVariances{0.04, 0.0009};

// A fix of the position, z = x + v, with the noise given.
template <typename Noise>
auto
fixModel(Noise const & noise)
{
    return measurementModel(
        [](auto const & inSpace, auto const &, auto const & x) {
            return block<Position>(inSpace, x);
        },
        reads(path<Position>),
        additiveNoise(noise)
    );
}

// The same fix with its noise as a diagonal and as the dense matrix it is.
auto const diagonalFix = fixModel(fixVariances.asDiagonal());
auto const denseFix = fixModel(Eigen::Matrix2d{fixVariances.asDiagonal()});

// The range-bearing model with its noise as a diagonal and as the dense matrix it is.
auto const diagonalRangeBearing = makeRangeBearingModel(rangeBearingVariances.asDiagonal());
auto const denseRangeBearing = makeRangeBearingModel(Eigen::Matrix2d{rangeBearingVariances.asDiagonal()});

Eigen::Vector4d const processVariances{0.01, 0.02, 0.1, 0.2};

// A constant velocity over the step whose Q is given as noise: its variances as a diagonal, or the dense matrix.
template <typename Noise>
auto
constantVelocity(Noise const & noise)
{
    Eigen::Matrix4d f = Eigen::Matrix4d::Identity();
    f.topRightCorner<2, 2>() = timeStep * Eigen::Matrix2d::Identity();
    return processModel(affine(f), additiveNoise(noise));
}

}  // namespace EmrysTest::DiagonalNoise
