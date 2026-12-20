#pragma once

// What the tests of selections through the filters share (tests/Filters/selected_*.cpp, [selected-reads],
// [selected-writes]): the states written with a repeated block and with a tag per repetition, and the models that read
// and write either.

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

#include <array>
#include <cmath>
#include <random>
#include <vector>

using Emrys::additiveNoise;
using Emrys::block;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::continuousNoise;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::on;
using Emrys::path;
using Emrys::processModel;
using Emrys::RadiansPi;
using Emrys::RandomWalk;
using Emrys::reads;
using Emrys::Repeated;
using Emrys::writes;

namespace EmrysTest::SelectedFilters
{

struct Position : Linear<2>
{};

struct Heading : RadiansPi<>
{};

struct Landmark : Linear<2>
{};

struct Landmarks : Repeated<Landmark, 6>
{
    using Repeated::Repeated;
};

using Map = Composite<Position, Heading, Landmarks>;

struct First : Linear<2>
{};

struct Second : Linear<2>
{};

struct Third : Linear<2>
{};

using Tagged = Composite<Position, Heading, First, Second, Third>;

/// the vehicle's rest, given its position, in the Rao-Blackwellized filter
using Vector9 = Eigen::Matrix<double, 9, 1>;
using Matrix9 = Eigen::Matrix<double, 9, 9>;

// A vehicle at (1, 2) heading 0.3, and landmarks at (10, 4), (-3, 8), and (6, -7).
inline Vector9
mapMean()
{
    Vector9 mean;
    mean << 1.0, 2.0, 0.3, 10.0, 4.0, -3.0, 8.0, 6.0, -7.0;
    return mean;
}

// A covariance with every block correlated with every other: A A^T + I / 2 for a fixed full A.
inline Matrix9
mapCovariance()
{
    Matrix9 a;
    for (Eigen::Index i = 0; i < 9; ++i)
    {
        for (Eigen::Index j = 0; j < 9; ++j)
        {
            a(i, j) = 0.3 * std::sin(1.0 + 3.0 * double(i) + 7.0 * double(j));
        }
    }
    return a * a.transpose() + 0.5 * Matrix9::Identity();
}

inline GaussianParams<Map>
mapPrior()
{
    return {Map{Position{}, Heading{}, Landmarks{Landmark{}, 3}}, mapMean(), mapCovariance()};
}

/// the noise of a sighting, 0.2 m in range and 0.05 rad in bearing, scaled in variance by \a scale
inline auto
sightingNoise(double scale = 1.0)
{
    return GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), scale * Eigen::Vector2d{0.04, 0.0025}.asDiagonal()};
}

// The range and the bearing from the vehicle to the landmark that \a item reads under Landmark, with
// noise \a noise.
template <typename Item, typename Noise = decltype(additiveNoise(sightingNoise()))>
auto
sightingOf(Item const & item, Noise const & noise = additiveNoise(sightingNoise()))
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const & x) {
            Eigen::Vector<T, 2> const d = block<Landmark>(inSpace, x) - block<Position>(inSpace, x);
            return Eigen::Vector<T, 2>{
                T(Eigen::numext::sqrt(T(d.squaredNorm()))),
                T(Eigen::numext::atan2(d(1), d(0)) - block<Heading>(inSpace, x)(0))
            };
        },
        reads(path<Position>, path<Heading>, item),
        noise
    );
}

auto const selectedSighting = [] {
    return sightingOf(path<Landmarks>[1]);
};

auto const taggedSighting = [] {
    return sightingOf(on<Landmark>(path<Second>));
};

Eigen::Vector2d const observed{9.5, 0.1};

// The landmarks that \a items write each drift toward the origin by a tenth a second, with density
// 0.01 on each coordinate.
template <typename... Items>
auto
driftOf(Items const &... items)
{
    return processModel(
        []<typename T>(auto const & x, double dt) {
            return Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, 12, 1>{(1.0 - 0.1 * dt) * x};
        },
        reads(items...),
        writes(items...),
        continuousNoise(0.01)
    );
}

// The vehicle wanders, landmark 1 drifts, and the others drift more slowly, selected or tagged.
inline auto
selectedMotion()
{
    return blockwise(
        RandomWalk<Position>{0.2},
        RandomWalk<Heading>{0.01},
        driftOf(path<Landmarks>[1]),
        driftOf(path<Landmarks>[std::array{0, 2}])
    );
}

inline auto
taggedMotion()
{
    return blockwise(
        RandomWalk<Position>{0.2},
        RandomWalk<Heading>{0.01},
        driftOf(on<Landmark>(path<Second>)),
        driftOf(path<First>, path<Third>)
    );
}

}  // namespace EmrysTest::SelectedFilters
