#pragma once

// What the tests of selections through blockwise models and placements share (tests/Models/selected_placement.cpp,
// tests/Models/selected_placed_models.cpp, [composed-selections]).

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <tuple>
#include <type_traits>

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

namespace EmrysTest::SelectedPlacement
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

/// a vehicle and landmarks, as a state that grows holds them
using Map = Composite<Position, Heading, Landmarks>;

struct First : Linear<2>
{};

struct Second : Linear<2>
{};

struct Third : Linear<2>
{};

/// the coordinates of Map with three landmarks, a tag per landmark
using Tagged = Composite<Position, Heading, First, Second, Third>;

struct Range : Linear<1>
{};

struct Bearing : RadiansPi<>
{};

/// what two parts that read two landmarks under one name write
struct TwoRanges : Linear<2>
{};

struct Spread : Linear<1>
{};

using Vector9 = Eigen::Matrix<double, 9, 1>;
using Matrix9 = Eigen::Matrix<double, 9, 9>;
using Vector10 = Eigen::Matrix<double, 10, 1>;
using Matrix10 = Eigen::Matrix<double, 10, 10>;

// A drift of 0.2, a vehicle at (1, 2) heading 0.3, and landmarks at (10, 4), (-3, 8), and (6, -7).
inline Vector10
siteMean()
{
    Vector10 mean;
    mean << 0.2, 1.0, 2.0, 0.3, 10.0, 4.0, -3.0, 8.0, 6.0, -7.0;
    return mean;
}

// A covariance with every block correlated with every other: A A^T + I / 2 for a fixed full A.
inline Matrix10
siteCovariance()
{
    Matrix10 a;
    for (Eigen::Index i = 0; i < 10; ++i)
    {
        for (Eigen::Index j = 0; j < 10; ++j)
        {
            a(i, j) = 0.3 * std::sin(1.0 + 3.0 * double(i) + 7.0 * double(j));
        }
    }
    return a * a.transpose() + 0.5 * Matrix10::Identity();
}

// The site without its drift.
inline Vector9
mapMean()
{
    return siteMean().tail<9>();
}

inline Matrix9
mapCovariance()
{
    return siteCovariance().bottomRightCorner<9, 9>();
}

inline GaussianParams<Map>
mapPrior()
{
    return {Map{Position{}, Heading{}, Landmarks{Landmark{}, 3}}, mapMean(), mapCovariance()};
}

inline GaussianParams<Tagged>
taggedPrior()
{
    return {mapMean(), mapCovariance()};
}

Eigen::Matrix2d const sightingNoise = Eigen::Vector2d{0.04, 0.0025}.asDiagonal();

// The range and the bearing from the vehicle to the landmark read under the name Name.
template <typename Name>
auto
sightingOf()
{
    return []<typename T>(auto const & inSpace, auto const & x) {
        Eigen::Vector<T, 2> const d = block<Name>(inSpace, x) - block<Position>(inSpace, x);
        return Eigen::Vector<T, 2>{
            T(Eigen::numext::sqrt(T(d.squaredNorm()))),
            T(Eigen::numext::atan2(d(1), d(0)) - block<Heading>(inSpace, x)(0))
        };
    };
}

// The range from the vehicle to the landmark that \a item reads under Landmark.
template <typename Item>
auto
rangeTo(Item const & item)
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const & x) {
            return Eigen::Vector<T, 1>{
                T(Eigen::numext::sqrt(T((block<Landmark>(inSpace, x) - block<Position>(inSpace, x)).squaredNorm())))
            };
        },
        reads(path<Position>, item),
        writes(path<Range>),
        additiveNoise(GaussianParams<Range>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.04}})
    );
}

// The bearing from the vehicle to the landmark that \a item reads under Landmark.
template <typename Item>
auto
bearingTo(Item const & item)
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const & x) {
            Eigen::Vector<T, 2> const d = block<Landmark>(inSpace, x) - block<Position>(inSpace, x);
            return Eigen::Vector<T, 1>{T(Eigen::numext::atan2(d(1), d(0)) - block<Heading>(inSpace, x)(0))};
        },
        reads(path<Position>, path<Heading>, item),
        writes(path<Bearing>),
        additiveNoise(GaussianParams<Bearing>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.0025}})
    );
}

// The ranges from the vehicle, the first block of the input, to the two landmarks after it, whatever
// the blocks they are read as.
template <typename... Items>
auto
twoRanges(Items const &... items)
{
    return measurementModel(
        []<typename T>(auto const & x) {
            return Eigen::Vector<T, 2>{
                T(Eigen::numext::sqrt(T((x.template segment<2>(2) - x.template head<2>()).squaredNorm()))),
                T(Eigen::numext::sqrt(T((x.template segment<2>(4) - x.template head<2>()).squaredNorm())))
            };
        },
        reads(path<Position>, items...),
        writes(path<TwoRanges>),
        additiveNoise(GaussianParams<TwoRanges>{Eigen::Vector2d::Zero(), 0.04 * Eigen::Matrix2d::Identity()})
    );
}

// The distance between the two landmarks of the input, whatever the blocks they are read as.
template <typename... Items>
auto
spreadOf(Items const &... items)
{
    return measurementModel(
        []<typename T>(auto const & x) {
            return Eigen::Vector<T, 1>{
                T(Eigen::numext::sqrt(T((x.template segment<2>(2) - x.template head<2>()).squaredNorm())))
            };
        },
        reads(items...),
        writes(path<Spread>),
        additiveNoise(GaussianParams<Spread>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.09}})
    );
}

// The vehicle moves a part of the way to a point between the three landmarks after it in the input,
// weighted by the order they are read in, whatever the blocks they are read as.
template <typename... Items>
auto
approach(Items const &... items)
{
    return processModel(
        []<typename T>(auto const & x, double dt) {
            Eigen::Vector<T, 2> const goal =
                0.5 * x.template segment<2>(2) + 0.3 * x.template segment<2>(4) + 0.2 * x.template segment<2>(6);
            return Eigen::Vector<T, 2>{x.template head<2>() + 0.4 * dt * (goal - x.template head<2>())};
        },
        reads(path<Position>, items...),
        writes(path<Position>),
        continuousNoise(on<Position>(0.05))
    );
}

// The three landmarks of the input, read as the state's third, first, and second, each moved toward
// the origin and written in the state's order.
template <typename Written, typename... Items>
auto
settle(Written const & written, Items const &... items)
{
    return processModel(
        []<typename T>(auto const & x, double dt) {
            Eigen::Vector<T, 6> y;
            y << x.template segment<2>(2), x.template segment<2>(4), x.template head<2>();
            return Eigen::Vector<T, 6>{(1.0 - 0.1 * dt) * y};
        },
        reads(items...),
        written
    );
}

// The map's process model with the landmarks read by the selections \a toApproach and \a toSettle.
template <typename ToApproach, typename ToSettle>
auto
mapProcess(ToApproach const & toApproach, ToSettle const & toSettle)
{
    return blockwise(
        approach(path<Landmarks>[toApproach]),
        RandomWalk<Heading>{0.01},
        settle(writes(path<Landmarks>), path<Landmarks>[toSettle])
    );
}

// The same model of the state with a tag per landmark.
inline auto
taggedProcess()
{
    return blockwise(
        approach(path<Third>, path<First>, path<Second>),
        RandomWalk<Heading>{0.01},
        settle(writes(path<First>, path<Second>, path<Third>), path<Third>, path<First>, path<Second>)
    );
}

// The posteriors of two updates agree in their means and in their covariances' lower triangles,
// and the update moved the state from the mean \a prior.
template <typename Selected, typename ByTag, typename Prior>
void
expectSamePosterior(Selected const & selected, ByTag const & byTag, Prior const & prior)
{
    ASSERT_TRUE(selected);
    ASSERT_TRUE(byTag);
    auto const & a = selected->branches[0].posterior;
    auto const & b = byTag->branches[0].posterior;
    EXPECT_LT((a.mean() - b.mean()).norm(), 1e-12);
    Eigen::MatrixXd const lowerA = a.covarianceLower().template triangularView<Eigen::Lower>();
    Eigen::MatrixXd const lowerB = b.covarianceLower().template triangularView<Eigen::Lower>();
    EXPECT_LT((lowerA - lowerB).norm(), 1e-12);
    EXPECT_GT((a.mean() - prior).norm(), 1e-3);
}

}  // namespace EmrysTest::SelectedPlacement
