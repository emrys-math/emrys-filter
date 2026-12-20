#pragma once

// What the tests of reads() that select repetitions share (tests/Models/selected_read*.cpp, [selected-reads]): the
// state of landmarks and the state written with a tag per landmark, and the sightings of either.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/Likelihood.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <tuple>
#include <type_traits>
#include <vector>

using Emrys::block;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::RadiansPi;
using Emrys::Repeated;

namespace EmrysTest::SelectedReads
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

using RangeBearing = Composite<Range, Bearing>;

struct Ranges : Repeated<Range, 6>
{
    using Repeated::Repeated;
};

/// a name for several landmarks that bounds their count at two
struct Sighted : Repeated<Landmark, 2>
{
    using Repeated::Repeated;
};

using Vector9 = Eigen::Matrix<double, 9, 1>;
using Matrix9 = Eigen::Matrix<double, 9, 9>;

// A vehicle at (1, 2) heading 0.3, and landmarks at (10, 4), (-3, 8), and (6, -7).
inline Vector9
priorMean()
{
    Vector9 mean;
    mean << 1.0, 2.0, 0.3, 10.0, 4.0, -3.0, 8.0, 6.0, -7.0;
    return mean;
}

// A covariance with every block correlated with every other: A A^T + I / 2 for a fixed full A.
inline Matrix9
priorCovariance()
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
    return {Map{Position{}, Heading{}, Landmarks{Landmark{}, 3}}, priorMean(), priorCovariance()};
}

inline GaussianParams<Tagged>
taggedPrior()
{
    return {priorMean(), priorCovariance()};
}

// The range and the bearing from the vehicle to the landmark read under the name Landmark.
auto const sighting = []<typename T>(auto const & inSpace, auto const & x) {
    Eigen::Vector<T, 2> const d = block<Landmark>(inSpace, x) - block<Position>(inSpace, x);
    return Eigen::Vector<T, 2>{
        T(Eigen::numext::sqrt(T(d.squaredNorm()))),
        T(Eigen::numext::atan2(d(1), d(0)) - block<Heading>(inSpace, x)(0))
    };
};

// The ranges from the vehicle, the first block of the input, to each landmark after it, two
// coordinates each, whatever the blocks they are read as.
auto const ranges = []<typename T>(auto const & x) {
    Eigen::Index const count = (x.size() - 2) / 2;
    Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, 6, 1> result(count);
    for (Eigen::Index i = 0; i < count; ++i)
    {
        result(i) = T(Eigen::numext::sqrt(T((x.template segment<2>(2 + 2 * i) - x.template head<2>()).squaredNorm())));
    }
    return result;
};

Eigen::Matrix2d const sightingNoise = Eigen::Vector2d{0.04, 0.0025}.asDiagonal();
Eigen::Vector2d const sightingObserved{6.5, 2.2};

// The posteriors of two updates agree in their means and in their covariances' lower triangles.
template <typename Selected, typename ByTag>
void
expectSamePosterior(Selected const & selected, ByTag const & byTag)
{
    ASSERT_TRUE(selected);
    ASSERT_TRUE(byTag);
    auto const & a = selected->branches[0].posterior;
    auto const & b = byTag->branches[0].posterior;
    EXPECT_LT((a.mean() - b.mean()).norm(), 1e-12);
    Eigen::MatrixXd const lowerA = a.covarianceLower().template triangularView<Eigen::Lower>();
    Eigen::MatrixXd const lowerB = b.covarianceLower().template triangularView<Eigen::Lower>();
    EXPECT_LT((lowerA - lowerB).norm(), 1e-12);
    // The update moved the state: the comparison is not of two priors.
    EXPECT_GT((a.mean() - priorMean()).norm(), 1e-3);
}

}  // namespace EmrysTest::SelectedReads
