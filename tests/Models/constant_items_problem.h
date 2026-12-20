#pragma once

// What the tests of the constant items of affine() share (tests/Models/constant_items*.cpp, [affine-coordinates]).

#include <cmath>
#include <tuple>

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <EmrysFilter/Distributions.h>
#include <EmrysFilter/Models.h>
#include <EmrysFilter/Spaces.h>

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;

namespace EmrysTest::ConstantItems
{

// A place, read by a nonlinear function, a lean, which enters only by a constant matrix, and a drift,
// which moves the place.
struct Place : Linear<2>
{};

struct Lean : Linear<2>
{};

struct Drift : Linear<2>
{};

// A reading of the place: a sighting and a level, each with a constant offset.
struct Seen : Linear<2>
{};

struct Level : Linear<1>
{};

using Reading = Composite<Seen, Level>;

using Surveyed = Composite<Place, Lean, Drift>;

// The constant part: the lean's columns over the reading's three rows, and the offsets of its blocks.
inline Eigen::Matrix<double, 3, 2>
leanColumns()
{
    return Eigen::Matrix<double, 3, 2>{{0.7, -0.2}, {0.1, 0.5}, {-0.3, 0.4}};
}

Eigen::Vector2d const seenOffset{0.25, -0.5};
Eigen::Matrix<double, 1, 1> const levelOffset{0.75};

// g(place), the part that depends on the place alone, in T.
template <typename T, typename X>
Eigen::Vector<T, 3>
reading(X const & place)
{
    using std::cos;
    using std::sin;
    return Eigen::Vector<T, 3>{
        T(0.1) * place(0) * place(0) + sin(place(1)),
        T(0.2) * place(0) * place(1),
        cos(place(0))
    };
}

// Its Jacobian over the place.
template <typename T, typename X>
Eigen::Matrix<T, 3, 2>
readingJacobian(X const & place)
{
    using std::cos;
    using std::sin;
    return Eigen::Matrix<T, 3, 2>{
        {T(0.2) * place(0), cos(place(1))},
        {T(0.2) * place(1), T(0.2) * place(0)},
        {-sin(place(0)), T(0)}
    };
}

inline GaussianParams<Surveyed>
surveyed()
{
    Eigen::Matrix<double, 6, 6> a;
    for (int i = 0; i < 6; ++i)
    {
        for (int j = 0; j < 6; ++j)
        {
            a(i, j) = 0.15 * std::sin(1.0 + 2.0 * i + 3.0 * j);
        }
    }
    Eigen::Matrix<double, 6, 1> mean;
    mean << 0.8, -0.3, 0.4, 0.6, -0.2, 0.1;
    return {
        Surveyed{},
        mean,
        Eigen::Matrix<double, 6, 6>{a * a.transpose() + 0.1 * Eigen::Matrix<double, 6, 6>::Identity()}
    };
}

inline GaussianParams<Reading>
readingNoise()
{
    return {Reading{}, Eigen::Vector3d::Zero(), Eigen::Vector3d{0.04, 0.09, 0.01}.asDiagonal()};
}

// The place's columns of a reading without a function.
inline Eigen::Matrix<double, 3, 2>
placeColumns()
{
    return Eigen::Matrix<double, 3, 2>{{1.0, 0.2}, {-0.4, 0.8}, {0.3, 0.3}};
}

}  // namespace EmrysTest::ConstantItems
