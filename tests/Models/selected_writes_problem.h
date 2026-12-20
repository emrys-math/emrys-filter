#pragma once

// What the tests of writes() that select repetitions share (tests/Models/selected_write*.cpp, [selected-writes]):
// the fleet and the state written with a tag per vehicle, and the models that write either.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <tuple>
#include <type_traits>

using Emrys::Composite;
using Emrys::continuousNoise;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::processModel;
using Emrys::reads;
using Emrys::Repeated;
using Emrys::writes;

namespace methods = Emrys::methods;

namespace EmrysTest::SelectedWrites
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Vehicle : Composite<Position, Velocity>
{};

struct Fleet : Repeated<Vehicle, 5>
{
    using Repeated::Repeated;
};

struct First : Vehicle
{};

struct Second : Vehicle
{};

struct Third : Vehicle
{};

/// the coordinates of a Fleet of three, a tag per vehicle
using Tagged = Composite<First, Second, Third>;

using Vector12 = Eigen::Matrix<double, 12, 1>;
using Matrix12 = Eigen::Matrix<double, 12, 12>;
using Vector13 = Eigen::Matrix<double, 13, 1>;
using Matrix13 = Eigen::Matrix<double, 13, 13>;

// A clock at 0.5, then three vehicles, each a position and a velocity, every coordinate distinct.
inline Vector13
siteMean()
{
    Vector13 mean;
    mean << 0.5, 1.0, 2.0, 0.3, -0.4, -3.0, 8.0, 1.1, 0.2, 6.0, -7.0, -0.6, 0.9;
    return mean;
}

// A covariance with every block correlated with every other: A A^T + I / 2 for a fixed full A.
inline Matrix13
siteCovariance()
{
    Matrix13 a;
    for (Eigen::Index i = 0; i < 13; ++i)
    {
        for (Eigen::Index j = 0; j < 13; ++j)
        {
            a(i, j) = 0.3 * std::sin(1.0 + 3.0 * double(i) + 7.0 * double(j));
        }
    }
    return a * a.transpose() + 0.5 * Matrix13::Identity();
}

inline Vector12
fleetMean()
{
    return siteMean().tail<12>();
}

inline Matrix12
fleetCovariance()
{
    return siteCovariance().bottomRightCorner<12, 12>();
}

inline GaussianParams<Fleet>
fleetPrior()
{
    return {Fleet{Vehicle{}, 3}, fleetMean(), fleetCovariance()};
}

inline GaussianParams<Tagged>
taggedPrior()
{
    return {fleetMean(), fleetCovariance()};
}

// Each vehicle of the input, four coordinates each, turns its velocity by a quarter of the step and
// moves by it, whatever the blocks the vehicles are read as.
auto const turnAll = []<typename T>(auto const & x, double dt) {
    Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, 20, 1> y = x;
    T const c = T(std::cos(0.25 * dt));
    T const s = T(std::sin(0.25 * dt));
    for (Eigen::Index i = 0; i < x.size() / 4; ++i)
    {
        Eigen::Vector<T, 2> const v = x.template segment<2>(4 * i + 2);
        Eigen::Vector<T, 2> const turned{c * v(0) - s * v(1), s * v(0) + c * v(1)};
        y.template segment<2>(4 * i) = x.template segment<2>(4 * i) + dt * turned + T(0.1) * v.cwiseProduct(v);
        y.template segment<2>(4 * i + 2) = turned;
    }
    return y;
};

// The vehicles of the input held as they are.
auto const hold = []<typename T>(auto const & x, double) {
    return Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, 20, 1>{x};
};

// A part of a blockwise model that reads and writes \a items by \a function, with spectral density
// \a density on each coordinate it writes.
template <typename Function, typename... Items>
auto
partOf(Function const & function, double density, Items const &... items)
{
    return processModel(function, reads(items...), writes(items...), continuousNoise(density));
}

// The same part with \a call, how its function is called: batched() or writesJacobians().
template <typename Function, typename Call, typename... Items>
    requires(std::is_same_v<Call, Emrys::Batched> || std::is_same_v<Call, Emrys::WritesJacobians>)
auto
partOf(Function const & function, Call call, double density, Items const &... items)
{
    return processModel(function, call, reads(items...), writes(items...), continuousNoise(density));
}

// Two propagations agree in their means and in their covariances' lower triangles, and the
// propagation moved the state from the mean \a prior.
template <typename Selected, typename ByTag, typename Prior>
void
expectSamePropagation(Selected const & selected, ByTag const & byTag, Prior const & prior)
{
    EXPECT_LT((selected.mean() - byTag.mean()).norm(), 1e-12);
    Eigen::MatrixXd const lowerA = selected.covarianceLower().template triangularView<Eigen::Lower>();
    Eigen::MatrixXd const lowerB = byTag.covarianceLower().template triangularView<Eigen::Lower>();
    EXPECT_LT((lowerA - lowerB).norm(), 1e-12);
    EXPECT_GT((selected.mean() - prior).norm(), 1e-3);
}

// The propagation of \a selected on the fleet against that of \a byTag on the tagged state. A selection resolves to
// coordinates before a method steps through them, so one method runs it (#139).
template <typename Selected, typename ByTag>
void
expectSamePropagations(Selected const & selected, ByTag const & byTag)
{
    expectSamePropagation(
        Emrys::propagate(methods::linearized(), fleetPrior(), selected, 0.5),
        Emrys::propagate(methods::linearized(), taggedPrior(), byTag, 0.5),
        fleetMean()
    );
}

}  // namespace EmrysTest::SelectedWrites
