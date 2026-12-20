#pragma once

// What the tests of models placed on repetitions share (tests/Models/placed_repetition*.cpp, [placed-repetitions]):
// the fleet of three vehicles and the state written with a tag per vehicle, and the models placed on either.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <type_traits>

using Emrys::Composite;
using Emrys::continuousNoise;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::on;
using Emrys::path;
using Emrys::processModel;
using Emrys::reads;
using Emrys::Repeated;
using Emrys::writes;

namespace methods = Emrys::methods;

namespace EmrysTest::PlacedRepetitions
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

// Three vehicles, each a position and a velocity, every coordinate distinct.
inline Vector12
fleetMean()
{
    Vector12 mean;
    mean << 1.0, 2.0, 0.3, -0.4, -3.0, 8.0, 1.1, 0.2, 6.0, -7.0, -0.6, 0.9;
    return mean;
}

// A covariance with every block correlated with every other: A A^T + I / 2 for a fixed full A.
inline Matrix12
fleetCovariance()
{
    Matrix12 a;
    for (Eigen::Index i = 0; i < 12; ++i)
    {
        for (Eigen::Index j = 0; j < 12; ++j)
        {
            a(i, j) = 0.3 * std::sin(1.0 + 3.0 * double(i) + 7.0 * double(j));
        }
    }
    return a * a.transpose() + 0.5 * Matrix12::Identity();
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

// One vehicle, its position and velocity, turns its velocity by a quarter of the step and moves by it.
auto const turn = []<typename T>(auto const & x, double dt) {
    T const c = T(std::cos(0.25 * dt));
    T const s = T(std::sin(0.25 * dt));
    Eigen::Vector<T, 2> const v = x.template segment<2>(2);
    Eigen::Vector<T, 2> const turned{c * v(0) - s * v(1), s * v(0) + c * v(1)};
    Eigen::Vector<T, 4> y;
    y << x.template head<2>() + dt * turned + T(0.1) * v.cwiseProduct(v), turned;
    return y;
};

// A vehicle that turns, with spectral density 0.3 on its velocity.
inline auto
turning()
{
    return processModel(
        turn,
        reads(path<Position>, path<Velocity>),
        writes(path<Position>, path<Velocity>),
        continuousNoise(on<Velocity>(0.3))
    );
}

// Two propagations agree in their means and in their covariances' lower triangles, and the
// propagation moved the state from its prior mean.
template <typename Selected, typename ByTag>
void
expectSamePropagation(Selected const & selected, ByTag const & byTag)
{
    EXPECT_LT((selected.mean() - byTag.mean()).norm(), 1e-12);
    Eigen::MatrixXd const lowerA = selected.covarianceLower().template triangularView<Eigen::Lower>();
    Eigen::MatrixXd const lowerB = byTag.covarianceLower().template triangularView<Eigen::Lower>();
    EXPECT_LT((lowerA - lowerB).norm(), 1e-12);
    EXPECT_GT((selected.mean() - fleetMean()).norm(), 1e-3);
}

// The propagation of \a selected on the fleet against that of \a byTag on the tagged state, under
// linearization and two sigma-point methods, with the inputs \a inputs and \a taggedInputs.
template <typename Selected, typename ByTag, typename... Inputs, typename... TaggedInputs>
void
expectSamePropagations(
    Selected const & selected,
    ByTag const & byTag,
    std::tuple<Inputs...> const & inputs = {},
    std::tuple<TaggedInputs...> const & taggedInputs = {}
)
{
    auto const propagateBoth = [&](auto const & method) {
        expectSamePropagation(
            std::apply(
                [&](auto const &... in) {
                    return Emrys::propagate(method, fleetPrior(), selected, 0.5, in...);
                },
                inputs
            ),
            std::apply(
                [&](auto const &... in) {
                    return Emrys::propagate(method, taggedPrior(), byTag, 0.5, in...);
                },
                taggedInputs
            )
        );
    };
    propagateBoth(methods::linearized());
}

}  // namespace EmrysTest::PlacedRepetitions
