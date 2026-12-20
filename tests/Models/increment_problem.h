#pragma once

// What the tests of the increment models share (tests/Models/increment*.cpp, [increment-models]): the states, each
// model in its value form and its increment form, and the comparison of their propagations.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <type_traits>

using Emrys::block;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::continuousNoise;
using Emrys::DifferenceVector;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::on;
using Emrys::path;
using Emrys::processModel;
using Emrys::RandomWalk;
using Emrys::reads;
using Emrys::writes;

namespace EmrysTest::IncrementModels
{

struct Attitude : Emrys::UnitQuaternion<>
{};

struct Rate : Linear<3>
{};

using Spinning = Composite<Attitude, Rate>;

struct Position : Linear<2>
{};

double const timeStep = 0.1;

// A covariance with every coordinate correlated with every other: A A^T + I / 2 for a fixed full A, scaled.
template <int N>
Eigen::Matrix<double, N, N>
correlated(double scale)
{
    Eigen::Matrix<double, N, N> a;
    for (Eigen::Index i = 0; i < N; ++i)
    {
        for (Eigen::Index j = 0; j < N; ++j)
        {
            a(i, j) = 0.3 * std::sin(1.0 + 3.0 * double(i) + 7.0 * double(j));
        }
    }
    return scale * (a * a.transpose() + 0.5 * Eigen::Matrix<double, N, N>::Identity());
}

inline GaussianParams<Spinning>
spinningPrior()
{
    Eigen::Quaterniond const q = Emrys::UnitQuaternion<>::exp(DifferenceVector<Attitude>{0.3, -0.2, 1.0});
    Emrys::ValueVector<Spinning> mean;
    mean << q.coeffs(), 0.4, -0.7, 1.3;
    return {mean, correlated<6>(0.05)};
}

// The attitude turned by the rate over the step, returning the new attitude.
inline auto
spinningValues()
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            DifferenceVector<Attitude, T> const turn = block<Rate>(inSpace, x) * T(dt);
            auto y = Emrys::zeros<T>(outSpace);
            block<Attitude>(outSpace, y) = Emrys::plus<Attitude>(block<Attitude>(inSpace, x), turn);
            return y;
        },
        reads(path<Attitude>, path<Rate>),
        writes(path<Attitude>),
        continuousNoise(on<Attitude>(0.01))
    );
}

template <typename Model>
auto
spinning(Model const & model)
{
    return blockwise(model, RandomWalk<Rate>{0.02});
}

// Two propagations agree in their means, compared in the state's differences, and in their covariances' lower
// triangles, to within \a tolerance; the propagation moved the state from the prior's mean \a from.
template <typename Space, typename A, typename B, typename Mean>
void
expectSamePropagation(A const & a, B const & b, Mean const & from, double tolerance)
{
    EXPECT_LT(Emrys::minus(Space{}, a.mean(), b.mean()).norm(), tolerance);
    Eigen::MatrixXd const lowerA = a.covarianceLower().template triangularView<Eigen::Lower>();
    Eigen::MatrixXd const lowerB = b.covarianceLower().template triangularView<Eigen::Lower>();
    EXPECT_LT((lowerA - lowerB).norm(), tolerance);
    EXPECT_GT(Emrys::minus(Space{}, a.mean(), from).norm(), 1e-3);
}

// \a increment and \a values propagate \a prior alike under \a method.
template <typename Space, typename Method, typename Prior, typename Increment, typename Values>
void
expectAlike(Method const & method, Prior const & prior, Increment const & increment, Values const & values)
{
    expectSamePropagation<Space>(
        Emrys::propagate(method, prior, increment, timeStep),
        Emrys::propagate(method, prior, values, timeStep),
        prior.mean(),
        1e-12
    );
}

struct Velocity : Linear<2>
{};

using Moving = Composite<Position, Velocity>;

inline GaussianParams<Moving>
movingPrior()
{
    return {Emrys::ValueVector<Moving>{1.0, -1.0, 0.5, 2.0}, correlated<4>(0.1)};
}

}  // namespace EmrysTest::IncrementModels
