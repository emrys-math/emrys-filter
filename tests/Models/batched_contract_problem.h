#pragma once

// What the tests of a batched function's contract share (tests/Models/batched_contract*.cpp, [batched-functions]):
// the batched models that assume only the bound on their columns, and their per-point forms.

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <random>
#include <type_traits>

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;

namespace EmrysTest::BatchedContract
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Range : Linear<1>
{};

using State = Composite<Position, Velocity>;
using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

// The most columns a batched function below may be given in one call.
constexpr Eigen::Index columnBound = 3;

// The fewest and the most columns any call of the batched functions below was given.
inline std::atomic<Eigen::Index> fewestColumns{0};
inline std::atomic<Eigen::Index> mostColumns{0};

inline void
resetColumns()
{
    fewestColumns = std::numeric_limits<Eigen::Index>::max();
    mostColumns = 0;
}

inline void
countColumns(Eigen::Index columns)
{
    Eigen::Index fewest = fewestColumns;
    while (columns < fewest && !fewestColumns.compare_exchange_weak(fewest, columns))
    {}
    Eigen::Index most = mostColumns;
    while (columns > most && !mostColumns.compare_exchange_weak(most, columns))
    {}
}

// Expects every call since resetColumns() to have held between one column and columnBound.
inline void
expectWithinTheBound()
{
    EXPECT_GE(fewestColumns, 1);
    EXPECT_LE(mostColumns, columnBound);
    EXPECT_GT(mostColumns, 0) << "no batched function was called";
}

inline GaussianParams<Linear<1>>
rangeNoise()
{
    return {Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.25}};
}

// A range from the origin to the position, per point.
inline auto
rangeModel()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = Emrys::zeros<T>(outSpace);
            y(0) = Eigen::numext::sqrt(T(Emrys::block<Position>(inSpace, x).squaredNorm()));
            return y;
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// The same range batched at columnBound, assuming of its columns only that each stands alone.
inline auto
batchedRangeModel()
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            countColumns(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = Eigen::numext::sqrt(T(p.col(j).squaredNorm()));
            }
        },
        Emrys::batched(columnBound),
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// A velocity turning at a rate proportional to the speed, per point, so that the step is not linear, with any
// further named arguments, such as affine().
template <typename... Extra>
auto
turnModel(Extra... extra)
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            auto const v = Emrys::block<Velocity>(inSpace, x);
            T const angle = T(0.1 * dt) * Eigen::numext::sqrt(T(v.squaredNorm()));
            T const c = Eigen::numext::cos(angle);
            T const s = Eigen::numext::sin(angle);
            Emrys::block<Position>(outSpace, y) = Emrys::block<Position>(inSpace, x) + T(dt) * v;
            Emrys::block<Velocity>(outSpace, y)(0) = c * v(0) - s * v(1);
            Emrys::block<Velocity>(outSpace, y)(1) = s * v(0) + c * v(1);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05)),
        extra...
    );
}

// The same step batched at columnBound, assuming of its columns only that each stands alone.
template <typename... Extra>
auto
batchedTurnModel(Extra... extra)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            countColumns(x.cols());
            auto const v = Emrys::block<Velocity>(inSpace, x);
            auto values = Emrys::values(y);
            Emrys::block<Position>(outSpace, values) = Emrys::block<Position>(inSpace, x) + T(dt) * v;
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                T const angle = T(0.1 * dt) * Eigen::numext::sqrt(T(v.col(j).squaredNorm()));
                T const c = Eigen::numext::cos(angle);
                T const s = Eigen::numext::sin(angle);
                Emrys::block<Velocity>(outSpace, values)(0, j) = c * v(0, j) - s * v(1, j);
                Emrys::block<Velocity>(outSpace, values)(1, j) = s * v(0, j) + c * v(1, j);
            }
        },
        Emrys::batched(columnBound),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05)),
        extra...
    );
}

inline Matrix4
initialCovariance()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 4.0, 4.0, 1.0, 1.0;
    cov(0, 2) = cov(2, 0) = 1.2;
    cov(1, 3) = cov(3, 1) = -0.8;
    return cov;
}

inline GaussianParams<State>
makeInitial(Vector4 const & mean = Vector4{3.0, 1.0, 1.0, 0.5})
{
    return {State{}, mean, initialCovariance()};
}

auto const rangeReading = Eigen::Matrix<double, 1, 1>{3.5};
constexpr double timeStep = 0.5;

// Propagates a filter over the time step, expecting it to succeed where its propagation can fail.
template <typename Filter>
void
propagateOnce(Filter & filter)
{
    if constexpr (std::is_void_v<decltype(filter.propagate(timeStep))>)
    {
        filter.propagate(timeStep);
    }
    else
    {
        ASSERT_TRUE(filter.propagate(timeStep));
    }
}

}  // namespace EmrysTest::BatchedContract
