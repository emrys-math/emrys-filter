#pragma once

// What the tests of linear measurement models share (tests/Models/linear_measurement*.cpp, [linear-sensors]).

#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Simulation.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>

#include <Eigen/LU>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <numbers>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::additiveNoise;
using Emrys::affine;
using Emrys::block;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::on;
using Emrys::path;
using Emrys::reads;

namespace methods = Emrys::methods;

namespace EmrysTest::LinearMeasurement
{

struct Position : Linear<2>
{};

struct Bias : Linear<1>
{};

struct Velocity : Linear<2>
{};

using State = Composite<Position, Bias, Velocity>;

using Vector1 = Eigen::Matrix<double, 1, 1>;
using Vector5 = Eigen::Matrix<double, 5, 1>;
using Matrix5 = Eigen::Matrix<double, 5, 5>;

inline GaussianParams<State>
makePrior()
{
    Matrix5 cov = Matrix5::Identity();
    cov.diagonal() << 4.0, 3.0, 0.5, 1.0, 2.0;
    cov(0, 3) = cov(3, 0) = 0.8;
    cov(1, 4) = cov(4, 1) = -0.6;
    cov(2, 0) = cov(0, 2) = 0.3;
    return {State{}, Vector5{1.0, -2.0, 0.4, 0.5, -0.25}, cov};
}

// H over (velocity, position), the order the models read them in, which is not the state's.
Eigen::Matrix<double, 3, 4> const h{{1.0, 0.0, 2.0, 0.0}, {0.0, -1.0, 0.0, 1.0}, {0.5, 0.5, 0.0, 3.0}};

inline auto
makeNoise()
{
    return GaussianParams<Linear<3>>{
        Eigen::Vector3d::Zero(),
        Eigen::Matrix3d{{0.4, 0.1, 0.0}, {0.1, 0.3, 0.05}, {0.0, 0.05, 0.6}}
    };
}

// The two spellings of z = H (v, p) + w: the matrix, and the function.
template <typename Noise>
auto
makeLinear(Noise noise)
{
    return measurementModel(
        affine(on<Velocity>(h.leftCols<2>()), on<Position>(h.rightCols<2>())),
        additiveNoise(std::move(noise))
    );
}

template <typename Noise>
auto
makeFunction(Noise noise)
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 3, 1>{
                h.leftCols<2>().cast<T>() * block<Velocity>(inSpace, x)
                + h.rightCols<2>().cast<T>() * block<Position>(inSpace, x)
            };
        },
        reads(path<Velocity>, path<Position>),
        additiveNoise(std::move(noise))
    );
}

Eigen::Vector3d const reading{1.5, -0.5, 2.0};

// Posteriors equal to rounding: the same mean and covariance.
template <typename A, typename B>
void
expectSamePosterior(A const & a, B const & b)
{
    EXPECT_LT((a.mean() - b.mean()).norm(), 1e-12);
    EXPECT_LT((a.covarianceLower() - b.covarianceLower()).norm(), 1e-12);
}

struct Landmark : Linear<2>
{};

struct Landmarks : Emrys::Repeated<Landmark, 8>
{
    using Repeated::Repeated;
};

using Map = Composite<Position, Landmarks>;

// A vehicle at a position and count landmarks, all correlated.
inline GaussianParams<Map>
makeMap(Eigen::Index count)
{
    Eigen::Index const n = 2 + 2 * count;
    Eigen::MatrixXd const a = Eigen::MatrixXd::NullaryExpr(n, n, [](Eigen::Index i, Eigen::Index j) {
        return std::sin(1.0 + 3.0 * double(i) + 7.0 * double(j));
    });
    Eigen::MatrixXd const cov = a * a.transpose() + Eigen::MatrixXd::Identity(n, n);
    Eigen::VectorXd const mean = Eigen::VectorXd::LinSpaced(n, -1.0, 2.0);
    return {Map{Position{}, Landmarks{Landmark{}, count}}, mean, cov};
}

Eigen::Matrix2d const offsetNoise{{0.3, 0.05}, {0.05, 0.2}};

// The update of \a prior by \a model on \a observed is the hand Kalman update with the matrix
// \a full over the state and the noise covariance \a r.
template <typename Model>
void
expectHandUpdate(
    GaussianParams<Map> const & prior,
    Model const & model,
    Eigen::MatrixXd const & full,
    Eigen::MatrixXd const & r,
    Eigen::VectorXd const & observed
)
{
    Eigen::MatrixXd const p = prior.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::MatrixXd const s = full * p * full.transpose() + r;
    Eigen::MatrixXd const k = p * full.transpose() * s.inverse();
    auto const updated = Emrys::update(prior, observe(methods::linearized(), model, observed));
    ASSERT_TRUE(updated);
    auto const & posterior = updated->branches[0].posterior;
    EXPECT_LT((posterior.mean() - (prior.mean() + k * (observed - full * prior.mean()))).norm(), 1e-12);
    Eigen::MatrixXd const expected = p - k * full * p;
    Eigen::MatrixXd const lower = posterior.covarianceLower().template triangularView<Eigen::Lower>();
    EXPECT_LT((lower - Eigen::MatrixXd{expected.triangularView<Eigen::Lower>()}).norm(), 1e-12);
}

// The matrix over a map of \a count landmarks of the offsets of the landmarks \a seen, in that
// order, from the position, and the noise covariance of the offsets.
inline std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
handRelativeTo(Eigen::Index count, std::vector<Eigen::Index> const & seen)
{
    auto const rows = Eigen::Index(2 * seen.size());
    Eigen::MatrixXd full = Eigen::MatrixXd::Zero(rows, 2 + 2 * count);
    Eigen::MatrixXd r = Eigen::MatrixXd::Zero(rows, rows);
    for (std::size_t i = 0; i < seen.size(); ++i)
    {
        auto const row = Eigen::Index(2 * i);
        full.block<2, 2>(row, 0) = -Eigen::Matrix2d::Identity();
        full.block<2, 2>(row, 2 + 2 * seen[i]) = Eigen::Matrix2d::Identity();
        r.block<2, 2>(row, row) = offsetNoise;
    }
    return {full, r};
}

}  // namespace EmrysTest::LinearMeasurement
