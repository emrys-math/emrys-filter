#pragma once

// The problem the smoother tests share (tests/Smoothers/*_smoothing.cpp, decisions.md [smoothing]): the
// constant-velocity state, model, and initial Gaussian of tests/Filters/kalman_filter.cpp, a position fix, a target
// turning slowly, the forward run that records each propagation, the batch least-squares posterior in plain Eigen,
// and a linear-Gaussian record run in plain Eigen with its smoother.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Filters/HiddenMarkovFilter.h>
#include <EmrysFilter/Models/Emission.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Smoothers/CategoricalHistory.h>
#include <EmrysFilter/Smoothers/GaussianHistory.h>
#include <EmrysFilter/Smoothers/HybridGaussianHistory.h>
#include <EmrysFilter/Smoothers/ParticleHistory.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>
#include <EmrysFilter/Spaces/Discrete.h>

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <Eigen/QR>
#include <unsupported/Eigen/MatrixFunctions>

#include "Spaces/unit_quaternion.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iterator>
#include <memory_resource>
#include <numbers>
#include <random>
#include <set>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::additiveNoise;
using Emrys::byMode;
using Emrys::CategoricalParams;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::ContinuousTimeMarkovChain;
using Emrys::FixedStepModel;
using Emrys::GaussianHistory;
using Emrys::GaussianParams;
using Emrys::HybridGaussian;
using Emrys::HybridGaussianHistory;
using Emrys::HybridParams;
using Emrys::ImmFilter;
using Emrys::KalmanFilter;
using Emrys::Lag;
using Emrys::Linear;
using Emrys::MarkovChain;
using Emrys::Named;
using Emrys::ParticleFilter;
using Emrys::ParticleHistory;
using Emrys::ParticleSet;
using Emrys::PropagatedJoint;
using Emrys::ScalarOf;
using Emrys::when;

namespace methods = Emrys::methods;
namespace upkeep = Emrys::upkeep;

namespace EmrysTest::Smoothing
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

using State = Composite<Position, Velocity>;

using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

constexpr double accelDensity = 0.1;  // white-noise acceleration spectral density
constexpr double timeStep = 1.0;
constexpr int stepCount = 8;

inline auto
makeModel(double density = accelDensity)
{
    return ConstantVelocity<Position, Velocity>{density};
}

inline GaussianParams<State>
makeInitial()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 4.0, 4.0, 1.0, 1.0;
    cov(0, 2) = cov(2, 0) = 1.2;
    return {State{}, Vector4{0.0, 0.0, 1.0, 0.5}, cov};
}

inline Matrix4
transitionMatrix()
{
    Matrix4 f = Matrix4::Identity();
    f.block<2, 2>(0, 2) = timeStep * Eigen::Matrix2d::Identity();
    return f;
}

inline Eigen::Matrix<double, 2, 4> const H{{1, 0, 0, 0}, {0, 1, 0, 0}};
inline Eigen::Matrix2d const R{{1.0, 0.2}, {0.2, 0.8}};

// A position fix, z = p + v.
template <typename Method = methods::Linearized>
auto
makeFix(Eigen::Vector2d const & z, Method const & method = {})
{
    auto const position = [](auto const & inSpace, auto const &, auto const & x) {
        return Emrys::block<Position>(inSpace, x);
    };
    return observe(
        method,
        Emrys::measurementModel(
            position,
            Emrys::reads(Emrys::path<Position>),
            additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), R})
        ),
        z
    );
}

// A target turning slowly, seen at step k.
inline Eigen::Vector2d
fixAt(int k)
{
    return Eigen::Vector2d{1.0, 0.5} * k + 0.8 * Eigen::Vector2d{std::cos(0.7 * k), std::sin(1.3 * k)};
}

// Runs the filter over fixes at steps 0 to stepCount, recording each propagation in history, and
// returns the final posterior.
template <typename Filter, typename History, typename Method = methods::Linearized>
GaussianParams<State>
runForward(Filter & filter, History & history, Method const & method = {})
{
    EXPECT_TRUE(filter.update(makeFix(fixAt(0), method)));
    for (int k = 1; k <= stepCount; ++k)
    {
        history.push(filter.propagateJoint(timeStep));
        EXPECT_TRUE(filter.update(makeFix(fixAt(k), method)));
    }
    return filter.state();
}

// The posterior of x_0 ... x_N given z_0 ... z_N by batch least squares in plain Eigen: the
// information matrix and vector of the prior on x_0, each step x_{k+1} - F x_k ~ N(0, Q), and each
// fix H x_k + v ~ N(z_k, R), solved for the mean and inverted for the covariance.
struct Batch
{
    Eigen::VectorXd mean;
    Eigen::MatrixXd cov;
};

inline Batch
batchPosterior()
{
    int const n = 4 * (stepCount + 1);
    Eigen::MatrixXd info = Eigen::MatrixXd::Zero(n, n);
    Eigen::VectorXd vector = Eigen::VectorXd::Zero(n);
    GaussianParams<State> const initial = makeInitial();
    Matrix4 const p0Inverse = initial.covarianceLower().inverse();
    info.topLeftCorner<4, 4>() += p0Inverse;
    vector.head<4>() += p0Inverse * initial.mean();

    Matrix4 const q =
        Emrys::FixedStepModel{makeModel(), State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise();
    Matrix4 const qInverse = q.inverse();
    auto a = Eigen::Matrix<double, 4, 8>{};
    a << -transitionMatrix(), Matrix4::Identity();
    for (int k = 0; k < stepCount; ++k)
    {
        info.block<8, 8>(4 * k, 4 * k) += a.transpose() * qInverse * a;
    }
    Eigen::Matrix2d const rInverse = R.inverse();
    for (int k = 0; k <= stepCount; ++k)
    {
        info.block<4, 4>(4 * k, 4 * k) += H.transpose() * rInverse * H;
        vector.segment<4>(4 * k) += H.transpose() * rInverse * fixAt(k);
    }
    auto const llt = Eigen::LLT<Eigen::MatrixXd>{info};
    return {llt.solve(vector), llt.solve(Eigen::MatrixXd::Identity(n, n))};
}

// A linear-Gaussian record x' = F x + w, z = x + v run in plain Eigen, recording what a history
// records at each propagation.
template <typename Scalar>
struct PlainChain
{
    using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;

    std::vector<Vector> filteredMean;
    std::vector<Matrix> filteredCov;
    std::vector<Vector> propagatedMean;
    std::vector<Matrix> propagatedCov;
    std::vector<Matrix> cross;
    Vector latestMean;
    Matrix latestCov;
};

// Runs the record over \a steps propagations, with a fix of every coordinate before each.
template <typename Scalar>
PlainChain<Scalar>
runPlainChain(
    typename PlainChain<Scalar>::Matrix const & F,
    typename PlainChain<Scalar>::Matrix const & Q,
    typename PlainChain<Scalar>::Matrix const & Rn,
    typename PlainChain<Scalar>::Vector m,
    typename PlainChain<Scalar>::Matrix P,
    int steps
)
{
    using Vector = typename PlainChain<Scalar>::Vector;
    using Matrix = typename PlainChain<Scalar>::Matrix;
    Eigen::Index const n = m.size();
    auto const update = [&](int k) {
        Vector z{n};
        for (Eigen::Index i = 0; i < n; ++i)
        {
            z(i) = Scalar(std::sin(0.7 * k + double(i)));
        }
        Matrix const gain = P * (P + Rn).inverse();
        m += gain * (z - m);
        P = ((Matrix::Identity(n, n) - gain) * P).eval();
        P = (Scalar(0.5) * (P + P.transpose())).eval();
    };
    auto record = PlainChain<Scalar>{};
    update(0);
    for (int k = 1; k <= steps; ++k)
    {
        record.filteredMean.push_back(m);
        record.filteredCov.push_back(P);
        record.cross.push_back(P * F.transpose());
        m = (F * m).eval();
        P = (F * P * F.transpose() + Q).eval();
        record.propagatedMean.push_back(m);
        record.propagatedCov.push_back(P);
        update(k);
    }
    record.latestMean = m;
    record.latestCov = P;
    return record;
}

template <typename A, typename B, typename Scalar>
void
expectNear(A const & actual, B const & expected, Scalar tolerance)
{
    EXPECT_LE((actual - expected).norm(), tolerance * (Scalar(1) + expected.norm())) << "actual\n"
                                                                                     << actual << "\nexpected\n"
                                                                                     << expected;
}

// A GaussianHistory over Space and Scalar, over the record given by the matrices, against the
// Rauch-Tung-Striebel recursion in plain Eigen with a pseudo-inverse of each propagated covariance:
// every step of the fixed-interval pass, the window of a fixed lag of three, and the one step of a
// lag of one, which holds the newest step and smooths to the fixed-interval pass's last. Before
// smooth() a step's smoothed Gaussian is the filtered one, also in a node that a full window
// recycled after a smooth(); and smooth() of an empty history does nothing.
template <typename Space, typename Scalar>
void
expectGaussianHistoryMatchesPlainSmoother(
    typename PlainChain<Scalar>::Matrix const & F,
    typename PlainChain<Scalar>::Matrix const & Q,
    typename PlainChain<Scalar>::Matrix const & Rn,
    typename PlainChain<Scalar>::Vector const & m0,
    typename PlainChain<Scalar>::Matrix const & P0,
    Scalar tolerance
)
{
    using Params = GaussianParams<Space, Scalar>;
    using Joint = PropagatedJoint<Space, Scalar>;
    using Vector = typename PlainChain<Scalar>::Vector;
    using Matrix = typename PlainChain<Scalar>::Matrix;
    constexpr int steps = 6;
    auto const record = runPlainChain<Scalar>(F, Q, Rn, m0, P0, steps);
    auto const joint = [&](int k) {
        auto const i = std::size_t(k);
        return Joint{
            Params{Space{}, record.filteredMean[i], record.filteredCov[i]},
            Params{Space{}, record.propagatedMean[i], record.propagatedCov[i]},
            typename Joint::MatrixType{record.cross[i]}
        };
    };

    std::vector<Vector> mean(steps);
    std::vector<Matrix> cov(steps);
    Vector nextMean = record.latestMean;
    Matrix nextCov = record.latestCov;
    for (int k = steps - 1; k >= 0; --k)
    {
        auto const i = std::size_t(k);
        Matrix const gain = record.cross[i] * record.propagatedCov[i].completeOrthogonalDecomposition().pseudoInverse();
        mean[i] = record.filteredMean[i] + gain * (nextMean - record.propagatedMean[i]);
        cov[i] = record.filteredCov[i] + gain * (nextCov - record.propagatedCov[i]) * gain.transpose();
        nextMean = mean[i];
        nextCov = cov[i];
    }

    auto const latest = Params{Space{}, record.latestMean, record.latestCov};
    auto full = GaussianHistory<Space, Scalar>{};
    auto window = GaussianHistory<Space, Scalar>{Lag{3}};
    auto single = GaussianHistory<Space, Scalar>{Lag{1}};
    for (int k = 0; k < steps; ++k)
    {
        full.push(joint(k));
        window.push(joint(k));
        single.push(joint(k));
    }
    // Before smooth(), each step's smoothed Gaussian is its filtered one.
    for (auto const & step : window)
    {
        EXPECT_TRUE(step.smoothed.mean() == step.joint.filtered.mean());
        EXPECT_TRUE(step.smoothed.covarianceLower() == step.joint.filtered.covarianceLower());
    }
    full.smooth(latest);
    window.smooth(latest);
    single.smooth(latest);

    auto const expectStep = [&](auto const & step, int k) {
        expectNear(Vector{step.smoothed.mean()}, mean[std::size_t(k)], tolerance);
        Matrix const lower = step.smoothed.covarianceLower().template triangularView<Eigen::Lower>();
        Matrix const symmetric = lower.template selfadjointView<Eigen::Lower>();
        expectNear(symmetric, cov[std::size_t(k)], tolerance);
        EXPECT_TRUE(step.smoothed.mean().allFinite());
    };
    ASSERT_EQ(full.size(), steps);
    int k = 0;
    for (auto const & step : full)
    {
        expectStep(step, k++);
    }
    ASSERT_EQ(window.size(), 3);
    k = steps - 3;
    for (auto const & step : window)
    {
        expectStep(step, k++);
    }
    ASSERT_EQ(single.size(), 1);
    expectStep(single.front(), steps - 1);

    // A full window reuses its oldest node, and the step in it is its filtered Gaussian again.
    window.push(joint(0));
    EXPECT_TRUE(window.back().smoothed.mean() == window.back().joint.filtered.mean());
    EXPECT_TRUE(window.back().smoothed.covarianceLower() == window.back().joint.filtered.covarianceLower());
    single.push(joint(0));
    ASSERT_EQ(single.size(), 1);
    EXPECT_TRUE(single.front().smoothed.mean() == single.front().joint.filtered.mean());

    auto empty = GaussianHistory<Space, Scalar>{};
    empty.smooth(latest);
    EXPECT_TRUE(empty.empty());
}

}  // namespace EmrysTest::Smoothing
