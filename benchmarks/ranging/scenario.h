#pragma once

// The ranging geolocation problem of [benchmarks], shared by every implementation: a receiver moving at
// nearly constant velocity, or nearly constant acceleration, ranges to known, fixed anchors. This header holds the
// problem's parameters, its motion model's transition and process noise, and a simulator of the true trajectory and
// its measurements, in plain Eigen, so neither filter's code is involved in producing its own test data.
//
// The problem has three sizes, the ends of the range of a problem's size and one between them (docs/design/
// benchmarks.md, section 1): 2D with 2 anchors (a state of 4 and updates of 2 ranges), 3D with 6 (6 and 6), and 3D with
// 24 (6 and 24). Small, Middle, and Large name them, and every pair runs each. The motion of constant acceleration, a
// state of 9, is here for a larger state (#121), which no size uses yet.

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <random>
#include <vector>

namespace Ranging
{

/// How an implementation linearizes the range measurement: an analytic Jacobian or automatic
/// differentiation, the second axis of [benchmarks]'s 2×2 design.
enum class Jacobian
{
    Analytic,
    AutoDiff
};

/// How the plain-Eigen EKF factorizes the innovation covariance and solves for the gain: written
/// out as the library does it, without square roots, so that the pair measures the library's
/// overhead alone, or by Eigen's LLT and its solve(), as a user of Eigen writes it, so that the
/// pair measures what the library gives that user.
enum class Factorization
{
    WrittenOut,
    EigenLlt
};

/// Which Kalman filter an implementation runs: for the pairs against mherb/kalman, which has the
/// first four, the extended and the unscented, each in the covariance form or the square-root form;
/// and for the pair against KFCore, the extended filter in U-D form.
enum class FilterKind
{
    Ekf,
    Ukf,
    SqrtEkf,
    SqrtUkf,
    UdEkf
};

/// Whether \a kind keeps a square root of the covariance rather than the covariance.
[[nodiscard]] constexpr bool
isSqrt(FilterKind kind)
{
    return kind == FilterKind::SqrtEkf || kind == FilterKind::SqrtUkf;
}

/// Whether \a kind keeps the factors U and D of the covariance rather than the covariance.
[[nodiscard]] constexpr bool
isUd(FilterKind kind)
{
    return kind == FilterKind::UdEkf;
}

/// Whether \a kind linearizes by sigma points rather than by a Jacobian.
[[nodiscard]] constexpr bool
isUnscented(FilterKind kind)
{
    return kind == FilterKind::Ukf || kind == FilterKind::SqrtUkf;
}

/// How far the two implementations in \a Scalar may differ, relative to the size of the state and
/// of the covariance, for the difference to be rounding: 1e-9 in double, 1e-4 in float. Either is
/// far below a modeling difference, which is of order one.
template <typename Scalar>
inline constexpr double agreementTolerance = 1e-9;

template <>
inline constexpr double agreementTolerance<float> = 1e-4;

/// How far another library's filter may be from the estimate it is compared with and still be
/// timed, with a mark, as a less accurate filter of the same problem [benchmarks]: 0.2 of the size
/// of the state and of the covariance, under a modeling difference, which is of order one. The
/// largest seen is 0.07, the covariance of mherb/kalman's float EKF at the large size.
inline constexpr double disagreementBound = 0.2;

/// How the receiver moves: a chain of derivatives whose last is driven by white noise, position and velocity for
/// nearly constant velocity, and position, velocity, and acceleration for nearly constant acceleration.
enum class Motion
{
    ConstantVelocity,
    ConstantAcceleration
};

/// The number of blocks in the chain of \a M: 2 for constant velocity, 3 for constant acceleration.
template <Motion M>
inline constexpr int motionOrder = M == Motion::ConstantVelocity ? 2 : 3;

/// The problem in Dimension spatial dimensions with AnchorCount anchors, moving as M says: the anchors, the noise
/// levels, and the initial estimate. The state is position, then velocity, then, under constant acceleration,
/// acceleration, each a block of Dimension coordinates.
template <int Dimension, int AnchorCount, Motion M>
struct Scenario
{
    static constexpr int Order = motionOrder<M>;
    static constexpr int StateSize = Order * Dimension;
    using StateVector = Eigen::Matrix<double, StateSize, 1>;
    using StateMatrix = Eigen::Matrix<double, StateSize, StateSize>;
    using Anchors = Eigen::Matrix<double, Dimension, AnchorCount>;
    using Ranges = Eigen::Matrix<double, AnchorCount, 1>;
    /// A matrix over the state in \a Scalar, such as F or Q.
    template <typename Scalar>
    using Square = Eigen::Matrix<Scalar, StateSize, StateSize>;

    Anchors anchors;          ///< one anchor position per column, in meters
    double rangeStdDev;       ///< standard deviation of each range, in meters
    double noiseDensity;      ///< spectral density of the white noise on the last block: acceleration's, in m²/s³, or
                              ///< jerk's, in m²/s⁵
    double timeStep;          ///< time between measurements, in seconds
    StateVector initialMean;  ///< the true initial state's mean, and the filters' first estimate
    StateMatrix initialCov;   ///< its covariance
};

/// One of the problem's sizes: a dimension, an anchor count, and a motion, as a type for the lists of cases.
template <int Dimension_, int AnchorCount_, Motion M_>
struct ProblemSize
{
    static constexpr int Dimension = Dimension_;
    static constexpr int AnchorCount = AnchorCount_;
    static constexpr Motion M = M_;
};

/// The smallest of the three sizes, where the library's fixed cost per step weighs most.
using Small = ProblemSize<2, 2, Motion::ConstantVelocity>;

/// The size between the ends, near the geometric middle of the measurement counts.
using Middle = ProblemSize<3, 6, Motion::ConstantVelocity>;

/// The largest size, large in the measurement, where the arithmetic weighs most.
using Large = ProblemSize<3, 24, Motion::ConstantVelocity>;

/// The scenario of the size \a Problem.
template <typename Problem>
using ScenarioOf = Scenario<Problem::Dimension, Problem::AnchorCount, Problem::M>;

/// The anchors on a circle of radius 100 m around the origin; in 3D, alternately at heights 0 and 30 m, so that
/// height is observable from the ranges alone. More than two are spaced evenly. Two are at 135 and 225 degrees, on
/// the side away from which the receiver moves: spaced evenly they would be on a line through the origin, where the
/// receiver starts, and a range barely changes as the receiver crosses the line through its anchors. Away from that
/// line, two ranges leave the receiver's mirror image across it, which the prior rules out.
///
/// The receiver starts at the origin moving at 1 m/s on each axis, uncertain by 5 m in position and 1 m/s in
/// velocity, and under constant acceleration by 0.05 m/s² in acceleration. The white noise on the last block has
/// density 0.1 m²/s³ on acceleration, or 1e-4 m²/s⁵ on jerk, so that the receiver strays a similar distance either
/// way over a run.
template <int Dimension, int AnchorCount, Motion M>
[[nodiscard]] Scenario<Dimension, AnchorCount, M>
makeScenario()
{
    static_assert(Dimension == 2 || Dimension == 3, "the scenario is planar or spatial");
    static_assert(AnchorCount >= 2, "two ranges or more");
    using S = Scenario<Dimension, AnchorCount, M>;
    typename S::Anchors anchors = S::Anchors::Zero();
    for (int i = 0; i < AnchorCount; ++i)
    {
        double const angle =
            AnchorCount == 2 ? std::numbers::pi * (0.75 + 0.5 * i) : 2 * std::numbers::pi * i / AnchorCount;
        anchors(0, i) = 100 * std::cos(angle);
        anchors(1, i) = 100 * std::sin(angle);
        if constexpr (Dimension == 3)
        {
            anchors(2, i) = i % 2 == 0 ? 0.0 : 30.0;
        }
    }
    using Block = Eigen::Matrix<double, Dimension, 1>;
    typename S::StateVector mean = S::StateVector::Zero();
    mean.template segment<Dimension>(Dimension).setConstant(1.0);
    typename S::StateVector variances = S::StateVector::Zero();
    variances.template head<Dimension>() = Block::Constant(25.0);
    variances.template segment<Dimension>(Dimension) = Block::Constant(1.0);
    if constexpr (S::Order == 3)
    {
        variances.template tail<Dimension>() = Block::Constant(0.0025);
    }
    double const density = M == Motion::ConstantVelocity ? 0.1 : 1e-4;
    return S{anchors, 0.3, density, 0.1, mean, typename S::StateMatrix{variances.asDiagonal()}};
}

/// The scenario of the size \a Problem, as makeScenario() makes it.
template <typename Problem>
[[nodiscard]] ScenarioOf<Problem>
makeScenarioOf()
{
    return makeScenario<Problem::Dimension, Problem::AnchorCount, Problem::M>();
}

/// \a n factorial, for the coefficients of a chain of derivatives.
[[nodiscard]] constexpr int
factorial(int n)
{
    return n <= 1 ? 1 : n * factorial(n - 1);
}

/// dt^0 through dt^(N - 1) in \a Scalar, each the one before times dt, as EmrysFilter's Kinematic forms them, so that
/// the coefficients here are its own to the last bit.
template <std::size_t N, typename Scalar>
[[nodiscard]] std::array<Scalar, N>
powersOf(Scalar dt)
{
    auto result = std::array<Scalar, N>{};
    result[0] = Scalar(1);
    for (std::size_t k = 1; k < N; ++k)
    {
        result[k] = result[k - 1] * dt;
    }
    return result;
}

/// The transition F of \a scenario's chain of derivatives over its time step, in \a Scalar: block i of the state moves
/// by the sum over j >= i of dt^(j - i) / (j - i)! times block j, each block a multiple of the identity.
template <typename Scalar, int Dimension, int AnchorCount, Motion M>
[[nodiscard]] typename Scenario<Dimension, AnchorCount, M>::template Square<Scalar>
transitionOf(Scenario<Dimension, AnchorCount, M> const & scenario)
{
    using S = Scenario<Dimension, AnchorCount, M>;
    using Matrix = typename S::template Square<Scalar>;
    using Block = Eigen::Matrix<Scalar, Dimension, Dimension>;
    auto const dtPowers = powersOf<S::Order>(Scalar(scenario.timeStep));
    Matrix transition = Matrix::Zero();
    for (int i = 0; i < S::Order; ++i)
    {
        for (int j = i; j < S::Order; ++j)
        {
            Scalar const scale = dtPowers[std::size_t(j - i)] / Scalar(factorial(j - i));
            transition.template block<Dimension, Dimension>(i * Dimension, j * Dimension) = scale * Block::Identity();
        }
    }
    return transition;
}

/// The process noise Q of \a scenario over its time step, in \a Scalar: the exact discretization of white noise of
/// spectral density q on the last block of a chain of N blocks, whose block (i, j) is
/// q dt^k / (k (N - 1 - i)! (N - 1 - j)!) times the identity, with k = 2N - 1 - i - j, the continuous white noise
/// acceleration and jerk models of Bar-Shalom, Li, and Kirubarajan (2001), as EmrysFilter's Kinematic gives them.
template <typename Scalar, int Dimension, int AnchorCount, Motion M>
[[nodiscard]] typename Scenario<Dimension, AnchorCount, M>::template Square<Scalar>
processNoiseOf(Scenario<Dimension, AnchorCount, M> const & scenario)
{
    using S = Scenario<Dimension, AnchorCount, M>;
    using Matrix = typename S::template Square<Scalar>;
    using Block = Eigen::Matrix<Scalar, Dimension, Dimension>;
    constexpr int N = S::Order;
    auto const dtPowers = powersOf<2 * N>(Scalar(scenario.timeStep));
    Matrix noise = Matrix::Zero();
    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            int const k = 2 * N - 1 - i - j;
            Scalar const scale = dtPowers[std::size_t(k)] / Scalar(k * factorial(N - 1 - i) * factorial(N - 1 - j));
            noise.template block<Dimension, Dimension>(i * Dimension, j * Dimension) =
                scale * (Scalar(scenario.noiseDensity) * Block::Identity());
        }
    }
    return noise;
}

/// A simulated run: the true states and the ranges measured at each of them.
template <int Dimension, int AnchorCount, Motion M>
struct Trajectory
{
    using S = Scenario<Dimension, AnchorCount, M>;
    std::vector<typename S::StateVector> truth;  ///< the true state at each step
    std::vector<typename S::Ranges> ranges;      ///< the ranges measured at that state
};

/// A simulated run of the size \a Problem.
template <typename Problem>
using TrajectoryOf = Trajectory<Problem::Dimension, Problem::AnchorCount, Problem::M>;

/// The simulation of \a scenario one step at a time, from a true initial state drawn from its
/// initial estimate, with process noise drawn from the exact discretization of the white noise on
/// the last block (processNoiseOf()), so that a correct filter is consistent from the first step. It holds only
/// the current true state, so a target without a heap [embedded-builds] runs it as it goes;
/// simulate() records it.
template <int Dimension, int AnchorCount, Motion M>
class Simulator
{
public:

    using S = Scenario<Dimension, AnchorCount, M>;

    Simulator(S const & scenario, unsigned seed)
        : m_scenario{scenario}
        , m_engine{seed}
        , m_transition{transitionOf<double>(scenario)}
    {
        typename S::StateMatrix const processNoise = processNoiseOf<double>(scenario);
        m_processFactor = processNoise.llt().matrixL();
        typename S::StateMatrix const initialFactor = scenario.initialCov.llt().matrixL();
        m_truth = scenario.initialMean + initialFactor * draw();
    }

    /// Moves the true state one step and returns the ranges measured there.
    [[nodiscard]] typename S::Ranges
    step()
    {
        m_truth = (m_transition * m_truth + m_processFactor * draw()).eval();
        auto z = typename S::Ranges{};
        for (int i = 0; i < AnchorCount; ++i)
        {
            z(i) = (m_truth.template head<Dimension>() - m_scenario.anchors.col(i)).norm()
                 + m_scenario.rangeStdDev * m_normal(m_engine);
        }
        return z;
    }

    /// The true state after the last step.
    [[nodiscard]] typename S::StateVector const &
    truth() const
    {
        return m_truth;
    }

private:

    /// A standard normal draw for every coefficient of the state.
    [[nodiscard]] typename S::StateVector
    draw()
    {
        auto w = typename S::StateVector{};
        for (auto & coefficient : w)
        {
            coefficient = m_normal(m_engine);
        }
        return w;
    }

    S m_scenario;                               ///< the problem simulated
    std::mt19937 m_engine;                      ///< the noise's generator
    std::normal_distribution<double> m_normal;  ///< a standard normal
    typename S::StateMatrix m_transition;       ///< the transition over a step
    typename S::StateMatrix m_processFactor;    ///< a square root of the process noise
    typename S::StateVector m_truth;            ///< the true state
};

/// The simulation of the size \a Problem.
template <typename Problem>
using SimulatorOf = Simulator<Problem::Dimension, Problem::AnchorCount, Problem::M>;

/// Simulates \a steps steps of \a scenario as Simulator does, recording each true state and the
/// ranges measured at it.
template <int Dimension, int AnchorCount, Motion M>
[[nodiscard]] Trajectory<Dimension, AnchorCount, M>
simulate(Scenario<Dimension, AnchorCount, M> const & scenario, int steps, unsigned seed)
{
    auto simulator = Simulator<Dimension, AnchorCount, M>{scenario, seed};
    auto result = Trajectory<Dimension, AnchorCount, M>{};
    result.truth.reserve(std::size_t(steps));
    result.ranges.reserve(std::size_t(steps));
    for (int k = 0; k < steps; ++k)
    {
        result.ranges.push_back(simulator.step());
        result.truth.push_back(simulator.truth());
    }
    return result;
}

/// The ranges of \a run in \a Scalar, as a filter in that scalar receives them, converted before
/// any filter runs so that no conversion is timed.
template <typename Scalar, int Dimension, int AnchorCount, Motion M>
[[nodiscard]] std::vector<Eigen::Matrix<Scalar, AnchorCount, 1>>
rangesIn(Trajectory<Dimension, AnchorCount, M> const & run)
{
    auto result = std::vector<Eigen::Matrix<Scalar, AnchorCount, 1>>{};
    result.reserve(run.ranges.size());
    for (auto const & z : run.ranges)
    {
        result.push_back(z.template cast<Scalar>());
    }
    return result;
}

}  // namespace Ranging
