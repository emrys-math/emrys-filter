#pragma once

// The ranging problem of [benchmarks] for a Rao-Blackwellized particle filter: the anchors, motion, and simulator of
// ../particles/scenario.h, measured by a receiver whose clock is wrong, as a satellite navigation receiver's is. Every
// range is then too long by the clock's offset, in meters, which drifts. Given the receiver's position the ranges are
// linear in the offset, so the particles sample the receiver's motion, its position and velocity, and a Kalman filter
// keeps the clock, its offset and drift.
//
// The clock moves on its own, and so does the receiver: neither drives the other. That is what lets pf's
// Rao-Blackwellized filter run the problem, since its particles never see their Kalman filters. And the offset adds to
// every range alike wherever the receiver is, so every particle's Kalman filter has the same covariance, and one can
// serve them all (Covariance).

#include "../particles/scenario.h"

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <cstddef>
#include <random>
#include <utility>
#include <vector>

namespace RaoBlackwellized
{

/// The scenario of the size \a Problem (../ranging/scenario.h).
template <typename Problem>
using ScenarioOf = Particles::ScenarioOf<Problem>;

/// Whether the particles' Kalman filters share one covariance, computed once per step, or each has its own. On this
/// problem the two give the same estimate.
enum class Covariance
{
    Shared,
    PerParticle
};

/// The receiver's clock: its offset, in meters of range, then its drift, in m/s.
struct Clock
{
    using Vector = Eigen::Vector2d;
    using Matrix = Eigen::Matrix2d;

    Vector initialMean;   ///< the true initial clock's mean, and the filters' first estimate
    Matrix initialCov;    ///< its covariance
    double noiseDensity;  ///< spectral density of the white noise on the drift's rate, in m²/s³
};

/// The clock of the benchmark: uncertain by 10 m in its offset, more than the receiver is in its position, and by 1 m/s
/// in its drift, which wanders by 0.1 m/s in a second.
[[nodiscard]] inline Clock
makeClock()
{
    return Clock{Clock::Vector::Zero(), Clock::Matrix{Clock::Vector{100.0, 1.0}.asDiagonal()}, 0.01};
}

/// The clock's transition over \a dt: the offset integrates the drift.
[[nodiscard]] inline Clock::Matrix
clockTransition(double dt)
{
    return Clock::Matrix{{1.0, dt}, {0.0, 1.0}};
}

/// The noise that \a receiverClock gains over \a dt, the exact discretization of the white noise on the drift's rate.
[[nodiscard]] inline Clock::Matrix
clockNoise(Clock const & receiverClock, double dt)
{
    double const q = receiverClock.noiseDensity;
    return Clock::Matrix{{q * dt * dt * dt / 3, q * dt * dt / 2}, {q * dt * dt / 2, q * dt}};
}

/// A simulated run: the receiver's true motion, its true clock, and the ranges measured at each step, each too long by
/// the clock's offset.
template <typename Problem>
struct Run
{
    std::vector<typename ScenarioOf<Problem>::StateVector> motion;  ///< the true position and velocity
    std::vector<Clock::Vector> clock;                               ///< the true offset and drift
    std::vector<typename ScenarioOf<Problem>::Ranges> ranges;       ///< the ranges measured
};

/// Simulates \a steps steps of \a scenario with \a receiverClock: the receiver and its ranges as Ranging::simulate()
/// does with
/// \a seed, and the clock from a generator of its own.
template <typename Problem>
[[nodiscard]] Run<Problem>
simulate(ScenarioOf<Problem> const & scenario, Clock const & receiverClock, int steps, unsigned seed)
{
    auto trajectory = Ranging::simulate(scenario, steps, seed);
    auto run = Run<Problem>{std::move(trajectory.truth), {}, std::move(trajectory.ranges)};
    run.clock.reserve(run.ranges.size());

    auto engine = std::mt19937{seed + 1'000'000};
    auto normal = std::normal_distribution<double>{};
    auto const draw = [&] {
        double const first = normal(engine);
        double const second = normal(engine);
        return Clock::Vector{first, second};
    };
    Clock::Matrix const transition = clockTransition(scenario.timeStep);
    Clock::Matrix const noiseFactor = clockNoise(receiverClock, scenario.timeStep).llt().matrixL();
    Clock::Matrix const initialFactor = receiverClock.initialCov.llt().matrixL();
    Clock::Vector truth = receiverClock.initialMean + initialFactor * draw();
    for (auto & z : run.ranges)
    {
        truth = (transition * truth + noiseFactor * draw()).eval();
        z.array() += truth(0);
        run.clock.push_back(truth);
    }
    return run;
}

}  // namespace RaoBlackwellized
