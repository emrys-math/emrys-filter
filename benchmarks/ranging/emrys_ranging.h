#pragma once

// The ranging problem solved with EmrysFilter: an extended Kalman filter over a tagged state of position, velocity,
// and, under constant acceleration, acceleration, with the library's kinematic process model and one measurement of
// every anchor's range per step, in double or in float, given the ranges' noise by its variances, as a user gives a
// diagonal noise. Compare eigen_ranging.h, the same filter written from scratch.

#include "scenario.h"

#include <cstdlib>
#include <type_traits>

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

namespace Ranging
{

/// The state's blocks, named so that models and measurements address them by tag rather than by
/// index.
template <int Dimension>
struct Position : Emrys::Linear<Dimension>
{};

template <int Dimension>
struct Velocity : Emrys::Linear<Dimension>
{};

template <int Dimension>
struct Acceleration : Emrys::Linear<Dimension>
{};

/// The state of the problem of size \a Problem: position and velocity, and acceleration under constant
/// acceleration.
template <typename Problem>
using StateOf = std::conditional_t<
    Problem::M == Motion::ConstantVelocity,
    Emrys::Composite<Position<Problem::Dimension>, Velocity<Problem::Dimension>>,
    Emrys::Composite<Position<Problem::Dimension>, Velocity<Problem::Dimension>, Acceleration<Problem::Dimension>>>;

/// The process model of the problem of size \a Problem in \a Scalar: the library's constant-velocity or
/// constant-acceleration model, as the scenario's motion says.
template <typename Problem, typename Scalar>
using MotionModelOf = std::conditional_t<
    Problem::M == Motion::ConstantVelocity,
    Emrys::ConstantVelocity<Position<Problem::Dimension>, Velocity<Problem::Dimension>, Scalar>,
    Emrys::ConstantAcceleration<
        Position<Problem::Dimension>,
        Velocity<Problem::Dimension>,
        Acceleration<Problem::Dimension>,
        Scalar>>;

/// The ranges' independent noise, by its variances, which the library keeps diagonal, so that it
/// adds the noise on the diagonal alone and neither factorizes it nor decorrelates the ranges by it
/// (decisions.md [diagonal-noise]).
template <int AnchorCount, typename Scalar>
using RangeVariances = Eigen::DiagonalMatrix<Scalar, AnchorCount>;

/// The ranges' noise of \a scenario in \a Scalar, by its variances.
template <typename Scalar, int Dimension, int AnchorCount, Motion M>
[[nodiscard]] RangeVariances<AnchorCount, Scalar>
rangeVariances(Scenario<Dimension, AnchorCount, M> const & scenario)
{
    return RangeVariances<AnchorCount, Scalar>{
        Eigen::Matrix<Scalar, AnchorCount, 1>::Constant(Scalar(scenario.rangeStdDev * scenario.rangeStdDev))
    };
}

/// The ranging EKF with EmrysFilter at the size \a Problem in \a Scalar, linearizing the ranges as \a Kind says and
/// given their noise by its variances.
template <typename Problem, Jacobian Kind, typename Scalar = double>
class EmrysRanging
{
public:

    static constexpr int Dimension = Problem::Dimension;
    static constexpr int AnchorCount = Problem::AnchorCount;
    using ScenarioType = ScenarioOf<Problem>;
    using State = StateOf<Problem>;
    using Ranges = Eigen::Matrix<Scalar, AnchorCount, 1>;

    explicit EmrysRanging(ScenarioType const & scenario)
        : m_anchors{scenario.anchors.template cast<Scalar>()}
        , m_rangeNoise{rangeVariances<Scalar>(scenario)}
        , m_filter{
              StepModel{Model{Scalar(scenario.noiseDensity)}, State{}, Scalar(scenario.timeStep)},
              Emrys::GaussianParams<State, Scalar>{
                  State{},
                  StateVector{scenario.initialMean.template cast<Scalar>()},
                  StateMatrix{scenario.initialCov.template cast<Scalar>()}
              }
          }
    {}

    /// Moves the estimate forward by the scenario's time step. The kinematic model is affine, so
    /// the fixed-step model holds its transition F and noise Q from construction, and the
    /// propagation is F P F^T + Q without linearizing.
    void
    propagate()
    {
        m_filter.propagate();
    }

    /// Conditions the estimate on the ranges \a z, one per anchor, and stops the program if the
    /// innovation covariance is not positive definite.
    void
    update(Ranges const & z)
    {
        // The ranges h(p), generic in their scalar so that they can be differentiated. They read
        // only the position block, so only position is differentiated.
        auto const ranges = [&]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            Eigen::Matrix<T, Dimension, 1> const p = Emrys::block<Position<Dimension>>(inSpace, x);
            Eigen::Matrix<T, AnchorCount, 1> r =
                (m_anchors.template cast<T>().colwise() - p).colwise().norm().transpose();
            return r;
        };
        if constexpr (Kind == Jacobian::Analytic)
        {
            // The ranges with their Jacobian, computed together: each row is the unit direction from
            // its anchor to p.
            auto const withJacobian =
                [&](auto const & inSpace, auto const &, Eigen::Matrix<Scalar, Dimension, 1> const & x, auto & output) {
                    Eigen::Matrix<Scalar, Dimension, 1> const p = Emrys::block<Position<Dimension>>(inSpace, x);
                    Eigen::Matrix<Scalar, Dimension, AnchorCount> const toAnchor = m_anchors.colwise() - p;
                    Ranges const distances = toAnchor.colwise().norm().transpose();
                    Emrys::value(output) = distances;
                    if (Emrys::wantsJacobians(output))
                    {
                        Emrys::jacobian(output) =
                            (-(toAnchor.array().rowwise() / distances.transpose().array())).matrix().transpose();
                    }
                };
            if (!m_filter.update(
                    Emrys::observe(Emrys::methods::linearized(), model(withJacobian, Emrys::writesJacobians()), z)
                ))
            {
                std::abort();
            }
        }
        else if (!m_filter.update(Emrys::observe(Emrys::methods::linearized(), model(ranges), z)))
        {
            std::abort();
        }
    }

    /// The current estimate, position, velocity, then any acceleration.
    [[nodiscard]] Emrys::GaussianParams<State, Scalar> const &
    state() const
    {
        return m_filter.state();
    }

private:

    using StateVector = Eigen::Matrix<Scalar, ScenarioType::StateSize, 1>;
    using StateMatrix = Eigen::Matrix<Scalar, ScenarioType::StateSize, ScenarioType::StateSize>;
    using Model = MotionModelOf<Problem, Scalar>;
    using StepModel = Emrys::FixedStepModel<
        State,
        Model,
        Emrys::methods::Linearized,
        Scalar,
        Emrys::StepCaches::Noise | Emrys::StepCaches::Transition>;
    using Filter = Emrys::KalmanFilter<Emrys::Gaussian<State, Scalar>, StepModel>;

    /// The measurement model of the position by the function \a function, with \a calls, how it is
    /// called, such as writesJacobians(). The model copies the variances, one per anchor. Variances
    /// alone name no space, so the model names its output space.
    template <typename Function, typename... Calls>
    [[nodiscard]] auto
    model(Function const & function, Calls const &... calls) const
    {
        return Emrys::measurementModel(
            function,
            calls...,
            Emrys::reads(Emrys::path<Position<Dimension>>),
            Emrys::outputSpace(Emrys::Linear<AnchorCount>{}),
            Emrys::additiveNoise(m_rangeNoise)
        );
    }

    Eigen::Matrix<Scalar, Dimension, AnchorCount> m_anchors;  ///< one anchor per column
    RangeVariances<AnchorCount, Scalar> m_rangeNoise;         ///< independent noise on each range
    Filter m_filter;                                          ///< the filter
};

}  // namespace Ranging
