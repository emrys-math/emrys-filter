#pragma once

// The ranging problem solved with EmrysFilter: an extended Kalman filter over a tagged
// position-velocity state, with a constant-velocity process model and one measurement of every
// anchor's range per step, in double or in float, given the ranges' noise by its variances, as a
// user gives a diagonal noise, or as a dense covariance. Compare eigen_ranging.h, the same filter
// written from scratch.

#include "scenario.h"

#include <cstdlib>
#include <functional>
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

/// The ranges' independent noise as \a Noise gives it: a zero-mean dense Gaussian, or the diagonal
/// matrix of its variances.
template <RangeNoise Noise, int AnchorCount, typename Scalar>
using RangeNoiseOf = std::conditional_t<
    Noise == RangeNoise::Variances,
    Eigen::DiagonalMatrix<Scalar, AnchorCount>,
    Emrys::GaussianParams<Emrys::Linear<AnchorCount>, Scalar>>;

/// The ranges' noise of \a scenario in \a Scalar, given as \a Noise says.
template <RangeNoise Noise, typename Scalar, int Dimension, int AnchorCount>
[[nodiscard]] RangeNoiseOf<Noise, AnchorCount, Scalar>
makeRangeNoise(Scenario<Dimension, AnchorCount> const & scenario)
{
    using Ranges = Eigen::Matrix<Scalar, AnchorCount, 1>;
    using RangeMatrix = Eigen::Matrix<Scalar, AnchorCount, AnchorCount>;
    auto const variance = Scalar(scenario.rangeStdDev * scenario.rangeStdDev);
    if constexpr (Noise == RangeNoise::Variances)
    {
        return RangeNoiseOf<Noise, AnchorCount, Scalar>{Ranges::Constant(variance)};
    }
    else
    {
        return RangeNoiseOf<Noise, AnchorCount, Scalar>{
            Ranges::Zero(),
            RangeMatrix{variance * RangeMatrix::Identity()}
        };
    }
}

/// The ranging EKF with EmrysFilter in \a Scalar, linearizing the ranges as \a Kind says and given
/// their noise as \a Noise says.
template <
    int Dimension,
    int AnchorCount,
    Jacobian Kind,
    typename Scalar = double,
    RangeNoise Noise = RangeNoise::Variances>
class EmrysRanging
{
public:

    using ScenarioType = Scenario<Dimension, AnchorCount>;
    using State = Emrys::Composite<Position<Dimension>, Velocity<Dimension>>;
    using Ranges = Eigen::Matrix<Scalar, AnchorCount, 1>;

    explicit EmrysRanging(ScenarioType const & scenario)
        : m_anchors{scenario.anchors.template cast<Scalar>()}
        , m_rangeNoise{makeRangeNoise<Noise, Scalar>(scenario)}
        , m_filter{
              StepModel{Model{Scalar(scenario.accelDensity)}, State{}, Scalar(scenario.timeStep)},
              Emrys::GaussianParams<State, Scalar>{
                  State{},
                  StateVector{scenario.initialMean.template cast<Scalar>()},
                  StateMatrix{scenario.initialCov.template cast<Scalar>()}
              }
          }
    {}

    /// Moves the estimate forward by the scenario's time step. The constant-velocity block is
    /// affine, so the fixed-step model holds its transition F and noise Q from construction, and
    /// the propagation is F P F^T + Q without linearizing.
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

    /// The current estimate, position then velocity.
    [[nodiscard]] Emrys::GaussianParams<State, Scalar> const &
    state() const
    {
        return m_filter.state();
    }

private:

    using StateVector = Eigen::Matrix<Scalar, ScenarioType::StateSize, 1>;
    using StateMatrix = Eigen::Matrix<Scalar, ScenarioType::StateSize, ScenarioType::StateSize>;
    using Model = Emrys::ConstantVelocity<Position<Dimension>, Velocity<Dimension>, Scalar>;
    using StepModel = Emrys::FixedStepModel<
        State,
        Model,
        Emrys::methods::Linearized,
        Scalar,
        Emrys::StepCaches::Noise | Emrys::StepCaches::Transition>;
    using Filter = Emrys::KalmanFilter<Emrys::Gaussian<State, Scalar>, StepModel>;

    /// The measurement model of the position by the function \a function, with \a calls, how it is
    /// called, such as writesJacobians(). The noise outlives the model, so the model refers to a
    /// dense one rather than copying its covariance; it copies variances, one per anchor. Variances
    /// alone name no space, so the model given them names its output space.
    template <typename Function, typename... Calls>
    [[nodiscard]] auto
    model(Function const & function, Calls const &... calls) const
    {
        if constexpr (Noise == RangeNoise::Variances)
        {
            return Emrys::measurementModel(
                function,
                calls...,
                Emrys::reads(Emrys::path<Position<Dimension>>),
                Emrys::outputSpace(Emrys::Linear<AnchorCount>{}),
                Emrys::additiveNoise(std::cref(m_rangeNoise))
            );
        }
        else
        {
            return Emrys::measurementModel(
                function,
                calls...,
                Emrys::reads(Emrys::path<Position<Dimension>>),
                Emrys::additiveNoise(std::cref(m_rangeNoise))
            );
        }
    }

    Eigen::Matrix<Scalar, Dimension, AnchorCount> m_anchors;  ///< one anchor per column
    RangeNoiseOf<Noise, AnchorCount, Scalar> m_rangeNoise;    ///< independent noise on each range
    Filter m_filter;                                          ///< the filter
};

}  // namespace Ranging
