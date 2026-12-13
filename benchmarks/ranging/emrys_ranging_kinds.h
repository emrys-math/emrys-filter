#pragma once

// The ranging problem solved with EmrysFilter by each of the four filters mherb/kalman has, so
// that mherb_ranging.h has a counterpart for each: the extended and the unscented Kalman filter,
// each over a covariance (KalmanFilter) or a square root of it (SqrtKalmanFilter); and by the
// extended filter over the factors U and D of the covariance (UdKalmanFilter), the counterpart of
// kfcore_ranging.h. The propagation
// is the fixed-step constant-velocity model of emrys_ranging.h in every kind, which is exact for
// this linear model as sigma points through it are. The extended kinds update by the ranges'
// analytic Jacobian over the position, as emrys_ranging.h does. The unscented kinds update by
// methods::unscented() at alpha = 1, beta = 2, kappa = 0, the defaults of both libraries, with a
// measurement model that reads the whole state, so that the sigma points spread over the whole
// state as mherb/kalman's do; one that read only the position would spread fewer points with
// other weights. Each is given the ranges' noise by its variances or as a dense covariance, as
// emrys_ranging.h is. Compare mherb_ranging.h.

#include "emrys_ranging.h"
#include "scenario.h"

#include <cstdlib>
#include <functional>
#include <type_traits>

#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

namespace Ranging
{

/// The ranging filter \a Kind with EmrysFilter in \a Scalar, given the ranges' noise as \a Noise
/// says.
template <
    int Dimension,
    int AnchorCount,
    FilterKind Kind,
    typename Scalar = double,
    RangeNoise Noise = RangeNoise::Variances>
class EmrysRangingKind
{
public:

    using ScenarioType = Scenario<Dimension, AnchorCount>;
    using State = Emrys::Composite<Position<Dimension>, Velocity<Dimension>>;
    using Ranges = Eigen::Matrix<Scalar, AnchorCount, 1>;
    using StateVector = Eigen::Matrix<Scalar, ScenarioType::StateSize, 1>;
    using StateMatrix = Eigen::Matrix<Scalar, ScenarioType::StateSize, ScenarioType::StateSize>;

    explicit EmrysRangingKind(ScenarioType const & scenario)
        : m_anchors{scenario.anchors.template cast<Scalar>()}
        , m_rangeNoise{makeRangeNoise<Noise, Scalar>(scenario)}
        , m_filter{makeFilter(scenario)}
    {}

    /// Moves the estimate forward by the scenario's time step. The square-root and U-D filters'
    /// propagation fails only for sigma points with a negative center weight, which a linearized
    /// propagation has none of, so a failure stops the program.
    void
    propagate()
    {
        if (!tryPropagate())
        {
            std::abort();
        }
    }

    /// Conditions the estimate on the ranges \a z, one per anchor, and stops the program if the
    /// update fails.
    void
    update(Ranges const & z)
    {
        if (!tryUpdate(z))
        {
            std::abort();
        }
    }

    /// propagate(), which returns whether the propagation was made, for a run that reports a
    /// failure rather than stopping at it.
    [[nodiscard]] bool
    tryPropagate()
    {
        if constexpr (KeepsFactors)
        {
            return m_filter.propagate().has_value();
        }
        else
        {
            m_filter.propagate();
            return true;
        }
    }

    /// update(), which returns whether the update was made: an update fails, with the estimate
    /// unchanged, when the innovation covariance has no factorization.
    [[nodiscard]] bool
    tryUpdate(Ranges const & z)
    {
        if constexpr (isUnscented(Kind))
        {
            // The ranges h(x) of the whole state, which only the position enters.
            auto const ranges = [&](auto const & inSpace, auto const &, StateVector const & x) {
                Eigen::Matrix<Scalar, Dimension, 1> const p = Emrys::block<Position<Dimension>>(inSpace, x);
                Ranges r = (m_anchors.colwise() - p).colwise().norm().transpose();
                return r;
            };
            auto const noise = Emrys::additiveNoise(std::cref(m_rangeNoise));
            if constexpr (Noise == RangeNoise::Variances)
            {
                // Variances alone name no space, so the model names its output space rather than
                // have the library find it by calling the function with a double state, which this
                // function, in Scalar alone, doesn't take.
                auto const model =
                    Emrys::measurementModel(ranges, Emrys::outputSpace(Emrys::Linear<AnchorCount>{}), noise);
                return m_filter.update(Emrys::observe(Emrys::methods::unscented(), model, z)).has_value();
            }
            else
            {
                auto const model = Emrys::measurementModel(ranges, noise);
                return m_filter.update(Emrys::observe(Emrys::methods::unscented(), model, z)).has_value();
            }
        }
        else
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
            auto const reads = Emrys::reads(Emrys::path<Position<Dimension>>);
            auto const noise = Emrys::additiveNoise(std::cref(m_rangeNoise));
            if constexpr (Noise == RangeNoise::Variances)
            {
                // Variances alone name no space, so the model names its output space.
                auto const model = Emrys::measurementModel(
                    withJacobian,
                    Emrys::writesJacobians(),
                    reads,
                    Emrys::outputSpace(Emrys::Linear<AnchorCount>{}),
                    noise
                );
                return m_filter.update(Emrys::observe(Emrys::methods::linearized(), model, z)).has_value();
            }
            else
            {
                auto const model = Emrys::measurementModel(withJacobian, Emrys::writesJacobians(), reads, noise);
                return m_filter.update(Emrys::observe(Emrys::methods::linearized(), model, z)).has_value();
            }
        }
    }

    /// The current mean, position then velocity.
    [[nodiscard]] StateVector const &
    mean() const
    {
        return m_filter.state().mean();
    }

    /// The current covariance, whose lower triangle the library guarantees; formed from the root in
    /// the square-root kinds and from the factors in the U-D kind.
    [[nodiscard]] StateMatrix
    covarianceLower() const
    {
        if constexpr (KeepsFactors)
        {
            return m_filter.state().covariance().value();
        }
        else
        {
            return m_filter.state().covarianceLower();
        }
    }

private:

    /// Whether the filter keeps a root or factors of the covariance, and its steps return a result.
    static constexpr bool KeepsFactors = isSqrt(Kind) || isUd(Kind);

    using Model = Emrys::ConstantVelocity<Position<Dimension>, Velocity<Dimension>, Scalar>;
    // Each form reads the noise and the transition, and the square-root and U-D forms the factor of the noise.
    using StepModel = Emrys::FixedStepModel<
        State,
        Model,
        Emrys::methods::Linearized,
        Scalar,
        Emrys::StepCaches::Noise | Emrys::StepCaches::Transition
            | (KeepsFactors ? Emrys::StepCaches::NoiseRoot : Emrys::StepCaches::None)>;
    using Filter = std::conditional_t<
        isSqrt(Kind),
        Emrys::SqrtKalmanFilter<State, StepModel, Emrys::methods::Linearized, Scalar>,
        std::conditional_t<
            isUd(Kind),
            Emrys::UdKalmanFilter<State, StepModel, Emrys::methods::Linearized, Scalar>,
            Emrys::KalmanFilter<Emrys::Gaussian<State, Scalar>, StepModel>>>;

    /// The filter at the scenario's initial estimate, in the form \a Kind keeps.
    [[nodiscard]] static Filter
    makeFilter(ScenarioType const & scenario)
    {
        auto step = StepModel{Model{Scalar(scenario.accelDensity)}, State{}, Scalar(scenario.timeStep)};
        auto initial = Emrys::GaussianParams<State, Scalar>{
            State{},
            StateVector{scenario.initialMean.template cast<Scalar>()},
            StateMatrix{scenario.initialCov.template cast<Scalar>()}
        };
        if constexpr (isSqrt(Kind))
        {
            // The initial covariance is diagonal and positive, so its root exists.
            return Filter{std::move(step), Emrys::toSqrt(initial).value()};
        }
        else if constexpr (isUd(Kind))
        {
            // The initial covariance is diagonal and positive, so its factors exist.
            return Filter{std::move(step), Emrys::toUd(initial).value()};
        }
        else
        {
            return Filter{std::move(step), std::move(initial)};
        }
    }

    Eigen::Matrix<Scalar, Dimension, AnchorCount> m_anchors;  ///< one anchor per column
    RangeNoiseOf<Noise, AnchorCount, Scalar> m_rangeNoise;    ///< independent noise on each range
    Filter m_filter;                                          ///< the filter
};

}  // namespace Ranging
