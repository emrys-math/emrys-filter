#pragma once

// The ranging problem with a clock solved with EmrysFilter's RbParticleFilter: particles over the receiver's motion,
// each with a Gaussian over its clock, one covariance for them all or one each. The receiver and its clock are two
// constant-velocity models side by side, and the ranges read the position and the clock's offset and give their
// Jacobians. Compare eigen_clock.h, the same filter written from scratch.

#include "scenario.h"

#include <cstdlib>
#include <random>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

namespace RaoBlackwellized
{

template <int Dimension>
struct Position : Emrys::Linear<Dimension>
{};

template <int Dimension>
struct Velocity : Emrys::Linear<Dimension>
{};

/// What the particles sample.
template <int Dimension>
struct Receiver : Emrys::Composite<Position<Dimension>, Velocity<Dimension>>
{};

/// The clock's offset, in meters.
struct Offset : Emrys::Linear<1>
{};

/// The clock's drift, in m/s.
struct Drift : Emrys::Linear<1>
{};

/// What each particle's Gaussian is over.
struct ReceiverClock : Emrys::Composite<Offset, Drift>
{};

template <int Dimension>
using State = Emrys::Composite<Receiver<Dimension>, ReceiverClock>;

/// The filter on \a scenario and \a receiverClock starting from the particles \a initial, one per column, each with the
/// clock's initial estimate, with room for them so that the steps allocate nothing.
template <typename Problem, Covariance C>
[[nodiscard]] auto
makeEmrysFilter(
    ScenarioOf<Problem> const & scenario,
    Clock const & receiverClock,
    Eigen::Matrix<double, ScenarioOf<Problem>::StateSize, Eigen::Dynamic> const & initial
)
{
    constexpr int Dimension = Problem::Dimension;
    using Form = std::conditional_t<C == Covariance::Shared, Emrys::SharedCovariance, Emrys::PerPointCovariance>;
    using StateParams = Emrys::ParticleGaussianParams<State<Dimension>, Receiver<Dimension>, Form>;
    using Rest = typename StateParams::RestSpace;

    // The step is fixed, so the model holds its transition and noise from construction.
    auto motion = Emrys::FixedStepModel{
        Emrys::blockwise(
            Emrys::ConstantVelocity<Position<Dimension>, Velocity<Dimension>>{scenario.noiseDensity},
            Emrys::ConstantVelocity<Offset, Drift>{receiverClock.noiseDensity}
        ),
        State<Dimension>{},
        scenario.timeStep,
        Emrys::stepCaches<Emrys::StepCaches::Noise | Emrys::StepCaches::Transition>
    };
    auto state = StateParams{
        State<Dimension>{},
        Emrys::ParticleSet<Receiver<Dimension>>{Receiver<Dimension>{}, initial},
        Emrys::GaussianParams<Rest>{Rest{}, receiverClock.initialMean, receiverClock.initialCov}
    };
    state.setCapacity(initial.cols());
    return Emrys::RbParticleFilter{std::move(motion), std::move(state)};
}

/// The Rao-Blackwellized filter with EmrysFilter at the size \a Problem, with the clocks' covariance as \a C says,
/// resampled at every step, as pf resamples.
template <typename Problem, Covariance C>
class EmrysClockFilter
{
public:

    static constexpr int Dimension = Problem::Dimension;
    static constexpr int AnchorCount = Problem::AnchorCount;
    using ScenarioType = ScenarioOf<Problem>;
    using StateVector = typename ScenarioType::StateVector;
    using Ranges = typename ScenarioType::Ranges;
    using States = Eigen::Matrix<double, ScenarioType::StateSize, Eigen::Dynamic>;

    /// See EigenClockFilter's constructor.
    EmrysClockFilter(
        ScenarioType const & scenario,
        Clock const & receiverClock,
        States const & initial,
        unsigned noiseSeed,
        unsigned resamplingSeed
    )
        : m_anchors{scenario.anchors}
        , m_rangeNoise{scenario.rangeStdDev * scenario.rangeStdDev}
        , m_filter{makeEmrysFilter<Problem, C>(scenario, receiverClock, initial)}
        , m_rng{noiseSeed}
        , m_resamplingRng{resamplingSeed}
    {}

    /// Moves every particle and its clock by the scenario's time step.
    void
    propagate()
    {
        m_filter.propagate(m_rng);
    }

    /// Weights every particle by the ranges \a z, one per anchor, and conditions its clock on them. Stops the program
    /// if the update fails.
    void
    update(Ranges const & z)
    {
        // Each range is the distance to its anchor and the clock's offset, with a derivative in the position of the
        // unit direction from the anchor, and in the offset of 1.
        auto const ranges = [&](auto const & inSpace, auto const &, auto const & x, auto & output) {
            Eigen::Matrix<double, Dimension, 1> const p = Emrys::block<Position<Dimension>>(inSpace, x);
            Eigen::Matrix<double, Dimension, AnchorCount> const toAnchor = m_anchors.colwise() - p;
            Ranges const distances = toAnchor.colwise().norm().transpose();
            Emrys::value(output) = (distances.array() + Emrys::block<Offset>(inSpace, x)(0)).matrix();
            if (Emrys::wantsJacobian<Position<Dimension>>(output))
            {
                Emrys::jacobian<Position<Dimension>>(output) =
                    (-(toAnchor.array().rowwise() / distances.transpose().array())).matrix().transpose();
            }
            if (Emrys::wantsJacobian<Offset>(output))
            {
                Emrys::jacobian<Offset>(output) = Ranges::Ones();
            }
        };
        auto const model = Emrys::measurementModel(
            ranges,
            Emrys::writesJacobians(),
            Emrys::reads(Emrys::path<Position<Dimension>>, Emrys::path<Offset>),
            Emrys::outputSpace(Emrys::Linear<AnchorCount>{}),
            Emrys::additiveNoise(m_rangeNoise)
        );
        if (!m_filter.update(Emrys::observe(Emrys::methods::linearized(), model, z), m_result) || !m_result.accepted)
        {
            std::abort();
        }
    }

    /// Resamples systematically, whatever the effective sample size.
    void
    resample()
    {
        static_cast<void>(Emrys::upkeep::resample(m_resamplingRng)(m_filter.state()));
    }

    /// One step: propagate(), update() by the ranges \a z, and resample().
    void
    step(Ranges const & z)
    {
        propagate();
        update(z);
        resample();
    }

    /// The current particles and their clocks.
    [[nodiscard]] auto const &
    state() const
    {
        return m_filter.state();
    }

    /// Particle \a i's position and velocity.
    [[nodiscard]] StateVector
    particle(Eigen::Index i) const
    {
        return state().particle(i);
    }

    /// The mean of particle \a i's clock.
    [[nodiscard]] Clock::Vector
    clock(Eigen::Index i) const
    {
        return state().conditional(i).mean();
    }

    /// The covariance of particle \a i's clock.
    [[nodiscard]] Clock::Matrix
    clockCovariance(Eigen::Index i) const
    {
        return state().conditional(i).covarianceLower().template selfadjointView<Eigen::Lower>();
    }

    /// Particle \a i's log weight.
    [[nodiscard]] double
    logWeight(Eigen::Index i) const
    {
        return state().logWeight(i);
    }

    /// The log-likelihood of the last ranges given those before them.
    [[nodiscard]] double
    logLikelihood() const
    {
        return m_result.logLikelihood();
    }

private:

    using Filter = decltype(makeEmrysFilter<Problem, C>(
        std::declval<ScenarioType const &>(),
        std::declval<Clock const &>(),
        std::declval<States const &>()
    ));

    typename ScenarioType::Anchors m_anchors;        ///< one anchor per column
    Emrys::Variance<double> m_rangeNoise;            ///< independent noise on each range
    Filter m_filter;                                 ///< the filter
    Emrys::RbParticleFilterUpdate<double> m_result;  ///< the last update's, kept so that its storage is reused
    std::mt19937_64 m_rng;                           ///< draws the noise
    std::mt19937 m_resamplingRng;                    ///< draws the resampling offsets
};

}  // namespace RaoBlackwellized
