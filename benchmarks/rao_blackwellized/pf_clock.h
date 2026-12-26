#pragma once

// The ranging problem with a clock solved with pf (tbrown122387/pf), by the Rao-Blackwellized filter a user of it
// writes: a class that derives from its rbpf_kalman, supplies the receiver's motion as virtual functions, and updates
// each particle's Kalman filter with matrices of its own.
//
// Its Kalman filter doesn't compile for more than one measurement, as it stores the innovation's quadratic form, a
// scalar, as a matrix of the measurement's size (#216). updatePfPosterior() below is its update with that one type
// corrected, which the pair puts in its place at the sizes it runs. The rest is pf's, computed as pf computes it.
//
// Three things are chosen here, each as it favors pf.
//
// - rbpf_kalman draws the particles from a proposal and weights them by the motion's density over the proposal's. The
//   proposal is the motion itself, which makes it the bootstrap filter, so the two densities cancel, and both functions
//   return 0. pf's own bootstrap form, rbpf_kalman_bs, calls functions that it does not declare (#204).
// - pf supplies one resampler for these filters, a multinomial one, whose draws no other filter here could match. The
//   resampler is a template parameter, so this pair gives it a systematic one, written as the hand-written filters'.
// - Its scratch is in the resampler, where pf's own resamplers put theirs on the stack, which 1,000,000 particles
//   would overflow.
//
// pf keeps a filter's particles, their Kalman filters, and its resampler private, and builds the resampler by its
// default constructor. So the resampler takes its seed as a template argument, and the agreement test reads the
// particles as pf passes them to updateKalman() (RecordingPfClockFilter).

#include "../particles/eigen_particles.h"
#include "scenario.h"

#include <pf/cf_filters.h>
#include <pf/rbpf.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/LU>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <random>

namespace RaoBlackwellized
{

/// The update of pf's Kalman filter by the measurement \a y, line for line, but for the type of the quadratic form:
/// from the prediction \a predMean and \a predVar to the estimate \a filtMean and \a filtVar and the log-likelihood \a
/// logLikelihood.
template <int StateSize, int MeasurementSize, int InputSize>
void
updatePfPosterior(
    Eigen::Matrix<double, MeasurementSize, 1> const & y,
    Eigen::Matrix<double, MeasurementSize, StateSize> const & jacobian,
    Eigen::Matrix<double, MeasurementSize, InputSize> const & inputJacobian,
    Eigen::Matrix<double, InputSize, 1> const & input,
    Eigen::Matrix<double, MeasurementSize, MeasurementSize> const & noiseRoot,
    Eigen::Matrix<double, StateSize, 1> const & predMean,
    Eigen::Matrix<double, StateSize, StateSize> const & predVar,
    Eigen::Matrix<double, StateSize, 1> & filtMean,
    Eigen::Matrix<double, StateSize, StateSize> & filtVar,
    double & logLikelihood
)
{
    using MeasurementVector = Eigen::Matrix<double, MeasurementSize, 1>;
    using MeasurementMatrix = Eigen::Matrix<double, MeasurementSize, MeasurementSize>;

    MeasurementMatrix const R = noiseRoot.transpose() * noiseRoot;
    MeasurementMatrix const S = jacobian * predVar * jacobian.transpose() + R;
    MeasurementMatrix const symmetricS = (S.transpose() + S) / 2.0;
    MeasurementMatrix const inverseS = symmetricS.inverse();
    Eigen::Matrix<double, StateSize, MeasurementSize> const K = predVar * jacobian.transpose() * inverseS;
    MeasurementVector const predicted = jacobian * predMean + inputJacobian * input;
    MeasurementVector const innovation = y - predicted;
    filtMean = predMean + K * innovation;
    filtVar = predVar - K * jacobian * predVar;

    Eigen::Matrix<double, 1, 1> const quadraticForm = innovation.transpose() * inverseS * innovation;
    MeasurementMatrix const root(S.llt().matrixL());
    double const logDet = 2.0 * root.diagonal().array().log().sum();
    logLikelihood =
        -0.5 * double(MeasurementSize) * std::log(2.0 * std::numbers::pi) - 0.5 * logDet - 0.5 * quadraticForm(0, 0);
}

}  // namespace RaoBlackwellized

namespace pf::filters
{

/// updatePfPosterior() in place of pf's update by 6 ranges, which doesn't compile.
template <>
inline void
kalman<2, 6, 0, double>::updatePosterior(
    osv const & yt,
    obsStateSizeMat const & obsMat,
    oiMat const & obsInptAffector,
    isv const & inputData,
    osMat const & cholObsVar
)
{
    RaoBlackwellized::updatePfPosterior<2, 6, 0>(
        yt,
        obsMat,
        obsInptAffector,
        inputData,
        cholObsVar,
        m_predMean,
        m_predVar,
        m_filtMean,
        m_filtVar,
        m_lastLogCondLike
    );
}

/// The same by 24 ranges.
template <>
inline void
kalman<2, 24, 0, double>::updatePosterior(
    osv const & yt,
    obsStateSizeMat const & obsMat,
    oiMat const & obsInptAffector,
    isv const & inputData,
    osMat const & cholObsVar
)
{
    RaoBlackwellized::updatePfPosterior<2, 24, 0>(
        yt,
        obsMat,
        obsInptAffector,
        inputData,
        cholObsVar,
        m_predMean,
        m_predVar,
        m_filtMean,
        m_filtVar,
        m_lastLogCondLike
    );
}

}  // namespace pf::filters

namespace RaoBlackwellized
{

/// A systematic resampler for pf's Rao-Blackwellized filters of \a Count particles, each a sample of \a SampleSize
/// coordinates with a filter of type \a Model, as EigenClockFilter::resample() resamples, drawing its offsets from a
/// std::mt19937, the generator pf's resamplers have, seeded with \a Seed.
template <std::size_t Count, int SampleSize, typename Model, unsigned Seed>
class PfSystematicResampler
{
public:

    using Samples = std::array<Eigen::Matrix<double, SampleSize, 1>, Count>;
    using Models = std::array<Model, Count>;
    using LogWeights = std::array<double, Count>;

    /// Replaces the particles by draws in proportion to their weights, and sets the weights equal. pf calls it by this
    /// name after each update.
    void
    resampLogWts(Models & models, Samples & samples, LogWeights & logWeights)
    {
        double const peak = *std::max_element(logWeights.begin(), logWeights.end());
        double total = 0.0;
        std::size_t lastPositive = 0;
        for (std::size_t i = 0; i < Count; ++i)
        {
            m_weights[i] = std::exp(logWeights[i] - peak);
            total += m_weights[i];
            if (m_weights[i] > 0.0)
            {
                lastPositive = i;
            }
        }
        double const offset = std::min(std::uniform_real_distribution<double>{}(m_rng), std::nextafter(1.0, 0.0));
        std::size_t i = 0;
        double cumulative = m_weights[0];
        for (std::size_t j = 0; j < Count; ++j)
        {
            double const position = (double(j) + offset) / double(Count) * total;
            while (i < lastPositive && position >= cumulative)
            {
                cumulative += m_weights[++i];
            }
            m_samples[j] = samples[i];
            m_models[j] = models[i];
        }
        samples = m_samples;
        models = m_models;
        logWeights.fill(0.0);
    }

private:

    std::mt19937 m_rng{Seed};  ///< draws the offsets
    LogWeights m_weights{};    ///< the linear weights
    Samples m_samples;         ///< the resampled samples
    Models m_models;           ///< the filters copied with them
};

/// pf's Kalman filter over the clock, given \a AnchorCount ranges and no input.
template <int AnchorCount>
using PfClockModel = pf::filters::kalman<2, std::size_t(AnchorCount), 0, double>;

/// pf's base class at the size \a Problem with \a Count particles, resampling from \a ResamplingSeed.
template <typename Problem, std::size_t Count, unsigned ResamplingSeed>
using PfClockBase = pf::filters::rbpf_kalman<
    Count,
    2,
    std::size_t(ScenarioOf<Problem>::StateSize),
    std::size_t(Problem::AnchorCount),
    PfSystematicResampler<Count, ScenarioOf<Problem>::StateSize, PfClockModel<Problem::AnchorCount>, ResamplingSeed>,
    double>;

/// The Rao-Blackwellized filter with pf at the size \a Problem with \a Count particles. Its particles are members, so
/// it belongs on the heap.
template <typename Problem, std::size_t Count, unsigned ResamplingSeed>
class PfClockFilter : public PfClockBase<Problem, Count, ResamplingSeed>
{
    using Base = PfClockBase<Problem, Count, ResamplingSeed>;

public:

    static constexpr int Dimension = Problem::Dimension;
    static constexpr int AnchorCount = Problem::AnchorCount;
    using ScenarioType = ScenarioOf<Problem>;
    using StateVector = typename ScenarioType::StateVector;
    using Ranges = typename ScenarioType::Ranges;
    using States = Eigen::Matrix<double, ScenarioType::StateSize, Eigen::Dynamic>;
    using KalmanModel = PfClockModel<AnchorCount>;

    /// A filter on \a scenario and \a receiverClock whose first step moves the particles \a initial, one per column,
    /// which must outlive it, each with the clock's initial estimate, drawing the noise from a generator seeded with \a
    /// noiseSeed.
    PfClockFilter(
        ScenarioType const & scenario,
        Clock const & receiverClock,
        States const & initial,
        unsigned noiseSeed
    )
        : m_anchors{scenario.anchors}
        , m_timeStep{scenario.timeStep}
        , m_noiseRoot{Particles::EigenParticles<Problem>::noiseRoot(Ranging::processNoiseOf<double>(scenario))}
        , m_clockTransition{clockTransition(scenario.timeStep)}  // pf takes the factor U of a covariance U^T U.
        , m_clockNoiseRoot{clockNoise(receiverClock, scenario.timeStep).llt().matrixU()}
        , m_rangeNoiseRoot{scenario.rangeStdDev * RangeMatrix::Identity()}
        , m_offsetOfRanges{OffsetMatrix::Zero()}
        , m_initial{initial}
        , m_rng{noiseSeed}
    {
        m_offsetOfRanges.col(0).setOnes();
        // pf updates by the first ranges without a prediction, so it starts from the clock one step on.
        m_firstClockMean = m_clockTransition * receiverClock.initialMean;
        m_firstClockCov = m_clockTransition * receiverClock.initialCov * m_clockTransition.transpose()
                        + clockNoise(receiverClock, scenario.timeStep);
    }

    /// The first sample's draw: an initial particle moved one step.
    StateVector
    q1Samp(Ranges const & z) override
    {
        return qSamp(m_initial.col(m_nextInitial++), z);
    }

    /// The first sample's log density, left out here and in logQ1Ev(), since the two cancel.
    double
    logMuEv(StateVector const & /*x*/) override
    {
        return 0.0;
    }

    /// The log density of the first sample's proposal, which is its prior (see logMuEv()).
    double
    logQ1Ev(StateVector const & /*x*/, Ranges const & /*z*/) override
    {
        return 0.0;
    }

    /// The clock's mean at the first ranges, before them.
    Clock::Vector
    initKalmanMean(StateVector const & /*x*/) override
    {
        return m_firstClockMean;
    }

    /// Its covariance.
    Clock::Matrix
    initKalmanVar(StateVector const & /*x*/) override
    {
        return m_firstClockCov;
    }

    /// The next sample's draw, from the motion, as EigenClockFilter::propagate() moves a particle.
    StateVector
    qSamp(StateVector const & x, Ranges const & /*z*/) override
    {
        StateVector z;
        for (double & coefficient : z)
        {
            coefficient = m_normal(m_rng);
        }
        StateVector next = x;
        next.template head<Dimension>() += m_timeStep * next.template tail<Dimension>();
        next.noalias() += m_noiseRoot * z;
        return next;
    }

    /// The log density of a sample under the motion, left out here and in logQEv(), since the two cancel.
    double
    logFEv(StateVector const & /*x*/, StateVector const & /*previous*/) override
    {
        return 0.0;
    }

    /// The log density of a sample under its proposal, which is the motion (see logFEv()).
    double
    logQEv(StateVector const & /*x*/, StateVector const & /*previous*/, Ranges const & /*z*/) override
    {
        return 0.0;
    }

    /// Predicts the clock \a model of the sample \a x and conditions it on the ranges \a z, less the distances from
    /// \a x to the anchors, which leaves the offset.
    void
    updateKalman(KalmanModel & model, Ranges const & z, StateVector const & x) override
    {
        Eigen::Matrix<double, Dimension, 1> const p = x.template head<Dimension>();
        Ranges const offsets = z - (m_anchors.colwise() - p).colwise().norm().transpose();
        model.update(
            offsets,
            m_clockTransition,
            m_clockNoiseRoot,
            m_noClockInput,
            m_noInput,
            m_offsetOfRanges,
            m_noRangeInput,
            m_rangeNoiseRoot
        );
    }

    /// One step: moves every particle, predicts and updates its clock and weights it by the ranges \a z, and resamples.
    void
    step(Ranges const & z)
    {
        this->filter(z, m_noFunctions);
    }

    /// The log-likelihood of the last ranges given those before them.
    [[nodiscard]] double
    logLikelihood() const
    {
        return this->getLogCondLike();
    }

private:

    using RangeMatrix = Eigen::Matrix<double, AnchorCount, AnchorCount>;
    using OffsetMatrix = Eigen::Matrix<double, AnchorCount, 2>;

    typename ScenarioType::Anchors m_anchors;              ///< one anchor per column
    double m_timeStep;                                     ///< the time step
    typename ScenarioType::StateMatrix m_noiseRoot;        ///< L with L L^T the motion's noise over the step
    Clock::Matrix m_clockTransition;                       ///< the clock's transition over the step
    Clock::Matrix m_clockNoiseRoot;                        ///< U with U^T U the clock's noise over the step
    RangeMatrix m_rangeNoiseRoot;                          ///< U with U^T U the ranges' noise
    OffsetMatrix m_offsetOfRanges;                         ///< the ranges' Jacobian in the clock
    Eigen::Matrix<double, 2, 0> m_noClockInput;            ///< the clock's Jacobian in no input
    Eigen::Matrix<double, AnchorCount, 0> m_noRangeInput;  ///< the ranges' Jacobian in no input
    Eigen::Matrix<double, 0, 1> m_noInput;                 ///< no input
    Clock::Vector m_firstClockMean;                        ///< the clock's mean at the first ranges, before them
    Clock::Matrix m_firstClockCov;                         ///< its covariance
    States const & m_initial;                              ///< the particles before the first step
    Eigen::Index m_nextInitial = 0;                        ///< the next of them to move
    std::mt19937_64 m_rng;                                 ///< draws the process noise
    std::normal_distribution<double> m_normal;             ///< its standard normals
    /// The functions whose expectations filter() computes: none. Its default argument builds an empty vector at each
    /// call, which allocates in MSVC's Debug library.
    typename Base::func_vec m_noFunctions;
};

/// A PfClockFilter that records each particle as its step updates it, before the resampling, for the agreement test.
template <typename Problem, std::size_t Count, unsigned ResamplingSeed>
class RecordingPfClockFilter : public PfClockFilter<Problem, Count, ResamplingSeed>
{
    using Base = PfClockFilter<Problem, Count, ResamplingSeed>;

public:

    using Base::Base;
    using typename Base::KalmanModel;
    using typename Base::Ranges;
    using typename Base::StateVector;

    /// PfClockFilter's, then a record of the particle.
    void
    updateKalman(KalmanModel & model, Ranges const & z, StateVector const & x) override
    {
        Base::updateKalman(model, z, x);
        m_record[m_next] = Particle{x, model.getFiltMean(), model.getFiltVar(), model.getLogCondLike()};
        m_next = (m_next + 1) % Count;
    }

    /// Particle \a i's position and velocity.
    [[nodiscard]] StateVector
    particle(Eigen::Index i) const
    {
        return m_record[std::size_t(i)].sample;
    }

    /// The mean of particle \a i's clock.
    [[nodiscard]] Clock::Vector
    clock(Eigen::Index i) const
    {
        return m_record[std::size_t(i)].clock;
    }

    /// The covariance of particle \a i's clock.
    [[nodiscard]] Clock::Matrix
    clockCovariance(Eigen::Index i) const
    {
        return m_record[std::size_t(i)].clockCov;
    }

    /// Particle \a i's log weight, normalized: the weights were equal before the update.
    [[nodiscard]] double
    logWeight(Eigen::Index i) const
    {
        return m_record[std::size_t(i)].logLikelihood - std::log(double(Count)) - this->logLikelihood();
    }

private:

    /// What the test compares of a particle.
    struct Particle
    {
        StateVector sample;      ///< its position and velocity
        Clock::Vector clock;     ///< its clock's mean
        Clock::Matrix clockCov;  ///< its clock's covariance
        double logLikelihood;    ///< the ranges' log-likelihood given it
    };

    std::array<Particle, Count> m_record;  ///< the particles
    std::size_t m_next = 0;                ///< the next to record
};

}  // namespace RaoBlackwellized
