#pragma once

// The ranging problem solved with pf (tbrown122387/pf), the bootstrap filter a user of it writes, a class that derives
// from its BSFilter and supplies the model as virtual functions, with pf's systematic resampler; and EmrysFilter's
// filter of emrys_particles.h run the way pf's runs, so that the two can be compared [benchmarks].
//
// pf resamples on a schedule, here at every step, and has no trigger on the effective sample size, so EmrysFilter's
// filter resamples at every step too. The two, seeded alike, hold the same particles to rounding: the model's draws are
// the user's own in pf, so this one draws its normals in EmrysFilter's order from the same kind of generator, and both
// filters resample from a second generator, a std::mt19937, since pf's resampler owns one. pf seeds it from the clock;
// the class here replaces it with a seeded one.
//
// The model's functions are those of eigen_particles.h, so what differs is the library around them. pf calls each
// through the vtable, as it does for every user.
//
// The particle count is a template parameter of pf's, whose filter holds its particles in a std::array and copies them
// through others on the stack at each step: 80 bytes per particle for a state of 6 in double. So the filter goes on the
// heap here, and a count much over 10,000 needs a larger stack than a program has by default.

#include "eigen_particles.h"
#include "emrys_particles.h"
#include "scenario.h"

#include <pf/bootstrap_filter.h>
#include <pf/resamplers.h>

#include <Eigen/Core>

#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <numbers>
#include <random>
#include <vector>

namespace Particles
{

/// pf's base class for the bootstrap filter at the size \a Problem with \a Count particles.
template <typename Problem, std::size_t Count>
using PfBase = pf::filters::BSFilter<
    Count,
    std::size_t(ScenarioOf<Problem>::StateSize),
    std::size_t(Problem::AnchorCount),
    pf::resamplers::systematic_resampler<Count, std::size_t(ScenarioOf<Problem>::StateSize), double>,
    double>;

/// The ranging model as a user of pf writes it.
template <typename Problem, std::size_t Count>
class PfRangingModel : public PfBase<Problem, Count>
{
public:

    static constexpr int Dimension = Problem::Dimension;
    static constexpr int AnchorCount = Problem::AnchorCount;
    using ScenarioType = ScenarioOf<Problem>;
    static constexpr int Order = ScenarioType::Order;
    using StateVector = typename ScenarioType::StateVector;
    using StateMatrix = typename ScenarioType::StateMatrix;
    using Ranges = typename ScenarioType::Ranges;
    using States = Eigen::Matrix<double, ScenarioType::StateSize, Eigen::Dynamic>;

    /// A model on \a scenario whose first step moves the particles \a initial, one per column, which must outlive it.
    /// It draws the noise from a generator seeded with \a noiseSeed, and the resampler from one seeded with
    /// \a resamplingSeed.
    PfRangingModel(ScenarioType const & scenario, States const & initial, unsigned noiseSeed, unsigned resamplingSeed)
        : m_anchors{scenario.anchors}
        , m_rangeVariance{scenario.rangeStdDev * scenario.rangeStdDev}
        , m_logNormalizer{-0.5 * AnchorCount * std::log(2 * std::numbers::pi * m_rangeVariance)}
        , m_transition{Ranging::transitionOf<double>(scenario)}
        , m_noiseRoot{EigenParticles<Problem>::noiseRoot(Ranging::processNoiseOf<double>(scenario))}
        , m_initial{initial}
        , m_rng{noiseSeed}
    {
        this->m_resampler = decltype(this->m_resampler){resamplingSeed};
    }

    /// The first state's draw, from its prior: an initial particle moved one step.
    StateVector
    q1Samp(Ranges const & /*z*/) override
    {
        return fSamp(m_initial.col(m_nextInitial++));
    }

    /// The log density of the first state's prior, left out here and in logQ1Ev(), since the first draw is from the
    /// prior and the two cancel.
    double
    logMuEv(StateVector const & /*x*/) override
    {
        return 0.0;
    }

    /// The log density of the first state's proposal, which is its prior (see logMuEv()).
    double
    logQ1Ev(StateVector const & /*x*/, Ranges const & /*z*/) override
    {
        return 0.0;
    }

    /// The next state's draw: F x + L z with z standard normal, as EigenParticles::propagate() computes it.
    StateVector
    fSamp(StateVector const & x) override
    {
        StateVector z;
        for (double & coefficient : z)
        {
            coefficient = m_normal(m_rng);
        }
        StateVector next = x;
        for (int b = 0; b < Order - 1; ++b)
        {
            for (int c = b + 1; c < Order; ++c)
            {
                next.template segment<Dimension>(b * Dimension) +=
                    m_transition(b * Dimension, c * Dimension) * next.template segment<Dimension>(c * Dimension);
            }
        }
        next.noalias() += m_noiseRoot * z;
        return next;
    }

    /// The log-likelihood of the ranges \a z at the state \a x, as EigenParticles::update() computes it.
    double
    logGEv(Ranges const & z, StateVector const & x) override
    {
        Eigen::Matrix<double, Dimension, 1> const position = x.template head<Dimension>();
        Ranges const residual = z - (m_anchors.colwise() - position).colwise().norm().transpose();
        return m_logNormalizer - 0.5 * residual.squaredNorm() / m_rangeVariance;
    }

    /// The current particles, one per column, equally weighted since the filter resamples at every step.
    [[nodiscard]] States
    states() const
    {
        auto states = States{ScenarioType::StateSize, Eigen::Index(Count)};
        for (std::size_t i = 0; i < Count; ++i)
        {
            states.col(Eigen::Index(i)) = this->m_particles[i];
        }
        return states;
    }

private:

    typename ScenarioType::Anchors m_anchors;   ///< one anchor per column
    double m_rangeVariance;                     ///< the variance of each range
    double m_logNormalizer;                     ///< the log of the ranges' density's normalizer
    StateMatrix m_transition;                   ///< F over the step
    StateMatrix m_noiseRoot;                    ///< L with L L^T = Q over the step
    States const & m_initial;                   ///< the particles before the first step
    Eigen::Index m_nextInitial = 0;             ///< the next of them to move
    std::mt19937_64 m_rng;                      ///< draws the process noise
    std::normal_distribution<double> m_normal;  ///< its standard normals
};

/// The ranging bootstrap filter with pf at the size \a Problem with \a Count particles, held on the heap.
template <typename Problem, std::size_t Count>
class PfParticles
{
public:

    using Model = PfRangingModel<Problem, Count>;
    using Ranges = typename Model::Ranges;
    using States = typename Model::States;

    /// See PfRangingModel's constructor.
    PfParticles(
        typename Model::ScenarioType const & scenario,
        States const & initial,
        unsigned noiseSeed,
        unsigned resamplingSeed
    )
        : m_filter{std::make_unique<Model>(scenario, initial, noiseSeed, resamplingSeed)}
    {}

    /// One step: moves every particle, weights it by the likelihood of the ranges \a z, and resamples.
    void
    step(Ranges const & z)
    {
        m_filter->filter(z, m_noFunctions);
    }

    /// The current particles, one per column.
    [[nodiscard]] States
    states() const
    {
        return m_filter->states();
    }

private:

    std::unique_ptr<Model> m_filter;  ///< the filter, whose particles are in the object
    /// The functions whose expectations filter() computes: none. Its default argument builds an empty vector at each
    /// call, which allocates in MSVC's Debug library.
    typename Model::func_vec m_noFunctions;
};

/// EmrysFilter's ranging bootstrap filter of emrys_particles.h, resampled at every step from a generator of its own,
/// as pf resamples.
template <typename Problem, Likelihood Kind>
class EmrysParticlesEveryStep
{
public:

    using Filter = EmrysParticles<Problem, Kind>;
    using Ranges = typename Filter::Ranges;
    using States = typename Filter::States;

    /// A filter on \a scenario starting from the particles \a initial, one per column, drawing the noise from a
    /// generator seeded with \a noiseSeed and the resampling offsets from one seeded with \a resamplingSeed.
    EmrysParticlesEveryStep(
        typename Filter::ScenarioType const & scenario,
        States const & initial,
        unsigned noiseSeed,
        unsigned resamplingSeed
    )
        : m_filter{scenario, initial, noiseSeed}
        , m_resamplingRng{resamplingSeed}
    {}

    /// One step: moves every particle, weights it by the likelihood of the ranges \a z, and resamples.
    void
    step(Ranges const & z)
    {
        m_filter.propagate();
        m_filter.update(z);
        m_filter.resample(m_resamplingRng);
    }

    /// The current particles, one per column, as a view of the filter's.
    [[nodiscard]] auto
    states() const
    {
        return m_filter.state().states();
    }

private:

    Filter m_filter;               ///< the filter, which draws the noise
    std::mt19937 m_resamplingRng;  ///< draws the resampling offsets
};

}  // namespace Particles
