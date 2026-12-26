#pragma once

// The comparison that the agreement tests of the filters with a clock share: agreement.cpp's and pf_agreement.cpp's.

#include "eigen_clock.h"
#include "scenario.h"

#include <gtest/gtest.h>

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace RaoBlackwellized
{

/// The seeds of the filters compared, of their noise and of their resampling.
inline constexpr unsigned NoiseSeed = 3;
inline constexpr unsigned ResamplingSeed = 4;

/// The steps of an agreement test's run.
inline constexpr int AgreementSteps = 200;

/// The particles in an agreement test. Agreement doesn't depend on the count: more would test the same arithmetic
/// again.
inline constexpr std::size_t AgreementCount = 1000;

/// The best case with one covariance, which the other filters are compared with.
template <typename Problem>
using ReferenceFilter = EigenClockFilter<Problem, Covariance::Shared, Ranging::Factorization::WrittenOut>;

/// Expects \a filter to hold the particles that \a reference holds, \a count of them, each with its clock's mean and
/// covariance and its weight, and to give the last ranges the same likelihood, to 1e-9 relative to the size of each:
/// the rounding of a run, and nothing more, since a difference in a likelihood would choose other ancestors at the next
/// resampling, which moves whole particles.
template <typename Reference, typename Filter>
void
expectSameParticles(Reference const & reference, Filter const & filter, std::size_t count)
{
    double states = 0.0;
    double clocks = 0.0;
    double covs = 0.0;
    double weights = 0.0;
    for (Eigen::Index i = 0; i < Eigen::Index(count); ++i)
    {
        auto const error = [](auto const & actual, auto const & expected) {
            return (actual - expected).norm() / std::max(1.0, expected.norm());
        };
        // A NaN is an infinite error.
        auto const worst = [](double & largest, double value) {
            largest = std::isnan(value) ? std::numeric_limits<double>::infinity() : std::max(largest, value);
        };
        worst(states, error(filter.particle(i), reference.particle(i)));
        worst(clocks, error(filter.clock(i), reference.clock(i)));
        worst(covs, error(filter.clockCovariance(i), reference.clockCovariance(i)));
        double const expected = reference.logWeight(i);
        worst(weights, std::abs(filter.logWeight(i) - expected) / std::max(1.0, std::abs(expected)));
    }
    ASSERT_LT(states, 1e-9);
    ASSERT_LT(clocks, 1e-9);
    ASSERT_LT(covs, 1e-9);
    ASSERT_LT(weights, 1e-9);
    double const evidence = reference.logLikelihood();
    ASSERT_LT(std::abs(filter.logLikelihood() - evidence), 1e-9 * std::max(1.0, std::abs(evidence)));
}

}  // namespace RaoBlackwellized
