#pragma once

// The cases the particle tests run: a size of the problem, a particle count, and a likelihood, as GoogleTest types,
// shared by the agreement and allocation tests.

#include "scenario.h"

#include <gtest/gtest.h>

namespace Particles
{

/// A case of the benchmark: a size of the problem (../ranging/scenario.h), a particle count, and a likelihood.
template <typename Problem_, int ParticleCount_, Likelihood Kind_>
struct Case
{
    using Problem = Problem_;
    static constexpr int Dimension = Problem::Dimension;
    static constexpr int AnchorCount = Problem::AnchorCount;
    static constexpr int ParticleCount = ParticleCount_;
    static constexpr Likelihood Kind{Kind_};
};

/// The three sizes, with a thousand particles for the state of 4, four thousand for the state of 6 with 6 ranges, and
/// sixteen thousand for the state of 6 with 24 ranges, whose likelihood is narrower, under each likelihood. A thousand
/// particles are too few for a six-dimensional state: the filter's NEES is then about twice the degrees of freedom,
/// where four thousand bring it within a quarter.
using Cases = ::testing::Types<
    Case<Ranging::Small, 1000, Likelihood::Noise>,
    Case<Ranging::Small, 1000, Likelihood::Own>,
    Case<Ranging::Small, 1000, Likelihood::Batched>,
    Case<Ranging::Middle, 4000, Likelihood::Noise>,
    Case<Ranging::Middle, 4000, Likelihood::Own>,
    Case<Ranging::Middle, 4000, Likelihood::Batched>,
    Case<Ranging::Large, 16000, Likelihood::Noise>,
    Case<Ranging::Large, 16000, Likelihood::Own>,
    Case<Ranging::Large, 16000, Likelihood::Batched>>;

/// The three sizes under one likelihood, for the consistency test. The agreement test shows that the three likelihoods
/// leave the same particles and weights to rounding, so the filter's consistency under one of them is its consistency
/// under each.
using ConsistencyCases = ::testing::Types<
    Case<Ranging::Small, 1000, Likelihood::Noise>,
    Case<Ranging::Middle, 4000, Likelihood::Noise>,
    Case<Ranging::Large, 16000, Likelihood::Noise>>;

}  // namespace Particles
