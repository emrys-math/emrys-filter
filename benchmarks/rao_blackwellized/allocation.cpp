// No filter of the Rao-Blackwellized benchmark, EmrysFilter's or one written by hand, allocates on the heap in its
// steps, so its timings contain no allocator. pf's filter is checked in pf_allocation.cpp.

#include "allocation.h"
#include "eigen_clock.h"
#include "emrys_clock.h"
#include "scenario.h"

#include <gtest/gtest.h>

namespace
{

using RaoBlackwellized::Covariance;

/// The filters at the size \a P: each covariance with EmrysFilter and in the best case, and Eigen's LLT.
template <typename P>
using FiltersAt = ::testing::Types<
    RaoBlackwellized::EmrysClockFilter<P, Covariance::Shared>,
    RaoBlackwellized::EmrysClockFilter<P, Covariance::PerParticle>,
    RaoBlackwellized::EigenClockFilter<P, Covariance::Shared, Ranging::Factorization::WrittenOut>,
    RaoBlackwellized::EigenClockFilter<P, Covariance::PerParticle, Ranging::Factorization::WrittenOut>,
    RaoBlackwellized::EigenClockFilter<P, Covariance::Shared, Ranging::Factorization::EigenLlt>>;

/// Expects \a Filter at the size \a P to allocate nothing in twenty steps after its first.
template <typename P, typename Filter>
void
checkSteps()
{
    auto const scenario = Particles::makeScenarioOf<P>();
    auto const receiverClock = RaoBlackwellized::makeClock();
    auto const run = RaoBlackwellized::simulate<P>(scenario, receiverClock, 21, 1);
    auto const initial = Particles::drawInitialParticles(scenario, 1000, 2);
    auto filter = Filter{scenario, receiverClock, initial, 3, 4};
    RaoBlackwellized::expectStepsDoNotAllocate(filter, run.ranges);
}

template <typename Filter>
class ClockFilterAllocationMiddle : public ::testing::Test
{};

template <typename Filter>
class ClockFilterAllocationLarge : public ::testing::Test
{};

TYPED_TEST_SUITE(ClockFilterAllocationMiddle, FiltersAt<Ranging::Middle>);
TYPED_TEST_SUITE(ClockFilterAllocationLarge, FiltersAt<Ranging::Large>);

TYPED_TEST(ClockFilterAllocationMiddle, StepsDoNotAllocate)
{
    checkSteps<Ranging::Middle, TypeParam>();
}

TYPED_TEST(ClockFilterAllocationLarge, StepsDoNotAllocate)
{
    checkSteps<Ranging::Large, TypeParam>();
}

}  // namespace
