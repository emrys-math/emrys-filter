// pf's Rao-Blackwellized filter of pf_clock.h allocates nothing on the heap in its steps, so its timings contain no
// allocator.

#include "allocation.h"
#include "pf_clock.h"
#include "scenario.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <memory>

namespace
{

template <typename P>
void
checkSteps()
{
    constexpr std::size_t count = 1000;
    auto const scenario = Particles::makeScenarioOf<P>();
    auto const receiverClock = RaoBlackwellized::makeClock();
    auto const run = RaoBlackwellized::simulate<P>(scenario, receiverClock, 21, 1);
    auto const initial = Particles::drawInitialParticles(scenario, Eigen::Index(count), 2);
    auto const filter =
        std::make_unique<RaoBlackwellized::PfClockFilter<P, count, 4>>(scenario, receiverClock, initial, 3);
    RaoBlackwellized::expectStepsDoNotAllocate(*filter, run.ranges);
}

TEST(PfClockFilterAllocation, StepsDoNotAllocateAtTheMiddleSize)
{
    checkSteps<Ranging::Middle>();
}

TEST(PfClockFilterAllocation, StepsDoNotAllocateAtTheLargeSize)
{
    checkSteps<Ranging::Large>();
}

}  // namespace
