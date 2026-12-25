// Neither ranging bootstrap filter of the pair against pf, EmrysFilter's or pf's, both of pf_particles.h, allocates on
// the heap in its steps, so the pair's timings contain no allocator. The target is built with EIGEN_RUNTIME_NO_MALLOC,
// so Eigen asserts on any heap allocation while it is forbidden, and heap_counter.cpp's operator new counts what
// anything else asks of the heap.

#include "../heap_counter.h"
#include "pf_particles.h"
#include "scenario.h"

#include <gtest/gtest.h>

#include <cstddef>

#ifndef EIGEN_RUNTIME_NO_MALLOC
#    error "the allocation tests need EIGEN_RUNTIME_NO_MALLOC for the whole target"
#endif

namespace
{

// After one step to warm up, which resamples, so that EmrysFilter's resampling scratch exists, twenty steps of each
// filter make no heap allocation, under each likelihood the benchmark times.
template <Particles::Likelihood Kind>
void
checkStepsDoNotAllocate()
{
    using P = Ranging::Middle;
    constexpr std::size_t count = 1000;
    auto const scenario = Particles::makeScenarioOf<P>();
    auto const run = Ranging::simulate(scenario, 21, 1);
    auto const initial = Particles::drawInitialParticles(scenario, Eigen::Index(count), 2);
    auto emrys = Particles::EmrysParticlesEveryStep<P, Kind>{scenario, initial, 3, 4};
    auto pf = Particles::PfParticles<P, count>{scenario, initial, 3, 4};
    emrys.step(run.ranges[0]);
    pf.step(run.ranges[0]);

    Benchmark::heapAllocations = 0;
    Eigen::internal::set_is_malloc_allowed(false);
    Benchmark::countingHeap = true;
    for (std::size_t k = 1; k < run.ranges.size(); ++k)
    {
        emrys.step(run.ranges[k]);
        pf.step(run.ranges[k]);
    }
    Benchmark::countingHeap = false;
    Eigen::internal::set_is_malloc_allowed(true);
    EXPECT_EQ(Benchmark::heapAllocations, 0);
}

TEST(PfParticlesAllocation, StepsDoNotAllocateWithTheNoisesLikelihood)
{
    checkStepsDoNotAllocate<Particles::Likelihood::Noise>();
}

TEST(PfParticlesAllocation, StepsDoNotAllocateWithTheModelsLikelihood)
{
    checkStepsDoNotAllocate<Particles::Likelihood::Own>();
}

}  // namespace
