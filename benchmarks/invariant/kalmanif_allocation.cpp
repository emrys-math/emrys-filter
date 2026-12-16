// Neither right-invariant EKF, EmrysFilter's of emrys_invariant.h nor kalmanif's of kalmanif_invariant.h, allocates
// on the heap in its steps, so the pair's timings contain no allocator. The target is built with
// EIGEN_RUNTIME_NO_MALLOC, so Eigen asserts on any heap allocation while it is forbidden, and heap_counter.cpp's
// operator new counts what anything else asks of the heap.

#include "../heap_counter.h"
#include "emrys_invariant.h"
#include "kalmanif_invariant.h"
#include "scenario.h"

#include <gtest/gtest.h>

#include <cstddef>

#ifndef EIGEN_RUNTIME_NO_MALLOC
#    error "the allocation tests need EIGEN_RUNTIME_NO_MALLOC for the whole target"
#endif

namespace
{

// After one step to warm up, twenty steps of each filter, a propagation and an update by each landmark, make no heap
// allocation.
TEST(KalmanifInvariantAllocation, StepsDoNotAllocate)
{
    auto const scenario = Invariant::makeScenario();
    auto const run = Invariant::simulate(scenario, 21, 1);
    auto emrys = Invariant::EmrysInvariant{scenario};
    auto kalmanif = Invariant::Kalmanif::KalmanifInvariant{scenario};
    emrys.propagate(run.twist[0]);
    emrys.update(run.sightings[0]);
    kalmanif.propagate(run.twist[0]);
    kalmanif.update(run.sightings[0]);

    Benchmark::heapAllocations = 0;
    Eigen::internal::set_is_malloc_allowed(false);
    Benchmark::countingHeap = true;
    for (std::size_t k = 1; k < run.twist.size(); ++k)
    {
        emrys.propagate(run.twist[k]);
        emrys.update(run.sightings[k]);
        kalmanif.propagate(run.twist[k]);
        kalmanif.update(run.sightings[k]);
    }
    Benchmark::countingHeap = false;
    Eigen::internal::set_is_malloc_allowed(true);
    EXPECT_EQ(Benchmark::heapAllocations, 0);
}

}  // namespace
