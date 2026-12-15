// Neither right-invariant EKF, the EmrysFilter one of emrys_invariant.h nor the plain-Eigen one of
// eigen_invariant.h, allocates on the heap in its steps, the carry included, so the benchmark's timings contain no
// allocator. The target is built with EIGEN_RUNTIME_NO_MALLOC, so Eigen asserts on any heap allocation while it is
// forbidden, and heap_counter.cpp's operator new counts what anything else asks of the heap.

#include "../heap_counter.h"
#include "eigen_invariant.h"
#include "emrys_invariant.h"
#include "scenario.h"

#include <gtest/gtest.h>

#include <cstddef>

#ifndef EIGEN_RUNTIME_NO_MALLOC
#    error "the allocation tests need EIGEN_RUNTIME_NO_MALLOC for the whole target"
#endif

namespace
{

// After one step to warm up, twenty steps of each implementation, the plain-Eigen one with either factorization,
// a propagation and four sightings each, make no heap allocation: Eigen's assertion catches its own, and the
// replaced operator new counts the rest.
TEST(InvariantAllocation, StepsDoNotAllocate)
{
    auto const scenario = Invariant::makeScenario();
    auto const run = Invariant::simulate(scenario, 21, 1);
    auto emrys = Invariant::EmrysInvariant{scenario};
    auto eigen = Invariant::EigenInvariant<>{scenario};
    auto eigenLlt = Invariant::EigenInvariant<Invariant::Factorization::EigenLlt>{scenario};
    emrys.propagate(run.twist[0]);
    emrys.update(run.sightings[0]);
    eigen.propagate(run.twist[0]);
    eigen.update(run.sightings[0]);
    eigenLlt.propagate(run.twist[0]);
    eigenLlt.update(run.sightings[0]);

    Benchmark::heapAllocations = 0;
    Eigen::internal::set_is_malloc_allowed(false);
    Benchmark::countingHeap = true;
    for (std::size_t k = 1; k < run.twist.size(); ++k)
    {
        emrys.propagate(run.twist[k]);
        emrys.update(run.sightings[k]);
        eigen.propagate(run.twist[k]);
        eigen.update(run.sightings[k]);
        eigenLlt.propagate(run.twist[k]);
        eigenLlt.update(run.sightings[k]);
    }
    Benchmark::countingHeap = false;
    Eigen::internal::set_is_malloc_allowed(true);
    EXPECT_EQ(Benchmark::heapAllocations, 0);
}

}  // namespace
