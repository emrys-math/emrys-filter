#pragma once

// The check that the allocation tests of the filters with a clock share. The target is built with
// EIGEN_RUNTIME_NO_MALLOC, so Eigen asserts on any heap allocation while it is forbidden, and heap_counter.cpp's
// operator new counts what anything else asks of the heap.

#include "../heap_counter.h"

#include <gtest/gtest.h>

#include <Eigen/Core>

#include <cstddef>

#ifndef EIGEN_RUNTIME_NO_MALLOC
#    error "the allocation tests need EIGEN_RUNTIME_NO_MALLOC for the whole target"
#endif

namespace RaoBlackwellized
{

/// Expects \a filter to allocate nothing on the heap in its steps by the ranges \a ranges, but for the first, which
/// resamples and so sizes all of a filter's scratch.
template <typename Filter, typename Ranges>
void
expectStepsDoNotAllocate(Filter & filter, Ranges const & ranges)
{
    filter.step(ranges[0]);
    Benchmark::heapAllocations = 0;
    Eigen::internal::set_is_malloc_allowed(false);
    Benchmark::countingHeap = true;
    for (std::size_t k = 1; k < ranges.size(); ++k)
    {
        filter.step(ranges[k]);
    }
    Benchmark::countingHeap = false;
    Eigen::internal::set_is_malloc_allowed(true);
    EXPECT_EQ(Benchmark::heapAllocations, 0);
}

}  // namespace RaoBlackwellized
