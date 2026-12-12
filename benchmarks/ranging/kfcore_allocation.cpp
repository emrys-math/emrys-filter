// Neither side of the ranging benchmark against KFCore allocates on the heap in its steps: the U-D
// EKF with EmrysFilter (emrys_ranging_kinds.h) and with KFCore (kfcore_ranging.h), in float, so the
// timings contain no allocator. The target is built with EIGEN_RUNTIME_NO_MALLOC, so Eigen asserts
// on any heap allocation while it is forbidden, and heap_counter.cpp's operator new counts what
// anything else asks of the heap; KFCore is C, which allocates through malloc() if at all, and its
// steps use arrays on the stack alone. Issue #35.

#include "../heap_counter.h"
#include "cases.h"
#include "emrys_ranging_kinds.h"
#include "kfcore_ranging.h"
#include "scenario.h"

#include <gtest/gtest.h>

#include <cstddef>

#ifndef EIGEN_RUNTIME_NO_MALLOC
#    error "the allocation tests need EIGEN_RUNTIME_NO_MALLOC for the whole target"
#endif

namespace
{

template <typename C>
class RangingKfCoreAllocation : public ::testing::Test
{};

TYPED_TEST_SUITE(RangingKfCoreAllocation, Ranging::KfCoreCases);

// After one step to warm up, twenty propagate-update steps of each implementation make no heap
// allocation: Eigen's assertion catches its own, and the replaced operator new counts the rest.
TYPED_TEST(RangingKfCoreAllocation, StepsDoNotAllocate)
{
    constexpr int D = TypeParam::Dimension;
    constexpr int A = TypeParam::AnchorCount;
    auto const scenario = Ranging::makeScenario<D, A>();
    auto const ranges = Ranging::rangesIn<float>(Ranging::simulate(scenario, 21, 1));
    auto emrys = Ranging::EmrysRangingKind<D, A, Ranging::FilterKind::UdEkf, float, TypeParam::Noise>{scenario};
    auto kfcore = Ranging::KfCoreRanging<D, A>{scenario};
    emrys.propagate();
    emrys.update(ranges[0]);
    kfcore.propagate();
    kfcore.update(ranges[0]);

    Benchmark::heapAllocations = 0;
    Eigen::internal::set_is_malloc_allowed(false);
    Benchmark::countingHeap = true;
    for (std::size_t k = 1; k < ranges.size(); ++k)
    {
        emrys.propagate();
        emrys.update(ranges[k]);
        kfcore.propagate();
        kfcore.update(ranges[k]);
    }
    Benchmark::countingHeap = false;
    Eigen::internal::set_is_malloc_allowed(true);
    EXPECT_EQ(Benchmark::heapAllocations, 0);
}

}  // namespace
