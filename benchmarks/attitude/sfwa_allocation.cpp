// Neither attitude UKF, EmrysFilter's of emrys_attitude_ukf.h nor sfwa/ukf's of sfwa_attitude.h,
// allocates on the heap in its steps, so the pair's timings contain no allocator. The target is
// built with EIGEN_RUNTIME_NO_MALLOC, so Eigen asserts on any heap allocation while it is
// forbidden, and heap_counter.cpp's operator new counts what anything else asks of the heap.

#include "../heap_counter.h"
#include "emrys_attitude_ukf.h"
#include "scenario.h"
#include "sfwa_attitude.h"

#include <gtest/gtest.h>

#include <cstddef>

#ifndef EIGEN_RUNTIME_NO_MALLOC
#    error "the allocation tests need EIGEN_RUNTIME_NO_MALLOC for the whole target"
#endif

namespace
{

// After one step to warm up, twenty steps of each filter, a propagation and an update by both
// readings each, make no heap allocation.
TEST(SfwaAttitudeAllocation, StepsDoNotAllocate)
{
    auto const scenario = Orientation::makeScenario();
    auto const run = Orientation::simulate(scenario, 21, 1);
    auto emrys = Orientation::Unscented::EmrysAttitudeUkf{scenario};
    auto sfwa = Orientation::Sfwa::SfwaAttitude{scenario};
    emrys.propagate(run.gyro[0]);
    emrys.update(run.gravity[0], run.magneticField[0]);
    sfwa.propagate(run.gyro[0]);
    sfwa.update(run.gravity[0], run.magneticField[0]);

    Benchmark::heapAllocations = 0;
    Eigen::internal::set_is_malloc_allowed(false);
    Benchmark::countingHeap = true;
    for (std::size_t k = 1; k < run.gyro.size(); ++k)
    {
        emrys.propagate(run.gyro[k]);
        emrys.update(run.gravity[k], run.magneticField[k]);
        sfwa.propagate(run.gyro[k]);
        sfwa.update(run.gravity[k], run.magneticField[k]);
    }
    Benchmark::countingHeap = false;
    Eigen::internal::set_is_malloc_allowed(true);
    EXPECT_EQ(Benchmark::heapAllocations, 0);
}

}  // namespace
