// Allocation control [allocation] of the square-root, information, square-root information, and U-D filters
// ([gaussian-forms]) over a bounded block of a state: their steps allocate nothing. Part of the allocation test
// target, built with EIGEN_RUNTIME_NO_MALLOC; allocation.cpp replaces the global operator new.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>

#include <gtest/gtest.h>

#include "Spaces/unit_quaternion.h"
#include "allocation.h"
#include "allocation_forms_problem.h"

using namespace EmrysTest::Allocation;
using Emrys::InfoFilter;
using Emrys::SqrtInfoFilter;
using Emrys::SqrtKalmanFilter;
using Emrys::UdKalmanFilter;

namespace methods = Emrys::methods;
using namespace EmrysTest::AllocationForms;

// The four filters over the forms step without allocating on a bounded state too, with a user's
// process model and a user's measurement that reads the bounded block, linearized and iterated over
// Cubature (issue #42): the iterated update moves the blocks read by a selection of the step.
TEST(Allocation, FormFiltersStepOverABoundedBlockWithoutAllocating)
{
    auto const check = [](auto & filter, auto const & method) {
        expectStepsAllocateNothing([&](int k) {
            use(filter.propagate(timeStep).has_value());
            auto const updated = filter.update(makeOffsetFix(fixAt(k), method));
            use(updated.has_value());
        });
    };
    auto const checkAll = [&](auto const & method) {
        auto root = SqrtKalmanFilter{makeDriftModel(), Emrys::toSqrt(makeBoundedInitial()).value()};
        check(root, method);
        // The same root updated one scalar at a time.
        expectStepsAllocateNothing([&](int k) {
            use(root.update(makeOffsetFix(fixAt(k), method, Emrys::updates::carlson())).has_value());
        });
        auto info = InfoFilter{makeDriftModel(), Emrys::toInfo(makeBoundedInitial()).value()};
        check(info, method);
        auto rootInfo = SqrtInfoFilter{makeDriftModel(), Emrys::toSqrtInfo(makeBoundedInitial()).value()};
        check(rootInfo, method);
        auto ud = UdKalmanFilter{makeDriftModel(), Emrys::toUd(makeBoundedInitial()).value()};
        check(ud, method);
    };
    checkAll(methods::linearized());
    checkAll(Emrys::methods::iterated(Emrys::methods::cubature(), {.tolerance = 0.0, .maxIterations = 4}));
}
