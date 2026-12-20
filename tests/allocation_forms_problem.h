#pragma once

// What the allocation tests of the square-root, information, and U-D forms share (tests/allocation_form*.cpp,
// tests/allocation_info_filters.cpp, [allocation]).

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

#include <type_traits>

using namespace EmrysTest::Allocation;

namespace EmrysTest::AllocationForms
{

// Reads a result so that nothing is optimized away, without allocating.
template <typename T>
void
use(T const & value)
{
    static double volatile sink = 0;
    sink = double(value) + sink;
}

// Steps the filter that makeFilter(model, methodArgument...) makes from makeInitial() under Linearized, Iterated over
// Linearized and over Cubature, Unscented, and the sigma-point sets, and with a fixed-step model under Linearized and
// Unscented, and checks that no step allocates.
template <typename MakeFilter>
void
expectFormStepsAllocateNothing(MakeFilter const & makeFilter)
{
    namespace methods = Emrys::methods;
    auto const check = [](auto & filter, auto const & method) {
        using Model = typename std::remove_cvref_t<decltype(filter)>::ModelType;
        expectStepsAllocateNothing([&](int k) {
            auto const propagated = [&] {
                if constexpr (Emrys::isFixedStep<Model>)
                {
                    return filter.propagate();
                }
                else
                {
                    return filter.propagate(timeStep);
                }
            }();
            use(propagated.has_value());
            auto const updated = filter.update(makeFix(fixAt(k), method));
            if constexpr (requires { updated.has_value(); })
            {
                use(updated.has_value());
            }
            else
            {
                use(updated.accepted);
            }
        });
    };
    auto const checkWith = [&](auto const & model, auto const & method, auto const &... methodArgument) {
        auto filter = makeFilter(model, methodArgument...);
        check(filter, method);
    };
    checkWith(makeModel(), methods::linearized(), methods::linearized());
    checkWith(
        makeModel(),
        methods::iterated(methods::linearized(), {.tolerance = 0.0, .maxIterations = 4}),
        methods::linearized()
    );
    checkWith(makeModel(), methods::unscented(), methods::unscented());
    checkWith(makeModel(), methods::cubature(), methods::cubature());
    checkWith(makeModel(), methods::sphericalSimplex<0.2>(), methods::sphericalSimplex<0.2>());
    checkWith(makeModel(), methods::gaussHermite<3>(), methods::gaussHermite<3>());
    checkWith(
        makeModel(),
        methods::iterated(methods::cubature(), {.tolerance = 0.0, .maxIterations = 4}),
        methods::linearized()
    );
    checkWith(Emrys::FixedStepModel{makeModel(), State{}, timeStep}, methods::linearized());
    checkWith(Emrys::FixedStepModel{makeModel(), State{}, timeStep, methods::unscented()}, methods::unscented());
}

}  // namespace EmrysTest::AllocationForms
