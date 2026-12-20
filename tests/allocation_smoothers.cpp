// Allocation control [allocation] of the smoothers ([smoothing]) and the hidden Markov filter ([emissions]): on
// bounded spaces fixed-lag and fixed-point smoothing allocate nothing once full, the histories are allocator-aware and
// take no more than a node per step, and the hidden Markov filter and smoother step without allocating. Part of the
// allocation test target, built with EIGEN_RUNTIME_NO_MALLOC; allocation.cpp replaces the global operator new.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Divergence.h>
#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Filters/HiddenMarkovFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Smoothers/CategoricalHistory.h>
#include <EmrysFilter/Smoothers/FixedPointSmoother.h>
#include <EmrysFilter/Smoothers/GaussianHistory.h>
#include <EmrysFilter/Models/CramerRao.h>
#include <EmrysFilter/Models/Emission.h>
#include <EmrysFilter/Models/Hessians.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/NonlinearSplit.h>
#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include "Spaces/unit_quaternion.h"
#include "allocation.h"
#include "allocation_problem.h"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <random>
#include <type_traits>

using namespace EmrysTest::Allocation;
using Emrys::FixedStepModel;
using Emrys::GaussianHistory;
using Emrys::KalmanFilter;
using Emrys::Lag;
using Emrys::MarkovChain;

namespace methods = Emrys::methods;
using namespace EmrysTest::AllocationCases;

// A KalmanFilter recording each step in a fixed-lag GaussianHistory and smoothing over the window
// after each update, under Linearized and Unscented and with a fixed-step model, allocates nothing
// once the window is full: a full window reuses its oldest node [allocation], [smoothing].
TEST(Allocation, FixedLagSmoothingAllocatesNothingOnceFull)
{
    static constexpr Eigen::Index lag = 5;
    auto const expectSmoothingAllocatesNothing = [](auto & filter, auto const & fix, auto const & propagateJoint) {
        auto window = GaussianHistory<State>{Lag{lag}};
        auto const step = [&](int k) {
            window.push(propagateJoint(filter));
            EXPECT_TRUE(filter.update(fix(k)));
            window.smooth(filter.state());
        };
        for (int k = 0; k < lag; ++k)
        {
            step(k);
        }
        expectStepsAllocateNothing(step);
        EXPECT_EQ(window.size(), lag);
    };
    auto const linearizedFix = [](int k) {
        return makeFix(fixAt(k));
    };
    auto const unscentedFix = [](int k) {
        return makeFix(fixAt(k), methods::unscented());
    };
    auto const overTheStep = [](auto & filter) {
        return filter.propagateJoint(timeStep);
    };
    auto const overTheFixedStep = [](auto & filter) {
        return filter.propagateJoint();
    };

    auto linearized = KalmanFilter{makeModel(), makeInitial()};
    expectSmoothingAllocatesNothing(linearized, linearizedFix, overTheStep);
    auto unscented = KalmanFilter{makeModel(), makeInitial(), methods::unscented()};
    expectSmoothingAllocatesNothing(unscented, unscentedFix, overTheStep);
    auto fixed = KalmanFilter{FixedStepModel{makeModel(), State{}, timeStep}, makeInitial()};
    expectSmoothingAllocatesNothing(fixed, linearizedFix, overTheFixedStep);
}

// A KalmanFilter feeding a FixedPointSmoother each propagation and reading its estimate after each
// update allocates nothing: the smoother keeps no history, only matrices sized by the state.
TEST(Allocation, FixedPointSmoothingAllocatesNothing)
{
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    auto point = Emrys::FixedPointSmoother{filter.state()};
    double trace = 0;
    expectStepsAllocateNothing([&](int k) {
        point.push(filter.propagateJoint(timeStep));
        EXPECT_TRUE(filter.update(makeFix(fixAt(k))));
        trace = point.smoothed(filter.state()).covarianceLower().trace();
    });
    EXPECT_GT(point.steps(), 0);
    EXPECT_GT(trace, 0.0);
}

// A Gaussian and a categorical history over a pmr resource, each keeping the newest steps, copy and
// move as allocator-aware containers do (expectHistoryIsAllocatorAware()).
TEST(Allocation, GaussianAndCategoricalHistoriesAreAllocatorAware)
{
    auto resource = std::pmr::monotonic_buffer_resource{};
    auto const allocator = Pmr{&resource};
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    auto gaussian = GaussianHistory<State, double, Pmr>{Lag{3}, allocator};
    for (int k = 0; k < 4; ++k)
    {
        gaussian.push(filter.propagateJoint(timeStep));
        EXPECT_TRUE(filter.update(makeFix(fixAt(k))));
    }
    expectHistoryIsAllocatorAware(gaussian);

    using Space = Emrys::Finite<3>;
    auto hidden = Emrys::HiddenMarkovFilter{MarkovChain<Space>::persistent(0.8)};
    auto categorical = Emrys::CategoricalHistory<Space, double, Pmr>{Lag{2}, allocator};
    for (int k = 0; k < 3; ++k)
    {
        categorical.push(hidden.propagateJoint());
    }
    EXPECT_EQ(categorical.size(), 2);
    EXPECT_EQ(categorical.lag(), 2);
    expectHistoryIsAllocatorAware(categorical);
}

// An unbounded GaussianHistory over a pmr resource asks the resource for exactly one node per
// recorded step and the global heap for nothing, and smoothing it allocates nothing at all.
TEST(Allocation, UnboundedHistoryAllocatesOneNodePerStep)
{
    auto resource = CountingResource{arenaBytes};
    auto history = GaussianHistory<State, double, Pmr>{Pmr{&resource}};
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    history.push(filter.propagateJoint(timeStep));
    EXPECT_TRUE(filter.update(makeFix(fixAt(0))));
    int const before = resource.allocations();
    int heap = 0;
    {
        auto const watch = HeapWatch{};
        for (int k = 1; k <= 100; ++k)
        {
            history.push(filter.propagateJoint(timeStep));
            EXPECT_TRUE(filter.update(makeFix(fixAt(k))));
        }
        history.smooth(filter.state());
        heap = watch.allocations();
    }
    EXPECT_EQ(heap, 0) << "allocations from the global heap";
    EXPECT_EQ(resource.allocations() - before, 100) << "one node per step";
    EXPECT_EQ(history.size(), 101);
}

// HiddenMarkovFilter on a bounded space touches neither the heap nor Eigen's allocator after the
// first step: propagate() and update() by an emission table with a MarkovChain; propagate(dt), the
// arrival interval, and a Poisson count with a ContinuousTimeMarkovChain; and a fixed-lag
// CategoricalHistory recording propagateJoint() and smoothing after every update, once full.
TEST(Allocation, HiddenMarkovFilterAndSmootherStepWithoutAllocating)
{
    using Space = Emrys::Finite<3>;
    auto const emissions = Eigen::Matrix<double, 3, 2>{{0.9, 0.1}, {0.4, 0.6}, {0.15, 0.85}};
    auto const table = Emrys::EmissionTable<Space, Emrys::Finite<2>>::create(emissions).value();
    auto const chain = MarkovChain<Space>::persistent(0.8);

    auto discrete = Emrys::HiddenMarkovFilter{chain};
    expectStepsAllocateNothing([&](int k) {
        discrete.propagate();
        EXPECT_TRUE(discrete.update(table.observe(k % 2)));
    });

    auto const rates = Eigen::Array3d{0.5, 2.0, 6.0};
    auto continuous = Emrys::HiddenMarkovFilter{Emrys::ContinuousTimeMarkovChain<Space>::persistent(0.7)};
    expectStepsAllocateNothing([&](int k) {
        continuous.propagate(0.1);
        EXPECT_TRUE(continuous.update(Emrys::PoissonEmission<Space>{rates, k % 3, 0.1}));
        static_cast<void>(continuous.propagate(0.2, Emrys::ArrivalInterval<Space>{rates}));
    });

    auto smoothed = Emrys::HiddenMarkovFilter{chain};
    auto window = Emrys::CategoricalHistory<Space>{Lag{5}};
    auto const step = [&](int k) {
        window.push(smoothed.propagateJoint());
        EXPECT_TRUE(smoothed.update(table.observe(k % 2)));
        window.smooth(smoothed.state());
    };
    for (int k = 0; k < 5; ++k)
    {
        step(k);
    }
    expectStepsAllocateNothing(step);
    EXPECT_EQ(window.size(), 5);
}

// A fixed-lag GaussianHistory over a bounded run-time-sized space and a CategoricalHistory over a bounded
// run-time-sized value space keep each step inline in its node, so they allocate nothing once the window is
// full, in recording and smoothing: the claim of their class documentation [allocation], [smoothing].
TEST(Allocation, BoundedSpaceHistoriesAllocateNothingOnceFull)
{
    using Bounded = Emrys::Linear<Eigen::Dynamic, 4>;
    using Moments = Emrys::GaussianParams<Bounded>;
    using Joint = Emrys::PropagatedJoint<Bounded>;
    Eigen::VectorXd const mean = Eigen::VectorXd::LinSpaced(3, -1.0, 1.0);
    Eigen::MatrixXd const cov = 2.0 * Eigen::MatrixXd::Identity(3, 3);
    Eigen::MatrixXd const propagatedCov = cov + 0.5 * Eigen::MatrixXd::Identity(3, 3);
    Eigen::MatrixXd const cross = 0.9 * cov;
    auto const joint =
        Joint{Moments{Bounded{}, mean, cov}, Moments{Bounded{}, mean, propagatedCov}, Joint::MatrixType{cross}};
    auto const latest = Moments{Bounded{}, mean, 1.5 * Eigen::MatrixXd::Identity(3, 3)};
    auto gaussian = GaussianHistory<Bounded>{Lag{4}};
    auto const gaussianStep = [&](int) {
        gaussian.push(joint);
        gaussian.smooth(latest);
    };
    for (int k = 0; k < 4; ++k)
    {
        gaussianStep(k);
    }
    expectStepsAllocateNothing(gaussianStep);
    EXPECT_EQ(gaussian.size(), 4);

    using Space = Emrys::Finite<Eigen::Dynamic, 6>;
    auto const space = Space{3};
    auto const emissions = Eigen::MatrixXd{{0.9, 0.1}, {0.4, 0.6}, {0.15, 0.85}};
    auto const table = Emrys::EmissionTable<Space, Emrys::Finite<2>>::create(emissions, space).value();
    auto hidden = Emrys::HiddenMarkovFilter{MarkovChain<Space>::persistent(0.8, space)};
    auto categorical = Emrys::CategoricalHistory<Space>{Lag{5}};
    auto const categoricalStep = [&](int k) {
        categorical.push(hidden.propagateJoint());
        EXPECT_TRUE(hidden.update(table.observe(k % 2)));
        categorical.smooth(hidden.state());
    };
    for (int k = 0; k < 5; ++k)
    {
        categoricalStep(k);
    }
    expectStepsAllocateNothing(categoricalStep);
    EXPECT_EQ(categorical.size(), 5);
}

// mostProbableSequence() of a pmr history takes the sequence's values from the history's allocator.
TEST(Allocation, MostProbableSequenceTakesItsValuesFromTheHistorysAllocator)
{
    using Space = Emrys::Finite<3>;
    auto resource = std::pmr::monotonic_buffer_resource{};
    auto const allocator = Pmr{&resource};
    auto hidden = Emrys::HiddenMarkovFilter{MarkovChain<Space>::persistent(0.8)};
    auto history = Emrys::CategoricalHistory<Space, double, Pmr>{allocator};
    for (int k = 0; k < 3; ++k)
    {
        history.push(hidden.propagateJoint());
    }
    history.smooth(hidden.state());
    auto const path = mostProbableSequence(history, hidden.state());
    EXPECT_EQ(path.values.size(), 4U);
    EXPECT_EQ(path.values.get_allocator(), allocator);
}
