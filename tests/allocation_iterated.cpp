// Allocation control [allocation] of the iterated updates ([iterated-update]): on bounded spaces the iterated update,
// on a vector state and on a unit quaternion, differentiated and in closed form, and the iterated posterior
// linearization filter allocate nothing. Part of the allocation test target, built with EIGEN_RUNTIME_NO_MALLOC;
// allocation.cpp replaces the global operator new.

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
using Emrys::KalmanFilter;

namespace methods = Emrys::methods;
using namespace EmrysTest::AllocationCases;

namespace
{

// A KalmanFilter over attitude, position, and velocity that updates by a direction under Iterated
// with Inner, with no tolerance so that every update makes all its linearizations.
template <typename A, typename Inner = methods::Linearized>
void
expectIteratedAttitudeStepsAllocateNothing()
{
    using Body = Composite<A, Position, Velocity>;
    auto mean = Eigen::Matrix<double, 8, 1>{};
    mean << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.5;
    Eigen::Matrix<double, 7, 7> cov = Eigen::Matrix<double, 7, 7>::Identity();
    cov.topLeftCorner<3, 3>() *= 0.5;
    auto filter = KalmanFilter{
        blockwise(attitudeWalk<A>(0.01), ConstantVelocity<Position, Velocity>{0.1}),
        GaussianParams<Body>{mean, cov}
    };
    auto const method = Emrys::methods::iterated(Inner{}, {.tolerance = 0.0, .maxIterations = 4});
    expectStepsAllocateNothing([&](int k) {
        filter.propagate(timeStep);
        EXPECT_TRUE(filter.update(makeDirection<A>(k, method)));
    });
}

}  // namespace

// The iterated update ([iterated-update]) allocates nothing on a bounded state, in place in a
// KalmanFilter and into a new posterior, nor on a unit quaternion, where each iterate's Jacobian is
// carried to the prior's chart by the reset Jacobian, automatic or closed form.
TEST(Allocation, IteratedUpdateAllocatesNothing)
{
    auto const method = Emrys::methods::iterated(methods::linearized(), {.tolerance = 0.0, .maxIterations = 4});
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    expectStepsAllocateNothing([&](int k) {
        filter.propagate(timeStep);
        EXPECT_TRUE(filter.update(makeFix(fixAt(k), method)));
    });
    GaussianParams<State> const prior = makeInitial();
    expectStepsAllocateNothing([&](int k) {
        auto const updated = Emrys::update(prior, makeFix(fixAt(k), method));
        ASSERT_TRUE(updated);
        // The fix is affine, so the second step is zero and stops the iteration even at no tolerance.
        EXPECT_GE(updated->branches.front().iterations, 2u);
    });
}

// The same on a unit quaternion.
TEST(Allocation, IteratedUpdateOnAQuaternionAllocatesNothing)
{
    expectIteratedAttitudeStepsAllocateNothing<Attitude>();
}

// The same on a unit quaternion with a closed-form reset.
TEST(Allocation, IteratedUpdateOnAClosedFormQuaternionAllocatesNothing)
{
    expectIteratedAttitudeStepsAllocateNothing<ClosedFormAttitude>();
}

// The iterated posterior linearization update ([sigma-point-sets]) allocates nothing either: the
// posterior covariance of the blocks read that spreads each iterate's points is one buffer of their
// bounded size, in place and into a new posterior, and on a unit quaternion, where it is carried to
// each iterate's chart by the reset Jacobian.
TEST(Allocation, IteratedPosteriorLinearizationAllocatesNothing)
{
    auto const method = Emrys::methods::iterated(Emrys::methods::cubature(), {.tolerance = 0.0, .maxIterations = 4});
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    expectStepsAllocateNothing([&](int k) {
        filter.propagate(timeStep);
        EXPECT_TRUE(filter.update(makeFix(fixAt(k), method)));
    });
    GaussianParams<State> const prior = makeInitial();
    expectStepsAllocateNothing([&](int k) {
        auto const updated = Emrys::update(prior, makeFix(fixAt(k), method));
        ASSERT_TRUE(updated);
        EXPECT_GE(updated->branches.front().iterations, 2u);
    });
    expectIteratedAttitudeStepsAllocateNothing<Attitude, Emrys::methods::Cubature>();
    expectIteratedAttitudeStepsAllocateNothing<ClosedFormAttitude, Emrys::methods::GaussHermite<2>>();
}
