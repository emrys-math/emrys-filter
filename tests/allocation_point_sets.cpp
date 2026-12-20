// Allocation control [allocation] of the Kalman filter's steps: on bounded spaces they allocate nothing once warmed
// up under Linearized, Unscented, and each point set, with a fixed-step model [fixed-step-models], with a user's
// models over a bounded block, and in an update that reads one repetition of a bounded repeated block
// ([selected-reads]). Part of the allocation test target, built with EIGEN_RUNTIME_NO_MALLOC; allocation.cpp replaces
// the global operator new.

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
using Emrys::KalmanFilter;

namespace methods = Emrys::methods;
using namespace EmrysTest::AllocationCases;

// KalmanFilter propagate() and update() under Linearized and Unscented, with a fixed-step model
// under Linearized and Unscented, and an update in the Joseph form, touch neither the heap nor
// Eigen's allocator after the first step.
TEST(Allocation, KalmanFilterStepsWithoutAllocating)
{
    auto joseph = KalmanFilter{makeModel(), makeInitial()};
    expectStepsAllocateNothing([&](int k) {
        joseph.propagate(timeStep);
        EXPECT_TRUE(joseph.update(makeFix(fixAt(k), methods::linearized(), Emrys::updates::joseph())));
    });
    auto linearized = KalmanFilter{makeModel(), makeInitial(), methods::linearized()};
    expectStepsAllocateNothing([&](int k) {
        linearized.propagate(timeStep);
        EXPECT_TRUE(linearized.update(makeFix(fixAt(k), methods::linearized())));
    });
    auto unscented = KalmanFilter{makeModel(), makeInitial(), methods::unscented()};
    expectStepsAllocateNothing([&](int k) {
        unscented.propagate(timeStep);
        EXPECT_TRUE(unscented.update(makeFix(fixAt(k), methods::unscented())));
    });
    auto fixedAffine = KalmanFilter{FixedStepModel{makeModel(), State{}, timeStep}, makeInitial()};
    expectStepsAllocateNothing([&](int k) {
        fixedAffine.propagate();
        EXPECT_TRUE(fixedAffine.update(makeFix(fixAt(k))));
    });
    auto fixedUnscented =
        KalmanFilter{FixedStepModel{makeModel(), State{}, timeStep, methods::unscented()}, makeInitial()};
    expectStepsAllocateNothing([&](int k) {
        fixedUnscented.propagate();
        EXPECT_TRUE(fixedUnscented.update(makeFix(fixAt(k), methods::unscented())));
    });
}

namespace
{

struct Landmark : Linear<2>
{};

struct Landmarks : Emrys::Repeated<Landmark, 6>
{
    using Repeated::Repeated;
};

using Map = Composite<Position, Landmarks>;

}  // namespace

// An update that reads one landmark of a repeated block, path<Landmarks>[k], allocates nothing on a
// state whose block's count is bounded, under Linearized and Unscented, as a model of fixed-size
// blocks does ([selected-reads]): the selection's rows and joint are sized by the bound.
TEST(Allocation, AnUpdateOfOneRepetitionAllocatesNothing)
{
    auto const prior = GaussianParams<Map>{
        Map{Position{}, Landmarks{Landmark{}, 3}},
        Eigen::VectorXd::LinSpaced(8, 0.0, 7.0),
        Eigen::MatrixXd::Identity(8, 8)
    };
    auto const motion = blockwise(Emrys::RandomWalk<Position>{0.1}, Emrys::Constant<Landmarks>{});
    auto const sighting = [](Eigen::Index k) {
        return Emrys::measurementModel(
            []<typename T>(auto const & inSpace, auto const & x) {
                Eigen::Matrix<T, 2, 1> const d =
                    Emrys::block<Landmark>(inSpace, x) - Emrys::block<Position>(inSpace, x);
                return Eigen::Matrix<T, 2, 1>{d(0) + T(0.01) * d.squaredNorm(), d(1)};
            },
            Emrys::reads(Emrys::path<Position>, Emrys::path<Landmarks>[k]),
            additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), 0.1 * Eigen::Matrix2d::Identity()})
        );
    };
    auto linearized = KalmanFilter{motion, prior, methods::linearized()};
    expectStepsAllocateNothing([&](int k) {
        linearized.propagate(timeStep);
        EXPECT_TRUE(linearized.update(observe(methods::linearized(), sighting(k % 3), Eigen::Vector2d{1.0, 0.5})));
    });
    auto unscented = KalmanFilter{motion, prior, methods::unscented()};
    expectStepsAllocateNothing([&](int k) {
        unscented.propagate(timeStep);
        EXPECT_TRUE(unscented.update(observe(methods::unscented(), sighting(k % 3), Eigen::Vector2d{1.0, 0.5})));
    });
}

// The same under the sigma-point sets [sigma-point-sets], whose points and outputs are sized by
// the state's bound, for Gauss-Hermite as for the others.
TEST(Allocation, KalmanFilterStepsWithoutAllocatingUnderEachPointSet)
{
    auto const check = [](auto const & method) {
        auto filter = KalmanFilter{makeModel(), makeInitial(), method};
        expectStepsAllocateNothing([&](int k) {
            filter.propagate(timeStep);
            EXPECT_TRUE(filter.update(makeFix(fixAt(k), method)));
        });
    };
    check(Emrys::methods::cubature());
    check(Emrys::methods::sphericalSimplex<0.2>());
    check(Emrys::methods::gaussHermite<3>());
}

// On a bounded state, a user's own process model and a user's measurement that reads the bounded
// block, both lambdas, step a KalmanFilter without allocating, under every method and iterated
// (issue #42). The measurement's read of the block is a selection by a run-time index list, which
// Eigen evaluates into a temporary of no bound when it is assigned with =, so the joint input's mean,
// the iterated update's step of the blocks read, and a space's plus() of a selection each took
// one from the heap.
TEST(Allocation, AUsersModelsOverABoundedBlockStepWithoutAllocating)
{
    auto const check = [](auto const & method) {
        auto filter = KalmanFilter{makeDriftModel(), makeBoundedInitial()};
        expectStepsAllocateNothing([&](int k) {
            filter.propagate(timeStep);
            EXPECT_TRUE(filter.update(makeOffsetFix(fixAt(k), method)));
        });
    };
    check(methods::linearized());
    check(methods::unscented());
    check(Emrys::methods::cubature());
    check(Emrys::methods::iterated(methods::linearized(), {.tolerance = 0.0, .maxIterations = 4}));
    check(Emrys::methods::iterated(Emrys::methods::cubature(), {.tolerance = 0.0, .maxIterations = 4}));
}
