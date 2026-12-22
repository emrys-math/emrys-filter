// Allocation control [allocation]: on bounded spaces, the Kalman filter's update by a linear sensor
// [linear-sensors] and with mixture noise, and the covariance reset on a unit quaternion ([covariance-reset]),
// allocate nothing once warmed up. Its steps under Linearized, Unscented, and the point sets, with a fixed-step model,
// a user's models over a bounded block, and an update of one repetition of a bounded repeated block are in
// allocation_point_sets.cpp, the smoothers and the hidden Markov filter in allocation_smoothers.cpp, the iterated
// updates in allocation_iterated.cpp, the adapted noises in allocation_adaptive.cpp, the roots, solves, second
// differences, Hessians, splitting, bounds, and divergences in allocation_numerics.cpp, the other forms in
// allocation_forms.cpp, allocation_form_filters.cpp, allocation_info_filters.cpp, and allocation_form_blocks.cpp, the
// mixture filters in allocation_mixtures.cpp, and the particle filters in allocation_particles.cpp. These files are
// their own test target, built with EIGEN_RUNTIME_NO_MALLOC so that every translation unit sees the same Eigen, and
// this one replaces the global operator new to count what the standard containers ask of the heap.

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
using Emrys::GaussianHistory;
using Emrys::KalmanFilter;
using Emrys::Lag;

namespace methods = Emrys::methods;
using namespace EmrysTest::AllocationCases;

void *
operator new(std::size_t size)
{
    if (EmrysTest::Allocation::countingHeap)
    {
        ++EmrysTest::Allocation::heapAllocations;
    }
    if (void * p{std::malloc(size == 0 ? 1 : size)})
    {
        return p;
    }
#if defined(__cpp_exceptions)
    throw std::bad_alloc{};
#else
    std::abort();
#endif
}

void
operator delete(void * p) noexcept
{
    std::free(p);
}

void
operator delete(void * p, std::size_t /*size*/) noexcept
{
    std::free(p);
}

// An update by a linear model, whose Jacobian is its matrix, allocates nothing either
// [linear-sensors].
TEST(Allocation, KalmanFilterUpdatesByALinearModelWithoutAllocating)
{
    auto const gps = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}})
    );
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    expectStepsAllocateNothing([&](int k) {
        filter.propagate(timeStep);
        EXPECT_TRUE(filter.update(observe(methods::linearized(), gps, fixAt(k))));
    });
}

// Under mixture noise an update has a run-time number of branches, held with their posteriors in
// the result's scratch (ReusableFilterUpdate): refilled through update(measurement, policy, result),
// under Collapse and under Select, which moves the posterior it keeps out of the scratch, the
// steps allocate nothing once the result has held the branches ([allocation], [innovation-statistics] as amended).
TEST(Allocation, KalmanFilterWithMixtureNoiseRefillsItsUpdate)
{
    auto const fixes = makeMixtureFixes();
    using Fix = decltype(fixes)::value_type;
    auto const fixOf = [&](int k) -> Fix const & {
        return fixes[static_cast<std::size_t>(k)];
    };
    auto collapsing = KalmanFilter{makeModel(), makeInitial()};
    auto result = collapsing.emptyUpdate<Fix>();
    using Update = decltype(result);
    static_assert(std::is_same_v<Update, decltype(collapsing.update(fixOf(0)))::value_type>);
    static_assert(Update::BranchCount == std::dynamic_extent);
    expectStepsAllocateNothing([&](int k) {
        collapsing.propagate(timeStep);
        EXPECT_TRUE(collapsing.update(fixOf(k), Emrys::reductions::collapse(), result));
    });
    EXPECT_TRUE(result.accepted);
    EXPECT_EQ(result.branches.size(), 2);

    auto selecting = KalmanFilter{makeModel(), makeInitial()};
    auto selected = selecting.emptyUpdate<Fix>();
    expectStepsAllocateNothing([&](int k) {
        selecting.propagate(timeStep);
        EXPECT_TRUE(selecting.update(fixOf(k), Emrys::reductions::select(), selected));
    });
    EXPECT_TRUE(selected.accepted);
}

namespace
{

// A KalmanFilter over attitude, position, and velocity that propagates, updates by a direction and a
// position fix, records each step in a fixed-lag window, and smooths it.
template <typename A>
void
expectAttitudeStepsAllocateNothing()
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
    auto window = GaussianHistory<Body>{Lag{5}};
    auto const step = [&](int k) {
        window.push(filter.propagateJoint(timeStep));
        EXPECT_TRUE(filter.update(makeDirection<A>(k)));
        EXPECT_TRUE(filter.update(makeFix(fixAt(k))));
        window.smooth(filter.state());
    };
    for (int k = 0; k < 5; ++k)
    {
        step(k);
    }
    expectStepsAllocateNothing(step);
}

}  // namespace

// On a state with a unit quaternion, the covariance reset of the update and the smoother's resets
// both ways [covariance-reset] allocate nothing, whether the quaternion's reset Jacobian is differentiated
// automatically or written in closed form.
TEST(Allocation, CovarianceResetAllocatesNothing)
{
    expectAttitudeStepsAllocateNothing<Attitude>();
    expectAttitudeStepsAllocateNothing<ClosedFormAttitude>();
}
