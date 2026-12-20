// The contract of a batched function (#66; [batched-functions]): column j of what it writes depends only on
// column j of what it is given, and a call holds at least one column and at most the number batched(n) allows,
// with nothing else promised. A batched process model and a batched measurement model that assume nothing else, at
// batched(3), give every filter that calls a batched function the results of their per-point forms, and no call
// holds more than three columns: the Kalman filter under Linearized, Unscented, and Cubature, the factored transform,
// and the iterated updates, its square-root, information, and square-root information forms, and a Gaussian mixture
// filter. The particle filters, the IMM, and the point-mass filter are in batched_contract_particles.cpp.

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>

#include <gtest/gtest.h>

#include "Models/batched_contract_problem.h"

#include <algorithm>
#include <atomic>
#include <random>
#include <type_traits>

using Emrys::GaussianMixtureParams;
namespace methods = Emrys::methods;
using namespace EmrysTest::BatchedContract;

namespace
{

GaussianMixtureParams<State>
makeMixture()
{
    auto mixture = GaussianMixtureParams<State>{State{}};
    mixture.add(std::log(0.2), Vector4{3.0, 1.0, 1.0, 0.5}, initialCovariance());
    mixture.add(std::log(0.3), Vector4{-2.0, 4.0, 0.0, 1.0}, initialCovariance());
    mixture.add(std::log(0.5), Vector4{1.0, -3.0, -1.0, 0.0}, initialCovariance());
    return mixture;
}

// Two steps of a filter made by make() from a model and a method, with the batched models and with the per-point
// ones, checked by expectSame(batched, perPoint), and every call of the batched functions within columnBound.
template <typename Make, typename Method, typename Expect>
void
expectTheContractHolds(Make const & make, Method const & method, Expect const & expectSame)
{
    auto perPoint = make(turnModel(), method);
    auto batched = make(batchedTurnModel(), method);
    resetColumns();
    for (int k = 0; k < 2; ++k)
    {
        propagateOnce(perPoint);
        propagateOnce(batched);
        ASSERT_TRUE(perPoint.update(observe(method, rangeModel(), rangeReading)));
        ASSERT_TRUE(batched.update(observe(method, batchedRangeModel(), rangeReading)));
    }
    expectWithinTheBound();
    expectSame(batched, perPoint);
}

// Expects two filters' Gaussians to agree to rounding.
auto const sameGaussian = [](auto const & batched, auto const & perPoint) {
    EXPECT_LT((batched.state().mean() - perPoint.state().mean()).norm(), 1e-12);
    EXPECT_LT((batched.state().covarianceLower() - perPoint.state().covarianceLower()).norm(), 1e-12);
};

}  // namespace

// The Kalman filter under Linearized, which calls the function at a batch of one column, and under the
// sigma-point methods, whose points outnumber columnBound: 2 * 4 + 1 for Unscented and 2 * 4 for Cubature in the
// propagation, so each transform is split into calls of at most three.
TEST(BatchedContract, KalmanFilter)
{
    auto const make = [](auto model, auto const & method) {
        return Emrys::KalmanFilter{model, makeInitial(), method};
    };
    expectTheContractHolds(make, methods::linearized(), sameGaussian);
    expectTheContractHolds(make, methods::unscented(), sameGaussian);
    expectTheContractHolds(make, methods::cubature(), sameGaussian);
}

// The square-root, information, and square-root information forms under Unscented.
TEST(BatchedContract, OtherGaussianForms)
{
    // The information forms' mean is solved for, and comes in a std::expected.
    auto const meanOf = [](auto const & filter) {
        auto const mean = filter.state().mean();
        if constexpr (requires { mean.error(); })
        {
            return mean.value();
        }
        else
        {
            return mean;
        }
    };
    auto const sameMean = [&](auto const & batched, auto const & perPoint) {
        EXPECT_LT((meanOf(batched) - meanOf(perPoint)).norm(), 1e-10);
    };
    expectTheContractHolds(
        [](auto model, auto const & method) {
            return Emrys::SqrtKalmanFilter{model, Emrys::toSqrt(makeInitial()).value(), method};
        },
        methods::unscented(),
        sameMean
    );
    expectTheContractHolds(
        [](auto model, auto const & method) {
            return Emrys::InfoFilter{model, Emrys::toInfo(makeInitial()).value(), method};
        },
        methods::unscented(),
        sameMean
    );
    expectTheContractHolds(
        [](auto model, auto const & method) {
            return Emrys::SqrtInfoFilter{model, Emrys::toSqrtInfo(makeInitial()).value(), method};
        },
        methods::unscented(),
        sameMean
    );
}

// A Gaussian mixture filter of three components under Unscented and Linearized.
TEST(BatchedContract, GaussianMixtureFilter)
{
    auto const make = [](auto model, auto const & method) {
        return Emrys::GaussianMixtureFilter{model, makeMixture(), method};
    };
    auto const sameComponents = [](auto const & batched, auto const & perPoint) {
        ASSERT_EQ(batched.state().size(), perPoint.state().size());
        auto other = perPoint.state().begin();
        for (auto const & entry : batched.state())
        {
            EXPECT_NEAR(entry.logWeight, other->logWeight, 1e-12);
            EXPECT_LT((entry.component.mean() - other->component.mean()).norm(), 1e-12);
            EXPECT_LT((entry.component.covarianceLower() - other->component.covarianceLower()).norm(), 1e-12);
            ++other;
        }
    };
    expectTheContractHolds(make, methods::unscented(), sameComponents);
    expectTheContractHolds(make, methods::linearized(), sameComponents);
}

// The factored transform, which spreads its points over the velocity alone and carries the position, in which the
// step is affine, exactly, in calls of at most three with the Jacobian in the position by autodiff.
TEST(BatchedContract, FactoredTransform)
{
    auto const affine = Emrys::affine(Emrys::path<Position>);
    auto perPoint = Emrys::KalmanFilter{turnModel(affine), makeInitial(), methods::unscented()};
    auto batched = Emrys::KalmanFilter{batchedTurnModel(affine), makeInitial(), methods::unscented()};
    resetColumns();
    for (int k = 0; k < 2; ++k)
    {
        propagateOnce(perPoint);
        propagateOnce(batched);
    }
    expectWithinTheBound();
    sameGaussian(batched, perPoint);
}

// The iterated updates, over Linearized at a batch of one column and over Cubature, the iterated posterior
// linearization filter, whose four points outnumber columnBound.
TEST(BatchedContract, IteratedUpdates)
{
    auto const check = [](auto const & method) {
        auto perPoint = Emrys::KalmanFilter{turnModel(), makeInitial(), methods::unscented()};
        auto batched = Emrys::KalmanFilter{batchedTurnModel(), makeInitial(), methods::unscented()};
        resetColumns();
        ASSERT_TRUE(perPoint.update(observe(method, rangeModel(), rangeReading)));
        ASSERT_TRUE(batched.update(observe(method, batchedRangeModel(), rangeReading)));
        expectWithinTheBound();
        sameGaussian(batched, perPoint);
    };
    check(methods::iterated());
    check(methods::iterated(methods::cubature()));
}
