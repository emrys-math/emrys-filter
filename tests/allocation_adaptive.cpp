// Allocation control [allocation] of the adapted noises and robust updates ([adaptive-noise]): on bounded spaces, an
// update by variational Bayes with an InverseWishart or an InverseGamma prior, with an uncertain prediction, and with
// StudentT noise, one by an M-estimator, and a step of SageHusa allocate nothing, over a fixed state and over one with
// a bounded block. Part of the allocation test target, built with EIGEN_RUNTIME_NO_MALLOC; allocation.cpp replaces the
// global operator new.

#include <EmrysFilter/Distributions/InverseGamma.h>
#include <EmrysFilter/Distributions/InverseWishart.h>
#include <EmrysFilter/Distributions/StudentT.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SageHusa.h>
#include <EmrysFilter/Models/AdaptiveNoise.h>
#include <EmrysFilter/Models/MeasurementModel.h>

#include <gtest/gtest.h>

#include "allocation.h"

using namespace EmrysTest::Allocation;

using Emrys::forgetting;
using Emrys::InverseGamma;
using Emrys::InverseWishart;
using Emrys::KalmanFilter;
using Emrys::measurementNoise;
using Emrys::observe;
using Emrys::processNoise;
using Emrys::SageHusa;

namespace
{

Eigen::Matrix2d const nominalNoise{{1.0, 0.2}, {0.2, 0.8}};

// A fix of the position with the noise given, or with none, which the call gives.
template <typename... Noise>
auto
makePositionFix(Noise const &... noise)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x) {
            return Emrys::block<Position>(inSpace, x);
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::outputSpace(Linear<2>{}),
        noise...
    );
}

auto
makeWishart()
{
    return InverseWishart<Linear<2>>::fromMeanAndDegreesOfFreedom(nominalNoise, 10.0).value();
}

// Steps filter by propagate() and an update with each kind of noise prior.
template <typename Filter>
void
expectAdaptedStepsAllocateNothing(Filter filter)
{
    auto const model = makePositionFix();
    auto wishart = makeWishart();
    auto gamma = InverseGamma<Linear<2>>::fromMeanAndDegreesOfFreedom(nominalNoise.diagonal(), 10.0);
    expectStepsAllocateNothing([&](int k) {
        filter.propagate(timeStep);
        EXPECT_TRUE(filter.update(
            observe(methods::variationalBayes(), model, fixAt(k), measurementNoise(wishart, forgetting(0.98)))
        ));
        EXPECT_TRUE(filter.update(
            observe(methods::variationalBayes(), model, fixAt(k), measurementNoise(gamma, forgetting(0.98)))
        ));
    });
}

// Steps filter with SageHusa's estimates, started from q.
template <typename StateSpace, typename Filter, typename Q>
void
expectSageHusaStepsAllocateNothing(Filter filter, Q const & q)
{
    auto const model = makePositionFix();
    auto adaptive = SageHusa<StateSpace, Linear<2>>{q, nominalNoise, 0.97};
    expectStepsAllocateNothing([&](int k) {
        filter.propagate(timeStep, processNoise(adaptive.processNoise()));
        EXPECT_TRUE(adaptive.update(filter, methods::linearized(), model, fixAt(k)));
    });
}

}  // namespace

// An update that adapts R from either prior allocates nothing.
TEST(Allocation, AdaptedNoiseUpdatesAllocateNothing)
{
    expectAdaptedStepsAllocateNothing(KalmanFilter{makeModel(), makeInitial()});
    expectAdaptedStepsAllocateNothing(KalmanFilter{makeDriftModel(), makeBoundedInitial()});
}

// Nor does one that infers the predicted covariance too, of an affine fix.
TEST(Allocation, UncertainPredictionUpdatesAllocateNothing)
{
    auto const model = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::outputSpace(Linear<2>{})
    );
    auto noise = makeWishart();
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    expectStepsAllocateNothing([&](int k) {
        filter.propagate(timeStep);
        EXPECT_TRUE(filter.update(observe(
            methods::variationalBayes(),
            model,
            fixAt(k),
            measurementNoise(noise, forgetting(0.98)),
            Emrys::uncertainPrediction()
        )));
    });
}

// Nor does an update robust to outliers, by StudentT noise or by Huber's loss.
TEST(Allocation, RobustUpdatesAllocateNothing)
{
    auto const heavy = makePositionFix(
        additiveNoise(Emrys::StudentT<Linear<2>>::create(Eigen::Vector2d::Zero(), nominalNoise, 4.0).value())
    );
    auto const gaussian =
        makePositionFix(additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), nominalNoise}));
    auto const robust = methods::mEstimator(Emrys::losses::huber());
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    expectStepsAllocateNothing([&](int k) {
        filter.propagate(timeStep);
        EXPECT_TRUE(filter.update(observe(methods::variationalBayes(), heavy, fixAt(k))));
        EXPECT_TRUE(filter.update(observe(robust, gaussian, fixAt(k))));
    });
}

// Nor does a step that takes SageHusa's Q and R and refines them.
TEST(Allocation, SageHusaStepsAllocateNothing)
{
    expectSageHusaStepsAllocateNothing<State>(
        KalmanFilter{makeModel(), makeInitial()},
        Matrix4{0.1 * Matrix4::Identity()}
    );
    auto const bounded = makeBoundedInitial();
    expectSageHusaStepsAllocateNothing<BoundedState>(
        KalmanFilter{makeDriftModel(), bounded},
        Eigen::MatrixXd{0.1 * Eigen::MatrixXd::Identity(5, 5)}
    );
}
