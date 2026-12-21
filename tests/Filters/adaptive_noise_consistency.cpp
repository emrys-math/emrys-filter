// The consistency of a Kalman filter that adapts its noise as it runs (decisions.md [adaptive-noise]), by the Monte
// Carlo NEES test of Models/Consistency.h: given the true noise as its prior, an InverseWishart or an InverseGamma
// stays near it and the filter is consistent; from a tenth of the true R, the adapted filter's estimate reaches R and
// it becomes consistent where the filter that keeps the wrong R stays overconfident; and from a hundredth of the true
// Q, SageHusa's filter errs less than the one that keeps the wrong Q and is underconfident, as its guard makes it.
// Headers under test: Models/AdaptiveNoise.h, Models/Methods.h, Filters/SageHusa.h.

#include <EmrysFilter/Distributions/InverseGamma.h>
#include <EmrysFilter/Distributions/InverseWishart.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SageHusa.h>
#include <EmrysFilter/Models/AdaptiveNoise.h>
#include <EmrysFilter/Models/Consistency.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Simulation.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"

#include <cmath>
#include <random>

using namespace EmrysTest::FormFilters;

using Emrys::Consistency;
using Emrys::forgetting;
using Emrys::InverseGamma;
using Emrys::InverseWishart;
using Emrys::KalmanFilter;
using Emrys::measurementNoise;
using Emrys::processNoise;
using Emrys::SageHusa;

using Monitor = Emrys::NeesMonitor<Emrys::Cumulative>;

namespace
{

constexpr int runCount = 200;

// The two-sided probability of each verdict: wide, since the standard libraries draw different normals from one seed.
constexpr double verdictProbability = 0.9999;

Eigen::Matrix2d const diagonalFixNoise{{1.0, 0.0}, {0.0, 0.5}};

// A fix of the position with no noise of its own, which each call gives.
auto const bareFix = measurementModel(
    [](auto const & inSpace, auto const &, auto const & x) {
        return block<Position>(inSpace, x);
    },
    reads(path<Position>),
    outputSpace(Linear<2>{})
);

// Runs runCount targets of the constant-velocity model for steps steps each, with a fix of noise r at each step.
// begin() starts a run's filters, step(z) steps them with the fix z, and end(truth) scores them at the last step, so
// that the values a monitor sums are independent.
template <typename Begin, typename Step, typename End>
void
simulateRuns(Eigen::Matrix2d const & r, int steps, Begin begin, Step step, End end)
{
    auto rng = std::mt19937_64{44};
    auto const model = makeModel();
    auto const prior = makeInitial();
    auto const initial = prior.toDensity().value();
    auto const noiseParams = GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), r};
    auto const noise = noiseParams.toDensity().value();
    for (int run = 0; run < runCount; ++run)
    {
        Vector4 truth = Emrys::drawSample(initial, rng);
        begin();
        for (int k = 0; k < steps; ++k)
        {
            truth = Emrys::simulate(State{}, truth, model, timeStep, rng);
            step(Eigen::Vector2d{truth.head<2>() + Emrys::drawSample(noise, rng)});
        }
        end(truth);
    }
}

// The R that an adapted update used last: V / (nu - p - 1) for an inverse Wishart, beta / alpha for the inverse gammas.
Eigen::Matrix2d
estimateOf(InverseWishart<Linear<2>> const & noise)
{
    return noise.mean();
}

Eigen::Matrix2d
estimateOf(InverseGamma<Linear<2>> const & noise)
{
    return noise.scale().cwiseQuotient(noise.shape()).asDiagonal();
}

// What a filter that adapts R from a prior came to over the runs: its NEES, and its estimates' mean over the runs.
struct Adapted
{
    Monitor nees;
    Eigen::Matrix2d meanEstimate = Eigen::Matrix2d::Zero();
};

// The filter that adapts R from prior with the forgetting factor rho, over 60 steps of fixes of noise r.
template <typename Prior>
Adapted
adaptOver(Eigen::Matrix2d const & r, Prior const & prior, double rho)
{
    auto const method = methods::variationalBayes(methods::linearized(), {.iterations = 3});
    auto result = Adapted{};
    auto noise = prior;
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    simulateRuns(
        r,
        60,
        [&] {
            noise = prior;
            filter = KalmanFilter{makeModel(), makeInitial()};
        },
        [&](Eigen::Vector2d const & fix) {
            filter.propagate(timeStep);
            EXPECT_TRUE(filter.update(observe(method, bareFix, fix, measurementNoise(noise, forgetting(rho)))));
        },
        [&](Vector4 const & truth) {
            result.nees.add(truth, filter.state());
            result.meanEstimate += estimateOf(noise) / runCount;
        }
    );
    return result;
}

double
relativeError(Eigen::Matrix2d const & estimate, Eigen::Matrix2d const & r)
{
    return (estimate - r).norm() / r.norm();
}

// The constant-velocity model's Q over one step.
Matrix4
processCovariance(double density)
{
    Eigen::Matrix2d const identity = Eigen::Matrix2d::Identity();
    Matrix4 q;
    q << identity * std::pow(timeStep, 3) / 3.0, identity * std::pow(timeStep, 2) / 2.0,
        identity * std::pow(timeStep, 2) / 2.0, identity * timeStep;
    return density * q;
}

}  // namespace

// From a prior whose mean is the true R, worth 10 measurements, with no forgetting, the estimates stay at R, and the
// NEES of 200 runs at the 60th step is consistent. The estimates' mean over the runs is biased by the variational
// approximation, not zero: a numpy prototype of the algorithms over 100 sets of 200 runs put it at most 0.07 from R for
// the inverse Wishart and 0.11 for the inverse gammas, relative to R's norm, and the bound is about twice that.
TEST(AdaptiveNoiseConsistency, APriorAtTheTrueNoiseStaysThereAndIsConsistent)
{
    auto const wishart =
        adaptOver(fixNoise, InverseWishart<Linear<2>>::fromMeanAndDegreesOfFreedom(fixNoise, 10.0).value(), 1.0);
    EXPECT_LT(relativeError(wishart.meanEstimate, fixNoise), 0.2) << wishart.meanEstimate;
    EXPECT_EQ(wishart.nees.verdict(verdictProbability), Consistency::Consistent) << wishart.nees.average().value();

    auto const gamma = adaptOver(
        diagonalFixNoise,
        InverseGamma<Linear<2>>::fromMeanAndDegreesOfFreedom(diagonalFixNoise.diagonal(), 10.0),
        1.0
    );
    EXPECT_LT(relativeError(gamma.meanEstimate, diagonalFixNoise), 0.2) << gamma.meanEstimate;
    EXPECT_EQ(gamma.nees.verdict(verdictProbability), Consistency::Consistent) << gamma.nees.average().value();
}

// From a prior at a tenth of R, worth 6 measurements and faded by 0.9 a step, the estimate reaches R and the filter is
// consistent by the 60th step, while the filter that keeps a tenth of R is overconfident there. The start is 0.9 from
// R relative to its norm; the prototype's estimates end at most 0.24 from it.
TEST(AdaptiveNoiseConsistency, AnAdaptedNoiseRecoversFromAWrongR)
{
    Eigen::Matrix2d const wrong = 0.1 * fixNoise;
    auto const adapted =
        adaptOver(fixNoise, InverseWishart<Linear<2>>::fromMeanAndDegreesOfFreedom(wrong, 6.0).value(), 0.9);
    EXPECT_LT(relativeError(adapted.meanEstimate, fixNoise), 0.4) << adapted.meanEstimate;
    EXPECT_EQ(adapted.nees.verdict(verdictProbability), Consistency::Consistent) << adapted.nees.average().value();

    auto kept = Monitor{};
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    simulateRuns(
        fixNoise,
        60,
        [&] {
            filter = KalmanFilter{makeModel(), makeInitial()};
        },
        [&](Eigen::Vector2d const & fix) {
            filter.propagate(timeStep);
            EXPECT_TRUE(filter.update(observe(methods::linearized(), bareFix, fix, measurementNoise(wrong))));
        },
        [&](Vector4 const & truth) {
            kept.add(truth, filter.state());
        }
    );
    EXPECT_EQ(kept.verdict(verdictProbability), Consistency::Overconfident) << kept.average().value();
}

// From a hundredth of the true Q, the filter that keeps it is overconfident, and SageHusa's has about half its error.
// SageHusa's is not consistent but underconfident: its guard drops the term F P F^T that the original recursion
// subtracts, so its Q holds the propagated covariance as well as the process noise.
TEST(AdaptiveNoiseConsistency, SageHusaRecoversFromAWrongQAndIsUnderconfident)
{
    constexpr double wrongDensity = 0.01 * accelDensity;
    auto const start = SageHusa<State, Linear<2>>{processCovariance(wrongDensity), fixNoise, 0.97};
    auto adaptive = start;
    auto adapting = KalmanFilter{makeModel(), makeInitial()};
    auto keeping = KalmanFilter{makeModel(wrongDensity), makeInitial()};
    auto adapted = Monitor{};
    auto kept = Monitor{};
    double adaptedSquared = 0.0;
    double keptSquared = 0.0;
    simulateRuns(
        fixNoise,
        30,
        [&] {
            adaptive = start;
            adapting = KalmanFilter{makeModel(), makeInitial()};
            keeping = KalmanFilter{makeModel(wrongDensity), makeInitial()};
        },
        [&](Eigen::Vector2d const & fix) {
            adapting.propagate(timeStep, processNoise(adaptive.processNoise()));
            EXPECT_TRUE(adaptive.update(adapting, methods::linearized(), bareFix, fix));
            keeping.propagate(timeStep);
            EXPECT_TRUE(keeping.update(makeFix(fix)));
        },
        [&](Vector4 const & truth) {
            adapted.add(truth, adapting.state());
            kept.add(truth, keeping.state());
            adaptedSquared += (truth - adapting.state().mean()).squaredNorm();
            keptSquared += (truth - keeping.state().mean()).squaredNorm();
        }
    );
    EXPECT_EQ(kept.verdict(verdictProbability), Consistency::Overconfident) << kept.average().value();
    EXPECT_EQ(adapted.verdict(verdictProbability), Consistency::Underconfident) << adapted.average().value();
    EXPECT_LT(std::sqrt(adaptedSquared), 0.7 * std::sqrt(keptSquared));
}
