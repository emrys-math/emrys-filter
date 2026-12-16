// The invariant filter's benchmark against kalmanif: times EmrysFilter's right-invariant EKF of emrys_invariant.h
// against kalmanif's of kalmanif_invariant.h, a step being a propagation by the twist and an update by each
// landmark's sighting, and reports the ratio of their times (docs/design/benchmarks.md, section 2b).
//
// It first drives both filters through the same simulated run and stops if they don't agree to 1e-9, as
// kalmanif_agreement.cpp requires: a timing of two different filters means nothing.
//
// With --count, it only runs that pass, one pass of each filter through runSteps over the whole run, for Callgrind:
//
//     valgrind --tool=callgrind --toggle-collect='*runSteps*' emrys_filter_kalmanif_benchmark --count

#include "../harness.h"
#include "emrys_invariant.h"
#include "kalmanif_invariant.h"
#include "scenario.h"

#include <EmrysFilter/Spaces/Space.h>

#include <cstddef>
#include <cstdio>

namespace
{

using Benchmark::Options;
using Invariant::EmrysInvariant;
using Invariant::Scenario;
using Invariant::Kalmanif::KalmanifInvariant;

/// The steps in a simulated run; a timed filter starts over from the initial estimate at its end.
constexpr std::size_t TrajectoryLength = 1000;

/// The width of the table's first column.
constexpr int LabelWidth = 8;

/// Whether \a kalmanif ended the run where \a emrys did, to 1e-9; reports the differences when it did not.
[[nodiscard]] bool
agree(EmrysInvariant const & emrys, KalmanifInvariant const & kalmanif)
{
    auto const space = EmrysInvariant::State{};
    double const poseError = Emrys::minus(space, emrys.state().mean(), kalmanif.mean()).norm();
    Scenario::DifferenceMatrix const cov = kalmanif.covariance();
    Scenario::DifferenceMatrix const difference =
        (emrys.state().covarianceLower() - cov).triangularView<Eigen::Lower>();
    double const covError = difference.norm() / cov.norm();
    Benchmark::consume(emrys.state().mean().sum() + kalmanif.mean().sum());
    if (poseError < 1e-9 && covError < 1e-9)
    {
        return true;
    }
    std::printf("The filters disagree (pose %.3g, covariance %.3g relative); nothing is timed.\n", poseError, covError);
    return false;
}

}  // namespace

int
main(int argc, char ** argv)
{
    auto options = Options{};
    if (!Benchmark::parse(argc, argv, options))
    {
        Benchmark::printUsage(argv[0]);
        return 2;
    }
    auto const scenario = Invariant::makeScenario();
    auto const run = Invariant::simulate(scenario, static_cast<int>(TrajectoryLength), 1);
    auto const makeEmrys = [&] {
        return EmrysInvariant{scenario};
    };
    auto const makeKalmanif = [&] {
        return KalmanifInvariant{scenario};
    };
    auto const step = [&](auto & filter, std::size_t k) {
        filter.propagate(run.twist[k]);
        filter.update(run.sightings[k]);
    };
    {
        auto emrys = makeEmrys();
        auto kalmanif = makeKalmanif();
        Benchmark::runSteps(emrys, step, 0, TrajectoryLength);
        Benchmark::runSteps(kalmanif, step, 0, TrajectoryLength);
        if (!agree(emrys, kalmanif))
        {
            return 1;
        }
    }
    if (options.count)
    {
        return 0;
    }
    Benchmark::printPreamble("Right-invariant EKF on SE(3)", "kalmanif");
    std::printf(
        "Nanoseconds per step (a propagation and an update by each of %zu landmarks), %d batches of each filter.\n\n",
        Invariant::LandmarkCount,
        options.samples
    );
    auto emrys = Benchmark::Replay{makeEmrys, step, TrajectoryLength};
    auto kalmanif = Benchmark::Replay{makeKalmanif, step, TrajectoryLength};
    Benchmark::PairTiming const timing = Benchmark::timePair(options, emrys, kalmanif);
    Benchmark::consume(emrys.filter().state().mean().sum() + kalmanif.filter().mean().sum());
    Benchmark::printColumns("filter", LabelWidth, "kalmanif");
    Benchmark::printRow("IEKF", LabelWidth, timing);
    return 0;
}
