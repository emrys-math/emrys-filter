// The invariant filter benchmark: times the EmrysFilter right-invariant EKF of emrys_invariant.h, whose models
// return their Jacobians and so differentiate nothing, against the plain-Eigen one of eigen_invariant.h, and
// reports the ratio of their time per step, a propagation by the twist and an update by each of four sightings. It
// does so twice: against the plain-Eigen EKF that factorizes the innovation covariance as the library does, which
// measures the library's overhead, and then against the one that factorizes it by Eigen's LLT, as a user of Eigen
// writes it.
//
// It first runs the three filters through the same simulated run and checks that they agree, as the agreement test
// does, and stops if they don't: a timing of two different filters means nothing. It then times batches of steps
// through the pair driver of harness.h, alternating between the two filters, and reports the median, 99th
// percentile, and worst batch as nanoseconds per step.
//
// With --count, it only runs the agreement pass, one pass of each filter through runSteps over the whole run, for
// Callgrind:
//
//     valgrind --tool=callgrind --toggle-collect='*runSteps*' emrys_filter_invariant_benchmark --count
//
// Each instantiation of runSteps then carries the instructions of TrajectoryLength steps of one filter.

#include "../harness.h"
#include "eigen_invariant.h"
#include "emrys_invariant.h"
#include "scenario.h"

#include <cstddef>
#include <cstdio>

namespace
{

using Benchmark::Options;
using Invariant::EigenInvariant;
using Invariant::EmrysInvariant;
using Invariant::Factorization;

/// The steps in a simulated run; a timed filter starts over from the initial estimate at its end.
constexpr std::size_t TrajectoryLength = 1000;

/// The width of the table's first column.
constexpr int LabelWidth = 8;

/// Whether \a eigen ended the run where \a emrys did, to 1e-9; reports the differences when it did not.
template <typename Reference>
[[nodiscard]] bool
agree(EmrysInvariant const & emrys, Reference const & eigen)
{
    auto const & mean = emrys.state().mean();
    double const poseError = Emrys::minus(EmrysInvariant::State{}, mean, eigen.mean()).norm();
    Invariant::Scenario::DifferenceMatrix const bodyCov = eigen.bodyCovariance();
    Invariant::Scenario::DifferenceMatrix const difference =
        (emrys.state().covarianceLower() - bodyCov).template triangularView<::Eigen::Lower>();
    double const covError = difference.norm() / bodyCov.norm();
    Benchmark::consume(mean.sum() + eigen.mean().sum());
    if (poseError < 1e-9 && covError < 1e-9)
    {
        return true;
    }
    std::printf("the filters disagree (pose %.3g, covariance %.3g relative)\n", poseError, covError);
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
    auto const makeEigen = [&] {
        return EigenInvariant<>{scenario};
    };
    auto const makeEigenLlt = [&] {
        return EigenInvariant<Factorization::EigenLlt>{scenario};
    };
    auto const step = [&](auto & filter, std::size_t k) {
        filter.propagate(run.twist[k]);
        filter.update(run.sightings[k]);
    };

    // The agreement pass: one pass of each filter over the whole run, then a comparison.
    {
        auto emrys = makeEmrys();
        auto eigen = makeEigen();
        auto eigenLlt = makeEigenLlt();
        Benchmark::runSteps(emrys, step, 0, TrajectoryLength);
        Benchmark::runSteps(eigen, step, 0, TrajectoryLength);
        Benchmark::runSteps(eigenLlt, step, 0, TrajectoryLength);
        bool const agrees = agree(emrys, eigen);
        bool const agreesByLlt = agree(emrys, eigenLlt);
        if (!(agrees && agreesByLlt))
        {
            return 1;
        }
    }
    if (options.count)
    {
        return 0;
    }

    Benchmark::printPreamble("Invariant EKF on SE(3)");
    std::printf(
        "Nanoseconds per step (a propagation by the twist and four sightings), %d batches of each filter.\n\n",
        options.samples
    );
    std::printf("Ratio: EmrysFilter's time over Eigen's.\n\n");

    auto emrys = Benchmark::Replay{makeEmrys, step, TrajectoryLength};
    auto eigen = Benchmark::Replay{makeEigen, step, TrajectoryLength};
    auto eigenLlt = Benchmark::Replay{makeEigenLlt, step, TrajectoryLength};
    Benchmark::PairTiming const timing = Benchmark::timePair(options, emrys, eigen);
    Benchmark::PairTiming const lltTiming = Benchmark::timePair(options, emrys, eigenLlt);
    Benchmark::consume(
        emrys.filter().state().mean().sum() + eigen.filter().mean().sum() + eigenLlt.filter().mean().sum()
    );
    Benchmark::printColumns("Eigen", LabelWidth);
    Benchmark::printRow("written", LabelWidth, timing);
    Benchmark::printRow("LLT", LabelWidth, lltTiming);
    return 0;
}
