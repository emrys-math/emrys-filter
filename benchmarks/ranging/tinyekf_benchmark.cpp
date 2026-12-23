// The ranging benchmark against TinyEKF: times EmrysFilter's EKF of emrys_ranging_kinds.h against
// TinyEKF's of tinyekf_ranging.h, at the three sizes of scenario.h, with the
// analytic Jacobian, the only one TinyEKF has, and reports the ratio of their time per
// propagate-update step. TinyEKF is written for microcontrollers, where the claim it backs is
// measured in code size and cycles (docs/design/benchmarks.md, claim 6); this runner is its desktop
// half, beside mherb_benchmark.cpp's table.
//
// Each case first runs both filters through the same simulated run and compares them, as
// tinyekf_agreement.cpp does, and stops if the comparison fails. It then times batches of steps
// through the pair driver of harness.h, alternating between the two filters. The pairs in double,
// and the small size in float, must agree (cases.h, TinyEkfAgreementCases). The two larger sizes in
// float, TinyEKF's default scalar, do not agree and are timed all the same, their rows marked
// [benchmarks], since tinyekf_agreement.cpp shows the difference to be TinyEKF's; they must stay
// within disagreementBound. A table follows
// for them: each library's float EKF's largest distance from the double EmrysFilter EKF over the
// run.
//
// With --count, it only runs the comparison pass of each pair, one pass of each filter through
// runSteps over the whole run, for Callgrind:
//
//     valgrind --tool=callgrind --toggle-collect='*runSteps*' emrys_filter_tinyekf_benchmark --count

#include "../harness.h"
#include "distance.h"
#include "emrys_ranging_kinds.h"
#include "scenario.h"
#include "tinyekf_ranging.h"

#include <cstddef>
#include <cstdio>
#include <type_traits>

namespace
{

using Benchmark::Options;
using Ranging::Distance;

/// The steps in a simulated run; a timed filter starts over from the initial estimate at its end.
constexpr std::size_t TrajectoryLength = 1000;

/// The width of the distance tables' first column: the dimension and the anchor count.
constexpr int LabelWidth = 8;

/// The width of the timing table's first column: the dimension, the anchor count, the scalar, and
/// the mark of a pair that does not agree.
constexpr int TimingLabelWidth = 17;

/// Benchmarks one case in \a Scalar and prints its row, marked in float at the two larger sizes, in which the pair does
/// not agree (cases.h, TinyEkfDisagreementCases). Reports that the filters of a pair that agrees disagree, or that
/// those of a marked pair are further apart than disagreementBound, and returns false.
template <typename P, typename Scalar>
[[nodiscard]] bool
benchmarkCase(Options const & options)
{
    using EmrysFilter = Ranging::EmrysRangingKind<P, Ranging::FilterKind::Ekf, Scalar>;
    using TinyFilter = Ranging::TinyEkfRanging<P, Scalar>;
    constexpr bool Agrees = std::is_same_v<Scalar, double> || std::is_same_v<P, Ranging::Small>;
    auto const scenario = Ranging::makeScenarioOf<P>();
    auto const ranges = Ranging::rangesIn<Scalar>(Ranging::simulate(scenario, static_cast<int>(TrajectoryLength), 1));
    auto const makeEmrys = [&] {
        return EmrysFilter{scenario};
    };
    auto const makeTiny = [&] {
        return TinyFilter{scenario};
    };
    auto const emrysStep = [&](EmrysFilter & filter, std::size_t k) {
        filter.propagate();
        filter.update(ranges[k]);
    };
    auto const tinyStep = [&](TinyFilter & filter, std::size_t k) {
        filter.propagate();
        filter.update(ranges[k]);
    };

    // The comparison pass: one pass of each filter over the whole run, then a comparison.
    {
        auto emrys = makeEmrys();
        auto tiny = makeTiny();
        Benchmark::runSteps(emrys, emrysStep, 0, TrajectoryLength);
        Benchmark::runSteps(tiny, tinyStep, 0, TrajectoryLength);
        Distance const d = Ranging::distance(emrys.mean(), emrys.covarianceLower(), tiny.mean(), tiny.covariance());
        Benchmark::consume(double(emrys.mean().sum() + tiny.mean().sum()));
        double const tolerance = Agrees ? Ranging::agreementTolerance<Scalar> : Ranging::disagreementBound;
        if (!(d.mean < tolerance && d.cov < tolerance))
        {
            std::printf(
                "%dD, %2d anchors, %s: the filters %s (mean %.3g, covariance %.3g relative)\n",
                P::Dimension,
                P::AnchorCount,
                Ranging::scalarName<Scalar>(),
                Agrees ? "disagree" : "are further apart than a marked pair may be",
                d.mean,
                d.cov
            );
            return false;
        }
    }
    if (options.count)
    {
        return true;
    }

    auto emrys = Benchmark::Replay{makeEmrys, emrysStep, TrajectoryLength};
    auto tiny = Benchmark::Replay{makeTiny, tinyStep, TrajectoryLength};
    Benchmark::PairTiming const timing = Benchmark::timePair(options, emrys, tiny);
    Benchmark::consume(double(emrys.filter().mean().sum() + tiny.filter().mean().sum()));

    char label[TimingLabelWidth + 1];
    std::snprintf(
        label,
        sizeof label,
        "%dD %3d   %-6s%s",
        P::Dimension,
        P::AnchorCount,
        Ranging::scalarName<Scalar>(),
        Agrees ? "" : " *"
    );
    Benchmark::printRow(label, TimingLabelWidth, timing);
    return true;
}

/// Benchmarks the pair at a dimension and anchor count, in double and in float.
template <typename P>
[[nodiscard]] bool
benchmarkSize(Options const & options)
{
    bool const inDouble = benchmarkCase<P, double>(options);
    bool const inFloat = benchmarkCase<P, float>(options);
    return inDouble && inFloat;
}

/// Prints the row of the float table for one case: the largest distance of each library's float EKF
/// from the double EmrysFilter EKF over the run.
template <typename P>
void
floatRow()
{
    auto const scenario = Ranging::makeScenarioOf<P>();
    auto const run = Ranging::simulate(scenario, static_cast<int>(TrajectoryLength), 1);
    auto const floatRanges = Ranging::rangesIn<float>(run);
    auto reference = Ranging::EmrysRangingKind<P, Ranging::FilterKind::Ekf>{scenario};
    auto emrys = Ranging::EmrysRangingKind<P, Ranging::FilterKind::Ekf, float>{scenario};
    auto tiny = Ranging::TinyEkfRanging<P, float>{scenario};
    auto worstEmrys = Distance{0, 0};
    auto worstTiny = Distance{0, 0};
    for (std::size_t k = 0; k < TrajectoryLength; ++k)
    {
        reference.propagate();
        emrys.propagate();
        tiny.propagate();
        reference.update(run.ranges[k]);
        emrys.update(floatRanges[k]);
        tiny.update(floatRanges[k]);
        auto const refCov = reference.covarianceLower();
        worstEmrys = Ranging::largerOf(
            worstEmrys,
            Ranging::distance(emrys.mean(), emrys.covarianceLower(), reference.mean(), refCov)
        );
        worstTiny =
            Ranging::largerOf(worstTiny, Ranging::distance(tiny.mean(), tiny.covariance(), reference.mean(), refCov));
    }
    std::printf(
        "%dD %3d    %10.2e %10.2e    %10.2e %10.2e\n",
        P::Dimension,
        P::AnchorCount,
        worstEmrys.mean,
        worstEmrys.cov,
        worstTiny.mean,
        worstTiny.cov
    );
    std::fflush(stdout);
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
    if (!options.count)
    {
        Benchmark::printPreamble("Ranging EKF, analytic Jacobian", "TinyEKF");
        std::printf("Nanoseconds per propagate-update step, %d batches of each filter per case.\n\n", options.samples);
        std::printf("Case: dimension and anchor count. Ratio: EmrysFilter's time over TinyEKF's.\n");
        std::printf("* The pair does not agree, and the difference is TinyEKF's: the float table below gives it.\n\n");
        Benchmark::printColumns("case     scalar", TimingLabelWidth, "TinyEKF");
    }

    bool ok = true;
    ok = benchmarkSize<Ranging::Small>(options) && ok;
    ok = benchmarkSize<Ranging::Middle>(options) && ok;
    ok = benchmarkSize<Ranging::Large>(options) && ok;
    if (options.count)
    {
        return ok ? 0 : 1;
    }

    std::printf(
        "\nThe EKF in float: the largest distance from the double EmrysFilter EKF over %zu steps, ",
        TrajectoryLength
    );
    std::printf("relative to the size of its mean and of its covariance.\n\n");
    std::printf("%-*s    %-21s    %s\n", LabelWidth, "", "EmrysFilter", "TinyEKF");
    std::printf("%-*s    %10s %10s    %10s %10s\n", LabelWidth, "case", "mean", "covariance", "mean", "covariance");
    floatRow<Ranging::Small>();
    floatRow<Ranging::Middle>();
    floatRow<Ranging::Large>();
    return ok ? 0 : 1;
}
