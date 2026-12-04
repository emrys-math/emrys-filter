#pragma once

// The definitions of the cases that mherb_benchmark.h declares, for the translation units that
// instantiate them, one per filter kind; mherb_benchmark.cpp says what each case computes.

#include "../harness.h"
#include "distance.h"
#include "emrys_ranging_kinds.h"
#include "mherb_benchmark.h"
#include "mherb_ranging.h"
#include "scenario.h"

#include <cstddef>
#include <cstdio>
#include <type_traits>

namespace Ranging::Mherb
{

/// Whether the two libraries' filters \a Kind agree in \a Scalar (cases.h): the EKF in double, and
/// the square-root EKF in both scalars. The other pairs are timed with a mark.
template <FilterKind Kind, typename Scalar>
constexpr bool Agrees = Kind == FilterKind::SqrtEkf || (Kind == FilterKind::Ekf && std::is_same_v<Scalar, double>);

/// The name of a filter, for the tables.
[[nodiscard]] inline char const *
nameOf(FilterKind kind)
{
    switch (kind)
    {
        case FilterKind::Ekf:
            return "EKF";
        case FilterKind::Ukf:
            return "UKF";
        case FilterKind::SqrtEkf:
            return "sqrt EKF";
        case FilterKind::SqrtUkf:
            return "sqrt UKF";
    }
    return "";
}

/// Benchmarks one case and prints its row, marked if the pair is one that does not agree. Reports
/// that the filters disagree, or that those of a marked pair are further apart than
/// disagreementBound, and returns false.
template <int D, int A, FilterKind Kind, typename Scalar>
[[nodiscard]] bool
benchmarkCase(Benchmark::Options const & options)
{
    using EmrysFilter = EmrysRangingKind<D, A, Kind, Scalar>;
    using MherbFilter = MherbRanging<D, A, Kind, Scalar>;
    auto const scenario = makeScenario<D, A>();
    auto const ranges = rangesIn<Scalar>(simulate(scenario, static_cast<int>(TrajectoryLength), 1));
    auto const mherbRanges = MherbFilter::rangesOf(ranges);
    auto const makeEmrys = [&] {
        return EmrysFilter{scenario};
    };
    auto const makeMherb = [&] {
        return MherbFilter{scenario};
    };
    auto const emrysStep = [&](EmrysFilter & filter, std::size_t k) {
        filter.predict();
        filter.update(ranges[k]);
    };
    auto const mherbStep = [&](MherbFilter & filter, std::size_t k) {
        filter.predict();
        filter.update(mherbRanges[k]);
    };

    // The comparison pass: one pass of each filter over the whole run, then a comparison.
    {
        auto emrys = makeEmrys();
        auto mherb = makeMherb();
        Benchmark::runSteps(emrys, emrysStep, 0, TrajectoryLength);
        Benchmark::runSteps(mherb, mherbStep, 0, TrajectoryLength);
        Distance const d = distance(emrys.mean(), emrys.covarianceLower(), mherb.mean(), mherb.covariance());
        Benchmark::consume(double(emrys.mean().sum() + mherb.mean().sum()));
        double const tolerance = Agrees<Kind, Scalar> ? agreementTolerance<Scalar> : disagreementBound;
        if (!(d.mean < tolerance && d.cov < tolerance))
        {
            std::printf(
                "%dD, %2d anchors, %s, %s: the filters %s (mean %.3g, covariance %.3g relative)\n",
                D,
                A,
                nameOf(Kind),
                scalarName<Scalar>(),
                Agrees<Kind, Scalar> ? "disagree" : "are further apart than a marked pair may be",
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
    auto mherb = Benchmark::Replay{makeMherb, mherbStep, TrajectoryLength};
    Benchmark::PairTiming const timing = Benchmark::timePair(options, emrys, mherb);
    Benchmark::consume(double(emrys.filter().mean().sum() + mherb.filter().mean().sum()));

    char label[LabelWidth + 1];
    std::snprintf(
        label,
        sizeof label,
        "%dD %3d   %-9s %-6s%s",
        D,
        A,
        nameOf(Kind),
        scalarName<Scalar>(),
        Agrees<Kind, Scalar> ? "" : " *"
    );
    Benchmark::printRow(label, LabelWidth, timing);
    return true;
}

template <int D, int A, FilterKind Kind>
bool
benchmarkKind(Benchmark::Options const & options)
{
    bool const inDouble = benchmarkCase<D, A, Kind, double>(options);
    bool const inFloat = benchmarkCase<D, A, Kind, float>(options);
    return inDouble && inFloat;
}

template <int D, int A>
void
floatRow()
{
    auto const scenario = makeScenario<D, A>();
    auto const run = simulate(scenario, static_cast<int>(TrajectoryLength), 1);
    auto const floatRanges = rangesIn<float>(run);
    auto const mherbRanges = MherbRanging<D, A, FilterKind::Ekf, float>::rangesOf(floatRanges);
    auto reference = EmrysRangingKind<D, A, FilterKind::Ekf>{scenario};
    auto emrys = EmrysRangingKind<D, A, FilterKind::Ekf, float>{scenario};
    auto mherb = MherbRanging<D, A, FilterKind::Ekf, float>{scenario};
    auto worstEmrys = Distance{0, 0};
    auto worstMherb = Distance{0, 0};
    for (std::size_t k = 0; k < TrajectoryLength; ++k)
    {
        reference.predict();
        emrys.predict();
        mherb.predict();
        reference.update(run.ranges[k]);
        emrys.update(floatRanges[k]);
        mherb.update(mherbRanges[k]);
        auto const refCov = reference.covarianceLower();
        worstEmrys = largerOf(worstEmrys, distance(emrys.mean(), emrys.covarianceLower(), reference.mean(), refCov));
        worstMherb = largerOf(worstMherb, distance(mherb.mean(), mherb.covariance(), reference.mean(), refCov));
    }
    std::printf(
        "%dD %3d    %10.2e %10.2e    %10.2e %10.2e\n",
        D,
        A,
        worstEmrys.mean,
        worstEmrys.cov,
        worstMherb.mean,
        worstMherb.cov
    );
    std::fflush(stdout);
}

template <int D, int A, FilterKind Kind>
Distance
largestDifference()
{
    auto const scenario = makeScenario<D, A>();
    auto const ranges = rangesIn<double>(simulate(scenario, static_cast<int>(TrajectoryLength), 1));
    auto const mherbRanges = MherbRanging<D, A, Kind>::rangesOf(ranges);
    auto emrys = EmrysRangingKind<D, A, Kind>{scenario};
    auto mherb = MherbRanging<D, A, Kind>{scenario};
    auto worst = Distance{0, 0};
    for (std::size_t k = 0; k < TrajectoryLength; ++k)
    {
        emrys.predict();
        mherb.predict();
        emrys.update(ranges[k]);
        mherb.update(mherbRanges[k]);
        worst = largerOf(worst, distance(mherb.mean(), mherb.covariance(), emrys.mean(), emrys.covarianceLower()));
    }
    return worst;
}

template <int D, int A, FilterKind Kind>
void
floatUnscentedRow()
{
    auto const scenario = makeScenario<D, A>();
    auto const run = simulate(scenario, static_cast<int>(TrajectoryLength), 1);
    auto const floatRanges = rangesIn<float>(run);
    auto const mherbRanges = MherbRanging<D, A, Kind>::rangesOf(rangesIn<double>(run));
    auto const mherbFloatRanges = MherbRanging<D, A, Kind, float>::rangesOf(floatRanges);
    // The step of a filter that takes its ranges from \a ranges.
    auto const stepBy = [](auto const & ranges) {
        return [&ranges](auto & filter, std::size_t k) {
            filter.predict();
            filter.update(ranges[k]);
        };
    };
    auto emrys = EmrysRangingKind<D, A, Kind, float>{scenario};
    auto emrysDouble = EmrysRangingKind<D, A, Kind>{scenario};
    Distance const ofEmrys =
        largestDistance(emrys, stepBy(floatRanges), emrysDouble, stepBy(run.ranges), TrajectoryLength);
    auto mherb = MherbRanging<D, A, Kind, float>{scenario};
    auto mherbDouble = MherbRanging<D, A, Kind>{scenario};
    Distance const ofMherb =
        largestDistance(mherb, stepBy(mherbFloatRanges), mherbDouble, stepBy(mherbRanges), TrajectoryLength);
    std::printf(
        "%dD %3d    %10.2e %10.2e    %10.2e %10.2e\n",
        D,
        A,
        ofEmrys.mean,
        ofEmrys.cov,
        ofMherb.mean,
        ofMherb.cov
    );
    std::fflush(stdout);
}

}  // namespace Ranging::Mherb
