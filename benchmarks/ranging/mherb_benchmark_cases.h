#pragma once

// The definitions of the cases and runs that mherb_benchmark.h declares, for the translation
// units that instantiate them, one per filter kind and scalar; mherb_benchmark.cpp says what each
// case computes.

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

/// Whether the two libraries' filters \a Kind agree in \a Scalar at the size \a P (cases.h): the EKF in double and,
/// at the small size, in float, and the square-root EKF in both scalars. The other pairs are timed with a mark.
template <typename P, FilterKind Kind, typename Scalar>
constexpr bool Agrees =
    Kind == FilterKind::SqrtEkf
    || (Kind == FilterKind::Ekf && (std::is_same_v<Scalar, double> || std::is_same_v<P, Ranging::Small>));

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
        case FilterKind::UdEkf:
            return "U-D EKF";
    }
    return "";
}

template <typename P, FilterKind Kind, typename Scalar>
bool
benchmarkCase(Benchmark::Options const & options)
{
    using EmrysFilter = EmrysRangingKind<P, Kind, Scalar>;
    using MherbFilter = MherbRanging<P, Kind, Scalar>;
    auto const scenario = makeScenarioOf<P>();
    auto const ranges = rangesIn<Scalar>(simulate(scenario, static_cast<int>(TrajectoryLength), 1));
    auto const mherbRanges = MherbFilter::rangesOf(ranges);
    auto const makeEmrys = [&] {
        return EmrysFilter{scenario};
    };
    auto const makeMherb = [&] {
        return MherbFilter{scenario};
    };
    auto const emrysStep = [&](EmrysFilter & filter, std::size_t k) {
        filter.propagate();
        filter.update(ranges[k]);
    };
    auto const mherbStep = [&](MherbFilter & filter, std::size_t k) {
        filter.propagate();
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
        double const tolerance = Agrees<P, Kind, Scalar> ? agreementTolerance<Scalar> : disagreementBound;
        if (!(d.mean < tolerance && d.cov < tolerance))
        {
            std::printf(
                "%dD, %2d anchors, %s, %s: the filters %s (mean %.3g, covariance %.3g relative)\n",
                P::Dimension,
                P::AnchorCount,
                nameOf(Kind),
                scalarName<Scalar>(),
                Agrees<P, Kind, Scalar> ? "disagree" : "are further apart than a marked pair may be",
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
        P::Dimension,
        P::AnchorCount,
        nameOf(Kind),
        scalarName<Scalar>(),
        Agrees<P, Kind, Scalar> ? "" : " *"
    );
    Benchmark::printRow(label, LabelWidth, timing);
    return true;
}

/// The run of \a Filter, built from the scenario, over \a ranges.
template <typename Filter, typename ScenarioType, typename Ranges>
[[nodiscard]] Run
runOf(ScenarioType const & scenario, Ranges const & ranges)
{
    auto filter = Filter{scenario};
    auto run = Run{};
    run.means.reserve(TrajectoryLength);
    run.covariances.reserve(TrajectoryLength);
    for (std::size_t k = 0; k < TrajectoryLength; ++k)
    {
        filter.propagate();
        filter.update(ranges[k]);
        run.means.push_back(filter.mean().template cast<double>());
        run.covariances.push_back(covarianceOf(filter).template cast<double>());
    }
    return run;
}

template <typename P, FilterKind Kind, typename Scalar>
Run
emrysRun()
{
    auto const scenario = makeScenarioOf<P>();
    auto const ranges = rangesIn<Scalar>(simulate(scenario, static_cast<int>(TrajectoryLength), 1));
    return runOf<EmrysRangingKind<P, Kind, Scalar>>(scenario, ranges);
}

template <typename P, FilterKind Kind, typename Scalar>
Run
mherbRun()
{
    using MherbFilter = MherbRanging<P, Kind, Scalar>;
    auto const scenario = makeScenarioOf<P>();
    auto const ranges = rangesIn<Scalar>(simulate(scenario, static_cast<int>(TrajectoryLength), 1));
    return runOf<MherbFilter>(scenario, MherbFilter::rangesOf(ranges));
}

}  // namespace Ranging::Mherb
