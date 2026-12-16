// The attitude UKF benchmark: times EmrysFilter's unscented Kalman filter of emrys_attitude_ukf.h against sfwa/ukf's
// of sfwa_attitude.h, a step being a propagation through the gyroscope and an update by both reference vectors
// together, and reports the ratio of their times (docs/design/benchmarks.md, section 2).
//
// The pair is timed with a mark: sfwa/ukf's update does not carry the covariance to the moved mean, where
// EmrysFilter's does, and sfwa_agreement.cpp shows that this is the only difference. So the runner first drives both
// filters through the same simulated run, prints how far apart they end up relative to the library's standard
// deviations, and stops if they are further apart than that test allows.
//
// With --count, it only runs that pass, one pass of each filter through runSteps over the whole run, for Callgrind:
//
//     valgrind --tool=callgrind --toggle-collect='*runSteps*' emrys_filter_sfwa_benchmark --count

#include "../harness.h"
#include "emrys_attitude_ukf.h"
#include "scenario.h"
#include "sfwa_attitude.h"

#include <cmath>
#include <cstddef>
#include <cstdio>

namespace
{

using Benchmark::Options;
using Orientation::Scenario;
using Orientation::Sfwa::SfwaAttitude;
using Orientation::Unscented::EmrysAttitudeUkf;

/// The steps in a simulated run; a timed filter starts over from the initial estimate at its end.
constexpr std::size_t TrajectoryLength = 1000;

/// The width of the table's first column.
constexpr int LabelWidth = 8;

/// Whether \a sfwa ended the run within a quarter of \a emrys's standard deviation in the attitude and a tenth in the
/// bias, as sfwa_agreement.cpp requires over the run; prints the distances either way.
[[nodiscard]] bool
staysClose(EmrysAttitudeUkf const & emrys, SfwaAttitude const & sfwa)
{
    auto const & mean = emrys.state().mean();
    auto const attitude = Eigen::Quaterniond{Eigen::Vector4d{mean.head<4>()}};
    Scenario::DifferenceMatrix const p = emrys.state().covarianceLower();
    double const attitudeSigmas = Emrys::UnitQuaternion<>::log(sfwa.attitude().conjugate() * attitude).norm()
                                / std::sqrt(p.topLeftCorner<3, 3>().trace());
    double const biasSigmas = (mean.tail<3>() - sfwa.bias()).norm() / std::sqrt(p.bottomRightCorner<3, 3>().trace());
    Benchmark::consume(mean.sum() + sfwa.attitude().w());
    std::printf(
        "At the run's end sfwa/ukf's estimate is %.3g of EmrysFilter's standard deviation from it in the attitude and "
        "%.3g in the bias.\n",
        attitudeSigmas,
        biasSigmas
    );
    return attitudeSigmas < 0.25 && biasSigmas < 0.1;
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
    auto const scenario = Orientation::makeScenario();
    auto const run = Orientation::simulate(scenario, static_cast<int>(TrajectoryLength), 1);
    auto const makeEmrys = [&] {
        return EmrysAttitudeUkf{scenario};
    };
    auto const makeSfwa = [&] {
        return SfwaAttitude{scenario};
    };
    auto const step = [&](auto & filter, std::size_t k) {
        filter.propagate(run.gyro[k]);
        filter.update(run.gravity[k], run.magneticField[k]);
    };
    if (!options.count)
    {
        Benchmark::printPreamble("Attitude UKF", "sfwa/ukf");
        std::printf(
            "Nanoseconds per step (a propagation and an update by both reference vectors), %d batches of each "
            "filter.\n\n",
            options.samples
        );
        std::printf(
            "* The pair does not agree, and the difference is sfwa/ukf's: its update does not carry the covariance to "
            "the moved mean.\n"
        );
    }
    {
        auto emrys = makeEmrys();
        auto sfwa = makeSfwa();
        Benchmark::runSteps(emrys, step, 0, TrajectoryLength);
        Benchmark::runSteps(sfwa, step, 0, TrajectoryLength);
        if (!staysClose(emrys, sfwa))
        {
            std::printf("The filters are further apart than sfwa_agreement.cpp allows; nothing is timed.\n");
            return 1;
        }
    }
    if (options.count)
    {
        return 0;
    }
    std::printf("\n");
    auto emrys = Benchmark::Replay{makeEmrys, step, TrajectoryLength};
    auto sfwa = Benchmark::Replay{makeSfwa, step, TrajectoryLength};
    Benchmark::PairTiming const timing = Benchmark::timePair(options, emrys, sfwa);
    Benchmark::consume(emrys.filter().state().mean().sum() + sfwa.filter().attitude().w());
    Benchmark::printColumns("filter", LabelWidth, "sfwa/ukf");
    Benchmark::printRow("UKF*", LabelWidth, timing);
    return 0;
}
