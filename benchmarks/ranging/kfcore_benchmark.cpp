// The ranging benchmark against KFCore: times EmrysFilter's U-D EKF of emrys_ranging_kinds.h
// against KFCore's of kfcore_ranging.h, over the planar and spatial cases of benchmark.cpp, in
// float, the only scalar KFCore has, with the analytic Jacobian, the only one it has, and reports
// the ratio of their time per propagate-update step, with EmrysFilter given the ranges' noise as a
// dense matrix and by its variances (decisions.md [diagonal-noise]), since KFCore takes R by its
// diagonal. KFCore is written for microcontrollers, where the claim it backs is measured in cycles
// (docs/design/benchmarks.md, claim 6, benchmarks/cortex_m); this runner
// is its desktop half (claim 9).
//
// Each case first runs both filters through the same simulated run and compares them, as
// kfcore_agreement.cpp does, and stops if they disagree. It then times batches of steps through the
// pair driver of harness.h, alternating between the two filters.
//
// Two tables of accuracy in float follow, which back docs/choosing.md's advice on the U-D form:
// the covariance, square-root, and U-D forms' filters and KFCore's, each in float, over a sweep of
// how much more precise the measurement is than the prior. The first is the example of Thornton
// (1976), Section 2.6: a pair with prior covariance sigma^2 I, sigma = 1 / epsilon, measured through
// the rows (1, epsilon) and (1, 1) with unit variance, and each filter's relative distance from the
// exact posterior covariance, computed in double. The second is the ranging EKF with the range
// noise made smaller, and each filter's largest distance over the run from the double EmrysFilter
// EKF's estimate.
//
// With --count, it only runs the comparison pass of each pair, one pass of each filter through
// runSteps over the whole run, for Callgrind:
//
//     valgrind --tool=callgrind --toggle-collect='*runSteps*' emrys_filter_kfcore_benchmark --count

#include "../harness.h"
#include "distance.h"
#include "emrys_ranging_kinds.h"
#include "kfcore_ranging.h"
#include "scenario.h"

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Coordinates.h>

#include <kalman_udu.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <optional>

namespace
{

using Benchmark::Options;
using Ranging::Distance;
using Ranging::FilterKind;

/// The steps in a simulated run; a timed filter starts over from the initial estimate at its end.
constexpr std::size_t TrajectoryLength = 1000;

/// The width of the timing table's first column: the dimension, the anchor count, and how
/// EmrysFilter is given the ranges' noise.
constexpr int TimingLabelWidth = 17;

/// Benchmarks one case, with EmrysFilter given the ranges' noise as \a Noise says, and prints its
/// row. Reports that the filters disagree and returns false.
template <int D, int A, Ranging::RangeNoise Noise>
[[nodiscard]] bool
benchmarkCase(Options const & options)
{
    using EmrysFilter = Ranging::EmrysRangingKind<D, A, FilterKind::UdEkf, float, Noise>;
    char const * const noiseName = Noise == Ranging::RangeNoise::Variances ? "variances" : "dense";
    using KfCoreFilter = Ranging::KfCoreRanging<D, A>;
    auto const scenario = Ranging::makeScenario<D, A>();
    auto const ranges = Ranging::rangesIn<float>(Ranging::simulate(scenario, static_cast<int>(TrajectoryLength), 1));
    auto const makeEmrys = [&] {
        return EmrysFilter{scenario};
    };
    auto const makeKfCore = [&] {
        return KfCoreFilter{scenario};
    };
    auto const emrysStep = [&](EmrysFilter & filter, std::size_t k) {
        filter.propagate();
        filter.update(ranges[k]);
    };
    auto const kfcoreStep = [&](KfCoreFilter & filter, std::size_t k) {
        filter.propagate();
        filter.update(ranges[k]);
    };

    // The comparison pass: one pass of each filter over the whole run, then a comparison.
    {
        auto emrys = makeEmrys();
        auto kfcore = makeKfCore();
        Benchmark::runSteps(emrys, emrysStep, 0, TrajectoryLength);
        Benchmark::runSteps(kfcore, kfcoreStep, 0, TrajectoryLength);
        Distance const d = Ranging::distance(emrys.mean(), emrys.covarianceLower(), kfcore.mean(), kfcore.covariance());
        Benchmark::consume(double(emrys.mean().sum() + kfcore.mean().sum()));
        double const tolerance = Ranging::agreementTolerance<float>;
        if (!(d.mean < tolerance && d.cov < tolerance))
        {
            std::printf(
                "%dD, %2d anchors, %s: the filters disagree (mean %.3g, covariance %.3g relative)\n",
                D,
                A,
                noiseName,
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
    auto kfcore = Benchmark::Replay{makeKfCore, kfcoreStep, TrajectoryLength};
    Benchmark::PairTiming const timing = Benchmark::timePair(options, emrys, kfcore);
    Benchmark::consume(double(emrys.filter().mean().sum() + kfcore.filter().mean().sum()));

    char label[TimingLabelWidth + 1];
    std::snprintf(label, sizeof label, "%dD %3d  %-9s", D, A, noiseName);
    Benchmark::printRow(label, TimingLabelWidth, timing);
    return true;
}

/// The relative distance of \a matrix from \a reference, in the Frobenius norm.
template <typename Matrix>
[[nodiscard]] double
relativeDistance(Matrix const & matrix, Eigen::Matrix2d const & reference)
{
    return (matrix.template cast<double>() - reference).norm() / reference.norm();
}

/// Writes one cell of the Thornton table: the distance, or why there is none.
void
printCell(std::optional<double> distance, char const * none)
{
    if (distance)
    {
        std::printf(" %14.1e", *distance);
    }
    else
    {
        std::printf(" %14s", none);
    }
}

// A state of two coordinates that does not move, for the example of Thornton (1976).
struct Pair : Emrys::Linear<2>
{};

/// The measurement z = a x + v of the pair, with unit variance.
template <typename Scalar>
[[nodiscard]] auto
observeRow(Eigen::Matrix<Scalar, 1, 2> const & a, Scalar z)
{
    return Emrys::observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(a),
            Emrys::additiveNoise(
                Emrys::GaussianParams<Emrys::Linear<1>, Scalar>{
                    Eigen::Matrix<Scalar, 1, 1>::Zero(),
                    Eigen::Matrix<Scalar, 1, 1>::Identity()
                }
            )
        ),
        Eigen::Matrix<Scalar, 1, 1>{z}
    );
}

/// Prints the row of the Thornton table at \a epsilon: each float filter's relative distance from
/// the exact posterior covariance after both measurements.
void
thorntonRow(float epsilon)
{
    float const sigma = 1.0F / epsilon;
    Eigen::Matrix<float, 2, 2> const rows{{1.0F, epsilon}, {1.0F, 1.0F}};
    Eigen::Vector2f const readings{3.0F, -1.0F};
    Eigen::Matrix2f const cov = sigma * sigma * Eigen::Matrix2f::Identity();
    auto const model = Emrys::RandomWalk<Pair, float>{0.0F};
    auto const prior = Emrys::GaussianParams<Pair, float>{Eigen::Vector2f::Zero(), cov};
    auto exact = Emrys::KalmanFilter{
        Emrys::RandomWalk<Pair>{0.0},
        Emrys::GaussianParams<Pair>{Eigen::Vector2d::Zero(), cov.cast<double>()}
    };
    auto kalman = Emrys::KalmanFilter{model, prior};
    auto root = Emrys::SqrtKalmanFilter{model, Emrys::toSqrt(prior).value()};
    auto ud = Emrys::UdKalmanFilter{model, Emrys::toUd(prior).value()};
    bool kalmanUpdated = true;
    bool rootUpdated = true;
    bool udUpdated = true;
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        Eigen::Matrix<float, 1, 2> const row = rows.row(i);
        if (!exact.update(observeRow<double>(row.cast<double>(), double(readings(i)))))
        {
            std::printf("the double covariance form fails at epsilon %.0e\n", double(epsilon));
            return;
        }
        kalmanUpdated = kalmanUpdated && kalman.update(observeRow<float>(row, readings(i))).has_value();
        rootUpdated = rootUpdated && root.update(observeRow<float>(row, readings(i))).has_value();
        udUpdated = udUpdated && ud.update(observeRow<float>(row, readings(i))).has_value();
    }
    Eigen::Matrix2d const reference = exact.state().covarianceLower().selfadjointView<Eigen::Lower>();

    // KFCore's update over both rows at once, with the identity as their noise.
    std::array<float, 2> x{0.0F, 0.0F};
    std::array<float, 4> unitUpper{1.0F, 0.0F, 0.0F, 1.0F};
    std::array<float, 2> diagonal{sigma * sigma, sigma * sigma};
    std::array<float, 4> const noise{1.0F, 0.0F, 0.0F, 1.0F};
    std::array<float, 4> const transposed{rows(0, 0), rows(0, 1), rows(1, 0), rows(1, 1)};
    bool const kfcoreUpdated = kalman_udu(
                                   x.data(),
                                   unitUpper.data(),
                                   diagonal.data(),
                                   readings.data(),
                                   noise.data(),
                                   transposed.data(),
                                   2,
                                   2,
                                   0.0F,
                                   0
                               )
                            == 0;
    Eigen::Map<Eigen::Matrix2f const> const u{unitUpper.data()};
    Eigen::Matrix2f const kfcoreCov = u * Eigen::Vector2f{diagonal[0], diagonal[1]}.asDiagonal() * u.transpose();

    auto const formed = [&](bool updated, auto const & covariance, bool hasDensity) -> std::optional<double> {
        if (!updated || !hasDensity)
        {
            return std::nullopt;
        }
        return relativeDistance(covariance, reference);
    };
    Eigen::Matrix2f const kalmanCov = kalman.state().covarianceLower().selfadjointView<Eigen::Lower>();
    std::printf("%8.0e", double(epsilon));
    printCell(formed(kalmanUpdated, kalmanCov, kalman.state().toDensity().has_value()), "no density");
    printCell(formed(rootUpdated, root.state().covariance().value(), true), "fails");
    printCell(formed(udUpdated, ud.state().covariance().value(), true), "fails");
    printCell(formed(kfcoreUpdated, kfcoreCov, true), "fails");
    std::printf("\n");
    std::fflush(stdout);
}

/// The largest distance of a float filter from the double EmrysFilter EKF over a run, and the first
/// step at which the filter failed, if it did.
struct Accuracy
{
    Distance worst{0, 0};
    std::optional<std::size_t> failedAt;
};

/// The accuracy of \a filter over \a run, stepped beside \a reference.
template <typename Filter, typename Reference, typename Run>
[[nodiscard]] Accuracy
accuracyOver(Filter filter, Reference reference, Run const & run)
{
    auto const ranges = Ranging::rangesIn<float>(run);
    auto result = Accuracy{};
    for (std::size_t k = 0; k < ranges.size(); ++k)
    {
        reference.propagate();
        reference.update(run.ranges[k]);
        if (!filter.tryPropagate() || !filter.tryUpdate(ranges[k]))
        {
            result.failedAt = k;
            return result;
        }
        result.worst = Ranging::largerOf(
            result.worst,
            Ranging::distance(
                filter.mean(),
                Ranging::covarianceOf(filter),
                reference.mean(),
                reference.covarianceLower()
            )
        );
    }
    return result;
}

/// Writes one cell of the ranging table: the distance of the mean or the covariance, or the step
/// at which the filter failed.
void
printAccuracy(Accuracy const & accuracy, bool ofMean)
{
    if (accuracy.failedAt)
    {
        char text[24];
        std::snprintf(text, sizeof text, "fails at %zu", *accuracy.failedAt);
        std::printf(" %14s", text);
    }
    else
    {
        std::printf(" %14.1e", ofMean ? accuracy.worst.mean : accuracy.worst.cov);
    }
}

/// Prints the rows of the ranging table for the case of dimension D with A anchors at the range
/// standard deviation \a rangeStdDev: each float filter's largest distance from the double
/// EmrysFilter EKF over the run, of the mean and of the covariance.
template <int D, int A>
void
rangingRows(double rangeStdDev)
{
    auto scenario = Ranging::makeScenario<D, A>();
    scenario.rangeStdDev = rangeStdDev;
    auto const run = Ranging::simulate(scenario, static_cast<int>(TrajectoryLength), 1);
    auto const reference = Ranging::EmrysRangingKind<D, A, FilterKind::Ekf>{scenario};
    std::array<Accuracy, 4> const accuracies{
        accuracyOver(Ranging::EmrysRangingKind<D, A, FilterKind::Ekf, float>{scenario}, reference, run),
        accuracyOver(Ranging::EmrysRangingKind<D, A, FilterKind::SqrtEkf, float>{scenario}, reference, run),
        accuracyOver(Ranging::EmrysRangingKind<D, A, FilterKind::UdEkf, float>{scenario}, reference, run),
        accuracyOver(Ranging::KfCoreRanging<D, A>{scenario}, reference, run)
    };
    for (bool const ofMean : {true, false})
    {
        std::printf("%dD %3d  %8.0e  %-10s", D, A, rangeStdDev, ofMean ? "mean" : "covariance");
        for (Accuracy const & accuracy : accuracies)
        {
            printAccuracy(accuracy, ofMean);
        }
        std::printf("\n");
    }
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
        Benchmark::printPreamble("Ranging U-D EKF in float, analytic Jacobian", "KFCore");
        std::printf("Nanoseconds per propagate-update step, %d batches of each filter per case.\n\n", options.samples);
        std::printf(
            "Case: dimension, anchor count, and EmrysFilter's range noise, a dense matrix or its variances.\n"
            "Ratio: EmrysFilter's time over KFCore's.\n\n"
        );
        Benchmark::printColumns("case    noise", TimingLabelWidth, "KFCore");
    }

    using enum Ranging::RangeNoise;
    bool ok = true;
    ok = benchmarkCase<2, 4, Dense>(options) && ok;
    ok = benchmarkCase<2, 4, Variances>(options) && ok;
    ok = benchmarkCase<2, 8, Dense>(options) && ok;
    ok = benchmarkCase<2, 8, Variances>(options) && ok;
    ok = benchmarkCase<2, 16, Dense>(options) && ok;
    ok = benchmarkCase<2, 16, Variances>(options) && ok;
    ok = benchmarkCase<3, 6, Dense>(options) && ok;
    ok = benchmarkCase<3, 6, Variances>(options) && ok;
    ok = benchmarkCase<3, 12, Dense>(options) && ok;
    ok = benchmarkCase<3, 12, Variances>(options) && ok;
    ok = benchmarkCase<3, 24, Dense>(options) && ok;
    ok = benchmarkCase<3, 24, Variances>(options) && ok;
    if (options.count)
    {
        return ok ? 0 : 1;
    }

    std::printf("\nThornton's example in float: the relative distance of each filter's posterior covariance from\n");
    std::printf("the exact one, computed in double, after both measurements.\n\n");
    std::printf("%8s %14s %14s %14s %14s\n", "epsilon", "KalmanFilter", "SqrtKalman", "UdKalman", "KFCore");
    for (float const epsilon : {1e-1F, 1e-2F, 1e-3F, 1e-4F})
    {
        thorntonRow(epsilon);
    }

    std::printf(
        "\nThe ranging EKF in float over %zu steps, with the range noise made smaller under a prior\n",
        TrajectoryLength
    );
    std::printf("standard deviation of 5 m: each filter's largest distance from the double EmrysFilter EKF,\n");
    std::printf("relative to the size of its mean and of its covariance.\n\n");
    std::printf(
        "%-8s %8s  %-10s %14s %14s %14s %14s\n",
        "case",
        "range sd",
        "",
        "KalmanFilter",
        "SqrtKalman",
        "UdKalman",
        "KFCore"
    );
    for (double const rangeStdDev : {3e-1, 3e-2, 3e-3, 3e-4})
    {
        rangingRows<2, 4>(rangeStdDev);
    }
    for (double const rangeStdDev : {3e-1, 3e-2, 3e-3, 3e-4})
    {
        rangingRows<3, 6>(rangeStdDev);
    }
    return ok ? 0 : 1;
}
