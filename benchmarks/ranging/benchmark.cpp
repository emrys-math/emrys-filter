// The ranging benchmark: times the EmrysFilter EKF of emrys_ranging.h against the plain-Eigen EKF
// of eigen_ranging.h, over planar and spatial cases with growing anchor counts, both
// linearizations, and double and float, and reports the ratio of their time per propagate-update
// step. It does so twice: against the plain-Eigen EKF that factorizes the innovation covariance as
// the library does, which measures the library's overhead, and then against the one that
// factorizes it by Eigen's LLT, as a user of Eigen writes it. Each filter is given the ranges'
// noise by its variances, as a user gives a diagonal noise. A third table times the EmrysFilter EKF
// so given it against the same filter given it as a dense matrix, which measures what noise kept
// diagonal saves (decisions.md [diagonal-noise]).
//
// Each case first runs the five filters through the same simulated run and checks that they
// agree, as the agreement test does, and stops if they don't: a timing of two different filters
// means nothing. It then times batches of steps through the pair driver of harness.h, alternating
// between the two filters, and reports the median, 99th percentile, and worst batch as nanoseconds
// per step.
//
// With --count, it only runs the agreement pass, one pass of each filter through runSteps over the
// whole run, for Callgrind:
//
//     valgrind --tool=callgrind --toggle-collect='*runSteps*' emrys_filter_ranging_benchmark
// --count
//
// Each instantiation of runSteps then carries the instructions of TrajectoryLength steps of one
// filter in one case.

#include "../harness.h"
#include "eigen_ranging.h"
#include "emrys_ranging.h"
#include "scenario.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

namespace
{

using Benchmark::Options;
using Ranging::EigenRanging;
using Ranging::EmrysRanging;
using Ranging::Factorization;
using Ranging::Jacobian;
using Ranging::RangeNoise;

/// The steps in a simulated run; a timed filter starts over from the initial estimate at its end.
constexpr std::size_t TrajectoryLength = 1000;

/// The width of the table's first column: the dimension, the anchor count, the linearization, and
/// the scalar.
constexpr int LabelWidth = 25;

template <int D, int A, Jacobian K, typename S, RangeNoise N>
[[nodiscard]] auto const &
meanOf(EmrysRanging<D, A, K, S, N> const & filter)
{
    return filter.state().mean();
}

template <int D, int A, Jacobian K, typename S, RangeNoise N>
[[nodiscard]] auto const &
covOf(EmrysRanging<D, A, K, S, N> const & filter)
{
    return filter.state().covarianceLower();
}

template <int D, int A, Jacobian K, typename S, Factorization F>
[[nodiscard]] auto const &
meanOf(EigenRanging<D, A, K, S, F> const & filter)
{
    return filter.mean();
}

template <int D, int A, Jacobian K, typename S, Factorization F>
[[nodiscard]] auto const &
covOf(EigenRanging<D, A, K, S, F> const & filter)
{
    return filter.covarianceLower();
}

/// A row of the second table, against the plain-Eigen EKF with Eigen's LLT, printed after the
/// first.
struct Row
{
    std::string label;             ///< the case
    Benchmark::PairTiming timing;  ///< its timing
};

/// The rows of the second table, in the order of their cases.
std::vector<Row> lltRows;

/// The rows of the third table, the EmrysFilter EKF given the ranges' noise by its variances against
/// it given the noise as a dense matrix, in the order of their cases.
std::vector<Row> varianceRows;

/// Whether \a eigen ended the run where \a emrys did, to agreementTolerance; reports the case
/// and the differences when it did not.
template <typename Scalar, typename Library, typename Reference>
[[nodiscard]] bool
agree(char const * label, Library const & emrys, Reference const & eigen)
{
    auto const covDifference = (covOf(emrys) - covOf(eigen)).template cast<double>().eval();
    double const meanError =
        (meanOf(emrys) - meanOf(eigen)).template cast<double>().norm() / std::max(1.0, double(meanOf(eigen).norm()));
    double const covError = covDifference.template triangularView<::Eigen::Lower>().toDenseMatrix().norm()
                          / std::max(1.0, double(covOf(eigen).norm()));
    Benchmark::consume(double(meanOf(eigen).sum()));
    double const tolerance = Ranging::agreementTolerance<Scalar>;
    if (meanError < tolerance && covError < tolerance)
    {
        return true;
    }
    std::printf("%s: the filters disagree (mean %.3g, covariance %.3g relative)\n", label, meanError, covError);
    return false;
}

/// The name of a linearization, for the table.
[[nodiscard]] char const *
nameOf(Jacobian kind)
{
    return kind == Jacobian::Analytic ? "analytic" : "autodiff";
}

/// The name of a scalar, for the table.
template <typename Scalar>
[[nodiscard]] char const *
nameOf()
{
    return std::is_same_v<Scalar, float> ? "float" : "double";
}

/// Benchmarks one case, prints its row of the first table and keeps its rows of the second and the
/// third, or reports that the filters disagree and returns false.
template <int D, int A, Jacobian K, typename Scalar>
[[nodiscard]] bool
benchmarkCase(Options const & options)
{
    auto const scenario = Ranging::makeScenario<D, A>();
    auto const ranges = Ranging::rangesIn<Scalar>(Ranging::simulate(scenario, static_cast<int>(TrajectoryLength), 1));
    auto const makeEmrys = [&] {
        return EmrysRanging<D, A, K, Scalar>{scenario};
    };
    auto const makeEmrysDense = [&] {
        return EmrysRanging<D, A, K, Scalar, RangeNoise::Dense>{scenario};
    };
    auto const makeEigen = [&] {
        return EigenRanging<D, A, K, Scalar>{scenario};
    };
    auto const makeEigenLlt = [&] {
        return EigenRanging<D, A, K, Scalar, Factorization::EigenLlt>{scenario};
    };
    auto const step = [&](auto & filter, std::size_t k) {
        filter.propagate();
        filter.update(ranges[k]);
    };
    char label[LabelWidth + 1];
    std::snprintf(label, sizeof label, "%dD %3d   %-8s  %-6s", D, A, nameOf(K), nameOf<Scalar>());

    // The agreement pass: one pass of each filter over the whole run, then a comparison.
    {
        auto emrys = makeEmrys();
        auto emrysDense = makeEmrysDense();
        auto eigen = makeEigen();
        auto eigenLlt = makeEigenLlt();
        Benchmark::runSteps(emrys, step, 0, TrajectoryLength);
        Benchmark::runSteps(emrysDense, step, 0, TrajectoryLength);
        Benchmark::runSteps(eigen, step, 0, TrajectoryLength);
        Benchmark::runSteps(eigenLlt, step, 0, TrajectoryLength);
        Benchmark::consume(double(meanOf(emrys).sum() + meanOf(emrysDense).sum()));
        bool const agrees = agree<Scalar>(label, emrys, eigen);
        bool const agreesByLlt = agree<Scalar>(label, emrys, eigenLlt);
        bool const agreesDense = agree<Scalar>(label, emrysDense, eigen);
        if (!(agrees && agreesByLlt && agreesDense))
        {
            return false;
        }
    }
    if (options.count)
    {
        return true;
    }

    auto emrys = Benchmark::Replay{makeEmrys, step, TrajectoryLength};
    auto eigen = Benchmark::Replay{makeEigen, step, TrajectoryLength};
    auto eigenLlt = Benchmark::Replay{makeEigenLlt, step, TrajectoryLength};
    auto emrysDense = Benchmark::Replay{makeEmrysDense, step, TrajectoryLength};
    Benchmark::PairTiming const timing = Benchmark::timePair(options, emrys, eigen);
    Benchmark::PairTiming const lltTiming = Benchmark::timePair(options, emrys, eigenLlt);
    Benchmark::PairTiming const varianceTiming = Benchmark::timePair(options, emrys, emrysDense);
    Benchmark::consume(
        double(
            meanOf(emrys.filter()).sum() + meanOf(eigen.filter()).sum() + meanOf(eigenLlt.filter()).sum()
            + meanOf(emrysDense.filter()).sum()
        )
    );
    Benchmark::printRow(label, LabelWidth, timing);
    lltRows.push_back(Row{label, lltTiming});
    varianceRows.push_back(Row{label, varianceTiming});
    return true;
}

/// Benchmarks a dimension and anchor count under both linearizations, in double and in float.
template <int D, int A>
[[nodiscard]] bool
benchmarkSize(Options const & options)
{
    bool const analytic = benchmarkCase<D, A, Jacobian::Analytic, double>(options);
    bool const autodiff = benchmarkCase<D, A, Jacobian::AutoDiff, double>(options);
    bool const analyticFloat = benchmarkCase<D, A, Jacobian::Analytic, float>(options);
    bool const autodiffFloat = benchmarkCase<D, A, Jacobian::AutoDiff, float>(options);
    return analytic && autodiff && analyticFloat && autodiffFloat;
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
        Benchmark::printPreamble("Ranging EKF");
        std::printf("Nanoseconds per propagate-update step, %d batches of each filter per case.\n\n", options.samples);
        std::printf("Case: dimension and anchor count. Ratio: EmrysFilter's time over Eigen's.\n\n");
        Benchmark::printColumns("case     Jacobian  scalar", LabelWidth);
    }

    bool ok = true;
    ok = benchmarkSize<2, 4>(options) && ok;
    ok = benchmarkSize<2, 8>(options) && ok;
    ok = benchmarkSize<2, 16>(options) && ok;
    ok = benchmarkSize<3, 6>(options) && ok;
    ok = benchmarkSize<3, 12>(options) && ok;
    ok = benchmarkSize<3, 24>(options) && ok;
    if (!options.count)
    {
        std::printf("\nAgainst the plain-Eigen EKF that factorizes the innovation covariance by Eigen's LLT.\n\n");
        Benchmark::printColumns("case     Jacobian  scalar", LabelWidth, "Eigen, LLT");
        for (Row const & row : lltRows)
        {
            Benchmark::printRow(row.label.c_str(), LabelWidth, row.timing);
        }
        std::printf(
            "\nEmrysFilter given the ranges' noise by its variances, against EmrysFilter given it as a dense\n"
        );
        std::printf("matrix. Ratio: the time given the variances over the time given the dense matrix.\n\n");
        Benchmark::printColumns("case     Jacobian  scalar", LabelWidth, "EmrysFilter, dense noise");
        for (Row const & row : varianceRows)
        {
            Benchmark::printRow(row.label.c_str(), LabelWidth, row.timing);
        }
    }
    return ok ? 0 : 1;
}
