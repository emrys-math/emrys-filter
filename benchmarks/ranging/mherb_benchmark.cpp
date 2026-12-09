// The ranging benchmark against mherb/kalman: times each EmrysFilter filter of
// emrys_ranging_kinds.h against mherb/kalman's of mherb_ranging.h, over the planar and spatial
// cases of benchmark.cpp, with the analytic Jacobian, the only one mherb/kalman has, and reports
// the ratio of their time per propagate-update step. benchmark.cpp times the EmrysFilter EKF against
// the plain-Eigen one, so the two tables together place the three.
//
// Each case first runs both filters through the same simulated run and compares them, as
// mherb_agreement.cpp does, and stops if the comparison fails. It then times batches of steps
// through the pair driver of harness.h, alternating between the two filters. The EKF in double and
// the square-root EKF in double and in float must agree (cases.h, MherbAgreementCases). The other
// pairs do not agree and are timed all the same, their rows marked [benchmarks], since
// mherb_agreement.cpp shows each difference to be mherb/kalman's; they must stay within
// disagreementBound. Three tables follow for them. The first gives each library's float EKF's
// largest distance from the double EmrysFilter EKF over the run, since mherb/kalman's explicit
// inverse of S loses its accuracy in float. The second gives the largest distance between the two
// libraries' UKFs in double, in the covariance and the square-root form, which differ by
// mherb/kalman's algorithm: its update uses the sigma points its propagation moved. The third
// gives each library's float UKF's largest distance from its own double UKF.
//
// With --count, it only runs the comparison pass of each pair, one pass of each filter through
// runSteps over the whole run, for Callgrind:
//
//     valgrind --tool=callgrind --toggle-collect='*runSteps*' emrys_filter_mherb_benchmark --count
//
// The cases are mherb_benchmark.h's, each filter kind's in each scalar in a translation unit of
// their own; this one runs them in the order of the tables, and computes the three tables'
// distances from the runs they return.

#include "../harness.h"
#include "distance.h"
#include "mherb_benchmark.h"
#include "scenario.h"

#include <cstddef>
#include <cstdio>

namespace
{

using Benchmark::Options;
using Ranging::Distance;
using Ranging::FilterKind;
using Ranging::Mherb::emrysRun;
using Ranging::Mherb::LabelWidth;
using Ranging::Mherb::mherbRun;
using Ranging::Mherb::Run;
using Ranging::Mherb::TrajectoryLength;

/// The width of the other tables' first column: the dimension and the anchor count.
constexpr int CaseWidth = 8;

/// Benchmarks the filter \a Kind at a dimension and anchor count, in double and in float.
template <int D, int A, FilterKind Kind>
[[nodiscard]] bool
benchmarkKind(Options const & options)
{
    bool const inDouble = Ranging::Mherb::benchmarkCase<D, A, Kind, double>(options);
    bool const inFloat = Ranging::Mherb::benchmarkCase<D, A, Kind, float>(options);
    return inDouble && inFloat;
}

/// Benchmarks every pair at a dimension and anchor count.
template <int D, int A>
[[nodiscard]] bool
benchmarkSize(Options const & options)
{
    bool const ekf = benchmarkKind<D, A, FilterKind::Ekf>(options);
    bool const sqrtEkf = benchmarkKind<D, A, FilterKind::SqrtEkf>(options);
    bool const ukf = benchmarkKind<D, A, FilterKind::Ukf>(options);
    bool const sqrtUkf = benchmarkKind<D, A, FilterKind::SqrtUkf>(options);
    return ekf && sqrtEkf && ukf && sqrtUkf;
}

/// The largest distance of \a run from \a reference over the steps of the run.
[[nodiscard]] Distance
largestDistance(Run const & run, Run const & reference)
{
    auto worst = Distance{0, 0};
    for (std::size_t k = 0; k < run.means.size(); ++k)
    {
        worst = Ranging::largerOf(
            worst,
            Ranging::distance(run.means[k], run.covariances[k], reference.means[k], reference.covariances[k])
        );
    }
    return worst;
}

/// Prints a row of a table of distances: the dimension, the anchor count, and the distances
/// \a first and \a second.
template <int D, int A>
void
printDistanceRow(Distance const & first, Distance const & second)
{
    std::printf("%dD %3d    %10.2e %10.2e    %10.2e %10.2e\n", D, A, first.mean, first.cov, second.mean, second.cov);
    std::fflush(stdout);
}

/// Prints the row of the float table for one case: the largest distance of each library's float EKF
/// from the double EmrysFilter EKF over the run.
template <int D, int A>
void
floatRow()
{
    Run const reference = emrysRun<D, A, FilterKind::Ekf, double>();
    printDistanceRow<D, A>(
        largestDistance(emrysRun<D, A, FilterKind::Ekf, float>(), reference),
        largestDistance(mherbRun<D, A, FilterKind::Ekf, float>(), reference)
    );
}

/// Prints the row of the UKF table for one case: the largest distance between the two libraries'
/// UKFs in double, in each form, relative to EmrysFilter's.
template <int D, int A>
void
unscentedRow()
{
    printDistanceRow<D, A>(
        largestDistance(mherbRun<D, A, FilterKind::Ukf, double>(), emrysRun<D, A, FilterKind::Ukf, double>()),
        largestDistance(mherbRun<D, A, FilterKind::SqrtUkf, double>(), emrysRun<D, A, FilterKind::SqrtUkf, double>())
    );
}

/// Prints the row of a float UKF table for one case: the largest distance of each library's float
/// filter \a Kind from its own double one over the run.
template <int D, int A, FilterKind Kind>
void
floatUnscentedRow()
{
    printDistanceRow<D, A>(
        largestDistance(emrysRun<D, A, Kind, float>(), emrysRun<D, A, Kind, double>()),
        largestDistance(mherbRun<D, A, Kind, float>(), mherbRun<D, A, Kind, double>())
    );
}

/// Prints the headings of a table of distances whose two column pairs are headed \a first and
/// \a second.
void
printDistanceColumns(char const * first, char const * second)
{
    std::printf("%-*s    %-21s    %s\n", CaseWidth, "", first, second);
    std::printf("%-*s    %10s %10s    %10s %10s\n", CaseWidth, "case", "mean", "covariance", "mean", "covariance");
}

/// Prints the float UKF table of the filter \a Kind, headed by \a name.
template <FilterKind Kind>
void
printFloatUnscentedTable(char const * name)
{
    std::printf(
        "\nThe %s in float: each library's largest distance from its own %s in double over %zu steps, ",
        name,
        name,
        TrajectoryLength
    );
    std::printf("relative to the size of that one's mean and covariance.\n\n");
    printDistanceColumns("EmrysFilter", "mherb/kalman");
    floatUnscentedRow<2, 4, Kind>();
    floatUnscentedRow<2, 8, Kind>();
    floatUnscentedRow<2, 16, Kind>();
    floatUnscentedRow<3, 6, Kind>();
    floatUnscentedRow<3, 12, Kind>();
    floatUnscentedRow<3, 24, Kind>();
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
        Benchmark::printPreamble("Ranging Kalman filters, analytic Jacobian", "mherb/kalman");
        std::printf("Nanoseconds per propagate-update step, %d batches of each filter per case.\n\n", options.samples);
        std::printf("Case: dimension and anchor count. Ratio: EmrysFilter's time over mherb/kalman's.\n");
        std::printf("* The pair does not agree, and the difference is mherb/kalman's: the tables below give it.\n\n");
        Benchmark::printColumns("case     filter    scalar", LabelWidth, "mherb/kalman");
    }

    bool ok = true;
    ok = benchmarkSize<2, 4>(options) && ok;
    ok = benchmarkSize<2, 8>(options) && ok;
    ok = benchmarkSize<2, 16>(options) && ok;
    ok = benchmarkSize<3, 6>(options) && ok;
    ok = benchmarkSize<3, 12>(options) && ok;
    ok = benchmarkSize<3, 24>(options) && ok;
    if (options.count)
    {
        return ok ? 0 : 1;
    }

    std::printf(
        "\nThe EKF in float: the largest distance from the double EmrysFilter EKF over %zu steps, ",
        TrajectoryLength
    );
    std::printf("relative to the size of its mean and of its covariance.\n\n");
    printDistanceColumns("EmrysFilter", "mherb/kalman");
    floatRow<2, 4>();
    floatRow<2, 8>();
    floatRow<2, 16>();
    floatRow<3, 6>();
    floatRow<3, 12>();
    floatRow<3, 24>();

    std::printf("\nThe UKFs: the largest distance between the two libraries' filters over %zu ", TrajectoryLength);
    std::printf("steps, in double, relative to the size of EmrysFilter's mean and covariance.\n");
    std::printf("mherb/kalman updates with the sigma points its propagation moved, before the process noise.\n\n");
    printDistanceColumns("UKF", "square-root UKF");
    unscentedRow<2, 4>();
    unscentedRow<2, 8>();
    unscentedRow<2, 16>();
    unscentedRow<3, 6>();
    unscentedRow<3, 12>();
    unscentedRow<3, 24>();

    printFloatUnscentedTable<FilterKind::Ukf>("UKF");
    printFloatUnscentedTable<FilterKind::SqrtUkf>("square-root UKF");
    return ok ? 0 : 1;
}
