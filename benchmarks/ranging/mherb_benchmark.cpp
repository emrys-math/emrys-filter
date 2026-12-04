// The ranging benchmark against mherb/kalman: times each EmrysFilter filter of
// emrys_ranging_kinds.h against mherb/kalman's of mherb_ranging.h, over the planar and spatial
// cases of benchmark.cpp, with the analytic Jacobian, the only one mherb/kalman has, and reports
// the ratio of their time per predict-update step. benchmark.cpp times the EmrysFilter EKF against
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
// mherb/kalman's algorithm: its update uses the sigma points its prediction moved. The third
// gives each library's float UKF's largest distance from its own double UKF.
//
// With --count, it only runs the comparison pass of each pair, one pass of each filter through
// runSteps over the whole run, for Callgrind:
//
//     valgrind --tool=callgrind --toggle-collect='*runSteps*' emrys_filter_mherb_benchmark --count
//
// The cases are mherb_benchmark.h's, each filter kind's in a translation unit of its own; this one
// only runs them, in the order of the tables.

#include "../harness.h"
#include "mherb_benchmark.h"
#include "scenario.h"

#include <cstdio>

namespace
{

using Benchmark::Options;
using Ranging::FilterKind;
using Ranging::Mherb::LabelWidth;
using Ranging::Mherb::TrajectoryLength;

/// The width of the other tables' first column: the dimension and the anchor count.
constexpr int CaseWidth = 8;

/// Benchmarks every pair at a dimension and anchor count.
template <int D, int A>
[[nodiscard]] bool
benchmarkSize(Options const & options)
{
    bool const ekf = Ranging::Mherb::benchmarkKind<D, A, FilterKind::Ekf>(options);
    bool const sqrtEkf = Ranging::Mherb::benchmarkKind<D, A, FilterKind::SqrtEkf>(options);
    bool const ukf = Ranging::Mherb::benchmarkKind<D, A, FilterKind::Ukf>(options);
    bool const sqrtUkf = Ranging::Mherb::benchmarkKind<D, A, FilterKind::SqrtUkf>(options);
    return ekf && sqrtEkf && ukf && sqrtUkf;
}

/// Prints the row of the UKF table for one case: the largest distance between the two libraries'
/// UKFs, in each form.
template <int D, int A>
void
unscentedRow()
{
    Ranging::Distance const ukf = Ranging::Mherb::largestDifference<D, A, FilterKind::Ukf>();
    Ranging::Distance const sqrtUkf = Ranging::Mherb::largestDifference<D, A, FilterKind::SqrtUkf>();
    std::printf("%dD %3d    %10.2e %10.2e    %10.2e %10.2e\n", D, A, ukf.mean, ukf.cov, sqrtUkf.mean, sqrtUkf.cov);
    std::fflush(stdout);
}

/// Prints the float UKF table of the filter \a Kind, headed by \a name.
template <FilterKind Kind>
void
printFloatUnscentedTable(char const * name);

/// Prints the headings of a table of distances whose two column pairs are headed \a first and
/// \a second.
void
printDistanceColumns(char const * first, char const * second)
{
    std::printf("%-*s    %-21s    %s\n", CaseWidth, "", first, second);
    std::printf("%-*s    %10s %10s    %10s %10s\n", CaseWidth, "case", "mean", "covariance", "mean", "covariance");
}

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
    Ranging::Mherb::floatUnscentedRow<2, 4, Kind>();
    Ranging::Mherb::floatUnscentedRow<2, 8, Kind>();
    Ranging::Mherb::floatUnscentedRow<2, 16, Kind>();
    Ranging::Mherb::floatUnscentedRow<3, 6, Kind>();
    Ranging::Mherb::floatUnscentedRow<3, 12, Kind>();
    Ranging::Mherb::floatUnscentedRow<3, 24, Kind>();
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
        std::printf("Nanoseconds per predict-update step, %d batches of each filter per case.\n\n", options.samples);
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
    Ranging::Mherb::floatRow<2, 4>();
    Ranging::Mherb::floatRow<2, 8>();
    Ranging::Mherb::floatRow<2, 16>();
    Ranging::Mherb::floatRow<3, 6>();
    Ranging::Mherb::floatRow<3, 12>();
    Ranging::Mherb::floatRow<3, 24>();

    std::printf("\nThe UKFs: the largest distance between the two libraries' filters over %zu ", TrajectoryLength);
    std::printf("steps, in double, relative to the size of EmrysFilter's mean and covariance.\n");
    std::printf("mherb/kalman updates with the sigma points its prediction moved, before the process noise.\n\n");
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
