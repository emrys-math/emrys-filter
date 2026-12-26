// The Rao-Blackwellized particle filter benchmark: times every way that this directory runs the ranging problem with a
// clock, at the two sizes of ../ranging/scenario.h that observe one, resampling systematically at every step, as pf
// does:
//
// - EmrysFilter's filter with one covariance for all particles, which is what the problem calls for, and with one for
//   each, the general form;
// - the best case of each written by hand, which the library's overhead is over;
// - hand-coded Eigen, with one covariance and Eigen's LLT;
// - pf's filter, whose particles each hold a Kalman filter, where the build has pf (EMRYS_FILTER_BENCHMARK_PF).
//
// All of them compute the same estimate. Each case first runs them, seeded alike, through the same simulated run and
// stops if their log-likelihoods of it disagree: up to 10,000 particles over the whole run, to rounding, as
// agreement.cpp and pf_agreement.cpp check of every particle at every step. With more particles a difference in
// rounding gives a few of them another ancestor, after which the draws part, so there the first step's log-likelihood
// must agree to rounding and the first 20 steps' to 0.1. The case then times batches of steps through timeAll() of
// harness.h, which takes the filters in turn.
//
// With --count, it only runs the agreement pass, one pass of each filter through runSteps over the whole run, for
// Callgrind:
//
//     valgrind --tool=callgrind --toggle-collect='*runSteps*' emrys_filter_rao_blackwellized_benchmark --count
//
// --particles N restricts a run to one count.

#include "../harness.h"
#include "eigen_clock.h"
#include "emrys_clock.h"
#include "scenario.h"

#ifdef EMRYS_BENCHMARK_PF
#    include "pf_clock.h"
#endif

#include <Eigen/Core>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <tuple>
#include <type_traits>

namespace
{

using Benchmark::Options;
using Benchmark::Summary;
using RaoBlackwellized::Covariance;

/// The steps in a simulated run; a timed filter starts over from the initial particles at its end.
constexpr std::size_t TrajectoryLength = 200;

/// The largest count at which the filters' log-likelihoods of a whole run agree to rounding.
constexpr std::size_t LargestExactCount = 10'000;

/// The steps over which they are compared to 0.1 at a larger count.
constexpr std::size_t EstimateLength = 20;

constexpr unsigned NoiseSeed = 3;
constexpr unsigned ResamplingSeed = 4;

/// The filters, in the order they are built, timed, and printed.
enum Program : std::size_t
{
    EmrysShared,
    EmrysPerParticle,
    BestShared,
    BestPerParticle,
    EigenLltShared,
    Pf,
    ProgramCount
};

/// Each filter's name in the table.
constexpr auto Names = std::array<char const *, ProgramCount>{
    "EmrysFilter, one covariance",
    "EmrysFilter, one per particle",
    "best case, one covariance",
    "best case, one per particle",
    "Eigen::LLT, one covariance",
    "pf, one per particle"
};

/// The log-likelihood that a filter from \a make gives the first \a length steps of the run.
template <typename Make, typename Step>
[[nodiscard]] double
logLikelihoodOf(Make const & make, Step const & step, std::size_t length)
{
    double total = 0.0;
    auto filter = make();
    Benchmark::runSteps(
        filter,
        [&](auto & running, std::size_t k) {
            step(running, k);
            total += running->logLikelihood();
        },
        0,
        length
    );
    return total;
}

/// Whether the filters that \a makes build agree with the first over \a length steps to \a tolerance, relative where
/// the log-likelihood exceeds 1; prints the first that doesn't.
template <typename Step, typename First, typename... Makes>
[[nodiscard]] bool
agree(Step const & step, std::size_t length, double tolerance, First const & first, Makes const &... makes)
{
    double const expected = logLikelihoodOf(first, step, length);
    std::size_t program = 0;
    auto const check = [&](double actual) {
        ++program;
        // Written so that a NaN disagrees.
        if (std::abs(actual - expected) < tolerance)
        {
            return true;
        }
        std::printf(
            "%s disagrees with %s: a log-likelihood of %.12g over %zu steps against %.12g\n",
            Names[program],
            Names[0],
            actual,
            length,
            expected
        );
        return false;
    };
    return (check(logLikelihoodOf(makes, step, length)) && ...);
}

/// Prints the times \a summaries of the filters of one case, in nanoseconds per particle and step, and the ratios of
/// their medians that the results quote.
template <std::size_t N>
void
printTimes(std::array<Summary, N> const & summaries)
{
    for (std::size_t program = 0; program < N; ++program)
    {
        Summary const & summary = summaries[program];
        std::printf("  %-32s  %8.1f %8.1f %8.1f\n", Names[program], summary.median, summary.p99, summary.worst);
    }
    auto const printRatio = [&](char const * label, Program program, Program reference) {
        std::printf("  %-48s  %6.2f\n", label, summaries[program].median / summaries[reference].median);
    };
    printRatio("overhead, one covariance", EmrysShared, BestShared);
    printRatio("overhead, one per particle", EmrysPerParticle, BestPerParticle);
    printRatio("one covariance over Eigen::LLT", EmrysShared, EigenLltShared);
    if constexpr (N > Pf)
    {
        printRatio("one covariance over pf", EmrysShared, Pf);
        printRatio("one per particle over pf", EmrysPerParticle, Pf);
    }
    printRatio("best cases, one per particle over one covariance", BestPerParticle, BestShared);
    std::printf("\n");
    static_cast<void>(std::fflush(stdout));
}

/// Benchmarks the size \a P with \a Count particles, unless the command line asks for another count, or reports that
/// the filters disagree and returns false.
template <typename P, std::size_t Count>
[[nodiscard]] bool
benchmarkCase(Options const & options)
{
    if (options.particles != 0 && options.particles != static_cast<long long>(Count))
    {
        return true;
    }
    using namespace RaoBlackwellized;
    auto const scenario = Particles::makeScenarioOf<P>();
    auto const receiverClock = makeClock();
    auto const run = simulate<P>(scenario, receiverClock, static_cast<int>(TrajectoryLength), 1);
    auto const initial = Particles::drawInitialParticles(scenario, Eigen::Index(Count), 2);
    // Every filter is held by pointer, since pf's holds its particles in itself.
    auto const maker = [&]<typename Filter>(std::type_identity<Filter>) {
        return [&] {
            return std::make_unique<Filter>(scenario, receiverClock, initial, NoiseSeed, ResamplingSeed);
        };
    };
    auto const step = [&](auto & filter, std::size_t k) {
        filter->step(run.ranges[k]);
    };
    std::printf("%dD, %d anchors, %zu particles\n", P::Dimension, P::AnchorCount, Count);

    // The agreement pass, and then the timing, of the filters that \a makes build.
    auto const benchmarkAll = [&](auto const &... makes) {
        if constexpr (Count <= LargestExactCount)
        {
            // The run's log-likelihood is in the thousands at either size, so this is relative to its size.
            if (!agree(step, TrajectoryLength, 1e-6, makes...))
            {
                return false;
            }
        }
        else if (!agree(step, 1, 1e-8, makes...) || !agree(step, EstimateLength, 0.1, makes...))
        {
            return false;
        }
        if (options.count)
        {
            return true;
        }
        auto replays = std::tuple{Benchmark::Replay{makes, step, TrajectoryLength}...};
        auto summaries = std::apply(
            [&](auto &... each) {
                auto const times = Benchmark::timeAll(options, each...);
                (Benchmark::consume(each.filter()->logLikelihood()), ...);
                return times;
            },
            replays
        );
        for (Summary & summary : summaries)
        {
            summary = summary / static_cast<double>(Count);
        }
        printTimes(summaries);
        return true;
    };
    return benchmarkAll(
        maker(std::type_identity<EmrysClockFilter<P, Covariance::Shared>>{}),
        maker(std::type_identity<EmrysClockFilter<P, Covariance::PerParticle>>{}),
        maker(std::type_identity<EigenClockFilter<P, Covariance::Shared, Ranging::Factorization::WrittenOut>>{}),
        maker(std::type_identity<EigenClockFilter<P, Covariance::PerParticle, Ranging::Factorization::WrittenOut>>{}),
        maker(std::type_identity<EigenClockFilter<P, Covariance::Shared, Ranging::Factorization::EigenLlt>>{})
#ifdef EMRYS_BENCHMARK_PF
            ,
        [&] {
            return std::make_unique<PfClockFilter<P, Count, ResamplingSeed>>(
                scenario,
                receiverClock,
                initial,
                NoiseSeed
            );
        }
#endif
    );
}

/// Benchmarks a size at each count.
template <typename P>
[[nodiscard]] bool
benchmarkCounts(Options const & options)
{
    bool const thousand = benchmarkCase<P, 1000>(options);
    bool const tenThousand = benchmarkCase<P, 10'000>(options);
    bool const hundredThousand = benchmarkCase<P, 100'000>(options);
    bool const million = benchmarkCase<P, 1'000'000>(options);
    return thousand && tenThousand && hundredThousand && million;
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
    if (options.particles != 0 && options.particles != 1000 && options.particles != 10'000
        && options.particles != 100'000 && options.particles != 1'000'000)
    {
        static_cast<void>(std::fprintf(stderr, "the particle counts are 1000, 10000, 100000, and 1000000\n"));
        return 2;
    }
    if (!options.count)
    {
        Benchmark::printPreamble("Rao-Blackwellized particle filter, resampled at every step", "the alternatives");
        std::printf(
            "Nanoseconds per particle and step, the median, 99th percentile, and worst of %d batches of each filter,\n"
            "then ratios of medians. Covariances are of the particles' clocks.\n\n",
            options.samples
        );
    }

    bool const middle = benchmarkCounts<Ranging::Middle>(options);
    bool const large = benchmarkCounts<Ranging::Large>(options);
    return middle && large ? 0 : 1;
}
