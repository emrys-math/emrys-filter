// The particle benchmark against pf: times EmrysFilter's bootstrap filter against pf's, both of pf_particles.h, on the
// ranging problem at the three sizes of ../ranging/scenario.h, both resampled systematically at every step, and reports
// the ratio of their time per particle and step. pf's side has one likelihood, the closed form its model computes;
// EmrysFilter takes its own from the noise's density or from the same closed form.
//
// The counts are those of benchmark.cpp: 1,000, 10,000, 100,000, and 1,000,000. pf holds a step's working arrays on the
// stack, 80 bytes per particle for a state of 6 (pf_particles.h), so the runner needs a stack of 128 MB: on Windows the
// linker reserves it (../CMakeLists.txt), and elsewhere main() raises the limit.
//
// Each case first runs both filters, seeded alike, through the same simulated run and stops if they disagree. Up to
// 10,000 particles they must hold the same particles at its end, as pf_agreement.cpp checks at every step. With more
// they can't: pf adds 1/N once per particle to place the resampling positions, EmrysFilter computes each position
// directly, and the difference in rounding gives a few of a million particles another ancestor, after which the two
// filters' draws part. So all but 1 in 10,000 particles must agree after one step, and the two estimates after 20. The
// case then times batches of steps through the pair driver of harness.h, alternating between the two filters.
//
// With --count, it only runs the agreement pass, one pass of each filter through runSteps over the whole run, for
// Callgrind:
//
//     valgrind --tool=callgrind --toggle-collect='*runSteps*' emrys_filter_pf_benchmark --count
//
// --particles N restricts a run to one count.

#include "../harness.h"
#include "pf_particles.h"
#include "scenario.h"

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>

#ifndef _WIN32
#    include <sys/resource.h>
#endif

namespace
{

using Benchmark::Options;
using Particles::Likelihood;

/// The steps in a simulated run; a timed filter starts over from the initial particles at its end.
constexpr std::size_t TrajectoryLength = 200;

/// The width of the table's first column: the dimension, the anchor count, the particle count, and the likelihood.
constexpr int LabelWidth = 23;

/// The largest count at which the two filters hold the same particles over a whole run.
constexpr std::size_t LargestExactCount = 10'000;

/// The steps after which the estimates are compared at a larger count.
constexpr std::size_t EstimateLength = 20;

/// Raises the limit of the stack to what pf needs at the largest count, or returns false if the system doesn't allow
/// it. On Windows the linker has set it.
[[nodiscard]] bool
raiseStackLimit()
{
#ifndef _WIN32
    constexpr rlim_t needed = rlim_t{128} * 1024 * 1024;
    auto limit = rlimit{};
    if (getrlimit(RLIMIT_STACK, &limit) != 0)
    {
        return false;
    }
    if (limit.rlim_cur == RLIM_INFINITY || limit.rlim_cur >= needed)
    {
        return true;
    }
    limit.rlim_cur = needed;
    return setrlimit(RLIMIT_STACK, &limit) == 0;
#else
    return true;
#endif
}

/// The share of the particles, one per column, that differ between \a a and \a b by more than rounding.
template <typename States>
[[nodiscard]] double
shareThatDiffers(States const & a, States const & b)
{
    Eigen::Index differing = 0;
    for (Eigen::Index i = 0; i < a.cols(); ++i)
    {
        differing += (a.col(i) - b.col(i)).norm() > 1e-9 * std::max(1.0, b.col(i).norm()) ? 1 : 0;
    }
    return static_cast<double>(differing) / static_cast<double>(a.cols());
}

/// The largest difference between the means of the particles \a a and \a b in any coordinate, in standard deviations
/// of \a b.
template <typename States>
[[nodiscard]] double
meanDifference(States const & a, States const & b)
{
    double largest = 0;
    for (Eigen::Index row = 0; row < a.rows(); ++row)
    {
        double const mean = b.row(row).mean();
        double const variance = (b.row(row).array() - mean).square().mean();
        largest = std::max(largest, std::abs(a.row(row).mean() - mean) / std::sqrt(variance));
    }
    return largest;
}

/// Benchmarks one case with \a Count particles and prints its row, or reports that the filters disagree and returns
/// false.
template <typename P, Likelihood K, std::size_t Count>
[[nodiscard]] bool
benchmarkCase(Options const & options)
{
    constexpr char const * likelihood = K == Likelihood::Noise ? "noise" : "own";
    auto const scenario = Particles::makeScenarioOf<P>();
    auto const run = Ranging::simulate(scenario, static_cast<int>(TrajectoryLength), 1);
    auto const initial = Particles::drawInitialParticles(scenario, Eigen::Index(Count), 2);
    auto const makeEmrys = [&] {
        return Particles::EmrysParticlesEveryStep<P, K>{scenario, initial, 3, 4};
    };
    auto const makePf = [&] {
        return Particles::PfParticles<P, Count>{scenario, initial, 3, 4};
    };
    auto const step = [&](auto & filter, std::size_t k) {
        filter.step(run.ranges[k]);
    };

    // The agreement pass, by the comparison that the count allows.
    {
        using States = typename Particles::PfParticles<P, Count>::States;
        auto emrys = makeEmrys();
        auto pf = makePf();
        auto const disagree = [&](char const * what, double error) {
            std::printf(
                "%dD, %2d anchors, %zu particles, %s: the filters disagree (%s %.3g)\n",
                P::Dimension,
                P::AnchorCount,
                Count,
                likelihood,
                what,
                error
            );
            return false;
        };
        if constexpr (Count <= LargestExactCount)
        {
            Benchmark::runSteps(emrys, step, 0, TrajectoryLength);
            Benchmark::runSteps(pf, step, 0, TrajectoryLength);
            States const states = pf.states();
            double const error = (emrys.states() - states).norm() / std::max(1.0, states.norm());
            if (!(error < 1e-9))
            {
                return disagree("particles, relative", error);
            }
        }
        else
        {
            Benchmark::runSteps(emrys, step, 0, 1);
            Benchmark::runSteps(pf, step, 0, 1);
            double const share = shareThatDiffers<States>(emrys.states(), pf.states());
            if (!(share <= 1e-4))
            {
                return disagree("share of the particles after one step", share);
            }
            Benchmark::runSteps(emrys, step, 1, EstimateLength);
            Benchmark::runSteps(pf, step, 1, EstimateLength);
            double const difference = meanDifference<States>(emrys.states(), pf.states());
            if (!(difference < 0.1))
            {
                return disagree("means, in standard deviations", difference);
            }
        }
        Benchmark::consume(emrys.states().sum() + pf.states().sum());
    }
    if (options.count)
    {
        return true;
    }

    auto emrys = Benchmark::Replay{makeEmrys, step, TrajectoryLength};
    auto pf = Benchmark::Replay{makePf, step, TrajectoryLength};
    Benchmark::PairTiming const perStep = Benchmark::timePair(options, emrys, pf);
    Benchmark::consume(emrys.filter().states().sum() + pf.filter().states().sum());

    auto const perParticle = Benchmark::PairTiming{
        perStep.emrys / static_cast<double>(Count),
        perStep.reference / static_cast<double>(Count)
    };
    char label[LabelWidth + 1];
    static_cast<void>(
        std::snprintf(label, sizeof label, "%dD %3d  %7zu  %-5s", P::Dimension, P::AnchorCount, Count, likelihood)
    );
    Benchmark::printRow(label, LabelWidth, perParticle, 1);
    return true;
}

/// Benchmarks a size with \a Count particles under each likelihood, unless the command line asks for another count.
template <typename P, std::size_t Count>
[[nodiscard]] bool
benchmarkSize(Options const & options)
{
    if (options.particles != 0 && options.particles != static_cast<long long>(Count))
    {
        return true;
    }
    bool const noise = benchmarkCase<P, Likelihood::Noise, Count>(options);
    bool const own = benchmarkCase<P, Likelihood::Own, Count>(options);
    return noise && own;
}

/// Benchmarks a size at each count.
template <typename P>
[[nodiscard]] bool
benchmarkCounts(Options const & options)
{
    bool const thousand = benchmarkSize<P, 1000>(options);
    bool const tenThousand = benchmarkSize<P, 10'000>(options);
    bool const hundredThousand = benchmarkSize<P, 100'000>(options);
    bool const million = benchmarkSize<P, 1'000'000>(options);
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
    if (!raiseStackLimit())
    {
        static_cast<void>(
            std::fprintf(stderr, "pf needs a stack of 128 MB, which the system's limit does not allow\n")
        );
        return 2;
    }
    if (!options.count)
    {
        Benchmark::printPreamble("Ranging bootstrap particle filter, resampled at every step", "pf");
        std::printf("Nanoseconds per particle and step, %d batches of each filter per case.\n\n", options.samples);
        std::printf(
            "Case: dimension, anchor count, particle count, and whether EmrysFilter's likelihood comes from the\n"
            "noise's density or the closed form that pf's model computes. Ratio: EmrysFilter's time over pf's.\n\n"
        );
        Benchmark::printColumns("case   particles  lik.", LabelWidth, "pf");
    }

    bool const small = benchmarkCounts<Ranging::Small>(options);
    bool const middle = benchmarkCounts<Ranging::Middle>(options);
    bool const large = benchmarkCounts<Ranging::Large>(options);
    return small && middle && large ? 0 : 1;
}
