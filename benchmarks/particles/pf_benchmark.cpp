// The particle benchmark against pf: times EmrysFilter's bootstrap filter against pf's, both of pf_particles.h, on the
// ranging problem at the three sizes of ../ranging/scenario.h, both resampled systematically at every step, and reports
// the ratio of their time per particle and step. pf's side has one likelihood, the closed form its model computes;
// EmrysFilter takes its own from the noise's density or from the same closed form.
//
// The counts are 1,000 and 10,000. pf holds a step's working arrays on the stack, 80 bytes per particle for a state of
// 6, which at 100,000 is all of a Linux program's 8 MB (pf_particles.h).
//
// Each case first runs both filters, seeded alike, through the same simulated run and checks that they hold the same
// particles at its end, as pf_agreement.cpp does at every step, and stops if they don't. It then times batches of steps
// through the pair driver of harness.h, alternating between the two filters.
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

#include <algorithm>
#include <cstddef>
#include <cstdio>

namespace
{

using Benchmark::Options;
using Particles::Likelihood;

/// The steps in a simulated run; a timed filter starts over from the initial particles at its end.
constexpr std::size_t TrajectoryLength = 200;

/// The width of the table's first column: the dimension, the anchor count, the particle count, and the likelihood.
constexpr int LabelWidth = 23;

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

    // The agreement pass: one pass of each filter over the whole run, then a comparison.
    {
        auto emrys = makeEmrys();
        auto pf = makePf();
        Benchmark::runSteps(emrys, step, 0, TrajectoryLength);
        Benchmark::runSteps(pf, step, 0, TrajectoryLength);
        auto const states = pf.states();
        double const error = (emrys.states() - states).norm() / std::max(1.0, states.norm());
        Benchmark::consume(emrys.states().sum() + states.sum());
        if (!(error < 1e-9))
        {
            std::printf(
                "%dD, %2d anchors, %zu particles, %s: the filters disagree (particles %.3g relative)\n",
                P::Dimension,
                P::AnchorCount,
                Count,
                likelihood,
                error
            );
            return false;
        }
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
    std::snprintf(label, sizeof label, "%dD %3d  %7zu  %-5s", P::Dimension, P::AnchorCount, Count, likelihood);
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
    if (options.particles != 0 && options.particles != 1000 && options.particles != 10'000)
    {
        std::fprintf(stderr, "the particle counts are 1000 and 10000\n");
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

    bool const small = benchmarkSize<Ranging::Small, 1000>(options);
    bool const smallMore = benchmarkSize<Ranging::Small, 10'000>(options);
    bool const middle = benchmarkSize<Ranging::Middle, 1000>(options);
    bool const middleMore = benchmarkSize<Ranging::Middle, 10'000>(options);
    bool const large = benchmarkSize<Ranging::Large, 1000>(options);
    bool const largeMore = benchmarkSize<Ranging::Large, 10'000>(options);
    return small && smallMore && middle && middleMore && large && largeMore ? 0 : 1;
}
