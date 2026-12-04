// Cycles per step of the ranging EKF on a Cortex-M board, for claim 6 [embedded-builds]: the cases
// of 2D with 4 anchors and 3D with 6 in float with the analytic Jacobian, each stepped by the
// hand-written Eigen EKF of the benchmarks, by EmrysFilter, and by TinyEKF over the same simulated
// run, one implementation after another. A step is a prediction and an update, timed by the core's
// cycle counter (cycle_counter.h). The simulation runs first, in double, so none of its cost is in
// a step. A board runs nothing else, so every step of a run is counted, the first included, with its
// cold caches. The program prints a Markdown table of the least, median, and most cycles of a step,
// and passes when each filter's estimate ends within 2 m of the true position, as footprint.cpp's
// does. QEMU does not model the counter, so the program runs on a board only.

#include "../ranging/eigen_ranging.h"
#include "../ranging/emrys_ranging.h"
#include "../ranging/scenario.h"
#include "../ranging/tinyekf_ranging.h"
#include "board.h"
#include "cycle_counter.h"
#include "semihosting.h"

#include <algorithm>
#include <array>
#include <cstdint>

namespace
{

using Ranging::Jacobian;

constexpr int Steps = 200;

/// The least, median, and most cycles of a step, and whether the estimate ended within 2 m of the
/// true position.
struct Cycles
{
    std::uint32_t least;
    std::uint32_t median;
    std::uint32_t most;
    bool near;
};

/// A simulated run of the case of dimension D with A anchors: the ranges of each step in float, and
/// the true position after the last.
template <int D, int A>
struct Run
{
    std::array<Eigen::Matrix<float, A, 1>, Steps> ranges;
    Eigen::Matrix<double, D, 1> position;
};

/// Writes \a value in thousandths as a decimal with \a places places, rounded.
void
writeThousandths(std::uint64_t value, int places)
{
    std::uint64_t scale = 1;
    for (int i = places; i < 3; ++i)
    {
        scale *= 10;
    }
    std::uint64_t const rounded = (value + scale / 2) / scale;
    std::uint64_t divisor = 1;
    for (int i = 0; i < places; ++i)
    {
        divisor *= 10;
    }
    Semihosting::write(static_cast<long>(rounded / divisor));
    Semihosting::write(".");
    char digits[4] = {};
    std::uint64_t fraction = rounded % divisor;
    for (int i = places - 1; i >= 0; --i)
    {
        digits[i] = static_cast<char>('0' + fraction % 10);
        fraction /= 10;
    }
    Semihosting::write(digits);
}

/// The mean of \a filter, whose accessor differs by implementation.
template <typename F>
[[nodiscard]] auto
meanOf(F const & filter)
{
    if constexpr (requires { filter.state().mean(); })
    {
        return filter.state().mean();
    }
    else
    {
        return filter.mean();
    }
}

/// Steps a Filter over \a run from \a scenario's prior, and returns the cycles of a step.
template <typename Filter, int D, int A>
[[nodiscard]] Cycles
measure(Ranging::Scenario<D, A> const & scenario, Run<D, A> const & run)
{
    auto filter = Filter{scenario};
    CycleCounter::escape(filter);
    CycleCounter::escape(run);
    std::array<std::uint32_t, Steps> cycles{};
    for (int k = 0; k < Steps; ++k)
    {
        std::uint32_t const start = CycleCounter::now();
        filter.predict();
        filter.update(run.ranges[static_cast<std::size_t>(k)]);
        cycles[static_cast<std::size_t>(k)] = CycleCounter::now() - start;
    }
    Eigen::Matrix<double, D, 1> const position = meanOf(filter).template head<D>().template cast<double>();
    std::ranges::sort(cycles);
    return {cycles.front(), cycles[Steps / 2], cycles.back(), (run.position - position).norm() < 2.0};
}

/// Writes the row of implementation \a name in case \a caseName, with its median over \a reference's.
void
writeRow(char const * caseName, char const * name, Cycles const & cycles, Cycles const & reference)
{
    Semihosting::write("| ");
    Semihosting::write(caseName);
    Semihosting::write(" | ");
    Semihosting::write(name);
    Semihosting::write(" | ");
    Semihosting::write(static_cast<long>(cycles.least));
    Semihosting::write(" | ");
    Semihosting::write(static_cast<long>(cycles.median));
    Semihosting::write(" | ");
    Semihosting::write(static_cast<long>(cycles.most));
    Semihosting::write(" | ");
    // microseconds at the median: cycles * 1e9 / clock is thousandths of a microsecond
    writeThousandths(std::uint64_t{cycles.median} * 1'000'000'000u / Board::coreClock(), 1);
    Semihosting::write(" | ");
    writeThousandths(std::uint64_t{cycles.median} * 1000u / reference.median, 2);
    Semihosting::write(" |\n");
}

/// Times the three implementations on the case of dimension D with A anchors, writes their rows,
/// and returns whether each ended near the true position.
template <int D, int A>
[[nodiscard]] bool
timeCase(char const * caseName)
{
    auto const scenario = Ranging::makeScenario<D, A>();
    auto simulator = Ranging::Simulator<D, A>{scenario, 1};
    auto run = Run<D, A>{};
    for (auto & ranges : run.ranges)
    {
        ranges = simulator.step().template cast<float>();
    }
    run.position = simulator.truth().template head<D>();

    using Hand = Ranging::EigenRanging<D, A, Jacobian::Analytic, float>;
    using Emrys = Ranging::EmrysRanging<D, A, Jacobian::Analytic, float>;
    using Tiny = Ranging::TinyEkfRanging<D, A, float>;
    Cycles const hand = measure<Hand>(scenario, run);
    Cycles const emrys = measure<Emrys>(scenario, run);
    Cycles const tiny = measure<Tiny>(scenario, run);
    writeRow(caseName, "hand code", hand, hand);
    writeRow(caseName, "EmrysFilter", emrys, hand);
    writeRow(caseName, "TinyEKF", tiny, hand);
    return hand.near && emrys.near && tiny.near;
}

}  // namespace

int
program()
{
    CycleCounter::enable();
    Semihosting::write(Board::description());
    Semihosting::write(
        "\n\n| Case | Implementation | Least cycles | Median | Most | Median us | Median over the hand code's |\n"
    );
    Semihosting::write("|---|---|---:|---:|---:|---:|---:|\n");
    bool const planar = timeCase<2, 4>("2D, 4 anchors");
    bool const spatial = timeCase<3, 6>("3D, 6 anchors");
    bool const passed = planar && spatial;
    Semihosting::write(passed ? "PASS every estimate ended within 2 m\n" : "FAIL an estimate ended 2 m or more away\n");
    return passed ? 0 : 1;
}
