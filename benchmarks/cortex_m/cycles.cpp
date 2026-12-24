// Cycles per step of the ranging EKF on a Cortex-M board, for claim 6 [embedded-builds]: the three sizes of
// ../ranging/scenario.h in float with the analytic Jacobian, each stepped over the same
// simulated run by the implementation CYCLES_FILTER names, as footprint.cpp's FOOTPRINT_FILTER
// does: 1 EmrysFilter, 2 hand-coded Eigen, the benchmarks' EKF written with Eigen's LLT, 3 TinyEKF, and in U-D form
// 4 EmrysFilter and 5 KFCore. EmrysFilter's filters are given the ranges' noise as one variance, as a
// user gives noise that is the same on every reading (decisions.md [zero-mean-gaussians]); KFCore takes its diagonal.
// Each implementation is a program of its own, so that the code GCC makes of one, and where it puts it, does not depend
// on the others; cycles.py merges their rows. A step is a propagation and an update, timed by the core's cycle counter
// (cycle_counter.h). The simulation runs first, in double, so none of its cost is in a step. A board runs nothing else,
// so every step of a run is counted, the first included, with its cold caches. The program prints a Markdown row per
// case of the least, median, and most cycles of a step, and passes when the estimate ends within 2 m of the true
// position, as footprint.cpp's does. QEMU does not model the counter, so the program runs on a board only.

#include "../ranging/scenario.h"
#include "board.h"
#include "cycle_counter.h"
#include "semihosting.h"

#if CYCLES_FILTER == 1
#    include "../ranging/emrys_ranging.h"
#elif CYCLES_FILTER == 2
#    include "../ranging/eigen_ranging.h"
#elif CYCLES_FILTER == 3
#    include "../ranging/tinyekf_ranging.h"
#elif CYCLES_FILTER == 4
#    include "../ranging/emrys_ranging_kinds.h"
#elif CYCLES_FILTER == 5
#    include "../ranging/kfcore_ranging.h"
#else
#    error "CYCLES_FILTER is 1 to 5, a filter"
#endif

#include <algorithm>
#include <array>
#include <cstdint>

namespace
{

using Ranging::Jacobian;

#if CYCLES_FILTER == 1
template <typename P>
using Filter = Ranging::EmrysRanging<P, Jacobian::Analytic, float>;
constexpr char const * Name = "EmrysFilter";
#elif CYCLES_FILTER == 2
template <typename P>
using Filter = Ranging::EigenRanging<P, Jacobian::Analytic, float, Ranging::Factorization::EigenLlt>;
constexpr char const * Name = "hand-coded Eigen";
#elif CYCLES_FILTER == 3
template <typename P>
using Filter = Ranging::TinyEkfRanging<P, float>;
constexpr char const * Name = "TinyEKF";
#elif CYCLES_FILTER == 4
template <typename P>
using Filter = Ranging::EmrysRangingKind<P, Ranging::FilterKind::UdEkf, float>;
constexpr char const * Name = "EmrysFilter U-D";
#else
template <typename P>
using Filter = Ranging::KfCoreRanging<P>;
constexpr char const * Name = "KFCore";
#endif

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

/// A simulated run of the size P: the ranges of each step in float, and the true position after the last.
template <typename P>
struct Run
{
    std::array<Eigen::Matrix<float, P::AnchorCount, 1>, Steps> ranges;
    Eigen::Matrix<double, P::Dimension, 1> position;
};

/// Writes \a thousandths, a count of thousandths, as a decimal with one place, rounded.
void
writeTenths(std::uint64_t thousandths)
{
    std::uint64_t const tenths = (thousandths + 50) / 100;
    Semihosting::write(static_cast<long>(tenths / 10));
    Semihosting::write(".");
    Semihosting::write(static_cast<long>(tenths % 10));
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

/// Steps the filter over \a run from \a scenario's prior, and returns the cycles of a step.
template <typename P>
[[nodiscard]] Cycles
measure(Ranging::ScenarioOf<P> const & scenario, Run<P> const & run)
{
    auto filter = Filter<P>{scenario};
    CycleCounter::escape(filter);
    CycleCounter::escape(run);
    std::array<std::uint32_t, Steps> cycles{};
    for (int k = 0; k < Steps; ++k)
    {
        std::uint32_t const start = CycleCounter::now();
        filter.propagate();
        filter.update(run.ranges[static_cast<std::size_t>(k)]);
        cycles[static_cast<std::size_t>(k)] = CycleCounter::now() - start;
    }
    Eigen::Matrix<double, P::Dimension, 1> const position =
        meanOf(filter).template head<P::Dimension>().template cast<double>();
    std::ranges::sort(cycles);
    return {cycles.front(), cycles[Steps / 2], cycles.back(), (run.position - position).norm() < 2.0};
}

/// Times the filter at the size P, writes its row, and returns whether it ended near the true position.
template <typename P>
[[nodiscard]] bool
timeCase(char const * caseName)
{
    auto const scenario = Ranging::makeScenarioOf<P>();
    auto simulator = Ranging::SimulatorOf<P>{scenario, 1};
    auto run = Run<P>{};
    for (auto & ranges : run.ranges)
    {
        ranges = simulator.step().template cast<float>();
    }
    run.position = simulator.truth().template head<P::Dimension>();

    Cycles const cycles = measure(scenario, run);
    Semihosting::write("| ");
    Semihosting::write(caseName);
    Semihosting::write(" | ");
    Semihosting::write(Name);
    Semihosting::write(" | ");
    Semihosting::write(static_cast<long>(cycles.least));
    Semihosting::write(" | ");
    Semihosting::write(static_cast<long>(cycles.median));
    Semihosting::write(" | ");
    Semihosting::write(static_cast<long>(cycles.most));
    Semihosting::write(" | ");
    // microseconds at the median: cycles * 1e9 / clock is thousandths of a microsecond
    writeTenths(std::uint64_t{cycles.median} * 1'000'000'000u / Board::coreClock());
    Semihosting::write(" |\n");
    return cycles.near;
}

}  // namespace

int
program()
{
    CycleCounter::enable();
    Semihosting::write(Board::description());
    Semihosting::write("\n\n| Case | Implementation | Least cycles | Median | Most | Median us |\n");
    Semihosting::write("|---|---|---:|---:|---:|---:|\n");
    bool const small = timeCase<Ranging::Small>("2D, 2 anchors");
    bool const middle = timeCase<Ranging::Middle>("3D, 6 anchors");
    bool const large = timeCase<Ranging::Large>("3D, 24 anchors");
    bool const passed = small && middle && large;
    Semihosting::write(passed ? "PASS every estimate ended within 2 m\n" : "FAIL an estimate ended 2 m or more away\n");
    return passed ? 0 : 1;
}
