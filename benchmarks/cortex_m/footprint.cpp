// One implementation of the ranging EKF on a Cortex-M, for the footprint table of claim 6
// [embedded-builds]: the size of ../ranging/scenario.h that FOOTPRINT_SIZE names, 0 the small, 1 the middle, and 2 the
// large, in float with the analytic Jacobian, stepped over a simulated run, by the implementation FOOTPRINT_FILTER
// names: 1 EmrysFilter, 2 hand-coded Eigen, the benchmarks' EKF written with Eigen's LLT, 3 TinyEKF, and in U-D form 4
// EmrysFilter and 5 KFCore, with EmrysFilter's filters given the ranges' noise by its variances, as cycles.cpp gives
// them. 0 runs the simulator alone at that size, which every program of the size shares, so that a filter's footprint
// is its program's less that one's. A program passes when its estimate ends within 2 m of the true position, which each
// filter's does.

#include "../ranging/scenario.h"
#include "semihosting.h"

#include <cmath>

#if FOOTPRINT_FILTER == 1
#    include "../ranging/emrys_ranging.h"
#elif FOOTPRINT_FILTER == 2
#    include "../ranging/eigen_ranging.h"
#elif FOOTPRINT_FILTER == 3
#    include "../ranging/tinyekf_ranging.h"
#elif FOOTPRINT_FILTER == 4
#    include "../ranging/emrys_ranging_kinds.h"
#elif FOOTPRINT_FILTER == 5
#    include "../ranging/kfcore_ranging.h"
#elif FOOTPRINT_FILTER != 0
#    error "FOOTPRINT_FILTER is 0, the simulator alone, or 1 to 5, a filter"
#endif

namespace
{

#if FOOTPRINT_SIZE == 0
using Problem = Ranging::Small;
#elif FOOTPRINT_SIZE == 1
using Problem = Ranging::Middle;
#elif FOOTPRINT_SIZE == 2
using Problem = Ranging::Large;
#else
#    error "FOOTPRINT_SIZE is 0, 1, or 2, the small, middle, or large size"
#endif
constexpr int Dimension = Problem::Dimension;
constexpr int AnchorCount = Problem::AnchorCount;
constexpr int Steps = 200;

#if FOOTPRINT_FILTER == 1
using Filter = Ranging::EmrysRanging<Problem, Ranging::Jacobian::Analytic, float>;
constexpr char const * Name = "EmrysFilter";
#elif FOOTPRINT_FILTER == 2
using Filter = Ranging::EigenRanging<Problem, Ranging::Jacobian::Analytic, float, Ranging::Factorization::EigenLlt>;
constexpr char const * Name = "hand-coded Eigen";
#elif FOOTPRINT_FILTER == 3
using Filter = Ranging::TinyEkfRanging<Problem, float>;
constexpr char const * Name = "TinyEKF";
#elif FOOTPRINT_FILTER == 4
using Ranging::FilterKind;
using Filter = Ranging::EmrysRangingKind<Problem, FilterKind::UdEkf, float>;
constexpr char const * Name = "EmrysFilter U-D";
#elif FOOTPRINT_FILTER == 5
using Filter = Ranging::KfCoreRanging<Problem>;
constexpr char const * Name = "KFCore";
#else
constexpr char const * Name = "simulator";
#endif

#if FOOTPRINT_FILTER != 0
/// The mean of \a filter, whose accessor differs by implementation.
template <typename F>
[[nodiscard]] Eigen::Matrix<float, Ranging::ScenarioOf<Problem>::StateSize, 1>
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
#endif

}  // namespace

int
program()
{
    auto const scenario = Ranging::makeScenarioOf<Problem>();
    auto simulator = Ranging::SimulatorOf<Problem>{scenario, 1};
#if FOOTPRINT_FILTER == 0
    double sum = 0;
    for (int k = 0; k < Steps; ++k)
    {
        sum += simulator.step().sum();
    }
    bool const passed = std::isfinite(sum);
#else
    auto filter = Filter{scenario};
    for (int k = 0; k < Steps; ++k)
    {
        Eigen::Matrix<float, AnchorCount, 1> const z = simulator.step().template cast<float>();
        filter.propagate();
        filter.update(z);
    }
    Eigen::Matrix<double, Dimension, 1> const position =
        meanOf(filter).template head<Dimension>().template cast<double>();
    double const error = (simulator.truth().template head<Dimension>() - position).norm();
    bool const passed = error < 2.0;
#endif
    Semihosting::write(passed ? "PASS " : "FAIL ");
    Semihosting::write(Name);
    Semihosting::write("\n");
    return passed ? 0 : 1;
}
