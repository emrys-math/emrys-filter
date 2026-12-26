// The Rao-Blackwellized particle filter as a program would use it, one translation unit of the compile-cost table:
// COMPILE_COST_EMRYS chooses the EmrysFilter side (1) or hand-coded Eigen (0), each with one covariance for all
// particles. filterRun() has external linkage, so the compiler emits all of it although nothing calls it.

#include "scenario.h"

#if COMPILE_COST_EMRYS
#    include "emrys_clock.h"
#else
#    include "eigen_clock.h"
#endif

namespace RaoBlackwellized
{

/// Filters every range of \a run from the particles \a initial and returns the last log-likelihood, which keeps the
/// steps alive under optimization.
double
filterRun(
    ScenarioOf<Ranging::Middle> const & scenario,
    Clock const & receiverClock,
    Run<Ranging::Middle> const & run,
    Eigen::Matrix<double, ScenarioOf<Ranging::Middle>::StateSize, Eigen::Dynamic> const & initial
)
{
#if COMPILE_COST_EMRYS
    using Filter = EmrysClockFilter<Ranging::Middle, Covariance::Shared>;
#else
    using Filter = EigenClockFilter<Ranging::Middle, Covariance::Shared, Ranging::Factorization::EigenLlt>;
#endif
    auto filter = Filter{scenario, receiverClock, initial, 3, 4};
    for (auto const & z : run.ranges)
    {
        filter.step(z);
    }
    return filter.logLikelihood();
}

}  // namespace RaoBlackwellized
