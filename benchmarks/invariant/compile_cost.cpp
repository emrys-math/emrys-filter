// The invariant filter as a program would use it, one translation unit of the compile-cost table:
// COMPILE_COST_EMRYS chooses the EmrysFilter side (1) or hand-coded Eigen (0), the filter written
// with Eigen's LLT. filterRun() has external linkage, so the compiler emits all of it although nothing calls it.

#include "scenario.h"

#if COMPILE_COST_EMRYS
#    include "emrys_invariant.h"
#else
#    include "eigen_invariant.h"
#endif

namespace Invariant
{

/// Filters every sighting of \a run and returns a sum of the final estimate, which keeps the steps alive under
/// optimization.
double
filterRun(Scenario const & scenario, Trajectory const & run)
{
#if COMPILE_COST_EMRYS
    auto filter = EmrysInvariant{scenario};
#else
    auto filter = EigenInvariant<Factorization::EigenLlt>{scenario};
#endif
    for (std::size_t k = 0; k < run.twist.size(); ++k)
    {
        filter.propagate(run.twist[k]);
        filter.update(run.sightings[k]);
    }
#if COMPILE_COST_EMRYS
    return filter.state().mean().sum();
#else
    return filter.mean().sum();
#endif
}

}  // namespace Invariant
