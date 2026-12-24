// The ranging filter as a program would use it, one translation unit of the compile-cost table:
// COMPILE_COST_EMRYS chooses the EmrysFilter side (1) or hand-coded Eigen (0), the filter written
// with Eigen's LLT, and COMPILE_COST_KIND the linearization. filterRun() has external linkage, so
// the compiler emits all of it although nothing calls it.

#include "scenario.h"

#if COMPILE_COST_EMRYS
#    include "emrys_ranging.h"
#else
#    include "eigen_ranging.h"
#endif

namespace Ranging
{

/// Filters every range of \a run and returns a sum of the final mean, which keeps the steps alive
/// under optimization.
double
filterRun(ScenarioOf<Small> const & scenario, TrajectoryOf<Small> const & run)
{
#if COMPILE_COST_EMRYS
    auto filter = EmrysRanging<Small, Jacobian::COMPILE_COST_KIND>{scenario};
#else
    auto filter = EigenRanging<Small, Jacobian::COMPILE_COST_KIND, double, Factorization::EigenLlt>{scenario};
#endif
    for (auto const & z : run.ranges)
    {
        filter.propagate();
        filter.update(z);
    }
#if COMPILE_COST_EMRYS
    return filter.state().mean().sum();
#else
    return filter.mean().sum();
#endif
}

}  // namespace Ranging
