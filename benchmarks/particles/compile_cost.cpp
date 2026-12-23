// The particle filter as a program would use it, one translation unit of the compile-cost table:
// COMPILE_COST_EMRYS chooses the EmrysFilter side (1), with COMPILE_COST_KIND its likelihood, or
// the plain-Eigen one (0). filterRun() has external linkage, so the compiler emits all of it
// although nothing calls it.

#include "scenario.h"

#if COMPILE_COST_EMRYS
#    include "emrys_particles.h"
#else
#    include "eigen_particles.h"
#endif

namespace Particles
{

/// Filters every range of \a run from the particles \a initial and returns a sum of the final
/// log weights, which keeps the steps alive under optimization.
double
filterRun(
    ScenarioOf<Ranging::Small> const & scenario,
    Ranging::TrajectoryOf<Ranging::Small> const & run,
    Eigen::Matrix<double, ScenarioOf<Ranging::Small>::StateSize, Eigen::Dynamic> const & initial
)
{
#if COMPILE_COST_EMRYS
    auto filter = EmrysParticles<Ranging::Small, Likelihood::COMPILE_COST_KIND>{scenario, initial, 3};
#else
    auto filter = EigenParticles<Ranging::Small>{scenario, initial, 3};
#endif
    for (auto const & z : run.ranges)
    {
        filter.propagate();
        filter.update(z);
        filter.housekeep();
    }
#if COMPILE_COST_EMRYS
    return filter.state().logWeights().sum();
#else
    return filter.logWeights().sum();
#endif
}

}  // namespace Particles
