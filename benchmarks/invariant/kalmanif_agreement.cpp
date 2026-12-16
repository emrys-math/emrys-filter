// The preconditions of the invariant filter's pair with kalmanif [benchmarks]: EmrysFilter's right-invariant EKF of
// emrys_invariant.h and kalmanif's of kalmanif_invariant.h agree in pose and covariance to rounding over a run.

#include "emrys_invariant.h"
#include "kalmanif_invariant.h"
#include "scenario.h"

#include <EmrysFilter/Spaces/Space.h>
#include <gtest/gtest.h>

#include <cstddef>

namespace
{

using Invariant::EmrysInvariant;
using Invariant::Scenario;
using Invariant::Kalmanif::KalmanifInvariant;

// Both filters, driven through the same simulated run, agree at every step. They compute the same quantities over the
// same error, in the world frame, by different arithmetic: kalmanif forms the gain by an explicit inverse of the
// innovation covariance and updates in Joseph form, where EmrysFilter solves by its factor and updates by
// P - K Pxy^T, so they differ by rounding. 1e-9, in the pose's differences and relative to the size of the
// covariance, leaves room for rounding accumulated over 1000 steps and nothing more.
TEST(KalmanifInvariant, ImplementationsAgree)
{
    auto const scenario = Invariant::makeScenario();
    auto const run = Invariant::simulate(scenario, 1000, 1);
    auto const space = EmrysInvariant::State{};
    auto emrys = EmrysInvariant{scenario};
    auto kalmanif = KalmanifInvariant{scenario};
    for (std::size_t k = 0; k < run.twist.size(); ++k)
    {
        emrys.propagate(run.twist[k]);
        kalmanif.propagate(run.twist[k]);
        emrys.update(run.sightings[k]);
        kalmanif.update(run.sightings[k]);
        Scenario::DifferenceMatrix const cov = kalmanif.covariance();
        Scenario::DifferenceMatrix const covError =
            (emrys.state().covarianceLower() - cov).template triangularView<Eigen::Lower>();
        ASSERT_LT(Emrys::minus(space, emrys.state().mean(), kalmanif.mean()).norm(), 1e-9) << "at step " << k;
        ASSERT_LT(covError.norm(), 1e-9 * cov.norm()) << "at step " << k;
    }
}

}  // namespace
