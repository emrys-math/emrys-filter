// The invariant filter benchmark's preconditions [benchmarks]: before any timing counts, the EmrysFilter and
// plain-Eigen right-invariant EKFs of emrys_invariant.h and eigen_invariant.h must agree in pose and covariance to
// rounding, and must be consistent by an NEES test.

#include "eigen_invariant.h"
#include "emrys_invariant.h"
#include "scenario.h"

#include <EmrysFilter/Core/ChiSquared.h>
#include <EmrysFilter/Spaces/Space.h>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>

namespace
{

using Invariant::EigenInvariant;
using Invariant::EmrysInvariant;
using Invariant::Scenario;

/// Drives the EmrysFilter EKF and the plain-Eigen one that factorizes as \a F through the same simulated run, and
/// asserts that they agree at every step.
template <Invariant::Factorization F>
void
expectAgreement()
{
    auto const scenario = Invariant::makeScenario();
    auto const run = Invariant::simulate(scenario, 1000, 1);
    auto const space = EmrysInvariant::State{};
    auto emrys = EmrysInvariant{scenario};
    auto eigen = EigenInvariant<F>{scenario};
    for (std::size_t k = 0; k < run.twist.size(); ++k)
    {
        emrys.propagate(run.twist[k]);
        eigen.propagate(run.twist[k]);
        emrys.update(run.sightings[k]);
        eigen.update(run.sightings[k]);
        Scenario::DifferenceMatrix const bodyCov = eigen.bodyCovariance();
        Scenario::DifferenceMatrix const covError =
            (emrys.state().covarianceLower() - bodyCov).template triangularView<Eigen::Lower>();
        ASSERT_LT(Emrys::minus(space, emrys.state().mean(), eigen.mean()).norm(), 1e-9) << "at step " << k;
        ASSERT_LT(covError.norm(), 1e-9 * bodyCov.norm()) << "at step " << k;
    }
}

// Both implementations, driven through the same simulated run, agree at every step. They compute the same
// quantities over different differences, the library's over right-side ones and the hand-rolled filter's over
// left-side ones, which the adjoint of the pose relates exactly, so they differ by rounding; 1e-9, in the pose's
// differences and relative to the size of the covariance, leaves room for rounding accumulated over 1000 steps and
// nothing more, since a modeling difference, such as a wrong sign, a transposed rotation, or a missed carry, is of
// the order of the quantity. The covariance is compared on its lower triangle, the part the library guarantees.
TEST(InvariantTest, ImplementationsAgree)
{
    expectAgreement<Invariant::Factorization::WrittenOut>();
}

// So does the plain-Eigen EKF that factorizes the innovation covariance by Eigen's LLT and solves for the gain by
// its solve(), which differs from the library's factorization without square roots by rounding alone.
TEST(InvariantTest, ImplementationsAgreeByEigensFactorization)
{
    expectAgreement<Invariant::Factorization::EigenLlt>();
}

// The EmrysFilter EKF is consistent: over 50 independent runs, the average NEES at each checked step lies in the
// two-sided 99.9% interval of a chi-squared with 50 times the state's six degrees of freedom, divided by 50
// (Bar-Shalom, Li, and Kirubarajan (2001), §5.4), with the error taken as truth ⊟ estimate. The simulator moves the
// pose by the filters' model, and the first checked step is 25 steps after a start 0.5 m uncertain, by when the
// linearization error of the first updates has decayed. The agreement test carries the result to the plain-Eigen
// EKF.
TEST(InvariantTest, Consistent)
{
    constexpr int runs = 50;
    constexpr int steps = 200;
    constexpr int checkEvery = 25;
    auto const scenario = Invariant::makeScenario();
    auto const space = EmrysInvariant::State{};
    double const dof = runs * 6.0;
    double const lower = Emrys::chiSquaredQuantile<double>(0.0005, dof) / runs;
    double const upper = Emrys::chiSquaredQuantile<double>(0.9995, dof) / runs;

    auto nees = std::array<double, steps / checkEvery>{};
    for (int r = 0; r < runs; ++r)
    {
        auto const run = Invariant::simulate(scenario, steps, 100 + static_cast<unsigned>(r));
        auto filter = EmrysInvariant{scenario};
        for (std::size_t k = 0; k < std::size_t(steps); ++k)
        {
            filter.propagate(run.twist[k]);
            filter.update(run.sightings[k]);
            if ((k + 1) % checkEvery == 0)
            {
                Eigen::Matrix<double, 6, 1> const error = Emrys::minus(space, run.truth[k], filter.state().mean());
                nees[(k + 1) / checkEvery - 1] +=
                    error.dot(filter.state().covarianceLower().ldlt().solve(error)) / runs;
            }
        }
    }
    for (std::size_t c = 0; c < nees.size(); ++c)
    {
        EXPECT_GT(nees[c], lower) << "at step " << (c + 1) * checkEvery;
        EXPECT_LT(nees[c], upper) << "at step " << (c + 1) * checkEvery;
    }
}

}  // namespace
