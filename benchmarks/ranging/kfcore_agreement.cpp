// The precondition of the ranging benchmark against KFCore [benchmarks]: before any timing counts,
// EmrysFilter's U-D EKF of emrys_ranging_kinds.h and KFCore's of kfcore_ranging.h must agree in
// state and covariance, with the analytic Jacobian, the only one KFCore has, in float, the only
// scalar KFCore has. Both run Thornton's propagation and Bierman's update, so they compute the same
// posterior by nearly the same arithmetic; EmrysFilter's propagation weighs the process noise's
// Cholesky factor by ones where KFCore's weighs its U-D factors by their diagonal, and EmrysFilter
// decorrelates the ranges by their noise, which a diagonal noise leaves as they are: given as a
// dense matrix, it finds the noise diagonal at run time, and given by its variances, by its type.
// The EmrysFilter EKF's consistency carries to KFCore's through the agreement; agreement.cpp tests
// it. Issue #35.

#include "cases.h"
#include "distance.h"
#include "emrys_ranging_kinds.h"
#include "kfcore_ranging.h"
#include "scenario.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>

namespace
{

template <typename C>
class RangingKfCoreTest : public ::testing::Test
{};

TYPED_TEST_SUITE(RangingKfCoreTest, Ranging::KfCoreCases);

// Both filters, driven through the same simulated run of 500 steps, agree at every step to
// agreementTolerance, 1e-4 relative to the size of the state and covariance in float. The
// covariance is compared on its lower triangle, the part EmrysFilter guarantees.
TYPED_TEST(RangingKfCoreTest, ImplementationsAgree)
{
    constexpr int D = TypeParam::Dimension;
    constexpr int A = TypeParam::AnchorCount;
    double const tolerance = Ranging::agreementTolerance<float>;
    auto const scenario = Ranging::makeScenario<D, A>();
    auto const ranges = Ranging::rangesIn<float>(Ranging::simulate(scenario, 500, 1));
    auto emrys = Ranging::EmrysRangingKind<D, A, Ranging::FilterKind::UdEkf, float, TypeParam::Noise>{scenario};
    auto kfcore = Ranging::KfCoreRanging<D, A>{scenario};
    for (std::size_t k = 0; k < ranges.size(); ++k)
    {
        emrys.propagate();
        kfcore.propagate();
        emrys.update(ranges[k]);
        kfcore.update(ranges[k]);
        Ranging::Distance const d =
            Ranging::distance(emrys.mean(), emrys.covarianceLower(), kfcore.mean(), kfcore.covariance());
        ASSERT_LT(d.mean, tolerance) << "at step " << k;
        ASSERT_LT(d.cov, tolerance) << "at step " << k;
    }
}

}  // namespace
