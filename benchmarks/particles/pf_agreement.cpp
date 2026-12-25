// The precondition of the particle benchmark against pf [benchmarks]: pf's bootstrap filter of pf_particles.h and
// EmrysFilter's, both resampled systematically at every step and seeded alike, hold the same particles to rounding,
// under each likelihood the benchmark times. docs/design/benchmarks.md, claim 3.

#include "pf_particles.h"
#include "scenario.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>

namespace
{

using Particles::Likelihood;

/// A case: a size of the problem, a particle count, and EmrysFilter's likelihood.
template <typename Problem_, std::size_t Count_, Likelihood Kind_>
struct PfCase
{
    using Problem = Problem_;
    static constexpr std::size_t Count = Count_;
    static constexpr Likelihood Kind = Kind_;
};

template <typename C>
class PfParticlesTest : public ::testing::Test
{};

// Four thousand particles at the large size too, where the other pair's cases take sixteen thousand: pf's arrays for
// those overflow the 1 MB stack of a Windows program.
using PfCases = ::testing::Types<
    PfCase<Ranging::Small, 1000, Likelihood::Noise>,
    PfCase<Ranging::Small, 1000, Likelihood::Own>,
    PfCase<Ranging::Middle, 4000, Likelihood::Noise>,
    PfCase<Ranging::Middle, 4000, Likelihood::Own>,
    PfCase<Ranging::Large, 4000, Likelihood::Noise>,
    PfCase<Ranging::Large, 4000, Likelihood::Own>>;

TYPED_TEST_SUITE(PfParticlesTest, PfCases);

// The two filters hold the same particles at every step of a run. They draw the same normals and the same resampling
// offsets, so they differ by rounding, and 1e-9 relative to the size of the set leaves room for that and nothing more:
// a likelihood that differed would select other ancestors at the next resample, which moves whole particles. The
// weights need no test of their own, since both filters' are equal after each resample.
TYPED_TEST(PfParticlesTest, ImplementationsAgree)
{
    using P = typename TypeParam::Problem;
    auto const scenario = Particles::makeScenarioOf<P>();
    auto const run = Ranging::simulate(scenario, 300, 1);
    auto const initial = Particles::drawInitialParticles(scenario, Eigen::Index(TypeParam::Count), 2);
    auto emrys = Particles::EmrysParticlesEveryStep<P, TypeParam::Kind>{scenario, initial, 3, 4};
    auto pf = Particles::PfParticles<P, TypeParam::Count>{scenario, initial, 3, 4};
    for (std::size_t k = 0; k < run.ranges.size(); ++k)
    {
        emrys.step(run.ranges[k]);
        pf.step(run.ranges[k]);
        auto const states = pf.states();
        ASSERT_TRUE(states.allFinite()) << "at step " << k;
        ASSERT_LT((emrys.states() - states).norm(), 1e-9 * std::max(1.0, states.norm())) << "at step " << k;
    }
}

}  // namespace
