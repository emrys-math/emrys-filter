// The precondition of the Rao-Blackwellized benchmark against pf [benchmarks]: pf's filter of pf_clock.h, seeded as the
// best case is, holds its particles, clocks, and weights to rounding after every update of a run. agreement.cpp
// compares EmrysFilter's with the same best case. docs/design/benchmarks.md, claim 3.

#include "comparison.h"
#include "pf_clock.h"
#include "scenario.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <memory>

namespace
{

template <typename P>
class PfClockFilterTest : public ::testing::Test
{};

using PfProblems = ::testing::Types<Ranging::Middle, Ranging::Large>;

TYPED_TEST_SUITE(PfClockFilterTest, PfProblems);

TYPED_TEST(PfClockFilterTest, AgreesWithTheBestCase)
{
    using P = TypeParam;
    using namespace RaoBlackwellized;
    auto const scenario = Particles::makeScenarioOf<P>();
    auto const receiverClock = makeClock();
    auto const run = simulate<P>(scenario, receiverClock, AgreementSteps, 1);
    auto const initial = Particles::drawInitialParticles(scenario, Eigen::Index(AgreementCount), 2);
    auto reference = ReferenceFilter<P>{scenario, receiverClock, initial, NoiseSeed, ResamplingSeed};
    using PfFilter = RecordingPfClockFilter<P, AgreementCount, ResamplingSeed>;
    auto const pf = std::make_unique<PfFilter>(scenario, receiverClock, initial, NoiseSeed);
    for (std::size_t k = 0; k < run.ranges.size(); ++k)
    {
        SCOPED_TRACE(::testing::Message() << "step " << k);
        reference.propagate();
        reference.update(run.ranges[k]);
        // The step resamples too; the record is of the particles before that.
        pf->step(run.ranges[k]);
        ASSERT_NO_FATAL_FAILURE(expectSameParticles(reference, *pf, AgreementCount));
        reference.resample();
    }
}

}  // namespace
