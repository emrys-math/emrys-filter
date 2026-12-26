// The preconditions of the Rao-Blackwellized benchmark [benchmarks]: before any timing counts, EmrysFilter's filter
// with one covariance for all particles and with one for each, and the filters written by hand, seeded alike, must hold
// the same particles, clocks, and weights to rounding, and EmrysFilter's must be consistent by an NEES test.
// docs/design/benchmarks.md, claim 3. pf's filter is compared in pf_agreement.cpp.

#include "comparison.h"
#include "eigen_clock.h"
#include "emrys_clock.h"
#include "scenario.h"

#include <EmrysFilter/Core/ChiSquared.h>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <type_traits>

namespace
{

using RaoBlackwellized::Covariance;

/// A size of the problem and the particles its consistency test takes.
template <typename Problem_, Eigen::Index ConsistentCount_>
struct ClockCase
{
    using Problem = Problem_;
    static constexpr Eigen::Index ConsistentCount = ConsistentCount_;
};

template <typename C>
class ClockFilterTest : public ::testing::Test
{};

// The small size of the other problems has two ranges, which leave a position in the plane and an offset unobserved.
using ClockCases = ::testing::Types<ClockCase<Ranging::Middle, 4000>, ClockCase<Ranging::Large, 16000>>;

TYPED_TEST_SUITE(ClockFilterTest, ClockCases);

// The four other filters hold the best case's particles after every update of a run. They draw the same normals and
// resampling offsets in the same order. With one covariance and with one for each particle the filters agree because
// the clock's model and its Jacobian are the same at every particle.
TYPED_TEST(ClockFilterTest, ImplementationsAgree)
{
    using P = typename TypeParam::Problem;
    using namespace RaoBlackwellized;
    auto const scenario = Particles::makeScenarioOf<P>();
    auto const receiverClock = makeClock();
    auto const run = simulate<P>(scenario, receiverClock, AgreementSteps, 1);
    auto const initial = Particles::drawInitialParticles(scenario, Eigen::Index(AgreementCount), 2);
    auto const make = [&]<typename Filter>(std::type_identity<Filter>) {
        return Filter{scenario, receiverClock, initial, NoiseSeed, ResamplingSeed};
    };
    auto reference = make(std::type_identity<ReferenceFilter<P>>{});
    auto each =
        make(std::type_identity<EigenClockFilter<P, Covariance::PerParticle, Ranging::Factorization::WrittenOut>>{});
    auto llt = make(std::type_identity<EigenClockFilter<P, Covariance::Shared, Ranging::Factorization::EigenLlt>>{});
    auto emrysShared = make(std::type_identity<EmrysClockFilter<P, Covariance::Shared>>{});
    auto emrysEach = make(std::type_identity<EmrysClockFilter<P, Covariance::PerParticle>>{});
    for (std::size_t k = 0; k < run.ranges.size(); ++k)
    {
        SCOPED_TRACE(::testing::Message() << "step " << k);
        reference.propagate();
        reference.update(run.ranges[k]);
        auto const expectSame = [&](char const * name, auto & filter) {
            SCOPED_TRACE(name);
            filter.propagate();
            filter.update(run.ranges[k]);
            expectSameParticles(reference, filter, AgreementCount);
            filter.resample();
        };
        ASSERT_NO_FATAL_FAILURE(expectSame("the best case, a covariance per particle", each));
        ASSERT_NO_FATAL_FAILURE(expectSame("Eigen's LLT", llt));
        ASSERT_NO_FATAL_FAILURE(expectSame("EmrysFilter, one covariance", emrysShared));
        ASSERT_NO_FATAL_FAILURE(expectSame("EmrysFilter, a covariance per particle", emrysEach));
        reference.resample();
    }
}

// EmrysFilter's filter is consistent: over 50 independent runs, the average NEES of its estimate of the receiver and
// its clock at each checked step lies in the two-sided 99.9% interval of a chi-squared with 50 times the state's
// degrees of freedom, divided by 50 (Bar-Shalom, Li, and Kirubarajan (2001), §5.4), widened by a quarter on each side
// for the bias of a finite set of particles, as in ../particles/agreement.cpp. The agreement tests carry the result to
// the others.
template <typename C>
void
checkConsistent()
{
    using P = typename C::Problem;
    using namespace RaoBlackwellized;
    constexpr int runs = 50;
    constexpr int steps = 100;
    constexpr int checkEvery = 25;
    constexpr int receiverSize = ScenarioOf<P>::StateSize;
    constexpr int size = receiverSize + 2;
    auto const scenario = Particles::makeScenarioOf<P>();
    auto const receiverClock = makeClock();
    double const dof = runs * double(size);
    double const lower = 0.75 * Emrys::chiSquaredQuantile<double>(0.0005, dof) / runs;
    double const upper = 1.25 * Emrys::chiSquaredQuantile<double>(0.9995, dof) / runs;

    auto nees = std::array<double, steps / checkEvery>{};
    for (int r = 0; r < runs; ++r)
    {
        auto const seed = static_cast<unsigned>(r);
        auto const run = simulate<P>(scenario, receiverClock, steps, 100 + seed);
        auto const initial = Particles::drawInitialParticles(scenario, C::ConsistentCount, 200 + seed);
        auto filter = EmrysClockFilter<P, Covariance::Shared>{scenario, receiverClock, initial, 300 + seed, 400 + seed};
        for (std::size_t k = 0; k < std::size_t(steps); ++k)
        {
            filter.propagate();
            filter.update(run.ranges[k]);
            // The estimate is taken before the resampling, which only adds noise to it.
            if ((k + 1) % checkEvery == 0)
            {
                auto const density = filter.state().toDensity();
                ASSERT_TRUE(density.has_value()) << "at step " << k << " of run " << r;
                auto const estimate = density->collapsed();
                Eigen::Matrix<double, size, 1> error = -estimate.mean();
                error.template head<receiverSize>() += run.motion[k];
                error.template tail<2>() += run.clock[k];
                nees[(k + 1) / checkEvery - 1] += error.dot(estimate.covarianceLower().ldlt().solve(error)) / runs;
            }
            filter.resample();
        }
    }
    for (std::size_t c = 0; c < nees.size(); ++c)
    {
        EXPECT_GT(nees[c], lower) << "at step " << (c + 1) * checkEvery;
        EXPECT_LT(nees[c], upper) << "at step " << (c + 1) * checkEvery;
    }
}

// MSVC's Debug build doesn't optimize, so it skips the large size, as ../particles/agreement.cpp does and for its
// reason calls the check from the branch the skip discards.
TYPED_TEST(ClockFilterTest, Consistent)
{
#if defined(_MSC_VER) && !defined(__clang__) && defined(_DEBUG)
    if constexpr (std::is_same_v<typename TypeParam::Problem, Ranging::Large>)
    {
        GTEST_SKIP() << "the large size takes too long in MSVC's unoptimized Debug build";
    }
    else
#endif
    {
        checkConsistent<TypeParam>();
    }
}

}  // namespace
