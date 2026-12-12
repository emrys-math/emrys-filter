// The code that docs/upkeep.md and docs/execution.md show:
// tools/page_snippets.py copies each region into its page.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include "standard_policies.h"

#include <cmath>
#include <functional>
#include <memory_resource>
#include <random>
#include <thread>
#include <vector>

// snippet: execution-include
#include <execution>

// end snippet: execution-include

namespace {

struct Position : Emrys::Linear<2> {};
using State = Emrys::Composite<Position>;

auto makeMotion() {
    return Emrys::RandomWalk<Position>{0.1};
}

Emrys::GaussianParams<State> makePrior() {
    return Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>::Zero(),
        9.0 * Emrys::DifferenceMatrix<State>::Identity()};
}

template <std::uniform_random_bit_generator G>
Emrys::ParticleSet<State> makeParticles(Eigen::Index count, G & rng) {
    auto const prior = makePrior();
    return Emrys::ParticleSet<State>{
        Emrys::drawSamples(prior.toDensity().value(), count, rng)};
}

auto makeFix(Eigen::Vector2d const & z) {
    return Emrys::observe(
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
            Emrys::additiveNoise(4.0 * Eigen::Matrix2d::Identity())),
        z);
}

TEST(PagesUpkeep, AFilterHoldsItsUpkeep) {
    auto rng = std::mt19937_64{1};
    auto const model = makeMotion();
    auto const initial = makeParticles(500, rng);
    auto const fix = makeFix(Eigen::Vector2d{6.0, -5.0});

    // snippet: held-upkeep
    auto filter = Emrys::ParticleFilter{
        model,
        initial,
        Emrys::upkeep::whenEss(std::less{}, 0.5, Emrys::upkeep::resample(rng))};
    auto const updated = filter.update(fix);
    // The same as filter.upkeep()(filter.state()).
    auto const maintained = filter.maintain();
    // end snippet: held-upkeep

    ASSERT_TRUE(updated);
    EXPECT_TRUE(updated->accepted);
    ASSERT_TRUE(maintained);
    EXPECT_TRUE(*maintained);

    // A fix that far from the prior leaves few particles their weight, so the
    // trigger resampled, which leaves the weights equal.
    EXPECT_NEAR(filter.state().ess().value(), 500.0, 1e-6);
}

#if EMRYS_FILTER_TEST_STANDARD_POLICIES

TEST(PagesUpkeep, EachStateTakesItsActions) {
    auto rng = std::mt19937_64{2};
    auto particleFilter =
        Emrys::ParticleFilter{makeMotion(), makeParticles(500, rng)};
    auto pointMassFilter =
        Emrys::PointMassFilter{Emrys::regularGrid<State, Position>(
            Emrys::ValueVector<Position>{-9.5, -9.5},
            Emrys::DifferenceVector<Position>{1.0, 1.0},
            {20, 20})};
    auto mixture = Emrys::GaussianMixtureParams<State>{};
    mixture.add(std::log(0.999999), makePrior());
    mixture.add(std::log(0.000001), makePrior());
    auto mixtureFilter = Emrys::GaussianMixtureFilter{makeMotion(), mixture};
    auto kalmanFilter = Emrys::KalmanFilter{makeMotion(), makePrior()};
    (void)particleFilter.update(makeFix(Eigen::Vector2d{6.0, -5.0}));

    // snippet: upkeep-objects
    namespace upkeep = Emrys::upkeep;

    // Particles: resample, then roughen, when the effective sample size is
    // below half the number of particles.
    auto const resample = upkeep::whenEss(
        std::less{},
        0.5,
        upkeep::resample(rng),
        upkeep::roughen(rng));
    auto const resampled = resample(particleFilter.state());
    // The same, with its loops under an execution policy.
    auto const inParallel = upkeep::whenEss(
        std::execution::par,
        std::less{},
        0.5,
        upkeep::resample(std::execution::par, rng),
        upkeep::roughen(std::execution::par, rng));
    auto const resampledAgain = inParallel(particleFilter.state());
    // Grid cells.
    auto const thin =
        upkeep::whenSize(std::greater{}, 4096, upkeep::pruneTail(1e-6));
    auto const thinned = thin(pointMassFilter.state());
    // Mixture components.
    auto const prune = upkeep::pruneBelow(1e-5);
    auto const pruned = prune(mixtureFilter.state());
    // Mixture components, or particles, held to a number.
    auto const bound =
        upkeep::whenSize(std::greater{}, 64, upkeep::pruneToSize(32));
    auto const bounded = bound(mixtureFilter.state());
    // A Gaussian, as a Kalman filter's.
    auto const repair = upkeep::repairCovariance();
    auto const repaired = repair(kalmanFilter.state());
    // end snippet: upkeep-objects

    // Each returns whether it changed the state.
    EXPECT_TRUE(resampled.value());
    EXPECT_FALSE(resampledAgain.value());
    EXPECT_FALSE(thinned.value());
    EXPECT_TRUE(pruned.value());
    EXPECT_FALSE(bounded.value());
    EXPECT_FALSE(repaired.value());
    EXPECT_EQ(mixtureFilter.state().size(), 1);
}

TEST(PagesUpkeep, AStepTakesAnExecutionPolicyFirst) {
    double const dt = 1.0;
    auto rng = std::mt19937_64{3};
    auto filter = Emrys::ParticleFilter{makeMotion(), makeParticles(500, rng)};
    auto const fix = makeFix(Eigen::Vector2d{1.0, -0.5});

    // snippet: execution-policies
    filter.propagate(std::execution::par, dt, rng);
    auto const updated = filter.update(std::execution::par, fix);
    auto const resampled =
        Emrys::upkeep::resample(std::execution::par, rng)(filter.state());
    auto const moments = filter.state().moments(std::execution::par);
    // end snippet: execution-policies

    ASSERT_TRUE(updated && resampled && moments);
    EXPECT_LT((moments->mean() - Eigen::Vector2d{1.0, -0.5}).norm(), 2.0);
}

#endif  // EMRYS_FILTER_TEST_STANDARD_POLICIES

// A pool as an engine might have: it runs the indices on threads of its own
// and returns when every call has.
struct ThreadPool {
    int threads = 4;

    template <typename F>
    void parallelFor(Eigen::Index begin, Eigen::Index end, F const & f) {
        auto workers = std::vector<std::thread>{};
        for (int t = 0; t < threads; ++t) {
            workers.emplace_back([&, t] {
                for (Eigen::Index i = begin + t; i < end; i += threads) {
                    f(i);
                }
            });
        }
        for (std::thread & worker : workers) {
            worker.join();
        }
    }
};

// snippet: pool-policy
struct PoolPolicy {
    ThreadPool * pool;
    std::pmr::memory_resource * scratch;

    template <typename F>
    void forEachIndex(Eigen::Index count, F const & f) const {
        pool->parallelFor(0, count, f);  // returns when every f(i) has
    }

    [[nodiscard]] std::pmr::polymorphic_allocator<> get_allocator() const {
        return scratch;
    }
};

// end snippet: pool-policy

TEST(PagesUpkeep, APolicyOfTheUsersOwnRunsTheLoops) {
    double const dt = 1.0;
    auto rng = std::mt19937_64{4};
    auto sequentialRng = std::mt19937_64{4};
    auto filter = Emrys::ParticleFilter{makeMotion(), makeParticles(500, rng)};
    auto sequential =
        Emrys::ParticleFilter{makeMotion(), makeParticles(500, sequentialRng)};
    auto pool = ThreadPool{};
    auto arena = std::pmr::monotonic_buffer_resource{};

    // snippet: pool-policy-use
    filter.propagate(PoolPolicy{&pool, &arena}, dt, rng);
    // end snippet: pool-policy-use

    // A propagation writes one particle per index, so it is the sequential
    // one under any policy.
    sequential.propagate(dt, sequentialRng);
    EXPECT_TRUE(filter.state().states() == sequential.state().states());
}

}  // namespace
