// The overloads that take an execution policy on the distributions, run under std::execution::par (and par_unseq)
// against the same call under Sequential: ParticleSet's reductions, reweighting, removal, and resampling, the
// resamplers, which assert their weights nonnegative as the sequential forms do, KernelDensity and the other
// densities, the upkeep actions and triggers, fitMixture(), and the Monte Carlo divergences. The evidence for
// [execution-policies]: a for-each (a propagation, a gather, a likelihood, a Monte Carlo term) gives Sequential's
// result bitwise, and a reduction (a total weight, an evidence, moments) matches it to rounding and is the same from
// run to run. Counts are several chunks (internal::chunkSize) so the reductions split.

#include "parallel_problem.h"

#if EMRYS_FILTER_TEST_STANDARD_POLICIES

using namespace EmrysTest::Parallel;

// The reductions over a particle set (total weight, effective sample size, moments, and
// Silverman's bandwidth) agree with Sequential to rounding in a linear and a periodic space, and
// are the same from run to run and under par_unseq. The tolerances are a few hundred ulps of the
// values, which are of order one to a few thousand.
TEST(Parallel, ParticleSetReductionsMatchSequential)
{
    auto const check = [](auto const & particles) {
        auto const total = particles.logTotalWeight().value();
        EXPECT_EQ(particles.logTotalWeight(execution::sequential).value(), total);
        EXPECT_NEAR(particles.logTotalWeight(std::execution::par).value(), total, 1e-12);
        EXPECT_EQ(
            particles.logTotalWeight(std::execution::par).value(),
            particles.logTotalWeight(std::execution::par_unseq).value()
        );

        auto const ess = particles.ess().value();
        EXPECT_NEAR(particles.ess(std::execution::par).value(), ess, 1e-10 * ess);

        auto const moments = particles.moments().value();
        auto const parallel = particles.moments(std::execution::par).value();
        expectNear(parallel.mean(), moments.mean(), 1e-12);
        expectNear(parallel.covarianceLower(), moments.covarianceLower(), 1e-12);
        expectSame(parallel.covarianceLower(), parallel.covarianceLower().transpose());
        auto const again = particles.moments(std::execution::par_unseq).value();
        expectSame(again.mean(), parallel.mean());
        expectSame(again.covarianceLower(), parallel.covarianceLower());

        expectNear(particles.kdeBandwidth(std::execution::par).value(), particles.kdeBandwidth().value(), 1e-12);
    };
    check(makeParticles(manyParticles, 3));
    check(makePoses(manyParticles, 5));
}

// The moments of particles in a one-dimensional space, whose covariance has one row and so takes
// the branch of the weighted covariance that does not update a rank, agree with Sequential under par
// to rounding, in a linear space and in a periodic one with headings that straddle the seam.
TEST(Parallel, OneDimensionalParticleSetMomentsMatchSequential)
{
    auto rng = std::mt19937_64{17};
    auto normal = std::normal_distribution<double>{};
    auto const check = [&](auto const & space, auto const & draw) {
        using Space = std::remove_cvref_t<decltype(space)>;
        auto states = Eigen::Matrix<double, 1, Eigen::Dynamic>{1, manyParticles};
        auto logWeights = Eigen::ArrayXd{manyParticles};
        for (Index i = 0; i < manyParticles; ++i)
        {
            states(0, i) = draw();
            logWeights(i) = normal(rng);
        }
        auto const particles = ParticleSet<Space>{space, states, logWeights};
        auto const moments = particles.moments().value();
        auto const parallel = particles.moments(std::execution::par).value();
        ASSERT_EQ(parallel.covarianceLower().rows(), 1);
        EXPECT_GT(parallel.covarianceLower()(0, 0), 0.0);
        expectNear(parallel.mean(), moments.mean(), 1e-12);
        expectNear(parallel.covarianceLower(), moments.covarianceLower(), 1e-12);
        auto const again = particles.moments(std::execution::par_unseq).value();
        expectSame(again.mean(), parallel.mean());
        expectSame(again.covarianceLower(), parallel.covarianceLower());
    };
    check(Linear<1>{}, [&] {
        return 2.0 + 1.5 * normal(rng);
    });
    check(Heading{}, [&] {
        return std::numbers::pi - 0.1 + 0.2 * normal(rng);
    });
}

// logSumExp() without a policy is Sequential's, bitwise, in its array and its callable form, and
// under par and par_unseq it agrees to rounding and is the same from run to run. The inputs span
// forty nats, so the sum depends on rescaling as the maximum moves.
TEST(Parallel, LogSumExpMatchesSequential)
{
    auto rng = std::mt19937{11};
    auto uniform = std::uniform_real_distribution<double>{-40.0, 0.0};
    auto logs = Eigen::ArrayXd(manyParticles);
    for (Index i = 0; i < logs.size(); ++i)
    {
        logs(i) = uniform(rng);
    }
    auto const logAt = [&](Index i) {
        return logs(i);
    };

    double const sum = Emrys::logSumExp(logs);
    EXPECT_EQ(Emrys::logSumExp(execution::sequential, logs), sum);
    EXPECT_NEAR(Emrys::logSumExp(std::execution::par, logs), sum, 1e-12);
    EXPECT_EQ(Emrys::logSumExp(std::execution::par, logs), Emrys::logSumExp(std::execution::par_unseq, logs));

    double const streamed = Emrys::logSumExp<double>(logs.size(), logAt);
    EXPECT_EQ(Emrys::logSumExp<double>(execution::sequential, logs.size(), logAt), streamed);
    EXPECT_NEAR(streamed, sum, 1e-12);
    EXPECT_NEAR(Emrys::logSumExp<double>(std::execution::par, logs.size(), logAt), streamed, 1e-12);
}

// reweight() is a for-each: the same states and weights as Sequential. removeIf() keeps the same
// particles in the same order, and its removed weight agrees to rounding.
TEST(Parallel, ParticleSetReweightAndRemoveIfMatchSequential)
{
    auto const body = [](auto & particle) {
        particle.setState(particle.state() * 0.5);
        return -0.25 * particle.state().squaredNorm();
    };
    auto sequential = makeParticles(manyParticles, 7);
    auto parallel = sequential;
    sequential.reweight(body);
    parallel.reweight(std::execution::par, body);
    expectSame(parallel.states(), sequential.states());
    expectSame(parallel.logWeights(), sequential.logWeights());

    auto const far = [](double, auto const & state) {
        return state(0) > 0.5;
    };
    auto const removed = sequential.removeIf<true>(far).value();
    auto const removedInParallel = parallel.removeIf<true>(std::execution::par, far).value();
    EXPECT_NEAR(removedInParallel, removed, 1e-12);
    ASSERT_LT(parallel.size(), manyParticles);
    expectSame(parallel.states(), sequential.states());
    expectSame(parallel.logWeights(), sequential.logWeights());
}

// Each resampler under a policy draws from the generator as the sequential form does and inverts
// the same cumulative weights, so the ancestors are Sequential's (resamplers::Multinomial's in the
// order of its draws, so compared sorted, as is the residual resampler's with a multinomial remainder).
// Random weights put no position within rounding of a boundary.
TEST(Parallel, ResamplersMatchSequential)
{
    auto weightRng = std::mt19937_64{11};
    auto uniform = std::uniform_real_distribution<double>{0.0, 1.0};
    auto weights = std::vector<double>(static_cast<std::size_t>(manyParticles));
    for (double & w : weights)
    {
        w = uniform(weightRng);
    }
    weights[10] = 0.0;
    weights.back() = 0.0;
    auto const check = [&](auto const & resampler, bool sort) {
        auto sequential = std::vector<Index>(static_cast<std::size_t>(manyParticles - 17));
        auto parallel = std::vector<Index>(sequential.size());
        auto first = std::mt19937_64{13};
        auto second = std::mt19937_64{13};
        resampler(std::span<double const>{weights}, std::span<Index>{sequential}, first);
        resampler(std::execution::par, std::span<double const>{weights}, std::span<Index>{parallel}, second);
        EXPECT_EQ(first(), second()) << "the same draws were taken";
        if (sort)
        {
            std::ranges::sort(parallel);
            std::ranges::sort(sequential);
        }
        EXPECT_EQ(parallel, sequential);
        for (Index const a : parallel)
        {
            EXPECT_NE(a, 10);
            EXPECT_NE(a, manyParticles - 1);
        }
    };
    check(Emrys::resamplers::systematic(), false);
    check(Emrys::resamplers::stratified(), false);
    check(Emrys::resamplers::multinomial(), true);
    check(Emrys::resamplers::residual(Emrys::resamplers::systematic()), false);
    check(Emrys::resamplers::residual(), false);
    check(Emrys::resamplers::residual(Emrys::resamplers::multinomial()), true);
    static_assert(Emrys::ResamplerUnder<
                  Emrys::resamplers::Systematic,
                  decltype(std::execution::par) const &,
                  double,
                  std::mt19937_64>);
}

#    if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)

// Every resampler under a policy asserts each weight nonnegative, as its sequential form does. The residual
// resampler asserts inside the reduction that sums the weights: a negative weight would give a negative count of
// copies, the scan of the counts would decrease, and two indices' copies would write the same ancestors on threads
// (#78). The weights (1, -0.5, 1) are those of the review that found it, and the long ones split the reduction.
TEST(ParallelDeathTest, AResamplerUnderAPolicyRefusesANegativeWeight)
{
    auto const few = std::vector<double>{1.0, -0.5, 1.0};
    auto many = std::vector<double>(static_cast<std::size_t>(manyParticles), 1.0);
    many[many.size() - 7] = -0.5;
    auto const check = [&](auto const & resampler) {
        for (std::vector<double> const & weights : {few, many})
        {
            auto ancestors = std::vector<Index>(weights.size());
            auto rng = std::mt19937_64{7};
            EXPECT_DEATH(
                resampler(std::execution::par, std::span<double const>{weights}, std::span<Index>{ancestors}, rng),
                "weights must be nonnegative"
            );
            EXPECT_DEATH(
                resampler(std::span<double const>{weights}, std::span<Index>{ancestors}, rng),
                "weights must be nonnegative"
            );
        }
    };
    check(Emrys::resamplers::residual());
    check(Emrys::resamplers::residual(Emrys::resamplers::systematic()));
    check(Emrys::resamplers::systematic());
    check(Emrys::resamplers::stratified());
    check(Emrys::resamplers::multinomial());
}

#    endif

// A particle set resampled under a policy, systematically, takes the same ancestors' states as
// under Sequential, with equal weights.
TEST(Parallel, ParticleSetResampleMatchesSequential)
{
    auto sequential = makeParticles(manyParticles, 17);
    auto parallel = sequential;
    auto first = std::mt19937_64{19};
    auto second = std::mt19937_64{19};
    ASSERT_TRUE(sequential.resample(first));
    ASSERT_TRUE(parallel.resample(std::execution::par, second));
    expectSame(parallel.states(), sequential.states());
    expectSame(parallel.logWeights(), sequential.logWeights());
    EXPECT_TRUE(std::ranges::equal(parallel.ancestors(), sequential.ancestors()));
}

// A kernel density's log-density is a reduction over the particles, so agrees to rounding; its
// moments too; and its draws' log-densities are a for-each over the draws, so are Sequential's.
// The mixture's draws are the same.
TEST(Parallel, DensitiesMatchSequential)
{
    auto const particles = makeParticles(manyParticles, 37);
    auto const kde = particles.toDensity();
    ASSERT_TRUE(kde);
    auto const x = Eigen::Vector4d{0.5, -0.5, 1.0, 0.0};
    EXPECT_NEAR(kde->logDensity(std::execution::par, x), kde->logDensity(x), 1e-12);
    expectNear(kde->moments(std::execution::par).covarianceLower(), kde->moments().covarianceLower(), 1e-12);

    auto first = std::mt19937_64{41};
    auto second = std::mt19937_64{41};
    auto const draws = Emrys::drawSamplesWithLogDensity(*kde, 200, first).collect();
    auto const drawsInParallel = Emrys::drawSamplesWithLogDensity(*kde, 200, second).collect(std::execution::par);
    expectSame(drawsInParallel.samples, draws.samples);
    expectSame(drawsInParallel.logDensity, draws.logDensity);

    auto mixture = GaussianMixtureParams<State>{State{}};
    mixture.add(std::log(0.3), makeInitial().mean(), makeInitial().covarianceLower());
    mixture.add(std::log(0.7), Vector4{5, -2, 0, 1}, Matrix4::Identity());
    auto const density = mixture.toDensity();
    ASSERT_TRUE(density);
    auto const mixtureDraws = Emrys::drawSamplesWithLogDensity(*density, manyParticles, first).collect();
    auto const mixtureDrawsInParallel =
        Emrys::drawSamplesWithLogDensity(*density, manyParticles, second).collect(std::execution::par);
    expectSame(mixtureDrawsInParallel.samples, mixtureDraws.samples);
    expectSame(mixtureDrawsInParallel.logDensity, mixtureDraws.logDensity);
}

// WhenEss made with a policy takes the effective sample size under it, and Resample and Roughen made
// with it move the particles as Sequential does, up to the rounding of the bandwidth.
TEST(Parallel, UpkeepMatchesSequential)
{
    auto sequential = makeParticles(manyParticles, 43);
    auto parallel = sequential;
    auto first = std::mt19937_64{47};
    auto second = std::mt19937_64{47};
    auto const resampling =
        Emrys::upkeep::whenEss(std::less{}, 2.0, Emrys::upkeep::resample(first), Emrys::upkeep::roughen(first, 0.5));
    auto const inParallel = Emrys::upkeep::whenEss(
        std::execution::par,
        std::less{},
        2.0,
        Emrys::upkeep::resample(std::execution::par, second),
        Emrys::upkeep::roughen(std::execution::par, second, 0.5)
    );
    ASSERT_TRUE(resampling(sequential).value());
    ASSERT_TRUE(inParallel(parallel).value());
    expectNear(parallel.states(), sequential.states(), 1e-10);
    expectSame(parallel.logWeights(), sequential.logWeights());
}

// Roughen in three dimensions, an odd number, where the standard library's normal distribution
// keeps a value from one pair of draws for the next: Sequential, drawing particle by particle, must
// still take the draws another policy takes all at once, so the two agree to the bandwidth's rounding.
TEST(Parallel, RoughenMatchesSequentialInAnOddDimension)
{
    auto rng = std::mt19937_64{59};
    auto normal = std::normal_distribution<double>{};
    auto states = Eigen::Matrix3Xd{3, manyParticles};
    std::generate(states.data(), states.data() + states.size(), [&] {
        return normal(rng);
    });
    auto sequential = ParticleSet<Linear<3>>{Linear<3>{}, states};
    auto parallel = sequential;
    auto first = std::mt19937_64{61};
    auto second = std::mt19937_64{61};
    ASSERT_TRUE(Emrys::upkeep::roughen(first, 0.5)(sequential).value());
    ASSERT_TRUE(Emrys::upkeep::roughen(std::execution::par, second, 0.5)(parallel).value());
    expectNear(parallel.states(), sequential.states(), 1e-10);
}

// fitMixture() under a policy seeds as Sequential does and runs EM with the E-step as a for-each
// and the M-step's moments as reductions, so the fit agrees to rounding, which EM's few
// iterations amplify only mildly.
TEST(Parallel, FitMixtureMatchesSequential)
{
    auto rng = std::mt19937_64{71};
    auto source = GaussianMixtureParams<State>{State{}};
    source.add(std::log(0.5), Vector4{-6, 0, 0, 0}, Matrix4::Identity());
    source.add(std::log(0.5), Vector4{6, 2, 0, 0}, Matrix4::Identity());
    auto const particles = ParticleSet<State>{Emrys::drawSamples(source.toDensity().value(), manyParticles, rng)};
    auto first = std::mt19937_64{73};
    auto second = std::mt19937_64{73};
    auto const fit = Emrys::fitMixture(particles, 2, first);
    auto const fitInParallel = Emrys::fitMixture(std::execution::par, particles, 2, second);
    ASSERT_TRUE(fit);
    ASSERT_TRUE(fitInParallel);
    EXPECT_EQ(fitInParallel->iterations, fit->iterations);
    EXPECT_NEAR(fitInParallel->logLikelihood, fit->logLikelihood, 1e-9 * std::abs(fit->logLikelihood));
    ASSERT_EQ(fitInParallel->mixture.size(), fit->mixture.size());
    for (Index k = 0; k < fit->mixture.size(); ++k)
    {
        expectNear(fitInParallel->mixture[k].component.mean(), fit->mixture[k].component.mean(), 1e-9);
    }
}

// The Monte Carlo divergences under a policy draw as Sequential does and evaluate each draw as a
// for-each, so the estimates and their errors are Sequential's exactly.
TEST(Parallel, MonteCarloDivergencesMatchSequential)
{
    auto mixture = GaussianMixtureParams<State>{State{}};
    mixture.add(std::log(0.4), makeInitial().mean(), makeInitial().covarianceLower());
    mixture.add(std::log(0.6), Vector4{3, 1, 0, 0}, Matrix4::Identity());
    auto const gaussian = makeInitial();
    auto const p = mixture.toDensity();
    auto const q = gaussian.toDensity();
    ASSERT_TRUE(p && q);
    auto const method = Emrys::MonteCarlo{manyParticles};
    auto const compare = [](auto const & a, auto const & b) {
        EXPECT_EQ(b.value, a.value);
        EXPECT_EQ(b.standardError, a.standardError);
    };
    auto first = std::mt19937_64{79};
    auto second = std::mt19937_64{79};
    compare(
        Emrys::kullbackLeibler(method, *p, *q, first),
        Emrys::kullbackLeibler(std::execution::par, method, *p, *q, second)
    );
    compare(
        Emrys::bhattacharyya(method, *p, *q, first),
        Emrys::bhattacharyya(std::execution::par, method, *p, *q, second)
    );
    compare(Emrys::hellinger(method, *p, *q, first), Emrys::hellinger(std::execution::par, method, *p, *q, second));
    compare(
        Emrys::jensenShannon(method, *p, *q, first),
        Emrys::jensenShannon(std::execution::par, method, *p, *q, second)
    );
}

#endif  // EMRYS_FILTER_TEST_STANDARD_POLICIES
