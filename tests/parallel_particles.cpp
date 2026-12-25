// The overloads that take an execution policy on ParticleFilter and ParticleHistory (both smoothers, [smoothing]),
// run under std::execution::par against the same call under Sequential, a propagation with a sampled input
// ([sampled-inputs]), mardia() of a set ([mardia-statistics]), the batched likelihoods with an input, the steps by the
// measurement, a bounded repeated block, and the particle filter under policies of the user's own. The evidence for
// [execution-policies]: a for-each (a propagation, a gather, a likelihood, a Monte Carlo term) gives Sequential's
// result bitwise, and a reduction (a total weight, an evidence, moments) matches it to rounding and is the same from
// run to run. Counts are several chunks (internal::chunkSize) so the reductions split.

#include "parallel_problem.h"

#include <limits>

#if EMRYS_FILTER_TEST_STANDARD_POLICIES

using namespace EmrysTest::Parallel;

// A particle filter's propagation under a policy, with an uncertain input, moves every particle
// exactly as Sequential does from the same seed, also for a fixed-step model. Its update's
// likelihoods are a for-each, so the weights agree to the rounding of the evidence, with Gaussian
// and with mixture noise.
TEST(Parallel, ParticleFilterMatchesSequential)
{
    auto const accelerometer =
        GaussianParams<SpecificForce>{Eigen::Vector2d{0.3, -0.1}, Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.1}}};
    auto const model = accelerometerDriven<Position, Velocity>();
    auto sequential = Emrys::ParticleFilter{model, makeParticles(manyParticles, 23)};
    auto parallel = Emrys::ParticleFilter{model, sequential.state()};
    auto first = std::mt19937_64{29};
    auto second = std::mt19937_64{29};
    sequential.propagate(0.5, first, accelerometer);
    parallel.propagate(std::execution::par, 0.5, second, accelerometer);
    expectSame(parallel.state().states(), sequential.state().states());

    auto const fix = makeFix(Eigen::Vector2d{0.5, 0.2});
    auto const update = sequential.update(fix);
    auto const updateInParallel = parallel.update(std::execution::par, fix);
    EXPECT_EQ(updateInParallel->accepted, update->accepted);
    EXPECT_NEAR(updateInParallel->logLikelihood(), update->logLikelihood(), 1e-12);
    expectNear(parallel.state().logWeights(), sequential.state().logWeights(), 1e-12);

    auto const outlying = makeMixtureFix(Eigen::Vector2d{8.0, -3.0});
    EXPECT_NEAR(
        parallel.update(std::execution::par, outlying)->logLikelihood(),
        sequential.update(outlying)->logLikelihood(),
        1e-12
    );
    expectNear(parallel.state().logWeights(), sequential.state().logWeights(), 1e-12);

    auto fixed = Emrys::ParticleFilter{Emrys::FixedStepModel{model, State{}, 0.5}, makeParticles(manyParticles, 31)};
    auto fixedInParallel = Emrys::ParticleFilter{fixed};
    fixed.propagate(first, accelerometer);
    fixedInParallel.propagate(std::execution::par_unseq, second, accelerometer);
    expectSame(fixedInParallel.state().states(), fixed.state().states());

    // A sampled input [sampled-inputs], a mixture's density or a Student-t, is drawn into the same
    // columns before the loop, in the order Sequential draws it, so the particles move alike.
    auto mixture = Emrys::GaussianMixtureParams<SpecificForce>{SpecificForce{}};
    mixture.add(std::log(0.7), Eigen::Vector2d{0.3, -0.1}, Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.1}});
    mixture.add(std::log(0.3), Eigen::Vector2d{-0.5, 0.4}, Eigen::Matrix2d{{0.4, 0.0}, {0.0, 0.2}});
    auto const mixtureDensity = mixture.toDensity().value();
    auto const heavyTailed = Emrys::StudentT<SpecificForce>::create(
                                 Eigen::Vector2d{0.3, -0.1},
                                 Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.1}},
                                 4.0
    )
                                 .value();
    auto drawnSequentially = Emrys::ParticleFilter{model, makeParticles(manyParticles, 41)};
    auto drawnInParallel = Emrys::ParticleFilter{model, drawnSequentially.state()};
    sequential.propagate(0.5, first, mixtureDensity);
    parallel.propagate(std::execution::par, 0.5, second, mixtureDensity);
    expectSame(parallel.state().states(), sequential.state().states());
    drawnSequentially.propagate(0.5, first, heavyTailed);
    drawnInParallel.propagate(std::execution::par, 0.5, second, heavyTailed);
    expectSame(drawnInParallel.state().states(), drawnSequentially.state().states());
}

// Mardia's statistics are two reductions, the moments' and the whitened particles', so under par they match
// Sequential's to rounding, and with zero-weight particles in every chunk.
TEST(Parallel, MardiaMatchesSequential)
{
    auto particles = makeParticles(manyParticles, 53);
    Eigen::ArrayXd logWeights = particles.logWeights();
    for (Index i = 0; i < particles.size(); i += 7)
    {
        logWeights(i) = -std::numeric_limits<double>::infinity();
    }
    particles.setLogWeights(logWeights);
    auto const sequential = Emrys::mardia(particles);
    auto const parallel = Emrys::mardia(std::execution::par, particles);
    ASSERT_TRUE(sequential && parallel);
    EXPECT_NEAR(parallel->skewness, sequential->skewness, 1e-10);
    EXPECT_NEAR(parallel->kurtosis, sequential->kurtosis, 1e-10);
}

// A resampler built from its parts runs its function per child as a for-each [resampler-shape]: under par, by
// offspring counts that the set lays out by a scan, with each child's value, weight, and kernel written from its
// parent, one at a time and in batches, it gives Sequential's set bitwise.
TEST(Parallel, BuiltResamplersMatchSequential)
{
    auto const particles = makeParticles(manyParticles, 37);
    auto const kernels = Eigen::MatrixXd::Constant(particles.differenceDimension(), particles.size(), 0.5);
    using Boxes = ParticleSet<State, Emrys::DiagonalKernels>;
    auto const boxes = Boxes{State{}, particles.states(), particles.logWeights(), kernels};
    // One child of each odd particle and two of each even one.
    auto const counts = [](auto const &, std::span<Index> c) {
        for (std::size_t i = 0; i < c.size(); ++i)
        {
            c[i] = i % 2 == 0 ? 2 : 1;
        }
    };
    auto const split = [](auto const & parent, Index rank, Index count, auto & child) {
        Emrys::value(child) = Emrys::value(parent);
        Emrys::value(child)(0) += double(rank) - 0.5 * double(count - 1);
        Emrys::kernel(child) = Emrys::kernel(parent) / double(count * count);
        Emrys::logWeight(child) = Emrys::logWeight(parent) - std::log(double(count));
    };
    auto const splitInBatches =
        [](auto const & parents, std::span<Index const> ranks, std::span<Index const> siblings, auto & children) {
            for (Index j = 0; j < parents.size(); ++j)
            {
                auto const rank = ranks[std::size_t(j)];
                auto const count = siblings[std::size_t(j)];
                Emrys::values(children).col(j) = Emrys::values(parents).col(j);
                Emrys::values(children)(0, j) += double(rank) - 0.5 * double(count - 1);
                Emrys::kernel(children, j) = Emrys::kernel(parents, j) / double(count * count);
                Emrys::logWeights(children)(j) = Emrys::logWeights(parents)(j) - std::log(double(count));
            }
        };
    auto const one = Emrys::resampler(Emrys::offspring(counts), split, Emrys::writesWeights(), Emrys::writesKernels());
    auto const batched = Emrys::resampler(
        Emrys::offspring(counts),
        splitInBatches,
        Emrys::writesWeights(),
        Emrys::writesKernels(),
        Emrys::batched(Emrys::internal::chunkSize / 3)
    );
    auto const expectSameSet = [](Boxes const & a, Boxes const & b) {
        expectSame(a.states(), b.states());
        expectSame(a.logWeights(), b.logWeights());
        ASSERT_EQ(a.size(), b.size());
        for (Index i = 0; i < a.size(); ++i)
        {
            expectSame(a.kernel(i), b.kernel(i));
        }
    };
    auto first = std::mt19937_64{41};
    auto second = std::mt19937_64{41};
    auto sequential = boxes;
    ASSERT_TRUE(sequential.resample(first, one));
    auto parallel = boxes;
    ASSERT_TRUE(parallel.resample(std::execution::par, second, one));
    expectSameSet(parallel, sequential);
    auto inBatches = boxes;
    ASSERT_TRUE(inBatches.resample(std::execution::par, second, batched));
    expectSameSet(inBatches, sequential);
}

// A batched range with a bias, an uncertain input it is affine in, weighs points by one call per
// chunk under par, with the Jacobian in the bias by autodiff over each chunk, and gives Sequential's
// weights bitwise: each entry is written by one chunk, which computes it as one call over every point
// does ([batched-functions]).
TEST(Parallel, BatchedLikelihoodsWithAnInputMatchSequential)
{
    struct Bias : Linear<1>
    {};

    auto const model = Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            Emrys::values(y) = Emrys::block<Position>(inSpace, x).colwise().norm() + Emrys::block<Bias>(inSpace, x);
        },
        Emrys::batched(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Bias>),
        Emrys::additiveNoise(
            GaussianParams<Linear<1>>{Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{0.25}}
        ),
        Emrys::affine(Emrys::path<Bias>)
    );
    auto const bias = GaussianParams<Bias>{Eigen::Matrix<double, 1, 1>{0.1}, Eigen::Matrix<double, 1, 1>{0.04}};
    auto const measurement = Emrys::observe(model, Eigen::Matrix<double, 1, 1>{2.5}, bias);
    auto const particles = makeParticles(manyParticles, 41);
    expectSame(
        Emrys::logLikelihoods(std::execution::par, measurement, State{}, particles.states()),
        Emrys::logLikelihoods(measurement, State{}, particles.states())
    );
}

// The same particle filter under policies of the user's own, one on threads of its own and one
// that visits the particles in reverse, gives std::execution::par's propagation, update, and
// moments bitwise: a user's policy runs the same chunked loops, so even the reductions agree.
TEST(Parallel, ParticleFilterUnderAUsersPolicyMatchesPar)
{
    auto const accelerometer =
        GaussianParams<SpecificForce>{Eigen::Vector2d{0.3, -0.1}, Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.1}}};
    auto const model = accelerometerDriven<Position, Velocity>();
    auto const fix = makeFix(Eigen::Vector2d{0.5, 0.2});
    auto byPar = Emrys::ParticleFilter{model, makeParticles(manyParticles, 23)};
    auto rng = std::mt19937_64{29};
    byPar.propagate(std::execution::par, 0.5, rng, accelerometer);
    auto const update = byPar.update(std::execution::par, fix);
    auto const moments = byPar.state().moments(std::execution::par).value();
    auto const check = [&](auto const & policy) {
        auto filter = Emrys::ParticleFilter{model, makeParticles(manyParticles, 23)};
        auto same = std::mt19937_64{29};
        filter.propagate(policy, 0.5, same, accelerometer);
        expectSame(filter.state().states(), byPar.state().states());
        EXPECT_EQ(filter.update(policy, fix)->logLikelihood(), update->logLikelihood());
        expectSame(filter.state().logWeights(), byPar.state().logWeights());
        auto const own = filter.state().moments(policy).value();
        expectSame(own.mean(), moments.mean());
        expectSame(own.covarianceLower(), moments.covarianceLower());
    };
    check(EmrysTest::ThreadsPolicy{});
    check(EmrysTest::ReversedPolicy{});
}

// Ancestor tracing over a ParticleHistory is a for-each over the latest particles at each step,
// both the lineage lookup and the gather, so every step's smoothed states are Sequential's
// bitwise. Four records with a resample between each, and one before the latest.
TEST(Parallel, ParticleHistoryMatchesSequential)
{
    ParticleSet<State> set = makeParticles(manyParticles, 37);
    auto sequential = Emrys::ParticleHistory<State>{};
    auto rng = std::mt19937_64{41};
    for (int k = 0; k < 4; ++k)
    {
        sequential.push(set);
        set.setStates((set.states().array() + 0.25).matrix());
        set.setLogWeights(makeParticles(manyParticles, 43 + unsigned(k)).logWeights());
        ASSERT_TRUE(set.resample(rng));
    }
    auto parallel = Emrys::ParticleHistory<State>{sequential};
    sequential.smooth(set);
    parallel.smooth(std::execution::par, set);
    auto expected = sequential.begin();
    for (auto const & step : parallel)
    {
        expectSame(step.smoothed.states(), expected->smoothed.states());
        expectSame(step.smoothed.logWeights(), expected->smoothed.logWeights());
        ++expected;
    }
}

// Backward simulation over a ParticleHistory draws its uniforms before the loops, and each step's
// draws are a for-each over the trajectories, so under par the smoothed sets are Sequential's
// exactly. The transition density is a Gaussian random walk's, by hand.
TEST(Parallel, BackwardSimulationMatchesSequential)
{
    ParticleSet<State> set = makeParticles(manyParticles, 37);
    auto sequential = Emrys::ParticleHistory<State>{};
    for (int k = 0; k < 4; ++k)
    {
        sequential.push(set);
        set.setStates((set.states().array() + 0.25).matrix());
        set.setLogWeights(makeParticles(manyParticles, 43 + unsigned(k)).logWeights());
    }
    auto parallel = Emrys::ParticleHistory<State>{sequential};
    auto const walk = [](auto const & from, auto const & to) {
        return -0.5 * (to - from).array().square().sum() / 0.09;
    };
    auto first = std::mt19937_64{5};
    auto second = std::mt19937_64{5};
    sequential.smoothByBackwardSimulation(first, set, 300, walk);
    parallel.smoothByBackwardSimulation(std::execution::par, second, set, 300, walk);
    auto expected = sequential.begin();
    for (auto const & step : parallel)
    {
        ASSERT_EQ(step.smoothed.size(), 300);
        expectSame(step.smoothed.states(), expected->smoothed.states());
        expectSame(step.smoothed.logWeights(), expected->smoothed.logWeights());
        ++expected;
    }
}

// propagate(policy, rng, Steps, inputs...) of a particle filter over a fixed-step model takes the steps one
// at a time, each as the propagation under the policy, so under par, par_unseq, and the user's policies the
// particles are Sequential's bitwise, with an uncertain input drawn for every step.
TEST(Parallel, ParticleFilterStepsMatchSequential)
{
    auto const accelerometer =
        GaussianParams<SpecificForce>{Eigen::Vector2d{0.3, -0.1}, Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.1}}};
    auto const model = Emrys::FixedStepModel{accelerometerDriven<Position, Velocity>(), State{}, 0.5};
    auto sequential = Emrys::ParticleFilter{model, makeParticles(manyParticles, 23)};
    auto sequentialRng = std::mt19937_64{29};
    sequential.propagate(sequentialRng, Emrys::Steps{3}, accelerometer);
    auto const check = [&](auto const & policy) {
        auto filter = Emrys::ParticleFilter{model, makeParticles(manyParticles, 23)};
        auto rng = std::mt19937_64{29};
        filter.propagate(policy, rng, Emrys::Steps{3}, accelerometer);
        expectSame(filter.state().states(), sequential.state().states());
        EXPECT_EQ(rng(), std::mt19937_64{sequentialRng}());
    };
    check(std::execution::par);
    check(std::execution::par_unseq);
    check(EmrysTest::ThreadsPolicy{});
    check(EmrysTest::ReversedPolicy{});
}

// A particle filter's steps that use the measurement [particle-steps] draw every particle's normals first,
// in Sequential's order, and propose as a for-each, so a guided step, a guided auxiliary step whose held
// upkeep resamples, and a Metropolis move after it give Sequential's particles bitwise, its weights and
// log-likelihoods to the rounding of the evidence, and its number of moves, under par, par_unseq, and the
// user's policies.
TEST(Parallel, ParticleFilterStepsByTheMeasurementMatchSequential)
{
    auto const fix = makeFix(Eigen::Vector2d{0.5, 0.2});
    auto sequentialResampling = std::mt19937_64{37};
    auto sequential = Emrys::ParticleFilter{
        makeModel(),
        makeParticles(manyParticles, 23),
        Emrys::upkeep::resample(sequentialResampling)
    };
    auto sequentialRng = std::mt19937_64{29};
    auto const stepped = sequential.step(0.5, fix, sequentialRng);
    ASSERT_TRUE(stepped.has_value());
    Eigen::MatrixXd const steppedStates = sequential.state().states();
    Eigen::ArrayXd const steppedWeights = sequential.state().logWeights();
    auto const auxiliary = sequential.auxiliaryStep(0.5, fix, sequentialRng);
    ASSERT_TRUE(auxiliary.has_value());
    Eigen::MatrixXd const auxiliaryStates = sequential.state().states();
    Eigen::ArrayXd const auxiliaryWeights = sequential.state().logWeights();
    Index const moves = sequential.metropolisMove(fix, sequentialRng);
    EXPECT_GT(moves, 0);
    auto const check = [&](auto const & policy) {
        auto resampling = std::mt19937_64{37};
        auto filter =
            Emrys::ParticleFilter{makeModel(), makeParticles(manyParticles, 23), Emrys::upkeep::resample(resampling)};
        auto rng = std::mt19937_64{29};
        auto const step = filter.step(policy, 0.5, fix, rng);
        ASSERT_TRUE(step.has_value());
        EXPECT_NEAR(step->logLikelihood(), stepped->logLikelihood(), 1e-12);
        expectSame(filter.state().states(), steppedStates);
        expectNear(filter.state().logWeights(), steppedWeights, 1e-12);
        auto const auxiliaryStep = filter.auxiliaryStep(policy, 0.5, fix, rng);
        ASSERT_TRUE(auxiliaryStep.has_value());
        EXPECT_NEAR(auxiliaryStep->logLikelihood(), auxiliary->logLikelihood(), 1e-12);
        expectSame(filter.state().states(), auxiliaryStates);
        expectNear(filter.state().logWeights(), auxiliaryWeights, 1e-12);
        EXPECT_EQ(filter.metropolisMove(policy, fix, rng), moves);
        expectSame(filter.state().states(), sequential.state().states());
    };
    check(std::execution::par);
    check(std::execution::par_unseq);
    check(EmrysTest::ThreadsPolicy{});
    check(EmrysTest::ReversedPolicy{});
}

// A particle filter over a state with a block of landmarks of a run-time number, whose bound is 4, moves
// its particles under par as under Sequential, from the same generator, and weighs them by a fix of the
// position to the rounding of the evidence.
TEST(Parallel, ParticleFilterOverABoundedRepeatedBlockMatchesSequential)
{
    struct Landmark : Linear<2>
    {};

    struct Landmarks : Emrys::Repeated<Landmark, 4>
    {
        using Repeated::Repeated;
    };

    using Map = Composite<Position, Landmarks>;
    auto const space = Map{Position{}, Landmarks{Landmark{}, 3}};
    auto const drift = Emrys::processModel(
        []<typename T>(auto const & x, double dt) {
            return Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, 8, 1>{(1.0 - 0.1 * dt) * x};
        },
        Emrys::reads(Emrys::path<Landmarks>),
        Emrys::writes(Emrys::path<Landmarks>),
        Emrys::continuousNoise(0.01)
    );
    auto const model = Emrys::blockwise(Emrys::RandomWalk<Position>{0.2}, drift);
    auto setup = std::mt19937_64{3};
    Eigen::MatrixXd const states = Eigen::MatrixXd::NullaryExpr(8, manyParticles, [&] {
        return std::normal_distribution<double>{}(setup);
    });
    auto sequential = Emrys::ParticleFilter{model, ParticleSet<Map>{space, states}};
    auto parallel = sequential;
    auto first = std::mt19937_64{5};
    auto second = std::mt19937_64{5};
    sequential.propagate(1.0, first);
    parallel.propagate(std::execution::par, 1.0, second);
    expectSame(parallel.state().states(), sequential.state().states());
    auto const fix = makeFix(Eigen::Vector2d{0.5, 0.2});
    auto const update = sequential.update(fix);
    auto const updateInParallel = parallel.update(std::execution::par, fix);
    ASSERT_TRUE(update);
    ASSERT_TRUE(updateInParallel);
    EXPECT_NEAR(updateInParallel->logLikelihood(), update->logLikelihood(), 1e-12);
    expectNear(parallel.state().logWeights(), sequential.state().logWeights(), 1e-12);
}

#endif  // EMRYS_FILTER_TEST_STANDARD_POLICIES
