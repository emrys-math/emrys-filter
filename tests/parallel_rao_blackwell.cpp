// The overloads that take an execution policy on the Rao-Blackwellized particle and point-mass filters, run under
// std::execution::par against the same call under Sequential, with batched models and the steps by the
// measurement. The evidence for [execution-policies]: a for-each (a propagation, a gather, a likelihood, a Monte Carlo
// term) gives Sequential's result bitwise, and a reduction (a total weight, an evidence, moments) matches it to
// rounding and is the same from run to run. Counts are several chunks (internal::chunkSize) so the reductions split.

#include "parallel_problem.h"

#if EMRYS_FILTER_TEST_STANDARD_POLICIES

using namespace EmrysTest::Parallel;

// The Rao-Blackwellized particle filter under a policy, with either covariance form: its
// propagation draws as Sequential does and moves each particle and Gaussian as a for-each, so is
// Sequential's; its update, by a Kalman update or a likelihood, agrees to the rounding of the
// evidence; and resampling takes the same
// ancestors and their Gaussians. A fixed-step model's propagation, through its cached transition,
// is Sequential's too.
TEST(Parallel, RbParticleFilterMatchesSequential)
{
    auto const check = [](auto initial) {
        auto sequential = Emrys::RbParticleFilter{makeModel(), std::move(initial)};
        auto parallel = sequential;
        auto first = std::mt19937_64{59};
        auto second = std::mt19937_64{59};
        sequential.propagate(1.0, first);
        parallel.propagate(std::execution::par, 1.0, second);
        expectSame(parallel.state().particles().states(), sequential.state().particles().states());
        for (Index i : {Index{0}, Index{777}, sequential.state().size() - 1})
        {
            expectSame(parallel.state().conditional(i).mean(), sequential.state().conditional(i).mean());
            expectSame(
                parallel.state().conditional(i).covarianceLower(),
                sequential.state().conditional(i).covarianceLower()
            );
        }

        auto const fix = makeFix(Eigen::Vector2d{1.0, 0.5});
        auto const update = sequential.update(fix);
        auto const updateInParallel = parallel.update(std::execution::par, fix);
        ASSERT_TRUE(update);
        ASSERT_TRUE(updateInParallel);
        EXPECT_NEAR(updateInParallel->logLikelihood(), update->logLikelihood(), 1e-12);
        EXPECT_EQ(updateInParallel->innovationSize(), update->innovationSize());
        expectSame(updateInParallel->logLikelihoods(), update->logLikelihoods());
        expectSame(updateInParallel->nis(), update->nis());
        expectNear(parallel.state().logWeights(), sequential.state().logWeights(), 1e-12);

        // A likelihood over the particles is a for-each too.
        auto const laplace = makeLaplaceFix(Eigen::Vector2d{0.5, 1.0});
        auto const weighed = sequential.update(laplace);
        auto const weighedInParallel = parallel.update(std::execution::par, laplace);
        ASSERT_TRUE(weighed);
        ASSERT_TRUE(weighedInParallel);
        EXPECT_NEAR(weighedInParallel->logLikelihood(), weighed->logLikelihood(), 1e-12);
        expectSame(weighedInParallel->logLikelihoods(), weighed->logLikelihoods());
        expectNear(parallel.state().logWeights(), sequential.state().logWeights(), 1e-12);

        ASSERT_TRUE(sequential.state().resample(first));
        ASSERT_TRUE(parallel.state().resample(std::execution::par, second));
        expectSame(parallel.state().particles().states(), sequential.state().particles().states());
        expectSame(parallel.state().conditional(5).mean(), sequential.state().conditional(5).mean());

        auto fixed = Emrys::RbParticleFilter{Emrys::FixedStepModel{makeModel(), State{}, 1.0}, sequential.state()};
        auto fixedInParallel = fixed;
        fixed.propagate(first);
        fixedInParallel.propagate(std::execution::par, second);
        expectSame(fixedInParallel.state().particles().states(), fixed.state().particles().states());
        for (Index i : {Index{0}, fixed.state().size() - 1})
        {
            expectSame(fixedInParallel.state().conditional(i).mean(), fixed.state().conditional(i).mean());
            expectSame(
                fixedInParallel.state().conditional(i).covarianceLower(),
                fixed.state().conditional(i).covarianceLower()
            );
        }
    };
    auto rng = std::mt19937_64{61};
    check(Emrys::drawParticleGaussian<Position>(makeInitial(), manyParticles, rng));
    check(
        Emrys::drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), Emrys::internal::chunkSize + 50, rng)
    );
}

// Constant velocity as a batched function, with the noise of makeModel().
auto
batchedModel()
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            Emrys::block<Position>(outSpace, Emrys::values(y)) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, Emrys::values(y)) = Emrys::block<Velocity>(inSpace, x);
        },
        Emrys::batched(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.1))
    );
}

// The range rate from the origin as a batched function, which reads both blocks, so that an update by it moves
// the velocity's Gaussian.
auto
batchedRangeRateFix(double z)
{
    return observe(
        methods::unscented(),
        Emrys::measurementModel(
            [](auto const & inSpace, auto const &, auto const & x, auto & y) {
                auto const p = Emrys::block<Position>(inSpace, x);
                auto const v = Emrys::block<Velocity>(inSpace, x);
                for (Eigen::Index j = 0; j < x.cols(); ++j)
                {
                    Emrys::values(y)(0, j) = p.col(j).dot(v.col(j)) / p.col(j).norm();
                }
            },
            Emrys::batched(),
            Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
            additiveNoise(GaussianParams<Linear<1>>{Vector1::Zero(), Vector1{0.25}})
        ),
        Vector1{z}
    );
}

// The Rao-Blackwellized particle filter with a shared covariance and batched models under a policy: the
// propagation moves every particle's mean in batches of at most a chunk, each written by one call, so the particles
// and their Gaussians are Sequential's, and the update's predicted measurements likewise, so its log-likelihoods
// are Sequential's ([batched-functions]).
TEST(Parallel, RbParticleFilterWithBatchedModelsMatchesSequential)
{
    auto rng = std::mt19937_64{67};
    auto sequential = Emrys::RbParticleFilter{
        batchedModel(),
        Emrys::drawParticleGaussian<Position>(makeInitial(), manyParticles, rng)
    };
    auto parallel = sequential;
    auto first = std::mt19937_64{71};
    auto second = std::mt19937_64{71};
    sequential.propagate(1.0, first);
    parallel.propagate(std::execution::par, 1.0, second);
    expectSame(parallel.state().particles().states(), sequential.state().particles().states());
    for (Index i : {Index{0}, Index{777}, sequential.state().size() - 1})
    {
        expectSame(parallel.state().conditional(i).mean(), sequential.state().conditional(i).mean());
    }
    auto const update = sequential.update(batchedRangeRateFix(0.4));
    auto const updateInParallel = parallel.update(std::execution::par, batchedRangeRateFix(0.4));
    ASSERT_TRUE(update);
    ASSERT_TRUE(updateInParallel);
    expectSame(updateInParallel->logLikelihoods(), update->logLikelihoods());
    for (Index i : {Index{0}, Index{777}, sequential.state().size() - 1})
    {
        expectSame(parallel.state().conditional(i).mean(), sequential.state().conditional(i).mean());
    }
}

// The Rao-Blackwellized particle filter's steps by the measurement under a policy, with either
// covariance form: every particle's draws are taken first, so the particles are Sequential's, and the
// weights and log-likelihoods agree to the rounding of the evidence; the Metropolis move after a
// sequential resampling moves the same particles to the same values.
TEST(Parallel, RbParticleFilterStepsByTheMeasurementMatchSequential)
{
    auto const fix = makeFix(Eigen::Vector2d{1.0, 0.5});
    auto const check = [&](auto const & initial) {
        auto sequential = Emrys::RbParticleFilter{makeModel(), initial};
        auto sequentialRng = std::mt19937_64{29};
        auto const stepped = sequential.step(1.0, fix, sequentialRng);
        ASSERT_TRUE(stepped.has_value());
        Eigen::MatrixXd const steppedStates = sequential.state().particles().states();
        Eigen::ArrayXd const steppedWeights = sequential.state().logWeights();
        auto const auxiliary = sequential.auxiliaryStep(1.0, fix, sequentialRng);
        ASSERT_TRUE(auxiliary.has_value());
        Eigen::MatrixXd const auxiliaryStates = sequential.state().particles().states();
        Eigen::ArrayXd const auxiliaryWeights = sequential.state().logWeights();
        ASSERT_TRUE(sequential.state().resample(sequentialRng));
        Index const moves = sequential.metropolisMove(fix, sequentialRng);
        EXPECT_GT(moves, 0);
        auto const checkUnder = [&](auto const & policy) {
            auto filter = Emrys::RbParticleFilter{makeModel(), initial};
            auto rng = std::mt19937_64{29};
            auto const step = filter.step(policy, 1.0, fix, rng);
            ASSERT_TRUE(step.has_value());
            EXPECT_NEAR(step->logLikelihood(), stepped->logLikelihood(), 1e-12);
            expectSame(filter.state().particles().states(), steppedStates);
            expectNear(filter.state().logWeights(), steppedWeights, 1e-12);
            auto const auxiliaryStep = filter.auxiliaryStep(policy, 1.0, fix, rng);
            ASSERT_TRUE(auxiliaryStep.has_value());
            EXPECT_NEAR(auxiliaryStep->logLikelihood(), auxiliary->logLikelihood(), 1e-12);
            expectSame(filter.state().particles().states(), auxiliaryStates);
            expectNear(filter.state().logWeights(), auxiliaryWeights, 1e-12);
            ASSERT_TRUE(filter.state().resample(rng));
            EXPECT_EQ(filter.metropolisMove(policy, fix, rng), moves);
            expectSame(filter.state().particles().states(), sequential.state().particles().states());
        };
        checkUnder(std::execution::par);
        checkUnder(std::execution::par_unseq);
        checkUnder(EmrysTest::ThreadsPolicy{});
        checkUnder(EmrysTest::ReversedPolicy{});
    };
    auto rng = std::mt19937_64{31};
    check(Emrys::drawParticleGaussian<Position>(makeInitial(), manyParticles, rng));
    check(
        Emrys::drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), Emrys::internal::chunkSize + 50, rng)
    );
}

// The point-mass filter under a policy, with either covariance form: its propagation is a for-each
// over the cells, so is Sequential's, and its update, by a Kalman update or a likelihood, agrees to
// the rounding of the evidence. The
// grid is offset by a quarter cell so that no point sits at the origin, where the range's
// Jacobian is undefined. A fixed-step model's propagation is Sequential's too.
TEST(Parallel, RbPointMassFilterMatchesSequential)
{
    using Grid = Composite<Position, Bias, Drift>;
    using Rest = Composite<Bias, Drift>;
    auto const model = ConstantVelocity<Bias, Drift>{0.01};
    auto const rest =
        GaussianParams<Rest>{Rest{}, Eigen::Vector2d{0.5, 0}, Eigen::Vector2d{4, 0.01}.asDiagonal().toDenseMatrix()};
    auto const grid =
        Emrys::regularGrid<Grid, Position>(Eigen::Vector2d{-19.75, -19.75}, Eigen::Vector2d{0.5, 0.5}, {80, 80});
    auto const rangeModel = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 1, 1>{
                Eigen::numext::sqrt(T(Emrys::block<Position>(inSpace, x).squaredNorm()))
                + Emrys::block<Bias>(inSpace, x)(0)
            };
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Bias>),
        additiveNoise(GaussianParams<Linear<1>>{Vector1::Zero(), Vector1{0.25}})
    );
    auto const range = observe(methods::linearized(), rangeModel, Vector1{12.0});
    auto const check = [&](auto covariance) {
        auto sequential = Emrys::RbPointMassFilter{model, Emrys::GridGaussianParams{grid, rest, covariance}};
        auto parallel = sequential;
        sequential.propagate(1.0);
        parallel.propagate(std::execution::par, 1.0);
        auto const update = sequential.update(range);
        auto const updateInParallel = parallel.update(std::execution::par, range);
        ASSERT_TRUE(update);
        ASSERT_TRUE(updateInParallel);
        EXPECT_NEAR(updateInParallel->logLikelihood(), update->logLikelihood(), 1e-12);
        expectSame(updateInParallel->logLikelihoods(), update->logLikelihoods());
        ASSERT_EQ(parallel.state().size(), sequential.state().size());
        for (Index i : {Index{0}, Index{3000}, sequential.state().size() - 1})
        {
            expectSame(parallel.state().conditional(i).mean(), sequential.state().conditional(i).mean());
            expectSame(
                parallel.state().conditional(i).covarianceLower(),
                sequential.state().conditional(i).covarianceLower()
            );
        }

        // A likelihood over the grid is a for-each too.
        auto const laplace = makeLaplaceFix(Eigen::Vector2d{3.0, -4.0});
        auto const weighed = sequential.update(laplace);
        auto const weighedInParallel = parallel.update(std::execution::par, laplace);
        ASSERT_TRUE(weighed);
        ASSERT_TRUE(weighedInParallel);
        EXPECT_NEAR(weighedInParallel->logLikelihood(), weighed->logLikelihood(), 1e-12);
        expectSame(weighedInParallel->logLikelihoods(), weighed->logLikelihoods());
        ASSERT_EQ(parallel.state().size(), sequential.state().size());
        expectNear(parallel.state().logWeights(), sequential.state().logWeights(), 1e-12);

        auto fixed = Emrys::RbPointMassFilter{
            Emrys::FixedStepModel{model, grid.restSpace(), 1.0},
            Emrys::GridGaussianParams{grid, rest, covariance}
        };
        auto fixedInParallel = fixed;
        fixed.propagate();
        fixedInParallel.propagate(std::execution::par);
        for (Index i : {Index{0}, Index{3000}, fixed.state().size() - 1})
        {
            expectSame(fixedInParallel.state().conditional(i).mean(), fixed.state().conditional(i).mean());
            expectSame(
                fixedInParallel.state().conditional(i).covarianceLower(),
                fixed.state().conditional(i).covarianceLower()
            );
        }
    };
    check(SharedCovariance{});
    check(PerPointCovariance{});
}

// The propagation of a model that moves the sampled block, a for-each over the live cells and one over the grid's,
// agrees with Sequential's to the rounding of the total probability.
TEST(Parallel, GridPropagationMatchesSequential)
{
    using Whole = Composite<Bias, Drift>;
    auto const grid = Emrys::regularGrid<Whole, Bias>(Vector1{-10.0}, Vector1{0.1}, {201});
    using Rest = std::remove_cvref_t<decltype(grid)>::RestSpace;
    auto sequential = Emrys::RbPointMassFilter{
        ConstantVelocity<Bias, Drift>{0.5},
        Emrys::GridGaussianParams{grid, GaussianParams<Rest>{Rest{}, Vector1{0.5}, Vector1{0.2}}, PerPointCovariance{}}
    };
    auto parallel = sequential;
    ASSERT_TRUE(sequential.propagate(1.0));
    ASSERT_TRUE(parallel.propagate(std::execution::par, 1.0));
    ASSERT_EQ(parallel.state().size(), sequential.state().size());
    expectNear(parallel.state().logWeights(), sequential.state().logWeights(), 1e-12);
    for (Index i : {Index{0}, Index{100}, sequential.state().size() - 1})
    {
        expectSame(parallel.state().conditional(i).mean(), sequential.state().conditional(i).mean());
        expectSame(
            parallel.state().conditional(i).covarianceLower(),
            sequential.state().conditional(i).covarianceLower()
        );
    }
}

struct Cruise
{};

struct Turn
{};

struct Maneuver : Emrys::Named<Cruise, Turn>
{};

// Whether two points' hybrids are the same bit for bit.
template <typename HybridType>
void
expectSameHybrid(HybridType const & actual, HybridType const & expected)
{
    expectSame(actual.modes().logWeights(), expected.modes().logWeights());
    for (Index m = 0; m < expected.size(); ++m)
    {
        expectSame(actual.conditional(m).mean(), expected.conditional(m).mean());
        expectSame(actual.conditional(m).covarianceLower(), expected.conditional(m).covarianceLower());
    }
}

// With a hybrid per particle each batch of particles steps through scratch of its own, so the propagation, whose
// draws are taken first, the update, and the step by the measurement give Sequential's particles and hybrids, and the
// weights to the rounding of the evidence.
TEST(Parallel, HybridParticlesMatchSequential)
{
    using Rest = Emrys::RestSpaceOf<State, Position>;
    constexpr Index count = Emrys::internal::chunkSize + 50;
    auto normal = std::normal_distribution<double>{};
    auto setup = std::mt19937_64{3};
    Eigen::Matrix2Xd positions(2, count);
    for (double & x : positions.reshaped())
    {
        x = normal(setup);
    }
    auto const chain = Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.1);
    auto const motion = Emrys::byMode<Maneuver>(
        Emrys::when<Cruise>(ConstantVelocity<Position, Velocity>{0.1}),
        Emrys::when<Turn>(ConstantVelocity<Position, Velocity>{1.0})
    );
    auto const initial = Emrys::particleGaussian<Position>(
        State{},
        ParticleSet<Position>{positions},
        Emrys::HybridGaussianParams<Rest, Maneuver>{
            Emrys::CategoricalParams<Maneuver>::fromWeights(Maneuver{}, Eigen::Vector2d{0.7, 0.3}),
            GaussianParams<Rest>{Rest{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d::Identity()}
        }
    );
    auto const checkUnder = [&](auto const & policy) {
        auto sequential = Emrys::RbParticleFilter{chain, motion, initial};
        auto parallel = sequential;
        auto first = std::mt19937_64{83};
        auto second = std::mt19937_64{83};
        auto const expectSameState = [&] {
            expectSame(parallel.state().particles().states(), sequential.state().particles().states());
            expectNear(parallel.state().logWeights(), sequential.state().logWeights(), 1e-12);
            for (Index i : {Index{0}, Index{31}, Index{32}, Index{777}, count - 1})
            {
                expectSameHybrid(parallel.state().conditional(i), sequential.state().conditional(i));
            }
        };
        ASSERT_TRUE(sequential.propagate(1.0, first));
        ASSERT_TRUE(parallel.propagate(policy, 1.0, second));
        expectSameState();
        auto const fix = makeFix(Eigen::Vector2d{1.0, 0.5});
        auto const update = sequential.update(fix);
        auto const updateInParallel = parallel.update(policy, fix);
        ASSERT_TRUE(update);
        ASSERT_TRUE(updateInParallel);
        expectSame(updateInParallel->logLikelihoods(), update->logLikelihoods());
        expectSame(updateInParallel->nis(), update->nis());
        expectSameState();
        auto const step = sequential.step(1.0, fix, first);
        auto const stepInParallel = parallel.step(policy, 1.0, fix, second);
        ASSERT_TRUE(step);
        ASSERT_TRUE(stepInParallel);
        EXPECT_NEAR(stepInParallel->logLikelihood(), step->logLikelihood(), 1e-12);
        expectSameState();
    };
    checkUnder(std::execution::par);
    checkUnder(EmrysTest::ThreadsPolicy{});
    checkUnder(EmrysTest::ReversedPolicy{});
}

// The same for a hybrid per cell, by a model over a time step and by fixed-step models.
TEST(Parallel, HybridCellsMatchSequential)
{
    using Place = Composite<Position, Bias, Drift>;
    using Rest = Emrys::RestSpaceOf<Place, Position>;
    auto const grid =
        Emrys::regularGrid<Place, Position>(Eigen::Vector2d{-4.75, -4.75}, Eigen::Vector2d{0.5, 0.5}, {20, 20});
    auto const chain = Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.1);
    auto const motion = Emrys::byMode<Maneuver>(
        Emrys::when<Cruise>(ConstantVelocity<Bias, Drift>{0.01}),
        Emrys::when<Turn>(ConstantVelocity<Bias, Drift>{1.0})
    );
    auto const initial = Emrys::GridGaussianParams{
        grid,
        Emrys::HybridGaussianParams<Rest, Maneuver>{
            Emrys::CategoricalParams<Maneuver>::fromWeights(Maneuver{}, Eigen::Vector2d{0.7, 0.3}),
            GaussianParams<Rest>{Rest{}, Eigen::Vector2d{0.5, 0.0}, Eigen::Matrix2d::Identity()}
        }
    };
    auto const range = observe(
        methods::linearized(),
        Emrys::measurementModel(
            []<typename T>(auto const & inSpace, auto const &, auto const & x) {
                return Eigen::Matrix<T, 1, 1>{
                    Eigen::numext::sqrt(T(Emrys::block<Position>(inSpace, x).squaredNorm()))
                    + Emrys::block<Bias>(inSpace, x)(0)
                };
            },
            Emrys::reads(Emrys::path<Position>, Emrys::path<Bias>),
            additiveNoise(GaussianParams<Linear<1>>{Vector1::Zero(), Vector1{0.25}})
        ),
        Vector1{4.0}
    );
    auto const checkUnder = [&](auto const & policy) {
        auto sequential = Emrys::RbPointMassFilter{chain, motion, initial};
        auto parallel = sequential;
        for (int k = 0; k < 2; ++k)
        {
            sequential.propagate(1.0);
            parallel.propagate(policy, 1.0);
            auto const update = sequential.update(range);
            auto const updateInParallel = parallel.update(policy, range);
            ASSERT_TRUE(update);
            ASSERT_TRUE(updateInParallel);
            expectSame(updateInParallel->logLikelihoods(), update->logLikelihoods());
            expectSame(updateInParallel->nis(), update->nis());
            ASSERT_EQ(parallel.state().size(), sequential.state().size());
            expectNear(parallel.state().logWeights(), sequential.state().logWeights(), 1e-12);
            for (Index i = 0; i < sequential.state().size(); ++i)
            {
                expectSameHybrid(parallel.state().conditional(i), sequential.state().conditional(i));
            }
        }
    };
    checkUnder(std::execution::par);
    checkUnder(EmrysTest::ThreadsPolicy{});
    checkUnder(EmrysTest::ReversedPolicy{});
}

#endif  // EMRYS_FILTER_TEST_STANDARD_POLICIES
