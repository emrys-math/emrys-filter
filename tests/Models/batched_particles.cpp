// Batched functions in the filters that weight by a likelihood ([batched-functions]; Models/Batched.h,
// Models/Likelihood.h): a batched logLikelihood() is called once per particle set under Sequential and once per chunk
// under another policy, and gives the per-point function's weights; a point-mass filter calls it once over its cells;
// a single point is a batch of one; and a particle filter moves and weights its particles by batched models as by
// their per-point forms, once per set, chunk, or batch of their size, through placement and composition, over a fixed
// step, and with inputs drawn as per point.

#include "Models/batched_problem.h"

using namespace EmrysTest::Batched;

// The particle filter's update by a batched likelihood gives the per-point likelihood's log-likelihood and
// weights, to rounding (the batch computes the norms column by column as the point does, in a different
// expression), calling the function once over every particle under Sequential.
TEST(Batched, ParticleFilterCallsALikelihoodOncePerSet)
{
    auto calls = std::atomic<int>{0};
    auto columns = std::atomic<int>{0};
    auto const model = Emrys::ConstantVelocity<Position, Velocity>{0.1};
    auto byPoint = Emrys::ParticleFilter{model, makeParticles(3000, 7)};
    auto byBatch = Emrys::ParticleFilter{model, makeParticles(3000, 7)};
    auto const expected = byPoint.update(pointRange(3.0));
    auto const update = byBatch.update(batchedRange(3.0, &calls, &columns));
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(columns, 3000);
    EXPECT_TRUE(update->accepted);
    EXPECT_NEAR(update->logLikelihood(), expected->logLikelihood(), 1e-10);
    EXPECT_LT((byBatch.state().logWeights() - byPoint.state().logWeights()).abs().maxCoeff(), 1e-10);
}

// Under a policy other than Sequential the function is called once per chunk of 1024 particles,
// three for 3000, each over its own columns, and the weights are Sequential's: each entry is
// written by one call over the same column, so the order the chunks run in changes nothing.
TEST(Batched, ParticleFilterCallsALikelihoodOncePerChunkUnderAPolicy)
{
    auto const model = Emrys::ConstantVelocity<Position, Velocity>{0.1};
    auto sequentialCalls = std::atomic<int>{0};
    auto sequentialColumns = std::atomic<int>{0};
    auto sequential = Emrys::ParticleFilter{model, makeParticles(3000, 11)};
    auto const expected = sequential.update(batchedRange(2.5, &sequentialCalls, &sequentialColumns));
    auto const check = [&](auto const & policy) {
        auto calls = std::atomic<int>{0};
        auto columns = std::atomic<int>{0};
        auto filter = Emrys::ParticleFilter{model, makeParticles(3000, 11)};
        auto const update = filter.update(policy, batchedRange(2.5, &calls, &columns));
        EXPECT_EQ(calls, Emrys::internal::chunkCount(3000));
        EXPECT_EQ(columns, 3000);
        EXPECT_NEAR(update->logLikelihood(), expected->logLikelihood(), 1e-12);
        EXPECT_LT((filter.state().logWeights() - sequential.state().logWeights()).abs().maxCoeff(), 1e-12);
    };
    check(EmrysTest::ReversedPolicy{});
    check(EmrysTest::ThreadsPolicy{});
}

// logLikelihoods() over a matrix of states calls the batched function once and gives the per-point
// values; logLikelihood() at one point is a batch of one column.
TEST(Batched, LikelihoodsAtStatesAndAtAPoint)
{
    auto calls = std::atomic<int>{0};
    auto columns = std::atomic<int>{0};
    auto const particles = makeParticles(40, 3);
    auto const batched = Emrys::logLikelihoods<State>(batchedRange(1.5, &calls, &columns), particles.states());
    auto const pointwise = Emrys::logLikelihoods<State>(pointRange(1.5), particles.states());
    EXPECT_EQ(calls, 1);
    EXPECT_LT((batched - pointwise).abs().maxCoeff(), 1e-12);
    Eigen::Vector4d const x = particles.states().col(5);
    EXPECT_NEAR(Emrys::logLikelihood<State>(batchedRange(1.5, &calls, &columns), x), pointwise(5), 1e-12);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(columns, 41);
}

// A point-mass filter weights its cells by a batched likelihood in one call over every cell, with the
// per-point likelihood's evidence and weights.
TEST(Batched, PointMassFilterCallsALikelihoodOnceOverItsCells)
{
    auto const grid =
        Emrys::regularGrid<Composite<Position>, Position>(Eigen::Vector2d{-10, -10}, Eigen::Vector2d{1, 1}, {21, 21});
    auto calls = std::atomic<int>{0};
    auto columns = std::atomic<int>{0};
    auto byPoint = Emrys::PointMassFilter{grid, Emrys::SharedCovariance{}};
    auto byBatch = Emrys::PointMassFilter{grid, Emrys::SharedCovariance{}};
    auto const expected = byPoint.update(pointRange(4.0));
    auto const update = byBatch.update(batchedRange(4.0, &calls, &columns));
    ASSERT_TRUE(expected);
    ASSERT_TRUE(update);
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(columns, 21 * 21);
    EXPECT_NEAR(update->logLikelihood(), expected->logLikelihood(), 1e-10);
    ASSERT_EQ(byBatch.state().size(), byPoint.state().size());
    EXPECT_LT((byBatch.state().logWeights() - byPoint.state().logWeights()).abs().maxCoeff(), 1e-10);
}

// A particle filter moves its particles and weights them by batched models as by their per-point
// forms: the same draws give the same particles, and the additive noise's density the same weights.
TEST(Batched, ParticleFilterMatchesThePerPointModels)
{
    auto byPoint = Emrys::ParticleFilter{velocityModel(), makeParticles(500, 5)};
    auto byBatch = Emrys::ParticleFilter{batchedVelocityModel(), makeParticles(500, 5)};
    auto first = std::mt19937_64{9};
    auto second = std::mt19937_64{9};
    byPoint.propagate(0.5, first);
    byBatch.propagate(0.5, second);
    EXPECT_LT((byBatch.state().states() - byPoint.state().states()).cwiseAbs().maxCoeff(), 1e-12);
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const expected = byPoint.update(observe(rangeModel(), z));
    auto const update = byBatch.update(observe(batchedRangeModel(), z));
    EXPECT_NEAR(update->logLikelihood(), expected->logLikelihood(), 1e-10);
    EXPECT_LT((byBatch.state().logWeights() - byPoint.state().logWeights()).abs().maxCoeff(), 1e-10);
}

// The particle filter calls a batched process model once per propagation and a batched measurement
// model under additive noise once per update under Sequential, and once per chunk under another
// policy, with every particle a column of one call; the particles and weights are Sequential's.
TEST(Batched, ParticleFilterCallsBatchedModelsOncePerSetOrChunk)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto sequential = Emrys::ParticleFilter{batchedVelocityModel(), makeParticles(3000, 13)};
    auto rng = std::mt19937_64{17};
    stepCalls = 0;
    stepColumns = 0;
    rangeCalls = 0;
    rangeColumns = 0;
    sequential.propagate(0.5, rng);
    auto const expected = sequential.update(observe(batchedRangeModel(), z));
    EXPECT_EQ(stepCalls, 1);
    EXPECT_EQ(stepColumns, 3000);
    EXPECT_EQ(rangeCalls, 1);
    EXPECT_EQ(rangeColumns, 3000);
    auto const check = [&](auto const & policy) {
        auto filter = Emrys::ParticleFilter{batchedVelocityModel(), makeParticles(3000, 13)};
        auto same = std::mt19937_64{17};
        stepCalls = 0;
        stepColumns = 0;
        rangeCalls = 0;
        filter.propagate(policy, 0.5, same);
        auto const update = filter.update(policy, observe(batchedRangeModel(), z));
        EXPECT_EQ(stepCalls, Emrys::internal::chunkCount(3000));
        EXPECT_EQ(stepColumns, 3000);
        EXPECT_EQ(rangeCalls, Emrys::internal::chunkCount(3000));
        EXPECT_EQ(filter.state().states(), sequential.state().states());
        EXPECT_NEAR(update->logLikelihood(), expected->logLikelihood(), 1e-12);
    };
    check(EmrysTest::ReversedPolicy{});
    check(EmrysTest::ThreadsPolicy{});
}

// batched(n) bounds the points of a call: under Sequential the particle filter calls a batched
// process model of batched(1000) three times over 3000 particles and a batched measurement model of
// batched(700) five times, each point in one call, with the particles and log-likelihood of one call
// over all of them; under another policy the batches are also at most a chunk, so batched(500)
// gives six.
TEST(Batched, ParticleFilterCallsBatchedModelsOncePerBatchOfTheirSize)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto whole = Emrys::ParticleFilter{batchedVelocityModel(), makeParticles(3000, 29)};
    auto rng = std::mt19937_64{31};
    whole.propagate(0.5, rng);
    auto const expected = whole.update(observe(batchedRangeModel(), z));
    auto bounded = Emrys::ParticleFilter{batchedVelocityModel(Emrys::batched(1000)), makeParticles(3000, 29)};
    auto same = std::mt19937_64{31};
    stepCalls = 0;
    stepColumns = 0;
    rangeCalls = 0;
    rangeColumns = 0;
    bounded.propagate(0.5, same);
    auto const update = bounded.update(observe(batchedRangeModel(Emrys::batched(700)), z));
    EXPECT_EQ(stepCalls, 3);
    EXPECT_EQ(stepColumns, 3000);
    EXPECT_EQ(rangeCalls, 5);
    EXPECT_EQ(rangeColumns, 3000);
    EXPECT_EQ(bounded.state().states(), whole.state().states());
    EXPECT_NEAR(update->logLikelihood(), expected->logLikelihood(), 1e-12);

    auto parallel = Emrys::ParticleFilter{batchedVelocityModel(Emrys::batched(500)), makeParticles(3000, 29)};
    auto again = std::mt19937_64{31};
    stepCalls = 0;
    parallel.propagate(EmrysTest::ThreadsPolicy{}, 0.5, again);
    EXPECT_EQ(stepCalls, 6);
    EXPECT_EQ(parallel.state().states(), whole.state().states());
}

// A batched function's size is a run-time value, batched(n), 65536 by default; a placed model
// keeps its model's, and a blockwise model takes the smallest of its batched parts'.
TEST(Batched, BatchSizeIsKeptThroughPlacementAndComposition)
{
    EXPECT_EQ(Emrys::batched(8).size, 8);
    EXPECT_EQ(Emrys::batched().size, 65536);
    auto const marked = batchedVelocityModel(Emrys::batched(8), Emrys::writesJacobians());
    EXPECT_EQ(Emrys::internal::batchSizeOf(marked.function()), 8);
    EXPECT_EQ(Emrys::internal::batchSizeOf(batchedVelocityModel().function()), 65536);
    auto const lead = Emrys::on<Lead>(batchedVelocityModel(Emrys::batched(300)));
    EXPECT_EQ(Emrys::internal::batchSizeOf(lead.function()), 300);
    auto const formation = Emrys::blockwise(
        Emrys::on<Lead>(batchedVelocityModel(Emrys::batched(300))),
        Emrys::on<Wing>(batchedVelocityModel(Emrys::batched(200)))
    );
    EXPECT_EQ(Emrys::internal::batchSizeOf(formation.function()), 200);
    auto const mixed =
        Emrys::blockwise(Emrys::on<Lead>(batchedVelocityModel(Emrys::batched(300))), Emrys::on<Wing>(velocityModel()));
    EXPECT_EQ(Emrys::internal::batchSizeOf(mixed.function()), 300);
}

// A fixed-step model over a batched function moves the particles as the continuous model does over the
// step, from the same draws, with the cached factor of the noise and the step's time passed to the one
// call: one call under Sequential, one per chunk under another policy, and the particles are
// Sequential's.
TEST(Batched, ParticleFilterOfAFixedStepModelCallsTheBatchedFunctionLikeTheContinuousOne)
{
    auto continuous = Emrys::ParticleFilter{batchedVelocityModel(), makeParticles(3000, 13)};
    auto rng = std::mt19937_64{17};
    continuous.propagate(0.5, rng);
    auto const check = [&](auto const & policy) {
        auto filter =
            Emrys::ParticleFilter{Emrys::FixedStepModel{batchedVelocityModel(), State{}, 0.5}, makeParticles(3000, 13)};
        auto same = std::mt19937_64{17};
        stepCalls = 0;
        stepColumns = 0;
        filter.propagate(policy, same);
        EXPECT_EQ(stepCalls, Emrys::internal::chunkCount(3000));
        EXPECT_EQ(stepColumns, 3000);
        EXPECT_LT((filter.state().states() - continuous.state().states()).cwiseAbs().maxCoeff(), 1e-12);
    };
    {
        auto filter =
            Emrys::ParticleFilter{Emrys::FixedStepModel{batchedVelocityModel(), State{}, 0.5}, makeParticles(3000, 13)};
        auto same = std::mt19937_64{17};
        stepCalls = 0;
        filter.propagate(same);
        EXPECT_EQ(stepCalls, 1);
        EXPECT_LT((filter.state().states() - continuous.state().states()).cwiseAbs().maxCoeff(), 1e-12);
    }
    check(EmrysTest::ReversedPolicy{});
    check(EmrysTest::ThreadsPolicy{});
}

// A batched process model with an uncertain input moves the particles as its per-point form does
// from the same generator: each particle's draws, its noise and then its input, are taken in the
// same order before the one call.
TEST(Batched, ParticleFilterDrawsInputsForABatchedModelAsPerPoint)
{
    auto const accelerometer = accelerometerReading();
    auto byPoint = Emrys::ParticleFilter{forcedModel(), makeParticles(200, 19)};
    auto byBatch = Emrys::ParticleFilter{batchedForcedModel(), makeParticles(200, 19)};
    auto first = std::mt19937_64{23};
    auto second = std::mt19937_64{23};
    stepCalls = 0;
    byPoint.propagate(0.5, first, accelerometer);
    byBatch.propagate(0.5, second, accelerometer);
    EXPECT_EQ(stepCalls, 1);
    EXPECT_LT((byBatch.state().states() - byPoint.state().states()).cwiseAbs().maxCoeff(), 1e-12);
}

// Under a policy other than Sequential, a batched model with an uncertain input, continuous or
// fixed-step, draws each particle's noise and then its input as Sequential does and calls the function once
// per chunk, so the particles are Sequential's bitwise.
TEST(Batched, ParticleFilterDrawsInputsForABatchedModelUnderAPolicy)
{
    auto const accelerometer = accelerometerReading();
    auto sequential = Emrys::ParticleFilter{batchedForcedModel(), makeParticles(3000, 19)};
    auto sequentialRng = std::mt19937_64{23};
    sequential.propagate(0.5, sequentialRng, accelerometer);
    auto fixedSequential =
        Emrys::ParticleFilter{Emrys::FixedStepModel{batchedForcedModel(), State{}, 0.5}, makeParticles(3000, 19)};
    auto fixedRng = std::mt19937_64{23};
    fixedSequential.propagate(fixedRng, accelerometer);
    EXPECT_EQ(fixedSequential.state().states(), sequential.state().states());
    auto const check = [&](auto const & policy) {
        auto filter = Emrys::ParticleFilter{batchedForcedModel(), makeParticles(3000, 19)};
        auto rng = std::mt19937_64{23};
        stepCalls = 0;
        filter.propagate(policy, 0.5, rng, accelerometer);
        EXPECT_EQ(stepCalls, Emrys::internal::chunkCount(3000));
        EXPECT_EQ(filter.state().states(), sequential.state().states());
        auto fixed =
            Emrys::ParticleFilter{Emrys::FixedStepModel{batchedForcedModel(), State{}, 0.5}, makeParticles(3000, 19)};
        auto fixedPolicyRng = std::mt19937_64{23};
        stepCalls = 0;
        fixed.propagate(policy, fixedPolicyRng, accelerometer);
        EXPECT_EQ(stepCalls, Emrys::internal::chunkCount(3000));
        EXPECT_EQ(fixed.state().states(), sequential.state().states());
    };
    check(EmrysTest::ReversedPolicy{});
    check(EmrysTest::ThreadsPolicy{});
}
