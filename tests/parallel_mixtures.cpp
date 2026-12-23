// The overloads that take an execution policy on GaussianMixtureFilter, its propagateJoint() and
// GaussianMixtureHistory ([smoothing]), an update under a policy that keeps one branch per component, and the
// posterior Cramer-Rao bound, run under std::execution::par against the same call under Sequential. The evidence for
// [execution-policies]: a for-each (a propagation, a gather, a likelihood, a Monte Carlo term) gives Sequential's
// result bitwise, and a reduction (a total weight, an evidence, moments) matches it to rounding and is the same from
// run to run. Counts are several chunks (internal::chunkSize) so the reductions split.

#include "parallel_problem.h"

#if EMRYS_FILTER_TEST_STANDARD_POLICIES

using namespace EmrysTest::Parallel;

// The Gaussian mixture filter under a policy propagates and updates each component as a for-each
// and reduces them in order, so its state and update are Sequential's exactly, with a fixed-step
// model too.
TEST(Parallel, GaussianMixtureFilterMatchesSequential)
{
    auto rng = std::mt19937_64{67};
    auto normal = std::normal_distribution<double>{};
    auto prior = GaussianMixtureParams<State>{State{}};
    for (int k = 0; k < 50; ++k)
    {
        prior.add(
            normal(rng),
            Vector4{5 * normal(rng), 5 * normal(rng), normal(rng), normal(rng)},
            makeInitial().covarianceLower()
        );
    }
    auto sequential = Emrys::GaussianMixtureFilter{makeModel(), prior};
    auto parallel = Emrys::GaussianMixtureFilter{makeModel(), prior};
    sequential.propagate(1.0);
    parallel.propagate(std::execution::par, 1.0);
    auto const fix = makeMixtureFix(Eigen::Vector2d{1.0, -1.0});
    auto const update = sequential.update(fix, Emrys::reductions::keep());
    auto const updateInParallel = parallel.update(std::execution::par, fix, Emrys::reductions::keep());
    ASSERT_TRUE(update);
    ASSERT_TRUE(updateInParallel);
    EXPECT_EQ(updateInParallel->logLikelihood(), update->logLikelihood());
    ASSERT_EQ(parallel.state().size(), sequential.state().size());
    for (Index k = 0; k < sequential.state().size(); ++k)
    {
        auto const & a = sequential.state()[k];
        auto const & b = parallel.state()[k];
        EXPECT_EQ(b.logWeight, a.logWeight);
        expectSame(b.component.mean(), a.component.mean());
        expectSame(b.component.covarianceLower(), a.component.covarianceLower());
    }
    for (Index i = 0; i < prior.size(); ++i)
    {
        EXPECT_TRUE(std::ranges::equal(updateInParallel->posteriorIndices(i), update->posteriorIndices(i)));
    }
    // Under noise of one Gaussian, Keep keeps each component's one branch.
    auto const plain = makeFix(Eigen::Vector2d{0.5, -0.5});
    auto const plainUpdate = sequential.update(plain, Emrys::reductions::keep());
    auto const plainInParallel = parallel.update(std::execution::par, plain, Emrys::reductions::keep());
    ASSERT_TRUE(plainUpdate);
    ASSERT_TRUE(plainInParallel);
    EXPECT_EQ(plainInParallel->logLikelihood(), plainUpdate->logLikelihood());
    for (Index k = 0; k < sequential.state().size(); ++k)
    {
        auto const & a = sequential.state()[k];
        auto const & b = parallel.state()[k];
        EXPECT_EQ(b.logWeight, a.logWeight);
        expectSame(b.component.mean(), a.component.mean());
        expectSame(b.component.covarianceLower(), a.component.covarianceLower());
    }

    auto fixed = Emrys::GaussianMixtureFilter{Emrys::FixedStepModel{makeModel(), State{}, 1.0}, prior};
    auto fixedInParallel = fixed;
    fixed.propagate();
    fixedInParallel.propagate(std::execution::par);
    for (Index k = 0; k < fixed.state().size(); ++k)
    {
        auto const & a = fixed.state()[k];
        auto const & b = fixedInParallel.state()[k];
        expectSame(b.component.mean(), a.component.mean());
        expectSame(b.component.covarianceLower(), a.component.covarianceLower());
    }
}

// The Gaussian mixture smoother under a policy: propagateJoint() is a for-each over the components into
// the joint's slots, and each backward step's pairs and merges a for-each over the step's
// components, so the joints and the smoothed mixtures are Sequential's exactly, through Keep and
// merges back to 40 components, with a fixed-step model's propagateJoint() too.
TEST(Parallel, GaussianMixtureSmoothingMatchesSequential)
{
    auto rng = std::mt19937_64{71};
    auto normal = std::normal_distribution<double>{};
    auto prior = GaussianMixtureParams<State>{State{}};
    for (int k = 0; k < 40; ++k)
    {
        prior.add(
            normal(rng),
            Vector4{5 * normal(rng), 5 * normal(rng), normal(rng), normal(rng)},
            makeInitial().covarianceLower()
        );
    }
    auto sequential = Emrys::GaussianMixtureFilter{makeModel(), prior};
    auto parallel = Emrys::GaussianMixtureFilter{makeModel(), prior};
    auto sequentialHistory = Emrys::GaussianMixtureHistory<State>{};
    auto parallelHistory = Emrys::GaussianMixtureHistory<State>{};
    for (int k = 1; k <= 3; ++k)
    {
        auto joint = sequential.propagateJoint(1.0);
        auto jointInParallel = joint;  // storage that the parallel propagation refills
        parallel.propagateJoint(std::execution::par, 1.0, jointInParallel);
        for (std::size_t n = 0; n < joint.joints.size(); ++n)
        {
            expectSame(jointInParallel.joints[n].propagated.mean(), joint.joints[n].propagated.mean());
            expectSame(jointInParallel.joints[n].cross, joint.joints[n].cross);
        }
        sequentialHistory.push(std::move(joint));
        parallelHistory.push(std::move(jointInParallel));
        auto const fix = makeMixtureFix(Eigen::Vector2d{1.0 * k, -1.0});
        EXPECT_TRUE(sequential.update(fix, Emrys::reductions::keep()));
        EXPECT_TRUE(parallel.update(fix, Emrys::reductions::keep()));
        for (auto * state : {&sequential.state(), &parallel.state()})
        {
            while (state->size() > 40)
            {
                static_cast<void>(state->merge(0, 1));
            }
        }
    }
    sequentialHistory.smooth(sequential.state());
    parallelHistory.smooth(std::execution::par, parallel.state());
    auto step = parallelHistory.begin();
    for (auto const & expected : sequentialHistory)
    {
        ASSERT_EQ(step->smoothed.size(), expected.smoothed.size());
        for (Index n = 0; n < expected.smoothed.size(); ++n)
        {
            auto const & a = expected.smoothed[n];
            auto const & b = step->smoothed[n];
            EXPECT_EQ(b.logWeight, a.logWeight);
            expectSame(b.component.mean(), a.component.mean());
            expectSame(b.component.covarianceLower(), a.component.covarianceLower());
        }
        ++step;
    }

    auto fixed = Emrys::GaussianMixtureFilter{Emrys::FixedStepModel{makeModel(), State{}, 1.0}, prior};
    auto fixedInParallel = Emrys::GaussianMixtureFilter{Emrys::FixedStepModel{makeModel(), State{}, 1.0}, prior};
    auto const fixedJoint = fixed.propagateJoint();
    auto fixedJointInParallel = fixedJoint;
    fixedInParallel.propagateJoint(std::execution::par, fixedJointInParallel);
    for (std::size_t n = 0; n < fixedJoint.joints.size(); ++n)
    {
        expectSame(
            fixedJointInParallel.joints[n].propagated.covarianceLower(),
            fixedJoint.joints[n].propagated.covarianceLower()
        );
        expectSame(fixedJointInParallel.joints[n].cross, fixedJoint.joints[n].cross);
    }
}

// The posterior Cramér-Rao bound ([cramer-rao-bound]) under a policy, over several chunks of truths:
// its expectations are reductions over the columns, so a propagation by the model's Jacobian at
// each truth (a model driven by a sure input, which declares nothing affine, is differentiated at
// each) and an update by a range agree with Sequential's to rounding.
TEST(Parallel, PosteriorCramerRaoBoundMatchesSequential)
{
    auto const particles = makeParticles(manyParticles, 83);
    auto const & truths = particles.states();
    auto const anchor = Eigen::Vector2d{20.0, -15.0};
    auto const range = Emrys::measurementModel(
        [anchor]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            Eigen::Matrix<T, 2, 1> const offset = Emrys::block<Position>(inSpace, x) - anchor.cast<T>();
            return Eigen::Matrix<T, 1, 1>{Eigen::numext::sqrt(T(offset.squaredNorm()))};
        },
        Emrys::reads(Emrys::path<Position>),
        additiveNoise(GaussianParams<Linear<1>>{Vector1::Zero(), Vector1{0.25}})
    );
    auto const driven = accelerometerDriven<Position, Velocity>();
    auto const force = Emrys::sure<SpecificForce>(Eigen::Vector2d{0.3, -0.1});
    auto sequential = Emrys::PosteriorCramerRaoBound<State>::create(makeInitial()).value();
    auto parallel = sequential;
    for (int k = 0; k < 3; ++k)
    {
        ASSERT_TRUE(sequential.propagate(driven, truths, 1.0, force));
        ASSERT_TRUE(parallel.propagate(std::execution::par, driven, truths, 1.0, force));
        ASSERT_TRUE(sequential.update(truths, range));
        ASSERT_TRUE(parallel.update(std::execution::par, truths, range));
        expectNear(parallel.info(), sequential.info(), 1e-10);
    }
}

// The bound's step through a singular Q with a nonlinear noisy block, whose spread of the Jacobian over the truths
// is a reduction that joins the chunks' means and scatters: over several chunks of truths it agrees with
// Sequential's to rounding.
TEST(Parallel, PosteriorCramerRaoBoundThroughASingularQMatchesSequential)
{
    auto const particles = makeParticles(manyParticles, 89);
    auto const & truths = particles.states();
    auto const integrate = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x, double dt) {
            return Eigen::Matrix<T, 2, 1>{
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x)
            };
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>),
        Emrys::affine(Emrys::path<Position>, Emrys::path<Velocity>)
    );
    auto const drag = Emrys::processModel(
        []<typename T>(auto const &, auto const &, auto const & x, double dt) {
            Eigen::Matrix<T, 2, 1> const v = x;
            return Eigen::Matrix<T, 2, 1>{v - T(0.02 * dt) * v.squaredNorm() * v};
        },
        Emrys::reads(Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Velocity>),
        Emrys::continuousNoise(0.05)
    );
    auto const model = Emrys::blockwise(integrate, drag);
    auto sequential = Emrys::PosteriorCramerRaoBound<State>::create(makeInitial()).value();
    auto parallel = sequential;
    for (int k = 0; k < 3; ++k)
    {
        ASSERT_TRUE(sequential.propagate(model, truths, 0.5));
        ASSERT_TRUE(parallel.propagate(std::execution::par, model, truths, 0.5));
        expectNear(parallel.info(), sequential.info(), 1e-10);
    }
}

// A Gaussian mixture filter updated under a policy that keeps one component per component (Collapse, Select, or a
// Gate) updates each component as a for-each into slots and then reweights in order
// (MixtureFilter::updateComponents()), so the state, the evidence, and each component's update are Sequential's
// exactly, with noise of one Gaussian and with a mixture, returned and written into a result from emptyUpdate(), and
// over a pmr mixture, whose result holds its slots' update type with the state's allocator.
TEST(Parallel, GaussianMixtureUpdateUnderAPolicyThatKeepsOnePerComponentMatchesSequential)
{
    auto rng = std::mt19937_64{71};
    auto normal = std::normal_distribution<double>{};
    auto prior = GaussianMixtureParams<State>{State{}};
    for (int k = 0; k < 30; ++k)
    {
        prior.add(
            normal(rng),
            Vector4{5 * normal(rng), 5 * normal(rng), normal(rng), normal(rng)},
            makeInitial().covarianceLower()
        );
    }
    auto const expectSameUpdates = [&](auto const & expected, auto const & actual) {
        EXPECT_EQ(actual.accepted, expected.accepted);
        EXPECT_EQ(actual.logLikelihood(), expected.logLikelihood());
        ASSERT_EQ(actual.components.size(), expected.components.size());
        for (std::size_t k = 0; k < expected.components.size(); ++k)
        {
            EXPECT_EQ(actual.components[k].accepted, expected.components[k].accepted);
            EXPECT_EQ(actual.components[k].logLikelihood(), expected.components[k].logLikelihood());
        }
        for (Index k = 0; k < prior.size(); ++k)
        {
            EXPECT_TRUE(std::ranges::equal(actual.posteriorIndices(k), expected.posteriorIndices(k)));
        }
    };
    auto const expectSameStates = [&](auto const & expected, auto const & actual) {
        ASSERT_EQ(actual.size(), expected.size());
        for (Index k = 0; k < expected.size(); ++k)
        {
            EXPECT_EQ(actual[k].logWeight, expected[k].logWeight);
            expectSame(actual[k].component.mean(), expected[k].component.mean());
            expectSame(actual[k].component.covarianceLower(), expected[k].component.covarianceLower());
        }
    };
    auto const check = [&](auto const & fix, auto const & policy) {
        auto sequential = Emrys::GaussianMixtureFilter{makeModel(), prior};
        auto parallel = sequential;
        auto const expected = sequential.update(fix, policy);
        auto const actual = parallel.update(std::execution::par, fix, policy);
        ASSERT_TRUE(expected);
        ASSERT_TRUE(actual);
        expectSameUpdates(*expected, *actual);
        expectSameStates(sequential.state(), parallel.state());

        auto into = Emrys::GaussianMixtureFilter{makeModel(), prior};
        auto result = into.template emptyUpdate<std::remove_cvref_t<decltype(fix)>>();
        ASSERT_TRUE(into.update(std::execution::par, fix, policy, result));
        expectSameUpdates(*expected, result);
        expectSameStates(sequential.state(), into.state());

        // The slots hold the recursion's update type, and a pmr state's result the same type with its allocator.
        // A slot grows inside the loop, on the thread updating its component, so the resource is one that is safe
        // to call from several threads.
        auto resource = std::pmr::synchronized_pool_resource{};
        auto pmrPrior = GaussianMixtureParams<State, double, std::pmr::polymorphic_allocator<>>{
            Emrys::Capacity{prior.size()},
            std::pmr::polymorphic_allocator<>{&resource}
        };
        for (auto const & entry : prior)
        {
            pmrPrior.add(entry.logWeight, entry.component.mean(), entry.component.covarianceLower());
        }
        auto pmrFilter = Emrys::GaussianMixtureFilter{makeModel(), std::move(pmrPrior)};
        auto pmrResult = pmrFilter.template emptyUpdate<std::remove_cvref_t<decltype(fix)>>();
        EXPECT_EQ(pmrResult.get_allocator(), pmrFilter.get_allocator());
        ASSERT_TRUE(pmrFilter.update(std::execution::par, fix, policy, pmrResult));
        expectSameUpdates(*expected, pmrResult);
        expectSameStates(sequential.state(), pmrFilter.state());
    };
    auto const plain = makeFix(Eigen::Vector2d{1.0, -1.0});
    auto const mixed = makeMixtureFix(Eigen::Vector2d{1.0, -1.0});
    check(plain, Emrys::reductions::collapse());
    check(plain, Emrys::reductions::select());
    check(plain, Emrys::reductions::gate(0.99));
    check(mixed, Emrys::reductions::collapse());
    check(mixed, Emrys::reductions::select());
    check(mixed, Emrys::reductions::gate(0.99));
}

#endif  // EMRYS_FILTER_TEST_STANDARD_POLICIES
