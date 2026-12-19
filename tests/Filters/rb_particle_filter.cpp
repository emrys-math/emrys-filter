// RbParticleFilter and ParticleGaussian ([rao-blackwellized-core], [rb-particle-filter],
// [fixed-step-models], [likelihood-measurements]): deduction and accessors, a draw of the Rao-Blackwellized form of a
// Gaussian, a state assigned to itself unchanged, propagation conditions the rest on each draw, a fixed-step model
// matches the step, propagation agrees across methods on a linear model, periodic blocks wrap, a fix weighs each
// particle by its likelihood, a likelihood over the particles leaves their Gaussians, SharedCovariance matches
// PerPointCovariance on a linear problem, upkeep carries each particle's Gaussian, a gate zeroes contradicted
// particles, the filter matches KalmanFilter on a linear problem and strays less than a ParticleFilter, and it learns a
// velocity from ranges. Under a switching model ([imm]), hybrid particles match an IMM filter per particle, reduce to
// one Gaussian per particle when the modes share their dynamics, sum, collapse, and resample their hybrids, and fail a
// propagation whose draw has no density.
// The hybrid particles are in rb_particle_hybrid.cpp.

#include "Filters/rb_particle_problem.h"

using namespace EmrysTest::RbParticle;

// The deduction guide picks the space, path, model, covariance form, and method from the
// ParticleGaussian and optional method, and the state reports its pinned rows and the indices of
// the rest.
TEST(RbParticleFilter, DeducesItsTypeAndHoldsItsParts)
{
    auto rng = std::mt19937_64{1};
    auto filter = RbParticleFilter{makeModel(), drawParticleGaussian<Position>(makeInitial(), 10, rng)};
    static_assert(std::is_same_v<decltype(filter)::StateType, ParticleGaussianParams<State, Position>>);
    static_assert(std::is_same_v<decltype(filter)::MethodType, methods::Linearized>);
    auto unscented = RbParticleFilter{
        makeModel(),
        drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 10, rng),
        methods::unscented()
    };
    static_assert(
        std::is_same_v<decltype(unscented)::StateType, ParticleGaussianParams<State, Position, PerPointCovariance>>
    );
    static_assert(std::is_same_v<decltype(unscented)::MethodType, methods::Unscented<>>);
    EXPECT_EQ(filter.state().size(), 10);
    EXPECT_EQ(filter.state().pinnedRows().start, 0);
    EXPECT_EQ(filter.state().restIndices(), (Eigen::Vector2<Eigen::Index>{2, 3}));
    static_assert(std::is_same_v<decltype(unscented.method()), methods::Unscented<> const &>);
    EXPECT_EQ(&unscented.method(), &std::as_const(unscented).method());
    EXPECT_EQ(&unscented.model(), &std::as_const(unscented).model());
}

// setState() replaces the state with one of another number of particles, under both covariance
// forms: the steps that follow equal those of a filter made with the new state, from the same
// generator.
template <typename Covariance>
void
expectSetStateReplacesTheState()
{
    auto rng = std::mt19937_64{3};
    auto const replacement = drawParticleGaussian<Position, Covariance>(makeInitial(), 40, rng);
    auto filter = RbParticleFilter{makeModel(), drawParticleGaussian<Position, Covariance>(makeInitial(), 10, rng)};
    auto reference = RbParticleFilter{makeModel(), replacement};
    auto const fix = makeFix(Eigen::Vector2d{1.0, 0.5});
    filter.propagate(timeStep, rng);
    ASSERT_TRUE(filter.update(fix));

    filter.setState(replacement);
    ASSERT_EQ(filter.state().size(), 40);
    for (auto * const each : {&filter, &reference})
    {
        auto stepRng = std::mt19937_64{4};
        each->propagate(timeStep, stepRng);
        ASSERT_TRUE(each->update(fix));
    }
    EXPECT_EQ(filter.state().particles().states(), reference.state().particles().states());
    EXPECT_TRUE((filter.state().particles().logWeights() == reference.state().particles().logWeights()).all());
    for (Eigen::Index i = 0; i < filter.state().size(); ++i)
    {
        EXPECT_EQ(filter.state().conditional(i).mean(), reference.state().conditional(i).mean()) << i;
        EXPECT_EQ(filter.state().conditional(i).covarianceLower(), reference.state().conditional(i).covarianceLower())
            << i;
    }
}

TEST(RbParticleFilter, SetStateReplacesTheState)
{
    expectSetStateReplacesTheState<SharedCovariance>();
    expectSetStateReplacesTheState<PerPointCovariance>();
}

// drawParticleGaussian<Position>() draws positions from the joint's marginal and gives each the
// velocity conditional (Schur complement covariance, shared; mean by the gain), so the collapsed
// moments match the joint; a per-particle state starts with the same covariance everywhere.
TEST(ParticleGaussian, DrawsTheRbFormOfAGaussian)
{
    auto rng = std::mt19937_64{2};
    GaussianParams<State> const joint = makeInitial();
    constexpr Eigen::Index count = 40000;
    auto const state = drawParticleGaussian<Position>(joint, count, rng);
    Eigen::Matrix2d const ppp = joint.covarianceLower().topLeftCorner<2, 2>();
    Eigen::Matrix2d const pvp = joint.covarianceLower().bottomLeftCorner<2, 2>();
    Eigen::Matrix2d const gain = pvp * ppp.inverse();
    EXPECT_TRUE(state.sharedCovariance()
                    .isApprox(joint.covarianceLower().bottomRightCorner<2, 2>() - gain * pvp.transpose(), 1e-12));
    for (Eigen::Index i = 0; i < 5; ++i)
    {
        Eigen::Vector2d const expected = joint.mean().tail<2>() + gain * (state.particle(i) - joint.mean().head<2>());
        EXPECT_TRUE(state.conditional(i).mean().isApprox(expected, 1e-12)) << i;
    }
    expectMomentsNear(state.toDensity()->collapsed(), joint.mean(), joint.covarianceLower(), double(count), 5);

    // Every particle of a per-particle state starts with the same covariance.
    auto same = std::mt19937_64{2};
    auto const perParticle = drawParticleGaussian<Position, PerPointCovariance>(joint, count, same);
    EXPECT_EQ(perParticle.particle(7), state.particle(7));
    EXPECT_EQ(perParticle.conditional(7).mean(), state.conditional(7).mean());
    EXPECT_EQ(perParticle.conditional(7).covarianceLower(), state.sharedCovariance());
}

// Assigning a state to itself changes nothing.
TEST(ParticleGaussian, SelfAssignmentChangesNothing)
{
    auto rng = std::mt19937_64{4};
    auto state = drawParticleGaussian<Position>(makeInitial(), 5, rng);
    auto const copy = state;
    auto & alias = state;
    state = alias;
    EXPECT_EQ(state.sharedCovariance(), copy.sharedCovariance());
    for (Eigen::Index i = 0; i < 5; ++i)
    {
        EXPECT_EQ(state.particle(i), copy.particle(i)) << i;
        EXPECT_EQ(state.conditional(i).mean(), copy.conditional(i).mean()) << i;
    }
}

// particleGaussian<Position>() gives each particle one Gaussian over the rest, and a per-particle
// state takes one per particle from any contiguous storage. The state reports its pinned space,
// the difference indices of the rest, and the total weight and effective sample size of its
// particles, with or without a policy.
TEST(ParticleGaussian, BuildsFromParticlesAndGaussians)
{
    auto rng = std::mt19937_64{6};
    auto const drawn = drawParticleGaussian<Position>(makeInitial(), 3, rng);
    auto const shared = Emrys::particleGaussian<Position>(State{}, drawn.particles(), drawn.conditional(0));
    static_assert(std::is_same_v<decltype(shared), decltype(drawn)>);
    EXPECT_EQ(shared.conditional(2).mean(), drawn.conditional(0).mean());
    EXPECT_EQ(shared.pinnedSpace(), Position{});
    EXPECT_EQ(shared.restDifferenceIndices(), (Eigen::Vector2<Eigen::Index>{2, 3}));
    EXPECT_NEAR(shared.logTotalWeight().value(), 0.0, 1e-15);
    EXPECT_NEAR(shared.logTotalWeight(Emrys::execution::sequential).value(), 0.0, 1e-15);
    EXPECT_NEAR(shared.ess(Emrys::execution::sequential).value(), 3.0, 1e-12);

    auto const conditionals = std::vector{drawn.conditional(0), drawn.conditional(1), drawn.conditional(2)};
    auto const perParticle =
        ParticleGaussianParams<State, Position, PerPointCovariance>{State{}, drawn.particles(), conditionals};
    for (Eigen::Index i = 0; i < 3; ++i)
    {
        EXPECT_EQ(perParticle.conditional(i).mean(), drawn.conditional(i).mean()) << i;
    }
}

// The collapse is the density's (decisions.md [params-and-density]): toDensity() checks the weights
// and factorizes each particle's Gaussian, so a covariance that isn't positive definite fails it,
// in either form, rather than giving a collapse of no distribution. A filter's step changes the
// state, so a density made before it is stale [view-stamp].
TEST(ParticleGaussian, ItsDensityChecksTheGaussians)
{
    auto rng = std::mt19937_64{6};
    auto const drawn = drawParticleGaussian<Position>(makeInitial(), 3, rng);
    auto const density = drawn.toDensity();
    ASSERT_TRUE(density);
    EXPECT_EQ(density->moments().mean(), density->collapsed().mean());
    EXPECT_EQ(density->size(), 3);

    auto broken = drawn.conditional(1);
    broken.setCovariance(Eigen::Matrix2d{{1.0, 2.0}, {2.0, 1.0}});
    auto const shared = Emrys::particleGaussian<Position>(State{}, drawn.particles(), broken);
    EXPECT_EQ(shared.toDensity().error(), Emrys::GaussianError::NotPositiveDefinite);
    auto const conditionals = std::vector{drawn.conditional(0), broken, drawn.conditional(2)};
    auto const perParticle =
        ParticleGaussianParams<State, Position, PerPointCovariance>{State{}, drawn.particles(), conditionals};
    EXPECT_EQ(perParticle.toDensity().error(), Emrys::GaussianError::NotPositiveDefinite);
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)

TEST(ParticleGaussianDeathTest, ADensityReadAfterAStepFails)
{
    auto rng = std::mt19937_64{6};
    auto filter = RbParticleFilter{makeModel(), drawParticleGaussian<Position>(makeInitial(), 10, rng)};
    auto const before = filter.state().toDensity();
    ASSERT_TRUE(before);
    EXPECT_DEATH(
        {
            filter.propagate(0.1, rng);
            std::ignore = before->collapsed();
        },
        "changed while a view"
    );
    auto const beforeUpdate = filter.state().toDensity();
    ASSERT_TRUE(beforeUpdate);
    EXPECT_DEATH(
        {
            std::ignore = filter.update(makeFix(Eigen::Vector2d{1.0, 0.5}));
            std::ignore = beforeUpdate->collapsed();
        },
        "changed while a view"
    );
}

#endif

// A particle of weight zero takes no part in the collapse; weights that fail to define a
// distribution fail a resample, which leaves the state as it was, and print as their error.
TEST(ParticleGaussian, WeightsOfZeroAndWeightsThatFail)
{
    double const inf = std::numeric_limits<double>::infinity();
    auto rng = std::mt19937_64{5};
    auto const drawn = drawParticleGaussian<Position>(makeInitial(), 2, rng);
    using State2 = std::remove_cvref_t<decltype(drawn)>;
    auto const positions = Eigen::Matrix<double, 2, 2>{{0.0, 9.0}, {0.0, 9.0}};
    auto const oneDead = State2{
        State{},
        typename State2::ParticlesType{Position{}, positions, Eigen::Array2d{0.0, -inf}},
        drawn.conditional(0)
    };
    EXPECT_EQ(oneDead.toDensity()->collapsed().mean().head<2>(), Eigen::Vector2d::Zero());

    auto allDead = State2{
        State{},
        typename State2::ParticlesType{Position{}, positions, Eigen::Array2d{-inf, -inf}},
        drawn.conditional(0)
    };
    EXPECT_EQ(allDead.resample(rng, 2).error(), Emrys::WeightError::ZeroSum);
    EXPECT_EQ(allDead.size(), 2);
    auto stream = std::ostringstream{};
    stream << allDead;
    EXPECT_NE(stream.str().find("every weight is zero"), std::string::npos) << stream.str();
}

// The propagation of particle i done by hand: the whole state propagated with the particle known,
// its position drawn from the marginal, and the velocity conditioned on the draw.
template <typename Covariance>
void
expectPropagateConditionsTheRestOnEachDraw()
{
    auto rng = std::mt19937_64{4};
    auto initial = drawParticleGaussian<Position, Covariance>(makeInitial(), 3, rng);
    auto filter = RbParticleFilter{makeModel(), initial};
    auto copy = std::mt19937_64{rng};
    filter.propagate(timeStep, rng);
    using Draws = Emrys::SampleSet<Position>;
    Draws const z = Emrys::internal::standardNormal<Draws>(2, 3, copy);
    for (Eigen::Index i = 0; i < 3; ++i)
    {
        auto mean = Vector4{};
        mean << initial.particle(i), initial.conditional(i).mean();
        Matrix4 cov = Matrix4::Zero();
        cov.bottomRightCorner<2, 2>() = initial.conditional(i).covarianceLower();
        auto const joint =
            Emrys::propagate(methods::linearized(), GaussianParams<State>{State{}, mean, cov}, makeModel(), timeStep);
        Eigen::Matrix2d const ppp = joint.covarianceLower().topLeftCorner<2, 2>();
        Eigen::Matrix2d const pvp = joint.covarianceLower().bottomLeftCorner<2, 2>();
        Eigen::Matrix2d const gain = pvp * ppp.inverse();
        Eigen::Vector2d const offset = Emrys::internal::defaultRoot(ppp) * z.col(i);
        EXPECT_TRUE(filter.state().particle(i).isApprox(joint.mean().head<2>() + offset, 1e-12)) << i;
        EXPECT_TRUE(filter.state().conditional(i).mean().isApprox(joint.mean().tail<2>() + gain * offset, 1e-12)) << i;
        EXPECT_TRUE(filter.state().conditional(i).covarianceLower().isApprox(
            joint.covarianceLower().bottomRightCorner<2, 2>() - gain * pvp.transpose(),
            1e-12
        )) << i;
        EXPECT_EQ(filter.state().logWeight(i), initial.logWeight(i));
    }
}

// For each particle under both covariance forms, propagate() equals the hand computation: the joint
// propagated with the particle known, the position drawn from its marginal with the same standard
// normals, and the velocity conditioned on the draw, with the weight kept.
TEST(RbParticleFilter, PropagateConditionsTheRestOnEachDraw)
{
    expectPropagateConditionsTheRestOnEachDraw<SharedCovariance>();
    expectPropagateConditionsTheRestOnEachDraw<PerPointCovariance>();
}

template <typename Covariance>
void
expectFixedStepMatchesTheStep()
{
    using Emrys::FixedStepModel;

    auto rng = std::mt19937_64{21};
    auto const initial = drawParticleGaussian<Position, Covariance>(makeInitial(), 20, rng);
    auto cached = Emrys::RbParticleFilter{FixedStepModel{makeModel(), State{}, timeStep}, initial};
    static_assert(std::is_same_v<typename decltype(cached)::MethodType, methods::Linearized>);
    auto unscented =
        Emrys::RbParticleFilter{FixedStepModel{makeModel(), State{}, timeStep, methods::unscented<0.5>()}, initial};
    static_assert(std::is_same_v<typename decltype(unscented)::MethodType, methods::Unscented<0.5>>);
    EXPECT_EQ(unscented.method().alpha, 0.5);
    auto continuousCached = RbParticleFilter{makeModel(), initial};
    auto continuousUnscented = RbParticleFilter{makeModel(), initial, methods::unscented<0.5>()};

    auto const expectSame = [](auto const & filter, auto const & expected, double tolerance) {
        for (Eigen::Index i = 0; i < 20; ++i)
        {
            auto const & state = filter.state();
            auto const & other = expected.state();
            EXPECT_LE((state.particle(i) - other.particle(i)).norm(), tolerance) << i;
            EXPECT_LE((state.conditional(i).mean() - other.conditional(i).mean()).norm(), tolerance) << i;
            EXPECT_LE(
                (state.conditional(i).covarianceLower() - other.conditional(i).covarianceLower()).norm(),
                tolerance
            ) << i;
            EXPECT_NEAR(state.logWeight(i), other.logWeight(i), tolerance) << i;
        }
    };
    auto draws = std::array<std::mt19937_64, 4>{
        std::mt19937_64{22},
        std::mt19937_64{22},
        std::mt19937_64{22},
        std::mt19937_64{22}
    };
    auto const fixes = std::vector<Eigen::Vector2d>{{1.2, 0.4}, {1.9, 1.1}, {3.2, 1.4}};
    for (Eigen::Vector2d const & z : fixes)
    {
        cached.propagate(draws[0]);
        continuousCached.propagate(timeStep, draws[1]);
        unscented.propagate(draws[2]);
        continuousUnscented.propagate(timeStep, draws[3]);
        ASSERT_TRUE(cached.update(makeFix(z)));
        ASSERT_TRUE(continuousCached.update(makeFix(z)));
        ASSERT_TRUE(unscented.update(makeFix(z)));
        ASSERT_TRUE(continuousUnscented.update(makeFix(z)));
        expectSame(cached, continuousCached, 1e-10);
        expectSame(unscented, continuousUnscented, 0.0);
    }
}

// With a FixedStepModel [fixed-step-models], under both covariance forms, the filter deduces through the
// abbreviation, takes the model's method, and from the same particles and seed matches the same
// filter propagating over the step over three fixes: exactly under Unscented, which takes the same
// path with the same noise, and to rounding under Linearized, which propagates given each particle by
// the cached transition's columns for the rest rather than a transform. The tolerance is looser
// than the Kalman filter's because a rounding difference in a covariance moves each draw.
TEST(RbParticleFilter, AFixedStepModelMatchesTheStep)
{
    expectFixedStepMatchesTheStep<SharedCovariance>();
    expectFixedStepMatchesTheStep<PerPointCovariance>();
}

// On a linear model both methods propagate the same: the derivatives Linearized takes and the sigma
// points Unscented spreads with the particle held fixed.
TEST(RbParticleFilter, EveryMethodPropagatesTheSameOnALinearModel)
{
    auto const run = [](auto method) {
        auto rng = std::mt19937_64{12};
        auto filter = RbParticleFilter{
            makeModel(),
            drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 20, rng),
            method
        };
        filter.propagate(timeStep, rng);
        filter.propagate(0.5, rng);
        return filter.state();
    };
    auto const linearized = run(methods::linearized());
    auto const unscented = run(methods::unscented());
    for (Eigen::Index i = 0; i < 20; ++i)
    {
        EXPECT_TRUE(unscented.particle(i).isApprox(linearized.particle(i), 1e-9)) << i;
        EXPECT_TRUE(unscented.conditional(i).mean().isApprox(linearized.conditional(i).mean(), 1e-9)) << i;
        EXPECT_TRUE(
            unscented.conditional(i).covarianceLower().isApprox(linearized.conditional(i).covarianceLower(), 1e-9)
        ) << i;
    }
}

// Propagating a particle block of headings near pi keeps them in [-pi, pi), most having crossed the
// seam, with the collapsed mean just past it.
TEST(RbParticleFilter, PropagateWrapsAPeriodicBlock)
{
    struct Heading : Emrys::RadiansPi<1>
    {};

    struct Rate : Linear<1>
    {};

    using Turning = Composite<Heading, Rate>;
    auto const model = ConstantVelocity<Heading, Rate>{0.01};
    auto const initial =
        GaussianParams<Turning>{Turning{}, Eigen::Vector2d{pi - 0.05, 0.2}, Eigen::Matrix2d{{0.01, 0}, {0, 0.001}}};
    auto rng = std::mt19937_64{7};
    auto filter = RbParticleFilter{model, drawParticleGaussian<Heading>(initial, 1000, rng)};
    filter.propagate(1.0, rng);
    auto const headings = filter.state().particles().states().row(0);
    EXPECT_GE(headings.minCoeff(), -pi);
    EXPECT_LT(headings.maxCoeff(), pi);
    // Most particles crossed the seam; the tangent-space mean sits just past it.
    EXPECT_GT((headings.array() < 0).count(), 800);
    EXPECT_NEAR(filter.state().toDensity()->collapsed().mean()(0), -pi + 0.15, 0.02);
}

// After one propagation of 40,000 particles the collapsed moments are within five standard errors of
// the affine Kalman propagation.
TEST(RbParticleFilter, PropagateMatchesTheKalmanPropagationInDistribution)
{
    auto rng = std::mt19937_64{5};
    constexpr Eigen::Index count = 40000;
    auto filter = RbParticleFilter{makeModel(), drawParticleGaussian<Position>(makeInitial(), count, rng)};
    auto const exact = Emrys::propagate(methods::linearized(), makeInitial(), makeModel(), timeStep);
    filter.propagate(timeStep, rng);
    expectMomentsNear(filter.state().toDensity()->collapsed(), exact.mean(), exact.covarianceLower(), double(count), 5);
}

// Under noise of two components, a particle's update collapses its two branches, its likelihood is
// theirs together, and its NIS is that of the branch more probable given the measurement: the
// narrow one for a measurement near the predicted measurement, the wide one for a measurement far from it.
TEST(RbParticleFilter, MixtureNoiseReportsTheMostProbableBranchsNis)
{
    for (std::size_t const outlier : {0u, 1u})
    {
        auto rng = std::mt19937_64{7};
        auto filter =
            RbParticleFilter{makeModel(), drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 5, rng)};
        auto const prior = filter.state();
        auto const rate = makeRobustRangeRate(outlier == 0 ? 0.7 : 30.0, beacons[0]);
        auto const result = filter.update(rate);
        ASSERT_TRUE(result);
        ASSERT_TRUE(result->accepted);
        for (Eigen::Index i = 0; i < 5; ++i)
        {
            Eigen::Vector2d const p = prior.particle(i);
            auto const expected = update(prior.conditional(i), rate, given<Position>(State{}, p));
            ASSERT_TRUE(expected) << i;
            ASSERT_EQ(expected->branches.size(), 2u);
            std::size_t const best = expected->branches[1].logWeight > expected->branches[0].logWeight ? 1 : 0;
            EXPECT_EQ(best, outlier) << i;
            EXPECT_NEAR(result->logLikelihoods()(i), expected->logLikelihood(), 1e-12) << i;
            EXPECT_NEAR(result->nis()(i), expected->branches[best].nis(), 1e-12) << i;
        }
    }
}

// A range-rate update with per-particle covariances gives each particle the Kalman update of its
// Gaussian given its position, with the matching log-likelihood and NIS, multiplies its weight by
// the likelihood, and returns the log-evidence.
TEST(RbParticleFilter, AFixWeighsEachParticleByItsLikelihood)
{
    auto rng = std::mt19937_64{6};
    auto filter =
        RbParticleFilter{makeModel(), drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 5, rng)};
    auto const prior = filter.state();
    auto const rate = makeRangeRate(0.7, beacons[0]);
    auto const result = filter.update(rate);
    ASSERT_TRUE(result);
    ASSERT_TRUE(result->accepted);
    Eigen::ArrayXd logWeights = prior.logWeights();
    for (Eigen::Index i = 0; i < 5; ++i)
    {
        Eigen::Vector2d const p = prior.particle(i);
        auto const expected = update(prior.conditional(i), rate, given<Position>(State{}, p));
        ASSERT_TRUE(expected) << i;
        EXPECT_NEAR(result->logLikelihoods()(i), expected->logLikelihood(), 1e-12) << i;
        EXPECT_NEAR(result->nis()(i), expected->branches[0].nis(), 1e-12) << i;
        EXPECT_TRUE(filter.state().conditional(i).mean().isApprox(expected->branches[0].posterior.mean(), 1e-12)) << i;
        EXPECT_TRUE(filter.state().conditional(i).covarianceLower().isApprox(
            expected->branches[0].posterior.covarianceLower(),
            1e-12
        )) << i;
        EXPECT_EQ(filter.state().particle(i), prior.particle(i));
        logWeights(i) += expected->logLikelihood();
    }
    double const evidence = std::log(logWeights.exp().sum());
    EXPECT_NEAR(result->logLikelihood(), evidence, 1e-12);
    EXPECT_TRUE(filter.state().logWeights().isApprox(logWeights - evidence, 1e-12));
}

namespace
{

template <typename Covariance>
void
checkLikelihoodOverTheParticles()
{
    auto rng = std::mt19937_64{7};
    auto filter = RbParticleFilter{makeModel(), drawParticleGaussian<Position, Covariance>(makeInitial(), 20, rng)};
    filter.propagate(1.0, rng);
    auto const prior = filter.state();
    auto const z = Eigen::Vector2d{0.5, -0.5};
    auto const fix = makeLaplaceFix(z);
    auto const result = filter.update(fix);
    ASSERT_TRUE(result);
    ASSERT_TRUE(result->accepted);
    EXPECT_EQ(result->innovationSize(), 0);
    EXPECT_TRUE(result->nis().isNaN().all());
    Eigen::ArrayXd logWeights = prior.logWeights();
    for (Eigen::Index i = 0; i < prior.size(); ++i)
    {
        Eigen::Vector2d const p = prior.particle(i);
        EXPECT_EQ(result->logLikelihoods()(i), laplaceLogLikelihood(z, p)) << i;
        EXPECT_EQ(filter.state().particle(i), prior.particle(i)) << i;
        EXPECT_EQ(filter.state().conditional(i).mean(), prior.conditional(i).mean()) << i;
        EXPECT_EQ(filter.state().conditional(i).covarianceLower(), prior.conditional(i).covarianceLower()) << i;
        logWeights(i) += laplaceLogLikelihood(z, p);
    }
    double const evidence = std::log(logWeights.exp().sum());
    EXPECT_NEAR(result->logLikelihood(), evidence, 1e-12);
    EXPECT_TRUE(filter.state().logWeights().isApprox(logWeights - evidence, 1e-12));
}

}  // namespace

// A likelihood over the sampled block alone multiplies each particle's weight by the likelihood at
// the particle and leaves every particle and its Gaussian exactly as they were, with NIS NaN and
// no innovation, under both covariance forms ([likelihood-measurements]).
TEST(RbParticleFilter, ALikelihoodOverTheParticlesLeavesTheRest)
{
    checkLikelihoodOverTheParticles<SharedCovariance>();
    checkLikelihoodOverTheParticles<PerPointCovariance>();
}

// With a linear measurement, SharedCovariance and PerPointCovariance filters driven by the same
// seed agree on every particle, weight, conditional mean, and covariance over five steps.
TEST(RbParticleFilter, SharedCovarianceMatchesPerParticleOnALinearProblem)
{
    auto sharedRng = std::mt19937_64{7};
    auto perRng = std::mt19937_64{7};
    auto shared = RbParticleFilter{makeModel(), drawParticleGaussian<Position>(makeInitial(), 50, sharedRng)};
    auto per =
        RbParticleFilter{makeModel(), drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 50, perRng)};
    Vector4 truth = makeInitial().mean();
    for (int step = 1; step <= 5; ++step)
    {
        truth = transitionMatrix() * truth;
        shared.propagate(timeStep, sharedRng);
        per.propagate(timeStep, perRng);
        Eigen::Vector2d const z = truth.head<2>() + Eigen::Vector2d{0.3, -0.2};
        auto const a = shared.update(makeFix(z));
        auto const b = per.update(makeFix(z));
        ASSERT_TRUE(a && b);
        EXPECT_NEAR(a->logLikelihood(), b->logLikelihood(), 1e-9);
    }
    for (Eigen::Index i = 0; i < 50; ++i)
    {
        EXPECT_TRUE(shared.state().particle(i).isApprox(per.state().particle(i), 1e-9)) << i;
        EXPECT_NEAR(shared.state().logWeight(i), per.state().logWeight(i), 1e-9) << i;
        EXPECT_TRUE(shared.state().conditional(i).mean().isApprox(per.state().conditional(i).mean(), 1e-9)) << i;
        EXPECT_TRUE(shared.state().sharedCovariance().isApprox(per.state().conditional(i).covarianceLower(), 1e-9))
            << i;
    }
}

// Resampling a ParticleGaussian through WhenEss copies each ancestor's particle and its Gaussian
// together and equalizes the weights.
TEST(ParticleGaussian, ResampleCarriesEachParticlesGaussian)
{
    auto rng = std::mt19937_64{8};
    auto filter =
        RbParticleFilter{makeModel(), drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 200, rng)};
    ASSERT_TRUE(filter.update(makeRangeRate(0.7, beacons[1])));
    auto const before = filter.state();
    auto const resampling = upkeep::whenEss(std::less{}, 0.99, upkeep::resample(rng));
    ASSERT_TRUE(resampling(filter.state()).value());
    auto const ancestors = filter.state().particles().ancestors();
    ASSERT_EQ(ancestors.size(), 200u);
    for (Eigen::Index i = 0; i < 200; ++i)
    {
        Eigen::Index const a = ancestors[std::size_t(i)];
        EXPECT_EQ(filter.state().particle(i), before.particle(a));
        EXPECT_EQ(filter.state().conditional(i).mean(), before.conditional(a).mean());
        EXPECT_EQ(filter.state().conditional(i).covarianceLower(), before.conditional(a).covarianceLower());
        EXPECT_NEAR(filter.state().logWeight(i), -std::log(200.0), 1e-12);
    }
}

// Roughen jitters the particles and leaves their Gaussians and weights alone.
TEST(ParticleGaussian, RoughenMovesTheParticlesAndKeepsTheirGaussians)
{
    auto rng = std::mt19937_64{9};
    auto state = drawParticleGaussian<Position>(makeInitial(), 100, rng);
    auto const before = state;
    ASSERT_TRUE(upkeep::roughen(rng, 0.5)(state).value());
    EXPECT_NE(state.particle(0), before.particle(0));
    EXPECT_EQ(state.conditional(0).mean(), before.conditional(0).mean());
    EXPECT_TRUE((state.logWeights() == before.logWeights()).all());
}

// Under a Gate, particles whose innovation fails get log-likelihood and log-weight minus infinity
// while the rest are updated, the same as under the gate given its threshold for the fix's two
// coordinates, which the filter computes once for every particle; and a fix no particle can explain
// is rejected and changes nothing.
TEST(RbParticleFilter, AGateZeroesTheParticlesAMeasurementContradicts)
{
    auto rng = std::mt19937_64{10};
    auto filter =
        RbParticleFilter{makeModel(), drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 400, rng)};
    auto byThreshold = filter;
    // A fix 4 m off the prior mean: the particles near it pass the gate, the far ones don't.
    auto const result = filter.update(makeFix(Eigen::Vector2d{4, 0}), reductions::gate(0.99));
    ASSERT_TRUE(result);
    ASSERT_TRUE(result->accepted);
    auto const rejected = (result->logLikelihoods() == -std::numeric_limits<double>::infinity()).count();
    EXPECT_GT(rejected, 0);
    EXPECT_LT(rejected, 400);
    EXPECT_EQ((filter.state().logWeights() == -std::numeric_limits<double>::infinity()).count(), rejected);
    auto const thresholded = byThreshold.update(
        makeFix(Eigen::Vector2d{4, 0}),
        reductions::gate(Emrys::NisThreshold{Emrys::chiSquaredQuantile<double>(0.99, 2)})
    );
    ASSERT_TRUE(thresholded);
    EXPECT_TRUE((thresholded->logLikelihoods() == result->logLikelihoods()).all());
    EXPECT_TRUE((byThreshold.state().logWeights() == filter.state().logWeights()).all());

    // A fix no particle can explain is rejected and changes nothing.
    auto const before = filter.state();
    auto const far = filter.update(makeFix(Eigen::Vector2d{1000, 0}), reductions::gate(0.99));
    ASSERT_TRUE(far);
    EXPECT_FALSE(far->accepted);
    EXPECT_TRUE((filter.state().logWeights() == before.logWeights()).all());
    EXPECT_EQ(filter.state().conditional(3).mean(), before.conditional(3).mean());
}

namespace
{

// An accurate velocity fix, which a particle filter sees only through its velocity samples.
auto
makeVelocityFix(Eigen::Vector2d const & z)
{
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Velocity>(Eigen::Matrix2d::Identity())),
            additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), 0.01 * Eigen::Matrix2d::Identity()})
        ),
        z
    );
}

// How far a resampling filter strays from the Kalman filter over a constant-velocity run with
// position fixes, and with velocity fixes if `velocity`, where the Kalman filter is exact: the
// worst error of any mean, in standard deviations, of any covariance entry, relative to the
// standard deviations, and of the log-likelihood. The fixes are fixed offsets from the truth, so
// only the particles are random.
struct LinearRun
{
    double mean = 0;
    double cov = 0;
    double logLikelihood = 0;
};

// The update a filter returned, taken out of its std::expected where it has one: the
// Rao-Blackwellized filter's Gaussian updates can fail, and a particle filter's update cannot.
template <typename Update>
auto
updateValue(Update const & update)
{
    if constexpr (requires { update.has_value(); })
    {
        return update.value();
    }
    else
    {
        return update;
    }
}

template <typename Filter, typename Moments>
LinearRun
runLinear(Filter & filter, Moments const & moments, bool velocity, std::mt19937_64 & rng)
{
    auto kalman = KalmanFilter{makeModel(), makeInitial()};
    auto const resampling = upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng));
    Vector4 truth = makeInitial().mean();
    auto run = LinearRun{};
    for (int step = 1; step <= 8; ++step)
    {
        truth = transitionMatrix() * truth;
        Eigen::Vector2d const z = truth.head<2>() + 0.8 * Eigen::Vector2d{std::cos(2.4 * step), std::sin(2.4 * step)};
        Eigen::Vector2d const w = truth.tail<2>() + 0.1 * Eigen::Vector2d{std::sin(1.7 * step), std::cos(1.7 * step)};
        kalman.propagate(timeStep);
        filter.propagate(timeStep, rng);
        double exact = kalman.update(makeFix(z)).value().logLikelihood();
        auto const fixed = updateValue(filter.update(makeFix(z)));
        EXPECT_TRUE(fixed.accepted);
        double sampled = fixed.logLikelihood();
        if (velocity)
        {
            exact += kalman.update(makeVelocityFix(w)).value().logLikelihood();
            sampled += updateValue(filter.update(makeVelocityFix(w))).logLikelihood();
        }
        run.logLikelihood = std::max(run.logLikelihood, std::abs(sampled - exact));
        auto const estimate = moments(filter.state());
        auto const & mean = kalman.state().mean();
        auto const & cov = kalman.state().covarianceLower();
        for (Eigen::Index i = 0; i < 4; ++i)
        {
            run.mean = std::max(run.mean, std::abs(estimate.mean()(i) - mean(i)) / std::sqrt(cov(i, i)));
            for (Eigen::Index j = 0; j < 4; ++j)
            {
                run.cov = std::max(
                    run.cov,
                    std::abs(estimate.covarianceLower()(i, j) - cov(i, j)) / std::sqrt(cov(i, i) * cov(j, j))
                );
            }
        }
        EXPECT_TRUE(resampling(filter.state()).has_value());
    }
    return run;
}

LinearRun
runRb(unsigned seed, Eigen::Index count, bool velocity)
{
    auto rng = std::mt19937_64{seed};
    auto filter = RbParticleFilter{makeModel(), drawParticleGaussian<Position>(makeInitial(), count, rng)};
    return runLinear(
        filter,
        [](auto const & state) {
            return state.toDensity()->collapsed().moments();
        },
        velocity,
        rng
    );
}

LinearRun
runPlain(unsigned seed, Eigen::Index count, bool velocity)
{
    auto rng = std::mt19937_64{seed};
    auto const initial = makeInitial();
    auto filter = ParticleFilter{
        makeModel(),
        ParticleSet<State>{State{}, Emrys::drawSamples(initial.toDensity().value(), count, rng)}
    };
    return runLinear(
        filter,
        [](auto const & state) {
            return state.moments().value();
        },
        velocity,
        rng
    );
}

}  // namespace

// Over eight steps with 5,000 particles and resampling, the worst errors against the exact Kalman
// filter in mean, covariance, and log-likelihood stay under 0.25, about twice the worst seen over
// 30 seeds; they shrink as one over root n, so there is no bias.
TEST(RbParticleFilter, MatchesTheKalmanFilterOnALinearProblem)
{
    // Errors carry over between steps through resampling, so the bounds are about twice the worst
    // seen over 30 seeds (0.13 in the mean), not a single step's standard error. They shrink as one
    // over the square root of the number of particles: no bias.
    LinearRun const run = runRb(19, 5000, false);
    EXPECT_LT(run.mean, 0.25);
    EXPECT_LT(run.cov, 0.25);
    EXPECT_LT(run.logLikelihood, 0.25);
}

// With accurate velocity fixes, summed over 30 seeds of 500 particles, the Rao-Blackwellized
// filter's mean and log-likelihood errors are under 0.7 of a plain particle filter's, whose weights
// collapse onto the few particles with agreeing velocities.
TEST(RbParticleFilter, StraysLessThanAParticleFilterWhenTheGaussianPartIsMeasured)
{
    // With accurate velocity fixes, a particle filter's weights collapse onto the few particles
    // whose velocities agree, while the Rao-Blackwellized filter updates each velocity exactly.
    // Over 30 seeds with 500 particles its errors are about half the particle filter's in the
    // means and under half in the log-likelihood, with each of two standard libraries; single
    // seeds vary, so the sums are compared. With position fixes alone, which only the particles
    // see, the two are about even.
    auto rb = LinearRun{};
    auto plain = LinearRun{};
    for (unsigned seed = 1; seed <= 30; ++seed)
    {
        LinearRun const a = runRb(seed, 500, true);
        LinearRun const b = runPlain(seed, 500, true);
        rb.mean += a.mean;
        rb.logLikelihood += a.logLikelihood;
        plain.mean += b.mean;
        plain.logLikelihood += b.logLikelihood;
    }
    EXPECT_LT(rb.mean, 0.7 * plain.mean) << plain.mean;
    EXPECT_LT(rb.logLikelihood, 0.7 * plain.logLikelihood) << plain.logLikelihood;
}

// Seen only through ranges to three beacons over 30 steps, the filter localizes the position within
// 1.5 units and learns the velocity through the particles' motion, its standard deviation falling
// from 2 to under 0.5 with the error within three of them, and the position consistent with its
// covariance.
TEST(RbParticleFilter, LearnsAVelocityFromRanges)
{
    // A target moving at constant velocity, seen only through ranges to three beacons, which say
    // nothing about the velocity. The velocity is learned through the particles' motion.
    auto rng = std::mt19937_64{11};
    auto normal = std::normal_distribution<double>{};
    auto truth = Vector4{5, -3, 1.5, -0.8};
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 25, 25, 4, 4;
    auto filter = RbParticleFilter{
        makeModel(),
        drawParticleGaussian<Position>(GaussianParams<State>{State{}, Vector4::Zero(), cov}, 500, rng)
    };
    auto const resampling = upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng));
    for (int step = 1; step <= 30; ++step)
    {
        truth = transitionMatrix() * truth;
        filter.propagate(timeStep, rng);
        for (auto const & beacon : beacons)
        {
            double const z = (truth.head<2>() - beacon).norm() + 0.5 * normal(rng);
            ASSERT_TRUE(filter.update(makeRange(z, beacon)).value().accepted);
        }
        ASSERT_TRUE(resampling(filter.state()).has_value());
    }
    // The velocity's standard deviation falls from 2 m/s to about 0.33, and over 20 seeds its error
    // stays within 2.5 of them, with the position within 1 m.
    auto const estimate = filter.state().toDensity()->collapsed();
    Eigen::Matrix2d const velocityCov = estimate.covarianceLower().bottomRightCorner<2, 2>();
    EXPECT_LT((estimate.mean().head<2>() - truth.head<2>()).norm(), 1.5) << estimate.mean().transpose();
    EXPECT_LT(std::sqrt(velocityCov(0, 0)), 0.5);
    EXPECT_LT(std::sqrt(velocityCov(1, 1)), 0.5);
    EXPECT_LT((estimate.mean().tail<2>() - truth.tail<2>()).norm(), 3 * std::sqrt(velocityCov.trace()))
        << estimate.mean().transpose();
    // The position is consistent with its covariance: its squared Mahalanobis error is under the
    // 99.9% chi-squared quantile of two degrees of freedom. Over seeds 1 to 30 it averages 1.7,
    // against the 2 it should, and is at most 7.8; this seed's is 2.5.
    Eigen::Matrix2d const positionCov =
        estimate.covarianceLower().topLeftCorner<2, 2>().selfadjointView<Eigen::Lower>();
    Eigen::Vector2d const positionError = estimate.mean().head<2>() - truth.head<2>();
    EXPECT_LT(positionError.dot(positionCov.ldlt().solve(positionError)), 13.8) << positionError.transpose();
}

// A Rao-Blackwellized particle filter prints its name, with its state nested under it; the state
// prints the particle count and effective sample size on its first line, then the lines the
// collapsed Gaussian prints under its own first line.
TEST(RbParticleFilter, PrintsItsNameAndItsStateCollapsed)
{
    auto rng = std::mt19937_64{2};
    auto const filter = RbParticleFilter{makeModel(), drawParticleGaussian<Position>(makeInitial(), 100, rng)};
    std::string const text = printed(filter);
    EXPECT_EQ(text.substr(0, text.find('\n')), "Rao-Blackwellized particle filter");
    std::string const state = printed(filter.state());
    EXPECT_EQ(
        state.substr(0, state.find('\n')),
        "Rao-Blackwellized particle set of 100 particles of dimension 4, effective sample size 100"
    );
    EXPECT_EQ(afterFirstLine(state), afterFirstLine(printed(filter.state().toDensity()->collapsed())));
}
