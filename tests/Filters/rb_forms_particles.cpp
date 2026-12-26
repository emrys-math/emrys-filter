// RbParticleFilter over the square-root and U-D forms ([rb-particle-filter], [gaussian-forms]): from the same seed, a
// filter whose particles hold factors draws the particles, weights, and Gaussians of the filter whose particles hold
// covariances, to rounding, with a shared covariance and with one per particle: drawn from a joint, propagated by every
// kind of method, over a time step, a fixed step whose transition is cached, and several, with an uncertain input, and
// updated by any method, with a gate, with a considered block, and by a likelihood alone. A propagation of factors
// returns whether it succeeded, and one that fails leaves the state as it was. Headers under test:
// Filters/RbParticleFilter.h, Filters/RbForms.h, Filters/RbUpdate.h, Distributions/ParticleGaussian.h.

#include "Filters/rb_forms_problem.h"

using namespace EmrysTest::RbForms;

namespace
{

template <typename Covariance, typename Convert>
auto
makeParticles(std::mt19937_64 & rng, Index count = 30)
{
    return drawParticleGaussian<Place, Covariance>(Convert{}(makePrior()), count, rng);
}

// Runs the filters that hold covariances and factors side by side over four propagations and updates from the same
// seed, each made by `make(state)` from its particles, propagated by `move(filter, rng)`, and updated by `fix(filter,
// z)`.
template <typename Covariance, typename Convert, typename Make, typename Move, typename Fix>
void
expectSameRun(std::string const & name, Make const & make, Move const & move, Fix const & fix)
{
    auto rng = std::mt19937_64{21};
    auto expectedRng = std::mt19937_64{21};
    auto filter = make(makeParticles<Covariance, Convert>(rng));
    auto expected = make(makeParticles<Covariance, AsCovariance>(expectedRng));
    expectSameState(filter.state(), expected.state(), name + ", drawn");
    for (double const z : {3.4, 3.1, 3.9, 4.2})
    {
        ASSERT_TRUE(succeeds([&] {
            return move(filter, rng);
        })) << name;
        ASSERT_TRUE(succeeds([&] {
            return move(expected, expectedRng);
        })) << name;
        expectSameState(filter.state(), expected.state(), name + ", propagated");
        expectSameUpdate(fix(filter, z), fix(expected, z), name);
        expectSameState(filter.state(), expected.state(), name + ", updated");
    }
}

// expectSameRun() for both forms of factors and both covariance forms.
template <typename Make, typename Move, typename Fix>
void
expectEveryFormRuns(Make const & make, Move const & move, Fix const & fix)
{
    expectSameRun<SharedCovariance, AsRoot>("shared roots", make, move, fix);
    expectSameRun<PerPointCovariance, AsRoot>("roots per particle", make, move, fix);
    expectSameRun<SharedCovariance, AsUd>("shared U-D factors", make, move, fix);
    expectSameRun<PerPointCovariance, AsUd>("U-D factors per particle", make, move, fix);
}

auto const overStep = [](auto & filter, auto & rng) {
    return filter.propagate(timeStep, rng);
};

auto const byRange = [](auto & filter, double z) {
    return filter.update(makeRange(z));
};

auto
withMethod(auto method)
{
    return [method](auto state) {
        return RbParticleFilter{makeModel(), std::move(state), method};
    };
}

}  // namespace

// The form of the joint is the form of the particles' Gaussians, of the state, and of the filter; and a propagation of
// factors says whether it succeeded, while one of covariances, which cannot fail, returns nothing.
TEST(RbFormsParticles, TheStateNamesTheForm)
{
    auto rng = std::mt19937_64{1};
    auto roots = RbParticleFilter{makeModel(), makeParticles<PerPointCovariance, AsRoot>(rng)};
    auto factors = RbParticleFilter{makeModel(), makeParticles<SharedCovariance, AsUd>(rng)};
    auto covariances = RbParticleFilter{makeModel(), makeParticles<SharedCovariance, AsCovariance>(rng)};
    static_assert(std::is_same_v<decltype(roots)::ConditionalType, Emrys::SqrtGaussianParams<Rest>>);
    static_assert(std::is_same_v<decltype(factors)::ConditionalType, Emrys::UdGaussianParams<Rest>>);
    using Fallible = std::expected<void, NumericError>;
    static_assert(std::is_same_v<decltype(roots.propagate(1.0, rng)), Fallible>);
    static_assert(std::is_same_v<decltype(factors.propagate(1.0, rng)), Fallible>);
    static_assert(std::is_void_v<decltype(covariances.propagate(1.0, rng))>);
    EXPECT_EQ(roots.state().size(), 30);
    EXPECT_EQ(factors.state().size(), 30);
}

TEST(RbFormsParticles, ALinearizedFilterMatchesTheCovarianceForm)
{
    expectEveryFormRuns(withMethod(methods::linearized()), overStep, byRange);
}

// The process model is affine, so the sigma points' axes, which differ between the forms, don't change the moments; and
// the same holds of the update, whose function is affine in the rest.
TEST(RbFormsParticles, AnUnscentedFilterMatchesTheCovarianceForm)
{
    expectEveryFormRuns(withMethod(methods::unscented()), overStep, [](auto & filter, double z) {
        return filter.update(makeRange(z, methods::unscented()));
    });
}

TEST(RbFormsParticles, ASecondOrderFilterMatchesTheCovarianceForm)
{
    expectEveryFormRuns(withMethod(methods::secondOrder()), overStep, [](auto & filter, double z) {
        return filter.update(makeRange(z, methods::secondOrder()));
    });
}

// A fixed-step model's transition is cached, so each particle's factors are propagated through its columns for the
// rest.
TEST(RbFormsParticles, AFixedStepFilterMatchesTheCovarianceForm)
{
    auto const make = [](auto state) {
        return RbParticleFilter{Emrys::fixedStep(makeModel(), timeStep), std::move(state)};
    };
    expectEveryFormRuns(
        make,
        [](auto & filter, auto & rng) {
            return filter.propagate(rng);
        },
        byRange
    );
    expectSameRun<PerPointCovariance, AsRoot>(
        "three steps",
        make,
        [](auto & filter, auto & rng) {
            return filter.propagate(rng, Emrys::Steps{3});
        },
        byRange
    );
}

// The overloads that take an execution policy, here Sequential, run the same steps.
TEST(RbFormsParticles, ThePolicyOverloadsMatchTheCovarianceForm)
{
    expectEveryFormRuns(
        withMethod(methods::linearized()),
        [](auto & filter, auto & rng) {
            return filter.propagate(Emrys::execution::sequential, timeStep, rng);
        },
        [](auto & filter, double z) {
            return filter.update(Emrys::execution::sequential, makeRange(z));
        }
    );
}

// With a gate that some particles fail, those keep their Gaussians and lose their weight, in every form; and a
// considered block keeps its mean and variance.
TEST(RbFormsParticles, AGateAndAConsideredBlockMatchTheCovarianceForm)
{
    auto const gated = [](auto & filter, double z) {
        return filter.update(makeRange(z), reductions::gate(0.9));
    };
    expectSameRun<PerPointCovariance, AsRoot>("gated roots", withMethod(methods::linearized()), overStep, gated);
    expectSameRun<PerPointCovariance, AsUd>("gated U-D factors", withMethod(methods::linearized()), overStep, gated);
    expectEveryFormRuns(withMethod(methods::linearized()), overStep, [](auto & filter, double z) {
        return filter.update(makeRange(z, methods::linearized(), 0.3, Emrys::consider(Emrys::path<Bias>)));
    });
}

// A likelihood of the place alone weighs the particles and leaves what they hold.
TEST(RbFormsParticles, ALikelihoodLeavesTheFactors)
{
    auto rng = std::mt19937_64{4};
    auto filter = RbParticleFilter{makeModel(), makeParticles<PerPointCovariance, AsRoot>(rng)};
    auto const before = filter.state();
    auto const fix = observe(
        Emrys::measurementModel(
            Emrys::reads(Emrys::path<Place>),
            Emrys::logLikelihood([](auto const & inSpace, auto const & x, auto const & observed) {
                return -std::abs(observed(0) - Emrys::block<Place>(inSpace, x)(0));
            })
        ),
        Vector1{0.8}
    );
    ASSERT_TRUE(filter.update(fix));
    for (Index i = 0; i < before.size(); ++i)
    {
        EXPECT_EQ(filter.state().conditional(i).root(), before.conditional(i).root()) << i;
        EXPECT_NEAR(
            filter.state().logWeight(i) - filter.state().logWeight(0),
            std::abs(0.8 - before.particle(0)(0)) - std::abs(0.8 - before.particle(i)(0)),
            1e-12
        ) << i;
    }
}

// A rest known exactly, moved without process noise, has a covariance of zero, which an unscented step with a negative
// center weight subtracts from and cannot factor: propagate() returns the error, over a step and over several, and
// leaves the particles and their Gaussians as they were.
TEST(RbFormsParticles, APropagationThatFailsLeavesTheState)
{
    auto const check = [](auto covariance) {
        auto const known = Emrys::SqrtGaussianParams<Rest>{Rest{}, Eigen::Vector2d{0.6, -0.2}, Eigen::Matrix2d::Zero()};
        Eigen::Matrix<double, 1, 3> const places{{0.0, 1.0, 2.0}};
        auto const still = Emrys::blockwise(ConstantVelocity<Place, Rate>{0.0}, RandomWalk<Bias>{0.0});
        auto const state =
            Emrys::particleGaussian<Place>(State{}, Emrys::ParticleSet<Place>{places}, known, covariance);
        auto rng = std::mt19937_64{5};
        auto filter = RbParticleFilter{still, state, methods::unscented<0.5, 0.0>()};
        auto const moved = filter.propagate(1.0, rng);
        ASSERT_FALSE(moved);
        EXPECT_EQ(moved.error(), NumericError::NotPositiveDefinite);
        auto fixed = RbParticleFilter{Emrys::fixedStep(still, 1.0, methods::unscented<0.5, 0.0>()), state};
        EXPECT_FALSE(fixed.propagate(rng, Emrys::Steps{2}));
        for (Index i = 0; i < 3; ++i)
        {
            EXPECT_EQ(filter.state().particle(i)(0), places(i)) << i;
            EXPECT_EQ(filter.state().conditional(i).mean(), known.mean()) << i;
            EXPECT_EQ(filter.state().conditional(i).root(), known.root()) << i;
            EXPECT_EQ(fixed.state().particle(i)(0), places(i)) << i;
        }
    };
    check(SharedCovariance{});
    check(PerPointCovariance{});
}
