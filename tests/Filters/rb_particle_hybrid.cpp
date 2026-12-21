// RbParticleFilter with a hybrid per particle ([rb-particle-filter], [switching-models], [imm]): hybrid particles match
// an IMM filter per particle, hybrid particles of one dynamics match the filter of one Gaussian, a ParticleGaussian
// holds a hybrid per particle, and a hybrid propagation without a density leaves the state.

#include "Filters/rb_particle_problem.h"

using namespace EmrysTest::RbParticle;

// Hybrid particles: under a switching model, each particle holds a hybrid over the rest and is an
// IMM filter given its value [rb-particle-filter], [imm].

namespace
{

struct Steady
{};

struct Maneuvering
{};

// The target holds its velocity or maneuvers, and leaves either at the rate 0.1 per unit of time.
struct Mode : Emrys::Named<Steady, Maneuvering>
{};

using Rest = ParticleGaussianParams<State, Position>::RestSpace;

auto
makeChain()
{
    return ContinuousTimeMarkovChain<Mode>::persistent(0.1);
}

// The modes differ in their process noise, which moves the position, so a particle's draw of its
// position tells them apart.
auto
makeMotion()
{
    return Emrys::byMode<Mode>(
        Emrys::when<Steady>(ConstantVelocity<Position, Velocity>{0.01}),
        Emrys::when<Maneuvering>(ConstantVelocity<Position, Velocity>{2.0})
    );
}

auto
makeSwitching()
{
    return Emrys::SwitchingModel{makeChain(), makeMotion()};
}

// The modes start with different velocities, so the mixing moves each.
Emrys::HybridGaussianParams<Rest, Mode>
initialHybrid()
{
    auto hybrid = Emrys::HybridGaussianParams<Rest, Mode>{
        Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Vector2d{0.7, 0.3}),
        GaussianParams<Rest>{Rest{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}}
    };
    hybrid.setConditional(
        1,
        GaussianParams<Rest>{Rest{}, Eigen::Vector2d{-0.5, 1.5}, 3.0 * Eigen::Matrix2d::Identity()}
    );
    return hybrid;
}

// Six particles spread over the beacons' field.
Eigen::Matrix<double, 2, 6>
particlePositions()
{
    return Eigen::Matrix<double, 2, 6>{{-3, 0, 2, 5, -1, 4}, {1, -2, 0, 3, 4, -4}};
}

auto
makeHybridState()
{
    return Emrys::particleGaussian<Position>(State{}, ParticleSet<Position>{particlePositions()}, initialHybrid());
}

// The particle's position, measured with almost no noise: an IMM over the whole state given it.
auto
makeExactFix(Eigen::Vector2d const & z)
{
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
            additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), 1e-12 * Eigen::Matrix2d::Identity()})
        ),
        z
    );
}

// A range rate clear of obstruction, or biased by 0.5 with variance 0.25: one noise %Gaussian per
// value of Mode, the noise by that mode axis.
auto
biasedNoise()
{
    return additiveNoise(
        Emrys::byMode<Mode>(
            Emrys::when<Steady>(GaussianParams<Linear<1>>{Vector1::Zero(), Vector1{0.01}}),
            Emrys::when<Maneuvering>(GaussianParams<Linear<1>>{Vector1{0.5}, Vector1{0.25}})
        )
    );
}

auto
makeBiasedRangeRate(double z, Eigen::Vector2d const & beacon)
{
    auto const rangeRate = Emrys::measurementModel(
        [beacon]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const d = (Emrys::block<Position>(inSpace, x) - beacon.cast<T>()).eval();
            return Eigen::Matrix<T, 1, 1>{
                d.dot(Emrys::block<Velocity>(inSpace, x)) / Eigen::numext::sqrt(T(d.squaredNorm()))
            };
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        biasedNoise()
    );
    return observe(methods::linearized(), rangeRate, Vector1{z});
}

// The range rate with the position known as p, a measurement of the rest alone; with the noise
// policy \a noise, the biased noise by mode or not.
template <typename NoisePolicy>
auto
makeRangeRateAt(double z, Eigen::Vector2d const & beacon, Eigen::Vector2d const & p, NoisePolicy noise)
{
    auto const rangeRate = Emrys::measurementModel(
        [u = ((p - beacon) / (p - beacon).norm())
                 .eval()]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 1, 1>{u.cast<T>().dot(Emrys::block<Velocity>(inSpace, x))};
        },
        Emrys::reads(Emrys::path<Velocity>),
        std::move(noise)
    );
    return observe(methods::linearized(), rangeRate, Vector1{z});
}

// A hybrid over the whole state with the position known as p, almost exactly, and the rest as
// `hybrid` has it.
Emrys::HybridGaussianParams<State, Mode>
lifted(Eigen::Vector2d const & p, Emrys::HybridGaussianParams<Rest, Mode> const & hybrid)
{
    auto const whole = [&](Eigen::Index m) {
        Vector4 mean;
        mean << p, hybrid.conditional(m).mean();
        Matrix4 cov = Matrix4::Zero();
        cov.topLeftCorner<2, 2>() = 1e-12 * Eigen::Matrix2d::Identity();
        cov.bottomRightCorner<2, 2>() = hybrid.conditional(m).covarianceLower();
        return GaussianParams<State>{State{}, mean, cov};
    };
    auto result = Emrys::HybridGaussianParams<State, Mode>{hybrid.modes(), whole(0)};
    result.setConditional(1, whole(1));
    return result;
}

// The marginal of a hybrid over the whole state on the rest, mode by mode.
Emrys::HybridGaussianParams<Rest, Mode>
restOf(Emrys::HybridGaussianParams<State, Mode> const & hybrid)
{
    auto const rest = [&](Eigen::Index m) {
        auto const & component = hybrid.conditional(m);
        return GaussianParams<Rest>{
            Rest{},
            component.mean().tail<2>(),
            component.covarianceLower().bottomRightCorner<2, 2>()
        };
    };
    auto result = Emrys::HybridGaussianParams<Rest, Mode>{hybrid.modes(), rest(0)};
    result.setConditional(1, rest(1));
    return result;
}

// Whether two hybrids have the same normalized mode probabilities and the same Gaussian per mode.
template <typename Hybrid>
void
expectSameHybrid(Hybrid const & actual, Hybrid const & expected, double tolerance)
{
    auto const probabilities = [](auto const & hybrid) {
        Eigen::ArrayXd const logP = hybrid.modes().logWeights() - hybrid.modes().logTotalWeight().value();
        return Eigen::ArrayXd{logP.exp()};
    };
    EXPECT_LE((probabilities(actual) - probabilities(expected)).matrix().norm(), tolerance);
    for (Eigen::Index m = 0; m < actual.size(); ++m)
    {
        EXPECT_LE((actual.conditional(m).mean() - expected.conditional(m).mean()).norm(), tolerance) << m;
        EXPECT_LE(
            (actual.conditional(m).covarianceLower() - expected.conditional(m).covarianceLower()).norm(),
            tolerance
        ) << m;
    }
}

}  // namespace

// With a switching model, every particle holds a hybrid and is an IMM filter given its value. Over
// four steps, each particle's propagation matches an ImmFilter over the whole state, from the
// particle's position known and its hybrid, propagated and then given the drawn position almost
// exactly: the mixing, each mode's propagation, the conditioning on the draw, and the modes
// reweighted by the draw's density. Its weight is unchanged. Each update, alternately plain and by
// mode axis, matches an IMM update of the propagated hybrid with the particle's position built into
// the measurement, in its log-likelihood, NIS, and hybrid, and reweights the particles by it.
TEST(RbParticleFilter, HybridParticlesMatchAnImmFilterPerParticle)
{
    auto rng = std::mt19937_64{31};
    auto filter = RbParticleFilter{makeChain(), makeMotion(), makeHybridState()};
    static_assert(std::is_same_v<decltype(filter)::StateType::CovarianceType, PerPointCovariance>);
    static_assert(std::is_same_v<decltype(filter)::ConditionalType, Emrys::HybridGaussianParams<Rest, Mode>>);
    auto recursion = Emrys::ImmRecursion<Emrys::Gaussian<Rest>, decltype(makeSwitching())>{makeSwitching()};
    for (int k = 0; k < 4; ++k)
    {
        auto const before = filter.state();
        ASSERT_TRUE(filter.propagate(timeStep, rng));
        for (Eigen::Index i = 0; i < before.size(); ++i)
        {
            EXPECT_EQ(filter.state().logWeight(i), before.logWeight(i)) << i;
            auto imm = Emrys::ImmFilter{makeChain(), makeMotion(), lifted(before.particle(i), before.conditional(i))};
            imm.propagate(timeStep);
            auto const given = imm.update(makeExactFix(filter.state().particle(i)));
            ASSERT_TRUE(given && given->accepted) << i;
            expectSameHybrid(filter.state().conditional(i), restOf(imm.state()), 1e-7);
        }

        auto const propagated = filter.state();
        std::size_t const b = std::size_t(k) % beacons.size();
        double const z = 0.6 - 0.4 * k;
        bool const byAxis = k % 2 == 1;
        auto const result =
            byAxis ? filter.update(makeBiasedRangeRate(z, beacons[b])) : filter.update(makeRangeRate(z, beacons[b]));
        ASSERT_TRUE(result && result->accepted);
        EXPECT_EQ(result->innovationSize(), 1);
        Eigen::ArrayXd logWeights = propagated.logWeights();
        for (Eigen::Index i = 0; i < propagated.size(); ++i)
        {
            auto hybrid = propagated.conditional(i);
            auto const p = propagated.particle(i);
            auto const known = byAxis ? recursion.update(hybrid, makeRangeRateAt(z, beacons[b], p, biasedNoise()))
                                      : recursion.update(
                                            hybrid,
                                            makeRangeRateAt(
                                                z,
                                                beacons[b],
                                                p,
                                                additiveNoise(GaussianParams<Linear<1>>{Vector1::Zero(), Vector1{0.01}})
                                            )
                                        );
            ASSERT_TRUE(known) << i;
            EXPECT_NEAR(result->logLikelihoods()(i), known->logLikelihood(), 1e-9) << i;
            Eigen::Index mode = 0;
            hybrid.modes().logWeights().maxCoeff(&mode);
            EXPECT_NEAR(result->nis()(i), known->modes[std::size_t(mode)].branches[0].nis(), 1e-9) << i;
            expectSameHybrid(filter.state().conditional(i), hybrid, 1e-9);
            logWeights(i) += known->logLikelihood();
        }
        double const total = Emrys::logSumExp(logWeights);
        EXPECT_TRUE(filter.state().logWeights().isApprox((logWeights - total).matrix(), 1e-9));
    }
}

// Under a switching model whose modes share one model, with every mode starting from the same
// Gaussian, the modes never part: each step matches a filter of one Gaussian per particle from
// the same standard normals, in the particles, the weights, and each hybrid's collapse, and the
// modes move only by the chain. A switching model of fixed-step models [fixed-step-models] takes
// the same steps.
TEST(RbParticleFilter, HybridParticlesOfOneDynamicsMatchTheFilterOfOneGaussian)
{
    auto rng = std::mt19937_64{32};
    auto const initial = drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 30, rng);
    auto const chain = ContinuousTimeMarkovChain<Mode>::create(Eigen::Matrix2d{{0, 0.1}, {0.3, 0}}).value();
    auto const priorModes = Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Vector2d{0.6, 0.4});
    auto hybrids = std::vector<Emrys::HybridGaussianParams<Rest, Mode>>{};
    for (Eigen::Index i = 0; i < initial.size(); ++i)
    {
        hybrids.emplace_back(priorModes, initial.conditional(i));
    }
    auto const hybridState = ParticleGaussianParams<
        State,
        Position,
        PerPointCovariance,
        Emrys::SharedKernel,
        double,
        Emrys::DefaultAllocator,
        Emrys::HybridGaussian<Rest, Mode>>{State{}, initial.particles(), hybrids};
    auto hybrid = RbParticleFilter{chain, makeModel(), hybridState};
    auto fixed = RbParticleFilter{chain, Emrys::FixedStepModel{makeModel(), State{}, timeStep}, hybridState};
    auto plain = RbParticleFilter{makeModel(), initial};
    auto modes = priorModes;
    for (int k = 1; k <= 3; ++k)
    {
        auto plainRng = rng;
        auto fixedRng = rng;
        ASSERT_TRUE(hybrid.propagate(timeStep, rng));
        ASSERT_TRUE(fixed.propagate(fixedRng));
        plain.propagate(timeStep, plainRng);
        Eigen::Vector2d const z{0.5 * k, -0.3 * k};
        ASSERT_TRUE(hybrid.update(makeFix(z)));
        ASSERT_TRUE(fixed.update(makeFix(z)));
        ASSERT_TRUE(plain.update(makeFix(z)));
        modes = Emrys::propagate(modes, chain.transition(timeStep));
        Eigen::ArrayXd const expectedModes = (modes.logWeights() - modes.logTotalWeight().value()).exp();
        auto const expectMatches = [&](auto const & filter) {
            for (Eigen::Index i = 0; i < plain.state().size(); ++i)
            {
                auto const & cell = filter.state().conditional(i);
                EXPECT_TRUE(filter.state().particle(i).isApprox(plain.state().particle(i), 1e-9)) << i;
                EXPECT_NEAR(filter.state().logWeight(i), plain.state().logWeight(i), 1e-9) << i;
                auto const collapsed = cell.toDensity()->collapsed();
                EXPECT_TRUE(collapsed.mean().isApprox(plain.state().conditional(i).mean(), 1e-9)) << i;
                EXPECT_TRUE(collapsed.covarianceLower().isApprox(plain.state().conditional(i).covarianceLower(), 1e-9))
                    << i;
                Eigen::ArrayXd const p = (cell.modes().logWeights() - cell.modes().logTotalWeight().value()).exp();
                EXPECT_TRUE(p.isApprox(expectedModes, 1e-9)) << i;
            }
        };
        expectMatches(hybrid);
        expectMatches(fixed);
    }
}

// A state of hybrid particles sums its particles' modes in modes(), collapses each particle's
// hybrid in its density's collapse, carries each hybrid with its particle through resampling, and
// prints; a likelihood of the sampled block alone weighs the particles and leaves every hybrid.
TEST(ParticleGaussian, HoldsAHybridPerParticle)
{
    auto rng = std::mt19937_64{33};
    auto filter = RbParticleFilter{makeChain(), makeMotion(), makeHybridState()};
    ASSERT_TRUE(filter.propagate(timeStep, rng));
    ASSERT_TRUE(filter.update(makeRangeRate(0.4, beacons[0])));
    ASSERT_TRUE(filter.propagate(timeStep, rng));
    ASSERT_TRUE(filter.update(makeBiasedRangeRate(-0.2, beacons[1])));
    auto const & state = filter.state();

    Eigen::Array2d expectedModes = Eigen::Array2d::Zero();
    Eigen::Vector2d restMean = Eigen::Vector2d::Zero();
    for (Eigen::Index i = 0; i < state.size(); ++i)
    {
        auto const & hybrid = state.conditional(i);
        double const weight = std::exp(state.logWeight(i));
        expectedModes += weight * (hybrid.modes().logWeights() - hybrid.modes().logTotalWeight().value()).exp();
        restMean += weight * hybrid.toDensity()->collapsed().mean();
    }
    auto const modes = state.modes();
    EXPECT_TRUE((modes.logWeights() - modes.logTotalWeight().value()).exp().isApprox(expectedModes, 1e-12));
    EXPECT_NEAR(expectedModes.sum(), 1.0, 1e-12);
    auto const collapsed = state.toDensity()->collapsed();
    EXPECT_TRUE(collapsed.mean().tail<2>().isApprox(restMean, 1e-12));
    EXPECT_FALSE(printed(state).empty());

    auto resampled = state;
    ASSERT_TRUE(resampled.resample(rng));
    for (Eigen::Index j = 0; j < resampled.size(); ++j)
    {
        Eigen::Index const ancestor = resampled.particles().ancestors()[std::size_t(j)];
        EXPECT_EQ(resampled.particle(j), state.particle(ancestor)) << j;
        expectSameHybrid(resampled.conditional(j), state.conditional(ancestor), 0.0);
    }

    auto const before = filter.state();
    auto const weighed = filter.update(makeLaplaceFix(Eigen::Vector2d{1, 0}));
    ASSERT_TRUE(weighed && weighed->accepted);
    for (Eigen::Index i = 0; i < before.size(); ++i)
    {
        expectSameHybrid(filter.state().conditional(i), before.conditional(i), 0.0);
    }
}

// A mode whose propagation gives the position a covariance that isn't positive definite has no
// density for the draw to be weighed by, so propagate() returns NotPositiveDefinite and leaves the
// particles and their hybrids as they were. Here the second mode has no process noise and starts
// with its velocity known, and the chain that never moves keeps it from mixing with the first.
TEST(RbParticleFilter, AHybridPropagationWithoutADensityLeavesTheState)
{
    auto rng = std::mt19937_64{34};
    auto prior = initialHybrid();
    prior.setConditional(1, GaussianParams<Rest>{Rest{}, Eigen::Vector2d{1, 0}, Eigen::Matrix2d::Zero()});
    auto filter = RbParticleFilter{
        ContinuousTimeMarkovChain<Mode>{},
        Emrys::byMode<Mode>(
            Emrys::when<Steady>(ConstantVelocity<Position, Velocity>{0.01}),
            Emrys::when<Maneuvering>(ConstantVelocity<Position, Velocity>{0.0})
        ),
        Emrys::particleGaussian<Position>(State{}, ParticleSet<Position>{particlePositions()}, prior)
    };
    auto const before = filter.state();
    auto const moved = filter.propagate(timeStep, rng);
    ASSERT_FALSE(moved);
    EXPECT_EQ(moved.error(), Emrys::NumericError::NotPositiveDefinite);
    EXPECT_EQ(filter.state().particles().states(), before.particles().states());
    for (Eigen::Index i = 0; i < before.size(); ++i)
    {
        expectSameHybrid(filter.state().conditional(i), before.conditional(i), 0.0);
    }
}
