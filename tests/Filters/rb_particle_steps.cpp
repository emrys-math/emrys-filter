// RbParticleFilter's steps with the measurement in hand ([particle-steps], [rb-particle-filter]): on a fix
// affine in the state, a guided step weighs each particle by the look-ahead likelihood of its propagation,
// whatever its draw, under both covariance forms, which agree, and over a run it matches the Kalman
// filter, with an auxiliary step and its held resampling, and with a Metropolis move after each step,
// which then takes every proposal. Under a fix far more precise than the propagation, the guided step
// keeps many times the effective sample size of propagate() and update(), and so it does under a
// switching model, where with modes that move alike it again weighs by the look-ahead. A step by a
// likelihood alone is propagate() and update(); an auxiliary step without upkeep is a step; a noiseless
// fix is an error that leaves the filter as it was. Headers under test: Filters/RbParticleFilter.h.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <random>

using Emrys::additiveNoise;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::drawParticleGaussian;
using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::PerPointCovariance;
using Emrys::RbParticleFilter;
using Emrys::SharedCovariance;

namespace methods = Emrys::methods;
namespace upkeep = Emrys::upkeep;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

using State = Composite<Position, Velocity>;
using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

constexpr double accelDensity = 0.1;
constexpr double timeStep = 1.0;

auto
makeModel()
{
    return ConstantVelocity<Position, Velocity>{accelDensity};
}

// Position and velocity correlated, so the velocity given a position depends on it.
GaussianParams<State>
makeInitial()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 4.0, 4.0, 1.0, 1.0;
    cov(0, 2) = cov(2, 0) = 1.2;
    cov(1, 3) = cov(3, 1) = -0.8;
    return {State{}, Vector4{0.0, 0.0, 1.0, 0.5}, cov};
}

// A position fix with noise of variance `variance` on each axis.
auto
makeFix(Eigen::Vector2d const & z, double variance = 1.0)
{
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
            additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), variance * Eigen::Matrix2d::Identity()})
        ),
        z
    );
}

double
laplaceLogLikelihood(Eigen::Vector2d const & z, Eigen::Vector2d const & p)
{
    return -2 * std::log(2 * 0.5) - (z - p).lpNorm<1>() / 0.5;
}

// A position fix with Laplace noise of scale 0.5 on each axis, known only by its likelihood.
auto
makeLaplaceFix(Eigen::Vector2d const & z)
{
    return observe(
        Emrys::measurementModel(
            Emrys::reads(Emrys::path<Position>),
            Emrys::logLikelihood([](auto const & inSpace, auto const & x, auto const & observed) {
                return laplaceLogLikelihood(observed, Emrys::block<Position>(inSpace, x));
            })
        ),
        z
    );
}

Matrix4
transitionMatrix()
{
    Matrix4 f = Matrix4::Identity();
    f.block<2, 2>(0, 2) = timeStep * Eigen::Matrix2d::Identity();
    return f;
}

// The log-likelihood of the fix `fix` under particle `i`'s propagation over the whole state, its
// position held at the particle's: a Kalman filter's from that Gaussian.
template <typename StateType, typename Fix>
double
lookAheadOf(StateType const & state, Eigen::Index i, Fix const & fix)
{
    Vector4 mean;
    mean << state.particle(i), state.conditional(i).mean();
    Matrix4 cov = Matrix4::Zero();
    cov.bottomRightCorner<2, 2>() = state.conditional(i).covarianceLower();
    auto kalman = KalmanFilter{makeModel(), GaussianParams<State>{mean, cov}};
    kalman.propagate(timeStep);
    return kalman.update(fix).value().logLikelihood();
}

template <typename Covariance>
void
checkLookAheadWeights()
{
    auto rng = std::mt19937_64{3};
    auto filter = RbParticleFilter{makeModel(), drawParticleGaussian<Position, Covariance>(makeInitial(), 200, rng)};
    auto const fix = makeFix(Eigen::Vector2d{1.5, -0.5});
    Eigen::ArrayXd lookAheads(filter.state().size());
    for (Eigen::Index i = 0; i < lookAheads.size(); ++i)
    {
        lookAheads(i) = lookAheadOf(filter.state(), i, fix);
    }
    double const largest = lookAheads.maxCoeff();
    double const logSum = std::log((lookAheads - largest).exp().sum()) + largest;
    auto const stepped = filter.step(timeStep, fix, rng);
    ASSERT_TRUE(stepped.has_value());
    EXPECT_TRUE(stepped->accepted);
    EXPECT_NEAR(stepped->logLikelihood(), logSum - std::log(double(lookAheads.size())), 1e-9);
    Eigen::ArrayXd const logWeights = filter.state().logWeights() - filter.state().logTotalWeight().value();
    EXPECT_LT((logWeights - (lookAheads - logSum)).abs().maxCoeff(), 1e-9);
}

// The steps of `run`, each over one time step, with position fixes at fixed offsets from the truth,
// against the Kalman filter, which is exact: the worst error of any mean, in standard deviations, of
// any covariance entry, relative to the standard deviations, and of the log-likelihood.
struct LinearRun
{
    double mean = 0;
    double cov = 0;
    double logLikelihood = 0;
};

template <typename Filter, typename Step>
LinearRun
runLinear(Filter & filter, Step const & step)
{
    auto kalman = KalmanFilter{makeModel(), makeInitial()};
    Vector4 truth = makeInitial().mean();
    auto run = LinearRun{};
    for (int k = 1; k <= 8; ++k)
    {
        truth = transitionMatrix() * truth;
        Eigen::Vector2d const z = truth.head<2>() + 0.8 * Eigen::Vector2d{std::cos(2.4 * k), std::sin(2.4 * k)};
        kalman.propagate(timeStep);
        double const exact = kalman.update(makeFix(z)).value().logLikelihood();
        auto const stepped = step(makeFix(z));
        EXPECT_TRUE(stepped.has_value() && stepped->accepted);
        if (!stepped)
        {
            return run;
        }
        run.logLikelihood = std::max(run.logLikelihood, std::abs(stepped->logLikelihood() - exact));
        auto const estimate = filter.state().toDensity()->collapsed().moments();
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
    }
    return run;
}

void
expectNearKalman(LinearRun const & run)
{
    EXPECT_LT(run.mean, 0.25);
    EXPECT_LT(run.cov, 0.25);
    EXPECT_LT(run.logLikelihood, 0.25);
}

struct Steady
{};

struct Maneuvering
{};

struct Mode : Emrys::Named<Steady, Maneuvering>
{};

using Rest = Emrys::ParticleGaussianParams<State, Position>::RestSpace;

GaussianParams<Rest>
restGaussian()
{
    return {Rest{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}};
}

// A filter of `count` particles drawn about the origin under a switching model whose modes move by
// constant velocity with the densities `steady` and `maneuvering`, each particle holding the same hybrid
// of restGaussian() in either mode, 0.7 steady.
auto
makeHybridFilter(double steady, double maneuvering, Eigen::Index count, std::mt19937_64 & rng)
{
    Eigen::Matrix2Xd positions(2, count);
    auto normal = std::normal_distribution<double>{0.0, 2.0};
    for (Eigen::Index i = 0; i < count; ++i)
    {
        positions.col(i) = Eigen::Vector2d{normal(rng), normal(rng)};
    }
    auto hybrid = Emrys::HybridGaussianParams<Rest, Mode>{
        Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Vector2d{0.7, 0.3}),
        restGaussian()
    };
    return RbParticleFilter{
        Emrys::ContinuousTimeMarkovChain<Mode>::persistent(0.1),
        Emrys::byMode<Mode>(
            Emrys::when<Steady>(ConstantVelocity<Position, Velocity>{steady}),
            Emrys::when<Maneuvering>(ConstantVelocity<Position, Velocity>{maneuvering})
        ),
        Emrys::particleGaussian<Position>(State{}, Emrys::ParticleSet<Position>{positions}, hybrid)
    };
}

}  // namespace

// Under a switching model whose modes move alike, every mode's proposal is the same optimal importance
// function, so each particle's weight after a guided step is the likelihood of the fix under its
// propagation, whatever mode and value it drew.
TEST(RbParticleSteps, AGuidedStepOfHybridsWhoseModesMoveAlikeWeighsByTheLookAhead)
{
    auto rng = std::mt19937_64{14};
    auto filter = makeHybridFilter(accelDensity, accelDensity, 100, rng);
    auto const fix = makeFix(Eigen::Vector2d{1.5, -0.5});
    Eigen::ArrayXd lookAheads(filter.state().size());
    for (Eigen::Index i = 0; i < lookAheads.size(); ++i)
    {
        Vector4 mean;
        mean << filter.state().particle(i), restGaussian().mean();
        Matrix4 cov = Matrix4::Zero();
        cov.bottomRightCorner<2, 2>() = restGaussian().covarianceLower();
        auto kalman = KalmanFilter{makeModel(), GaussianParams<State>{mean, cov}};
        kalman.propagate(timeStep);
        lookAheads(i) = kalman.update(fix).value().logLikelihood();
    }
    double const largest = lookAheads.maxCoeff();
    double const logSum = std::log((lookAheads - largest).exp().sum()) + largest;
    auto const stepped = filter.step(timeStep, fix, rng);
    ASSERT_TRUE(stepped.has_value());
    EXPECT_TRUE(stepped->accepted);
    EXPECT_NEAR(stepped->logLikelihood(), logSum - std::log(double(lookAheads.size())), 1e-9);
    Eigen::ArrayXd const logWeights = filter.state().logWeights() - filter.state().logTotalWeight().value();
    EXPECT_LT((logWeights - (lookAheads - logSum)).abs().maxCoeff(), 1e-9);
}

// Under a switching model whose modes differ in their process noise, a fix with a hundredth of the
// steady mode's position variance leaves propagate() and update() few particles, and the guided step,
// which draws each from its drawn mode's proposal, more than five times their effective sample size.
TEST(RbParticleSteps, AGuidedStepOfHybridsKeepsTheParticlesUnderAPreciseFix)
{
    auto seed = std::mt19937_64{15};
    auto guided = makeHybridFilter(0.01, 2.0, 1000, seed);
    auto plain = guided;
    auto const fix = makeFix(Eigen::Vector2d{1.0, 0.5}, 0.01);
    auto rng = std::mt19937_64{16};
    ASSERT_TRUE(guided.step(timeStep, fix, rng).has_value());
    ASSERT_TRUE(plain.propagate(timeStep, rng).has_value());
    ASSERT_TRUE(plain.update(fix).has_value());
    EXPECT_GT(guided.state().ess().value(), 5 * plain.state().ess().value());
}

// On a fix affine in the state with Gaussian noise, the guided proposal is the optimal importance
// function: each particle's weight becomes the likelihood of the fix under its propagation, whatever
// it drew, and the step's log-likelihood is their mean's logarithm, under both covariance forms.
TEST(RbParticleSteps, AGuidedStepOnALinearFixWeighsEachParticleByItsLookAhead)
{
    checkLookAheadWeights<SharedCovariance>();
    checkLookAheadWeights<PerPointCovariance>();
}

// With the same seed, SharedCovariance and PerPointCovariance filters stepping by a linear fix agree on
// every particle, weight, conditional mean, and covariance over five steps.
TEST(RbParticleSteps, SharedCovarianceStepsAsPerPointOnALinearProblem)
{
    auto sharedRng = std::mt19937_64{7};
    auto perRng = std::mt19937_64{7};
    auto shared = RbParticleFilter{makeModel(), drawParticleGaussian<Position>(makeInitial(), 50, sharedRng)};
    auto per =
        RbParticleFilter{makeModel(), drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 50, perRng)};
    Vector4 truth = makeInitial().mean();
    for (int k = 1; k <= 5; ++k)
    {
        truth = transitionMatrix() * truth;
        Eigen::Vector2d const z = truth.head<2>() + Eigen::Vector2d{0.3, -0.2};
        auto const a = shared.step(timeStep, makeFix(z), sharedRng);
        auto const b = per.step(timeStep, makeFix(z), perRng);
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

// Over eight steps with 5,000 particles, the guided step with resampling, the auxiliary step with its
// held resampling, and the guided step followed by resampling and a Metropolis move each stay within a
// quarter of a standard deviation of the Kalman filter, as propagate() and update() do
// (RbParticleFilter.MatchesTheKalmanFilterOnALinearProblem). The Metropolis move takes every proposal,
// since the optimal importance function's weight is the same for every draw.
TEST(RbParticleSteps, TheStepsMatchTheKalmanFilterOnALinearProblem)
{
    {
        auto rng = std::mt19937_64{19};
        auto filter = RbParticleFilter{makeModel(), drawParticleGaussian<Position>(makeInitial(), 5000, rng)};
        auto const resampling = upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng));
        expectNearKalman(runLinear(filter, [&](auto const & fix) {
            auto stepped = filter.step(timeStep, fix, rng);
            EXPECT_TRUE(resampling(filter.state()).has_value());
            return stepped;
        }));
    }
    {
        auto rng = std::mt19937_64{20};
        auto resamplingRng = std::mt19937_64{21};
        auto filter = RbParticleFilter{
            makeModel(),
            drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 5000, rng),
            upkeep::resample(resamplingRng)
        };
        expectNearKalman(runLinear(filter, [&](auto const & fix) {
            return filter.auxiliaryStep(timeStep, fix, rng);
        }));
        EXPECT_EQ(filter.state().particles().resampleCount(), 8);
    }
    {
        auto rng = std::mt19937_64{22};
        auto filter = RbParticleFilter{makeModel(), drawParticleGaussian<Position>(makeInitial(), 5000, rng)};
        expectNearKalman(runLinear(filter, [&](auto const & fix) {
            auto stepped = filter.step(timeStep, fix, rng);
            EXPECT_TRUE(filter.state().resample(rng).has_value());
            auto const weights = filter.state().logWeights().eval();
            EXPECT_EQ(filter.metropolisMove(fix, rng), filter.state().size());
            EXPECT_TRUE((filter.state().logWeights() == weights).all());
            return stepped;
        }));
    }
}

// A fix with a hundredth of the propagation's position variance: propagate() and update() leave few
// particles where the fix is, and the guided step draws them there, with more than ten times the
// effective sample size from the same particles.
TEST(RbParticleSteps, AGuidedStepKeepsTheParticlesUnderAPreciseFix)
{
    auto seed = std::mt19937_64{5};
    auto const initial = drawParticleGaussian<Position>(makeInitial(), 1000, seed);
    auto const fix = makeFix(Eigen::Vector2d{1.0, 0.5}, 0.01);
    auto guided = RbParticleFilter{makeModel(), initial};
    auto rng = std::mt19937_64{6};
    ASSERT_TRUE(guided.step(timeStep, fix, rng).has_value());
    auto plain = RbParticleFilter{makeModel(), initial};
    plain.propagate(timeStep, rng);
    ASSERT_TRUE(plain.update(fix).has_value());
    EXPECT_GT(guided.state().ess().value(), 10 * plain.state().ess().value());
}

// A step by a likelihood alone takes no proposal: it is propagate() and update() with the same draws, and a
// Metropolis move after it rejects some proposals.
TEST(RbParticleSteps, AStepByALikelihoodIsPropagateThenUpdate)
{
    auto seed = std::mt19937_64{8};
    auto const initial = drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 100, seed);
    auto const fix = makeLaplaceFix(Eigen::Vector2d{1.0, 0.5});
    auto stepping = RbParticleFilter{makeModel(), initial};
    auto steppingRng = std::mt19937_64{9};
    auto const stepped = stepping.step(timeStep, fix, steppingRng);
    auto separate = RbParticleFilter{makeModel(), initial};
    auto separateRng = std::mt19937_64{9};
    separate.propagate(timeStep, separateRng);
    auto const updated = separate.update(fix);
    ASSERT_TRUE(stepped && updated);
    EXPECT_EQ(stepped->logLikelihood(), updated->logLikelihood());
    for (Eigen::Index i = 0; i < initial.size(); ++i)
    {
        EXPECT_EQ(stepping.state().particle(i), separate.state().particle(i)) << i;
        EXPECT_EQ(stepping.state().logWeight(i), separate.state().logWeight(i)) << i;
        EXPECT_EQ(stepping.state().conditional(i).mean(), separate.state().conditional(i).mean()) << i;
    }

    // A Metropolis move after it proposes from the process model, so it takes a proposal by the ratio of the
    // likelihoods, and keeps some particles where they were.
    auto const moves = stepping.metropolisMove(fix, steppingRng);
    EXPECT_GT(moves, 0);
    EXPECT_LT(moves, initial.size());
}

// Without upkeep, the auxiliary step's first stage multiplies each weight by the look-ahead likelihood
// that its second divides out again, so it is a step with the same draws.
TEST(RbParticleSteps, AnAuxiliaryStepWithoutUpkeepIsAStep)
{
    auto seed = std::mt19937_64{10};
    auto const initial = drawParticleGaussian<Position>(makeInitial(), 100, seed);
    auto const fix = makeFix(Eigen::Vector2d{1.0, 0.5});
    auto stepping = RbParticleFilter{makeModel(), initial};
    auto steppingRng = std::mt19937_64{11};
    auto const stepped = stepping.step(timeStep, fix, steppingRng);
    auto auxiliary = RbParticleFilter{makeModel(), initial};
    auto auxiliaryRng = std::mt19937_64{11};
    auto const looked = auxiliary.auxiliaryStep(timeStep, fix, auxiliaryRng);
    ASSERT_TRUE(stepped && looked);
    EXPECT_NEAR(stepped->logLikelihood(), looked->logLikelihood(), 1e-9);
    for (Eigen::Index i = 0; i < initial.size(); ++i)
    {
        EXPECT_EQ(stepping.state().particle(i), auxiliary.state().particle(i)) << i;
        EXPECT_NEAR(stepping.state().logWeight(i), auxiliary.state().logWeight(i), 1e-9) << i;
    }
}

// Particles with no weight cannot be stepped: the auxiliary step says why before its first stage.
TEST(RbParticleSteps, ParticlesWithNoWeightAreAnError)
{
    using Particles = Emrys::ParticleGaussianParams<State, Position>;
    auto particles = Particles::ParticlesType{Eigen::Matrix<double, 2, 10>{Eigen::Matrix<double, 2, 10>::Zero()}};
    particles.setLogWeights(Eigen::ArrayXd::Constant(10, -std::numeric_limits<double>::infinity()));
    auto filter = RbParticleFilter{
        makeModel(),
        Particles{
            State{},
            std::move(particles),
            Eigen::Matrix<double, 2, 10>{Eigen::Matrix<double, 2, 10>::Zero()},
            Eigen::Matrix2d{Eigen::Matrix2d::Identity()},
            SharedCovariance{}
        }
    };
    auto rng = std::mt19937_64{14};
    auto const looked = filter.auxiliaryStep(timeStep, makeFix(Eigen::Vector2d{1.0, 0.5}), rng);
    ASSERT_FALSE(looked.has_value());
    EXPECT_EQ(looked.error(), Emrys::NumericError::ZeroSum);
}

// A fix with no noise pins the position, so the guided proposal's marginal is singular: the step and
// the auxiliary step return NotPositiveDefinite with the particles, weights, and Gaussians as they were.
TEST(RbParticleSteps, ANoiselessFixIsAnErrorThatLeavesTheFilter)
{
    auto rng = std::mt19937_64{12};
    auto filter = RbParticleFilter{makeModel(), drawParticleGaussian<Position>(makeInitial(), 50, rng)};
    auto const before = filter.state();
    auto const fix = makeFix(Eigen::Vector2d{1.0, 0.5}, 0.0);
    auto const stepped = filter.step(timeStep, fix, rng);
    ASSERT_FALSE(stepped.has_value());
    EXPECT_EQ(stepped.error(), Emrys::NumericError::NotPositiveDefinite);
    auto const looked = filter.auxiliaryStep(timeStep, fix, rng);
    ASSERT_FALSE(looked.has_value());
    EXPECT_EQ(looked.error(), Emrys::NumericError::NotPositiveDefinite);
    for (Eigen::Index i = 0; i < before.size(); ++i)
    {
        EXPECT_EQ(filter.state().particle(i), before.particle(i)) << i;
        EXPECT_EQ(filter.state().logWeight(i), before.logWeight(i)) << i;
        EXPECT_EQ(filter.state().conditional(i).mean(), before.conditional(i).mean()) << i;
    }
}

// A fixed-step model steps by the measurement as the model does over its step, by the cached
// transition, to rounding, and a step or an auxiliary step into a kept result gives the result a new one would.
TEST(RbParticleSteps, AFixedStepModelStepsAsTheModelOverItsStep)
{
    auto seed = std::mt19937_64{17};
    auto const initial = drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 50, seed);
    auto const fix = makeFix(Eigen::Vector2d{1.0, 0.5});
    auto overInterval = RbParticleFilter{makeModel(), initial};
    auto fixed = RbParticleFilter{Emrys::FixedStepModel{makeModel(), State{}, timeStep}, initial};
    auto first = std::mt19937_64{18};
    auto second = std::mt19937_64{18};
    auto const a = overInterval.step(timeStep, fix, first);
    auto result = decltype(fixed)::UpdateType{};
    ASSERT_TRUE(a && fixed.step(fix, result, second));
    EXPECT_NEAR(a->logLikelihood(), result.logLikelihood(), 1e-9);
    auto const b = overInterval.auxiliaryStep(timeStep, fix, first);
    auto const c = fixed.auxiliaryStep(fix, second);
    ASSERT_TRUE(b && c);
    EXPECT_NEAR(b->logLikelihood(), c->logLikelihood(), 1e-9);
    auto const d = overInterval.step(timeStep, fix, first);
    auto const e = fixed.step(fix, second);
    ASSERT_TRUE(d && e);
    EXPECT_NEAR(d->logLikelihood(), e->logLikelihood(), 1e-9);
    auto const f = overInterval.auxiliaryStep(timeStep, fix, first);
    ASSERT_TRUE(f && fixed.auxiliaryStep(fix, result, second));
    EXPECT_NEAR(f->logLikelihood(), result.logLikelihood(), 1e-9);
    for (Eigen::Index i = 0; i < initial.size(); ++i)
    {
        EXPECT_TRUE(overInterval.state().particle(i).isApprox(fixed.state().particle(i), 1e-9)) << i;
        EXPECT_NEAR(overInterval.state().logWeight(i), fixed.state().logWeight(i), 1e-9) << i;
        EXPECT_TRUE(overInterval.state().conditional(i).mean().isApprox(fixed.state().conditional(i).mean(), 1e-9))
            << i;
    }
}
