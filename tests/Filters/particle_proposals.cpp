// ParticleFilter::step(), auxiliaryStep(), and metropolisMove() of Filters/ParticleFilter.h: the
// steps that use the measurement (decisions.md [particle-steps]). A step with a measurement
// observed without a method is propagate() then update(), bitwise. With a linear measurement and a
// method the proposal is the optimal one, so each weight is the likelihood of the observation given
// the state the particle moved from, computed here in plain Eigen, and an auxiliary step leaves
// every weight equal. On a linear Gaussian model the guided, auxiliary, and moved filters stay near
// the Kalman filter, and with a precise measurement the guided step keeps an effective sample size
// where the bootstrap step loses it; one far more precise than the process noise keeps the optimal
// weights, and one with no noise is an error. A noiseless block stays exactly as it was. A range
// measurement guides by sigma points. A move separates the copies a resampling made and leaves the
// moments where they were. A fixed-step model steps as its continuous model does, a measurement no
// particle explains leaves a propagation, and the record a move reads ends where the filter says it
// does.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <limits>
#include <numbers>
#include <random>
#include <set>
#include <tuple>
#include <utility>

using Emrys::additiveNoise;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::Constant;
using Emrys::ConstantVelocity;
using Emrys::FixedStepModel;
using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::observe;
using Emrys::ParticleFilter;
using Emrys::ParticleSet;

namespace
{

namespace upkeep = Emrys::upkeep;

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Bias : Linear<1>
{};

using State = Composite<Position, Velocity>;
using Biased = Composite<Position, Velocity, Bias>;

double const accelDensity = 0.1;

auto
makeModel()
{
    return ConstantVelocity<Position, Velocity>{accelDensity};
}

GaussianParams<State>
makeInitial()
{
    auto const variances = Eigen::Vector4d{4.0, 4.0, 1.0, 1.0};
    return {State{}, Eigen::Vector4d{0.0, 0.0, 1.0, 0.5}, Eigen::Matrix4d{variances.asDiagonal()}};
}

// A position fix with the noise variance given, as a measurement model.
auto
fixModel(double variance)
{
    return Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), variance * Eigen::Matrix2d::Identity()})
    );
}

// fixModel() as a function the library cannot see through: with no method it gives no linearization, so an
// auxiliary step looks ahead by the likelihood at the moved particle alone.
auto
blindFixModel(double variance)
{
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 2, 1>{Emrys::block<Position>(inSpace, x)};
        },
        Emrys::reads(Emrys::path<Position>),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), variance * Eigen::Matrix2d::Identity()})
    );
}

// Range from a point off the track, with a standard deviation of 0.2.
auto
rangeModel()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            Eigen::Matrix<T, 2, 1> const offset =
                Emrys::block<Position>(inSpace, x) - Eigen::Vector2d{-20.0, 10.0}.template cast<T>();
            return Eigen::Matrix<T, 1, 1>{Eigen::numext::sqrt(T(offset.squaredNorm()))};
        },
        Emrys::reads(Emrys::path<Position>),
        additiveNoise(GaussianParams<Linear<1>>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.04}})
    );
}

// A position fix known only by a likelihood that is zero everywhere: no particle explains it.
auto
impossibleFix(Eigen::Vector2d const & z)
{
    return observe(
        Emrys::measurementModel(
            Emrys::reads(Emrys::path<Position>),
            Emrys::logLikelihood([](auto const &, auto const &, auto const &) {
                return -std::numeric_limits<double>::infinity();
            })
        ),
        z
    );
}

ParticleSet<State>
drawParticles(int count, std::mt19937_64 & rng)
{
    auto const initial = makeInitial();
    return ParticleSet<State>{Emrys::drawSamples(initial.toDensity().value(), count, rng)};
}

// The fix at step k of the runs below: a fixed offset from the mean track, so that no run meets a
// fix in the tail of its propagation.
Eigen::Vector2d
fixAt(int k)
{
    return Eigen::Vector2d{1.0 * k + 0.3, 0.5 * k - 0.2};
}

// The number of distinct first coordinates among the particles.
template <typename Set>
std::size_t
distinct(Set const & set)
{
    auto values = std::set<double>{};
    for (Eigen::Index i = 0; i < set.size(); ++i)
    {
        values.insert(set.states()(0, i));
    }
    return values.size();
}

}  // namespace

// A measurement observed without a method draws from the model alone, so the step is propagate()
// then update(): the same states and log-likelihood from the same seed, bitwise. The measurement is
// a function's, since a model given its matrix is observed by Linearized [linear-sensors].
TEST(ParticleProposals, AStepWithoutAMethodIsPropagateThenUpdate)
{
    auto seed = std::mt19937_64{1};
    auto const particles = drawParticles(500, seed);
    auto separate = ParticleFilter{makeModel(), particles};
    auto fused = ParticleFilter{makeModel(), particles};
    auto const range = observe(rangeModel(), Eigen::Matrix<double, 1, 1>{23.0});
    static_assert(!decltype(range)::HasMethod);
    auto a = std::mt19937_64{7};
    auto b = std::mt19937_64{7};
    separate.propagate(1.0, a);
    auto const updated = separate.update(range);
    auto const stepped = fused.step(1.0, range, b);
    ASSERT_TRUE(updated.has_value());
    ASSERT_TRUE(stepped.has_value());
    EXPECT_EQ(fused.state().states(), separate.state().states());
    EXPECT_EQ(stepped->logLikelihood(), updated->logLikelihood());
    EXPECT_TRUE((fused.state().logWeights() == separate.state().logWeights()).all());
    EXPECT_TRUE((stepped->logLikelihoods() == updated->logLikelihoods()).all());
}

// A guided step's and an auxiliary step's results view the measurement's log-likelihood at each
// particle's state after the step, in the order of the filter's particles: the measurement's own
// logLikelihoods() there, to rounding, since the step computes them in the space it carries its
// inputs in. The proposal's correction is in the weights alone.
TEST(ParticleProposals, AStepsLogLikelihoodsAreAtTheMovedParticles)
{
    auto seed = std::mt19937_64{4};
    auto const particles = drawParticles(300, seed);
    auto const fix = observe(Emrys::methods::linearized(), fixModel(0.25), fixAt(1));
    auto guided = ParticleFilter{makeModel(), particles};
    auto rng = std::mt19937_64{11};
    auto const stepped = guided.step(1.0, fix, rng);
    ASSERT_TRUE(stepped.has_value());
    ASSERT_TRUE(stepped->accepted);
    Eigen::ArrayXd const atMoved = Emrys::logLikelihoods<State>(fix, guided.state().states());
    ASSERT_EQ(stepped->logLikelihoods().size(), particles.size());
    EXPECT_LT((stepped->logLikelihoods() - atMoved).abs().maxCoeff(), 1e-12);
    // The optimal proposal weights by the state moved from, so the weights less the likelihoods vary.
    Eigen::ArrayXd const correction = guided.state().logWeights() - stepped->logLikelihoods();
    EXPECT_GT((correction - correction.mean()).abs().maxCoeff(), 1e-3);

    auto resampling = std::mt19937_64{12};
    auto auxiliary = ParticleFilter{makeModel(), particles, upkeep::resample(resampling)};
    auto const auxiliaryStepped = auxiliary.auxiliaryStep(1.0, fix, rng);
    ASSERT_TRUE(auxiliaryStepped.has_value());
    ASSERT_TRUE(auxiliaryStepped->accepted);
    Eigen::ArrayXd const atAuxiliary = Emrys::logLikelihoods<State>(fix, auxiliary.state().states());
    EXPECT_LT((auxiliaryStepped->logLikelihoods() - atAuxiliary).abs().maxCoeff(), 1e-12);
}

// With a measurement affine in the state and Gaussian noise, the Linearized proposal is the
// optimal one: a particle's weight is the likelihood of the observation given the state it moved
// from, N(z; H f(x), H Q H^T + R), whatever it drew. Here that is computed in plain Eigen from the
// particles before the step, Q from a FixedStepModel, and the log-likelihood is the log of its mean.
TEST(ParticleProposals, TheOptimalProposalWeightsByTheStateMovedFrom)
{
    auto seed = std::mt19937_64{2};
    auto const before = drawParticles(300, seed);
    auto filter = ParticleFilter{makeModel(), before};
    auto const z = fixAt(1);
    auto rng = std::mt19937_64{8};
    auto const stepped = filter.step(1.0, observe(Emrys::methods::linearized(), fixModel(0.25), z), rng);
    ASSERT_TRUE(stepped.has_value());
    ASSERT_TRUE(stepped->accepted);
    Eigen::Matrix4d const q =
        FixedStepModel{makeModel(), State{}, 1.0, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise();
    Eigen::Matrix2d const s = q.topLeftCorner<2, 2>() + 0.25 * Eigen::Matrix2d::Identity();
    auto const llt = Eigen::LLT<Eigen::Matrix2d>{s};
    Eigen::ArrayXd expected(before.size());
    for (Eigen::Index i = 0; i < before.size(); ++i)
    {
        Eigen::Vector4d const moved = Emrys::propagate(State{}, Eigen::Vector4d{before.state(i)}, makeModel(), 1.0);
        Eigen::Vector2d const whitened = llt.matrixL().solve(z - moved.head<2>());
        expected(i) = -0.5 * whitened.squaredNorm() - std::log(llt.matrixLLT()(0, 0) * llt.matrixLLT()(1, 1))
                    - std::log(2 * std::numbers::pi);
    }
    double const logMean = std::log(expected.exp().mean());
    EXPECT_NEAR(stepped->logLikelihood(), logMean, 1e-9);
    Eigen::ArrayXd const weights = expected - logMean - std::log(double(before.size()));
    EXPECT_LT((filter.state().logWeights() - weights).abs().maxCoeff(), 1e-9);
}

// The auxiliary step with the optimal proposal is fully adapted: resampled by the look-ahead
// likelihood, which is the whole weight, every particle leaves with the same weight, and the
// log-likelihood is that of the optimal step from the same particles.
TEST(ParticleProposals, AFullyAdaptedAuxiliaryStepLeavesEqualWeights)
{
    auto seed = std::mt19937_64{3};
    auto const particles = drawParticles(300, seed);
    auto resampling = std::mt19937_64{9};
    auto auxiliary = ParticleFilter{makeModel(), particles, upkeep::resample(resampling)};
    auto plain = ParticleFilter{makeModel(), particles};
    auto const fix = observe(Emrys::methods::linearized(), fixModel(0.25), fixAt(1));
    auto a = std::mt19937_64{10};
    auto b = std::mt19937_64{10};
    auto const stepped = auxiliary.auxiliaryStep(1.0, fix, a);
    auto const reference = plain.step(1.0, fix, b);
    ASSERT_TRUE(stepped.has_value());
    ASSERT_TRUE(reference.has_value());
    EXPECT_EQ(auxiliary.state().resampleCount(), 1);
    EXPECT_LT((auxiliary.state().logWeights() + std::log(300.0)).abs().maxCoeff(), 1e-9);
    EXPECT_NEAR(stepped->logLikelihood(), reference->logLikelihood(), 1e-9);
}

// On a linear Gaussian model each way of stepping stays near the Kalman filter over five steps with
// 20000 particles: means within 0.15 standard deviations, covariance entries within 0.15 of the
// Kalman variances' scale, and the summed log-likelihood within 0.15, the tolerances of the
// bootstrap filter's own test in particle_filter.cpp.
TEST(ParticleProposals, EveryStepApproachesTheKalmanFilterOnALinearModel)
{
    enum class Way
    {
        guided,
        auxiliary,
        auxiliaryPrior,
        auxiliaryBlind,
        moved,
        movedGuided
    };
    for (Way const way :
         {Way::guided, Way::auxiliary, Way::auxiliaryPrior, Way::auxiliaryBlind, Way::moved, Way::movedGuided})
    {
        SCOPED_TRACE(int(way));
        auto seed = std::mt19937_64{4};
        auto resampling = std::mt19937_64{11};
        auto filter = ParticleFilter{
            makeModel(),
            drawParticles(20'000, seed),
            upkeep::whenEss(std::less{}, 0.5, upkeep::resample(resampling))
        };
        auto kalman = KalmanFilter{makeModel(), makeInitial()};
        auto rng = std::mt19937_64{12};
        double logLikelihood = 0;
        double kalmanLogLikelihood = 0;
        for (int k = 1; k <= 5; ++k)
        {
            auto const guided = observe(Emrys::methods::linearized(), fixModel(0.25), fixAt(k));
            auto const weighed = observe(fixModel(0.25), fixAt(k));
            kalman.propagate(1.0);
            kalmanLogLikelihood += kalman.update(guided)->logLikelihood();
            if (way == Way::guided)
            {
                logLikelihood += filter.step(1.0, guided, rng)->logLikelihood();
                ASSERT_TRUE(filter.maintain().has_value());
            }
            else if (way == Way::auxiliary)
            {
                logLikelihood += filter.auxiliaryStep(1.0, guided, rng)->logLikelihood();
            }
            else if (way == Way::auxiliaryPrior)
            {
                logLikelihood += filter.auxiliaryStep(1.0, weighed, rng)->logLikelihood();
            }
            else if (way == Way::auxiliaryBlind)
            {
                logLikelihood +=
                    filter.auxiliaryStep(1.0, observe(blindFixModel(0.25), fixAt(k)), rng)->logLikelihood();
            }
            else if (way == Way::moved)
            {
                logLikelihood += filter.step(1.0, weighed, rng)->logLikelihood();
                ASSERT_TRUE(filter.maintain().has_value());
                EXPECT_GT(filter.metropolisMove(weighed, rng), 0);
            }
            else
            {
                logLikelihood += filter.step(1.0, guided, rng)->logLikelihood();
                ASSERT_TRUE(filter.maintain().has_value());
                EXPECT_GT(filter.metropolisMove(guided, rng), 0);
            }
        }
        auto const moments = filter.state().moments().value();
        Eigen::Vector4d const deviations = kalman.state().covarianceLower().diagonal().cwiseSqrt();
        Eigen::Vector4d const error = (moments.mean() - kalman.state().mean()).cwiseQuotient(deviations);
        EXPECT_LT(error.cwiseAbs().maxCoeff(), 0.15);
        Eigen::Matrix4d const kalmanCov = kalman.state().covarianceLower().selfadjointView<Eigen::Lower>();
        Eigen::Matrix4d const cov = moments.covarianceLower().template selfadjointView<Eigen::Lower>();
        Eigen::Matrix4d const scale = deviations * deviations.transpose();
        EXPECT_LT((cov - kalmanCov).cwiseQuotient(scale).cwiseAbs().maxCoeff(), 0.15);
        EXPECT_NEAR(logLikelihood, kalmanLogLikelihood, 0.15);
    }
}

// With a fix of standard deviation 0.01 against process noise that moves a position by 0.18, the
// bootstrap step leaves one or two effective particles of 2000. The guided step's weight is the
// likelihood of the fix given the state moved from, whose width is the process noise's, so it leaves
// the particles that started near enough: about 2000 (sqrt(2) 0.18 / 2.24)^2 = 26 from a prior
// position spread of 2.24, more than ten times the bootstrap step's.
TEST(ParticleProposals, AGuidedStepKeepsItsEffectiveSampleSizeUnderAPreciseMeasurement)
{
    auto seed = std::mt19937_64{5};
    auto const particles = drawParticles(2000, seed);
    auto bootstrap = ParticleFilter{makeModel(), particles};
    auto guided = ParticleFilter{makeModel(), particles};
    auto a = std::mt19937_64{13};
    auto b = std::mt19937_64{13};
    bootstrap.propagate(1.0, a);
    ASSERT_TRUE(bootstrap.update(observe(fixModel(1e-4), fixAt(1))).has_value());
    ASSERT_TRUE(guided.step(1.0, observe(Emrys::methods::linearized(), fixModel(1e-4), fixAt(1)), b).has_value());
    EXPECT_LT(bootstrap.state().ess().value(), 3.0);
    EXPECT_GT(guided.state().ess().value(), 20.0);
    EXPECT_GT(guided.state().ess().value(), 10 * bootstrap.state().ess().value());
}

// A fix of variance 1e-18 against a position's process variance of 1/30: the proposal's variance
// relative to the draws' prior is about 3e-17, below the epsilon of double, so I - G^T S^-1 G
// formed would have lost every digit. Taken by the array form, every particle lands on the fix, and
// the weights are still the optimal proposal's, as in TheOptimalProposalWeightsByTheStateMovedFrom,
// to within what a double holds of the likelihood at the drawn state: a position near 5 is known to
// about 1e-15, a millionth of the fix's deviation of 1e-9, so each weight to about 1e-6 (1.4e-6 seen).
TEST(ParticleProposals, AGuidedStepKeepsItsPrecisionUnderAFarMorePreciseMeasurement)
{
    auto seed = std::mt19937_64{12};
    auto const before = drawParticles(300, seed);
    auto filter = ParticleFilter{makeModel(), before};
    auto const z = fixAt(1);
    double const variance = 1e-18;
    auto rng = std::mt19937_64{21};
    auto const stepped = filter.step(1.0, observe(Emrys::methods::linearized(), fixModel(variance), z), rng);
    ASSERT_TRUE(stepped.has_value());
    ASSERT_TRUE(stepped->accepted);
    Eigen::MatrixXd const positions = filter.state().states().topRows(2);
    EXPECT_LT((positions.colwise() - z).cwiseAbs().maxCoeff(), 1e-7);
    Eigen::Matrix4d const q =
        FixedStepModel{makeModel(), State{}, 1.0, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise();
    Eigen::Matrix2d const s = q.topLeftCorner<2, 2>() + variance * Eigen::Matrix2d::Identity();
    auto const llt = Eigen::LLT<Eigen::Matrix2d>{s};
    Eigen::ArrayXd expected(before.size());
    for (Eigen::Index i = 0; i < before.size(); ++i)
    {
        Eigen::Vector4d const moved = Emrys::propagate(State{}, Eigen::Vector4d{before.state(i)}, makeModel(), 1.0);
        Eigen::Vector2d const whitened = llt.matrixL().solve(z - moved.head<2>());
        expected(i) = -0.5 * whitened.squaredNorm() - std::log(llt.matrixLLT()(0, 0) * llt.matrixLLT()(1, 1))
                    - std::log(2 * std::numbers::pi);
    }
    double const logMean = std::log(expected.exp().mean());
    EXPECT_NEAR(stepped->logLikelihood(), logMean, 1e-7);
    Eigen::ArrayXd const weights = expected - logMean - std::log(double(before.size()));
    EXPECT_LT((filter.state().logWeights() - weights).abs().maxCoeff(), 1e-5);
}

// A fix with no noise makes the proposal's covariance singular, since the draws must then explain it
// exactly: a guided step and an auxiliary step return NotPositiveDefinite, with the particles, the
// weights, and the resampling count as they were.
TEST(ParticleProposals, ANoiselessFixIsAnErrorThatLeavesTheFilter)
{
    auto seed = std::mt19937_64{13};
    auto const particles = drawParticles(200, seed);
    auto resampling = std::mt19937_64{22};
    auto filter = ParticleFilter{makeModel(), particles, upkeep::resample(resampling)};
    auto const fix = observe(Emrys::methods::linearized(), fixModel(0.0), fixAt(1));
    auto rng = std::mt19937_64{23};
    auto const stepped = filter.step(1.0, fix, rng);
    ASSERT_FALSE(stepped.has_value());
    EXPECT_EQ(stepped.error(), Emrys::NumericError::NotPositiveDefinite);
    auto const auxiliary = filter.auxiliaryStep(1.0, fix, rng);
    ASSERT_FALSE(auxiliary.has_value());
    EXPECT_EQ(auxiliary.error(), Emrys::NumericError::NotPositiveDefinite);
    EXPECT_EQ(filter.state().states(), particles.states());
    EXPECT_TRUE((filter.state().logWeights() == particles.logWeights()).all());
    EXPECT_EQ(filter.state().resampleCount(), 0);
}

// A block with no noise has a zero column in the noise's factor, so a guided step leaves it
// exactly as it was in every particle, and the weights stay finite.
TEST(ParticleProposals, AGuidedStepLeavesANoiselessBlockAsItWas)
{
    auto const model = blockwise(makeModel(), Constant<Bias>{});
    Eigen::Matrix<double, 5, 5> cov = Eigen::Matrix<double, 5, 5>::Identity();
    auto const initial = GaussianParams<Biased>{Eigen::Matrix<double, 5, 1>{0.0, 0.0, 1.0, 0.5, 0.0}, cov};
    auto seed = std::mt19937_64{6};
    auto const before = ParticleSet<Biased>{Emrys::drawSamples(initial.toDensity().value(), 200, seed)};
    auto filter = ParticleFilter{model, before};
    auto rng = std::mt19937_64{14};
    auto const stepped = filter.step(1.0, observe(Emrys::methods::linearized(), fixModel(0.25), fixAt(1)), rng);
    ASSERT_TRUE(stepped.has_value());
    EXPECT_TRUE(stepped->accepted);
    EXPECT_EQ(filter.state().states().row(4), before.states().row(4));
    EXPECT_NE(filter.state().states().row(0), before.states().row(0));
    EXPECT_TRUE(filter.state().logWeights().isFinite().all());
}

// A range guides by sigma points spread by the noise's factor. With process noise wider than the
// range's, the guided step leaves more than twice the bootstrap step's effective sample size from
// the same particles (over 20 seeds of a scratch run the ratio was 4.7), and its mean lies on the
// observed range to within the bend of the arc the particles cover.
TEST(ParticleProposals, ARangeGuidesBySigmaPoints)
{
    auto seed = std::mt19937_64{7};
    auto const particles = drawParticles(2000, seed);
    auto const model = ConstantVelocity<Position, Velocity>{3.0};
    auto bootstrap = ParticleFilter{model, particles};
    auto guided = ParticleFilter{model, particles};
    auto const z = Eigen::Matrix<double, 1, 1>{(Eigen::Vector2d{1.0, 0.5} - Eigen::Vector2d{-20.0, 10.0}).norm()};
    auto a = std::mt19937_64{15};
    auto b = std::mt19937_64{15};
    ASSERT_TRUE(bootstrap.step(1.0, observe(rangeModel(), z), a).has_value());
    auto const stepped = guided.step(1.0, observe(Emrys::methods::unscented(), rangeModel(), z), b);
    ASSERT_TRUE(stepped.has_value());
    EXPECT_TRUE(stepped->accepted);
    EXPECT_GT(guided.state().ess().value(), 2 * bootstrap.state().ess().value());
    Eigen::Vector2d const mean = guided.state().moments().value().mean().head<2>();
    EXPECT_NEAR((mean - Eigen::Vector2d{-20.0, 10.0}).norm(), z(0), 0.5);
}

// After a resampling has left copies, a move separates them: more distinct particles than before
// it, with weights unchanged, and over three sweeps the mean and variances stay where they were to
// within the Monte Carlo error of 5000 particles, about five standard errors.
TEST(ParticleProposals, AMoveSeparatesCopiesAndKeepsTheMoments)
{
    auto seed = std::mt19937_64{8};
    auto resampling = std::mt19937_64{16};
    auto filter = ParticleFilter{makeModel(), drawParticles(5000, seed), upkeep::resample(resampling)};
    auto rng = std::mt19937_64{17};
    auto const fix = observe(Emrys::methods::linearized(), fixModel(0.25), fixAt(1));
    ASSERT_TRUE(filter.step(1.0, fix, rng).has_value());
    ASSERT_TRUE(filter.maintain().has_value());
    std::size_t const copies = distinct(filter.state());
    auto const before = filter.state().moments().value();
    Eigen::ArrayXd const weights = filter.state().logWeights();
    Eigen::Index moves = 0;
    for (int sweep = 0; sweep < 3; ++sweep)
    {
        moves += filter.metropolisMove(fix, rng);
    }
    EXPECT_GT(moves, 5000);
    EXPECT_GT(distinct(filter.state()), copies + 1000);
    EXPECT_TRUE((filter.state().logWeights() == weights).all());
    auto const after = filter.state().moments().value();
    Eigen::Vector4d const deviations = before.covarianceLower().diagonal().cwiseSqrt();
    EXPECT_LT((after.mean() - before.mean()).cwiseQuotient(deviations).cwiseAbs().maxCoeff(), 0.1);
    Eigen::Vector4d const ratio = after.covarianceLower().diagonal().cwiseQuotient(before.covarianceLower().diagonal());
    EXPECT_LT((ratio.array() - 1.0).abs().maxCoeff(), 0.1);
}

// A fixed-step model steps as its continuous model does over its step: the same particles, weights,
// and log-likelihood from the same seed, for the guided and the auxiliary step.
TEST(ParticleProposals, AFixedStepModelStepsAsItsContinuousModel)
{
    auto seed = std::mt19937_64{9};
    auto const particles = drawParticles(400, seed);
    auto const fix = observe(Emrys::methods::linearized(), fixModel(0.25), fixAt(1));
    auto continuous = ParticleFilter{makeModel(), particles};
    auto fixed = ParticleFilter{Emrys::fixedStep(makeModel(), 1.0), particles};
    auto a = std::mt19937_64{18};
    auto b = std::mt19937_64{18};
    auto const byStep = continuous.step(1.0, fix, a);
    auto const byModel = fixed.step(fix, b);
    ASSERT_TRUE(byStep.has_value());
    ASSERT_TRUE(byModel.has_value());
    EXPECT_LT((fixed.state().states() - continuous.state().states()).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_NEAR(byModel->logLikelihood(), byStep->logLikelihood(), 1e-12);
    auto const auxiliaryByStep = continuous.auxiliaryStep(1.0, fix, a);
    auto const auxiliaryByModel = fixed.auxiliaryStep(fix, b);
    ASSERT_TRUE(auxiliaryByStep.has_value());
    ASSERT_TRUE(auxiliaryByModel.has_value());
    EXPECT_LT((fixed.state().states() - continuous.state().states()).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_NEAR(auxiliaryByModel->logLikelihood(), auxiliaryByStep->logLikelihood(), 1e-12);
}

// A measurement no particle explains is rejected, as an update rejects it: the particles move as
// propagate() moves them from the same seed, and the weights are as they were.
TEST(ParticleProposals, ARejectedStepIsAPropagation)
{
    auto seed = std::mt19937_64{10};
    auto const particles = drawParticles(300, seed);
    auto stepped = ParticleFilter{makeModel(), particles};
    auto propagated = ParticleFilter{makeModel(), particles};
    auto a = std::mt19937_64{19};
    auto b = std::mt19937_64{19};
    auto const result = stepped.step(1.0, impossibleFix(fixAt(1)), a);
    propagated.propagate(1.0, b);
    ASSERT_TRUE(result.has_value());
    EXPECT_FALSE(result->accepted);
    EXPECT_EQ(result->logLikelihood(), -std::numeric_limits<double>::infinity());
    EXPECT_EQ(stepped.state().states(), propagated.state().states());
    EXPECT_TRUE((stepped.state().logWeights() == particles.logWeights()).all());
}

// Particles with no weight cannot be stepped: step() and auxiliaryStep() say why, and leave them as they were.
TEST(ParticleProposals, ParticlesWithNoWeightAreAnError)
{
    auto seed = std::mt19937_64{12};
    auto particles = drawParticles(50, seed);
    particles.setLogWeights(Eigen::ArrayXd::Constant(50, -std::numeric_limits<double>::infinity()));
    auto filter = ParticleFilter{makeModel(), particles};
    auto rng = std::mt19937_64{13};
    auto const fix = observe(Emrys::methods::linearized(), fixModel(0.25), fixAt(1));
    EXPECT_EQ(filter.step(1.0, fix, rng).error(), Emrys::NumericError::ZeroSum);
    EXPECT_EQ(filter.auxiliaryStep(1.0, fix, rng).error(), Emrys::NumericError::ZeroSum);
    EXPECT_EQ(filter.state().states(), particles.states());
}

// An auxiliary step whose first stage the look-ahead likelihoods pass but whose second stage no particle explains is
// rejected as a step is: the particles move as propagate() moves them, and the look-ahead likelihoods are divided out
// of the weights again. The likelihood is called once per particle at each stage: at the first stage's centers, at
// the proposals, and at the centers again to divide the look-ahead out. It gives no proposal anything, and the
// centers the same finite value both times.
TEST(ParticleProposals, ARejectedAuxiliaryStepDividesItsLookAheadOut)
{
    auto seed = std::mt19937_64{10};
    auto const particles = drawParticles(300, seed);
    auto stepped = ParticleFilter{makeModel(), particles};
    auto propagated = ParticleFilter{makeModel(), particles};
    int calls = 0;
    auto const lookAheadOnly = observe(
        Emrys::measurementModel(
            Emrys::reads(Emrys::path<Position>),
            Emrys::logLikelihood([&calls](auto const &, auto const &, auto const & x) {
                int const call = calls++;
                return call >= 300 && call < 600 ? -std::numeric_limits<double>::infinity()
                                                 : -0.5 * double(x.squaredNorm());
            })
        ),
        fixAt(1)
    );
    auto a = std::mt19937_64{19};
    auto b = std::mt19937_64{19};
    auto const result = stepped.auxiliaryStep(1.0, lookAheadOnly, a);
    propagated.propagate(1.0, b);
    ASSERT_TRUE(result.has_value());
    EXPECT_FALSE(result->accepted);
    EXPECT_EQ(calls, 900);
    EXPECT_LT((stepped.state().states() - propagated.state().states()).cwiseAbs().maxCoeff(), 1e-12);
    Eigen::ArrayXd const before = particles.logWeights();
    Eigen::ArrayXd const normalized = before - std::log(before.exp().sum());
    EXPECT_LT((stepped.state().logWeights() - normalized).abs().maxCoeff(), 1e-12);
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)

// The record a move reads ends at an update and at a propagation, and holds through one resampling
// but not through roughening: a move after any of those is a programmer error.
TEST(ParticleProposalsDeathTest, AMoveFollowsTheStepOfItsMeasurement)
{
    auto seed = std::mt19937_64{11};
    auto filter = ParticleFilter{makeModel(), drawParticles(100, seed)};
    auto rng = std::mt19937_64{20};
    auto const fix = observe(Emrys::methods::linearized(), fixModel(0.25), fixAt(1));
    EXPECT_DEATH(std::ignore = filter.metropolisMove(fix, rng), "follows the step");
    ASSERT_TRUE(filter.step(1.0, fix, rng).has_value());
    ASSERT_TRUE(filter.update(fix).has_value());
    EXPECT_DEATH(std::ignore = filter.metropolisMove(fix, rng), "follows the step");
    ASSERT_TRUE(filter.step(1.0, fix, rng).has_value());
    filter.propagate(1.0, rng);
    EXPECT_DEATH(std::ignore = filter.metropolisMove(fix, rng), "follows the step");
    ASSERT_TRUE(filter.step(1.0, fix, rng).has_value());
    ASSERT_TRUE(upkeep::roughen(rng, 0.5)(filter.state()).value());
    EXPECT_DEATH(std::ignore = filter.metropolisMove(fix, rng), "other than by a resampling");
    ASSERT_TRUE(filter.step(1.0, fix, rng).has_value());
    ASSERT_TRUE(upkeep::resample(rng)(filter.state()).has_value());
    EXPECT_GE(filter.metropolisMove(fix, rng), 0);
}

#endif
