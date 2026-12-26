// The propagations of the Rao-Blackwellized filters that no other test runs ([rao-blackwellized-core],
// [rb-particle-filter], [imm], [fixed-step-models]). With an uncertain input, such as an accelerometer's
// reading, RbParticleFilter's collapsed moments match the Kalman propagation under both covariance forms
// and under a switching model whose modes share one model, and RbPointMassFilter's cells match a Kalman
// filter or an IMM filter per cell given the same input. A switching model of fixed-step models propagates
// Steps{n} as n steps one at a time and stops at the first that fails. A hybrid particle whose mode
// weights cannot be normalized fails the propagation with the error and leaves the state as it was; a mode
// the chain cannot reach is propagated from its own Gaussian, as under the identity chain. Headers under
// test: Filters/RbParticleFilter.h, Filters/RbPointMassFilter.h, Filters/RbUpdate.h.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GridGaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::ContinuousTimeMarkovChain;
using Emrys::drawParticleGaussian;
using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::ParticleGaussianParams;
using Emrys::PerPointCovariance;
using Emrys::RbParticleFilter;
using Emrys::RbPointMassFilter;
using Emrys::SharedCovariance;
using Emrys::Steps;

namespace methods = Emrys::methods;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

// The specific force an accelerometer reads, an uncertain input of the call.
struct SpecificForce : Linear<2>
{};

struct Steady
{};

struct Maneuvering
{};

struct Mode : Emrys::Named<Steady, Maneuvering>
{};

using State = Composite<Position, Velocity>;
using Rest = ParticleGaussianParams<State, Position>::RestSpace;
using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

constexpr double timeStep = 2.0;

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

GaussianParams<SpecificForce>
makeAccelerometer()
{
    return {Eigen::Vector2d{0.3, -0.1}, Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.1}}};
}

// Position and velocity driven by a measured acceleration, with a little velocity noise of density
// \a density.
auto
accelerometerDriven(double density)
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            Eigen::Matrix<T, 2, 1> const a = Emrys::block<SpecificForce>(inSpace, x);
            Emrys::block<Position>(outSpace, y) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x) + T(dt * dt / 2) * a;
            Emrys::block<Velocity>(outSpace, y) = Emrys::block<Velocity>(inSpace, x) + T(dt) * a;
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<SpecificForce>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(density))
    );
}

// The velocity alone driven by a measured acceleration, for a model over the rest of a grid.
auto
velocityDriven(double density)
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            Eigen::Matrix<T, 2, 1> const a = Emrys::block<SpecificForce>(inSpace, x);
            Emrys::block<Velocity>(outSpace, y) = Emrys::block<Velocity>(inSpace, x) + T(dt) * a;
            return y;
        },
        Emrys::reads(Emrys::path<Velocity>, Emrys::path<SpecificForce>),
        Emrys::writes(Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(density))
    );
}

// Checks moments against a Gaussian's, to within \a sigmas standard errors of \a count independent
// draws, which bound those of Rao-Blackwellized particles.
template <typename Moments, typename Mean, typename Cov>
void
expectMomentsNear(Moments const & sample, Mean const & mean, Cov const & cov, double count, double sigmas)
{
    for (Eigen::Index i = 0; i < mean.size(); ++i)
    {
        EXPECT_NEAR(sample.mean()(i), mean(i), sigmas * std::sqrt(cov(i, i) / count)) << "mean " << i;
        for (Eigen::Index j = 0; j < mean.size(); ++j)
        {
            double const standardError = std::sqrt((cov(i, i) * cov(j, j) + cov(i, j) * cov(i, j)) / count);
            EXPECT_NEAR(sample.covarianceLower()(i, j), cov(i, j), sigmas * standardError) << "cov " << i << ", " << j;
        }
    }
}

// The largest difference between the mode probabilities and the Gaussians of two hybrids.
template <typename Hybrid>
double
distance(Hybrid const & a, Hybrid const & b)
{
    auto const probabilities = [](auto const & hybrid) {
        Eigen::ArrayXd const logP = hybrid.modes().logWeights() - hybrid.modes().logTotalWeight().value();
        return Eigen::ArrayXd{logP.exp()};
    };
    double result = (probabilities(a) - probabilities(b)).matrix().cwiseAbs().maxCoeff();
    for (Eigen::Index m = 0; m < a.size(); ++m)
    {
        result = std::max(result, (a.conditional(m).mean() - b.conditional(m).mean()).cwiseAbs().maxCoeff());
        result = std::max(
            result,
            (a.conditional(m).covarianceLower() - b.conditional(m).covarianceLower()).cwiseAbs().maxCoeff()
        );
    }
    return result;
}

using HybridParticles = ParticleGaussianParams<
    State,
    Position,
    PerPointCovariance,
    Emrys::SharedKernel,
    double,
    Emrys::DefaultAllocator,
    Emrys::HybridGaussian<Rest, Mode>>;

// \a count particles of the Gaussian's draw, each with the mode weights \a modes, except the
// particle \a odd, which has \a oddModes.
HybridParticles
makeHybridParticles(
    Eigen::Index count,
    std::mt19937_64 & rng,
    Emrys::CategoricalParams<Mode> const & modes,
    Eigen::Index odd = -1,
    Emrys::CategoricalParams<Mode> const & oddModes =
        Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Vector2d{0.5, 0.5})
)
{
    auto const initial = drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), count, rng);
    auto hybrids = std::vector<Emrys::HybridGaussianParams<Rest, Mode>>{};
    for (Eigen::Index i = 0; i < initial.size(); ++i)
    {
        hybrids.emplace_back(i == odd ? oddModes : modes, initial.conditional(i));
    }
    return HybridParticles{State{}, initial.particles(), hybrids};
}

auto
persistentChain()
{
    return ContinuousTimeMarkovChain<Mode>::persistent(0.1);
}

Emrys::CategoricalParams<Mode>
priorModes()
{
    return Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Vector2d{0.6, 0.4});
}

}  // namespace

// 40,000 particles moved through a model driven by an uncertain accelerometer reading and by noise of
// its own have collapsed moments within five standard errors of the affine Kalman propagation, under
// the shared covariance, which propagates each mean at the input's mean and takes the covariance from
// the most probable particle, and under a covariance per particle.
TEST(RbPropagation, AnUncertainInputGivesTheKalmanPropagationInDistribution)
{
    constexpr Eigen::Index count = 40000;
    auto const model = accelerometerDriven(0.05);
    auto const expected = Emrys::propagate(methods::linearized(), makeInitial(), model, timeStep, makeAccelerometer());
    auto rng = std::mt19937_64{41};
    auto shared = RbParticleFilter{model, drawParticleGaussian<Position>(makeInitial(), count, rng)};
    static_assert(std::is_same_v<decltype(shared)::StateType::CovarianceType, SharedCovariance>);
    shared.propagate(timeStep, rng, makeAccelerometer());
    expectMomentsNear(
        shared.state().toDensity()->collapsed(),
        expected.mean(),
        expected.covarianceLower(),
        double(count),
        5.0
    );
    auto perPoint =
        RbParticleFilter{model, drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), count, rng)};
    perPoint.propagate(timeStep, rng, makeAccelerometer());
    expectMomentsNear(
        perPoint.state().toDensity()->collapsed(),
        expected.mean(),
        expected.covarianceLower(),
        double(count),
        5.0
    );
}

// With a FixedStepModel the filter moves every particle and its Gaussian as the continuous model over the
// step does, from the same draws, with an uncertain input.
TEST(RbPropagation, AFixedStepModelWithAnInputMatchesTheStep)
{
    auto const model = accelerometerDriven(0.05);
    auto const check = [&](auto covariance) {
        auto rng = std::mt19937_64{43};
        auto const particles = drawParticleGaussian<Position>(makeInitial(), 200, rng, covariance);
        auto continuous = RbParticleFilter{model, particles};
        auto fixed = RbParticleFilter{Emrys::FixedStepModel{model, State{}, timeStep}, particles};
        auto continuousRng = std::mt19937_64{44};
        auto fixedRng = std::mt19937_64{44};
        continuous.propagate(timeStep, continuousRng, makeAccelerometer());
        fixed.propagate(fixedRng, makeAccelerometer());
        EXPECT_TRUE(fixed.state().particles().states().isApprox(continuous.state().particles().states(), 1e-12));
        for (Eigen::Index i = 0; i < fixed.state().size(); ++i)
        {
            EXPECT_TRUE(fixed.state().conditional(i).mean().isApprox(continuous.state().conditional(i).mean(), 1e-12))
                << i;
            EXPECT_TRUE(fixed.state().conditional(i).covarianceLower().isApprox(
                continuous.state().conditional(i).covarianceLower(),
                1e-12
            )) << i;
        }
    };
    check(SharedCovariance{});
    check(PerPointCovariance{});
}

// Under a switching model whose modes share one model, the collapsed moments of 20,000 hybrid particles
// moved through it with an uncertain input match the Kalman propagation, since the modes never part.
TEST(RbPropagation, HybridParticlesWithAnInputGiveTheKalmanPropagationInDistribution)
{
    constexpr Eigen::Index count = 20000;
    auto const model = accelerometerDriven(0.05);
    auto const expected = Emrys::propagate(methods::linearized(), makeInitial(), model, timeStep, makeAccelerometer());
    auto rng = std::mt19937_64{45};
    auto filter = RbParticleFilter{persistentChain(), model, makeHybridParticles(count, rng, priorModes())};
    ASSERT_TRUE(filter.propagate(timeStep, rng, makeAccelerometer()));
    expectMomentsNear(
        filter.state().toDensity()->collapsed(),
        expected.mean(),
        expected.covarianceLower(),
        double(count),
        5.0
    );
}

// Over a switching model of fixed-step models with an uncertain input, Steps{3} is three steps of
// propagate(), bitwise, and a fixed step matches the continuous model's.
TEST(RbPropagation, StepsOfHybridParticlesAreStepsOneAtATime)
{
    auto rngSetup = std::mt19937_64{46};
    auto const particles = makeHybridParticles(50, rngSetup, priorModes());
    auto const motion = Emrys::byMode<Mode>(
        Emrys::when<Steady>(Emrys::FixedStepModel{accelerometerDriven(0.01), State{}, timeStep}),
        Emrys::when<Maneuvering>(Emrys::FixedStepModel{accelerometerDriven(2.0), State{}, timeStep})
    );
    auto stepped = RbParticleFilter{persistentChain(), motion, particles};
    auto once = stepped;
    auto steppedRng = std::mt19937_64{47};
    auto onceRng = std::mt19937_64{47};
    ASSERT_TRUE(stepped.propagate(steppedRng, Steps{3}, makeAccelerometer()));
    for (int k = 0; k < 3; ++k)
    {
        ASSERT_TRUE(once.propagate(onceRng, makeAccelerometer()));
    }
    EXPECT_EQ(stepped.state().particles().states(), once.state().particles().states());
    for (Eigen::Index i = 0; i < stepped.state().size(); ++i)
    {
        EXPECT_EQ(distance(stepped.state().conditional(i), once.state().conditional(i)), 0.0) << i;
    }
    EXPECT_EQ(steppedRng(), onceRng());

    auto continuous = RbParticleFilter{
        persistentChain(),
        Emrys::byMode<Mode>(
            Emrys::when<Steady>(accelerometerDriven(0.01)),
            Emrys::when<Maneuvering>(accelerometerDriven(2.0))
        ),
        particles
    };
    auto continuousRng = std::mt19937_64{47};
    for (int k = 0; k < 3; ++k)
    {
        ASSERT_TRUE(continuous.propagate(timeStep, continuousRng, makeAccelerometer()));
    }
    for (Eigen::Index i = 0; i < continuous.state().size(); ++i)
    {
        EXPECT_LE(distance(stepped.state().conditional(i), continuous.state().conditional(i)), 1e-9) << i;
    }
    EXPECT_TRUE(stepped.state().particles().states().isApprox(continuous.state().particles().states(), 1e-9));
}

// With a mode that has no density, Steps{3} stops at the first step, which fails with NotPositiveDefinite
// and leaves the particles and their hybrids as they were.
TEST(RbPropagation, StepsOfHybridParticlesStopAtTheFirstStepThatFails)
{
    auto rngSetup = std::mt19937_64{48};
    auto const initial = drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 6, rngSetup);
    auto hybrids = std::vector<Emrys::HybridGaussianParams<Rest, Mode>>{};
    for (Eigen::Index i = 0; i < initial.size(); ++i)
    {
        hybrids.emplace_back(priorModes(), initial.conditional(i));
        hybrids.back().setConditional(1, GaussianParams<Rest>{Rest{}, Eigen::Vector2d{1, 0}, Eigen::Matrix2d::Zero()});
    }
    auto filter = RbParticleFilter{
        ContinuousTimeMarkovChain<Mode>{},
        Emrys::byMode<Mode>(
            Emrys::when<Steady>(Emrys::FixedStepModel{ConstantVelocity<Position, Velocity>{0.01}, State{}, 1.0}),
            Emrys::when<Maneuvering>(Emrys::FixedStepModel{ConstantVelocity<Position, Velocity>{0.0}, State{}, 1.0})
        ),
        HybridParticles{State{}, initial.particles(), hybrids}
    };
    auto const before = filter.state();
    auto rng = std::mt19937_64{49};
    auto const moved = filter.propagate(rng, Steps{3});
    ASSERT_FALSE(moved);
    EXPECT_EQ(moved.error(), Emrys::NumericError::NotPositiveDefinite);
    EXPECT_EQ(filter.state().particles().states(), before.particles().states());
    for (Eigen::Index i = 0; i < before.size(); ++i)
    {
        EXPECT_EQ(distance(filter.state().conditional(i), before.conditional(i)), 0.0) << i;
    }
}

// A hybrid particle whose mode weights cannot be normalized fails the propagation with the weights' error
// and leaves the particles and hybrids as they were: ZeroSum for weights that are all zero, NonFinite for
// a NaN.
TEST(RbPropagation, HybridParticlesWhoseModeWeightsFailReturnTheError)
{
    double const none = -std::numeric_limits<double>::infinity();
    double const nan = std::numeric_limits<double>::quiet_NaN();
    auto const cases = std::vector<std::pair<Eigen::Array2d, Emrys::NumericError>>{
        {Eigen::Array2d{none, none}, Emrys::NumericError::ZeroSum},
        {Eigen::Array2d{0.0, nan}, Emrys::NumericError::NonFinite}
    };
    for (auto const & [logWeights, error] : cases)
    {
        auto rngSetup = std::mt19937_64{50};
        auto const bad = Emrys::CategoricalParams<Mode>{Mode{}, logWeights};
        auto filter = RbParticleFilter{
            persistentChain(),
            ConstantVelocity<Position, Velocity>{0.1},
            makeHybridParticles(8, rngSetup, priorModes(), 3, bad)
        };
        auto const before = filter.state();
        auto rng = std::mt19937_64{51};
        auto const moved = filter.propagate(1.0, rng);
        ASSERT_FALSE(moved);
        EXPECT_EQ(moved.error(), error);
        EXPECT_EQ(filter.state().particles().states(), before.particles().states());
        for (Eigen::Index i = 0; i < before.size(); ++i)
        {
            if (i != 3)
            {
                EXPECT_EQ(distance(filter.state().conditional(i), before.conditional(i)), 0.0) << i;
            }
        }
    }
}

// With a chain that leaves mode 1 for mode 0 and a state in mode 0 alone, mode 1 is a mode the chain
// cannot reach: it keeps probability zero, is propagated from its own Gaussian, and the propagation
// succeeds, as under the identity chain, which the two filters match, particle by particle.
TEST(RbPropagation, AModeTheChainCannotReachIsPropagatedFromItsOwnGaussian)
{
    auto const modes = Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Vector2d{1.0, 0.0});
    auto rngSetup = std::mt19937_64{52};
    auto const particles = makeHybridParticles(10, rngSetup, modes);
    auto const motion = Emrys::byMode<Mode>(
        Emrys::when<Steady>(ConstantVelocity<Position, Velocity>{0.01}),
        Emrys::when<Maneuvering>(ConstantVelocity<Position, Velocity>{2.0})
    );
    auto const leaving = ContinuousTimeMarkovChain<Mode>::create(Eigen::Matrix2d{{0, 0}, {0.5, 0}}).value();
    auto leaves = RbParticleFilter{leaving, motion, particles};
    auto stays = RbParticleFilter{ContinuousTimeMarkovChain<Mode>{}, motion, particles};
    auto leavesRng = std::mt19937_64{53};
    auto staysRng = std::mt19937_64{53};
    ASSERT_TRUE(leaves.propagate(1.0, leavesRng));
    ASSERT_TRUE(stays.propagate(1.0, staysRng));
    EXPECT_TRUE(leaves.state().particles().states().isApprox(stays.state().particles().states(), 1e-12));
    for (Eigen::Index i = 0; i < leaves.state().size(); ++i)
    {
        auto const & hybrid = leaves.state().conditional(i);
        EXPECT_EQ(hybrid.modes().logWeight(1), -std::numeric_limits<double>::infinity()) << i;
        EXPECT_LE(distance(hybrid, stays.state().conditional(i)), 1e-12) << i;
    }
}

namespace
{

constexpr Eigen::Index cellCount = 9;

auto
makeGrid()
{
    return Emrys::regularGrid<State, Position>(Eigen::Vector2d{-1.0, -1.0}, Eigen::Vector2d{1.0, 1.0}, {3, 3});
}

GaussianParams<Rest>
initialRest()
{
    return {Rest{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}};
}

}  // namespace

// Each cell's Gaussian after three steps with an uncertain input is a Kalman filter's on the rest with
// the same input, under the shared covariance, which propagates every mean through the model with the
// input, and under a covariance per cell.
TEST(RbPropagation, CellsPropagateWithAnInputAsAKalmanFilterPerCellDoes)
{
    auto const model = velocityDriven(0.05);
    auto const check = [&](auto covariance) {
        auto filter = RbPointMassFilter{model, Emrys::GridGaussianParams{makeGrid(), initialRest(), covariance}};
        auto kalman = KalmanFilter{model, initialRest()};
        for (int k = 0; k < 3; ++k)
        {
            filter.propagate(timeStep, makeAccelerometer());
            kalman.propagate(timeStep, makeAccelerometer());
        }
        for (Eigen::Index c = 0; c < cellCount; ++c)
        {
            EXPECT_TRUE(filter.state().conditional(c).mean().isApprox(kalman.state().mean(), 1e-12)) << c;
            EXPECT_TRUE(
                filter.state().conditional(c).covarianceLower().isApprox(kalman.state().covarianceLower(), 1e-12)
            ) << c;
        }
    };
    check(SharedCovariance{});
    check(PerPointCovariance{});
}

// A fixed-step model over the rest takes the input as the continuous one does, and
// propagate(Steps{3}) is three calls of propagate(), under both covariance forms.
TEST(RbPropagation, CellsOfAFixedStepModelWithAnInputTakeTheSteps)
{
    auto const model = velocityDriven(0.05);
    auto const grid = makeGrid();
    auto const check = [&](auto covariance) {
        auto continuous = RbPointMassFilter{model, Emrys::GridGaussianParams{grid, initialRest(), covariance}};
        auto fixed = RbPointMassFilter{
            Emrys::FixedStepModel{model, grid.restSpace(), timeStep},
            Emrys::GridGaussianParams{grid, initialRest(), covariance}
        };
        auto once = fixed;
        for (int k = 0; k < 3; ++k)
        {
            continuous.propagate(timeStep, makeAccelerometer());
            once.propagate(makeAccelerometer());
        }
        fixed.propagate(Steps{3}, makeAccelerometer());
        for (Eigen::Index c = 0; c < cellCount; ++c)
        {
            EXPECT_EQ(fixed.state().conditional(c).mean(), once.state().conditional(c).mean()) << c;
            EXPECT_EQ(fixed.state().conditional(c).covarianceLower(), once.state().conditional(c).covarianceLower())
                << c;
            EXPECT_TRUE(fixed.state().conditional(c).mean().isApprox(continuous.state().conditional(c).mean(), 1e-12))
                << c;
        }
    };
    check(SharedCovariance{});
    check(PerPointCovariance{});
}

// Under a switching model, each hybrid cell propagates with an uncertain input as an IMM filter does, and a
// switching model of fixed-step models takes the same steps, one at a time and as Steps{3}.
TEST(RbPropagation, HybridCellsPropagateWithAnInputAsAnImmFilterDoes)
{
    auto const chain = persistentChain();
    auto const motion =
        Emrys::byMode<Mode>(Emrys::when<Steady>(velocityDriven(0.01)), Emrys::when<Maneuvering>(velocityDriven(2.0)));
    auto const fixedMotion = Emrys::byMode<Mode>(
        Emrys::when<Steady>(Emrys::FixedStepModel{velocityDriven(0.01), makeGrid().restSpace(), timeStep}),
        Emrys::when<Maneuvering>(Emrys::FixedStepModel{velocityDriven(2.0), makeGrid().restSpace(), timeStep})
    );
    auto hybrid = Emrys::HybridGaussianParams<Rest, Mode>{priorModes(), initialRest()};
    hybrid.setConditional(
        1,
        GaussianParams<Rest>{Rest{}, Eigen::Vector2d{-0.5, 1.5}, 3.0 * Eigen::Matrix2d::Identity()}
    );
    auto cells = RbPointMassFilter{chain, motion, Emrys::GridGaussianParams{makeGrid(), hybrid}};
    auto fixedCells = RbPointMassFilter{chain, fixedMotion, Emrys::GridGaussianParams{makeGrid(), hybrid}};
    auto stepped = fixedCells;
    auto imm = Emrys::ImmFilter{chain, motion, hybrid};
    for (int k = 0; k < 3; ++k)
    {
        cells.propagate(timeStep, makeAccelerometer());
        fixedCells.propagate(makeAccelerometer());
        imm.propagate(timeStep, makeAccelerometer());
    }
    stepped.propagate(Steps{3}, makeAccelerometer());
    for (Eigen::Index c = 0; c < cellCount; ++c)
    {
        EXPECT_LE(distance(cells.state().conditional(c), imm.state()), 1e-12) << c;
        EXPECT_LE(distance(fixedCells.state().conditional(c), imm.state()), 1e-12) << c;
        EXPECT_EQ(distance(stepped.state().conditional(c), fixedCells.state().conditional(c)), 0.0) << c;
    }
}

// setState() of a hybrid filter with another number of particles rebuilds the store of the posterior
// hybrids at the new count: after it the filter propagates as one built on the new state does, particle
// by particle and bitwise.
TEST(RbPropagation, SetStateOfAHybridFilterTakesAnotherNumberOfParticles)
{
    auto rngSetup = std::mt19937_64{54};
    auto const motion = Emrys::byMode<Mode>(
        Emrys::when<Steady>(ConstantVelocity<Position, Velocity>{0.01}),
        Emrys::when<Maneuvering>(ConstantVelocity<Position, Velocity>{2.0})
    );
    auto filter = RbParticleFilter{persistentChain(), motion, makeHybridParticles(10, rngSetup, priorModes())};
    auto const replacement = makeHybridParticles(40, rngSetup, priorModes());
    auto reference = RbParticleFilter{persistentChain(), motion, replacement};
    auto rng = std::mt19937_64{55};
    ASSERT_TRUE(filter.propagate(1.0, rng));
    filter.setState(replacement);
    ASSERT_EQ(filter.state().size(), 40);
    auto filterRng = std::mt19937_64{56};
    auto referenceRng = std::mt19937_64{56};
    ASSERT_TRUE(filter.propagate(1.0, filterRng));
    ASSERT_TRUE(reference.propagate(1.0, referenceRng));
    EXPECT_EQ(filter.state().particles().states(), reference.state().particles().states());
    for (Eigen::Index i = 0; i < 40; ++i)
    {
        EXPECT_EQ(distance(filter.state().conditional(i), reference.state().conditional(i)), 0.0) << i;
    }
}
