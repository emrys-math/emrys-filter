// EMRYS_FILTER_ASSERT defined as a statement (Core/Macros.h) that counts its failures and returns: the evidence for the
// assertion hook of [embedded-builds], since the common do-while shape of an override compiles with every header and
// fires where the default would (DiscreteProduct::value() was the one use inside an expression; valueOf() now asserts
// each index given by at()), and for [value-preconditions], that after each assertion on a value the program received
// or computed, a build without assertions stays defined, returns, and reads no error as a value. The cases run by
// layer: indices, coordinates, and sizes that do not fit a space; a negative time step [time-steps]; a chi-squared
// quantile or a confidence outside (0, 1); the resamplers given negative or NaN weights; a product of overlapping
// factors; non-finite observations, a negative iteration tolerance, and a negative alternative weight; the mixture and
// Rao-Blackwellized filters given weights that cannot be normalized, which return a WeightError ([update-outcomes]), a
// component whose mean holds a NaN, and a hybrid particle with no density for its drawn mode; and the smoothers given
// a latest state they cannot use, a mode the propagation rules out, and NaN weights in the most probable sequence. The
// test is its own executable because the override changes the body of every inline function that asserts, and every
// translation unit of a program must agree on those.

namespace AssertOverride
{
inline int failures = 0;
}

#define EMRYS_FILTER_ASSERT(x)          \
    do                                  \
    {                                   \
        if (!(x))                       \
        {                               \
            ++AssertOverride::failures; \
        }                               \
    }                                   \
    while (false)

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include "user_policies.h"

#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

using Mode = Emrys::DiscreteProduct<Emrys::Finite<3>, Emrys::Finite<4>>;

// The override is the one the library sees, and a value in range fails nothing. The flat index
// is 2 * 4 + 1, with the last axis varying fastest.
TEST(AssertOverride, ValueInRangeFailsNothing)
{
    AssertOverride::failures = 0;
    auto const mode = Mode{};
    EXPECT_EQ(mode.value({2, 1}), 9);
    EXPECT_EQ(AssertOverride::failures, 0);
}

// Each coordinate out of range fails once. The override returns rather than halting, so value()
// goes on to compute an index, which the test ignores.
TEST(AssertOverride, EachCoordinateOutOfRangeFailsOnce)
{
    AssertOverride::failures = 0;
    auto const mode = Mode{};
    static_cast<void>(mode.value({3, 1}));
    EXPECT_EQ(AssertOverride::failures, 1);
    static_cast<void>(mode.value({-1, 4}));
    EXPECT_EQ(AssertOverride::failures, 3);
}

struct Row : Emrys::Finite<3>
{};

struct Column : Emrys::Finite<4>
{};

// An index out of range in at() fails once in valueOf(), and indices in range fail nothing: the
// flat index of (2, 1) is 2 * 4 + 1.
TEST(AssertOverride, IndexOutOfRangeFailsOnce)
{
    using Grid = Emrys::DiscreteProduct<Row, Column>;
    AssertOverride::failures = 0;
    EXPECT_EQ(Emrys::valueOf(Grid{}, Emrys::at<Row>(2), Emrys::at<Column>(1)), 9);
    EXPECT_EQ(AssertOverride::failures, 0);
    static_cast<void>(Emrys::valueOf(Grid{}, Emrys::at<Grid>(2, 4)));
    EXPECT_EQ(AssertOverride::failures, 1);
}

// The sizes a space is given fail where they do not fit it: a run-time cardinality of none or
// past its bound, a flat value past a product's cardinality, a resizable coordinate past its
// bound, and operands of different numbers of columns, neither of them a single column.
TEST(AssertOverride, SizesThatDoNotFitTheSpaceFail)
{
    AssertOverride::failures = 0;
    std::ignore = Emrys::Finite<Eigen::Dynamic, 4>{4};
    EXPECT_EQ(AssertOverride::failures, 0);
    std::ignore = Emrys::Finite<Eigen::Dynamic, 4>{0};
    EXPECT_EQ(AssertOverride::failures, 1);
    std::ignore = Emrys::Finite<Eigen::Dynamic, 4>{5};
    EXPECT_EQ(AssertOverride::failures, 2);

    AssertOverride::failures = 0;
    std::ignore = Mode{}.coordinates(11);
    EXPECT_EQ(AssertOverride::failures, 0);
    std::ignore = Mode{}.coordinates(12);
    std::ignore = Mode{}.coordinates(-1);
    EXPECT_EQ(AssertOverride::failures, 2);

    AssertOverride::failures = 0;
    auto coordinates = Emrys::Linear<Eigen::Dynamic, 4>{};
    coordinates.resize(4);
    EXPECT_EQ(AssertOverride::failures, 0);
    coordinates.resize(5);
    coordinates.resize(-1);
    EXPECT_EQ(AssertOverride::failures, 2);

    AssertOverride::failures = 0;
    using Columns = Emrys::internal::PairedColumns<Eigen::MatrixXd, Eigen::MatrixXd>;
    EXPECT_EQ(Columns::count(Eigen::MatrixXd(2, 3), Eigen::MatrixXd(2, 3)), 3);
    EXPECT_EQ(AssertOverride::failures, 0);
    std::ignore = Columns::count(Eigen::MatrixXd(2, 3), Eigen::MatrixXd(2, 2));
    EXPECT_EQ(AssertOverride::failures, 1);
}

struct Position : Emrys::Linear<1>
{};

struct Velocity : Emrys::Linear<1>
{};

struct Inlier
{};

struct Outlier
{};

struct Sensor : Emrys::Named<Inlier, Outlier>
{};

// A negative step fails where it enters, as a number or as a duration, and a step of zero fails
// nothing: internal::toScalarTime() asserts it for every entry point that takes a step
// [time-steps]. The override returns, so the propagation goes on with the negative step, and the step,
// already a scalar, passes through the conversion again inside the propagation and fails there
// too; the default assertion would have stopped at the first.
TEST(AssertOverride, NegativeTimeStepFails)
{
    using namespace std::chrono_literals;
    using State = Emrys::Composite<Position, Velocity>;
    auto const model = Emrys::ConstantVelocity<Position, Velocity>{0.1};
    auto filter = Emrys::KalmanFilter{
        model,
        Emrys::GaussianParams<State>{State{}, Eigen::Vector2d{0.0, 1.0}, Eigen::Matrix2d::Identity()}
    };
    AssertOverride::failures = 0;
    filter.propagate(0.0);
    EXPECT_EQ(AssertOverride::failures, 0);
    filter.propagate(-0.1);
    int const afterNumber = AssertOverride::failures;
    EXPECT_GT(afterNumber, 0);
    filter.propagate(-100ms);
    EXPECT_GT(AssertOverride::failures, afterNumber);
}

// A probability outside (0, 1) fails, and where the assertion returns, the quantile returns the
// limit rather than looping: reductions::gate(95.0) reached the loop.
TEST(AssertOverride, ChiSquaredQuantileOutsideTheUnitIntervalReturns)
{
    double const infinity = std::numeric_limits<double>::infinity();
    AssertOverride::failures = 0;
    EXPECT_EQ(Emrys::chiSquaredQuantile<double>(1.0, 2.0), infinity);
    EXPECT_EQ(Emrys::chiSquaredQuantile<double>(95.0, 2.0), infinity);
    EXPECT_EQ(Emrys::chiSquaredQuantile<double>(0.0, 2.0), 0.0);
    EXPECT_TRUE(std::isnan(Emrys::chiSquaredQuantile<double>(0.5, -1.0)));
    EXPECT_EQ(AssertOverride::failures, 4);
}

// A negative weight fails before the residual resampler counts its copies, and the count it then
// takes is none, not a negative number converted to std::size_t.
TEST(AssertOverride, ResidualResamplerTakesNoCopiesOfANegativeWeight)
{
    auto const weights = std::vector<double>{-1.0, 2.0, 1.0};
    auto ancestors = std::vector<Eigen::Index>(4);
    auto scratch = std::vector<double>(weights.size() + ancestors.size());
    auto rng = std::mt19937_64{3};
    AssertOverride::failures = 0;
    Emrys::resamplers::residual()(
        std::span<double const>{weights},
        std::span<Eigen::Index>{ancestors},
        rng,
        std::span<double>{scratch}
    );
    EXPECT_GT(AssertOverride::failures, 0);
    for (Eigen::Index const ancestor : ancestors)
    {
        EXPECT_GE(ancestor, 0);
        EXPECT_LT(ancestor, 3);
    }
}

// NaN weights fail, and where the assertion returns every ancestor is still written and in range
// [value-preconditions]: one NaN in a later chunk, and every weight NaN, so that no weight is
// positive, under each resampler, sequentially and under a parallel policy. Every weight NaN once
// gave ancestors of -1 under a policy, and the parallel residual resampler converted the NaN
// counts to integers.
template <typename R>
void
checkNanWeightsGiveAncestorsInRange(R const & resampler)
{
    auto const count = std::size_t(2 * Emrys::internal::chunkSize + 3);
    auto oneNan = std::vector<double>(count, 1.0);
    oneNan[std::size_t(Emrys::internal::chunkSize + 1)] = std::numeric_limits<double>::quiet_NaN();
    auto allNan = std::vector<double>(count, std::numeric_limits<double>::quiet_NaN());
    for (auto const * weights : {&oneNan, &allNan})
    {
        for (bool const parallel : {false, true})
        {
            auto ancestors = std::vector<Eigen::Index>(50, -1);
            auto rng = std::mt19937_64{5};
            AssertOverride::failures = 0;
            if (parallel)
            {
                resampler(
                    EmrysTest::ThreadsPolicy{},
                    std::span<double const>{*weights},
                    std::span<Eigen::Index>{ancestors},
                    rng
                );
            }
            else
            {
                resampler(std::span<double const>{*weights}, std::span<Eigen::Index>{ancestors}, rng);
            }
            EXPECT_GT(AssertOverride::failures, 0) << (parallel ? "parallel" : "sequential");
            for (Eigen::Index const ancestor : ancestors)
            {
                EXPECT_GE(ancestor, 0) << (parallel ? "parallel" : "sequential");
                EXPECT_LT(ancestor, Eigen::Index(count)) << (parallel ? "parallel" : "sequential");
            }
        }
    }
}

TEST(AssertOverride, NanWeightsGiveAncestorsInRange)
{
    checkNanWeightsGiveAncestorsInRange(Emrys::resamplers::multinomial());
    checkNanWeightsGiveAncestorsInRange(Emrys::resamplers::stratified());
    checkNanWeightsGiveAncestorsInRange(Emrys::resamplers::systematic());
    checkNanWeightsGiveAncestorsInRange(Emrys::resamplers::residual());
    checkNanWeightsGiveAncestorsInRange(Emrys::resamplers::residual(Emrys::resamplers::systematic()));
}

// A unit-variance fix of the position at 0.5.
auto
positionFix()
{
    auto const model = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix<double, 1, 1>{1.0})),
        Emrys::additiveNoise(
            Emrys::GaussianParams<Emrys::Linear<1>>{Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{1.0}}
        )
    );
    return Emrys::observe(Emrys::methods::linearized(), model, Eigen::Matrix<double, 1, 1>{0.5});
}

// A Gaussian mixture filter's weights that cannot be normalized are an error, not an assertion, whether it
// collapses each component's update or keeps every branch of noise with an outlier component: the update returns
// the WeightError and the components are kept ([update-outcomes]).
TEST(AssertOverride, MixtureFilterReturnsTheErrorOfWeightsThatCannotBeNormalized)
{
    double const zero = -std::numeric_limits<double>::infinity();
    auto mixture = Emrys::GaussianMixtureParams<Position>{Position{}};
    mixture.add(zero, Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{1.0});
    mixture.add(zero, Eigen::Matrix<double, 1, 1>{1.0}, Eigen::Matrix<double, 1, 1>{1.0});
    auto filter = Emrys::GaussianMixtureFilter{Emrys::Constant<Position>{}, mixture};
    AssertOverride::failures = 0;
    auto const collapsed = filter.update(positionFix());
    EXPECT_EQ(AssertOverride::failures, 0);
    ASSERT_FALSE(collapsed);
    EXPECT_EQ(collapsed.error(), Emrys::WeightError::ZeroSum);
    AssertOverride::failures = 0;
    using Vector1 = Eigen::Matrix<double, 1, 1>;
    auto noise = Emrys::GaussianMixtureParams<Emrys::Linear<1>>{Emrys::Linear<1>{}};
    noise.add(std::log(0.9), Vector1{0.0}, Vector1{1.0});
    noise.add(std::log(0.1), Vector1{0.0}, Vector1{100.0});
    auto const robust = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Vector1{1.0})),
        Emrys::additiveNoise(std::move(noise))
    );
    auto const kept =
        filter.update(Emrys::observe(Emrys::methods::linearized(), robust, Vector1{0.5}), Emrys::reductions::keep());
    EXPECT_EQ(AssertOverride::failures, 0);
    ASSERT_FALSE(kept);
    EXPECT_EQ(kept.error(), Emrys::WeightError::ZeroSum);
    EXPECT_EQ(filter.state().size(), 2);
}

// The same for a Rao-Blackwellized particle filter: its particles' weights are left as they were.
TEST(AssertOverride, RbParticleFilterReturnsTheErrorOfWeightsThatCannotBeNormalized)
{
    double const zero = -std::numeric_limits<double>::infinity();
    using State = Emrys::Composite<Position, Velocity>;
    auto const joint = Emrys::GaussianParams<State>{State{}, Eigen::Vector2d{0.0, 1.0}, Eigen::Matrix2d::Identity()};
    auto rng = std::mt19937_64{1};
    auto const drawn = Emrys::drawParticleGaussian<Position>(joint, 2, rng);
    using RbState = std::remove_cvref_t<decltype(drawn)>;
    auto const dead = RbState{
        State{},
        typename RbState::ParticlesType{Position{}, Eigen::RowVector2d{0.0, 1.0}, Eigen::Array2d{zero, zero}},
        drawn.conditional(0)
    };
    auto filter = Emrys::RbParticleFilter{Emrys::ConstantVelocity<Position, Velocity>{0.1}, dead};
    AssertOverride::failures = 0;
    auto const result = filter.update(positionFix());
    EXPECT_EQ(AssertOverride::failures, 0);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error(), Emrys::WeightError::ZeroSum);
    EXPECT_EQ(filter.state().logWeights()(0), zero);
}

// A component whose mean holds a NaN has a log-likelihood that is NaN while its innovation covariance stays positive
// definite, so its update reports no error. MixtureFilter::update() keeps the assertion that an accepted component
// keeps a nonzero weight, and a build without assertions returns: under Collapse the update is accepted, the NaN
// component's weight is NaN and the evidence is NaN, and the weights of the others are as the reweighting left them,
// not normalized; the next update returns the WeightError of those weights, and the mixture can still be propagated.
// Under Keep, noise of one component gives one branch, which is the component updated, as under Collapse; the branches
// of mixture noise fail the posterior's normalization, so the measurement is rejected with the weights and components
// as they were. The two routes differ, and neither is undefined.
TEST(AssertOverride, MixtureFilterWithANanComponentMeanReturnsThroughCollapseAndKeep)
{
    double const nan = std::numeric_limits<double>::quiet_NaN();
    using Vector1 = Eigen::Matrix<double, 1, 1>;
    auto mixture = Emrys::GaussianMixtureParams<Position>{Position{}};
    mixture.add(std::log(0.5), Vector1{0.0}, Vector1{1.0});
    mixture.add(std::log(0.5), Vector1{nan}, Vector1{1.0});

    auto collapsing = Emrys::GaussianMixtureFilter{Emrys::Constant<Position>{}, mixture};
    AssertOverride::failures = 0;
    auto const collapsed = collapsing.update(positionFix());
    EXPECT_EQ(AssertOverride::failures, 1);
    ASSERT_TRUE(collapsed);
    EXPECT_TRUE(collapsed->accepted);
    EXPECT_TRUE(std::isnan(collapsed->logLikelihood()));
    ASSERT_EQ(collapsing.state().size(), 2);
    EXPECT_TRUE(std::isfinite(collapsing.state()[0].logWeight));
    EXPECT_TRUE(std::isnan(collapsing.state()[1].logWeight));
    AssertOverride::failures = 0;
    auto const again = collapsing.update(positionFix());
    ASSERT_FALSE(again);
    EXPECT_EQ(again.error(), Emrys::WeightError::NonFinite);
    EXPECT_EQ(AssertOverride::failures, 0);
    collapsing.propagate(1.0);
    EXPECT_EQ(collapsing.state().size(), 2);

    auto keeping = Emrys::GaussianMixtureFilter{Emrys::Constant<Position>{}, mixture};
    AssertOverride::failures = 0;
    auto noise = Emrys::GaussianMixtureParams<Emrys::Linear<1>>{Emrys::Linear<1>{}};
    noise.add(std::log(0.9), Vector1{0.0}, Vector1{1.0});
    noise.add(std::log(0.1), Vector1{0.0}, Vector1{9.0});
    auto const robust = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Vector1{1.0})),
        Emrys::additiveNoise(std::move(noise))
    );
    auto const kept =
        keeping.update(Emrys::observe(Emrys::methods::linearized(), robust, Vector1{0.5}), Emrys::reductions::keep());
    EXPECT_EQ(AssertOverride::failures, 0);
    ASSERT_TRUE(kept);
    EXPECT_FALSE(kept->accepted);
    EXPECT_FALSE(kept->components[0].accepted);
    EXPECT_FALSE(kept->components[1].accepted);
    ASSERT_EQ(keeping.state().size(), 2);
    EXPECT_EQ(keeping.state()[0].logWeight, std::log(0.5));
    EXPECT_EQ(keeping.state()[1].logWeight, std::log(0.5));
    EXPECT_EQ(keeping.state()[0].component.mean(), Vector1{0.0});
    EXPECT_TRUE(std::isnan(keeping.state()[1].component.mean()(0)));

    auto keepingOne = Emrys::GaussianMixtureFilter{Emrys::Constant<Position>{}, mixture};
    AssertOverride::failures = 0;
    auto const one = keepingOne.update(positionFix(), Emrys::reductions::keep());
    EXPECT_EQ(AssertOverride::failures, 1);
    ASSERT_TRUE(one);
    EXPECT_TRUE(one->accepted);
    EXPECT_TRUE(std::isnan(keepingOne.state()[1].logWeight));
}

// A Gamma's shape or scale that is not positive and finite fails in each factory, and the Gamma
// built without the assertion draws NaN on that coordinate, and a number on the other, rather than
// calling std::gamma_distribution, whose parameters are its preconditions [checked-factories].
TEST(AssertOverride, GammaOfInvalidParametersFailsAndDrawsNaN)
{
    AssertOverride::failures = 0;
    auto const gamma = Emrys::Gamma<Emrys::Linear<2>>::fromShapeAndScale(Eigen::Vector2d{-1.0, 2.0}, 1.0);
    EXPECT_EQ(AssertOverride::failures, 1);
    auto rng = std::mt19937{5};
    auto const draws = Emrys::drawSamples(gamma, 3, rng).collect();
    EXPECT_TRUE(draws.row(0).array().isNaN().all());
    EXPECT_TRUE(draws.row(1).array().isFinite().all());
    EXPECT_TRUE(std::isnan(Emrys::drawSample(gamma, rng)(0)));

    AssertOverride::failures = 0;
    std::ignore = Emrys::Gamma<Position>::fromMeanAndStdDev(1.0, std::numeric_limits<double>::quiet_NaN());
    std::ignore = Emrys::Gamma<Position>::exponential(0.0);
    std::ignore = Emrys::Gamma<Position>::chiSquared(-2.0);
    EXPECT_EQ(AssertOverride::failures, 3);
}

// A box whose bounds are not finite, whose upper bound is not above its lower one, or whose interval
// on an angle is wider than its period fails, and the box is built; a persistent chain's
// probability of staying outside [0, 1] fails, and the chain is built [checked-factories].
TEST(AssertOverride, BoxAndPersistentChainOutsideTheirRangesFail)
{
    struct Heading : Emrys::RadiansPi<>
    {};

    using Vector1 = Eigen::Matrix<double, 1, 1>;
    AssertOverride::failures = 0;
    std::ignore = Emrys::Uniform<Position>::fromLowerAndUpper(Vector1{1.0}, Vector1{1.0});
    std::ignore =
        Emrys::Uniform<Position>::fromLowerAndUpper(Vector1{0.0}, Vector1{std::numeric_limits<double>::infinity()});
    std::ignore = Emrys::Uniform<Heading>::fromLowerAndUpper(Vector1{-4.0}, Vector1{4.0});
    EXPECT_EQ(AssertOverride::failures, 3);

    AssertOverride::failures = 0;
    std::ignore = Emrys::MarkovChain<Mode>::persistent(1.5);
    std::ignore = Emrys::MarkovChain<Mode>::persistent(std::numeric_limits<double>::quiet_NaN());
    EXPECT_EQ(AssertOverride::failures, 2);
}

// Two factors over the same block fail the product's partition, though their dimensions add up to
// the space's.
TEST(AssertOverride, ProductOfOverlappingFactorsFails)
{
    using State = Emrys::Composite<Position, Velocity>;
    auto const factor =
        Emrys::GaussianParams<Position>{Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{1.0}};
    AssertOverride::failures = 0;
    std::ignore = Emrys::Product{State{}, Emrys::on<Position>(factor), Emrys::on<Position>(factor)};
    EXPECT_EQ(AssertOverride::failures, 1);
}

// A confidence outside (0, 1) fails in scaleToConfidence() and contains() of each form, besides
// the failure of the chi-squared quantile they call, and where the assertion returns they return:
// a covariance scaled by the quantile's limit, and a region of that limit.
TEST(AssertOverride, ConfidenceOutsideTheUnitIntervalFailsAndReturns)
{
    auto const one = Eigen::Matrix<double, 1, 1>{1.0};
    auto params = Emrys::GaussianParams<Position>{one, one};
    auto const source = Emrys::GaussianParams<Position>{one, one};
    auto const gaussian = source.toDensity();
    ASSERT_TRUE(gaussian);
    auto const root = Emrys::toSqrt(source);
    ASSERT_TRUE(root);
    auto const sqrt = root->toDensity();
    ASSERT_TRUE(sqrt);

    AssertOverride::failures = 0;
    params.scaleToConfidence(1.0);
    EXPECT_EQ(AssertOverride::failures, 2);
    EXPECT_EQ(params.covarianceLower()(0, 0), std::numeric_limits<double>::infinity());

    AssertOverride::failures = 0;
    EXPECT_TRUE(gaussian->contains(one, 2.0));
    EXPECT_EQ(AssertOverride::failures, 2);

    AssertOverride::failures = 0;
    EXPECT_TRUE(sqrt->contains(one, 2.0));
    EXPECT_EQ(AssertOverride::failures, 2);
}

// A fix of the position whose observation is not finite fails once, in internal::observedValue(), for NaN and for
// infinity, and the update returns, with a NaN residual rather than a read of a missing value.
TEST(AssertOverride, NonFiniteObservationFailsOnceAndTheUpdateReturns)
{
    auto const prior =
        Emrys::GaussianParams<Position>{Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{1.0}};
    auto const model = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix<double, 1, 1>{1.0})),
        Emrys::additiveNoise(
            Emrys::GaussianParams<Emrys::Linear<1>>{Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{1.0}}
        )
    );
    AssertOverride::failures = 0;
    auto const finite =
        Emrys::update(prior, Emrys::observe(Emrys::methods::linearized(), model, Eigen::Matrix<double, 1, 1>{0.5}));
    EXPECT_EQ(AssertOverride::failures, 0);
    EXPECT_TRUE(finite);
    for (double const bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        AssertOverride::failures = 0;
        auto const updated =
            Emrys::update(prior, Emrys::observe(Emrys::methods::linearized(), model, Eigen::Matrix<double, 1, 1>{bad}));
        EXPECT_EQ(AssertOverride::failures, 1);
        static_cast<void>(updated);
    }
}

// A negative tolerance fails in methods::iterated() and again in each update's scale of the stopping rule, for the
// linearized method and for a sigma-point method, and no step is within a negative scale, so the update ends at
// maxIterations with converged false, as a tolerance of zero does on a function that does not settle.
TEST(AssertOverride, NegativeIterationToleranceFailsAndTheUpdateEndsAtTheCap)
{
    auto const prior =
        Emrys::GaussianParams<Position>{Eigen::Matrix<double, 1, 1>{1.0}, Eigen::Matrix<double, 1, 1>{1.0}};
    auto const square = Emrys::measurementModel(
        []<typename T>(auto const & x) {
            return Eigen::Matrix<T, 1, 1>{x(0) * x(0)};
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::additiveNoise(
            Emrys::GaussianParams<Emrys::Linear<1>>{Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{0.5}}
        )
    );
    auto const z = Eigen::Matrix<double, 1, 1>{4.0};
    auto const check = [&](auto const & inner) {
        AssertOverride::failures = 0;
        auto const method = Emrys::methods::iterated(inner, {.tolerance = -1.0, .maxIterations = 4});
        EXPECT_EQ(AssertOverride::failures, 1);
        AssertOverride::failures = 0;
        auto const updated = Emrys::update(prior, Emrys::observe(method, square, z));
        EXPECT_GE(AssertOverride::failures, 1);
        ASSERT_TRUE(updated);
        EXPECT_EQ(updated->branches.front().iterations, 4U);
        EXPECT_FALSE(updated->branches.front().converged);
    };
    check(Emrys::methods::linearized());
    check(Emrys::methods::unscented());
}

// A negative weight fails in when<Value>(...).weight(), once for a temporary and once for a named alternative, and a
// weight of zero fails nothing. An update that reads the weights as the noise's mixture, whose log is NaN for the
// negative one, returns the WeightError of weights that cannot be normalized and does not read their total as a
// value.
TEST(AssertOverride, NegativeAlternativeWeightFailsAndTheUpdateReturns)
{
    using Noise = Emrys::GaussianParams<Emrys::Linear<1>>;
    auto const noise = Noise{Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{1.0}};
    AssertOverride::failures = 0;
    std::ignore = Emrys::when<Inlier>(noise).weight(0.0);
    EXPECT_EQ(AssertOverride::failures, 0);
    std::ignore = Emrys::when<Inlier>(noise).weight(-0.1);
    EXPECT_EQ(AssertOverride::failures, 1);
    auto const named = Emrys::when<Inlier>(noise);
    std::ignore = named.weight(-0.1);
    EXPECT_EQ(AssertOverride::failures, 2);

    AssertOverride::failures = 0;
    auto const model = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix<double, 1, 1>{1.0})),
        Emrys::additiveNoise(
            Emrys::byMode<Sensor>(Emrys::when<Inlier>(noise).weight(-0.1), Emrys::when<Outlier>(noise).weight(1.1))
        )
    );
    EXPECT_EQ(AssertOverride::failures, 1);
    auto mixture = Emrys::GaussianMixtureParams<Position>{Position{}};
    mixture.add(0.0, Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{1.0});
    auto filter = Emrys::GaussianMixtureFilter{Emrys::Constant<Position>{}, mixture};
    auto const result =
        filter.update(Emrys::observe(Emrys::methods::linearized(), model, Eigen::Matrix<double, 1, 1>{0.5}));
    EXPECT_FALSE(result);

    // The same noise through the free update(), by the linearized and the iterated methods, which condition each
    // component of a mixture in its own place in Models/Measurement.h.
    auto const gaussian =
        Emrys::GaussianParams<Position>{Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{1.0}};
    auto const z = Eigen::Matrix<double, 1, 1>{0.5};
    auto const linearized = Emrys::update(gaussian, Emrys::observe(Emrys::methods::linearized(), model, z));
    ASSERT_FALSE(linearized);
    EXPECT_EQ(linearized.error(), Emrys::WeightError::NonFinite);
    auto const iterated =
        Emrys::update(gaussian, Emrys::observe(Emrys::methods::iterated(Emrys::methods::linearized()), model, z));
    ASSERT_FALSE(iterated);
    EXPECT_EQ(iterated.error(), Emrys::WeightError::NonFinite);
}

struct FlipSteady
{};

struct FlipManeuvering
{};

struct Flip : Emrys::Named<FlipSteady, FlipManeuvering>
{};

// A hybrid particle whose position is NaN has a NaN log-density under every mode, so its mode weights cannot
// be updated by the draw: the assertion that the drawn mode has a density fires, once for that particle,
// and where it returns the propagation still finishes, with the number of particles and their weights as
// they were ([value-preconditions]).
TEST(AssertOverride, AHybridParticleWithNoDensityForItsDrawnModeFiresTheAssertionAndPropagateReturns)
{
    using State = Emrys::Composite<Position, Velocity>;
    using Rest = typename Emrys::ParticleGaussianParams<State, Position>::RestSpace;
    auto const joint = Emrys::GaussianParams<State>{State{}, Eigen::Vector2d{0.0, 1.0}, Eigen::Matrix2d::Identity()};
    auto rng = std::mt19937_64{1};
    auto const drawn = Emrys::drawParticleGaussian<Position, Emrys::PerPointCovariance>(joint, 4, rng);
    auto hybrids = std::vector<Emrys::HybridGaussianParams<Rest, Flip>>{};
    for (Eigen::Index i = 0; i < drawn.size(); ++i)
    {
        hybrids.emplace_back(
            Emrys::CategoricalParams<Flip>::fromWeights(Flip{}, Eigen::Vector2d{0.5, 0.5}),
            drawn.conditional(i)
        );
    }
    Eigen::MatrixXd states = drawn.particles().states();
    states(0, 2) = std::numeric_limits<double>::quiet_NaN();
    using HybridState = Emrys::ParticleGaussianParams<
        State,
        Position,
        Emrys::PerPointCovariance,
        Emrys::SharedKernel,
        double,
        Emrys::DefaultAllocator,
        Emrys::HybridGaussian<Rest, Flip>>;
    auto filter = Emrys::RbParticleFilter{
        Emrys::ContinuousTimeMarkovChain<Flip>::persistent(0.1),
        Emrys::ConstantVelocity<Position, Velocity>{0.1},
        HybridState{State{}, Emrys::ParticleSet<Position>{Position{}, states, drawn.particles().logWeights()}, hybrids}
    };
    AssertOverride::failures = 0;
    std::ignore = filter.propagate(1.0, rng);
    EXPECT_EQ(AssertOverride::failures, 1);
    EXPECT_EQ(filter.state().size(), 4);
    EXPECT_TRUE(filter.state().particles().logWeights().isApprox(drawn.particles().logWeights()));
}

// A Gaussian mixture history's backward step from a latest mixture whose weights have no total, one with a NaN
// log-weight and one with every log-weight at minus infinity, fails its assertion on that total and, since no
// component at the end then pairs with one at the start, its assertion on the smoothed weights
// [value-preconditions]. It reads no total that is not there, as it once did, and smooth() returns with every
// component of the step at its filtered Gaussian, with no weight.
TEST(AssertOverride, MixtureSmootherReturnsFromALatestMixtureWithoutATotalWeight)
{
    using State = Emrys::Composite<Position, Velocity>;
    double const zero = -std::numeric_limits<double>::infinity();
    double const nan = std::numeric_limits<double>::quiet_NaN();
    for (auto const & logWeights : {Eigen::Array2d{nan, 0.0}, Eigen::Array2d{zero, zero}})
    {
        auto prior = Emrys::GaussianMixtureParams<State>{State{}};
        prior.add(std::log(0.6), Eigen::Vector2d{0.0, 1.0}, Eigen::Matrix2d::Identity());
        prior.add(std::log(0.4), Eigen::Vector2d{3.0, -1.0}, Eigen::Matrix2d::Identity());
        auto filter = Emrys::GaussianMixtureFilter{Emrys::ConstantVelocity<Position, Velocity>{0.1}, prior};
        auto history = Emrys::GaussianMixtureHistory<State>{};
        history.push(filter.propagateJoint(1.0));
        filter.state().setLogWeight(0, logWeights(0));
        filter.state().setLogWeight(1, logWeights(1));
        AssertOverride::failures = 0;
        history.smooth(filter.state());
        EXPECT_EQ(AssertOverride::failures, 2);
        auto const & step = history.front();
        ASSERT_EQ(step.smoothed.size(), 2);
        for (Eigen::Index n = 0; n < 2; ++n)
        {
            EXPECT_EQ(step.smoothed[n].logWeight, zero);
            EXPECT_EQ(step.smoothed[n].component.mean(), step.joint.joints[std::size_t(n)].filtered.mean());
        }
    }
}

struct Cruise
{};

struct Maneuvering
{};

struct Maneuver : Emrys::Named<Cruise, Maneuvering>
{};

// An IMM filter over two modes whose chain, the default one, never leaves a mode: a mode that starts
// with no probability is never entered, and its propagated probability stays zero.
auto
makeNeverEnteringFilter(Eigen::Vector2d const & start)
{
    using State = Emrys::Composite<Position, Velocity>;
    auto const initial = Emrys::GaussianParams<State>{State{}, Eigen::Vector2d{0.0, 1.0}, Eigen::Matrix2d::Identity()};
    return Emrys::ImmFilter{
        Emrys::ContinuousTimeMarkovChain<Maneuver>{},
        Emrys::byMode<Maneuver>(
            Emrys::when<Cruise>(Emrys::ConstantVelocity<Position, Velocity>{0.01}),
            Emrys::when<Maneuvering>(Emrys::ConstantVelocity<Position, Velocity>{4.0})
        ),
        Emrys::HybridParams{Emrys::CategoricalParams<Maneuver>::fromWeights(Maneuver{}, start), initial}
    };
}

// A hybrid history's backward step from a latest state whose mode weights have no total fails the
// assertion on the total at the step's end, and, since nothing at the end then came from a mode at
// the start, the one on the smoothed mode weights, once each at each of two steps
// [value-preconditions]; smooth() returns with each step's smoothed state set. Both modes have
// probability at the start, so the assertion on a mode the propagation rules out does not fail.
TEST(AssertOverride, HybridSmootherReturnsFromALatestStateWithoutAModeTotal)
{
    double const zero = -std::numeric_limits<double>::infinity();
    double const nan = std::numeric_limits<double>::quiet_NaN();
    for (auto const & logWeights : {Eigen::Array2d{nan, 0.0}, Eigen::Array2d{zero, zero}})
    {
        auto filter = makeNeverEnteringFilter(Eigen::Vector2d{0.7, 0.3});
        auto history = Emrys::HybridGaussianHistory<Emrys::Composite<Position, Velocity>, Maneuver>{};
        history.push(filter.propagateJoint(1.0));
        history.push(filter.propagateJoint(1.0));
        filter.state().setModes(Emrys::CategoricalParams<Maneuver>{Maneuver{}, logWeights});
        AssertOverride::failures = 0;
        history.smooth(filter.state());
        EXPECT_EQ(AssertOverride::failures, 4);
        for (auto const & step : history)
        {
            EXPECT_EQ(step.smoothed.size(), 2);
        }
    }
}

// A latest state that gives a mode probability although the propagation rules the mode out, which no
// run of the IMM filter does, fails the assertion at the newest step. The mode is skipped, so smooth()
// returns with the other mode's smoothed state set and no value from the infinite difference; the mode
// then has no smoothed probability at the step before, which fails nothing.
TEST(AssertOverride, HybridSmootherSkipsAModeThePropagationRulesOut)
{
    auto filter = makeNeverEnteringFilter(Eigen::Vector2d{1.0, 0.0});
    auto history = Emrys::HybridGaussianHistory<Emrys::Composite<Position, Velocity>, Maneuver>{};
    history.push(filter.propagateJoint(1.0));
    history.push(filter.propagateJoint(1.0));
    filter.state().setModes(
        Emrys::CategoricalParams<Maneuver>{Maneuver{}, Eigen::Array2d{std::log(0.5), std::log(0.5)}}
    );
    AssertOverride::failures = 0;
    history.smooth(filter.state());
    EXPECT_EQ(AssertOverride::failures, 1);
    for (auto const & step : history)
    {
        EXPECT_TRUE(step.smoothed.conditional(0).mean().allFinite());
        EXPECT_EQ(step.smoothed.modes().logWeights()(1), -std::numeric_limits<double>::infinity());
    }
}

struct Pair : Emrys::Finite<2>
{};

// The three weight assertions of a categorical history's backward step each have a test: a latest
// distribution with a NaN weight, one with every weight zero, and one that gives probability to a
// value the propagation rules out (neither value moves to value 1). The first two fail the
// assertion on the total and the one that the smoothed weights normalize; the third fails the one
// on the ruled-out value. Each time smooth() returns with the step's smoothed distribution set.
TEST(AssertOverride, CategoricalSmootherReturnsFromALatestDistributionItCannotUse)
{
    double const zero = -std::numeric_limits<double>::infinity();
    double const nan = std::numeric_limits<double>::quiet_NaN();
    using Params = Emrys::CategoricalParams<Pair>;

    struct Case
    {
        Eigen::Array2d logWeights;
        bool ruledOut;  // whether the propagation rules out value 1
        int expected;
    };

    auto const cases = std::array{Case{{nan, 0.0}, false, 2}, Case{{zero, zero}, false, 2}, Case{{0.0, 0.0}, true, 1}};
    for (auto const & [logWeights, ruledOut, expected] : cases)
    {
        auto history = Emrys::CategoricalHistory<Pair>{};
        history.push(
            Emrys::CategoricalPropagatedJoint<Pair, double>{
                Params::fromWeights(Pair{}, Eigen::Array2d{0.4, 0.6}),
                Params::fromWeights(Pair{}, ruledOut ? Eigen::Array2d{1.0, 0.0} : Eigen::Array2d{0.5, 0.5}),
                ruledOut ? Eigen::Matrix2d{{1.0, 0.0}, {1.0, 0.0}} : Eigen::Matrix2d{{0.5, 0.5}, {0.5, 0.5}}
            }
        );
        AssertOverride::failures = 0;
        history.smooth(Params{Pair{}, logWeights});
        EXPECT_EQ(AssertOverride::failures, expected);
        EXPECT_EQ(history.front().smoothed.logWeights().size(), 2);
    }
}

// mostProbableSequence() of NaN weights returns values in range: the history's filtered weights and
// the latest distribution's are NaN, and a NaN is greater than nothing, so each scan keeps its first
// entry [value-preconditions].
TEST(AssertOverride, MostProbableSequenceStaysInRangeOnNaNWeights)
{
    double const nan = std::numeric_limits<double>::quiet_NaN();
    using Params = Emrys::CategoricalParams<Pair>;
    auto const bad = Params{Pair{}, Eigen::Array2d{nan, nan}};
    auto history = Emrys::CategoricalHistory<Pair>{};
    for (int k = 0; k < 3; ++k)
    {
        history.push(
            Emrys::CategoricalPropagatedJoint<Pair, double>{bad, bad, Eigen::Matrix2d{{0.5, 0.5}, {0.5, 0.5}}}
        );
    }
    for (auto const & latest : {bad, Params{Pair{}, Eigen::Array2d{0.0, 0.0}}})
    {
        auto const path = Emrys::mostProbableSequence(history, latest);
        ASSERT_EQ(path.values.size(), 4U);
        for (auto const value : path.values)
        {
            EXPECT_GE(value, 0);
            EXPECT_LT(value, 2);
        }
    }
}

}  // namespace
