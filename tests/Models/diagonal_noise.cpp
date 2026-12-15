// Additive noise given by its variances (decisions.md [diagonal-noise]): additiveNoise(), on(), and onEach() hold a
// diagonal covariance as an Eigen::DiagonalMatrix, placement keeps it diagonal when every part is, and affine() and
// continuousNoise() still take a diagonal matrix. Each filter and step that reads a measurement's noise gives with the
// diagonal what it gives with the same noise given densely: KalmanFilter under Linearized, Unscented,
// updates::joseph(), and an iterated method, the square-root, information, and U-D filters, the likelihood at points,
// and a simulated measurement, which draws the same normals. A process model's diagonal Q propagates as the dense Q
// does. Headers under test: Spaces/TagPath.h, Models/NamedArguments.h, Models/MeasurementReads.h, Models/Measurement.h,
// Models/IteratedUpdate.h, Models/FormSteps.h, Models/Likelihood.h, Models/Simulation.h, Models/ProcessModel.h.

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/CramerRao.h>
#include <EmrysFilter/Models/Likelihood.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Simulation.h>
#include <EmrysFilter/Spaces/TagPath.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"

#include <functional>
#include <random>
#include <type_traits>

using namespace EmrysTest::FormFilters;

using Emrys::affine;
using Emrys::continuousNoise;
using Emrys::InfoFilter;
using Emrys::KalmanFilter;
using Emrys::on;
using Emrys::ParticleFilter;
using Emrys::ParticleSet;
using Emrys::PosteriorCramerRaoBound;
using Emrys::processModel;
using Emrys::SqrtInfoFilter;
using Emrys::SqrtKalmanFilter;
using Emrys::toInfo;
using Emrys::toSqrt;
using Emrys::toSqrtInfo;
using Emrys::toUd;
using Emrys::UdKalmanFilter;

namespace updates = Emrys::updates;

namespace
{

Eigen::Vector2d const fixVariances{1.0, 0.8};
Eigen::Vector2d const rangeBearingVariances{0.04, 0.0009};

// A fix of the position, z = x + v, with the noise given.
template <typename Noise>
auto
fixModel(Noise const & noise)
{
    return measurementModel(
        [](auto const & inSpace, auto const &, auto const & x) {
            return block<Position>(inSpace, x);
        },
        reads(path<Position>),
        additiveNoise(noise)
    );
}

// The same fix with its noise as a diagonal and as the dense matrix it is.
auto const diagonalFix = fixModel(fixVariances.asDiagonal());
auto const denseFix = fixModel(Eigen::Matrix2d{fixVariances.asDiagonal()});

// The range-bearing model with its noise as a diagonal and as the dense matrix it is.
auto const diagonalRangeBearing = makeRangeBearingModel(rangeBearingVariances.asDiagonal());
auto const denseRangeBearing = makeRangeBearingModel(Eigen::Matrix2d{rangeBearingVariances.asDiagonal()});

// Propagates filter over the step, true where it propagated: a KalmanFilter always does, and a form filter says.
template <typename Filter>
bool
propagated(Filter & filter)
{
    if constexpr (std::is_void_v<decltype(filter.propagate(timeStep))>)
    {
        filter.propagate(timeStep);
        return true;
    }
    else
    {
        return filter.propagate(timeStep).has_value();
    }
}

// Two filters, one given each noise, propagate and alternate a fix with a range and bearing by method, with any
// further arguments of observe(); at each step their log-likelihoods, NIS, and states agree to tolerance.
template <typename Filter, typename Method, typename... Args>
void
expectDiagonalMatchesDense(Filter diagonal, Filter dense, Method const & method, double tolerance, Args const &... args)
{
    auto const expectSame = [&](auto const & fromDiagonal, auto const & fromDense) {
        ASSERT_TRUE(fromDiagonal && fromDense);
        EXPECT_TRUE(fromDiagonal->accepted && fromDense->accepted);
        EXPECT_NEAR(fromDiagonal->logLikelihood(), fromDense->logLikelihood(), tolerance);
        EXPECT_NEAR(fromDiagonal->branches[0].nis(), fromDense->branches[0].nis(), tolerance);
        auto const expected = Emrys::toGaussian(dense.state());
        ASSERT_TRUE(expected);
        expectSameState(diagonal.state(), *expected, tolerance);
    };
    for (int k = 1; k <= 6; ++k)
    {
        ASSERT_TRUE(propagated(diagonal));
        ASSERT_TRUE(propagated(dense));
        if (k % 2 == 0)
        {
            auto const fromDiagonal = diagonal.update(observe(method, diagonalFix, fixAt(k), args...));
            expectSame(fromDiagonal, dense.update(observe(method, denseFix, fixAt(k), args...)));
        }
        else
        {
            auto const fromDiagonal =
                diagonal.update(observe(method, diagonalRangeBearing, rangeBearingAt(k), args...));
            expectSame(fromDiagonal, dense.update(observe(method, denseRangeBearing, rangeBearingAt(k), args...)));
        }
    }
}

}  // namespace

// additiveNoise() holds a diagonal covariance as a diagonal matrix, and so do on() and onEach(); a measurement
// resolved against its space reads the diagonal itself, and parts placed by path that are all diagonal place one.
TEST(DiagonalNoise, IsHeldAndPlacedAsADiagonal)
{
    using Diagonal = Eigen::DiagonalMatrix<double, 2, 2>;
    auto const noise = additiveNoise(fixVariances.asDiagonal());
    using Noise = std::remove_cvref_t<decltype(noise)>;
    static_assert(Noise::ZeroMean);
    static_assert(std::is_same_v<Noise::Distribution, Diagonal>);
    EXPECT_EQ(noise.distribution().diagonal(), fixVariances);
    auto const placed = on<Position>(fixVariances.asDiagonal());
    static_assert(std::is_same_v<decltype(placed.value), Diagonal>);
    static_assert(std::is_same_v<decltype(Emrys::onEach<Position>(fixVariances.asDiagonal()).value), Diagonal>);
    // A reference to a diagonal is held as a copy, as a reference to a dense matrix is.
    Diagonal const held{fixVariances};
    static_assert(std::is_same_v<decltype(additiveNoise(std::cref(held)))::Distribution, Diagonal>);

    auto const whole = Emrys::internal::placeNoise(Linear<2>{}, noise);
    static_assert(std::is_same_v<decltype(whole)::Distribution, Diagonal>);
    EXPECT_EQ(&whole.distribution(), &noise.distribution());

    auto const parts = additiveNoise(
        on<Range>(Eigen::Matrix<double, 1, 1>{0.04}.asDiagonal()),
        on<Bearing>(Eigen::Matrix<double, 1, 1>{0.0009}.asDiagonal())
    );
    auto const together = Emrys::internal::placeNoise(RangeBearingSpace{}, parts);
    static_assert(std::is_same_v<decltype(together)::Distribution, Diagonal>);
    EXPECT_EQ(together.distribution().diagonal(), rangeBearingVariances);

    // A dense part beside a diagonal one makes the whole dense.
    auto const mixed = additiveNoise(
        on<Range>(Eigen::Matrix<double, 1, 1>{0.04}),
        on<Bearing>(Eigen::Matrix<double, 1, 1>{0.0009}.asDiagonal())
    );
    auto const dense = Emrys::internal::placeNoise(RangeBearingSpace{}, mixed);
    static_assert(Emrys::internal::isGaussianMixture<decltype(dense)::Distribution> == false);
    static_assert(!Emrys::DiagonalExpression<decltype(dense)::Distribution>);
    EXPECT_EQ(dense.distribution().covarianceLower(), Eigen::Matrix2d{rangeBearingVariances.asDiagonal()});
}

// A diagonal placed as a column block of affine() is the dense matrix it is: the update equals the one with that
// matrix.
TEST(DiagonalNoise, AffineTakesADiagonalMatrixAsItsColumns)
{
    Eigen::Vector2d const scale{2.0, 0.5};
    auto const fromDiagonal =
        measurementModel(affine(on<Position>(scale.asDiagonal())), additiveNoise(fixVariances.asDiagonal()));
    auto const fromDense = measurementModel(
        affine(on<Position>(Eigen::Matrix2d{scale.asDiagonal()})),
        additiveNoise(Eigen::Matrix2d{fixVariances.asDiagonal()})
    );
    auto const z = Eigen::Vector2d{1.5, 0.75};
    auto const expected = update(makeInitial(), observe(fromDense, z));
    auto const actual = update(makeInitial(), observe(fromDiagonal, z));
    ASSERT_TRUE(expected && actual);
    EXPECT_LT((actual->branches[0].posterior.mean() - expected->branches[0].posterior.mean()).norm(), 1e-14);
    EXPECT_LT(
        (actual->branches[0].posterior.covarianceLower() - expected->branches[0].posterior.covarianceLower()).norm(),
        1e-14
    );
}

// The Kalman filter's covariance form gives with a diagonal noise what it gives with the dense one, under each
// method and the Joseph form, which reads the noise again. The tolerance is rounding: the diagonal is added to S
// alone, where the dense noise adds its zeros too.
TEST(DiagonalNoise, KalmanFilterMatchesTheDenseNoise)
{
    expectDiagonalMatchesDense(
        KalmanFilter{makeModel(), makeInitial()},
        KalmanFilter{makeModel(), makeInitial()},
        methods::linearized(),
        1e-12
    );
    expectDiagonalMatchesDense(
        KalmanFilter{makeModel(), makeInitial(), methods::unscented()},
        KalmanFilter{makeModel(), makeInitial(), methods::unscented()},
        methods::unscented(),
        1e-12
    );
    expectDiagonalMatchesDense(
        KalmanFilter{makeModel(), makeInitial()},
        KalmanFilter{makeModel(), makeInitial()},
        methods::linearized(),
        1e-12,
        updates::joseph()
    );
    expectDiagonalMatchesDense(
        KalmanFilter{makeModel(), makeInitial()},
        KalmanFilter{makeModel(), makeInitial()},
        methods::iterated(methods::linearized()),
        1e-12
    );
}

// The square-root, information, square-root information, and U-D filters fold the linearization in with the
// diagonal noise added to it, and agree with themselves given the dense noise to rounding.
TEST(DiagonalNoise, FormFiltersMatchTheDenseNoise)
{
    auto const initial = makeInitial();
    expectDiagonalMatchesDense(
        SqrtKalmanFilter{makeModel(), toSqrt(initial).value()},
        SqrtKalmanFilter{makeModel(), toSqrt(initial).value()},
        methods::linearized(),
        1e-12
    );
    expectDiagonalMatchesDense(
        InfoFilter{makeModel(), toInfo(initial).value()},
        InfoFilter{makeModel(), toInfo(initial).value()},
        methods::linearized(),
        1e-10
    );
    expectDiagonalMatchesDense(
        SqrtInfoFilter{makeModel(), toSqrtInfo(initial).value()},
        SqrtInfoFilter{makeModel(), toSqrtInfo(initial).value()},
        methods::linearized(),
        1e-10
    );
    expectDiagonalMatchesDense(
        UdKalmanFilter{makeModel(), toUd(initial).value()},
        UdKalmanFilter{makeModel(), toUd(initial).value()},
        methods::linearized(),
        1e-12
    );
}

// The likelihood at points under a diagonal noise, a closed form with no factorization, equals the dense noise's
// Gaussian density to rounding, and a noise with a variance of zero has no density.
TEST(DiagonalNoise, TheLikelihoodAtPointsMatchesTheDenseNoise)
{
    auto rng = std::mt19937_64{11};
    Eigen::Matrix<double, 4, Eigen::Dynamic> states = Eigen::Matrix<double, 4, Eigen::Dynamic>::Random(4, 9);
    states *= 3.0;
    auto const z = Eigen::Vector2d{0.5, -0.25};
    auto const fromDiagonal = Emrys::logLikelihoods<State>(observe(diagonalFix, z), states);
    auto const fromDense = Emrys::logLikelihoods<State>(observe(denseFix, z), states);
    ASSERT_EQ(fromDiagonal.size(), states.cols());
    for (Eigen::Index j = 0; j < states.cols(); ++j)
    {
        EXPECT_NEAR(fromDiagonal(j), fromDense(j), 1e-12 * std::abs(fromDense(j)));
    }
    static_cast<void>(rng);

    auto const flat = Eigen::DiagonalMatrix<double, 2, 2>{Eigen::Vector2d{1.0, 0.0}};
    EXPECT_FALSE(Emrys::internal::noiseDensity(flat));
    auto const nan = Eigen::DiagonalMatrix<double, 2, 2>{Eigen::Vector2d{1.0, std::nan("")}};
    EXPECT_FALSE(Emrys::internal::noiseDensity(nan));
}

// A measurement simulated under a diagonal noise draws the same normals as under the dense one and scales them by the
// Cholesky factor, which is the diagonal of standard deviations, so the draws are equal to rounding.
TEST(DiagonalNoise, ASimulatedMeasurementDrawsAsTheDenseNoiseDoes)
{
    auto const truth = makeInitial().mean();
    auto fromDiagonal = std::mt19937_64{12};
    auto fromDense = std::mt19937_64{12};
    for (int i = 0; i < 20; ++i)
    {
        Eigen::Vector2d const a = Emrys::simulate(State{}, truth, diagonalFix, fromDiagonal);
        Eigen::Vector2d const b = Emrys::simulate(State{}, truth, denseFix, fromDense);
        EXPECT_LT((a - b).norm(), 1e-14);
    }
}

// A process model whose Q is given by its variances propagates as the one given the dense Q, and so does a spectral
// density given as a diagonal.
TEST(DiagonalNoise, AProcessModelsDiagonalNoiseMatchesTheDenseNoise)
{
    Eigen::Matrix4d f = Eigen::Matrix4d::Identity();
    f.topRightCorner<2, 2>() = timeStep * Eigen::Matrix2d::Identity();
    Eigen::Vector4d const variances{0.01, 0.02, 0.1, 0.2};
    auto const diagonal = Emrys::propagate(
        makeInitial(),
        Emrys::fixedStep(processModel(affine(f), additiveNoise(variances.asDiagonal())), timeStep)
    );
    auto const dense = Emrys::propagate(
        makeInitial(),
        Emrys::fixedStep(processModel(affine(f), additiveNoise(Eigen::Matrix4d{variances.asDiagonal()})), timeStep)
    );
    expectSameState(diagonal, dense, 1e-14);

    auto const walk = [](Eigen::Vector2d const & density) {
        return processModel(
            [](auto const &, auto const &, auto const & x, auto) {
                return x;
            },
            reads(path<Velocity>),
            Emrys::writes(path<Velocity>),
            continuousNoise(on<Velocity>(density.asDiagonal()))
        );
    };
    auto const densities = Eigen::Vector2d{0.3, 0.5};
    Matrix4 const q = Emrys::internal::processNoise<double>(walk(densities), State{}, 2.0);
    Matrix4 expected = Matrix4::Zero();
    expected.bottomRightCorner<2, 2>() = Eigen::Matrix2d{(2.0 * densities).asDiagonal()};
    EXPECT_EQ(q, expected);
}

// A state away from the origin, where the range and bearing are differentiable.
Vector4 const awayFromTheOrigin{3.0, 1.5, 1.0, 0.5};

// The linearization of a measurement whose noise is diagonal by type and that has no uncertain inputs holds
// S_0 = R as that diagonal, so the forms read it without a copy of H or r; the same measurement given the dense
// noise holds a dense S_0. Both hold the same entries.
TEST(DiagonalNoise, ALinearizationHoldsTheDiagonalNoise)
{
    auto const linearize = [](auto const & model) {
        // The resolved measurement refers to the observed one, which must outlive it.
        auto const observed = observe(Emrys::methods::linearized(), model, fixAt(1));
        auto const resolved = Emrys::internal::resolveMeasurement<double>(observed, State{});
        return Emrys::internal::linearizeMeasurementAtPoint<double>(
            State{},
            awayFromTheOrigin,
            resolved,
            Emrys::methods::linearized()
        );
    };
    auto const diagonal = linearize(diagonalRangeBearing);
    auto const dense = linearize(denseRangeBearing);
    using DiagonalNoise = std::remove_cvref_t<decltype(diagonal)>::NoiseMatrix;
    using DenseNoise = std::remove_cvref_t<decltype(dense)>::NoiseMatrix;
    static_assert(Emrys::DiagonalExpression<DiagonalNoise>);
    static_assert(!Emrys::DiagonalExpression<DenseNoise>);
    EXPECT_EQ(Eigen::Matrix2d{diagonal.noise}, dense.noise);
    EXPECT_EQ(diagonal.jacobian, dense.jacobian);
    EXPECT_EQ(diagonal.predicted, dense.predicted);
}

// The posterior Cramer-Rao bound whitens the Jacobian by a diagonal noise's standard deviations, the information the
// dense noise's Cholesky factor gives.
TEST(DiagonalNoise, TheCramerRaoBoundMatchesTheDenseNoise)
{
    Matrix4 const prior = makeInitial().covarianceLower();
    auto diagonal = PosteriorCramerRaoBound<State>{State{}, Matrix4{prior.inverse()}};
    auto dense = PosteriorCramerRaoBound<State>{State{}, Matrix4{prior.inverse()}};
    Eigen::Vector4d const truth = awayFromTheOrigin;
    ASSERT_TRUE(diagonal.update(truth, diagonalRangeBearing).has_value());
    ASSERT_TRUE(dense.update(truth, denseRangeBearing).has_value());
    ASSERT_TRUE(diagonal.update(truth, diagonalFix).has_value());
    ASSERT_TRUE(dense.update(truth, denseFix).has_value());
    EXPECT_TRUE(diagonal.info().isApprox(dense.info(), 1e-13));
}

namespace
{

Eigen::Vector4d const processVariances{0.01, 0.02, 0.1, 0.2};

// A constant velocity over the step whose Q is given as noise: its variances as a diagonal, or the dense matrix.
template <typename Noise>
auto
constantVelocity(Noise const & noise)
{
    Eigen::Matrix4d f = Eigen::Matrix4d::Identity();
    f.topRightCorner<2, 2>() = timeStep * Eigen::Matrix2d::Identity();
    return processModel(affine(f), additiveNoise(noise));
}

// Propagates filter over its fixed step, true where it propagated: a KalmanFilter always does, and a form filter says.
template <typename Filter>
bool
steppedOnce(Filter & filter)
{
    if constexpr (std::is_void_v<decltype(filter.propagate())>)
    {
        filter.propagate();
        return true;
    }
    else
    {
        return filter.propagate().has_value();
    }
}

// Two filters, one given each Q, propagate over the fixed step and take a fix in turn; their states agree to
// tolerance at each step.
template <typename DiagonalFilter, typename DenseFilter>
void
expectPropagatesAsTheDenseQ(DiagonalFilter diagonal, DenseFilter dense, double tolerance)
{
    for (int k = 1; k <= 4; ++k)
    {
        ASSERT_TRUE(steppedOnce(diagonal));
        ASSERT_TRUE(steppedOnce(dense));
        auto const expected = Emrys::toGaussian(dense.state());
        ASSERT_TRUE(expected);
        expectSameState(diagonal.state(), *expected, tolerance);
        ASSERT_TRUE(diagonal.update(observe(methods::linearized(), denseFix, fixAt(k))));
        ASSERT_TRUE(dense.update(observe(methods::linearized(), denseFix, fixAt(k))));
    }
}

}  // namespace

// A fixed step of a model whose additive noise is given by its variances holds Q, and its factor, as diagonals; one
// whose noise is dense, or a composite with a dense part, holds them dense. A model that writes one block places its
// diagonal on that block's coordinates.
TEST(DiagonalNoise, AFixedStepHoldsADiagonalQ)
{
    auto const diagonal = Emrys::FixedStepModel{
        constantVelocity(processVariances.asDiagonal()),
        State{},
        timeStep,
        Emrys::stepCaches<Emrys::StepCaches::Noise>
    };
    using DiagonalQ = decltype(diagonal)::NoiseMatrix;
    static_assert(Emrys::DiagonalExpression<DiagonalQ>);
    EXPECT_EQ(diagonal.noise().diagonal(), processVariances);
    using Diagonal = std::remove_cvref_t<decltype(diagonal)>;
    using Rooted =
        Emrys::FixedStepModel<State, Diagonal::ModelType, Diagonal::MethodType, double, Emrys::StepCaches::NoiseRoot>;
    auto const rooted = Rooted{diagonal};
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(rooted.noiseRoot())>, DiagonalQ>);
    EXPECT_EQ(rooted.noiseRoot().diagonal(), processVariances.cwiseSqrt());
    auto const dense = Emrys::FixedStepModel{
        constantVelocity(Eigen::Matrix4d{processVariances.asDiagonal()}),
        State{},
        timeStep,
        Emrys::stepCaches<Emrys::StepCaches::Noise>
    };
    static_assert(!Emrys::DiagonalExpression<decltype(dense)::NoiseMatrix>);

    auto const velocityOnly = processModel(
        [](auto const &, auto const &, auto const & x, auto) {
            return x;
        },
        reads(path<Velocity>),
        Emrys::writes(path<Velocity>),
        additiveNoise(processVariances.tail<2>().asDiagonal())
    );
    auto const placed = Emrys::internal::processNoise<double>(velocityOnly, State{}, timeStep);
    static_assert(Emrys::DiagonalExpression<std::remove_cvref_t<decltype(placed)>>);
    EXPECT_EQ(placed.diagonal(), (Eigen::Vector4d{0.0, 0.0, 0.1, 0.2}));
}

// Each Gaussian form propagates by a diagonal Q as by the dense one: the covariance form adds it on the diagonal, the
// square-root forms stack its standard deviations, and the U-D form weighs the identity's columns by its variances.
TEST(DiagonalNoise, FiltersPropagateByADiagonalQAsByTheDenseQ)
{
    auto const initial = makeInitial();
    auto const diagonal = Emrys::fixedStep(constantVelocity(processVariances.asDiagonal()), timeStep);
    auto const dense = Emrys::fixedStep(constantVelocity(Eigen::Matrix4d{processVariances.asDiagonal()}), timeStep);
    expectPropagatesAsTheDenseQ(KalmanFilter{diagonal, initial}, KalmanFilter{dense, initial}, 1e-13);
    expectPropagatesAsTheDenseQ(
        SqrtKalmanFilter{diagonal, toSqrt(initial).value()},
        SqrtKalmanFilter{dense, toSqrt(initial).value()},
        1e-12
    );
    expectPropagatesAsTheDenseQ(
        InfoFilter{diagonal, toInfo(initial).value()},
        InfoFilter{dense, toInfo(initial).value()},
        1e-10
    );
    expectPropagatesAsTheDenseQ(
        SqrtInfoFilter{diagonal, toSqrtInfo(initial).value()},
        SqrtInfoFilter{dense, toSqrtInfo(initial).value()},
        1e-10
    );
    expectPropagatesAsTheDenseQ(
        UdKalmanFilter{diagonal, toUd(initial).value()},
        UdKalmanFilter{dense, toUd(initial).value()},
        1e-12
    );
}

// A particle filter and simulate() draw a diagonal Q's noise as each normal times a standard deviation, which the
// dense Q's Cholesky factor, that diagonal, gives from the same normals.
TEST(DiagonalNoise, ParticlesAndSimulationDrawADiagonalQAsTheDenseQ)
{
    auto const diagonalModel = constantVelocity(processVariances.asDiagonal());
    auto const denseModel = constantVelocity(Eigen::Matrix4d{processVariances.asDiagonal()});
    auto rng = std::mt19937_64{5};
    auto const initial = makeInitial();
    auto const particles = ParticleSet<State>{State{}, Emrys::drawSamples(initial.toDensity().value(), 20, rng)};
    auto diagonal = ParticleFilter{Emrys::FixedStepModel{diagonalModel, State{}, timeStep}, particles};
    auto dense = ParticleFilter{Emrys::FixedStepModel{denseModel, State{}, timeStep}, particles};
    auto diagonalRng = std::mt19937_64{11};
    auto denseRng = std::mt19937_64{11};
    for (int k = 0; k < 3; ++k)
    {
        diagonal.propagate(diagonalRng);
        dense.propagate(denseRng);
    }
    for (Eigen::Index i = 0; i < dense.state().size(); ++i)
    {
        EXPECT_LT((diagonal.state().state(i) - dense.state().state(i)).cwiseAbs().maxCoeff(), 1e-14) << i;
    }

    auto const diagonalStep =
        Emrys::FixedStepModel{diagonalModel, State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>};
    auto const denseStep =
        Emrys::FixedStepModel{denseModel, State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>};
    auto simulateRng = std::mt19937_64{3};
    auto referenceRng = std::mt19937_64{3};
    Eigen::Vector4d const truth = initial.mean();
    Eigen::Vector4d const fromDiagonal = Emrys::simulate(State{}, truth, diagonalStep, simulateRng);
    Eigen::Vector4d const fromDense = Emrys::simulate(State{}, truth, denseStep, referenceRng);
    EXPECT_LT((fromDiagonal - fromDense).cwiseAbs().maxCoeff(), 1e-14);
}
