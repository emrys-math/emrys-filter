// steadyState(): the gain and covariances a Kalman filter converges to on a time-invariant linear model observed once
// per step, against the closed form of the scalar Riccati equation, against a KalmanFilter run until it has
// converged, and where the recursion has no steady state to find; steadyStateAtCompileTime(), the same computed by
// the compiler, against steadyState(), with the recursion's coefficient loops also run at run time against its
// Eigen expressions; and the alpha-beta and alpha-beta-gamma coefficients of a tracking index, against
// steadyState() on the models they are derived for. Headers under test: Models/SteadyState.h, Models/AlphaBeta.h,
// Models/FixedGain.h. The evidence for roadmap step 17zm.
//
// steadyStateAtCompileTime() on a state of four coordinates takes more evaluation steps than Clang's and MSVC's
// default limits allow, so tests/CMakeLists.txt raises them for this file.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <type_traits>

using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::SteadyStateError;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

using State = Composite<Position, Velocity>;

struct Range : Linear<1>
{};

struct RangeRate : Linear<1>
{};

struct RangeAcceleration : Linear<1>
{};

using Track = Composite<Range, RangeRate>;
using ManeuveringTrack = Composite<Range, RangeRate, RangeAcceleration>;

constexpr double timeStep = 0.5;

// A radar's noise on the two position coordinates, correlated.
Eigen::Matrix2d
radarNoise()
{
    return Eigen::Matrix2d{{0.8, 0.3}, {0.3, 1.5}};
}

// Expects \a a and \a b to agree within \a tolerance, coefficient for coefficient.
template <typename A, typename B>
void
expectNear(A const & a, B const & b, double tolerance)
{
    ASSERT_EQ(a.rows(), b.rows());
    ASSERT_EQ(a.cols(), b.cols());
    EXPECT_LE((a - b).cwiseAbs().maxCoeff(), tolerance) << "a:\n" << a << "\nb:\n" << b;
}

// The models of EqualsTheKalmanFilterOnceItHasConverged as matrices given by their coefficients, as
// steadyStateAtCompileTime() takes them: ConstantVelocity's transition over the step, and its noise, white noise in
// continuous time of spectral density 0.4 per coordinate, q (T^3 / 3, T^2 / 2; T^2 / 2, T) over the step; and the
// radar's matrix, which reads the position, and its noise.
constexpr double spectralDensity = 0.4;
constexpr double positionNoise = spectralDensity * timeStep * timeStep * timeStep / 3.0;
constexpr double crossNoise = spectralDensity * timeStep * timeStep / 2.0;
constexpr double velocityNoise = spectralDensity * timeStep;
constexpr Eigen::Matrix4d constantVelocityTransition{
    {1.0, 0.0, timeStep, 0.0},
    {0.0, 1.0, 0.0, timeStep},
    {0.0, 0.0, 1.0, 0.0},
    {0.0, 0.0, 0.0, 1.0},
};
constexpr Eigen::Matrix4d constantVelocityNoise{
    {positionNoise, 0.0, crossNoise, 0.0},
    {0.0, positionNoise, 0.0, crossNoise},
    {crossNoise, 0.0, velocityNoise, 0.0},
    {0.0, crossNoise, 0.0, velocityNoise},
};
constexpr Eigen::Matrix<double, 2, 4> radarMatrix{{1.0, 0.0, 0.0, 0.0}, {0.0, 1.0, 0.0, 0.0}};
constexpr Eigen::Matrix2d constantRadarNoise{{0.8, 0.3}, {0.3, 1.5}};

// The steady state of those matrices, computed by the compiler.
constexpr auto steadyAtCompileTime = Emrys::steadyStateAtCompileTime<State, Linear<2>>(
    constantVelocityTransition,
    constantVelocityNoise,
    radarMatrix,
    constantRadarNoise
);

}  // namespace

// On a scalar random walk observed directly, F = H = 1, the predicted variance solves p^2 - q p - q r = 0, so
// p = (q + sqrt(q^2 + 4 q r)) / 2, the gain is p / (p + r), the innovation variance p + r, and the updated variance
// p r / (p + r): a hand computation.
TEST(SteadyState, EqualsTheScalarRiccatiSolution)
{
    double const q = 0.3;
    double const r = 2.0;
    auto const walk = Emrys::fixedStep(
        Emrys::processModel(
            Emrys::affineIn(Eigen::Matrix<double, 1, 1>{1.0}),
            Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{q})
        ),
        timeStep
    );
    auto const sensor = Emrys::measurementModel(
        Emrys::affineIn(Eigen::Matrix<double, 1, 1>{1.0}),
        Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{r})
    );
    auto const steady = Emrys::steadyState<Linear<1>>(walk, sensor);
    ASSERT_TRUE(steady.has_value());

    double const p = (q + std::sqrt(q * q + 4.0 * q * r)) / 2.0;
    EXPECT_NEAR(steady->predictedCovariance()(0, 0), p, 1e-12);
    EXPECT_NEAR(steady->gain().gain()(0, 0), p / (p + r), 1e-12);
    EXPECT_NEAR(steady->innovationCovariance()(0, 0), p + r, 1e-12);
    EXPECT_NEAR(steady->updatedCovariance()(0, 0), p * r / (p + r), 1e-12);
    EXPECT_GE(steady->doublings(), 1);
}

// Doubling k computes the Kalman filter's prediction at cycle 2^k of the recursion started from P = Q, against a
// plain-Eigen Riccati recursion: the first doubling, which a tolerance no change exceeds returns, is cycle 2, and
// the doubling that settles, after a handful where the recursion takes tens of cycles, is cycle 2^k.
TEST(SteadyState, DoublingComputesThePredictionAtCycleTwoToTheK)
{
    using Result = Emrys::SteadyState<State, Linear<2>>;
    using Expressions = Emrys::internal::EigenSteadyStateOperations;
    Eigen::Matrix4d const f = constantVelocityTransition;
    Eigen::Matrix4d const q = constantVelocityNoise;
    Eigen::Matrix<double, 2, 4> const h = radarMatrix;
    Eigen::Matrix2d const r = constantRadarNoise;

    // P^-_{n+1} = F (P^-_n - K H P^-_n) F^T + Q, K = P^-_n H^T (H P^-_n H^T + R)^{-1}, from P^-_1 = Q.
    auto const predictionAtCycle = [&](int cycles) {
        Eigen::Matrix4d predicted = q;
        for (int cycle = 1; cycle < cycles; ++cycle)
        {
            Eigen::Matrix<double, 4, 2> const gain =
                predicted * h.transpose() * (h * predicted * h.transpose() + r).inverse();
            predicted = f * (predicted - gain * h * predicted) * f.transpose() + q;
        }
        return predicted;
    };

    auto const first = Emrys::SteadyStateOptions<>{.tolerance = 1e300};
    auto const atFirst = Emrys::internal::steadyStateDoubling<Expressions, Result>(f, q, h, r, first);
    ASSERT_TRUE(atFirst.has_value());
    EXPECT_EQ(atFirst->doublings(), 1);
    expectNear(atFirst->predictedCovariance(), predictionAtCycle(2), 1e-12);

    auto const settled = Emrys::internal::steadyStateDoubling<Expressions, Result>(f, q, h, r, {});
    ASSERT_TRUE(settled.has_value());
    EXPECT_LE(settled->doublings(), 8);
    expectNear(settled->predictedCovariance(), predictionAtCycle(1 << settled->doublings()), 1e-12);

    auto const never = Emrys::SteadyStateOptions<>{.tolerance = -1.0, .maxDoublings = 3};
    auto const stopped = Emrys::internal::steadyStateDoubling<Expressions, Result>(f, q, h, r, never);
    ASSERT_FALSE(stopped.has_value());
    EXPECT_EQ(stopped.error(), SteadyStateError::NotConverged);
}

// The doubling forms H^T R^{-1} H, so a sensor with no noise on a coordinate is refused even where the predicted
// covariance would make the innovation covariance positive definite.
TEST(SteadyState, RefusesMeasurementNoiseThatIsNotPositiveDefinite)
{
    auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity>{0.4}, timeStep);
    auto const exact = Emrys::measurementModel(
        Emrys::affineIn(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(Eigen::Matrix2d{{1.0, 0.0}, {0.0, 0.0}})
    );
    auto const steady = Emrys::steadyState<State>(motion, exact);
    ASSERT_FALSE(steady.has_value());
    EXPECT_EQ(steady.error(), SteadyStateError::NotPositiveDefinite);
}

// A KalmanFilter on the built-in constant-velocity model with a correlated position fix, run for 2000 steps from a
// wide prior, has the steady state's covariance before and after its update; its gain and innovation covariance
// are computed in plain Eigen from the covariance it predicted. The tolerance leaves room for 2000 steps of
// rounding above the recursion's own, 1024 epsilon.
TEST(SteadyState, EqualsTheKalmanFilterOnceItHasConverged)
{
    auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity>{0.4}, timeStep);
    auto const radar = Emrys::measurementModel(
        Emrys::affineIn(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(radarNoise())
    );
    auto const steady = Emrys::steadyState<State>(motion, radar);
    ASSERT_TRUE(steady.has_value());

    auto filter = KalmanFilter{
        motion,
        GaussianParams<State>{Eigen::Vector4d::Zero(), Eigen::Vector4d{100.0, 100.0, 25.0, 25.0}.asDiagonal()}
    };
    Eigen::Matrix4d before = Eigen::Matrix4d::Zero();
    for (int k = 0; k < 2000; ++k)
    {
        filter.predict();
        before = filter.state().covarianceLower().selfadjointView<Eigen::Lower>();
        ASSERT_TRUE(filter.update(Emrys::observe(radar, Eigen::Vector2d{1.0, -2.0})).has_value());
    }
    Eigen::Matrix4d const after = filter.state().covarianceLower().selfadjointView<Eigen::Lower>();
    expectNear(steady->predictedCovariance(), before, 1e-10);
    expectNear(steady->updatedCovariance(), after, 1e-10);

    // The gain and the innovation covariance, from the converged filter's predicted covariance in plain Eigen.
    Eigen::Matrix<double, 2, 4> h = Eigen::Matrix<double, 2, 4>::Zero();
    h.leftCols<2>().setIdentity();
    Eigen::Matrix2d const s = h * before * h.transpose() + radarNoise();
    Eigen::Matrix<double, 4, 2> const gain = before * h.transpose() * s.inverse();
    expectNear(steady->innovationCovariance(), s, 1e-10);
    expectNear(steady->gain().gain(), gain, 1e-10);
    static_assert(std::remove_cvref_t<decltype(steady->gain())>::HasInnovationCovariance);
}

// The steady state in float, of models spelled in float, agrees with the one in double to float's precision, and
// holds no double.
TEST(SteadyState, InFloat)
{
    auto const radar = Emrys::measurementModel(
        Emrys::affineIn(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(radarNoise())
    );
    auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity>{0.4}, timeStep);
    auto const inDouble = Emrys::steadyState<State>(motion, radar);

    auto const radarInFloat = Emrys::measurementModel(
        Emrys::affineIn(Emrys::on<Position>(Eigen::Matrix2f::Identity())),
        Emrys::additiveNoise(radarNoise().cast<float>().eval())
    );
    auto const motionInFloat = Emrys::fixedStep(ConstantVelocity<Position, Velocity, float>{0.4F}, float(timeStep));
    auto const inFloat = Emrys::steadyState<State, float>(motionInFloat, radarInFloat);
    ASSERT_TRUE(inDouble.has_value());
    ASSERT_TRUE(inFloat.has_value());
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(inFloat->predictedCovariance())>::Scalar, float>);
    expectNear(inFloat->predictedCovariance().cast<double>().eval(), inDouble->predictedCovariance(), 1e-3);
    expectNear(inFloat->gain().gain().cast<double>().eval(), inDouble->gain().gain(), 1e-3);
}

// The steady state the compiler computes is the one steadyState() computes at run time from the models: the same
// type, the same cycles, and the same matrices to rounding, since the two run one recursion, one on the
// coefficients and one in Eigen's expressions. The static_asserts show that the result is a constant.
TEST(SteadyState, AtCompileTimeEqualsAtRunTime)
{
    static_assert(steadyAtCompileTime.doublings() > 1);
    static_assert(steadyAtCompileTime.gain().factorized());

    auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity>{spectralDensity}, timeStep);
    auto const radar = Emrys::measurementModel(
        Emrys::affineIn(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(radarNoise())
    );
    auto const atRunTime = Emrys::steadyState<State>(motion, radar);
    ASSERT_TRUE(atRunTime.has_value());
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(steadyAtCompileTime)>, decltype(atRunTime)::value_type>);
    EXPECT_EQ(steadyAtCompileTime.doublings(), atRunTime->doublings());
    expectNear(steadyAtCompileTime.gain().gain(), atRunTime->gain().gain(), 1e-12);
    expectNear(steadyAtCompileTime.innovationCovariance(), atRunTime->innovationCovariance(), 1e-12);
    expectNear(steadyAtCompileTime.predictedCovariance(), atRunTime->predictedCovariance(), 1e-12);
    expectNear(steadyAtCompileTime.updatedCovariance(), atRunTime->updatedCovariance(), 1e-12);
}

// The gain the compiler computed carries the factorization of its innovation covariance: its NIS and
// log-determinant of a residual are the run-time gain's, whose factorization is Eigen's LLT, to rounding; and a
// FixedGainFilter's update by it, held by reference, gives the update by the run-time gain.
TEST(SteadyState, AtCompileTimeGivesTheStatisticsOfItsGain)
{
    auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity>{spectralDensity}, timeStep);
    auto const radar = Emrys::measurementModel(
        Emrys::affineIn(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(radarNoise())
    );
    auto const atRunTime = Emrys::steadyState<State>(motion, radar);
    ASSERT_TRUE(atRunTime.has_value());

    auto const residual = Eigen::Vector2d{0.7, -1.3};
    auto const fromCompileTime = steadyAtCompileTime.gain().statistics(residual);
    auto const fromRunTime = atRunTime->gain().statistics(residual);
    EXPECT_NEAR(fromCompileTime.nis, fromRunTime.nis, 1e-12);
    EXPECT_NEAR(fromCompileTime.logDeterminant, fromRunTime.logDeterminant, 1e-12);

    auto const mean = Eigen::Vector4d{1.0, 2.0, 0.5, -0.5};
    auto const z = Eigen::Vector2d{1.4, 1.1};
    auto byCompileTime = Emrys::FixedGainFilter{motion, State{}, mean};
    auto byRunTime = Emrys::FixedGainFilter{motion, State{}, mean};
    auto const updatedByCompileTime =
        byCompileTime.update(Emrys::observe(std::cref(steadyAtCompileTime.gain()), radar, z));
    auto const updatedByRunTime = byRunTime.update(Emrys::observe(std::cref(atRunTime->gain()), radar, z));
    ASSERT_TRUE(updatedByCompileTime.has_value());
    ASSERT_TRUE(updatedByRunTime.has_value());
    expectNear(byCompileTime.state(), byRunTime.state(), 1e-12);
    EXPECT_NEAR(updatedByCompileTime->logLikelihood(), updatedByRunTime->logLikelihood(), 1e-12);
}

// The recursion's coefficient loops, which the compiler runs for steadyStateAtCompileTime(), give at run time what
// its Eigen expressions give, and fail as they do: no steady state where the measurements leave a position
// unbounded, and no factorization where neither process nor measurement noise makes the innovation covariance
// positive definite.
TEST(SteadyState, CoefficientOperationsAgreeWithEigensAtRunTime)
{
    using Result = Emrys::SteadyState<State, Linear<2>>;
    using Coefficients = Emrys::internal::CoefficientSteadyStateOperations;
    using Expressions = Emrys::internal::EigenSteadyStateOperations;
    Eigen::Matrix4d const f = constantVelocityTransition;
    Eigen::Matrix4d const q = constantVelocityNoise;
    Eigen::Matrix<double, 2, 4> const h = radarMatrix;
    Eigen::Matrix2d const r = constantRadarNoise;
    auto const options = Emrys::SteadyStateOptions<>{};

    auto const byCoefficients = Emrys::internal::steadyStateDoubling<Coefficients, Result>(f, q, h, r, options);
    auto const byExpressions = Emrys::internal::steadyStateDoubling<Expressions, Result>(f, q, h, r, options);
    ASSERT_TRUE(byCoefficients.has_value());
    ASSERT_TRUE(byExpressions.has_value());
    EXPECT_EQ(byCoefficients->doublings(), byExpressions->doublings());
    expectNear(byCoefficients->gain().gain(), byExpressions->gain().gain(), 1e-12);
    expectNear(byCoefficients->predictedCovariance(), byExpressions->predictedCovariance(), 1e-12);
    expectNear(byCoefficients->updatedCovariance(), byExpressions->updatedCovariance(), 1e-12);

    Eigen::Matrix<double, 2, 4> const doppler{{0.0, 0.0, 1.0, 0.0}, {0.0, 0.0, 0.0, 1.0}};
    auto const few = Emrys::SteadyStateOptions<>{.maxDoublings = 9};
    auto const unbounded = Emrys::internal::steadyStateDoubling<Coefficients, Result>(f, q, doppler, r, few);
    auto const unboundedByExpressions =
        Emrys::internal::steadyStateDoubling<Expressions, Result>(f, q, doppler, r, few);
    ASSERT_FALSE(unbounded.has_value());
    ASSERT_FALSE(unboundedByExpressions.has_value());
    EXPECT_EQ(unbounded.error(), SteadyStateError::NotConverged);
    EXPECT_EQ(unboundedByExpressions.error(), SteadyStateError::NotConverged);

    // Allowed 1000 doublings, the position's variance, which grows as the cube of the cycles, would pass double's
    // range at about doubling 340; before that, rounding loses its growth and the doubling stalls on a matrix with
    // negative variances, about doubling 60, which neither takes for a limit.
    auto const many = Emrys::SteadyStateOptions<>{.maxDoublings = 1000};
    auto const overflowed = Emrys::internal::steadyStateDoubling<Coefficients, Result>(f, q, doppler, r, many);
    auto const overflowedByExpressions =
        Emrys::internal::steadyStateDoubling<Expressions, Result>(f, q, doppler, r, many);
    ASSERT_FALSE(overflowed.has_value());
    ASSERT_FALSE(overflowedByExpressions.has_value());
    EXPECT_EQ(overflowed.error(), SteadyStateError::NotConverged);
    EXPECT_EQ(overflowedByExpressions.error(), SteadyStateError::NotConverged);

    Eigen::Matrix4d const noProcessNoise = Eigen::Matrix4d::Zero();
    Eigen::Matrix2d const noMeasurementNoise = Eigen::Matrix2d::Zero();
    auto const singular =
        Emrys::internal::steadyStateDoubling<Coefficients, Result>(f, noProcessNoise, h, noMeasurementNoise, options);
    auto const singularByExpressions =
        Emrys::internal::steadyStateDoubling<Expressions, Result>(f, noProcessNoise, h, noMeasurementNoise, options);
    ASSERT_FALSE(singular.has_value());
    ASSERT_FALSE(singularByExpressions.has_value());
    EXPECT_EQ(singular.error(), SteadyStateError::NotPositiveDefinite);
    EXPECT_EQ(singularByExpressions.error(), SteadyStateError::NotPositiveDefinite);
}

// The scalar random walk of EqualsTheScalarRiccatiSolution, computed by the compiler in float, holds no double and
// is steadyState()'s in float to rounding. Both are the closed form to within 1e-3: float's default tolerance,
// 1024 epsilon, stops the recursion about 1e-4 short of the limit, as in SteadyState.InFloat.
TEST(SteadyState, AtCompileTimeInFloat)
{
    constexpr float q = 0.3F;
    constexpr float r = 2.0F;
    constexpr auto one = Eigen::Matrix<float, 1, 1>{{1.0F}};
    constexpr auto steady = Emrys::steadyStateAtCompileTime<Linear<1>, Linear<1>, float>(
        one,
        Eigen::Matrix<float, 1, 1>{{q}},
        one,
        Eigen::Matrix<float, 1, 1>{{r}}
    );
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(steady.predictedCovariance())>::Scalar, float>);

    auto const walk = Emrys::fixedStep(
        Emrys::processModel(
            Emrys::affineIn(Eigen::Matrix<float, 1, 1>{1.0F}),
            Emrys::additiveNoise(Eigen::Matrix<float, 1, 1>{q})
        ),
        float(timeStep)
    );
    auto const sensor = Emrys::measurementModel(
        Emrys::affineIn(Eigen::Matrix<float, 1, 1>{1.0F}),
        Emrys::additiveNoise(Eigen::Matrix<float, 1, 1>{r})
    );
    auto const atRunTime = Emrys::steadyState<Linear<1>, float>(walk, sensor);
    ASSERT_TRUE(atRunTime.has_value());
    EXPECT_EQ(steady.doublings(), atRunTime->doublings());
    EXPECT_NEAR(steady.predictedCovariance()(0, 0), atRunTime->predictedCovariance()(0, 0), 1e-6);
    EXPECT_NEAR(steady.gain().gain()(0, 0), atRunTime->gain().gain()(0, 0), 1e-6);

    double const p = (q + std::sqrt(double(q) * q + 4.0 * q * r)) / 2.0;
    EXPECT_NEAR(steady.predictedCovariance()(0, 0), p, 1e-3);
    EXPECT_NEAR(steady.gain().gain()(0, 0), p / (p + r), 1e-3);
    EXPECT_NEAR(steady.innovationCovariance()(0, 0), p + r, 1e-3);
}

// A position that only its velocity's measurement constrains has a variance that grows at every step, so the
// recursion does not settle: NotConverged, within the cycles the options allow.
TEST(SteadyState, DoesNotConvergeWhereTheMeasurementsDoNotBoundTheCovariance)
{
    auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity>{0.4}, timeStep);
    auto const doppler = Emrys::measurementModel(
        Emrys::affineIn(Emrys::on<Velocity>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(radarNoise())
    );
    auto const steady = Emrys::steadyState<State>(motion, doppler, {.maxDoublings = 9});
    ASSERT_FALSE(steady.has_value());
    EXPECT_EQ(steady.error(), SteadyStateError::NotConverged);
}

// A block with no process noise starts with no variance and keeps none: its rows of the gain are zero, and the
// recursion settles at once.
TEST(SteadyState, GivesNoGainToABlockNoNoiseReaches)
{
    auto const still = Emrys::fixedStep(Emrys::Constant<Range>{}, timeStep);
    auto const sensor = Emrys::measurementModel(
        Emrys::affineIn(Emrys::on<Range>(Eigen::Matrix<double, 1, 1>{1.0})),

        Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{2.0})
    );
    auto const steady = Emrys::steadyState<Composite<Range>>(still, sensor);
    ASSERT_TRUE(steady.has_value());
    EXPECT_EQ(steady->gain().gain()(0, 0), 0.0);
    EXPECT_EQ(steady->predictedCovariance()(0, 0), 0.0);
}

// The alpha-beta coefficients of a tracking index are the steady-state gain of the model they are derived for: a
// position and a velocity with an acceleration of standard deviation sigma_w held over each step,
// Q = sigma_w^2 Gamma Gamma^T with Gamma = (T^2 / 2, T), and a position measurement of standard deviation sigma_v.
// The gain is (alpha, beta / T), over indices from a quiet target to a maneuvering one.
TEST(AlphaBeta, CoefficientsOfATrackingIndexAreTheSteadyStateGain)
{
    double const sigmaV = 3.0;
    Eigen::Matrix2d const f{{1.0, timeStep}, {0.0, 1.0}};
    Eigen::Vector2d const gamma{timeStep * timeStep / 2.0, timeStep};
    Eigen::Matrix<double, 1, 2> const h{{1.0, 0.0}};
    for (double const index : {0.01, 0.1, 1.0, 10.0})
    {
        double const sigmaW = index * sigmaV / (timeStep * timeStep);
        Eigen::Matrix2d const q = sigmaW * sigmaW * gamma * gamma.transpose();
        auto const motion =
            Emrys::fixedStep(Emrys::processModel(Emrys::affineIn(f), Emrys::additiveNoise(q)), timeStep);
        auto const sensor = Emrys::measurementModel(
            Emrys::affineIn(h),
            Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{sigmaV * sigmaV})
        );
        auto const steady = Emrys::steadyState<Track>(motion, sensor);
        ASSERT_TRUE(steady.has_value()) << "index " << index;

        auto const coefficients = Emrys::alphaBetaCoefficients(Emrys::TrackingIndex{index});
        EXPECT_NEAR(steady->gain().gain()(0, 0), coefficients.alpha, 1e-9) << "index " << index;
        EXPECT_NEAR(steady->gain().gain()(1, 0), coefficients.beta / timeStep, 1e-9) << "index " << index;
    }
}

// The alpha-beta-gamma coefficients of a tracking index are the steady-state gain of the model they are derived
// for: a position, a velocity, and an acceleration, whose acceleration takes an independent increment of standard
// deviation sigma_w over each step, Q = sigma_w^2 Gamma Gamma^T with Gamma = (T^2 / 2, T, 1). The gain is
// (alpha, beta / T, gamma / T^2).
TEST(AlphaBeta, GammaCoefficientsOfATrackingIndexAreTheSteadyStateGain)
{
    double const sigmaV = 3.0;
    Eigen::Matrix3d const f{{1.0, timeStep, timeStep * timeStep / 2.0}, {0.0, 1.0, timeStep}, {0.0, 0.0, 1.0}};
    Eigen::Vector3d const gamma{timeStep * timeStep / 2.0, timeStep, 1.0};
    Eigen::Matrix<double, 1, 3> const h{{1.0, 0.0, 0.0}};
    for (double const index : {0.01, 0.1, 1.0, 10.0})
    {
        double const sigmaW = index * sigmaV / (timeStep * timeStep);
        Eigen::Matrix3d const q = sigmaW * sigmaW * gamma * gamma.transpose();
        auto const motion =
            Emrys::fixedStep(Emrys::processModel(Emrys::affineIn(f), Emrys::additiveNoise(q)), timeStep);
        auto const sensor = Emrys::measurementModel(
            Emrys::affineIn(h),
            Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{sigmaV * sigmaV})
        );
        auto const steady = Emrys::steadyState<ManeuveringTrack>(motion, sensor);
        ASSERT_TRUE(steady.has_value()) << "index " << index;

        auto const coefficients = Emrys::alphaBetaGammaCoefficients(Emrys::TrackingIndex{index});
        EXPECT_NEAR(steady->gain().gain()(0, 0), coefficients.alpha, 1e-9) << "index " << index;
        EXPECT_NEAR(steady->gain().gain()(1, 0), coefficients.beta / timeStep, 1e-9) << "index " << index;
        EXPECT_NEAR(steady->gain().gain()(2, 0), coefficients.gamma / (timeStep * timeStep), 1e-9) << "index " << index;
    }
}

namespace
{

// Expects the closed-form gain of a ConstantVelocity block, \a closed, to be the gain and innovation covariance of
// \a steady, steadyState()'s on the same model, within \a tolerance: its rows on Position, then on Velocity.
template <typename Closed, typename Steady>
void
expectTheSteadyStateGain(Closed const & closed, Steady const & steady, double tolerance)
{
    auto const & rows = closed.gain().placed();
    expectNear(std::get<0>(rows).value, steady.gain().gain().template topRows<2>().eval(), tolerance);
    expectNear(std::get<1>(rows).value, steady.gain().gain().template bottomRows<2>().eval(), tolerance);
    expectNear(closed.innovationCovarianceLower(), steady.innovationCovariance(), tolerance);
}

}  // namespace

// The closed form of a ConstantVelocity block with a correlated position fix is steadyState()'s gain and innovation
// covariance on the same model, within the doubling's tolerance; and a FixedGainFilter updated by either gain
// reaches the same estimate with the same log-likelihood, so the closed form's innovation covariance gives the
// update's statistics.
TEST(AlphaBeta, GainOfAConstantVelocityBlockIsTheSteadyStateGain)
{
    auto const block = ConstantVelocity<Position, Velocity>{0.4};
    auto const motion = Emrys::fixedStep(block, timeStep);
    auto const radar = Emrys::measurementModel(
        Emrys::affineIn(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(radarNoise())
    );
    auto const steady = Emrys::steadyState<State>(motion, radar);
    auto const closed = Emrys::alphaBeta(block, timeStep, radarNoise());
    ASSERT_TRUE(steady.has_value());
    ASSERT_TRUE(closed.has_value());
    expectTheSteadyStateGain(*closed, *steady, 1e-10);
    static_assert(std::remove_cvref_t<decltype(*closed)>::HasInnovationCovariance);

    auto const mean = Eigen::Vector4d{1.0, 2.0, 0.5, -0.5};
    auto const z = Eigen::Vector2d{1.4, 1.1};
    auto byClosedForm = Emrys::FixedGainFilter{motion, State{}, mean};
    auto bySteadyState = Emrys::FixedGainFilter{motion, State{}, mean};
    auto const updatedByClosedForm = byClosedForm.update(Emrys::observe(std::cref(*closed), radar, z));
    auto const updatedBySteadyState = bySteadyState.update(Emrys::observe(std::cref(steady->gain()), radar, z));
    ASSERT_TRUE(updatedByClosedForm.has_value());
    ASSERT_TRUE(updatedBySteadyState.has_value());
    expectNear(byClosedForm.state(), bySteadyState.state(), 1e-10);
    EXPECT_NEAR(updatedByClosedForm->logLikelihood(), updatedBySteadyState->logLikelihood(), 1e-10);
}

// A spectral density that differs between the coordinates and is correlated across them, with a correlated
// position fix: the generalized eigenvectors of the two decouple the axes, and the gain, which is then not
// symmetric on either block, is steadyState()'s.
TEST(AlphaBeta, GainOfAConstantVelocityBlockWithAMatrixDensity)
{
    Eigen::Matrix2d const density{{0.4, 0.15}, {0.15, 0.1}};
    auto const block = ConstantVelocity<Position, Velocity>{density};
    auto const radar = Emrys::measurementModel(
        Emrys::affineIn(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(radarNoise())
    );
    auto const steady = Emrys::steadyState<State>(Emrys::fixedStep(block, timeStep), radar);
    auto const closed = Emrys::alphaBeta(block, timeStep, radarNoise());
    ASSERT_TRUE(steady.has_value());
    ASSERT_TRUE(closed.has_value());
    expectTheSteadyStateGain(*closed, *steady, 1e-10);
    auto const & positionGain = std::get<0>(closed->gain().placed()).value;
    EXPECT_GT(std::abs(positionGain(0, 1) - positionGain(1, 0)), 1e-3);
}

// On one coordinate, with the measurement's standard deviation sigma_v = 3 and the block given the spectral density
// sigma_w^2 T, which adds the variance per step of an acceleration of standard deviation sigma_w held over it, the
// closed form is steadyState()'s gain at tracking indices from a quiet target to a maneuvering one; at index 1 it
// is alpha = 0.756738 and beta = 0.493216, the values the guide's table prints, against Kalata's 0.75 and 0.5.
TEST(AlphaBeta, GainOfAOneCoordinateBlockAtATrackingIndex)
{
    double const sigmaV = 3.0;
    auto const noise = Eigen::Matrix<double, 1, 1>{sigmaV * sigmaV};
    for (double const index : {0.01, 0.1, 1.0, 10.0})
    {
        double const sigmaW = index * sigmaV / (timeStep * timeStep);
        auto const block = ConstantVelocity<Range, RangeRate>{sigmaW * sigmaW * timeStep};
        auto const sensor = Emrys::measurementModel(
            Emrys::affineIn(Emrys::on<Range>(Eigen::Matrix<double, 1, 1>{1.0})),

            Emrys::additiveNoise(noise)
        );
        auto const steady = Emrys::steadyState<Track>(Emrys::fixedStep(block, timeStep), sensor);
        auto const closed = Emrys::alphaBeta(block, timeStep, noise);
        ASSERT_TRUE(steady.has_value()) << "index " << index;
        ASSERT_TRUE(closed.has_value()) << "index " << index;
        auto const & rows = closed->gain().placed();
        double const alpha = std::get<0>(rows).value(0, 0);
        double const beta = std::get<1>(rows).value(0, 0) * timeStep;
        EXPECT_NEAR(alpha, steady->gain().gain()(0, 0), 1e-9) << "index " << index;
        EXPECT_NEAR(beta / timeStep, steady->gain().gain()(1, 0), 1e-9) << "index " << index;
        EXPECT_NEAR(closed->innovationCovarianceLower()(0, 0), steady->innovationCovariance()(0, 0), 1e-9 * sigmaV)
            << "index " << index;
        if (index == 1.0)
        {
            EXPECT_NEAR(alpha, 0.756738, 1e-6);
            EXPECT_NEAR(beta, 0.493216, 1e-6);
        }
    }
}

// A coordinate that no process noise reaches gets no gain, as steadyState() gives a Constant block none, and its
// innovation covariance is the measurement noise alone.
TEST(AlphaBeta, GivesNoGainToACoordinateNoNoiseReaches)
{
    Eigen::Matrix2d const density{{0.4, 0.0}, {0.0, 0.0}};
    Eigen::Matrix2d const noise{{0.8, 0.0}, {0.0, 1.5}};
    auto const closed = Emrys::alphaBeta(ConstantVelocity<Position, Velocity>{density}, timeStep, noise);
    ASSERT_TRUE(closed.has_value());
    auto const & rows = closed->gain().placed();
    EXPECT_GT(std::get<0>(rows).value(0, 0), 0.0);
    EXPECT_NEAR(std::get<0>(rows).value(1, 1), 0.0, 1e-15);
    EXPECT_NEAR(std::get<1>(rows).value(1, 1), 0.0, 1e-15);
    EXPECT_NEAR(closed->innovationCovarianceLower()(1, 1), 1.5, 1e-12);
}

// A measurement noise that is not positive definite, and a spectral density with a negative eigenvalue, have no
// steady state to give.
TEST(AlphaBeta, RefusesNoisesThatAreNotPositive)
{
    auto const block = ConstantVelocity<Position, Velocity>{0.4};
    auto const singular = Emrys::alphaBeta(block, timeStep, Eigen::Matrix2d{{1.0, 1.0}, {1.0, 1.0}});
    ASSERT_FALSE(singular.has_value());
    EXPECT_EQ(singular.error(), SteadyStateError::NotPositiveDefinite);

    auto const indefinite = ConstantVelocity<Position, Velocity>{Eigen::Matrix2d{{0.4, 0.0}, {0.0, -0.1}}};
    auto const negative = Emrys::alphaBeta(indefinite, timeStep, radarNoise());
    ASSERT_FALSE(negative.has_value());
    EXPECT_EQ(negative.error(), SteadyStateError::NotPositiveDefinite);
}

// The closed form in float, from a block and a noise in float, holds no double and agrees with the one in double
// to float's precision.
TEST(AlphaBeta, GainOfAConstantVelocityBlockInFloat)
{
    auto const inDouble = Emrys::alphaBeta(ConstantVelocity<Position, Velocity>{0.4}, timeStep, radarNoise());
    auto const inFloat = Emrys::alphaBeta(
        ConstantVelocity<Position, Velocity, float>{0.4F},
        float(timeStep),
        radarNoise().cast<float>().eval()
    );
    ASSERT_TRUE(inDouble.has_value());
    ASSERT_TRUE(inFloat.has_value());
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(*inFloat)>::Scalar, float>);
    expectNear(
        std::get<0>(inFloat->gain().placed()).value.cast<double>().eval(),
        std::get<0>(inDouble->gain().placed()).value,
        1e-5
    );
    expectNear(inFloat->innovationCovarianceLower().cast<double>().eval(), inDouble->innovationCovarianceLower(), 1e-5);
}
