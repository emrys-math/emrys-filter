// steadyState(): the gain and covariances a Kalman filter converges to on a time-invariant linear model observed once
// per step, against the closed form of the scalar Riccati equation, against a KalmanFilter run until it has
// converged, and where the recursion has no steady state to find; its closed forms for a RandomWalk and a
// ConstantVelocity against its doubling; its check of the result's stability; the call's inputs; and the alpha-beta
// and alpha-beta-gamma coefficients of a tracking index, against steadyState() on the models they are derived for.
// Headers under test: Models/SteadyState.h, Models/AlphaBeta.h. The evidence for #18.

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

// The models of EqualsTheKalmanFilterOnceItHasConverged as matrices: ConstantVelocity's transition over the step,
// and its noise, white noise in continuous time of spectral density 0.4 per coordinate, q (T^3 / 3, T^2 / 2;
// T^2 / 2, T) over the step; and the radar's matrix, which reads the position.
constexpr double spectralDensity = 0.4;

Eigen::Matrix4d
constantVelocityTransition()
{
    Eigen::Matrix4d f = Eigen::Matrix4d::Identity();
    f.topRightCorner<2, 2>().diagonal().setConstant(timeStep);
    return f;
}

Eigen::Matrix4d
constantVelocityNoise()
{
    Eigen::Matrix4d q = Eigen::Matrix4d::Zero();
    q.topLeftCorner<2, 2>().diagonal().setConstant(spectralDensity * timeStep * timeStep * timeStep / 3.0);
    q.topRightCorner<2, 2>().diagonal().setConstant(spectralDensity * timeStep * timeStep / 2.0);
    q.bottomLeftCorner<2, 2>().diagonal().setConstant(spectralDensity * timeStep * timeStep / 2.0);
    q.bottomRightCorner<2, 2>().diagonal().setConstant(spectralDensity * timeStep);
    return q;
}

Eigen::Matrix<double, 2, 4>
radarMatrix()
{
    Eigen::Matrix<double, 2, 4> h = Eigen::Matrix<double, 2, 4>::Zero();
    h.leftCols<2>().setIdentity();
    return h;
}

}  // namespace

// On a scalar random walk observed directly, F = H = 1, the propagated variance solves p^2 - q p - q r = 0, so
// p = (q + sqrt(q^2 + 4 q r)) / 2, the gain is p / (p + r), the innovation variance p + r, and the updated variance
// p r / (p + r): a hand computation.
TEST(SteadyState, EqualsTheScalarRiccatiSolution)
{
    double const q = 0.3;
    double const r = 2.0;
    auto const walk = Emrys::fixedStep(
        Emrys::processModel(
            Emrys::affine(Eigen::Matrix<double, 1, 1>{1.0}),
            Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{q})
        ),
        timeStep
    );
    auto const sensor = Emrys::measurementModel(
        Emrys::affine(Eigen::Matrix<double, 1, 1>{1.0}),
        Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{r})
    );
    auto const steady = Emrys::steadyState<Linear<1>>(walk, sensor);
    ASSERT_TRUE(steady.has_value());

    double const p = (q + std::sqrt(q * q + 4.0 * q * r)) / 2.0;
    EXPECT_NEAR(steady->propagatedCovariance()(0, 0), p, 1e-12);
    EXPECT_NEAR(steady->gain()(0, 0), p / (p + r), 1e-12);
    EXPECT_NEAR(steady->innovationCovariance()(0, 0), p + r, 1e-12);
    EXPECT_NEAR(steady->updatedCovariance()(0, 0), p * r / (p + r), 1e-12);
    EXPECT_GE(steady->doublings(), 1);
}

// Doubling k computes the Kalman filter's propagated covariance at cycle 2^k of the recursion started from P = Q,
// against a plain-Eigen Riccati recursion: the first doubling, which a tolerance no change exceeds returns, is cycle 2,
// and the doubling that settles, after a handful where the recursion takes tens of cycles, is cycle 2^k.
TEST(SteadyState, DoublingComputesThePropagatedCovarianceAtCycleTwoToTheK)
{
    using Result = Emrys::SteadyState<State, Linear<2>>;
    Eigen::Matrix4d const f = constantVelocityTransition();
    Eigen::Matrix4d const q = constantVelocityNoise();
    Eigen::Matrix<double, 2, 4> const h = radarMatrix();
    Eigen::Matrix2d const r = radarNoise();

    // P^-_{n+1} = F (P^-_n - K H P^-_n) F^T + Q, K = P^-_n H^T (H P^-_n H^T + R)^{-1}, from P^-_1 = Q.
    auto const propagatedAtCycle = [&](int cycles) {
        Eigen::Matrix4d propagated = q;
        for (int cycle = 1; cycle < cycles; ++cycle)
        {
            Eigen::Matrix<double, 4, 2> const gain =
                propagated * h.transpose() * (h * propagated * h.transpose() + r).inverse();
            propagated = f * (propagated - gain * h * propagated) * f.transpose() + q;
        }
        return propagated;
    };

    auto const first = Emrys::SteadyStateOptions<>{.tolerance = 1e300};
    auto const atFirst = Emrys::internal::steadyStateDoubling<Result>(f, q, h, r, first);
    ASSERT_TRUE(atFirst.has_value());
    EXPECT_EQ(atFirst->doublings(), 1);
    expectNear(atFirst->propagatedCovariance(), propagatedAtCycle(2), 1e-12);

    auto const settled = Emrys::internal::steadyStateDoubling<Result>(f, q, h, r, {});
    ASSERT_TRUE(settled.has_value());
    EXPECT_LE(settled->doublings(), 8);
    expectNear(settled->propagatedCovariance(), propagatedAtCycle(1 << settled->doublings()), 1e-12);

    auto const never = Emrys::SteadyStateOptions<>{.tolerance = -1.0, .maxDoublings = 3};
    auto const stopped = Emrys::internal::steadyStateDoubling<Result>(f, q, h, r, never);
    ASSERT_FALSE(stopped.has_value());
    EXPECT_EQ(stopped.error(), SteadyStateError::NotConverged);
}

// The doubling forms H^T R^{-1} H, so a sensor with no noise on a coordinate is refused even where the propagated
// covariance would make the innovation covariance positive definite.
TEST(SteadyState, RefusesMeasurementNoiseThatIsNotPositiveDefinite)
{
    auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity>{0.4}, timeStep);
    auto const exact = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(Eigen::Matrix2d{{1.0, 0.0}, {0.0, 0.0}})
    );
    auto const steady = Emrys::steadyState<State>(motion, exact);
    ASSERT_FALSE(steady.has_value());
    EXPECT_EQ(steady.error(), SteadyStateError::NotPositiveDefinite);
}

// A KalmanFilter on the built-in constant-velocity model with a correlated position fix, run for 2000 steps from a
// wide prior, has the steady state's covariance before and after its update; its gain and innovation covariance
// are computed in plain Eigen from the covariance it propagated. The tolerance leaves room for 2000 steps of
// rounding above the recursion's own, 1024 epsilon.
TEST(SteadyState, EqualsTheKalmanFilterOnceItHasConverged)
{
    auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity>{0.4}, timeStep);
    auto const radar = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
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
        filter.propagate();
        before = filter.state().covarianceLower().selfadjointView<Eigen::Lower>();
        ASSERT_TRUE(filter.update(Emrys::observe(radar, Eigen::Vector2d{1.0, -2.0})).has_value());
    }
    Eigen::Matrix4d const after = filter.state().covarianceLower().selfadjointView<Eigen::Lower>();
    expectNear(steady->propagatedCovariance(), before, 1e-10);
    expectNear(steady->updatedCovariance(), after, 1e-10);

    // The gain and the innovation covariance, from the converged filter's propagated covariance in plain Eigen.
    Eigen::Matrix<double, 2, 4> h = Eigen::Matrix<double, 2, 4>::Zero();
    h.leftCols<2>().setIdentity();
    Eigen::Matrix2d const s = h * before * h.transpose() + radarNoise();
    Eigen::Matrix<double, 4, 2> const gain = before * h.transpose() * s.inverse();
    expectNear(steady->innovationCovariance(), s, 1e-10);
    expectNear(steady->gain(), gain, 1e-10);
    EXPECT_EQ(steady->doublings(), 0) << "the closed form of a ConstantVelocity block measured directly";
    EXPECT_TRUE(steady->innovationCholesky().isPositiveDefinite());
}

// The steady state in float, of models spelled in float, agrees with the one in double to float's precision, and
// holds no double.
TEST(SteadyState, InFloat)
{
    auto const radar = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(radarNoise())
    );
    auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity>{0.4}, timeStep);
    auto const inDouble = Emrys::steadyState<State>(motion, radar);

    auto const radarInFloat = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2f::Identity())),
        Emrys::additiveNoise(radarNoise().cast<float>().eval())
    );
    auto const motionInFloat = Emrys::fixedStep(ConstantVelocity<Position, Velocity, float>{0.4F}, float(timeStep));
    auto const inFloat = Emrys::steadyState<State, float>(motionInFloat, radarInFloat);
    ASSERT_TRUE(inDouble.has_value());
    ASSERT_TRUE(inFloat.has_value());
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(inFloat->propagatedCovariance())>::Scalar, float>);
    expectNear(inFloat->propagatedCovariance().cast<double>().eval(), inDouble->propagatedCovariance(), 1e-3);
    expectNear(inFloat->gain().cast<double>().eval(), inDouble->gain(), 1e-3);
}

// A position that only its velocity's measurement constrains has a variance that grows at every step, so the
// recursion does not settle: NotConverged, within the cycles the options allow.
TEST(SteadyState, DoesNotConvergeWhereTheMeasurementsDoNotBoundTheCovariance)
{
    auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity>{0.4}, timeStep);
    auto const doppler = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Velocity>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(radarNoise())
    );
    auto const steady = Emrys::steadyState<State>({.maxDoublings = 9}, motion, doppler);
    ASSERT_FALSE(steady.has_value());
    EXPECT_EQ(steady.error(), SteadyStateError::NotConverged);
}

// A block with no process noise starts with no variance and keeps none: its rows of the gain are zero, and the
// recursion settles at once.
TEST(SteadyState, GivesNoGainToABlockNoNoiseReaches)
{
    auto const still = Emrys::fixedStep(Emrys::Constant<Range>{}, timeStep);
    auto const sensor = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Range>(Eigen::Matrix<double, 1, 1>{1.0})),

        Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{2.0})
    );
    auto const steady = Emrys::steadyState<Composite<Range>>(still, sensor);
    ASSERT_TRUE(steady.has_value());
    EXPECT_EQ(steady->gain()(0, 0), 0.0);
    EXPECT_EQ(steady->propagatedCovariance()(0, 0), 0.0);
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
        auto const motion = Emrys::fixedStep(Emrys::processModel(Emrys::affine(f), Emrys::additiveNoise(q)), timeStep);
        auto const sensor = Emrys::measurementModel(
            Emrys::affine(h),
            Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{sigmaV * sigmaV})
        );
        auto const steady = Emrys::steadyState<Track>(motion, sensor);
        ASSERT_TRUE(steady.has_value()) << "index " << index;

        auto const coefficients = Emrys::alphaBetaCoefficients(Emrys::TrackingIndex{index});
        EXPECT_NEAR(steady->gain()(0, 0), coefficients.alpha, 1e-9) << "index " << index;
        EXPECT_NEAR(steady->gain()(1, 0), coefficients.beta / timeStep, 1e-9) << "index " << index;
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
        auto const motion = Emrys::fixedStep(Emrys::processModel(Emrys::affine(f), Emrys::additiveNoise(q)), timeStep);
        auto const sensor = Emrys::measurementModel(
            Emrys::affine(h),
            Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{sigmaV * sigmaV})
        );
        auto const steady = Emrys::steadyState<ManeuveringTrack>(motion, sensor);
        ASSERT_TRUE(steady.has_value()) << "index " << index;

        auto const coefficients = Emrys::alphaBetaGammaCoefficients(Emrys::TrackingIndex{index});
        EXPECT_NEAR(steady->gain()(0, 0), coefficients.alpha, 1e-9) << "index " << index;
        EXPECT_NEAR(steady->gain()(1, 0), coefficients.beta / timeStep, 1e-9) << "index " << index;
        EXPECT_NEAR(steady->gain()(2, 0), coefficients.gamma / (timeStep * timeStep), 1e-9) << "index " << index;
    }
}

namespace
{

// Expects \a closed, steadyState()'s result by a closed form, to be \a doubled, the doubling's on the same matrices,
// within \a tolerance: the gain, the innovation covariance, and the covariances before and after the update.
template <typename Closed, typename Doubled>
void
expectTheDoublingsSteadyState(Closed const & closed, Doubled const & doubled, double tolerance)
{
    EXPECT_EQ(closed.doublings(), 0);
    EXPECT_GE(doubled.doublings(), 1);
    expectNear(closed.gain(), doubled.gain(), tolerance);
    expectNear(closed.innovationCovariance(), doubled.innovationCovariance(), tolerance);
    expectNear(closed.propagatedCovariance(), doubled.propagatedCovariance(), tolerance);
    expectNear(closed.updatedCovariance(), doubled.updatedCovariance(), tolerance);
}

// ConstantVelocity's noise over the step for the spectral density \a density, over (Position, Velocity).
Eigen::Matrix4d
constantVelocityNoise(Eigen::Matrix2d const & density)
{
    Eigen::Matrix4d q = Eigen::Matrix4d::Zero();
    q.topLeftCorner<2, 2>() = density * timeStep * timeStep * timeStep / 3.0;
    q.topRightCorner<2, 2>() = density * timeStep * timeStep / 2.0;
    q.bottomLeftCorner<2, 2>() = density * timeStep * timeStep / 2.0;
    q.bottomRightCorner<2, 2>() = density * timeStep;
    return q;
}

auto
makeRadar()
{
    return Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(radarNoise())
    );
}

}  // namespace

// A RandomWalk over the whole state, measured directly, has its steady state in closed form, which is the
// doubling's on its matrices, for a spectral density correlated across the coordinates and a correlated noise.
TEST(SteadyState, ARandomWalkHasAClosedForm)
{
    Eigen::Matrix2d const density{{0.4, 0.15}, {0.15, 0.1}};
    auto const walk = Emrys::fixedStep(Emrys::RandomWalk<Position>{density}, timeStep);
    auto const sensor = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(radarNoise())
    );
    auto const closed = Emrys::steadyState<Composite<Position>>(walk, sensor);
    ASSERT_TRUE(closed.has_value());

    using Result = Emrys::SteadyState<Composite<Position>, Linear<2>>;
    Eigen::Matrix2d const identity = Eigen::Matrix2d::Identity();
    Eigen::Matrix2d const noise = density * timeStep;
    auto const doubled = Emrys::internal::steadyStateDoubling<Result>(identity, noise, identity, radarNoise(), {});
    ASSERT_TRUE(doubled.has_value());
    expectTheDoublingsSteadyState(*closed, *doubled, 1e-10);
}

// A ConstantVelocity block measured directly in position has its steady state in closed form, which is the
// doubling's on its matrices: for a spectral density the same on both coordinates, and for one that differs between
// them and is correlated across them, whose gain is then not symmetric on either block.
TEST(SteadyState, AConstantVelocityBlockHasAClosedForm)
{
    using Result = Emrys::SteadyState<State, Linear<2>>;
    for (Eigen::Matrix2d const density :
         {Eigen::Matrix2d{0.4 * Eigen::Matrix2d::Identity()}, Eigen::Matrix2d{{0.4, 0.15}, {0.15, 0.1}}})
    {
        auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity>{density}, timeStep);
        auto const closed = Emrys::steadyState<State>(motion, makeRadar());
        ASSERT_TRUE(closed.has_value());
        auto const doubled = Emrys::internal::steadyStateDoubling<Result>(
            constantVelocityTransition(),
            constantVelocityNoise(density),
            radarMatrix(),
            radarNoise(),
            {}
        );
        ASSERT_TRUE(doubled.has_value());
        expectTheDoublingsSteadyState(*closed, *doubled, 1e-10);
    }
    auto const motion =
        Emrys::fixedStep(ConstantVelocity<Position, Velocity>{Eigen::Matrix2d{{0.4, 0.15}, {0.15, 0.1}}}, timeStep);
    auto const closed = Emrys::steadyState<State>(motion, makeRadar());
    ASSERT_TRUE(closed.has_value());
    EXPECT_GT(std::abs(closed->gain()(0, 1) - closed->gain()(1, 0)), 1e-3);
}

// On one coordinate, with the measurement's standard deviation sigma_v = 3 and the block given the spectral density
// sigma_w^2 T, which adds the variance per step of an acceleration of standard deviation sigma_w held over it, the
// closed form is the doubling's gain at tracking indices from a quiet target to a maneuvering one; at index 1 it is
// alpha = 0.756738 and beta = 0.493216, the values the guide's table prints, against Kalata's 0.75 and 0.5.
TEST(SteadyState, AOneCoordinateBlockAtATrackingIndex)
{
    double const sigmaV = 3.0;
    auto const noise = Eigen::Matrix<double, 1, 1>{sigmaV * sigmaV};
    using Result = Emrys::SteadyState<Track, Linear<1>>;
    for (double const index : {0.01, 0.1, 1.0, 10.0})
    {
        double const sigmaW = index * sigmaV / (timeStep * timeStep);
        double const density = sigmaW * sigmaW * timeStep;
        auto const block = ConstantVelocity<Range, RangeRate>{density};
        auto const sensor = Emrys::measurementModel(
            Emrys::affine(Emrys::on<Range>(Eigen::Matrix<double, 1, 1>{1.0})),
            Emrys::additiveNoise(noise)
        );
        auto const closed = Emrys::steadyState<Track>(Emrys::fixedStep(block, timeStep), sensor);
        ASSERT_TRUE(closed.has_value()) << "index " << index;
        Eigen::Matrix2d const f{{1.0, timeStep}, {0.0, 1.0}};
        Eigen::Matrix2d const q{
            {density * timeStep * timeStep * timeStep / 3.0, density * timeStep * timeStep / 2.0},
            {density * timeStep * timeStep / 2.0, density * timeStep}
        };
        auto const doubled =
            Emrys::internal::steadyStateDoubling<Result>(f, q, Eigen::Matrix<double, 1, 2>{{1.0, 0.0}}, noise, {});
        ASSERT_TRUE(doubled.has_value()) << "index " << index;
        expectTheDoublingsSteadyState(*closed, *doubled, 1e-9 * sigmaV * sigmaV);
        if (index == 1.0)
        {
            EXPECT_NEAR(closed->gain()(0, 0), 0.756738, 1e-6);
            EXPECT_NEAR(closed->gain()(1, 0) * timeStep, 0.493216, 1e-6);
        }
    }
}

// A measurement noise that is not positive definite, and a spectral density with a negative eigenvalue, have no
// steady state to give, by the closed form as by the doubling.
TEST(SteadyState, RefusesNoisesThatAreNotPositive)
{
    auto const singular = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(Eigen::Matrix2d{{1.0, 1.0}, {1.0, 1.0}})
    );
    auto const bySingular =
        Emrys::steadyState<State>(Emrys::fixedStep(ConstantVelocity<Position, Velocity>{0.4}, timeStep), singular);
    ASSERT_FALSE(bySingular.has_value());
    EXPECT_EQ(bySingular.error(), SteadyStateError::NotPositiveDefinite);

    auto const indefinite = ConstantVelocity<Position, Velocity>{Eigen::Matrix2d{{0.4, 0.0}, {0.0, -0.1}}};
    auto const negative = Emrys::steadyState<State>(Emrys::fixedStep(indefinite, timeStep), makeRadar());
    ASSERT_FALSE(negative.has_value());
    EXPECT_EQ(negative.error(), SteadyStateError::NotPositiveDefinite);
}

// A coordinate of a ConstantVelocity block that no process noise reaches gets no gain, and its velocity then moves
// its position without bound: the filter with the gain is not stable, by the closed form and by the doubling alike.
TEST(SteadyState, IsUnstableWhereAVelocityIsNotCorrected)
{
    Eigen::Matrix2d const density{{0.4, 0.0}, {0.0, 0.0}};
    auto const closed = Emrys::steadyState<State>(
        Emrys::fixedStep(ConstantVelocity<Position, Velocity>{density}, timeStep),
        makeRadar()
    );
    ASSERT_FALSE(closed.has_value());
    EXPECT_EQ(closed.error(), SteadyStateError::Unstable);

    auto const motion = Emrys::fixedStep(
        Emrys::processModel(
            Emrys::affine(constantVelocityTransition()),
            Emrys::additiveNoise(constantVelocityNoise(density))
        ),
        timeStep
    );
    auto const doubled = Emrys::steadyState<State>(motion, makeRadar());
    ASSERT_FALSE(doubled.has_value());
    EXPECT_EQ(doubled.error(), SteadyStateError::Unstable);
}

namespace
{

struct Push : Linear<1>
{};

}  // namespace

// An uncertain input of the call adds G Sigma G^T to the process noise, and a sure one adds nothing: the steady state
// of a track driven by an input is that of the same track with the input's covariance in its noise, or without it.
TEST(SteadyState, TakesTheCallsInputs)
{
    Eigen::Matrix2d const f{{1.0, timeStep}, {0.0, 1.0}};
    Eigen::Vector2d const g{timeStep * timeStep / 2.0, timeStep};
    Eigen::Matrix2d const q{{0.02, 0.01}, {0.01, 0.05}};
    double const variance = 0.3;
    auto const driven = Emrys::fixedStep(
        Emrys::processModel(
            Emrys::affine(
                Emrys::on<Range>(Eigen::Vector2d{1.0, 0.0}),
                Emrys::on<RangeRate>(Eigen::Vector2d{timeStep, 1.0}),
                Emrys::on<Push>(g)
            ),
            Emrys::writes(Emrys::path<Range>, Emrys::path<RangeRate>),
            Emrys::additiveNoise(q)
        ),
        timeStep
    );
    auto const sensor = Emrys::measurementModel(
        Emrys::affine(Eigen::Matrix<double, 1, 2>{{1.0, 0.0}}),
        Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{2.0})
    );
    auto const push = GaussianParams<Push>{Eigen::Matrix<double, 1, 1>{0.2}, Eigen::Matrix<double, 1, 1>{variance}};
    auto const byInput = Emrys::steadyState<Track>(driven, sensor, push);
    Eigen::Matrix2d const lumpedNoise = q + variance * g * g.transpose();
    auto const lumped = Emrys::steadyState<Track>(
        Emrys::fixedStep(Emrys::processModel(Emrys::affine(f), Emrys::additiveNoise(lumpedNoise)), timeStep),
        sensor
    );
    ASSERT_TRUE(byInput.has_value());
    ASSERT_TRUE(lumped.has_value());
    expectNear(byInput->gain(), lumped->gain(), 1e-12);
    expectNear(byInput->propagatedCovariance(), lumped->propagatedCovariance(), 1e-12);

    auto const bySure = Emrys::steadyState<Track>(driven, sensor, Emrys::sure<Push>(Eigen::Matrix<double, 1, 1>{0.2}));
    auto const plain = Emrys::steadyState<Track>(
        Emrys::fixedStep(Emrys::processModel(Emrys::affine(f), Emrys::additiveNoise(q)), timeStep),
        sensor
    );
    ASSERT_TRUE(bySure.has_value());
    ASSERT_TRUE(plain.has_value());
    expectNear(bySure->gain(), plain->gain(), 1e-12);
}

// The alpha-beta gain of coefficients is a Rows of the two blocks, alpha and beta / T times the identity.
TEST(AlphaBeta, AGainOfCoefficientsIsRowsOfTheBlocks)
{
    auto const gain =
        Emrys::alphaBeta<Position, Velocity>(Emrys::AlphaBetaCoefficients{.alpha = 0.5, .beta = 0.2}, timeStep);
    static_assert(Emrys::internal::isRows<std::remove_cvref_t<decltype(gain)>>);
    auto const & rows = gain.placed();
    expectNear(std::get<0>(rows).value, Eigen::Matrix2d{0.5 * Eigen::Matrix2d::Identity()}, 0.0);
    expectNear(std::get<1>(rows).value, Eigen::Matrix2d{0.2 / timeStep * Eigen::Matrix2d::Identity()}, 0.0);
}