// steadyState(): the gain and covariances a Kalman filter converges to on a time-invariant linear model observed once
// per step, against the closed form of the scalar Riccati equation, against a KalmanFilter run until it has
// converged, and where the recursion has no steady state to find; and the alpha-beta and alpha-beta-gamma
// coefficients of a tracking index, against steadyState() on the models they are derived for. Headers under test:
// Models/SteadyState.h, Models/AlphaBeta.h, Models/FixedGain.h. The evidence for roadmap step 17zm.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <cmath>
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

}  // namespace

// On a scalar random walk observed directly, F = H = 1, the predicted variance solves p^2 - q p - q r = 0, so
// p = (q + sqrt(q^2 + 4 q r)) / 2, the gain is p / (p + r), the innovation variance p + r, and the updated variance
// p r / (p + r): a hand computation.
TEST(SteadyState, EqualsTheScalarRiccatiSolution)
{
    double const q = 0.3;
    double const r = 2.0;
    auto const walk = Emrys::fixedStep(
        Emrys::processModel(Eigen::Matrix<double, 1, 1>{1.0}, Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{q})),
        timeStep
    );
    auto const sensor =
        Emrys::measurementModel(Eigen::Matrix<double, 1, 1>{1.0}, Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{r}));
    auto const steady = Emrys::steadyState<Linear<1>>(walk, sensor);
    ASSERT_TRUE(steady.has_value());

    double const p = (q + std::sqrt(q * q + 4.0 * q * r)) / 2.0;
    EXPECT_NEAR(steady->predictedCovariance()(0, 0), p, 1e-12);
    EXPECT_NEAR(steady->gain().gain()(0, 0), p / (p + r), 1e-12);
    EXPECT_NEAR(steady->innovationCovariance()(0, 0), p + r, 1e-12);
    EXPECT_NEAR(steady->updatedCovariance()(0, 0), p * r / (p + r), 1e-12);
    EXPECT_GT(steady->iterations(), 1);
}

// A KalmanFilter on the built-in constant-velocity model with a correlated position fix, run for 2000 steps from a
// wide prior, has the steady state's covariance before and after its update; its gain and innovation covariance
// are computed in plain Eigen from the covariance it predicted. The tolerance leaves room for 2000 steps of
// rounding above the recursion's own, 1024 epsilon.
TEST(SteadyState, EqualsTheKalmanFilterOnceItHasConverged)
{
    auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity>{0.4}, timeStep);
    auto const radar = Emrys::measurementModel(
        Eigen::Matrix2d::Identity(),
        Emrys::reads(Emrys::path<Position>),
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
        Eigen::Matrix2d::Identity(),
        Emrys::reads(Emrys::path<Position>),
        Emrys::additiveNoise(radarNoise())
    );
    auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity>{0.4}, timeStep);
    auto const inDouble = Emrys::steadyState<State>(motion, radar);

    auto const radarInFloat = Emrys::measurementModel(
        Eigen::Matrix2f::Identity(),
        Emrys::reads(Emrys::path<Position>),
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

// A position that only its velocity's measurement constrains has a variance that grows at every step, so the
// recursion does not settle: NotConverged, within the cycles the options allow.
TEST(SteadyState, DoesNotConvergeWhereTheMeasurementsDoNotBoundTheCovariance)
{
    auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity>{0.4}, timeStep);
    auto const doppler = Emrys::measurementModel(
        Eigen::Matrix2d::Identity(),
        Emrys::reads(Emrys::path<Velocity>),
        Emrys::additiveNoise(radarNoise())
    );
    auto const steady = Emrys::steadyState<State>(motion, doppler, {.maxIterations = 500});
    ASSERT_FALSE(steady.has_value());
    EXPECT_EQ(steady.error(), SteadyStateError::NotConverged);
}

// A block with no process noise starts with no variance and keeps none: its rows of the gain are zero, and the
// recursion settles at once.
TEST(SteadyState, GivesNoGainToABlockNoNoiseReaches)
{
    auto const still = Emrys::fixedStep(Emrys::Constant<Range>{}, timeStep);
    auto const sensor = Emrys::measurementModel(
        Eigen::Matrix<double, 1, 1>{1.0},
        Emrys::reads(Emrys::path<Range>),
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
        auto const motion = Emrys::fixedStep(Emrys::processModel(f, Emrys::additiveNoise(q)), timeStep);
        auto const sensor =
            Emrys::measurementModel(h, Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{sigmaV * sigmaV}));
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
        auto const motion = Emrys::fixedStep(Emrys::processModel(f, Emrys::additiveNoise(q)), timeStep);
        auto const sensor =
            Emrys::measurementModel(h, Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{sigmaV * sigmaV}));
        auto const steady = Emrys::steadyState<ManeuveringTrack>(motion, sensor);
        ASSERT_TRUE(steady.has_value()) << "index " << index;

        auto const coefficients = Emrys::alphaBetaGammaCoefficients(Emrys::TrackingIndex{index});
        EXPECT_NEAR(steady->gain().gain()(0, 0), coefficients.alpha, 1e-9) << "index " << index;
        EXPECT_NEAR(steady->gain().gain()(1, 0), coefficients.beta / timeStep, 1e-9) << "index " << index;
        EXPECT_NEAR(steady->gain().gain()(2, 0), coefficients.gamma / (timeStep * timeStep), 1e-9) << "index " << index;
    }
}
