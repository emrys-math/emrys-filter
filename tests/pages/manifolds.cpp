// The code that docs/manifolds.md shows: tools/page_snippets.py copies each
// region into the page. The attitude filter is the one of
// examples/attitude.cpp, run here for a few seconds of one simulated body.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <cmath>
#include <random>

namespace {

// snippet: attitude-state
// The attitude takes vectors in the body frame to the world frame.
struct Attitude : Emrys::UnitQuaternion<> {};
// The gyroscope's reading, an input of each propagation, and its bias, which
// is an error of a reading and so a difference of readings.
struct Gyro : Emrys::Linear<3> {};
struct Bias : Emrys::DifferenceSpace<Gyro> {};
// 7 values and 6 differences: the covariance is 6 by 6.
using State = Emrys::Composite<Attitude, Bias>;
// end snippet: attitude-state

// A pose: the attitude with a velocity and a position that it turns.
namespace pose {

struct Velocity : Emrys::Linear<3> {};
struct Position : Emrys::Linear<3> {};

// snippet: pose-state
struct Body : Emrys::PoseGroup<Attitude, Velocity, Position> {};
using State = Emrys::Composite<Body, Bias>;
// end snippet: pose-state

// The pose is a Lie group, and the state a space of it beside the bias.
static_assert(Emrys::LieGroup<Body> && Emrys::Space<State>);

}  // namespace pose

// A robot on the ground, its attitude and position one group kept in the
// world's frame, estimated from odometry, landmarks, and satellite fixes.
namespace robot {

using pose::Position;

// snippet: robot-state
// The attitude and position as one group, SE(3), with its differences in
// the parent frame, the world's: X [+] d = Exp(d) X.
struct WorldAttitude : Emrys::UnitQuaternion<Emrys::frames::Parent> {};
struct Robot
    : Emrys::PoseGroup<WorldAttitude, Position, Emrys::frames::Parent> {};
using State = Emrys::Composite<Robot>;

// Odometry's reading: the turn rate and the velocity in the robot's frame.
struct Twist : Emrys::Linear<6> {};
// A point's three coordinates, as a sensor reads them.
struct Point : Emrys::Linear<3> {};
// end snippet: robot-state

// snippet: robot-models
// The robot moves by the twist over the step, X Exp(u dt). Odometry's
// noise is in the robot's frame, which localFrame() says, and the library
// turns it into the world's at each step; noise equal on every axis is the
// same in either frame and is given as a number.
auto motion() {
    Eigen::Matrix3d const slip = Eigen::Vector3d{1e-4, 1e-4, 1e-3}.asDiagonal();
    return Emrys::localVelocity<Robot, Twist>(Emrys::continuousNoise(
        Emrys::on<WorldAttitude>(1e-5),
        Emrys::on<Position>(Emrys::localFrame(slip))));
}

// A landmark fixed in the world, seen from the robot: X^-1 b.
auto sighting(Eigen::Vector3d const & landmark) {
    return Emrys::observedInLocal<Robot>(
        landmark,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Point{}),
        Emrys::additiveNoise(0.01 * Eigen::Matrix3d::Identity()));
}

// A satellite fix of an antenna fixed on the robot, at `antenna` in the
// robot's frame, seen in the world: X b.
auto fix(Eigen::Vector3d const & antenna) {
    return Emrys::observedInParent<Robot>(
        antenna,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Point{}),
        Emrys::additiveNoise(0.25 * Eigen::Matrix3d::Identity()));
}
// end snippet: robot-models

// snippet: robot-local
// The same group with its differences in its local frame, the robot's.
struct Attitude : Emrys::UnitQuaternion<> {};
struct LocalRobot : Emrys::PoseGroup<Attitude, Position> {};
// end snippet: robot-local

// snippet: rotation-chart
// An attitude whose differences are modified Rodrigues parameters, as some
// unscented attitude filters spread them, in place of a rotation vector.
struct RodriguesAttitude
    : Emrys::UnitQuaternion<Emrys::frames::Local, Emrys::charts::Cayley<2>> {};
// end snippet: rotation-chart

static_assert(Emrys::LieGroup<Robot> && Emrys::LieGroup<RodriguesAttitude>);

}  // namespace robot

// A reading of a reference vector in the body frame.
using Reading = Emrys::Linear<3>;

// snippet: gyro-model
// Turns the attitude by the gyroscope's reading less the bias, over the step.
auto gyroIntegration(double noiseDensity) {
    auto const turn = []<typename T>(
                          auto const & inSpace,
                          auto const & outSpace,
                          auto const & x,
                          double dt) {
        using Emrys::block;
        auto const rate =
            Emrys::less<Gyro>(block<Gyro>(inSpace, x), block<Bias>(inSpace, x));
        // A rate times a time is a rotation vector, a difference of
        // attitudes, and plus() applies it: q Exp(angle).
        Emrys::DifferenceVector<Attitude, T> const angle = rate * dt;
        auto y = Emrys::zeros<T>(outSpace);
        block<Attitude>(outSpace, y) =
            Emrys::plus<Attitude>(block<Attitude>(inSpace, x), angle);
        return y;
    };
    return Emrys::processModel(
        turn,
        Emrys::reads(
            Emrys::path<Attitude>,
            Emrys::path<Bias>,
            Emrys::path<Gyro>),
        Emrys::writes(Emrys::path<Attitude>),
        // The reading's white noise, on the attitude's rotation vector.
        Emrys::continuousNoise(Emrys::on<Attitude>(noiseDensity)));
}
// end snippet: gyro-model

// snippet: reference-model
// A sensor that reads a fixed vector of the world in the body frame, as an
// accelerometer reads gravity and a magnetometer the Earth's field.
auto referenceModel(Eigen::Vector3d const & reference) {
    auto const reading = [reference]<typename T>(
                             auto const & inSpace,
                             auto const &,
                             auto const & x) {
        // The attitude block as an Eigen quaternion, without a copy.
        auto const q =
            Emrys::UnitQuaternion<>::map(Emrys::block<Attitude>(inSpace, x));
        Emrys::ValueVector<Reading, T> const v = q.conjugate() * reference;
        return v;
    };
    return Emrys::measurementModel(
        reading,
        Emrys::reads(Emrys::path<Attitude>),
        Emrys::additiveNoise(4e-4 * Eigen::Matrix3d::Identity()));
}
// end snippet: reference-model

TEST(PagesManifolds, AttitudeValues) {
    // snippet: attitude-values
    // The attitude of a rotation by the vector (0.3, -0.2, 1.0) radians.
    Eigen::Quaterniond const q = Emrys::UnitQuaternion<>::exp(
        Emrys::DifferenceVector<Attitude>{0.3, -0.2, 1.0});
    // A value holds it as (x, y, z, w), the order of Eigen's coeffs().
    Emrys::ValueVector<State> mean;
    mean << Emrys::UnitQuaternion<>::coefficientsOf(q), 0.0, 0.0, 0.0;
    // The variances are of the three rotation coordinates and the bias's.
    Emrys::DifferenceVector<State> const
        variances{0.01, 0.01, 0.01, 1e-4, 1e-4, 1e-4};
    auto const prior =
        Emrys::GaussianParams<State>{mean, variances.asDiagonal()};

    // A step of the state: 0.1 rad about the body's z axis, the bias as is.
    Emrys::DifferenceVector<State> const step{0.0, 0.0, 0.1, 0.0, 0.0, 0.0};
    Emrys::ValueVector<State> const turned = Emrys::plus<State>(mean, step);
    // The error between two states: its attitude part is a rotation vector.
    Emrys::DifferenceVector<State> const error =
        Emrys::minus<State>(turned, mean);
    Eigen::Vector3d const rotation = Emrys::diffBlock<State, Attitude>(error);
    // end snippet: attitude-values

    EXPECT_EQ(prior.valueDimension(), 7);
    EXPECT_EQ(prior.differenceDimension(), 6);
    EXPECT_NEAR(turned.head<4>().norm(), 1.0, 1e-14);
    EXPECT_TRUE(error.isApprox(step, 1e-12));
    EXPECT_NEAR(rotation(2), 0.1, 1e-12);
    // The identity is (0, 0, 0, 1), and q and -q are one attitude.
    EXPECT_EQ(Emrys::UnitQuaternion<>::identity()(3), 1.0);
    Emrys::ValueVector<State> opposite = turned;
    opposite.head<4>() *= -1.0;
    EXPECT_LT(Emrys::minus<State>(opposite, turned).norm(), 1e-12);
}

TEST(PagesManifolds, AttitudeFilter) {
    double const dt = 0.01;
    Eigen::Quaterniond const start = Emrys::UnitQuaternion<>::exp(
        Emrys::DifferenceVector<Attitude>{0.3, -0.2, 1.0});
    Emrys::ValueVector<State> mean;
    mean << Emrys::UnitQuaternion<>::coefficientsOf(start), 0.0, 0.0, 0.0;
    Emrys::DifferenceVector<State> const
        variances{0.01, 0.01, 0.01, 1e-4, 1e-4, 1e-4};
    auto const prior =
        Emrys::GaussianParams<State>{mean, variances.asDiagonal()};
    auto const density = prior.toDensity();
    ASSERT_TRUE(density);
    auto rng = std::mt19937_64{24};
    Emrys::ValueVector<State> truth = Emrys::drawSamples(*density, 1, rng);

    // snippet: attitude-filter
    auto const motion =
        Emrys::blockwise(gyroIntegration(1e-6), Emrys::RandomWalk<Bias>{1e-8});
    // Gravity alone leaves the heading unobserved, which the field supplies.
    auto const accelerometer = referenceModel(Eigen::Vector3d::UnitZ());
    auto const magnetometer =
        referenceModel(Eigen::Vector3d{0.5, 0.0, -std::sqrt(0.75)});
    auto const method = Emrys::methods::linearized();
    auto filter = Emrys::KalmanFilter{motion, prior};
    // end snippet: attitude-filter

    for (int k = 0; k < 300; ++k) {
        double const t = k * dt;
        Emrys::ValueVector<Gyro> const gyro{
            0.5 * std::sin(0.7 * t),
            0.4 * std::cos(0.5 * t),
            0.2 + 0.3 * std::sin(0.3 * t)};
        truth = Emrys::simulate<State>(
            truth,
            motion,
            dt,
            rng,
            Emrys::sure<Gyro>(gyro));
        Emrys::ValueVector<Reading> const gravity =
            Emrys::simulate<State>(truth, accelerometer, rng);
        Emrys::ValueVector<Reading> const field =
            Emrys::simulate<State>(truth, magnetometer, rng);

        // snippet: attitude-step
        // The reading is an input the model reads, known exactly: its noise
        // is the model's.
        filter.propagate(dt, Emrys::sure<Gyro>(gyro));
        if (!filter.update(Emrys::observe(method, accelerometer, gravity))
            || !filter.update(Emrys::observe(method, magnetometer, field))) {
            break;
        }
        // end snippet: attitude-step
    }

    // snippet: attitude-error
    // The error of the estimate, by the space's minus(): the attitude's part
    // is a rotation vector in radians, about the body's axes.
    Emrys::DifferenceVector<State> const error =
        Emrys::minus<State>(truth, filter.state().mean());
    double const angle = Emrys::diffBlock<State, Attitude>(error).norm();
    // end snippet: attitude-error

    // The prior's attitude error is about 0.17 rad; the readings bring it
    // within a few of their standard deviations of 0.02.
    EXPECT_LT(angle, 0.05);
    EXPECT_NEAR(filter.state().mean().head<4>().norm(), 1.0, 1e-12);
    EXPECT_LT(filter.state().covarianceLower()(0, 0), 0.001);
}

// snippet: own-space
// A positive quantity, such as a scale factor. A step multiplies it by the
// exponential of a difference, so no step makes it negative, and the
// difference of two values is the logarithm of their ratio.
struct Scale {
    static constexpr int FixedValueDimension = 1;
    static constexpr int ValueDimensionStep = 0;  // the size is fixed
    static constexpr int MaxValueDimension = 1;
    // A covariance needs no change when this plus() moves its mean.
    static constexpr bool identityReset = true;

    static constexpr Eigen::Index valueDimension() { return 1; }

    // The space of its differences: plain numbers.
    [[nodiscard]] Emrys::Linear<1> difference() const { return {}; }

    // Each takes blocks, a sample to a column, and writes through out.
    template <typename X, typename D, typename Out>
    void plus(
        Eigen::MatrixBase<X> const & x,
        Eigen::MatrixBase<D> const & d,
        Eigen::MatrixBase<Out> const & out) const {
        Emrys::writable(out) = (x.array() * d.array().exp()).matrix();
    }

    template <typename A, typename B, typename Out>
    void minus(
        Eigen::MatrixBase<A> const & a,
        Eigen::MatrixBase<B> const & b,
        Eigen::MatrixBase<Out> const & out) const {
        Emrys::writable(out) = (a.array() / b.array()).log().matrix();
    }

    friend bool operator==(Scale const &, Scale const &) = default;
};

// A block of that kind, named as any other.
struct Gain : Scale {};
using Calibration = Emrys::Composite<Gain>;
static_assert(Emrys::Space<Gain> && !Emrys::isLinear<Gain>);
// end snippet: own-space

TEST(PagesManifolds, ASpaceOfYourOwn) {
    auto rng = std::mt19937_64{7};

    // snippet: own-space-use
    // A Gaussian over it is a Gaussian of the logarithm about the mean's,
    // and every draw from it is positive.
    auto const prior = Emrys::GaussianParams<Calibration>{
        Emrys::ValueVector<Calibration>{2.0},
        Emrys::DifferenceMatrix<Calibration>{0.01}};
    auto const density = prior.toDensity();
    if (!density) {
        return;
    }
    Eigen::MatrixXd const draws = Emrys::drawSamples(*density, 200, rng);

    // A filter estimates it as any block. The sensor reads three times the
    // gain, and the update moves the mean by plus().
    auto const sensor = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & x) {
            return T{3.0 * Emrys::block<Gain>(inSpace, x)(0)};
        },
        Emrys::reads(Emrys::path<Gain>),
        Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{0.01}));
    auto filter = Emrys::KalmanFilter{Emrys::RandomWalk<Gain>{1e-4}, prior};
    filter.propagate(1.0);
    auto const updated = filter.update(
        Emrys::observe(
            Emrys::methods::unscented(),
            sensor,
            Eigen::Matrix<double, 1, 1>{6.6}));
    // end snippet: own-space-use

    // A space is a value: two of a kind are equal.
    EXPECT_TRUE(Scale{} == Scale{});
    EXPECT_EQ(draws.cols(), 200);
    EXPECT_TRUE((draws.array() > 0.0).all());
    ASSERT_TRUE(updated);
    // A reading of 6.6 is a gain of 2.2, which the prior put at 2.
    EXPECT_NEAR(filter.state().mean()(0), 2.2, 0.02);
    EXPECT_LT(filter.state().covarianceLower()(0, 0), 0.001);
}

TEST(PagesManifolds, ARobotInTheWorldFrame) {
    // The robot's State, not the attitude's above.
    using robot::State;
    using namespace robot;
    // snippet: robot-filter
    // At the origin facing along x, the heading known to 0.5 rad and the
    // position to 1 m, both in the world's frame.
    Emrys::ValueVector<State> mean;
    mean << Emrys::UnitQuaternion<>::identity(), 0.0, 0.0, 0.0;
    Emrys::DifferenceVector<State> const
        variances{0.01, 0.01, 0.25, 1.0, 1.0, 1.0};
    auto const prior =
        Emrys::GaussianParams<State>{mean, variances.asDiagonal()};
    auto filter = Emrys::KalmanFilter{motion(), prior};
    // end snippet: robot-filter

    std::mt19937_64 rng{7};
    double const dt = 0.1;
    Eigen::Vector3d const landmark{8.0, 3.0, 1.0};
    Eigen::Vector3d const antenna{0.2, 0.0, 0.5};
    Emrys::ValueVector<State> truth = mean;
    for (int k = 0; k < 200; ++k) {
        Emrys::ValueVector<Twist> const twist{0.0, 0.0, 0.2, 1.0, 0.0, 0.0};
        truth = Emrys::simulate<State>(
            truth,
            motion(),
            dt,
            rng,
            Emrys::sure<Twist>(twist));
        auto const seen =
            Emrys::simulate<State>(truth, sighting(landmark), rng);
        auto const fixed = Emrys::simulate<State>(truth, fix(antenna), rng);
        // snippet: robot-step
        filter.propagate(dt, Emrys::sure<Twist>(twist));
        // Each model names its form, so it needs no method and no carry: the
        // sighting keeps the world frame's error, the fix the robot's.
        if (!filter.update(Emrys::observe(sighting(landmark), seen))
            || !filter.update(Emrys::observe(fix(antenna), fixed))) {
            break;
        }
        // end snippet: robot-step
    }
    Emrys::DifferenceVector<State> const error =
        Emrys::minus<State>(truth, filter.state().mean());
    EXPECT_LT(error.norm(), 0.5);

    Emrys::ValueVector<Point> const seen{3.0, 1.0, 1.0};
    // snippet: robot-carry
    // A sigma-point method spreads its points in the space's frame, and
    // its update carries the covariance by the reset unless it names a
    // carry, here the one that keeps the world frame's error.
    auto const spread = Emrys::update(
        filter.state(),
        Emrys::observe(
            Emrys::methods::unscented(),
            sighting(landmark),
            seen,
            Emrys::carries::parent()));
    // end snippet: robot-carry
    EXPECT_TRUE(spread);

    // snippet: robot-parts
    auto const & state = filter.state();
    // The position's covariance in the world's coordinates, its lower
    // triangle: asComposite() turns each vector's differences into its own
    // coordinates at the mean.
    auto const blocks = Emrys::asComposite(state);
    Eigen::Matrix3d const where = blocks.marginal<Position>().covarianceLower();
    // Given the attitude, the position is a Gaussian in its coordinates.
    Eigen::Vector4d const attitude = state.mean().head<4>();
    auto const given =
        state.conditional<Emrys::TagPath<Robot, WorldAttitude>>(attitude);
    // The same estimate in the robot's frame, exact at the mean.
    auto const local = Emrys::asSpace<Emrys::Composite<LocalRobot>>(state);
    // end snippet: robot-parts
    EXPECT_GT(where.trace(), 0.0);
    EXPECT_EQ(given.mean().size(), 3);
    EXPECT_TRUE(local.mean().isApprox(state.mean(), 1e-12));
}

}  // namespace
