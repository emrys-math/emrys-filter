// The models on a Lie group whose Jacobians are formed in closed form (docs/guide/groups.md, open question 8; a
// prototype; Models/GroupModels.h): localVelocity(), observedInParent(), and observedInLocal(). Each is checked against
// the same model written as a plain function and differentiated automatically, and each measurement's carry against
// the one named by hand. The error Jacobian of localVelocity() is the same at every estimate. The smoother's step
// with carries::local() and carries::parent() is the invariant RTS smoother of van der Laan et al. (2020), written
// out from the paper's equations, the right-invariant one over differences in the parent frame.

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/GroupModels.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Smoothers/GaussianHistory.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include <Eigen/Geometry>

#include <cmath>
#include <type_traits>
#include <utility>

using Emrys::block;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::path;
using Emrys::PoseGroup;
using Emrys::UnitQuaternion;

namespace carries = Emrys::carries;
namespace frames = Emrys::frames;
namespace methods = Emrys::methods;

namespace
{

struct Attitude : UnitQuaternion<>
{};

struct Velocity : Linear<3>
{};

struct Position : Linear<3>
{};

struct Bias : Linear<3>
{};

struct Twist : Linear<9>
{};

struct Fix : Linear<3>
{};

struct Body : PoseGroup<Attitude, Velocity, Position>
{};

using State = Composite<Body, Bias>;

// The same state with its pose in the parent frame: its differences are taken on the left.
struct WorldAttitude : UnitQuaternion<frames::Parent>
{};

struct WorldBody : PoseGroup<WorldAttitude, Velocity, Position, frames::Parent>
{};

using WorldState = Composite<WorldBody, Bias>;

using StateVector = Emrys::ValueVector<State>;
using StateMatrix = Emrys::DifferenceMatrix<State>;

StateVector
priorMean(double scale = 1.0)
{
    StateVector x;
    x << UnitQuaternion<>::exp(scale * Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 0.5, 1.0, -0.2, 1.5 * scale, -2.0,
        0.5, 0.01, -0.02, 0.03;
    return x;
}

StateMatrix
priorCovariance()
{
    StateMatrix a = StateMatrix::Identity();
    for (int i = 0; i < 12; ++i)
    {
        for (int j = 0; j < 12; ++j)
        {
            a(i, j) += 0.05 * std::sin(1.0 + 3.0 * i + 7.0 * j);
        }
    }
    return 0.3 * a * a.transpose();
}

template <typename S>
StateMatrix
full(GaussianParams<S> const & g)
{
    return g.covarianceLower().template selfadjointView<Eigen::Lower>();
}

Eigen::Matrix3d
noise()
{
    return Eigen::Vector3d{0.04, 0.09, 0.02}.asDiagonal();
}

TEST(GroupModels, LocalVelocityHasTheSameJacobianAtEveryEstimate)
{
    Eigen::Matrix<double, 9, 1> twist;
    twist << 0.3, -0.2, 0.5, 1.0, 0.5, -0.4, 0.2, 0.1, -0.3;
    Eigen::Matrix<double, 9, 9> const twistNoise = 0.01 * Eigen::Matrix<double, 9, 9>::Identity();
    auto const motion = Emrys::blockwise(Emrys::localVelocity<Body, Twist>(), Emrys::RandomWalk<Bias>{0.001});
    double const dt = 0.5;
    Eigen::Matrix<double, 9, 9> const f = Emrys::adjoint<Body>(Emrys::exp<Body>((-dt * twist).eval()));
    Eigen::Matrix<double, 9, 9> const g = dt * Emrys::rightJacobian<Body>((dt * twist).eval());
    for (double const scale : {1.0, -2.0})
    {
        auto const prior = GaussianParams<State>{priorMean(scale), priorCovariance()};
        auto const predicted =
            Emrys::propagate(methods::linearized(), prior, motion, dt, GaussianParams<Twist>{twist, twistNoise});
        StateMatrix expected = priorCovariance();
        expected.topLeftCorner<9, 9>() = f * priorCovariance().topLeftCorner<9, 9>() * f.transpose();
        expected.topRightCorner<9, 3>() = f * priorCovariance().topRightCorner<9, 3>();
        expected.bottomLeftCorner<3, 9>() = expected.topRightCorner<9, 3>().transpose();
        expected.topLeftCorner<9, 9>() += g * twistNoise * g.transpose();
        expected.bottomRightCorner<3, 3>() += 0.001 * dt * Eigen::Matrix3d::Identity();
        EXPECT_LT((full(predicted) - expected).norm(), 1e-12) << scale;
    }
}

// In the parent frame the step stays on the right, X' = X Exp(u dt), and the Jacobian is the identity in the pose's
// columns and dt Ad(X') J_r(u dt) in the velocity's.
TEST(GroupModels, LocalVelocityInTheParentFrameHasTheIdentityInThePoseColumns)
{
    Eigen::Matrix<double, 9, 1> twist;
    twist << 0.3, -0.2, 0.5, 1.0, 0.5, -0.4, 0.2, 0.1, -0.3;
    Eigen::Matrix<double, 9, 9> const twistNoise = 0.01 * Eigen::Matrix<double, 9, 9>::Identity();
    auto const motion = Emrys::blockwise(Emrys::localVelocity<WorldBody, Twist>(), Emrys::RandomWalk<Bias>{0.001});
    double const dt = 0.5;
    auto const prior = GaussianParams<WorldState>{priorMean(), priorCovariance()};
    auto const predicted =
        Emrys::propagate(methods::linearized(), prior, motion, dt, GaussianParams<Twist>{twist, twistNoise});
    Emrys::ValueVector<WorldBody> const moved =
        Emrys::compose<WorldBody>(priorMean().head<10>().eval(), Emrys::exp<WorldBody>((dt * twist).eval()));
    EXPECT_LT((predicted.mean().head<10>() - moved).norm(), 1e-12);
    Eigen::Matrix<double, 9, 9> const g =
        dt * Emrys::adjoint<WorldBody>(moved) * Emrys::rightJacobian<WorldBody>((dt * twist).eval());
    StateMatrix expected = priorCovariance();
    expected.topLeftCorner<9, 9>() += g * twistNoise * g.transpose();
    expected.bottomRightCorner<3, 3>() += 0.001 * dt * Eigen::Matrix3d::Identity();
    EXPECT_LT((full(predicted) - expected).norm(), 1e-12);
}

// localVelocity() in the parent frame steps the pose's differences by the identity, so with a sure twist the
// propagation skips F P F^T: the covariance is the prior's plus the body-frame noise turned at the new pose, alone, as
// a fixed step, and beside a RandomWalk.
TEST(GroupModels, LocalVelocityInTheParentFrameWithASureTwistAddsOnlyTheNoise)
{
    using Emrys::internal::identityColumnsOf;
    using WorldStep = Emrys::internal::LocalVelocityStep<WorldBody, Twist>;
    using LocalStep = Emrys::internal::LocalVelocityStep<Body, Twist>;
    static_assert(identityColumnsOf<WorldStep, WorldBody, Composite<WorldBody, Twist>>());
    static_assert(!identityColumnsOf<WorldStep, Twist, Composite<WorldBody, Twist>>());
    static_assert(!identityColumnsOf<LocalStep, Body, Composite<Body, Twist>>());
    Eigen::Matrix<double, 9, 1> twist;
    twist << 0.3, -0.2, 0.5, 1.0, 0.5, -0.4, 0.2, 0.1, -0.3;
    Eigen::Matrix3d const turning = Eigen::Vector3d{0.02, 0.03, 0.01}.asDiagonal();
    Eigen::Matrix3d const pushing = Eigen::Vector3d{0.2, 0.1, 0.3}.asDiagonal();
    auto const motion = Emrys::localVelocity<WorldBody, Twist>(Emrys::continuousNoise(
        Emrys::on<WorldAttitude>(Emrys::localFrame(turning)),
        Emrys::on<Velocity>(Emrys::localFrame(pushing))
    ));
    double const dt = 0.5;
    using Pose = Composite<WorldBody>;
    Eigen::Matrix<double, 9, 9> const cov = priorCovariance().topLeftCorner<9, 9>();
    auto const prior = GaussianParams<Pose>{priorMean().head<10>().eval(), cov};
    Emrys::ValueVector<WorldBody> const moved =
        Emrys::compose<WorldBody>(priorMean().head<10>().eval(), Emrys::exp<WorldBody>((dt * twist).eval()));
    Eigen::Matrix<double, 9, 9> body = Eigen::Matrix<double, 9, 9>::Zero();
    body.topLeftCorner<3, 3>() = dt * turning;
    body.block<3, 3>(3, 3) = dt * pushing;
    Eigen::Matrix<double, 9, 9> const ad = Emrys::adjoint<WorldBody>(moved);
    Eigen::Matrix<double, 9, 9> const expected = cov + ad * body * ad.transpose();
    auto const expectStep = [&](auto filter, auto const &... step) {
        filter.propagate(step..., Emrys::sure<Twist>(twist));
        EXPECT_LT((filter.state().mean() - moved).norm(), 1e-12);
        Eigen::Matrix<double, 9, 9> const covariance =
            filter.state().covarianceLower().template selfadjointView<Eigen::Lower>();
        EXPECT_LT((covariance - expected).norm(), 1e-12);
    };
    expectStep(Emrys::KalmanFilter{motion, prior}, dt);
    expectStep(Emrys::KalmanFilter{Emrys::fixedStep(motion, dt), prior});

    // Beside a RandomWalk, in a blockwise model: each block is read by one part alone, whose columns are the identity.
    auto const both = Emrys::blockwise(motion, Emrys::RandomWalk<Bias>{0.001});
    using Whole = std::remove_cvref_t<decltype(both.function())>;
    static_assert(identityColumnsOf<Whole, WorldBody, Composite<WorldBody, Twist, Bias>>());
    static_assert(identityColumnsOf<Whole, Bias, Composite<WorldBody, Twist, Bias>>());
    StateMatrix wholeExpected = priorCovariance();
    wholeExpected.topLeftCorner<9, 9>() += ad * body * ad.transpose();
    wholeExpected.bottomRightCorner<3, 3>() += 0.001 * dt * Eigen::Matrix3d::Identity();
    auto filter = Emrys::KalmanFilter{both, GaussianParams<WorldState>{priorMean(), priorCovariance()}};
    filter.propagate(dt, Emrys::sure<Twist>(twist));
    EXPECT_LT((filter.state().mean().head<10>() - moved).norm(), 1e-12);
    EXPECT_LT((full(filter.state()) - wholeExpected).norm(), 1e-12);
}

// Noise in the other frame than a pose's is turned as by the whole adjoint, Ad Q Ad^T at the new pose, whether it is
// placed on the pose's blocks or on the pose whole, and given as a matrix, turned block by block, or as a scalar, noise
// equal on every axis, of which only the rotation's moves the vectors: on a pose in the parent frame by localFrame(),
// and on one in the local frame by parentFrame(), with the inverse adjoint.
TEST(GroupModels, NoiseOnAPosesBlocksTurnsAsByTheWholeAdjoint)
{
    Eigen::Matrix<double, 9, 1> twist;
    twist << 0.3, -0.2, 0.5, 1.0, 0.5, -0.4, 0.2, 0.1, -0.3;
    double const dt = 0.5;
    Eigen::Matrix<double, 9, 9> const cov = priorCovariance().topLeftCorner<9, 9>();
    Eigen::Matrix<double, 10, 1> const mean = priorMean().head<10>();
    Emrys::ValueVector<WorldBody> const moved =
        Emrys::compose<WorldBody>(mean, Emrys::exp<WorldBody>((dt * twist).eval()));
    Eigen::Matrix<double, 9, 9> const ad = Emrys::adjoint<WorldBody>(moved);
    Eigen::Matrix<double, 9, 9> const adInverse = Emrys::adjoint<Body>(moved).inverse();
    Eigen::Matrix3d const turning{Eigen::Vector3d{0.02, 0.03, 0.01}.asDiagonal()};
    Eigen::Matrix3d const pushing{Eigen::Vector3d{0.2, 0.1, 0.3}.asDiagonal()};
    auto const blocks = [&](Eigen::Matrix3d const & attitude, Eigen::Matrix3d const & position) {
        Eigen::Matrix<double, 9, 9> q = Eigen::Matrix<double, 9, 9>::Zero();
        q.topLeftCorner<3, 3>() = dt * attitude;
        q.bottomRightCorner<3, 3>() = dt * position;
        return q;
    };
    // On a pose in its local frame the step also carries the prior by the transition, the inverse adjoint of the step.
    Eigen::Matrix<double, 9, 9> const transition =
        Emrys::adjoint<Body>(Emrys::exp<Body>((dt * twist).eval())).inverse();
    auto const expectTurned = [&]<typename Pose>(
                                  auto const & noise,
                                  Eigen::Matrix<double, 9, 9> const & a,
                                  Eigen::Matrix<double, 9, 9> const & q
                              ) {
        auto filter =
            Emrys::KalmanFilter{Emrys::localVelocity<Pose, Twist>(noise), GaussianParams<Composite<Pose>>{mean, cov}};
        filter.propagate(dt, Emrys::sure<Twist>(twist));
        Eigen::Matrix<double, 9, 9> const covariance =
            filter.state().covarianceLower().template selfadjointView<Eigen::Lower>();
        Eigen::Matrix<double, 9, 9> const carried =
            std::is_same_v<Pose, Body> ? Eigen::Matrix<double, 9, 9>{transition * cov * transition.transpose()} : cov;
        EXPECT_LT((covariance - (carried + a * q * a.transpose())).norm(), 1e-12);
    };
    Eigen::Matrix3d const i3 = Eigen::Matrix3d::Identity();
    expectTurned.operator()<WorldBody>(
        Emrys::continuousNoise(
            Emrys::on<WorldAttitude>(Emrys::localFrame(turning)),
            Emrys::on<Position>(Emrys::localFrame(pushing))
        ),
        ad,
        blocks(turning, pushing)
    );
    expectTurned.operator()<WorldBody>(
        Emrys::continuousNoise(Emrys::on<WorldAttitude>(Emrys::localFrame(0.03)), Emrys::on<Position>(0.2)),
        ad,
        blocks(0.03 * i3, 0.2 * i3)
    );
    expectTurned.operator()<WorldBody>(
        Emrys::continuousNoise(
            Emrys::on<WorldAttitude>(Emrys::localFrame(turning)),
            Emrys::on<Position>(Emrys::localFrame(0.2))
        ),
        ad,
        blocks(turning, 0.2 * i3)
    );
    expectTurned.operator()<WorldBody>(
        Emrys::continuousNoise(Emrys::on<WorldBody>(Emrys::localFrame(0.05))),
        ad,
        0.05 * dt * Eigen::Matrix<double, 9, 9>::Identity()
    );
    expectTurned.operator()<Body>(
        Emrys::continuousNoise(Emrys::on<Attitude>(Emrys::parentFrame(0.03)), Emrys::on<Position>(0.2)),
        adInverse,
        blocks(0.03 * i3, 0.2 * i3)
    );
}

// A process model on a pose in the parent frame predicts the same whether it reads and writes the pose whole, its
// parts, or the pose whole and writes its parts: the body falling under gravity, differentiated automatically.
TEST(GroupModels, AProcessModelOnParentFramePartsMatchesTheWholePose)
{
    double const g = -9.81;
    auto const turning = Emrys::continuousNoise(Emrys::on<WorldAttitude>(1e-4));
    auto const bias = Emrys::RandomWalk<Bias>{0.001};
    auto const whole = Emrys::blockwise(
        Emrys::processModel(
            [g]<typename T>(auto const & x, double dt) {
                Eigen::Matrix<T, 10, 1> y = x;
                y(6) += T(dt * g);
                y.template segment<3>(7) += T(dt) * x.template segment<3>(4);
                y(9) += T(0.5 * dt * dt * g);
                return y;
            },
            Emrys::reads(path<WorldBody>),
            Emrys::writes(path<WorldBody>),
            turning
        ),
        bias
    );
    auto const attitude = Emrys::processModel(
        [](auto const & x, double) {
            return x.eval();
        },
        Emrys::reads(path<WorldAttitude>),
        Emrys::writes(path<WorldAttitude>),
        turning
    );
    auto const parts = Emrys::blockwise(
        attitude,
        Emrys::processModel(
            [g]<typename T>(auto const & x, double dt) {
                Eigen::Matrix<T, 6, 1> y = x;
                y(2) += T(dt * g);
                y.template tail<3>() += T(dt) * x.template head<3>();
                y(5) += T(0.5 * dt * dt * g);
                return y;
            },
            Emrys::reads(path<Velocity>, path<Position>),
            Emrys::writes(path<Velocity>, path<Position>)
        ),
        bias
    );
    // The rotation's model reads the pose whole as well: a Blockwise reads each block once, whole or by its parts.
    auto const mixed = Emrys::blockwise(
        Emrys::processModel(
            [](auto const & x, double) {
                return x.template head<4>().eval();
            },
            Emrys::reads(path<WorldBody>),
            Emrys::writes(path<WorldAttitude>),
            turning
        ),
        Emrys::processModel(
            [g]<typename T>(auto const & x, double dt) {
                Eigen::Matrix<T, 6, 1> y = x.template tail<6>();
                y(2) += T(dt * g);
                y.template tail<3>() += T(dt) * x.template segment<3>(4);
                y(5) += T(0.5 * dt * dt * g);
                return y;
            },
            Emrys::reads(path<WorldBody>),
            Emrys::writes(path<Velocity>, path<Position>)
        ),
        bias
    );
    auto const prior = GaussianParams<WorldState>{priorMean(), priorCovariance()};
    double const dt = 0.3;
    auto const expected = Emrys::propagate(methods::linearized(), prior, whole, dt);
    for (auto const & predicted :
         {Emrys::propagate(methods::linearized(), prior, parts, dt),
          Emrys::propagate(methods::linearized(), prior, mixed, dt)})
    {
        EXPECT_LT(Emrys::minus<WorldState>(predicted.mean(), expected.mean()).norm(), 1e-12);
        EXPECT_LT((full(predicted) - full(expected)).norm(), 1e-12);
    }
}

// Noise given in the body's frame, localFrame(Q), on a pose in either frame: in the parent frame it is turned by the
// adjoint at the step's mean, so the two filters' covariances stay related by the adjoint at every step, exactly for
// localVelocity(). The same through a fixed step, which holds Q and turns it at each step.
TEST(GroupModels, NoiseInTheBodysFrameIsTurnedIntoTheParentFrame)
{
    Eigen::Matrix<double, 9, 1> twist;
    twist << 0.3, -0.2, 0.5, 1.0, 0.5, -0.4, 0.2, 0.1, -0.3;
    Eigen::Matrix<double, 9, 9> const twistNoise = 0.01 * Eigen::Matrix<double, 9, 9>::Identity();
    Eigen::Matrix3d const turning = Eigen::Vector3d{0.02, 0.03, 0.01}.asDiagonal();
    Eigen::Matrix3d const pushing = Eigen::Vector3d{0.2, 0.1, 0.3}.asDiagonal();
    auto const local = Emrys::blockwise(
        Emrys::localVelocity<Body, Twist>(Emrys::continuousNoise(
            Emrys::on<Attitude>(Emrys::localFrame(turning)),
            Emrys::on<Velocity>(Emrys::localFrame(pushing))
        )),
        Emrys::RandomWalk<Bias>{0.001}
    );
    auto const world = Emrys::blockwise(
        Emrys::localVelocity<WorldBody, Twist>(Emrys::continuousNoise(
            Emrys::on<WorldAttitude>(Emrys::localFrame(turning)),
            Emrys::on<Velocity>(Emrys::localFrame(pushing))
        )),
        Emrys::RandomWalk<Bias>{0.001}
    );
    double const dt = 0.5;
    StateVector const mean = priorMean();
    StateMatrix const localCov = priorCovariance();
    auto const toWorld = [](StateVector const & x) {
        StateMatrix a = StateMatrix::Identity();
        a.topLeftCorner<9, 9>() = Emrys::adjoint<Body>(x.head<10>().eval());
        return a;
    };
    StateMatrix const worldCov = toWorld(mean) * localCov * toWorld(mean).transpose();
    auto const input = GaussianParams<Twist>{twist, twistNoise};
    auto const expectRelated = [&](auto const & fromLocal, auto const & fromWorld) {
        EXPECT_LT(Emrys::minus<WorldState>(fromWorld.mean(), fromLocal.mean()).norm(), 1e-12);
        StateMatrix const a = toWorld(fromLocal.mean());
        EXPECT_LT((full(fromWorld) - a * full(fromLocal) * a.transpose()).norm(), 1e-11);
    };
    expectRelated(
        Emrys::propagate(methods::linearized(), GaussianParams<State>{mean, localCov}, local, dt, input),
        Emrys::propagate(methods::linearized(), GaussianParams<WorldState>{mean, worldCov}, world, dt, input)
    );
    auto const localStep = Emrys::FixedStepModel<
        State,
        std::remove_cvref_t<decltype(local)>,
        Emrys::methods::Linearized,
        double,
        Emrys::StepCaches::Noise>{local, State{}, dt};
    auto const worldStep = Emrys::FixedStepModel<
        WorldState,
        std::remove_cvref_t<decltype(world)>,
        Emrys::methods::Linearized,
        double,
        Emrys::StepCaches::Noise>{world, WorldState{}, dt};
    expectRelated(
        Emrys::propagate(GaussianParams<State>{mean, localCov}, localStep, input),
        Emrys::propagate(GaussianParams<WorldState>{mean, worldCov}, worldStep, input)
    );
}

// Noise given in the parent frame, parentFrame(Q), on a pose in its local frame: it is turned by the inverse adjoint at
// the step's mean, so that the filter's covariance stays related by the adjoint to that of a filter in the parent frame
// given the same matrices in its own frame.
TEST(GroupModels, NoiseInTheParentFrameIsTurnedIntoTheLocalFrame)
{
    Eigen::Matrix<double, 9, 1> twist;
    twist << 0.3, -0.2, 0.5, 1.0, 0.5, -0.4, 0.2, 0.1, -0.3;
    Eigen::Matrix<double, 9, 9> const twistNoise = 0.01 * Eigen::Matrix<double, 9, 9>::Identity();
    Eigen::Matrix3d const turning = Eigen::Vector3d{0.02, 0.03, 0.01}.asDiagonal();
    Eigen::Matrix3d const pushing = Eigen::Vector3d{0.2, 0.1, 0.3}.asDiagonal();
    auto const local = Emrys::blockwise(
        Emrys::localVelocity<Body, Twist>(Emrys::continuousNoise(
            Emrys::on<Attitude>(Emrys::parentFrame(turning)),
            Emrys::on<Velocity>(Emrys::parentFrame(pushing))
        )),
        Emrys::RandomWalk<Bias>{0.001}
    );
    auto const world = Emrys::blockwise(
        Emrys::localVelocity<WorldBody, Twist>(
            Emrys::continuousNoise(Emrys::on<WorldAttitude>(turning), Emrys::on<Velocity>(Emrys::parentFrame(pushing)))
        ),
        Emrys::RandomWalk<Bias>{0.001}
    );
    double const dt = 0.5;
    StateVector const mean = priorMean();
    StateMatrix const localCov = priorCovariance();
    auto const toWorld = [](StateVector const & x) {
        StateMatrix a = StateMatrix::Identity();
        a.topLeftCorner<9, 9>() = Emrys::adjoint<Body>(x.head<10>().eval());
        return a;
    };
    StateMatrix const worldCov = toWorld(mean) * localCov * toWorld(mean).transpose();
    auto const input = GaussianParams<Twist>{twist, twistNoise};
    auto const fromLocal =
        Emrys::propagate(methods::linearized(), GaussianParams<State>{mean, localCov}, local, dt, input);
    auto const fromWorld =
        Emrys::propagate(methods::linearized(), GaussianParams<WorldState>{mean, worldCov}, world, dt, input);
    EXPECT_LT(Emrys::minus<WorldState>(fromWorld.mean(), fromLocal.mean()).norm(), 1e-12);
    StateMatrix const a = toWorld(fromLocal.mean());
    EXPECT_LT((full(fromWorld) - a * full(fromLocal) * a.transpose()).norm(), 1e-11);
}

// Every form of the Gaussian turns noise given in the other frame than the pose's as the covariance form does, with
// the model and with a fixed step of it.
TEST(GroupModels, EveryFormTurnsNoiseInTheOtherFrame)
{
    Eigen::Matrix<double, 9, 1> twist;
    twist << 0.3, -0.2, 0.5, 1.0, 0.5, -0.4, 0.2, 0.1, -0.3;
    auto const input = GaussianParams<Twist>{twist, 0.01 * Eigen::Matrix<double, 9, 9>::Identity()};
    auto const world = Emrys::blockwise(
        Emrys::localVelocity<WorldBody, Twist>(Emrys::continuousNoise(
            Emrys::on<WorldAttitude>(
                Emrys::localFrame(Eigen::Matrix3d{Eigen::Vector3d{0.02, 0.03, 0.01}.asDiagonal()})
            ),
            Emrys::on<Velocity>(Emrys::localFrame(Eigen::Matrix3d{Eigen::Vector3d{0.2, 0.1, 0.3}.asDiagonal()}))
        )),
        Emrys::RandomWalk<Bias>{0.001}
    );
    double const dt = 0.5;
    auto const prior = GaussianParams<WorldState>{priorMean(), priorCovariance()};
    auto expected = Emrys::KalmanFilter{world, prior};
    expected.propagate(dt, input);
    auto const expectSame = [&](auto filter, auto const &... step) {
        if constexpr (std::is_void_v<decltype(filter.propagate(step..., input))>)
        {
            filter.propagate(step..., input);
        }
        else
        {
            ASSERT_TRUE(filter.propagate(step..., input));
        }
        auto const moments = [&] {
            if constexpr (requires { Emrys::toGaussian(filter.state()).value(); })
            {
                return Emrys::toGaussian(filter.state()).value();
            }
            else
            {
                return Emrys::toGaussian(filter.state());
            }
        }();
        EXPECT_LT(Emrys::minus<WorldState>(moments.mean(), expected.state().mean()).norm(), 1e-10);
        EXPECT_LT((full(moments) - full(expected.state())).norm(), 1e-10 * full(expected.state()).norm());
    };
    expectSame(Emrys::SqrtKalmanFilter{world, *Emrys::toSqrt(prior)}, dt);
    expectSame(Emrys::UdKalmanFilter{world, *Emrys::toUd(prior)}, dt);
    expectSame(Emrys::InfoFilter{world, *Emrys::toInfo(prior), methods::linearized()}, dt);
    expectSame(Emrys::SqrtInfoFilter{world, *Emrys::toSqrtInfo(prior), methods::linearized()}, dt);
    auto const step = Emrys::fixedStep(world, dt);
    expectSame(Emrys::KalmanFilter{step, prior});
    expectSame(Emrys::SqrtKalmanFilter{step, *Emrys::toSqrt(prior)});
    expectSame(Emrys::UdKalmanFilter{step, *Emrys::toUd(prior)});
    expectSame(Emrys::InfoFilter{step, *Emrys::toInfo(prior)});
    expectSame(Emrys::SqrtInfoFilter{step, *Emrys::toSqrtInfo(prior)});
}

// A sigma-point method adds noise in the other frame turned at the step's mean: the covariance it gives is the one it
// gives with no noise on the pose, plus the adjoint at its mean times the noise in the body's frame times its
// transpose. Each form gives the same with the model and with a fixed step of it.
TEST(GroupModels, SigmaPointsTurnNoiseAtTheStepsMean)
{
    Eigen::Matrix<double, 9, 1> twist;
    twist << 0.3, -0.2, 0.5, 1.0, 0.5, -0.4, 0.2, 0.1, -0.3;
    auto const input = GaussianParams<Twist>{twist, 0.01 * Eigen::Matrix<double, 9, 9>::Identity()};
    Eigen::Matrix3d const turning = Eigen::Vector3d{0.02, 0.03, 0.01}.asDiagonal();
    Eigen::Matrix3d const pushing = Eigen::Vector3d{0.2, 0.1, 0.3}.asDiagonal();
    auto const motion = [](auto const & turn, auto const & push) {
        return Emrys::blockwise(
            Emrys::localVelocity<WorldBody, Twist>(Emrys::continuousNoise(
                Emrys::on<WorldAttitude>(Emrys::localFrame(turn)),
                Emrys::on<Velocity>(Emrys::localFrame(push))
            )),
            Emrys::RandomWalk<Bias>{0.001}
        );
    };
    auto const world = motion(turning, pushing);
    double const dt = 0.5;
    auto const prior = GaussianParams<WorldState>{priorMean(), priorCovariance()};
    auto const noisy = Emrys::propagate(methods::unscented(), prior, world, dt, input);
    auto const quiet = Emrys::propagate(
        methods::unscented(),
        prior,
        motion(Eigen::Matrix3d::Zero().eval(), Eigen::Matrix3d::Zero().eval()),
        dt,
        input
    );
    EXPECT_LT(Emrys::minus<WorldState>(noisy.mean(), quiet.mean()).norm(), 1e-12);
    Eigen::Matrix<double, 9, 9> local = Eigen::Matrix<double, 9, 9>::Zero();
    local.topLeftCorner<3, 3>() = dt * turning;
    local.block<3, 3>(3, 3) = dt * pushing;
    Eigen::Matrix<double, 9, 9> const a = Emrys::adjoint<WorldBody>(noisy.mean().head<10>().eval());
    StateMatrix expected = full(quiet);
    expected.topLeftCorner<9, 9>() += a * local * a.transpose();
    EXPECT_LT((full(noisy) - expected).norm(), 1e-12 * expected.norm());
    auto const expectSame = [&](auto filter, auto const &... step) {
        if constexpr (std::is_void_v<decltype(filter.propagate(step..., input))>)
        {
            filter.propagate(step..., input);
        }
        else
        {
            ASSERT_TRUE(filter.propagate(step..., input));
        }
        auto const moments = [&] {
            if constexpr (requires { Emrys::toGaussian(filter.state()).value(); })
            {
                return Emrys::toGaussian(filter.state()).value();
            }
            else
            {
                return Emrys::toGaussian(filter.state());
            }
        }();
        EXPECT_LT(Emrys::minus<WorldState>(moments.mean(), noisy.mean()).norm(), 1e-10);
        EXPECT_LT((full(moments) - full(noisy)).norm(), 1e-10 * full(noisy).norm());
    };
    expectSame(Emrys::KalmanFilter{world, prior, methods::unscented()}, dt);
    expectSame(Emrys::SqrtKalmanFilter{world, *Emrys::toSqrt(prior), methods::unscented()}, dt);
    expectSame(Emrys::UdKalmanFilter{world, *Emrys::toUd(prior), methods::unscented()}, dt);
    auto const step = Emrys::fixedStep(world, dt, methods::unscented());
    expectSame(Emrys::KalmanFilter{step, prior});
    expectSame(Emrys::SqrtKalmanFilter{step, *Emrys::toSqrt(prior)});
    expectSame(Emrys::UdKalmanFilter{step, *Emrys::toUd(prior)});
}

// observedInLocal() and observedInParent() on a pose in the parent frame match the same measurements written as plain
// functions and differentiated over the parent frame's differences.
TEST(GroupModels, PoseActionsInTheParentFrameMatchTheFunctions)
{
    Eigen::Vector3d const landmark{4.0, 1.0, -2.0};
    Eigen::Vector3d const arm{0.3, -0.1, 0.2};
    auto const sight = Emrys::observedInLocal<WorldBody>(
        landmark,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const sightByFunction = Emrys::measurementModel(
        [landmark]<typename T>(auto const & in, auto const & x) {
            Eigen::Quaternion<T> const q{UnitQuaternion<>::map(block<WorldAttitude>(in, x))};
            return Eigen::Matrix<T, 3, 1>{q.conjugate() * (landmark - block<Position>(in, x)).eval()};
        },
        Emrys::reads(path<WorldAttitude>, path<Position>),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const fix = Emrys::observedInParent<WorldBody>(
        arm,
        Emrys::on<Position>(1.0),
        Emrys::on<Velocity>(0.5),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const fixByFunction = Emrys::measurementModel(
        [arm]<typename T>(auto const & in, auto const & x) {
            Eigen::Quaternion<T> const q{UnitQuaternion<>::map(block<WorldAttitude>(in, x))};
            return Eigen::Matrix<T, 3, 1>{
                block<Position>(in, x) + T(0.5) * block<Velocity>(in, x) + q * arm.template cast<T>()
            };
        },
        Emrys::reads(path<WorldAttitude>, path<Velocity>, path<Position>),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const prior = GaussianParams<WorldState>{priorMean(), priorCovariance()};
    auto const expectSame = [](auto const & a, auto const & b) {
        ASSERT_TRUE(a.has_value() && b.has_value());
        EXPECT_LT(
            Emrys::minus<WorldState>(a->branches[0].posterior.mean(), b->branches[0].posterior.mean()).norm(),
            1e-11
        );
        EXPECT_LT((full(a->branches[0].posterior) - full(b->branches[0].posterior)).norm(), 1e-11);
    };
    Eigen::Vector3d const z{1.0, 2.5, -3.0};
    // Under the reset, and under the carry that suits each measurement, which it takes when none is named.
    expectSame(
        Emrys::update(prior, Emrys::observe(sight, z, carries::reset())),
        Emrys::update(prior, Emrys::observe(methods::linearized(), sightByFunction, z, carries::reset()))
    );
    expectSame(
        Emrys::update(prior, Emrys::observe(sight, z)),
        Emrys::update(prior, Emrys::observe(methods::linearized(), sightByFunction, z, carries::parent()))
    );
    expectSame(
        Emrys::update(prior, Emrys::observe(fix, z, carries::reset())),
        Emrys::update(prior, Emrys::observe(methods::linearized(), fixByFunction, z, carries::reset()))
    );
    expectSame(
        Emrys::update(prior, Emrys::observe(fix, z)),
        Emrys::update(prior, Emrys::observe(methods::linearized(), fixByFunction, z, carries::local()))
    );
}

TEST(GroupModels, ObservedInBodyMatchesTheFunctionAndCarriesByTheAdjoint)
{
    Eigen::Vector3d const landmark{4.0, 1.0, -2.0};
    auto const sight = Emrys::observedInLocal<Body>(
        landmark,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const byFunction = Emrys::measurementModel(
        [landmark]<typename T>(auto const & in, auto const & x) {
            Eigen::Quaternion<T> const q{UnitQuaternion<>::map(block<Attitude>(in, x))};
            return Eigen::Matrix<T, 3, 1>{q.conjugate() * (landmark - block<Position>(in, x)).eval()};
        },
        Emrys::reads(path<Attitude>, path<Position>),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    Eigen::Vector3d const z{1.0, 2.5, -3.0};
    // No method and no carry named: linearized, with carries::parent().
    auto const updated = Emrys::update(prior, Emrys::observe(sight, z));
    auto const expected = Emrys::update(prior, Emrys::observe(methods::linearized(), byFunction, z, carries::parent()));
    auto const reset = Emrys::update(prior, Emrys::observe(sight, z, carries::reset()));
    ASSERT_TRUE(updated.has_value() && expected.has_value() && reset.has_value());
    EXPECT_LT(
        Emrys::minus<State>(updated->branches[0].posterior.mean(), expected->branches[0].posterior.mean()).norm(),
        1e-11
    );
    EXPECT_LT((full(updated->branches[0].posterior) - full(expected->branches[0].posterior)).norm(), 1e-11);
    // A carry named is taken instead.
    EXPECT_GT((full(updated->branches[0].posterior) - full(reset->branches[0].posterior)).norm(), 1e-4);
}

// The body falling under gravity with no other force, over its whole pose: X' = (R, v + g dt, p + v dt + g dt^2 / 2).
// The dynamics are group-affine, so over the pose's differences in either frame the Jacobian is the same at every
// estimate, and the function writes it: in the local frame the identity with dt I from velocity to position, and in
// the parent frame also g^ dt and g^ dt^2 / 2 from attitude to velocity and position. It counts its calls in \a calls,
// and in \a differentiated those made in a scalar other than double, which a method that differentiated it would make.
template <typename Pose = Body>
auto
fallingStep(int & calls, int & differentiated)
{
    return [&calls, &differentiated](auto const & in, auto const & out, auto const & x, double dt, auto & output) {
        using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
        ++calls;
        if constexpr (!std::is_same_v<T, double>)
        {
            ++differentiated;
        }
        Eigen::Matrix<T, 3, 1> const gravity{T(0), T(0), T(-9.81)};
        auto y = Emrys::zeros<T>(out);
        auto pose = block<Pose>(out, y);
        pose = block<Pose>(in, x);
        Eigen::Matrix<T, 3, 1> const velocity = pose.template segment<3>(4);
        pose.template segment<3>(4) += T(dt) * gravity;
        pose.template segment<3>(7) += T(dt) * velocity + T(0.5 * dt * dt) * gravity;
        Emrys::value(output) = y;
        if (Emrys::wantsJacobians(output))
        {
            auto && j = Emrys::jacobian(output);
            j.setIdentity();
            j.block(6, 3, 3, 3) = T(dt) * Eigen::Matrix<T, 3, 3>::Identity();
            if constexpr (std::is_same_v<typename Pose::Frame, frames::Parent>)
            {
                Eigen::Matrix<T, 3, 3> turn;
                turn << T(0), -gravity(2), gravity(1), gravity(2), T(0), -gravity(0), -gravity(1), gravity(0), T(0);
                j.block(3, 0, 3, 3) = T(dt) * turn;
                j.block(6, 0, 3, 3) = T(0.5 * dt * dt) * turn;
            }
        }
    };
}

// The falling body's model, declared affine() in its pose: f(X boxplus d) boxminus f(X) = F d at every X
// (decisions.md [affine-coordinates]).
template <typename Pose = Body>
auto
falling(int & calls, int & differentiated)
{
    using Rotation = std::conditional_t<std::is_same_v<Pose, Body>, Attitude, WorldAttitude>;
    return Emrys::processModel(
        fallingStep<Pose>(calls, differentiated),
        Emrys::writesJacobians(),
        Emrys::reads(path<Pose>),
        Emrys::writes(path<Pose>),
        Emrys::affine(path<Pose>),
        Emrys::continuousNoise(Emrys::on<Rotation>(1e-4), Emrys::on<Velocity>(1e-3))
    );
}

// The same model with no affine() named, whose Jacobian is taken at each step's mean.
template <typename Pose = Body>
auto
fallingEachStep(int & calls, int & differentiated)
{
    using Rotation = std::conditional_t<std::is_same_v<Pose, Body>, Attitude, WorldAttitude>;
    return Emrys::processModel(
        fallingStep<Pose>(calls, differentiated),
        Emrys::writesJacobians(),
        Emrys::reads(path<Pose>),
        Emrys::writes(path<Pose>),
        Emrys::continuousNoise(Emrys::on<Rotation>(1e-4), Emrys::on<Velocity>(1e-3))
    );
}

TEST(GroupModels, ObservedInWorldMatchesTheFunctionAndCarriesNothing)
{
    Eigen::Vector3d const arm{0.3, -0.1, 0.2};
    auto const fix = Emrys::observedInParent<Body>(
        arm,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const byFunction = Emrys::measurementModel(
        [arm]<typename T>(auto const & in, auto const & x) {
            Eigen::Quaternion<T> const q{UnitQuaternion<>::map(block<Attitude>(in, x))};
            return Eigen::Matrix<T, 3, 1>{block<Position>(in, x) + q * arm};
        },
        Emrys::reads(path<Attitude>, path<Position>),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    Eigen::Vector3d const z{2.5, -1.0, 1.2};
    auto const updated = Emrys::update(prior, Emrys::observe(fix, z));
    auto const expected = Emrys::update(prior, Emrys::observe(methods::linearized(), byFunction, z, carries::local()));
    ASSERT_TRUE(updated.has_value() && expected.has_value());
    EXPECT_LT(
        Emrys::minus<State>(updated->branches[0].posterior.mean(), expected->branches[0].posterior.mean()).norm(),
        1e-11
    );
    EXPECT_LT((full(updated->branches[0].posterior) - full(expected->branches[0].posterior)).norm(), 1e-11);

    // A velocity fix: the velocity alone, with no point.
    auto const speed = Emrys::observedInParent<Body>(
        Eigen::Vector3d{Eigen::Vector3d::Zero()},
        Emrys::on<Velocity>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const velocityByMatrix = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Velocity>(Eigen::Matrix3d::Identity())),
        Emrys::additiveNoise(noise())
    );
    auto const bySpeed = Emrys::update(prior, Emrys::observe(speed, z));
    auto const byMatrix = Emrys::update(prior, Emrys::observe(velocityByMatrix, z, carries::local()));
    ASSERT_TRUE(bySpeed.has_value() && byMatrix.has_value());
    EXPECT_LT((full(bySpeed->branches[0].posterior) - full(byMatrix->branches[0].posterior)).norm(), 1e-11);
}

// Under Iterated an invariant carry that matches its measurement's form takes the covariance of the linearization at
// the prior, carried once over the whole step, while the mean iterates: the iterated invariant EKF of Goffin et al.
// (2024), whose one iteration is the invariant EKF (docs/guide/groups.md, question 12). The noise is not isotropic, so
// the last iterate's linearization would give another covariance.
TEST(GroupModels, IteratedInvariantUpdateKeepsTheLinearizationAtThePrior)
{
    Eigen::Vector3d const landmark{4.0, 1.0, -2.0};
    auto const sight = Emrys::observedInLocal<Body>(
        landmark,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const fix = Emrys::observedInParent<Body>(
        Eigen::Vector3d{0.3, -0.1, 0.2},
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    auto const once = methods::iterated(methods::linearized(), Emrys::IteratedOptions<double>{.maxIterations = 1});
    auto const iterated = methods::iterated(methods::linearized());

    // The left-invariant filter: a fix, carried by nothing, so the covariance is the plain update's.
    Eigen::Vector3d const fixed{6.5, -4.0, 3.2};
    auto const fixPlain = Emrys::update(prior, Emrys::observe(methods::linearized(), fix, fixed));
    auto const fixOnce = Emrys::update(prior, Emrys::observe(once, fix, fixed));
    auto const fixIterated = Emrys::update(prior, Emrys::observe(iterated, fix, fixed));
    ASSERT_TRUE(fixPlain.has_value() && fixOnce.has_value() && fixIterated.has_value());
    auto const & plainFixPosterior = fixPlain->branches[0].posterior;
    EXPECT_LT(Emrys::minus<State>(fixOnce->branches[0].posterior.mean(), plainFixPosterior.mean()).norm(), 1e-12);
    EXPECT_LT((full(fixOnce->branches[0].posterior) - full(plainFixPosterior)).norm(), 1e-12);
    EXPECT_GT(Emrys::minus<State>(fixIterated->branches[0].posterior.mean(), plainFixPosterior.mean()).norm(), 1e-3);
    EXPECT_LT((full(fixIterated->branches[0].posterior) - full(plainFixPosterior)).norm(), 1e-12);

    // The right-invariant filter: a landmark, carried by the adjoint, once over the whole step.
    Eigen::Vector3d const seen{-1.0, 4.5, -5.0};
    auto const sightPlain = Emrys::update(prior, Emrys::observe(methods::linearized(), sight, seen));
    auto const sightOnce = Emrys::update(prior, Emrys::observe(once, sight, seen));
    auto const sightIterated = Emrys::update(prior, Emrys::observe(iterated, sight, seen));
    ASSERT_TRUE(sightPlain.has_value() && sightOnce.has_value() && sightIterated.has_value());
    auto const & plainSightPosterior = sightPlain->branches[0].posterior;
    EXPECT_LT(Emrys::minus<State>(sightOnce->branches[0].posterior.mean(), plainSightPosterior.mean()).norm(), 1e-12);
    EXPECT_LT((full(sightOnce->branches[0].posterior) - full(plainSightPosterior)).norm(), 1e-12);
    auto const & last = sightIterated->branches[0].posterior;
    EXPECT_GT(Emrys::minus<State>(last.mean(), plainSightPosterior.mean()).norm(), 1e-3);
    // The plain update's covariance before its carry, carried instead over the iterated step.
    StateMatrix expected = full(plainSightPosterior);
    Emrys::DifferenceVector<State> const plainStep = Emrys::minus<State>(plainSightPosterior.mean(), priorMean());
    Emrys::carryCovariance(
        carries::parent(),
        State{},
        StateVector{plainSightPosterior.mean()},
        Emrys::DifferenceVector<State>{-plainStep},
        expected
    );
    Emrys::DifferenceVector<State> const iteratedStep = Emrys::minus<State>(last.mean(), priorMean());
    Emrys::carryCovariance(carries::parent(), State{}, priorMean(), iteratedStep, expected);
    EXPECT_LT((full(last) - expected).norm(), 1e-11);
}

// affine() on a group block: a fixed step caches the model's F over the pose's local differences, once, and its steps
// agree with a step that takes the Jacobian at each mean, at a mean far from where the cache was formed (decisions.md
// [affine-coordinates], [fixed-step-models]).
TEST(GroupModels, AFixedStepCachesTheTransitionOfAGroupAffineBlock)
{
    int calls = 0;
    int differentiated = 0;
    double const dt = 0.1;
    auto const fixed = Emrys::FixedStepModel{
        Emrys::blockwise(falling(calls, differentiated), Emrys::RandomWalk<Bias>{1e-6}),
        State{},
        dt,
        Emrys::stepCaches<Emrys::StepCaches::Noise | Emrys::StepCaches::Transition>
    };
    static_assert(decltype(fixed)::FixesTransition);
    Eigen::Matrix<double, 9, 9> f = Eigen::Matrix<double, 9, 9>::Identity();
    f.block<3, 3>(6, 3) = dt * Eigen::Matrix3d::Identity();
    EXPECT_LT((fixed.transition().topLeftCorner<9, 9>() - f).norm(), 1e-14);

    int const callsBefore = calls;
    auto const prior = GaussianParams<State>{priorMean(2.0), priorCovariance()};
    auto const cached = Emrys::propagate(prior, fixed);
    auto const eachStep = Emrys::propagate(
        methods::linearized(),
        prior,
        Emrys::blockwise(fallingEachStep(calls, differentiated), Emrys::RandomWalk<Bias>{1e-6}),
        dt
    );
    EXPECT_LT(Emrys::minus<State>(cached.mean(), eachStep.mean()).norm(), 1e-13);
    EXPECT_LT((full(cached) - full(eachStep)).norm(), 1e-13);
    // The cached step evaluates the function once, for the mean, and the step at the mean once more.
    EXPECT_EQ(calls - callsBefore, 2);
    EXPECT_EQ(differentiated, 0);
}

// The same in the parent frame: the cache holds F over the parent frame's differences, gravity's turn included.
TEST(GroupModels, AFixedStepCachesTheTransitionOfAGroupAffineBlockInTheParentFrame)
{
    int calls = 0;
    int differentiated = 0;
    double const dt = 0.1;
    auto const fixed = Emrys::FixedStepModel{
        Emrys::blockwise(falling<WorldBody>(calls, differentiated), Emrys::RandomWalk<Bias>{1e-6}),
        WorldState{},
        dt,
        Emrys::stepCaches<Emrys::StepCaches::Noise | Emrys::StepCaches::Transition>
    };
    static_assert(decltype(fixed)::FixesTransition);
    Eigen::Matrix3d gravityTurn;
    gravityTurn << 0.0, 9.81, 0.0, -9.81, 0.0, 0.0, 0.0, 0.0, 0.0;
    Eigen::Matrix<double, 9, 9> f = Eigen::Matrix<double, 9, 9>::Identity();
    f.block<3, 3>(6, 3) = dt * Eigen::Matrix3d::Identity();
    f.block<3, 3>(3, 0) = dt * gravityTurn;
    f.block<3, 3>(6, 0) = 0.5 * dt * dt * gravityTurn;
    EXPECT_LT((fixed.transition().topLeftCorner<9, 9>() - f).norm(), 1e-14);

    auto const prior = GaussianParams<WorldState>{priorMean(2.0), priorCovariance()};
    auto const cached = Emrys::propagate(prior, fixed);
    auto const eachStep = Emrys::propagate(
        methods::linearized(),
        prior,
        Emrys::blockwise(fallingEachStep<WorldBody>(calls, differentiated), Emrys::RandomWalk<Bias>{1e-6}),
        dt
    );
    EXPECT_LT(Emrys::minus<WorldState>(cached.mean(), eachStep.mean()).norm(), 1e-13);
    EXPECT_LT((full(cached) - full(eachStep)).norm(), 1e-13);
    EXPECT_EQ(differentiated, 0);
}

// The invariant filter's steps, by a model that writes its Jacobian and the built-in measurements, differentiate
// nothing: no call of the model's function is made in another scalar (docs/guide/groups.md, question 8).
TEST(GroupModels, TheInvariantFilterDifferentiatesNothing)
{
    int calls = 0;
    int differentiated = 0;
    auto const motion = Emrys::blockwise(fallingEachStep(calls, differentiated), Emrys::RandomWalk<Bias>{1e-6});
    auto filter = Emrys::KalmanFilter{motion, GaussianParams<State>{priorMean(), priorCovariance()}};
    auto const sight = Emrys::observedInLocal<Body>(
        Eigen::Vector3d{4.0, 1.0, -2.0},
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const fix = Emrys::observedInParent<Body>(
        Eigen::Vector3d{0.3, -0.1, 0.2},
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    for (int k = 0; k < 5; ++k)
    {
        filter.propagate(0.1);
        ASSERT_TRUE(filter.update(Emrys::observe(sight, Eigen::Vector3d{3.0, 0.5, -1.0})).has_value());
        ASSERT_TRUE(
            filter
                .update(Emrys::observe(methods::iterated(methods::linearized()), fix, Eigen::Vector3d{1.0, -2.0, 0.4}))
                .has_value()
        );
    }
    EXPECT_GT(calls, 0);
    EXPECT_EQ(differentiated, 0);
}

// The Rauch-Tung-Striebel step on a group under each carry, against van der Laan et al. (2020) written out by hand:
// the left-invariant smoother over differences in the local frame, eqs. (10), (12), (33), (34), and the right-invariant
// one over differences in the parent frame, P^R = Ad P Ad^T at each estimate, eqs. (10), (12), (38), (39), taken back
// to the local ones at the smoothed mean.
TEST(GroupModels, TheSmootherUnderACarryIsTheInvariantRtsSmoother)
{
    auto const space = State{};
    StateMatrix a = StateMatrix::Identity();
    for (int i = 0; i < 12; ++i)
    {
        for (int j = 0; j < 12; ++j)
        {
            a(i, j) += 0.1 * std::cos(2.0 + 5.0 * i + 3.0 * j);
        }
    }
    StateMatrix const filteredCov = priorCovariance();
    StateMatrix const propagatedCov = a * filteredCov * a.transpose() + 0.01 * StateMatrix::Identity();
    StateMatrix const cross = filteredCov * a.transpose();
    StateMatrix const nextCov = 0.8 * propagatedCov;
    StateVector const filtered = priorMean(1.0);
    StateVector const propagated = priorMean(1.3);
    StateVector const next = priorMean(1.35);
    auto const joint = Emrys::PropagatedJoint<State>{
        GaussianParams<State>{space, filtered, filteredCov},
        GaussianParams<State>{space, propagated, propagatedCov},
        cross
    };
    auto const smoothedNext = GaussianParams<State>{space, next, nextCov};
    auto const covarianceOf = [](GaussianParams<State> const & g) {
        return StateMatrix{g.covarianceLower().selfadjointView<Eigen::Lower>()};
    };

    // L-IRTS: the gain, the correction in the local differences, and no move of either covariance.
    StateMatrix const gain = cross * propagatedCov.inverse();
    Emrys::DifferenceVector<State> const correction = Emrys::minus(space, next, propagated);
    StateVector const leftMean = Emrys::plus(space, filtered, gain * correction);
    StateMatrix const leftCov = filteredCov + gain * (nextCov - propagatedCov) * gain.transpose();
    auto const local = Emrys::smoothStep(joint, smoothedNext, carries::local());
    EXPECT_LT((local.mean() - leftMean).norm(), 1e-12);
    EXPECT_LT((covarianceOf(local) - leftCov).norm(), 1e-12);

    // R-IRTS: every covariance over differences in the parent frame, the correction log(X_s X^-1), and the step on the
    // left.
    StateMatrix const adFiltered = Emrys::adjoint(space, filtered);
    StateMatrix const adPropagated = Emrys::adjoint(space, propagated);
    StateMatrix const adNext = Emrys::adjoint(space, next);
    StateMatrix const filteredR = adFiltered * filteredCov * adFiltered.transpose();
    StateMatrix const propagatedR = adPropagated * propagatedCov * adPropagated.transpose();
    StateMatrix const crossR = adFiltered * cross * adPropagated.transpose();
    StateMatrix const nextR = adNext * nextCov * adNext.transpose();
    StateMatrix const gainR = crossR * propagatedR.inverse();
    Emrys::DifferenceVector<State> const correctionR = adPropagated * correction;
    // Exp(v) X = X Exp(Ad_X^-1 v).
    StateVector const rightMean = Emrys::plus(space, filtered, adFiltered.inverse() * gainR * correctionR);
    StateMatrix const smoothedR = filteredR + gainR * (nextR - propagatedR) * gainR.transpose();
    StateMatrix const adSmoothed = Emrys::adjoint(space, rightMean);
    StateMatrix const rightCov = adSmoothed.inverse() * smoothedR * adSmoothed.inverse().transpose();
    auto const parent = Emrys::smoothStep(joint, smoothedNext, carries::parent());
    EXPECT_LT((parent.mean() - rightMean).norm(), 1e-12);
    EXPECT_LT((covarianceOf(parent) - rightCov).norm(), 1e-10);

    // The two invariant smoothers' means are one, their covariances not, and the reset is neither.
    EXPECT_LT((leftMean - rightMean).norm(), 1e-12);
    EXPECT_GT((leftCov - rightCov).norm(), 1e-4);
    auto const reset = Emrys::smoothStep(joint, smoothedNext);
    EXPECT_GT((covarianceOf(reset) - leftCov).norm(), 1e-4);
    EXPECT_GT((covarianceOf(reset) - rightCov).norm(), 1e-4);

    // A history passes the carry to every step.
    Emrys::GaussianHistory<State> history;
    history.push(joint);
    history.smooth(smoothedNext, carries::parent());
    EXPECT_LT((covarianceOf(history.front().smoothed) - rightCov).norm(), 1e-10);
}

// An attitude turned at a gyro's rate less its bias, R' = R Exp((omega - b) dt), b' = b, declared affine() in the
// attitude, which it is given the bias: f(R [+] d) [-] f(R) = Exp(-(omega - b) dt)'s adjoint times d at every R.
// It counts its calls in \a calls.
template <bool Affine, bool Batched>
auto
gyro(int & calls)
{
    auto const turnOf = []<typename T>(auto const & in, auto const & column, double dt) {
        Eigen::Matrix<T, 3, 1> const rate{T(0.3), T(-0.5), T(0.8)};
        return Emrys::DifferenceVector<Attitude, T>{(rate - block<Bias>(in, column)) * T(dt)};
    };
    auto const step = [&calls, turnOf](auto const & in, auto const & out, auto const & x, double dt) {
        using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
        ++calls;
        auto y = Emrys::zeros<T>(out);
        block<Attitude>(out, y) =
            Emrys::plus<Attitude>(block<Attitude>(in, x), turnOf.template operator()<T>(in, x, dt));
        block<Bias>(out, y) = block<Bias>(in, x);
        return y;
    };
    auto const batchedStep = [&calls, turnOf](auto const & in, auto const & out, auto const & x, double dt, auto & y) {
        using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
        ++calls;
        auto && values = Emrys::values(y);
        for (Eigen::Index j = 0; j < x.cols(); ++j)
        {
            block<Attitude>(out, values.col(j)) =
                Emrys::plus<Attitude>(block<Attitude>(in, x.col(j)), turnOf.template operator()<T>(in, x.col(j), dt));
        }
        block<Bias>(out, values) = block<Bias>(in, x);
    };
    auto const noise = Emrys::continuousNoise(Emrys::on<Attitude>(1e-6), Emrys::on<Bias>(1e-6));
    auto const reads = Emrys::reads(path<Attitude>, path<Bias>);
    auto const writes = Emrys::writes(path<Attitude>, path<Bias>);
    if constexpr (Batched)
    {
        return Emrys::processModel(batchedStep, Emrys::batched(), reads, writes, Emrys::affine(path<Attitude>), noise);
    }
    else if constexpr (Affine)
    {
        return Emrys::processModel(step, reads, writes, Emrys::affine(path<Attitude>), noise);
    }
    else
    {
        return Emrys::processModel(step, reads, writes, noise);
    }
}

GaussianParams<Composite<Attitude, Bias>>
gyroPrior(double scale)
{
    using Gyro = Composite<Attitude, Bias>;
    Emrys::ValueVector<Gyro> mean;
    mean << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 0.05, -0.02, 0.03;
    Emrys::DifferenceMatrix<Gyro> a = Emrys::DifferenceMatrix<Gyro>::Identity();
    for (int i = 0; i < 6; ++i)
    {
        for (int j = 0; j < 6; ++j)
        {
            a(i, j) += 0.4 * std::sin(1.0 + 3.0 * i + 7.0 * j);
        }
    }
    return GaussianParams<Gyro>{mean, scale * a * a.transpose()};
}

// A sigma-point method factors a group block that affine() names out of its transform: its points spread over the
// bias alone, and each point's Jacobian in the attitude is carried from the point's chart to the chart at the
// attitude's mean, and from the chart of the point's output to the chart at the output's mean
// (decisions.md [affine-coordinates]). On a group the factoring is not exact, as it is on a linear block; what it
// leaves out is of fourth order in the spread, the order at which the unscented transform over every coordinate
// errs, so its error falls sixteenfold as the covariance falls fourfold. Without the carry the error is of the same
// order but larger, more than twice the unscented transform's in this model, which the bound below refuses.
TEST(GroupModels, ASigmaPointMethodFactorsAGroupBlockOut)
{
    using Gyro = Composite<Attitude, Bias>;
    int calls = 0;
    double const dt = 1.0;
    auto const full = [](GaussianParams<Gyro> const & g) {
        return Emrys::DifferenceMatrix<Gyro>{g.covarianceLower().selfadjointView<Eigen::Lower>()};
    };
    auto const errors = [&](double scale) {
        auto const prior = gyroPrior(scale);
        auto const reference = Emrys::propagate(methods::gaussHermite<3>(), prior, gyro<false, false>(calls), dt);
        calls = 0;
        auto const spread = Emrys::propagate(methods::unscented(), prior, gyro<false, false>(calls), dt);
        int const spreadCalls = calls;
        calls = 0;
        auto const factored = Emrys::propagate(methods::unscented(), prior, gyro<true, false>(calls), dt);
        // Points over the bias alone: 2 * 3 + 1 of them, against 2 * 6 + 1 over every coordinate.
        EXPECT_EQ(spreadCalls, 13);
        EXPECT_EQ(calls, 7);
        EXPECT_LT(Emrys::minus<Gyro>(factored.mean(), spread.mean()).norm(), 1e-6);
        return std::pair{(full(factored) - full(reference)).norm(), (full(spread) - full(reference)).norm()};
    };
    auto const [wider, widerSpread] = errors(0.0016);
    auto const [narrower, narrowerSpread] = errors(0.0004);
    EXPECT_GT(wider / narrower, 12.0);
    EXPECT_GT(widerSpread / narrowerSpread, 12.0);
    EXPECT_LT(narrower, 2.0 * narrowerSpread);
}

// A batched function differentiated by the library is differentiated in the group block's own chart, as a function
// of one point is: the factored transform through it agrees with the one through the unbatched function.
TEST(GroupModels, ABatchedFunctionFactorsAGroupBlockOut)
{
    using Gyro = Composite<Attitude, Bias>;
    int calls = 0;
    auto const prior = gyroPrior(0.01);
    auto const one = Emrys::propagate(methods::unscented(), prior, gyro<true, false>(calls), 1.0);
    calls = 0;
    auto const batched = Emrys::propagate(methods::unscented(), prior, gyro<true, true>(calls), 1.0);
    EXPECT_EQ(calls, 1);
    EXPECT_LT(Emrys::minus<Gyro>(batched.mean(), one.mean()).norm(), 1e-13);
    EXPECT_LT((batched.covarianceLower() - one.covarianceLower()).norm(), 1e-13);
}

}  // namespace
