// Noise on a Lie group's pose ([group-models]; Models/GroupModels.h): noise on a pose's blocks turns as by the whole
// adjoint, and noise placed in the other frame than the pose's is turned into it, in the body's frame and in the
// parent frame.

#include "Models/group_problem.h"

using namespace EmrysTest::GroupModels;

// Noise in the other frame than a pose's is turned as by the whole adjoint, Ad Q Ad^T at the new pose, whether it is
// placed on the pose's blocks or on the pose whole, and given as a matrix, turned block by block, or as a scalar, noise
// equal on every axis, of which only the rotation's moves the vectors: on a pose in the parent frame by localFrame(),
// and on one in the local frame by parentFrame(), with the inverse adjoint. A matrix with blocks that couple the
// rotation and the vectors is turned whole.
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
    // A matrix on the pose whole that couples the rotation with a vector, or two vectors, is not turned block by
    // block, and is turned by the whole adjoint all the same.
    Eigen::Matrix<double, 9, 9> turnsAVector = 0.05 * Eigen::Matrix<double, 9, 9>::Identity();
    turnsAVector(3, 0) = turnsAVector(0, 3) = 0.01;
    expectTurned.operator()<WorldBody>(
        Emrys::continuousNoise(Emrys::on<WorldBody>(Emrys::localFrame(turnsAVector))),
        ad,
        dt * turnsAVector
    );
    Eigen::Matrix<double, 9, 9> couplesVectors = 0.05 * Eigen::Matrix<double, 9, 9>::Identity();
    couplesVectors(6, 3) = couplesVectors(3, 6) = 0.01;
    expectTurned.operator()<WorldBody>(
        Emrys::continuousNoise(Emrys::on<WorldBody>(Emrys::localFrame(couplesVectors))),
        ad,
        dt * couplesVectors
    );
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

// Noise in the body's frame on an attitude alone in the parent frame, a group that is not a pose, is turned by the
// attitude's adjoint at the new attitude, Ad Q Ad^T, as a pose's is by its whole adjoint.
TEST(GroupModels, NoiseOnAGroupThatIsNotAPoseTurnsByItsAdjoint)
{
    Eigen::Vector3d const rate{0.3, -0.2, 0.5};
    double const dt = 0.5;
    Eigen::Matrix3d const cov = priorCovariance().topLeftCorner<3, 3>();
    Eigen::Vector4d const mean = priorMean().head<4>();
    Eigen::Matrix3d const turning{Eigen::Vector3d{0.02, 0.03, 0.01}.asDiagonal()};
    Emrys::ValueVector<WorldAttitude> const moved =
        Emrys::compose<WorldAttitude>(mean, Emrys::exp<WorldAttitude>((dt * rate).eval()));
    Eigen::Matrix3d const ad = Emrys::adjoint<WorldAttitude>(moved);
    auto filter = Emrys::KalmanFilter{
        Emrys::localVelocity<WorldAttitude, Velocity>(
            Emrys::continuousNoise(Emrys::on<WorldAttitude>(Emrys::localFrame(turning)))
        ),
        GaussianParams<Composite<WorldAttitude>>{mean, cov}
    };
    filter.propagate(dt, Emrys::sure<Velocity>(rate));
    Eigen::Matrix3d const covariance = filter.state().covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((covariance - (cov + ad * (dt * turning) * ad.transpose())).norm(), 1e-12);
}
