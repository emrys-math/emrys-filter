// The process models on a Lie group whose Jacobians are formed in closed form ([group-models];
// Models/GroupModels.h): localVelocity() in the local and the parent frame is checked against the same model written
// as a plain function and differentiated automatically, its error Jacobian is the same at every estimate, a sure twist
// adds only the noise, and noise on a pose's blocks or placed in the other frame than the pose's is turned by the
// adjoint, by each form with a propagation of its own and by a sigma-point method at the step's mean. The measurements
// are in group_measurements.cpp, and the fixed steps, the invariant filter and smoother, and the factored group blocks
// in group_steps.cpp.

#include "Models/group_problem.h"

using namespace EmrysTest::GroupModels;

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

// Each form with a propagation of its own turns noise given in the other frame than the pose's as the covariance form
// does, with the model and with a fixed step of it. The information form propagates through the covariance form, so it
// is not run (#139).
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
    expectSame(Emrys::SqrtInfoFilter{world, *Emrys::toSqrtInfo(prior), methods::linearized()}, dt);
    auto const step = Emrys::fixedStep(world, dt);
    expectSame(Emrys::KalmanFilter{step, prior});
    expectSame(Emrys::SqrtKalmanFilter{step, *Emrys::toSqrt(prior)});
    expectSame(Emrys::UdKalmanFilter{step, *Emrys::toUd(prior)});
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
