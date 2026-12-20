// The process models on a Lie group whose Jacobians are formed in closed form ([group-models];
// Models/GroupModels.h): localVelocity() in the local and the parent frame is checked against the same model written
// as a plain function and differentiated automatically, its error Jacobian is the same at every estimate, a sure twist
// adds only the noise, and a model on a pose's parts in the parent frame matches the model on the whole pose. The
// noise turned between frames is in group_model_noise.cpp, group_model_forms.cpp, group_model_info_forms.cpp,
// and group_model_sigma_points.cpp, the measurements in group_measurements.cpp, and the
// fixed steps, the invariant filter and smoother, and the factored group blocks in group_steps.cpp and
// group_smoothing.cpp.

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
