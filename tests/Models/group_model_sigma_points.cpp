// Noise placed in the other frame than a pose's ([group-models]; Models/GroupModels.h) is turned by a sigma-point
// method at the step's mean, in each form.

#include "Models/group_problem.h"

using namespace EmrysTest::GroupModels;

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
