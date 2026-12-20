// Each method's propagation of a ProcessModel ([propagation-inputs], [additive-noise]), here under Linearized: the
// propagation and the hand-driven propagate and update match the closed form, a square-root prior matches its
// covariance form, a Zero block resets whatever the step, uncertain and known inputs are taken, and an
// Ornstein-Uhlenbeck block about a mean that is a sure input, a block of the state, an uncertain input, or a block
// outside the one it is placed on. Under Unscented they are in model_methods_unscented.cpp and
// ornstein_uhlenbeck_unscented.cpp.

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <Eigen/LU>

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <memory_resource>
#include <numbers>
#include <span>
#include <type_traits>

#include "Models/model_methods_problem.h"
#include "Models/models_problem.h"

using Emrys::block;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::Constant;
using Emrys::ConstantVelocity;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::logLikelihood;
using Emrys::on;
using Emrys::OrnsteinUhlenbeck;
using Emrys::RevertingTo;
using Emrys::StationaryVariance;
using Emrys::TagPath;
using Emrys::TimeConstant;
using Emrys::Zero;

namespace methods = Emrys::methods;
using namespace EmrysTest::Models;
using namespace EmrysTest::ModelMethods;

namespace
{

template <typename Method>
class ModelMethodTest : public ::testing::Test
{};

using Methods = ::testing::Types<methods::Linearized>;

}  // namespace

TYPED_TEST_SUITE(ModelMethodTest, Methods);

// propagate(method, x, model, T) matches F x and F P F' + Q for every method, since the model is
// linear.
TYPED_TEST(ModelMethodTest, PropagateMatchesClosedForm)
{
    auto const x = makeState();
    auto const propagated = Emrys::propagate(TypeParam{}, x, makeModel(), timeStep);
    static_assert(std::is_same_v<decltype(propagated), GaussianParams<State> const>);
    Matrix7 const f = transitionMatrix();
    EXPECT_LT((propagated.mean() - f * x.mean()).norm(), 1e-12);
    EXPECT_LT(
        (propagated.covarianceLower() - (f * x.covarianceLower() * f.transpose() + processNoise())).norm(),
        1e-12
    );
}

// propagate() then update() with a position-plus-bias fix match a hand Kalman step: posterior,
// log-likelihood, NIS, innovation size, and a single branch of weight one.
TYPED_TEST(ModelMethodTest, HandDrivenPropagateAndUpdateMatchClosedForm)
{
    // CA kinematics plus an OU bias, then a fix that reads only position and bias.
    auto const x = makeState();
    auto const propagated = Emrys::propagate(TypeParam{}, x, makeModel(), timeStep);
    auto const z = Eigen::Vector2d{11.2, -3.7};
    auto const updated = Emrys::update(propagated, makeFix(z, TypeParam{}));
    ASSERT_TRUE(updated);
    static_assert(std::is_same_v<
                  std::remove_cvref_t<decltype(updated->branches)>,
                  std::array<Emrys::UpdateBranch<State, Linear<2>>, 1>>);

    Matrix7 const f = transitionMatrix();
    KalmanStep const expected = kalman(f * x.mean(), f * x.covarianceLower() * f.transpose() + processNoise(), z, R);
    auto const & branch = updated->branches[0];
    EXPECT_LT((branch.posterior.mean() - expected.mean).norm(), 1e-10);
    EXPECT_LT((branch.posterior.covarianceLower() - expected.cov).norm(), 1e-10);
    EXPECT_NEAR(updated->logLikelihood(), expected.logLikelihood, 1e-10);
    EXPECT_NEAR(branch.nis(), expected.nis, 1e-10);
    EXPECT_EQ(updated->innovationSize(), 2);
    EXPECT_EQ(branch.logWeight, 0.0);
    EXPECT_EQ(branch.logLikelihood(), updated->logLikelihood());
}

// A square-root form is an uncertain input by its root ([gaussian-forms]): propagate() and update() of a
// SqrtGaussianParams prior match those of its covariance form for every method, and give the covariance form.
TYPED_TEST(ModelMethodTest, ASquareRootPriorMatchesItsCovarianceForm)
{
    auto const x = makeState();
    auto const sqrt = Emrys::toSqrt(x).value();
    auto const propagated = Emrys::propagate(TypeParam{}, sqrt, makeModel(), timeStep);
    static_assert(std::is_same_v<decltype(propagated), GaussianParams<State> const>);
    auto const expected = Emrys::propagate(TypeParam{}, x, makeModel(), timeStep);
    EXPECT_LT((propagated.mean() - expected.mean()).norm(), 1e-12);
    EXPECT_LT((propagated.covarianceLower() - expected.covarianceLower()).norm(), 1e-12);

    auto const z = Eigen::Vector2d{11.2, -3.7};
    auto const updated = Emrys::update(sqrt, makeFix(z, TypeParam{}));
    auto const reference = Emrys::update(x, makeFix(z, TypeParam{}));
    ASSERT_TRUE(updated);
    ASSERT_TRUE(reference);
    auto const & branch = updated->branches[0];
    EXPECT_LT((branch.posterior.mean() - reference->branches[0].posterior.mean()).norm(), 1e-12);
    EXPECT_LT((branch.posterior.covarianceLower() - reference->branches[0].posterior.covarianceLower()).norm(), 1e-12);
    EXPECT_NEAR(updated->logLikelihood(), reference->logLikelihood(), 1e-12);
}

// propagate() forwards an uncertain input (an accelerometer reading) and a known one (gravity) to a
// hand-written block [propagation-inputs], and the result matches the closed form with the input's covariance
// mapped through G.
// A Zero block beside a constant-velocity pair propagates mean zero and variance 0.25 on each of its
// coordinates, uncorrelated with the rest, over every step, zero included, by each method: the
// transition is zero on the block.
TYPED_TEST(ModelMethodTest, ZeroResetsItsBlockWhateverTheStep)
{
    constexpr double resetVar = 0.25;
    auto const x = makeState();
    auto const model =
        blockwise(ConstantVelocity<Position, Velocity>{jerkDensity}, Zero<Acceleration>{resetVar}, Constant<Bias>{});
    EXPECT_EQ(Zero<Acceleration>{resetVar}.variance(), resetVar);
    Eigen::Matrix2d const i2 = Eigen::Matrix2d::Identity();
    for (double const dt : {0.0, 0.1, timeStep, 10.0})
    {
        Matrix7 f = Matrix7::Identity();
        f.block<2, 2>(0, 2) = dt * i2;
        f.block<2, 2>(4, 4).setZero();
        Matrix7 q = Matrix7::Zero();
        q.block<2, 2>(0, 0) = jerkDensity * std::pow(dt, 3) / 3 * i2;
        q.block<2, 2>(0, 2) = jerkDensity * dt * dt / 2 * i2;
        q.block<2, 2>(2, 0) = jerkDensity * dt * dt / 2 * i2;
        q.block<2, 2>(2, 2) = jerkDensity * dt * i2;
        q.block<2, 2>(4, 4) = resetVar * i2;

        auto const propagated = Emrys::propagate(TypeParam{}, x, model, dt);

        Matrix7 const cov = propagated.covarianceLower().template selfadjointView<Eigen::Lower>();
        EXPECT_LT((propagated.mean() - f * x.mean()).norm(), 1e-12) << dt;
        EXPECT_LT((cov - (f * makeCov() * f.transpose() + q)).norm(), 1e-12) << dt;
    }
}

TYPED_TEST(ModelMethodTest, PropagateTakesUncertainAndKnownInputs)
{
    using Inertial = Composite<Position, Velocity, Bias>;
    using Vector5 = Eigen::Matrix<double, 5, 1>;
    using Matrix5 = Eigen::Matrix<double, 5, 5>;
    auto const p0 = Matrix5{makeCov().topLeftCorner<5, 5>()};
    auto const x = GaussianParams<Inertial>{Inertial{}, Vector5{10.0, -5.0, 1.0, 2.0, 0.3}, p0};
    auto const accelerometer =
        GaussianParams<SpecificForce>{Eigen::Vector2d{0.4, 9.6}, Eigen::Matrix2d{{0.02, 0.005}, {0.005, 0.03}}};
    auto const gravity = Eigen::Vector2d{0.0, -9.8};
    auto const model = blockwise(
        accelerometerDriven<Position, Velocity>(),
        OrnsteinUhlenbeck<Bias>{TimeConstant{tau}, StationaryVariance{biasVar}}
    );

    auto const propagated =
        Emrys::propagate(TypeParam{}, x, model, timeStep, accelerometer, Emrys::sure<Gravity>(gravity));

    Eigen::Matrix2d const i2 = Eigen::Matrix2d::Identity();
    double const phi = std::exp(-timeStep / tau);
    Matrix5 f = Matrix5::Identity();
    f.block<2, 2>(0, 2) = timeStep * i2;
    f(4, 4) = phi;
    Eigen::Matrix<double, 5, 2> g = Eigen::Matrix<double, 5, 2>::Zero();
    g.topRows<2>() = timeStep * timeStep / 2 * i2;
    g.middleRows<2>(2) = timeStep * i2;
    Matrix5 q = Matrix5::Zero();
    q(4, 4) = biasVar * (1 - phi * phi);
    EXPECT_LT((propagated.mean() - (f * x.mean() + g * (accelerometer.mean() + gravity))).norm(), 1e-12);
    EXPECT_LT(
        (propagated.covarianceLower()
         - (f * p0 * f.transpose() + g * accelerometer.covarianceLower() * g.transpose() + q))
            .norm(),
        1e-12
    );
}

// About a sure mean m, the propagation is the zero-mean model's on x - m, moved back by m, under each method.
TYPED_TEST(ModelMethodTest, OrnsteinUhlenbeckAboutASureMeanIsTheZeroMeanOneShifted)
{
    auto const x = makeDrift();
    Eigen::Vector2d const m{-2.0, 3.0};
    auto const shifted = GaussianParams<DriftState>{DriftState{}, x.mean() - m, x.covarianceLower()};
    auto const zeroMean = OrnsteinUhlenbeck<Drift>{TimeConstant{driftTau}, StationaryVariance{driftVar}};

    auto const propagated = Emrys::propagate(TypeParam{}, x, driftAboutOffset(), timeStep, Emrys::sure<DriftOffset>(m));
    auto const expected = Emrys::propagate(TypeParam{}, shifted, zeroMean, timeStep);

    EXPECT_LT((propagated.mean() - (expected.mean() + m)).norm(), 1e-12);
    EXPECT_LT((propagated.covarianceLower() - expected.covarianceLower()).norm(), 1e-12);
    EXPECT_GT((propagated.mean() - x.mean()).norm(), 0.1);
    EXPECT_EQ(driftAboutOffset().timeConstant(), driftTau);
    EXPECT_EQ(driftAboutOffset().variance(), driftVar);
}

// About a mean that a Constant block of the state holds, the joint propagation is the closed form:
// x' = phi x + (1 - phi) m, P_xm' = phi P_xm + (1 - phi) P_mm, P_mm' = P_mm, and
// P_xx' = phi^2 P_xx + phi (1 - phi) (P_xm + P_mx) + (1 - phi)^2 P_mm + sigma^2 (1 - phi^2).
TYPED_TEST(ModelMethodTest, OrnsteinUhlenbeckAboutABlockOfTheStateIsTheClosedForm)
{
    using Joint = Composite<Drift, DriftOffset>;
    using Matrix4 = Eigen::Matrix4d;
    Matrix4 a;
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            a(i, j) = 0.2 * std::sin(1.0 + 2.0 * i + 5.0 * j);
        }
    }
    Matrix4 const p = a * a.transpose() + 0.2 * Matrix4::Identity();
    auto const x = GaussianParams<Joint>{Joint{}, Eigen::Vector4d{1.5, -0.4, -2.0, 3.0}, p};
    auto const model = blockwise(driftAboutOffset(), Constant<DriftOffset>{});

    auto const propagated = Emrys::propagate(TypeParam{}, x, model, timeStep);

    double const phi = std::exp(-timeStep / driftTau);
    Eigen::Matrix2d const i2 = Eigen::Matrix2d::Identity();
    Eigen::Matrix2d const pxx = p.topLeftCorner<2, 2>();
    Eigen::Matrix2d const pxm = p.topRightCorner<2, 2>();
    Eigen::Matrix2d const pmm = p.bottomRightCorner<2, 2>();
    Matrix4 expected;
    expected.topLeftCorner<2, 2>() = phi * phi * pxx + phi * (1 - phi) * (pxm + pxm.transpose())
                                   + (1 - phi) * (1 - phi) * pmm + driftVar * (1 - phi * phi) * i2;
    expected.topRightCorner<2, 2>() = phi * pxm + (1 - phi) * pmm;
    expected.bottomLeftCorner<2, 2>() = expected.topRightCorner<2, 2>().transpose();
    expected.bottomRightCorner<2, 2>() = pmm;
    Matrix4 const cov = propagated.covarianceLower().template selfadjointView<Eigen::Lower>();
    Eigen::Vector4d const mean = propagated.mean();
    EXPECT_LT((mean.head<2>() - (phi * x.mean().head<2>() + (1 - phi) * x.mean().tail<2>())).norm(), 1e-12);
    EXPECT_LT((mean.tail<2>() - x.mean().tail<2>()).norm(), 1e-12);
    EXPECT_LT((cov - expected).norm(), 1e-12);
}

// About an uncertain mean, an input of the call, the mean's variance S reaches the block by (1 - phi)^2:
// P' = phi^2 P + (1 - phi)^2 S + sigma^2 (1 - phi^2).
TYPED_TEST(ModelMethodTest, OrnsteinUhlenbeckAboutAnUncertainInputTakesItsVariance)
{
    auto const x = makeDrift();
    auto const offset =
        GaussianParams<DriftOffset>{Eigen::Vector2d{-2.0, 3.0}, Eigen::Matrix2d{{0.8, -0.2}, {-0.2, 0.6}}};

    auto const propagated = Emrys::propagate(TypeParam{}, x, driftAboutOffset(), timeStep, offset);

    double const phi = std::exp(-timeStep / driftTau);
    Eigen::Matrix2d const expected =
        phi * phi * Eigen::Matrix2d{x.covarianceLower().template selfadjointView<Eigen::Lower>()}
        + (1 - phi) * (1 - phi) * Eigen::Matrix2d{offset.covarianceLower().template selfadjointView<Eigen::Lower>()}
        + driftVar * (1 - phi * phi) * Eigen::Matrix2d::Identity();
    Eigen::Matrix2d const cov = propagated.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((propagated.mean() - (phi * x.mean() + (1 - phi) * offset.mean())).norm(), 1e-12);
    EXPECT_LT((cov - expected).norm(), 1e-12);
}

// Placed on the sensor, the model reads its mean from the state outside the block it is placed on
// ([model-placement]), and propagates as the model written with the drift's whole path, under each method.
TYPED_TEST(ModelMethodTest, OrnsteinUhlenbeckPlacedOnABlockReadsItsMeanOutsideIt)
{
    using Rig = Composite<Sensor, DriftOffset>;
    Eigen::Matrix4d a;
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            a(i, j) = 0.2 * std::cos(1.0 + 3.0 * i + 2.0 * j);
        }
    }
    auto const x = GaussianParams<Rig>{
        Rig{},
        Eigen::Vector4d{1.5, -0.4, -2.0, 3.0},
        Eigen::Matrix4d{a * a.transpose() + 0.2 * Eigen::Matrix4d::Identity()}
    };
    auto const placed = blockwise(on<Sensor>(driftAboutOffset()), Constant<DriftOffset>{});
    auto const whole = blockwise(
        OrnsteinUhlenbeck<TagPath<Sensor, Drift>, RevertingTo<DriftOffset>>{
            TimeConstant{driftTau},
            StationaryVariance{driftVar}
        },
        Constant<DriftOffset>{}
    );

    auto const propagated = Emrys::propagate(TypeParam{}, x, placed, timeStep);
    auto const expected = Emrys::propagate(TypeParam{}, x, whole, timeStep);

    EXPECT_LT((propagated.mean() - expected.mean()).norm(), 1e-12);
    EXPECT_LT((propagated.covarianceLower() - expected.covarianceLower()).norm(), 1e-12);
    double const phi = std::exp(-timeStep / driftTau);
    Eigen::Vector4d const mean = propagated.mean();
    EXPECT_LT((mean.head<2>() - (phi * x.mean().head<2>() + (1 - phi) * x.mean().tail<2>())).norm(), 1e-12);
}
