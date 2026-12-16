// What carries a covariance when an update moves its mean ([covariance-carries]; Spaces/Reset.h,
// Models/Condition.h): carries::local(), carries::reset(), and carries::parent() as an argument of observe(), on a pose
// with landmarks seen from the body. Expected values are the two published invariant filters written out in plain
// Eigen: the left-invariant one in the pose's local-frame differences with no carry, and the right-invariant one in
// parent-frame differences with no carry there, its covariance then brought to local-frame differences by the adjoint
// at the posterior mean. Also a prediction on the pose, whose Jacobian under a twist in the local frame is the adjoint
// of the twist's step at every estimate. A sigma-point method spreads its points from the space's differences, checked
// on the pose in the parent frame against a cubature filter written out in parent-frame differences, and under Iterated
// carries once over the whole step.

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/GroupModels.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include <Eigen/Geometry>

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::PoseGroup;
using Emrys::UnitQuaternion;

namespace carries = Emrys::carries;
namespace methods = Emrys::methods;

namespace
{

struct Attitude : UnitQuaternion<>
{};

struct Position : Linear<3>
{};

struct Bias : Linear<3>
{};

struct Pose : PoseGroup<Attitude, Position>
{};

struct Sightings : Linear<6>
{};

struct Sighting : Linear<3>
{};

using Vector6 = Eigen::Matrix<double, 6, 1>;
using Vector7 = Eigen::Matrix<double, 7, 1>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;
using Matrix3 = Eigen::Matrix3d;

Eigen::Vector3d const landmarkA{4.0, 1.0, -2.0};
Eigen::Vector3d const landmarkB{-3.0, 5.0, 1.0};

Eigen::Matrix3d
skew(Eigen::Vector3d const & v)
{
    Eigen::Matrix3d m;
    m << 0, -v(2), v(1), v(2), 0, -v(0), -v(1), v(0), 0;
    return m;
}

Vector7
priorMean()
{
    Vector7 x;
    x << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 1.5, -2.0, 0.5;
    return x;
}

Matrix6
priorCovariance()
{
    Matrix6 a;
    a << 0.5, 0.1, 0.0, 0.2, 0.0, 0.1, 0.0, 0.4, 0.1, 0.0, 0.3, 0.0, 0.1, 0.0, 0.6, 0.1, 0.0, 0.2, 0.0, 0.2, 0.0, 1.5,
        0.2, 0.0, 0.3, 0.0, 0.1, 0.0, 1.2, 0.3, 0.0, 0.1, 0.0, 0.2, 0.0, 1.8;
    return a * a.transpose();
}

Matrix6
sightingNoise()
{
    return Vector6{0.04, 0.09, 0.02, 0.05, 0.03, 0.08}.asDiagonal();
}

// Two landmarks seen from the body, y_i = R^T (l_i - p): the form y = X^-1 b.
auto
sightings()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & x) {
            Eigen::Quaternion<T> const q{x(3), x(0), x(1), x(2)};
            Eigen::Matrix<T, 3, 1> const p = x.template tail<3>();
            Eigen::Matrix<T, 6, 1> y;
            y.template head<3>() = q.conjugate() * (landmarkA - p).eval();
            y.template tail<3>() = q.conjugate() * (landmarkB - p).eval();
            return y;
        },
        Emrys::outputSpace(Sightings{}),
        Emrys::additiveNoise(sightingNoise())
    );
}

Vector6
observed()
{
    // The sightings from a pose well away from the prior mean, so that the step is large.
    Vector7 const truth = Emrys::plus<Pose>(priorMean(), Vector6{0.5, -0.4, 0.6, 1.0, 0.8, -1.2});
    Eigen::Quaterniond const q{truth(3), truth(0), truth(1), truth(2)};
    Vector6 z;
    z << q.conjugate() * (landmarkA - truth.tail<3>()), q.conjugate() * (landmarkB - truth.tail<3>());
    return z;
}

// The update in the pose's local-frame differences, by hand: the gain, the step, and the covariance before any carry.
struct BodyUpdate
{
    Vector6 step;
    Matrix6 cov;
};

BodyUpdate
bodyUpdate()
{
    Vector7 const x = priorMean();
    Eigen::Quaterniond const q{x(3), x(0), x(1), x(2)};
    Vector6 predicted;
    predicted << q.conjugate() * (landmarkA - x.tail<3>()), q.conjugate() * (landmarkB - x.tail<3>());
    // y = Exp(-phi) R^T (l - p) - rho, so H = [y^, -I]: it depends on the estimate only through y.
    Matrix6 h;
    h << skew(predicted.head<3>()), -Eigen::Matrix3d::Identity(), skew(predicted.tail<3>()),
        -Eigen::Matrix3d::Identity();
    Matrix6 const p = priorCovariance();
    Matrix6 const s = h * p * h.transpose() + sightingNoise();
    Matrix6 const k = p * h.transpose() * s.inverse();
    return {k * (observed() - predicted), p - k * s * k.transpose()};
}

TEST(Carries, NoCarryIsTheLeftInvariantUpdate)
{
    auto const prior = GaussianParams<Pose>{priorMean(), priorCovariance()};
    auto const updated =
        Emrys::update(prior, Emrys::observe(methods::linearized(), sightings(), observed(), carries::local()));
    ASSERT_TRUE(updated.has_value());
    auto const expected = bodyUpdate();
    auto const & posterior = updated->branches[0].posterior;
    Matrix6 const cov = Matrix6{posterior.covarianceLower().selfadjointView<Eigen::Lower>()};
    EXPECT_LT(Emrys::minus<Pose>(posterior.mean(), Emrys::plus<Pose>(priorMean(), expected.step)).norm(), 1e-12);
    EXPECT_LT((cov - expected.cov).norm(), 1e-11);
}

TEST(Carries, ResetIsTheRightJacobianOfTheStep)
{
    auto const prior = GaussianParams<Pose>{priorMean(), priorCovariance()};
    // The default, and named.
    auto const byDefault = Emrys::update(prior, Emrys::observe(methods::linearized(), sightings(), observed()));
    auto const named =
        Emrys::update(prior, Emrys::observe(methods::linearized(), sightings(), observed(), carries::reset()));
    ASSERT_TRUE(byDefault.has_value() && named.has_value());
    auto const expected = bodyUpdate();
    Matrix6 const g = Emrys::rightJacobian<Pose>(expected.step);
    Matrix6 const cov{byDefault->branches[0].posterior.covarianceLower().selfadjointView<Eigen::Lower>()};
    EXPECT_LT((cov - g * expected.cov * g.transpose()).norm(), 1e-11);
    EXPECT_EQ(named->branches[0].posterior.covarianceLower(), byDefault->branches[0].posterior.covarianceLower());
}

TEST(Carries, AdjointCarryIsTheRightInvariantUpdate)
{
    // The right-invariant filter, in parent-frame differences X = Exp(zeta) X_hat, with no carry there.
    Vector7 const x = priorMean();
    Eigen::Quaterniond const q{x(3), x(0), x(1), x(2)};
    Eigen::Matrix3d const turnBack = q.toRotationMatrix().transpose();
    Matrix6 const ad = Emrys::adjoint<Pose>(x);
    Matrix6 const worldCov = ad * priorCovariance() * ad.transpose();
    Vector6 predicted;
    predicted << q.conjugate() * (landmarkA - x.tail<3>()), q.conjugate() * (landmarkB - x.tail<3>());
    // y = R^T Exp(-phi) (l - p - phi x p - rho), so H = R^T [l^, -I]: the estimate enters by a rotation alone.
    Matrix6 h;
    h << turnBack * skew(landmarkA), -turnBack, turnBack * skew(landmarkB), -turnBack;
    Matrix6 const s = h * worldCov * h.transpose() + sightingNoise();
    Matrix6 const k = worldCov * h.transpose() * s.inverse();
    Vector6 const zeta = k * (observed() - predicted);
    Vector7 const mean = Emrys::compose<Pose>(Emrys::exp<Pose>(zeta), x);
    Matrix6 const worldPosterior = worldCov - k * s * k.transpose();
    // Brought to local-frame differences at the posterior mean.
    Matrix6 const back = Emrys::adjoint<Pose>(mean).inverse();
    Matrix6 const expected = back * worldPosterior * back.transpose();

    auto const prior = GaussianParams<Pose>{priorMean(), priorCovariance()};
    auto const updated =
        Emrys::update(prior, Emrys::observe(methods::linearized(), sightings(), observed(), carries::parent()));
    ASSERT_TRUE(updated.has_value());
    auto const & posterior = updated->branches[0].posterior;
    Matrix6 const cov = Matrix6{posterior.covarianceLower().selfadjointView<Eigen::Lower>()};
    EXPECT_LT(Emrys::minus<Pose>(posterior.mean(), mean).norm(), 1e-11);
    EXPECT_LT((cov - expected).norm(), 1e-10);
    // The three carries differ at this step.
    EXPECT_GT((cov - bodyUpdate().cov).norm(), 1e-3);
}

TEST(Carries, BiasBesideTheGroupIsCarriedUnchanged)
{
    // A Composite of the pose and a bias carries block by block, and a Linear block's adjoint is the identity.
    using State = Composite<Pose, Bias>;
    Eigen::Matrix<double, 10, 1> x;
    x << priorMean(), 0.1, 0.2, 0.3;
    Eigen::Matrix<double, 9, 1> d;
    d << 0.5, -0.4, 0.6, 1.0, 0.8, -1.2, 0.3, 0.2, 0.1;
    Eigen::Matrix<double, 9, 9> a = Eigen::Matrix<double, 9, 9>::Identity();
    a.topRightCorner<6, 3>().setConstant(0.2);
    Eigen::Matrix<double, 9, 9> const p = a * a.transpose();
    Eigen::Matrix<double, 9, 9> carried = p;
    Emrys::carryCovariance(carries::parent(), State{}, x, d, carried);
    Eigen::Matrix<double, 9, 9> g = Eigen::Matrix<double, 9, 9>::Identity();
    g.topLeftCorner<6, 6>() = Emrys::adjoint<Pose>(Emrys::exp<Pose>((-d.head<6>()).eval()));
    EXPECT_LT((carried - g * p * g.transpose()).norm(), 1e-12);
    Eigen::Matrix<double, 9, 9> kept = p;
    Emrys::carryCovariance(carries::local(), State{}, x, d, kept);
    EXPECT_EQ(kept, p);
}

TEST(Carries, TwistPredictionHasTheAdjointAsItsJacobian)
{
    // X' = X Exp(u dt): group-affine, so the Jacobian in local-frame differences is Ad(Exp(-u dt)) at every X.
    Vector6 const twist{0.3, -0.2, 0.5, 1.0, 0.5, -0.4};
    Matrix6 const noise = Vector6{0.01, 0.01, 0.02, 0.05, 0.05, 0.03}.asDiagonal();
    auto const motion = Emrys::processModel(
        [twist]<typename T>(auto const & x, double dt) {
            Eigen::Matrix<T, 7, 1> const value = x;
            Eigen::Matrix<T, 6, 1> const step = (dt * twist).template cast<T>();
            return Emrys::plus<Pose>(value, step);
        },
        Emrys::additiveNoise(noise)
    );
    double const dt = 0.5;
    Matrix6 const f = Emrys::adjoint<Pose>(Emrys::exp<Pose>((-dt * twist).eval()));
    for (auto const & method : {0, 1})
    {
        auto const prior = GaussianParams<Pose>{priorMean(), priorCovariance()};
        auto const predicted = method == 0
                                 ? Emrys::propagate(prior, Emrys::fixedStep(motion, dt, methods::linearized()))
                                 : Emrys::propagate(prior, Emrys::fixedStep(motion, dt, methods::unscented()));
        Matrix6 const cov = Matrix6{predicted.covarianceLower().selfadjointView<Eigen::Lower>()};
        // Exactly linear in the differences, so the sigma points give the linearized result.
        EXPECT_LT((cov - (f * priorCovariance() * f.transpose() + noise)).norm(), method == 0 ? 1e-12 : 1e-9);
        EXPECT_LT(
            Emrys::minus<Pose>(predicted.mean(), Emrys::plus<Pose>(priorMean(), (dt * twist).eval())).norm(),
            1e-12
        );
    }
}

// The sightings at one pose, in plain doubles.
Vector6
sightingsAt(Vector7 const & x)
{
    Eigen::Quaterniond const q{x(3), x(0), x(1), x(2)};
    Vector6 y;
    y << q.conjugate() * (landmarkA - x.tail<3>()), q.conjugate() * (landmarkB - x.tail<3>());
    return y;
}

// The same pose with its differences in the parent frame, X = Exp(zeta) X_hat.
struct WorldAttitude : UnitQuaternion<Emrys::frames::Parent>
{};

struct WorldPose : PoseGroup<WorldAttitude, Position, Emrys::frames::Parent>
{};

// A sigma-point method spreads its points from the space's differences: on a pose in the parent frame, a cubature
// filter with its differences on the left, written out here, whose covariance carries::parent(), the identity there,
// keeps. The same measurement on the pose in the local frame spreads there, and is another filter.
TEST(Carries, SigmaPointsSpreadInTheSpacesFrame)
{
    // 12 points at Exp(+-sqrt(6) L_j) X_hat with L the Cholesky factor of the covariance in parent-frame differences.
    Vector7 const x = priorMean();
    Matrix6 const ad = Emrys::adjoint<Pose>(x);
    Matrix6 const worldCov = ad * priorCovariance() * ad.transpose();
    Matrix6 const lower = worldCov.llt().matrixL();
    Eigen::Matrix<double, 6, 12> offsets;
    Eigen::Matrix<double, 6, 12> outputs;
    for (int j = 0; j < 6; ++j)
    {
        offsets.col(2 * j) = std::sqrt(6.0) * lower.col(j);
        offsets.col(2 * j + 1) = -offsets.col(2 * j);
    }
    for (int k = 0; k < 12; ++k)
    {
        outputs.col(k) = sightingsAt(Emrys::compose<Pose>(Emrys::exp<Pose>(offsets.col(k).eval()), x));
    }
    Vector6 const predicted = outputs.rowwise().mean();
    Eigen::Matrix<double, 6, 12> const deviations = outputs.colwise() - predicted;
    Matrix6 const s = deviations * deviations.transpose() / 12.0 + sightingNoise();
    Matrix6 const cross = offsets * deviations.transpose() / 12.0;
    Matrix6 const k = cross * s.inverse();
    Vector6 const zeta = k * (observed() - predicted);
    Vector7 const mean = Emrys::compose<Pose>(Emrys::exp<Pose>(zeta), x);
    Matrix6 const expected = worldCov - k * s * k.transpose();

    auto const world = GaussianParams<WorldPose>{x, worldCov};
    auto const updated =
        Emrys::update(world, Emrys::observe(methods::cubature(), sightings(), observed(), carries::parent()));
    ASSERT_TRUE(updated.has_value());
    auto const & posterior = updated->branches[0].posterior;
    Matrix6 const cov = Matrix6{posterior.covarianceLower().selfadjointView<Eigen::Lower>()};
    EXPECT_LT(Emrys::minus<WorldPose>(posterior.mean(), mean).norm(), 1e-10);
    EXPECT_LT((cov - expected).norm(), 1e-9);

    auto const body = Emrys::update(
        GaussianParams<Pose>{x, priorCovariance()},
        Emrys::observe(methods::cubature(), sightings(), observed(), carries::parent())
    );
    ASSERT_TRUE(body.has_value());
    EXPECT_GT(Emrys::minus<Pose>(body->branches[0].posterior.mean(), mean).norm(), 1e-3);
}

// The carry moves the covariance and not the mean: the points are spread from the space's differences whatever the
// carry, and the step is taken at the prior mean.
TEST(Carries, TheCarryMovesTheCovarianceAndNotTheMean)
{
    auto const prior = GaussianParams<Pose>{priorMean(), priorCovariance()};
    auto const by = [&](auto carry) {
        return Emrys::update(prior, Emrys::observe(methods::cubature(), sightings(), observed(), carry));
    };
    auto const local = by(carries::local());
    auto const parent = by(carries::parent());
    auto const reset = by(carries::reset());
    ASSERT_TRUE(local.has_value() && parent.has_value() && reset.has_value());
    auto const & a = local->branches[0].posterior;
    auto const & b = parent->branches[0].posterior;
    auto const & c = reset->branches[0].posterior;
    EXPECT_EQ(a.mean(), b.mean());
    EXPECT_EQ(a.mean(), c.mean());
    EXPECT_GT((Matrix6{a.covarianceLower()} - Matrix6{b.covarianceLower()}).norm(), 1e-3);
    EXPECT_GT((Matrix6{a.covarianceLower()} - Matrix6{c.covarianceLower()}).norm(), 1e-3);
}

// A sigma-point method takes the reset where the call names no carry, and Linearized the carry of a model's form.
TEST(Carries, ASigmaPointMethodDefaultsToTheReset)
{
    auto const prior = GaussianParams<Pose>{priorMean(), priorCovariance()};
    auto const seen = Emrys::observedInLocal<Pose>(
        landmarkA,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Sighting{}),
        Emrys::additiveNoise(Matrix3{sightingNoise().topLeftCorner<3, 3>()})
    );
    Eigen::Vector3d const z = observed().head<3>();
    static_assert(std::is_same_v<decltype(Emrys::observe(methods::linearized(), seen, z))::CarryType, carries::Parent>);
    static_assert(std::is_same_v<
                  decltype(Emrys::observe(methods::iterated(methods::linearized()), seen, z))::CarryType,
                  carries::Parent>);
    static_assert(std::is_same_v<decltype(Emrys::observe(methods::cubature(), seen, z))::CarryType, carries::Reset>);
    static_assert(std::is_same_v<
                  decltype(Emrys::observe(methods::iterated(methods::cubature()), seen, z))::CarryType,
                  carries::Reset>);
    auto const byDefault = Emrys::update(prior, Emrys::observe(methods::cubature(), seen, z));
    auto const reset = Emrys::update(prior, Emrys::observe(methods::cubature(), seen, z, carries::reset()));
    ASSERT_TRUE(byDefault.has_value() && reset.has_value());
    EXPECT_EQ(byDefault->branches[0].posterior.covarianceLower(), reset->branches[0].posterior.covarianceLower());
}

// Iterated, a sigma-point method spreads each iterate's points from the space's differences by the posterior
// covariance moved to the iterate by the reset, brings each linearization to the prior's chart, and carries the last
// one's posterior once, over the whole step, by the update's carry. Written out here in plain Eigen on the pose in the
// parent frame under carries::local(), the adjoint there, with three linearizations, as the iteration cap and a zero
// tolerance fix them. One linearization is the update without iterating.
TEST(Carries, IteratedSigmaPointsCarryOnceOverTheWholeStep)
{
    Vector7 const x0 = priorMean();
    Matrix6 const ad = Emrys::adjoint<Pose>(x0);
    Matrix6 const p = ad * priorCovariance() * ad.transpose();
    Vector6 const z = observed();
    // The statistical linearization at x0 [+] delta, spread by spread, in the prior's chart: y ~ a d + b, with omega.
    auto const linearizeAt =
        [&](Vector6 const & delta, Matrix6 const & spread, Matrix6 & a, Vector6 & b, Matrix6 & omega) {
            Vector7 const xi = Emrys::plus<WorldPose>(x0, delta);
            Matrix6 const root = spread.llt().matrixL();
            Eigen::Matrix<double, 6, 12> offsets;
            Eigen::Matrix<double, 6, 12> outputs;
            for (int j = 0; j < 6; ++j)
            {
                offsets.col(2 * j) = std::sqrt(6.0) * root.col(j);
                offsets.col(2 * j + 1) = -offsets.col(2 * j);
            }
            for (int k = 0; k < 12; ++k)
            {
                outputs.col(k) = sightingsAt(Emrys::plus<WorldPose>(xi, offsets.col(k).eval()));
            }
            Vector6 const mean = outputs.rowwise().mean();
            Eigen::Matrix<double, 6, 12> const deviations = outputs.colwise() - mean;
            Matrix6 const outputCov = deviations * deviations.transpose() / 12.0;
            Matrix6 const cross = offsets * deviations.transpose() / 12.0;
            Matrix6 const atIterate = cross.transpose() * spread.inverse();
            omega = outputCov - atIterate * spread * atIterate.transpose();
            a = atIterate * Emrys::resetJacobian(WorldPose{}, x0, delta);
            b = mean - a * delta;
        };
    Vector6 delta = Vector6::Zero();
    Matrix6 spread = p;
    Matrix6 posterior = p;
    Matrix6 a;
    Vector6 b;
    Matrix6 omega;
    for (int i = 0; i < 3; ++i)
    {
        linearizeAt(delta, spread, a, b, omega);
        Matrix6 const s = a * p * a.transpose() + omega + sightingNoise();
        Matrix6 const gain = p * a.transpose() * s.inverse();
        delta = gain * (z - b);
        posterior = p - gain * s * gain.transpose();
        Matrix6 const reset = Emrys::resetJacobian(WorldPose{}, x0, delta);
        spread = reset * posterior * reset.transpose();
    }
    Vector7 const mean = Emrys::plus<WorldPose>(x0, delta);
    Matrix6 const g = Emrys::adjoint<Pose>(Emrys::exp<Pose>(delta));
    Matrix6 const expected = g * posterior * g.transpose();

    auto const prior = GaussianParams<WorldPose>{x0, p};
    auto const iterated = [&](std::size_t linearizations) {
        return Emrys::update(
            prior,
            Emrys::observe(
                methods::iterated(methods::cubature(), {.tolerance = 0.0, .maxIterations = linearizations}),
                sightings(),
                z,
                carries::local()
            )
        );
    };
    auto const updated = iterated(3);
    ASSERT_TRUE(updated.has_value());
    auto const & result = updated->branches[0].posterior;
    EXPECT_EQ(updated->branches[0].iterations, 3U);
    Matrix6 const cov = Matrix6{result.covarianceLower().selfadjointView<Eigen::Lower>()};
    EXPECT_LT(Emrys::minus<WorldPose>(result.mean(), mean).norm(), 1e-10);
    EXPECT_LT((cov - expected).norm(), 1e-9);

    auto const once = iterated(1);
    auto const plain = Emrys::update(prior, Emrys::observe(methods::cubature(), sightings(), z, carries::local()));
    ASSERT_TRUE(once.has_value() && plain.has_value());
    auto const & first = once->branches[0].posterior;
    auto const & direct = plain->branches[0].posterior;
    EXPECT_LT(Emrys::minus<WorldPose>(first.mean(), direct.mean()).norm(), 1e-12);
    EXPECT_LT((Matrix6{first.covarianceLower()} - Matrix6{direct.covarianceLower()}).norm(), 1e-12);
}

// A transform that factors out affine() coordinates spreads the rest from the space's differences, here in the parent
// frame. Sightings with a bias of their own, declared affine and independent of the pose, are the sightings of the
// pose alone with the bias's covariance added to their noise.
struct SightingBias : Linear<6>
{};

struct BiasedPose : Composite<WorldPose, SightingBias>
{};

TEST(Carries, AParentFrameSpreadFactorsOutAnAffineBlock)
{
    Matrix6 const biasCov = 0.05 * Matrix6::Identity();
    auto const biased = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            Eigen::Matrix<T, 7, 1> const pose = Emrys::block<WorldPose>(inSpace, x);
            Eigen::Quaternion<T> const q{pose(3), pose(0), pose(1), pose(2)};
            Eigen::Matrix<T, 3, 1> const p = pose.template tail<3>();
            Eigen::Matrix<T, 6, 1> y;
            y.template head<3>() = q.conjugate() * (landmarkA - p).eval();
            y.template tail<3>() = q.conjugate() * (landmarkB - p).eval();
            return (y + Emrys::block<SightingBias>(inSpace, x)).eval();
        },
        Emrys::reads(Emrys::path<WorldPose>, Emrys::path<SightingBias>),
        Emrys::affine(Emrys::path<SightingBias>),
        Emrys::outputSpace(Sightings{}),
        Emrys::additiveNoise(sightingNoise())
    );
    auto const alone = Emrys::measurementModel(
        []<typename T>(auto const & x) {
            Eigen::Quaternion<T> const q{x(3), x(0), x(1), x(2)};
            Eigen::Matrix<T, 3, 1> const p = x.template tail<3>();
            Eigen::Matrix<T, 6, 1> y;
            y.template head<3>() = q.conjugate() * (landmarkA - p).eval();
            y.template tail<3>() = q.conjugate() * (landmarkB - p).eval();
            return y;
        },
        Emrys::outputSpace(Sightings{}),
        Emrys::additiveNoise((sightingNoise() + biasCov).eval())
    );
    Eigen::Matrix<double, 13, 1> mean;
    mean << priorMean(), Vector6::Zero();
    Eigen::Matrix<double, 12, 12> cov = Eigen::Matrix<double, 12, 12>::Zero();
    cov.topLeftCorner<6, 6>() = priorCovariance();
    cov.bottomRightCorner<6, 6>() = biasCov;
    auto const joint = Emrys::update(
        GaussianParams<BiasedPose>{mean, cov},
        Emrys::observe(methods::cubature(), biased, observed(), carries::parent())
    );
    auto const single = Emrys::update(
        GaussianParams<WorldPose>{priorMean(), priorCovariance()},
        Emrys::observe(methods::cubature(), alone, observed(), carries::parent())
    );
    ASSERT_TRUE(joint.has_value() && single.has_value());
    auto const & posterior = joint->branches[0].posterior;
    auto const & expected = single->branches[0].posterior;
    Vector7 const poseMean = posterior.mean().head<7>();
    Matrix6 const poseCov = Eigen::Matrix<double, 12, 12>{posterior.covarianceLower().selfadjointView<Eigen::Lower>()}
                                .topLeftCorner<6, 6>();
    EXPECT_LT(Emrys::minus<WorldPose>(poseMean, expected.mean()).norm(), 1e-10);
    EXPECT_LT((poseCov - Matrix6{expected.covarianceLower().selfadjointView<Eigen::Lower>()}).norm(), 1e-9);
}

// A prediction spreads from the space's differences too: the same motion on the pose in either frame, from the same
// distribution, gives two square roots of one covariance, which agree to the function's curvature and no further.
// The noise is given in the local frame on both, and turned into the parent frame at the step's mean.
TEST(Carries, PredictionSpreadsInTheSpacesFrame)
{
    // A motion that is not group-affine, so that the frame of the spread shows: the position drifts by a function of
    // the attitude.
    auto const motion = [](auto noise) {
        return Emrys::processModel(
            []<typename T>(auto const & x, double dt) {
                Eigen::Matrix<T, 7, 1> y = x;
                y(4) += T(dt) * x(0) * x(1);
                y(5) += T(dt) * Eigen::numext::sin(x(2));
                return y;
            },
            Emrys::additiveNoise(Emrys::localFrame(noise))
        );
    };
    Matrix6 const noise = 0.01 * Matrix6::Identity();
    Vector7 const x = priorMean();
    Matrix6 const ad = Emrys::adjoint<Pose>(x);
    auto const body = Emrys::propagate(
        GaussianParams<Pose>{x, priorCovariance()},
        Emrys::fixedStep(motion(noise), 0.5, methods::cubature())
    );
    auto const world = Emrys::propagate(
        GaussianParams<WorldPose>{x, (ad * priorCovariance() * ad.transpose()).eval()},
        Emrys::fixedStep(motion(noise), 0.5, methods::cubature())
    );
    Matrix6 const bodyCov = Matrix6{body.covarianceLower().selfadjointView<Eigen::Lower>()};
    Matrix6 const back = Emrys::adjoint<Pose>(world.mean()).inverse();
    Matrix6 const worldCov = back * Matrix6{world.covarianceLower().selfadjointView<Eigen::Lower>()} * back.transpose();
    EXPECT_LT((bodyCov - worldCov).norm(), 0.5);
    EXPECT_GT((bodyCov - worldCov).norm(), 1e-6);
    EXPECT_TRUE((Eigen::SelfAdjointEigenSolver<Matrix6>{worldCov}.eigenvalues().array() > 0).all());
}

}  // namespace
