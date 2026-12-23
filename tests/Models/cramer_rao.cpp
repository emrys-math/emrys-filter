// PosteriorCramerRaoBound of Models/CramerRao.h: the information recursion of Tichavsky,
// Muravchik, and Nehorai (1998), Proposition 1, and its tangent-space form of Chahbazian et al.
// (2024). For an affine model it is the Kalman filter's covariance; for one truth measured without
// noise it is an extended Kalman filter's covariance with the filter on the truth, on a Linear state
// and on one with a unit quaternion; over several truths it averages the Jacobian products before
// it inverts, as the paper's expectations do; a fixed-step model steps it as its model does; through
// a singular Q an affine model takes the covariance form of Bergman (1999), Theorem 4.6, and is the
// Kalman filter's covariance again, and a nonlinear one whose noiseless blocks are affine is the bound of
// the whole trajectory's information; and a singular Q on a block reached nonlinearly, a singular R, or a
// singular prior is refused. The evidence for decisions.md [cramer-rao-bound].

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/CramerRao.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include "../unequal_dimensions.h"

#include <gtest/gtest.h>

#include <array>

using Emrys::additiveNoise;
using Emrys::affine;
using Emrys::block;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::Constant;
using Emrys::ConstantVelocity;
using Emrys::FixedStepModel;
using Emrys::GaussianError;
using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::on;
using Emrys::path;
using Emrys::PosteriorCramerRaoBound;
using Emrys::reads;
using Emrys::ScalarOf;

namespace methods = Emrys::methods;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

using State = Composite<Position, Velocity>;

// A sensor's constant bias.
struct Bias : Linear<2>
{};

using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

GaussianParams<State>
makeInitial(Vector4 const & mean)
{
    auto const variances = Vector4{4.0, 4.0, 1.0, 1.0};
    return {State{}, mean, Matrix4{variances.asDiagonal()}};
}

auto
makeModel()
{
    return ConstantVelocity<Position, Velocity>{0.1};
}

Eigen::Matrix2d const fixNoise{{1.0, 0.2}, {0.2, 0.8}};

// A position fix, z = p + v.
auto
makeFixModel()
{
    return measurementModel(
        affine(on<Position>(Eigen::Matrix2d::Identity())),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), fixNoise})
    );
}

auto
makeFix(Eigen::Vector2d const & z)
{
    return observe(methods::linearized(), makeFixModel(), z);
}

constexpr double rangeVariance = 0.25;

// The range model at the anchor, h(p) = |p - a|, with variance rangeVariance.
template <typename P = Position>
auto
makeRangeModel(Eigen::Vector2d const & anchor)
{
    return measurementModel(
        [anchor]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            Eigen::Matrix<T, 2, 1> const offset = block<P>(inSpace, x) - anchor.cast<T>();
            return Eigen::Matrix<T, 1, 1>{Eigen::numext::sqrt(T(offset.squaredNorm()))};
        },
        reads(path<P>),
        additiveNoise(
            GaussianParams<Linear<1>>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{rangeVariance}}
        )
    );
}

// The range from the anchor, z = |p - a| + v.
auto
makeRange(Eigen::Vector2d const & anchor, double z)
{
    return observe(methods::linearized(), makeRangeModel(anchor), Eigen::Matrix<double, 1, 1>{z});
}

// The range from anchor to the position of truth, noise-free.
double
rangeOf(Eigen::Vector2d const & anchor, Vector4 const & truth)
{
    return (truth.head<2>() - anchor).norm();
}

// A position that slows as its cube, p' = p - c dt p^3 per coordinate, with white noise of density
// q on it: a model whose Jacobian, I - 3 c dt diag(p^2), depends on the state.
struct Cubic : Linear<2>
{};

using CubicState = Composite<Cubic>;

auto
cubicDrag(double rate, double density)
{
    return Emrys::processModel(
        [rate]<typename T>(auto const &, auto const &, auto const & x, auto dt) {
            Eigen::Matrix<T, 2, 1> y = x;
            for (Eigen::Index i = 0; i < 2; ++i)
            {
                T const value = x(i);
                y(i) -= T(rate * dt) * value * value * value;
            }
            return y;
        },
        reads(path<Cubic>),
        Emrys::writes(path<Cubic>),
        Emrys::continuousNoise(Emrys::on<Cubic>(density))
    );
}

// Random-walk attitude noise on the rotation vector of the quaternion at Path, which doesn't move.
template <typename Path>
auto
attitudeWalk(double spectralDensity)
{
    return Emrys::processModel(
        [](auto const &, auto const &, auto const & x, auto) {
            return x;
        },
        Emrys::reads(Emrys::path<Path>),
        Emrys::writes(Emrys::path<Path>),
        Emrys::continuousNoise(Emrys::on<Path>(spectralDensity))
    );
}

// The bound's covariance, which the tests expect to exist.
template <typename Bound>
auto
boundCovariance(Bound const & bound)
{
    using Matrix = typename Bound::MatrixType;
    auto const covariance = bound.covariance();
    EXPECT_TRUE(covariance.has_value());
    return covariance.value_or(Matrix{Matrix::Zero(bound.info().rows(), bound.info().cols())});
}

// A place that integrates a speed, which drag slows as its cube, and a constant wind that carries the place:
// the speed alone has noise, and the two noiseless blocks are affine.
struct Place : Linear<1>
{};

struct Speed : Linear<1>
{};

struct Wind : Linear<1>
{};

using Drifting = Composite<Place, Speed, Wind>;
using Vector1 = Eigen::Matrix<double, 1, 1>;
using Vector3 = Eigen::Vector3d;
using Matrix3 = Eigen::Matrix3d;

constexpr double windGain = 0.2;
constexpr double dragRate = 0.2;
constexpr double dragDensity = 0.6;

// v' = v - c dt v^3 with noise.
auto
makeDrag()
{
    return Emrys::processModel(
        []<typename T>(auto const &, auto const &, auto const & x, double dt) {
            T const speed = x(0);
            return Eigen::Matrix<T, 1, 1>{speed - T(dragRate * dt) * speed * speed * speed};
        },
        reads(path<Speed>),
        Emrys::writes(path<Speed>),
        Emrys::continuousNoise(on<Speed>(dragDensity))
    );
}

double
dragSlope(double speed, double dt)
{
    return 1.0 - 3.0 * dragRate * dt * speed * speed;
}

auto
makeDrifting()
{
    auto const integrate = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x, double dt) {
            return Eigen::Matrix<T, 1, 1>{
                block<Place>(inSpace, x)(0) + T(dt) * block<Speed>(inSpace, x)(0)
                + T(windGain) * block<Wind>(inSpace, x)(0)
            };
        },
        reads(path<Place>, path<Speed>, path<Wind>),
        Emrys::writes(path<Place>),
        affine(path<Place>, path<Speed>, path<Wind>)
    );
    return blockwise(integrate, makeDrag(), Constant<Wind>{});
}

GaussianParams<Drifting>
makeDriftingInitial()
{
    return {Drifting{}, Vector3{0.0, 0.5, -0.2}, Matrix3{Vector3{4.0, 1.0, 0.5}.asDiagonal()}};
}

// The Jacobian of makeDrifting() at the state truth.
Matrix3
driftingJacobian(Vector3 const & truth, double dt)
{
    return Matrix3{{1.0, dt, windGain}, {0.0, dragSlope(truth(1), dt), 0.0}, {0.0, 0.0, 1.0}};
}

// An input of the call, which scales how far a speed carries the place.
struct Throttle : Linear<1>
{};

// Marks, each a level.
struct Mark : Linear<1>
{};

struct Marks : Emrys::Repeated<Mark, 4>
{
    using Repeated::Repeated;
};

constexpr double markShrink = 0.9;

}  // namespace

// For an affine model and a linear measurement the Jacobians are constant, so the recursion is the
// Kalman filter's on the information matrix, which the paper notes below eq. (36): over ten steps
// of propagation and a position fix, the bound's inverse is the filter's covariance. The truths are
// not read, and the tolerance is rounding through two inversions per step.
TEST(PosteriorCramerRaoBound, IsTheKalmanCovarianceForAnAffineModel)
{
    auto const initial = makeInitial(Vector4{0.0, 0.0, 1.0, 0.5});
    auto filter = KalmanFilter{makeModel(), initial};
    auto bound = PosteriorCramerRaoBound<State>::create(initial).value();
    Vector4 const truth = initial.mean();
    for (int k = 0; k < 10; ++k)
    {
        filter.propagate(1.0);
        ASSERT_TRUE(bound.propagate(makeModel(), truth, 1.0).has_value());
        auto const fix = makeFix(Eigen::Vector2d{double(k), 0.5 * k});
        ASSERT_TRUE(filter.update(fix).value().accepted);
        ASSERT_TRUE(bound.update(truth, makeFixModel()).has_value());
        EXPECT_TRUE(boundCovariance(bound).isApprox(filter.state().covarianceLower(), 1e-10)) << "step " << k;
    }
}

// With one truth that moves without noise and range measurements equal to its true ranges, a
// Kalman filter started on the truth stays on it, since every innovation is zero, so it linearizes
// at the truth as the bound does: the bound's inverse is the filter's covariance at every step. The
// first step is also checked by hand in plain Eigen: J = (Q + F P0 F^T)^-1 + sum h^T h / r.
TEST(PosteriorCramerRaoBound, OneTruthIsAnExtendedKalmanFilterOnTheTruth)
{
    auto const model = makeModel();
    auto const initial = makeInitial(Vector4{1.0, 2.0, 1.0, 0.5});
    auto const anchors = std::array{Eigen::Vector2d{10.0, 0.0}, Eigen::Vector2d{0.0, 10.0}};
    auto filter = KalmanFilter{model, initial};
    auto bound = PosteriorCramerRaoBound<State>::create(initial).value();
    Vector4 truth = initial.mean();
    for (int k = 0; k < 8; ++k)
    {
        Vector4 const before = truth;
        truth = Emrys::propagate(State{}, truth, model, 1.0);
        filter.propagate(1.0);
        ASSERT_TRUE(bound.propagate(model, before, 1.0).has_value());
        for (auto const & anchor : anchors)
        {
            auto const range = makeRange(anchor, rangeOf(anchor, truth));
            ASSERT_TRUE(filter.update(range).value().accepted);
            ASSERT_TRUE(bound.update(truth, makeRangeModel(anchor)).has_value());
        }
        ASSERT_TRUE(filter.state().mean().isApprox(truth, 1e-12));
        EXPECT_TRUE(boundCovariance(bound).isApprox(filter.state().covarianceLower(), 1e-9)) << "step " << k;
        if (k == 0)
        {
            Matrix4 f = Matrix4::Identity();
            f.topRightCorner<2, 2>() = Eigen::Matrix2d::Identity();
            Matrix4 const propagated =
                f * initial.covarianceLower() * f.transpose()
                + Emrys::FixedStepModel{model, State{}, 1.0, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise();
            Matrix4 info = propagated.inverse();
            for (auto const & anchor : anchors)
            {
                Eigen::Matrix<double, 1, 4> h = Eigen::Matrix<double, 1, 4>::Zero();
                h.head<2>() = (truth.head<2>() - anchor).normalized().transpose();
                info += h.transpose() * h / rangeVariance;
            }
            EXPECT_TRUE(bound.info().isApprox(info, 1e-12));
        }
    }
}

// On a state with a unit quaternion the bound is in the tangent space (Chahbazian et al. 2024): with
// the attitude measured by a direction without noise, a Kalman filter started on the truth stays
// on it, and its covariance over the seven tangent coordinates is the bound's inverse.
TEST(PosteriorCramerRaoBound, IsInTheTangentSpaceOfAUnitQuaternion)
{
    namespace Pose = EmrysTest::UnequalDimensions;
    using EmrysTest::rotate;
    using Motion = Pose::Motion;
    using Orientation = Pose::Orientation;
    auto mean = Eigen::Matrix<double, 8, 1>{};
    mean << Pose::turned, 10.0, -5.0, 1.0, 0.5;
    Eigen::Matrix<double, 7, 7> cov = Eigen::Matrix<double, 7, 7>::Zero();
    cov.topLeftCorner<5, 5>() = Pose::poseCov();
    cov.bottomRightCorner<2, 2>() = 0.25 * Eigen::Matrix2d::Identity();
    auto const initial = GaussianParams<Motion>{mean, cov};
    auto const model =
        blockwise(attitudeWalk<Orientation>(0.01), ConstantVelocity<Pose::Position, Pose::Velocity>{0.1});
    auto filter = KalmanFilter{model, initial};
    auto bound = PosteriorCramerRaoBound<Motion>::create(initial).value();
    Eigen::Matrix<double, 8, 1> truth = mean;
    auto const forward = Eigen::Vector3d{1.0, 0.0, 0.0};
    auto const up = Eigen::Vector3d{0.0, 0.0, 1.0};
    for (int k = 0; k < 5; ++k)
    {
        Eigen::Matrix<double, 8, 1> const before = truth;
        truth = Emrys::propagate(Motion{}, truth, model, 1.0);
        filter.propagate(1.0);
        ASSERT_TRUE(bound.propagate(model, before, 1.0).has_value());
        for (auto const & axis : {forward, up})
        {
            Eigen::Vector3d const observed = rotate(truth.head<4>(), axis);
            auto const direction = measurementModel(
                [axis]<typename T>(auto const & inSpace, auto const &, auto const & x) {
                    return rotate(Eigen::Matrix<T, 4, 1>{block<Orientation>(inSpace, x)}, axis).eval();
                },
                reads(path<Orientation>),
                additiveNoise(
                    GaussianParams<Linear<3>>{
                        Eigen::Vector3d::Zero(),
                        Eigen::Matrix3d{0.001 * Eigen::Matrix3d::Identity()}
                    }
                )
            );
            ASSERT_TRUE(filter.update(observe(methods::linearized(), direction, observed)).value().accepted);
            ASSERT_TRUE(bound.update(truth, direction).has_value());
        }
        ASSERT_TRUE(filter.state().mean().isApprox(truth, 1e-12));
        EXPECT_TRUE(boundCovariance(bound).isApprox(filter.state().covarianceLower(), 1e-9)) << "step " << k;
    }
}

// Over several truths each expectation is the mean over the columns, taken before the recursion
// inverts, against eqs. (21) and (34) to (36) in plain Eigen: the propagation of a model whose
// Jacobian depends on the state, and the update by a range, whose Jacobian does too.
TEST(PosteriorCramerRaoBound, AveragesTheJacobianProductsOverTheTruths)
{
    auto const model = cubicDrag(0.05, 0.2);
    auto truths = Emrys::SampleSet<CubicState>(2, 3);
    truths << 1.0, -2.0, 0.5,  //
        0.0, 1.5, -1.0;
    Eigen::Matrix2d const prior{{2.0, 0.3}, {0.3, 1.0}};
    auto bound = PosteriorCramerRaoBound<CubicState>{CubicState{}, Eigen::Matrix2d{prior.inverse()}};
    double const dt = 0.5;
    ASSERT_TRUE(bound.propagate(model, truths, dt).has_value());

    Eigen::Matrix2d const q = 0.2 * dt * Eigen::Matrix2d::Identity();
    Eigen::Matrix2d const qInverse = q.inverse();
    Eigen::Matrix2d meanJacobian = Eigen::Matrix2d::Zero();
    Eigen::Matrix2d d11 = Eigen::Matrix2d::Zero();
    for (Eigen::Index i = 0; i < truths.cols(); ++i)
    {
        Eigen::Matrix2d const f =
            Eigen::Matrix2d{(1.0 - 3.0 * 0.05 * dt * truths.col(i).array().square()).matrix().asDiagonal()};
        meanJacobian += f / 3.0;
        d11 += f.transpose() * qInverse * f / 3.0;
    }
    Eigen::Matrix2d const propagated =
        qInverse - qInverse * meanJacobian * (prior.inverse() + d11).inverse() * meanJacobian.transpose() * qInverse;
    EXPECT_TRUE(bound.info().isApprox(propagated, 1e-12));

    // Each truth's range: the bound reads only the model's function and noise, so no observation is
    // needed.
    auto const anchor = Eigen::Vector2d{4.0, -3.0};
    ASSERT_TRUE(bound.update(truths, makeRangeModel<Cubic>(anchor)).has_value());
    Eigen::Matrix2d updated = propagated;
    for (Eigen::Index i = 0; i < truths.cols(); ++i)
    {
        Eigen::RowVector2d const h = (truths.col(i) - anchor).normalized().transpose();
        updated += h.transpose() * h / rangeVariance / 3.0;
    }
    EXPECT_TRUE(bound.info().isApprox(updated, 1e-12));
}

// A fixed-step model steps the bound as its model does over its step, bitwise, under a policy too;
// the bound keeps its space.
TEST(PosteriorCramerRaoBound, AFixedStepModelStepsAsItsModel)
{
    auto const model = cubicDrag(0.05, 0.2);
    auto const fixed = FixedStepModel{model, CubicState{}, 0.5};
    auto const truth = Eigen::Vector2d{1.0, -0.5};
    auto byStep = PosteriorCramerRaoBound<CubicState>{CubicState{}, Eigen::Matrix2d::Identity()};
    auto byModel = byStep;
    auto byPolicy = byStep;
    EXPECT_EQ(byStep.space(), CubicState{});
    ASSERT_TRUE(byStep.propagate(fixed, truth).has_value());
    ASSERT_TRUE(byModel.propagate(model, truth, 0.5).has_value());
    ASSERT_TRUE(byPolicy.propagate(Emrys::execution::sequential, fixed, truth).has_value());
    EXPECT_EQ(byStep.info(), byModel.info());
    EXPECT_EQ(byPolicy.info(), byModel.info());
}

// Starting from no information, a fix of the position at each step makes the velocity known
// through the dynamics: after one step the bound has no inverse, and after two it has one.
TEST(PosteriorCramerRaoBound, StartsFromNoInfo)
{
    auto bound = PosteriorCramerRaoBound<State>{State{}, Matrix4::Zero()};
    Vector4 const truth = Vector4::Zero();
    EXPECT_EQ(bound.covariance().error(), GaussianError::Singular);
    ASSERT_TRUE(bound.propagate(makeModel(), truth, 1.0).has_value());
    ASSERT_TRUE(bound.update(truth, makeFixModel()).has_value());
    EXPECT_EQ(bound.covariance().error(), GaussianError::Singular);
    ASSERT_TRUE(bound.propagate(makeModel(), truth, 1.0).has_value());
    ASSERT_TRUE(bound.update(truth, makeFixModel()).has_value());
    EXPECT_TRUE(bound.covariance().has_value());
}

// The same over step sizes and noise densities whose terms do not cancel to exact zeros: from no
// information a propagation leaves about epsilon times its terms where the information is zero,
// which covariance() takes for none, and the least information a second fix gives, about 233
// epsilon of its terms at dt = 0.01 and q = 1e-6, it takes for information.
TEST(PosteriorCramerRaoBound, TellsRoundingFromInfo)
{
    for (double const dt : {0.01, 0.3, 0.7, 1.0, 2.5, 100.0})
    {
        for (double const q : {1e-6, 0.1, 0.3, 1.7, 1e4})
        {
            auto bound = PosteriorCramerRaoBound<State>{State{}, Matrix4::Zero()};
            Vector4 const truth = Vector4::Zero();
            auto const model = ConstantVelocity<Position, Velocity>{q};
            ASSERT_TRUE(bound.propagate(model, truth, dt).has_value());
            ASSERT_TRUE(bound.update(truth, makeFixModel()).has_value());
            EXPECT_EQ(bound.covariance().error_or(GaussianError::NotPositiveDefinite), GaussianError::Singular)
                << "dt " << dt << ", q " << q;
            ASSERT_TRUE(bound.propagate(model, truth, dt).has_value());
            ASSERT_TRUE(bound.update(truth, makeFixModel()).has_value());
            EXPECT_TRUE(bound.covariance().has_value()) << "dt " << dt << ", q " << q;
        }
    }
}

// A constant bias beside a constant-velocity target, both seen in one position fix: the bias block
// has no noise, so Q is singular, and the propagation is Bergman (1999), Theorem 4.6,
// J = (F J^-1 F^T + Q)^-1, which the Kalman filter's covariance equals at every step, as for a
// positive definite Q. The first step is also checked by hand in plain Eigen.
TEST(PosteriorCramerRaoBound, IsTheKalmanCovarianceThroughASingularQ)
{
    using Biased = Composite<Position, Velocity, Bias>;
    using Vector6 = Eigen::Matrix<double, 6, 1>;
    using Matrix6 = Eigen::Matrix<double, 6, 6>;
    auto const variances = Vector6{4.0, 4.0, 1.0, 1.0, 0.5, 0.5};
    auto const initial = GaussianParams<Biased>{Biased{}, Vector6::Zero(), Matrix6{variances.asDiagonal()}};
    auto const model = blockwise(makeModel(), Constant<Bias>{});
    Matrix6 const noise = FixedStepModel{model, Biased{}, 1.0, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise();
    ASSERT_EQ(noise.bottomRows<2>(), (Eigen::Matrix<double, 2, 6>::Zero()));
    auto const fix = measurementModel(
        affine(on<Position>(Eigen::Matrix2d::Identity()), on<Bias>(Eigen::Matrix2d::Identity())),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), fixNoise})
    );
    auto filter = KalmanFilter{model, initial};
    auto bound = PosteriorCramerRaoBound<Biased>::create(initial).value();
    Vector6 const truth = initial.mean();
    for (int k = 0; k < 10; ++k)
    {
        filter.propagate(1.0);
        ASSERT_TRUE(bound.propagate(model, truth, 1.0).has_value());
        if (k == 0)
        {
            Matrix6 f = Matrix6::Identity();
            f.block<2, 2>(0, 2) = Eigen::Matrix2d::Identity();
            Matrix6 const propagated = f * initial.covarianceLower() * f.transpose() + noise;
            EXPECT_TRUE(bound.info().isApprox(propagated.inverse(), 1e-12));
        }
        auto const z = observe(methods::linearized(), fix, Eigen::Vector2d{double(k), 0.5 * k});
        ASSERT_TRUE(filter.update(z).value().accepted);
        ASSERT_TRUE(bound.update(truth, fix).has_value());
        EXPECT_TRUE(boundCovariance(bound).isApprox(filter.state().covarianceLower(), 1e-10)) << "step " << k;
    }
}

// A nonlinear block with noise beside affine ones without (Tichavsky et al. 1998, Section IV, Proposition 2):
// over several truths the bound is that of the whole trajectory's information. The reference forms that
// information in plain Eigen with no singular density: the trajectory is a linear function of the free
// variables u = (x_0, v_1, ..., v_N), x_k = T_k u, so its information over u sums the prior's, each drag step's
// mean g^T g / q with g = d(v_{k+1} - f(v_k))/du, and each fix's, and the bound of x_k is T_k I^-1 T_k^T. The truths
// need only be the points the expectations are taken over, so they move by a fixed kick rather than a draw.
TEST(PosteriorCramerRaoBound, IsTheTrajectorysBoundWithANoiselessAffineBlock)
{
    constexpr double dt = 0.5;
    constexpr double fixVariance = 0.25;
    constexpr int steps = 5;
    constexpr int stateSize = 3;
    auto const model = makeDrifting();
    auto const initial = makeDriftingInitial();
    auto const fix = measurementModel(
        affine(on<Place>(Vector1{1.0})),
        additiveNoise(GaussianParams<Linear<1>>{Vector1{0.0}, Vector1{fixVariance}})
    );
    auto truths = Emrys::SampleSet<Drifting>(stateSize, 4);
    truths << 0.0, 1.0, -2.0, 0.5,  //
        0.5, -1.2, 1.6, 0.1,        //
        -0.2, 0.4, 0.0, 0.9;
    auto bound = PosteriorCramerRaoBound<Drifting>::create(initial).value();

    Eigen::MatrixXd info = Eigen::MatrixXd::Zero(stateSize + steps, stateSize + steps);
    info.topLeftCorner<stateSize, stateSize>() = Matrix3{initial.covarianceLower()}.inverse();
    Eigen::MatrixXd state = Eigen::MatrixXd::Identity(stateSize, stateSize + steps);  // T_k
    for (int k = 0; k < steps; ++k)
    {
        ASSERT_TRUE(bound.propagate(model, truths, dt).has_value());
        Eigen::MatrixXd next = Eigen::MatrixXd::Zero(stateSize, stateSize + steps);
        next.row(0) = state.row(0) + dt * state.row(1) + windGain * state.row(2);
        next(1, stateSize + k) = 1.0;
        next.row(2) = state.row(2);
        for (Eigen::Index i = 0; i < truths.cols(); ++i)
        {
            Eigen::RowVectorXd const residual = next.row(1) - dragSlope(truths(1, i), dt) * state.row(1);
            info += residual.transpose() * residual / (dragDensity * dt) / double(truths.cols());
            Vector3 const moved = Emrys::propagate(Drifting{}, Vector3{truths.col(i)}, model, dt);
            truths.col(i) = moved + Vector3{0.0, 0.3 * double(i - 1), 0.0};
        }
        state = next;
        // The variables after this step have no information yet.
        auto const boundOf = [&] {
            int const known = stateSize + k + 1;
            Eigen::MatrixXd const covariance = info.topLeftCorner(known, known).inverse();
            return Matrix3{state.leftCols(known) * covariance * state.leftCols(known).transpose()};
        };
        EXPECT_TRUE(boundCovariance(bound).isApprox(boundOf(), 1e-10)) << "propagation " << k;
        ASSERT_TRUE(bound.update(truths, fix).has_value());
        info += state.row(0).transpose() * state.row(0) / fixVariance;
        EXPECT_TRUE(boundCovariance(bound).isApprox(boundOf(), 1e-10)) << "fix " << k;
    }
}

// Along one truth the spread of the Jacobian is zero, and a step through a singular Q is F P F^T + Q with F at the
// truth: the covariance of an extended Kalman filter linearized about the truth, wherever its own mean is, the
// parametric bound of Bergman (1999), Theorem 4.3. A fixed-step model takes the same step.
TEST(PosteriorCramerRaoBound, OneTruthThroughASingularQIsAFilterLinearizedAboutIt)
{
    constexpr double dt = 0.5;
    auto const model = makeDrifting();
    auto const initial = makeDriftingInitial();
    Vector3 const truth{3.0, -1.4, 0.7};
    auto filter = KalmanFilter{model, initial};
    auto bound = PosteriorCramerRaoBound<Drifting>::create(initial).value();
    auto fixed = bound;
    filter.propagate(dt, Emrys::linearizedAbout(truth));
    ASSERT_TRUE(bound.propagate(model, truth, dt).has_value());
    ASSERT_TRUE(fixed.propagate(Emrys::fixedStep(model, dt), truth).has_value());
    Matrix3 const f = driftingJacobian(truth, dt);
    Matrix3 expected = f * initial.covarianceLower() * f.transpose();
    expected(1, 1) += dragDensity * dt;
    EXPECT_TRUE(boundCovariance(bound).isApprox(expected, 1e-12));
    EXPECT_TRUE(boundCovariance(bound).isApprox(filter.state().covarianceLower(), 1e-12));
    EXPECT_EQ(fixed.info(), bound.info());
}

// Proposition 1's step with a small noise on the place and the wind, which makes Q invertible, is the step through
// the singular Q to within about that noise, over several truths, whose Jacobians differ.
TEST(PosteriorCramerRaoBound, TheSingularStepIsTheLimitOfTheInvertibleOne)
{
    constexpr double dt = 0.5;
    constexpr double small = 1e-7;
    auto const model = makeDrifting();
    auto truths = Emrys::SampleSet<Drifting>(3, 3);
    truths << 0.0, 1.0, -2.0,  //
        0.5, -1.2, 1.6,        //
        -0.2, 0.4, 0.0;
    auto singular = PosteriorCramerRaoBound<Drifting>::create(makeDriftingInitial()).value();
    auto invertible = singular;
    ASSERT_TRUE(singular.propagate(model, truths, dt).has_value());
    Matrix3 const noise = Vector3{small, dragDensity * dt, small}.asDiagonal();
    ASSERT_TRUE(invertible.propagate(model, truths, dt, Emrys::processNoise(noise)).has_value());
    EXPECT_LT((boundCovariance(invertible) - boundCovariance(singular)).norm(), 10.0 * small);
}

// A noiseless part affine in the state given a sure input, which it need not name in affine(): the input is one
// for every truth, so the part's Jacobian is too. Checked by hand along one truth.
TEST(PosteriorCramerRaoBound, ASureInputLeavesANoiselessBlockAffine)
{
    using Driven = Composite<Place, Speed>;
    constexpr double dt = 0.5;
    constexpr double throttle = 1.7;
    auto const carry = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x, double step) {
            return Eigen::Matrix<T, 1, 1>{
                block<Place>(inSpace, x)(0) + T(step) * block<Throttle>(inSpace, x)(0) * block<Speed>(inSpace, x)(0)
            };
        },
        reads(path<Place>, path<Speed>, path<Throttle>),
        Emrys::writes(path<Place>),
        affine(path<Place>, path<Speed>)
    );
    Eigen::Matrix2d const prior{{2.0, 0.3}, {0.3, 1.0}};
    auto bound = PosteriorCramerRaoBound<Driven>{Driven{}, Eigen::Matrix2d{prior.inverse()}};
    Eigen::Vector2d const truth{1.0, 0.8};
    ASSERT_TRUE(
        bound.propagate(blockwise(carry, makeDrag()), truth, dt, Emrys::sure<Throttle>(Vector1{throttle})).has_value()
    );
    Eigen::Matrix2d const f{{1.0, dt * throttle}, {0.0, dragSlope(truth(1), dt)}};
    Eigen::Matrix2d expected = f * prior * f.transpose();
    expected(1, 1) += dragDensity * dt;
    EXPECT_TRUE(boundCovariance(bound).isApprox(expected, 1e-12));
}

// Parts that write repetitions of a block, a list and one, keep each to its rows: marks 0 and 2 shrink without
// noise, and mark 1 slows as its cube with noise. Checked by hand along one truth, as the marks don't interact.
TEST(PosteriorCramerRaoBound, ASingularQOnSelectedRepetitions)
{
    constexpr double dt = 0.5;
    auto const quiet = Emrys::processModel(
        []<typename T>(auto const & x, double) {
            return Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, 4, 1>{T(markShrink) * x};
        },
        reads(path<Marks>[std::array{0, 2}]),
        Emrys::writes(path<Marks>[std::array{0, 2}]),
        affine(path<Marks>)
    );
    auto const slowing = Emrys::processModel(
        []<typename T>(auto const & x, double step) {
            T const level = x(0);
            return Eigen::Matrix<T, 1, 1>{level - T(dragRate * step) * level * level * level};
        },
        reads(path<Marks>[1]),
        Emrys::writes(path<Marks>[1]),
        Emrys::continuousNoise(dragDensity)
    );
    auto const variances = Vector3{4.0, 1.0, 0.5};
    auto const marks = Marks{Mark{}, 3};
    auto bound = PosteriorCramerRaoBound<Marks>{marks, Eigen::MatrixXd{variances.cwiseInverse().asDiagonal()}};
    Vector3 const truth{2.0, 0.8, -1.0};
    ASSERT_TRUE(bound.propagate(blockwise(slowing, quiet), truth, dt).has_value());
    double const slope = dragSlope(truth(1), dt);
    Vector3 const expected{
        markShrink * markShrink * variances(0),
        slope * slope * variances(1) + dragDensity * dt,
        markShrink * markShrink * variances(2)
    };
    EXPECT_TRUE(Matrix3{boundCovariance(bound)}.isApprox(Matrix3{expected.asDiagonal()}, 1e-12));
}

// Beside affine noiseless blocks, what has no exact step is still refused and leaves the bound as it was: a
// noiseless block the state reaches nonlinearly (Tichavsky et al. 1998, Section IV, eq. (79), gives only a
// limit), and a singular noise given by the call with a covariance between a block that varies and one that does
// not. From no information the inverse the step takes does not exist.
TEST(PosteriorCramerRaoBound, ASingularQOnANonlinearBlockIsRefused)
{
    constexpr double dt = 0.5;
    Vector3 const truth{1.0, 0.5, -0.3};
    auto bound = PosteriorCramerRaoBound<Drifting>::create(makeDriftingInitial()).value();
    Matrix3 const before = bound.info();
    auto const swing = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x, double step) {
            T const speed = block<Speed>(inSpace, x)(0);
            return Eigen::Matrix<T, 1, 1>{block<Place>(inSpace, x)(0) + T(step) * Eigen::numext::sin(speed)};
        },
        reads(path<Place>, path<Speed>),
        Emrys::writes(path<Place>)
    );
    EXPECT_EQ(
        bound.propagate(blockwise(swing, makeDrag(), Constant<Wind>{}), truth, dt).error(),
        GaussianError::NotPositiveDefinite
    );
    Matrix3 const crossed{{0.2, 0.1, 0.0}, {0.1, 0.3, 0.0}, {0.0, 0.0, 0.0}};
    EXPECT_EQ(
        bound.propagate(makeDrifting(), truth, dt, Emrys::processNoise(crossed)).error(),
        GaussianError::NotPositiveDefinite
    );
    EXPECT_EQ(bound.info(), before);

    auto blind = PosteriorCramerRaoBound<Drifting>{Drifting{}, Matrix3::Zero()};
    EXPECT_EQ(blind.propagate(makeDrifting(), truth, dt).error(), GaussianError::Singular);
    EXPECT_EQ(blind.info(), Matrix3::Zero());
}

// The call's processNoise() takes the place of a fixed-step model's Q as it does of any model's.
TEST(PosteriorCramerRaoBound, AFixedStepTakesTheCallsProcessNoise)
{
    constexpr double dt = 0.5;
    Vector3 const truth{1.0, 0.5, -0.3};
    Matrix3 const noise{{0.2, 0.1, 0.0}, {0.1, 0.3, 0.0}, {0.0, 0.0, 0.4}};
    auto byStep = PosteriorCramerRaoBound<Drifting>::create(makeDriftingInitial()).value();
    auto byFixed = byStep;
    ASSERT_TRUE(byStep.propagate(makeDrifting(), truth, dt, Emrys::processNoise(noise)).has_value());
    ASSERT_TRUE(byFixed.propagate(Emrys::fixedStep(makeDrifting(), dt), truth, Emrys::processNoise(noise)).has_value());
    Matrix3 const f = driftingJacobian(truth, dt);
    Matrix3 const expected = f * makeDriftingInitial().covarianceLower() * f.transpose() + noise;
    EXPECT_TRUE(boundCovariance(byStep).isApprox(expected, 1e-12));
    EXPECT_EQ(byFixed.info(), byStep.info());
}

// Through a singular Q the propagation inverts J, so it needs information in every direction: from
// none it is refused and the bound is left as it was. A model with no noise at all and the identity
// transition leaves J as it was. A model that names nothing affine has only Tichavsky et al.'s
// limit for a singular Q (Section IV, eq. (79)) and is refused. A transition that loses a direction
// with no noise in it leaves no information to invert.
TEST(PosteriorCramerRaoBound, ASingularQNeedsInformationAndAnAffineModel)
{
    Vector4 const truth = Vector4::Zero();
    auto const noiseless = blockwise(Constant<Position>{}, Constant<Velocity>{});
    auto bound = PosteriorCramerRaoBound<State>::create(makeInitial(truth)).value();
    Matrix4 const before = bound.info();
    ASSERT_TRUE(bound.propagate(noiseless, truth, 1.0).has_value());
    EXPECT_TRUE(bound.info().isApprox(before, 1e-14));

    auto blind = PosteriorCramerRaoBound<State>{State{}, Matrix4::Zero()};
    EXPECT_EQ(blind.propagate(noiseless, truth, 1.0).error(), GaussianError::Singular);
    EXPECT_EQ(blind.info(), Matrix4::Zero());

    auto drag = PosteriorCramerRaoBound<CubicState>{CubicState{}, Eigen::Matrix2d::Identity()};
    auto const still = Emrys::processModel(
        [](auto const &, auto const &, auto const & x, auto) {
            return x;
        },
        reads(path<Cubic>),
        Emrys::writes(path<Cubic>)
    );
    EXPECT_EQ(drag.propagate(still, Eigen::Vector2d{1.0, 0.5}, 1.0).error(), GaussianError::NotPositiveDefinite);
    EXPECT_EQ(drag.info(), Eigen::Matrix2d::Identity());

    // A transition to zero with no noise propagates J^-1 to F J^-1 F^T + Q = 0, which has no inverse.
    auto const stop =
        Emrys::fixedStep(Emrys::processModel(Emrys::affine(Eigen::Matrix2d{Eigen::Matrix2d::Zero()})), 1.0);
    EXPECT_EQ(drag.propagate(stop, Eigen::Vector2d{1.0, 0.5}).error(), GaussianError::Singular);
    EXPECT_EQ(drag.info(), Eigen::Matrix2d::Identity());
}

// What Proposition 1 needs is refused, and the bound is left as it was: a measurement noise of zero
// makes R singular, and a prior covariance with no inverse has no information matrix. From no
// information, a transition with no inverse leaves J + F^T Q^-1 F singular: the drag's Jacobian
// 1 - 3 rate dt x^2 is zero at x = 1 with rate dt = 1/3.
TEST(PosteriorCramerRaoBound, RefusesASingularNoiseOrPrior)
{
    auto const initial = makeInitial(Vector4::Zero());
    auto bound = PosteriorCramerRaoBound<State>::create(initial).value();
    Matrix4 const before = bound.info();
    Vector4 const truth = Vector4::Zero();

    auto const exact = measurementModel(
        affine(on<Position>(Eigen::Matrix2d::Identity())),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Zero()})
    );
    EXPECT_EQ(bound.update(truth, exact).error(), GaussianError::NotPositiveDefinite);
    EXPECT_EQ(bound.info(), before);

    auto const flat = GaussianParams<State>{State{}, Vector4::Zero(), Matrix4::Zero()};
    EXPECT_EQ(PosteriorCramerRaoBound<State>::create(flat).error(), GaussianError::NotPositiveDefinite);

    auto blind = PosteriorCramerRaoBound<CubicState>{CubicState{}, Eigen::Matrix2d::Zero()};
    auto const stalled = cubicDrag(1.0 / 3.0, 0.2);
    EXPECT_EQ(blind.propagate(stalled, Eigen::Vector2d{1.0, 0.5}, 1.0).error(), GaussianError::Singular);
    EXPECT_EQ(blind.info(), Eigen::Matrix2d::Zero());
}
