// The Kalman filter and smoother over a state holding a unit quaternion, the space of
// tests/unequal_dimensions.h whose values have more coordinates than its differences (step 14,
// [smoothing]), with the update's and the smoother's covariance resets (step 13e, [covariance-reset]), and a fixed-step
// model on it, which caches no transition [fixed-step-models].

#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Models/SwitchingModel.h>
#include <EmrysFilter/Smoothers/GaussianMixtureHistory.h>
#include <EmrysFilter/Smoothers/HybridGaussianHistory.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Smoothers/GaussianHistory.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/TagPath.h>

#include <gtest/gtest.h>

#include "unequal_dimensions.h"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include <array>
#include <cstddef>

using namespace EmrysTest::UnequalDimensions;

using Emrys::blockwise;
using Emrys::KalmanFilter;

namespace methods = Emrys::methods;

namespace
{

// Random-walk attitude noise on the rotation vector of the quaternion at Path, which does not move.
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

// A KalmanFilter over attitude, position, and velocity propagates with a random walk on the rotation
// vector and updates from a measured direction as the hand EKF on the seven-coordinate tangent
// space, applying the step to the quaternion by plus() and resetting the covariance by
// blockdiag(J_r(step), I) [covariance-reset].
TEST(UnequalDimensions, KalmanFilterPropagatesAndUpdatesAnAttitude)
{
    auto mean = Eigen::Matrix<double, 8, 1>{};
    mean << turned, 10.0, -5.0, 1.0, 0.5;
    Eigen::Matrix<double, 7, 7> cov = Eigen::Matrix<double, 7, 7>::Zero();
    cov.topLeftCorner<5, 5>() = poseCov();
    cov.bottomRightCorner<2, 2>() = 0.25 * Eigen::Matrix2d::Identity();
    auto const initial = GaussianParams<Motion>{mean, cov};

    auto filter = KalmanFilter{
        blockwise(attitudeWalk<Orientation>(0.01), Emrys::ConstantVelocity<Position, Velocity>{0.1}),
        initial
    };
    filter.propagate(1.0);
    auto const & propagated = filter.state();
    EXPECT_TRUE(propagated.mean().head<4>().isApprox(turned));
    EXPECT_TRUE(propagated.mean<Position>().isApprox(Eigen::Vector2d{11.0, -4.5}));
    Eigen::Matrix3d const attitudeCov = poseCov().topLeftCorner<3, 3>() + 0.01 * Eigen::Matrix3d::Identity();
    EXPECT_TRUE((propagated.covarianceLower().topLeftCorner<3, 3>().isApprox(attitudeCov)));
    // Position gains its velocity's variance and the white-noise acceleration's.
    EXPECT_NEAR(propagated.covarianceLower()(3, 3), 1.0 + 0.25 + 0.1 / 3, 1e-12);

    // A measured direction updates the attitude through its rotation vector.
    auto const forward = Eigen::Vector3d{1.0, 0.0, 0.0};
    Eigen::Vector3d const observed = rotate(multiply(turned, exponential(Eigen::Vector3d{0.0, 0.05, 0.05})), forward);
    Eigen::Matrix3d const noise = 0.001 * Eigen::Matrix3d::Identity();
    auto const directionModel = Emrys::measurementModel(
        [&]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return rotate(Eigen::Matrix<T, 4, 1>{Emrys::block<Orientation>(inSpace, x)}, forward).eval();
        },
        Emrys::reads(Emrys::path<Orientation>),
        Emrys::additiveNoise(GaussianParams<Linear<3>>{Eigen::Vector3d::Zero(), noise})
    );
    auto const direction = observe(methods::linearized(), directionModel, observed);

    // The extended Kalman filter by hand, on the five-coordinate tangent space.
    GaussianParams<Motion> const prior = filter.state();
    Eigen::Matrix<double, 3, 7> h = Eigen::Matrix<double, 3, 7>::Zero();
    h.leftCols<3>() = rotationMatrix(turned) * skew(forward);  // of the innovation z - R(q exp δ) v
    Eigen::Vector3d const innovation = observed - rotate(turned, forward);
    Eigen::Matrix3d const s = h * prior.covarianceLower() * h.transpose() + noise;
    Eigen::Matrix<double, 7, 3> const gain = prior.covarianceLower() * h.transpose() * s.inverse();
    Eigen::Matrix<double, 7, 1> const step = -gain * innovation;
    Eigen::Matrix<double, 7, 7> reset = Eigen::Matrix<double, 7, 7>::Identity();
    reset.topLeftCorner<3, 3>() = rightJacobian(Eigen::Vector3d{step.head<3>()});
    Eigen::Matrix<double, 7, 7> const posteriorCov =
        reset * (prior.covarianceLower() - gain * h * prior.covarianceLower()) * reset.transpose();

    auto const result = filter.update(direction);
    ASSERT_TRUE(result);
    ASSERT_TRUE(result->accepted);
    auto const & posterior = filter.state();
    EXPECT_NEAR(posterior.mean().head<4>().norm(), 1.0, 1e-14);
    EXPECT_TRUE(posterior.mean().head<4>().isApprox(multiply(turned, exponential(step.head<3>())), 1e-10));
    EXPECT_TRUE(posterior.mean().tail<4>().isApprox(prior.mean().tail<4>() + step.tail<4>(), 1e-10));
    EXPECT_TRUE(posterior.covarianceLower().isApprox(posteriorCov, 1e-10));
    EXPECT_EQ(result->innovationSize(), 3);
}

// On a state with a quaternion, whose attitude block gives no transition() since its Jacobian
// depends on the point, a fixed-step model caches only the noise [fixed-step-models], and its filter propagates
// exactly as one propagating over the step does.
TEST(UnequalDimensions, AFixedStepModelCachesNoTransitionOnAQuaternion)
{
    auto mean = Eigen::Matrix<double, 8, 1>{};
    mean << turned, 10.0, -5.0, 1.0, 0.5;
    Eigen::Matrix<double, 7, 7> cov = Eigen::Matrix<double, 7, 7>::Zero();
    cov.topLeftCorner<5, 5>() = poseCov();
    cov.bottomRightCorner<2, 2>() = 0.25 * Eigen::Matrix2d::Identity();
    auto const initial = GaussianParams<Motion>{mean, cov};
    auto const model = blockwise(attitudeWalk<Orientation>(0.01), Emrys::ConstantVelocity<Position, Velocity>{0.1});

    auto const fixedModel = Emrys::FixedStepModel{model, Motion{}, 1.0};
    static_assert(!decltype(fixedModel)::CachesTransition);
    auto fixed = KalmanFilter{fixedModel, initial};
    auto continuous = KalmanFilter{model, initial};
    fixed.propagate();
    continuous.propagate(1.0);
    EXPECT_EQ(fixed.state().mean(), continuous.state().mean());
    EXPECT_EQ(fixed.state().covarianceLower(), continuous.state().covarianceLower());
}

// The Kalman smoother over an attitude seen in two alternating directions, noise-free, keeps each
// smoothed quaternion unit and each covariance over the seven difference coordinates, never
// smooths a covariance above its filtered one once both are in the tangent space at the filtered
// mean (the smoothed one carried back by the inverse of the reset Jacobian of the smoothing step,
// [covariance-reset]), and pulls the first attitude, which saw only one direction, closer to the truth than the
// filter left it.
TEST(UnequalDimensions, KalmanSmootherStepsInTheTangentSpace)
{
    auto mean = Eigen::Matrix<double, 8, 1>{};
    mean << turned, 10.0, -5.0, 1.0, 0.5;
    Eigen::Matrix<double, 7, 7> cov = Eigen::Matrix<double, 7, 7>::Zero();
    cov.topLeftCorner<5, 5>() = poseCov();
    cov.bottomRightCorner<2, 2>() = 0.25 * Eigen::Matrix2d::Identity();
    auto filter = KalmanFilter{
        blockwise(attitudeWalk<Orientation>(0.001), Emrys::ConstantVelocity<Position, Velocity>{0.1}),
        GaussianParams<Motion>{mean, cov}
    };

    Quaternion<double> const truth = multiply(turned, exponential(Eigen::Vector3d{0.1, -0.05, 0.08}));
    Eigen::Matrix3d const noise = 0.001 * Eigen::Matrix3d::Identity();
    auto const direction = [&](Eigen::Vector3d const & body) {
        Eigen::Vector3d const observed = rotate(truth, body);
        auto const model = Emrys::measurementModel(
            [body]<typename T>(auto const & inSpace, auto const &, auto const & x) {
                return rotate(Eigen::Matrix<T, 4, 1>{Emrys::block<Orientation>(inSpace, x)}, body).eval();
            },
            Emrys::reads(Emrys::path<Orientation>),
            Emrys::additiveNoise(GaussianParams<Linear<3>>{Eigen::Vector3d::Zero(), noise})
        );
        return observe(methods::linearized(), model, observed);
    };
    auto const bodies = std::array<Eigen::Vector3d, 2>{Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitZ()};

    auto history = Emrys::GaussianHistory<Motion>{};
    EXPECT_TRUE(filter.update(direction(bodies[0])));
    for (int k = 1; k <= 6; ++k)
    {
        history.push(filter.propagateJoint(1.0));
        EXPECT_TRUE(filter.update(direction(bodies[std::size_t(k % 2)])));
    }
    history.smooth(filter.state());

    static_assert(GaussianParams<Motion>::DifferenceDimensionAtCompileTime == 7);
    static_assert(decltype(history)::JointType::MatrixType::RowsAtCompileTime == 7);
    for (auto const & step : history)
    {
        EXPECT_NEAR(step.smoothed.mean().head<4>().norm(), 1.0, 1e-14);
        Eigen::Matrix<double, 7, 1> const moved = minus(Motion{}, step.smoothed.mean(), step.joint.filtered.mean());
        Eigen::Matrix<double, 7, 7> const back =
            Emrys::resetJacobian(Motion{}, step.joint.filtered.mean(), moved).inverse();
        Eigen::Matrix<double, 7, 7> const reduction =
            step.joint.filtered.covarianceLower() - back * step.smoothed.covarianceLower() * back.transpose();
        auto const eigen = Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 7, 7>>{reduction};
        EXPECT_GE(eigen.eigenvalues().minCoeff(), -1e-12);
    }
    auto const attitudeError = [&](GaussianParams<Motion> const & g) {
        return minus(Orientation{}, Eigen::Vector4d{g.mean().head<4>()}, truth).norm();
    };
    double const filtered = attitudeError(history.front().joint.filtered);
    double const smoothed = attitudeError(history.front().smoothed);
    EXPECT_LT(smoothed, 0.5 * filtered);
}

}  // namespace

namespace
{

struct Cruise
{};

struct Turning
{};

struct Regime : Emrys::Named<Cruise, Turning>
{};

struct Alone : Emrys::Named<Cruise>
{};

using Vector8 = Eigen::Matrix<double, 8, 1>;
using Matrix7 = Eigen::Matrix<double, 7, 7>;

auto
attitudeMotion(double attitudeDensity)
{
    return blockwise(attitudeWalk<Orientation>(attitudeDensity), Emrys::ConstantVelocity<Position, Velocity>{0.1});
}

Matrix7
motionCov()
{
    Matrix7 cov = Matrix7::Zero();
    cov.topLeftCorner<5, 5>() = poseCov();
    cov.bottomRightCorner<2, 2>() = 0.25 * Eigen::Matrix2d::Identity();
    return cov;
}

Vector8
motionMean(Quaternion<double> const & attitude, double shift)
{
    auto mean = Vector8{};
    mean << attitude, 10.0 + shift, -5.0, 1.0, 0.5;
    return mean;
}

// A fix of the direction of a body axis, seen through the attitude of the truth at step k, with
// noise \a noise, a Gaussian or a mixture.
template <typename Noise>
auto
directionFix(int k, Noise noise)
{
    Quaternion<double> const truth = multiply(turned, exponential(Eigen::Vector3d{0.1, -0.05, 0.08} * (0.5 * k)));
    Eigen::Vector3d const body = k % 2 == 0 ? Eigen::Vector3d{Eigen::Vector3d::UnitX()} : Eigen::Vector3d::UnitZ();
    auto const model = Emrys::measurementModel(
        [body]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return rotate(Eigen::Matrix<T, 4, 1>{Emrys::block<Orientation>(inSpace, x)}, body).eval();
        },
        Emrys::reads(Emrys::path<Orientation>),
        Emrys::additiveNoise(std::move(noise))
    );
    return observe(methods::linearized(), model, Eigen::Vector3d{rotate(truth, body)});
}

auto
directionFix(int k)
{
    return directionFix(k, GaussianParams<Linear<3>>{Eigen::Vector3d::Zero(), 0.001 * Eigen::Matrix3d::Identity()});
}

// Expects the Gaussian \a g to hold a unit quaternion and a covariance, over the seven difference
// coordinates, that is finite, symmetric, and positive semidefinite to rounding.
void
expectValidAttitudeGaussian(GaussianParams<Motion> const & g)
{
    EXPECT_NEAR(g.mean().head<4>().norm(), 1.0, 1e-13);
    Matrix7 const lower = g.covarianceLower().template triangularView<Eigen::Lower>();
    Matrix7 const cov = lower.template selfadjointView<Eigen::Lower>();
    EXPECT_TRUE(cov.allFinite());
    auto const eigen = Eigen::SelfAdjointEigenSolver<Matrix7>{cov};
    EXPECT_GE(eigen.eigenvalues().minCoeff(), -1e-12);
}

}  // namespace

// A mixture of two attitudes smoothed over a quaternion state. Under Collapse each component has
// one parent, so each is the Kalman smoother of its own filter (to rounding); under Keep with two
// noise components the pairs of components collapse by moment matching in the tangent space at
// each step's filtered mean, and every smoothed component holds a unit quaternion and a valid
// covariance, with weights that normalize.
TEST(UnequalDimensions, MixtureSmootherOnAnAttitude)
{
    auto const first = motionMean(turned, 0.0);
    auto const second = motionMean(multiply(turned, exponential(Eigen::Vector3d{0.05, 0.02, -0.04})), 1.5);
    auto prior = Emrys::GaussianMixtureParams<Motion>{Motion{}};
    prior.add(std::log(0.6), first, motionCov());
    prior.add(std::log(0.4), second, motionCov());

    auto const model = attitudeMotion(0.001);
    auto filter = Emrys::GaussianMixtureFilter{model, prior};
    auto history = Emrys::GaussianMixtureHistory<Motion>{};
    auto singleA = KalmanFilter{model, GaussianParams<Motion>{first, motionCov()}};
    auto singleB = KalmanFilter{model, GaussianParams<Motion>{second, motionCov()}};
    auto singles = std::array{&singleA, &singleB};
    auto singleHistories = std::array<Emrys::GaussianHistory<Motion>, 2>{};
    for (int k = 1; k <= 5; ++k)
    {
        history.push(filter.propagateJoint(1.0));
        EXPECT_TRUE(filter.update(directionFix(k), Emrys::reductions::collapse()));
        for (std::size_t n = 0; n < 2; ++n)
        {
            singleHistories[n].push(singles[n]->propagateJoint(1.0));
            EXPECT_TRUE(singles[n]->update(directionFix(k)));
        }
    }
    history.smooth(filter.state());
    for (std::size_t n = 0; n < 2; ++n)
    {
        singleHistories[n].smooth(singles[n]->state());
    }
    auto single = std::array{singleHistories[0].begin(), singleHistories[1].begin()};
    for (auto const & step : history)
    {
        for (std::size_t n = 0; n < 2; ++n)
        {
            auto const & smoothed = step.smoothed[Eigen::Index(n)].component;
            expectValidAttitudeGaussian(smoothed);
            EXPECT_LT((smoothed.mean() - single[n]->smoothed.mean()).norm(), 1e-9);
            EXPECT_LT((smoothed.covarianceLower() - single[n]->smoothed.covarianceLower()).norm(), 1e-9);
            ++single[n];
        }
    }

    auto noise = Emrys::GaussianMixtureParams<Linear<3>>{Linear<3>{}};
    noise.add(std::log(0.8), Eigen::Vector3d::Zero(), 0.001 * Eigen::Matrix3d::Identity());
    noise.add(std::log(0.2), Eigen::Vector3d{0.01, -0.02, 0.0}, 0.05 * Eigen::Matrix3d::Identity());
    auto keeping = Emrys::GaussianMixtureFilter{model, prior};
    auto keptHistory = Emrys::GaussianMixtureHistory<Motion>{};
    for (int k = 1; k <= 3; ++k)
    {
        keptHistory.push(keeping.propagateJoint(1.0));
        EXPECT_TRUE(keeping.update(directionFix(k, noise), Emrys::reductions::keep()));
    }
    keptHistory.smooth(keeping.state());
    ASSERT_EQ(keeping.state().size(), 16);
    for (auto const & step : keptHistory)
    {
        double total = 0.0;
        double const logTotal = step.smoothed.logTotalWeight().value();
        for (auto const & entry : step.smoothed)
        {
            expectValidAttitudeGaussian(entry.component);
            total += std::exp(entry.logWeight - logTotal);
        }
        EXPECT_NEAR(total, 1.0, 1e-12);
    }
}

// An IMM over a quaternion state with two attitude-noise levels, smoothed: each mode's smoothed
// Gaussian holds a unit quaternion and a valid covariance, the mode probabilities normalize, and with
// one mode the smoother is the Kalman smoother (to rounding).
TEST(UnequalDimensions, HybridSmootherOnAnAttitude)
{
    auto const mean = motionMean(turned, 0.0);
    auto const chain =
        Emrys::ContinuousTimeMarkovChain<Regime>::create(Eigen::Matrix2d{{0.0, 0.1}, {0.3, 0.0}}).value();
    auto filter = Emrys::ImmFilter{
        chain,
        Emrys::byMode<Regime>(Emrys::when<Cruise>(attitudeMotion(0.001)), Emrys::when<Turning>(attitudeMotion(0.2))),
        Emrys::HybridParams{
            Emrys::CategoricalParams<Regime>::fromWeights(Regime{}, Eigen::Vector2d{0.7, 0.3}),
            GaussianParams<Motion>{mean, motionCov()}
        }
    };
    auto history = Emrys::HybridGaussianHistory<Motion, Regime>{};
    EXPECT_TRUE(filter.update(directionFix(0)));
    for (int k = 1; k <= 5; ++k)
    {
        history.push(filter.propagateJoint(1.0));
        EXPECT_TRUE(filter.update(directionFix(k)));
    }
    history.smooth(filter.state());
    for (auto const & step : history)
    {
        EXPECT_NEAR(step.smoothed.modes().logWeights().exp().sum(), 1.0, 1e-12);
        for (Eigen::Index j = 0; j < 2; ++j)
        {
            expectValidAttitudeGaussian(step.smoothed.conditional(j));
        }
    }

    auto alone = Emrys::ImmFilter{
        Emrys::ContinuousTimeMarkovChain<Alone>{},
        attitudeMotion(0.001),
        Emrys::HybridParams{Emrys::CategoricalParams<Alone>{}, GaussianParams<Motion>{mean, motionCov()}}
    };
    auto kalman = KalmanFilter{attitudeMotion(0.001), GaussianParams<Motion>{mean, motionCov()}};
    auto aloneHistory = Emrys::HybridGaussianHistory<Motion, Alone>{};
    auto kalmanHistory = Emrys::GaussianHistory<Motion>{};
    EXPECT_TRUE(alone.update(directionFix(0)));
    EXPECT_TRUE(kalman.update(directionFix(0)));
    for (int k = 1; k <= 5; ++k)
    {
        aloneHistory.push(alone.propagateJoint(1.0));
        kalmanHistory.push(kalman.propagateJoint(1.0));
        EXPECT_TRUE(alone.update(directionFix(k)));
        EXPECT_TRUE(kalman.update(directionFix(k)));
    }
    aloneHistory.smooth(alone.state());
    kalmanHistory.smooth(kalman.state());
    auto expected = kalmanHistory.begin();
    for (auto const & step : aloneHistory)
    {
        EXPECT_LT((step.smoothed.conditional(0).mean() - expected->smoothed.mean()).norm(), 1e-9);
        EXPECT_LT((step.smoothed.conditional(0).covarianceLower() - expected->smoothed.covarianceLower()).norm(), 1e-9);
        ++expected;
    }
}
