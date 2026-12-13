// FixedGainFilter: an estimate with no covariance, propagated through a process model and corrected by the gain each
// measurement brings. Against a KalmanFilter that has converged, whose estimates and NIS it then reproduces with the
// steady-state gain; the gate on the NIS; a gain without an innovation covariance; a gain by rows, as the alpha-beta
// filter's is; a residual in a periodic space; the steps of a fixed-step and of a free model; printing; and a float
// filter. Headers under test: Filters/FixedGainFilter.h, Models/FixedGain.h, Models/SteadyState.h,
// Models/AlphaBeta.h. The evidence for #18.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <numbers>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>

using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::FixedGainFilter;
using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::RadiansPi;
using Emrys::Steps;

namespace reductions = Emrys::reductions;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Bias : Linear<1>
{};

using State = Composite<Position, Velocity>;
using BiasedState = Composite<Position, Velocity, Bias>;

struct Heading : RadiansPi<1>
{};

struct TurnRate : Linear<1>
{};

struct Compass : RadiansPi<1>
{};

using Turning = Composite<Heading, TurnRate>;

constexpr double timeStep = 0.5;

// A radar's noise on the two position coordinates, correlated.
Eigen::Matrix2d
radarNoise()
{
    return Eigen::Matrix2d{{0.8, 0.3}, {0.3, 1.5}};
}

auto
makeMotion()
{
    return Emrys::fixedStep(ConstantVelocity<Position, Velocity>{0.4}, timeStep);
}

auto
makeRadar()
{
    return Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(radarNoise())
    );
}

// Expects \a a and \a b to agree within \a tolerance, coefficient for coefficient.
template <typename A, typename B>
void
expectNear(A const & a, B const & b, double tolerance)
{
    ASSERT_EQ(a.rows(), b.rows());
    ASSERT_EQ(a.cols(), b.cols());
    EXPECT_LE((a - b).cwiseAbs().maxCoeff(), tolerance) << "a:\n" << a << "\nb:\n" << b;
}

}  // namespace

// A Kalman filter run for 500 steps on simulated data has converged. A fixed-gain filter started at its mean, with
// the steady-state gain, then gives the Kalman filter's estimates over 200 more steps of the same data, and its
// updates the Kalman filter's NIS, since the gain and the innovation covariance are the ones the Kalman filter has
// reached. The tolerance is rounding over 200 steps.
TEST(FixedGainFilter, EqualsTheKalmanFilterOnceItHasConverged)
{
    auto const motion = makeMotion();
    auto const radar = makeRadar();
    auto const steady = Emrys::steadyState<State>(motion, radar);
    ASSERT_TRUE(steady.has_value());

    auto rng = std::mt19937_64{7};
    Eigen::Vector4d truth{0.0, 0.0, 1.0, -0.5};
    auto kalman = KalmanFilter{
        motion,
        GaussianParams<State>{Eigen::Vector4d::Zero(), Eigen::Vector4d{100.0, 100.0, 25.0, 25.0}.asDiagonal()}
    };
    for (int k = 0; k < 500; ++k)
    {
        truth = Emrys::simulate<State>(truth, motion, rng);
        kalman.propagate();
        ASSERT_TRUE(kalman.update(Emrys::observe(radar, Emrys::simulate<State>(truth, radar, rng))).has_value());
    }

    auto filter = FixedGainFilter{State{}, motion, kalman.state().mean()};
    static_assert(std::is_same_v<decltype(filter)::StateType, Eigen::Vector4d>);
    for (int k = 0; k < 200; ++k)
    {
        truth = Emrys::simulate<State>(truth, motion, rng);
        Eigen::Vector2d const z = Emrys::simulate<State>(truth, radar, rng);
        kalman.propagate();
        filter.propagate();
        expectNear(filter.state(), kalman.state().mean(), 1e-9);

        auto const byKalman = kalman.update(Emrys::observe(radar, z));
        auto const byGain =
            filter.update(Emrys::observe(std::cref(steady->gain()), std::cref(steady->innovationCholesky()), radar, z));
        ASSERT_TRUE(byKalman.has_value());
        EXPECT_TRUE(byGain.accepted);
        expectNear(filter.state(), kalman.state().mean(), 1e-9);
        EXPECT_NEAR(byGain.nis, byKalman->branches.front().nis(), 1e-8);
    }
}

// A gain and a factorization held by copy and ones held by reference give the same update, bitwise, and a NisMonitor
// takes the result's NIS with the residual's dimension.
TEST(FixedGainFilter, HoldsItsGainByCopyOrByReference)
{
    auto const motion = makeMotion();
    auto const radar = makeRadar();
    auto const steady = Emrys::steadyState<State>(motion, radar);
    ASSERT_TRUE(steady.has_value());

    auto byCopy = FixedGainFilter{State{}, motion, Eigen::Vector4d{1.0, 2.0, 0.5, -0.5}};
    auto byReference = byCopy;
    Eigen::Vector2d const z{1.4, 1.1};
    byCopy.propagate();
    byReference.propagate();
    auto const copied = byCopy.update(Emrys::observe(steady->gain(), steady->innovationCholesky(), radar, z));
    auto const referred = byReference.update(
        Emrys::observe(std::cref(steady->gain()), std::cref(steady->innovationCholesky()), radar, z)
    );
    EXPECT_TRUE((byCopy.state().array() == byReference.state().array()).all());
    EXPECT_EQ(copied.nis, referred.nis);

    auto monitor = Emrys::NisMonitor<Emrys::Cumulative>{};
    monitor.add(copied.nis, copied.residual.size());
    auto const average = monitor.average();
    ASSERT_TRUE(average.has_value());
    EXPECT_NEAR(*average, copied.nis / 2.0, 1e-12);
}

// The update is x + K (z - H x): a hand computation with a gain given as a whole matrix. Without an innovation
// covariance it returns the residual; with the factorization of one, the NIS r^T S^-1 r from plain Eigen.
TEST(FixedGainFilter, CorrectsByTheGainTimesTheResidual)
{
    auto const radar = makeRadar();
    Eigen::Matrix<double, 4, 2> const k{{0.5, 0.1}, {0.0, 0.6}, {0.2, 0.0}, {-0.1, 0.3}};
    Eigen::Matrix2d const s{{2.0, 0.4}, {0.4, 3.0}};
    Eigen::Vector4d const mean{1.0, 2.0, 0.5, -0.5};
    Eigen::Vector2d const z{1.4, 1.1};
    Eigen::Vector2d const residual = z - mean.head<2>();

    auto bare = FixedGainFilter{State{}, makeMotion(), mean};
    Eigen::Vector2d const bareResidual = bare.update(Emrys::observe(k, radar, z));
    expectNear(bare.state(), Eigen::Vector4d{mean + k * residual}, 1e-15);
    expectNear(bareResidual, residual, 1e-15);

    auto filter = FixedGainFilter{State{}, makeMotion(), mean};
    auto const updated = filter.update(Emrys::observe(k, Emrys::CholeskyFactorization<Eigen::Matrix2d>{s}, radar, z));
    EXPECT_TRUE(updated.accepted);
    expectNear(filter.state(), Eigen::Vector4d{mean + k * residual}, 1e-15);
    expectNear(updated.residual, residual, 1e-15);
    EXPECT_NEAR(updated.nis, residual.dot(s.inverse() * residual), 1e-12);
}

// A Gate refuses a measurement whose NIS under the gain's innovation covariance is over its threshold: not
// accepted, and the estimate as it was, bitwise. A measurement within the gate is taken.
TEST(FixedGainFilter, AGateRefusesByTheNis)
{
    auto const motion = makeMotion();
    auto const radar = makeRadar();
    auto const steady = Emrys::steadyState<State>(motion, radar);
    ASSERT_TRUE(steady.has_value());
    Eigen::Vector4d const mean{1.0, 2.0, 0.5, -0.5};
    auto filter = FixedGainFilter{State{}, motion, mean};
    auto const gate = reductions::gate(0.99);

    auto const observed = [&](Eigen::Vector2d const & z) {
        return Emrys::observe(std::cref(steady->gain()), std::cref(steady->innovationCholesky()), radar, z);
    };
    auto const refused = filter.update(observed(Eigen::Vector2d{40.0, -30.0}), gate);
    EXPECT_FALSE(refused.accepted);
    EXPECT_TRUE((filter.state().array() == mean.array()).all());
    EXPECT_GT(refused.nis, 100.0);

    auto const taken = filter.update(observed(Eigen::Vector2d{1.2, 2.1}), gate);
    EXPECT_TRUE(taken.accepted);
    EXPECT_FALSE((filter.state().array() == mean.array()).all());
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// The factorization of an innovation covariance that is not positive definite says so, for its maker to check, and
// observe() asserts that it is [value-preconditions].
TEST(FixedGainFilterDeathTest, AnIndefiniteInnovationCovarianceIsAPrecondition)
{
    auto const radar = makeRadar();
    Eigen::Matrix<double, 4, 2> const k = Eigen::Matrix<double, 4, 2>::Constant(0.1);
    auto const indefinite = Emrys::CholeskyFactorization<Eigen::Matrix2d>{Eigen::Matrix2d{{1.0, 2.0}, {2.0, 1.0}}};
    EXPECT_FALSE(indefinite.isPositiveDefinite());
    EXPECT_DEATH(
        std::ignore = Emrys::observe(k, std::cref(indefinite), radar, Eigen::Vector2d{1.4, 1.1}),
        "must be positive definite"
    );
}
#endif

// The alpha-beta filter: a gain by rows, with no innovation covariance, corrects the position by alpha times the
// residual and the velocity by beta / T times it, and leaves a block it does not name as it was. Its update returns
// the residual and cannot fail.
TEST(FixedGainFilter, AnAlphaBetaGainCorrectsThePositionAndTheVelocity)
{
    auto const motion = Emrys::fixedStep(
        Emrys::blockwise(ConstantVelocity<Position, Velocity>{0.4}, Emrys::RandomWalk<Bias>{0.01}),
        timeStep
    );
    auto const radar = makeRadar();
    auto const gain =
        Emrys::alphaBeta<Position, Velocity>(Emrys::AlphaBetaCoefficients{.alpha = 0.5, .beta = 0.2}, timeStep);
    static_assert(Emrys::internal::isRows<std::remove_cvref_t<decltype(gain)>>);

    Eigen::Vector<double, 5> const mean{1.0, 2.0, 0.5, -0.5, 0.3};
    auto filter = FixedGainFilter{BiasedState{}, motion, mean};
    filter.propagate();
    Eigen::Vector<double, 5> const propagated = filter.state();
    expectNear(propagated.head<2>(), Eigen::Vector2d{mean.head<2>() + timeStep * mean.segment<2>(2)}, 1e-15);

    Eigen::Vector2d const z{1.9, 1.2};
    auto const updated = filter.update(Emrys::observe(gain, radar, z));
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(updated)>, Eigen::Vector2d>);
    Eigen::Vector2d const residual = z - propagated.head<2>();
    expectNear(updated, residual, 1e-15);
    Eigen::Vector<double, 5> expected = propagated;
    expected.head<2>() += 0.5 * residual;
    expected.segment<2>(2) += 0.2 / timeStep * residual;
    expectNear(filter.state(), expected, 1e-15);
}

// The alpha-beta gain of a tracking index, in a FixedGainFilter over the model it is derived for, written with its
// matrices, tracks a simulated target with a bounded error: the filter is stable, and the mean squared position
// error over a long run is the steady state's updated variance, within the Monte Carlo error of 20,000 correlated
// steps (10%).
TEST(FixedGainFilter, AnAlphaBetaFilterOfATrackingIndexHasTheSteadyStateError)
{
    struct Range : Linear<1>
    {};

    struct RangeRate : Linear<1>
    {};

    using Track = Composite<Range, RangeRate>;

    double const sigmaV = 3.0;
    double const index = 0.5;
    double const sigmaW = index * sigmaV / (timeStep * timeStep);
    Eigen::Matrix2d const f{{1.0, timeStep}, {0.0, 1.0}};
    Eigen::Vector2d const gamma{timeStep * timeStep / 2.0, timeStep};
    Eigen::Matrix2d const q = sigmaW * sigmaW * gamma * gamma.transpose();
    auto const motion = Emrys::fixedStep(Emrys::processModel(Emrys::affine(f), Emrys::additiveNoise(q)), timeStep);
    auto const sensor = Emrys::measurementModel(
        Emrys::affine(Eigen::Matrix<double, 1, 2>{{1.0, 0.0}}),
        Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{sigmaV * sigmaV})
    );
    auto const steady = Emrys::steadyState<Track>(motion, sensor);
    ASSERT_TRUE(steady.has_value());

    auto const gain =
        Emrys::alphaBeta<Range, RangeRate>(Emrys::alphaBetaCoefficients(Emrys::TrackingIndex{index}), timeStep);
    auto rng = std::mt19937_64{11};
    Eigen::Vector2d truth{0.0, 1.0};
    auto filter = FixedGainFilter{Track{}, motion, truth};
    double squaredError = 0.0;
    int const steps = 20'000;
    for (int k = 0; k < steps; ++k)
    {
        truth = Emrys::simulate<Track>(truth, motion, rng);
        filter.propagate();
        (void)filter.update(Emrys::observe(gain, sensor, Emrys::simulate<Track>(truth, sensor, rng)));
        double const error = filter.state()(0) - truth(0);
        squaredError += error * error;
    }
    double const variance = steady->updatedCovariance()(0, 0);
    EXPECT_NEAR(squaredError / steps, variance, 0.1 * variance);
}

// The residual is formed in the measurement space and the correction applied in the state's: a compass reading
// just across the seam from the propagated heading gives a small residual, and the corrected heading wraps into
// [-pi, pi).
TEST(FixedGainFilter, FormsTheResidualInTheMeasurementSpace)
{
    auto const turning = Emrys::fixedStep(ConstantVelocity<Heading, TurnRate>{0.01}, timeStep);
    auto const compass = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Heading>(Eigen::Matrix<double, 1, 1>{1.0})),

        Emrys::outputSpace(Compass{}),
        Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{0.01})
    );
    double const pi = std::numbers::pi;
    auto filter = FixedGainFilter{Turning{}, turning, Eigen::Vector2d{pi - 0.05, 0.0}};
    Eigen::Matrix<double, 2, 1> const k{{0.5}, {0.1}};
    auto const updated = filter.update(Emrys::observe(k, compass, Eigen::Matrix<double, 1, 1>{-pi + 0.15}));
    EXPECT_NEAR(updated(0), 0.2, 1e-12);
    EXPECT_NEAR(filter.state()(0), -pi + 0.05, 1e-12);
    EXPECT_NEAR(filter.state()(1), 0.02, 1e-12);
}

// A filter over a fixed-step model propagates with no step, and Steps{3} is three propagations, bitwise; a filter
// over the model itself takes the step, and gives the same estimate. A FixedStepModel is taken as fixedStep() is.
TEST(FixedGainFilter, PropagatesOverAFixedOrAGivenStep)
{
    Eigen::Vector4d const mean{1.0, 2.0, 0.5, -0.5};
    auto fixed = FixedGainFilter{State{}, makeMotion(), mean};
    auto stepped = fixed;
    fixed.propagate();
    fixed.propagate();
    fixed.propagate();
    stepped.propagate(Steps{3});
    EXPECT_TRUE((fixed.state().array() == stepped.state().array()).all());
    expectNear(fixed.state(), Eigen::Vector4d{1.0 + 0.75, 2.0 - 0.75, 0.5, -0.5}, 1e-15);

    auto free = FixedGainFilter{ConstantVelocity<Position, Velocity>{0.4}, State{}, mean};
    free.propagate(3.0 * timeStep);
    expectNear(free.state(), fixed.state(), 1e-15);

    auto bound = FixedGainFilter{
        State{},
        Emrys::FixedStepModel{ConstantVelocity<Position, Velocity>{0.4}, State{}, timeStep},
        mean
    };
    bound.propagate(Steps{3});
    EXPECT_TRUE((bound.state().array() == stepped.state().array()).all());
}

// The constructor and setState() normalize the estimate in the filter's space; setState() with a space replaces both;
// and the mutable state() changes the estimate where it is.
TEST(FixedGainFilter, ItsStateIsReplacedOrChangedInPlace)
{
    auto const turning = Emrys::fixedStep(ConstantVelocity<Heading, TurnRate>{0.01}, timeStep);
    double const pi = std::numbers::pi;
    auto filter = FixedGainFilter{Turning{}, turning, Eigen::Vector2d{2.0 * pi + 0.1, 0.0}};
    EXPECT_NEAR(filter.state()(0), 0.1, 1e-12);
    filter.setState(Eigen::Vector2d{2.0 * pi + 0.25, 0.0});
    EXPECT_NEAR(filter.state()(0), 0.25, 1e-12);
    filter.setState(Turning{}, Eigen::Vector2d{0.2, 0.3});
    expectNear(filter.state(), Eigen::Vector2d{0.2, 0.3}, 0.0);
    filter.state()(1) = 0.4;
    expectNear(filter.state(), Eigen::Vector2d{0.2, 0.4}, 0.0);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(filter.space())>, Turning>);
}

// A float filter, with float models and a float gain, holds a float state and returns a float update.
TEST(FixedGainFilter, InFloat)
{
    auto const motion = Emrys::fixedStep(ConstantVelocity<Position, Velocity, float>{0.4F}, float(timeStep));
    auto const radar = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2f::Identity())),
        Emrys::additiveNoise(radarNoise().cast<float>().eval())
    );
    auto const steady = Emrys::steadyState<State, float>(motion, radar);
    ASSERT_TRUE(steady.has_value());
    auto filter = FixedGainFilter{State{}, motion, Eigen::Vector4f{1.0F, 2.0F, 0.5F, -0.5F}};
    static_assert(std::is_same_v<decltype(filter)::Scalar, float>);
    filter.propagate();
    auto const updated = filter.update(
        Emrys::observe(
            std::cref(steady->gain()),
            std::cref(steady->innovationCholesky()),
            radar,
            Eigen::Vector2f{1.4F, 1.1F}
        )
    );
    static_assert(std::is_same_v<decltype(updated.nis), float>);
    EXPECT_TRUE(std::isfinite(updated.nis));
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(filter.state())>::Scalar, float>);
}

#ifndef EMRYS_FILTER_NO_IO
// describe() names the filter and its estimate's dimension.
TEST(FixedGainFilter, Describes)
{
    auto const filter = FixedGainFilter{State{}, makeMotion(), Eigen::Vector4d{1.0, 2.0, 0.5, -0.5}};
    std::ostringstream out;
    out << filter;
    std::string const text = out.str();
    EXPECT_NE(text.find("fixed-gain filter"), std::string::npos) << text;
    EXPECT_NE(text.find("dimension 4"), std::string::npos) << text;
}
#endif
