// The Kalman smoother ([smoothing]). propagateJoint() returns the prior, the propagation, and their
// cross-covariance under every method and with a fixed-step model; the fixed-interval smoother over a GaussianHistory
// matches the batch least-squares posterior on an affine model, the unscented smoother matches the affine one there,
// a model in continuous time smooths as its step does, and the fixed-lag window matches the fixed-interval pass over
// the same steps. A history uses its allocator, matches plain-Eigen smoothing on each axis, and tolerates a
// semidefinite propagation. Headers: Smoothers/GaussianHistory.h, Filters/KalmanFilter.h, Models/ProcessModel.h. The
// quaternion case is in unequal_dimensions_filters.cpp, and the allocation cases in allocation.cpp.

#include "Smoothers/smoothing_problem.h"

using namespace EmrysTest::Smoothing;

// propagateJoint() under Linearized keeps the prior as given, propagates exactly as propagate() does, and
// gives the cross-covariance P F^T of the hand transition; under Linearized and Unscented, on this
// affine model, it gives the same joint to rounding.
TEST(Smoothing, PropagateJointHoldsThePriorThePropagationAndTheirCross)
{
    GaussianParams<State> const prior = makeInitial();
    auto const model = makeModel();
    PropagatedJoint<State> const joint = Emrys::propagateJoint(methods::linearized(), prior, model, timeStep);
    GaussianParams<State> const propagated = Emrys::propagate(methods::linearized(), prior, model, timeStep);
    EXPECT_EQ(joint.filtered.mean(), prior.mean());
    EXPECT_EQ(joint.filtered.covarianceLower(), prior.covarianceLower());
    EXPECT_EQ(joint.propagated.mean(), propagated.mean());
    EXPECT_EQ(joint.propagated.covarianceLower(), propagated.covarianceLower());
    Matrix4 const cross = prior.covarianceLower() * transitionMatrix().transpose();
    EXPECT_TRUE(joint.cross.isApprox(cross, 1e-14));

    auto const linearized = Emrys::propagateJoint(methods::linearized(), prior, model, timeStep);
    auto const unscented = Emrys::propagateJoint(methods::unscented(), prior, model, timeStep);
    for (auto const * other : {&linearized, &unscented})
    {
        EXPECT_TRUE(other->propagated.mean().isApprox(propagated.mean(), 1e-12));
        EXPECT_TRUE(other->propagated.covarianceLower().isApprox(propagated.covarianceLower(), 1e-12));
        EXPECT_TRUE(other->cross.isApprox(cross, 1e-12));
    }
}

// A fixed-step model's propagateJoint() gives the joint over its step, with the cross computed
// from its cached transition under Linearized and through the transform under Unscented, and a
// KalmanFilter's propagateJoint() moves its state exactly as propagate() does.
TEST(Smoothing, PropagateJointWithAFixedStepModelAndAFilter)
{
    GaussianParams<State> const prior = makeInitial();
    auto const reference = Emrys::propagateJoint(methods::linearized(), prior, makeModel(), timeStep);
    auto const cached = FixedStepModel{makeModel(), State{}, timeStep};
    static_assert(decltype(cached)::FixesTransition);
    auto const unscented = FixedStepModel{makeModel(), State{}, timeStep, methods::unscented()};
    for (auto const & joint : {Emrys::propagateJoint(prior, cached), Emrys::propagateJoint(prior, unscented)})
    {
        EXPECT_EQ(joint.filtered.mean(), prior.mean());
        EXPECT_TRUE(joint.propagated.mean().isApprox(reference.propagated.mean(), 1e-12));
        EXPECT_TRUE(joint.propagated.covarianceLower().isApprox(reference.propagated.covarianceLower(), 1e-12));
        EXPECT_TRUE(joint.cross.isApprox(reference.cross, 1e-12));
    }

    auto joint = KalmanFilter{makeModel(), prior};
    auto plain = KalmanFilter{makeModel(), prior};
    auto fixed = KalmanFilter{cached, prior};
    auto const recorded = joint.propagateJoint(timeStep);
    auto const fixedRecorded = fixed.propagateJoint();
    plain.propagate(timeStep);
    EXPECT_EQ(joint.state().mean(), plain.state().mean());
    EXPECT_EQ(joint.state().covarianceLower(), plain.state().covarianceLower());
    EXPECT_EQ(recorded.propagated.mean(), plain.state().mean());
    EXPECT_EQ(recorded.filtered.covarianceLower(), prior.covarianceLower());
    EXPECT_EQ(fixedRecorded.propagated.mean(), fixed.state().mean());
    EXPECT_TRUE(fixed.state().covarianceLower().isApprox(plain.state().covarianceLower(), 1e-12));
}

// The fixed-interval smoother over eight affine steps with a fix at each gives the batch
// least-squares posterior's mean and marginal covariance at every step, the final filtered
// posterior included; the tolerance allows for the batch solve's rounding on a 36-coordinate
// system.
TEST(Smoothing, FixedIntervalMatchesBatchLeastSquares)
{
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    auto history = GaussianHistory<State>{};
    GaussianParams<State> const latest = runForward(filter, history);
    EXPECT_FALSE(history.lag());
    ASSERT_EQ(history.size(), stepCount);
    history.smooth(latest);

    Batch const batch = batchPosterior();
    int k = 0;
    for (auto const & step : history)
    {
        EXPECT_TRUE(step.smoothed.mean().isApprox(batch.mean.segment<4>(4 * k), 1e-9)) << "step " << k;
        EXPECT_TRUE(step.smoothed.covarianceLower().isApprox(batch.cov.block<4, 4>(4 * k, 4 * k), 1e-9))
            << "step " << k;
        // Smoothing never adds uncertainty.
        EXPECT_LE(step.smoothed.covarianceLower().trace(), step.joint.filtered.covarianceLower().trace())
            << "step " << k;
        ++k;
    }
    EXPECT_TRUE(latest.mean().isApprox(batch.mean.tail<4>(), 1e-9));
    EXPECT_TRUE(latest.covarianceLower().isApprox(batch.cov.bottomRightCorner<4, 4>(), 1e-9));
}

// On an affine model the unscented transform is exact, so the unscented smoother's estimates are
// the affine smoother's to rounding.
TEST(Smoothing, UnscentedMatchesAffineOnAnAffineModel)
{
    auto linearizedFilter = KalmanFilter{makeModel(), makeInitial()};
    auto unscentedFilter = KalmanFilter{makeModel(), makeInitial(), methods::unscented()};
    auto linearized = GaussianHistory<State>{};
    auto unscented = GaussianHistory<State>{};
    linearized.smooth(runForward(linearizedFilter, linearized));
    unscented.smooth(runForward(unscentedFilter, unscented, methods::unscented()));
    auto expected = linearized.begin();
    for (auto const & step : unscented)
    {
        EXPECT_TRUE(step.smoothed.mean().isApprox(expected->smoothed.mean(), 1e-10));
        EXPECT_TRUE(step.smoothed.covarianceLower().isApprox(expected->smoothed.covarianceLower(), 1e-10));
        ++expected;
    }
}

// The constant-velocity model in continuous time, \dot x = A x + L w with w the white acceleration: as
// linearTimeDerivative(A, L), and as a function given returnsTimeDerivative() under the linearized method and
// under the moment equations of the unscented one. A is nilpotent, so the Runge-Kutta stages integrate its mean,
// covariance, and cross-covariance exactly, and each smoother is the batch posterior's.
TEST(Smoothing, ContinuousTimeModelsSmoothAsTheirDiscreteStep)
{
    Matrix4 a = Matrix4::Zero();
    a.block<2, 2>(0, 2) = Eigen::Matrix2d::Identity();
    Eigen::Matrix<double, 4, 2> l = Eigen::Matrix<double, 4, 2>::Zero();
    l.bottomRows<2>() = Eigen::Matrix2d::Identity();
    auto const linear = Emrys::processModel(
        Emrys::linearTimeDerivative(a, l),
        Emrys::continuousNoise(Eigen::Matrix2d{accelDensity * Eigen::Matrix2d::Identity()})
    );
    auto const derivative = Emrys::processModel(
        []<typename T>(auto const & x) {
            return Eigen::Matrix<T, 4, 1>{x(2), x(3), T(0), T(0)};
        },
        Emrys::returnsTimeDerivative(),
        Emrys::continuousNoise(Emrys::on<Velocity>(accelDensity))
    );
    Batch const batch = batchPosterior();
    auto const check = [&](auto const & model, auto const & method) {
        auto filter = KalmanFilter{model, makeInitial(), method};
        auto history = GaussianHistory<State>{};
        history.smooth(runForward(filter, history, method));
        int k = 0;
        for (auto const & step : history)
        {
            EXPECT_TRUE(step.smoothed.mean().isApprox(batch.mean.segment<4>(4 * k), 1e-9)) << "step " << k;
            EXPECT_TRUE(step.smoothed.covarianceLower().isApprox(batch.cov.block<4, 4>(4 * k, 4 * k), 1e-9))
                << "step " << k;
            ++k;
        }
    };
    check(linear, methods::linearized());
    check(derivative, methods::linearized());
    check(derivative, methods::unscented());
    check(Emrys::discretized(derivative), methods::unscented());
}

// A fixed-lag history of three steps keeps the newest three, and its smoothed estimates are the
// fixed-interval pass's at the same steps, since the backward step at k reads only the steps after
// it; it is the same arithmetic, so they agree exactly.
TEST(Smoothing, FixedLagMatchesFixedIntervalOverTheWindow)
{
    auto fullFilter = KalmanFilter{makeModel(), makeInitial()};
    auto lagFilter = KalmanFilter{makeModel(), makeInitial()};
    auto full = GaussianHistory<State>{};
    auto window = GaussianHistory<State>{Lag{3}};
    GaussianParams<State> const latest = runForward(fullFilter, full);
    full.smooth(latest);
    window.smooth(runForward(lagFilter, window));
    ASSERT_EQ(window.lag(), 3);
    ASSERT_EQ(window.size(), 3);

    auto expected = full.begin();
    std::advance(expected, stepCount - 3);
    for (auto const & step : window)
    {
        EXPECT_EQ(step.joint.filtered.mean(), expected->joint.filtered.mean());
        EXPECT_EQ(step.smoothed.mean(), expected->smoothed.mean());
        EXPECT_EQ(step.smoothed.covarianceLower(), expected->smoothed.covarianceLower());
        ++expected;
    }
    // The lagged estimate after each step: x_{k-3|k} at the window's front.
    EXPECT_EQ(window.front().smoothed.mean(), std::next(full.begin(), stepCount - 3)->smoothed.mean());
}

// A history takes its nodes from the allocator it is given, keeps it when copied or moved, and
// copies into another allocator's nodes with the allocator-extended constructor.
TEST(Smoothing, HistoryUsesItsAllocator)
{
    using Pmr = std::pmr::polymorphic_allocator<>;
    auto first = std::pmr::monotonic_buffer_resource{};
    auto second = std::pmr::monotonic_buffer_resource{};
    auto history = GaussianHistory<State, double, Pmr>{Lag{4}, Pmr{&first}};
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    static_cast<void>(runForward(filter, history));
    EXPECT_EQ(history.get_allocator(), Pmr{&first});

    auto const copy = GaussianHistory<State, double, Pmr>{history, Pmr{&second}};
    EXPECT_EQ(copy.get_allocator(), Pmr{&second});
    EXPECT_EQ(copy.lag(), 4);
    EXPECT_EQ(copy.size(), 4);
    EXPECT_EQ(copy.back().joint.propagated.mean(), history.back().joint.propagated.mean());

    GaussianHistory<State, double, Pmr> const plain = history;
    EXPECT_EQ(plain.get_allocator(), Pmr{&first});
    EXPECT_EQ(plain.size(), 4);

    auto const moved = GaussianHistory<State, double, Pmr>{std::move(history)};
    EXPECT_EQ(moved.get_allocator(), Pmr{&first});
    EXPECT_EQ(moved.size(), 4);
}

namespace
{

template <typename Space_, typename Scalar_>
struct HistoryAxis
{
    using Space = Space_;
    using Scalar = Scalar_;
};

template <typename Axis>
class GaussianHistoryAxes : public ::testing::Test
{};

// Each axis once: a fixed size in float, and a run-time size with a bound in double (#139).
using HistoryAxes = ::testing::Types<HistoryAxis<Linear<3>, float>, HistoryAxis<Linear<Eigen::Dynamic, 4>, double>>;
TYPED_TEST_SUITE(GaussianHistoryAxes, HistoryAxes);

}  // namespace

// The history and the backward step on a fixed, a dynamic, and a bounded linear space, and in float:
// each space's smoothed Gaussians match the plain recursion.
TYPED_TEST(GaussianHistoryAxes, MatchPlainEigenSmoothing)
{
    using Scalar = typename TypeParam::Scalar;
    using Matrix = typename PlainChain<Scalar>::Matrix;
    using Vector = typename PlainChain<Scalar>::Vector;
    Matrix F = Matrix::Identity(3, 3);
    F(0, 1) = Scalar(0.5);
    F(1, 2) = Scalar(0.25);
    Matrix const Q = Scalar(0.05) * Matrix::Identity(3, 3);
    Matrix const Rn = Scalar(0.2) * Matrix::Identity(3, 3);
    Vector const m0 = Vector::LinSpaced(3, Scalar(-1), Scalar(1));
    Matrix const P0 = Scalar(2) * Matrix::Identity(3, 3);
    expectGaussianHistoryMatchesPlainSmoother<typename TypeParam::Space, Scalar>(
        F,
        Q,
        Rn,
        m0,
        P0,
        std::is_same_v<Scalar, float> ? Scalar(2e-3) : Scalar(1e-11)
    );
}

// A propagation whose covariance is singular: the second coordinate has no prior variance and no process
// noise, so the propagated covariance is diag(p, 0). The history's gain, from an LDLT that leaves the zero
// pivot out, is the pseudo-inverse's answer here, and the smoothed Gaussians are finite and match the
// plain recursion with the pseudo-inverse; the second coordinate keeps its prior mean and no variance.
TEST(Smoothing, GaussianSmootherToleratesASemidefinitePropagation)
{
    using Matrix = PlainChain<double>::Matrix;
    Matrix F = Matrix::Identity(2, 2);
    F(0, 1) = 0.5;
    Matrix Q = Matrix::Zero(2, 2);
    Q(0, 0) = 0.1;
    Matrix P0 = Matrix::Zero(2, 2);
    P0(0, 0) = 1.0;
    Matrix const Rn = Matrix::Identity(2, 2);
    expectGaussianHistoryMatchesPlainSmoother<Linear<2>, double>(F, Q, Rn, Eigen::Vector2d{0.5, 2.0}, P0, 1e-11);
}

// A Gaussian history with no steps has nothing to smooth.
TEST(Smoothing, AnEmptyGaussianHistoryHasNothingToSmooth)
{
    auto history = GaussianHistory<State>{};
    history.smooth(makeInitial());
    EXPECT_TRUE(history.empty());
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// A fixed-lag history keeps at least one step, so a lag of zero is refused.
TEST(SmoothingDeathTest, AGaussianHistoryRefusesALagOfZero)
{
    EXPECT_DEATH(GaussianHistory<State>{Lag{0}}, "keeps at least one step");
}
#endif
