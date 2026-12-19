// The steps of the models on a Lie group ([group-models], [smoothing]): a fixed step caches the transition of a
// group-affine block in either frame, the invariant filter differentiates nothing, the smoother's step with
// carries::local() and carries::parent() is the invariant RTS smoother of van der Laan et al. (2020), written out from
// the paper's equations, the right-invariant one over differences in the parent frame, and a sigma-point method and a
// batched function factor a group block out.

#include "Models/group_problem.h"

using namespace EmrysTest::GroupModels;

// affine() on a group block: a fixed step caches the model's F over the pose's local differences, once, and its steps
// agree with a step that takes the Jacobian at each mean, at a mean far from where the cache was formed (decisions.md
// [affine-coordinates], [fixed-step-models]).
TEST(GroupModels, AFixedStepCachesTheTransitionOfAGroupAffineBlock)
{
    int calls = 0;
    int differentiated = 0;
    double const dt = 0.1;
    auto const fixed = Emrys::FixedStepModel{
        Emrys::blockwise(falling(calls, differentiated), Emrys::RandomWalk<Bias>{1e-6}),
        State{},
        dt,
        Emrys::stepCaches<Emrys::StepCaches::Noise | Emrys::StepCaches::Transition>
    };
    static_assert(decltype(fixed)::FixesTransition);
    Eigen::Matrix<double, 9, 9> f = Eigen::Matrix<double, 9, 9>::Identity();
    f.block<3, 3>(6, 3) = dt * Eigen::Matrix3d::Identity();
    EXPECT_LT((fixed.transition().topLeftCorner<9, 9>() - f).norm(), 1e-14);

    int const callsBefore = calls;
    auto const prior = GaussianParams<State>{priorMean(2.0), priorCovariance()};
    auto const cached = Emrys::propagate(prior, fixed);
    auto const eachStep = Emrys::propagate(
        methods::linearized(),
        prior,
        Emrys::blockwise(fallingEachStep(calls, differentiated), Emrys::RandomWalk<Bias>{1e-6}),
        dt
    );
    EXPECT_LT(Emrys::minus<State>(cached.mean(), eachStep.mean()).norm(), 1e-13);
    EXPECT_LT((full(cached) - full(eachStep)).norm(), 1e-13);
    // The cached step evaluates the function once, for the mean, and the step at the mean once more.
    EXPECT_EQ(calls - callsBefore, 2);
    EXPECT_EQ(differentiated, 0);
}

// The same in the parent frame: the cache holds F over the parent frame's differences, gravity's turn included.
TEST(GroupModels, AFixedStepCachesTheTransitionOfAGroupAffineBlockInTheParentFrame)
{
    int calls = 0;
    int differentiated = 0;
    double const dt = 0.1;
    auto const fixed = Emrys::FixedStepModel{
        Emrys::blockwise(falling<WorldBody>(calls, differentiated), Emrys::RandomWalk<Bias>{1e-6}),
        WorldState{},
        dt,
        Emrys::stepCaches<Emrys::StepCaches::Noise | Emrys::StepCaches::Transition>
    };
    static_assert(decltype(fixed)::FixesTransition);
    Eigen::Matrix3d gravityTurn;
    gravityTurn << 0.0, 9.81, 0.0, -9.81, 0.0, 0.0, 0.0, 0.0, 0.0;
    Eigen::Matrix<double, 9, 9> f = Eigen::Matrix<double, 9, 9>::Identity();
    f.block<3, 3>(6, 3) = dt * Eigen::Matrix3d::Identity();
    f.block<3, 3>(3, 0) = dt * gravityTurn;
    f.block<3, 3>(6, 0) = 0.5 * dt * dt * gravityTurn;
    EXPECT_LT((fixed.transition().topLeftCorner<9, 9>() - f).norm(), 1e-14);

    auto const prior = GaussianParams<WorldState>{priorMean(2.0), priorCovariance()};
    auto const cached = Emrys::propagate(prior, fixed);
    auto const eachStep = Emrys::propagate(
        methods::linearized(),
        prior,
        Emrys::blockwise(fallingEachStep<WorldBody>(calls, differentiated), Emrys::RandomWalk<Bias>{1e-6}),
        dt
    );
    EXPECT_LT(Emrys::minus<WorldState>(cached.mean(), eachStep.mean()).norm(), 1e-13);
    EXPECT_LT((full(cached) - full(eachStep)).norm(), 1e-13);
    EXPECT_EQ(differentiated, 0);
}

// The invariant filter's steps, by a model that writes its Jacobian and the built-in measurements, differentiate
// nothing: no call of the model's function is made in another scalar ([group-models]).
TEST(GroupModels, TheInvariantFilterDifferentiatesNothing)
{
    int calls = 0;
    int differentiated = 0;
    auto const motion = Emrys::blockwise(fallingEachStep(calls, differentiated), Emrys::RandomWalk<Bias>{1e-6});
    auto filter = Emrys::KalmanFilter{motion, GaussianParams<State>{priorMean(), priorCovariance()}};
    auto const sight = Emrys::observedInLocal<Body>(
        Eigen::Vector3d{4.0, 1.0, -2.0},
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const fix = Emrys::observedInParent<Body>(
        Eigen::Vector3d{0.3, -0.1, 0.2},
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    for (int k = 0; k < 5; ++k)
    {
        filter.propagate(0.1);
        ASSERT_TRUE(filter.update(Emrys::observe(sight, Eigen::Vector3d{3.0, 0.5, -1.0})).has_value());
        ASSERT_TRUE(
            filter
                .update(Emrys::observe(methods::iterated(methods::linearized()), fix, Eigen::Vector3d{1.0, -2.0, 0.4}))
                .has_value()
        );
    }
    EXPECT_GT(calls, 0);
    EXPECT_EQ(differentiated, 0);
}

// The Rauch-Tung-Striebel step on a group under each carry, against van der Laan et al. (2020) written out by hand:
// the left-invariant smoother over differences in the local frame, eqs. (10), (12), (33), (34), and the right-invariant
// one over differences in the parent frame, P^R = Ad P Ad^T at each estimate, eqs. (10), (12), (38), (39), taken back
// to the local ones at the smoothed mean.
TEST(GroupModels, TheSmootherUnderACarryIsTheInvariantRtsSmoother)
{
    auto const space = State{};
    StateMatrix a = StateMatrix::Identity();
    for (int i = 0; i < 12; ++i)
    {
        for (int j = 0; j < 12; ++j)
        {
            a(i, j) += 0.1 * std::cos(2.0 + 5.0 * i + 3.0 * j);
        }
    }
    StateMatrix const filteredCov = priorCovariance();
    StateMatrix const propagatedCov = a * filteredCov * a.transpose() + 0.01 * StateMatrix::Identity();
    StateMatrix const cross = filteredCov * a.transpose();
    StateMatrix const nextCov = 0.8 * propagatedCov;
    StateVector const filtered = priorMean(1.0);
    StateVector const propagated = priorMean(1.3);
    StateVector const next = priorMean(1.35);
    auto const joint = Emrys::PropagatedJoint<State>{
        GaussianParams<State>{space, filtered, filteredCov},
        GaussianParams<State>{space, propagated, propagatedCov},
        cross
    };
    auto const smoothedNext = GaussianParams<State>{space, next, nextCov};
    auto const covarianceOf = [](GaussianParams<State> const & g) {
        return StateMatrix{g.covarianceLower().selfadjointView<Eigen::Lower>()};
    };

    // L-IRTS: the gain, the correction in the local differences, and no move of either covariance.
    StateMatrix const gain = cross * propagatedCov.inverse();
    Emrys::DifferenceVector<State> const correction = Emrys::minus(space, next, propagated);
    StateVector const leftMean = Emrys::plus(space, filtered, gain * correction);
    StateMatrix const leftCov = filteredCov + gain * (nextCov - propagatedCov) * gain.transpose();
    auto const local = Emrys::smoothStep(joint, smoothedNext, carries::local());
    EXPECT_LT((local.mean() - leftMean).norm(), 1e-12);
    EXPECT_LT((covarianceOf(local) - leftCov).norm(), 1e-12);

    // R-IRTS: every covariance over differences in the parent frame, the correction log(X_s X^-1), and the step on the
    // left.
    StateMatrix const adFiltered = Emrys::adjoint(space, filtered);
    StateMatrix const adPropagated = Emrys::adjoint(space, propagated);
    StateMatrix const adNext = Emrys::adjoint(space, next);
    StateMatrix const filteredR = adFiltered * filteredCov * adFiltered.transpose();
    StateMatrix const propagatedR = adPropagated * propagatedCov * adPropagated.transpose();
    StateMatrix const crossR = adFiltered * cross * adPropagated.transpose();
    StateMatrix const nextR = adNext * nextCov * adNext.transpose();
    StateMatrix const gainR = crossR * propagatedR.inverse();
    Emrys::DifferenceVector<State> const correctionR = adPropagated * correction;
    // Exp(v) X = X Exp(Ad_X^-1 v).
    StateVector const rightMean = Emrys::plus(space, filtered, adFiltered.inverse() * gainR * correctionR);
    StateMatrix const smoothedR = filteredR + gainR * (nextR - propagatedR) * gainR.transpose();
    StateMatrix const adSmoothed = Emrys::adjoint(space, rightMean);
    StateMatrix const rightCov = adSmoothed.inverse() * smoothedR * adSmoothed.inverse().transpose();
    auto const parent = Emrys::smoothStep(joint, smoothedNext, carries::parent());
    EXPECT_LT((parent.mean() - rightMean).norm(), 1e-12);
    EXPECT_LT((covarianceOf(parent) - rightCov).norm(), 1e-10);

    // The two invariant smoothers' means are one, their covariances not, and the reset is neither.
    EXPECT_LT((leftMean - rightMean).norm(), 1e-12);
    EXPECT_GT((leftCov - rightCov).norm(), 1e-4);
    auto const reset = Emrys::smoothStep(joint, smoothedNext);
    EXPECT_GT((covarianceOf(reset) - leftCov).norm(), 1e-4);
    EXPECT_GT((covarianceOf(reset) - rightCov).norm(), 1e-4);

    // A history passes the carry to every step.
    Emrys::GaussianHistory<State> history;
    history.push(joint);
    history.smooth(smoothedNext, carries::parent());
    EXPECT_LT((covarianceOf(history.front().smoothed) - rightCov).norm(), 1e-10);
}

// A sigma-point method factors a group block that affine() names out of its transform: its points spread over the
// bias alone, and each point's Jacobian in the attitude is carried from the point's chart to the chart at the
// attitude's mean, and from the chart of the point's output to the chart at the output's mean
// (decisions.md [affine-coordinates]). On a group the factoring is not exact, as it is on a linear block; what it
// leaves out is of fourth order in the spread, the order at which the unscented transform over every coordinate
// errs, so its error falls sixteenfold as the covariance falls fourfold. Without the carry the error is of the same
// order but larger, more than twice the unscented transform's in this model, which the bound below refuses.
TEST(GroupModels, ASigmaPointMethodFactorsAGroupBlockOut)
{
    using Gyro = Composite<Attitude, Bias>;
    int calls = 0;
    double const dt = 1.0;
    auto const full = [](GaussianParams<Gyro> const & g) {
        return Emrys::DifferenceMatrix<Gyro>{g.covarianceLower().selfadjointView<Eigen::Lower>()};
    };
    auto const errors = [&](double scale) {
        auto const prior = gyroPrior(scale);
        auto const reference = Emrys::propagate(methods::gaussHermite<3>(), prior, gyro<false, false>(calls), dt);
        calls = 0;
        auto const spread = Emrys::propagate(methods::unscented(), prior, gyro<false, false>(calls), dt);
        int const spreadCalls = calls;
        calls = 0;
        auto const factored = Emrys::propagate(methods::unscented(), prior, gyro<true, false>(calls), dt);
        // Points over the bias alone: 2 * 3 + 1 of them, against 2 * 6 + 1 over every coordinate.
        EXPECT_EQ(spreadCalls, 13);
        EXPECT_EQ(calls, 7);
        EXPECT_LT(Emrys::minus<Gyro>(factored.mean(), spread.mean()).norm(), 1e-6);
        return std::pair{(full(factored) - full(reference)).norm(), (full(spread) - full(reference)).norm()};
    };
    auto const [wider, widerSpread] = errors(0.0016);
    auto const [narrower, narrowerSpread] = errors(0.0004);
    EXPECT_GT(wider / narrower, 12.0);
    EXPECT_GT(widerSpread / narrowerSpread, 12.0);
    EXPECT_LT(narrower, 2.0 * narrowerSpread);
}

// A batched function differentiated by the library is differentiated in the group block's own chart, as a function
// of one point is: the factored transform through it agrees with the one through the unbatched function.
TEST(GroupModels, ABatchedFunctionFactorsAGroupBlockOut)
{
    using Gyro = Composite<Attitude, Bias>;
    int calls = 0;
    auto const prior = gyroPrior(0.01);
    auto const one = Emrys::propagate(methods::unscented(), prior, gyro<true, false>(calls), 1.0);
    calls = 0;
    auto const batched = Emrys::propagate(methods::unscented(), prior, gyro<true, true>(calls), 1.0);
    EXPECT_EQ(calls, 1);
    EXPECT_LT(Emrys::minus<Gyro>(batched.mean(), one.mean()).norm(), 1e-13);
    EXPECT_LT((batched.covarianceLower() - one.covarianceLower()).norm(), 1e-13);
}
