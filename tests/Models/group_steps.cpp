// The steps of the models on a Lie group ([group-models]): a fixed step caches the transition of a group-affine block
// in either frame, the invariant filter differentiates nothing, and a sigma-point method and a batched function factor
// a group block out. The smoother is in group_smoothing.cpp.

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
