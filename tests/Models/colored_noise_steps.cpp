// ColoredNoise under every propagation method, over a fixed step, and in float: the model is affine, so the
// unscented and cubature propagations and a FixedStepModel give the linearized one's, and a float model agrees with the
// double one to float's rounding. Headers under test: Models/ColoredNoise.h, Models/ProcessModel.h. The evidence for
// [colored-noise], with colored_noise.cpp.

#include "Models/colored_noise_problem.h"

#include <type_traits>

using namespace EmrysTest::Colored;

// The model is affine, so every method propagates it alike, and a fixed step gives the general step's result.
TEST(ColoredNoise, PropagatesAlikeUnderEveryMethodAndOverAFixedStep)
{
    double const dt = 0.3;
    auto const model = Emrys::blockwise(RandomWalk<Position>{0.05}, gyroError());
    auto const prior = GaussianParams<State>{State{}, priorMean(), priorCovariance()};
    auto const linearized = Emrys::propagate(methods::linearized(), prior, model, dt);
    auto const check = [&](auto const & method) {
        auto const propagated = Emrys::propagate(method, prior, model, dt);
        EXPECT_LT((propagated.mean() - linearized.mean()).norm(), 1e-12);
        EXPECT_LT((covarianceOf(propagated) - covarianceOf(linearized)).norm(), 1e-12);
    };
    check(methods::unscented());
    check(methods::cubature());

    auto const fixedStep = FixedStepModel{model, State{}, dt};
    auto const fixed = Emrys::propagate(prior, fixedStep);
    EXPECT_LT((fixed.mean() - linearized.mean()).norm(), 1e-14);
    EXPECT_LT((covarianceOf(fixed) - covarianceOf(linearized)).norm(), 1e-14);
}

// A ColoredNoise in float computes in float, from pieces given in double, and agrees with the same model in double,
// relative to the size of the mean and of the covariance, over a short step and a long one. The difference is of the
// order of float's rounding, below 1e-7 in both, and the bound sits more than ten times above it.
TEST(ColoredNoise, FloatAgreesWithDouble)
{
    auto const single = ColoredNoise<GyroError, float>{
        RandomWalk<>{walkDensity},
        OuProcess<>{TimeConstant{slowTime}, StationaryVariance{slowVariance}},
        weighted(
            DampedOscillator<>{NaturalFrequency{frequency}, DampingRatio{damping}, StationaryVariance{swingVariance}},
            1.0,
            0.3
        ),
        weighted(
            Emrys::ouCascade(
                OuProcess<>{TimeConstant{topTime}, StationaryVariance{topVariance}},
                OuProcess<>{TimeConstant{middleTime}, StationaryVariance{middleVariance}},
                RandomWalk<>{bottomDensity}
            ),
            1.0,
            0.5,
            0.25
        ),
        Emrys::ouCascade(OuProcess<>{TimeConstant{upperTime}, StationaryVariance{upperVariance}}, Constant<>{})
    };
    static_assert(std::is_same_v<decltype(single)::Scalar, float>);
    auto const floatModel = Emrys::blockwise(RandomWalk<Position, float>{0.05f}, single);
    auto const doubleModel = Emrys::blockwise(RandomWalk<Position>{0.05}, gyroError());
    auto const floatPrior = GaussianParams<State, float>{
        State{},
        Eigen::Matrix<float, HandSize, 1>{priorMean().cast<float>()},
        Eigen::Matrix<float, HandSize, HandSize>{priorCovariance().cast<float>()}
    };
    auto const doublePrior = GaussianParams<State>{State{}, priorMean(), priorCovariance()};
    for (float const dt : {0.05f, 3.0f})
    {
        auto const inFloat = Emrys::propagate(methods::linearized(), floatPrior, floatModel, dt);
        auto const inDouble = Emrys::propagate(methods::linearized(), doublePrior, doubleModel, double(dt));
        HandVector const mean = inFloat.mean().cast<double>();
        HandMatrix const covariance = covarianceOf(inFloat).cast<double>();
        EXPECT_LT((mean - inDouble.mean()).norm(), 1e-6 * inDouble.mean().norm()) << dt;
        EXPECT_LT((covariance - covarianceOf(inDouble)).norm(), 1e-6 * covarianceOf(inDouble).norm()) << dt;
    }
}
