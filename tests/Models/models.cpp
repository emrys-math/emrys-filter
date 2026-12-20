// ProcessModel ([additive-noise], [continuous-time-noise], [unused-blocks]): blocks compose the transition and the
// noise and must partition the state, the partition is known from the types, a composition has its parts' scalar, a
// constant-velocity block takes a density matrix, and a random walk on an attitude propagates. The measurements are
// in model_measurements.cpp, and each method's propagation in model_methods.cpp, model_methods_unscented.cpp, and
// ornstein_uhlenbeck_unscented.cpp.

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <Eigen/LU>

#include <gtest/gtest.h>

#include "Models/models_problem.h"

#include <cmath>
#include <functional>
#include <memory_resource>
#include <numbers>
#include <span>
#include <type_traits>

using Emrys::additiveNoise;
using Emrys::block;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::Constant;
using Emrys::ConstantAcceleration;
using Emrys::ConstantVelocity;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::OrnsteinUhlenbeck;
using Emrys::path;
using Emrys::RandomWalk;
using Emrys::reads;
using Emrys::RevertingTo;
using Emrys::TagPath;
using Emrys::Zero;

namespace methods = Emrys::methods;
using namespace EmrysTest::Models;

namespace
{

// The bias part of makeModel() with no Jacobian of its own and its noise over timeStep fixed, so that
// a model with it is differentiated, and holds timeStep, which only fixedStep() takes ([fixed-step-models]).
auto
untransitioned()
{
    double const phi = std::exp(-timeStep / tau);
    return Emrys::processModel(
        []<typename T>(auto const &, auto const &, auto const & x, double dt) {
            return Eigen::Matrix<T, 1, 1>{T(std::exp(-dt / tau)) * x};
        },
        reads(path<Bias>),
        Emrys::writes(path<Bias>),
        additiveNoise(
            GaussianParams<Linear<1>>{
                Eigen::Matrix<double, 1, 1>::Zero(),
                Eigen::Matrix<double, 1, 1>{biasVar * (1 - phi * phi)}
            }
        )
    );
}

// Whether a fixed step over a process model has a fixed transition matrix in State, which it can cache.
template <typename Model>
constexpr bool hasTransition = Emrys::FixedStepModel<State, Model>::FixesTransition;

}  // namespace

// A blockwise model of a constant-acceleration model and an Ornstein-Uhlenbeck bias steps by the
// closed-form transition and has the closed-form discretized noise, and its parts write the whole
// state.
TEST(ProcessModel, PartsComposeTheTransitionAndNoise)
{
    auto const model = makeModel();
    Vector7 const x = makeState().mean();
    EXPECT_LT((Emrys::propagate(State{}, x, model, timeStep) - transitionMatrix() * x).norm(), 1e-14);
    auto const fixed = Emrys::FixedStepModel{model, State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>};
    EXPECT_LT((fixed.noise() - processNoise()).norm(), 1e-14);
    EXPECT_TRUE(model.partitions(State{}));
}

// A fixed step caches the closed-form transition matrix when every part is affine and returns its
// Jacobian, and a model with a part that gives none caches none, so its Linearized propagation
// differentiates the model.
TEST(ProcessModel, TransitionMatrixFromTheParts)
{
    EXPECT_LT(
        (Emrys::FixedStepModel{makeModel(), State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Transition>}
             .transition()
         - transitionMatrix())
            .norm(),
        1e-15
    );

    auto const evaluated =
        blockwise(ConstantAcceleration<Position, Velocity, Acceleration>{jerkDensity}, untransitioned());
    static_assert(hasTransition<decltype(makeModel())> && !hasTransition<decltype(evaluated)>);
    auto const x = makeState();
    auto const propagated = Emrys::propagate(x, Emrys::fixedStep(evaluated, timeStep, methods::linearized()));
    Matrix7 const f = transitionMatrix();
    EXPECT_LT((propagated.mean() - f * x.mean()).norm(), 1e-12);
    EXPECT_LT(
        (propagated.covarianceLower() - (f * x.covarianceLower() * f.transpose() + processNoise())).norm(),
        1e-12
    );
}

// partitions() is false when a block is missing; two parts writing one block is a compile error
// (tests/Models/compile_errors.cpp, COMPOSE_WRITES_TWICE).
TEST(ProcessModel, PartsMustPartitionTheState)
{
    auto const missingBias = ConstantAcceleration<Position, Velocity, Acceleration>{jerkDensity};
    EXPECT_FALSE(missingBias.partitions(State{}));
}

// A model over a fixed-size space is checked from its types, so that a propagation with a missing
// block fails to compile in every build; a resizable space leaves the check to run time.
TEST(ProcessModel, PartitionKnownFromTheTypes)
{
    using Emrys::internal::StaticPartition;
    using Full = decltype(makeModel());
    using Missing = ConstantAcceleration<Position, Velocity, Acceleration>;
    using Evaluated =
        decltype(blockwise(ConstantAcceleration<Position, Velocity, Acceleration>{jerkDensity}, untransitioned()));
    static_assert(Full::staticPartition<State>() == StaticPartition::holds);
    static_assert(Missing::staticPartition<State>() == StaticPartition::fails);
    static_assert(Evaluated::staticPartition<State>() == StaticPartition::holds);

    struct Extra : Linear<Eigen::Dynamic, 4>
    {};

    using Resizable = Composite<Position, Velocity, Acceleration, Bias, Extra>;
    auto const allConstant = blockwise(
        Constant<Position>{},
        Constant<Velocity>{},
        Constant<Acceleration>{},
        Constant<Bias>{},
        Constant<Extra>{}
    );
    static_assert(decltype(allConstant)::staticPartition<Resizable>() == StaticPartition::unknown);
    EXPECT_TRUE(allConstant.partitions(Resizable{}));

    // A model that writes nothing partitions only an empty space; a step not yet bound, its model's.
    EXPECT_FALSE(Emrys::NoProcessModel{}.partitions(Resizable{}));
    EXPECT_TRUE(Emrys::fixedStep(makeModel(), timeStep).partitions(State{}));
    EXPECT_FALSE(Emrys::fixedStep(Missing{jerkDensity}, timeStep).partitions(State{}));
}

// A blockwise model's scalar is the one its parts state, through a nested blockwise model too; a part that
// states none, such as Constant, joins any, and a blockwise model of parts that state none has double.
TEST(ProcessModel, ACompositionHasItsPartsScalar)
{
    using Single = decltype(blockwise(
        blockwise(Constant<Bias>{}, RandomWalk<Acceleration, float>{0.1f}),
        ConstantVelocity<Position, Velocity, float>{0.1f}
    ));
    static_assert(std::is_same_v<Single::Scalar, float>);

    using Unstated = decltype(blockwise(Constant<Position>{}, Constant<Velocity>{}));
    static_assert(std::is_same_v<Unstated::Scalar, double>);
    auto const joined = blockwise(
        blockwise(Constant<Position>{}, Constant<Velocity>{}),
        RandomWalk<Acceleration, float>{0.1f},
        Constant<Bias>{}
    );
    static_assert(std::is_same_v<decltype(joined)::Scalar, float>);
    EXPECT_TRUE(joined.partitions(State{}));
}

// ConstantVelocity takes a full acceleration spectral density matrix and nested tag paths, giving
// the Q = [T^3/3, T^2/2; T^2/2, T] times density blocks and the right propagation.
TEST(ProcessModel, ConstantVelocityWithADensityMatrix)
{
    // White-noise acceleration correlated across axes, on a nested path.
    struct Platform : Composite<Position, Velocity>
    {};

    using Nested = Composite<Bias, Platform>;
    auto const density = Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.1}};
    auto const model = blockwise(
        ConstantVelocity<TagPath<Platform, Position>, TagPath<Platform, Velocity>>{density},
        RandomWalk<Bias>{0.01}
    );
    ASSERT_TRUE(model.partitions(Nested{}));
    auto const noise =
        Emrys::FixedStepModel{model, Nested{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise();
    EXPECT_NEAR(noise(0, 0), 0.01 * timeStep, 1e-15);
    EXPECT_LT((noise.block<2, 2>(1, 1) - std::pow(timeStep, 3) / 3 * density).norm(), 1e-15);
    EXPECT_LT((noise.block<2, 2>(1, 3) - timeStep * timeStep / 2 * density).norm(), 1e-15);
    EXPECT_LT((noise.block<2, 2>(3, 3) - timeStep * density).norm(), 1e-15);
    auto const x = Eigen::Matrix<double, 5, 1>{0.5, 1.0, 2.0, -1.0, 3.0};
    Eigen::Matrix<double, 5, 1> const moved = Emrys::propagate(Nested{}, x, model, timeStep);
    EXPECT_EQ(moved, (Eigen::Matrix<double, 5, 1>{0.5, 1.0 - timeStep, 2.0 + 3.0 * timeStep, -1.0, 3.0}));
}

// A random walk takes a block whose differences have another size than its values
// ([continuous-time-noise]): on a quaternion attitude it holds the four values and adds Q_c T to the three rotation
// vector rows, so the linearized and unscented propagations keep the mean and add the noise.
TEST(ProcessModel, RandomWalkOnAnAttitude)
{
    struct Attitude : Emrys::UnitQuaternion<>
    {};

    using Oriented = Composite<Attitude, Bias>;
    auto const density = Eigen::Matrix3d{{0.2, 0.05, 0.0}, {0.05, 0.1, 0.02}, {0.0, 0.02, 0.3}};
    auto const model = blockwise(RandomWalk<Attitude>{density}, RandomWalk<Bias>{0.01});
    static_assert(RandomWalk<Attitude>::Dimension == 3);
    EXPECT_EQ(RandomWalk<Attitude>{density}.spectralDensity(), density);
    static_assert(decltype(model)::staticPartition<Oriented>() == Emrys::internal::StaticPartition::holds);

    Eigen::Matrix4d expectedNoise = Eigen::Matrix4d::Zero();
    expectedNoise.topLeftCorner<3, 3>() = timeStep * density;
    expectedNoise(3, 3) = 0.01 * timeStep;
    auto const fixed = Emrys::FixedStepModel{
        model,
        Oriented{},
        timeStep,
        Emrys::stepCaches<Emrys::StepCaches::Noise | Emrys::StepCaches::Transition>
    };
    EXPECT_LT((fixed.noise() - expectedNoise).norm(), 1e-15);
    EXPECT_EQ(fixed.transition(), Eigen::Matrix4d::Identity());

    auto const mean = Eigen::Matrix<double, 5, 1>{0.5, 0.5, 0.5, 0.5, 0.2};
    Eigen::Matrix4d const cov =
        Eigen::Matrix4d{{0.04, 0.01, 0.0, 0.0}, {0.01, 0.05, 0.0, 0.0}, {0.0, 0.0, 0.03, 0.0}, {0.0, 0.0, 0.0, 0.1}};
    auto const x = GaussianParams<Oriented>{mean, cov};
    auto const linearized = Emrys::propagate(methods::linearized(), x, model, timeStep);
    EXPECT_EQ(linearized.mean(), mean);
    EXPECT_LT((linearized.covarianceLower() - (cov + expectedNoise)).norm(), 1e-15);
    auto const unscented = Emrys::propagate(methods::unscented(), x, model, timeStep);
    EXPECT_LT((unscented.mean() - mean).norm(), 1e-12);
    EXPECT_LT((unscented.covarianceLower() - (cov + expectedNoise)).norm(), 1e-12);
}

// A process model's blocks cover the space's coordinates exactly once; a block whose rows fall
// outside the space fails the check, whatever the rest cover.
TEST(ProcessModel, RowsOutsideTheSpaceFailThePartition)
{
    auto coverage = Emrys::internal::RowCoverage<Linear<3>>{Linear<3>{}};
    coverage.push_back(Emrys::BlockRows{0, 3});
    EXPECT_TRUE(coverage.partitioned());
    coverage.push_back(Emrys::BlockRows{2, 2});
    EXPECT_FALSE(coverage.partitioned());
}

// The scalar of the form about zero is still its second argument, and the form about a mean takes it third.
static_assert(std::is_same_v<OrnsteinUhlenbeck<Bias, float>::Scalar, float>);
static_assert(std::is_same_v<OrnsteinUhlenbeck<Drift, RevertingTo<DriftOffset>>::Scalar, double>);
static_assert(std::is_same_v<OrnsteinUhlenbeck<Drift, RevertingTo<DriftOffset>, float>::Scalar, float>);
