// FixedStepModel ([fixed-step-models], amending [continuous-time-noise]; [returned-jacobians]): the cached
// noise and transition are the closed form over the step, propagate(prior, model) matches propagate(method, prior,
// model, dt) under every method, over many steps and with inputs, a model caches no transition where the method or the
// model says not to, and a cached transition handles a periodic block across its seam. Headers under test:
// Models/ProcessModel.h.

#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <type_traits>

using Emrys::blockwise;
using Emrys::Composite;
using Emrys::ConstantAcceleration;
using Emrys::ConstantVelocity;
using Emrys::FixedStepModel;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::OrnsteinUhlenbeck;
using Emrys::RadiansPi;
using Emrys::RevertingTo;
using Emrys::StationaryVariance;
using Emrys::StepCaches;
using Emrys::TimeConstant;

namespace methods = Emrys::methods;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Acceleration : Linear<2>
{};

struct Bias : Linear<1>
{};

using State = Composite<Position, Velocity, Acceleration, Bias>;

using Vector7 = Eigen::Matrix<double, 7, 1>;
using Matrix7 = Eigen::Matrix<double, 7, 7>;

constexpr double jerkDensity = 0.3;  // jerk spectral density
constexpr double tau = 20.0;         // bias time constant
constexpr double biasVar = 0.04;     // bias stationary variance
constexpr double timeStep = 0.5;

Matrix7
makeCov()
{
    auto a = Matrix7{};
    for (int i = 0; i < 7; ++i)
    {
        for (int j = 0; j < 7; ++j)
        {
            a(i, j) = 0.1 * (i + 1) - 0.07 * j + (i == j ? 1.0 : 0.0);
        }
    }
    return a * a.transpose() / 4 + 0.1 * Matrix7::Identity();
}

GaussianParams<State>
makeState()
{
    return {State{}, Vector7{10.0, -5.0, 1.0, 2.0, 0.1, -0.2, 0.3}, makeCov()};
}

auto
makeModel()
{
    return blockwise(
        ConstantAcceleration<Position, Velocity, Acceleration>{jerkDensity},
        OrnsteinUhlenbeck<Bias>{TimeConstant{tau}, StationaryVariance{biasVar}}
    );
}

// The closed-form transition and process noise of makeModel() over timeStep.
Matrix7
transitionMatrix()
{
    Eigen::Matrix2d const i2 = Eigen::Matrix2d::Identity();
    Matrix7 f = Matrix7::Zero();
    f.block<2, 2>(0, 0) = i2;
    f.block<2, 2>(0, 2) = timeStep * i2;
    f.block<2, 2>(0, 4) = timeStep * timeStep / 2 * i2;
    f.block<2, 2>(2, 2) = i2;
    f.block<2, 2>(2, 4) = timeStep * i2;
    f.block<2, 2>(4, 4) = i2;
    f(6, 6) = std::exp(-timeStep / tau);
    return f;
}

Matrix7
processNoise()
{
    Eigen::Matrix2d const i2 = Eigen::Matrix2d::Identity();
    auto const chain = Eigen::Matrix3d{
        {std::pow(timeStep, 5) / 20, std::pow(timeStep, 4) / 8, std::pow(timeStep, 3) / 6},
        {std::pow(timeStep, 4) / 8, std::pow(timeStep, 3) / 3, timeStep * timeStep / 2},
        {std::pow(timeStep, 3) / 6, timeStep * timeStep / 2, timeStep}
    };
    Matrix7 noise = Matrix7::Zero();
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            noise.block<2, 2>(2 * i, 2 * j) = jerkDensity * chain(i, j) * i2;
        }
    }
    double const phi = std::exp(-timeStep / tau);
    noise(6, 6) = biasVar * (1 - phi * phi);
    return noise;
}

// The specific force an accelerometer reads, an uncertain input of the call, and gravity, a sure one.
struct SpecificForce : Linear<2>
{};

struct Gravity : Linear<2>
{};

// Velocity driven by a measured acceleration plus a known gravity vector; the accelerometer's noise
// is the uncertainty, so the model adds none.
template <typename P, typename V>
auto
accelerometerDriven()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            Eigen::Matrix<T, 2, 1> const a =
                Emrys::block<SpecificForce>(inSpace, x) + Emrys::block<Gravity>(inSpace, x).template cast<T>();
            Emrys::block<P>(outSpace, y) =
                Emrys::block<P>(inSpace, x) + T(dt) * Emrys::block<V>(inSpace, x) + T(dt * dt / 2) * a;
            Emrys::block<V>(outSpace, y) = Emrys::block<V>(inSpace, x) + T(dt) * a;
            return y;
        },
        Emrys::reads(Emrys::path<P>, Emrys::path<V>, Emrys::path<SpecificForce>, Emrys::path<Gravity>),
        Emrys::writes(Emrys::path<P>, Emrys::path<V>)
    );
}

template <typename Method>
class FixedStepMethodTest : public ::testing::Test
{};

using Methods = ::testing::Types<methods::Linearized, methods::Unscented<>>;

}  // namespace

TYPED_TEST_SUITE(FixedStepMethodTest, Methods);

// The model deduces its type, caches from stepCaches<...>, keeps its step, model, and method, and
// caches the closed-form noise and, under Linearized, the closed-form transition from the model's
// transition().
TEST(FixedStepModel, CachesTheClosedFormNoiseAndTransition)
{
    constexpr StepCaches both = StepCaches::Noise | StepCaches::Transition;
    auto const model = FixedStepModel{makeModel(), State{}, timeStep, Emrys::stepCaches<both>};
    static_assert(std::is_same_v<
                  decltype(model),
                  FixedStepModel<State, decltype(makeModel()), methods::Linearized, double, both> const>);
    static_assert(
        Emrys::isFixedStep<std::remove_const_t<decltype(model)>> && !Emrys::isFixedStep<decltype(makeModel())>
    );
    static_assert(decltype(model)::CachesTransition);
    EXPECT_EQ(model.timeStep(), timeStep);
    EXPECT_LT((model.noise() - processNoise()).norm(), 1e-14);
    EXPECT_LT((model.transition() - transitionMatrix()).norm(), 1e-14);
    EXPECT_TRUE(model.partitions(State{}));

    Vector7 const x = makeState().mean();
    EXPECT_EQ(model.propagate(State{}, x), Emrys::propagate(State{}, x, makeModel(), timeStep));

    auto const unscented =
        FixedStepModel{makeModel(), State{}, timeStep, methods::unscented<0.5>(), Emrys::stepCaches<StepCaches::Noise>};
    static_assert(!decltype(unscented)::CachesTransition);
    static_assert(std::is_same_v<decltype(unscented)::MethodType, methods::Unscented<0.5>>);
    EXPECT_EQ(unscented.method().alpha, 0.5);
    EXPECT_LT((unscented.noise() - processNoise()).norm(), 1e-14);
}

// A model built by hand holds no cache unless told; propagate() and propagateJoint() compute what they
// read for the call, and give what a model holding it gives, bitwise.
TEST(FixedStepModel, HoldsNoCacheByDefaultAndPropagatesWithout)
{
    auto const bare = FixedStepModel{makeModel(), State{}, timeStep};
    static_assert(std::is_same_v<
                  decltype(bare),
                  FixedStepModel<State, decltype(makeModel()), methods::Linearized, double, StepCaches::None> const>);
    static_assert(!decltype(bare)::HoldsNoise && !decltype(bare)::CachesTransition && decltype(bare)::FixesTransition);

    auto const held =
        FixedStepModel{makeModel(), State{}, timeStep, Emrys::stepCaches<StepCaches::Noise | StepCaches::Transition>};
    auto const prior = makeState();
    auto const propagated = Emrys::propagate(prior, bare);
    auto const expected = Emrys::propagate(prior, held);
    EXPECT_EQ(propagated.mean(), expected.mean());
    EXPECT_EQ(propagated.covarianceLower(), expected.covarianceLower());

    auto const joint = Emrys::propagateJoint(prior, bare);
    auto const expectedJoint = Emrys::propagateJoint(prior, held);
    EXPECT_EQ(joint.propagated.covarianceLower(), expectedJoint.propagated.covarianceLower());
    EXPECT_EQ(joint.cross, expectedJoint.cross);
}

// A filter's method parameter defaults to DefaultMethodFor its model, the model's own for a fixed
// step, and its constructor takes a MethodFor, which is ModelsMethod for a fixed step, so that a
// filter's type and a function forwarding its constructor's arguments can be spelled.
using Continuous = decltype(makeModel());
using FixedUnscented = FixedStepModel<State, Continuous, methods::Unscented<0.5>>;
static_assert(std::is_same_v<Emrys::DefaultMethodFor<Continuous>, methods::Linearized>);
static_assert(std::is_same_v<Emrys::DefaultMethodFor<FixedUnscented>, methods::Unscented<0.5>>);
static_assert(std::is_same_v<Emrys::MethodFor<Continuous, methods::Unscented<>>, methods::Unscented<>>);
static_assert(std::is_same_v<Emrys::MethodFor<FixedUnscented, methods::Unscented<0.5>>, Emrys::ModelsMethod>);

// Over twenty steps, propagating by the fixed-step model matches propagating by the method over the
// step. Linearized takes its cached transition, as the continuous propagation takes the model's
// transition(), so the two agree to rounding; the other methods take the same path with the same noise.
TYPED_TEST(FixedStepMethodTest, PropagationMatchesTheContinuousModel)
{
    auto const model = FixedStepModel{makeModel(), State{}, timeStep, TypeParam{}};
    GaussianParams<State> fixed = makeState();
    GaussianParams<State> continuous = makeState();
    for (int k = 0; k < 20; ++k)
    {
        fixed = Emrys::propagate(fixed, model);
        continuous = Emrys::propagate(TypeParam{}, continuous, makeModel(), timeStep);
    }
    double const scale = continuous.covarianceLower().norm();
    EXPECT_LT((fixed.mean() - continuous.mean()).norm(), 1e-12 * continuous.mean().norm());
    EXPECT_LT((fixed.covarianceLower() - continuous.covarianceLower()).norm(), 1e-12 * scale);
    EXPECT_EQ(fixed.covarianceLower(), fixed.covarianceLower().transpose());
}

// With an uncertain input (an accelerometer reading) and a known one (gravity), the propagation goes
// through the transform under every method, with the cached noise, and matches the continuous one
// exactly, since the arithmetic is the same.
TYPED_TEST(FixedStepMethodTest, PropagationTakesUncertainAndKnownInputs)
{
    using Inertial = Composite<Position, Velocity, Bias>;
    using Vector5 = Eigen::Matrix<double, 5, 1>;
    using Matrix5 = Eigen::Matrix<double, 5, 5>;
    auto const x = GaussianParams<Inertial>{
        Inertial{},
        Vector5{10.0, -5.0, 1.0, 2.0, 0.3},
        Matrix5{makeCov().topLeftCorner<5, 5>()}
    };
    auto const accelerometer =
        GaussianParams<SpecificForce>{Eigen::Vector2d{0.4, 9.6}, Eigen::Matrix2d{{0.02, 0.005}, {0.005, 0.03}}};
    auto const gravity = Emrys::sure<Gravity>(Eigen::Vector2d{0.0, -9.8});
    auto const continuous = blockwise(
        accelerometerDriven<Position, Velocity>(),
        OrnsteinUhlenbeck<Bias>{TimeConstant{tau}, StationaryVariance{biasVar}}
    );
    auto const model = FixedStepModel{continuous, Inertial{}, timeStep, TypeParam{}};

    auto const fixed = Emrys::propagate(x, model, accelerometer, gravity);
    auto const expected = Emrys::propagate(TypeParam{}, x, continuous, timeStep, accelerometer, gravity);
    EXPECT_EQ(fixed.mean(), expected.mean());
    EXPECT_EQ(fixed.covarianceLower(), expected.covarianceLower());

    auto const step = Emrys::fixedStep(continuous, timeStep, TypeParam{});
    auto const unbound = Emrys::propagate(x, step, accelerometer, gravity);
    EXPECT_EQ(unbound.mean(), fixed.mean());
    EXPECT_EQ(unbound.covarianceLower(), fixed.covarianceLower());
}

// propagate() and propagateJoint() given fixedStep()'s result bind it to the prior's space and scalar,
// as a filter does, and propagate as the FixedStepModel over them built by hand, bitwise; a float
// prior binds a step given as a double in float.
TEST(FixedStepModel, AnUnboundStepBindsToThePrior)
{
    auto const prior = makeState();
    auto const step = Emrys::fixedStep(makeModel(), timeStep);
    auto const byHand = FixedStepModel{makeModel(), State{}, timeStep};
    auto const propagated = Emrys::propagate(prior, step);
    auto const expected = Emrys::propagate(prior, byHand);
    EXPECT_EQ(propagated.mean(), expected.mean());
    EXPECT_EQ(propagated.covarianceLower(), expected.covarianceLower());

    auto const joint = Emrys::propagateJoint(prior, step);
    auto const expectedJoint = Emrys::propagateJoint(prior, byHand);
    EXPECT_EQ(joint.propagated.mean(), expectedJoint.propagated.mean());
    EXPECT_EQ(joint.cross, expectedJoint.cross);

    auto const single = blockwise(
        ConstantAcceleration<Position, Velocity, Acceleration, float>{static_cast<float>(jerkDensity)},
        Emrys::Constant<Bias>{}
    );
    auto const priorf = GaussianParams<State, float>{State{}, prior.mean().cast<float>(), makeCov().cast<float>()};
    auto const propagatedf = Emrys::propagate(priorf, Emrys::fixedStep(single, timeStep));
    static_assert(std::is_same_v<decltype(propagatedf), GaussianParams<State, float> const>);
    auto const expectedf = Emrys::propagate(
        priorf,
        FixedStepModel<State, decltype(single), methods::Linearized, float>{single, State{}, timeStep}
    );
    EXPECT_EQ(propagatedf.mean(), expectedf.mean());
    EXPECT_EQ(propagatedf.covarianceLower(), expectedf.covarianceLower());
}

// A constant-rate heading on a periodic block: the cached transition, from the model's transition(), carries
// a mean across the seam at pi as the transform at the mean does, and the mean comes back wrapped.
TEST(FixedStepModel, ACachedTransitionWrapsAPeriodicBlock)
{
    struct Heading : RadiansPi<1>
    {};

    struct Rate : Linear<1>
    {};

    using Turning = Composite<Heading, Rate>;
    auto const continuous = ConstantVelocity<Heading, Rate>{0.01};
    auto const model = FixedStepModel{continuous, Turning{}, timeStep};
    static_assert(decltype(model)::FixesTransition);
    auto const x =
        GaussianParams<Turning>{Turning{}, Eigen::Vector2d{3.0, 0.6}, Eigen::Matrix2d{{0.01, 0.002}, {0.002, 0.04}}};

    auto const fixed = Emrys::propagate(x, model);
    auto const expected = Emrys::propagate(methods::linearized(), x, continuous, timeStep);
    EXPECT_NEAR(fixed.mean()(0), 3.3 - 2 * std::numbers::pi, 1e-14);
    EXPECT_LT((fixed.mean() - expected.mean()).norm(), 1e-14);
    EXPECT_LT((fixed.covarianceLower() - expected.covarianceLower()).norm(), 1e-14);
}

namespace
{

// A bias that reverts to an offset, held by a Constant block or given as an input of the call.
struct BiasOffset : Linear<1>
{};

}  // namespace

// An Ornstein-Uhlenbeck block about a mean propagates over a fixed step as over the same step given
// to propagate(), under every method, with the mean a block of the state and with it a sure input.
TYPED_TEST(FixedStepMethodTest, OrnsteinUhlenbeckAboutAMeanPropagatesAsTheContinuousModel)
{
    using Biased = Composite<Bias, BiasOffset>;
    auto const reverting =
        OrnsteinUhlenbeck<Bias, RevertingTo<BiasOffset>>{TimeConstant{tau}, StationaryVariance{biasVar}};
    auto const x =
        GaussianParams<Biased>{Biased{}, Eigen::Vector2d{0.3, -0.5}, Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.1}}};
    auto const continuous = blockwise(reverting, Emrys::Constant<BiasOffset>{});
    auto const model = FixedStepModel{continuous, Biased{}, timeStep, TypeParam{}};
    auto expected = Emrys::propagate(TypeParam{}, x, continuous, timeStep);
    for (int k = 0; k < 3; ++k)
    {
        expected = Emrys::propagate(TypeParam{}, expected, continuous, timeStep);
    }
    auto fixed = Emrys::propagate(x, model);
    for (int k = 0; k < 3; ++k)
    {
        fixed = Emrys::propagate(fixed, model);
    }
    EXPECT_LT((fixed.mean() - expected.mean()).norm(), 1e-12);
    EXPECT_LT((fixed.covarianceLower() - expected.covarianceLower()).norm(), 1e-12);

    using Alone = Composite<Bias>;
    auto const lone =
        GaussianParams<Alone>{Alone{}, Eigen::Matrix<double, 1, 1>{0.3}, Eigen::Matrix<double, 1, 1>{0.2}};
    auto const offset = Emrys::sure<BiasOffset>(Eigen::Matrix<double, 1, 1>{-0.5});
    auto const step = FixedStepModel{reverting, Alone{}, timeStep, TypeParam{}};
    auto const fixedInput = Emrys::propagate(lone, step, offset);
    auto const expectedInput = Emrys::propagate(TypeParam{}, lone, reverting, timeStep, offset);
    double const phi = std::exp(-timeStep / tau);
    EXPECT_LT(std::abs(fixedInput.mean()(0) - (phi * 0.3 - (1 - phi) * 0.5)), 1e-12);
    EXPECT_LT((fixedInput.mean() - expectedInput.mean()).norm(), 1e-12);
    EXPECT_LT((fixedInput.covarianceLower() - expectedInput.covarianceLower()).norm(), 1e-12);
}

// A process model whose function writes its Jacobians by block, writesJacobians() ([returned-jacobians]),
// propagates under Linearized as the closed form F P F', and a step that reads its value alone,
// propagate(), asks it for no Jacobian. It lives here, not in models.cpp, where MSVC 19.50 crashes
// (C1001) on such a model.
TEST(FixedStepModel, AFunctionWritesTheJacobiansAskedFor)
{
    using Track = Composite<Position, Velocity>;
    int asked = 0;
    int calls = 0;
    auto const model = Emrys::blockwise(
        Emrys::processModel(
            [&](auto const & inSpace, auto const &, auto const & x, double dt, auto & y) {
                ++calls;
                Emrys::value(y) = Emrys::block<Position>(inSpace, x) + dt * Emrys::block<Velocity>(inSpace, x);
                if (Emrys::wantsJacobian<Position>(y))
                {
                    ++asked;
                    Emrys::jacobian<Position>(y) = Eigen::Matrix2d::Identity();
                }
                if (Emrys::wantsJacobian<Velocity>(y))
                {
                    Emrys::jacobian<Velocity>(y) = dt * Eigen::Matrix2d::Identity();
                }
            },
            Emrys::writesJacobians(),
            Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
            Emrys::writes(Emrys::path<Position>)
        ),
        Emrys::Constant<Velocity>{}
    );
    Eigen::Matrix4d a;
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            a(i, j) = 0.3 * std::sin(1.0 + 2.0 * i + 3.0 * j);
        }
    }
    auto const x = GaussianParams<Track>{
        Track{},
        Eigen::Vector4d{1.0, -2.0, 0.5, 0.25},
        Eigen::Matrix4d{a * a.transpose() + 0.1 * Eigen::Matrix4d::Identity()}
    };
    Eigen::Matrix4d f = Eigen::Matrix4d::Identity();
    f.topRightCorner<2, 2>() = timeStep * Eigen::Matrix2d::Identity();

    auto const propagated = Emrys::propagate(methods::linearized(), x, model, timeStep);
    Eigen::Matrix4d const p = x.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::Matrix4d const cov = propagated.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((propagated.mean() - f * x.mean()).norm(), 1e-12);
    EXPECT_LT((cov - f * p * f.transpose()).norm(), 1e-12);
    EXPECT_EQ(asked, calls);
    EXPECT_GE(calls, 1);

    int const askedBefore = asked;
    Eigen::Vector4d const moved = Emrys::propagate(Track{}, x.mean(), model, timeStep);
    EXPECT_LT((moved - f * x.mean()).norm(), 1e-12);
    EXPECT_EQ(asked, askedBefore);
}
