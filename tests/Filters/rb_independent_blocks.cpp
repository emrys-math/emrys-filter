// RbParticleFilter::propagate() where the model moves the sampled block by itself ([rb-particle-filter]): the types say
// so of a blockwise model none of whose parts takes the rest into the block (internal::stepsBlockAlone()), each
// particle is then its own step plus the noise's draw, by a root of the noise's covariance alone, and each particle's
// Gaussian is a Kalman filter's over the rest, whatever the draw, under both covariance forms, with the methods that
// linearize and that sample points, over a fixed step and a given one. Headers under test: Filters/RbParticleFilter.h,
// Models/ProcessModel.h, Distributions/Conditionals.h.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <Eigen/Cholesky>

#include <gtest/gtest.h>

#include <random>

using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::drawParticleGaussian;
using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::PerPointCovariance;
using Emrys::RandomWalk;
using Emrys::RbParticleFilter;
using Emrys::SharedCovariance;
using Emrys::internal::stepsBlockAlone;

namespace methods = Emrys::methods;

namespace
{

struct Position : Linear<1>
{};

struct Velocity : Linear<1>
{};

struct Receiver : Composite<Position, Velocity>
{};

struct Offset : Linear<1>
{};

struct Drift : Linear<1>
{};

// The sampled block between the rest's two, so that the rest's rows are not together.
using State = Composite<Offset, Receiver, Drift>;
using Rest = Emrys::RestSpaceOf<State, Receiver>;

constexpr double timeStep = 0.5;
constexpr double receiverDensity = 0.3;
constexpr double clockDensity = 0.2;

auto
receiverMotion()
{
    return ConstantVelocity<Position, Velocity>{receiverDensity};
}

auto
independentModel()
{
    return Emrys::blockwise(receiverMotion(), ConstantVelocity<Offset, Drift>{clockDensity});
}

// An offset pulled along by \a Pulling.
template <typename Pulling>
auto
offsetPulledBy()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Offset>(outSpace, y) =
                Emrys::block<Offset>(inSpace, x) + T(dt) * Emrys::block<Pulling>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Offset>, Emrys::path<Pulling>),
        Emrys::writes(Emrys::path<Offset>),
        Emrys::continuousNoise(clockDensity)
    );
}

// The rest reads the sampled velocity, and the sampled block reads nothing of the rest.
auto
restReadingModel()
{
    return Emrys::blockwise(receiverMotion(), offsetPulledBy<Velocity>(), RandomWalk<Drift>{clockDensity});
}

template <typename Model>
constexpr bool movesReceiverAlone = stepsBlockAlone<Model, State, Receiver>();

static_assert(movesReceiverAlone<decltype(independentModel())>);
static_assert(movesReceiverAlone<decltype(restReadingModel())>);
static_assert(movesReceiverAlone<decltype(Emrys::blockwise(independentModel()))>);

// A fixed step says what its model does.
static_assert(movesReceiverAlone<Emrys::FixedStepModel<State, decltype(independentModel())>>);

// The offset shares its part with the drift, which would be of the rest.
static_assert(!stepsBlockAlone<decltype(independentModel()), State, Offset>());
// So do the position and the velocity, whose noise is common to the two.
static_assert(!stepsBlockAlone<decltype(independentModel()), State, Emrys::TagPath<Receiver, Position>>());
static_assert(!stepsBlockAlone<decltype(independentModel()), State, Emrys::TagPath<Receiver, Velocity>>());
// The drift reads itself alone, in a part of its own.
static_assert(stepsBlockAlone<decltype(restReadingModel()), State, Drift>());

// The covariance of a velocity's white noise of density q over a step, on the position and the velocity.
Eigen::Matrix2d
noiseOverStep(double q)
{
    double const t = timeStep;
    return q * Eigen::Matrix2d{{t * t * t / 3.0, t * t / 2.0}, {t * t / 2.0, t}};
}

// The rest correlated with the receiver, so that each particle starts with a mean of its own.
GaussianParams<State>
makeInitial()
{
    Eigen::Matrix4d cov = Eigen::Vector4d{4.0, 9.0, 1.0, 2.0}.asDiagonal();
    cov(0, 1) = cov(1, 0) = 1.5;
    cov(2, 3) = cov(3, 2) = 0.6;
    return {State{}, Eigen::Vector4d{1.0, -2.0, 0.5, 0.3}, cov};
}

// One propagation by \a model of particles whose Gaussians are of the form \a covariance, against each particle's step
// with its draw and the rest that \a expectedRest(before, particle) gives.
template <typename Model, typename Covariance, typename Method, typename ExpectedRest>
void
expectIndependentSteps(
    Model const & model,
    Covariance covariance,
    Method const & method,
    bool fixed,
    ExpectedRest const & expectedRest
)
{
    constexpr Eigen::Index count = 50;
    auto setup = std::mt19937_64{3};
    auto const before = drawParticleGaussian<Receiver>(makeInitial(), count, setup, covariance);
    auto rng = std::mt19937_64{4};
    auto drawn = rng;
    auto const after = [&] {
        if (fixed)
        {
            auto filter = RbParticleFilter{Emrys::FixedStepModel{model, State{}, timeStep, method}, before};
            filter.propagate(rng);
            return filter.state();
        }
        auto filter = RbParticleFilter{model, before, method};
        filter.propagate(timeStep, rng);
        return filter.state();
    }();

    Eigen::Matrix2Xd z(2, count);
    Emrys::internal::fillStandardNormal(z, drawn);
    Eigen::Matrix2d const root = noiseOverStep(receiverDensity).llt().matrixL();
    Eigen::Matrix2d const transition{{1.0, timeStep}, {0.0, 1.0}};
    for (Eigen::Index i = 0; i < count; ++i)
    {
        Eigen::Vector2d const moved = transition * before.particle(i) + root * z.col(i);
        EXPECT_TRUE(after.particle(i).isApprox(moved, 1e-12)) << i;
        GaussianParams<Rest> const rest = expectedRest(before.conditional(i), before.particle(i));
        EXPECT_TRUE(after.conditional(i).mean().isApprox(rest.mean(), 1e-12)) << i;
        EXPECT_TRUE(after.conditional(i).covarianceLower().isApprox(rest.covarianceLower(), 1e-12)) << i;
    }
}

template <typename Model, typename ExpectedRest>
void
expectIndependentStepsInEveryForm(Model const & model, ExpectedRest const & expectedRest)
{
    for (bool const fixed : {false, true})
    {
        expectIndependentSteps(model, SharedCovariance{}, methods::linearized(), fixed, expectedRest);
        expectIndependentSteps(model, PerPointCovariance{}, methods::linearized(), fixed, expectedRest);
        expectIndependentSteps(model, PerPointCovariance{}, methods::unscented(), fixed, expectedRest);
    }
}

}  // namespace

// The rest is a Kalman filter's over it alone.
TEST(RbIndependentBlocks, EachMovesByItself)
{
    expectIndependentStepsInEveryForm(independentModel(), [](auto const & before, auto const &) {
        auto filter = KalmanFilter{ConstantVelocity<Offset, Drift>{clockDensity}, GaussianParams<Rest>{before}};
        filter.propagate(timeStep);
        return filter.state();
    });
}

// The rest that reads the block takes the particle's value before the step, and the draw says nothing of it.
TEST(RbIndependentBlocks, TheRestMayReadTheSampledBlock)
{
    expectIndependentStepsInEveryForm(restReadingModel(), [](auto const & before, auto const & particle) {
        Eigen::Vector2d mean = before.mean();
        mean(0) += timeStep * particle(1);
        Eigen::Matrix2d const cov =
            before.covarianceLower() + clockDensity * timeStep * Eigen::Matrix2d::Identity().eval();
        return GaussianParams<Rest>{Rest{}, mean, cov};
    });
}
