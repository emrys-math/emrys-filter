// The axes of ParticleFilter ([coverage]) that no other test runs, and the preconditions it asserts on its
// arguments: the filter in float and in double tracks a Kalman filter of its scalar in distribution, a
// filter over a space of unbounded run-time size (a Repeated of landmarks with no bound) moves and weighs
// its particles as the blocks of that space say, and the assertions that the particle set has a particle
// and that a count of steps is not negative die in a debug build. Headers under test:
// Filters/ParticleFilter.h, Distributions/ParticleSet.h.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <type_traits>
#include <utility>

using Emrys::additiveNoise;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::ParticleFilter;
using Emrys::ParticleSet;
using Emrys::RandomWalk;
using Emrys::Repeated;

namespace methods = Emrys::methods;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Landmark : Linear<2>
{};

// Landmarks of a number that is known only at run time, with no bound on it.
struct Landmarks : Repeated<Landmark>
{
    using Repeated::Repeated;
};

using State = Composite<Position, Velocity>;
using Map = Composite<Position, Landmarks>;

template <typename Scalar>
GaussianParams<State, Scalar>
makeInitial()
{
    using Vector4 = Eigen::Matrix<Scalar, 4, 1>;
    using Matrix4 = Eigen::Matrix<Scalar, 4, 4>;
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << Scalar(4), Scalar(4), Scalar(1), Scalar(1);
    cov(0, 2) = cov(2, 0) = Scalar(1.2);
    cov(1, 3) = cov(3, 1) = Scalar(-0.8);
    return {State{}, Vector4{Scalar(0), Scalar(0), Scalar(1), Scalar(0.5)}, cov};
}

// A fix of the position, with noise of covariance R, whose scalar is \a Scalar.
template <typename Scalar>
auto
makeFix(Eigen::Matrix<Scalar, 2, 1> const & z)
{
    using Matrix2 = Eigen::Matrix<Scalar, 2, 2>;
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Matrix2::Identity())),
            additiveNoise(
                GaussianParams<Linear<2>, Scalar>{
                    Eigen::Matrix<Scalar, 2, 1>::Zero(),
                    Matrix2{{Scalar(1), Scalar(0.2)}, {Scalar(0.2), Scalar(0.8)}}
                }
            )
        ),
        z
    );
}

// The sample moments of the weighted particles are those of the Gaussian, to within \a sigmas standard
// errors of the effective sample size.
template <typename Filter, typename G>
void
expectMeansNear(Filter const & filter, G const & expected, double sigmas)
{
    auto const moments = filter.state().moments().value();
    double const ess = filter.state().ess().value();
    for (Eigen::Index i = 0; i < expected.mean().size(); ++i)
    {
        double const sigma = std::sqrt(double(expected.covarianceLower()(i, i)));
        EXPECT_NEAR(double(moments.mean()(i)), double(expected.mean()(i)), sigmas * sigma / std::sqrt(ess)) << i;
    }
}

}  // namespace

// In float and in double, three propagations and updates of 20,000 particles leave the weighted mean
// within five standard errors of a Kalman filter's of the same scalar, and the particles are of that
// scalar. The float filter is the double one's with the rounding of float, as the Kalman filter's is
// ([coverage]'s scalar axis).
template <typename Scalar>
class ParticleFilterScalars : public ::testing::Test
{};

// Every other particle filter test runs in double (#139).
using Scalars = ::testing::Types<float>;
TYPED_TEST_SUITE(ParticleFilterScalars, Scalars);

TYPED_TEST(ParticleFilterScalars, TrackAKalmanFilterInDistribution)
{
    using Scalar = TypeParam;
    constexpr Eigen::Index count = 20000;
    auto const model = ConstantVelocity<Position, Velocity, Scalar>{Scalar(0.1)};
    auto const initial = makeInitial<Scalar>();
    auto rng = std::mt19937_64{5};
    auto filter = ParticleFilter{
        model,
        ParticleSet<State, Emrys::SharedKernel, Scalar>{
            State{},
            Emrys::drawSamples(initial.toDensity().value(), count, rng)
        }
    };
    static_assert(std::is_same_v<typename decltype(filter)::Scalar, Scalar>);
    static_assert(std::is_same_v<typename std::remove_cvref_t<decltype(filter.state().states())>::Scalar, Scalar>);
    auto kalman = KalmanFilter{model, initial};
    for (int k = 1; k <= 3; ++k)
    {
        filter.propagate(Scalar(1), rng);
        kalman.propagate(Scalar(1));
        auto const fix = makeFix<Scalar>(Eigen::Matrix<Scalar, 2, 1>{Scalar(0.1 * k), Scalar(0.05 * k)});
        ASSERT_TRUE(filter.update(fix));
        ASSERT_TRUE(kalman.update(fix));
    }
    expectMeansNear(filter, kalman.state(), 5.0);
}

// Over a space with a run-time number of landmarks and no bound on it, the filter moves each particle's
// position by the random walk and each landmark by the drift, weighs the particles by a fix of the position
// alone, and so matches a Kalman filter of the position in its weighted mean and the landmarks' drift in
// theirs, within five standard errors.
TEST(ParticleFilterAxes, AStateOfUnboundedRunTimeSizeMovesAndWeighsByItsBlocks)
{
    constexpr Eigen::Index count = 20000;
    constexpr double density = 0.2;
    auto const space = Map{Position{}, Landmarks{Landmark{}, 3}};
    Eigen::VectorXd mean = Eigen::VectorXd::Zero(8);
    mean.tail(6) << 10.0, 4.0, -3.0, 8.0, 6.0, -7.0;
    Eigen::MatrixXd const covariance = Eigen::VectorXd::Constant(8, 1.0).asDiagonal();
    auto const drift = Emrys::processModel(
        []<typename T>(auto const & x, double dt) {
            return Eigen::Matrix<T, Eigen::Dynamic, 1>{(1.0 - 0.1 * dt) * x};
        },
        Emrys::reads(Emrys::path<Landmarks>),
        Emrys::writes(Emrys::path<Landmarks>),
        Emrys::continuousNoise(0.01)
    );
    auto const model = blockwise(RandomWalk<Position>{density}, drift);
    auto const prior = GaussianParams<Map>{space, mean, covariance};
    auto rng = std::mt19937_64{7};
    auto filter =
        ParticleFilter{model, ParticleSet<Map>{space, Emrys::drawSamples(prior.toDensity().value(), count, rng)}};
    ASSERT_EQ(filter.state().states().rows(), 8);
    filter.propagate(1.0, rng);
    auto const fix = makeFix<double>(Eigen::Vector2d{0.5, -0.2});
    ASSERT_TRUE(filter.update(fix));

    auto kalman = KalmanFilter{
        RandomWalk<Position>{density},
        GaussianParams<Position>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()}
    };
    kalman.propagate(1.0);
    ASSERT_TRUE(kalman.update(fix));
    auto const moments = filter.state().moments().value();
    double const ess = filter.state().ess().value();
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        double const sigma = std::sqrt(kalman.state().covarianceLower()(i, i));
        EXPECT_NEAR(moments.mean()(i), kalman.state().mean()(i), 5.0 * sigma / std::sqrt(ess)) << i;
    }
    double const landmarkSigma = std::sqrt(0.9 * 0.9 + 0.01);
    for (Eigen::Index i = 2; i < 8; ++i)
    {
        EXPECT_NEAR(moments.mean()(i), 0.9 * mean(i), 5.0 * landmarkSigma / std::sqrt(ess)) << i;
    }
}

// A known input, sure<Tag>(value), is taken from the call's arguments in a particle filter's propagation
// and has no draw of its own, as the unreachable-branch review of ParticleFilter.h found; the test of it is
// ParticleFilter.AKnownInputTakesNoDraws.

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// A particle filter asserts that its particle set has a particle, at construction and in setState(), and
// that a count of steps is not negative.
TEST(ParticleFilterDeathTest, ASetWithoutParticlesAndANegativeStepCountFail)
{
    auto const model = ConstantVelocity<Position, Velocity>{0.1};
    auto const none = ParticleSet<State>{State{}, Eigen::Matrix<double, 4, Eigen::Dynamic>{4, 0}};
    EXPECT_DEATH(std::ignore = ParticleFilter(model, none), "the initial particle set must have a particle");
    auto rng = std::mt19937_64{3};
    auto const initial = makeInitial<double>();
    auto filter = ParticleFilter{
        Emrys::FixedStepModel{model, State{}, 1.0},
        ParticleSet<State>{State{}, Emrys::drawSamples(initial.toDensity().value(), 10, rng)}
    };
    EXPECT_DEATH(filter.setState(none), "the particle set must have a particle");
    EXPECT_DEATH(filter.propagate(rng, Emrys::Steps{-1}), "the number of steps must be nonnegative");
}
#endif
