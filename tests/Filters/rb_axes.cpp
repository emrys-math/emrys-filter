// The axes of the Rao-Blackwellized filters ([coverage]) that no other test runs, and the preconditions they
// assert on their arguments: RbParticleFilter under both covariance forms and RbPointMassFilter over a grid
// of float, each in float, track what the filter of double does to float rounding or a Kalman filter in
// distribution; and the assertions on a count of steps, and on the rest that a switching model's modes
// write, die in a debug build. Headers under test: Filters/RbParticleFilter.h, Filters/RbPointMassFilter.h.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GridGaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>

#include "relative_difference.h"

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <type_traits>
#include <utility>

using Emrys::additiveNoise;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::drawParticleGaussian;
using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::PerPointCovariance;
using Emrys::RbParticleFilter;
using Emrys::RbPointMassFilter;
using Emrys::SharedCovariance;

namespace methods = Emrys::methods;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Bias : Linear<1>
{};

struct Drift : Linear<1>
{};

struct Landmark : Linear<2>
{};

// Landmarks of a number that is known only at run time, with no bound on it.
struct Landmarks : Emrys::Repeated<Landmark>
{
    using Repeated::Repeated;
};

struct Steady
{};

struct Maneuvering
{};

struct Mode : Emrys::Named<Steady, Maneuvering>
{};

using State = Composite<Position, Velocity>;
using FullState = Composite<Position, Bias, Drift>;
using Rest = Composite<Bias, Drift>;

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

// A range to a beacon plus the clock bias, in \a Scalar.
template <typename Scalar>
auto
makeRange(Scalar z)
{
    auto const range = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const d = (Emrys::block<Position>(inSpace, x) - Eigen::Matrix<T, 2, 1>{T(-40), T(-30)}).eval();
            return Eigen::Matrix<T, 1, 1>{Eigen::numext::sqrt(T(d.squaredNorm())) + Emrys::block<Bias>(inSpace, x)(0)};
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Bias>),
        additiveNoise(
            GaussianParams<Linear<1>, Scalar>{
                Eigen::Matrix<Scalar, 1, 1>::Zero(),
                Eigen::Matrix<Scalar, 1, 1>{Scalar(0.25)}
            }
        )
    );
    return observe(methods::linearized(), range, Eigen::Matrix<Scalar, 1, 1>{z});
}

// Checks moments against a Gaussian's, to within \a sigmas standard errors of \a count independent
// draws, which bound those of Rao-Blackwellized particles.
template <typename Moments, typename Mean, typename Cov>
void
expectMomentsNear(Moments const & sample, Mean const & mean, Cov const & cov, double count, double sigmas)
{
    for (Eigen::Index i = 0; i < mean.size(); ++i)
    {
        EXPECT_NEAR(double(sample.mean()(i)), double(mean(i)), sigmas * std::sqrt(double(cov(i, i)) / count))
            << "mean " << i;
        for (Eigen::Index j = 0; j < mean.size(); ++j)
        {
            double const standardError = std::sqrt(double(cov(i, i) * cov(j, j) + cov(i, j) * cov(i, j)) / count);
            EXPECT_NEAR(double(sample.covarianceLower()(i, j)), double(cov(i, j)), sigmas * standardError)
                << "cov " << i << ", " << j;
        }
    }
}

template <typename Scalar, typename Covariance>
void
expectRbParticleFilterTracksKalman()
{
    constexpr Eigen::Index count = 40000;
    auto const model = ConstantVelocity<Position, Velocity, Scalar>{Scalar(0.1)};
    auto const initial = makeInitial<Scalar>();
    auto rng = std::mt19937_64{11};
    auto filter = RbParticleFilter{model, drawParticleGaussian<Position>(initial, count, rng, Covariance{})};
    static_assert(std::is_same_v<typename decltype(filter)::Scalar, Scalar>);
    auto kalman = KalmanFilter{model, initial};
    for (int k = 1; k <= 3; ++k)
    {
        filter.propagate(Scalar(1), rng);
        kalman.propagate(Scalar(1));
        auto const fix = makeFix<Scalar>(Eigen::Matrix<Scalar, 2, 1>{Scalar(0.1 * k), Scalar(0.05 * k)});
        ASSERT_TRUE(filter.update(fix));
        ASSERT_TRUE(kalman.update(fix));
    }
    auto const collapsed = filter.state().toDensity()->collapsed();
    expectMomentsNear(
        collapsed,
        kalman.state().mean(),
        kalman.state().covarianceLower(),
        filter.state().particles().ess().value(),
        5.0
    );
}

template <typename Scalar, typename Covariance>
auto
makeGridFilter()
{
    auto const grid = Emrys::regularGrid<FullState, Position>(
        Eigen::Matrix<Scalar, 2, 1>{Scalar(-4), Scalar(-6)},
        Eigen::Matrix<Scalar, 2, 1>{Scalar(3), Scalar(4)},
        {4, 5}
    );
    return RbPointMassFilter{
        ConstantVelocity<Bias, Drift, Scalar>{Scalar(0.01)},
        Emrys::GridGaussianParams{
            grid,
            GaussianParams<Rest, Scalar>{
                Rest{},
                Eigen::Matrix<Scalar, 2, 1>{Scalar(0.5), Scalar(0)},
                Eigen::Matrix<Scalar, 2, 2>{{Scalar(4), Scalar(0)}, {Scalar(0), Scalar(0.01)}}
            },
            Covariance{}
        }
    };
}

template <typename Covariance>
void
expectFloatGridFilterTracksDouble()
{
    auto single = makeGridFilter<float, Covariance>();
    auto reference = makeGridFilter<double, Covariance>();
    static_assert(std::is_same_v<typename decltype(single)::Scalar, float>);
    for (int k = 1; k <= 4; ++k)
    {
        single.propagate(1.0f);
        reference.propagate(1.0);
        ASSERT_TRUE(single.update(makeRange<float>(60.0f + float(k))));
        ASSERT_TRUE(reference.update(makeRange<double>(60.0 + k)));
    }
    ASSERT_EQ(single.state().size(), reference.state().size());
    double const bound = 4e-5;
    for (Eigen::Index c = 0; c < reference.state().size(); ++c)
    {
        EXPECT_LE(EmrysTest::relativeDifference(single.state().logWeight(c), reference.state().logWeight(c)), bound)
            << c;
        EXPECT_LE(
            EmrysTest::relativeDifference(
                single.state().conditional(c).mean(),
                reference.state().conditional(c).mean()
            ),
            bound
        ) << c;
        EXPECT_LE(
            EmrysTest::relativeDifference(
                single.state().conditional(c).covarianceLower(),
                reference.state().conditional(c).covarianceLower()
            ),
            bound
        ) << c;
    }
}

// A state of a position and three landmarks, with the landmarks' number held at run time and the position
// correlated with the first landmark, moved by a random walk of the position and a drift of the landmarks.
struct UnboundedProblem
{
    using Map = Composite<Position, Landmarks>;

    Map space = Map{Position{}, Landmarks{Landmark{}, 3}};

    [[nodiscard]] GaussianParams<Map>
    prior() const
    {
        Eigen::VectorXd mean = Eigen::VectorXd::Zero(8);
        mean.tail(6) << 10.0, 4.0, -3.0, 8.0, 6.0, -7.0;
        Eigen::MatrixXd cov = Eigen::MatrixXd::Identity(8, 8);
        cov(0, 2) = cov(2, 0) = 0.3;
        cov(1, 3) = cov(3, 1) = -0.2;
        return {space, mean, cov};
    }

    static auto
    drift()
    {
        return Emrys::processModel(
            []<typename T>(auto const & x, double dt) {
                return Eigen::Matrix<T, Eigen::Dynamic, 1>{(1.0 - 0.1 * dt) * x};
            },
            Emrys::reads(Emrys::path<Landmarks>),
            Emrys::writes(Emrys::path<Landmarks>),
            Emrys::continuousNoise(0.01)
        );
    }

    static auto
    model()
    {
        return Emrys::blockwise(Emrys::RandomWalk<Position>{0.2}, drift());
    }
};

}  // namespace

// Over a state with a run-time number of landmarks and no bound on it, a Rao-Blackwellized particle filter
// that samples the position keeps the landmarks in each particle's Gaussian, and propagates and updates them
// to a Kalman filter's collapsed moments, within five standard errors.
TEST(RbAxes, ARbParticleFilterOverAStateOfUnboundedRunTimeSizeMatchesAKalmanFilter)
{
    constexpr Eigen::Index count = 40000;
    auto const problem = UnboundedProblem{};
    auto rng = std::mt19937_64{13};
    auto filter =
        RbParticleFilter{UnboundedProblem::model(), drawParticleGaussian<Position>(problem.prior(), count, rng)};
    auto kalman = KalmanFilter{UnboundedProblem::model(), problem.prior()};
    filter.propagate(1.0, rng);
    kalman.propagate(1.0);
    auto const fix = makeFix<double>(Eigen::Vector2d{0.5, -0.2});
    ASSERT_TRUE(filter.update(fix));
    ASSERT_TRUE(kalman.update(fix));
    expectMomentsNear(
        filter.state().toDensity()->collapsed(),
        kalman.state().mean(),
        kalman.state().covarianceLower(),
        filter.state().particles().ess().value(),
        5.0
    );
}

// A point-mass filter whose cells are over the position and whose Gaussians are over the landmarks of a
// run-time number, with no bound on it, propagates each cell's Gaussian as a Kalman filter of the landmarks
// does, and weighs the cells by a fix of the position.
TEST(RbAxes, ARbPointMassFilterOverAStateOfUnboundedRunTimeSizeMatchesAKalmanFilter)
{
    auto const problem = UnboundedProblem{};
    auto const prior = problem.prior();
    auto const grid =
        Emrys::regularGrid<Position>(problem.space, Eigen::Vector2d{-3, -3}, Eigen::Vector2d{1.5, 1.5}, {5, 5});
    using LandmarkSpace = typename decltype(grid)::RestSpace;
    auto const landmarks = GaussianParams<LandmarkSpace>{
        grid.restSpace(),
        Eigen::VectorXd{prior.mean().tail(6)},
        Eigen::MatrixXd{prior.covarianceLower().bottomRightCorner(6, 6)}
    };
    auto filter = RbPointMassFilter{UnboundedProblem::drift(), Emrys::GridGaussianParams{grid, landmarks}};
    auto kalman = KalmanFilter{UnboundedProblem::drift(), landmarks};
    filter.propagate(1.0);
    kalman.propagate(1.0);
    ASSERT_TRUE(filter.update(makeFix<double>(Eigen::Vector2d{0.5, -0.2})));
    for (Eigen::Index c = 0; c < filter.state().size(); ++c)
    {
        EXPECT_TRUE(filter.state().conditional(c).mean().isApprox(kalman.state().mean(), 1e-12)) << c;
        EXPECT_TRUE(filter.state().conditional(c).covarianceLower().isApprox(kalman.state().covarianceLower(), 1e-12))
            << c;
    }
}

// In float and in double, under each covariance form, 40,000 particles with Gaussians over the velocity
// propagated and updated three times have collapsed moments within five standard errors of a Kalman filter's
// of the same scalar.
TEST(RbAxes, ARbParticleFilterRunsInFloatAndDouble)
{
    expectRbParticleFilterTracksKalman<double, SharedCovariance>();
    expectRbParticleFilterTracksKalman<double, PerPointCovariance>();
    expectRbParticleFilterTracksKalman<float, SharedCovariance>();
    expectRbParticleFilterTracksKalman<float, PerPointCovariance>();
}

// A point-mass filter over a grid of float, under each covariance form, takes four propagations and range
// updates to the double filter's cell log-weights and Gaussians within 4e-5 relative to their size
// (relative_difference.h), where the worst seen is 3.5e-6, about 30 times float's epsilon over ranges near 60,
// and a wrong cell update is of order one.
TEST(RbAxes, ARbPointMassFilterOverAGridOfFloatTracksTheDoubleFilter)
{
    expectFloatGridFilterTracksDouble<SharedCovariance>();
    expectFloatGridFilterTracksDouble<PerPointCovariance>();
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// A negative count of steps fails the assertion of each Rao-Blackwellized filter's propagate(Steps), and a
// switching model whose mode does not write the whole of the grid's rest fails the point-mass filter's
// check of its modes.
TEST(RbAxesDeathTest, ANegativeStepCountAndModesThatDoNotPartitionTheRestFail)
{
    auto const model = ConstantVelocity<Position, Velocity>{0.1};
    auto rng = std::mt19937_64{3};
    auto particles = RbParticleFilter{
        Emrys::FixedStepModel{model, State{}, 1.0},
        drawParticleGaussian<Position>(makeInitial<double>(), 10, rng)
    };
    EXPECT_DEATH(particles.propagate(rng, Emrys::Steps{-1}), "the number of steps must be nonnegative");

    auto const grid = Emrys::regularGrid<FullState, Position>(Eigen::Vector2d{-4, -6}, Eigen::Vector2d{3, 4}, {4, 5});
    auto const rest = GaussianParams<Rest>{Rest{}, Eigen::Vector2d{0.5, 0}, Eigen::Matrix2d{{4, 0}, {0, 0.01}}};
    auto cells = RbPointMassFilter{
        Emrys::FixedStepModel{ConstantVelocity<Bias, Drift>{0.01}, grid.restSpace(), 1.0},
        Emrys::GridGaussianParams{grid, rest}
    };
    EXPECT_DEATH(cells.propagate(Emrys::Steps{-1}), "the number of steps must be nonnegative");

    // The second mode writes the bias and leaves the drift, so its model does not partition the rest.
    auto const hybrid = Emrys::HybridGaussianParams<Rest, Mode>{
        Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Vector2d{0.5, 0.5}),
        rest
    };
    EXPECT_DEATH(
        std::ignore = RbPointMassFilter(
            Emrys::ContinuousTimeMarkovChain<Mode>{},
            Emrys::byMode<Mode>(
                Emrys::when<Steady>(ConstantVelocity<Bias, Drift>{0.01}),
                Emrys::when<Maneuvering>(Emrys::RandomWalk<Bias>{0.1})
            ),
            Emrys::GridGaussianParams{grid, hybrid}
        ),
        "every mode's process model must write every coordinate of the rest of the state once"
    );
}
#endif
