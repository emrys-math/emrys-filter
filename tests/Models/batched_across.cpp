// A batched function called across components, points, and repetitions (#66; [batched-functions]): a
// Rao-Blackwellized particle filter with a shared covariance moves every particle's mean in one call of a batched
// process model and updates every mean in one call of a batched measurement model, as a Rao-Blackwellized point-mass
// filter does over its cells, and each gives, bitwise, what the same function gives called at one point a call,
// batched(1).

#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include <random>
#include <type_traits>

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
namespace methods = Emrys::methods;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Range : Linear<1>
{};

using State = Composite<Position, Velocity>;
using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

// The calls of the batched functions below and the columns they were given.
int calls = 0;
int columns = 0;

void
resetCalls()
{
    calls = 0;
    columns = 0;
}

GaussianParams<Linear<1>>
rangeNoise()
{
    return {Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.25}};
}

// The rate of the range from the origin, the velocity along the position, batched, so that an update by it moves
// the velocity's Gaussian.
auto
rangeRateModel(Emrys::Batched batched)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            columns += int(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            auto const v = Emrys::block<Velocity>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = p.col(j).dot(v.col(j)) / Eigen::numext::sqrt(T(p.col(j).squaredNorm()));
            }
        },
        batched,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// A velocity turning at a rate proportional to the speed, batched.
auto
turnModel(Emrys::Batched batched)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            columns += int(x.cols());
            auto const v = Emrys::block<Velocity>(inSpace, x);
            auto values = Emrys::values(y);
            Emrys::block<Position>(outSpace, values) = Emrys::block<Position>(inSpace, x) + T(dt) * v;
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                T const angle = T(0.1 * dt) * Eigen::numext::sqrt(T(v.col(j).squaredNorm()));
                T const c = Eigen::numext::cos(angle);
                T const s = Eigen::numext::sin(angle);
                Emrys::block<Velocity>(outSpace, values)(0, j) = c * v(0, j) - s * v(1, j);
                Emrys::block<Velocity>(outSpace, values)(1, j) = s * v(0, j) + c * v(1, j);
            }
        },
        batched,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05))
    );
}

// The velocity alone turning at a rate proportional to the speed, batched: a model of a point-mass filter's rest.
auto
velocityTurnModel(Emrys::Batched batched)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            columns += int(x.cols());
            auto const v = Emrys::block<Velocity>(inSpace, x);
            auto values = Emrys::values(y);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                T const angle = T(0.1 * dt) * Eigen::numext::sqrt(T(v.col(j).squaredNorm()));
                T const c = Eigen::numext::cos(angle);
                T const s = Eigen::numext::sin(angle);
                Emrys::block<Velocity>(outSpace, values)(0, j) = c * v(0, j) - s * v(1, j);
                Emrys::block<Velocity>(outSpace, values)(1, j) = s * v(0, j) + c * v(1, j);
            }
        },
        batched,
        Emrys::reads(Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05))
    );
}

GaussianParams<State>
makeInitial()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 4.0, 4.0, 1.0, 1.0;
    cov(0, 2) = cov(2, 0) = 1.2;
    cov(1, 3) = cov(3, 1) = -0.8;
    return {State{}, Vector4{3.0, 1.0, 1.0, 0.5}, cov};
}

constexpr Eigen::Index particleCount = 40;
constexpr double timeStep = 0.5;

}  // namespace

// With a shared covariance, a propagation conditions every particle's rest by one transform at the most probable
// particle, the unscented transform's 2 * 2 + 1 points over the velocity in one call, and moves every particle's
// mean in one more call of 40 columns; an update takes its gain from one transform too, and each particle's
// predicted measurement in one more call. At batched(1) each of those is a call of one column, and the particles,
// their Gaussians, and the update's log-likelihoods are the same bitwise.
TEST(BatchedAcross, RbParticleFilterWithASharedCovarianceCallsOncePerBatchOfParticles)
{
    auto const make = [](Emrys::Batched batched) {
        auto rng = std::mt19937_64{5};
        return Emrys::RbParticleFilter{
            turnModel(batched),
            Emrys::drawParticleGaussian<Position>(makeInitial(), particleCount, rng),
            methods::unscented()
        };
    };
    auto const z = Eigen::Matrix<double, 1, 1>{0.4};
    auto whole = make(Emrys::batched());
    auto single = make(Emrys::batched(1));
    auto first = std::mt19937_64{7};
    auto second = std::mt19937_64{7};

    resetCalls();
    whole.propagate(timeStep, first);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(columns, 5 + particleCount);
    resetCalls();
    single.propagate(timeStep, second);
    EXPECT_EQ(calls, 5 + particleCount);

    resetCalls();
    auto const update = whole.update(observe(methods::unscented(), rangeRateModel(Emrys::batched()), z));
    ASSERT_TRUE(update);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(columns, 5 + particleCount);
    resetCalls();
    auto const singleUpdate = single.update(observe(methods::unscented(), rangeRateModel(Emrys::batched(1)), z));
    ASSERT_TRUE(singleUpdate);
    EXPECT_EQ(calls, 5 + particleCount);

    EXPECT_EQ(whole.state().particles().states(), single.state().particles().states());
    EXPECT_TRUE((whole.state().particles().logWeights() == single.state().particles().logWeights()).all());
    EXPECT_TRUE((update->logLikelihoods() == singleUpdate->logLikelihoods()).all());
    for (Eigen::Index i = 0; i < particleCount; ++i)
    {
        EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
    }
    EXPECT_EQ(whole.state().conditional(0).covarianceLower(), single.state().conditional(0).covarianceLower());
}

// A Rao-Blackwellized point-mass filter with a shared covariance over 25 cells of the position, none at the origin,
// propagates the most probable cell's Gaussian by one transform of five points over the velocity in one call and
// every cell's mean in one more call of 25 columns, and updates likewise; at batched(1) each is a call of one
// column, and the cells' weights and Gaussians are the same bitwise.
TEST(BatchedAcross, RbPointMassFilterWithASharedCovarianceCallsOncePerBatchOfCells)
{
    auto const grid = Emrys::regularGrid<State, Position>(Eigen::Vector2d{-3, -3}, Eigen::Vector2d{2, 2}, {5, 5});
    auto const rest =
        GaussianParams<Velocity>{Velocity{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}};
    auto const make = [&](Emrys::Batched batched) {
        return Emrys::RbPointMassFilter{
            velocityTurnModel(batched),
            grid,
            rest,
            Emrys::SharedCovariance{},
            methods::unscented()
        };
    };
    auto const z = Eigen::Matrix<double, 1, 1>{0.4};
    auto whole = make(Emrys::batched());
    auto single = make(Emrys::batched(1));

    resetCalls();
    whole.propagate(timeStep);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(columns, 5 + 25);
    resetCalls();
    single.propagate(timeStep);
    EXPECT_EQ(calls, 5 + 25);

    resetCalls();
    ASSERT_TRUE(whole.update(observe(methods::unscented(), rangeRateModel(Emrys::batched()), z)));
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(columns, 5 + 25);
    ASSERT_TRUE(single.update(observe(methods::unscented(), rangeRateModel(Emrys::batched(1)), z)));

    EXPECT_TRUE((whole.state().logWeights() == single.state().logWeights()).all());
    for (Eigen::Index i = 0; i < whole.state().size(); ++i)
    {
        EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
    }
    EXPECT_EQ(whole.state().conditional(0).covarianceLower(), single.state().conditional(0).covarianceLower());
}
