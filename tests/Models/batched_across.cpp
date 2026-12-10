// A batched function called across components, points, and repetitions (#66; [batched-functions]): a
// Rao-Blackwellized particle filter with a shared covariance moves every particle's mean in one call of a batched
// process model and updates every mean in one call of a batched measurement model, as a Rao-Blackwellized point-mass
// filter does over its cells, and each gives, bitwise, what the same function gives called at one point a call,
// batched(1); onEach() calls a batched model once over every repetition's columns, with and without the
// Jacobians it writes, except where it shares a Jacobian and reads an input with a value per repetition; and a
// Gaussian mixture filter propagates by Linearized through the Jacobians a batched model writes in one call over its
// components, each as a Kalman filter propagates it alone.

#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include "standard_policies.h"

#include <gtest/gtest.h>

#include <execution>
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

// One craft's position and velocity, repeated as a fleet of escorts.
struct Craft : Composite<Position, Velocity>
{};

struct Escorts : Emrys::Repeated<Craft, 4>
{
    using Repeated::Repeated;
};

// A drag coefficient, an input with a value per escort.
struct Drag : Linear<1>
{};

struct Drags : Emrys::Repeated<Drag, 4>
{
    using Repeated::Repeated;
};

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

// A velocity slowed by quadratic drag, v' = (1 - k dt |v|) v, batched, writing each point's Jacobian.
auto
quadraticDragModel(Emrys::Batched batched)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            ++calls;
            columns += int(x.cols());
            constexpr double k = 0.2;
            auto const v = Emrys::block<Velocity>(inSpace, x);
            auto values = Emrys::values(y);
            Emrys::block<Position>(outSpace, values) = Emrys::block<Position>(inSpace, x) + dt * v;
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Eigen::Vector2d const vj = v.col(j);
                double const speed = vj.norm();
                Emrys::block<Velocity>(outSpace, values).col(j) = (1.0 - k * dt * speed) * vj;
                if (Emrys::wantsJacobian<Position>(y))
                {
                    Eigen::Matrix<double, 4, 2> position = Eigen::Matrix<double, 4, 2>::Zero();
                    position.topRows<2>().setIdentity();
                    Emrys::jacobian<Position>(y, j) = position;
                }
                if (Emrys::wantsJacobian<Velocity>(y))
                {
                    Eigen::Matrix<double, 4, 2> velocity = Eigen::Matrix<double, 4, 2>::Zero();
                    velocity.topRows<2>() = dt * Eigen::Matrix2d::Identity();
                    velocity.bottomRows<2>() =
                        (1.0 - k * dt * speed) * Eigen::Matrix2d::Identity() - (k * dt / speed) * vj * vj.transpose();
                    Emrys::jacobian<Velocity>(y, j) = velocity;
                }
            }
        },
        batched,
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05))
    );
}

// The range from the origin, batched, writing each point's Jacobian.
auto
rangeModel(Emrys::Batched batched)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            ++calls;
            columns += int(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                double const range = p.col(j).norm();
                Emrys::values(y)(0, j) = range;
                if (Emrys::wantsJacobian<Position>(y))
                {
                    Emrys::jacobian<Position>(y, j) = (p.col(j) / range).transpose();
                }
            }
        },
        batched,
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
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

// The velocity alone slowed by quadratic drag, v' = (1 - k dt |v|) v, batched, writing each point's Jacobian: a model
// of a point-mass filter's rest.
auto
velocityDragModel(Emrys::Batched batched)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            ++calls;
            columns += int(x.cols());
            constexpr double k = 0.2;
            auto const v = Emrys::block<Velocity>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Eigen::Vector2d const vj = v.col(j);
                double const speed = vj.norm();
                Emrys::block<Velocity>(outSpace, Emrys::values(y)).col(j) = (1.0 - k * dt * speed) * vj;
                if (Emrys::wantsJacobian<Velocity>(y))
                {
                    Emrys::jacobian<Velocity>(y, j) =
                        (1.0 - k * dt * speed) * Eigen::Matrix2d::Identity() - (k * dt / speed) * vj * vj.transpose();
                }
            }
        },
        batched,
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05))
    );
}

// Constant velocity, batched, writing its one Jacobian once where given writesJacobians(): its affine() names both
// blocks shared(path<Name>).
template <typename... Extra>
auto
velocityModel(Emrys::Batched batched, Extra... extra)
{
    constexpr bool Writes = (std::is_same_v<Extra, Emrys::WritesJacobians> || ...);
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            columns += int(x.cols());
            Emrys::block<Position>(outSpace, Emrys::values(y)) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, Emrys::values(y)) = Emrys::block<Velocity>(inSpace, x);
            if constexpr (Writes)
            {
                Eigen::Matrix<double, 4, 2> position = Eigen::Matrix<double, 4, 2>::Zero();
                position.topRows<2>().setIdentity();
                Eigen::Matrix<double, 4, 2> velocity = Eigen::Matrix<double, 4, 2>::Zero();
                velocity.topRows<2>() = dt * Eigen::Matrix2d::Identity();
                velocity.bottomRows<2>().setIdentity();
                if (Emrys::wantsJacobian<Position>(y))
                {
                    Emrys::jacobian<Position>(y) = position.cast<T>();
                }
                if (Emrys::wantsJacobian<Velocity>(y))
                {
                    Emrys::jacobian<Velocity>(y) = velocity.cast<T>();
                }
            }
        },
        batched,
        extra...,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05)),
        [] {
            if constexpr (Writes)
            {
                return Emrys::affine(Emrys::shared(Emrys::path<Position>), Emrys::shared(Emrys::path<Velocity>));
            }
            else
            {
                return Emrys::affine();
            }
        }()
    );
}

// The velocity slowed by a drag, a sure input, batched, writing its Jacobian once: its affine() names both blocks
// shared(path<Name>), and the Jacobian in the velocity depends on the drag, which onEach() gives a value per escort.
auto
dragModel()
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            columns += int(x.cols());
            T const drag = Emrys::block<Drag>(inSpace, x)(0, 0);
            Emrys::block<Position>(outSpace, Emrys::values(y)) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, Emrys::values(y)) =
                (T(1) - drag * T(dt)) * Emrys::block<Velocity>(inSpace, x);
            Eigen::Matrix<T, 4, 2> position = Eigen::Matrix<T, 4, 2>::Zero();
            position.template topRows<2>().setIdentity();
            Eigen::Matrix<T, 4, 2> velocity = Eigen::Matrix<T, 4, 2>::Zero();
            velocity.template topRows<2>() = T(dt) * Eigen::Matrix<T, 2, 2>::Identity();
            velocity.template bottomRows<2>() = (T(1) - drag * T(dt)) * Eigen::Matrix<T, 2, 2>::Identity();
            if (Emrys::wantsJacobian<Position>(y))
            {
                Emrys::jacobian<Position>(y) = position;
            }
            if (Emrys::wantsJacobian<Velocity>(y))
            {
                Emrys::jacobian<Velocity>(y) = velocity;
            }
        },
        Emrys::batched(),
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Drag>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05)),
        Emrys::affine(Emrys::shared(Emrys::path<Position>), Emrys::shared(Emrys::path<Velocity>))
    );
}

// The same drag per point.
auto
pointDragModel()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            T const drag = Emrys::block<Drag>(inSpace, x)(0);
            Emrys::block<Position>(outSpace, y) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, y) = (T(1) - drag * T(dt)) * Emrys::block<Velocity>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Drag>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05))
    );
}

// A Gaussian over the four escorts, sixteen coordinates, with neighbouring coordinates correlated.
GaussianParams<Escorts>
escortsPrior()
{
    auto const space = Escorts{Craft{}, 4};
    Eigen::Index const n = Emrys::valueDimension(space);
    Eigen::VectorXd const mean = Eigen::VectorXd::LinSpaced(n, -1.0, 2.0);
    Eigen::MatrixXd cov = 0.5 * Eigen::MatrixXd::Identity(n, n);
    for (Eigen::Index i = 0; i + 1 < n; ++i)
    {
        cov(i, i + 1) = cov(i + 1, i) = 0.1;
    }
    return GaussianParams<Escorts>{space, mean, cov};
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

// Three Gaussians over the state, each moving, with makeInitial()'s covariance.
Emrys::GaussianMixtureParams<State>
makeMixture()
{
    auto mixture = Emrys::GaussianMixtureParams<State>{State{}};
    auto const covariance = makeInitial().covarianceLower();
    mixture.add(std::log(0.2), Vector4{3.0, 1.0, 1.0, 0.5}, covariance);
    mixture.add(std::log(0.3), Vector4{-2.0, 4.0, 0.0, 1.5}, covariance);
    mixture.add(std::log(0.5), Vector4{1.0, -3.0, -2.0, 0.5}, covariance);
    return mixture;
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

// onEach() over four escorts calls a batched model once over every escort's columns of the unscented transform's
// 2 * 16 + 1 points, after one call of a column per escort at the mean that sizes the output, which the escorts'
// run-time count needs. Given writesJacobians(), the model's affine() names both blocks, so the factored transform
// spreads no point and takes the Jacobians at the mean: one call of a column per escort after the sizing call; and
// Linearized, which needs no sizing call, makes that one call alone. The propagation is, bitwise, batched(1)'s, one
// column a call.
TEST(BatchedAcross, OnEachCallsOnceOverItsRepetitions)
{
    auto const prior = escortsPrior();
    auto const check = [&](auto const & method, auto const & make, int expectedCalls, int expectedColumns) {
        auto const placed = Emrys::onEach<Escorts>(make(Emrys::batched()));
        auto const single = Emrys::onEach<Escorts>(make(Emrys::batched(1)));
        resetCalls();
        auto const propagated = Emrys::propagate(method, prior, placed, timeStep);
        EXPECT_EQ(calls, expectedCalls);
        EXPECT_EQ(columns, expectedColumns);
        auto const expected = Emrys::propagate(method, prior, single, timeStep);
        EXPECT_EQ(propagated.mean(), expected.mean());
        EXPECT_EQ(propagated.covarianceLower(), expected.covarianceLower());
    };
    auto const values = [](Emrys::Batched batched) {
        return velocityModel(batched);
    };
    auto const writing = [](Emrys::Batched batched) {
        return velocityModel(batched, Emrys::writesJacobians());
    };
    check(methods::unscented(), values, 2, 4 + 4 * 33);
    check(methods::unscented(), writing, 2, 4 + 4);
    check(methods::linearized(), writing, 1, 4);
}

// A model that shares its Jacobian and reads a drag with a value per escort is called once per escort, since its
// Jacobian differs from one escort to the next, and propagates as its per-point form does: Linearized calls it at
// the mean alone.
TEST(BatchedAcross, OnEachCallsOncePerRepetitionWhereASharedJacobianReadsARepeatedInput)
{
    auto const prior = escortsPrior();
    Eigen::Vector4d const drag{0.1, 0.2, 0.3, 0.4};
    auto const drags = Emrys::sure(Drags{Drag{}, 4}, Eigen::VectorXd{drag});
    auto const placed = Emrys::onEach<Escorts>(dragModel(), Emrys::on<Drags>(Emrys::path<Drag>));
    auto const byPoint = Emrys::onEach<Escorts>(pointDragModel(), Emrys::on<Drags>(Emrys::path<Drag>));
    resetCalls();
    auto const propagated = Emrys::propagate(methods::linearized(), prior, placed, timeStep, drags);
    EXPECT_EQ(calls, 4);
    auto const expected = Emrys::propagate(methods::linearized(), prior, byPoint, timeStep, drags);
    EXPECT_LT((propagated.mean() - expected.mean()).norm(), 1e-12);
    EXPECT_LT((propagated.covarianceLower() - expected.covarianceLower()).norm(), 1e-12);
}

// A Gaussian mixture filter propagates its three components by Linearized through the Jacobians a batched model
// writes in one call of a column per component, and in calls of at most two columns at batched(2); each component is,
// bitwise, the one a Kalman filter propagates alone.
TEST(BatchedAcross, MixtureFilterPropagatesByLinearizedInOneCallOverItsComponents)
{
    auto const mixture = makeMixture();
    for (auto const & [batched, expectedCalls] :
         {std::pair{Emrys::batched(), 1}, std::pair{Emrys::batched(2), 2}, std::pair{Emrys::batched(1), 3}})
    {
        auto filter = Emrys::GaussianMixtureFilter{quadraticDragModel(batched), mixture, methods::linearized()};
        resetCalls();
        filter.propagate(timeStep);
        EXPECT_EQ(calls, expectedCalls);
        EXPECT_EQ(columns, 3);
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            auto alone =
                Emrys::KalmanFilter{quadraticDragModel(Emrys::batched()), mixture[i].component, methods::linearized()};
            alone.propagate(timeStep);
            EXPECT_EQ(filter.state()[i].component.mean(), alone.state().mean()) << i;
            EXPECT_EQ(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower()) << i;
        }
    }
}

// Over a fixed step, the mixture's components are propagated in one call likewise, each as a Kalman filter over the
// same step propagates it alone.
TEST(BatchedAcross, MixtureFilterPropagatesOverAFixedStepInOneCallOverItsComponents)
{
    auto const mixture = makeMixture();
    auto const step = [] {
        return Emrys::fixedStep(quadraticDragModel(Emrys::batched()), timeStep, methods::linearized());
    };
    auto filter = Emrys::GaussianMixtureFilter{step(), mixture};
    resetCalls();
    filter.propagate();
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(columns, 3);
    for (Eigen::Index i = 0; i < mixture.size(); ++i)
    {
        auto alone = Emrys::KalmanFilter{step(), mixture[i].component};
        alone.propagate();
        EXPECT_EQ(filter.state()[i].component.mean(), alone.state().mean()) << i;
        EXPECT_EQ(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower()) << i;
    }
}

// A Gaussian mixture filter updates its three components by Linearized through the Jacobians a batched range model
// writes in one call of a column per component, under Sequential and in parallel; each component, its weight, and the
// update's log-likelihood are, bitwise, those of the update that evaluates the model at each component, batched(1).
TEST(BatchedAcross, MixtureFilterUpdatesByLinearizedInOneCallOverItsComponents)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const run = [&](Emrys::Batched batched, auto const & policy) {
        auto filter = Emrys::GaussianMixtureFilter{quadraticDragModel(batched), makeMixture(), methods::linearized()};
        resetCalls();
        auto const updated = filter.update(policy, observe(methods::linearized(), rangeModel(batched), z));
        EXPECT_TRUE(updated.has_value());
        return std::pair{std::move(filter), updated.has_value() ? updated->logLikelihood() : 0.0};
    };
    auto const [single, singleLogLikelihood] = run(Emrys::batched(1), Emrys::execution::sequential);
    EXPECT_EQ(calls, 3);
    auto const check = [&](auto const & policy) {
        auto const [whole, logLikelihood] = run(Emrys::batched(), policy);
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(columns, 3);
        EXPECT_EQ(logLikelihood, singleLogLikelihood);
        for (Eigen::Index i = 0; i < whole.state().size(); ++i)
        {
            EXPECT_EQ(whole.state()[i].logWeight, single.state()[i].logWeight) << i;
            EXPECT_EQ(whole.state()[i].component.mean(), single.state()[i].component.mean()) << i;
            EXPECT_EQ(whole.state()[i].component.covarianceLower(), single.state()[i].component.covarianceLower()) << i;
        }
    };
    check(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    check(std::execution::par);
#endif
    // Each posterior component is the one a Kalman filter that evaluates the model at its mean gives it.
    auto const mixture = makeMixture();
    for (Eigen::Index i = 0; i < mixture.size(); ++i)
    {
        auto alone =
            Emrys::KalmanFilter{quadraticDragModel(Emrys::batched()), mixture[i].component, methods::linearized()};
        ASSERT_TRUE(alone.update(observe(methods::linearized(), rangeModel(Emrys::batched()), z)).has_value());
        EXPECT_EQ(single.state()[i].component.mean(), alone.state().mean()) << i;
        EXPECT_EQ(single.state()[i].component.covarianceLower(), alone.state().covarianceLower()) << i;
    }
}

// A Rao-Blackwellized point-mass filter whose 25 cells each have a covariance of their own propagates every cell's
// Gaussian by Linearized through the Jacobians a batched model of the velocity writes in one call of 25 columns,
// under Sequential and in parallel; at batched(1), a call per cell, the cells' Gaussians are the same bitwise.
TEST(BatchedAcross, RbPointMassFilterWithCovariancesPerCellPropagatesByLinearizedInOneCall)
{
    auto const grid = Emrys::regularGrid<State, Position>(Eigen::Vector2d{-3, -3}, Eigen::Vector2d{2, 2}, {5, 5});
    auto const rest =
        GaussianParams<Velocity>{Velocity{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}};
    auto const make = [&](Emrys::Batched batched) {
        return Emrys::RbPointMassFilter{
            velocityDragModel(batched),
            grid,
            rest,
            Emrys::PerPointCovariance{},
            methods::linearized()
        };
    };
    auto single = make(Emrys::batched(1));
    resetCalls();
    single.propagate(timeStep);
    EXPECT_EQ(calls, 25);
    auto const check = [&](auto const & policy) {
        auto whole = make(Emrys::batched());
        resetCalls();
        whole.propagate(policy, timeStep);
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(columns, 25);
        for (Eigen::Index i = 0; i < whole.state().size(); ++i)
        {
            EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
            EXPECT_EQ(whole.state().conditional(i).covarianceLower(), single.state().conditional(i).covarianceLower())
                << i;
        }
    };
    check(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    check(std::execution::par);
#endif
}

// The same filter updates every cell's Gaussian by Linearized through the Jacobians a batched range model writes in
// one call of 25 columns, each at the whole state of the cell's center and its Gaussian's mean, under Sequential and
// in parallel; at batched(1), a call per cell, the cells' weights, Gaussians, and the update's log-likelihood are the
// same bitwise.
TEST(BatchedAcross, RbPointMassFilterWithCovariancesPerCellUpdatesByLinearizedInOneCall)
{
    auto const grid = Emrys::regularGrid<State, Position>(Eigen::Vector2d{-3, -3}, Eigen::Vector2d{2, 2}, {5, 5});
    auto const rest =
        GaussianParams<Velocity>{Velocity{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}};
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const run = [&](Emrys::Batched batched, auto const & policy) {
        auto filter = Emrys::RbPointMassFilter{
            velocityDragModel(Emrys::batched()),
            grid,
            rest,
            Emrys::PerPointCovariance{},
            methods::linearized()
        };
        resetCalls();
        auto const updated = filter.update(policy, observe(methods::linearized(), rangeModel(batched), z));
        EXPECT_TRUE(updated.has_value());
        return std::pair{std::move(filter), updated.has_value() ? updated->logLikelihood() : 0.0};
    };
    auto const [single, singleLogLikelihood] = run(Emrys::batched(1), Emrys::execution::sequential);
    EXPECT_EQ(calls, 25);
    auto const check = [&](auto const & policy) {
        auto const [whole, logLikelihood] = run(Emrys::batched(), policy);
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(columns, 25);
        EXPECT_EQ(logLikelihood, singleLogLikelihood);
        EXPECT_TRUE((whole.state().logWeights() == single.state().logWeights()).all());
        for (Eigen::Index i = 0; i < whole.state().size(); ++i)
        {
            EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
            EXPECT_EQ(whole.state().conditional(i).covarianceLower(), single.state().conditional(i).covarianceLower())
                << i;
        }
    };
    check(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    check(std::execution::par);
#endif
}

// A Rao-Blackwellized particle filter whose particles each have a covariance of their own updates every particle's
// Gaussian by Linearized through the Jacobians a batched range model writes in one call of a column per particle; at
// batched(1) the particles' weights and Gaussians and the update's log-likelihoods are the same bitwise.
TEST(BatchedAcross, RbParticleFilterWithCovariancesPerParticleUpdatesByLinearizedInOneCall)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const run = [&](Emrys::Batched batched) {
        auto rng = std::mt19937_64{5};
        auto filter = Emrys::RbParticleFilter{
            turnModel(Emrys::batched()),
            Emrys::drawParticleGaussian<Position>(makeInitial(), particleCount, rng, Emrys::PerPointCovariance{}),
            methods::unscented()
        };
        resetCalls();
        auto const updated = filter.update(observe(methods::linearized(), rangeModel(batched), z));
        EXPECT_TRUE(updated.has_value());
        return std::pair{std::move(filter), *updated};
    };
    auto const [single, singleUpdate] = run(Emrys::batched(1));
    EXPECT_EQ(calls, particleCount);
    auto const [whole, update] = run(Emrys::batched());
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(columns, particleCount);
    EXPECT_TRUE((update.logLikelihoods() == singleUpdate.logLikelihoods()).all());
    EXPECT_TRUE((whole.state().particles().logWeights() == single.state().particles().logWeights()).all());
    for (Eigen::Index i = 0; i < particleCount; ++i)
    {
        EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
        EXPECT_EQ(whole.state().conditional(i).covarianceLower(), single.state().conditional(i).covarianceLower()) << i;
    }
}

// A Rao-Blackwellized particle filter whose particles each have a covariance of their own propagates by Linearized
// through the Jacobians a batched model writes, which a model that takes plain doubles alone may: one call of a column
// per particle, each at its whole state, the rest's Jacobian the model's columns of it. At batched(1), a call per
// particle, the particles and their Gaussians are the same bitwise.
TEST(BatchedAcross, RbParticleFilterWithCovariancesPerParticlePropagatesByLinearizedInOneCall)
{
    auto const run = [&](Emrys::Batched batched) {
        auto rng = std::mt19937_64{5};
        auto filter = Emrys::RbParticleFilter{
            quadraticDragModel(batched),
            Emrys::drawParticleGaussian<Position>(makeInitial(), particleCount, rng, Emrys::PerPointCovariance{}),
            methods::linearized()
        };
        resetCalls();
        filter.propagate(timeStep, rng);
        return filter;
    };
    auto const single = run(Emrys::batched(1));
    EXPECT_EQ(calls, particleCount);
    auto const whole = run(Emrys::batched());
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(columns, particleCount);
    EXPECT_EQ(whole.state().particles().states(), single.state().particles().states());
    for (Eigen::Index i = 0; i < particleCount; ++i)
    {
        EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
        EXPECT_EQ(whole.state().conditional(i).covarianceLower(), single.state().conditional(i).covarianceLower()) << i;
    }
}
