// Process models whose function returns the increment of the blocks it writes, returnsIncrement() (decisions.md
// [increment-models]), in Models/Increments.h, Models/NamedArguments.h, and Models/ProcessModel.h: each model is
// written twice, once returning the new values of its blocks and once their increment, and the two must propagate
// alike under every method, on a unit quaternion, an angle, and linear blocks, in a composition, over the whole
// state, and over a selected repetition; a written Jacobian of the increment is carried through plus() as automatic
// differentiation carries it, which the Linearized propagation compares; and Hessians written on linear blocks give
// the second-order method's propagation. The expected values are the value forms', which the other tests check;
// the two forms differ only in the order of their floating-point operations, hence the tolerances.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <type_traits>

using Emrys::block;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::continuousNoise;
using Emrys::diffBlock;
using Emrys::DifferenceVector;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::on;
using Emrys::path;
using Emrys::processModel;
using Emrys::RandomWalk;
using Emrys::reads;
using Emrys::Repeated;
using Emrys::returnsIncrement;
using Emrys::writes;

namespace methods = Emrys::methods;

namespace
{

struct Attitude : Emrys::UnitQuaternion
{};

struct Rate : Linear<3>
{};

using Spinning = Composite<Attitude, Rate>;

struct Position : Linear<2>
{};

struct Heading : Emrys::RadiansPi<1>
{};

struct Speed : Linear<1>
{};

struct TurnRate : Linear<1>
{};

using Planar = Composite<Position, Heading, Speed, TurnRate>;

double const timeStep = 0.1;

// A covariance with every coordinate correlated with every other: A A^T + I / 2 for a fixed full A, scaled.
template <int N>
Eigen::Matrix<double, N, N>
correlated(double scale)
{
    Eigen::Matrix<double, N, N> a;
    for (Eigen::Index i = 0; i < N; ++i)
    {
        for (Eigen::Index j = 0; j < N; ++j)
        {
            a(i, j) = 0.3 * std::sin(1.0 + 3.0 * double(i) + 7.0 * double(j));
        }
    }
    return scale * (a * a.transpose() + 0.5 * Eigen::Matrix<double, N, N>::Identity());
}

GaussianParams<Spinning>
spinningPrior()
{
    Eigen::Quaterniond const q = Emrys::UnitQuaternion::exponential(DifferenceVector<Attitude>{0.3, -0.2, 1.0});
    Emrys::ValueVector<Spinning> mean;
    mean << q.coeffs(), 0.4, -0.7, 1.3;
    return {mean, correlated<6>(0.05)};
}

GaussianParams<Planar>
planarPrior()
{
    // A heading near pi, so that plus() wraps the turned heading.
    return {Emrys::ValueVector<Planar>{1.0, -2.0, 3.1, 2.0, 0.6}, correlated<5>(0.02)};
}

// The attitude turned by the rate over the step, returning the new attitude.
auto
spinningValues()
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            DifferenceVector<Attitude, T> const turn = block<Rate>(inSpace, x) * T(dt);
            auto y = Emrys::zeros<T>(outSpace);
            block<Attitude>(outSpace, y) = Emrys::plus<Attitude>(block<Attitude>(inSpace, x), turn);
            return y;
        },
        reads(path<Attitude>, path<Rate>),
        writes(path<Attitude>),
        continuousNoise(on<Attitude>(0.01))
    );
}

// The same model returning the turn alone.
auto
spinningIncrement()
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x, double dt) {
            DifferenceVector<Attitude, T> const turn = block<Rate>(inSpace, x) * T(dt);
            return turn;
        },
        returnsIncrement(),
        reads(path<Attitude>, path<Rate>),
        writes(path<Attitude>),
        continuousNoise(on<Attitude>(0.01))
    );
}

// The same model writing the turn and its Jacobian, dt in the rate's columns and zero in the attitude's.
auto
spinningIncrementWritten()
{
    return processModel(
        [](auto const & inSpace, auto const &, auto const & x, double dt, auto & y) {
            Emrys::value(y) = block<Rate>(inSpace, x) * dt;
            if (Emrys::wantsJacobian<Attitude>(y))
            {
                Emrys::jacobian<Attitude>(y).setZero();
            }
            if (Emrys::wantsJacobian<Rate>(y))
            {
                Emrys::jacobian<Rate>(y) = dt * Eigen::Matrix3d::Identity();
            }
        },
        returnsIncrement(),
        Emrys::writesJacobians(),
        reads(path<Attitude>, path<Rate>),
        writes(path<Attitude>),
        continuousNoise(on<Attitude>(0.01))
    );
}

template <typename Model>
auto
spinning(Model const & model)
{
    return blockwise(model, RandomWalk<Rate>{0.02});
}

// The unicycle of examples/unicycle.cpp, returning the new position and heading.
auto
unicycleValues()
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            T const heading = block<Heading>(inSpace, x)(0);
            T const distance = T(dt) * block<Speed>(inSpace, x)(0);
            auto const displacement = DifferenceVector<Position, T>{
                distance * Eigen::numext::cos(heading),
                distance * Eigen::numext::sin(heading)
            };
            DifferenceVector<Heading, T> const turn = T(dt) * block<TurnRate>(inSpace, x);
            auto y = Emrys::zeros<T>(outSpace);
            block<Position>(outSpace, y) = Emrys::plus<Position>(block<Position>(inSpace, x), displacement);
            block<Heading>(outSpace, y) = Emrys::plus<Heading>(block<Heading>(inSpace, x), turn);
            return y;
        },
        reads(path<Position>, path<Heading>, path<Speed>, path<TurnRate>),
        writes(path<Position>, path<Heading>),
        continuousNoise(on<Position>(0.01))
    );
}

// The same unicycle returning the displacement and the turn, filled by block from zeroDifferences().
auto
unicycleIncrement()
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            T const heading = block<Heading>(inSpace, x)(0);
            T const distance = T(dt) * block<Speed>(inSpace, x)(0);
            auto d = Emrys::zeroDifferences<T>(outSpace);
            diffBlock<Position>(outSpace, d) = DifferenceVector<Position, T>{
                distance * Eigen::numext::cos(heading),
                distance * Eigen::numext::sin(heading)
            };
            diffBlock<Heading>(outSpace, d) = T(dt) * block<TurnRate>(inSpace, x);
            return d;
        },
        returnsIncrement(),
        reads(path<Position>, path<Heading>, path<Speed>, path<TurnRate>),
        writes(path<Position>, path<Heading>),
        continuousNoise(on<Position>(0.01))
    );
}

// The same unicycle writing its increment and the increment's Jacobian, by block, worked by hand.
auto
unicycleIncrementWritten()
{
    return processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            double const heading = block<Heading>(inSpace, x)(0);
            double const speed = block<Speed>(inSpace, x)(0);
            double const c = std::cos(heading);
            double const s = std::sin(heading);
            auto d = Emrys::zeroDifferences<double>(outSpace);
            diffBlock<Position>(outSpace, d) = Eigen::Vector2d{dt * speed * c, dt * speed * s};
            diffBlock<Heading>(outSpace, d) = dt * block<TurnRate>(inSpace, x);
            Emrys::value(y) = d;
            if (Emrys::wantsJacobians(y))
            {
                // Rows: the position's two differences, then the heading's; columns: position, heading, speed,
                // turn rate.
                Eigen::Matrix<double, 3, 5> j = Eigen::Matrix<double, 3, 5>::Zero();
                j.block<2, 1>(0, 2) = Eigen::Vector2d{-dt * speed * s, dt * speed * c};
                j.block<2, 1>(0, 3) = Eigen::Vector2d{dt * c, dt * s};
                j(2, 4) = dt;
                Emrys::jacobian(y) = j;
            }
        },
        returnsIncrement(),
        Emrys::writesJacobians(),
        reads(path<Position>, path<Heading>, path<Speed>, path<TurnRate>),
        writes(path<Position>, path<Heading>),
        continuousNoise(on<Position>(0.01))
    );
}

template <typename Model>
auto
planar(Model const & model)
{
    return blockwise(model, RandomWalk<Speed>{0.1}, RandomWalk<TurnRate>{0.01});
}

// Two propagations agree in their means, compared in the state's differences, and in their covariances' lower
// triangles, to within \a tolerance; the propagation moved the state from the prior's mean \a from.
template <typename Space, typename A, typename B, typename Mean>
void
expectSamePropagation(A const & a, B const & b, Mean const & from, double tolerance)
{
    EXPECT_LT(Emrys::minus(Space{}, a.mean(), b.mean()).norm(), tolerance);
    Eigen::MatrixXd const lowerA = a.covarianceLower().template triangularView<Eigen::Lower>();
    Eigen::MatrixXd const lowerB = b.covarianceLower().template triangularView<Eigen::Lower>();
    EXPECT_LT((lowerA - lowerB).norm(), tolerance);
    EXPECT_GT(Emrys::minus(Space{}, a.mean(), from).norm(), 1e-3);
}

// \a increment and \a values propagate \a prior alike under \a method.
template <typename Space, typename Method, typename Prior, typename Increment, typename Values>
void
expectAlike(Method const & method, Prior const & prior, Increment const & increment, Values const & values)
{
    expectSamePropagation<Space>(
        Emrys::propagate(method, prior, increment, timeStep),
        Emrys::propagate(method, prior, values, timeStep),
        prior.mean(),
        1e-12
    );
}

// A constant-velocity model of linear blocks, returning the new position and velocity, with curvature in the
// velocity: v' = v + dt c(v), with c quadratic, so that the second-order method has a Hessian to add.
Eigen::Matrix2d
curvature(int k)
{
    return k == 0 ? Eigen::Matrix2d{{0.4, 0.1}, {0.1, -0.2}} : Eigen::Matrix2d{{-0.3, 0.2}, {0.2, 0.5}};
}

struct Velocity : Linear<2>
{};

using Moving = Composite<Position, Velocity>;

GaussianParams<Moving>
movingPrior()
{
    return {Emrys::ValueVector<Moving>{1.0, -1.0, 0.5, 2.0}, correlated<4>(0.1)};
}

auto
quadraticValues()
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            Eigen::Matrix<T, 2, 1> const p = block<Position>(inSpace, x);
            Eigen::Matrix<T, 2, 1> const v = block<Velocity>(inSpace, x);
            auto y = Emrys::zeros<T>(outSpace);
            block<Position>(outSpace, y) = p + T(dt) * v;
            block<Velocity>(outSpace, y) = v
                                         + T(dt)
                                               * Eigen::Matrix<T, 2, 1>{
                                                   T(0.5) * v.dot(curvature(0).cast<T>() * v),
                                                   T(0.5) * v.dot(curvature(1).cast<T>() * v)
                                               };
            return y;
        },
        reads(path<Position>, path<Velocity>),
        writes(path<Position>, path<Velocity>),
        continuousNoise(on<Velocity>(0.2))
    );
}

// The same model returning its increment and writing its Jacobian and Hessians.
auto
quadraticIncrementWritten()
{
    return processModel(
        [](auto const & inSpace, auto const &, auto const & x, double dt, auto & y) {
            Eigen::Vector2d const v = block<Velocity>(inSpace, x);
            Eigen::Vector4d increment;
            increment << dt * v, dt * Eigen::Vector2d{0.5 * v.dot(curvature(0) * v), 0.5 * v.dot(curvature(1) * v)};
            Emrys::value(y) = increment;
            if (Emrys::wantsJacobians(y))
            {
                Eigen::Matrix4d j = Eigen::Matrix4d::Zero();
                j.topRightCorner<2, 2>() = dt * Eigen::Matrix2d::Identity();
                j.block<1, 2>(2, 2) = dt * (curvature(0) * v).transpose();
                j.block<1, 2>(3, 2) = dt * (curvature(1) * v).transpose();
                Emrys::jacobian(y) = j;
            }
            if (Emrys::wantsHessians(y))
            {
                for (int k = 0; k < 4; ++k)
                {
                    auto h = Emrys::hessian(y, k);
                    h.setZero();
                    if (k >= 2)
                    {
                        h.template bottomRightCorner<2, 2>() = dt * curvature(k - 2);
                    }
                }
            }
        },
        returnsIncrement(),
        Emrys::writesHessians(),
        reads(path<Position>, path<Velocity>),
        writes(path<Position>, path<Velocity>),
        continuousNoise(on<Velocity>(0.2))
    );
}

}  // namespace

// zeroDifferences() is a zero vector with the space's difference dimension: three for a unit quaternion's four
// values.
TEST(IncrementModels, ZeroDifferencesHasTheDifferenceDimension)
{
    auto const d = Emrys::zeroDifferences<float>(Spinning{});
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(d)>, DifferenceVector<Spinning, float>>);
    EXPECT_EQ(d.size(), 6);
    EXPECT_TRUE(d.isZero(0));
}

// The attitude's increment, the turn, propagates as the model that applies plus() itself, under every method,
// differentiated automatically and with the increment's Jacobian written.
TEST(IncrementModels, AnAttitudeIncrementPropagatesAsItsValueForm)
{
    auto const values = spinning(spinningValues());
    auto const increment = spinning(spinningIncrement());
    auto const written = spinning(spinningIncrementWritten());
    auto const prior = spinningPrior();
    auto const check = [&](auto const & method) {
        expectAlike<Spinning>(method, prior, increment, values);
        expectAlike<Spinning>(method, prior, written, values);
    };
    check(methods::linearized());
    check(methods::unscented());
    check(methods::cubature());
    check(methods::sphericalSimplex());
    check(methods::gaussHermite<3>());
    check(methods::dividedDifference<2>());
    expectAlike<Spinning>(methods::secondOrder(), prior, increment, values);
}

// A turn rate of zero leaves the noise-free step at the attitude read, and the noise-free step of the increment
// form is the value form's.
TEST(IncrementModels, TheNoiseFreeStepAppliesPlus)
{
    auto const model = spinning(spinningIncrement());
    auto x = spinningPrior().mean();
    Emrys::ValueVector<Spinning> const moved = Emrys::propagate(Spinning{}, x, model, timeStep);
    Emrys::ValueVector<Spinning> const expected = Emrys::propagate(Spinning{}, x, spinning(spinningValues()), timeStep);
    EXPECT_LT((moved - expected).norm(), 1e-14);
    block<Rate>(Spinning{}, x).setZero();
    Emrys::ValueVector<Spinning> const still = Emrys::propagate(Spinning{}, x, model, timeStep);
    EXPECT_LT((still - x).norm(), 1e-14);
}

// The unicycle's displacement and turn propagate as the model that applies plus() itself, with the heading near
// pi so that plus() wraps it, under every method, differentiated automatically and with the Jacobian written.
TEST(IncrementModels, AUnicycleIncrementPropagatesAsItsValueForm)
{
    auto const values = planar(unicycleValues());
    auto const increment = planar(unicycleIncrement());
    auto const written = planar(unicycleIncrementWritten());
    auto const prior = planarPrior();
    auto const check = [&](auto const & method) {
        expectAlike<Planar>(method, prior, increment, values);
        expectAlike<Planar>(method, prior, written, values);
    };
    check(methods::linearized());
    check(methods::unscented());
    check(methods::cubature());
    check(methods::dividedDifference<2>());
    expectAlike<Planar>(methods::secondOrder(), prior, increment, values);
}

// Hessians written on linear blocks are the increment's, and the second-order propagation is the value form's,
// which differentiates the whole function twice.
TEST(IncrementModels, HessiansOnLinearBlocksAreTheIncrements)
{
    auto const prior = movingPrior();
    expectAlike<Moving>(methods::secondOrder(), prior, quadraticIncrementWritten(), quadraticValues());
    expectAlike<Moving>(methods::linearized(), prior, quadraticIncrementWritten(), quadraticValues());
    expectAlike<Moving>(methods::unscented(), prior, quadraticIncrementWritten(), quadraticValues());
}

// A whole-state model, without reads() and writes(), returns the increment of the whole state.
TEST(IncrementModels, AWholeStateModelReturnsTheWholeIncrement)
{
    using PlainState = Linear<4>;
    auto const wholeDensity = [] {
        return Eigen::Matrix4d{Eigen::Vector4d{0.0, 0.0, 0.3, 0.3}.asDiagonal()};
    };
    auto const increment = processModel(
        []<typename T>(auto const & x, double dt) {
            Eigen::Matrix<T, 4, 1> d = Eigen::Matrix<T, 4, 1>::Zero();
            d.template head<2>() = T(dt) * x.template tail<2>();
            return d;
        },
        returnsIncrement(),
        continuousNoise(wholeDensity())
    );
    auto const values = processModel(
        []<typename T>(auto const & x, double dt) {
            Eigen::Matrix<T, 4, 1> y = x;
            y.template head<2>() += T(dt) * x.template tail<2>();
            return y;
        },
        continuousNoise(wholeDensity())
    );
    auto const prior = GaussianParams<PlainState>{movingPrior().mean(), movingPrior().covariance().value()};
    expectAlike<PlainState>(methods::linearized(), prior, increment, values);
    expectAlike<PlainState>(methods::unscented(), prior, increment, values);
}

// affine() of an increment model of linear blocks says the increment is affine in what it names, and the whole
// map with it: the propagation equals the one without affine(), which spreads points over every input.
TEST(IncrementModels, AffineIncrementsOfLinearBlocks)
{
    auto const increment = [](auto const &... affine) {
        return processModel(
            []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
                auto d = Emrys::zeroDifferences<T>(outSpace);
                diffBlock<Position>(outSpace, d) = T(dt) * block<Velocity>(inSpace, x);
                return d;
            },
            returnsIncrement(),
            reads(path<Position>, path<Velocity>),
            writes(path<Position>),
            continuousNoise(on<Position>(0.01)),
            affine...
        );
    };
    auto const model = [&](auto const & position) {
        return blockwise(position, RandomWalk<Velocity>{0.2});
    };
    auto const prior = movingPrior();
    expectAlike<Moving>(
        methods::unscented(),
        prior,
        model(increment(Emrys::affine(path<Position>, path<Velocity>))),
        model(increment())
    );
}

namespace
{

struct Vehicle : Composite<Position, Velocity>
{};

struct Fleet : Repeated<Vehicle, 4>
{
    using Repeated::Repeated;
};

// Each vehicle of the input, four coordinates each, moved by its velocity over the step.
auto const moveAll = []<typename T>(auto const & x, double dt) {
    Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, 16, 1> y = x;
    for (Eigen::Index i = 0; i < x.size() / 4; ++i)
    {
        y.template segment<2>(4 * i) += T(dt) * x.template segment<2>(4 * i + 2);
    }
    return y;
};

// moveAll()'s increment.
auto const moveAllIncrement = []<typename T>(auto const & x, double dt) {
    Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, 16, 1> d =
        Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, 16, 1>::Zero(x.size());
    for (Eigen::Index i = 0; i < x.size() / 4; ++i)
    {
        d.template segment<2>(4 * i) = T(dt) * x.template segment<2>(4 * i + 2);
    }
    return d;
};

// The vehicles of the input held as they are.
auto const hold = []<typename T>(auto const & x, double) {
    return Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, 16, 1>{x};
};

}  // namespace

// A part that writes one repetition of a repeated block reads that repetition, and its increment moves it as the
// part that returns the new values does.
TEST(IncrementModels, ASelectedRepetitionIsMovedByItsIncrement)
{
    auto const values = blockwise(
        processModel(moveAll, reads(path<Fleet>[1]), writes(path<Fleet>[1]), continuousNoise(0.3)),
        processModel(hold, reads(path<Fleet>[std::array{0, 2}]), writes(path<Fleet>[std::array{0, 2}]))
    );
    auto const increment = blockwise(
        processModel(
            moveAllIncrement,
            returnsIncrement(),
            reads(path<Fleet>[1]),
            writes(path<Fleet>[1]),
            continuousNoise(0.3)
        ),
        processModel(hold, reads(path<Fleet>[std::array{0, 2}]), writes(path<Fleet>[std::array{0, 2}]))
    );
    Eigen::Matrix<double, 12, 1> mean;
    mean << 1.0, 2.0, 0.3, -0.4, -3.0, 8.0, 1.1, 0.2, 6.0, -7.0, -0.6, 0.9;
    auto const prior = GaussianParams<Fleet>{Fleet{Vehicle{}, 3}, mean, correlated<12>(0.1)};
    auto const linearized = Emrys::propagate(methods::linearized(), prior, increment, timeStep);
    auto const expected = Emrys::propagate(methods::linearized(), prior, values, timeStep);
    EXPECT_LT((linearized.mean() - expected.mean()).norm(), 1e-12);
    EXPECT_LT((linearized.covariance().value() - expected.covariance().value()).norm(), 1e-12);
    auto const unscented = Emrys::propagate(methods::unscented(), prior, increment, timeStep);
    auto const expectedUnscented = Emrys::propagate(methods::unscented(), prior, values, timeStep);
    EXPECT_LT((unscented.mean() - expectedUnscented.mean()).norm(), 1e-12);
    EXPECT_LT((unscented.covariance().value() - expectedUnscented.covariance().value()).norm(), 1e-12);
}
