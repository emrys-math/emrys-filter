// Increment models ([increment-models]) over the whole state, on linear blocks, and on a selected repetition: Hessians
// written on linear blocks give the second-order method's propagation, a whole-state model returns the whole
// increment, affine increments of linear blocks and a selected repetition propagate as their value forms do, to
// rounding.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include "Models/increment_problem.h"

#include <array>
#include <cmath>
#include <type_traits>

using Emrys::block;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::continuousNoise;
using Emrys::diffBlock;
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
using namespace EmrysTest::IncrementModels;

namespace
{

// A constant-velocity model of linear blocks, returning the new position and velocity, with curvature in the
// velocity: v' = v + dt c(v), with c quadratic, so that the second-order method has a Hessian to add.
Eigen::Matrix2d
curvature(int k)
{
    return k == 0 ? Eigen::Matrix2d{{0.4, 0.1}, {0.1, -0.2}} : Eigen::Matrix2d{{-0.3, 0.2}, {0.2, 0.5}};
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
