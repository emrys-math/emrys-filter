// Batched increment models ([increment-models], [batched-functions]): a batched increment propagates as its value
// form, moves each column of several blocks, steps a mixture's components in one call, and writes its shared
// Jacobians once when affine.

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
using Emrys::continuousNoise;
using Emrys::diffBlock;
using Emrys::DifferenceVector;
using Emrys::GaussianParams;
using Emrys::on;
using Emrys::path;
using Emrys::processModel;
using Emrys::RandomWalk;
using Emrys::reads;
using Emrys::returnsIncrement;
using Emrys::writes;

namespace methods = Emrys::methods;
using namespace EmrysTest::IncrementModels;

namespace
{

// The turn of spinningIncrement() for every point at once, batched(): a column of the attitude's differences per
// point, three rows in the place of the attitude's four values.
auto
spinningIncrementBatched(Emrys::Batched batched)
{
    return processModel(
        [](auto const & inSpace, auto const &, auto const & x, double dt, auto & y) {
            Emrys::values(y) = block<Rate>(inSpace, x) * dt;
        },
        returnsIncrement(),
        batched,
        reads(path<Attitude>, path<Rate>),
        writes(path<Attitude>),
        continuousNoise(on<Attitude>(0.01))
    );
}

// The same writing the turn's Jacobian for each point, as spinningIncrementWritten() writes it.
auto
spinningIncrementBatchedWritten(Emrys::Batched batched)
{
    return processModel(
        [](auto const & inSpace, auto const &, auto const & x, double dt, auto & y) {
            Emrys::values(y) = block<Rate>(inSpace, x) * dt;
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                if (Emrys::wantsJacobian<Attitude>(y))
                {
                    Emrys::jacobian<Attitude>(y, j).setZero();
                }
                if (Emrys::wantsJacobian<Rate>(y))
                {
                    Emrys::jacobian<Rate>(y, j) = dt * Eigen::Matrix3d::Identity();
                }
            }
        },
        returnsIncrement(),
        batched,
        Emrys::writesJacobians(),
        reads(path<Attitude>, path<Rate>),
        writes(path<Attitude>),
        continuousNoise(on<Attitude>(0.01))
    );
}

// The attitude turned by the rate, and the rate decaying, over the step: a model that writes both blocks it reads,
// returning their new values.
auto
decayingValues()
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            DifferenceVector<Attitude, T> const turn = block<Rate>(inSpace, x) * T(dt);
            auto y = Emrys::zeros<T>(outSpace);
            block<Attitude>(outSpace, y) = Emrys::plus<Attitude>(block<Attitude>(inSpace, x), turn);
            block<Rate>(outSpace, y) = block<Rate>(inSpace, x) * T(1.0 - 0.5 * dt);
            return y;
        },
        reads(path<Attitude>, path<Rate>),
        writes(path<Attitude>, path<Rate>),
        continuousNoise(on<Attitude>(0.01), on<Rate>(0.02))
    );
}

// The same returning the increment of both blocks for every point at once: six rows per point in the place of
// seven values, so that every column but the first is moved from where its increment was written.
auto
decayingIncrementBatched(Emrys::Batched batched)
{
    return processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            auto increments = Emrys::values(y);
            diffBlock<Attitude>(outSpace, increments) = block<Rate>(inSpace, x) * dt;
            diffBlock<Rate>(outSpace, increments) = block<Rate>(inSpace, x) * (-0.5 * dt);
        },
        returnsIncrement(),
        batched,
        reads(path<Attitude>, path<Rate>),
        writes(path<Attitude>, path<Rate>),
        continuousNoise(on<Attitude>(0.01), on<Rate>(0.02))
    );
}

// A second Gaussian over Spinning, turned and spun otherwise than spinningPrior()'s.
GaussianParams<Spinning>
otherSpinningPrior()
{
    Eigen::Quaterniond const q = Emrys::UnitQuaternion<>::exp(DifferenceVector<Attitude>{-0.5, 0.4, 0.2});
    Emrys::ValueVector<Spinning> mean;
    mean << q.coeffs(), 1.0, 0.2, -0.3;
    return {mean, correlated<6>(0.08)};
}

}  // namespace

// The attitude's increment written for every point at once, batched() whole and in calls of two points,
// propagates as the model that applies plus() itself, under every method that evaluates a batch, differentiated
// automatically and with the increment's Jacobian written.
TEST(IncrementModels, ABatchedIncrementPropagatesAsItsValueForm)
{
    auto const values = spinning(spinningValues());
    auto const prior = spinningPrior();
    for (auto const batched : {Emrys::batched(), Emrys::batched(2)})
    {
        auto const increment = spinning(spinningIncrementBatched(batched));
        auto const written = spinning(spinningIncrementBatchedWritten(batched));
        auto const check = [&](auto const & method) {
            expectAlike<Spinning>(method, prior, increment, values);
            expectAlike<Spinning>(method, prior, written, values);
        };
        check(methods::linearized());
        check(methods::unscented());
        check(methods::cubature());
        check(methods::dividedDifference<2>());
    }
}

// The increments of two blocks, a unit quaternion and a linear block, written for every point at once, move each
// point as the model that returns the new values moves it, though each column's increment is written where the
// values of the columns before it are.
TEST(IncrementModels, ABatchedIncrementOfSeveralBlocksMovesEachColumn)
{
    auto const values = decayingValues();
    auto const prior = spinningPrior();
    for (auto const batched : {Emrys::batched(), Emrys::batched(3)})
    {
        auto const increment = decayingIncrementBatched(batched);
        expectAlike<Spinning>(methods::linearized(), prior, increment, values);
        expectAlike<Spinning>(methods::unscented(), prior, increment, values);
        expectAlike<Spinning>(methods::cubature(), prior, increment, values);
    }
}

// A mixture's components step by Linearized in one call of a batched increment, with its Jacobian differentiated
// and written: each component as the model that applies plus() itself steps it alone.
TEST(IncrementModels, AMixtureStepsByABatchedIncrementInOneCall)
{
    auto mixture = Emrys::GaussianMixtureParams<Spinning>{Spinning{}};
    mixture.add(std::log(0.4), spinningPrior().mean(), spinningPrior().covarianceLower());
    mixture.add(std::log(0.6), otherSpinningPrior().mean(), otherSpinningPrior().covarianceLower());
    auto const check = [&](auto const & model) {
        auto filter = Emrys::GaussianMixtureFilter{model, mixture, methods::linearized()};
        filter.propagate(timeStep);
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            auto alone = Emrys::KalmanFilter{spinning(spinningValues()), mixture[i].component, methods::linearized()};
            alone.propagate(timeStep);
            expectSamePropagation<Spinning>(
                filter.state()[i].component,
                alone.state(),
                mixture[i].component.mean(),
                1e-12
            );
        }
    };
    check(spinning(spinningIncrementBatched(Emrys::batched())));
    check(spinning(spinningIncrementBatchedWritten(Emrys::batched())));
}

// affine() of a batched increment model of linear blocks, with the Jacobians it names shared() written once for
// every point: the propagation equals the one without affine().
TEST(IncrementModels, ABatchedAffineIncrementWritesItsSharedJacobiansOnce)
{
    auto const increment = processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            auto increments = Emrys::values(y);
            diffBlock<Position>(outSpace, increments) = dt * block<Velocity>(inSpace, x);
            if (Emrys::wantsJacobian<Position>(y))
            {
                Emrys::jacobian<Position>(y).setZero();
            }
            if (Emrys::wantsJacobian<Velocity>(y))
            {
                Emrys::jacobian<Velocity>(y) = dt * Eigen::Matrix2d::Identity();
            }
        },
        returnsIncrement(),
        Emrys::batched(),
        Emrys::writesJacobians(),
        reads(path<Position>, path<Velocity>),
        writes(path<Position>),
        continuousNoise(on<Position>(0.01)),
        Emrys::affine(Emrys::shared(path<Position>), Emrys::shared(path<Velocity>))
    );
    auto const values = processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            block<Position>(outSpace, y) = block<Position>(inSpace, x) + T(dt) * block<Velocity>(inSpace, x);
            return y;
        },
        reads(path<Position>, path<Velocity>),
        writes(path<Position>),
        continuousNoise(on<Position>(0.01))
    );
    auto const model = [&](auto const & position) {
        return blockwise(position, RandomWalk<Velocity>{0.2});
    };
    auto const prior = movingPrior();
    expectAlike<Moving>(methods::unscented(), prior, model(increment), model(values));
    expectAlike<Moving>(methods::linearized(), prior, model(increment), model(values));
    // A mixture's components by Linearized in one call, a column each: the shared Jacobians are written once,
    // apart from the columns.
    auto shifted = prior.mean().eval();
    shifted(0) += 1.0;
    auto mixture = Emrys::GaussianMixtureParams<Moving>{Moving{}};
    mixture.add(std::log(0.4), prior.mean(), prior.covarianceLower());
    mixture.add(std::log(0.6), shifted, prior.covarianceLower());
    auto filter = Emrys::GaussianMixtureFilter{model(increment), mixture, methods::linearized()};
    filter.propagate(timeStep);
    for (Eigen::Index i = 0; i < mixture.size(); ++i)
    {
        auto alone = Emrys::KalmanFilter{model(values), mixture[i].component, methods::linearized()};
        alone.propagate(timeStep);
        expectSamePropagation<Moving>(filter.state()[i].component, alone.state(), mixture[i].component.mean(), 1e-12);
    }
}
