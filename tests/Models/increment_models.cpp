// Process models whose function returns the increment of the blocks it writes, returnsIncrement() (decisions.md
// [increment-models]), in Models/Increments.h, Models/NamedArguments.h, and Models/ProcessModel.h: each model is
// written twice, once returning the new values of its blocks and once their increment, and the two must propagate
// alike under every method, on a unit quaternion, an angle, and linear blocks; the noise-free step applies plus(). The
// expected values are the value forms', which the other tests check; the two forms differ only in the order of their
// floating-point operations, hence the tolerances. The affine, whole-state, and selected cases are in
// increment_affine.cpp, and the batched ones in increment_batched.cpp.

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
using Emrys::DifferenceVector;
using Emrys::GaussianParams;
using Emrys::Linear;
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

struct Heading : Emrys::RadiansPi<1>
{};

struct Speed : Linear<1>
{};

struct TurnRate : Linear<1>
{};

using Planar = Composite<Position, Heading, Speed, TurnRate>;

GaussianParams<Planar>
planarPrior()
{
    // A heading near pi, so that plus() wraps the turned heading.
    return {Emrys::ValueVector<Planar>{1.0, -2.0, 3.1, 2.0, 0.6}, correlated<5>(0.02)};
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
