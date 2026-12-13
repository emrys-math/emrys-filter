// The code that docs/process-models.md shows: tools/page_snippets.py copies
// each region into the page.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>

namespace {

namespace builtIn {

// snippet: built-in-tags
struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
struct Acceleration : Emrys::Linear<2> {};
struct Bias : Emrys::Linear<1> {};
using State = Emrys::Composite<Position, Velocity, Acceleration, Bias>;

// end snippet: built-in-tags

TEST(PagesProcessModels, BuiltInModelsComposeBlockwise) {
    double const dt = 0.5;
    auto const state = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.5, 0.0, 0.2, 0.1},
        Emrys::DifferenceMatrix<State>::Identity()};

    // snippet: built-in
    auto const model = Emrys::blockwise(
        Emrys::ConstantAcceleration<Position, Velocity, Acceleration>{0.1},
        Emrys::OrnsteinUhlenbeck<Bias>{
            Emrys::TimeConstant{60.0},
            Emrys::StationaryVariance{0.25}});
    auto const propagated =
        Emrys::propagate(Emrys::methods::linearized(), state, model, dt);
    // end snippet: built-in

    // The position moves by the velocity and half the acceleration's step.
    EXPECT_NEAR(propagated.mean()(0), 0.5, 1e-12);
    EXPECT_NEAR(propagated.mean()(1), 0.25 + 0.5 * 0.2 * 0.25, 1e-12);
    EXPECT_LT(propagated.mean()(6), 0.1);
}

}  // namespace builtIn

namespace written {

struct Position : Emrys::Linear<2> {};
struct Heading : Emrys::RadiansPi<1> {};
struct Speed : Emrys::Linear<1> {};
struct TurnRate : Emrys::Linear<1> {};
using State = Emrys::Composite<Position, Heading, Speed, TurnRate>;

TEST(PagesProcessModels, AModelOfTheUsersOwnReadsAndWritesBlocks) {
    // snippet: unicycle
    auto const unicycle = Emrys::processModel(
        // inSpace and outSpace are the spaces that reads() and writes() define;
        // x is a vector in inSpace, read by block; the result is a vector in
        // outSpace, built from zeros<T>(outSpace) and filled by block. T is
        // the scalar of x, which the call supplies, so that Linearized can
        // differentiate the function.
        []<typename T>(
            auto const & inSpace,
            auto const & outSpace,
            auto const & x,
            double dt) {
            using Emrys::block;
            T const heading = block<Heading>(inSpace, x)(0);
            T const distance = dt * block<Speed>(inSpace, x)(0);
            auto const displacement = Emrys::DifferenceVector<Position, T>{
                distance * Eigen::numext::cos(heading),
                distance * Eigen::numext::sin(heading)};
            Emrys::DifferenceVector<Heading, T> const turn =
                dt * block<TurnRate>(inSpace, x);
            auto y = Emrys::zeros<T>(outSpace);
            block<Position>(outSpace, y) = Emrys::plus<Position>(
                block<Position>(inSpace, x),
                displacement);
            block<Heading>(outSpace, y) =
                Emrys::plus<Heading>(block<Heading>(inSpace, x), turn);
            return y;
        },
        Emrys::reads(
            Emrys::path<Position>,
            Emrys::path<Heading>,
            Emrys::path<Speed>,
            Emrys::path<TurnRate>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Heading>),
        // or additiveNoise(), or neither
        Emrys::continuousNoise(Emrys::on<Heading>(0.01)));
    // end snippet: unicycle

    auto const model = Emrys::blockwise(
        unicycle,
        Emrys::RandomWalk<Speed>{0.1},
        Emrys::RandomWalk<TurnRate>{0.01});
    auto const state = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 0.0, 2.0, 0.1},
        Emrys::DifferenceMatrix<State>::Identity()};
    auto const propagated =
        Emrys::propagate(Emrys::methods::linearized(), state, model, 0.5);
    EXPECT_NEAR(propagated.mean()(0), 1.0, 1e-12);
    EXPECT_NEAR(propagated.mean()(2), 0.05, 1e-12);
}

TEST(PagesProcessModels, AModelMayReturnTheIncrementOfTheBlocksItWrites) {
    // snippet: unicycle-increment
    auto const unicycle = Emrys::processModel(
        // The function returns the increment of the blocks writes() names,
        // a vector in outSpace's differences built from
        // zeroDifferences<T>(outSpace) and filled by block;
        // returnsIncrement() applies it to each block with plus().
        []<typename T>(
            auto const & inSpace,
            auto const & outSpace,
            auto const & x,
            double dt) {
            using Emrys::block;
            using Emrys::diffBlock;
            T const heading = block<Heading>(inSpace, x)(0);
            T const distance = dt * block<Speed>(inSpace, x)(0);
            auto const displacement = Emrys::DifferenceVector<Position, T>{
                distance * Eigen::numext::cos(heading),
                distance * Eigen::numext::sin(heading)};
            Emrys::DifferenceVector<Heading, T> const turn =
                dt * block<TurnRate>(inSpace, x);
            auto d = Emrys::zeroDifferences<T>(outSpace);
            diffBlock<Position>(outSpace, d) = displacement;
            diffBlock<Heading>(outSpace, d) = turn;
            return d;
        },
        Emrys::returnsIncrement(),
        Emrys::reads(
            Emrys::path<Position>,
            Emrys::path<Heading>,
            Emrys::path<Speed>,
            Emrys::path<TurnRate>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Heading>),
        Emrys::continuousNoise(Emrys::on<Heading>(0.01)));
    // end snippet: unicycle-increment

    auto const model = Emrys::blockwise(
        unicycle,
        Emrys::RandomWalk<Speed>{0.1},
        Emrys::RandomWalk<TurnRate>{0.01});
    auto const state = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 0.0, 2.0, 0.1},
        Emrys::DifferenceMatrix<State>::Identity()};
    auto const propagated =
        Emrys::propagate(Emrys::methods::linearized(), state, model, 0.5);
    EXPECT_NEAR(propagated.mean()(0), 1.0, 1e-12);
    EXPECT_NEAR(propagated.mean()(2), 0.05, 1e-12);
}

}  // namespace written

namespace inputs {

struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
struct Bias : Emrys::Linear<1> {};
using State = Emrys::Composite<Position, Velocity, Bias>;

// snippet: input-tags
struct SpecificForce : Emrys::Linear<2> {};
struct Gravity : Emrys::Linear<2> {};

// end snippet: input-tags

TEST(PagesProcessModels, APropagationTakesItsInputsByTag) {
    auto const state = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.0, 0.0},
        Emrys::DifferenceMatrix<State>::Identity()};
    auto const accelerometer = Emrys::GaussianParams<SpecificForce>{
        Emrys::ValueVector<SpecificForce>{0.0, 9.81},
        0.01 * Emrys::DifferenceMatrix<SpecificForce>::Identity()};
    auto const g = Emrys::ValueVector<Gravity>{0.0, -9.81};

    // snippet: inputs
    auto const driven = Emrys::processModel(
        []<typename T>(
            auto const & inSpace,
            auto const & outSpace,
            auto const & x,
            double dt) {
            using Emrys::block;
            Emrys::DifferenceVector<Velocity, T> const a =
                block<SpecificForce>(inSpace, x) + block<Gravity>(inSpace, x);
            auto y = Emrys::zeros<T>(outSpace);
            block<Position>(outSpace, y) = block<Position>(inSpace, x)
                                         + dt * block<Velocity>(inSpace, x)
                                         + (dt * dt / 2) * a;
            block<Velocity>(outSpace, y) = block<Velocity>(inSpace, x) + dt * a;
            return y;
        },
        Emrys::reads(
            Emrys::path<Position>,
            Emrys::path<Velocity>,
            Emrys::path<SpecificForce>,
            Emrys::path<Gravity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>));
    auto const propagated = Emrys::propagate(
        Emrys::methods::unscented(),
        state,
        Emrys::blockwise(driven, Emrys::RandomWalk<Bias>{1e-8}),
        0.1,
        accelerometer,
        Emrys::sure<Gravity>(g));
    // end snippet: inputs

    // The force cancels gravity, so the velocity stays and the position
    // moves by it; the accelerometer's noise reaches the velocity.
    EXPECT_NEAR(propagated.mean()(0), 0.1, 1e-9);
    EXPECT_NEAR(propagated.mean()(2), 1.0, 1e-9);
    EXPECT_GT(propagated.covarianceLower()(2, 2), 1.0);
}

TEST(PagesProcessModels, AStepIsAScalarOrADuration) {
    auto const prior = Emrys::GaussianParams<Position>{
        Emrys::ValueVector<Position>{0.0, 0.0},
        Emrys::DifferenceMatrix<Position>::Identity()};
    auto filter = Emrys::KalmanFilter{Emrys::RandomWalk<Position>{1.0}, prior};

    // snippet: time-steps
    using namespace std::chrono_literals;
    filter.propagate(0.01);  // in the unit of the model's parameters
    filter.propagate(10ms);  // 0.01 seconds: 10 / 1000 in the filter's scalar
    // end snippet: time-steps

    EXPECT_NEAR(filter.state().covarianceLower()(0, 0), 1.02, 1e-12);
}

}  // namespace inputs

}  // namespace
