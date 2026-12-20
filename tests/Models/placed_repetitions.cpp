// Models placed on repetitions of a repeated block by a path value (decisions.md
// [placed-repetitions], [model-placement]): on(path<Fleet>[k], model) on one repetition, and
// onEach(path<Fleet>[repetitions], model) on each of a sequence or a list. A state written with one tag per
// repetition, Composite<First, Second, Third>, has the coordinates of a Fleet of three vehicles, in the same
// order, so a model placed on a repetition must propagate as the model placed on its tagged block;
// the two differ only in the sizes Eigen fixes at compile time, hence the tolerance. Also covered: models
// placed on one repetition that each write a block of it, an input with a value per repetition selected, and the
// selections the placed model's named arguments hold. A placement resolves to coordinates before a method steps
// through them, so one method, Linearized, runs each check (#139). The measurements and the items read from outside
// the placed block are in placed_repetition_reads.cpp.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>

#include <gtest/gtest.h>

#include "Models/placed_repetitions_problem.h"

#include <array>
#include <cmath>
#include <type_traits>

using Emrys::block;
using Emrys::blockwise;
using Emrys::continuousNoise;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::on;
using Emrys::onEach;
using Emrys::path;
using Emrys::processModel;
using Emrys::reads;
using Emrys::Repeated;
using Emrys::writes;
using Emrys::zeros;
using namespace EmrysTest::PlacedRepetitions;

namespace
{

/// the push a vehicle reads as an input, a value per vehicle pushed, and the names of the tagged ones
struct Push : Linear<2>
{};

struct Pushes : Repeated<Push, 5>
{
    using Repeated::Repeated;
};

struct FirstPush : Linear<2>
{};

struct ThirdPush : Linear<2>
{};

// A vehicle that holds its course, with spectral density 0.05 on its velocity.
auto
cruising()
{
    return processModel(
        []<typename T>(auto const & x, double dt) {
            Eigen::Vector<T, 4> y;
            y << x.template head<2>() + dt * x.template tail<2>(), x.template tail<2>();
            return y;
        },
        reads(path<Position>, path<Velocity>),
        writes(path<Position>, path<Velocity>),
        continuousNoise(on<Velocity>(0.05))
    );
}

// A vehicle pushed by the input Push, which moves its velocity and, through the square of its
// velocity, its position.
auto
pushed()
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = zeros<T>(outSpace);
            auto const v = block<Velocity>(inSpace, x);
            block<Position>(outSpace, y) = block<Position>(inSpace, x) + dt * v + T(0.1) * v.cwiseProduct(v);
            block<Velocity>(outSpace, y) = v + dt * block<Push>(inSpace, x);
            return y;
        },
        reads(path<Position>, path<Velocity>, path<Push>),
        writes(path<Position>, path<Velocity>),
        continuousNoise(on<Velocity>(0.2))
    );
}

// A velocity that turns by a quarter of the step, written alone.
auto
spinning()
{
    return processModel(
        []<typename T>(auto const & x, double dt) {
            T const c = T(std::cos(0.25 * dt));
            T const s = T(std::sin(0.25 * dt));
            return Eigen::Vector<T, 2>{c * x(0) - s * x(1), s * x(0) + c * x(1)};
        },
        reads(path<Velocity>),
        writes(path<Velocity>),
        continuousNoise(0.3)
    );
}

// A position that moves by the velocity, written alone.
auto
moving()
{
    return processModel(
        []<typename T>(auto const & x, double dt) {
            return Eigen::Vector<T, 2>{
                x.template head<2>() + dt * x.template tail<2>()
                + T(0.1) * x.template tail<2>().cwiseProduct(x.template tail<2>())
            };
        },
        reads(path<Position>, path<Velocity>),
        writes(path<Position>),
        continuousNoise(0.05)
    );
}

}  // namespace

// A model placed on one repetition reads and writes each of its blocks through the repetition,
// under a name of its own, and holds the repetition in each item.
TEST(PlacedRepetitions, OnOneRepetitionHoldsIt)
{
    auto const placed = on(path<Fleet>[1], turning());
    auto const & placedReads = placed.namedArgument<Emrys::internal::NamedArgumentKind::reads>();
    using Item = std::remove_cvref_t<decltype(placedReads)>::Item<0>;
    static_assert(std::is_same_v<Item::PathType, Emrys::TagPath<Fleet, Position>>);
    static_assert(std::is_same_v<Item::SelectionType, Eigen::Index>);
    EXPECT_EQ(placedReads.selection<0>(), 1);
    EXPECT_EQ(placedReads.selection<1>(), 1);
    auto const & placedWrites = placed.namedArgument<Emrys::internal::NamedArgumentKind::writes>();
    EXPECT_EQ(placedWrites.selection<0>(), 1);
    EXPECT_EQ(placedWrites.selection<1>(), 1);
}

// A model placed on vehicle 1 beside a part that carries the others propagates as the model placed
// on the tagged block Second.
TEST(PlacedRepetitions, OnOneRepetitionIsOnItsTaggedBlock)
{
    expectSamePropagations(
        blockwise(on(path<Fleet>[1], turning()), onEach(path<Fleet>[std::array{0, 2}], cruising())),
        blockwise(on<First>(cruising()), on<Second>(turning()), on<Third>(cruising()))
    );
}

// A model placed on each of a list of vehicles, in an order that is not the state's, and on each of
// a sequence, propagates as the model placed on each tagged block.
TEST(PlacedRepetitions, OnEachOfASelectionIsOnEachTaggedBlock)
{
    expectSamePropagations(
        blockwise(onEach(path<Fleet>[std::array{2, 0}], turning()), on(path<Fleet>[1], cruising())),
        blockwise(on<First>(turning()), on<Second>(cruising()), on<Third>(turning()))
    );
    expectSamePropagations(
        blockwise(onEach(path<Fleet>[Eigen::seqN(1, 2)], turning()), on(path<Fleet>[0], cruising())),
        blockwise(on<First>(cruising()), on<Second>(turning()), on<Third>(turning()))
    );
    expectSamePropagations(
        blockwise(onEach(path<Fleet>[Eigen::placeholders::lastN(2)], turning()), on(path<Fleet>[0], cruising())),
        blockwise(on<First>(cruising()), on<Second>(turning()), on<Third>(turning()))
    );
}

// Two models placed on one repetition, each writing one of its blocks, propagate as the two placed on
// the tagged block.
TEST(PlacedRepetitions, ModelsOnOneRepetitionWriteItsBlocks)
{
    expectSamePropagations(
        blockwise(
            on(path<Fleet>[1], spinning()),
            on(path<Fleet>[1], moving()),
            onEach(path<Fleet>[std::array{0, 2}], cruising())
        ),
        blockwise(on<First>(cruising()), on<Second>(spinning()), on<Second>(moving()), on<Third>(cruising()))
    );
}

// An input renamed to a Repeated tag has a value per repetition selected, in their order: a model
// placed on vehicles 2 and 0 reads the first push for vehicle 2 and the second for vehicle 0.
TEST(PlacedRepetitions, AnInputHasAValuePerRepetitionSelected)
{
    Eigen::Vector4d const pushMean{0.4, -0.2, -0.3, 0.6};
    Eigen::Matrix4d covariance = Eigen::Matrix4d::Zero();
    covariance.topLeftCorner<2, 2>() = Eigen::Vector2d{0.05, 0.02}.asDiagonal();
    covariance.bottomRightCorner<2, 2>() = Eigen::Vector2d{0.03, 0.04}.asDiagonal();
    auto const pushes = GaussianParams<Pushes>{Pushes{Push{}, 2}, pushMean, covariance};
    auto const thirdPush = GaussianParams<ThirdPush>{pushMean.head<2>(), covariance.topLeftCorner<2, 2>()};
    auto const firstPush = GaussianParams<FirstPush>{pushMean.tail<2>(), covariance.bottomRightCorner<2, 2>()};
    expectSamePropagations(
        blockwise(
            onEach(path<Fleet>[std::array{2, 0}], pushed(), on<Pushes>(path<Push>)),
            on(path<Fleet>[1], cruising())
        ),
        blockwise(
            on<First>(pushed(), on<FirstPush>(path<Push>)),
            on<Second>(cruising()),
            on<Third>(pushed(), on<ThirdPush>(path<Push>))
        ),
        std::tuple{pushes},
        std::tuple{firstPush, thirdPush}
    );
}
