// Models placed on repetitions ([placed-repetitions], [model-placement]) that read: a measurement on one repetition
// and a model on a block inside one are on the tagged block, and items outside the block placed on are read from the
// state, path and selection kept, by on() and onEach(), under Linearized (#139).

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

using Emrys::additiveNoise;
using Emrys::block;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::continuousNoise;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::on;
using Emrys::onEach;
using Emrys::path;
using Emrys::processModel;
using Emrys::reads;
using Emrys::Repeated;
using Emrys::writes;
using Emrys::zeros;

namespace methods = Emrys::methods;
using namespace EmrysTest::PlacedRepetitions;

namespace
{

/// what a fix of one vehicle measures: its position and its speed
struct Fix : Linear<3>
{};

// A fix of one vehicle: its position and its speed.
auto
fixOf()
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const & x) {
            auto const v = block<Velocity>(inSpace, x);
            Eigen::Vector<T, 3> z;
            z << block<Position>(inSpace, x), T(Eigen::numext::sqrt(T(v.squaredNorm())));
            return z;
        },
        reads(path<Position>, path<Velocity>),
        writes(path<Fix>),
        additiveNoise(GaussianParams<Fix>{Eigen::Vector3d::Zero(), Eigen::Vector3d{0.04, 0.04, 0.01}.asDiagonal()})
    );
}

}  // namespace

// A measurement model placed on one repetition updates as the model placed on its tagged block.
TEST(PlacedRepetitions, AMeasurementOnOneRepetitionIsOnItsTaggedBlock)
{
    Eigen::Vector3d const observed{-2.5, 7.6, 1.4};
    auto const expectSamePosterior = [&](auto const & method) {
        auto const selected = Emrys::update(fleetPrior(), observe(method, on(path<Fleet>[1], fixOf()), observed));
        auto const byTag = Emrys::update(taggedPrior(), observe(method, on<Second>(fixOf()), observed));
        ASSERT_TRUE(selected);
        ASSERT_TRUE(byTag);
        auto const & a = selected->branches[0].posterior;
        auto const & b = byTag->branches[0].posterior;
        EXPECT_LT((a.mean() - b.mean()).norm(), 1e-12);
        Eigen::MatrixXd const lowerA = a.covarianceLower().template triangularView<Eigen::Lower>();
        Eigen::MatrixXd const lowerB = b.covarianceLower().template triangularView<Eigen::Lower>();
        EXPECT_LT((lowerA - lowerB).norm(), 1e-12);
        EXPECT_GT((a.mean() - fleetMean()).norm(), 1e-3);
    };
    expectSamePosterior(methods::linearized());
}

namespace
{

/// a rover: a body that moves, and a clock beside it, three of them, and the same with a tag each
struct Body : Composite<Position, Velocity>
{};

struct Clock : Linear<1>
{};

struct Rover : Composite<Body, Clock>
{};

struct Rovers : Repeated<Rover, 4>
{
    using Repeated::Repeated;
};

struct FirstRover : Rover
{};

struct SecondRover : Rover
{};

struct ThirdRover : Rover
{};

using TaggedRovers = Composite<FirstRover, SecondRover, ThirdRover>;

}  // namespace

// A model placed on a block inside one repetition, on(path<Rovers, Body>[1], model), reads and writes
// that block of the repetition, as the model placed on the tagged rover's body does, beside a clock
// placed on the repetition and the other rovers held.
TEST(PlacedRepetitions, OnABlockInsideOneRepetitionIsOnTheTaggedBlock)
{
    Eigen::Matrix<double, 15, 15> a;
    for (Eigen::Index i = 0; i < 15; ++i)
    {
        for (Eigen::Index j = 0; j < 15; ++j)
        {
            a(i, j) = 0.3 * std::sin(1.0 + 3.0 * double(i) + 7.0 * double(j));
        }
    }
    Eigen::Matrix<double, 15, 15> const covariance =
        a * a.transpose() + 0.5 * Eigen::Matrix<double, 15, 15>::Identity();
    Eigen::Matrix<double, 15, 1> const mean = Eigen::Matrix<double, 15, 1>::LinSpaced(15, -2.0, 3.0);
    auto const prior = GaussianParams<Rovers>{Rovers{Rover{}, 3}, mean, covariance};
    auto const taggedPrior = GaussianParams<TaggedRovers>{mean, covariance};
    auto const held = processModel(
        []<typename T>(auto const & x, double) {
            return Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, 20, 1>{x};
        },
        reads(path<Rovers>[std::array{0, 2}]),
        writes(path<Rovers>[std::array{0, 2}]),
        continuousNoise(0.02)
    );
    auto const taggedHeld = processModel(
        []<typename T>(auto const & x, double) {
            return Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, 20, 1>{x};
        },
        reads(path<FirstRover>, path<ThirdRover>),
        writes(path<FirstRover>, path<ThirdRover>),
        continuousNoise(0.02)
    );
    auto const selected =
        blockwise(on(path<Rovers, Body>[1], turning()), on(path<Rovers>[1], Emrys::RandomWalk<Clock>{0.1}), held);
    auto const byTag = blockwise(
        on<Emrys::TagPath<SecondRover, Body>>(turning()),
        on<SecondRover>(Emrys::RandomWalk<Clock>{0.1}),
        taggedHeld
    );
    auto const expectSame = [&](auto const & method) {
        auto const x = Emrys::propagate(method, prior, selected, 0.5);
        auto const y = Emrys::propagate(method, taggedPrior, byTag, 0.5);
        EXPECT_LT((x.mean() - y.mean()).norm(), 1e-12);
        Eigen::MatrixXd const lowerA = x.covarianceLower().template triangularView<Eigen::Lower>();
        Eigen::MatrixXd const lowerB = y.covarianceLower().template triangularView<Eigen::Lower>();
        EXPECT_LT((lowerA - lowerB).norm(), 1e-12);
        EXPECT_GT((x.mean() - mean).norm(), 1e-3);
    };
    expectSame(methods::linearized());
}

namespace
{

/// a vehicle outside the fleet
struct Leader : Vehicle
{};

/// the position a fix is relative to
struct Beacon : Linear<2>
{};

/// the velocity a vehicle keeps station on, another vehicle's
struct TargetVelocity : Linear<2>
{};

using Convoy = Composite<Leader, Fleet>;

// The position of a vehicle, read by \a own under Position, relative to the beacon, read by \a beacon
// under Beacon.
template <typename Own, typename Other>
auto
relativeFix(Own const & own, Other const & beacon)
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const & x) {
            Eigen::Vector<T, 2> const d = block<Position>(inSpace, x) - block<Beacon>(inSpace, x);
            return Eigen::Vector<T, 2>{d(0), T(d(1) + T(0.1) * d(0) * d(0))};
        },
        reads(own, beacon),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Vector2d{0.04, 0.09}.asDiagonal()})
    );
}

// A vehicle that keeps station on the velocity \a target reads under TargetVelocity: its velocity
// relaxes toward it, and its position moves by its own.
template <typename Target>
auto
following(Target const & target)
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = zeros<T>(outSpace);
            auto const v = block<Velocity>(inSpace, x);
            block<Position>(outSpace, y) = block<Position>(inSpace, x) + dt * v + T(0.1) * v.cwiseProduct(v);
            block<Velocity>(outSpace, y) = v + T(0.5 * dt) * (block<TargetVelocity>(inSpace, x) - v);
            return y;
        },
        reads(path<Position>, path<Velocity>, target),
        writes(path<Position>, path<Velocity>),
        continuousNoise(on<Velocity>(0.2))
    );
}

}  // namespace

// A measurement placed on a block reads an item outside it from the state, its path and selection
// kept: on vehicle 1, a beacon that is another vehicle's position or the leader's; on the leader, a
// vehicle's position. Each updates as the model written with the whole paths, unplaced.
TEST(PlacedRepetitions, AnItemOutsideThePlacedBlockIsReadFromTheState)
{
    Eigen::Matrix<double, 16, 16> a;
    for (Eigen::Index i = 0; i < 16; ++i)
    {
        for (Eigen::Index j = 0; j < 16; ++j)
        {
            a(i, j) = 0.3 * std::sin(2.0 + 3.0 * double(i) + 7.0 * double(j));
        }
    }
    Eigen::Matrix<double, 16, 16> const covariance =
        a * a.transpose() + 0.5 * Eigen::Matrix<double, 16, 16>::Identity();
    Eigen::Matrix<double, 16, 1> const mean = Eigen::Matrix<double, 16, 1>::LinSpaced(16, -3.0, 4.0);
    auto const prior = GaussianParams<Convoy>{Convoy{Leader{}, Fleet{Vehicle{}, 3}}, mean, covariance};
    Eigen::Vector2d const observed{1.5, -0.7};
    auto const expectSame = [&](auto const & placed, auto const & unplaced) {
        auto const expectSameBy = [&](auto const & method) {
            auto const x = Emrys::update(prior, observe(method, placed, observed));
            auto const y = Emrys::update(prior, observe(method, unplaced, observed));
            ASSERT_TRUE(x && y);
            auto const & p = x->branches[0].posterior;
            auto const & q = y->branches[0].posterior;
            EXPECT_LT((p.mean() - q.mean()).norm(), 1e-12);
            Eigen::MatrixXd const lowerP = p.covarianceLower().template triangularView<Eigen::Lower>();
            Eigen::MatrixXd const lowerQ = q.covarianceLower().template triangularView<Eigen::Lower>();
            EXPECT_LT((lowerP - lowerQ).norm(), 1e-12);
            EXPECT_GT((p.mean() - mean).norm(), 1e-3);
        };
        expectSameBy(methods::linearized());
    };
    expectSame(
        on(path<Fleet>[1], relativeFix(path<Position>, on<Beacon>(path<Fleet, Position>[2]))),
        relativeFix(path<Fleet, Position>[1], on<Beacon>(path<Fleet, Position>[2]))
    );
    expectSame(
        on(path<Fleet>[1], relativeFix(path<Position>, on<Beacon>(path<Leader, Position>))),
        relativeFix(path<Fleet, Position>[1], on<Beacon>(path<Leader, Position>))
    );
    expectSame(
        on<Leader>(relativeFix(path<Position>, on<Beacon>(path<Fleet, Position>[0]))),
        relativeFix(path<Leader, Position>, on<Beacon>(path<Fleet, Position>[0]))
    );

    // The placed model's item outside the block keeps its path and its selection, which placing the
    // model on vehicle 1 leaves as it was.
    auto const placed = on(path<Fleet>[1], relativeFix(path<Position>, on<Beacon>(path<Fleet, Position>[2])));
    auto const & placedReads = placed.namedArgument<Emrys::internal::NamedArgumentKind::reads>();
    using Outside = std::remove_cvref_t<decltype(placedReads)>::Item<1>;
    static_assert(std::is_same_v<Outside::PathType, Emrys::TagPath<Fleet, Position>>);
    static_assert(std::is_same_v<Outside::NameType, Beacon>);
    EXPECT_EQ(placedReads.selection<0>(), 1);
    EXPECT_EQ(placedReads.selection<1>(), 2);
}

// A model placed on each of vehicles 1 and 2 reads vehicle 0's velocity from the state, beside the
// model of vehicle 0, which reads it under the same name, and propagates as the model placed on each
// tagged block, reading the tagged block First's.
TEST(PlacedRepetitions, OnEachReadsARepetitionOutsideItFromTheState)
{
    auto const lead = processModel(
        turn,
        reads(path<Fleet, Position>[0], on<TargetVelocity>(path<Fleet, Velocity>[0])),
        writes(path<Fleet>[0]),
        continuousNoise(0.3)
    );
    auto const taggedLead = processModel(
        turn,
        reads(path<First, Position>, on<TargetVelocity>(path<First, Velocity>)),
        writes(path<First>),
        continuousNoise(0.3)
    );
    expectSamePropagations(
        blockwise(lead, onEach(path<Fleet>[std::array{1, 2}], following(on<TargetVelocity>(path<Fleet, Velocity>[0])))),
        blockwise(
            taggedLead,
            on<Second>(following(on<TargetVelocity>(path<First, Velocity>))),
            on<Third>(following(on<TargetVelocity>(path<First, Velocity>)))
        )
    );
}
