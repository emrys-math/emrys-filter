// Selections of repetitions through blockwise models (decisions.md [composed-selections], [selected-reads]):
// blockwise() of measurement models whose reads() select repetitions of a repeated block. As in selected_reads.cpp, a
// state written with one tag per repetition, Composite<Position, Heading, First, Second, Third>, has the coordinates
// of Composite<Position, Heading, Landmarks> with three landmarks, in the same order, so an update through a
// selection must equal the one through the tagged blocks; the two differ only in the sizes Eigen fixes at compile
// time, hence the tolerance. A selection resolves to coordinates before a method steps through them, so one method,
// Linearized, runs each check (#139). Also covered: the selections a blockwise model holds and parts that spell one
// selection in two ways. The placements and process models are in selected_placed_models.cpp.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>

#include <gtest/gtest.h>

#include "Models/selected_placement_problem.h"

#include <array>
#include <cmath>
#include <tuple>
#include <type_traits>

using Emrys::additiveNoise;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::on;
using Emrys::path;
using Emrys::reads;
using Emrys::writes;

namespace methods = Emrys::methods;
using namespace EmrysTest::SelectedPlacement;

namespace
{

/// the names two parts of a blockwise model read two landmarks under
struct Near : Linear<2>
{};

struct Far : Linear<2>
{};

/// the sightings two parts of a blockwise model write
struct NearSight : Composite<Range, Bearing>
{};

struct FarSight : Composite<Range, Bearing>
{};

// A sighting of the landmark that \a item reads under Name, written as the block Sight.
template <typename Name, typename Sight, typename Item>
auto
sightingAs(Item const & item)
{
    return measurementModel(
        sightingOf<Name>(),
        reads(path<Position>, path<Heading>, item),
        writes(path<Sight>),
        additiveNoise(GaussianParams<Sight>{Eigen::Vector2d::Zero(), sightingNoise})
    );
}

// Sightings of the landmarks at repetitions 0 and 2 side by side, under two names, against
// sightings of the blocks First and Third.
template <typename Method>
void
expectComposedSightingsAreTheirBlocks(Method const & method)
{
    auto const selected = blockwise(
        sightingAs<Near, NearSight>(on<Near>(path<Landmarks>[0])),
        sightingAs<Far, FarSight>(on<Far>(path<Landmarks>[2]))
    );
    auto const byTag =
        blockwise(sightingAs<Near, NearSight>(on<Near>(path<First>)), sightingAs<Far, FarSight>(on<Far>(path<Third>)));
    Eigen::Vector4d const observed{9.5, 0.0, 10.0, -1.3};
    expectSamePosterior(
        Emrys::update(mapPrior(), observe(method, selected, observed)),
        Emrys::update(taggedPrior(), observe(method, byTag, observed)),
        mapMean()
    );
}

}  // namespace

// A blockwise model's reads() is the union of its parts' and holds each selection: the items two
// sightings share once, then each sighting's landmark with its repetition.
TEST(SelectedPlacement, ACompositionHoldsItsPartsSelections)
{
    auto const composed = blockwise(
        sightingAs<Near, NearSight>(on<Near>(path<Landmarks>[0])),
        sightingAs<Far, FarSight>(on<Far>(path<Landmarks>[2]))
    );
    using ReadsArgument = decltype(composed)::NamedArgumentType<Emrys::internal::NamedArgumentKind::reads>;
    static_assert(std::is_same_v<ReadsArgument::InputSpace, Composite<Position, Heading, Near, Far>>);
    static_assert(ReadsArgument::Selected);
    auto const & reads = composed.namedArgument<Emrys::internal::NamedArgumentKind::reads>();
    EXPECT_EQ(reads.selection<2>(), 0);
    EXPECT_EQ(reads.selection<3>(), 2);

    // A blockwise model of process models holds them too, and one whose parts select nothing holds nothing.
    auto const process = mapProcess(std::array{2, 0, 1}, std::array{2, 0, 1});
    auto const & processReads = process.namedArgument<Emrys::internal::NamedArgumentKind::reads>();
    EXPECT_EQ(processReads.selection<1>(), (Eigen::Matrix<Eigen::Index, 3, 1>{2, 0, 1}));
    static_assert(
        std::is_empty_v<
            std::remove_cvref_t<decltype(taggedProcess().namedArgument<Emrys::internal::NamedArgumentKind::reads>())>>
    );
}

// Two sightings side by side, each of one repetition under its own name, update as the sightings of
// those repetitions' tagged blocks.
TEST(SelectedPlacement, ComposedSightingsAreTheirTaggedBlocks)
{
    expectComposedSightingsAreTheirBlocks(methods::linearized());
}

// Two parts that read one repetition under one name read it once: a range and a bearing to the
// landmark at repetition 1 update as the range and the bearing to the block Second.
TEST(SelectedPlacement, PartsShareOneRepetitionUnderOneName)
{
    auto const selected = blockwise(rangeTo(path<Landmarks>[1]), bearingTo(path<Landmarks>[1]));
    auto const byTag = blockwise(rangeTo(on<Landmark>(path<Second>)), bearingTo(on<Landmark>(path<Second>)));
    using ReadsArgument = decltype(selected)::NamedArgumentType<Emrys::internal::NamedArgumentKind::reads>;
    static_assert(std::is_same_v<ReadsArgument::InputSpace, Composite<Position, Landmark, Heading>>);
    Eigen::Vector2d const observed{7.0, 1.7};
    expectSamePosterior(
        Emrys::update(mapPrior(), observe(methods::linearized(), selected, observed)),
        Emrys::update(taggedPrior(), observe(methods::linearized(), byTag, observed)),
        mapMean()
    );
}

// Two parts that read several repetitions under one name may spell them in two ways, a sequence and a
// list, or a sequence that counts from the block's end: the selections are compared when they meet
// the state's count, and the parts update as the parts that read the tagged blocks.
TEST(SelectedPlacement, PartsShareSeveralRepetitionsSpelledTwoWays)
{
    auto const byTag = blockwise(twoRanges(path<Second>, path<Third>), spreadOf(path<Second>, path<Third>));
    Eigen::Vector3d const observed{7.0, 10.0, 17.0};
    auto const expected = Emrys::update(taggedPrior(), observe(methods::linearized(), byTag, observed));
    auto const lastTwo = std::array{1, 2};
    expectSamePosterior(
        Emrys::update(
            mapPrior(),
            observe(
                methods::linearized(),
                blockwise(twoRanges(path<Landmarks>[Eigen::seqN(1, 2)]), spreadOf(path<Landmarks>[lastTwo])),
                observed
            )
        ),
        expected,
        mapMean()
    );
    expectSamePosterior(
        Emrys::update(
            mapPrior(),
            observe(
                methods::linearized(),
                blockwise(
                    twoRanges(path<Landmarks>[lastTwo]),
                    spreadOf(path<Landmarks>[Eigen::placeholders::lastN(2)])
                ),
                observed
            )
        ),
        expected,
        mapMean()
    );
}
