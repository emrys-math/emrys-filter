// Process models whose writes() select repetitions of a repeated block (decisions.md
// [selected-writes], [composed-selections]): one repetition, a sequence, and a list written by parts of a
// blockwise model. A state written with one tag per repetition, Composite<First, Second, Third>, has the
// coordinates of a Fleet of three vehicles, in the same order, so a propagation whose model writes a
// selection must equal the propagation whose model writes the tagged blocks, under Linearized, since a selection
// resolves to coordinates before a method steps through them (#139); the two differ only in the sizes Eigen fixes at
// compile time, hence the tolerance. Also covered: the named argument's names and selections, and the assertion on
// writes that do not partition the state. Returned Jacobians, noise, placement, and a batched function are in
// selected_write_jacobians.cpp.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>

#include <gtest/gtest.h>

#include "Models/selected_writes_problem.h"

#include <array>
#include <cmath>
#include <tuple>
#include <type_traits>

using Emrys::blockwise;
using Emrys::Composite;
using Emrys::on;
using Emrys::path;
using Emrys::writes;

namespace methods = Emrys::methods;
using namespace EmrysTest::SelectedWrites;

// writes() of whole blocks is a Writes, which holds nothing; one with a selection or a name of its
// own is a WritesItems, which names each item as reads() does and holds each selection.
TEST(SelectedWrites, ItemsNamesAndSelections)
{
    static_assert(std::is_same_v<
                  decltype(writes(path<Position>, path<Velocity>)),
                  Emrys::Writes<Emrys::TagPath<Position>, Emrys::TagPath<Velocity>>>);
    static_assert(std::is_empty_v<decltype(writes(path<Position>))>);
    auto const one = writes(path<Fleet>[1]);
    static_assert(std::is_same_v<decltype(one)::OutputSpace, Composite<Vehicle>>);
    EXPECT_EQ(one.selection<0>(), 1);
    auto const several = writes(path<Fleet>[std::array{2, 0}], on<First>(path<Fleet>[1]));
    static_assert(std::is_same_v<decltype(several)::OutputSpace, Composite<Fleet, First>>);
    EXPECT_EQ(several.selection<0>(), (Eigen::Matrix<Eigen::Index, 2, 1>{2, 0}));
    EXPECT_EQ(several.selection<1>(), 1);
    using Renamed = std::remove_cvref_t<decltype(writes(on<Vehicle>(path<Second>)))>;
    static_assert(std::is_same_v<Renamed::OutputSpace, Composite<Vehicle>>);
    static_assert(!Renamed::Selected && decltype(several)::Selected);
}

// One part writes the vehicle at repetition 1 and another the list of the rest: the blockwise model
// propagates as the parts that write the tagged blocks.
TEST(SelectedWrites, OneRepetitionAndAListAreTheirTaggedBlocks)
{
    auto const selected =
        blockwise(partOf(turnAll, 0.3, path<Fleet>[1]), partOf(hold, 0.05, path<Fleet>[std::array{0, 2}]));
    auto const byTag =
        blockwise(partOf(turnAll, 0.3, on<Vehicle>(path<Second>)), partOf(hold, 0.05, path<First>, path<Third>));
    expectSamePropagations(selected, byTag);
}

// One part writes a sequence of two vehicles, as one run of rows, and another the first: the
// blockwise model propagates as the parts that write the tagged blocks, whether the sequence's bounds are
// integers or count from the block's end.
TEST(SelectedWrites, ASequenceIsItsTaggedBlocks)
{
    auto const byTag =
        blockwise(partOf(turnAll, 0.3, path<Second>, path<Third>), partOf(hold, 0.05, on<Vehicle>(path<First>)));
    expectSamePropagations(
        blockwise(partOf(turnAll, 0.3, path<Fleet>[Eigen::seqN(1, 2)]), partOf(hold, 0.05, path<Fleet>[0])),
        byTag
    );
    expectSamePropagations(
        blockwise(partOf(turnAll, 0.3, path<Fleet>[Eigen::placeholders::lastN(2)]), partOf(hold, 0.05, path<Fleet>[0])),
        byTag
    );
}

// A list written in an order that is not the state's writes each vehicle's rows where the list puts
// them: the part moves the vehicles listed, third then first, as the part that writes Third and
// First in that order.
TEST(SelectedWrites, AListIsWrittenInItsOrder)
{
    auto const selected =
        blockwise(partOf(turnAll, 0.3, path<Fleet>[std::array{2, 0}]), partOf(hold, 0.05, path<Fleet>[1]));
    auto const byTag =
        blockwise(partOf(turnAll, 0.3, path<Third>, path<First>), partOf(hold, 0.05, on<Vehicle>(path<Second>)));
    expectSamePropagations(selected, byTag);
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// Writes whose selections overlap, or leave a repetition unwritten, do not partition the state,
// which is asserted when the model meets it.
TEST(SelectedWritesDeathTest, WritesThatDoNotPartitionAssert)
{
    auto const overlapping =
        blockwise(partOf(turnAll, 0.3, path<Fleet>[1]), partOf(hold, 0.05, path<Fleet>[Eigen::seqN(0, 2)]));
    EXPECT_DEATH(std::ignore = Emrys::propagate(methods::linearized(), fleetPrior(), overlapping, 0.5), "partitions");
    auto const missing = blockwise(partOf(turnAll, 0.3, path<Fleet>[1]), partOf(hold, 0.05, on<First>(path<Fleet>[0])));
    EXPECT_DEATH(std::ignore = Emrys::propagate(methods::linearized(), fleetPrior(), missing, 0.5), "partitions");
}
#endif
