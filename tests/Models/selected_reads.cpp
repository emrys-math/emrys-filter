// Items of reads() that select repetitions of a repeated block (decisions.md
// [selected-reads], [repetition-selections]): path<Landmarks>[k], a sequence, and a list, read by a
// measurement model. A state written with one tag per repetition, Composite<Position, Heading, First,
// Second, Third>, has the coordinates of Composite<Position, Heading, Landmarks> with three landmarks,
// in the same order, so an update whose model reads a selection must equal the update whose model reads
// the tagged blocks, under Linearized, since a selection resolves to coordinates before a method steps through them
// (#139); the two differ only in the sizes Eigen fixes at compile time, hence the tolerance. Also covered: the
// likelihoods of sampled states and the names and types of the items. The bounds, affine(), returned Jacobians, and
// assertions are in selected_read_jacobians.cpp.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/Likelihood.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>

#include <gtest/gtest.h>

#include "Models/selected_reads_problem.h"

#include <array>
#include <cmath>
#include <tuple>
#include <type_traits>
#include <vector>

using Emrys::additiveNoise;
using Emrys::affine;
using Emrys::block;
using Emrys::Composite;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::on;
using Emrys::outputSpace;
using Emrys::path;
using Emrys::reads;
using Emrys::Reads;
using Emrys::TagPath;

namespace methods = Emrys::methods;
using namespace EmrysTest::SelectedReads;

namespace
{

// A sighting of the landmark at repetition 1 against a sighting of the block Second.
template <typename Method>
void
expectOneRepetitionIsItsBlock(Method const & method)
{
    auto const selected = measurementModel(
        sighting,
        reads(path<Position>, path<Heading>, path<Landmarks>[1]),
        outputSpace(RangeBearing{}),
        additiveNoise(sightingNoise)
    );
    auto const byTag = measurementModel(
        sighting,
        reads(path<Position>, path<Heading>, on<Landmark>(path<Second>)),
        outputSpace(RangeBearing{}),
        additiveNoise(sightingNoise)
    );
    expectSamePosterior(
        Emrys::update(mapPrior(), observe(method, selected, sightingObserved)),
        Emrys::update(taggedPrior(), observe(method, byTag, sightingObserved))
    );
}

// The ranges to the landmarks that \a selection names against the ranges to the blocks \a Tags.
template <typename... Tags, typename Method, typename Selection>
void
expectSeveralAreTheirBlocks(Method const & method, Selection const & selection)
{
    Eigen::Index const count = sizeof...(Tags);
    Eigen::MatrixXd const noise = 0.04 * Eigen::MatrixXd::Identity(count, count);
    Eigen::VectorXd const observed = Eigen::VectorXd::LinSpaced(count, 9.0, 11.0);
    auto const selected = measurementModel(
        ranges,
        reads(path<Position>, path<Landmarks>[selection]),
        outputSpace(Ranges{Range{}, count}),
        additiveNoise(noise)
    );
    auto const byTag = measurementModel(
        ranges,
        reads(path<Position>, path<Tags>...),
        outputSpace(Ranges{Range{}, count}),
        additiveNoise(noise)
    );
    expectSamePosterior(
        Emrys::update(mapPrior(), observe(method, selected, observed)),
        Emrys::update(taggedPrior(), observe(method, byTag, observed))
    );
}

}  // namespace

// An item's name and what it holds: one repetition is read under the repetition's tag, several
// under the repeated block's own, and either under the name on<Name>() gives; the named argument holds each
// selection by value, and has no size where no item has one.
TEST(SelectedReads, ItemsNamesAndSelections)
{
    auto const one = reads(path<Position>, path<Landmarks>[2]);
    static_assert(std::is_same_v<
                  decltype(one),
                  Reads<
                      Emrys::internal::ReadItem<TagPath<Position>, Position>,
                      Emrys::internal::ReadItem<TagPath<Landmarks>, Landmark, Eigen::Index>> const>);
    static_assert(std::is_same_v<decltype(one)::InputSpace, Composite<Position, Landmark>>);
    EXPECT_EQ(one.selection<1>(), 2);

    auto const several = reads(path<Landmarks>[{2, 0}]);
    static_assert(std::is_same_v<decltype(several)::InputSpace, Composite<Landmarks>>);
    EXPECT_EQ(several.selection<0>(), (Eigen::Matrix<Eigen::Index, 2, 1>{2, 0}));

    auto const named = reads(on<Sighted>(path<Landmarks>[Eigen::seqN(0, 2)]), on<First>(path<Landmarks>[2]));
    static_assert(std::is_same_v<decltype(named)::InputSpace, Composite<Sighted, First>>);
    EXPECT_EQ(named.selection<1>(), 2);

    static_assert(std::is_empty_v<decltype(reads(path<Position>, path<Heading>))>);
    static_assert(!decltype(reads(path<Position>))::Selected && decltype(one)::Selected);
}

// A model that reads one repetition updates as the model that reads that repetition's tagged block. A selection
// resolves to coordinates before a method steps through them, so one method runs it (#139).
TEST(SelectedReads, OneRepetitionIsItsTaggedBlock)
{
    expectOneRepetitionIsItsBlock(methods::linearized());
}

// A sigma-point method evaluates a model that reads one repetition as often as the model that reads
// its tagged block, and less often than the model that reads every landmark to use one.
TEST(SelectedReads, OneRepetitionSpreadsOverWhatItReads)
{
    int calls = 0;
    auto const counted = [&calls]<typename T>(auto const & inSpace, auto const & x) {
        ++calls;
        return sighting.template operator()<T>(inSpace, x);
    };
    auto const countedWhole = [&calls]<typename T>(auto const & inSpace, auto const & x) {
        ++calls;
        Eigen::Vector<T, 2> const d = block<Landmarks>(inSpace, x, 1) - block<Position>(inSpace, x);
        return Eigen::Vector<T, 2>{
            T(Eigen::numext::sqrt(T(d.squaredNorm()))),
            T(Eigen::numext::atan2(d(1), d(0)) - block<Heading>(inSpace, x)(0))
        };
    };
    auto const selected = measurementModel(
        counted,
        reads(path<Position>, path<Heading>, path<Landmarks>[1]),
        outputSpace(RangeBearing{}),
        additiveNoise(sightingNoise)
    );
    auto const byTag = measurementModel(
        counted,
        reads(path<Position>, path<Heading>, on<Landmark>(path<Second>)),
        outputSpace(RangeBearing{}),
        additiveNoise(sightingNoise)
    );
    auto const whole = measurementModel(
        countedWhole,
        reads(path<Position>, path<Heading>, path<Landmarks>),
        outputSpace(RangeBearing{}),
        additiveNoise(sightingNoise)
    );
    ASSERT_TRUE(Emrys::update(mapPrior(), observe(methods::unscented(), selected, sightingObserved)));
    int const selectedCalls = std::exchange(calls, 0);
    ASSERT_TRUE(Emrys::update(taggedPrior(), observe(methods::unscented(), byTag, sightingObserved)));
    int const byTagCalls = std::exchange(calls, 0);
    ASSERT_TRUE(Emrys::update(mapPrior(), observe(methods::unscented(), whole, sightingObserved)));
    int const wholeCalls = std::exchange(calls, 0);
    EXPECT_EQ(selectedCalls, byTagCalls);
    // Five coordinates are read, not nine: four fewer coordinates are eight fewer points.
    EXPECT_EQ(wholeCalls - selectedCalls, 8);
}

// A list is read in its order, as the tagged blocks named in that order, and a sequence as the
// tagged blocks it runs over, whether its bounds are integers or count from the block's end.
TEST(SelectedReads, SeveralRepetitionsAreTheirTaggedBlocks)
{
    auto const lastAndFirst = std::array{2, 0};
    expectSeveralAreTheirBlocks<Third, First>(methods::linearized(), lastAndFirst);
    expectSeveralAreTheirBlocks<Third, First>(methods::linearized(), std::vector<Eigen::Index>{2, 0});
    expectSeveralAreTheirBlocks<Second, Third>(methods::linearized(), Eigen::seqN(1, 2));
    expectSeveralAreTheirBlocks<Second, Third>(methods::linearized(), Eigen::placeholders::lastN(2));
    expectSeveralAreTheirBlocks<First, Second, Third>(methods::linearized(), Eigen::seqN(0, 3));
}

// A linear model of the landmark's position relative to the vehicle's, given by its matrix, reads
// one repetition as it reads the tagged block.
TEST(SelectedReads, AMatrixModelReadsOneRepetition)
{
    Eigen::Matrix<double, 2, 4> h;
    h << -Eigen::Matrix2d::Identity(), Eigen::Matrix2d::Identity();
    Eigen::Matrix2d const noise = 0.01 * Eigen::Matrix2d::Identity();
    Eigen::Vector2d const observed{4.5, -9.5};
    auto const selected = measurementModel(
        affine(on<Position>(h.leftCols<2>()), on(path<Landmarks>[2], h.rightCols<2>())),
        additiveNoise(noise)
    );
    auto const byTag =
        measurementModel(affine(on<Position>(h.leftCols<2>()), on<Third>(h.rightCols<2>())), additiveNoise(noise));
    expectSamePosterior(
        Emrys::update(mapPrior(), observe(selected, observed)),
        Emrys::update(taggedPrior(), observe(byTag, observed))
    );
}

// The log-likelihoods of sampled states under a model that reads a list or a sequence equal those
// under the model that reads the tagged blocks: each sample's input is gathered from its rows of
// the state, which for a list are not one run. This is how a particle filter weights its particles.
TEST(SelectedReads, LikelihoodsOfSamplesAreTheirTaggedBlocks)
{
    Eigen::Matrix<double, 9, 5> states;
    for (Eigen::Index j = 0; j < 5; ++j)
    {
        for (Eigen::Index i = 0; i < 9; ++i)
        {
            states(i, j) = priorMean()(i) + 0.4 * std::sin(2.0 + 5.0 * double(i) + 3.0 * double(j));
        }
    }
    Eigen::Matrix2d const noise = 0.04 * Eigen::Matrix2d::Identity();
    Eigen::Vector2d const observed{9.0, 11.0};
    auto const space = Map{Position{}, Heading{}, Landmarks{Landmark{}, 3}};
    auto const selected = [&](auto const & item) {
        auto const model = measurementModel(
            ranges,
            reads(path<Position>, item),
            outputSpace(Ranges{Range{}, 2}),
            additiveNoise(noise)
        );
        return Eigen::VectorXd{Emrys::logLikelihoods(observe(model, observed), space, states).matrix()};
    };
    auto const byTags = [&]<typename A, typename B>() {
        auto const model = measurementModel(
            ranges,
            reads(path<Position>, path<A>, path<B>),
            outputSpace(Ranges{Range{}, 2}),
            additiveNoise(noise)
        );
        return Eigen::VectorXd{Emrys::logLikelihoods<Tagged>(observe(model, observed), states).matrix()};
    };
    auto const lastAndFirst = std::array{2, 0};
    Eigen::VectorXd const listed = selected(path<Landmarks>[lastAndFirst]);
    ASSERT_EQ(listed.size(), 5);
    EXPECT_LT((listed - byTags.template operator()<Third, First>()).norm(), 1e-12);
    Eigen::VectorXd const run = selected(path<Landmarks>[Eigen::seqN(1, 2)]);
    EXPECT_LT((run - byTags.template operator()<Second, Third>()).norm(), 1e-12);
    // The two selections name different landmarks, so the comparison tells them apart.
    EXPECT_GT((listed - run).norm(), 1e-3);
}
