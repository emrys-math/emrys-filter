// Selections of repetitions through placements and blockwise process models ([composed-selections],
// [selected-reads]): on<Path>() of a measurement model or a process model whose reads() select repetitions, and a
// blockwise process model that reads a selection, each equal to the model through the tagged blocks, under
// Linearized (#139); and the assertion on parts that read different repetitions under one name, in a blockwise model
// and in a blockwise model that is placed.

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
using Emrys::outputSpace;
using Emrys::path;
using Emrys::RandomWalk;
using Emrys::reads;

namespace methods = Emrys::methods;
using namespace EmrysTest::SelectedPlacement;

namespace
{

using RangeBearing = Composite<Range, Bearing>;

/// a block beside the map, so that the map's rows are not the state's first
struct Drift : Linear<1>
{};

/// the map as a block of a larger state, and the same coordinates with a tag per landmark
struct Survey : Composite<Position, Heading, Landmarks>
{
    using Composite::Composite;
};

struct TaggedSurvey : Composite<Position, Heading, First, Second, Third>
{};

using Site = Composite<Drift, Survey>;
using TaggedSite = Composite<Drift, TaggedSurvey>;

GaussianParams<Site>
sitePrior()
{
    return {Site{Drift{}, Survey{Position{}, Heading{}, Landmarks{Landmark{}, 3}}}, siteMean(), siteCovariance()};
}

GaussianParams<TaggedSite>
taggedSitePrior()
{
    return {siteMean(), siteCovariance()};
}

// Two propagations agree in their means and in their covariances' lower triangles, and the
// propagation moved the state from the mean \a prior.
template <typename Selected, typename ByTag, typename Prior>
void
expectSamePropagation(Selected const & selected, ByTag const & byTag, Prior const & prior)
{
    EXPECT_LT((selected.mean() - byTag.mean()).norm(), 1e-12);
    Eigen::MatrixXd const lowerA = selected.covarianceLower().template triangularView<Eigen::Lower>();
    Eigen::MatrixXd const lowerB = byTag.covarianceLower().template triangularView<Eigen::Lower>();
    EXPECT_LT((lowerA - lowerB).norm(), 1e-12);
    EXPECT_GT((selected.mean() - prior).norm(), 1e-3);
}

}  // namespace

// A measurement model placed on a block selects the repetitions it selected in that block: a
// sighting of repetition 1 placed on the map updates the larger state as the sighting of the block
// Second placed on the map with a tag per landmark, and so does a blockwise model that is placed.
TEST(SelectedPlacement, APlacedMeasurementSelectsInItsBlock)
{
    auto const selected = measurementModel(
        sightingOf<Landmark>(),
        reads(path<Position>, path<Heading>, path<Landmarks>[1]),
        outputSpace(RangeBearing{}),
        additiveNoise(sightingNoise)
    );
    auto const byTag = measurementModel(
        sightingOf<Landmark>(),
        reads(path<Position>, path<Heading>, on<Landmark>(path<Second>)),
        outputSpace(RangeBearing{}),
        additiveNoise(sightingNoise)
    );
    auto const placed = on<Survey>(selected);
    EXPECT_EQ(placed.namedArgument<Emrys::internal::NamedArgumentKind::reads>().selection<2>(), 1);
    Eigen::Vector2d const observed{7.0, 1.7};
    expectSamePosterior(
        Emrys::update(sitePrior(), observe(methods::linearized(), placed, observed)),
        Emrys::update(taggedSitePrior(), observe(methods::linearized(), on<TaggedSurvey>(byTag), observed)),
        siteMean()
    );

    auto const composed = on<Survey>(blockwise(rangeTo(path<Landmarks>[1]), bearingTo(path<Landmarks>[1])));
    auto const composedByTag =
        on<TaggedSurvey>(blockwise(rangeTo(on<Landmark>(path<Second>)), bearingTo(on<Landmark>(path<Second>))));
    expectSamePosterior(
        Emrys::update(sitePrior(), observe(methods::linearized(), composed, observed)),
        Emrys::update(taggedSitePrior(), observe(methods::linearized(), composedByTag, observed)),
        siteMean()
    );
}

// A blockwise model of process models whose parts read a list of repetitions under one name, in an
// order that is not the state's, propagates as the blockwise model that reads the tagged blocks in that
// order.
TEST(SelectedPlacement, AComposedProcessModelReadsASelection)
{
    auto const order = std::array{2, 0, 1};
    auto const selected = mapProcess(order, order);
    auto const byTag = taggedProcess();
    expectSamePropagation(
        Emrys::propagate(methods::linearized(), mapPrior(), selected, 0.5),
        Emrys::propagate(methods::linearized(), taggedPrior(), byTag, 0.5),
        mapMean()
    );
}

// A blockwise model of process models placed on a block selects in that block: the map's model placed
// on the map of a larger state propagates as the tagged model placed on the tagged map.
TEST(SelectedPlacement, APlacedProcessModelSelectsInItsBlock)
{
    auto const order = std::array{2, 0, 1};
    auto const selected = blockwise(RandomWalk<Drift>{0.02}, on<Survey>(mapProcess(order, order)));
    auto const byTag = blockwise(RandomWalk<Drift>{0.02}, on<TaggedSurvey>(taggedProcess()));
    expectSamePropagation(
        Emrys::propagate(methods::linearized(), sitePrior(), selected, 0.5),
        Emrys::propagate(methods::linearized(), taggedSitePrior(), byTag, 0.5),
        siteMean()
    );
}

// selectionsAgree() tells parts that read the same repetitions under one name from parts that read others: two
// integers, and two lists of the same repetitions in another order.
TEST(SelectedPlacement, SelectionsAgreeWhenThePartsReadTheSameRepetitions)
{
    auto const space = mapPrior().space();
    using Emrys::internal::selectionsAgree;
    EXPECT_TRUE(selectionsAgree(blockwise(rangeTo(path<Landmarks>[1]), bearingTo(path<Landmarks>[1])), space));
    EXPECT_FALSE(selectionsAgree(blockwise(rangeTo(path<Landmarks>[1]), bearingTo(path<Landmarks>[2])), space));
    EXPECT_TRUE(selectionsAgree(
        blockwise(twoRanges(path<Landmarks>[Eigen::seqN(1, 2)]), spreadOf(path<Landmarks>[std::array{1, 2}])),
        space
    ));
    EXPECT_FALSE(selectionsAgree(
        blockwise(twoRanges(path<Landmarks>[Eigen::seqN(1, 2)]), spreadOf(path<Landmarks>[std::array{2, 1}])),
        space
    ));
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// Parts that read different repetitions under one name are refused when the blockwise model meets the
// state: two integers, two lists of the same repetitions in another order, and the parts of a
// blockwise model that is placed, of measurement models and of process models.
TEST(SelectedPlacementDeathTest, PartsThatDisagreeAssert)
{
    Eigen::Vector2d const observed{7.0, 1.7};
    auto const integers = blockwise(rangeTo(path<Landmarks>[1]), bearingTo(path<Landmarks>[2]));
    EXPECT_DEATH(
        std::ignore = Emrys::update(mapPrior(), observe(methods::linearized(), integers, observed)),
        "select the same ones"
    );
    auto const lists =
        blockwise(twoRanges(path<Landmarks>[Eigen::seqN(1, 2)]), spreadOf(path<Landmarks>[std::array{2, 1}]));
    EXPECT_DEATH(
        std::ignore =
            Emrys::update(mapPrior(), observe(methods::linearized(), lists, Eigen::Vector3d{7.0, 10.0, 17.0})),
        "select the same ones"
    );
    EXPECT_DEATH(
        std::ignore = Emrys::update(sitePrior(), observe(methods::linearized(), on<Survey>(integers), observed)),
        "select the same ones"
    );
    auto const process =
        blockwise(RandomWalk<Drift>{0.02}, on<Survey>(mapProcess(std::array{2, 0, 1}, std::array{0, 1, 2})));
    EXPECT_DEATH(
        std::ignore = Emrys::propagate(methods::linearized(), sitePrior(), process, 0.5),
        "select the same ones"
    );
}

// A blockwise model reads no coordinate twice, as a model does not: a part that reads one repetition
// beside a part that reads the whole block under the block's name is refused when it meets the state.
TEST(SelectedPlacementDeathTest, APartBesideOneThatReadsTheWholeBlockAsserts)
{
    auto const overlapping = blockwise(rangeTo(path<Landmarks>[1]), spreadOf(path<Landmarks>));
    EXPECT_DEATH(
        std::ignore =
            Emrys::update(mapPrior(), observe(methods::linearized(), overlapping, Eigen::Vector2d{7.0, 17.0})),
        "must not read a coordinate twice"
    );
}
#endif
