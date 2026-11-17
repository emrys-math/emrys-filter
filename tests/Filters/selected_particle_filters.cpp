// Selections of a repeated block through the particle filter ([selected-reads], [selected-writes]): drawn from the
// same generator, with a function per point and a batched one that writes a list, it steps as through the tagged
// blocks.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>
#include <EmrysFilter/Spaces/Discrete.h>

#include <gtest/gtest.h>

#include "Filters/selected_filters_problem.h"

#include <array>
#include <cmath>
#include <random>
#include <vector>

using Emrys::blockwise;
using Emrys::continuousNoise;
using Emrys::observe;
using Emrys::path;
using Emrys::processModel;
using Emrys::RandomWalk;
using Emrys::reads;
using Emrys::writes;
using namespace EmrysTest::SelectedFilters;

// The particle filter draws the same process noise from the same generator and weights the same
// particles alike through the selections as through the tagged blocks.
TEST(SelectedFilters, AParticleFilterStepsAsTheTaggedBlocks)
{
    auto draws = std::mt19937_64{5};
    auto const prior = mapPrior();
    Eigen::MatrixXd const states = Emrys::drawSamples(prior.toDensity().value(), 50, draws).collect();
    auto selected = Emrys::ParticleFilter{selectedMotion(), Emrys::ParticleSet<Map>{mapPrior().space(), states}};
    auto byTag = Emrys::ParticleFilter{taggedMotion(), Emrys::ParticleSet<Tagged>{Tagged{}, states}};
    auto selectedRng = std::mt19937_64{7};
    auto taggedRng = std::mt19937_64{7};
    selected.propagate(0.5, selectedRng);
    byTag.propagate(0.5, taggedRng);
    EXPECT_LT((selected.state().states() - byTag.state().states()).norm(), 1e-12);
    ASSERT_TRUE(selected.update(observe(selectedSighting(), observed)));
    ASSERT_TRUE(byTag.update(observe(taggedSighting(), observed)));
    EXPECT_LT((selected.state().logWeights() - byTag.state().logWeights()).matrix().norm(), 1e-10);
}

// A batched function that writes a list of landmarks moves the particles as its per-point form does,
// from the same draws.
TEST(SelectedFilters, AParticleFilterMovesParticlesByABatchedFunctionThatWritesAList)
{
    auto const batchedDrift = processModel(
        [](auto const &, auto const &, auto const & x, double dt, auto & y) {
            Emrys::values(y) = (1.0 - 0.1 * dt) * x;
        },
        Emrys::batched(),
        reads(path<Landmarks>[std::array{0, 2}]),
        writes(path<Landmarks>[std::array{0, 2}]),
        continuousNoise(0.01)
    );
    auto const byBatch =
        blockwise(RandomWalk<Position>{0.2}, RandomWalk<Heading>{0.01}, driftOf(path<Landmarks>[1]), batchedDrift);
    auto draws = std::mt19937_64{5};
    auto const prior = mapPrior();
    Eigen::MatrixXd const states = Emrys::drawSamples(prior.toDensity().value(), 50, draws).collect();
    auto byPoint = Emrys::ParticleFilter{selectedMotion(), Emrys::ParticleSet<Map>{prior.space(), states}};
    auto batched = Emrys::ParticleFilter{byBatch, Emrys::ParticleSet<Map>{prior.space(), states}};
    auto first = std::mt19937_64{11};
    auto second = std::mt19937_64{11};
    byPoint.propagate(0.5, first);
    batched.propagate(0.5, second);
    EXPECT_LT((batched.state().states() - byPoint.state().states()).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_GT((batched.state().states() - states).cwiseAbs().maxCoeff(), 1e-3);
}
