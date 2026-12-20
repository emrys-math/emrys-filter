// Selections of a repeated block through the Rao-Blackwellized particle filter ([selected-reads],
// [placed-selected-values]), whose update the Rao-Blackwellized filters share: it steps as through the tagged blocks.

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

#include <array>
#include <cmath>
#include <random>
#include <vector>

#include "Filters/selected_tagged_problem.h"
#include "Filters/selected_filters_problem.h"

using Emrys::observe;

namespace methods = Emrys::methods;
using namespace EmrysTest::SelectedFilters;
using namespace EmrysTest::SelectedTagged;

// The Rao-Blackwellized particle filter, sampling the vehicle's position, propagates each particle's
// Gaussian over the rest through the selected writes, and updates it through a sighting of one
// landmark, as through the tagged blocks.
TEST(SelectedFilters, ARaoBlackwellizedFilterStepsAsTheTaggedBlocks)
{
    auto selectedDraws = std::mt19937_64{9};
    auto taggedDraws = std::mt19937_64{9};
    auto selected =
        Emrys::RbParticleFilter{selectedMotion(), Emrys::drawParticleGaussian<Position>(mapPrior(), 20, selectedDraws)};
    auto byTag =
        Emrys::RbParticleFilter{taggedMotion(), Emrys::drawParticleGaussian<Position>(taggedPrior(), 20, taggedDraws)};
    selected.propagate(0.5, selectedDraws);
    byTag.propagate(0.5, taggedDraws);
    ASSERT_TRUE(selected.update(observe(methods::unscented(), selectedSighting(), observed)));
    ASSERT_TRUE(byTag.update(observe(methods::unscented(), taggedSighting(), observed)));
    auto const & a = selected.state();
    auto const & b = byTag.state();
    EXPECT_LT((a.particles().logWeights() - b.particles().logWeights()).matrix().norm(), 1e-10);
    for (Eigen::Index i = 0; i < a.particles().size(); ++i)
    {
        EXPECT_LT((a.conditional(i).mean() - b.conditional(i).mean()).norm(), 1e-10);
    }
}
