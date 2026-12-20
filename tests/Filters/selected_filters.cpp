// Selections of a repeated block through the filters (decisions.md [selected-reads],
// [selected-writes], [placed-selected-values]). A state written with one tag per repetition,
// Composite<Position, Heading, First, Second, Third>, has the coordinates of Composite<Position, Heading,
// Landmarks> with three landmarks, in the same order, so each filter's step through a model that reads or
// writes path<Landmarks>[k] must equal its step through the model that reads or writes the tagged block.
// The models resolve a selection to coordinates, which every filter and form steps through as it does a tagged
// block's, so a filter is here where its own code meets a selection: the Kalman filter. The two differ only in the
// sizes Eigen fixes at compile time, hence the tolerance. The Rao-Blackwellized particle filter is in
// selected_rb_filter.cpp, the particle filter in selected_particle_filters.cpp, and the IMM in
// selected_imm_filter.cpp.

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

namespace
{

// Two Gaussian states agree in their means and covariances, and the step moved the state.
template <typename A, typename B>
void
expectSameGaussian(A const & a, B const & b, double tolerance)
{
    EXPECT_LT((a.mean() - b.mean()).norm(), tolerance);
    Eigen::MatrixXd const lowerA = a.covarianceLower().template triangularView<Eigen::Lower>();
    Eigen::MatrixXd const lowerB = b.covarianceLower().template triangularView<Eigen::Lower>();
    EXPECT_LT((lowerA - lowerB).norm(), tolerance);
    EXPECT_GT((a.mean() - mapMean()).norm(), 1e-3);
}

}  // namespace

// The Kalman filter propagates and updates through the selections as through the tagged blocks.
TEST(SelectedFilters, AKalmanFilterStepsAsTheTaggedBlocks)
{
    auto selected = Emrys::KalmanFilter{selectedMotion(), mapPrior(), methods::unscented()};
    auto byTag = Emrys::KalmanFilter{taggedMotion(), taggedPrior(), methods::unscented()};
    selected.propagate(0.5);
    byTag.propagate(0.5);
    ASSERT_TRUE(selected.update(observe(methods::unscented(), selectedSighting(), observed)));
    ASSERT_TRUE(byTag.update(observe(methods::unscented(), taggedSighting(), observed)));
    expectSameGaussian(selected.state(), byTag.state(), 1e-12);
}
