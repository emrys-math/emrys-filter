// The IMM's update of a hybrid over the rest given a selected landmark ([placed-selected-values]) is its update given
// the tagged block.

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

using Emrys::additiveNoise;
using Emrys::byMode;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::observe;
using Emrys::on;
using Emrys::path;
using Emrys::when;

namespace methods = Emrys::methods;
using namespace EmrysTest::SelectedFilters;

namespace
{

struct Cruise
{};

struct Maneuvering
{};

/// a target that cruises or maneuvers, for the IMM's modes
struct Maneuver : Emrys::Named<Cruise, Maneuvering>
{};

}  // namespace

// The IMM's update of a hybrid over the rest of the map given landmark 1 separately, as a
// Rao-Blackwellized filter's point gives it (decisions.md [placed-selected-values]), is the update
// given the tagged block Second: for a sighting the same in every mode, a sighting per mode, and a
// sighting with noise by mode.
TEST(SelectedFilters, AnImmUpdateGivenARepetitionIsGivenItsTaggedBlock)
{
    using Rest = Composite<Position, Heading, First, Third>;
    auto const rows = std::vector<Eigen::Index>{0, 1, 2, 3, 4, 7, 8};
    Eigen::VectorXd const mean = mapMean()(rows);
    Eigen::MatrixXd const covariance = mapCovariance()(rows, rows);
    Eigen::VectorXd shifted = mean;
    shifted.head<2>() += Eigen::Vector2d{0.5, -0.4};
    auto const initial = Emrys::HybridParams{
        Emrys::CategoricalParams<Maneuver>::fromWeights(0.7, 0.3),
        std::vector{GaussianParams<Rest>{mean, covariance}, GaussianParams<Rest>{shifted, 2.0 * covariance}}
    };
    auto const chain = Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.1);
    auto selected =
        Emrys::ImmRecursion<Emrys::Gaussian<Rest>, decltype(Emrys::SwitchingModel{chain, selectedMotion()})>{
            Emrys::SwitchingModel{chain, selectedMotion()}
        };
    auto byTag = Emrys::ImmRecursion<Emrys::Gaussian<Rest>, decltype(Emrys::SwitchingModel{chain, taggedMotion()})>{
        Emrys::SwitchingModel{chain, taggedMotion()}
    };
    Eigen::Vector2d const landmark{-2.8, 8.3};
    auto const space = mapPrior().space();
    auto const expectSame = [&](auto const & throughSelection, auto const & throughTag) {
        auto a = initial;
        auto b = initial;
        auto const updatedA = selected.update(a, throughSelection, Emrys::given<Landmarks>(space, landmark, 1));
        auto const updatedB = byTag.update(b, throughTag, Emrys::given<Second>(Tagged{}, landmark));
        ASSERT_TRUE(updatedA && updatedB);
        EXPECT_NEAR(updatedA->logLikelihood(), updatedB->logLikelihood(), 1e-10);
        EXPECT_LT((a.modes().logWeights() - b.modes().logWeights()).matrix().norm(), 1e-10);
        for (Eigen::Index m = 0; m < 2; ++m)
        {
            EXPECT_LT((a.conditional(m).mean() - b.conditional(m).mean()).norm(), 1e-10) << m;
            Eigen::MatrixXd const lowerA = a.conditional(m).covarianceLower().template triangularView<Eigen::Lower>();
            Eigen::MatrixXd const lowerB = b.conditional(m).covarianceLower().template triangularView<Eigen::Lower>();
            EXPECT_LT((lowerA - lowerB).norm(), 1e-10) << m;
        }
        EXPECT_GT((a.conditional(0).mean() - mean).norm(), 1e-3);
    };
    auto const byManeuver = [](auto const & item) {
        return byMode<Maneuver>(
            when<Cruise>(sightingOf(item)),
            when<Maneuvering>(sightingOf(item, additiveNoise(sightingNoise(4.0))))
        );
    };
    auto const noiseByManeuver = [](auto const & item) {
        return sightingOf(
            item,
            additiveNoise(byMode<Maneuver>(when<Cruise>(sightingNoise()), when<Maneuvering>(sightingNoise(4.0))))
        );
    };
    expectSame(
        observe(methods::unscented(), selectedSighting(), observed),
        observe(methods::unscented(), taggedSighting(), observed)
    );
    expectSame(
        observe(methods::unscented(), byManeuver(path<Landmarks>[1]), observed),
        observe(methods::unscented(), byManeuver(on<Landmark>(path<Second>)), observed)
    );
    expectSame(
        observe(methods::unscented(), noiseByManeuver(path<Landmarks>[1]), observed),
        observe(methods::unscented(), noiseByManeuver(on<Landmark>(path<Second>)), observed)
    );
}
