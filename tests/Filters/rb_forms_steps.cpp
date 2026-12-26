// RbParticleFilter's steps with the measurement in hand over the square-root and U-D forms ([particle-steps],
// [gaussian-forms]): from the same seed, step(), auxiliaryStep() with a held resampling, and metropolisMove() after
// each give the particles, weights, and Gaussians of the filter that holds covariances, to rounding, with a shared
// covariance and with one per particle. Headers under test: Filters/RbParticleFilter.h, Filters/RbForms.h.

#include "Filters/rb_forms_steps.h"

using namespace EmrysTest::RbForms;

namespace
{

auto const plainly = [](auto state, auto &) {
    return RbParticleFilter{makeModel(), std::move(state)};
};

}  // namespace

TEST(RbFormsSteps, AGuidedStepMatchesTheCovarianceForm)
{
    expectEveryFormSteps(plainly, [](auto & filter, double z, auto & rng) {
        return filter.step(timeStep, makeRange(z), rng);
    });
}

// The held upkeep resamples between the two stages, whose ancestors both filters draw alike.
TEST(RbFormsSteps, AnAuxiliaryStepMatchesTheCovarianceForm)
{
    expectEveryFormSteps(
        [](auto state, auto & rng) {
            return RbParticleFilter{
                makeModel(),
                std::move(state),
                upkeep::whenEss(std::less{}, 0.9, upkeep::resample(rng))
            };
        },
        [](auto & filter, double z, auto & rng) {
            return filter.auxiliaryStep(timeStep, makeRange(z), rng);
        }
    );
}

// The record of the step holds each particle's propagation and proposal as the form packs them, and the move reads
// them.
TEST(RbFormsSteps, AMetropolisMoveMatchesTheCovarianceForm)
{
    expectEveryFormSteps(plainly, [](auto & filter, double z, auto & rng) {
        auto const range = makeRange(z);
        auto stepped = filter.step(timeStep, range, rng);
        EXPECT_TRUE(stepped);
        EXPECT_GT(filter.metropolisMove(range, rng), 0);
        return stepped;
    });
}
