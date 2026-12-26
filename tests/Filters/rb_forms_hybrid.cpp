// The Rao-Blackwellized filters whose points each hold a hybrid of square-root or U-D Gaussians under a switching model
// ([imm], [gaussian-forms], [rb-particle-filter], [rb-point-mass]): from the same seed, hybrid particles that hold
// factors propagate, update, and take guided steps as the hybrid particles that hold covariances do, to rounding, and
// hybrid cells do over a static block, by a time step and by fixed-step models. Headers under test:
// Filters/RbParticleFilter.h, Filters/RbPointMassFilter.h, Filters/ImmFilter.h.

#include "Filters/rb_forms_problem.h"

using namespace EmrysTest::RbForms;

namespace
{

template <typename Convert>
auto
makeHybridParticles()
{
    Eigen::Matrix<double, 1, 8> const places{{-1.5, -1.0, -0.4, 0.1, 0.6, 1.1, 1.7, 2.5}};
    return Emrys::particleGaussian<Place>(State{}, Emrys::ParticleSet<Place>{places}, makeHybrid<Convert>(makeRest()));
}

template <typename Convert, typename Model, typename Take>
void
expectSameParticles(std::string const & name, Model const & model, Take const & take)
{
    auto rng = std::mt19937_64{8};
    auto expectedRng = std::mt19937_64{8};
    auto filter = RbParticleFilter{model, makeHybridParticles<Convert>()};
    auto expected = RbParticleFilter{model, makeHybridParticles<AsCovariance>()};
    for (double const z : {3.4, 3.1, 3.9})
    {
        expectSameUpdate(take(filter, z, rng), take(expected, z, expectedRng), name);
        expectSameState(filter.state(), expected.state(), name);
    }
}

}  // namespace

// propagate() draws a mode and then the place from that mode's propagation, conditions every mode's factors on the
// draw, and update() is an IMM filter's in the form.
TEST(RbFormsHybrid, ParticlesMatchTheCovarianceForm)
{
    auto const take = [](auto & filter, double z, auto & rng) {
        EXPECT_TRUE(filter.propagate(timeStep, rng));
        return filter.update(makeRange(z));
    };
    expectSameParticles<AsRoot>("roots", makeSwitching(), take);
    expectSameParticles<AsUd>("U-D factors", makeSwitching(), take);
}

TEST(RbFormsHybrid, AGuidedStepMatchesTheCovarianceForm)
{
    auto const take = [](auto & filter, double z, auto & rng) {
        return filter.step(timeStep, makeRange(z), rng);
    };
    expectSameParticles<AsRoot>("roots", makeSwitching(), take);
    expectSameParticles<AsUd>("U-D factors", makeSwitching(), take);
}

template <typename Convert>
void
expectSameCells(std::string const & name)
{
    auto const cells = Emrys::regularGrid<State, Place>(Vector1{-3.0}, Vector1{0.5}, {13});
    auto const model = Emrys::SwitchingModel{
        Emrys::ContinuousTimeMarkovChain<Mode>::persistent(0.2),
        Emrys::byMode<Mode>(
            Emrys::when<Steady>(Emrys::blockwise(RandomWalk<Rate>{0.1}, RandomWalk<Bias>{0.05})),
            Emrys::when<Maneuvering>(Emrys::blockwise(RandomWalk<Rate>{2.0}, RandomWalk<Bias>{0.05}))
        )
    };
    auto filter = RbPointMassFilter{model, Emrys::GridGaussianParams{cells, makeHybrid<Convert>(makeRest())}};
    auto expected = RbPointMassFilter{model, Emrys::GridGaussianParams{cells, makeHybrid<AsCovariance>(makeRest())}};
    for (double const z : {3.4, 3.1, 3.9})
    {
        ASSERT_TRUE(filter.propagate(timeStep)) << name;
        expected.propagate(timeStep);
        expectSameState(filter.state(), expected.state(), name + ", propagated");
        expectSameUpdate(filter.update(makeRange(z)), expected.update(makeRange(z)), name);
        expectSameState(filter.state(), expected.state(), name + ", updated");
    }
}

TEST(RbFormsHybrid, CellsMatchTheCovarianceForm)
{
    expectSameCells<AsRoot>("roots");
    expectSameCells<AsUd>("U-D factors");
}
