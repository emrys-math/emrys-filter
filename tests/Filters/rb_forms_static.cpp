// RbParticleFilter over a static block in the square-root and U-D forms ([gaussian-forms], [rao-blackwellized-core]):
// the block is not drawn, and the particles match the cells of a grid. Headers under test: Filters/RbParticleFilter.h,
// Filters/RbPointMassFilter.h, Filters/RbForms.h.

#include "Filters/rb_forms_problem.h"

using namespace EmrysTest::RbForms;

namespace
{

// Over a static block nothing is drawn and the rest's factors are the propagation's own rows, factored again: the
// particles at the centers of a grid's cells match the grid that holds covariances.
template <typename Covariance, typename Convert>
void
expectStaticBlockMatchesTheGrid(std::string const & name)
{
    auto const model = Emrys::blockwise(RandomWalk<Rate>{0.3}, RandomWalk<Bias>{0.05});
    auto const cells = Emrys::regularGrid<State, Place>(Vector1{-2.0}, Vector1{0.5}, {9});
    Eigen::Matrix<double, 1, 9> places;
    for (Index c = 0; c < 9; ++c)
    {
        places(c) = cells.center(c)(0);
    }
    auto grid = RbPointMassFilter{model, Emrys::GridGaussianParams{cells, makeRest(), Covariance{}}};
    auto particles = RbParticleFilter{
        model,
        Emrys::particleGaussian<Place>(State{}, Emrys::ParticleSet<Place>{places}, Convert{}(makeRest()), Covariance{})
    };
    auto rng = std::mt19937_64{6};
    for (double const z : {3.4, 3.1})
    {
        grid.propagate(timeStep);
        ASSERT_TRUE(particles.propagate(timeStep, rng)) << name;
        ASSERT_TRUE(grid.update(makeRange(z)));
        ASSERT_TRUE(particles.update(makeRange(z))) << name;
        double const shift = particles.state().logWeight(0) - grid.state().logWeight(0);
        for (Index c = 0; c < 9; ++c)
        {
            EXPECT_EQ(particles.state().particle(c)(0), places(c)) << name;
            EXPECT_NEAR(particles.state().logWeight(c) - grid.state().logWeight(c), shift, 1e-10) << name;
            expectSameGaussian(particles.state().conditional(c), grid.state().conditional(c), name);
        }
    }
}

}  // namespace

TEST(RbFormsStatic, AStaticBlockMatchesTheGrid)
{
    expectStaticBlockMatchesTheGrid<SharedCovariance, AsRoot>("shared roots");
    expectStaticBlockMatchesTheGrid<PerPointCovariance, AsRoot>("roots per particle");
    expectStaticBlockMatchesTheGrid<SharedCovariance, AsUd>("shared U-D factors");
    expectStaticBlockMatchesTheGrid<PerPointCovariance, AsUd>("U-D factors per particle");
}
