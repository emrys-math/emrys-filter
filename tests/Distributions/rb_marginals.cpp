// The marginals of the Rao-Blackwellized states over blocks of the rest ([element-marginals],
// [rao-blackwellized-core]): a range over a grid's live cells or over particles that gives each one's log-weight and
// its Gaussian's marginal, read in place, under a shared covariance, a covariance per point, and a hybrid per point,
// whose copy() is a mixture; and RestSpaceOf, the space the rest is written in.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/Conditionals.h>
#include <EmrysFilter/Distributions/GridGaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>

#include <gtest/gtest.h>

#include <cmath>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>

using Emrys::CategoricalParams;
using Emrys::Composite;
using Emrys::Gaussian;
using Emrys::GaussianMixtureParams;
using Emrys::GaussianParams;
using Emrys::GridAxis;
using Emrys::GridGaussianParams;
using Emrys::HybridGaussianParams;
using Emrys::Linear;
using Emrys::MixtureParams;
using Emrys::ParticleSet;
using Emrys::PerPointCovariance;
using Emrys::RestSpaceOf;
using Emrys::SharedCovariance;

namespace
{

struct Position : Linear<2>
{};

struct Bias : Linear<1>
{};

struct Speed : Linear<1>
{};

// At most three biases, its count given.
struct Offsets : Emrys::Repeated<Bias, 3>
{
    using Repeated::Repeated;
};

struct Calm
{};

struct Rough
{};

struct Sea : Emrys::Named<Calm, Rough>
{};

using State = Composite<Bias, Position, Speed>;
using Rest = RestSpaceOf<State, Position>;

// The rest's blocks in order, and the block itself where one is left.
static_assert(std::is_same_v<Rest, Composite<Bias, Speed>>);
static_assert(std::is_same_v<RestSpaceOf<Composite<Position, Bias>, Position>, Bias>);

GaussianParams<Rest>
makeRest(double shift)
{
    return {Rest{}, Eigen::Vector2d{1.0 + shift, -2.0}, Eigen::Matrix2d{{2.0, 0.3}, {0.3, 0.5 + shift}}};
}

HybridGaussianParams<Rest, Sea>
makeHybrid()
{
    auto hybrid = HybridGaussianParams<Rest, Sea>{
        CategoricalParams<Sea>::fromWeights(Sea{}, Eigen::Vector2d{0.3, 0.7}),
        makeRest(0.0)
    };
    hybrid.setConditional(1, makeRest(3.0));
    return hybrid;
}

Eigen::Matrix<double, 2, 3>
makePositions()
{
    return Eigen::Matrix<double, 2, 3>{{0.0, 1.0, 2.0}, {5.0, 4.0, 3.0}};
}

// A state of three points under Covariance, the means 0, 1, and 2 apart in the bias where each point has its own.
template <typename Covariance>
auto
makeParticles()
{
    auto weights = Eigen::Array3d{0.2, 0.5, 0.3};
    auto particles = ParticleSet<Position>{Position{}, makePositions(), weights.log().eval()};
    Eigen::Matrix<double, 2, 3> means = makeRest(0.0).mean().replicate<1, 3>();
    means.row(0) += Eigen::RowVector3d{0.0, 1.0, 2.0};
    return Emrys::ParticleGaussianParams<State, Position, Covariance>{
        State{},
        std::move(particles),
        means,
        makeRest(0.0).covarianceLower()
    };
}

// Whether each element of state.marginal<Speed>() and state.marginal<Bias>() is the marginal of that point's
// Gaussian with its weight, and copy() a mixture of them.
template <typename Points>
void
expectMarginalsOfEveryPoint(Points const & state)
{
    auto const bias = state.template marginal<Bias>();
    static_assert(std::ranges::random_access_range<std::remove_const_t<decltype(bias)> const>);
    static_assert(std::ranges::sized_range<std::remove_const_t<decltype(bias)> const>);
    static_assert(std::remove_const_t<decltype(bias)>::ValueDimensionAtCompileTime == 1);
    ASSERT_EQ(bias.size(), state.size());
    Eigen::Index i = 0;
    for (auto const & [logWeight, component] : bias)
    {
        GaussianParams<Rest> const whole = state.conditional(i);
        EXPECT_EQ(logWeight, state.logWeight(i));
        EXPECT_EQ(component.mean()(0), whole.mean()(0));
        EXPECT_EQ(component.covarianceLower()(0, 0), whole.covarianceLower()(0, 0));
        // Every point's marginal borrows the one selection.
        EXPECT_EQ(&component.indices(), &bias.indices());
        ++i;
    }
    EXPECT_EQ(i, state.size());
    auto const speed = state.template marginal<Speed>();
    EXPECT_EQ(speed[1].component.mean()(0), state.conditional(1).mean()(1));

    auto const copy = bias.copy();
    static_assert(std::is_same_v<decltype(copy), GaussianMixtureParams<Bias> const>);
    ASSERT_EQ(copy.size(), state.size());
    auto const collapsed = state.toDensity()->collapsed();
    auto const mixture = copy.toDensity()->collapsed();
    EXPECT_NEAR(mixture.mean()(0), collapsed.mean()(0), 1e-12);
    EXPECT_NEAR(mixture.covarianceLower()(0, 0), collapsed.covarianceLower()(0, 0), 1e-12);
}

template <typename Covariance>
void
expectGridMarginals()
{
    auto const grid = Emrys::regularGrid<State, Position>(Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones(), {2, 2});
    auto state = GridGaussianParams{grid, makeRest(0.5), Covariance{}};
    auto const weights = Eigen::Array4d{0.4, 0.0, 0.35, 0.25};
    ASSERT_TRUE(state.setWeights(CategoricalParams{grid.cells(), weights.log().eval()}));
    ASSERT_EQ(state.size(), 3);
    expectMarginalsOfEveryPoint(state);
    // An axis of the cells is a categorical still, not a range over the cells.
    EXPECT_NEAR(std::exp(state.template marginal<GridAxis<Position, 0>>().logWeight(0)), 0.4, 1e-12);
}

}  // namespace

// A marginal over a block of the rest ranges over the particles, with one covariance and with one each.
TEST(RbMarginal, GivesEveryParticlesMarginal)
{
    expectMarginalsOfEveryPoint(makeParticles<SharedCovariance>());
    expectMarginalsOfEveryPoint(makeParticles<PerPointCovariance>());
}

// And over a grid's live cells, beside the marginals over the grid's axes.
TEST(RbMarginal, GivesEveryLiveCellsMarginal)
{
    expectGridMarginals<SharedCovariance>();
    expectGridMarginals<PerPointCovariance>();
}

// With a hybrid per point each element is a range over that point's modes, and copy() is a mixture of hybrids.
TEST(RbMarginal, AHybridPerPointGivesARangeOfRanges)
{
    auto const grid = Emrys::regularGrid<State, Position>(Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones(), {2, 1});
    auto const cells = GridGaussianParams{grid, makeHybrid()};
    auto const particles =
        Emrys::particleGaussian<Position>(State{}, ParticleSet<Position>{makePositions()}, makeHybrid());
    auto const check = [](auto const & state) {
        auto const speed = state.template marginal<Speed>();
        ASSERT_EQ(speed.size(), state.size());
        for (auto const & [logWeight, hybrid] : speed)
        {
            EXPECT_NEAR(logWeight, -std::log(double(state.size())), 1e-12);
            ASSERT_EQ(hybrid.size(), 2);
            EXPECT_EQ(hybrid[1].logWeight, state.conditional(0).modes().logWeight(1));
            EXPECT_EQ(hybrid[1].component.covarianceLower()(0, 0), 3.5);
        }
        auto const copy = speed.copy();
        static_assert(std::is_same_v<decltype(copy), MixtureParams<Emrys::Hybrid<Gaussian<Speed>, Sea>> const>);
        EXPECT_EQ(copy.size(), state.size());
    };
    check(cells);
    check(particles);
}

// One repetition of a repeated block of the rest, under both covariance forms.
TEST(RbMarginal, TakesARepetitionOfTheRest)
{
    using Fleet = Composite<Position, Offsets, Speed>;
    using FleetRest = RestSpaceOf<Fleet, Position>;
    auto const check = [](auto covariance) {
        auto const rest = GaussianParams<FleetRest>{
            FleetRest{Offsets{Bias{}, 3}, Speed{}},
            Eigen::Vector4d{1, 2, 3, 4},
            Eigen::Vector4d{1, 2, 3, 4}.asDiagonal().toDenseMatrix()
        };
        auto const fleet = Fleet{Position{}, Offsets{Bias{}, 3}, Speed{}};
        auto const state =
            Emrys::particleGaussian<Position>(fleet, ParticleSet<Position>{makePositions()}, rest, covariance);
        auto const second = state.template marginal<Offsets>(1);
        ASSERT_EQ(second.size(), 3);
        EXPECT_EQ(second[2].component.mean()(0), 2.0);
        EXPECT_EQ(second[2].component.covarianceLower()(0, 0), 2.0);
    };
    check(SharedCovariance{});
    check(PerPointCovariance{});
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)

// A marginal checks that the state keeps its points while it is alive.
TEST(RbMarginalDeathTest, ReadAfterThePointsChanged)
{
    auto state = makeParticles<SharedCovariance>();
    auto const bias = state.marginal<Bias>();
    ASSERT_TRUE(state.pruneToSize(2));
    EXPECT_DEATH(std::ignore = bias[0], "changed size or structure");
}

#endif
