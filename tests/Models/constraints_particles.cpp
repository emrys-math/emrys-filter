// Linear constraints on the states with weighted elements, constrain() of Models/Constraint.h (decisions.md
// [state-constraints]): a particle set, whose inequality zeroes the weights outside its bounds and whose equality
// projects each particle in the metric of their weighted covariance; a Rao-Blackwellized particle state, on its
// sampled block and on the rest, with a shared covariance and with one per particle; and a grid state, regular and
// of points, on its gridded block and on the rest. The Gaussian forms, mixtures, and hybrids are in constraints.cpp.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GridGaussian.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Models/Constraint.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <type_traits>
#include <utility>

using Emrys::Composite;
using Emrys::constrain;
using Emrys::equality;
using Emrys::GaussianParams;
using Emrys::inequality;
using Emrys::Linear;
using Emrys::ParticleSet;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

using Moving = Composite<Position, Velocity>;

using Vector1 = Eigen::Matrix<double, 1, 1>;
using Row2 = Eigen::RowVector2d;
using Row4 = Eigen::RowVector4d;

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr Eigen::Index particleCount = 40;

// Fixed, irregular points: coordinate i of point j.
Eigen::MatrixXd
spread(Eigen::Index rows, double phase)
{
    Eigen::MatrixXd points(rows, particleCount);
    for (Eigen::Index i = 0; i < rows; ++i)
    {
        for (Eigen::Index j = 0; j < particleCount; ++j)
        {
            points(i, j) =
                std::sin(phase + 1.3 * double(i) + 2.1 * double(j)) + 0.4 * std::cos(0.5 * double(j * (i + 1)));
        }
    }
    return points;
}

// Unequal log-weights, one per point.
Eigen::ArrayXd
unequalLogWeights()
{
    Eigen::ArrayXd weights(particleCount);
    for (Eigen::Index j = 0; j < particleCount; ++j)
    {
        weights(j) = std::log(1.0 + 0.5 * std::sin(double(j)));
    }
    return weights;
}

ParticleSet<Moving>
makeParticles()
{
    auto particles = ParticleSet<Moving>{Moving{}, spread(4, 0.7)};
    particles.setLogWeights(unequalLogWeights());
    return particles;
}

// The weighted mean and covariance of a set's particles, by the normalized weights.
struct Sample
{
    Eigen::VectorXd mean;
    Eigen::MatrixXd covariance;
};

template <typename Set>
Sample
sampleOf(Set const & particles)
{
    Eigen::ArrayXd weights = particles.logWeights().array().exp();
    weights /= weights.sum();
    Eigen::MatrixXd const states = particles.states();
    Eigen::VectorXd const mean = states * weights.matrix();
    Eigen::MatrixXd const centered = states.colwise() - mean;
    return {mean, centered * weights.matrix().asDiagonal() * centered.transpose()};
}

// The projection of Gupta and Hauser (2007), Eq. (3.5) with W = P^{-1}, of a mean and covariance.
Sample
projected(Sample const & prior, Eigen::MatrixXd const & d, Eigen::VectorXd const & values)
{
    Eigen::MatrixXd const crossed = prior.covariance * d.transpose();
    Eigen::MatrixXd const gain = crossed * (d * crossed).inverse();
    return {prior.mean - gain * (d * prior.mean - values), prior.covariance - gain * d * prior.covariance};
}

// The symmetric 2 by 2 matrix whose lower triangle \a lower holds.
template <typename Lower>
Eigen::Matrix2d
full(Lower const & lower)
{
    return Eigen::Matrix2d{lower}.selfadjointView<Eigen::Lower>();
}

// log N(value; mean, variance) of a scalar.
double
logNormal(double value, double mean, double variance)
{
    double const residual = value - mean;
    return -0.5 * (std::log(2.0 * std::numbers::pi * variance) + residual * residual / variance);
}

}  // namespace

// An inequality on a particle set zeroes the weight of each particle outside its bounds and keeps the others' bit
// for bit: the indicator of the bounds as a likelihood. Bounds that no particle meets leave the set as it was.
TEST(Constraint, AnInequalityZeroesTheWeightsOfTheParticlesOutside)
{
    auto particles = makeParticles();
    auto const before = particles;
    ASSERT_TRUE(constrain(particles, inequality<Position>(Row2{1.0, -1.0}, Vector1{-0.2}, Vector1{inf})));
    Eigen::Index outside = 0;
    for (Eigen::Index j = 0; j < particleCount; ++j)
    {
        double const value = before.state(j)(0) - before.state(j)(1);
        if (value < -0.2)
        {
            ++outside;
            EXPECT_EQ(particles.logWeight(j), -inf) << j;
        }
        else
        {
            EXPECT_EQ(particles.logWeight(j), before.logWeight(j)) << j;
        }
        EXPECT_EQ(particles.state(j), before.state(j)) << j;
    }
    EXPECT_GT(outside, 0);
    EXPECT_LT(outside, particleCount);

    auto unmet = makeParticles();
    auto const refused = constrain(unmet, inequality<Position>(Row2{1.0, 0.0}, Vector1{10.0}, Vector1{inf}));
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error(), Emrys::NumericError::ZeroSum);
    EXPECT_TRUE((unmet.logWeights() == before.logWeights()).all());
}

// An equality moves each particle onto the constraint surface by the projection in the metric of the particles'
// weighted covariance, keeping the weights: the projected particles' mean and covariance are then the projection of
// theirs, Gupta and Hauser's Eq. (3.5), since the projection is affine.
TEST(Constraint, AnEqualityProjectsEachParticle)
{
    auto particles = makeParticles();
    Sample const prior = sampleOf(particles);
    Eigen::MatrixXd const d{{1.0, 1.0, 0.0, 0.5}};
    Eigen::VectorXd const values = Eigen::VectorXd::Constant(1, 0.25);
    ASSERT_TRUE(constrain(particles, equality<Position, Velocity>(Row4{1.0, 1.0, 0.0, 0.5}, Vector1{0.25})));
    for (Eigen::Index j = 0; j < particleCount; ++j)
    {
        EXPECT_NEAR((d * particles.state(j))(0), 0.25, 1e-13) << j;
    }
    EXPECT_TRUE((particles.logWeights() == makeParticles().logWeights()).all());
    Sample const got = sampleOf(particles);
    Sample const expected = projected(prior, d, values);
    EXPECT_LT((got.mean - expected.mean).cwiseAbs().maxCoeff(), 1e-13);
    EXPECT_LT((got.covariance - expected.covariance).cwiseAbs().maxCoeff(), 1e-13);
}

// Particles that all agree on a value of D x that an equality contradicts cannot be moved onto it; the set is left
// as it was. Particles that all agree on the value it gives are already on it, and particles with no weight cannot be
// projected.
TEST(Constraint, AnEqualityTheParticlesAllContradictIsAnError)
{
    Eigen::MatrixXd states = spread(4, 0.7);
    states.row(0).setConstant(1.0);
    auto agreeing = ParticleSet<Moving>{Moving{}, states};
    auto const before = agreeing;
    auto const refused = constrain(agreeing, equality<Position>(Row2{1.0, 0.0}, Vector1{2.0}));
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error(), Emrys::NumericError::NotPositiveDefinite);
    EXPECT_EQ(agreeing.states(), before.states());
    ASSERT_TRUE(constrain(agreeing, equality<Position>(Row2{1.0, 0.0}, Vector1{1.0})));
    EXPECT_LT((agreeing.states() - before.states()).cwiseAbs().maxCoeff(), 1e-14);

    // Particles with no weight have no moments to project in.
    auto weightless = ParticleSet<Moving>{Moving{}, spread(4, 0.7)};
    weightless.setLogWeights(Eigen::ArrayXd::Constant(particleCount, -inf));
    EXPECT_FALSE(constrain(weightless, equality<Position>(Row2{1.0, 0.0}, Vector1{0.0})));
    EXPECT_EQ(weightless.states(), spread(4, 0.7));
}

namespace
{

// A Rao-Blackwellized state whose particles sample the position, each with a Gaussian over the velocity: mean
// column j of spread(2, 1.9), and a shared or per-particle covariance.
template <typename Covariance>
using RbState = Emrys::ParticleGaussianParams<Moving, Position, Covariance>;

Eigen::Matrix2d
restCovariance()
{
    return Eigen::Matrix2d{{0.5, 0.2}, {0.2, 0.8}};
}

template <typename Covariance>
RbState<Covariance>
makeRbState()
{
    auto particles = typename RbState<Covariance>::ParticlesType{spread(2, 0.7)};
    particles.setLogWeights(unequalLogWeights());
    return RbState<Covariance>{Moving{}, std::move(particles), spread(2, 1.9), restCovariance(), Covariance{}};
}

}  // namespace

// On the sampled block, a Rao-Blackwellized state is constrained as a particle set is, and each particle keeps its
// Gaussian over the rest.
TEST(Constraint, ARaoBlackwellizedStateConstrainsItsParticlesOnTheSampledBlock)
{
    auto state = makeRbState<Emrys::PerPointCovariance>();
    auto const before = makeRbState<Emrys::PerPointCovariance>();
    ASSERT_TRUE(constrain(state, inequality<Position>(Row2{1.0, 0.0}, Vector1{-0.3}, Vector1{0.6})));
    for (Eigen::Index j = 0; j < particleCount; ++j)
    {
        double const value = before.particle(j)(0);
        bool const inside = value >= -0.3 && value <= 0.6;
        EXPECT_EQ(state.logWeight(j), inside ? before.logWeight(j) : -inf) << j;
        EXPECT_EQ(state.conditional(j).mean(), before.conditional(j).mean()) << j;
    }

    auto projectedState = makeRbState<Emrys::SharedCovariance>();
    ASSERT_TRUE(constrain(projectedState, equality<Position>(Row2{1.0, -1.0}, Vector1{0.0})));
    for (Eigen::Index j = 0; j < particleCount; ++j)
    {
        EXPECT_NEAR(projectedState.particle(j)(0), projectedState.particle(j)(1), 1e-13) << j;
    }
}

// On the rest, each particle's Gaussian is constrained as a Gaussian is, and the particle reweighted by what the
// constraint says of it, as a mixture's component is: with one covariance per particle, by an inequality's mass;
// with a shared covariance, by an equality's density, which leaves the covariance shared.
TEST(Constraint, ARaoBlackwellizedStateConstrainsEachGaussianOnTheRest)
{
    using Rest = typename RbState<Emrys::PerPointCovariance>::RestSpace;
    auto perPoint = makeRbState<Emrys::PerPointCovariance>();
    auto const before = makeRbState<Emrys::PerPointCovariance>();
    auto const bounded = inequality<Velocity>(Row2{1.0, 1.0}, Vector1{-0.5}, Vector1{0.5});
    ASSERT_TRUE(constrain(perPoint, bounded));
    Eigen::ArrayXd expectedLogWeights(particleCount);
    for (Eigen::Index j = 0; j < particleCount; ++j)
    {
        auto alone = GaussianParams<Rest>{before.conditional(j).mean(), restCovariance()};
        ASSERT_TRUE(constrain(alone, inequality<Velocity>(Row2{1.0, 1.0}, Vector1{-0.5}, Vector1{0.5})));
        EXPECT_LT((perPoint.conditional(j).mean() - alone.mean()).cwiseAbs().maxCoeff(), 1e-13) << j;
        EXPECT_LT(
            (full(perPoint.conditional(j).covarianceLower()) - full(alone.covarianceLower())).cwiseAbs().maxCoeff(),
            1e-13
        ) << j;
        double const value = before.conditional(j).mean().sum();
        double const deviation = std::sqrt(restCovariance().sum());
        double const mass = 0.5
                          * (std::erfc(-(0.5 - value) / deviation / std::numbers::sqrt2)
                             - std::erfc(-(-0.5 - value) / deviation / std::numbers::sqrt2));
        expectedLogWeights(j) = before.logWeight(j) + std::log(mass);
    }
    double const shift = perPoint.logWeight(0) - expectedLogWeights(0);
    for (Eigen::Index j = 0; j < particleCount; ++j)
    {
        EXPECT_NEAR(perPoint.logWeight(j) - expectedLogWeights(j), shift, 1e-12) << j;
    }

    auto shared = makeRbState<Emrys::SharedCovariance>();
    auto const sharedBefore = makeRbState<Emrys::SharedCovariance>();
    ASSERT_TRUE(constrain(shared, equality<Velocity>(Row2{1.0, 1.0}, Vector1{0.25})));
    Eigen::Vector2d const h{1.0, 1.0};
    double const variance = h.dot(restCovariance() * h);
    Eigen::Vector2d const gain = restCovariance() * h / variance;
    Eigen::Matrix2d const covariance = restCovariance() - gain * h.transpose() * restCovariance();
    EXPECT_LT((full(shared.sharedCovariance()) - covariance).cwiseAbs().maxCoeff(), 1e-13);
    double sharedShift = 0.0;
    for (Eigen::Index j = 0; j < particleCount; ++j)
    {
        Eigen::Vector2d const mean = sharedBefore.conditional(j).mean();
        Eigen::Vector2d const expected = mean - gain * (h.dot(mean) - 0.25);
        EXPECT_LT((Eigen::Vector2d{shared.conditional(j).mean()} - expected).cwiseAbs().maxCoeff(), 1e-13) << j;
        double const expectedLogWeight = sharedBefore.logWeight(j) + logNormal(0.25, h.dot(mean), variance);
        if (j == 0)
        {
            sharedShift = shared.logWeight(0) - expectedLogWeight;
        }
        EXPECT_NEAR(shared.logWeight(j) - expectedLogWeight, sharedShift, 1e-12) << j;
    }
}

// A particle whose Gaussian is certain of a row of the constraint keeps its weight if it meets the row and loses it
// if not, so that only the particles that meet it are left; when none do, the constraint is an error and the state is
// left as it was. Here the second velocity is certain: 0.25 for the even particles, 0.9 for the odd.
TEST(Constraint, ARaoBlackwellizedStateKeepsTheParticlesThatMeetACertainRow)
{
    Eigen::MatrixXd means = spread(2, 1.9);
    for (Eigen::Index j = 0; j < particleCount; ++j)
    {
        means(1, j) = j % 2 == 0 ? 0.25 : 0.9;
    }
    Eigen::Matrix2d const certain{{0.5, 0.0}, {0.0, 0.0}};
    auto const make = [&]<typename Covariance>(Covariance) {
        auto particles = typename RbState<Covariance>::ParticlesType{spread(2, 0.7)};
        particles.setLogWeights(unequalLogWeights());
        return RbState<Covariance>{Moving{}, std::move(particles), means, certain, Covariance{}};
    };

    auto shared = make(Emrys::SharedCovariance{});
    ASSERT_TRUE(constrain(shared, equality<Velocity>(Row2{0.0, 1.0}, Vector1{0.25})));
    auto perPoint = make(Emrys::PerPointCovariance{});
    ASSERT_TRUE(constrain(perPoint, inequality<Velocity>(Row2{0.0, 1.0}, Vector1{0.5}, Vector1{inf})));
    for (Eigen::Index j = 0; j < particleCount; ++j)
    {
        EXPECT_EQ(shared.logWeight(j) == -inf, j % 2 == 1) << j;
        EXPECT_EQ(perPoint.logWeight(j) == -inf, j % 2 == 0) << j;
    }

    auto none = make(Emrys::SharedCovariance{});
    auto const sharedRefused = constrain(none, equality<Velocity>(Row2{0.0, 1.0}, Vector1{2.0}));
    ASSERT_FALSE(sharedRefused);
    EXPECT_EQ(sharedRefused.error(), Emrys::NumericError::ZeroSum);
    auto noPoint = make(Emrys::PerPointCovariance{});
    auto const perPointRefused = constrain(noPoint, inequality<Velocity>(Row2{0.0, 1.0}, Vector1{2.0}, Vector1{inf}));
    ASSERT_FALSE(perPointRefused);
    EXPECT_EQ(perPointRefused.error(), Emrys::NumericError::ZeroSum);
    for (Eigen::Index j = 0; j < particleCount; ++j)
    {
        EXPECT_EQ(none.logWeight(j), make(Emrys::SharedCovariance{}).logWeight(j)) << j;
        EXPECT_EQ(noPoint.conditional(j).mean(), means.col(j)) << j;
    }
}

namespace
{

// A regular grid of 4 by 4 cells over the position, centered at 0 to 3 along each axis, each cell with the same
// Gaussian over the velocity.
auto
makeRegularGrid()
{
    return Emrys::regularGrid<Moving, Position>(Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones(), {4, 4});
}

}  // namespace

// On the gridded block, an inequality removes the cells whose centers lie outside its bounds, and the rest share
// the weight; on the rest, each cell's Gaussian is constrained as a Gaussian is.
TEST(Constraint, AGridConstrainsItsCellsAndItsGaussians)
{
    using Grid = decltype(makeRegularGrid());
    using Rest = typename Grid::RestSpace;
    auto const rest = GaussianParams<Rest>{Eigen::Vector2d{0.3, -0.2}, restCovariance()};
    auto cells = Emrys::GridGaussianParams<Grid>{makeRegularGrid(), rest};
    ASSERT_TRUE(constrain(cells, inequality<Position>(Row2{1.0, 0.0}, Vector1{1.5}, Vector1{inf})));
    ASSERT_EQ(cells.size(), 8);
    for (Eigen::Index i = 0; i < cells.size(); ++i)
    {
        EXPECT_GT(cells.center(i)(0), 1.5) << i;
        EXPECT_NEAR(cells.logWeight(i), std::log(1.0 / 8.0), 1e-14) << i;
    }

    auto gaussians = Emrys::GridGaussianParams<Grid, Emrys::PerPointCovariance>{
        makeRegularGrid(),
        rest,
        Emrys::PerPointCovariance{}
    };
    ASSERT_TRUE(constrain(gaussians, equality<Velocity>(Row2{1.0, -1.0}, Vector1{0.0})));
    auto alone = rest;
    ASSERT_TRUE(constrain(alone, equality<Velocity>(Row2{1.0, -1.0}, Vector1{0.0})));
    ASSERT_EQ(gaussians.size(), 16);
    for (Eigen::Index i = 0; i < gaussians.size(); ++i)
    {
        EXPECT_LT((gaussians.conditional(i).mean() - alone.mean()).cwiseAbs().maxCoeff(), 1e-14) << i;
        EXPECT_NEAR(gaussians.logWeight(i), std::log(1.0 / 16.0), 1e-14) << i;
    }
}

// A grid of points stores its centers, so an equality on the gridded block projects them, as a particle set's
// particles are projected, and an inequality zeroes the weights of the centers outside it.
TEST(Constraint, AGridOfPointsProjectsItsCenters)
{
    auto const grid = Emrys::pointGrid<Moving, Position>(spread(2, 0.7));
    using Grid = std::remove_cvref_t<decltype(grid)>;
    auto const rest = GaussianParams<typename Grid::RestSpace>{Eigen::Vector2d{0.3, -0.2}, restCovariance()};
    auto state = Emrys::GridGaussianParams<Grid>{grid, rest};
    ASSERT_TRUE(constrain(state, equality<Position>(Row2{1.0, 2.0}, Vector1{0.5})));
    ASSERT_EQ(state.size(), particleCount);
    for (Eigen::Index i = 0; i < state.size(); ++i)
    {
        EXPECT_NEAR(state.center(i)(0) + 2.0 * state.center(i)(1), 0.5, 1e-13) << i;
    }

    // Centers that all agree on a value the equality contradicts cannot be projected, and bounds that no center meets
    // leave no weight: both are errors.
    Eigen::MatrixXd agreeing = spread(2, 0.7);
    agreeing.row(0).setConstant(1.0);
    auto contradicted = Emrys::GridGaussianParams<Grid>{Emrys::pointGrid<Moving, Position>(agreeing), rest};
    EXPECT_EQ(
        constrain(contradicted, equality<Position>(Row2{1.0, 0.0}, Vector1{2.0})).error(),
        Emrys::NumericError::NotPositiveDefinite
    );
    auto outside = Emrys::GridGaussianParams<Grid>{grid, rest};
    EXPECT_EQ(
        constrain(outside, inequality<Position>(Row2{1.0, 0.0}, Vector1{10.0}, Vector1{inf})).error(),
        Emrys::NumericError::ZeroSum
    );
    EXPECT_EQ(outside.size(), particleCount);
}
