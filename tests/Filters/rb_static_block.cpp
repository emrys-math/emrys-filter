// An RbParticleFilter over a static block ([resampler-shape], [rb-point-mass]): a process model that writes every
// block but the sampled one leaves each particle where it is, and the filter then matches the Rao-Blackwellized
// point-mass filter on the same points under both covariance forms; and a lattice of boxes, one kernel per particle,
// that a resampler splits where the probability gathers, localizes a receiver as a grid refined by hand would, and
// collapses with its kernels as a grid does with its cells' covariances ([rao-blackwellized-core]).

#include "Filters/rb_point_mass_problem.h"

#include <EmrysFilter/Core/Resampling.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>

using namespace EmrysTest::RbPointMass;

using Emrys::DiagonalKernels;
using Emrys::FullKernels;
using Emrys::ParticleSet;
using Emrys::RbParticleFilter;

namespace
{

using Index = Eigen::Index;

// The model of the receiver's clock writes Bias and Drift and leaves Position, the sampled block, as it is.
static_assert(Emrys::internal::leavesBlock<decltype(makeModel()), State, Position>());
// One that writes the sampled block, or leaves a block of the rest unwritten, does not.
static_assert(!Emrys::internal::leavesBlock<RandomWalk<Position>, Composite<Position, Bias>, Position>());
static_assert(!Emrys::internal::leavesBlock<RandomWalk<Bias>, State, Position>());

// Over the cells of a grid filter's state, the same points as particles with the same weights and Gaussians.
template <typename Covariance, typename GridState>
auto
particlesAt(GridState const & grid)
{
    Index const n = grid.size();
    Eigen::Matrix2Xd centers(2, n);
    Eigen::ArrayXd logWeights(n);
    for (Index i = 0; i < n; ++i)
    {
        centers.col(i) = grid.center(i);
        logWeights(i) = grid.logWeight(i);
    }
    auto points = ParticleSet<Position>{Position{}, centers, logWeights};
    return Emrys::particleGaussian<Position>(State{}, std::move(points), initialRest(), Covariance{});
}

template <typename Covariance>
void
expectMatchesTheGridFilter()
{
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-4, -6}, Eigen::Vector2d{3, 4}, {4, 5});
    auto cells = RbPointMassFilter{makeModel(), Emrys::GridGaussianParams{grid, initialRest(), Covariance{}}};
    auto particles = RbParticleFilter{makeModel(), particlesAt<Covariance>(cells.state())};
    auto rng = std::mt19937_64{1};
    auto const truth = Eigen::Vector2d{1.5, -2.0};
    for (int k = 0; k < 4; ++k)
    {
        std::size_t const b = std::size_t(k) % beacons.size();
        double const z = rangeFrom(truth, b, 1.0 + 0.1 * k) + 0.3 * std::sin(k);
        cells.propagate(timeStep);
        particles.propagate(timeStep, rng);
        ASSERT_TRUE(cells.update(makeRange(z, beacons[b])));
        ASSERT_TRUE(particles.update(makeRange(z, beacons[b])));
        auto const & expected = cells.state();
        auto const & state = particles.state();
        ASSERT_EQ(state.size(), expected.size());
        double const total = std::log(state.particles().logWeights().exp().sum());
        double const expectedTotal = std::log(expected.logWeights().exp().sum());
        for (Index i = 0; i < state.size(); ++i)
        {
            EXPECT_EQ(state.particles().state(i), expected.center(i)) << i;  // the block stays where it was
            EXPECT_NEAR(state.particles().logWeight(i) - total, expected.logWeight(i) - expectedTotal, 1e-10) << i;
            EXPECT_TRUE(state.conditional(i).mean().isApprox(expected.conditional(i).mean(), 1e-12)) << i;
            EXPECT_TRUE(
                state.conditional(i).covarianceLower().isApprox(expected.conditional(i).covarianceLower(), 1e-12)
            ) << i;
        }
    }
}

// A quarter of a box: a parent whose kernel is a box of variances v, widths w with v = w^2 / 12 on each axis, has
// four children at its center plus or minus w / 4 on each axis, each a box of half the widths and a quarter of the
// weight, and its Gaussian over the rest.
constexpr auto quarter = [](auto const & parent, Index rank, Index, auto & child) {
    Eigen::Vector2d const variances = Emrys::kernel(parent);
    Eigen::Vector2d const offset = (12 * variances.array()).sqrt().matrix() / 4;
    Eigen::Vector2d const side{rank % 2 == 0 ? -1.0 : 1.0, rank / 2 == 0 ? -1.0 : 1.0};
    Emrys::value(child) = Emrys::value(parent) + side.cwiseProduct(offset);
    Emrys::kernel(child) = variances / 4;
    Emrys::logWeight(child) = Emrys::logWeight(parent) - std::log(4.0);
};

// A range to a beacon plus the clock bias with noise of standard deviation 2 m, wide against the lattice's first
// boxes: a particle's update reads its center and not its box, so ranges far narrower than a box would judge each box
// by its center alone.
constexpr double wideVariance = 4.0;

auto
wideRange(double z, Eigen::Vector2d const & beacon)
{
    auto const range = Emrys::measurementModel(
        [beacon]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const d = (Emrys::block<Position>(inSpace, x) - beacon.cast<T>()).eval();
            return Eigen::Matrix<T, 1, 1>{Eigen::numext::sqrt(T(d.squaredNorm())) + Emrys::block<Bias>(inSpace, x)(0)};
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Bias>),
        additiveNoise(GaussianParams<Linear<1>>{Vector1::Zero(), Vector1{wideVariance}})
    );
    return observe(methods::linearized(), range, Vector1{z});
}

// Four children of every particle.
constexpr auto fourEach = [](auto const &, std::span<Index> counts) {
    std::fill(counts.begin(), counts.end(), Index{4});
};

}  // namespace

// Over a static block, propagate() draws nothing: each particle keeps its value and its Gaussian over the rest is the
// rest's block of its propagation, which is the grid filter's propagation of a cell, so over four ranges the two
// filters agree on every point's weight and Gaussian, under both covariance forms.
TEST(RbStaticBlock, MatchesTheGridFilterOnTheSamePoints)
{
    expectMatchesTheGridFilter<SharedCovariance>();
    expectMatchesTheGridFilter<PerPointCovariance>();
}

// Particles with a kernel each collapse as the cells of a grid with the same covariances about their centers, the
// weights and the kernels different at every point, with either form of kernel and either form of covariance over the
// rest. Only a full kernel's lower triangle is read.
template <typename Kernels, typename Covariance>
void
expectCollapsesAsTheGrid()
{
    auto const plain = regularGrid<State, Position>(Eigen::Vector2d{-4, -6}, Eigen::Vector2d{3, 4}, {4, 5});
    Index const n = plain.size();
    auto cellKernels = std::vector<Eigen::Matrix2d>(std::size_t(n));
    Eigen::Matrix2Xd centers(2, n);
    Eigen::ArrayXd logWeights(n);
    constexpr bool Diagonal = std::is_same_v<Kernels, DiagonalKernels>;
    Eigen::Matrix2Xd kernels(2, Diagonal ? n : 2 * n);
    for (Index i = 0; i < n; ++i)
    {
        double const correlated = Diagonal ? 0.0 : 0.3;
        Eigen::Matrix2d const kernel{{1.0 + double(i), correlated}, {correlated, 2.0 + 0.5 * double(i)}};
        cellKernels[std::size_t(i)] = kernel;
        centers.col(i) = plain.center(i);
        logWeights(i) = -0.1 * double(i);
        if constexpr (Diagonal)
        {
            kernels.col(i) = kernel.diagonal();
        }
        else
        {
            kernels.middleCols<2>(2 * i) = kernel;
            kernels(0, 2 * i + 1) = std::numeric_limits<double>::quiet_NaN();
        }
    }
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-4, -6}, Eigen::Vector2d{3, 4}, {4, 5}, cellKernels);
    auto cells = GridGaussianParams<std::remove_cvref_t<decltype(grid)>, Covariance>{grid, initialRest()};
    ASSERT_TRUE(cells.setWeights(Emrys::CategoricalParams{grid.cells(), logWeights}));
    auto const particles = Emrys::particleGaussian<Position>(
        State{},
        ParticleSet<Position, Kernels>{Position{}, centers, logWeights, kernels},
        initialRest(),
        Covariance{}
    );
    auto const expected = cells.toDensity()->collapsed();
    auto const actual = particles.toDensity()->collapsed();
    EXPECT_TRUE(actual.mean().isApprox(expected.mean(), 1e-12));
    EXPECT_TRUE(actual.covarianceLower().isApprox(expected.covarianceLower(), 1e-12))
        << actual.covarianceLower() << "\n\n"
        << expected.covarianceLower();
}

TEST(RbStaticBlock, KernelsPerParticleWidenTheCollapse)
{
    expectCollapsesAsTheGrid<DiagonalKernels, SharedCovariance>();
    expectCollapsesAsTheGrid<DiagonalKernels, PerPointCovariance>();
    expectCollapsesAsTheGrid<FullKernels, SharedCovariance>();
    expectCollapsesAsTheGrid<FullKernels, PerPointCovariance>();
}

// The receiver of the grid filter's LocalizesOnAFineGrid, with ranges of 2 m noise, on a 5 m lattice of 441 boxes, one
// kernel per particle. Pruning, and splitting each box into four whenever fewer than 100 are left, reach a 0.625 m
// lattice with under 1000 boxes alive at once, the position within 2 m, and the bias within three standard
// deviations.
TEST(RbStaticBlock, ALatticeOfBoxesRefinesWhereTheProbabilityGathers)
{
    auto rng = std::mt19937_64{3};
    auto normal = std::normal_distribution<double>{};
    double const spacing = 5;
    Index const n = 21;
    Eigen::Matrix2Xd centers(2, n * n);
    for (Index i = 0; i < n; ++i)
    {
        for (Index j = 0; j < n; ++j)
        {
            centers.col(i * n + j) = Eigen::Vector2d{-50 + spacing * double(i), -50 + spacing * double(j)};
        }
    }
    auto boxes = ParticleSet<Position, DiagonalKernels>{
        Position{},
        centers,
        Eigen::ArrayXd::Zero(n * n),
        Eigen::Matrix2Xd::Constant(2, n * n, spacing * spacing / 12)
    };
    auto filter =
        RbParticleFilter{makeModel(), Emrys::particleGaussian<Position>(State{}, std::move(boxes), initialRest())};
    static_assert(
        std::is_same_v<std::remove_cvref_t<decltype(filter.state().particles())>::KernelsType, DiagonalKernels>
    );
    auto const prune = upkeep::pruneBelow(1e-9);
    auto const split =
        Emrys::resampler(Emrys::offspring(fourEach), quarter, Emrys::writesWeights(), Emrys::writesKernels());

    auto const truth = Eigen::Vector2d{17.3, -8.6};
    double bias = 1.0;
    Index mostBoxes = 0;
    for (int k = 0; k < 60; ++k)
    {
        bias += 0.05;
        std::size_t const b = std::size_t(k) % beacons.size();
        filter.propagate(timeStep, rng);
        auto const result =
            filter.update(wideRange(rangeFrom(truth, b, bias) + std::sqrt(wideVariance) * normal(rng), beacons[b]));
        ASSERT_TRUE(result);
        ASSERT_TRUE(result->accepted);
        ASSERT_TRUE(prune(filter.state()).has_value());
        double const width = std::sqrt(12 * filter.state().particles().kernel(0)(0));
        if (filter.state().size() < 100 && width > 0.7)
        {
            ASSERT_TRUE(filter.state().resample(rng, split));
        }
        mostBoxes = std::max(mostBoxes, filter.state().size());
    }
    auto const & state = filter.state();
    EXPECT_DOUBLE_EQ(std::sqrt(12 * state.particles().kernel(0)(0)), 0.625);
    EXPECT_LT(mostBoxes, 1000);
    auto const estimate = state.toDensity()->collapsed();
    EXPECT_LT((estimate.mean().head<2>() - truth).norm(), 2.0) << estimate.mean().transpose();
    EXPECT_LT(std::abs(estimate.mean()(2) - bias), 3 * std::sqrt(estimate.covarianceLower()(2, 2)));
}
