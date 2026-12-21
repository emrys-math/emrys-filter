// ParticleSet::resample() by a resampler that resampler() builds, and the regularized resampler ([resampler-shape]):
// offspring counts laid out in the parents' order, every form of the function per child, which writes the values and,
// as declared, the weights and the kernels, one at a time or in batches; the regularized resampler's moves, by the
// shared kernel or each parent's own; a set with a kernel per particle through the operations that move particles;
// and a Rao-Blackwellized state, whose children keep their parents' Gaussians. The policies' agreement with
// Sequential is in parallel_particles.cpp.

#include <EmrysFilter/Core/Resampling.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <span>
#include <utility>
#include <vector>

using Emrys::DiagonalKernels;
using Emrys::FullKernels;
using Emrys::Linear;
using Emrys::ParticleSet;

namespace resamplers = Emrys::resamplers;

namespace
{

using Index = Eigen::Index;
using Line = ParticleSet<Linear<1>>;
using Boxes = ParticleSet<Linear<1>, DiagonalKernels>;

// Three particles at 0, 10, and 20 with weights 1, 2, and 1.
Line
makeLine()
{
    return Line{Linear<1>{}, Eigen::RowVector3d{0, 10, 20}, Eigen::Array3d{0, std::log(2.0), 0}};
}

// Two children of the first particle, none of the second, and three of the third.
constexpr auto twoNoneThree = [](auto const &, std::span<Index> counts) {
    counts[0] = 2;
    counts[1] = 0;
    counts[2] = 3;
};

// The 1-D lattice split: a parent whose kernel is a box of variance v, of width w with v = w^2 / 12, has two
// children at its center plus and minus w / 4, each a box of half the width, variance v / 4, and half the weight.
constexpr auto halve = [](auto const & parent, Index rank, Index, auto & child) {
    double const variance = Emrys::kernel(parent)(0);
    double const width = std::sqrt(12 * variance);
    Emrys::value(child)(0) = Emrys::value(parent)(0) + (rank == 0 ? -0.25 : 0.25) * width;
    Emrys::kernel(child)(0) = variance / 4;
    Emrys::logWeight(child) = Emrys::logWeight(parent) - std::log(2.0);
};

// Two children of every particle.
constexpr auto twoEach = [](auto const &, std::span<Index> counts) {
    for (auto & count : counts)
    {
        count = 2;
    }
};

// The mean and the variance of a 1-D set's mixture, each particle with its own box.
std::pair<double, double>
mixtureMoments(Boxes const & set)
{
    auto const total = set.logTotalWeight().value();
    double mean = 0;
    double second = 0;
    for (Index i = 0; i < set.size(); ++i)
    {
        double const w = std::exp(set.logWeight(i) - total);
        double const x = set.state(i)(0);
        mean += w * x;
        second += w * (x * x + set.kernel(i)(0));
    }
    return {mean, second - mean * mean};
}

}  // namespace

// The counts lay each parent's children out together, in the parents' order, as many as their sum, each a copy of
// its parent with weight one over their number; ancestors() records them.
TEST(ParticleResampling, OffspringLaysTheChildrenOutInOrder)
{
    auto set = makeLine();
    auto rng = std::mt19937_64{1};
    ASSERT_TRUE(set.resample(rng, Emrys::resampler(Emrys::offspring(twoNoneThree))));
    ASSERT_EQ(set.size(), 5);
    EXPECT_EQ(set.states(), (Eigen::RowVector<double, 5>{0, 0, 20, 20, 20}));
    EXPECT_TRUE(set.logWeights().isApprox(Eigen::Array<double, 5, 1>::Constant(-std::log(5.0)), 1e-15));
    EXPECT_EQ(set.logTotalWeight().value(), 0.0);
    EXPECT_EQ(std::vector<Index>(set.ancestors().begin(), set.ancestors().end()), (std::vector<Index>{0, 0, 2, 2, 2}));
    EXPECT_EQ(set.resampleCount(), 1);
}

// A count function reads the normalized weights, and with readsStates() the states, and may draw: here one child of
// each particle right of 5 and, drawn, either none or one of the others.
TEST(ParticleResampling, OffspringReadsTheWeightsTheStatesAndTheGenerator)
{
    auto set = makeLine();
    auto rng = std::mt19937_64{2};
    auto weightsSeen = std::vector<double>{};
    auto const byState = Emrys::offspring(
        [&](auto const & states, std::span<double const> weights, std::span<Index> counts, std::mt19937_64 & draw) {
            weightsSeen.assign(weights.begin(), weights.end());
            for (std::size_t i = 0; i < counts.size(); ++i)
            {
                counts[i] = states(0, Index(i)) > 5 ? 1 : Index(draw() % 2);
            }
        },
        Emrys::readsStates()
    );
    auto reference = std::mt19937_64{2};
    Index const first = Index(reference() % 2);
    ASSERT_TRUE(set.resample(rng, Emrys::resampler(byState)));
    EXPECT_EQ(weightsSeen, (std::vector<double>{0.25, 0.5, 0.25}));
    ASSERT_EQ(set.size(), first + 2);
    EXPECT_EQ(set.state(set.size() - 1)(0), 20.0);
    EXPECT_EQ(set.state(set.size() - 2)(0), 10.0);
}

// A function per child in each of its four forms: it reads the parent's value and normalized log-weight, the
// child's rank among its siblings and their count, and draws in the children's order.
TEST(ParticleResampling, AFunctionPerChildTakesEachForm)
{
    auto const parents = Emrys::offspring(twoNoneThree);
    auto rng = std::mt19937_64{3};

    auto shifted = makeLine();
    ASSERT_TRUE(shifted.resample(rng, Emrys::resampler(parents, [](auto const & parent, auto & child) {
                                     Emrys::value(child)(0) =
                                         Emrys::value(parent)(0) + std::exp(Emrys::logWeight(parent));
                                 })));
    EXPECT_TRUE(shifted.states().isApprox(Eigen::RowVector<double, 5>{0.25, 0.25, 20.25, 20.25, 20.25}, 1e-15));

    auto ranked = makeLine();
    ASSERT_TRUE(
        ranked.resample(rng, Emrys::resampler(parents, [](auto const & parent, Index rank, Index count, auto & child) {
                            Emrys::value(child)(0) = Emrys::value(parent)(0) + double(10 * count + rank);
                        }))
    );
    EXPECT_EQ(ranked.states(), (Eigen::RowVector<double, 5>{20, 21, 50, 51, 52}));

    auto drawn = makeLine();
    auto first = std::mt19937_64{4};
    ASSERT_TRUE(drawn.resample(first, Emrys::resampler(parents, [](auto const &, auto & child, std::mt19937_64 & draw) {
                                   Emrys::value(child)(0) = double(draw() % 1000);
                               })));
    auto second = std::mt19937_64{4};
    for (Index j = 0; j < 5; ++j)
    {
        EXPECT_EQ(drawn.state(j)(0), double(second() % 1000)) << j;
    }

    auto both = makeLine();
    auto third = std::mt19937_64{5};
    ASSERT_TRUE(both.resample(
        third,
        Emrys::resampler(parents, [](auto const &, Index rank, Index, auto & child, std::mt19937_64 & draw) {
            Emrys::value(child)(0) = double(rank) + double(draw() % 2) / 4;
        })
    ));
    auto fourth = std::mt19937_64{5};
    for (Index j = 0; j < 5; ++j)
    {
        Index const rank = j < 2 ? j : j - 2;
        EXPECT_EQ(both.state(j)(0), double(rank) + double(fourth() % 2) / 4) << j;
    }
}

// Under an ancestor resampler a function that reads ranks sees the siblings together, since the ancestors are
// sorted first, and the same resampler with no function copies the parents.
TEST(ParticleResampling, AnAncestorResamplerSortsTheSiblingsForRanks)
{
    auto set = makeLine();
    auto rng = std::mt19937_64{6};
    ASSERT_TRUE(set.resample(
        rng,
        8,
        Emrys::resampler(resamplers::multinomial(), [](auto const & parent, Index rank, Index count, auto & child) {
            Emrys::value(child)(0) = Emrys::value(parent)(0) + double(rank) / double(count);
        })
    ));
    ASSERT_EQ(set.size(), 8);
    auto const ancestors = std::vector<Index>(set.ancestors().begin(), set.ancestors().end());
    EXPECT_TRUE(std::is_sorted(ancestors.begin(), ancestors.end()));
    for (Index j = 0; j < 8; ++j)
    {
        double const base = 10.0 * double(ancestors[std::size_t(j)]);
        EXPECT_GE(set.state(j)(0), base);
        EXPECT_LT(set.state(j)(0), base + 1);
    }

    auto copies = makeLine();
    auto same = std::mt19937_64{7};
    auto plain = makeLine();
    auto again = std::mt19937_64{7};
    ASSERT_TRUE(copies.resample(same, Emrys::resampler(resamplers::systematic())));
    ASSERT_TRUE(plain.resample(again, resamplers::systematic()));
    EXPECT_EQ(copies.states(), plain.states());
    EXPECT_EQ(copies.logWeights().matrix(), plain.logWeights().matrix());
}

// Without writesWeights() every child weighs one over their number; with it, a child's weight is the function's, and
// the set's total is found again rather than taken to be one.
TEST(ParticleResampling, WritesWeightsKeepsEachParentsShare)
{
    auto set = makeLine();
    auto rng = std::mt19937_64{8};
    auto const share = [](auto const & parent, Index, Index count, auto & child) {
        Emrys::logWeight(child) = Emrys::logWeight(parent) - std::log(double(count));
    };
    ASSERT_TRUE(set.resample(rng, Emrys::resampler(Emrys::offspring(twoEach), share, Emrys::writesWeights())));
    ASSERT_EQ(set.size(), 6);
    Eigen::Array<double, 6, 1> const expected = Eigen::Array<double, 6, 1>{0.125, 0.125, 0.25, 0.25, 0.125, 0.125};
    EXPECT_TRUE(set.logWeights().exp().isApprox(expected, 1e-15));
    EXPECT_NEAR(set.logTotalWeight().value(), 0.0, 1e-15);
}

// The lattice split of a set of boxes: each parent becomes two half-width boxes about its center, and the mixture
// of the boxes keeps its mean and variance through every split. Batched, the function writes the same children.
TEST(ParticleResampling, WritesKernelsSplitsALatticeOfBoxes)
{
    double const width = 4;
    auto set = Boxes{
        Linear<1>{},
        Eigen::RowVector3d{-4, 0, 4},
        Eigen::Array3d{std::log(0.2), std::log(0.5), std::log(0.3)},
        Eigen::RowVector3d::Constant(width * width / 12)
    };
    auto const [mean, variance] = mixtureMoments(set);
    auto const split =
        Emrys::resampler(Emrys::offspring(twoEach), halve, Emrys::writesWeights(), Emrys::writesKernels());
    auto rng = std::mt19937_64{9};
    for (int round = 1; round <= 3; ++round)
    {
        ASSERT_TRUE(set.resample(rng, split));
        ASSERT_EQ(set.size(), 3 << round);
        auto const [m, v] = mixtureMoments(set);
        EXPECT_NEAR(m, mean, 1e-13) << round;
        EXPECT_NEAR(v, variance, 1e-13) << round;
        EXPECT_NEAR(set.kernel(0)(0), width * width / 12 / double(1 << (2 * round)), 1e-15);
    }
    EXPECT_NEAR(set.state(0)(0), -4 - 2 + 0.25, 1e-15);  // the leftmost box's child at each split

    auto batched = Boxes{set};
    auto unbatched = Boxes{set};
    auto const batchedSplit = Emrys::resampler(
        Emrys::offspring(twoEach),
        [](auto const & parents, std::span<Index const> ranks, std::span<Index const>, auto & children) {
            for (Index j = 0; j < parents.size(); ++j)
            {
                double const boxVariance = Emrys::kernel(parents, j)(0);
                double const w = std::sqrt(12 * boxVariance);
                Emrys::values(children)(0, j) =
                    Emrys::values(parents)(0, j) + (ranks[std::size_t(j)] == 0 ? -0.25 : 0.25) * w;
                Emrys::kernel(children, j)(0) = boxVariance / 4;
            }
            Emrys::logWeights(children) = Emrys::logWeights(parents) - std::log(2.0);
        },
        Emrys::writesWeights(),
        Emrys::writesKernels(),
        Emrys::batched(5)
    );
    ASSERT_TRUE(batched.resample(rng, batchedSplit));
    ASSERT_TRUE(unbatched.resample(rng, split));
    EXPECT_EQ(batched.states(), unbatched.states());
    EXPECT_EQ(batched.logWeights().matrix(), unbatched.logWeights().matrix());
    for (Index i = 0; i < batched.size(); ++i)
    {
        EXPECT_EQ(batched.kernel(i), unbatched.kernel(i)) << i;
    }
}

// The regularized resampler moves each child by a draw from the shared kernel, the set's Silverman bandwidth before
// the draw, so that over many particles the set's variance grows by about that bandwidth; with a kernel per particle
// each child moves by its own parent's, and a zero kernel leaves a child on its parent.
TEST(ParticleResampling, RegularizedMovesTheChildrenByTheKernel)
{
    auto rng = std::mt19937_64{10};
    auto normal = std::normal_distribution<double>{};
    Index const n = 20000;
    Eigen::RowVectorXd states(n);
    for (Index i = 0; i < n; ++i)
    {
        states(i) = normal(rng);
    }
    auto set = ParticleSet<Linear<1>>{Linear<1>{}, states, Eigen::ArrayXd::Zero(n)};
    double const bandwidth = (*set.kdeBandwidth())(0, 0);
    double const before = (*set.moments()).covarianceLower()(0, 0);
    ASSERT_TRUE(set.resample(rng, resamplers::regularized()));
    double const after = (*set.moments()).covarianceLower()(0, 0);
    EXPECT_NEAR(after, before + bandwidth, 0.05);
    EXPECT_FALSE(set.bandwidth());  // the bandwidth described the set before the draw

    Eigen::Matrix<double, 1, 4> const kernels{0, 0.04, 0, 0.04};
    auto boxes = Boxes{Linear<1>{}, Eigen::RowVector4d{0, 10, 20, 30}, Eigen::Array4d::Zero(), kernels};
    ASSERT_TRUE(boxes.resample(rng, 4000, resamplers::regularized()));
    for (Index j = 0; j < boxes.size(); ++j)
    {
        Index const parent = boxes.ancestors()[std::size_t(j)];
        double const offset = boxes.state(j)(0) - 10.0 * double(parent);
        EXPECT_EQ(boxes.kernel(j)(0), kernels(parent)) << j;
        if (kernels(parent) == 0)
        {
            EXPECT_EQ(offset, 0.0) << j;
        }
        else
        {
            EXPECT_LT(std::abs(offset), 6 * 0.2) << j;
        }
    }
}

// A full kernel per particle moves a child by its parent's covariance: over many children of one parent, their
// covariance is the parent's.
TEST(ParticleResampling, RegularizedMovesByAFullKernel)
{
    Eigen::Matrix2d const covariance{{0.5, 0.2}, {0.2, 0.3}};
    auto set = ParticleSet<Linear<2>, FullKernels>{
        Linear<2>{},
        Eigen::Vector2d{1, -1},
        Eigen::Array<double, 1, 1>{0},
        covariance
    };
    auto rng = std::mt19937_64{11};
    ASSERT_TRUE(set.resample(rng, 40000, resamplers::regularized()));
    auto const moments = *set.moments();
    EXPECT_TRUE(moments.mean().isApprox(Eigen::Vector2d{1, -1}, 0.02));
    EXPECT_TRUE(moments.covarianceLower().selfadjointView<Eigen::Lower>().toDenseMatrix().isApprox(covariance, 0.03));
    EXPECT_EQ(set.kernel(123), covariance);
}

// A kernel per particle goes with its particle through the operations that move particles: a prune, a removal by a
// predicate, an append, an insertion of a block, which pads it, and a copy.
TEST(ParticleResampling, AKernelGoesWithItsParticle)
{
    auto set = Boxes{
        Linear<1>{},
        Eigen::RowVector4d{0, 1, 2, 3},
        Eigen::Array4d{0, -50, 0, 0},
        Eigen::RowVector4d{0.1, 0.2, 0.3, 0.4}
    };
    ASSERT_TRUE(set.pruneBelow(std::log(1e-9)));
    ASSERT_EQ(set.size(), 3);
    EXPECT_EQ(set.kernel(1)(0), 0.3);
    EXPECT_EQ(set.state(1)(0), 2.0);

    set.removeIf([](double, auto const & state) {
        return state(0) == 0.0;
    });
    ASSERT_EQ(set.size(), 2);
    EXPECT_EQ(set.kernel(0)(0), 0.3);

    auto other = Boxes{Linear<1>{}, Eigen::RowVector2d{7, 8}, Eigen::Array2d::Zero(), Eigen::RowVector2d{0.7, 0.8}};
    set.append(other);
    ASSERT_EQ(set.size(), 4);
    EXPECT_EQ(set.kernel(3)(0), 0.8);

    Index const added = set.add(0.0, Eigen::Matrix<double, 1, 1>{9}, Eigen::Matrix<double, 1, 1>{0.9});
    EXPECT_EQ(set.kernel(added)(0), 0.9);
    Index const point = set.add(0.0, Eigen::Matrix<double, 1, 1>{10});
    EXPECT_EQ(set.kernel(point)(0), 0.0);  // a particle added without a kernel is a point mass

    auto const copy = set;
    for (Index i = 0; i < set.size(); ++i)
    {
        EXPECT_EQ(copy.kernel(i), set.kernel(i)) << i;
    }
}

// A Rao-Blackwellized state resampled by offspring keeps each child's Gaussian over the rest as its parent's, as a
// moved child does (He, Khedher, and Spreij 2019).
TEST(ParticleResampling, ARaoBlackwellizedChildKeepsItsParentsGaussian)
{
    struct Position : Linear<1>
    {};

    struct Velocity : Linear<1>
    {};

    using State = Emrys::Composite<Position, Velocity>;
    auto const joint =
        Emrys::GaussianParams<State>{State{}, Eigen::Vector2d{0, 1}, Eigen::Matrix2d{{1, 0.5}, {0.5, 2}}};
    auto rng = std::mt19937_64{12};
    auto state = Emrys::drawParticleGaussian<Position, Emrys::PerPointCovariance>(joint, 3, rng);
    auto const before = state;
    ASSERT_TRUE(
        state.resample(rng, Emrys::resampler(Emrys::offspring(twoNoneThree), [](auto const & parent, auto & child) {
                           Emrys::value(child)(0) = Emrys::value(parent)(0) + 0.1;
                       }))
    );
    ASSERT_EQ(state.size(), 5);
    auto const parents = std::vector<Index>{0, 0, 2, 2, 2};
    for (Index j = 0; j < 5; ++j)
    {
        Index const parent = parents[std::size_t(j)];
        EXPECT_NEAR(state.particles().state(j)(0), before.particles().state(parent)(0) + 0.1, 1e-15) << j;
        EXPECT_EQ(state.conditional(j).mean(), before.conditional(parent).mean()) << j;
        EXPECT_EQ(state.conditional(j).covarianceLower(), before.conditional(parent).covarianceLower()) << j;
    }
}
