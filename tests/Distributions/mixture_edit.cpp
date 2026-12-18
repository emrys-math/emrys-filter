// MixtureEdit, from MixtureParams::edit() (Distributions/Mixture.h): merges and splits made with every
// index fixed until the edit commits, the absorbed components removed together in order, splits that
// fill absorbed slots before appending, the lineage kept through them as through merge() and split()
// ([smoothing]), the capacity they need, and the checks of misuse [view-stamp]. The evidence for
// [mixture-entries]'s edit.

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using Emrys::Capacity;
using Emrys::GaussianMixtureParams;
using Emrys::Linear;

namespace
{

constexpr double inf = std::numeric_limits<double>::infinity();

using Mixture2 = GaussianMixtureParams<Linear<2>>;
using Moments2 = Emrys::Moments<Linear<2>>;

// A mixture of unit Gaussians whose means are their positions, (i, i), with the weights given.
Mixture2
makeWeighted(std::vector<double> const & weights)
{
    auto mixture = Mixture2{};
    for (std::size_t i = 0; i < weights.size(); ++i)
    {
        mixture.add(std::log(weights[i]), Eigen::Vector2d::Constant(double(i)), Eigen::Matrix2d::Identity());
    }
    return mixture;
}

// A child of the given relative weight with mean (x, -x), which no component of makeWeighted() has.
std::pair<double, Moments2>
child(double weight, double x)
{
    return {std::log(weight), Moments2{Eigen::Vector2d{x, -x}, Eigen::Matrix2d::Identity()}};
}

// A copy of the slots a split returns, which stay valid only until the edit's next call.
std::vector<Eigen::Index>
slotsOf(std::span<Eigen::Index const> slots)
{
    return {slots.begin(), slots.end()};
}

// Merges under an edit keep every index: the absorbed components stay in their slots with zero
// weight, the mixture's total weight and size stay as they were until the commit, and the merged
// components are the moment-matched pairs that merged() gives, with the summed weights. The
// commit removes the absorbed slots and keeps the order of the rest.
TEST(MixtureEdit, MergesKeepEveryIndexUntilTheCommit)
{
    auto mixture = makeWeighted({1.0, 2.0, 3.0, 4.0, 5.0});
    double const total = mixture.logTotalWeight().value();
    auto const first = mixture.merged(0, 1);
    auto const second = mixture.merged(2, 4);
    {
        auto edit = mixture.edit();
        edit.merge(0, 1);
        edit.merge(2, 4);
        EXPECT_EQ(edit.size(), 5);
        EXPECT_EQ(mixture.size(), 5);
        EXPECT_FALSE(edit.absorbed(0));
        EXPECT_TRUE(edit.absorbed(1));
        EXPECT_TRUE(edit.absorbed(4));
        EXPECT_EQ(edit[3].component.mean(), Eigen::Vector2d::Constant(3.0));
        EXPECT_EQ(edit[0].component.mean(), first.mean());
        EXPECT_EQ(edit[2].component.mean(), second.mean());
        EXPECT_EQ(mixture[1].logWeight, -inf);
        EXPECT_NEAR(mixture.logTotalWeight().value(), total, 1e-12);
    }
    ASSERT_EQ(mixture.size(), 3);
    EXPECT_NEAR(mixture[0].logWeight, std::log(3.0), 1e-12);
    EXPECT_EQ(mixture[0].component.mean(), first.mean());
    EXPECT_EQ(mixture[0].component.covarianceLower(), first.covarianceLower());
    EXPECT_NEAR(mixture[1].logWeight, std::log(8.0), 1e-12);
    EXPECT_EQ(mixture[1].component.mean(), second.mean());
    EXPECT_NEAR(mixture[2].logWeight, std::log(4.0), 1e-12);
    EXPECT_EQ(mixture[2].component.mean(), Eigen::Vector2d::Constant(3.0));
    EXPECT_NEAR(mixture.logTotalWeight().value(), total, 1e-12);
}

// merge() with moments and with a component installs what it is given, as MixtureParams::merge()
// does, with the summed weight; merged() on the edit is the mixture's.
TEST(MixtureEdit, MergesWithGivenMomentsOrComponent)
{
    auto mixture = makeWeighted({1.0, 3.0, 5.0, 7.0});
    auto const moments = Moments2{Eigen::Vector2d{7.0, 8.0}, Eigen::Matrix2d::Identity()};
    auto const component = Emrys::GaussianParams<Linear<2>>{Eigen::Vector2d{-1.0, 2.0}, Eigen::Matrix2d::Identity()};
    {
        auto edit = mixture.edit();
        EXPECT_EQ(edit.merged(2, 3).mean(), mixture.merged(2, 3).mean());
        edit.merge(0, 1, moments);
        edit.merge(3, 2, component);
    }
    ASSERT_EQ(mixture.size(), 2);
    EXPECT_NEAR(mixture[0].logWeight, std::log(4.0), 1e-12);
    EXPECT_EQ(mixture[0].component.mean(), moments.mean());
    EXPECT_NEAR(mixture[1].logWeight, std::log(12.0), 1e-12);
    EXPECT_EQ(mixture[1].component.mean(), component.mean());
}

// A split fills the slots that merges freed before appending: with slots 1 and 3 absorbed, three
// children of component 0 go to slots 1, 3, and 0, the top of the stack of free slots, in the order
// of the children, and the mixture keeps its four slots. The children share the parent's weight 3
// (the merge of weights 1 and 2) in proportion 1 : 2 : 3, and the span names their slots.
TEST(MixtureEdit, SplitsFillFreedSlotsBeforeAppending)
{
    auto mixture = makeWeighted({1.0, 2.0, 3.0, 4.0});
    auto const children = std::array{child(1.0, 10.0), child(2.0, 20.0), child(3.0, 30.0)};
    {
        auto edit = mixture.edit();
        edit.merge(0, 1);
        edit.merge(2, 3);
        auto const slots = edit.split(0, children);
        ASSERT_EQ(slots.size(), 3U);
        EXPECT_EQ(slots[0], 1);
        EXPECT_EQ(slots[1], 3);
        EXPECT_EQ(slots[2], 0);
        EXPECT_EQ(edit.size(), 4);
        for (std::size_t n = 0; n < 3; ++n)
        {
            EXPECT_FALSE(edit.absorbed(slots[n]));
            EXPECT_EQ(edit[slots[n]].component.mean(), children[n].second.mean());
            EXPECT_NEAR(edit[slots[n]].logWeight, std::log(0.5 * double(n + 1)), 1e-12);
        }
    }
    ASSERT_EQ(mixture.size(), 4);
    EXPECT_EQ(mixture[0].component.mean(), children[2].second.mean());
    EXPECT_EQ(mixture[1].component.mean(), children[0].second.mean());
    EXPECT_NEAR(mixture[2].logWeight, std::log(7.0), 1e-12);
    EXPECT_EQ(mixture[3].component.mean(), children[1].second.mean());
    EXPECT_NEAR(mixture.logTotalWeight().value(), std::log(10.0), 1e-12);
}

// With no slot free, a split appends: three children of component 0 of two go to slot 0 and two
// appended slots, 2 and 3, and a later merge may absorb a child.
TEST(MixtureEdit, SplitsAppendWhenNoSlotIsFree)
{
    auto mixture = makeWeighted({4.0, 1.0});
    auto const children = std::array{child(1.0, 10.0), child(1.0, 20.0), child(2.0, 30.0)};
    {
        auto edit = mixture.edit();
        auto const slots = edit.split(0, children);
        ASSERT_EQ(slots.size(), 3U);
        EXPECT_EQ(slots[0], 0);
        EXPECT_EQ(slots[1], 2);
        EXPECT_EQ(slots[2], 3);
        EXPECT_EQ(edit.size(), 4);
        EXPECT_NEAR(edit[3].logWeight, std::log(2.0), 1e-12);
        edit.merge(1, 2);
        EXPECT_TRUE(edit.absorbed(2));
    }
    ASSERT_EQ(mixture.size(), 3);
    EXPECT_EQ(mixture[0].component.mean(), children[0].second.mean());
    EXPECT_NEAR(mixture[1].logWeight, std::log(2.0), 1e-12);
    EXPECT_EQ(mixture[2].component.mean(), children[2].second.mean());
}

// A split's span stays on the stack until the next call: a split right after it, of one of its
// children, takes the next free slots, and a merge after it frees its slot as before.
TEST(MixtureEdit, SplitsInARowTakeTheirOwnSlots)
{
    auto mixture = makeWeighted({1.0, 1.0, 1.0, 1.0});
    auto const pair = std::array{child(1.0, 10.0), child(1.0, 20.0)};
    {
        auto edit = mixture.edit();
        edit.merge(0, 1);
        edit.merge(2, 3);
        auto const firstSlots = slotsOf(edit.split(0, pair));
        EXPECT_EQ(firstSlots, (std::vector<Eigen::Index>{3, 0}));
        auto const secondSlots = slotsOf(edit.split(3, pair));
        EXPECT_EQ(secondSlots, (std::vector<Eigen::Index>{1, 3}));
        EXPECT_EQ(edit.size(), 4);
    }
    EXPECT_EQ(mixture.size(), 4);
    EXPECT_NEAR(mixture.logTotalWeight().value(), std::log(4.0), 1e-12);
}

// The lineage follows an edit as it follows merge() and split(): with weights 1, 2, and 3, merging
// 1 and 2 gives shares 0.4 and 0.6; splitting 0 in halves gives both children 0's row, one in 2's
// freed slot and one in 0's; and merging the child in slot 2, of weight 0.5, with slot 1, of weight
// 5, gives shares of 1/11, 4/11, and 6/11, as StartsAndFollowsAddSplitAndMerge in gaussian_mixture.cpp
// finds through the mixture's own calls. The commit takes the rows with their components.
TEST(MixtureEdit, KeepsTheLineage)
{
    auto mixture = makeWeighted({1.0, 2.0, 3.0});
    mixture.startLineage();
    auto const & lineage = mixture.lineage();
    auto const halves = std::array{child(1.0, 10.0), child(1.0, 20.0)};
    {
        auto edit = mixture.edit();
        edit.merge(1, 2);
        EXPECT_NEAR(std::exp(lineage.logShare(1, 1)), 0.4, 1e-15);
        EXPECT_NEAR(std::exp(lineage.logShare(1, 2)), 0.6, 1e-15);
        auto const slots = slotsOf(edit.split(0, halves));
        ASSERT_EQ(slots, (std::vector<Eigen::Index>{2, 0}));
        for (Eigen::Index const slot : slots)
        {
            EXPECT_EQ(lineage.logShare(slot, 0), 0.0);
            EXPECT_EQ(lineage.logShare(slot, 1), -inf);
            EXPECT_EQ(lineage.logShare(slot, 2), -inf);
        }
        edit.merge(2, 1);
    }
    ASSERT_EQ(mixture.size(), 2);
    ASSERT_EQ(lineage.size(), 2);
    EXPECT_EQ(mixture[0].component.mean(), halves[1].second.mean());
    EXPECT_EQ(lineage.logShare(0, 0), 0.0);
    EXPECT_NEAR(std::exp(lineage.logShare(1, 0)), 1.0 / 11, 1e-15);
    EXPECT_NEAR(std::exp(lineage.logShare(1, 1)), 4.0 / 11, 1e-15);
    EXPECT_NEAR(std::exp(lineage.logShare(1, 2)), 6.0 / 11, 1e-15);
}

// A split appended under an edit gives each appended child the parent's row too.
TEST(MixtureEdit, AppendedChildrenTakeTheParentsRow)
{
    auto mixture = makeWeighted({1.0, 1.0});
    mixture.startLineage();
    auto const children = std::array{child(1.0, 10.0), child(1.0, 20.0), child(1.0, 30.0)};
    {
        auto edit = mixture.edit();
        edit.split(1, children);
    }
    ASSERT_EQ(mixture.lineage().size(), 4);
    for (Eigen::Index i = 1; i < 4; ++i)
    {
        EXPECT_EQ(mixture.lineage().logShare(i, 0), -inf);
        EXPECT_EQ(mixture.lineage().logShare(i, 1), 0.0);
    }
}

// A full mixture with a capacity of three merges to make room and splits into the freed slot,
// without going past its capacity.
TEST(MixtureEdit, MergesMakeRoomForASplitWithinTheCapacity)
{
    auto mixture = Mixture2{Capacity{3}};
    for (int i = 0; i < 3; ++i)
    {
        mixture.add(0.0, Eigen::Vector2d::Constant(double(i)), Eigen::Matrix2d::Identity());
    }
    auto const pair = std::array{child(1.0, 10.0), child(1.0, 20.0)};
    {
        auto edit = mixture.edit();
        edit.merge(0, 1);
        edit.split(2, pair);
        EXPECT_EQ(edit.size(), 3);
    }
    EXPECT_EQ(mixture.size(), 3);
    EXPECT_EQ(mixture.capacity(), 3);
}

// commit() may come before the end of the scope; the mixture is then itself again, and a second
// commit() and the destructor do nothing. An edit with no merge or split changes nothing.
TEST(MixtureEdit, CommitsEarlyAndOnce)
{
    auto mixture = makeWeighted({1.0, 2.0, 3.0});
    {
        auto const edit = mixture.edit();
    }
    EXPECT_EQ(mixture.size(), 3);
    {
        auto edit = mixture.edit();
        edit.merge(2, 0);
        edit.commit();
        EXPECT_EQ(mixture.size(), 2);
        mixture.scaleWeights(1.0);
        edit.commit();
    }
    ASSERT_EQ(mixture.size(), 2);
    EXPECT_NEAR(mixture[1].logWeight, std::log(4.0) + 1.0, 1e-12);
}

// The mixture is a valid distribution while the edit is open, so its density may be read: its
// moments are those of the mixture before the merge, which moment matching keeps.
TEST(MixtureEdit, MixtureStaysADistributionWhileOpen)
{
    auto mixture = makeWeighted({1.0, 2.0, 3.0});
    auto const before = mixture.toDensity().value().moments();
    auto edit = mixture.edit();
    edit.merge(0, 2);
    auto const during = mixture.toDensity().value().moments();
    EXPECT_LT((during.mean() - before.mean()).norm(), 1e-12);
    EXPECT_LT((during.covarianceLower() - before.covarianceLower()).norm(), 1e-12);
    edit.merge(0, 1);
}

// An edit of a mixture of square-root Gaussians merges and splits as one of covariance Gaussians:
// the same weights, means, and covariances, with children given as components of each form.
TEST(MixtureEdit, EditsSquareRootComponents)
{
    auto covariance = makeWeighted({1.0, 2.0, 3.0});
    auto squareRoot = Emrys::MixtureParams<Emrys::SqrtGaussian<Linear<2>>>{Linear<2>{}};
    for (auto const & entry : covariance)
    {
        squareRoot.add(entry.logWeight, Emrys::toSqrt(entry.component).value());
    }
    auto const gaussianPair = std::array{
        std::pair{std::log(1.0), Emrys::GaussianParams<Linear<2>>{child(1.0, 10.0).second}},
        std::pair{std::log(3.0), Emrys::GaussianParams<Linear<2>>{child(1.0, 20.0).second}}
    };
    auto const sqrtPair = std::array{
        std::pair{gaussianPair[0].first, Emrys::toSqrt(gaussianPair[0].second).value()},
        std::pair{gaussianPair[1].first, Emrys::toSqrt(gaussianPair[1].second).value()}
    };
    {
        auto edit = covariance.edit();
        edit.merge(0, 1);
        edit.split(2, gaussianPair);
    }
    {
        auto edit = squareRoot.edit();
        edit.merge(0, 1);
        edit.split(2, sqrtPair);
    }
    ASSERT_EQ(squareRoot.size(), covariance.size());
    for (Eigen::Index i = 0; i < covariance.size(); ++i)
    {
        EXPECT_NEAR(squareRoot[i].logWeight, covariance[i].logWeight, 1e-12);
        EXPECT_LT((squareRoot[i].component.mean() - covariance[i].component.mean()).norm(), 1e-12);
        Eigen::Matrix2d const expected = covariance[i].component.covarianceLower().selfadjointView<Eigen::Lower>();
        EXPECT_LT((squareRoot[i].component.covariance().value() - expected).norm(), 1e-12);
    }
}

/// Whether \a M, with its value category, can make an edit.
template <typename M>
concept MakesEdit = requires(M && m) { std::forward<M>(m).edit(); };

// An edit of a temporary mixture would dangle, and an edit of a const one would change it, so
// neither compiles.
TEST(MixtureEdit, NoEditOfATemporaryOrAConstMixture)
{
    static_assert(MakesEdit<Mixture2 &>);
    static_assert(!MakesEdit<Mixture2 const &>);
    static_assert(!MakesEdit<Mixture2>);
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)

// Reading, merging, or splitting an absorbed component dies.
TEST(MixtureEditDeathTest, AbsorbedComponents)
{
    auto mixture = makeWeighted({1.0, 2.0, 3.0});
    auto edit = mixture.edit();
    edit.merge(0, 1);
    std::string const message = "absorbed by this edit";
    EXPECT_DEATH(std::ignore = edit[1], message);
    EXPECT_DEATH(edit.merge(1, 2), message);
    EXPECT_DEATH(edit.merge(2, 1), message);
    EXPECT_DEATH(std::ignore = edit.merged(1, 2), message);
    auto const pair = std::array{child(1.0, 10.0), child(1.0, 20.0)};
    EXPECT_DEATH(std::ignore = edit.split(1, pair), message);
}

// Changing the mixture other than through its open edit dies at the edit's next call, as does a
// second edit opened while the first is, and any call after the commit.
TEST(MixtureEditDeathTest, ChangesOutsideTheEdit)
{
    auto mixture = makeWeighted({1.0, 2.0, 3.0});
    std::string const changed = "changed other than through its open edit";
    EXPECT_DEATH(
        {
            auto edit = mixture.edit();
            mixture.scaleWeights(1.0);
            edit.merge(0, 1);
        },
        changed
    );
    EXPECT_DEATH(
        {
            auto edit = mixture.edit();
            auto second = mixture.edit();
            edit.merge(0, 1);
        },
        changed
    );
    EXPECT_DEATH(
        {
            auto edit = mixture.edit();
            edit.commit();
            std::ignore = edit.size();
        },
        "the edit has committed"
    );
}

#endif

}  // namespace
