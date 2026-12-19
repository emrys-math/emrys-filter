// The Gaussian mixture smoother ([smoothing]): MixtureFilter::propagateJoint() records each
// component's joint, the weights, and the lineage, and starts the lineage over; Keep gives each
// branch its prior's lineage and a merge sums the shares by weight. The smoother over a
// GaussianMixtureHistory is the Kalman smoother per component under Collapse, matches the exact
// Gaussian-sum smoother enumerated branch by branch under Keep, follows the normalized shares of
// Rahmathullah, Svensson, and Svensson (2014), eq. (15), through a merge, agrees between fixed-lag
// and fixed-interval, and refuses a record whose lineage doesn't follow the one before. Headers:
// Smoothers/GaussianMixtureHistory.h, Filters/MixtureFilter.h, Distributions/Mixture.h. The lineage of the mixture
// itself is in Distributions/gaussian_mixture.cpp, the allocation case in allocation_mixtures.cpp,
// and the parallel case in parallel_mixtures.cpp.

#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Smoothers/GaussianHistory.h>
#include <EmrysFilter/Smoothers/GaussianMixtureHistory.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <memory_resource>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::additiveNoise;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::Gaussian;
using Emrys::GaussianHistory;
using Emrys::GaussianMixtureFilter;
using Emrys::GaussianMixtureHistory;
using Emrys::GaussianMixtureParams;
using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Lag;
using Emrys::Linear;
using Emrys::ScalarOf;

namespace reductions = Emrys::reductions;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

using State = Composite<Position, Velocity>;

using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

constexpr double accelDensity = 0.1;
constexpr double timeStep = 1.0;
double const logZero = -std::numeric_limits<double>::infinity();

auto
makeModel()
{
    return ConstantVelocity<Position, Velocity>{accelDensity};
}

Matrix4
initialCov()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 4.0, 4.0, 1.0, 1.0;
    cov(0, 2) = cov(2, 0) = 1.2;
    return cov;
}

// Two components for where the target starts, weights 0.6 and 0.4.
GaussianMixtureParams<State>
makePrior()
{
    auto prior = GaussianMixtureParams<State>{State{}};
    prior.add(std::log(0.6), Vector4{0.0, 0.0, 1.0, 0.5}, initialCov());
    prior.add(std::log(0.4), Vector4{3.0, -2.0, 0.5, 1.0}, initialCov());
    return prior;
}

Eigen::Matrix2d const R{{1.0, 0.2}, {0.2, 0.8}};

// A position fix, z = p + v, with noise \a noise, a Gaussian or a mixture.
template <typename Noise>
auto
makeFix(Eigen::Vector2d const & z, Noise noise)
{
    return observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
            additiveNoise(std::move(noise))
        ),
        z
    );
}

auto
makeFix(Eigen::Vector2d const & z)
{
    return makeFix(z, GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), R});
}

// The noise components of a fix that is an outlier one time in five: weights, offsets, and covariances.
std::array<double, 2> const noiseWeights{0.8, 0.2};

std::array<Eigen::Vector2d, 2> const noiseOffsets{Eigen::Vector2d::Zero(), Eigen::Vector2d{1.5, -1.0}};
std::array<Eigen::Matrix2d, 2> const noiseCovs{R, 25 * R};

GaussianMixtureParams<Linear<2>>
mixtureNoise()
{
    auto noise = GaussianMixtureParams<Linear<2>>{2};
    for (std::size_t s = 0; s < 2; ++s)
    {
        noise.add(std::log(noiseWeights[s]), noiseOffsets[s], noiseCovs[s]);
    }
    return noise;
}

// The fix under noise component s alone.
auto
makeBranchFix(Eigen::Vector2d const & z, std::size_t s)
{
    return makeFix(z, GaussianParams<Linear<2>>{noiseOffsets[s], noiseCovs[s]});
}

// A target turning slowly, seen at step k.
Eigen::Vector2d
fixAt(int k)
{
    return Eigen::Vector2d{1.0, 0.5} * k + 0.8 * Eigen::Vector2d{std::cos(0.7 * k), std::sin(1.3 * k)};
}

// The normalized weights of \a mixture.
std::vector<double>
normalizedWeights(GaussianMixtureParams<State> const & mixture)
{
    double const logTotal = mixture.logTotalWeight().value();
    auto weights = std::vector<double>{};
    for (auto const & entry : mixture)
    {
        weights.push_back(std::exp(entry.logWeight - logTotal));
    }
    return weights;
}

// A weighted Gaussian, and the moments of several by plain moment matching.
struct Weighted
{
    double weight;
    Vector4 mean;
    Matrix4 cov;
};

Weighted
momentMatch(std::vector<Weighted> const & parts)
{
    auto result = Weighted{0.0, Vector4::Zero(), Matrix4::Zero()};
    for (Weighted const & part : parts)
    {
        result.weight += part.weight;
        result.mean += part.weight * part.mean;
    }
    result.mean /= result.weight;
    for (Weighted const & part : parts)
    {
        Vector4 const d = part.mean - result.mean;
        result.cov += part.weight * (part.cov + d * d.transpose());
    }
    result.cov /= result.weight;
    return result;
}

}  // namespace

// A history with no steps has nothing to smooth.
TEST(MixtureSmoothing, AnEmptyHistoryHasNothingToSmooth)
{
    auto history = GaussianMixtureHistory<State>{};
    auto latest = GaussianMixtureParams<State>{State{}};
    latest.add(0.0, Vector4::Zero(), Matrix4::Identity());
    history.smooth(latest);
    EXPECT_TRUE(history.empty());
}

// propagateJoint() records the weights and, for each component, the KalmanFilter's joint, moves each
// component as the KalmanFilter does, and records the lineage the state had (none, before the first
// mark) before starting it over with each component its own parent.
TEST(MixtureSmoothing, PropagateJointRecordsEachComponentAndStartsTheLineage)
{
    auto filter = GaussianMixtureFilter{makeModel(), makePrior()};
    auto const prior = filter.state();
    auto const joint = filter.propagateJoint(timeStep);

    ASSERT_EQ(joint.joints.size(), 2u);
    ASSERT_EQ(joint.logWeights.size(), 2u);
    EXPECT_EQ(joint.lineage.count(), 0);
    EXPECT_EQ(joint.lineage.size(), 0);
    for (std::size_t n = 0; n < 2; ++n)
    {
        auto const & before = prior[Eigen::Index(n)];
        EXPECT_EQ(joint.logWeights[n], before.logWeight);
        auto single = KalmanFilter{makeModel(), before.component};
        auto const expected = single.propagateJoint(timeStep);
        EXPECT_EQ(joint.joints[n].filtered.mean(), expected.filtered.mean());
        EXPECT_EQ(joint.joints[n].propagated.mean(), expected.propagated.mean());
        EXPECT_EQ(joint.joints[n].propagated.covarianceLower(), expected.propagated.covarianceLower());
        EXPECT_EQ(joint.joints[n].cross, expected.cross);
        EXPECT_EQ(filter.state()[Eigen::Index(n)].component.mean(), single.state().mean());
    }

    auto const & lineage = filter.state().lineage();
    EXPECT_EQ(lineage.count(), 1);
    ASSERT_EQ(lineage.parentCount(), 2);
    ASSERT_EQ(lineage.size(), 2);
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        for (Eigen::Index n = 0; n < 2; ++n)
        {
            EXPECT_EQ(lineage.logShare(i, n), i == n ? 0.0 : logZero);
        }
    }
}

// Keep gives each prior's two branches its lineage, so after one update the four components come
// from parents 0, 0, 1, 1; merging branches 1 and 2 by hand gives the merge each parent's share of
// its weight, and the next propagateJoint() records that lineage.
TEST(MixtureSmoothing, KeepAndMergeCarryTheLineage)
{
    auto filter = GaussianMixtureFilter{makeModel(), makePrior()};
    static_cast<void>(filter.propagateJoint(timeStep));
    EXPECT_TRUE(filter.update(makeFix(fixAt(1), mixtureNoise()), reductions::keep()));
    auto const & state = filter.state();
    ASSERT_EQ(state.size(), 4);
    for (Eigen::Index i = 0; i < 4; ++i)
    {
        EXPECT_EQ(state.lineage().logShare(i, 0), i < 2 ? 0.0 : logZero) << "component " << i;
        EXPECT_EQ(state.lineage().logShare(i, 1), i < 2 ? logZero : 0.0) << "component " << i;
    }

    double const w1 = std::exp(state[1].logWeight);
    double const w2 = std::exp(state[2].logWeight);
    static_cast<void>(filter.state().merge(1, 2));
    ASSERT_EQ(state.size(), 3);
    EXPECT_NEAR(std::exp(state.lineage().logShare(1, 0)), w1 / (w1 + w2), 1e-14);
    EXPECT_NEAR(std::exp(state.lineage().logShare(1, 1)), w2 / (w1 + w2), 1e-14);
    // The last branch moved into the merged one's place, with its row.
    EXPECT_EQ(state.lineage().logShare(2, 0), logZero);
    EXPECT_EQ(state.lineage().logShare(2, 1), 0.0);

    auto const joint = filter.propagateJoint(timeStep);
    EXPECT_EQ(joint.lineage.count(), 1);
    ASSERT_EQ(joint.lineage.size(), 3);
    EXPECT_NEAR(std::exp(joint.lineage.logShare(1, 0)), w1 / (w1 + w2), 1e-14);
    EXPECT_EQ(filter.state().lineage().count(), 2);
    EXPECT_EQ(filter.state().lineage().parentCount(), 3);
}

// Under Collapse each component keeps one parent, so the mixture smoother is a Kalman smoother per
// component, run here by a KalmanFilter and GaussianHistory from each prior component, and every
// step's smoothed weights are the final posterior's. The same arithmetic in another order, so the
// tolerance is rounding.
TEST(MixtureSmoothing, CollapseIsTheKalmanSmootherPerComponent)
{
    constexpr int steps = 6;
    auto filter = GaussianMixtureFilter{makeModel(), makePrior()};
    auto history = GaussianMixtureHistory<State>{};
    auto singles = std::vector<KalmanFilter<Gaussian<State>, decltype(makeModel())>>{};
    auto singleHistories = std::vector<GaussianHistory<State>>(2);
    for (auto const & entry : filter.state())
    {
        singles.emplace_back(makeModel(), entry.component);
    }
    for (int k = 1; k <= steps; ++k)
    {
        history.push(filter.propagateJoint(timeStep));
        EXPECT_TRUE(filter.update(makeFix(fixAt(k)), reductions::collapse()));
        for (std::size_t n = 0; n < 2; ++n)
        {
            singleHistories[n].push(singles[n].propagateJoint(timeStep));
            EXPECT_TRUE(singles[n].update(makeFix(fixAt(k))));
        }
    }
    history.smooth(filter.state());
    for (std::size_t n = 0; n < 2; ++n)
    {
        singleHistories[n].smooth(singles[n].state());
    }

    auto const latestWeights = normalizedWeights(filter.state());
    ASSERT_EQ(history.size(), steps);
    auto single =
        std::array<GaussianHistory<State>::const_iterator, 2>{singleHistories[0].begin(), singleHistories[1].begin()};
    for (auto const & step : history)
    {
        auto const weights = normalizedWeights(step.smoothed);
        ASSERT_EQ(weights.size(), 2u);
        for (std::size_t n = 0; n < 2; ++n)
        {
            auto const & smoothed = step.smoothed[Eigen::Index(n)].component;
            EXPECT_NEAR(weights[n], latestWeights[n], 1e-12);
            EXPECT_LT((smoothed.mean() - single[n]->smoothed.mean()).norm(), 1e-10);
            EXPECT_LT((smoothed.covarianceLower() - single[n]->smoothed.covarianceLower()).norm(), 1e-10);
            ++single[n];
        }
    }
}

// Under Keep with mixture noise and no merging, the smoothed component n at step k has the weight
// and moments of every exact branch through it: each sequence of a prior component and noise
// components, filtered and smoothed by its own KalmanFilter and GaussianHistory, weighted by its
// prior weight, noise weights, and likelihoods. Keep orders component i's branches i * 2 + s, so
// branch (i, s_0, ..., s_{T-1}) passes through component i * 2^k + (s_0 ... s_{k-1} in binary) at
// step k. The tolerance allows for summing 16 branches' moments by hand.
TEST(MixtureSmoothing, KeepMatchesTheExactSmootherBranchByBranch)
{
    constexpr int steps = 3;
    auto filter = GaussianMixtureFilter{makeModel(), makePrior()};
    auto history = GaussianMixtureHistory<State>{};
    for (int k = 1; k <= steps; ++k)
    {
        history.push(filter.propagateJoint(timeStep));
        EXPECT_TRUE(filter.update(makeFix(fixAt(k), mixtureNoise()), reductions::keep()));
    }
    history.smooth(filter.state());
    ASSERT_EQ(filter.state().size(), 2 << steps);

    struct Branch
    {
        double logWeight;
        int index;                                // the component the branch ends in
        std::vector<GaussianParams<State>> path;  // its smoothed Gaussian at each recorded step
    };

    auto branches = std::vector<Branch>{};
    auto const prior = makePrior();
    for (int i = 0; i < 2; ++i)
    {
        for (int sequence = 0; sequence < (1 << steps); ++sequence)
        {
            auto const & start = prior[i];
            auto single = KalmanFilter{makeModel(), start.component};
            auto singleHistory = GaussianHistory<State>{};
            double logWeight = start.logWeight;
            for (int k = 1; k <= steps; ++k)
            {
                std::size_t const s = std::size_t((sequence >> (steps - k)) & 1);
                singleHistory.push(single.propagateJoint(timeStep));
                auto const update = single.update(makeBranchFix(fixAt(k), s));
                ASSERT_TRUE(update);
                logWeight += std::log(noiseWeights[s]) + update->logLikelihood();
            }
            singleHistory.smooth(single.state());
            auto branch = Branch{logWeight, i * (1 << steps) + sequence, {}};
            for (auto const & step : singleHistory)
            {
                branch.path.push_back(step.smoothed);
            }
            branches.push_back(std::move(branch));
        }
    }
    double maxLogWeight = logZero;
    for (Branch const & branch : branches)
    {
        maxLogWeight = std::max(maxLogWeight, branch.logWeight);
    }
    double total = 0;
    for (Branch const & branch : branches)
    {
        total += std::exp(branch.logWeight - maxLogWeight);
    }

    int k = 0;
    for (auto const & step : history)
    {
        int const shift = steps - k;
        auto const weights = normalizedWeights(step.smoothed);
        ASSERT_EQ(step.smoothed.size(), 2 << k);
        for (Eigen::Index n = 0; n < step.smoothed.size(); ++n)
        {
            auto through = std::vector<Weighted>{};
            for (Branch const & branch : branches)
            {
                if ((branch.index >> shift) == n)
                {
                    auto const & g = branch.path[std::size_t(k)];
                    through.push_back(
                        {std::exp(branch.logWeight - maxLogWeight) / total, g.mean(), g.covarianceLower()}
                    );
                }
            }
            Weighted const exact = momentMatch(through);
            auto const & smoothed = step.smoothed[n].component;
            EXPECT_NEAR(weights[std::size_t(n)], exact.weight, 1e-12) << "step " << k << ", component " << n;
            EXPECT_LT((smoothed.mean() - exact.mean).norm(), 1e-9) << "step " << k << ", component " << n;
            EXPECT_LT((smoothed.covarianceLower() - exact.cov).norm(), 1e-9) << "step " << k << ", component " << n;
        }
        ++k;
    }
}

// Through a merge, each pair's weight is the smoothed child's times its normalized share from the
// parent, eq. (15) of Rahmathullah, Svensson, and Svensson (2014), and the pairs that share a parent
// are moment-matched: one step from two components, updated under Keep into four, of which branches
// 1 (parent 0) and 2 (parent 1) are merged by hand. The expected values are that transcription, with
// smoothStep() for each pair, which the Kalman smoother's tests cover. Their eq. (16) as printed,
// without the division by the merged weight, would weight the merge's pairs by w1 and w2 rather
// than by its smoothed weight times w1/(w1 + w2) and w2/(w1 + w2), and the parents' weights would
// not sum to one.
TEST(MixtureSmoothing, MergedComponentsSplitByTheirShares)
{
    auto filter = GaussianMixtureFilter{makeModel(), makePrior()};
    auto history = GaussianMixtureHistory<State>{};
    history.push(filter.propagateJoint(timeStep));
    EXPECT_TRUE(filter.update(makeFix(fixAt(1), mixtureNoise()), reductions::keep()));
    auto & state = filter.state();
    static_cast<void>(state.normalize());
    double const w1 = std::exp(state[1].logWeight);
    double const w2 = std::exp(state[2].logWeight);
    static_cast<void>(state.merge(1, 2));
    history.smooth(filter.state());

    // Children: 0 from parent 0; 1, the merge, from both; 2, the last branch moved into place, from 1.
    auto const & joint = history.front().joint;
    auto const child = [&](Eigen::Index p) -> auto const & {
        return filter.state()[p];
    };
    double const a = w1 / (w1 + w2);

    struct Pair
    {
        Eigen::Index child;
        Eigen::Index parent;
        double share;
    };

    auto const pairs = std::array<Pair, 4>{{{0, 0, 1.0}, {1, 0, a}, {1, 1, 1 - a}, {2, 1, 1.0}}};
    auto groups = std::array<std::vector<Weighted>, 2>{};
    for (Pair const & pair : pairs)
    {
        auto const g = Emrys::smoothStep(joint.joints[std::size_t(pair.parent)], child(pair.child).component);
        groups[std::size_t(pair.parent)].push_back(
            {std::exp(child(pair.child).logWeight) * pair.share, g.mean(), g.covarianceLower()}
        );
    }
    auto const weights = normalizedWeights(history.front().smoothed);
    ASSERT_EQ(weights.size(), 2u);
    for (std::size_t n = 0; n < 2; ++n)
    {
        Weighted const expected = momentMatch(groups[n]);
        auto const & smoothed = history.front().smoothed[Eigen::Index(n)].component;
        EXPECT_NEAR(weights[n], expected.weight, 1e-12) << "parent " << n;
        EXPECT_LT((smoothed.mean() - expected.mean).norm(), 1e-12) << "parent " << n;
        EXPECT_LT((smoothed.covarianceLower() - expected.cov).norm(), 1e-12) << "parent " << n;
    }
    EXPECT_NEAR(weights[0] + weights[1], 1.0, 1e-14);
}

// Under Keep branches 2 and 3 descend from parent 1; with no weight, as if pruned, nothing at the
// end descends from it, so it keeps its filtered Gaussian with no weight, and parent 0 has it all.
TEST(MixtureSmoothing, AComponentNothingDescendsFromKeepsItsFilteredGaussian)
{
    auto filter = GaussianMixtureFilter{makeModel(), makePrior()};
    auto history = GaussianMixtureHistory<State>{};
    history.push(filter.propagateJoint(timeStep));
    EXPECT_TRUE(filter.update(makeFix(fixAt(1), mixtureNoise()), reductions::keep()));
    auto & state = filter.state();
    ASSERT_EQ(state.size(), 4);
    state.setLogWeight(2, logZero);
    state.setLogWeight(3, logZero);
    history.smooth(state);

    auto const & step = history.front();
    auto const & orphan = step.smoothed[1];
    auto const & filtered = step.joint.joints[1].filtered;
    EXPECT_EQ(orphan.logWeight, logZero);
    EXPECT_EQ(orphan.component.mean(), filtered.mean());
    EXPECT_EQ(orphan.component.covarianceLower(), filtered.covarianceLower());
    EXPECT_NEAR(normalizedWeights(step.smoothed)[0], 1.0, 1e-15);
}

// A three-step fixed-lag window over a run with Keep and merges keeps the newest three steps,
// and its smoothed mixtures are the fixed-interval pass's there, since the backward step at k reads
// only the steps after it; it is the same arithmetic, so they agree exactly.
TEST(MixtureSmoothing, FixedLagMatchesFixedIntervalOverTheWindow)
{
    constexpr int steps = 8;
    auto filter = GaussianMixtureFilter{makeModel(), makePrior()};
    auto all = GaussianMixtureHistory<State>{};
    auto window = GaussianMixtureHistory<State>{Lag{3}};
    for (int k = 1; k <= steps; ++k)
    {
        auto joint = filter.propagateJoint(timeStep);
        all.push(joint);
        window.push(std::move(joint));
        EXPECT_TRUE(filter.update(makeFix(fixAt(k), mixtureNoise()), reductions::keep()));
        auto & state = filter.state();
        while (state.size() > 3)
        {
            static_cast<void>(state.merge(0, 1));
        }
    }
    all.smooth(filter.state());
    window.smooth(filter.state());
    ASSERT_EQ(all.size(), steps);
    ASSERT_EQ(window.size(), 3);
    auto expected = std::next(all.begin(), steps - 3);
    for (auto const & step : window)
    {
        ASSERT_EQ(step.smoothed.size(), expected->smoothed.size());
        for (Eigen::Index n = 0; n < step.smoothed.size(); ++n)
        {
            auto const & got = step.smoothed[n];
            auto const & want = expected->smoothed[n];
            EXPECT_EQ(got.logWeight, want.logWeight);
            EXPECT_EQ(got.component.mean(), want.component.mean());
            EXPECT_EQ(got.component.covarianceLower(), want.component.covarianceLower());
        }
        ++expected;
    }
}

namespace
{

// Runs \a filter over \a steps fixes under Collapse, recording each propagation in \a history.
template <typename Filter, typename History>
void
runMixture(Filter & filter, History & history, int steps)
{
    for (int k = 1; k <= steps; ++k)
    {
        history.push(filter.propagateJoint(timeStep));
        EXPECT_TRUE(filter.update(makeFix(fixAt(k)), reductions::collapse()));
    }
}

// Expects each step of \a a to have the smoothed mixture of the same step of \a b, bit for bit.
template <typename A, typename B>
void
expectSameSmoothedMixtures(A const & a, B const & b)
{
    ASSERT_EQ(a.size(), b.size());
    auto other = b.begin();
    for (auto const & step : a)
    {
        ASSERT_EQ(step.smoothed.size(), other->smoothed.size());
        for (Eigen::Index n = 0; n < step.smoothed.size(); ++n)
        {
            EXPECT_EQ(step.smoothed[n].logWeight, other->smoothed[n].logWeight);
            EXPECT_EQ(step.smoothed[n].component.mean(), other->smoothed[n].component.mean());
            EXPECT_EQ(step.smoothed[n].component.covarianceLower(), other->smoothed[n].component.covarianceLower());
        }
        ++other;
    }
}

}  // namespace

// smooth() takes a latest mixture on an allocator other than the history's: a history over the
// default allocator smoothed to a pmr filter's state, and a pmr history smoothed to a default
// filter's, give the smoothed mixtures of the same history smoothed to its own filter's state.
TEST(MixtureSmoothing, SmoothsToALatestMixtureOnAnotherAllocator)
{
    using Pmr = std::pmr::polymorphic_allocator<>;
    constexpr int steps = 5;
    auto resource = std::pmr::monotonic_buffer_resource{};
    auto const allocator = Pmr{&resource};

    auto plain = GaussianMixtureFilter{makeModel(), makePrior()};
    auto plainHistory = GaussianMixtureHistory<State>{};
    runMixture(plain, plainHistory, steps);
    auto pooledPrior = GaussianMixtureParams<State, double, Pmr>{State{}, allocator};
    pooledPrior.add(std::log(0.6), Vector4{0.0, 0.0, 1.0, 0.5}, initialCov());
    pooledPrior.add(std::log(0.4), Vector4{3.0, -2.0, 0.5, 1.0}, initialCov());
    auto pooled = GaussianMixtureFilter{makeModel(), std::move(pooledPrior)};
    auto pooledHistory = GaussianMixtureHistory<State, double, Pmr>{allocator};
    runMixture(pooled, pooledHistory, steps);

    auto reference = plainHistory;
    reference.smooth(plain.state());
    plainHistory.smooth(pooled.state());
    expectSameSmoothedMixtures(plainHistory, reference);
    pooledHistory.smooth(plain.state());
    expectSameSmoothedMixtures(pooledHistory, reference);
    for (auto const & step : pooledHistory)
    {
        EXPECT_EQ(step.smoothed.get_allocator(), allocator);
    }
}

// A window of one step, Lag{1}, holds the newest step, and smoothed after each update its smoothed
// mixture is the fixed-interval pass's last. Before smooth() a step's smoothed mixture is its filtered
// one, also in the node a full window refilled after an earlier smooth().
TEST(MixtureSmoothing, WindowOfOneStepHoldsTheNewestStep)
{
    constexpr int steps = 6;
    auto filter = GaussianMixtureFilter{makeModel(), makePrior()};
    auto all = GaussianMixtureHistory<State>{};
    auto single = GaussianMixtureHistory<State>{Lag{1}};
    auto empty = GaussianMixtureHistory<State>{Lag{1}};
    for (int k = 1; k <= steps; ++k)
    {
        auto joint = filter.propagateJoint(timeStep);
        all.push(joint);
        single.push(std::move(joint));
        ASSERT_EQ(single.size(), 1);
        auto const & step = single.back();
        ASSERT_EQ(step.smoothed.size(), Eigen::Index(step.joint.joints.size()));
        for (Eigen::Index n = 0; n < step.smoothed.size(); ++n)
        {
            EXPECT_EQ(step.smoothed[n].component.mean(), step.joint.joints[std::size_t(n)].filtered.mean());
            EXPECT_EQ(step.smoothed[n].logWeight, step.joint.logWeights[std::size_t(n)]);
        }
        EXPECT_TRUE(filter.update(makeFix(fixAt(k)), reductions::collapse()));
        single.smooth(filter.state());
    }
    all.smooth(filter.state());
    ASSERT_EQ(all.size(), steps);
    auto const & want = all.back();
    ASSERT_EQ(single.back().smoothed.size(), want.smoothed.size());
    for (Eigen::Index n = 0; n < want.smoothed.size(); ++n)
    {
        EXPECT_EQ(single.back().smoothed[n].logWeight, want.smoothed[n].logWeight);
        EXPECT_EQ(single.back().smoothed[n].component.mean(), want.smoothed[n].component.mean());
    }
    empty.smooth(filter.state());
    EXPECT_TRUE(empty.empty());
}

// A history over the default allocator copies, moves, and assigns: a copy and its source smooth to the same
// mixtures, a moved-from copy's steps arrive in the new history, and an assignment takes the steps and the lag.
TEST(MixtureSmoothing, DefaultAllocatedHistoryCopiesMovesAndAssigns)
{
    auto filter = GaussianMixtureFilter{makeModel(), makePrior()};
    auto history = GaussianMixtureHistory<State>{Lag{3}};
    runMixture(filter, history, 5);
    history.smooth(filter.state());

    auto const copy = history;
    expectSameSmoothedMixtures(copy, history);
    EXPECT_EQ(copy.lag(), history.lag());
    auto source = copy;
    auto const moved = GaussianMixtureHistory<State>{std::move(source)};
    expectSameSmoothedMixtures(moved, history);
    EXPECT_EQ(moved.lag(), history.lag());

    auto assigned = GaussianMixtureHistory<State>{Lag{5}};
    assigned = history;
    expectSameSmoothedMixtures(assigned, history);
    EXPECT_EQ(assigned.lag(), history.lag());
    auto movedFrom = history;
    assigned = GaussianMixtureHistory<State>{Lag{2}};
    EXPECT_TRUE(assigned.empty());
    assigned = std::move(movedFrom);
    expectSameSmoothedMixtures(assigned, history);
    EXPECT_EQ(assigned.lag(), history.lag());
}

namespace
{

// Blocks of three coordinates: of a size fixed at compile time, known only at run time, and known
// at run time and bounded.
struct FixedMarks : Linear<3>
{};

struct RuntimeMarks : Linear<Eigen::Dynamic>
{
    using Linear::Linear;
};

struct BoundedMarks : Linear<Eigen::Dynamic, 4>
{
    using Linear::Linear;
};

template <typename Block_, typename Scalar_>
struct MarksAxis
{
    using Block = Block_;
    using Scalar = Scalar_;
    using Space = Composite<Block_>;

    static Space
    space()
    {
        if constexpr (std::is_same_v<Block_, FixedMarks>)
        {
            return Space{};
        }
        else
        {
            return Space{Block_{3}};
        }
    }
};

// The smoothed mixture of one step, in double: each component's normalized weight, mean, and covariance.
struct SmoothedStep
{
    std::vector<double> weights;
    std::vector<Eigen::VectorXd> means;
    std::vector<Eigen::MatrixXd> covariances;
};

template <typename Gaussian>
Eigen::MatrixXd
fullCovariance(Gaussian const & g)
{
    Eigen::MatrixXd const lower = g.covarianceLower().template cast<double>().template triangularView<Eigen::Lower>();
    return lower.template selfadjointView<Eigen::Lower>();
}

template <typename Mixture>
SmoothedStep
stepOf(Mixture const & mixture)
{
    auto step = SmoothedStep{};
    double const logTotal = double(mixture.logTotalWeight().value());
    for (auto const & entry : mixture)
    {
        step.weights.push_back(std::exp(double(entry.logWeight) - logTotal));
        step.means.push_back(Eigen::VectorXd{entry.component.mean().template cast<double>()});
        step.covariances.push_back(fullCovariance(entry.component));
    }
    return step;
}

// A mixture of two Gaussians over three coordinates, a motion that couples them, and a fix of two
// combinations of them, in the scalar and the space of \a Axis.
template <typename Axis>
struct MarksScenario
{
    using Scalar = typename Axis::Scalar;
    using Block = typename Axis::Block;
    using Space = typename Axis::Space;
    using Vector3 = Eigen::Matrix<Scalar, 3, 1>;
    using Matrix3 = Eigen::Matrix<Scalar, 3, 3>;
    using Vector2 = Eigen::Matrix<Scalar, 2, 1>;
    using Matrix2 = Eigen::Matrix<Scalar, 2, 2>;

    // Each coordinate drifts toward the next one, with density 0.2; the state stays within four coordinates.
    static auto
    motion()
    {
        return Emrys::processModel(
            []<typename T>(auto const & x, auto dt) {
                Eigen::Matrix<T, Eigen::Dynamic, 1, 0, 4, 1> y = x;
                for (Eigen::Index i = 0; i + 1 < x.size(); ++i)
                {
                    y(i) += x(i + 1) * (dt * decltype(dt)(0.3));
                }
                return y;
            },
            Emrys::reads(Emrys::path<Block>),
            Emrys::writes(Emrys::path<Block>),
            Emrys::continuousNoise(Scalar(0.2))
        );
    }

    static Matrix3
    priorCov()
    {
        Matrix3 cov = Scalar(0.3) * Matrix3::Ones();
        cov.diagonal() += Vector3{Scalar(2), Scalar(1.5), Scalar(1)};
        return cov;
    }

    static GaussianMixtureParams<Space, Scalar>
    prior()
    {
        auto mixture = GaussianMixtureParams<Space, Scalar>{Axis::space()};
        mixture.add(std::log(Scalar(0.6)), Vector3{Scalar(0), Scalar(1), Scalar(-1)}, priorCov());
        mixture.add(std::log(Scalar(0.4)), Vector3{Scalar(2), Scalar(-1), Scalar(0.5)}, priorCov());
        return mixture;
    }

    static Matrix2
    noiseCov()
    {
        return Matrix2{{Scalar(1), Scalar(0.2)}, {Scalar(0.2), Scalar(0.8)}};
    }

    // The fix of step k, under noise \a noise.
    template <typename Noise>
    static auto
    fix(int k, Noise noise)
    {
        auto const z = Vector2{Scalar(1) + Scalar(0.4) * Scalar(k), Scalar(0.5) - Scalar(0.3) * Scalar(k)};
        return observe(
            Emrys::methods::linearized(),
            Emrys::measurementModel(
                []<typename T>(auto const & inSpace, auto const & x) {
                    auto const b = Emrys::block<Block>(inSpace, x);
                    return Eigen::Matrix<T, 2, 1>{b(0) + T(0.5) * b(2), b(1) - T(0.25) * b(2)};
                },
                Emrys::reads(Emrys::path<Block>),
                additiveNoise(std::move(noise))
            ),
            z
        );
    }

    static auto
    fix(int k)
    {
        return fix(k, GaussianParams<Linear<2>, Scalar>{Vector2::Zero(), noiseCov()});
    }

    // The fix under noise that is an outlier one time in five.
    static auto
    robustFix(int k)
    {
        auto noise = GaussianMixtureParams<Linear<2>, Scalar>{Linear<2>{}};
        noise.add(std::log(Scalar(0.8)), Vector2::Zero(), noiseCov());
        noise.add(std::log(Scalar(0.2)), Vector2{Scalar(1.5), Scalar(-1)}, Scalar(25) * noiseCov());
        return fix(k, std::move(noise));
    }

    // The smoothed mixtures of a mixture filter and its history over \a steps fixes under \a policy,
    // oldest step first, and the filter's final mixture.
    template <typename Policy>
    static std::pair<std::vector<SmoothedStep>, SmoothedStep>
    smooth(int steps, Policy const & policy, bool robust)
    {
        auto filter = GaussianMixtureFilter{motion(), prior()};
        auto history = GaussianMixtureHistory<Space, Scalar>{};
        for (int k = 1; k <= steps; ++k)
        {
            history.push(filter.propagateJoint(Scalar(1)));
            if (robust)
            {
                EXPECT_TRUE(filter.update(robustFix(k), policy));
            }
            else
            {
                EXPECT_TRUE(filter.update(fix(k), policy));
            }
        }
        history.smooth(filter.state());
        auto smoothed = std::vector<SmoothedStep>{};
        for (auto const & step : history)
        {
            smoothed.push_back(stepOf(step.smoothed));
        }
        return {std::move(smoothed), stepOf(filter.state())};
    }

    // The smoothed Gaussians of each prior component by itself, a Kalman filter and its history over
    // \a steps fixes: one inner vector per component, oldest step first.
    static std::vector<std::vector<SmoothedStep>>
    smoothEach(int steps)
    {
        auto result = std::vector<std::vector<SmoothedStep>>{};
        auto const start = prior();
        for (Eigen::Index n = 0; n < start.size(); ++n)
        {
            auto filter = KalmanFilter{motion(), start[n].component};
            auto history = GaussianHistory<Space, Scalar>{};
            for (int k = 1; k <= steps; ++k)
            {
                history.push(filter.propagateJoint(Scalar(1)));
                EXPECT_TRUE(filter.update(fix(k)));
            }
            history.smooth(filter.state());
            auto smoothed = std::vector<SmoothedStep>{};
            for (auto const & step : history)
            {
                smoothed.push_back(
                    {{1.0},
                     {Eigen::VectorXd{step.smoothed.mean().template cast<double>()}},
                     {fullCovariance(step.smoothed)}}
                );
            }
            result.push_back(std::move(smoothed));
        }
        return result;
    }
};

// Expects \a actual to be \a expected to \a tolerance of the size of each quantity: the weights, the
// means, and the covariances, each within tolerance * max(1, |expected|), the covariances in the
// Frobenius norm.
void
expectSteps(std::vector<SmoothedStep> const & actual, std::vector<SmoothedStep> const & expected, double tolerance)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t k = 0; k < actual.size(); ++k)
    {
        ASSERT_EQ(actual[k].weights.size(), expected[k].weights.size()) << "step " << k;
        for (std::size_t n = 0; n < actual[k].weights.size(); ++n)
        {
            auto const & e = expected[k];
            auto const & a = actual[k];
            double const w = std::abs(a.weights[n] - e.weights[n]) / std::max(1.0, std::abs(e.weights[n]));
            double const m = (a.means[n] - e.means[n]).norm() / std::max(1.0, e.means[n].norm());
            double const c = (a.covariances[n] - e.covariances[n]).norm() / std::max(1.0, e.covariances[n].norm());
            EXPECT_LE(w, tolerance) << "weight, step " << k << ", component " << n;
            EXPECT_LE(m, tolerance) << "mean, step " << k << ", component " << n;
            EXPECT_LE(c, tolerance) << "covariance, step " << k << ", component " << n;
        }
    }
}

template <typename Axis>
class MixtureHistoryAxes : public ::testing::Test
{};

// Each axis once: the size kinds in double, and float on the fixed size.
using MixtureAxes = ::testing::Types<
    MarksAxis<FixedMarks, double>,
    MarksAxis<RuntimeMarks, double>,
    MarksAxis<BoundedMarks, double>,
    MarksAxis<FixedMarks, float>>;
TYPED_TEST_SUITE(MixtureHistoryAxes, MixtureAxes);

}  // namespace

// The mixture history and its backward step over a block of three coordinates of a fixed, a run-time,
// and a bounded run-time size, and in float over the fixed size, under Collapse and under Keep with mixture noise,
// which takes two components through three steps to sixteen and moment-matches the two pairs under each parent. Under
// Collapse each component's smoothed Gaussians are those of a Kalman filter and its history from that prior component
// alone, and every step's weights are the final posterior's. Under Keep the smoothed mixtures are those of the same run
// over the fixed block in double. The run-time sizes in double do the fixed one's arithmetic through other code, so
// they agree to rounding, not bit for bit: the worst difference seen, relative to the size of the quantity, is 5e-16,
// and the bound is 5e-15. A run in float is held to 5e-6 of the size of each weight, mean, and covariance: the worst
// seen is 4.5e-7, about four times float's epsilon, and a wrong weight, lineage, or pair collapse is of order one. The
// per-component runs in the same scalar agree bit for bit here.
TYPED_TEST(MixtureHistoryAxes, MatchTheFixedDoubleRunAndTheKalmanSmootherPerComponent)
{
    using Axis = TypeParam;
    using Scalar = typename Axis::Scalar;
    using Reference = MarksScenario<MarksAxis<FixedMarks, double>>;
    double const tolerance = std::is_same_v<Scalar, float> ? 5e-6 : 5e-15;

    auto const reference = Reference::smooth(3, reductions::keep(), true);
    auto const kept = MarksScenario<Axis>::smooth(3, reductions::keep(), true);
    ASSERT_EQ(kept.first.size(), 3u);
    EXPECT_EQ(kept.first.back().weights.size(), 8u);
    EXPECT_EQ(kept.second.weights.size(), 16u);
    expectSteps(kept.first, reference.first, tolerance);
    expectSteps({kept.second}, {reference.second}, tolerance);

    auto const collapsed = MarksScenario<Axis>::smooth(6, reductions::collapse(), false);
    auto const single = MarksScenario<Axis>::smoothEach(6);
    ASSERT_EQ(single.size(), 2u);
    for (std::size_t n = 0; n < 2; ++n)
    {
        auto expected = single[n];
        for (std::size_t k = 0; k < expected.size(); ++k)
        {
            expected[k].weights = {collapsed.second.weights[n]};
        }
        auto actual = std::vector<SmoothedStep>{};
        for (auto const & step : collapsed.first)
        {
            actual.push_back({{step.weights[n]}, {step.means[n]}, {step.covariances[n]}});
        }
        expectSteps(actual, expected, tolerance);
    }
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// A state replaced by a copy has no lineage, so the next record does not follow the one before,
// and the history refuses it; so does smoothing to such a state.
TEST(MixtureSmoothingDeathTest, HistoryRefusesALineageThatDoesNotFollow)
{
    auto filter = GaussianMixtureFilter{makeModel(), makePrior()};
    auto history = GaussianMixtureHistory<State>{};
    history.push(filter.propagateJoint(timeStep));
    history.push(filter.propagateJoint(timeStep));
    GaussianMixtureParams<State> const copy = filter.state();
    filter.state() = copy;
    EXPECT_DEATH(history.smooth(filter.state()), "the lineage must start");
    EXPECT_DEATH(history.push(filter.propagateJoint(timeStep)), "the lineage must start");
}
#endif

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// A fixed-lag history keeps at least one step, so a lag of zero is refused.
TEST(MixtureSmoothingDeathTest, HistoryRefusesALagOfZero)
{
    EXPECT_DEATH(GaussianMixtureHistory<State>{Lag{0}}, "keeps at least one step");
}
#endif
