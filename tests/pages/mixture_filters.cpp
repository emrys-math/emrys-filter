// The code that docs/mixture-filters.md shows: tools/page_snippets.py copies
// each region into the page. The first test finds a target somewhere in a box
// from its ranges to three beacons; the second is the outlier problem of
// examples/gaussian_mixture.cpp on a set path, reduced by Runnalls' merges;
// the third merges under an edit.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <functional>
#include <vector>

namespace {

struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
using State = Emrys::Composite<Position, Velocity>;
struct Range : Emrys::Linear<1> {};

// snippet: range-model
// The distance to a beacon, with a standard deviation of 1 m.
auto rangeTo(Eigen::Vector2d const & beacon) {
    return Emrys::measurementModel(
        [beacon]<typename T>(auto const & inSpace, auto const & x) {
            return T{(Emrys::block<Position>(inSpace, x) - beacon).norm()};
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{1.0}));
}
// end snippet: range-model

TEST(PagesMixtureFilters, RangesResolveABox) {
    double const dt = 1.0;
    auto const motion = Emrys::ConstantVelocity<Position, Velocity>{0.01};
    std::array<Eigen::Vector2d, 3> const beacons{
        Eigen::Vector2d{0.0, 0.0},
        Eigen::Vector2d{100.0, 0.0},
        Eigen::Vector2d{0.0, 100.0}};
    Eigen::Vector2d truth{30.0, 40.0};
    Eigen::Vector2d const truthVelocity{1.0, 0.5};
    auto sizes = std::vector<Eigen::Index>{};

    // snippet: prior
    // The position is somewhere in a box 100 m on a side, and the velocity
    // is known to a Gaussian.
    auto const box = Emrys::Uniform<Position>::fromLowerAndUpper(
        Eigen::Vector2d{0.0, 0.0},
        Eigen::Vector2d{100.0, 100.0});
    auto const velocity = Emrys::GaussianParams<Velocity>{
        Eigen::Vector2d{1.0, 0.5},
        Eigen::Matrix2d::Identity()};
    // 12 by 12 components of equal weight over the box, each with the
    // velocity's Gaussian.
    auto prior = Emrys::GaussianMixtureParams<State>{};
    prior.assign(
        Emrys::uniformComponents(
            Emrys::Product{
                State{},
                Emrys::on<Position>(box),
                Emrys::on<Velocity>(velocity)},
            Eigen::Array2i{12, 12}));
    auto filter = Emrys::GaussianMixtureFilter{motion, prior};
    // end snippet: prior

    auto const method = Emrys::methods::linearized();
    // snippet: prune
    // Removes each component whose share of the weight is below 1e-6.
    auto const prune = Emrys::upkeep::pruneBelow(1e-6);
    // end snippet: prune
    for (int k = 0; k < 12; ++k) {
        truth += truthVelocity * dt;
        auto const & beacon = beacons[std::size_t(k % 3)];
        Emrys::ValueVector<Range> const z{(truth - beacon).norm()};

        // snippet: step
        filter.propagate(dt);
        // Each component is updated as a Kalman filter's state would be,
        // and its weight is multiplied by how well it predicted the range.
        if (!filter.update(Emrys::observe(method, rangeTo(beacon), z))) {
            break;
        }
        // The upkeep is the caller's to apply.
        if (!prune(filter.state())) {
            break;
        }
        // end snippet: step
        sizes.push_back(filter.state().size());
    }

    // snippet: read
    // The weights are checked, and the components factorized, by
    // toDensity(), which fails where they do not define a distribution.
    auto const density = filter.state().toDensity();
    if (!density) {
        return;
    }
    // The one Gaussian with the mixture's mean and covariance.
    Emrys::GaussianParams<State> const estimate = density->collapsed();
    // The components: each a weight, kept as its logarithm and not
    // normalized, and a Gaussian.
    Eigen::Index const best = filter.state().mostProbable();
    Emrys::ValueVector<State> const mode =
        filter.state()[best].component.mean();
    double heaviest = 0.0;
    for (auto const & entry : filter.state()) {
        heaviest = std::max(heaviest, std::exp(entry.logWeight));
    }
    // end snippet: read

    ASSERT_EQ(sizes.size(), 12U);
    EXPECT_EQ(prior.size(), 144);
    // One range leaves a ring of components, and three leave those at one
    // place.
    EXPECT_LT(sizes[0], 144);
    EXPECT_LT(sizes[11], 40);
    EXPECT_GT(heaviest, 0.0);
    EXPECT_LT((estimate.mean().head<2>() - truth).norm(), 2.0);
    EXPECT_LT((mode.head<2>() - truth).norm(), 2.0);
    EXPECT_LT(estimate.covarianceLower()(0, 0), 4.0);
}

TEST(PagesMixtureFilters, OutliersByMixtureNoise) {
    double const dt = 1.0;
    auto const motion = Emrys::ConstantVelocity<Position, Velocity>{0.1};
    auto initial = Emrys::GaussianMixtureParams<State>{};
    initial.add(
        0.0,
        Emrys::GaussianParams<State>{
            Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.5},
            Emrys::DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()});
    Eigen::Vector2d const z{1.2, 0.4};
    Eigen::Vector2d const far{12.0, -9.0};

    // snippet: mixture-noise
    // One fix in five is an outlier, ten times as wide. A weight is given
    // as its logarithm.
    auto noise = Emrys::GaussianMixtureParams<Position>{};
    noise.add(
        std::log(0.8),
        Eigen::Vector2d::Zero(),
        Eigen::Matrix2d::Identity());
    noise.add(
        std::log(0.2),
        Eigen::Vector2d::Zero(),
        100.0 * Eigen::Matrix2d::Identity());
    auto const gps = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(noise));

    auto kept = Emrys::GaussianMixtureFilter{motion, initial};
    auto collapsed = Emrys::GaussianMixtureFilter{motion, initial};
    kept.propagate(dt);
    collapsed.propagate(dt);
    // keep() keeps a component for each pair of a prior component and a
    // noise component, so the mixture doubles; collapse() merges each prior
    // component's pairs into one at once.
    auto const fix = Emrys::observe(gps, z);
    if (!kept.update(fix, Emrys::reductions::keep())
        || !collapsed.update(fix, Emrys::reductions::collapse())) {
        return;
    }
    // end snippet: mixture-noise

    EXPECT_EQ(kept.state().size(), 2);
    EXPECT_EQ(collapsed.state().size(), 1);

    // snippet: merge-action
    // Whenever an update leaves more than 8 components, the pairs of least
    // cost are merged until 4 remain.
    auto const reduce = Emrys::upkeep::whenSize(
        std::greater{},
        8,
        Emrys::upkeep::mergeToSize(4));
    if (!reduce(kept.state())) {
        return;
    }
    // end snippet: merge-action

    EXPECT_EQ(kept.state().size(), 2);

    // snippet: merge
    // The Gaussian that two components merge into, with their weight and
    // their combined moments, and the merge itself.
    Emrys::GaussianParams<State> const merged = kept.state().merged(0, 1);
    kept.state().merge(0, 1);
    // end snippet: merge

    EXPECT_EQ(kept.state().size(), 1);
    EXPECT_TRUE(merged.mean().isApprox(kept.state()[0].component.mean()));
    EXPECT_TRUE(
        merged.mean().isApprox(collapsed.state()[0].component.mean(), 1e-12));

    // A fix far from the track is taken as an outlier: it moves the estimate
    // by far less than its offset.
    collapsed.propagate(dt);
    Emrys::ValueVector<State> const before =
        collapsed.state()[0].component.mean();
    ASSERT_TRUE(collapsed.update(
        Emrys::observe(gps, far),
        Emrys::reductions::collapse()));
    Emrys::ValueVector<State> const after =
        collapsed.state()[0].component.mean();
    EXPECT_LT((after - before).head<2>().norm(), 3.0);
}

TEST(PagesMixtureFilters, EditKeepsEveryIndex) {
    auto mixture = Emrys::GaussianMixtureParams<Position>{};
    for (int i = 0; i < 4; ++i) {
        mixture.add(
            0.0,
            Eigen::Vector2d::Constant(double(i)),
            Eigen::Matrix2d::Identity());
    }

    // snippet: edit
    {
        // Each merge leaves the other indices as they were, so 2 and 3
        // still name the components they named before the first merge.
        auto edit = mixture.edit();
        edit.merge(0, 1);
        edit.merge(2, 3);
    }
    // The edit committed at the end of its scope: two components remain.
    // end snippet: edit

    ASSERT_EQ(mixture.size(), 2);
    EXPECT_TRUE(
        mixture[1].component.mean().isApprox(Eigen::Vector2d::Constant(2.5)));
}

}  // namespace
