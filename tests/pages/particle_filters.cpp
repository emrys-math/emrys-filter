// The code that docs/particle-filters.md shows: tools/page_snippets.py copies
// each region into the page. The first test is the problem of
// examples/particle_filter.cpp, ranges to two beacons, with the target at a
// set place; the second is that of examples/rao_blackwellized.cpp, ranges to
// three beacons from a target on a set path.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <random>
#include <span>

namespace {

struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
using Ranges = Emrys::Linear<2>;

TEST(PagesParticleFilters, TwoPeaks) {
    using State = Emrys::Composite<Position>;
    double const dt = 1.0;
    Eigen::Index const count = 4000;
    Eigen::Vector2d const truth{3.0, 4.0};
    Eigen::Vector2d const left{-10.0, 0.0};
    Eigen::Vector2d const right{10.0, 0.0};
    Emrys::ValueVector<Ranges> const z{
        (truth - left).norm(),
        (truth - right).norm()};
    double above = 0.0;
    bool lostASide = false;

    // snippet: models
    // The target drifts as a random walk.
    auto const motion = Emrys::RandomWalk<Position>{0.1};
    // The ranges to two beacons, which cannot tell a position from its
    // mirror image across the line through them.
    auto const ranges = Emrys::measurementModel(
        [left, right](auto const & inSpace, auto const &, auto const & x) {
            auto const position = Emrys::block<Position>(inSpace, x);
            return Emrys::ValueVector<Ranges>{
                (position - left).norm(),
                (position - right).norm()};
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::additiveNoise(Emrys::Variance{1.0}));
    // end snippet: models

    // snippet: filter
    auto rng = std::mt19937_64{1};
    // The particles start as draws from the prior, with equal weights.
    auto const prior = Emrys::GaussianParams<State>{Emrys::Variance{9.0}};
    auto const density = prior.toDensity();
    if (!density) {
        return;
    }
    auto filter = Emrys::ParticleFilter{
        motion,
        Emrys::ParticleSet<State>{Emrys::drawSamples(*density, count, rng)}};
    // The filter never resamples by itself. This resamples when the
    // effective sample size falls below half the particles; it holds the
    // generator by reference.
    auto const resampling =
        Emrys::upkeep::whenEss(std::less{}, 0.5, Emrys::upkeep::resample(rng));
    // end snippet: filter

    for (int k = 0; k < 10; ++k) {
        // snippet: step
        // The propagation draws each particle's noise, so it takes the
        // generator.
        filter.propagate(dt, rng);
        // The update multiplies each weight by the likelihood of the
        // measurement at its particle, so observe() takes no method. It is
        // rejected, and leaves the weights alone, where no particle can
        // explain the measurement.
        auto const updated = filter.update(Emrys::observe(ranges, z));
        if (!updated || !updated->accepted) {
            break;
        }
        if (!resampling(filter.state())) {
            break;
        }
        // end snippet: step

        // snippet: read
        // The particles are the columns of states(), and the weights are
        // kept as logarithms, not normalized.
        auto const weights = filter.state().normalizedWeights();
        if (!weights) {
            break;
        }
        // The weight of the particles above the beacons' line.
        double const weightAbove =
            (filter.state().states().row(1).transpose().array() > 0.0)
                .select(*weights, 0.0)
                .sum();
        // The mean and the covariance of the particles: with two peaks,
        // a mean between them, near neither.
        auto const moments = filter.state().moments();
        // end snippet: read
        above = weightAbove;
        lostASide = lostASide || std::abs(above - 0.5) > 0.4;
        ASSERT_TRUE(moments);
        EXPECT_LT(std::abs(moments->mean()(1)), 3.0);
    }

    // The ranges alone keep weight on both sides of the line.
    EXPECT_FALSE(lostASide);

    // snippet: fix
    // A coarse fix of the position says which side the target is on.
    auto const fix = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(Emrys::Variance{4.0}));
    auto const fixed = filter.update(Emrys::observe(fix, truth));
    // end snippet: fix

    ASSERT_TRUE(fixed);
    EXPECT_TRUE(fixed->accepted);

    // snippet: guided-step
    // A propagation and an update in one call, with the measurement in
    // hand: observed with a method, the measurement guides each particle's
    // draw toward itself, and the weights correct for the guidance.
    auto const guided = filter.step(
        dt,
        Emrys::observe(Emrys::methods::linearized(), fix, truth),
        rng);
    // end snippet: guided-step

    ASSERT_TRUE(guided);
    EXPECT_TRUE(guided->accepted);
    auto const moments = filter.state().moments();
    ASSERT_TRUE(moments);
    EXPECT_LT((moments->mean() - truth).norm(), 1.5);
}

TEST(PagesParticleFilters, RaoBlackwellized) {
    using State = Emrys::Composite<Position, Velocity>;
    using Ranges3 = Emrys::Linear<3>;
    double const dt = 1.0;
    Eigen::Index const count = 500;
    Eigen::Vector2d position{0.0, 0.0};
    Eigen::Vector2d const velocity{1.0, 0.5};
    std::array<Eigen::Vector2d, 3> const beacons{
        Eigen::Vector2d{-40.0, -30.0},
        Eigen::Vector2d{60.0, -20.0},
        Eigen::Vector2d{10.0, 70.0}};
    auto const ranges = Emrys::measurementModel(
        [beacons]<typename T>(
            auto const & inSpace,
            auto const &,
            auto const & x) {
            auto const at = Emrys::block<Position>(inSpace, x);
            auto result = Emrys::ValueVector<Ranges3, T>{};
            for (int b = 0; b < 3; ++b) {
                result(b) =
                    (at - beacons[std::size_t(b)].template cast<T>()).norm();
            }
            return result;
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::additiveNoise(Eigen::Matrix3d::Identity()));
    auto rng = std::mt19937_64{1};

    // snippet: rao-blackwellized
    // The model covers the whole state. The particles sample the position,
    // and each carries a Gaussian of the velocity, which is linear given
    // the position's path.
    auto const motion = Emrys::ConstantVelocity<Position, Velocity>{0.1};
    auto const prior = Emrys::GaussianParams<State>{Emrys::Variance{1.0}};
    // Draws each particle's position from the prior, and gives it the
    // Gaussian of the velocity given that position.
    auto filter = Emrys::RbParticleFilter{
        motion,
        Emrys::drawParticleGaussian<Position>(prior, count, rng)};
    // After a resample, roughen() spreads the copies apart again.
    auto const resampling = Emrys::upkeep::whenEss(
        std::less{},
        0.5,
        Emrys::upkeep::resample(rng),
        Emrys::upkeep::roughen(rng));
    // end snippet: rao-blackwellized

    for (int k = 0; k < 15; ++k) {
        position += velocity * dt;
        Emrys::ValueVector<Ranges3> z;
        for (int b = 0; b < 3; ++b) {
            z(b) = (position - beacons[std::size_t(b)]).norm();
        }

        // snippet: rao-blackwellized-step
        filter.propagate(dt, rng);
        // Each particle's Gaussian takes a Kalman update, so the
        // measurement has a method, as a Kalman filter's does.
        auto const updated = filter.update(
            Emrys::observe(Emrys::methods::linearized(), ranges, z));
        if (!updated || !updated->accepted) {
            break;
        }
        if (!resampling(filter.state())) {
            break;
        }
        // end snippet: rao-blackwellized-step
    }

    // snippet: rao-blackwellized-read
    // One Gaussian over the whole state: the particles' spread for the
    // position, and the mixture of their Gaussians for the velocity.
    auto const density = filter.state().toDensity();
    if (!density) {
        return;
    }
    Emrys::GaussianParams<State> const estimate = density->collapsed();
    // end snippet: rao-blackwellized-read

    // The draws differ between standard libraries, so the bounds are wide:
    // the prior put the velocity within about 1 m/s of zero on each axis.
    EXPECT_LT((estimate.mean().head<2>() - position).norm(), 2.0);
    EXPECT_LT((estimate.mean().tail<2>() - velocity).norm(), 0.8);
}

TEST(PagesParticleFilters, SplitsBoxes) {
    using Index = Eigen::Index;
    // Two boxes 4 wide side by side, each a particle at its center whose
    // kernel holds the box's variances.
    auto boxes = Emrys::ParticleSet<Position, Emrys::DiagonalKernels>{
        Position{},
        Eigen::Matrix2d{{-2.0, 2.0}, {0.0, 0.0}},
        Eigen::Array2d::Zero(),
        Eigen::Matrix2d::Constant(16.0 / 12)};
    auto rng = std::mt19937_64{1};

    // snippet: split
    // Four children of every box.
    auto const fourEach = [](auto const &, std::span<Index> counts) {
        std::ranges::fill(counts, Index{4});
    };
    // Each child is a quarter of its parent's box: at the center of
    // its quarter, half as wide, and with a quarter of the weight.
    auto const quarter =
        [](auto const & parent, Index rank, Index, auto & child) {
            Eigen::Vector2d const variances = Emrys::kernel(parent);
            Eigen::Vector2d const offset =
                (12 * variances.array()).sqrt().matrix() / 4;
            Eigen::Vector2d const side{
                rank % 2 == 0 ? -1.0 : 1.0,
                rank / 2 == 0 ? -1.0 : 1.0};
            Emrys::value(child) =
                Emrys::value(parent) + side.cwiseProduct(offset);
            Emrys::kernel(child) = variances / 4;
            Emrys::logWeight(child) = Emrys::logWeight(parent) - std::log(4.0);
        };
    auto const split = Emrys::resampler(
        Emrys::offspring(fourEach),
        quarter,
        Emrys::writesWeights(),
        Emrys::writesKernels());
    if (!boxes.resample(rng, split)) {
        return;
    }
    // end snippet: split

    ASSERT_EQ(boxes.size(), 8);
    EXPECT_NEAR(boxes.kernel(0)(0), 4.0 / 12, 1e-15);
    EXPECT_NEAR(boxes.state(0)(0), -3.0, 1e-15);
    EXPECT_NEAR(boxes.state(7)(1), 1.0, 1e-15);
}

}  // namespace
