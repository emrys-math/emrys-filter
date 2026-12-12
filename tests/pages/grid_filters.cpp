// The code that docs/grid-filters.md shows: tools/page_snippets.py copies
// each region into the page. The first test is the problem of
// examples/point_mass_filter.cpp with a simpler error: a tag at a fixed
// place, located by ranges whose error has heavy tails. The second is a
// hidden Markov model of two values.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <vector>

namespace {

struct Position : Emrys::Linear<2> {};
using State = Emrys::Composite<Position>;
using Range = Emrys::Linear<1>;

// snippet: range-model
// A range to an anchor whose error has heavy tails, a Laplace
// distribution of scale 0.3 m. The model is known by its likelihood alone:
// the logarithm of the density of the observation z at the state x.
auto rangeTo(Eigen::Vector2d const & anchor) {
    auto const logLikelihood =
        [anchor](auto const & inSpace, auto const & x, auto const & z) {
            double const range =
                (Emrys::block<Position>(inSpace, x) - anchor).norm();
            double const scale = 0.3;
            return -std::abs(z(0) - range) / scale - std::log(2.0 * scale);
        };
    return Emrys::measurementModel(
        Emrys::reads(Emrys::path<Position>),
        Emrys::logLikelihood(logLikelihood));
}
// end snippet: range-model

TEST(PagesGridFilters, PointMass) {
    Eigen::Vector2d const truth{6.3, 12.7};
    std::array<Eigen::Vector2d, 4> const anchors{
        Eigen::Vector2d{0.0, 0.0},
        Eigen::Vector2d{20.0, 0.0},
        Eigen::Vector2d{20.0, 20.0},
        Eigen::Vector2d{0.0, 20.0}};
    auto sizes = std::vector<Eigen::Index>{};

    // snippet: grid
    // 100 by 100 cells of 0.2 m over a floor 20 m on a side: the center of
    // the first cell, the spacing, and the count along each axis.
    auto const grid = Emrys::regularGrid<State, Position>(
        Emrys::ValueVector<Position>{0.1, 0.1},
        Emrys::DifferenceVector<Position>{0.2, 0.2},
        {100, 100});
    // Every cell starts equally probable. The cells do not move, so the
    // filter has no process model.
    auto filter = Emrys::PointMassFilter{grid};
    // end snippet: grid

    // snippet: prune
    auto const prune = Emrys::upkeep::pruneBelow(1e-9);
    // end snippet: prune
    for (auto const & anchor : anchors) {
        Emrys::ValueVector<Range> const z{(truth - anchor).norm()};

        // snippet: step
        // The update multiplies each cell's weight by the likelihood at
        // its center, so observe() takes no method.
        auto const updated = filter.update(Emrys::observe(rangeTo(anchor), z));
        if (!updated || !updated->accepted) {
            break;
        }
        // Drops the cells that the ranges so far rule out, so that later
        // updates cost less.
        if (!prune(filter.state())) {
            break;
        }
        // end snippet: step
        sizes.push_back(filter.state().size());
    }

    // snippet: read
    // The cells that are left: each a center and a weight, kept as its
    // logarithm.
    Eigen::Index const best = filter.state().mostProbable();
    Emrys::ValueVector<State> const mode = filter.state().center(best);
    double const logWeight = filter.state().logWeight(best);
    // The mean and the covariance over the cells.
    auto const density = filter.state().toDensity();
    if (!density) {
        return;
    }
    auto const moments = density->moments();
    // end snippet: read

    ASSERT_EQ(sizes.size(), 4U);
    EXPECT_LT(sizes[0], 10000);
    EXPECT_LT(sizes[3], sizes[0]);
    EXPECT_LE(logWeight, 0.0);
    // The most probable cell is the tag's, and the mean is within a cell.
    EXPECT_LT((mode - truth).cwiseAbs().maxCoeff(), 0.1 + 1e-12);
    EXPECT_LT((moments.mean() - truth).norm(), 0.2);
}

// snippet: weather
struct Dry {};
struct Wet {};
struct Weather : Emrys::Named<Dry, Wet> {};
// What is seen each day: 0, no umbrella, or 1, an umbrella.
using Umbrella = Emrys::Finite<2>;
// end snippet: weather

TEST(PagesGridFilters, HiddenMarkov) {
    std::vector<Eigen::Index> const umbrellas{1, 1, 0, 1, 1};
    double wet = 0.0;
    double evidence = 0.0;

    // snippet: hidden-markov
    // Row i of the chain is the distribution of tomorrow's weather given
    // today's value i, and row i of the table that of what is seen then.
    auto const chain = Emrys::MarkovChain<Weather>::create(
        Eigen::Matrix2d{{0.7, 0.3}, {0.3, 0.7}});
    auto const table = Emrys::EmissionTable<Weather, Umbrella>::create(
        Eigen::Matrix2d{{0.8, 0.2}, {0.1, 0.9}});
    if (!chain || !table) {
        return;  // a row was not a distribution
    }
    auto filter = Emrys::HiddenMarkovFilter{
        *chain,
        Emrys::CategoricalParams<Weather>::fromWeights(0.5, 0.5)};
    for (Eigen::Index const seen : umbrellas) {
        filter.propagate();
        auto const updated = filter.update(table->observe(seen));
        if (!updated || !updated->accepted) {
            break;
        }
        // The log-probability of this observation given those before it;
        // their sum is the log-evidence of the model.
        evidence += updated->logLikelihood();
    }
    // The state is the distribution of today's weather.
    auto const today = filter.state().toDensity();
    if (!today) {
        return;
    }
    double const wetToday = today->probability<Wet>();
    // end snippet: hidden-markov

    wet = wetToday;
    EXPECT_GT(wet, 0.8);
    EXPECT_LT(evidence, 0.0);
    // Five observations of two values each: no model does better than
    // certainty, and this one does better than a coin.
    EXPECT_GT(evidence, 5.0 * std::log(0.5));
}

}  // namespace
