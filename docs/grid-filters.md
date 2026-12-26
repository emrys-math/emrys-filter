# Grid filters and hidden Markov models

Some states are best carried as a probability for each of a fixed set of values: the cells of a grid laid over a block, best one that does not move, or the values of a discrete space that a chain moves between. Neither needs a method or a Gaussian. An update multiplies each probability by the likelihood of the measurement at its value, whatever the shape of the measurement's error.

| Filter | Its values | They move by |
|---|---|---|
| `PointMassFilter` | The cells of a grid over the whole state | Nothing, for a fixed state, or a process model |
| `RbPointMassFilter` | The cells of a grid over one block, with a Gaussian of the other blocks for each cell | A process model for the Gaussian blocks, or for the whole state |
| `HiddenMarkovFilter` | The values of a discrete space | A Markov chain |

[choosing.md](choosing.md) says when a grid fits a problem, under "Choosing a representation": a bounded block of one to three dimensions that is constant over the run. The worked cases are [point_mass_filter.cpp](../examples/point_mass_filter.cpp) and [terrain_lookup.cpp](../examples/terrain_lookup.cpp).

## A grid over the state

This is the first example's problem with a simpler error: a tag at a fixed place on a floor, located by its ranges to four anchors.

<!-- snippet: tests/pages/grid_filters.cpp grid -->
```cpp
// 100 by 100 cells of 0.2 m over a floor 20 m on a side: the center of
// the first cell, the spacing, and the count along each axis.
auto const grid = Emrys::regularGrid<State, Position>(
    Emrys::ValueVector<Position>{0.1, 0.1},
    Emrys::DifferenceVector<Position>{0.2, 0.2},
    {100, 100});
// Every cell starts equally probable. The cells do not move, so the
// filter has no process model.
auto filter = Emrys::PointMassFilter{grid};
```

`regularGrid<State, Path>()` lays the grid over the block that `Path` names, here the whole state. Its cost is the number of cells, which grows as a power of the gridded dimension.

## A measurement known by its likelihood

A grid filter evaluates a measurement only at its cells' centers, so the model needs no function to linearize and no Gaussian noise. One that is known by its likelihood alone gives the logarithm of the density of the observation at a state ([measurement-models.md](measurement-models.md)):

<!-- snippet: tests/pages/grid_filters.cpp range-model -->
```cpp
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
```

## A step

<!-- snippet: tests/pages/grid_filters.cpp prune step -->
```cpp
auto const prune = Emrys::upkeep::pruneBelow(1e-9);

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
```

The update is rejected, and leaves the weights alone, where no cell can explain the measurement. A likelihood that is NaN at any cell, as from a map read beyond its edge, is an error, and no cell is updated. Where the state cannot be outside the map, return $-\infty$ there, which removes those cells and updates the others. Pruning cannot be undone, and no probability passes between the cells of a fixed state, so a cell that is dropped is gone: set the threshold for the worst measurement you expect, and gate or model outliers before it ([choosing.md](choosing.md)). A filter can hold its upkeep and apply it at `maintain()` ([upkeep.md](upkeep.md)). A grid's cells don't split: to resolve the block more finely where the probability gathers, sample it with a Rao-Blackwellized particle filter over a static block, below.

## Reading the state

<!-- snippet: tests/pages/grid_filters.cpp read -->
```cpp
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
```

The cells holding most of the probability are a region of any shape, which is the grid's own answer; the moments summarize it once it is one compact region ([trust.md](trust.md)).

## A grid over one block

`RbPointMassFilter` grids one block and carries a Gaussian of the rest of the state for each cell, updated as a Kalman filter's state would be. It takes a process model for the Gaussian blocks, and a measurement observed with a method. The block at the cells is the *sampled block*, the name it has in a Rao-Blackwellized particle filter: a grid samples it at chosen values, the cells' centers, and not by random draws. It does not move unless the model writes it too, as below. The filter is built from a process model and its state, `RbPointMassFilter{model, GridGaussianParams{grid, conditional}}`, in which every cell starts equally probable with the Gaussian `conditional`, and `setWeights()` gives another prior before the filter takes the state. `state().marginal<Bias>()` is a mixture over the cells of a block of the rest, which shows several likely values where `collapsed()` gives one mean. The cells' Gaussians may be in the square-root or U-D form ([kalman-forms.md](kalman-forms.md)). [terrain_lookup.cpp](../examples/terrain_lookup.cpp) is its worked case, and [filter-structure.md](filter-structure.md) says what it shares with the other filters.

An `RbParticleFilter` whose process model writes every block but the sampled one has a static block, and propagates as `RbPointMassFilter` does: each particle stays where it is, and its Gaussian over the rest moves. Its points are particles, so a resampler may add and move them. A set of particles with a kernel each (`DiagonalKernels` or `FullKernels`) starts as a lattice of boxes, and a resampler made by `resampler()` splits each box into smaller ones where the probability has gathered. [lattice_refinement.cpp](../examples/lattice_refinement.cpp) is the worked case, and [particle-filters.md](particle-filters.md) describes the resamplers.

## A block that moves

A process model that writes the whole state, the sampled block included, moves the block: `propagate()` passes probability between the cells. Here a position on a line is gridded, and each cell carries a Gaussian of the velocity:

<!-- snippet: tests/pages/grid_filters.cpp moving moving-step -->
```cpp
struct Place : Emrys::Linear<1> {};
struct Speed : Emrys::Linear<1> {};
using Cart = Emrys::Composite<Place, Speed>;
// 121 cells of 0.25 m, from -15 m to 15 m along the track.
auto const track = Emrys::regularGrid<Cart, Place>(
    Emrys::ValueVector<Place>{-15.0},
    Emrys::DifferenceVector<Place>{0.25},
    {121});
auto const speed = Emrys::GaussianParams<Speed>{
    Emrys::ValueVector<Speed>{1.0},
    Emrys::DifferenceMatrix<Speed>{{0.04}}};
// The model writes the place and the speed, so the place moves.
auto cart = Emrys::RbPointMassFilter{
    Emrys::ConstantVelocity<Place, Speed>{q},
    Emrys::GridGaussianParams{track, speed, Emrys::PerPointCovariance{}}};
auto const pruneCart = Emrys::upkeep::pruneBelow(1e-9);

if (!cart.propagate(dt)) {
    break;  // no probability on the grid: the state is as it was
}
auto const updated = cart.update(fix);
if (!updated || !updated->accepted) {
    break;
}
if (!pruneCart(cart.state())) {
    break;
}
```

A `PointMassFilter` takes its process model before the grid: `PointMassFilter{RandomWalk<Position>{q}, grid}`.

Each live cell propagates the whole state from its center. Every cell then collects, from each of them, the probability that its center is given, and the Gaussians that arrive with it are merged into one with their mean and covariance. The grid is regular, from `regularGrid()`, and stays where it is. This is the propagation of the published point-mass filters, with their limits:

- **The noise must be wide against the cells.** The sum reads the density of the moved block at the cells' centers alone, so along each axis the block's standard deviation over the step, from the process noise and from the uncertainty of the Gaussian blocks that move it, must be at least about half the spacing. Below that the weights and the spread are wrong, and nothing reports it. Propagate over a longer step, or make the cells finer.
- **The grid must cover the run.** Probability that moves off the edge is lost, and what is left is normalized.
- **The cost is every cell of the grid times every live cell**, so prune between steps. A pruned cell that probability reaches is live again.

`propagate()` returns a `std::expected` here, and leaves the state unchanged when it holds an error: `ZeroSum` when no cell gets any probability, as when the state has left the grid, and `NotPositiveDefinite` when nothing makes the block's motion uncertain. An `RbParticleFilter` has none of these limits, and is usually the better choice for a block that moves ([particle-filters.md](particle-filters.md)).

## The size of a cell

An update reads the measurement at each cell's center. A likelihood that changes little across a cell judges the cell fairly there. One that changes much, from a measurement precise against the spacing, judges the whole cell by one point of it, so a cell that holds the truth can lose its weight, and be pruned, because its center lies off the measurement. A cell's covariance about its center, its kernel, given to the grid as one for every cell or one for each, serves the moments and the collapse, not the update. Give one where the cells are coarse: without it, once a single cell holds nearly all the probability, `collapsed()` reports a standard deviation far below the spacing, although the truth may be anywhere in the cell. The variances $s^2 / 12$ for a spacing $s$ are those of a uniform distribution over the cell. Make the spacing small against the measurement's resolution where the number of cells allows it. Where a cell's size still matters, the position within the cell is unknown, and may be worth estimating: in a Rao-Blackwellized filter, as a block of the Gaussian part. The same holds of a static block's particles, each judged at its value whatever its kernel, which `collapsed()` adds to the block's covariance.

The library builds in no correction for the size of a cell. `RbPointMassFilter` and `RbParticleFilter` take `consider()` of a block of the Gaussian part ([considering.md](considering.md)), which offers one: a block for the offset within the cell, with mean zero and the cell's covariance, which the measurement adds to the sampled value and which each update considers. The innovation then widens by the cell's extent, and the covariance of the Gaussian part with the offset is carried. No published source applies this to a grid, and it is imperfect: the offset is never updated, although successive measurements say something of it, and its density is a Gaussian, not the cell's uniform one. `PointMassFilter` has no Gaussian part, and refuses `consider()`.

## A hidden Markov model

A `HiddenMarkovFilter`'s state is a distribution over a discrete space ([discrete-spaces.md](discrete-spaces.md)), which a chain moves and an observation updates:

<!-- snippet: tests/pages/grid_filters.cpp weather hidden-markov -->
```cpp
struct Dry {};
struct Wet {};
struct Weather : Emrys::Named<Dry, Wet> {};
// What is seen each day: 0, no umbrella, or 1, an umbrella.
using Umbrella = Emrys::Finite<2>;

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
```

The chain is a `MarkovChain`, for steps of one length, or a `ContinuousTimeMarkovChain`, and `propagate(dt)` then takes the step ([multiple-models.md](multiple-models.md)). An `EmissionTable` gives the probability of each observed value for each hidden one, and `observe()` makes a measurement of one observed value; the [Models](https://emrys-math.github.io/emrys-filter/group___models.html) module lists the other emissions.

A `CategoricalHistory` smooths the run, and gives the most probable sequence of values by the Viterbi algorithm ([smoothers.md](smoothers.md)).

## Sources

The point-mass filter is that of [Bucy and Senne (1971)](reference/bibliography.md#Bucy1971), its propagation over a grid of one block is Algorithm 1 of [Pocoma et al. (2023)](reference/bibliography.md#Pocoma2023), and the hidden Markov model filter is the forward algorithm of [Rabiner (1989)](reference/bibliography.md#Rabiner1989). The reference entries of the filters give the texts they follow and their departures.
