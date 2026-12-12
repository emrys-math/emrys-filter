# Discrete spaces

A discrete space is a finite set of values, such as a maneuver regime, a sensor's inlier/outlier state, or the cells of a grid. It is a family separate from the continuous spaces of [spaces.md](spaces.md): its values have no differences or means, only probabilities, which stay in a real `Scalar`.

The leaf types are `Finite`, a number of unnamed values, and `Named`, whose values are tag types. `DiscreteProduct` combines axes, so a value of a product has one value in each, as a `Composite` has one block of coordinates for each of its blocks. Axes are named by tag types derived from a discrete space, as subspaces are:

<!-- snippet: tests/pages/spaces.cpp discrete-axes -->
```cpp
struct Cruise {};
struct Turn {};
struct Maneuver : Emrys::Named<Cruise, Turn> {};
struct Inlier {};
struct Outlier {};
struct Sensor : Emrys::Named<Inlier, Outlier> {};
using Mode = Emrys::DiscreteProduct<Maneuver, Sensor>;  // 4 values
```

A value is stored as its flat index in `[0, cardinality())`. In a `DiscreteProduct`, the last axis varies fastest, as in a C array, so the value of `Mode` with `Maneuver` at *m* and `Sensor` at *s* is `2 * m + s`. A nested `DiscreteProduct` flattens the same way, so grouping axes doesn't change the flat index. `valueOf()` gives the flat index of named values, and `DiscreteProduct::value()` and `DiscreteProduct::coordinates()` convert between a flat index and one index per axis.

An axis is addressed by tag path, as a subspace is (`Maneuver`, or `TagPath<Outer, Maneuver>` when it appears more than once); a named value by its tag, or by a `TagPath` ending in it (`TagPath<Sensor, Outlier>`) when several axes share it.

`Categorical` is the distribution over a discrete space, built from a `CategoricalParams` as [distributions.md](distributions.md) says, and `MarkovChain` moves one forward in time.
