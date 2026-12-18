# A Gaussian mixture filter

A posterior with several separate regions, or one spread along a curve, is not one Gaussian, but it is often a sum of Gaussians each small enough that the models are nearly linear across it. A `GaussianMixtureFilter` carries such a sum: a weight and a Gaussian for each component. It propagates and updates each component as a Kalman filter would its state, by the same models and methods, and multiplies each weight by how well its component predicted the measurement. [choosing.md](choosing.md) says when a mixture fits a problem better than particles or a grid, under "Choosing a representation", and the worked case is [gaussian_mixture.cpp](../examples/gaussian_mixture.cpp).

This page finds a target that starts anywhere in a box from its ranges to three beacons: one range leaves a ring, two leave two places, and three leave one.

<!-- snippet: tests/pages/mixture_filters.cpp prior -->
```cpp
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
```

## A mixture

A `GaussianMixtureParams` is a list of components. `add(logWeight, gaussian)` or `add(logWeight, mean, covariance)` appends one, and `assign()` fills the mixture from a range of them. A weight is kept as its logarithm, and the weights need not sum to one: only their ratios matter, until `toDensity()` checks them.

`uniformComponents()` gives the components that stand for a `Uniform` box: a grid of equal components, each as wide as its cell times a relative width, 0.6 unless given, at which their sum is flat inside the box to a fraction of a percent. Given a `Product` of factors placed with `on<>()`, it grids the `Uniform` factors and gives every component the Gaussian factors, as above. Keep the components small enough that each measurement is nearly linear across one: the curvature of the measurement function sets that size, not its noise.

## A step

<!-- snippet: tests/pages/mixture_filters.cpp range-model step -->
```cpp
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
```

The filter takes its propagation method after its prior, and each measurement its own, as a `KalmanFilter` does ([filters.md](filters.md)). The update's result holds each component's, with its NIS and its log-likelihood ([checking.md](checking.md)).

## Upkeep

A filter started from a grid soon holds many components whose weight the measurements have driven to nearly nothing, and each still costs an update:

<!-- snippet: tests/pages/mixture_filters.cpp prune -->
```cpp
// Removes each component whose share of the weight is below 1e-6.
auto const prune = Emrys::upkeep::pruneBelow(1e-6);
```

[upkeep.md](upkeep.md) lists the pruning actions and the triggers that run one only when it is needed, and says how a filter can hold its upkeep. Pruning cannot be undone, so gate the measurements before it, or give the sensor a noise with an outlier component, as below: one outlier while the posterior is still spread can move the weight off the truth. Before an update by a precise nonlinear measurement, `upkeep::splitByNonlinearity()` splits the components the measurement is too nonlinear for, as [upkeep.md](upkeep.md) says.

## Reading the state

<!-- snippet: tests/pages/mixture_filters.cpp read -->
```cpp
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
```

The collapsed Gaussian is the estimate to report once the mixture has one region. While it has several, its mean can lie between them, where the target is not: [trust.md](trust.md) says how to decide whether to report it, and the most probable component is the one to show meanwhile.

## Outliers and other mixture noise

A measurement's noise may itself be a mixture, such as a narrow inlier component and a wide outlier one. Every prior component then has a branch for each noise component, and a reduction policy says what the update keeps of them ([filters.md](filters.md)):

<!-- snippet: tests/pages/mixture_filters.cpp mixture-noise -->
```cpp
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
```

Under `keep()` the mixture grows with every update, so the caller merges it back down. `upkeep::mergeToSize(n)` and `upkeep::mergeBelow(nats)` merge by the cost of [Runnalls (2007)](reference/bibliography.md#Runnalls2007), the pair of least cost first ([upkeep.md](upkeep.md)), and [gaussian_mixture.cpp](../examples/gaussian_mixture.cpp) runs the first under a trigger:

<!-- snippet: tests/pages/mixture_filters.cpp merge-action -->
```cpp
// Whenever an update leaves more than 8 components, the pairs of least
// cost are merged until 4 remain.
auto const reduce = Emrys::upkeep::whenSize(
    std::greater{},
    8,
    Emrys::upkeep::mergeToSize(4));
if (!reduce(kept.state())) {
    return;
}
```

A reduction of the caller's own is written from two operations of the mixture:

<!-- snippet: tests/pages/mixture_filters.cpp merge -->
```cpp
// The Gaussian that two components merge into, with their weight and
// their combined moments, and the merge itself.
Emrys::GaussianParams<State> const merged = kept.state().merged(0, 1);
kept.state().merge(0, 1);
```

`merge()` moves the last component into the place of the one it absorbs, so an index held across merges, such as the key of a cost kept for each pair, can name a different component after one. Under an edit every index stays until the edit commits: a merge leaves the absorbed component in its slot with no weight, a split puts its children in the slots that merges freed before it appends any, and the commit removes the absorbed components and keeps the order of the rest.

<!-- snippet: tests/pages/mixture_filters.cpp edit -->
```cpp
{
    // Each merge leaves the other indices as they were, so 2 and 3
    // still name the components they named before the first merge.
    auto edit = mixture.edit();
    edit.merge(0, 1);
    edit.merge(2, 3);
}
// The edit committed at the end of its scope: two components remain.
```

A noise whose components are the values of a mode axis, an outlier process with memory, is the subject of [multiple-models.md](multiple-models.md).

## Other components

`GaussianMixtureFilter` is `MixtureFilter` over Gaussian components. The components may be square-root Gaussians, which run the same way, and not information forms ([kalman-forms.md](kalman-forms.md)). [filter-structure.md](filter-structure.md) says what the filters share and how a mixture's components are parameterized. A `GaussianMixtureHistory` smooths a run of the filter through its merges ([smoothers.md](smoothers.md)).
