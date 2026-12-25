# Measurement models

This page says how to give a linear measurement by its matrices, how to write a nonlinear one as a function, how to read part of a repeated block, how to build a model for each measurement, and how to give a measurement known only by its likelihood.

A measurement model takes one of three forms, from the convenient to the general: a model built once, a function with a fixed output space or one computed from the state's, such as `CountFrom`, or a matrix, or `Columns` that repeat with a block, which serves every count of the state's blocks; a model built per measurement, its function, space, and noise computed from that measurement's own data, such as the receivers that heard a signal or noise whose variances follow each reading's signal-to-noise ratio; and a model known only by its likelihood, `measurementModel(reads(...), logLikelihood(g))`, for the filters that weight points. `observe()` makes a measurement of it, and `update()` transforms only the blocks the model reads and corrects the rest of the state through their cross-covariance, which is exact under a Gaussian prior; it returns a branch per component of the additive noise, each with its `Innovation`. The filters that weight points take $\log p(z \mid x)$ from the same measurement, by `logLikelihoods()` (`Likelihood.h`).

## Linear measurements

A measurement model predicts one kind of measurement from what it reads, and `Emrys::observe(method, model, z, inputs...)` makes the measurement a filter updates on. A linear measurement, $z = H x + v$ with $x$ the blocks read, is given by its matrix, and its update is the Kalman filter's exact one under every method, so `observe(model, z)` names none:

<!-- snippet: tests/pages/measurement_models.cpp linear -->
```cpp
auto const gps = Emrys::measurementModel(
    Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
    Emrys::additiveNoise(noise));
auto const updated = filter.update(Emrys::observe(gps, z));
```

$H$ is given by its columns, a matrix per block that the measurement reads, placed with `on<Block>()`. The blocks are vectors or angles; a quaternion has no linear measurement. On a repeated block the matrix is placed with `onEach<Block>()`, which reads each repetition into a repetition of the measurement, so the measurement grows and shrinks with the block:

<!-- snippet: tests/pages/measurement_models.cpp linear-repeated -->
```cpp
// Each landmark's position relative to the vehicle's, z_i = l_i - p.
auto const relative = Emrys::measurementModel(
    Emrys::affine(
        Emrys::onEach<Landmarks>(Eigen::Matrix2d::Identity()),
        Emrys::on<Position>(-Eigen::Matrix2d::Identity())),
    Emrys::additiveNoise(Emrys::onEach<>(offsetNoise)));
```

Its noise is given for one repetition, `onEach<>()` placing it on every one.

A constant term, $z = H x + c + v$, is an `offset()` beside the matrices, as in `affine(on<Position>(H), offset(c))`. A sensor's colored error, a `ColoredNoise` block ([process-models.md](process-models.md#colored-noise)), is read by its `output()` beside the matrices, as in `affine(on<Rate>(H), gyroError.output())`, which adds the sum of the error's pieces to the measurement. A model with no `reads()` reads the whole state, which suits a plain `Linear<N>` state with nothing to name, and its one matrix is `affine(H)`: `measurementModel(affine(H), additiveNoise(R))`, as [first-filter.md](first-filter.md) writes it. The additive noise is given as its covariance alone when it is zero-mean, as a Gaussian, or as a Gaussian mixture, of which an update takes a branch per component ([filters.md](filters.md#measurements-and-reduction-policies)).

## Measurement functions

Any other measurement is a function of the blocks it reads, as a process model is. It takes `h(inSpace, outSpace, x)`, `h(inSpace, x)`, or `h(x)`, whichever it needs, told apart by the count of its arguments, and a process model's function the same with `dt` after:

<!-- snippet: tests/pages/measurement_models.cpp function -->
```cpp
auto const range = Emrys::measurementModel(
    []<typename T>(auto const & inSpace, auto const & x) {
        // a scalar, in the input's scalar
        return T{Emrys::block<Position>(inSpace, x).norm()};
    },
    Emrys::reads(Emrys::path<Position>),
    Emrys::writes(Emrys::path<Range>),  // optional for a model used alone
    Emrys::additiveNoise(rangeNoise));
auto const updated =
    filter.update(Emrys::observe(Emrys::methods::unscented(), range, z));
```

The method, made by its factory in `Emrys::methods` (`linearized()`, `unscented()`, `cubature()`, `sphericalSimplex()`, `gaussHermite()`, `iterated()`, and `spread()`, which gives a sigma-point rule other axes), is chosen per measurement, so one filter can take a range by linearization and a range-bearing measurement by sigma points. The propagation uses the filter's own method, the third argument of `KalmanFilter{model, prior, method}`. A measurement in a periodic space, such as a bearing, names that space with `writes()` or `outputSpace()`, and its residuals then wrap. `Emrys::blockwise(range, bearing)` measures both side by side, the output `Composite<Range, Bearing>`. Noise that passes through the function, such as a range's scale error, is an input the model reads and the call gives, `observe(method, model, z, GaussianParams<ScaleNoise>{...})`; a model that names it in `affine()` has it carried exactly by every sigma-point method.

A measurement model is a value that holds its function and its noise, so a measurement whose geometry changes, such as one taken from a moving platform or between two moving receivers, is made by a new model at each time, its function capturing that time's positions:

<!-- snippet: tests/pages/measurement_models.cpp tdoa tdoa-update -->
```cpp
auto tdoa(Eigen::Vector3d const & a1, Eigen::Vector3d const & a2) {
    // The difference of the ranges to two receivers, which the function
    // captures.
    auto const difference = [a1, a2](auto const & inSpace, auto const & x) {
        auto const position = Emrys::block<Position>(inSpace, x);
        return (position - a1).norm() - (position - a2).norm();
    };
    return Emrys::measurementModel(
        difference,
        Emrys::reads(Emrys::path<Position>),
        Emrys::additiveNoise(noise));
}

auto const updated = filter.update(
    Emrys::observe(Emrys::methods::unscented(), tdoa(a1, a2), z));
```

## Reading part of a repeated block

A model reads part of a repeated block by selecting its repetitions in `reads()`. `path<Landmarks>[k]` is landmark `k`, read as one `Landmark`, so a sigma-point method spreads its points over the vehicle and that landmark alone, however many landmarks the state holds. A sequence, `path<Landmarks>[Eigen::seqN(first, n)]`, or a list, `path<Landmarks>[seen]`, is read as a `Landmarks` with that count, in the order given, so `block<Landmarks>(inSpace, x, i)` is the `i`th landmark read, and a function written for every landmark works on some of them. The model holds the selection, so it is made for each sighting, as `tdoa()` is:

<!-- snippet: tests/pages/measurement_models.cpp sighting sighting-update -->
```cpp
auto sighting(Eigen::Index k) {
    auto const rangeBearing =
        []<typename T>(auto const & inSpace, auto const & x) {
            using Emrys::block;
            // The one landmark that reads() selects.
            Emrys::DifferenceVector<Position, T> const offset =
                block<Landmark>(inSpace, x) - block<Position>(inSpace, x);
            auto const direction = Emrys::ValueVector<Heading, T>{
                Emrys::atan2Of<T>(offset(1), offset(0))};
            Emrys::DifferenceVector<Heading, T> const bearing =
                Emrys::minus<Heading>(direction, block<Heading>(inSpace, x));
            return Emrys::ValueVector<RangeBearing, T>{
                T(offset.norm()),
                bearing(0)};
        };
    return Emrys::measurementModel(
        rangeBearing,
        Emrys::reads(
            Emrys::path<Position>,
            Emrys::path<Heading>,
            Emrys::path<Landmarks>[k]),
        Emrys::outputSpace(RangeBearing{}),
        Emrys::additiveNoise(noise));
}

auto const updated = filter.update(
    Emrys::observe(Emrys::methods::unscented(), sighting(k), z));
```

[landmarks.cpp](../examples/landmarks.cpp) runs it, a vehicle sighting one landmark a step. A function that is affine in the landmark given the vehicle names it, `affine(path<Landmark>)`, and the points then spread over the vehicle alone. A selection whose blocks have no tag of their own, or two selections of one block, are read under names: `on<From>(path<Fleet>[i])` and `on<To>(path<Fleet>[j])`. `blockwise()` reads each name once, so two parts that sight two landmarks read them under two names, and two parts that read a landmark under one name must select the same one, which is asserted when the blockwise model meets a state. `on<Path>(model)` keeps the selections of the model it places. The parts of one blockwise model read no coordinate twice, so a part that reads `path<Landmarks>[k]` cannot stand beside one that reads all of `path<Landmarks>`. A process model writes a selection as it reads one, `writes(path<Fleet>[k])`, so a part that moves vehicle `k` stands beside one that carries the rest, `writes(path<Fleet>[others])`. A model written for one vehicle is placed on vehicle `k` by the same path value, `on(path<Fleet>[k], steered)`, and on each of the others by `onEach(path<Fleet>[others], cruising)`. Values are placed the same way: a sensor that reads the landmarks seen, in their order, is `affine(onEach(path<Landmarks>[seen], h), on<Position>(-h))`, and a prior with its own factor for one landmark is `Factors{..., on(path<Landmarks>[k], factor), onEach(path<Landmarks>[others], prior)}`.

## A model built for each measurement

A model built once covers a measurement that follows the state's counts: `outputSpace(CountFrom<Landmarks, RangeBearings>{})` sizes it, a matrix's `affine()` repeats with a block, and noise placed with `onEach<>()` is placed for each count. What it can't say, it says when built per measurement, sized and with noise computed from that measurement's own data. A round-trip range from a pivot with the time differences at the receivers that heard the dwell has noise correlated through the pivot's timing error, with each error's variance set by its signal-to-noise ratio, so its covariance is $D \Sigma D^T$ for the independent errors $\Sigma$ and the differencing $D$, and its size is the number of receivers that heard it:

<!-- snippet: tests/pages/measurement_models.cpp per-measurement -->
```cpp
auto const ranging = Emrys::measurementModel(
    dwellFunction(dwell),  // reads the receivers that heard it
    Emrys::reads(Emrys::path<Target>, Emrys::path<Receivers>),
    // Composite<RoundTrip, Tdoas>, sized for the dwell
    Emrys::outputSpace(Reading{RoundTrip{}, Tdoas{Tdoa{}, n}}),
    Emrys::additiveNoise(
        Eigen::MatrixXd{d * sigma.asDiagonal() * d.transpose()}));
auto const updated = filter.update(
    Emrys::observe(Emrys::methods::linearized(), ranging, dwell.z));
```

A linear measurement with a fixed and a repeated part whose noise is correlated is a matrix built the same way, for the blocks it reads and that measurement's count.

## A measurement known by its likelihood

A measurement whose error is not Gaussian is a model known by its likelihood, `measurementModel(reads(...), logLikelihood(g))` with `g(inSpace, x, z)` returning $\log p(z \mid x)$, observed without a method, `observe(model, z)`, by the filters that weight points. Give it `sample(g)` too, with `g(inSpace, x, rng)` returning a draw of the observation at `x`, and `simulate()` draws its observations; without it `simulate()` refuses the model.

## Generic functions

`Linearized` differentiates a function by automatic differentiation, so the function must be generic in its scalar type. Write it as a template over the block's type, compute in that type's scalar with `Eigen::numext::sin` and `sqrt` and its angles with `Emrys::atan2Of<T>(y, x)` (`Eigen::numext::atan2` of two dual numbers allocates at each call), and return a concrete `Eigen::Matrix`, not an expression, such as `Emrys::ValueVector<Measurement, T>` for a named output space. Captured constants and known inputs may stay `double`: Eigen mixes them with the dual numbers, so they need no `.cast<T>()`, and a scalar such as `dt` needs no `T(dt)`. A `float` filter is the exception: a `double` vector does not mix with its `float` ones, so hold its constants in `float`. The rest of its measurement is in `float` too, or `update()` does not compile: the observation, the noise, the inputs of the call, and the matrices of `affine()`. Cast a sensor's `double` reading where you observe it, `observe(model, z.cast<float>())`. A function that knows its Jacobian writes it into its output, and its model is given `writesJacobians()`.
