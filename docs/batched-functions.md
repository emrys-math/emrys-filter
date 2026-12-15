# Functions that take every point at once

A function that costs more per call than per point, such as one that looks up a table, holds a lock, or calls into another runtime or a device, can take every point at once: `batched()`, given to its model, says it takes the points as the columns of a matrix `X` and writes their values into the output `Y` the library provides, `h(inSpace, outSpace, X, Y)`, or for a process model `f(inSpace, outSpace, X, dt, Y)`, with `values(Y)` a column per point (`Batched.h`). It returns nothing the library could size the output by, so its model names the output, with `writes()` or `outputSpace()`.

<!-- snippet: tests/pages/measurement_models.cpp batched -->
```cpp
// The terrain's height below the aircraft, looked up for every point in
// one call.
auto const elevation = Emrys::measurementModel(
    [&](auto const & inSpace, auto const &, auto const & X, auto & Y) {
        auto const position = Emrys::block<Position>(inSpace, X);
        for (Eigen::Index j = 0; j < X.cols(); ++j) {
            Emrys::values(Y)(0, j) = terrain.height(position.col(j));
        }
    },
    Emrys::batched(),
    Emrys::reads(Emrys::path<Position>),
    Emrys::outputSpace(Elevation{}),
    Emrys::additiveNoise(elevationNoise));
```

[terrain_lookup.cpp](../examples/terrain_lookup.cpp) filters such a measurement with a particle filter.

## What a batched function may assume

Column $j$ of what it writes depends only on column $j$ of `X`, and nothing else about the columns is promised: one call may hold the points of several sigma-point sets, mixture components, particles, cells, or repetitions of `onEach()`, in any number up to the size `batched()` is given, `batched(4096)`, 65536 unless given. Under an execution policy other than `Sequential` ([execution.md](execution.md)) the calls may also run at once on several threads, how many there are and which run at once unspecified, so the function must be safe to call from several threads; under `Sequential` they run one at a time on the calling thread. The library calls it through `on()`, `blockwise()`, and `onEach()` as through the model itself. A method that needs its Jacobian takes it from the function, given `writesJacobians()` beside `batched()` and writing `jacobian<Name>(Y, j)` for the blocks `wantsJacobian<Name>(Y)` names, once `jacobian<Name>(Y)` for a block `affine()` names `shared(path<Name>)`, or differentiates it in dual numbers, for which the function takes `X` as `auto const &`:
