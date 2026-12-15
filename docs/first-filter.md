# A first filter

A Kalman filter on a plain vector needs no names: a model given without `reads()` and `writes()` reads and writes the whole state, and a linear one is given by its matrix. The textbook filter of a position and velocity in the plane is

<!-- snippet: tests/pages/filters.cpp first-filter -->
```cpp
using State = Emrys::Linear<4>;  // x, y, and their rates
auto const motion = Emrys::fixedStep(
    Emrys::processModel(Emrys::affine(F), Emrys::additiveNoise(Q)),
    dt);
auto const fix =
    Emrys::measurementModel(Emrys::affine(H), Emrys::additiveNoise(R));
auto const prior = Emrys::GaussianParams<State>{mean, cov};
auto filter = Emrys::KalmanFilter{motion, prior};
filter.propagate();
auto const updated = filter.update(Emrys::observe(fix, z));
```

with `F` 4 by 4 and `H` 2 by 4, as [linear_kalman.cpp](../examples/linear_kalman.cpp) runs it. That program is [constant_velocity.cpp](../examples/constant_velocity.cpp) with its matrices written out: the same filter, which prints the same results, and only the syntax differs. The space is named once, by the prior, and the filter binds the step to it. A model given its matrix is updated exactly by every method, so its measurement needs none. A nonlinear whole-state model is a function of the whole state, `f(x, dt)` for a process model and `h(x)` for a measurement model, with its noise over the whole state: `processModel(f, continuousNoise(Qc))`, or `additiveNoise(Q)` under `fixedStep()`, and `measurementModel(h, additiveNoise(R))`. Such a model takes no inputs of the call and is neither placed nor put side by side. Once a state has parts that models read apart, name them, as [spaces.md](spaces.md) says.
