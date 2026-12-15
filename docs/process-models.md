# Process models

A process model says how the state moves over a step. It moves the whole state, where a measurement model relates part of the state to an observation, and they are separate kinds of object: a filter owns its process model, and a measurement arrives carrying its own model and noise. This page lists the built-in models, says how to write one of your own and how to place and compose models, and how a propagation is given its inputs.

## The built-in models

A process model writes some blocks of the state from the blocks it reads, and `Emrys::blockwise(models...)` puts models side by side: `ConstantVelocity<Position, Velocity>{q}`, `ConstantAcceleration`, `RandomWalk<B>{q}`, `OrnsteinUhlenbeck<B>{TimeConstant{tau}, StationaryVariance{s}}`, `Constant<B>{}`, and `Zero<B>{variance}` are built in. `OrnsteinUhlenbeck<B, RevertingTo<M>>{TimeConstant{tau}, StationaryVariance{s}}` reverts to a mean instead of zero, the block `M`: read from the state where the state has it, such as a block that `Constant<M>{}` or `RandomWalk<M>{q}` models, and otherwise an input of the call, `Emrys::sure<M>(m)` or a Gaussian over `M`. Their parameters are continuous-time spectral densities, discretized exactly over each step; `Zero` resets its block to zero with its variance over any step, for the block of a switching model's mode in which the quantity is zero. Every coordinate of the state must be written by exactly one model, so a block that doesn't move still needs `Constant` or `RandomWalk`. Motion the library doesn't provide, such as a unicycle or a gyroscope turning an attitude, is a model you write with `Emrys::processModel()` (below). Wrap the model in `Emrys::fixedStep(model, dt)` when the step never changes: the filter it is given computes the process noise over its state's space once, and the transition where the model is affine, and its `propagate()` then takes no step.

The built-in models take their tags as template arguments and the scalar of their parameters last, `double` by default:

<!-- snippet: tests/pages/process_models.cpp built-in-tags built-in -->
```cpp
struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
struct Acceleration : Emrys::Linear<2> {};
struct Bias : Emrys::Linear<1> {};
using State = Emrys::Composite<Position, Velocity, Acceleration, Bias>;

auto const model = Emrys::blockwise(
    Emrys::ConstantAcceleration<Position, Velocity, Acceleration>{0.1},
    Emrys::OrnsteinUhlenbeck<Bias>{
        Emrys::TimeConstant{60.0},
        Emrys::StationaryVariance{0.25}});
auto const propagated =
    Emrys::propagate(Emrys::methods::linearized(), state, model, dt);
```

Whether every coordinate is written exactly once is checked at compile time where the space is fixed-size. The blockwise model's noise is block-diagonal. The exact discretization of the continuous-time kinematic models is that of [Bar-Shalom, Li, and Kirubarajan (2001)](reference/bibliography.md#BarShalom2001).

## Writing a process model

A process model is a function of what it reads, with named arguments that say what it reads and writes:

<!-- snippet: tests/pages/process_models.cpp unicycle -->
```cpp
auto const unicycle = Emrys::processModel(
    // inSpace and outSpace are the spaces that reads() and writes() define;
    // x is a vector in inSpace, read by block; the result is a vector in
    // outSpace, built from zeros<T>(outSpace) and filled by block. T is
    // the scalar of x, which the call supplies, so that Linearized can
    // differentiate the function.
    []<typename T>(
        auto const & inSpace,
        auto const & outSpace,
        auto const & x,
        double dt) {
        using Emrys::block;
        T const heading = block<Heading>(inSpace, x)(0);
        T const distance = dt * block<Speed>(inSpace, x)(0);
        auto const displacement = Emrys::DifferenceVector<Position, T>{
            distance * Eigen::numext::cos(heading),
            distance * Eigen::numext::sin(heading)};
        Emrys::DifferenceVector<Heading, T> const turn =
            dt * block<TurnRate>(inSpace, x);
        auto y = Emrys::zeros<T>(outSpace);
        block<Position>(outSpace, y) = Emrys::plus<Position>(
            block<Position>(inSpace, x),
            displacement);
        block<Heading>(outSpace, y) =
            Emrys::plus<Heading>(block<Heading>(inSpace, x), turn);
        return y;
    },
    Emrys::reads(
        Emrys::path<Position>,
        Emrys::path<Heading>,
        Emrys::path<Speed>,
        Emrys::path<TurnRate>),
    Emrys::writes(Emrys::path<Position>, Emrys::path<Heading>),
    // or additiveNoise(), or neither
    Emrys::continuousNoise(Emrys::on<Heading>(0.01)));
```

`reads()` names what the function reads, blocks of the state or inputs of the call; `writes()` the blocks of the state its result fills, in order; `continuousNoise()` white-noise spectral densities by block of the output, discretized over the step, or `additiveNoise()` the $Q$ of one step, which only `fixedStep(model, dt)` takes: `propagate(dt)` refuses a model with it, or with a part that has it. A function that knows its Jacobian is given `writesJacobians()` beside it, takes its output `y` last, writes `value(y)` and, when `wantsJacobians(y)`, `jacobian(y)` over its input's differences, or by block `jacobian<Name>(y)` when `wantsJacobian<Name>(y)`, each whole, zeros included, and is never differentiated. `affine(path<...>)` names the inputs the function is affine in given the rest, which every sigma-point method then carries exactly rather than spreading points over them; `affine(on<Bias>(H), offset(on<Range>(c)))` gives a constant part the function leaves out, `H` over every row of the output for the input `Bias`, which the function then does not read, and the term `c` by block of the output, or `offset(c)` for all of it. A process model with one propagates only over `fixedStep()`. A model without a function is `affine()` alone, its exact affine map: `measurementModel(affine(on<Position>(H), offset(c)), outputSpace(...), additiveNoise(R))`, `processModel(affine(on<Position>(I), on<Velocity>(dt * I)), writes(path<Position>), noise)`, and `affine(F)` of one matrix for the whole state; `transform(method, affine(...), inputs...)` takes one too. [unicycle.cpp](../examples/unicycle.cpp) and [attitude.cpp](../examples/attitude.cpp) each write one, in the form below, and `processModel()` in `Models/ProcessModel.h` documents the named arguments.

A model whose new values are steps from the old ones can return the steps alone. Given `returnsIncrement()`, the function returns the increment of the blocks it writes, a vector in the differences of `outSpace` that it fills from `zeroDifferences<T>(outSpace)` with `diffBlock<Name>(outSpace, d)`, or one block's difference vector alone, and the library moves each block by it with `plus()`. The model still names each block it writes in `reads()`, as the increment moves the value read. A Jacobian it writes with `writesJacobians()` is the increment's, which the library carries through `plus()`. Beside `batched()` the function writes each point's increment into `values(y)`, a column per point in the differences of `outSpace`. The model takes `writesHessians()` and `affine()` only where every block it writes is linear. The unicycle above is then:

<!-- snippet: tests/pages/process_models.cpp unicycle-increment -->
```cpp
auto const unicycle = Emrys::processModel(
    // The function returns the increment of the blocks writes() names,
    // a vector in outSpace's differences built from
    // zeroDifferences<T>(outSpace) and filled by block;
    // returnsIncrement() applies it to each block with plus().
    []<typename T>(
        auto const & inSpace,
        auto const & outSpace,
        auto const & x,
        double dt) {
        using Emrys::block;
        using Emrys::diffBlock;
        T const heading = block<Heading>(inSpace, x)(0);
        T const distance = dt * block<Speed>(inSpace, x)(0);
        auto const displacement = Emrys::DifferenceVector<Position, T>{
            distance * Eigen::numext::cos(heading),
            distance * Eigen::numext::sin(heading)};
        Emrys::DifferenceVector<Heading, T> const turn =
            dt * block<TurnRate>(inSpace, x);
        auto d = Emrys::zeroDifferences<T>(outSpace);
        diffBlock<Position>(outSpace, d) = displacement;
        diffBlock<Heading>(outSpace, d) = turn;
        return d;
    },
    Emrys::returnsIncrement(),
    Emrys::reads(
        Emrys::path<Position>,
        Emrys::path<Heading>,
        Emrys::path<Speed>,
        Emrys::path<TurnRate>),
    Emrys::writes(Emrys::path<Position>, Emrys::path<Heading>),
    Emrys::continuousNoise(Emrys::on<Heading>(0.01)));
```

A model that sets a block to a value that is not a step from the old one, such as a value read from an input, returns the value as before, and `blockwise()` composes models of both forms. [attitude.cpp](../examples/attitude.cpp) turns a unit quaternion by its increment, which `plus()` applies as $q \otimes \mathrm{Exp}(\delta)$.

The function is differentiated by `methods::linearized()` unless it writes its Jacobian, so it is generic in its scalar, as "Generic functions" in [measurement-models.md](measurement-models.md) says.

## Placing and composing models

A model reads its blocks by name wherever they sit in the state, so one model serves every place that has them. `Emrys::blockwise(models...)` puts models side by side, each writing its own blocks: `blockwise(unicycle, Emrys::RandomWalk<Speed>{0.1}, Emrys::RandomWalk<TurnRate>{0.01})`. `Emrys::on<Ownship>(vehicle)` places a model on the block `Ownship`, prefixing every path into the state it reads and writes, so two vehicles are `blockwise(on<Ownship>(vehicle), on<Target>(vehicle))`. Any other path the model reads is kept as it is, with its selection: it is read from the state where the state has it, so a model on one vehicle may read another, `path<Fleet>[0]`, and is otherwise an input by its tag, shared by both, unless renamed: `on<Target>(vehicle, on<TargetForce>(path<SpecificForce>))` reads the target's force from the argument tagged `TargetForce`. `Emrys::onEach<Fleet>(vehicle)` places one copy on every repetition of a `Repeated` block, each with its own noise; an input renamed to a `Repeated` tag has a value per repetition.

## Inputs

An input of a propagation is a block the model names in `reads()` that the state lacks, such as a gyroscope's reading `struct Gyro : Linear<3> {}`. The arguments to `propagate()` after the step give each by its tag: a known control as `Emrys::sure<Gyro>(value)`, or an uncertain input, such as an inertial reading with its noise, as a Gaussian over its tag, `GaussianParams<Gyro>{...}`, whose uncertainty is carried through the dynamics. The function reads either with `block<Gyro>(inSpace, x)`. Here a velocity is driven by a measured specific force and known gravity, where a built-in model would have modeled the acceleration:

<!-- snippet: tests/pages/process_models.cpp input-tags inputs -->
```cpp
struct SpecificForce : Emrys::Linear<2> {};
struct Gravity : Emrys::Linear<2> {};

auto const driven = Emrys::processModel(
    []<typename T>(
        auto const & inSpace,
        auto const & outSpace,
        auto const & x,
        double dt) {
        using Emrys::block;
        Emrys::DifferenceVector<Velocity, T> const a =
            block<SpecificForce>(inSpace, x) + block<Gravity>(inSpace, x);
        auto y = Emrys::zeros<T>(outSpace);
        block<Position>(outSpace, y) = block<Position>(inSpace, x)
                                     + dt * block<Velocity>(inSpace, x)
                                     + (dt * dt / 2) * a;
        block<Velocity>(outSpace, y) = block<Velocity>(inSpace, x) + dt * a;
        return y;
    },
    Emrys::reads(
        Emrys::path<Position>,
        Emrys::path<Velocity>,
        Emrys::path<SpecificForce>,
        Emrys::path<Gravity>),
    Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>));
auto const propagated = Emrys::propagate(
    Emrys::methods::unscented(),
    state,
    Emrys::blockwise(driven, Emrys::RandomWalk<Bias>{1e-8}),
    0.1,
    accelerometer,
    Emrys::sure<Gravity>(g));
```

## Time

`propagate()` takes a step in any time type: a scalar in the models' unit, usually seconds, or a `std::chrono::duration`. A filter's `propagate(dt)`, the free `propagate()`, a `FixedStepModel`, and a `ContinuousTimeMarkovChain` take their step as any `TimeStep` and convert it once, at that boundary, to their own `Scalar`; everything below, a process model's blocks included, takes a `Scalar`, so a `float` filter does its time arithmetic in `float`:

<!-- snippet: tests/pages/process_models.cpp time-steps -->
```cpp
using namespace std::chrono_literals;
filter.propagate(0.01);  // in the unit of the model's parameters
filter.propagate(10ms);  // 0.01 seconds: 10 / 1000 in the filter's scalar
```

- A floating-point number is taken as it is, converted to the scalar with `Scalar(dt)`. The scalar itself, such as an autodiff or multiprecision type, passes through unchanged.
- A `std::chrono::duration` converts to seconds as its count times its period, computed in the scalar: `Scalar(count)` divided by the period's denominator, or times its numerator. An integer clock is a duration with its own period, such as `std::chrono::duration<std::int64_t, std::ratio<1, 90000>>`, and converts the same way.
- An integer is not a time step: it would read as a time where a count of steps was meant. A fixed-step model advances by a count as `propagate(Steps{n})`.
- Another type becomes one by specializing `TimeTraits`, in a unit it chooses.

The library does no arithmetic that needs a unit of time: a block combines the step with its own continuous-time parameters, such as a spectral density, a time constant, or a chain's rates, so the step must be in the unit those are in, whatever it is. A duration is the one case where the library converts, and it converts to seconds, the unit `std::chrono` states every period in: a model stepped by durations has its parameters per second. Passing a duration to a model whose parameters are per hour gives wrong results the library cannot see.

`dt` reaches a model's function in the filter's scalar, converted once from whatever `TimeStep` the caller passed, so a `float` filter's models compute in `float`. It is in the unit of the models' continuous-time parameters, seconds when it was a `std::chrono` duration. The function is generic in the scalar of `x`, which the `Linearized` method differentiates automatically, or writes its Jacobian with its value (`writesJacobians()`), as the built-in models do, so that `Linearized` propagates them with no differentiation.
