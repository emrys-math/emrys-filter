# Process models

A process model says how the state moves over a step. This page lists the built-in models, says how to write one of your own and how to place and compose models, and how a propagation is given its inputs.

## The built-in models

A process model writes some blocks of the state from the blocks it reads, and `Emrys::blockwise(models...)` puts models side by side: `ConstantVelocity<Position, Velocity>{q}`, `ConstantAcceleration`, `RandomWalk<B>{q}`, `OrnsteinUhlenbeck<B>{TimeConstant{tau}, StationaryVariance{s}}`, `Constant<B>{}`, and `Zero<B>{variance}` are built in. `OrnsteinUhlenbeck<B, RevertingTo<M>>{TimeConstant{tau}, StationaryVariance{s}}` reverts to a mean instead of zero, the block `M`: read from the state where the state has it, such as a block that `Constant<M>{}` or `RandomWalk<M>{q}` models, and otherwise an input of the call, `Emrys::sure<M>(m)` or a Gaussian over `M`. Their parameters are continuous-time spectral densities, discretized exactly over each step; `Zero` resets its block to zero with its variance over any step, for the block of a switching model's mode in which the quantity is zero. Every coordinate of the state must be written by exactly one model, so a block that doesn't move still needs `Constant` or `RandomWalk`. Motion the library doesn't provide, such as a unicycle or a gyroscope turning an attitude, is a model you write with `Emrys::processModel()` (below). Wrap the model in `Emrys::fixedStep(model, dt)` when the step never changes: the filter it is given computes the process noise over its state's space once, and the transition where the model is affine, and its `propagate()` then takes no step.

## Writing a process model

A process model is a function of what it reads, with named arguments that say what it reads and writes:

```cpp
auto const unicycle = Emrys::processModel(
    // in and out are the spaces that reads() and writes() define; x is a
    // vector in in, read by block; the result is a vector in out, built from
    // zeros<T>(outSpace) and filled by block. T is the scalar of x, which the call
    // supplies, so that Linearized can differentiate the function.
    []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x,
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
        block<Position>(outSpace, y) =
            Emrys::plus<Position>(block<Position>(inSpace, x), displacement);
        block<Heading>(outSpace, y) =
            Emrys::plus<Heading>(block<Heading>(inSpace, x), turn);
        return y;
    },
    Emrys::reads(Emrys::path<Position>, Emrys::path<Heading>,
                 Emrys::path<Speed>, Emrys::path<TurnRate>),
    Emrys::writes(Emrys::path<Position>, Emrys::path<Heading>),
    // or additiveNoise(), or neither
    Emrys::continuousNoise(Emrys::on<Heading>(0.01)));
```

`reads()` names what the function reads, blocks of the state or inputs of the call; `writes()` the blocks of the state its result fills, in order; `continuousNoise()` white-noise spectral densities by block of the output, discretized over the step, or `additiveNoise()` the $Q$ of one step, which only `fixedStep(model, dt)` takes: `propagate(dt)` refuses a model with it, or with a part that has it. A function that knows its Jacobian is given `writesJacobians()` beside it, takes its output `y` last, writes `value(y)` and, when `wantsJacobians(y)`, `jacobian(y)` over its input's differences, or by block `jacobian<Name>(y)` when `wantsJacobian<Name>(y)`, each whole, zeros included, and is never differentiated. `affine(path<...>)` names the inputs the function is affine in given the rest, which every sigma-point method then carries exactly rather than spreading points over them; `affine(on<Bias>(H), offset(on<Range>(c)))` gives a constant part the function leaves out, `H` over every row of the output for the input `Bias`, which the function then does not read, and the term `c` by block of the output, or `offset(c)` for all of it. A process model with one propagates only over `fixedStep()`. A model without a function is `affine()` alone, its exact affine map: `measurementModel(affine(on<Position>(H), offset(c)), outputSpace(...), additiveNoise(R))`, `processModel(affine(on<Position>(I), on<Velocity>(dt * I)), writes(path<Position>), noise)`, and `affine(F)` of one matrix for the whole state; `transform(method, affine(...), inputs...)` takes one too. [unicycle.cpp](../examples/unicycle.cpp) and [attitude.cpp](../examples/attitude.cpp) each write one, and `processModel()` in `Models/ProcessModel.h` documents the named arguments.

The function is differentiated by `methods::linearized()` unless it writes its Jacobian, so it is generic in its scalar, as "Generic functions" in [measurement-models.md](measurement-models.md) says.

## Placing and composing models

A model reads its blocks by name wherever they sit in the state, so one model serves every place that has them. `Emrys::blockwise(models...)` puts models side by side, each writing its own blocks: `blockwise(unicycle, Emrys::RandomWalk<Speed>{0.1}, Emrys::RandomWalk<TurnRate>{0.01})`. `Emrys::on<Ownship>(vehicle)` places a model on the block `Ownship`, prefixing every path into the state it reads and writes, so two vehicles are `blockwise(on<Ownship>(vehicle), on<Target>(vehicle))`. Any other path the model reads is kept as it is, with its selection: it is read from the state where the state has it, so a model on one vehicle may read another, `path<Fleet>[0]`, and is otherwise an input by its tag, shared by both, unless renamed: `on<Target>(vehicle, on<TargetForce>(path<SpecificForce>))` reads the target's force from the argument tagged `TargetForce`. `Emrys::onEach<Fleet>(vehicle)` places one copy on every repetition of a `Repeated` block, each with its own noise; an input renamed to a `Repeated` tag has a value per repetition.

## Inputs

An input of a propagation is a block the model names in `reads()` that the state lacks, such as a gyroscope's reading `struct Gyro : Linear<3> {}`. The arguments to `propagate()` after the step give each by its tag: a known control as `Emrys::sure<Gyro>(value)`, or an uncertain input, such as an inertial reading with its noise, as a Gaussian over its tag, `GaussianParams<Gyro>{...}`, whose uncertainty is carried through the dynamics. The function reads either with `block<Gyro>(inSpace, x)`.

## Time

`propagate()` takes a step in any time type: a scalar in the models' unit, usually seconds, or a `std::chrono::duration`.
