# How EmrysFilter's calls are written

An estimator in EmrysFilter is built from calls inside calls, such as `measurementModel(h, reads(...), additiveNoise(on<Range>(R)))`. Each piece of such an expression follows one of a few patterns, and each pattern has one purpose. This page names the patterns, says what each is for, and says how to tell which one a call is. [usage.md](usage.md) lists the pages that show how to build an estimator from them.

## One measurement, taken apart

<!-- snippet: tests/pages/filters.cpp one-measurement-tags one-measurement -->
```cpp
struct Position : Emrys::Linear<2> {};
struct Range : Emrys::Linear<1> {};

auto filter = Emrys::KalmanFilter{motion, prior};

auto const range = Emrys::measurementModel(
    []<typename T>(auto const & inSpace, auto const & x) {
        return T{Emrys::block<Position>(inSpace, x).norm()};
    },
    Emrys::reads(Emrys::path<Position>),
    Emrys::writes(Emrys::path<Range>),
    Emrys::additiveNoise(Emrys::on<Range>(rangeNoise)));

auto const updated =
    filter.update(Emrys::observe(Emrys::methods::unscented(), range, z));
if (!updated) {
    return 1;  // the innovation covariance was not positive definite
}
```

| Piece | Pattern | What it does here |
|---|---|---|
| `Position`, `Range` | Tag | Names a block of the state and the measurement's space |
| `KalmanFilter{motion, prior}` | Braces | Builds a type you name and keep |
| `measurementModel()`, `observe()` | Factory | Builds a value whose type you never write |
| `reads()`, `writes()`, `additiveNoise()` | Named argument | Says which fact of the model its value is |
| `on<Range>()` | Mark | Says which block the noise belongs to |
| `methods::unscented()` | Policy | Chooses how the update is computed |

A combinator, the remaining pattern, would join this model to another: `Emrys::blockwise(range, bearing)` is one measurement model of both.

## Tags

A tag is a type that names a block of a space or an input of a call. You declare one by deriving from a coordinate type, `struct Position : Emrys::Linear<2> {};`, and every other call refers to the block by it: `path<Position>` in `reads()`, `block<Position>(inSpace, x)` in a function, `on<Position>(H)` on a matrix, and `sure<Gyro>(value)` for an input. A path of several tags, `path<Ownship, Position>`, names a block inside a block, and `path<Landmarks>[k]` one repetition of a repeated block. A tag appears between angle brackets, never as a string or an index.

## Braces and factories

A type you name is built with braces on its name. Anything else is built by a function, for one of four reasons.

| How it is built | When | Examples |
|---|---|---|
| Braces on the type's name | The type is one you name and keep: a space, a distribution's parameters, a built-in model, a filter, a monitor, a history | `Emrys::GaussianParams<State>{mean, cov}`, `Emrys::RandomWalk<Bias>{q}`, `Emrys::KalmanFilter{motion, prior}` |
| A function in `Emrys` | Braces cannot build the type: it holds your function, or depends on which arguments you gave | `measurementModel()`, `processModel()`, `observe()`, `sure<Gyro>(v)`, and every named argument, mark, and combinator |
| A static function that returns a `std::expected` | Building can fail on a condition you could not check yourself, such as a matrix that must be positive definite or a chain that must be irreducible | `Emrys::ContinuousTimeMarkovChain<Maneuver>::create(rates)` |
| A static function with a name | The type has several ways to be built that the argument types do not tell apart | `Emrys::Gamma<Speed>::exponential(scale)`, `Emrys::Gamma<Speed>::fromMeanAndStdDev(mean, stdDev)` |
| A function in a policy's namespace | It is a policy (below) | `Emrys::methods::unscented()` |

Hold what a function in `Emrys` returns in `auto const`. A static function is always of a type you name, so its result's type can be written. A condition you can check with one comparison per value, such as a positive variance or a probability between zero and one, is not reported by the build: the constructor asserts it, in a Debug build, and you make sure of it before the call. A condition that takes the library's own computation to check is reported, and a checked build is tested before its value is used:

<!-- snippet: tests/pages/spaces.cpp checked-factory -->
```cpp
auto const made = Emrys::ContinuousTimeMarkovChain<Maneuver>::create(rates);
if (!made) {
    return 1;  // made.error() says what is wrong with the rates
}
auto const & chain = *made;
```

Where a type built with braces has template arguments you write, its scalar is the last of them, `double` unless written, so a `float` filter writes it: `Emrys::GaussianParams<State, float>{mean, cov}` and `Emrys::RandomWalk<Velocity, float>{q}`.

## The arguments of the types built with braces alone

The types below are built with braces and no template arguments, which they deduce from the arguments. The reference documents each constructor, but not the deduction guides that let the braces leave the template arguments out, so this list gives the arguments each type accepts, in order. An argument in brackets may be left out. A method is a policy from `methods`, used for the propagations, and an upkeep a policy from `upkeep`, which the filter runs when you call `maintain()`; where both may be given, either may be given alone, and the filter tells them apart by their types. A chain is a `MarkovChain` or a `ContinuousTimeMarkovChain`, and a motion is one process model or a `byMode<Axis>()` of them.

| Type | Arguments | What they are |
|---|---|---|
| `KalmanFilter`, `SqrtKalmanFilter`, `InfoFilter`, `SqrtInfoFilter`, `UdKalmanFilter` | `{model, prior, [method], [upkeep]}` | The prior is a `GaussianParams`, `SqrtGaussianParams`, `InfoGaussianParams`, `SqrtInfoGaussianParams`, or `UdGaussianParams`, in the order of the filters |
| `KalmanFilter` | `{recursion, prior, [upkeep]}` | A recursion you wrote ([recursions.md](recursions.md)), which holds the model and the method |
| `GaussianMixtureFilter` | `{model, mixture, [method], [upkeep]}` | A `GaussianMixtureParams` |
| `MixtureFilter` | `{model, mixture, [method], [upkeep]}`, `{chain, motion, mixture, [method], [upkeep]}`, `{recursion, mixture, [upkeep]}` | A `MixtureParams`; given a chain and a motion, a mixture of `HybridGaussian` components |
| `ImmFilter` | `{chain, motion, prior, [method], [upkeep]}`, `{model, prior, [method], [upkeep]}`, `{recursion, prior, [upkeep]}` | A `HybridParams`; the model a `SwitchingModel` |
| `AmmFilter` | `{motion, prior, [method], [upkeep]}` | A `HybridParams`; the mode never changes, so no chain is given |
| `ParticleFilter` | `{model, particles, [upkeep]}` | A `ParticleSet` |
| `RbParticleFilter` | `{model, particles, [method], [upkeep]}`, `{chain, motion, particles, [method], [upkeep]}` | A `ParticleGaussianParams`, as `drawParticleGaussian<Block>()` returns |
| `RbPointMassFilter` | `{model, state, [method], [upkeep]}`, `{chain, motion, state, [method], [upkeep]}` | A `GridGaussianParams`, as built below; one with `PerPointCovariance{}` where the model writes the sampled block too |
| `PointMassFilter` | `{grid, [covariance], [upkeep]}`, `{model, grid, [covariance], [upkeep]}`, `{model, grid, covariance, method, [upkeep]}` | A grid of the whole state, as `regularGrid()` returns, which moves only given a model; the covariance `SharedCovariance{}` or `PerPointCovariance{}`, by default the second given a model that moves the state |
| `HiddenMarkovFilter` | `{chain}`, `{chain, prior, [upkeep]}` | A `CategoricalParams`; without it the filter starts from the uniform distribution |
| `FixedPointSmoother` | `{fixed}` | The `GaussianParams` a filter holds at the step to smooth |
| `SwitchingModel` | `{chain, motion}` | The model an `ImmFilter` given a chain and a motion builds |
| `FixedStepModel` | `{model, space, dt, [method], [stepCaches<...>]}` | A space sized at run time; over a fixed-size space, `fixedStep(model, dt)` and the filter binds it. The scalar is `double`. It holds the matrices `stepCaches<...>` names, none by default, and a filter given it adds those its form reads |
| `CategoricalParams` | `{space, logWeights}` | A discrete space, such as `Maneuver{}`, and a log-weight per value; `CategoricalParams<Maneuver>{}` is the uniform distribution |
| `HybridParams` | `{modes, component, [allocator]}`, `{modes, components}` | A `CategoricalParams` over the modes, and one component for every mode or a `std::vector` of one per mode |
| `GridGaussianParams` | `{grid, conditional, [covariance]}` | The grid `regularGrid()` returns; the conditional every cell starts with, a `GaussianParams` over the rest of the state, `RestSpaceOf<State, Block>`, or a `HybridParams` of them; the covariance `SharedCovariance{}`, the default, or `PerPointCovariance{}`, the only one a `HybridParams` takes |
| `Product` | `{space, placed...}`, `{space, Factors{placed...}}` | Factors placed with `on<Block>()` or `onEach<Block>()`, which together cover the space: a distribution, a covariance, a `Variance`, or a `StandardDeviation`, or the arguments of `GaussianParams` |
| `TimeConstant`, `StationaryVariance`, `NaturalFrequency`, `DampingRatio`, `NisThreshold` | `{value}` | A scalar, whose type the value's sets: `NisThreshold{9.21f}` is a `float` |
| `Variance`, `StandardDeviation` | `{value}` | A scalar for every axis, whose type the value's sets, or a vector of one entry per axis |

## Policies

A policy chooses how an algorithm runs, and holds none of your problem's data. Each kind of policy has a lower-case namespace, every policy is made by a function in it, and each kind is given in one place.

| Namespace | Chooses | Given to |
|---|---|---|
| `methods` | How a distribution goes through a function: `linearized()`, `unscented()`, `cubature()`, `iterated(method)` | A Kalman filter's constructor after the prior, for its propagations; `observe()` first, for one measurement |
| `updates` | The form of the covariance update: `standard()`, `joseph()`, `symmetric()`, and `carlson()` for a square-root form | `observe()`, after the observation |
| `reductions` | What a filter keeps of an update's branches: `collapse()`, `select()`, `keep()`, `gate(p)` | `update()`, after the measurement |
| `upkeep` | What is done to a state between steps: `resample(rng)`, `roughen(rng)`, `pruneBelow(p)`, `repairCovariance()` | Called on `filter.state()`, or given last to a filter's constructor and run by `maintain()` |
| `resamplers` | How particles are drawn again | `upkeep::resample()` |
| `execution`, and the standard library's `std::execution` | Whether a loop over points runs on threads | The call that loops, first, as in `upkeep::resample(std::execution::par, rng)` |
| `roots` | The axes sigma points spread along, and the repair of a covariance | `methods::spread(rule, axes)`, `upkeep::repairCovariance(repair)`, and `observe()` after the observation |

## Named arguments

A named argument says which parameter of a call a value fills. `additiveNoise(R)` tells `measurementModel()` that `R` is the noise; without the wrapper the call could not tell what `R` is. A call takes its named arguments in any order, after its positional ones, and each at most once. `batched()` takes the most points the function is given in one call, `batched(4096)`, or none for the library's default.

[lookup.md](lookup.md) lists the named arguments each call takes and the calls each may be given to, in both directions, and is checked against the code. Some go together. A process model gives `reads()` and `writes()` both or neither, and `continuousNoise()` or `additiveNoise()`, not both. `affine()` names items of `reads()`, or holds one matrix over the whole state. `transform()` takes `writes()` or `outputSpace()`. And `linearizedAbout(reference)` is given to a step, `propagate()` or `update()`, or to one measurement, in `observe()`.

A named argument states a fact of your problem, which is what separates it from a policy: `additiveNoise(R)` holds your covariance, and `methods::unscented()` holds nothing of yours. A call that is given an argument it does not take fails to compile with a message that says why.

## Marks

A mark wraps a value whose role the call already knows, and adds one fact about it. In `additiveNoise(on<Range>(R))` the argument is a noise with or without the mark; `on<Range>()` says which block of the measurement it belongs to. The value without its mark is accepted in the same place, with another meaning: `additiveNoise(R)` is the noise of the whole measurement. Each mark answers one question about its value:

| Question | Marks | Wraps | Example |
|---|---|---|---|
| Where does it belong? | `on<Block>()`, `onEach<Block>()` | A matrix, a noise, an offset, a factor of a prior, a path | `affine(on<Position>(H))`, `additiveNoise(onEach<>(R))` |
| Which mode is it for? | `when<Value>()`, `otherwise()` | A model, a noise, or a measurement inside `byMode<Axis>()` | `byMode<Maneuver>(when<Cruise>(cruise), when<Turn>(turn))` |
| What is the same at every point? | `shared()` | A name in `affine()` | `affine(path<Velocity>, shared(path<Scale>))` |
| What else is returned about it? | `withCross()` | An input of `transform()` | `transform(method, f, withCross(state))` |
| What is it linearized about? | `linearizedAbout(reference, input)` | An input of `transform()` | `transform(method, f, linearizedAbout(nominal, state))` |
| How is it held? | `std::cref()` | A noise, a model | `additiveNoise(std::cref(mixture))` |

Inside `byMode<Axis>()` every alternative is labeled, so `when<Value>()` is the one mark that cannot be left off. `std::cref()` is the standard library's: without it the library copies the value, and with it the library holds a reference to a value that must outlive the model or the measurement.

A mark is for a fact that a value usually carries alone. Facts that combine on one value are named arguments of the call that receives it, so a function is never wrapped twice: `measurementModel(h, batched(), writesJacobians(), ...)`, not `batched(writesJacobians(h))`, and `processModel(f, returnsIncrement(), writesJacobians(), ...)`. The two marks that may stack on one input of `transform()` are accepted in either order: `withCross(linearizedAbout(nominal, state))` is `linearizedAbout(nominal, withCross(state))`.

Only the call a mark is given to reads its result: `on<Range>(R)` is not a matrix, and means something only inside `additiveNoise()` and the other calls that place values.

## Combinators

A combinator takes values of one kind and returns a value of that kind, which goes wherever the kind goes. `blockwise(range, bearing)` is a measurement model, and is observed, placed, and given to `blockwise()` again as one.

| Kind | Combinators |
|---|---|
| Model | `blockwise(models...)`, `on<Block>(model)`, `onEach<Block>(model)`, `byMode<Axis>(...)`, `fixedStep(model, dt)`, `withMethod(model, method)` |
| Method | `methods::iterated(method)`, `methods::spread(rule, axes)` |
| Reduction | `reductions::gate(p, inner)` |
| Upkeep | `upkeep::when(predicate, actions...)`, `whenEss()`, `whenSize()`, `sequence(actions...)` |
| Axes | `roots::withFallbacks(axes, fallbacks...)` |

`on<>()` and `linearizedAbout()` are each in two patterns. Around a model it is a combinator, since `on<Ownship>(vehicle)` is a model. Around a matrix or a noise it is a mark, since only the call that receives it can read it. `linearizedAbout(reference)` alone is a named argument of `propagate()` and `observe()`, where the state is linearized; `linearizedAbout(reference, input)` is a mark on one input of `transform()`.

## Values that need names

Where the types of a call's arguments do not say what the values mean, the library names them in one of three ways.

| Spelling | When | Example |
|---|---|---|
| Named arguments | The values are independent facts, each optional, given in many subsets | `processModel(f, reads(...), writes(...), continuousNoise(Qc))` |
| Named functions | A type has a few complete ways to be built, each with a fixed set of required values | `Gamma<Speed>::fromShapeAndScale(shape, scale)`, `Gamma<Speed>::fromMeanAndStdDev(mean, stdDev)`, each named for its values in order |
| Typed values | A fixed list holds values of one type that could be swapped | `OuProcess<Bias>{TimeConstant{tau}, StationaryVariance{s}}` |

## Telling the patterns apart

For a call `wrapper(x)` in an argument list:

1. Is it in a lower-case namespace such as `methods::` or `upkeep::`? It is a policy, or a combinator of policies.
2. Would the call still know what `x` is without the wrapper? If not, it is a named argument, or a labeled alternative of `byMode()`.
3. Is the result a whole value of the kind of `x`, usable wherever that kind is? Then it is a combinator.
4. Otherwise it is a mark: the call reads `x` in the same role, with the fact the mark adds.

A function that takes plain values and returns something a call uses whole, such as `measurementModel()` or `sure<Gyro>(v)`, is a factory.
