# Process models

A process model says how the state moves over a step. It moves the whole state, where a measurement model relates part of the state to an observation, and they are separate kinds of object: a filter owns its process model, and a measurement arrives carrying its own model and noise. This page lists the built-in models, says how to write one of your own and how to place and compose models, and how a propagation is given its inputs.

## The built-in models

A process model writes some blocks of the state from the blocks it reads, and `Emrys::blockwise(models...)` puts models side by side: `ConstantVelocity<Position, Velocity>{q}`, `ConstantAcceleration`, `RandomWalk<B>{q}`, `OuProcess<B>{TimeConstant{tau}, StationaryVariance{s}}`, `DampedOscillator<B, R>{NaturalFrequency{w0}, DampingRatio{zeta}, StationaryVariance{s}}`, `Constant<B>{}`, and `Zero<B>{variance}` are built in. `Emrys::ouCascade(items...)` stacks `OuProcess` blocks that each revert to the next, `DampedOscillator` gives a block whose correlation swings past zero, and `ColoredNoise` holds a sum of these as one block (all below). Their parameters are continuous-time spectral densities, discretized exactly over each step; `Zero` resets its block to zero with its variance over any step, for the block of a switching model's mode in which the quantity is zero. Every coordinate of the state must be written by exactly one model, so a block that doesn't move still needs `Constant` or `RandomWalk`. Motion the library doesn't provide, such as a unicycle or a gyroscope turning an attitude, is a model you write with `Emrys::processModel()` (below). Wrap the model in `Emrys::fixedStep(model, dt)` when the step never changes: the filter it is given computes the process noise over its state's space once, and the transition where the model is affine, and its `propagate()` then takes no step.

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
    Emrys::OuProcess<Bias>{
        Emrys::TimeConstant{60.0},
        Emrys::StationaryVariance{0.25}});
auto const propagated =
    Emrys::propagate(Emrys::methods::linearized(), state, model, dt);
```

Whether every coordinate is written exactly once is checked at compile time where the space is fixed-size. The blockwise model's noise is block-diagonal. The exact discretization of the continuous-time kinematic models is that of [Bar-Shalom, Li, and Kirubarajan (2001)](reference/bibliography.md#BarShalom2001).

A block that reverts to a mean instead of zero, such as a bias that wanders about an offset that drifts in turn, is `Emrys::ouCascade(items...)`. Each item but the last is an `OuProcess` model of one block, and reverts to the block of the item after it. The last item says what the last layer reverts to: zero, where it is an `OuProcess` model too; a block read from the state where the state has it and otherwise an input of the call, `Emrys::path<M>`, given as `Emrys::sure<M>(m)` or a Gaussian over `M`; or the block of a `RandomWalk` or a `Constant`, which the cascade also writes:

<!-- snippet: tests/pages/process_models.cpp ou-cascade-tags ou-cascade -->
```cpp
struct Bias : Emrys::Linear<1> {};
struct Drift : Emrys::Linear<1> {};
struct Offset : Emrys::Linear<1> {};
using State = Emrys::Composite<Bias, Drift, Offset>;

auto const bias = Emrys::ouCascade(
    Emrys::OuProcess<Bias>{
        Emrys::TimeConstant{60.0},
        Emrys::StationaryVariance{0.25}},
    Emrys::OuProcess<Drift>{
        Emrys::TimeConstant{600.0},
        Emrys::StationaryVariance{0.04}},
    Emrys::RandomWalk<Offset>{1e-6});
auto const propagated =
    Emrys::propagate(Emrys::methods::linearized(), state, bias, dt);
```

The cascade is discretized as one process, exactly: each block's noise includes what the blocks below it add over the step, and the noises of the blocks are correlated. Each `StationaryVariance` is the variance of its block about the next block held fixed. A block named by `path<M>` is held fixed over the step, which is exact where `M` is an input of the call or a block that `Constant` writes; where another model in a `blockwise()` moves `M`, the step is right only to first order in $\Delta t / \tau$, so put that model at the bottom of the cascade instead.

`OuProcess` and its cascades have real poles only: their correlations are positive and fall as the lag grows, and an `OuProcess` path is rough, with no rate. A quantity whose correlation swings negative, or whose spectrum has a peak, such as structural vibration or a sensor error with a periodic part, is `Emrys::DampedOscillator<Value, Rate>`, the stochastic damped harmonic oscillator $x'' + 2 \zeta \omega_0 x' + \omega_0^2 x = w$ on a block and its rate, given its natural frequency $\omega_0$, its damping ratio $\zeta$, and the stationary variance of the value:

<!-- snippet: tests/pages/process_models.cpp damped-oscillator-tags damped-oscillator -->
```cpp
struct Bias : Emrys::Linear<1> {};
struct BiasRate : Emrys::Linear<1> {};
using State = Emrys::Composite<Bias, BiasRate>;

// A bias with a period near 10 s, lightly damped, of standard
// deviation 0.5.
auto const bias = Emrys::DampedOscillator<Bias, BiasRate>{
    Emrys::NaturalFrequency{0.63},
    Emrys::DampingRatio{0.1},
    Emrys::StationaryVariance{0.25}};
auto const propagated =
    Emrys::propagate(Emrys::methods::linearized(), state, bias, dt);
```

Below $\zeta = 1$ the correlation is $\sigma^2 e^{-\zeta \omega_0 |\tau|} (\cos \omega_d \tau + \frac{\zeta \omega_0}{\omega_d} \sin \omega_d |\tau|)$ with $\omega_d = \omega_0 \sqrt{1 - \zeta^2}$: it swings past zero once a period, and the smaller $\zeta$, the longer it rings and the sharper the spectrum's peak near $\omega_d$. From $\zeta = 1$ up the correlation no longer swings, and falls smoothly, flat at zero lag. Choose it over `OuProcess` when the correlation swings or the value is smooth with its rate a block of the state; an `OuProcess` takes one block fewer. The step is the exact discretization of the spring model of [Särkkä and Solin (2019)](reference/bibliography.md#Sarkka2019), for every $\zeta$ and step; over a step far shorter than $1 / \omega_0$ the value's noise loses its digits, in float all of them ([#163](https://github.com/emrys-math/emrys-filter/issues/163)).

### Colored noise

A sensor's error is often a sum of such processes: a bias that wanders slowly, a part that reverts over seconds, a vibration. Each needs its own states, a block for an `OuProcess`, two for a `DampedOscillator`, yet none of them is read alone, only their sum. `Emrys::ColoredNoiseStates<N, Kinds...>` is the space of those states, the base of a tag of your own, and `Emrys::ColoredNoise<Tag>` is its process model, the shaping filter of [Gelb (1974)](reference/bibliography.md#Gelb1974): it takes one piece of each kind the tag lists, in order, each one of the built-in models written with no block:

<!-- snippet: tests/pages/colored_noise.cpp colored-noise-tags colored-noise -->
```cpp
struct Rate : Emrys::Linear<1> {};
// A gyroscope's error: a slow wander and a vibration near 1 Hz.
using Wander = Emrys::OuProcess<>;
using Vibration = Emrys::DampedOscillator<>;
struct GyroError : Emrys::ColoredNoiseStates<1, Wander, Vibration> {};
using State = Emrys::Composite<Rate, GyroError>;

auto const gyroError = Emrys::ColoredNoise<GyroError>{
    Wander{Emrys::TimeConstant{100.0}, Emrys::StationaryVariance{1e-4}},
    Vibration{
        Emrys::NaturalFrequency{6.3},
        Emrys::DampingRatio{0.05},
        Emrys::StationaryVariance{4e-6}}};
auto const motion =
    Emrys::blockwise(Emrys::RandomWalk<Rate>{1e-3}, gyroError);
// The rate's prior beside the error's stationary one.
auto const prior = Emrys::independent(
    Emrys::GaussianParams<Rate>{
        Emrys::ValueVector<Rate>{0.0},
        Emrys::DifferenceMatrix<Rate>{{1.0}}},
    gyroError.stationary());
auto filter = Emrys::KalmanFilter{motion, prior};

// The gyroscope reads the rate plus the error's output.
auto const gyroscope = Emrys::measurementModel(
    Emrys::affine(
        Emrys::on<Rate>(Eigen::Matrix<double, 1, 1>::Identity()),
        gyroError.output()),
    Emrys::additiveNoise(readingNoise));
filter.propagate(dt);
auto const updated = filter.update(Emrys::observe(gyroscope, z));
```

Each state of a piece is a block of `N` coordinates, which move independently with the same parameters, so one `ColoredNoise` serves the axes of a sensor whose axes err alike. A kind is `RandomWalk<>`, `OuProcess<>`, `DampedOscillator<>`, an `OuCascadeOf<Items...>` of these whose bottom is zero, a `RandomWalk<>`, or a `Constant<>` (`ouCascade()` with its items written with no block), or a `LinearTimeDerivative<A, L>` of fixed size, $x' = A x + L w$ with $w$ white of unit spectral density. The pieces are independent, so the model is their models side by side, the sum of Särkkä and Solin's [Algorithm 12.9](reference/bibliography.md#Sarkka2019), and each piece is discretized exactly, as it is alone.

`output()` is the sum's matrix, placed on the block, for `affine()` beside the other blocks a measurement reads, and `output(x)` is the sum of a value of the block, for a measurement function. Each piece adds its first state, its value, unless it is given as `weighted(piece, w...)`, with a weight for each of its states, as a `DampedOscillator` whose rate also reaches the output, or a `LinearTimeDerivative` whose output is a combination of its states. `stationary()` is the Gaussian of the block in which the noise has run forever, the stationary covariance of each piece, $P_\infty$ of $A P_\infty + P_\infty A^T + L L^T = 0$ (Särkkä and Solin's (6.69)): start the filter there rather than at a guess, or the filter believes the error is better known than it is. A `RandomWalk<>` has no stationary covariance, nor has a cascade whose bottom walks or is constant, so a `ColoredNoise` with one of those has no `stationary()`; give that part its prior yourself. `Piece<K>` of the tag names the states of the `K`-th piece, `path<GyroError, GyroError::Piece<1>>`, for reading them in a diagnosis.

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

A model given by a differential equation returns the time derivative of the blocks it writes. Given `returnsTimeDerivative()`, the function returns $\dot x = f(x)$, a vector in the differences of `outSpace` filled as an increment is, and takes no `dt`; the library integrates it over the step by the classical fourth-order Runge-Kutta method, each stage's blocks moved by `plus()`, in one step of the integrator or, given `IntegrationStep{h}`, in equal steps no longer than `h`. Every other block the model reads, such as `Speed` below, holds its value over the step, as another model's block does in `blockwise()`. A Jacobian it writes with `writesJacobians()` is the derivative's, $\partial f / \partial x$, which the library carries through the integrator's stages. The model takes no `batched()`, `writesHessians()`, or `affine()`. The unicycle above is then:

<!-- snippet: tests/pages/process_models.cpp unicycle-derivative -->
```cpp
auto const unicycle = Emrys::processModel(
    // The function returns the time derivative of the blocks writes()
    // names, a vector in outSpace's differences, and takes no dt; the
    // library integrates it over the step by RK4, here in steps no
    // longer than 0.1, each stage's blocks moved by plus().
    []<typename T>(
        auto const & inSpace,
        auto const & outSpace,
        auto const & x) {
        using Emrys::block;
        using Emrys::diffBlock;
        T const heading = block<Heading>(inSpace, x)(0);
        T const speed = block<Speed>(inSpace, x)(0);
        auto d = Emrys::zeroDifferences<T>(outSpace);
        diffBlock<Position>(outSpace, d) =
            Emrys::DifferenceVector<Position, T>{
                speed * Eigen::numext::cos(heading),
                speed * Eigen::numext::sin(heading)};
        diffBlock<Heading>(outSpace, d) = block<TurnRate>(inSpace, x);
        return d;
    },
    Emrys::returnsTimeDerivative(Emrys::IntegrationStep{0.1}),
    Emrys::reads(
        Emrys::path<Position>,
        Emrys::path<Heading>,
        Emrys::path<Speed>,
        Emrys::path<TurnRate>),
    Emrys::writes(Emrys::path<Position>, Emrys::path<Heading>),
    Emrys::continuousNoise(Emrys::on<Heading>(0.01)));
```

The step's error falls as the fourth power of the integrator's step, where a function that adds `dt` times the derivative, as the unicycle above does, has an error of the first order.

### Continuous time

A model given `returnsTimeDerivative()` is in continuous time, $\dot x = f(x) + L(x) w$ with $w$ white noise, and each method propagates it by its own continuous-discrete filter. `methods::linearized()` integrates the transition and the covariance equation $\dot Q = A Q + Q A^T + L Q_c L^T$ through the integrator's stages, the continuous-discrete extended Kalman filter. Every other transform method, `unscented()`, `cubature()`, and the rest, integrates the differential equations of the mean and the covariance by the same stages, each stage's expectations by the method; `propagateJoint()` gives the cross-covariance with the prior beside them, which the smoothers read. `simulate()` and a particle filter's `propagate(dt, rng)` draw by the Euler-Maruyama method in the integrator's steps. `Emrys::discretized(model)` is the same model as an ordinary step, the integrator's step with its integrated $Q$, whose sigma points move through the step as any model's do; `blockwise()`, `on<...>()`, `fixedStep()`, a particle filter's `step()`, and the Cramér-Rao bound take a model in this form, and refuse the continuous-time one at compile time, as `methods::iterated()` does. A model in continuous time therefore writes every block of the state, as the vehicle below does.

Noise that enters through a gain that depends on the state is an input of the function under a tag of its own, which no state holds. The model reads it in `reads()`, names it in `affine()`, and gives its spectral density in `continuousNoise()`; the library calls the function with the noise at zero, so that its value is $f(x)$ and its Jacobian's columns of the tag are $L(x)$:

<!-- snippet: tests/pages/process_models.cpp input-noise-tag input-noise -->
```cpp
struct Slip : Emrys::Linear<1> {};

auto const vehicle = Emrys::processModel(
    []<typename T>(
        auto const & inSpace,
        auto const & outSpace,
        auto const & x) {
        using Emrys::block;
        using Emrys::diffBlock;
        T const heading = block<Heading>(inSpace, x)(0);
        T const speed = block<Speed>(inSpace, x)(0);
        auto d = Emrys::zeroDifferences<T>(outSpace);
        diffBlock<Position>(outSpace, d) =
            Emrys::DifferenceVector<Position, T>{
                speed * Eigen::numext::cos(heading),
                speed * Eigen::numext::sin(heading)};
        // The slip, white noise, turns the heading by a gain of the
        // speed: its column of the Jacobian is L(x).
        diffBlock<Heading>(outSpace, d) =
            block<TurnRate>(inSpace, x) + speed * block<Slip>(inSpace, x);
        // The speed and the turn rate are random walks: their
        // derivatives are zero but for the noise on them.
        return d;
    },
    Emrys::returnsTimeDerivative(Emrys::IntegrationStep{0.1}),
    Emrys::reads(
        Emrys::path<Position>,
        Emrys::path<Heading>,
        Emrys::path<Speed>,
        Emrys::path<TurnRate>,
        Emrys::path<Slip>),
    Emrys::writes(
        Emrys::path<Position>,
        Emrys::path<Heading>,
        Emrys::path<Speed>,
        Emrys::path<TurnRate>),
    Emrys::affine(Emrys::path<Slip>),
    Emrys::continuousNoise(
        Emrys::on<Slip>(0.001),
        Emrys::on<Speed>(0.1),
        Emrys::on<TurnRate>(0.01)));
```

<!-- snippet: tests/pages/process_models.cpp continuous-time -->
```cpp
// The continuous-discrete unscented Kalman filter: the mean and the
// covariance by their differential equations, integrated by the same
// RK4 stages, each stage's expectations by the unscented transform.
auto const moments =
    Emrys::propagate(Emrys::methods::unscented(), state, vehicle, 0.5);
// The RK4 step as an ordinary model, its sigma points moved through
// the step; blockwise() and fixedStep() take a model in this form.
auto const points = Emrys::propagate(
    Emrys::methods::unscented(),
    state,
    Emrys::discretized(vehicle),
    0.5);
```

The library reads the equation in Itô's sense. An equation in Stratonovich's sense, as physics often writes one, is the Itô equation whose drift adds $\tfrac{1}{2} \sum_j (\partial L_{\cdot j} / \partial x) \, L_{\cdot j} \, Q_{c,jj}$ for a diagonal $Q_c$; the function adds that term itself, since the library never differentiates $L$. Where $L$ does not depend on the state, the two readings agree.

A linear time-invariant model over the whole state, $\dot x = A x + L w$, is `linearTimeDerivative(A, L)`, or `linearTimeDerivative(A)` with the noise on the state's own coordinates. Its step is $e^{A \Delta t} x$ and its $Q$ Van Loan's, both exact over any step, and it is an ordinary model that every propagation takes:

<!-- snippet: tests/pages/process_models.cpp linear-time-derivative -->
```cpp
// Constant velocity, dx/dt = A x + L w, w the white acceleration.
Eigen::Matrix4d a = Eigen::Matrix4d::Zero();
a.topRightCorner<2, 2>() = Eigen::Matrix2d::Identity();
Eigen::Matrix<double, 4, 2> l = Eigen::Matrix<double, 4, 2>::Zero();
l.bottomRows<2>() = Eigen::Matrix2d::Identity();
auto const cv = Emrys::processModel(
    Emrys::linearTimeDerivative(a, l),
    Emrys::continuousNoise(
        Eigen::Matrix2d{0.1 * Eigen::Matrix2d::Identity()}));
```

A model that sets a block to a value that is not a step from the old one, such as a value read from an input, returns the value as before, and `blockwise()` composes it with a model that returns an increment, or with `discretized()` of one that returns a time derivative. [attitude.cpp](../examples/attitude.cpp) turns a unit quaternion by its increment, which `plus()` applies as $q \otimes \mathrm{Exp}(\delta)$.

The function is differentiated by `methods::linearized()` unless it writes its Jacobian, so it is generic in its scalar, as "Generic functions" in [measurement-models.md](measurement-models.md) says.

## Placing and composing models

A model reads its blocks by name wherever they sit in the state, so one model serves every place that has them. `Emrys::blockwise(models...)` puts models side by side, each writing its own blocks: `blockwise(unicycle, Emrys::RandomWalk<Speed>{0.1}, Emrys::RandomWalk<TurnRate>{0.01})`. `Emrys::on<Ownship>(vehicle)` places a model on the block `Ownship`, prefixing every path into the state it reads and writes, so two vehicles are `blockwise(on<Ownship>(vehicle), on<Target>(vehicle))`. Any other path the model reads is kept as it is, with its selection: it is read from the state where the state has it, so a model on one vehicle may read another, `path<Fleet>[0]`, and is otherwise an input by its tag, shared by both, unless renamed: `on<Target>(vehicle, on<TargetForce>(path<SpecificForce>))` reads the target's force from the argument tagged `TargetForce`. `Emrys::onEach<Fleet>(vehicle)` places one copy on every repetition of a `Repeated` block, each with its own noise; an input renamed to a `Repeated` tag has a value per repetition.

## Inputs

An input of a propagation is a block the model names in `reads()` that the state lacks, such as a gyroscope's reading `struct Gyro : Linear<3> {}`. The arguments to `propagate()` after the step give each by its tag: a known control as `Emrys::sure<Gyro>(value)`, or an uncertain input, such as an inertial reading with its noise, as a Gaussian over its tag, `GaussianParams<Gyro>{...}`, whose uncertainty is carried through the dynamics. A particle filter also takes an input that is not Gaussian, such as a mixture's density, and draws it once per particle ([particle-filters.md](particle-filters.md)). The function reads either with `block<Gyro>(inSpace, x)`. Here a velocity is driven by a measured specific force and known gravity, where a built-in model would have modeled the acceleration:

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

A noisy input that also enters a measurement, such as odometry that a wheel-slip sensor reads too, is not given to `propagate()` and again to `observe()`: the two calls take it as two independent draws and count it twice. `KalmanFilter::step(dt, measurement, inputs...)` propagates and updates in one call, the propagation by the filter's method and the update by the measurement's, and carries each uncertain input with the state through the update, so a measurement model that names it in `reads()` sees its correlation with the propagated state. Process noise correlated with measurement noise is the same case: give both noises as one input, with their cross-covariance, and let the process model add its part to the blocks it writes and the measurement model its part to its output. In `InfoFilter` and `SqrtInfoFilter` the measurement keeps noise of its own, whose inverse their update takes: carry the process noise $w$ alone, and write the measurement noise as $S^T Q^{-1} w$, read from the input, plus its own noise of covariance $R - S^T Q^{-1} S$. A step that carries an input needs a `Composite` state, in any of the Gaussian forms; with no uncertain input, `step()` is `propagate()` and then `update()`. `ParticleFilter::step()` carries the input in each particle's draws, drawing it beside the process noise and weighting the particle by the measurement at its move and the input drawn, from a proposal that uses the measurement unless the filter is unguided, and `RbParticleFilter::step()` carries it in each particle's Gaussian over the rest, as the Kalman filter carries it in its state (decisions.md [carried-inputs]). Their `auxiliaryStep()` takes sure inputs alone.

<!-- snippet: tests/pages/process_models.cpp shared-input -->
```cpp
// The process noise on the position and the velocity, then the fix's.
struct Noises : Emrys::Linear<3> {};
Eigen::Vector2d const s{0.002, 0.01};  // E[w v^T]
Emrys::DifferenceMatrix<Noises> noise =
    Emrys::DifferenceMatrix<Noises>::Zero();
noise.topLeftCorner<2, 2>() = Eigen::Matrix2d{{1e-4, 0.0}, {0.0, 0.01}};
noise.topRightCorner<2, 1>() = s;
noise.bottomLeftCorner<1, 2>() = s.transpose();
noise(2, 2) = 0.04;
auto const noises = Emrys::GaussianParams<Noises>{noise};

auto const motion = Emrys::processModel(
    []<typename T>(
        auto const & inSpace,
        auto const & outSpace,
        auto const & x,
        double dt) {
        using Emrys::block;
        auto const w = block<Noises>(inSpace, x);
        auto y = Emrys::zeros<T>(outSpace);
        block<Position>(outSpace, y) = block<Position>(inSpace, x)
                                     + dt * block<Velocity>(inSpace, x)
                                     + w.template head<1>();
        block<Velocity>(outSpace, y) =
            block<Velocity>(inSpace, x) + w.template segment<1>(1);
        return y;
    },
    Emrys::reads(
        Emrys::path<Position>,
        Emrys::path<Velocity>,
        Emrys::path<Noises>),
    Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>));
auto const fix = Emrys::measurementModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x) {
        using Emrys::block;
        return Eigen::Vector<T, 1>{
            block<Position>(inSpace, x)(0) + block<Noises>(inSpace, x)(2)};
    },
    Emrys::reads(Emrys::path<Position>, Emrys::path<Noises>));

auto filter = Emrys::KalmanFilter{motion, prior};
auto const stepped = filter.step(
    0.1,
    Emrys::observe(Emrys::methods::linearized(), fix, z),
    noises);
if (!stepped) {
    // The innovation covariance was not positive definite, and the
    // state is the propagation.
    return;
}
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
