# Decisions

The settled decisions behind EmrysFilter: for each, the rule, the reason, the alternatives worth not proposing again, and where the code is. It is written for contributors. How code is written and named is in [style.md](style.md), the planned work in the GitHub issues and [roadmap.md](roadmap.md), and open questions in the review of their area in `docs/guide/`.

How it is kept:

- A decision records a choice: either one with a real alternative that someone could propose again, or one whose reason the code and its documentation don't show. A description of what the library does is not a decision; it belongs in the header's or the module's documentation.
- A decision is named, in kebab case, for its subject (`view-stamp`, `execution-policies`), and cited by its name in brackets, `[view-stamp]`, in headers, tests, and documents. It is added in the commit that implements it, with a row in the index under its group. A name changes only with its subject, and every citation changes with it.
- A decision that changes is rewritten in place, with no note of the change; the commit message gives the reason. A decision that is replaced or no longer records a choice is removed, and its citations are changed in the same commit.
- A decision says what and why: **Rule** (about 15 lines at most), **Why** (about 10), **Rejected** (alternatives someone is likely to propose again, a sentence each), **Evidence** where tests or benchmarks back it, and **Where**. How the code does it belongs in the header's documentation, which cites the decision.

## Index

Read the index, then the decisions your change touches.

| Decision | Rule |
|---|---|
| **Core and cross-cutting** | |
| [allocation](#allocation) | Allocation happens only where it's needed, once, and the caller controls it |
| [forwarded-matrices](#forwarded-matrices) | A function that stores a matrix argument forwards it; one that reads it takes `MatrixBase const &` |
| [output-parameters](#output-parameters) | A function that writes through a matrix argument takes it as a `WritableMatrix` forwarding reference |
| [moved-models](#moved-models) | A model given as a temporary moves once into each object that holds it, and is never copied |
| [embedded-builds](#embedded-builds) | The library builds warning-free, without exceptions, and for Cortex-M |
| [value-preconditions](#value-preconditions) | No floating-point value reaches undefined behavior or a loop that does not end, whether or not an assertion checks it |
| [assumed-preconditions](#assumed-preconditions) | Where an assertion bounds an index that the code then reads or writes memory at, the code assumes the bound with `[[assume]]` on a local value |
| [fallible-steps](#fallible-steps) | A step returns a `std::expected` exactly when it can fail on valid inputs, and generic code tells the two apart at compile time |
| [borrowed-intermediates](#borrowed-intermediates) | Inside a step, intermediates are borrowed; what a step returns is owned or written in place |
| [own-cholesky](#own-cholesky) | A Cholesky factorization is the library's own type, which factorizes a small fixed-size matrix itself, without square roots, and leaves any other to Eigen |
| [execution-policies](#execution-policies) | A loop over a count takes an execution policy as its first argument, `execution::sequential` by default |
| [view-stamp](#view-stamp) | A view checks its parameters' modification stamp when read, in builds with assertions, and no view is made of a temporary; every build keeps the stamp |
| [time-steps](#time-steps) | A time step is any type with a conversion to the filter's scalar, made once, below which time is that scalar |
| [printing-and-simulation](#printing-and-simulation) | Every distribution and filter prints a summary, and simulation draws the truth one step at a time |
| [batched-functions](#batched-functions) | A batched function takes every point at once and writes one output, its Jacobians by block when `writesJacobians()` is given, and the library calls it once per batch |
| [params-and-density](#params-and-density) | The plain name evaluates a density, its parameters are `...Params`, and a closed list of abbreviations shortens names |
| [propagation-vocabulary](#propagation-vocabulary) | A step forward in time propagates, and a measurement model's output at a state is a predicted measurement |
| [policy-factories](#policy-factories) | A policy is made by a factory in the namespace of its kind, and a parameter that sets how much work is done is a run-time value |
| [argument-wrappers](#argument-wrappers) | A call that wraps a value for another call is a named argument, a mark, or a combinator, and two tests tell them apart |
| [named-values](#named-values) | Values that their types do not tell apart are named by named arguments, named functions, or typed values, by how they combine |
| [braces-and-factories](#braces-and-factories) | A type is built with braces on its name unless braces cannot build it, building can fail in a way the caller cannot check, a way of building needs a name, or it is a policy |
| **Spaces** | |
| [discrete-spaces](#discrete-spaces) | Discrete values live in their own family of spaces |
| [sizes-and-dimensions](#sizes-and-dimensions) | `size()` counts elements, and a dimension says whether it is of values or differences |
| [index-names](#index-names) | The index utilities have short names |
| [covariance-reset](#covariance-reset) | A covariance moves with its mean, by each block's reset Jacobian, and costs nothing where that Jacobian is the identity |
| [covariance-carries](#covariance-carries) | A filter's update carries its covariance by a policy, the reset by default, and on a group may keep its local or its parent frame's error instead |
| [unit-quaternion](#unit-quaternion) | The library has a unit quaternion space, stored as Eigen stores a quaternion and viewed through a map |
| [rotation-charts](#rotation-charts) | A rotation steps and spreads its differences in the chart its type names, the rotation vector by default |
| [lie-groups](#lie-groups) | Lie groups are spaces in this library, each taking its differences in the frame its type names, and navigation is domain models written on them |
| [pose-groups](#pose-groups) | A pose is a rotation, the vectors that share it, and its children, and any rotation may head one |
| [pose-parts](#pose-parts) | A part of a pose is its rotation with any of its vectors, in the pose's frame, and is taken apart and put together exactly |
| [linear-space](#linear-space) | The plain space is named Linear, for its structure rather than its set |
| [no-bounded-coordinates](#no-bounded-coordinates) | There is no bounded coordinate type |
| [several-resizable-blocks](#several-resizable-blocks) | A composite may have several resizable blocks, and only a space with at most one takes its sizes from a length |
| [coordinate-parameters](#coordinate-parameters) | A coordinate type's parameters are template arguments, and an interval is spelled by its ends |
| [difference-spaces](#difference-spaces) | A space has at most one normalize(); its differences live in an untagged difference space; updates, residuals, and differences taken away are plus(), minus(), and less(), with defaults |
| [tag-addressing](#tag-addressing) | Blocks and axes are addressed by tag path, never by type or by index |
| [repetition-selections](#repetition-selections) | Repetitions of a repeated block are selected by an integer, an Eigen sequence, or a list, as a path value's subscript |
| [tangent-gaussians](#tangent-gaussians) | A Gaussian on a non-linear space is a Gaussian in the tangent space at its mean; the wrapped normal is not computed |
| [space-storage](#space-storage) | A space costs what its state costs, and a whole distribution keeps its own copy |
| **Distributions** | |
| [upkeep](#upkeep) | Upkeep is a set of function objects the caller applies to a filter's state |
| [particle-steps](#particle-steps) | A particle filter's step that uses the measurement is `step(dt, measurement, rng, inputs...)`, the measurement's method chooses the proposal, and `metropolisMove()` reads a record of the step |
| [kld-resampling](#kld-resampling) | An adaptive particle count is KLD-resampling, an upkeep action that draws one particle at a time and stops at Fox's bound for the bins its draws occupy |
| [rao-blackwellized-core](#rao-blackwellized-core) | Rao-Blackwellized states share one core, and upkeep keeps a state's type |
| [density-names](#density-names) | Continuous distributions evaluate `logDensity()` and `density()`; discrete ones a `probability()` |
| [divergences](#divergences) | Divergences are free functions over factorized views, and only Wasserstein takes a ground metric |
| [uniform-mixtures](#uniform-mixtures) | A uniform is approximated by a mixture on a regular grid, flat by default rather than moment-matched |
| [component-first](#component-first) | A type that holds several Gaussians takes its component as its first parameter, and a hybrid state is a component |
| [mixture-entries](#mixture-entries) | A mixture's entries are addressed by index and handed out read-only, and a reweighting callback is its own member |
| [gaussian-forms](#gaussian-forms) | The Gaussian has five forms, each its own parameters type with the same accessors, and a form folds a linearization in |
| [roots-and-factors](#roots-and-factors) | A root is square and a factor need not be; the Gaussian forms' matrices are named as roots |
| [form-densities](#form-densities) | The five forms are read alike through their densities, where nothing fails, and their parameters keep the failures |
| [element-marginals](#element-marginals) | A marginal reads its source rather than copying it, and a marginal of a distribution made of elements iterates them |
| [categorical-params](#categorical-params) | A categorical distribution has parameters, whose weights are written unchecked and checked once by `toDensity()` |
| [checked-factories](#checked-factories) | A condition the caller can check value by value is asserted, and a build that takes the library's own computation to check returns a `std::expected` |
| [product-factors](#product-factors) | A product's factors are placed by path with no space, as `Factors`, and one factor may cover every repetition of a block |
| [covariance-repair](#covariance-repair) | A covariance that fails to factorize is repaired only on request, by a repair given as an argument, and the parameters then hold the repaired matrix |
| [sigma-point-axes](#sigma-point-axes) | A sigma-point method is a rule spread by axes the caller may choose, and the default axes are the Cholesky factor, falling back to a pivoted root |
| [conditional-evidence](#conditional-evidence) | `conditional()` returns a plain distribution; the evidence of the given values stays in its weights, or comes beside a single Gaussian |
| [random-draws](#random-draws) | A density draws from the caller's generator through the standard distributions, so a seed fixes the draws within one standard library only |
| [generator-arguments](#generator-arguments) | A call that draws takes the generator after the arguments it requires and before those it may leave out |
| **Models** | |
| [method-per-measurement](#method-per-measurement) | Each measurement chooses its transform method |
| [additive-noise](#additive-noise) | Additive noise is explicit, and it may be a mixture |
| [diagonal-noise](#diagonal-noise) | Noise given by its variances stays an Eigen diagonal matrix, and the code that reads it branches on that type |
| [weighted-branches](#weighted-branches) | An update returns weighted branches |
| [switching-models](#switching-models) | A switching process model is a set of per-mode models plus Π |
| [by-mode](#by-mode) | A part of a model that depends on the mode is `byMode<Axis>()` of alternatives labeled by value |
| [unused-blocks](#unused-blocks) | A block a mode doesn't use is held where the quantity persists and reset where it is zero |
| [templated-measurements](#templated-measurements) | Heterogeneous sensors use templates, not type erasure |
| [sensors](#sensors) | A measurement model predicts the observation from what it reads, and a measurement is the model observed by a method |
| [linear-sensors](#linear-sensors) | A linear measurement is a model given its matrix, or its matrix's columns by block, which reads blocks whose values add |
| [measurement-space-functions](#measurement-space-functions) | A measurement model's output space may be a function of the state's space, computed once per update and passed to the function as `outSpace` |
| [continuous-time-noise](#continuous-time-noise) | Process noise is continuous-time, discretized exactly by each model |
| [propagation-inputs](#propagation-inputs) | Propagation takes inputs by the tag of their space, uncertain or sure |
| [model-arguments](#model-arguments) | A model is a function with named arguments given as calls, and a blockwise model's method is given at the call |
| [function-scalars](#function-scalars) | A function the library calls with a vector may take the vector's scalar as its one template parameter, which the call supplies |
| [model-placement](#model-placement) | A model is placed on a block by prefixing its paths, on every repetition by onEach, and blockwise models sit side by side |
| [selected-reads](#selected-reads) | A model reads selected repetitions under the tag of their space, and holds the selection |
| [placed-selected-values](#placed-selected-values) | A factor, a sensor's matrix, or noise is placed on selected repetitions by a selected path |
| [placed-repetitions](#placed-repetitions) | A model is placed on one repetition, or on each of several, by a selected path |
| [selected-writes](#selected-writes) | A process model writes selected repetitions under the tag of their space, and holds the selection |
| [composed-selections](#composed-selections) | A blockwise model reads each name with one selection, and a placement keeps its model's selections |
| [whole-state-models](#whole-state-models) | A model given without `reads()` and `writes()` reads and writes the whole state, and is neither placed nor put side by side |
| [transform-arguments](#transform-arguments) | `transform()` takes a measurement model's named arguments before its inputs, matches its inputs by tag, and takes no process model |
| [affine-coordinates](#affine-coordinates) | A model declares the inputs it is affine in, and every sigma-point method factors them out |
| [group-models](#group-models) | The library's models on a group return their Jacobians and name the carry their form matches, and where a Jacobian does not depend on the estimate nothing is differentiated at each step |
| [covariance-update-forms](#covariance-update-forms) | The measurement chooses the form of the covariance update, and Joseph rests on the statistical linearization |
| [consider-states](#consider-states) | A measurement can consider blocks of the state rather than estimate them, by an argument of `observe()` |
| [linearization-forms](#linearization-forms) | A transform's result keeps its linearization in the form its method computes, with the parts of its covariance apart |
| [fixed-step-models](#fixed-step-models) | A fixed time step is a model, which caches what the step fixes |
| [innovation-statistics](#innovation-statistics) | An update's statistics are derived from its innovation, when asked for |
| [returned-jacobians](#returned-jacobians) | A function that knows its Jacobian returns it with its value, and nothing differentiates by fixed steps |
| [increment-models](#increment-models) | A process model's function may return the increment of the blocks it writes, which the library applies with `plus()` |
| [emissions](#emissions) | A discrete measurement is an emission model, and a modulated arrival is observed by the propagation |
| [iterated-update](#iterated-update) | The iterated update is a method that wraps the method it relinearizes, and iterates in the prior's chart |
| [linearization-reference](#linearization-reference) | A step may be linearized about a point or a distribution the caller gives, in its input's chart |
| [sigma-point-sets](#sigma-point-sets) | Sigma-point sets are methods beside Unscented, and an iterated one linearizes over the posterior |
| [second-order-methods](#second-order-methods) | The second-order extended Kalman filter is a method beside Linearized, in its Gaussian form, with the Hessians from any source `hessians()` takes |
| [divided-difference-methods](#divided-difference-methods) | The divided-difference filters DD1 and DD2 are methods beside the sigma-point methods, in their root form, along each form's own root |
| [cramer-rao-bound](#cramer-rao-bound) | The posterior Cramér-Rao bound is an information recursion fed by Jacobians at the true states |
| [innovation-cholesky](#innovation-cholesky) | An innovation covariance must be positive definite, and an update that finds one that is not returns an error unless its measurement repairs it |
| [likelihood-measurements](#likelihood-measurements) | A measurement may be known only by its likelihood, which the filters that weight points take, and a measurement's own likelihood wins over its noise |
| **Filters** | |
| [reduction-policies](#reduction-policies) | Filters reduce branches with a policy |
| [composed-features](#composed-features) | Optional features compose with the filter instead of mixing into it |
| [mixture-filter](#mixture-filter) | The Gaussian mixture filter reduces per component and reweights by its likelihood |
| [imm](#imm) | IMM keeps one Gaussian per mode in a hybrid, and switches models and measurements by mode axis |
| [rb-point-mass](#rb-point-mass) | The Rao-Blackwellized point-mass filter fixes one block at points and never moves them |
| [rb-particle-filter](#rb-particle-filter) | The Rao-Blackwellized particle filter propagates each particle with its Gaussian and conditions on the draw |
| [smoothing](#smoothing) | Smoothing is a backward pass over a record the caller keeps of the forward pass |
| [filters-and-recursions](#filters-and-recursions) | A filter holds a state and runs a recursion, and the mixture filter is generic in its component |
| [autonomous-multiple-model](#autonomous-multiple-model) | The autonomous multiple model estimator is the IMM on the identity chain, and a floor on the mode probabilities is upkeep |
| [state-access](#state-access) | Every filter has a mutable `state()` to change its state in place and `setState()` to replace it |
| [update-outcomes](#update-outcomes) | Every filter's update reports one of four outcomes in one shape, and no filter copies its state to undo one |
| **Project** | |
| [layered-headers](#layered-headers) | Headers are grouped in layered directories, under one namespace, with checks for tests apart |
| [experimental-features](#experimental-features) | A feature whose review is not done lives in `Emrys::experimental`, in no umbrella header and under no stability promise, and leaves it by a rename |
| [analysis-project](#analysis-project) | Analysis tools live in one separate project; the libraries keep the numerics |
| [benchmarks](#benchmarks) | Speed is benchmarked in this repository against hand-rolled Eigen |
| [no-unneeded-work](#no-unneeded-work) | The run-time machinery does no work its result does not need, and does at compile time what it can |
| [speed-before-build-time](#speed-before-build-time) | No change to the headers trades a filter's speed for compile time |
| [coverage](#coverage) | Full coverage is instantiation, region, and axis coverage, measured per instantiation (region, entity, and compile-error coverage built; axes Verification) |
| [reference-values](#reference-values) | A test's expected values are computed independently, ahead of time, by a script kept beside the tests, and written into the test |
| [check-stages](#check-stages) | Checks run in stages chosen by what each can catch, and the diff decides which a change needs |
| [static-analysis](#static-analysis) | clang-tidy analyzes the headers through every test, example, and benchmark, before each release |
| [splitting-hooks](#splitting-hooks) | A component is split by its nonlinearity as the binomial Gaussian mixture filter splits it, from pieces that serve other uses too |
| [distributed-fusion](#distributed-fusion) | Distributed fusion is factor operations and filter steps here, node bookkeeping in the tracker, and no project of its own (not built: #51) |
| [eigen-partner](#eigen-partner) | The library is a partner to Eigen, not part of it |
| [published-algorithms-only](#published-algorithms-only) | The library implements only algorithms from the public literature |
| [published-compositions](#published-compositions) | A composition of published parts needs a source of its own when one part's approximation reaches a place where another part's source assumed exactness |
| [user-extension-points](#user-extension-points) | What the library won't implement, a user must be able to, against public contracts and without touching it |
| [user-skills](#user-skills) | Skills for a user's agent install from the library, at its version, into the directory the user's project names |
| [cmake-package](#cmake-package) | The install is a CMake package, and installs a fetched Eigen beside it |

## Core and cross-cutting

### allocation

*Allocation happens only where it's needed, once, and the caller controls it.*

**Rule.** Nothing sized by a fixed or bounded space touches the heap, scratch included; an unbounded dynamic space allocates through Eigen's heap, with no hook. Storage sized by a run-time count comes from an `Allocator` parameter (style.md, Types).

- A container made from another (a view's `copy()`, a propagated or updated state, a merge, a resample) takes the source's allocator, capacity, and scratch reservations, and must not outlive its memory resource; copy assignment keeps the destination's.
- An optional capacity is reserved once, and going past it is a precondition violation; without one, the container grows. Scratch sized by a count is owned by the container or filter, reused across calls, and lent to a function object that accepts it (`ResamplerWithScratch`).
- An update result owns its count-sized arrays, and is never a view into filter scratch; `update(measurement, policy, result)` refills one the caller keeps, made by `emptyUpdate<M>()`.
- A `SampleSet` is a batch of draws or a temporary, never stored. `drawSample()` and `drawSampleWithLogDensity()` allocate nothing for a bounded space; `drawSamples()` does.
- A temporary whose bound is larger than `EIGEN_STACK_ALLOCATION_LIMIT` bytes goes on Eigen's heap, as Eigen's own scratch does, with its size at run time and not its bound; anything at or under the limit stays on the stack, and a caller who defines a larger limit keeps more there. The Jacobians of every sigma point that the factored transform holds over a bounded input affine in many coordinates are such a temporary.

**Why.** Eigen takes no allocator, so only a buffer a container holds can be redirected. Callers need to say where the heap is and to know that allocation happens up front, not every step, and an allocator admits `std::pmr` at no cost. Copies keep the source's allocator, against pmr's rule, because a filter built from a copy of a state is where an embedded caller least expects memory to move. Scratch is reused because a monotonic resource never reclaims what is freed per call. A large temporary doesn't belong on the stack, whose size the caller can't see from a step's signature, and the library draws that line where Eigen does, with the same macro.

**Rejected.** A configuration macro: it would not survive the move to a module. A `std::generator` for a stream of draws: it allocates its frame, and nothing guarantees the allocation is elided.

**Evidence.** `tests/allocation*.cpp`, under `EIGEN_RUNTIME_NO_MALLOC` and `null_memory_resource()`.

**Where.** `Core/Allocation.h`.

### forwarded-matrices

*A function that stores a matrix argument forwards it; one that reads it takes `MatrixBase const &`.*

**Rule.** A function that keeps a matrix argument whole, as a member, takes it by forwarding reference constrained by `MatrixExpression` and forwards it, so an rvalue of the stored type is moved; a stored `Moments` is taken by value. An argument that is only read, or copied into part of a larger buffer, is `Eigen::MatrixBase<Derived> const &`. Where the stored scalar may differ, `internal::castScalar<Scalar>()` converts, and forwards unchanged where it matches.

**Why.** Copying a dynamic-size mean and covariance that the caller has just built is an allocation and a copy that a move avoids; for fixed sizes and expressions, forwarding costs nothing. Taking the argument by value would need an overload per combination of plain and expression arguments. The concept, rather than an unconstrained `T &&`, keeps a forwarding constructor from capturing a copy of its own class.

**Where.** `Core/Forwarding.h`; style.md, Functions.

### output-parameters

*A function that writes through a matrix argument takes it as a `WritableMatrix` forwarding reference.*

**Rule.** An output parameter, a matrix or matrix expression that the function writes into, is `Out && out` with `Out` constrained by `WritableMatrix`: a matrix binds as `Matrix &` and a temporary block, such as `x.middleRows(i, n)`, as `Block<...> &&`, and the function writes through `out` directly. A `const` matrix, a block of one, and a read-only expression are refused at compile time. The type is named through `std::remove_cvref_t<Out>`, since `Out` may be a reference. It holds for a space's `normalize()`, `plus()`, `minus()`, `compose()`, and `resetJacobian()`, a user's space's included, and for every internal function that writes their results. Inputs stay `Eigen::MatrixBase<Derived> const &` [forwarded-matrices].

**Why.** The library took outputs as Eigen does, by `const Eigen::MatrixBase<Derived> &` with a `const_cast` inside (`writable()`), so that a temporary block could be passed, which C++03 could not bind to a non-const reference. Eigen's documentation calls that a workaround, and a forwarding reference binds a temporary without it. The `const` declared the output read, so GCC at `-O2`, where it did not inline the callee, warned `-Wmaybe-uninitialized` at every call given an uninitialized local as the output (#133), and a `const` matrix passed as the output compiled and was written, which is undefined behavior.

**Rejected.** `Eigen::Ref<Matrix>`: it fixes the scalar and the stride, so a block of automatic-differentiation scalars or of a strided map would need a conversion and a copy. Keeping the `const &` form for users' spaces beside the new one: the library calls either with a temporary block, so an old space still binds, but its `writable()` is gone, and one form is documented.

**Where.** `WritableMatrix` in `Core/Forwarding.h`; the space interface in `Spaces/Space.h` and the spaces in `Spaces/`; `Models/IncrementBlocks.h`; style.md, Functions.

### moved-models

*A model given as a temporary moves once into each object that holds it, and is never copied.*

**Rule.** A model, or a function a model is made of, given as a temporary moves once into each object that comes to hold it, and is copied only where the caller gives its own. A filter's public constructors take the process model, the state, the method, and the upkeep by value. Each forwards them, by rvalue reference, to one constructor that takes `std::in_place_t` first and initializes the members: protected where a derived filter forwards to it too, private otherwise. Whatever lies between that constructor and the member the model lands in takes it by rvalue reference: a recursion's constructor, which has a `const &` overload beside it for a caller's own copy, and a helper that builds the recursion or a switching model. A function that makes a model takes it by value, as `fixedStep()` and `withMethod()` do, or by forwarding reference, as `processModel()`, `on()`, and `blockwise()` do, and the class it makes takes it by forwarding reference, constrained by `internal::constructsEach`, so that it is moved into the member directly. A conversion from a model that is a temporary, a `FixedStepModel` from an `UnboundFixedStep` or from one with other caches, or a `SwitchingModel` from one of unbound steps, moves its models out of it. So a model moves once per holder: once into a filter, three times through `KalmanFilter{fixedStep(model, dt), initial}` (the unbound step, the `FixedStepModel`, the filter), and twice through a filter built from a chain and a motion (the switching model, the recursion).

**Why.** A model of fixed-size Eigen matrices moves by copying them, so each by-value step between the constructor and the member is a copy of the model per construction, whose cost grows with the model. Whether the compiler removes such a copy depends on the code around it: in the `gaussian_mixture` example a 272-byte copy appeared when an unrelated change made the filter larger (#84). A function that reads a model through a `const &` and keeps it copies the model even when the caller has no further use for it, as `on()` and a binding of `fixedStep()` did.

**Rejected.** Forwarding references in the filters' public constructors, which the deduction guides would have to deduce through and which would take any type that converts; the model classes have no deduction guides, so theirs take forwarding references. Leaving the elision to the optimizer, which removes a copy or not with the size of the code around it. Building a model in place in its holder from a callable that makes it, which would save the one move per holder at the cost of an interface no caller writes.

**Evidence.** `tests/Filters/model_moves.cpp` counts the copies and moves of a model through every filter's constructors and every function that makes a model of another.

**Where.** The `std::in_place_t` constructors of `KalmanFilter`, `MixtureFilter`, `ImmFilter`, `RbParticleFilter`, `RbPointMassFilter`, and `FixedStepModel`; the constructors of `KalmanRecursion`, `ImmRecursion`, `PointSteps`, `SwitchingModel`, `ProcessFunction`, `MeasurementFunction`, `Blockwise`, `When`, `ByMode`, `ModelWithMethod`, `UnboundFixedStep`, and the placed and wrapped functions; `AmmFilter::switchingOf()`; `internal::constructsEach` in `Core/Forwarding.h`; `on()`, `onEach()`, and the measurement `blockwise()` in `Models/Placement.h`.

### embedded-builds

*The library builds warning-free, without exceptions, and for Cortex-M.*

**Rule.** The tests build with `-Wall -Wextra -Wpedantic -Werror` on GCC and Clang and `/W4 /WX` on MSVC, with Eigen and GoogleTest as system includes, so only the library's warnings count. One configuration builds the whole suite with `-fno-exceptions -fno-rtti`, and another with GCC at `-O2` and `NDEBUG`, as a user's release build does: there GCC follows values through inlined calls and warns of what a debug build does not, such as `-Warray-bounds` on a branch that only a size known at run time rules out. A warning where the code is right is fixed in the header at its cause, by giving GCC the fact it could not see, since a user's build with warnings as errors would stop on it; a `#pragma GCC diagnostic` is not the fix. The library throws nothing and calls nothing that throws on a failure it could check (style.md, Functions); failures are a `std::expected` or `EMRYS_FILTER_ASSERT`, and allocation failure is the allocator's. A Cortex-M job compiles the ranging benchmark's tests for Cortex-M4F and Cortex-M7 with `float` as the filter's scalar, runs them under QEMU with a heap that fails the program on first use, and records code size and stack use. The same programs run on a NUCLEO-F446RE and a NUCLEO-F767ZI by hand, where the cycles of a step are counted, which QEMU does not model. It builds with `EIGEN_ALLOCA=__builtin_alloca`, as an embedded user must (install.md): newlib declares `alloca` only outside strict ISO mode, and without it Eigen puts the scratch of a solve over a run-time-sized block on the heap. A filter in `float` holds and computes no `double` (style.md): the chi-squared functions and the confidence regions compute in `Scalar` with its own epsilon, and a method's numbers are converted to it.

**Why.** Embedded users are the ones who weigh a filter library's footprint, and their builds use these flags. The Arm GNU and Arm LLVM embedded toolchains, ESP-IDF 5.4, and Zephyr's SDK have C++23 with `std::expected`; Arduino AVR (GCC 7) and Teensyduino (GCC 11) do not, and are not targets. A compiler check is better than searching for `throw`, but it vouches only for instantiated code, which is why coverage [coverage] comes first. The Cortex-M4F has a single-precision FPU, so the scalar there is `float`, and a `double` there is emulated in software. The Cortex-M job runs the ranging tests rather than the examples, since the examples print through iostreams and record their runs in vectors, both of which need the heap. The ranging filter is the one benchmarks.md measures, and its tests check it against hand-written Eigen. The heap is checked at run time rather than at link time, because Eigen keeps a heap branch for scratch over `EIGEN_STACK_ALLOCATION_LIMIT`, which no fixed size takes.

**Rejected.** A `#pragma GCC diagnostic` around every public header, as Eigen does for some warnings: it leaves the cause in place, and every instantiation stays open to the same analysis, which the pragma covers only where GCC places the warning inside it (#133).

**Where.** `CMakeLists.txt` (`EMRYS_FILTER_WARNINGS`), `CMakePresets.json` (`gcc-no-exceptions`, `gcc-optimized`), `benchmarks/cortex_m/`, `.github/workflows/ci.yml`.

### value-preconditions

*No floating-point value reaches undefined behavior or a loop that does not end, whether or not an assertion checks it.*

**Rule.** Every floating-point value a function receives, finite or not, and every value the library computes from it, leaves the program defined in a build without assertions: no out-of-bounds access, no conversion of a non-finite or out-of-range value to an integer, no loop whose end depends on a comparison that NaN makes false, and no allocation beyond the sizes the program chose. The result may be NaN or a meaningless estimate, and a documented check returns its `std::expected` error. An `EMRYS_FILTER_ASSERT` on such a value reports it in a Debug build, and the code after it stays in bounds and terminates when the assertion is false. Sizes, indices, and types stay preconditions that the calling program meets, as with Eigen. A breach is a vulnerability under `SECURITY.md`.

**Why.** The values come from sensors and messages, which the program may not control and cannot cheaply screen: it can't tell before an update that every likelihood weight will underflow, or that a covariance will stop being positive definite. A deployed program defines `NDEBUG`, so the code after the assertion is all that stands between a spoofed measurement and a corrupted heap or a stalled control loop. A NaN estimate is visible to the program's own checks (a gate, NIS, `isFinite()`), and a corrupted heap or a hang is not. The program chooses its sizes and indices, and checking each in every build would cost what Eigen does not pay either.

**Rejected.** Treating every assertion as the caller's precondition: it leaves a release build undefined on inputs no caller can screen. Checking every value in every build and returning an error: a check per element in the inner loops, where a propagated NaN is harmless.

**Where.** `SECURITY.md`; `Core/Resampling.h`, whose cumulative walk is bounded by the last positive weight rather than by the weights' sum.

### assumed-preconditions

*Where an assertion bounds an index that the code then reads or writes memory at, the code assumes the bound with `[[assume]]` on a local value.*

**Rule.** After an `EMRYS_FILTER_ASSERT` on an index's range, where every path from the assertion to the function's return addresses memory at the index (reads or writes an element at it, offsets a pointer by it, or takes a block that starts at it), the code holds the bound in a local variable and assumes the bound with `[[assume]]` on locals and constants. Where only some paths address memory, as in a branch chosen when compiled, the assumption goes in those paths alone. An index that is only computed with, split into digits, reduced by `%`, or returned as an offset for the caller to use is not assumed, and neither is a value of any kind that [value-preconditions] guards. A bound the type already fixes, such as the size of a vector whose maximum is known when compiled, is assumed with no assertion.

**Why.** The code after an assertion runs with the value whether or not the assertion holds: in a build without assertions, and under an assertion hook that reports and returns [embedded-builds]. A false assumption is undefined behavior wherever it is. Where the index addresses memory on every path, an out-of-range index already makes the call undefined, so the assumption adds none, and it gives the compiler the fact: GCC at `-O2` stops warning of a branch that only the bound rules out (#133), and the optimizer may drop a check or unroll a loop. Where the index is only computed with, the call is defined for an out-of-range index, and a hook that returns relies on that: `tests/assert_override.cpp` calls `DiscreteProduct::coordinates()` with a value past the cardinality and checks that the program continues. The value must be a local: Clang ignores an assumption that calls a function, a `constexpr` one and a member such as `size()` included, and warns `-Wassume`, an error with warnings as errors; GCC applies an assumption to the value it names, so an assumption on one read of a member does not reach the next read of it.

**Rejected.** Assuming after each assertion on an index or a size: the assumption makes undefined an out-of-range call that only computes with the index, such as `DiscreteProduct::coordinates()`. Assuming only when the assertion hook does not return: a build without assertions also continues past a false precondition, and it is the build the assumption is for. A macro that asserts and assumes the same condition: most assertions call a function, which Clang refuses to assume.

**Where.** The assertions of an index's range in the headers whose index then addresses memory, among them `ByMode::alternativeFor()` (`Models/ByMode.h`) and, in the branches that read at the cell, `PointGrid::center()` and `cellCovariance()` (`Distributions/GridGaussian.h`); the size of a selection of repetitions before its sort in `internal::forEachErasedRun()` (`Spaces/Selection.h`). Not assumed: `DiscreteProduct::coordinates()`, `SwitchingModel::visit()`, `CategoricalParams::conditional()`, `simulate()` of a Markov chain, and the offsets that `Spaces/TagPath.h` and `Spaces/Subspace.h` return.

### fallible-steps

*A step returns a `std::expected` exactly when it can fail on valid inputs, and generic code tells the two apart at compile time.*

**Rule.** A function, step, or recursion returns `std::expected<T, NumericError>` when some valid input makes its result uncomputable, and returns `T` or `void` otherwise. Where that depends on a template argument, as on a component's form, the return type is `auto` and follows it: a covariance `Gaussian`'s propagation returns `void`, a square-root form's returns a `std::expected`, and a filter's step returns what its recursion's does. A recursion of the user's own may return either [filters-and-recursions]. Code that calls a step of either kind chooses at compile time, through `internal::isExpected` or `std::is_void_v` on the call's type, never by the state's form or other knowledge of which kind it is, so a step that cannot fail costs no check at run time.

**Why.** A filter's steps run in the inner loop of a control program. A `std::expected` from a step that cannot fail is a branch the caller pays at every call to test for something that never happens, and a return value a reader must handle to no end. The type that says a step can fail is also its documentation: a caller sees from it alone what to check. Choosing by the call's type rather than by the form keeps generic code right for a recursion the library does not know, whose failure the form would not propagate.

**Rejected.** A `std::expected` from every step, for one shape: the check costs at every call, and it says a step can fail that cannot. Exceptions: the library builds without them [embedded-builds]. Choosing by the state's form in generic code: `KalmanFilter::propagate(Steps{n})` did until #30, and discarded the error of a user's recursion over a covariance form that could fail.

**Where.** `Core/NumericError.h` (`internal::isExpected`), `Filters/Recursion.h`, the `auto` steps of `Filters/ImmFilter.h`, `Filters/MixtureFilter.h`, and `Filters/KalmanFilter.h`.

### borrowed-intermediates

*Inside a step, intermediates are borrowed; what a step returns is owned or written in place.*

**Rule.** Within one propagate or update, the matrices it reads are referred to, not copied: the prior's blocks, the cross-covariances, a transform's joint input. A product already computed is reused, not formed again from its factors. A borrowed block is an Eigen block or expression that keeps its compile-time sizes, never an `Eigen::Ref`, which drops them and copies when the strides differ; a lazy expression read twice is evaluated once into a matrix. What a step returns owns its matrices, and where it has a destination it is written there: a Kalman update with one branch conditions the state in place, keeping the contract that only a covariance's lower triangle is read.

**Why.** At the benchmark's small sizes [benchmarks], an update's fixed cost, not its arithmetic, separated the library from hand-written Eigen: a copy of the prior covariance, a posterior copied three times on its way into the state, a product computed twice, and zero-filled matrices overwritten at once. [forwarded-matrices] says how a function takes a matrix; this says what the internals hold.

### own-cholesky

*A Cholesky factorization is the library's own type, which factorizes a small fixed-size matrix itself, without square roots, and leaves any other to Eigen.*

**Rule.** A positive definite matrix is factorized by `CholeskyFactorization`, a public type, not by an `Eigen::LLT` that the library's code names. A real matrix of a fixed size of at most 24 it factorizes itself, as $\tilde L D \tilde L^T$ with $\tilde L$ unit triangular, a whole column at a time, and gives a gain by its own substitution; any other matrix goes to an `Eigen::LLT` that it holds. A pivot that is not greater than zero is a failure, at every size, so a matrix with a NaN is not positive definite. Only the values of the lower triangle are used [borrowed-intermediates]; the upper triangle is loaded with its columns, so it must be initialized, and may hold anything. A Gaussian keeps one, `cholesky()`, and the factor $L$ made from it once, `covarianceRoot()`, for its samplers. The pivoted LDLT of a prior's block [innovation-cholesky] stays Eigen's.

**Why.** Eigen's factorization and solves were most of a small step: for a 4×4 matrix and four right-hand sides they take 78 ns where this takes 36, each call waiting on the one before as a filter's steps do. That wait decides the form. With square roots a column waits on a root and a division, and the same code took 54 ns; without them it waits on one division, and the pivots, and so what fails, are the same. And an `Eigen::LLT` cannot be filled from a factor made elsewhere, so the factorization needs a type, which keeps what its readers take.

**Rejected.** The upper triangle as the one whose values count: Eigen stores a matrix by columns, and a column's update uses its lower part. Copying the lower triangle into zeros first, so that nothing above the diagonal is loaded: 36 ns in place of 13 for a 4×4 alone, for the same bits. Waiting on Eigen: users have Eigen 5.0 as released; the report upstream (#125) waits on GCC, MSVC, and ARM.

**Evidence.** `tests/Core/cholesky.cpp`; the timings in [benchmarks.md](benchmarks.md), claim 9.

**Where.** `Core/Cholesky.h`, `Models/Linearization.h`, `Distributions/Roots.h`, `Gaussian.h`.

### execution-policies

*A loop over a count takes an execution policy as its first argument, `execution::sequential` by default.*

**Rule.** An operation whose work grows with a run-time count (particles, grid cells, components, draws) has an overload that takes an execution policy first, before the state it acts on; without one it runs `execution::sequential` [policy-factories]. Upkeep takes it in its factory [upkeep]. A policy is `Sequential`, a standard policy (any type `std::for_each` accepts, so the library never includes `<execution>`), or a user's type with a const `forEachIndex(count, f)` and optionally a const `get_allocator()` for the scratch; any other policy is consent to allocate outside the container's allocator. A reduction or scan combines fixed chunks in chunk order, so its result does not depend on the thread count. A parallel body writes only its own element and, under `par_unseq` and `unseq`, allocates nothing, which rules out a space of dynamic size; draws, in `Sequential`'s order, and factorizations are made before the loop [view-stamp]. The Kalman filter, the transforms, the IMM filter, and reductions over components take no policy: they loop over a dimension or a few items.

**Why.** An argument lets one filter run a five-component update sequentially and a million-particle propagation in parallel, and leaves the types and deduction guides alone. `<execution>` stays out because with libstdc++ and oneTBB a program that includes it needs `-ltbb`, and it quadruples the preprocessed source. Fixed chunks cost nothing against `std::reduce` and make a parallel result the same on every core count, which debugging a filter needs. Scratch comes from the policy because it belongs to the execution, as C++26's `std::execution` asks a receiver for `get_allocator()`. Drawing before the loop keeps a caller's `std::mt19937` usable.

**Rejected.** A chunk size set by a macro: results would depend on the build, and translation units that disagreed would break the one-definition rule. A policy adaptor would set it.

**Evidence.** `tests/parallel.cpp`, every overload against `Sequential`; `tests/allocation*.cpp`.

**Where.** `Core/Execution.h`; the roadmap's GPU backend for a device policy.

### view-stamp

*A view checks its parameters' modification stamp when read, in builds with assertions, and no view is made of a temporary; every build keeps the stamp.*

**Rule.** A view, such as a density from `toDensity()` or a marginal, reads its parameters' storage, and three things protect it:

- No view of a temporary: a view maker is `const &`, with its `&&` overload deleted. A view of a view holds a copy of it and is allowed.
- Each parameters type holds an `internal::Stamp` of two counters: one that every mutator advances, and one that only a change of size or structure advances. A density compares the first at every read and a marginal the second, so values may change under a marginal. A stale read fails `EMRYS_FILTER_ASSERT`; a mutation never fails. Every build keeps the stamp and only the checks turn off with the assertions, so no setting changes a type's layout.
- The rest, parameters destroyed or reallocated under a view and the Eigen maps the library hands out, is use-after-free, which CI's AddressSanitizer run finds.

**Why.** The stamp checks at the read that would go wrong, at the cost of a load and a compare beside a triangular solve. Two counters keep a marginal's contract, under which values may change.

**Rejected.** Borrow counts kept by the parameters: they covered only the library's own views, stored into `const` parameters at every view's construction and destruction (a data race under shared reads, [execution-policies]), and misfired on a density that outlived an assignment without being read again. A stamp kept only under a macro: it changed the layout with `NDEBUG`, so translation units that disagreed broke the one-definition rule without a diagnostic. The names `Lock` and `Borrow`: the checks detect a change and prevent nothing, and readers took the names to mean that mutators wait or that threads are made safe.

**Where.** `Core/Stamp.h`.

### time-steps

*A time step is any type with a conversion to the filter's scalar, made once, below which time is that scalar.*

**Rule.** Every public entry point that takes a step of time takes a `TimeStep<Time, Scalar>` and converts it once, at the entry, to its own `Scalar`. A step is the scalar itself, or any type with a `TimeTraits` specialization: a floating-point number, and a `std::chrono::duration`, converted to seconds by its period. Below that boundary time is the scalar; the built-in models hold their parameters in a scalar of their own and compute in the step's. The library does no arithmetic that needs a unit, and the conversion of a duration to seconds is the only one it makes. A negative or NaN step is a precondition violation. An integer is not a step: a fixed-step filter advances by `propagate(Steps{n}, inputs...)`, which is $n$ calls, bitwise. A history's `Lag{n}` counts steps.

**Why.** Users keep time as durations or integer clocks, and a library that takes `double` makes each of them write the conversion, with a chance of the wrong unit. Converting once to the filter's scalar, rather than to `double`, keeps a `float` filter on a microcontroller [embedded-builds] out of software double precision. Dividing a duration's count by its period rounds correctly, so `100ms` is exactly `0.1`, and a run in milliseconds equals the run in seconds bitwise.

**Rejected.** A unit per model: every model would declare one, and a switching model's models would have to agree. Saying "seconds" for floating-point steps: a claim the library could neither check nor needed. Integer steps: an integer reads as both a time and a count of steps.

**Where.** `Core/Time.h`.

### printing-and-simulation

*Every distribution and filter prints a summary, and simulation draws the truth one step at a time.*

**Rule.** `operator<<` and `std::formatter` print every distribution, filter, and error code as a summary of a fixed shape: the name, the element count, the dimensions, the mean and covariance, then each element nested below with its weight. A particle set prints its count, effective sample size, and moments, never its particles. A type opts in with an `internal::describe()` overload found by argument-dependent lookup, so the generic `operator<<` and formatter claim no other type. `EMRYS_FILTER_NO_IO`, which `EIGEN_NO_IO` implies, removes all of it.

`simulate(space, x, model, dt, rng, inputs...)` draws the next true state, one step per call, and `simulate(space, x, model, rng, inputs...)` with a measurement model draws a measurement, and `simulate(value, chain, rng)` a Markov chain's next value, from `chain.next(value)`. `nees()` and `NeesMonitor` test estimates against the truth as `NisMonitor` tests innovations, after Bar-Shalom, Li, and Kirubarajan (2001), §5.4.2, but only estimates of independent runs: one run's errors are correlated from step to step, so a sum over its steps is not chi-squared. A failed estimate adds NaN to the monitor rather than asserting. `nees()` takes any `GaussianForm`, and `nees<Path>()` one block, reading the truth by the same path. A monitor's window is sized as an Eigen vector is, or is `Cumulative`. `WhitenessMonitor` tests whether one run's innovations are correlated in time: it whitens each by the Cholesky factor of its covariance, so that a run whose covariances change can be tested and every coordinate weighs alike, and tests the normalized autocorrelations at lags 1 to $L$ together by $\sum_l N_l \rho_l^2$, chi-squared with $L$ degrees of freedom, where $N_l$ is the number of products summed at lag $l$. $L$ is a template argument, so the monitor keeps the last $L$ innovations inline for a bounded space and runs over the whole run.

**Why.** The first thing a user prints is a filter's state, and a particle filter holds thousands of particles. Printing is opted out of, as in Eigen, because Eigen already includes the stream headers unless told not to. One step per call, because a simulation interleaves the truth with the measurements drawn from it and the filter's steps, and its inputs change from step to step.

**Rejected.** A formatter for every type with an `operator<<`: it would collide with Eigen's and users' own. A filter printed as its state alone, so that a log line from a program with several filters didn't say which kind it came from; a filter names itself and nests its state. `simulate(model, x0, steps)`.

**Where.** `Core/Print.h`, `Models/Simulation.h`, `Models/Consistency.h`.

### batched-functions

*A batched function takes every point at once, and the library calls it once per batch.*

**Rule.** `batched()` among the named arguments of a model, a log-likelihood, or a transform says that its function takes the points as the columns of a matrix `X` and writes into a last argument `Y` that the library sizes once (`h(inSpace, outSpace, X, Y)`); column $j$ of the result depends only on column $j$ of the inputs, and nothing else about a call's columns is promised: they may come from several sigma-point sets, mixture components, particles, cells, or repetitions of `onEach()`, from one to `n` of them with `batched(n)`. With `writesJacobians()` beside it [returned-jacobians], the function writes its Jacobians: `wantsJacobian<Name>(Y)` says which blocks the method uses, and it writes `values(Y)` and `jacobian<Name>(Y, j)`, or once `jacobian<Name>(Y)` for a block `affine()` names `shared(path<Name>)`. Without it, a needed Jacobian comes by autodiff, of one column for `Linearized` and the iterated updates, and of the whole batch where every point's is needed [affine-coordinates], [likelihood-measurements]; the library calls the function once per sigma-point set and per batch of particles, and the Rao-Blackwellized filters with a shared covariance once per batch of their particles' or cells' means, in calls of at most `n` points with `batched(n)`, a run-time value [execution-policies]. Under a policy other than `Sequential` the calls may run at once on several threads, and their number, their sizes up to `n`, and which of them run at once are unspecified, so a batched function must be safe to call from several threads; under `Sequential` they run one at a time on the calling thread. Where each of several Gaussians takes a step of its own, as a mixture's components and the Rao-Blackwellized filters' particles and cells with covariances of their own do, the step is staged: every Gaussian's input is gathered, the function is called once per batch, and each Gaussian then finishes its step from its own columns, as its step alone would, bitwise. Under `Linearized` the input is the Gaussian's mean, with `writesJacobians()`; under a sigma-point method whose transform splits into its stages, the points and their root, the evaluation, and the moments from the outputs (an `UnscentedRule` or a `PointSet`, spread by axes that cannot fail), or under a divided-difference method [divided-difference-methods], it is the Gaussian's points, its root held beside them. A step is staged in the covariance form and in the square-root form, whose points are spread from the Gaussian's own factor as its step alone spreads them, and whose propagation by sigma points, of a component whose factor can't be formed, leaves that component as it was and gives its error; the information forms are not a mixture's components, and take no staged step. An `Iterated` update of a mixture's components is staged in rounds: each round calls the function once per batch at the iterates of the components still iterating, under `Linearized` or a staged sigma-point method, and each component takes its step from its own columns; a last round evaluates every component at its last iterate, and each update finishes from it. A component's iteration is kept in the filter's buffer between rounds, so the function is called as many times per batch as the most evaluations one component's update makes alone. Under a sigma-point method an uncertain input's points join the Gaussian's in each column, as in the step alone; the coordinates that `affine()` names are factored out as the step alone factors them, the function's Jacobians in them carried beside its outputs; an output whose size is not fixed at compile time is sized once, by the first Gaussian's transform, and no other transform calls the function to find it; and a point-mass filter's cells all carry a kernel or none, so every cell's transform has as many points. A Rao-Blackwellized filter's step, which spreads its points over the rest of the state with the sampled block given, factors out no `affine()` coordinates, staged or alone. Under `Linearized` a step with an uncertain input is not staged. Otherwise each Gaussian's step calls the function itself. Staging costs a function without `batched()` nothing per step: its steps run the code they ran before staging existed, and a filter that can stage holds only an empty buffer for it. A placed model keeps its function's named arguments; `blockwise()` calls each batched part once and `onEach()` its model once over every repetition's columns, but once per repetition where the model writes a Jacobian it shares, `shared(path<Name>)`, and reads an input with a value per repetition, on which that Jacobian may depend; both forward the Jacobians the parts write, or differentiated where one writes none. A user's space whose `normalize()`, `plus()`, or `minus()` can't take columns is not a `Space`.

**Why.** Evaluating at many points can cost more than the arithmetic: a lock, a table lookup, a GPU dispatch, or a call into another runtime has a fixed cost per call, which a batch pays once. Jacobians by block compute only the columns used; a shared one keeps $10^6$ particles from storing $10^6$ copies. Leaving the calls under a policy unspecified lets the policy's threads share a batch's points today, and lets a `Device` policy, or a named argument that asks for one call at a time, come later as an addition.

**Rejected.** Recording a step's calls in a dry run and replaying it once the batch is evaluated: the step would run twice and hold every Gaussian's intermediate state between the runs, and a step that branches on a value would need the value before the call that gives it. Detecting whether a function accepts a matrix: a generic lambda accepts anything, and a one-column body can compile for many and be wrong (`x.norm()` of a block). The name `columnwise`, which reads as mapping a one-column function. Returning the results, which allocates [allocation]. A Jacobian argument, which an argument count can't tell from one more space. A mark around the function, `batched(f)`, with `jacobians::perColumn()` for its Jacobians, the form until 2026-12-08 [argument-wrappers].

**Evidence.** Tests that count calls or compare with the per-point form, and that compare each staged Gaussian with its step alone, bitwise (`tests/Models/batched_across.cpp`, and for the square-root form `tests/Models/batched_forms.cpp`); a function that assumes of its columns only the bound gives the per-point results under every filter (`tests/Models/batched_contract.cpp`); negative compile tests. For the cost to unbatched functions, the examples, whose models are not batched, built at `-O2` before and after a change to staging, print the same and run the same instructions under callgrind.

**Where.** `Models/Batched.h`, `Transform::evaluateEach()`, the resolvers' `ResolvedFunction`, `ProcessStep`, `ModelTransform`, `PinnedMeasurement`, `PinnedStep`, `Blockwise`, and `EachStep` in `Placement.h`; the staged steps, `evaluateEachForStep()`, `evaluateEachForUpdate()`, `GivenEvaluation`, and `transformGiven()`, and `GivenLinearization`; for the square-root form `propagateRootsEach()`, `evaluateRootsForUpdate()`, `finishRoot()`, and `applyRootDeviations()`; for `Iterated`, `iterateEachForUpdate()`, `iterateRootsForUpdate()`, `RootIteration`, `StagedIterates`, and `GivenIterate`; for sigma points `preparePoints()`, `finishPoints()`, `withFactoredPoints()`, `evaluatePointsForEach()` with the layouts `ProcessColumns` and `MeasurementColumns`, `factoringAffine()`, `SizedOutput`, `GivenPoints`, and `transformGivenPoints()`.

### params-and-density

*The plain name evaluates a density, its parameters are `...Params`, and a closed list of abbreviations shortens names.*

**Rule.** The type that evaluates a distribution has the plain name. Where the values can be invalid, `...Params` holds them, caches what evaluation needs, and is checked once by `toDensity()`, which returns a density borrowing that cache [view-stamp]. A type whose values are always valid is its own parameters, checked when built [checked-factories]. Filters, mixtures, and hybrids are parameterized by the density and store its parameters. A statistic that reads the components, such as a mixture's moments, is the density's; one that reads only weights is also on the parameters as a `std::expected` (`ess()`, `kdeBandwidth()`). Identifiers use a closed list of abbreviations, and acronyms are camel-case words (style.md, Naming). `covarianceLower()` is the stored matrix; `covariance()` is the fallible accessor every Gaussian form shares [gaussian-forms].

**Why.** A factorization is cubic in the dimension and each evaluation after it quadratic, and a filter changes a covariance once per step and may evaluate it many times. Checking in `toDensity()` lets `logDensity()` return a plain scalar, and a density writes nothing, so threads share it. The form every distribution has gets the short name. The list of abbreviations is closed so that abbreviation does not spread one name at a time. Only the factorization checks that each component is a distribution, so moments on the parameters could describe none.

**Rejected.** A `toDensity()` on a type that is its own parameters: generic code would still branch on what it returns. An owning copy that evaluates: it copies every factorization. `Gaussian` for the parameters: the most common name could not evaluate. All-capital acronyms: a lowercase-first name can't follow the rule, and adjacent acronyms lose their boundary. A `covariance()` returning a reference in some forms: generic code needs one return type. `kernelDensity()` for `ParticleSet`'s `toDensity()`, which builds a `KernelDensity`: one state would reach its density by its own name.

**Where.** `Distributions/Params.h`; `docs/distributions.md`.

### propagation-vocabulary

*A step forward in time propagates, and a measurement model's output at a state is a predicted measurement.*

**Rule.** Carrying a state or a distribution forward through a process model or a chain is propagation: a filter's and a recursion's `propagate()` and `propagateJoint()`, the free `propagate()` of a point (the noise-free step, which gives a point) and of a distribution (with the process noise, which gives a distribution), and the propagated mean and covariance at $k+1 \mid k$. A measurement model's output at a state is the predicted measurement, always written with its noun, and `observe()` gives it. No name or text calls it a prediction, and "predict" names no step in time. A name from outside the library keeps its own words: another library's `predict()`, the conditional predictive ordinate, model predictive control.

**Why.** The estimation literature says "predict" in both directions, and qualifies it where both are near: Bar-Shalom, Li, and Kirubarajan (2001) write state prediction and measurement prediction. A bare `predict()` in an API is therefore ambiguous wherever a measurement is involved. "Propagate", the word much of the navigation literature uses for the time step, has no measurement sense, and "predicted measurement" is the phrase every tradition uses for the other direction.

**Rejected.** `predict()` for the time step, the Kalman-filter tradition's word: it leaves "predicted" ambiguous beside a measurement. A separate name for the propagation of a point, such as `noiseFreeStep()`: a point propagated gives a point and a distribution gives a distribution, and the arguments tell the two apart.

**Where.** `Models/ProcessModel.h` (`propagate()`, `PropagatedJoint`), the filters in `Filters/`, and the predicted measurement's moments in `Models/MeasurementReads.h`.
### policy-factories

*A policy is made by a factory in the namespace of its kind, and a parameter that sets how much work is done is a run-time value.*

**Rule.** A policy chooses how an algorithm runs and holds none of the problem's data; a call that states a fact of the problem, such as `reads()` or `additiveNoise(R)`, is a named argument and not a policy [argument-wrappers]. Every policy is made by a factory in a lower-case namespace per kind: `methods` (`linearized()`, `cubature()`, ...), `updates`, `reductions`, `resamplers`, `upkeep`, `splits` (`binomial()`, a `UnivariateSplit`), and `execution` (whose `sequential` is a constant, as `std::execution::par` is); the axes and repairs are [sigma-point-axes]. A policy's type sits beside its factory (`methods::Cubature`); the concepts stay in `Emrys`. A parameter that defines the algorithm is a template parameter (`Unscented<Alpha, Beta, Kappa>`); one that sets when or how much work is done, such as a threshold, a count, or a budget, is a run-time value (`gate(0.997)`, `iterated(method, {.tolerance = 1e-6})`).

**Why.** No one has to guess which policy takes braces and which a function, and a factory can name some template arguments while deducing the rest, refuse an argument with a message, and return what its arguments call for, where braces need a deduction guide per deduced scalar. A braced argument deduces nothing, so `iterated()` names its scalar, `double` unless written, and a `float` filter writes `iterated<float>(...)` [embedded-builds]. A run-time value can come from a configuration file.

**Rejected.** Braces for the empty tags and factories for the rest, which a reader must tell apart. Compile-time tolerances and iteration caps, which a configuration file could not set.

**Evidence.** `tests/policies.cpp` asserts each namespace's concept of every member, and `tools/check_policies.py` checks over the Doxygen XML that every member has such an assertion.

**Where.** `Models/Methods.h`, `Models/Condition.h`, `Models/Reduction.h`, `Core/Resampling.h`, `Distributions/Upkeep.h`, `Distributions/Splitting.h`, `Core/Execution.h`.

### argument-wrappers

*A call that wraps a value for another call is a named argument, a mark, or a combinator, and two tests tell them apart.*

**Rule.** A *named argument* says which parameter of the receiving call a value fills, so without it the call cannot tell what the value is: `reads()`, `additiveNoise()`, `offset()` in `affine()`, `consider()` in `observe()`, and `linearizedAbout(reference)`, where the state is linearized, in `propagate()` and `observe()`. A call takes its named arguments in any order and each at most once. A *mark* wraps a value whose role the receiving call already knows and adds one fact about it: where it belongs (`on<>()`, `onEach<>()`), which mode it is for (`when<>()`, `otherwise()` [by-mode]), what is the same at every point of a call (`shared()`), what else is returned about it (`withCross()`), what it is linearized about (`linearizedAbout(reference, input)` in `transform()` [linearization-reference]), and how it is held (`std::cref()`). The bare value is accepted in the same place, but for an alternative of `byMode()`, which is always labeled, and only the call a mark is given to reads its result. A mark is for a fact that a value usually carries alone. Facts that combine on one value are named arguments of the call that receives the value: how a function is called, `batched()` or `batched(n)`, that it writes its Jacobians, `writesJacobians()`, and that it returns an increment, `returnsIncrement()` [increment-models], are named arguments of the call that takes the function, which takes one function, so that each names it alone [batched-functions]. Two marks that may stack on one value, `withCross()` and `linearizedAbout()`, are accepted in either order with one meaning. A *combinator* takes values of one kind and returns a value of that kind, which goes wherever the kind goes: `blockwise()`, `on<Path>(model)`, `byMode()`, `fixedStep()`, and `withMethod()` of models; `iterated()` and `spread()` of methods; `gate(p, inner)` of reductions; `when()`, `whenEss()`, `whenSize()`, and `sequence()` of upkeep; `withFallbacks()` of axes. Combinators nest, since a composition is a tree. A wrapper whose result is complete alone, such as `sure<Tag>(v)`, an input known exactly, or `given(space, value)`, a block known from outside, is a factory of a value [braces-and-factories] and none of the three. A new wrapper is one of the three and its documentation says which; a new mark answers one of the questions above, or adds its question to this rule.

**Why.** The library called both an algorithm's choice and a model's facts policies, though a model's facts hold the problem's data, so the definition in [policy-factories] did not cover half of what the word named, and a user could not tell from it where a call may go. The two tests, whether the bare value is accepted and whether the result is a whole value of its kind, give each wrapper one place and its documentation one form: a named argument is listed with the calls that take it, a mark with the values it wraps and the calls that read it, and a combinator with its kind. That a named argument is given at most once, and a mark once per value, follows from the kind and need not be said of each. Marks nest, and a nest is read from the inside out and is either accepted in every order or refused in all but one, which a user must then remember; named arguments of the receiving call are flat and in any order, so facts that combine go there.

**Rejected.** Policy for every call in an argument list: it does not say where the call may go or how often. Placement as a kind of its own: `on<Range>(R)` and `on<Ownship>(model)` differ exactly as a mark and a combinator do, and `when<Value>()` labels by a mode's value as `on<Block>()` does by a block's tag. Marks for how a function is called, `batched(writesJacobians(f))`, the form until 2026-12-08: two facts of one function nested, in one order only. `batched(f, jacobians::perColumn())`, a second spelling of `writesJacobians()` for a batched function, which [policy-factories] counted as a policy though it chooses nothing about the algorithm. `batchSize(n)` beside `batched()`, a named argument that needs another, where the size is `batched()`'s own argument. A reference told apart by its position before the input it is for, the only argument the library read by position.

**Where.** `Models/NamedArguments.h`, `Models/Placement.h`, `Models/ByMode.h`, `Models/Batched.h`, `Models/PointOutput.h`, `Models/Transform.h` (`withCross()`, `linearizedAbout()`); [the user's page](../patterns.md), and [the page](../lookup.md) that lists which call takes which, which `tools/lookup_tables.py` checks against the tests and against the reference's groups of the named arguments, the marks, and the combinators of models.

### named-values

*Values that their types do not tell apart are named by named arguments, named functions, or typed values, by how they combine.*

**Rule.** Where the types of a call's arguments do not say what the values mean, the call names them in one of three ways. *Named arguments* [argument-wrappers], where the values are independent facts, each optional, given in many subsets: what a model reads, what it writes, and its noise. *Named functions*, static functions of the type built, where the type has a few complete ways to be built, each with a fixed set of required values that are converted together, or a way that names a family and not a parameter: `Gamma::fromShapeAndScale(shape, scale)`, `Gamma::fromMeanAndStdDev(mean, stdDev)`, `Gamma::exponential(scale)`, `MarkovChain::fromSojournTimes()`. A named function of two or more values of one type lists them in its name in order, as `fromShapeAndScale()` does, so that its name says which is which; a `create()` of two such values does not. *Typed values*, each a struct of one member written with braces, where a fixed positional list holds values of one type that could be swapped: `OrnsteinUhlenbeck<Bias>{TimeConstant{tau}, StationaryVariance{s}}`.

**Why.** Each spelling prevents one mistake at the least cost. The optional facts of a model combine in more subsets than functions could name, and a call per fact reads at the call site in any order. A function per way of building makes an invalid mix, such as a shape with a mean, impossible to write, where named arguments would need a check and a message for each mix they refuse; and `exponential()` says what no argument's name could. A typed value costs one pair of braces and makes a swap a compile error.

**Rejected.** Named arguments for every case: `Gamma{shape(a), scale(b)}` admits `Gamma{shape(a), mean(m)}`, which must then be refused. Bare scalars in a fixed list, told apart by their order alone: a time constant given as a variance compiles and runs.

**Where.** `Models/NamedArguments.h`, `Distributions/Gamma.h`, `Distributions/Categorical.h`, `Models/ProcessModel.h` (`TimeConstant`, `StationaryVariance`).

### braces-and-factories

*A type is built with braces on its name unless braces cannot build it, building can fail in a way the caller cannot check, a way of building needs a name, or it is a policy.*

**Rule.** A type the user names is built by its constructor, with braces: a space, a distribution's parameters, a built-in model, a filter, a monitor, a history. A factory exists only for one of four cases. Braces cannot build the type, since it holds a lambda, depends on which arguments were given, or mixes template arguments that are written with ones that are deduced: a free function, whose result's type the user never writes, as `measurementModel()`, `observe()`, `sure<Gyro>(v)`, and every named argument, mark, and combinator are [argument-wrappers]. Building can fail on a condition that takes the library's own computation to check: a static `create()` that returns a `std::expected`, the constructor private [checked-factories]. A way of building needs a name [named-values]: a static function of the type. It is a policy: a factory in the namespace of its kind [policy-factories]. A static function serves only a type the user names anyway, since it cannot deduce its class's template arguments. A type whose scalar is the one argument that braces would deduce beside written ones takes it as its last template parameter, `double` by default, and keeps its braces: `RandomWalk<Velocity, float>{q}`. No factory only forwards to a public constructor.

**Why.** A factory beside a constructor that does the same gives the user two names to look up for one thing, and a type's page of the reference is where its members are. A factory that must name its case is not added for uniformity alone. A failure that the caller cannot check beforehand is an outcome to handle [checked-factories], which a constructor cannot return. The cost of braces on a class template is its deduction guides, which the reference leaves out (style.md), so the user's documentation lists the ways each such type is built.

**Rejected.** A factory for every type, as Rust has: Rust's `Type::new()` names the type, and a static member in C++ cannot deduce its class's template arguments, so the factories would be free functions, a second name beside each type a user holds, and a space is used as a type and could have none. Factories for the built-in models, which would deduce a `float` scalar: their types are written where a class holds one, and the defaulted scalar serves `double`.

**Where.** `Models/ProcessModel.h` and `Models/MeasurementModel.h` (free functions), `Distributions/Gamma.h` and `Distributions/Categorical.h` (static functions), `Filters/KalmanFilter.h` (braces with deduction guides); [the user's page](../patterns.md).

## Spaces

### discrete-spaces

*Discrete values live in their own family of spaces.*

**Rule.** A discrete space is a finite set of values: `Finite<N>`, `Named<Values...>`, and `DiscreteProduct<Axes...>`, whose values take one value in each axis. The `DiscreteSpace` concept shares nothing with `Space`. Axes are tags addressed by tag path, and a named value by its tag; `valueOf<Turn>(space, at<Cell>(3))` takes a name or an index per leaf axis, checked when compiling. A value is stored as its flat index, with the last axis varying fastest, so a nested product flattens as one that lists its axes in place, and a Kronecker product of per-axis matrices is indexed the same way. A discrete space is not resizable: a new set of values is a new space and a new distribution. There is no discrete `Repeated`. Probabilities are kept as log-weights.

**Why.** Modes, grid cells, and sensor states need probabilities but no differences or means, so forcing them into `Space` would make every space-aware algorithm skip them. Products are needed early: a maneuver regime with a sensor's inlier and outlier state is a mode with two axes. A flat index keeps a value a plain integer for storage and for an update's mode label, while names keep user code free of index arithmetic. Log-weights survive a long run of likelihoods that would take a probability below `double`'s range. A resize can't keep the old values' meaning: changing one axis's cardinality moves most flat indices, a new value has no default probability (zero can never recover in log space), and every transition matrix, emission table, and per-mode component needs new entries only the user can give. So a resize would take as much input as a new distribution. The variable-structure IMM (Li and Bar-Shalom) also builds its new mode set from the old one.

**Rejected.** A resizable discrete space (above). An index as a template argument. A discrete `Repeated`, whose cardinality grows exponentially with a run-time count; the usual design is one filter per track. The name `Product`, which `using namespace Eigen;` beside `using namespace Emrys;` would make ambiguous with `Eigen::Product`. A nested `Spaces` namespace, which would not avoid that and would lengthen every tag.

**Where.** `Spaces/Discrete.h`, `Distributions/Categorical.h`.

### sizes-and-dimensions

*`size()` counts elements, and a dimension says whether it is of values or differences.*

**Rule.** A distribution's `size()` counts its elements: mixture components, particles, grid cells, modes, conditionals. A distribution of one element has none. `valueDimension()` is the length of a mean or a sample, and `differenceDimension()` the rows of a covariance and the degrees of freedom; there is no bare `dimension()`. A space implements only the member `valueDimension()`, and generic code calls the free functions. A discrete space has a cardinality and no dimension; a `DiscreteProduct`'s parts are axes. The names in full are in style.md, Types.

**Why.** A value and a difference may differ in size (a unit quaternion has 4 coordinates and 3 degrees of freedom), so a Gaussian has two dimensions, and one `size()` can't be both. Neither gets the bare name: the manifold's dimension is the difference dimension, while most readers would take `dimension()` to be the length of the mean. `size()` counting elements matches Eigen and the standard library, where it counts what is iterated, and leaving it off a single density makes a size trigger on a `GaussianParams` a compile error rather than a no-op. "Axis" frees "dimension" for its continuous meaning.

**Rejected.** A space's `size()`, `FixedSize`, `Stride`, and `MaxSize`: a space's `size()` counted coordinates, against the rule that `size()` counts elements. `Stride` (not a dimension) and `ElementValueDimension`, for what is now `ValueDimensionStep`. `isValidValueDimension`, for what is now `allowsValueDimension`. A `constexpr` free `valueDimension()`: it can't be constant for a resizable space or for a user's space without `constexpr` members, so `valueDimensionAtCompileTime<S>` is the compile-time spelling, as Eigen has `RowsAtCompileTime` beside `rows()`.

**Where.** `Spaces/Space.h`; style.md, Types.

### index-names

*The index utilities have short names.*

**Rule.** The functions that turn a tag path into an Eigen index are `idx()` for values and `diffIdx()` for differences, and the ones that give an Eigen object's block for a path are `block()` for values and `diffBlock()` for differences; `diff` is the one exception to full names before the closed list of [params-and-density]. Each is one name with overloads told apart by their arguments: `idx<Space, Path>()`, `idx<Path>(space)`, `idx<Path>(space, k)`, and `idx<Space, Path>(k)`, the first a constant expression where the path names a single coordinate; `block<Path>(space, x)`, `block<Path>(space, x, k)`, and `block<Space, Path>(x)`, each Eigen's block of the rows, sized at compile time where the type fixes the size, and `diffBlock` with the same three; and for a matrix over differences whose rows and columns may be in different spaces, such as a Jacobian, `diffBlock<Row, Column>(rows, columns, m)`, `diffBlock<Row, Column>(space, m)`, and `diffBlock<Space, Row, Column>(m)`. A path as a value is `path<Tags...>` [tag-addressing].

**Why.** These names sit inside subscripts and on both sides of an assignment, often two to a line (`m_cov(diffIdx<S, RowPath>(), diffIdx<S, ColPath>())`, `block<Position>(outSpace, y) = block<Position>(inSpace, x) + dt * v`), where longer names pushed ordinary lines past the column limit and buried the paths, which are what the reader needs to see. `diff` reads as "difference" without a lookup; a bare `d` could mean delta, derivative, or dimension. `block` is Eigen's word for the same thing, and the free function collides with neither `Composite::block<I>()` nor Eigen's `.block()`, which are members.

**Rejected.** `differenceIdx`, for the length. A variable template for the compile-time form beside `idxIn()` and `diffIdxIn()`: every form names its space, as a type or an object, so "In" said nothing the arguments don't, and a reader had to remember which form had it. `tagPath` for the path value: `path` collides only with `std::filesystem::path`, and only under two using-directives at once, which model code has no reason to write. `segment` for the accessor, Eigen's name for a vector's block: the same call takes a matrix of points and a block of a covariance.

**Where.** `Spaces/TagPath.h`, `Spaces/Indexing.h`.

### covariance-reset

*A covariance moves with its mean, by each block's reset Jacobian, and costs nothing where that Jacobian is the identity.*

**Rule.** An update that moves the mean by a step, $x^+ = x \boxplus \hat\delta$, and computes the covariance in the tangent space at $x$, moves it to the tangent space at $x^+$ by the reset Jacobian, $P^+ \leftarrow G P G^T$. The space supplies $G$ block by block: the identity for a block without its own `plus()` or one that declares `identityReset`, a closed form where it has `resetJacobian()`, and otherwise autodiff of its `plus()` and `minus()`. Where every block has the identity, the reset compiles to nothing. It applies to every Kalman-family update, a Gaussian's conditional, and the information forms' reference [gaussian-forms]; where one covariance is shared by points that moved by different steps, it is left out as part of that approximation, and `PerPointCovariance` applies it per point. It is the default carry of a filter's update, which may name another [covariance-carries], and the one carry of every other operation that moves a mean.

**Why.** Without the reset a covariance is labeled with a mean it was not computed at, and a hand-written error-state filter does it (Solà 2017, §6.3; Mueller, Hehn, and D'Andrea 2017, who correct its omission in Markley 2003). $G$ belongs to the space, not to the measurement as the update's form does [covariance-update-forms], because it is geometry that every update moving a mean needs. It is decided at compile time because most spaces need nothing, and the benchmarks [benchmarks] compare against hand code that never multiplies by an identity. Autodiff is the default because it is correct with no work from the space's author.

**Rejected.** A compile error for a space with its own `plus()` and no Jacobian: autodiff makes the default correct. A dense $n \times n$ $G$, which would multiply mostly by the identity.

**Evidence.** `tests/Spaces/reset.cpp`; the attitude problem in the benchmarks, with the closed form and the autodiff arms.

**Where.** `Spaces/Reset.h`.

### covariance-carries

*A filter's update carries its covariance by a policy, the reset by default, and on a group may keep its local or its parent frame's error instead.*

**Rule.** An update that moves a mean, $\hat{X}^+ = \hat{X} \, \mathrm{Exp}(\delta)$, carries the covariance computed at $\hat{X}$ as $G P G^T$, for the $G$ of a carry, an argument of `observe()`: `carries::reset()`, the reset Jacobian [covariance-reset]; `carries::local()`, which keeps the local frame's error, the left-invariant EKF; or `carries::parent()`, which keeps the parent frame's, the right-invariant EKF (Barrau and Bonnabel 2017). The carry of the space's own frame [lie-groups] is the identity, and the other is the adjoint block by block, $\mathrm{Ad}_{\mathrm{Exp}(-\delta)}$ for `parent()` in the local frame and $\mathrm{Ad}_{\mathrm{Exp}(\delta)}$ for `local()` in the parent frame. The default is the measurement model's `DefaultCarry` where it states one [group-models] and the method is `Linearized`, alone or iterated, and the reset otherwise. `carries::parent()` on a block that is not a `LieGroup` is a compile error, and on a block whose product commutes every carry is the identity. A carry is a policy of a filter's update alone: a prediction, a conditional, `join()`, `asPose<>()`, and the information forms' reference keep the distribution, by the reset. Under a sigma-point method the update spreads its points from the space's differences whatever its carry [sigma-point-axes], and the documentation of `carries` tabulates the pairs of method and carry that have a source. Under `iterated(linearized())` the mean iterates as [iterated-update] says, and the covariance under `local()` or `parent()` on the measurement of the form that matches it is the linearization's at the prior, carried once over the whole step (Goffin et al. 2024); under `reset()`, and on any other measurement, it is the last iterate's. An iterated sigma-point method spreads each iterate's points by the posterior covariance moved to the iterate by the reset, and carries the last linearization's posterior once, over the whole step, by the update's carry; one iteration is the update without iterating, and no source gives this filter under an invariant carry. The smoother takes a carry, the reset by default: under `local()` or `parent()` its step is the invariant Rauch-Tung-Striebel smoother of van der Laan et al. (2020) over that frame's differences. The covariance form's update takes the carries. The square-root and U-D forms' take them by carrying their factors, $G S$ or $G U$ with $D$; under `iterated(linearized())` with the carry that matches the measurement they fold the linearization at the prior into their factor, carry it once over the whole step, and move the mean by the last iterate's step, as the covariance form does. The information forms take the reset alone: a carry moves the reference to the posterior mean, which their update does not solve for and a singular precision does not have.

**Why.** Which frame's error a filter keeps across its step is the premise of an invariant filter, and with the one that matches a measurement's form its Jacobian does not depend on the estimate. The three $G$ agree at zeroth order in $\delta$, so the choice keeps a filter consistent to first order either way and decides which Jacobians are constant. One filter mixes forms, a position fix observed in the parent frame beside a landmark observed in the local one, so the carry is the update's, not the filter's or the space's. Every other operation moves a distribution, has no measurement whose form a carry could suit, and is defined by no published invariant filter, so it keeps the distribution. The spread is from the space's differences because those are what the covariance is over, and UKF-M (Brossard, Barrau, and Bonnabel 2020) spreads in the frame whose error it keeps, which is a state in that frame here. A sigma-point method defaults to the reset because a model's form makes its Jacobian independent of the estimate only under linearization, which spread points do not use. The iterates' spread is moved by the reset because the carry is the update's policy, applied once to the update's step, and between iterates no update has been made; this is the iterated posterior linearization filter on the group, and with one iteration it is the update itself. The iterated rule is the source's: the invariant Jacobian is the same at every iterate, so the covariance is taken once. The smoother's paper derives the carries' moves between its means, and does not say which a smoother over a filter that used both takes, so the caller names one.

**Rejected.** A carry on the space; the frame is the space's [lie-groups], and which error to keep is a choice per measurement. A carry on the filter. Axes that named a frame, `roots::local()` and `roots::parent()`, with the update spreading in its carry's frame by default and a pair of frame and carry that no paper describes compiled only when both were named, the design until 2026-12-15: the space's frame gives the spread its frame, and those axes turned the covariance by the adjoint at every spread. Carrying each iterate's spread by the update's carry, which applies the carry at every iterate rather than once. The names `none()` and `adjoint()`, for what each does to the matrix and not which error it keeps, and `leftInvariant()` and `rightInvariant()`, whose sides the papers name in crossed ways. Refusing the pairs without a source, which the user may assemble. The carry applied after the last iterate under `Iterated`, which no source examines.

**Evidence.** `tests/Models/carries.cpp`; `tests/Models/group_models.cpp`, the iterated update and the smoother; `tests/Models/carries_forms.cpp`, the square-root and U-D forms against the covariance form; `examples/invariant_ekf.cpp`.

**Where.** `Spaces/Reset.h` (`carries`), `Distributions/Roots.h` (`roots::Local`, `roots::Parent`), `Models/Condition.h`, `Models/IteratedUpdate.h`, `Models/GroupModels.h`, `Smoothers/GaussianHistory.h`.

### unit-quaternion

*The library has a unit quaternion space, stored as Eigen stores a quaternion and viewed through a map.*

**Rule.** `UnitQuaternion` stores (x, y, z, w), the order of `Eigen::Quaternion::coeffs()`, so a state's attitude block is exactly what an `Eigen::Quaternion` stores, and its product is Eigen's (Hamilton's). Differences are rotation vectors in the frame its parameter names, the local frame by default [lie-groups]: $q \boxplus \delta = q \otimes \mathrm{Exp}(\delta)$ and $q \boxminus p = \mathrm{Log}(p^{-1} \otimes q)$, or $\mathrm{Exp}(\delta) \otimes q$ and $\mathrm{Log}(q \otimes p^{-1})$ in the parent frame (Solà, Deray, and Atchuthan 2018), unless its second parameter names another chart [rotation-charts]. `normalize()` keeps $w \ge 0$. `exp()` and `log()` are the space's own, smooth at zero, and its reset Jacobian is the closed-form right Jacobian, or left Jacobian in the parent frame [covariance-reset]. `UnitQuaternion<>::map()` returns an `Eigen::Map` over a block, always a view, never a copy; a block it can't view, or a plain matrix passed as a temporary, is a compile error. `map()` is a member of the space, not part of the `Space` concept, since nothing generic calls it. It is the library's SO(3) [lie-groups], and a `Rotation` that heads a pose [pose-groups].

**Why.** Attitude is the most common state that is not a plain vector, and a user who writes the space must get the small-angle series, the double cover, and autodiff-safe branches right. Keeping Eigen's storage means the user's quaternion and the filter's are one object, not a conversion with an order to get wrong. A map is the only way to write in place and costs nothing in a debug build; a map that silently became a copy for an expression would carry a lifetime rule that held only sometimes.

**Rejected.** (w, x, y, z), which matches Eigen's four-scalar constructor but not its storage, so every view would be a copy. A `toEigen()` that returns a copy, and a `fromEigen()`: writing through the map does both. A generic `view(space, block)` customization point, which waits for a second space that wants a typed form (S², SE(3), geodetic).

**Where.** `Spaces/UnitQuaternion.h`.

### rotation-charts

*A rotation steps and spreads its differences in the chart its type names, the rotation vector by default.*

**Rule.** `UnitQuaternion<Frame, Chart>` takes the chart of its differences after its frame, `charts::RotationVector` by default. A chart is a vectorial parameterization of rotation (Bauchau and Trainelli 2003): the vector of a rotation by $\theta$ about the axis $a$ is $\phi(\theta)\, a$ for an odd generating function with $\phi'(0) = 1$ (Barfoot, Forbes, and D'Eleuterio 2021), and `plus()` is $q \otimes R(\delta)$, or $R(\delta) \otimes q$ in the parent frame, with $R(\delta)$ the rotation whose vector is $\delta$. `plus()`, `minus()`, and the reset Jacobian follow the chart; `exp()`, `log()`, `compose()`, the inverse, the adjoint, and the right Jacobian stay the group's. The built-in charts are `charts::Cayley<m>`, the higher-order Cayley transforms with $m$ a positive integer, and `charts::GeneralizedRodrigues<a>` (Crassidis and Markley 2003), whose $a = 0$ and $a = 1$ are the types `Cayley<1>` and `Cayley<2>`. A chart written from scratch satisfies `RotationChart` with $\phi$, its first two derivatives, and its inverse; the space's maps are written once from these, and a built-in chart gives them in closed form. A `PoseGroup` takes its rotation's chart and steps as $(R(\phi), J(\phi)\, \rho_i)$, with $J$ the chart's left Jacobian. `asSpace()` refuses a target in another chart.

**Why.** A chart changes no extended filter's estimate to first order, since every chart agrees with the rotation vector there, but it changes an unscented filter's at its sigma points, and published filters choose differently: USQUE (Crassidis and Markley 2003) spreads in generalized Rodrigues parameters. A type parameter keeps the chart of a covariance known to every model and update that reads it, as the frame does [lie-groups]. The second derivative is what the pose's reset takes, since its block below the rotation's columns differentiates the chart's Jacobian. The adjoint turns a chart's vector as it turns a rotation vector, so the carries between the frames are exact in every chart.

**Rejected.** A chart on the pose apart from its rotation's, which would put the marginal of the rotation in another chart than its space says. A floating-point order for `Cayley`, which the higher-order Cayley transforms do not have. A chart given by $\phi$ alone, with its derivatives by automatic differentiation inside the space, which nests dual numbers in a model's own.

**Evidence.** `tests/Spaces/rotation_charts.cpp`: each closed form against the generic path, the reset of a rotation and of a pose against central differences of `plus()` and `minus()` in each frame, the pose's step against the chart's left Jacobian, and the adjoint relating the frames in each chart.

**Where.** `Spaces/RotationCharts.h`, `Spaces/UnitQuaternion.h`, `Spaces/PoseGroup.h`.

### lie-groups

*Lie groups are spaces in this library, each taking its differences in the frame its type names, and navigation is domain models written on them.*

**Rule.** `LieGroup` refines `Space` [difference-spaces] with a product: `compose`, `inverse`, `identity`, `exp`, `log`, `adjoint`, and `rightJacobian`, const members that take a column per operand in any scalar and write through `out` as `plus()` does, which the library calls through free functions of the same names that take the space first. A group whose product does not commute takes the frame of its differences as a template parameter, `frames::Local`, the default, or `frames::Parent`: its `plus()` and `minus()` are $x \cdot \mathrm{Exp}(\delta)$ and $\mathrm{Log}(b^{-1} \cdot a)$ in the local frame, a step in the value's own frame, and $\mathrm{Exp}(\delta) \cdot x$ and $\mathrm{Log}(a \cdot b^{-1})$ in the parent frame, a step in the frame the value is expressed in. A group whose product commutes takes no frame, since its two are one: `Linear` and `Periodic` are groups under addition, and `isAbelian<S>` says where the adjoint is the identity at every value; a group written from scratch that declares both `abelian` and a `Frame` is a compile error. `UnitQuaternion<Frame>` is SO(3) [unit-quaternion], `PoseGroup` is the family of poses [pose-groups], and a `Composite` or `Repeated` of groups is one block by block, each block in its own frame; a space with a `plus()` of its own that is not a group, such as a unit direction, stays a `Space`. A group's size may be known only at run time. `compose(space, a, b)` is the group product, one after the other. Every name in the API says a frame: a value's own frame is its local frame, the frame it is expressed in its parent frame (`frames::Parent`, `carries::local()`, `localFrame()`, `parentFrame()`), and right and left name only where $\mathrm{Exp}(\delta)$ sits in a product. `checks::checkGroup()` in `Checks/GroupChecks.h`, which no umbrella includes, checks a group's members against each other. EmrysNavigation holds the domain: inertial mechanization, IMU preintegration, wheel odometry, legged contact, GNSS, magnetometers, gravity, and geodetic frames, written on these spaces. It launches when it has those models, not with the spaces as its content. `Core`, `Spaces`, and `Models` move to a base project only when a third project consumes them.

**Why.** A group is geometry, not navigation. The optimizer, the graph library, the controller, and the sampler need $SE(3)$ and none of them navigates, so groups in EmrysNavigation would make each depend on it. The quaternion is also the one space whose differences have another size than its values: the tests run the manifold paths through it and the attitude example's state is one, so outside the library the tests would need a copy. A navigation project holding only spaces would launch with nothing a navigation user came for. The frame of the differences is the space's because a filter's covariance, its parts, its models' Jacobians, its noise, and its sigma points are all expressed in it, and the frame changes estimates: a sigma-point method spreads its points from the space's differences, as UKF-M (Brossard, Barrau, and Bonnabel 2020) spreads them in its frame. A filter of the parent frame's error, the right-invariant filters' (Barrau and Bonnabel 2017), is then a state in the parent frame, which works there at no added cost; with every group in its local frame, such a filter turned its covariance, its Jacobians, and its spread by the adjoint at every step. A type parameter keeps all of these in one frame at compile time, where an argument of each call would let two of them disagree. Which error an update keeps stays the update's choice, per measurement [covariance-carries], since a filter mixes measurement forms whose invariant Jacobians are in different frames. A group whose product commutes has one frame, so a frame there would be a choice with no effect. `Linear` and `Periodic` are groups so that a pose beside a bias is a group block by block, with no case for the bias. `compose` is the product's name in GTSAM and manif and in mathematics. Body and world fit only a pose from body to world coordinates; local and parent fit any group and any child of a pose.

**Rejected.** `times()` for the product, which is not the field's name and reads oddly on `Linear`; `composeGroups()` or `composeSpaces()`, which would mean building a product space, as `Composite` does. One frame for every group, the local frame, with the parent frame's filters turned into it by the adjoint at every step, the design until 2026-12-15. Left and right copies of each group, which double the types for one parameter. A frame held at run time, which leaves a Jacobian's frame unknown to the type that uses it. The names left and right for the frames, which say where $\mathrm{Exp}(\delta)$ sits in a product and which the papers cross. `hasIdentityAdjoint<S>`, the name until question 14, which names a consequence of a commuting product rather than the property. $SE(3)$ and $SE_2(3)$ as types of their own, which the pose family covers with any number of vectors [pose-groups]. `times()` for the product, which is not the field's name and reads oddly on `Linear`. Body and world in the API's names. The groups in EmrysNavigation, launched alongside this library. A base project for the spaces now, with one consumer. Leaving every group to the user, which hands each one the small-angle series and Jacobians that [unit-quaternion] exists to spare them.

**Evidence.** `tests/Spaces/group.cpp`, which checks each group's members against each other in each frame, a pose against homogeneous matrices, and a group of run-time size; `tests/Models/group_models.cpp`, where filters on a pose in each frame give covariances related by the adjoint after a step, through the model and through a fixed step.

**Where.** `Spaces/Group.h`, `Spaces/UnitQuaternion.h`, `Spaces/PoseGroup.h`, `Checks/GroupChecks.h`.

### pose-groups

*A pose is a rotation, the vectors that share it, and its children, and any rotation may head one.*

**Rule.** `PoseGroup<R, Members..., Frame>` is a rotation `R` and the vectors it turns, tagged blocks as in a `Composite` with a `Repeated` among them for a count known at run time, followed by its children, each a `PoseGroup` or a `Repeated` of one; a member of another kind is a compile error. Its frame [lie-groups] comes last, `frames::Local` by default, and a rotation in another frame than the pose's, unless its product commutes, or a child in another frame, is a compile error. Its product turns each vector of the right operand by the left's rotation and adds, so $SE(2)$, $SE(3)$, $SE_2(3)$, and $SE_K(3)$ are its instances. A child is the transform from its parent's frame to its own; the group of a tree is the product of its nodes' groups, so each node's $\boxplus$, adjoint, and right Jacobian are its own, and a path names a child's parts through it. Poses with rotations of their own, each to the world, are siblings, blocks of a `Composite`. A vector is the only way to share a rotation, and `Join<P...>` is the pose of poses that share one: their rotations are one tag type, their vectors disjoint, a `Join` of `Join`s flattens, and it keeps its inputs' names for `marginal<>()` and `join()` [pose-parts], while a path names its vectors by their own tags. `R` meets `Rotation`: a fixed-size `LieGroup` with `ActionDimension` and `rotationMatrix()`, `integratedRotation()`, and `actionJacobian()`, from which the family's product, exponential, and adjoint are written. `UnitQuaternion` is one, and so is every `Periodic` space of one coordinate, one period being one turn, so a heading in any unit heads a planar pose. The right Jacobian is in closed form under a rotation that gives `rightJacobian()` and `actionRightJacobian()`, as the library's do, and otherwise a 12-point Gauss-Legendre quadrature.

**Why.** The vectors that share a rotation are the invariant filters' groups (Barrau and Bonnabel 2017), a velocity, a position, and contact points or landmarks, whose count may change while the filter runs, so one family with a run-time member serves them all. A child's product does not involve its parent, so the hierarchy adds paths, exact marginals of any nodes, and forward kinematics, and no group structure; bodies whose errors should combine in the world are siblings. A rotation given by three members lets a user's rotation head a pose with no change to the family. The group and its action on the plane are the same in any unit, and uses that are not headings are real, a signal's phase turning an I/Q pair, so no `Periodic` is refused. A pose and its rotation share a frame because the rotation's differences are rows of the pose's, and a tree shares one so that its covariance has one convention.

**Rejected.** The names `ExtendedPose`, which reads oddly at the family's ends, `PoseGroup<Attitude>` and `PoseGroup<Compass, Place>`, and `Pose`, the tag a user is likeliest to write, ambiguous under `using namespace Emrys`. A child whose rotation is fixed at the identity, to hold a vector of its parent's frame. A marker that a `Periodic` is a heading. A path through a `Join`'s inputs, `path<Legs, LeftFoot>`.

**Evidence.** `tests/Spaces/group.cpp`: a pose against homogeneous matrices, a pose with a child and with a repeated child as the product of its nodes, the closed right Jacobian against the quadrature, and a planar pose under a heading in degrees.

**Where.** `Spaces/PoseGroup.h`.

### pose-parts

*A part of a pose is its rotation with any of its vectors, in the pose's frame, and is taken apart and put together exactly.*

**Rule.** A part's differences are steps in the pose's frame [lie-groups] everywhere in the API: a covariance, a Jacobian, a model's reads and writes, and noise. A read of some of a pose's vectors takes the smaller pose of the rotation and those vectors, a group whose own adjoint and Jacobians serve, and models placed on parts of one pose write them side by side [model-placement], the library turning each Jacobian into the pose's differences; `affine()` [affine-coordinates] does not factor a part. A marginal keeps the rotation: `marginal<>()` of vectors is the pose of the rotation and those vectors, in the order named, and of a node or subtree is that node or subtree, each exact. A conditional is given the rotation and returns the vectors in their own coordinates, exactly; a child of a given node, which conditioning moves, is reset about its new mean [covariance-reset]. The vectors without their rotation are not a part, and naming them is a compile error. `independent()` puts siblings side by side and `join()` puts the marginals of a `Join`'s inputs back together, resetting where their rotations' means differ. `asComposite()` and `asPose<>()` convert a pose to and from the `Composite` of its blocks, both ways, to first order, for a Gaussian in moments. A matrix of noise on a pose's vector names its frame, `localFrame(Q)` or `parentFrame(Q)`, either mark goes on a part of a pose or on a group whose product does not commute, a matrix on a `Composite`'s vector is plain, and a scalar goes on either, plain or marked, and marked on a pose's rotation is noise equal on every axis whose turn adds only how the rotation's noise moves the vectors; nothing else compiles, nor a mark on a selection of repetitions or by `onEach()`. Noise in the other frame than its group's is turned into the group's differences by the adjoint at the step's mean, $\mathrm{Ad} \, Q \, \mathrm{Ad}^T$ with $\mathrm{Ad}$ that of $\hat X^+$ or its inverse, in every form and by every method; a fixed step holds it as given and turns it at each step, and noise in the group's own frame costs what a plain matrix does. A particle filter and the Cramér-Rao bound refuse noise in the other frame at compile time [cramer-rao-bound]. Noise in any other frame is an uncertain input the dynamics read [propagation-inputs]. `insert<Path>(state, element, method, model, inputs...)` inserts a vector or a child of a pose by a model [several-resizable-blocks], on every form of the Gaussian. An `on<>()` factor of a part in a `Product` is a density of its values (#111).

**Why.** One convention for a part's differences means a model, a covariance, and noise written for a part agree without a conversion at each boundary, and the pose's frame is the differences' own. The smaller pose is a group, so a model of a velocity measurement has the adjoint and the Jacobians it needs without the rest of the state. The marginal is exact because dropping vectors is a homomorphism of the group; dropping the rotation is not, since the product $v + R v'$ needs $R$, and given the rotation the vectors are linear. The conversions are first order because a vector's local differences and its own coordinates differ by the rotation's action, which depends on the step. A frame for the noise said at the call keeps a matrix given in one frame from being read in the other, and lets a sensor's noise be given in the frame it is specified in, an IMU's in the body's, whatever the state's frame. The turn is taken at the mean after the step because the noise enters there, $\hat X^+ \mathrm{Exp}(w)$, and it is exact for a step that is the group product, `localVelocity()`, where filters on the pose in each frame stay related by the adjoint. A particle filter would turn the noise at each particle, and the bound's transition density would have a covariance that depends on the state, so both refuse it rather than approximate it.

**Rejected.** Reading the whole pose for a part's model, which mixes the rotation's differences into every vector's under the adjoint and charges each measurement for the state. A marginal of vectors without the rotation, in their own coordinates, which is not a part. A matrix of noise on a pose with no frame named. Turning noise in the other frame at the prior mean, where the step's noise has not entered. A fixed step that caches the turned noise, which changes with the mean.

**Evidence.** `tests/Models/group_parts.cpp`, `tests/Models/group_run_time.cpp`, and `tests/Distributions/compile_errors.cpp` and `tests/Models/compile_errors.cpp`, the cases of the vectors without their rotation and of noise placed without a frame.

**Where.** `Spaces/PoseGroup.h`, `Distributions/PoseConversion.h`, `Models/NamedArguments.h` (`localFrame()`), `Models/Insertion.h`.

### linear-space

*The plain space is named Linear, for its structure rather than its set.*

**Rule.** The space whose values are any real vectors, with $x \boxplus \delta = x + \delta$ and $a \boxminus b = a - b$, is `Linear<N>`.

**Why.** What the library uses about that space is its structure, not its set: `isLinear<>`, `hasPlainValues<>`, and the one-pass weighted moments depend on `plus()` and `minus()` being addition and subtraction, and $\mathbb{R}^n$ with a `plus()` of its own would be the same set and no longer `Linear`. "Linear space" is the standard synonym for a vector space. That "linear" also describes models is handled by the rule to say "affine" for $Ax + b$.

**Rejected.** `R<3>` (breaks the rule of full names). `Real<3>` (reads as a number type, and collides with `Real` in `Eigen::NumTraits`). `Reals<3>` and `RealSpace<3>` (read awkwardly in `GaussianParams<Reals<3>>`). `Euclidean<3>`, the runner-up, which names the metric the filters assume but makes no claim about the operations, which are what the code checks.

**Where.** `Spaces/Coordinates.h`.

### no-bounded-coordinates

*There is no bounded coordinate type.*

**Rule.** The coordinate types are `Linear` and `Periodic`. A quantity that can't be negative, such as a range or a speed, is `Linear`. Where a filter must keep it nonnegative, the user estimates the vector it is the length of and measures the length, or estimates its log. A distribution with a bounded support states the support itself: `Gamma` is zero below zero, and `Uniform` takes an explicit box.

**Why.** A coordinate that reflects a value back across a bound makes $x \boxplus \delta$ nonlinear, while every Gaussian operation treats it as the identity: samples were folded and the density was not, so near a bound they disagreed (with mean 0.2 and $\sigma = 1$, 42% of the density's mass lay below zero, and the samples' mean was 0.817), and a reflected mean kept the old sign of its cross-covariances. The reset [covariance-reset] could carry that sign through an update but not through a propagation. Reflection is the physical answer only for the length of a vector that passes through the origin, and there the standard model is the vector. A bounded type can be added after the first release without breaking any user; changing what a released one means could not.

**Rejected.** `Bounded<{.lower, .upper}>` and `Magnitude<>`, which were removed for the reasons above. Folding the density to match the samples, which breaks the quadratic form that conditionals and updates rely on. Refusing a Gaussian on a bounded space, which would have to reach every place a Gaussian is built while particle and kernel densities still disagreed with their samples.

**Where.** `Spaces/Coordinates.h`.

### several-resizable-blocks

*A composite may have several resizable blocks, and only a space with at most one takes its sizes from a length.*

**Rule.** A `Composite` may have any number of resizable blocks, in any position and at any depth, so a state can hold several growing sets (`Composite<Pose, Tracks, Landmarks>`). A block after the first resizable one has its offset only at run time. Only a space with at most one resizable block takes its sizes from a length: it has `resize(n)`, and the constructors and resizes that infer sizes from a length require it. A space with several is built with its counts, and grows and shrinks one block at a time through `insert<Path>()` and `erase<Path>()`. A resizable block inside a `Repeated` stays rejected: ragged data flattens into sibling sets (`Composite<Fleet, Sensors>`), with each sensor's vehicle kept outside the state as a known association.

**Why.** A state with two growing sets could not be written otherwise. The single-block rule was also order-dependent where the library builds a composite: `TagPaths<Ownship, Fleet>` compiled and `TagPaths<Fleet, Ownship>` failed. Inferring the split from a length can't be made safe: the right total split the wrong way (two tracks and five landmarks against data for three and three) would go unnoticed, so with several blocks the counts must come from the caller's space, and the check is at compile time.

**Rejected.** A resizable block inside a repeated one, which would need a run-time index per repeated block crossed, a space per element, and index vectors in place of strided sequences everywhere, for a case that sibling sets already express.

**Where.** `Spaces/Composite.h`.

### coordinate-parameters

*A coordinate type's parameters are template arguments, and an interval is spelled by its ends.*

**Rule.** `Periodic<{.lower, .upper}, N>` takes its half-open interval as a structural template argument, so a tag needs no constructor, a fixed-size coordinate type is an empty type, and the parameters are part of the type. Both ends must be given; an omitted one is NaN, which a `static_assert` rejects. The common angles are named by the ends of their interval, as MATLAB's `wrapToPi` family is: `RadiansPi`, `Radians2Pi`, `Degrees180`, `Degrees360`. They name behavior; quantities such as a heading are the user's tags. Wrapping keeps a value inside its interval exactly, for every input. Parameters are `double` whatever the scalar, cast where used.

**Why.** Parameters in the type cost no storage, and a measurement written for a heading in degrees can't be handed a state in radians. An interval written by its ends shows at the call site what it is. Values known only at run time (DFT bins of a configured size is the one case known) are left to a space the user writes.

**Rejected.** Constructor parameters, which made every tag write `using Periodic::Periodic;` and made a fixed space carry state. A default interval for `Periodic<>`: `Periodic<{.upper = 360.0}>` would hide its lower end. The spelling `{.period, .center}`: `{.period = 360.0}` silently meant $[-180, 180)$. Per-repetition parameters in a `Repeated` block: no case needs them. A macro to skip the exact-bounds checks: they run only for values outside the interval, and translation units that disagreed on the macro would break the one-definition rule. SIMD wrapping, which waits for a benchmark that shows normalization matters, since a periodic block in a larger state is a strided row that Eigen does not vectorize.

**Where.** `Spaces/Coordinates.h`; `PeriodicWrapsValuesNearFarSeams` in `tests/Spaces/space.cpp`.

### difference-spaces

*A space has at most one normalize(); its differences live in an untagged difference space; updates, residuals, and differences taken away are plus(), minus(), and less(), with defaults.*

**Rule.** A space may define `normalize()` for its values, `difference()` naming the space its differences live in (itself if absent; every library space has one, so none carries a tag), and its own `plus()` and `minus()`; a space with any of them must have `difference()`, and one whose differences have another size must have both operations. The library calls only the free functions, which default to `normalizeValues(space, x + d)` and `normalizeDifferences(space, a - b)`, and `less(space, x, d)` is `plus(space, x, -d)`. Linearity is derived: `hasPlainValues<S>`, `hasPlainDifferences<S>`, and `isLinear<S>` come from which members exist. A space says what it does through members, which its tags inherit.

**Why.** Each space writes only what it does: an unwrapped heading has a difference space and no `normalize()`. A $\boxplus$ that is not addition up to canonical form, as on a rotation or a geodetic position, needs the base point, which a one-argument `normalize()` never sees. A derived flag can't be wrong; a declared one could skip wrapping silently. A bias in `DifferenceSpace<Gyro>` is not a `Gyro`. Applied by `less()` it is right on every space; bare `-` is right only where `plus()` is addition and the library normalizes the result.

**Rejected.** A pair `normalizeValues()` and `normalizeDifferences()` that every non-linear space defined together, which made one-sided spaces write an empty function. Flags marking a space as a value or a difference space: a difference space can differ in more than a flag. Typed difference vectors (`Difference<S>`), which would wrap Eigen's expression templates in every model and Jacobian. `plus()` and `minus()` with no normalize, which would hide canonicalizing a value from outside behind `plus(x, 0)`. A declared `isLinear` flag. A specializable `SpaceTraits<S>`: a specialization doesn't reach a tag, and it would bring back declared flags. A linear tag as its own difference space. A `minus(x, d)` overload. Requiring these in users' models: a user's trade.

**Where.** `Spaces/Space.h`.

### tag-addressing

*Blocks and axes are addressed by tag path, never by type or by index.*

**Rule.** A path names blocks, and discrete axes and values, by tag: a type derived from a space, never a library space type such as `RadiansPi<>`, even where it is unique. A path of more than one tag is a `TagPath`, so a template's arguments are a list of paths (`marginal<TagPath<Ownship, Position>>()`, `covariance<P, Q>()`); as a function argument it is the value `path<Ownship, Position>`. Distributions take paths, never index sets. A tag inside a `Repeated` block is reached only through the block and does not clash with the same tag outside it. A grid's cells are tagged by its block (`GridCells<Path>`, `PointCells<Path>`), and a regular grid's axis by the innermost tagged block holding its coordinate (`GridAxis<Position, 0>`). Model code reads an Eigen object's block with `block()` and `diffBlock()` [index-names], which take the space and check the size: a vector's space is never inferred from its size. `idx()` and `diffIdx()` stay for a user's own Eigen work.

**Why.** A bare type doesn't say what it selects. A path names a block, which has rows in both the value and the difference space; an index set names rows of one, and stops addressing the other once their sizes differ, as on a unit quaternion. Counting inner tags as ambiguous would make an ownship beside a fleet of targets reachable only through a path. A vector read without its space is read wrong the day two spaces share a size.

**Rejected.** Addressing an untagged block by its unique type. A path as a template pack (`marginal<Ownship, Position>()`), which reads as two paths. An `operator/` on tag instances, which doesn't work as a template argument. Index forms where the value and difference sizes agree: two ways to do one thing, which break when a tangent size changes. A by-tag `axis<Cell>()`: generic code reads an axis by position [discrete-spaces]. An accessor by path per space type: one addressing call feeds every view, `UnitQuaternion<>::map(block<Attitude>(space, x))`.

**Where.** `Spaces/TagPath.h`, `Spaces/Indexing.h`, `Spaces/Discrete.h`, `Distributions/GridGaussian.h`.

### repetition-selections

*Repetitions of a repeated block are selected by an integer, an Eigen sequence, or a list, as a path value's subscript.*

**Rule.** A path value that runs through a `Repeated` block takes a subscript, which gives a `SelectedPath`. `path<Landmarks>[k]` is repetition `k`, whose space is the block that is repeated. `path<Landmarks>[Eigen::seqN(first, n)]` and a list, `path<Landmarks>[{2, 5, 9}]` or a container of indices, are those repetitions in the order named: a repeated block of their count, even of one. The path may reach the repeated block through other tags and go on inside it (`path<Fleet, Heading>[k]`). Where a path is a template argument, the selection is an argument of the call: `block<Fleet>(space, x, k)`, `idx<Fleet>(space, Eigen::seqN(1, 2))`. A selection names each repetition once and is held by value. A sequence may count from the block's end (`Eigen::placeholders::lastN(3)`), and is resolved against the count of the space it meets.

**Why.** A path is a type and a repetition's index is a run-time value, so [tag-addressing] alone names only a whole repeated block, and a model of one landmark read every landmark. A repeated block holds no other, so one subscript is never ambiguous. A sequence or a list keeps the block's own tag, so a function written for the whole block runs unchanged on part of it.

**Rejected.** A `range(first, n)` of the library's own: users know Eigen's `seqN`, and `idx()` returns it. Refusing a sequence that counts from the end: `Indexing.h` already resolves Eigen's symbols by indexing a vector.

**Evidence.** `tests/Spaces/blocks.cpp`.

**Where.** `Spaces/TagPath.h` (`SelectedPath`), `Spaces/Selection.h`, `Spaces/Subspace.h`.

### tangent-gaussians

*A Gaussian on a non-linear space is a Gaussian in the tangent space at its mean; the wrapped normal is not computed.*

**Rule.** The density is $\exp(-\tfrac12 (x \boxminus \mu)^T \Sigma^{-1} (x \boxminus \mu))$ with the usual normalizer. On a `Periodic` coordinate this is valid while $\sigma$ is small against the period: integrated over $[-\pi, \pi)$, the density has mass 1.000 at $\sigma = 0.5$, 0.998 at $\sigma = 1$, and 0.884 at $\sigma = 2$. A spread on the order of the period is a distribution that a Gaussian doesn't represent: use particles, a grid, or a mixture. A narrow Gaussian on the wrap point is fine, since residuals take the short way round.

**Why.** Efficient execution comes first, and wherever a Gaussian is the right representation the wrapped and unwrapped densities agree to that precision.

**Rejected.** The wrapped normal, a sum over periods that breaks the quadratic form that conditionals and updates rely on, as folding a bounded density did [no-bounded-coordinates].

**Where.** `Distributions/Gaussian.h`; `Spaces/Coordinates.h`.

### space-storage

*A space costs what its state costs, and a whole distribution keeps its own copy.*

**Rule.** A `Composite` or `DiscreteProduct` stores only its parts with state, and an empty part is one shared instance, so every fixed-size composite or product is an empty type and a distribution over it is the size of one over `Linear<n>`. A resizable space stores only its counts. A space is stored once per element wherever the element is a whole distribution: a mixture's components, a hybrid's modes, and per-point conditionals each hold their own, kept in step by the container's `insert()` and `erase()` and checked equal by its constructors. A space whose instance holds nothing, `FixedSizeSpace` (empty and default-constructible), is named as a template argument rather than passed, by `plus`, `minus`, `normalizeValues`, `normalizeDifferences`, `simulate`, `transform`, `linearized`, `unscented`, `logLikelihoods`, `logLikelihood`, `valueOf`, `pointGrid`, `regularGrid` (`regularGrid<State, Position>(first, spacing, counts)`), `CategoricalParams::fromWeights`, and the chain factories, whose space comes last and defaults (`MarkovChain<Maneuver>::create(matrix)`), as the constructors that size their space from the vectors already leave it out. A fixed step names no space: `fixedStep(model, dt)` leaves it to the filter it is given [fixed-step-models].

**Why.** The library is meant to be as lean as Eigen's fixed-size types: a `std::tuple` of empty leaves added 8 bytes to a `GaussianParams`. A per-element copy is only a resizable space's counts, 8 bytes against the kilobytes of a covariance at its capacity.

**Rejected.** Components that borrow their container's space, through a component concept or a template parameter on `GaussianParams`: a cost on the most-used type to save a count. A trailing space defaulted to `S{}`: it still names `S`, and `simulate` ends in its inputs. Leaving out a resizable space: a function would build it on every call, from counts it can't always read. A named space for `reads()` and `given()`, whose arguments are the paths they read: a tag is a space, so `reads(path<Position>, path<RangeBearing>)` reads two blocks, and a wrapper saves nothing.

**Where.** `Spaces/` (`Composite.h`, `Discrete.h`, `Space.h`), `Models/` (`Simulation.h`, `Transform.h`, `MeasurementModel.h`), `Distributions/` (`Categorical.h`, `GridGaussian.h`, `ContinuousTimeMarkovChain.h`).

## Distributions

### upkeep

*Upkeep is a set of function objects the caller applies to a filter's state.*

**Rule.** A filter never keeps its representation in bounds on its own. The caller applies function objects from `upkeep` [policy-factories] to any filter's `state()`: actions such as `resample()` and `pruneBelow()`, triggers that run them when a condition holds (`when()`, and `whenEss()` and `whenSize()` with a comparator first), and `sequence()`, which runs them all. Every filter holds one, given last to its constructor and `upkeep::None` unless given, and runs it only when the caller calls `maintain()`, or a particle filter's `auxiliaryStep()`, which runs it between its stages [particle-steps]. An `UpkeepOperation` is called as `h(state)`, holds what else it needs, and returns `std::expected<bool, NumericError>`, whether it changed the state or the error that stopped it: a library action's leaves the state as it was, a trigger's what its earlier actions did. A caller's own action meets it [user-extension-points]. A state of weighted elements prunes by an absolute threshold on each normalized weight, by a total below a fraction, and to a size, removing the lightest, the later of equal ones first, and returns the log of the fraction removed. A Gaussian mixture merges by the greedy reduction of Runnalls (2007), the pair of least cost first, to a size (`mergeToSize()`) or while the cheapest pair costs less than a ceiling (`mergeBelow()`), and returns the sum of the costs of its merges; the costs are `runnallsMergeCost()` [divergences], kept per pair in scratch the mixture holds, as a prune's are, with each component's cheapest partner, and only the merged component's are computed again after a merge. A reduction by another cost or search is the caller's, from `merged()`, `merge()`, `edit()`, and [divergences]. `roughen()` uses a bandwidth stored since the last `resample()`, else Silverman's.

**Why.** The right moment differs by operation: resampling before a propagation, merging after updates that multiply components, repairing after updates that rounding left indefinite [covariance-update-forms]; a hook inside the filter would fix one [composed-features], and `maintain()` fixes none. A held upkeep is one value of the filter's setup, as its method is. Returning only whether the state changed keeps actions composable, and a comparator puts its direction at the call. A threshold on each element doesn't bound the total removed, which grows with the count and each `subdivide()`; a fraction bounds it, and a size the cost. Runnalls' reduction is the published one whose cost bounds the divergence each merge adds, and every caller who wrote it wrote the same search, which needs indices that hold across merges [mixture-entries]; the ceiling on its cost stays the caller's, since what a nat means for the estimate is open (research.md, 11). Splitting follows the binomial Gaussian mixture filter, which publishes when and how [splitting-hooks].

**Rejected.** Arguments after the state: each action took all its trigger's. Rolling back on an error: a copy of the state at every call [allocation]. A heap of the pairs' costs for the search: after a merge every cost of the merged component changes, so a heap pays the removals of the stale entries where the cheapest partner of each component is rescanned only when that partner was merged. Silverman's rule alone: `setBandwidth()` could not steer it. `whenFewer()`: only one of a pair said its direction. `filter.maintain(h)`: no more than `h(filter.state())`. A setter: the upkeep's type is the filter's. Unconstrained actions: each claimed any state.

**Where.** `Distributions/Upkeep.h`, `Filters/FilterUpkeep.h`, `Core/Weights.h`, `examples/gaussian_mixture.cpp`.

### particle-steps

*A particle filter's step that uses the measurement is `step(dt, measurement, rng, inputs...)`, the measurement's method chooses the proposal, and `metropolisMove()` reads a record of the step that the filter keeps.*

**Rule.** `ParticleFilter::step(dt, measurement, rng, inputs...)` propagates and updates in one call and returns what `update()` returns. A particle's next state is $f(x) \boxplus F c$, for the factor $F F^T = Q$ that `propagate()` draws with, and the proposal is a density over the draws $c$, which the measurement's method chooses: `Linearized` linearizes the measurement by its Jacobian about $f(x)$, which for a measurement affine in the state with additive Gaussian noise, such as a model given its matrix [linear-sensors], is the optimal proposal; a sigma-point method linearizes by points spread by $F$; a measurement observed without a method draws from the process model, and the step is `propagate()` then `update()`. Each weight is multiplied by $p(z \mid x') \, \mathcal{N}(c; 0, I) / q(c)$. A guided proposal is the array form of the Kalman update of the draws' prior, so its covariance $I - G^T S^{-1} G$ is never formed and a measurement far more precise than the process noise keeps its precision; a singular innovation covariance or measurement noise at some particle returns `NotPositiveDefinite` with the filter unchanged [innovation-cholesky]. `auxiliaryStep()` is the auxiliary particle filter's step: it multiplies each weight by a look-ahead likelihood at $f(x)$, runs the upkeep the filter holds [upkeep], which is where any resampling happens, then steps, and divides each weight by the look-ahead likelihood again. `metropolisMove(measurement, rng)` is resample-move's move, an independence sampler from the step's proposal: the filter keeps a record of each step, $f(x)$ and the weight's factor per particle and $F$, and follows it through one resampling by `ancestors()`; `propagate()`, `update()`, and `setState()` end it, and a move after any other change of the particles is a programmer error. Several measurements at one time are a step with one of them and an update with each of the others, after which no move follows. A measurement no particle explains leaves a propagation by the same draws, with the weights unchanged [update-outcomes]. A step takes sure inputs alone, and refuses an uncertain one at compile time; with a fixed-step model each call takes no time step [fixed-step-models]. The particle filter has no recursion [filters-and-recursions].

`RbParticleFilter` has the same three steps [rb-particle-filter], with a proposal over the sampled block. Its `step()` updates each particle's propagation over the whole state, the Gaussian `propagate()` draws from, by the measurement's method, draws the particle's value from that update's marginal on the sampled block, multiplies its weight by the propagation's marginal density over the update's at the draw, conditions the rest on the draw under the propagation, as `propagate()` does, and then runs `update()`; with `SharedCovariance` the proposal is each particle's own and the conditioning shared. A measurement known by its likelihood alone takes no proposal, and the step is `propagate()` then `update()`. Under a switching model the mode is drawn as `propagate()` draws it, the value from that mode's proposal, and the weight's factor is the mixture over the modes of the propagations' marginal densities over the mixture of the updates', so every reachable mode's proposal is computed. `auxiliaryStep()` looks ahead by $\mathcal{N}(z; \hat z, S)$ of the update of each particle's propagation, which needs a measurement a Kalman update takes, runs the held upkeep, and propagates again. `metropolisMove()` records each particle's propagation and proposal, both Gaussians over the whole state, and its weight's factor; a candidate drawn from the proposal conditions the rest under the propagation and is updated as `update()` updates a particle, and on acceptance the particle takes the candidate's value and Gaussian. A marginal on the sampled block that is not positive definite returns `NotPositiveDefinite` with the filter unchanged; an error of the `update()` after the particles moved leaves them moved and weighted by the proposal's correction, which represent the propagation. Under a switching model `auxiliaryStep()` and `metropolisMove()` do not compile. Each step has a form into a kept result, as `update()` has.

**Why.** Every proposal that uses the measurement needs $z$ while the particles move, so a step that has it is one call, and a step that returns `update()`'s result reads as the two calls it replaces. A proposal over the draws, not the state, needs no transition density, and a singular $Q$ is a zero column of $F$, so neither the proposals nor the move wait for transition densities (#23). A method already says how a measurement is linearized for a Kalman update [method-per-measurement], and the same choice builds the proposal, so the optimal proposal needs no name of its own. The auxiliary filter's resampling is upkeep, which only the caller chooses, so the step runs the upkeep the caller gave the filter rather than a resampler of its own. The move needs each particle's $f(x)$ and weight factor, which only the step computes; a record the caller kept could not follow the resampling between the step and the move, which the set records, and a recursion kept apart from the particles would hand the record over at every call. A Rao-Blackwellized particle's propagation is already a Gaussian over the whole state, so its Kalman update by the measurement's method is the proposal the method implies, with no draws to linearize over; for a measurement affine in the state with additive Gaussian noise its weight's factor is the look-ahead likelihood, whatever the draw, the optimal importance function. Conditioning the rest under the propagation and then updating it keeps `update()` the only code that conditions a particle's Gaussian on a measurement.

**Rejected.** A proposal given to `propagate()`, which would then return an update's result. A `proposals` namespace of policies, which would name what the method already says. A resampler given to `auxiliaryStep()`, a second place to choose resampling. A random-walk move in the state, which needs the transition density. The names `move()`, which reads as `std::move()`, `rejuvenate()`, and `mcmcMove()`. A record the caller keeps, which could not follow an auxiliary step's resampling.

**Where.** `Filters/ParticleFilter.h`, `Filters/RbParticleFilter.h`, `tests/Filters/particle_proposals.cpp`, `tests/Filters/rb_particle_steps.cpp`; particle-filter.md Q11.

### kld-resampling

*An adaptive particle count is KLD-resampling, an upkeep action that draws one particle at a time and stops at Fox's bound for the bins its draws occupy, within the set's capacity.*

**Rule.** `upkeep::kldResample(rng, binSizes, epsilon, delta, minimum)` runs `ParticleSet::kldResample()`, the KLD-resampling of Li, Sun, and Sattar (2013), Algorithm 1: each draw is an independent draw of an index from the weights, each falls in the bin $\lfloor x_i / s_i \rfloor$ of each value coordinate, and the draws stop once their number reaches Fox's bound $n(k)$ for the $k$ bins they occupy (their eq. (4), with $z_{1-\delta}$ from `chiSquaredQuantile()`), and `minimum`, or the set's capacity, their $N_{max}$. A set without a capacity is a programmer error. The draws run in order, under Sequential alone, and take no resampler. The occupied bins are kept in an open-addressing table in the set's scratch, sized by the capacity and made by the first call [allocation]. The minimum is the library's: Algorithm 1 stops at one particle when every draw falls in one bin.

**Why.** Counting bins over the draws counts where the weight is, so a set whose weight a precise measurement concentrated resamples to few particles; counting the bins the particles occupy before drawing counts particles of negligible weight too, and no source gives that variant [published-algorithms-only]. The bound needs independent draws, so a systematic or stratified resampler, whose first draws all come from one end of the set, cannot stop early. The capacity bounds the draws as reserved memory bounds them [allocation].

**Rejected.** A count computed from the set before resampling, then `resample(rng, size, resampler)`: not published, and it counts weightless particles. Fox's KLD-sampling during the propagation: the filter's propagation would draw and move particles until a bound, and the count would follow the predictive density rather than the posterior. A policy form: the stopping rule is sequential.

**Where.** `Distributions/ParticleSet.h`, `Distributions/Upkeep.h`, `tests/Distributions/upkeep.cpp`, `tests/allocation_particles.cpp`.

### rao-blackwellized-core

*Rao-Blackwellized states share one core, and upkeep keeps a state's type.*

**Rule.** The Rao-Blackwellized filters represent $p(x) = \sum_i w_i \, K_i(x_p) \, \mathcal{N}(x_r; \mu_i, \Sigma_i)$ and differ along three independent axes: the points (fixed grid cells, or particles that move and are resampled), the kernel about each point (a point mass, or a cell covariance), and the conditional covariance (shared, or one per point). Code that depends only on how the conditionals are stored is written once, in `Conditionals.h` and `RbUpdate.h`; propagation and weights stay with each filter. The point-mass filter's state, `GridGaussianParams`, stores only its live cells, and a cell whose probability reaches zero is removed. A regular grid is refined only uniformly, by `upkeep::subdivide(k)`, which splits every live cell; upkeep never changes a state's type. A grid of point masses subdivides too, though spreading each mass over its cell widens the distribution: whether that suits the grid is the caller's choice, and a caller whose points mean exactly what they say doesn't subdivide.

**Why.** Nothing revives a cell, so a dense layout only cost memory and a check per dead cell at every step: after pruning 10,201 cells to under 200, every step still visited all 10,201. Refinement makes a dense layout impossible: three halvings of a 101 × 101 grid have 650,000 cells. Writing the update once matters most for the shared-covariance form, the subtle one, which particles need too. Splitting every cell at once keeps the cells alike, so a shared cell covariance stays shared and a filter keeps the cost model it was chosen for. Grid and particle states stay separate types because a cell is never resampled (two copies of a cell would evolve identically) and a particle is not a value of a discrete space.

**Rejected.** A dense layout over every cell, as `Categorical` has, which suits the IMM, where the chain revives a mode of probability zero. Splitting chosen cells, which needs a covariance per cell, a different type (rao-blackwellized-filters.md Q20).

**Where.** `Distributions/Conditionals.h`, `Distributions/GridGaussian.h`, `Distributions/ParticleGaussian.h`, `Filters/RbUpdate.h`.

### density-names

*Continuous distributions evaluate `logDensity()` and `density()`; discrete ones a `probability()`.*

**Rule.** A continuous distribution evaluates `logDensity(x)` and `density(x)`. A discrete one evaluates `logProbability()` and `probability()` of a value or an event, and `logProbabilities()` and `probabilities()` for the whole vector. There is no `pdf()`, `pmf()`, or `operator()`. A measurement's `logLikelihood()` keeps its name, since it is a function of the state.

**Why.** `probability` already names more than a mass function's value: the probability of an event, and the weights of modes and cells. "Density" is already the library's word, and it stays correct for a joint of discrete and continuous parts such as a hybrid's, a density with respect to counting measure times Lebesgue measure, which `pmf` and `pdf` can't name.

**Rejected.** `pmf()`, which would be a third name beside `probability()`. An `operator()`, which would return the linear density, the one that underflows, would read as coefficient access in Eigen, and can't express an event.

**Where.** style.md, Types.

### divergences

*Divergences are free functions over factorized views, and only Wasserstein takes a ground metric.*

**Rule.** Divergences are free functions taking their arguments in the written order, $D(p \parallel q)$ as `f(p, q)`: `kullbackLeibler()`, `bhattacharyya()`, `hellinger()`, `jensenShannon()`, and `wasserstein()` (2-Wasserstein). Distances are returned unsquared, in natural logarithms. Closed forms take two densities of one space, categorical or Gaussian in any pair of the four forms, and return a plain `Scalar`; the caller's `toDensity()` is the step that can fail. Every other pair is estimated by passing a method first, `kullbackLeibler(MonteCarlo{n}, p, q, rng)`, which returns the value with its standard error; a call without a method where no closed form exists fails to compile with one error naming the estimator. Only Wasserstein takes a ground metric (`GroundMetric`), a pseudometric if singular; `expectedSquaredError()` is its square to a point mass. `kullbackLeiblerCollapseBounds(p)` brackets the divergence of a Gaussian mixture, a `HybridGaussian`, or a mixture of them from its collapse. On a manifold, the closed forms compare covariances in tangent spaces at different means without transporting them.

**Why.** Every binary operation in the library is a free function, and these are cross-type. A plain number from the closed forms fits a test's assertion or a gate's threshold. No function picks an estimator for the caller, because an estimate needs a random generator and has an error, and a call that hid either would read as exact. Distances are unsquared because thresholds are written in them and the triangle inequality holds for them. The other divergences are unchanged by any invertible map applied to both distributions, so a weighting of coordinates means nothing to them; Wasserstein measures in the space's units, so its metric expresses what an error costs. A general matrix, rather than per-block scales, lets one metric express a mix of blocks, such as the position a state propagates $T$ ahead.

**Rejected.** Wasserstein between mixtures or particle sets, which needs an optimal-transport solver.

**Where.** `Distributions/Divergence.h`.

### uniform-mixtures

*A uniform is approximated by a mixture on a regular grid, flat by default rather than moment-matched.*

**Rule.** `uniformComponents(uniform, counts, relativeWidth = 0.6)` gives equal-weight components at the centers of equal cells along each coordinate, with standard deviation `relativeWidth` times the cell's width; periodic coordinates wrap. Given a `Product`, it grids the `Uniform` factors and gives every component the mean and covariance of each `GaussianParams` factor. The result is a `UniformGrid`, a random-access range of components made when read, which `GaussianMixtureParams::assign()` puts in a mixture the caller made.

**Why.** The ripple of the sum depends on the relative width alone, so a width relative to the spacing keeps it the same on every coordinate whatever the units; 0.6 is flat to 0.16%. A regular grid tiles both a box and a torus, and periodic coordinates, such as an unknown heading, are the main use. A state is rarely unknown in every block, and a `Product` already says by tag path which blocks to grid and which to hold fixed. The caller makes the mixture because it has a capacity and an allocator, and may already be a filter's state; the range computes each component from its index, so it allocates nothing.

**Rejected.** The moment-matched width $1/\sqrt{12}$ as default: exact mean and covariance, but a ±39% ripple. Lattices whose duals pack densest, which need 13% to 29% fewer components but clip raggedly at a box's faces and wrap along at most one periodic coordinate. Rank-1 lattices, which neither tile a box nor wrap. A `PointGrid`, which is for one block of a state. The other blocks' Gaussians as extra arguments: the call would need the whole space, and the optional width could not come last. A `std::generator`: it allocates its frame, gives no size, and libc++ lacks it. A `uniformMixture()` returning a new mixture: it takes the allocator but not the capacity.

**Where.** `Distributions/UniformMixture.h`, which documents the ripple for each width.

### component-first

*A type that holds several Gaussians takes its component as its first parameter, and a hybrid state is a component.*

**Rule.** `MixtureParams<Component, Allocator>` and `HybridParams<Component, ModeSpace, Allocator>` hold one component per element, with Gaussian aliases (`GaussianMixtureParams`, `HybridGaussianParams`). A `Component` provides the space, `factorize()`, and through `ComponentTraits` its log-density, moments, and collapse. `GaussianParams`, `SqrtGaussianParams`, `UdGaussianParams` [gaussian-forms], and `Hybrid` are components, so `MixtureParams<HybridGaussian<State, Mode>>` is a mixture of IMM filters' state [filters-and-recursions]. The information forms are not: a `static_assert` names `toGaussian()` and `toSqrt()`. What only a Gaussian has (moments in or out, marginal and conditional views, sampling) stays on the containers under `requires`. A type over a structure that carries the space takes it first and defaults its component from it: `GridGaussianParams<Grid, Covariance, Component = Gaussian<Rest>>` [rb-point-mass], or, where the rest is long to spell, last and checked: `ParticleGaussianParams<..., Scalar, Allocator, Component>`.

**Why.** The atom (a covariance Gaussian, a root, a hybrid state) and the structure over atoms (weights, modes, points) are independent choices; as a parameter, a mixture of IMMs or a square-root mixture is a spelling rather than a copy of every structure. The component comes first because it carries the space and the scalar, which would otherwise be repeated and could disagree; a grid carries them, so it comes first instead. `Hybrid` is a component, not a case the mixture filter knows, because the mixture needs nothing beyond the concept. The information forms are for multiplying densities, which a mixture adds, and their collapse would fail on a component with no information in a direction, the case they exist for.

**Rejected.** The component as a defaulted parameter after the allocator, which repeats the space and scalar. The information forms as components with a collapse that can fail.

**Where.** `Distributions/Component.h`, `Distributions/Mixture.h`, `Distributions/Hybrid.h`, `Distributions/GridGaussian.h`; style.md, Types.

### mixture-entries

*A mixture's entries are addressed by index and handed out read-only, and a reweighting callback is its own member.*

**Rule.** A `MixtureParams` addresses an entry by its index, as a `ParticleSet` does: `mixture[i]` reads one, on the parameters and on the density, and `remove()`, `setComponent()`, the setters of a Gaussian's moments, `setLogWeight()`, `scaleWeight()`, `merged()`, `merge()`, and `split()` take an `Index`; `add()` and `merge()` return one. `edit()` returns a `MixtureEdit`, whose `merge()` leaves the absorbed component in its slot with a zero weight and whose `split()` fills those slots before it appends, so that every index stays until the edit commits and removes the absorbed components in one pass, in order. `begin()` and `end()` read the entries in order. Components are handed out `const`: `setComponent()` replaces one and `updateComponent(f)` changes it in place, each asserting that the space is kept, and a `Hybrid`'s `setConditional()` and `updateConditional()` do the same for its modes. On a mixture and a particle set, `forEach()` takes a callback that returns nothing, and `reweight()` one that returns a floating-point log scale; a callback of the other kind fails a `static_assert` that names the right member.

**Why.** Every caller that addresses an entry, the mixture filter, the IMM, the mixture smoother, the lineage, and the update branches, holds an index. An index stays valid when `add()` reallocates, where an iterator does not, and removal moves the last entry into the gap either way, so an iterator documented no invalidation that an index hides. An algorithm that keeps a cost per pair of components between merges, as a greedy reduction does, holds indices across many merges, and the last entry moved into each gap would change them; the edit keeps them without making each one-off merge shift the entries after the gap. Through a mutable reference a caller could change a component's space, which nothing checked, and a callback whose every return was a log scale took a `bool` as one.

**Rejected.** Entries addressed by `const_iterator`: each caller made one from its index with `begin() + i`, and the mixture turned it back with `indexOf()`. A mutable `component()`, through which the IMM updated a hybrid's conditionals in place: `updateConditional()` does that and checks the space.

**Where.** `Distributions/Mixture.h`, `Distributions/ParticleSet.h`, `Distributions/Hybrid.h`.

### gaussian-forms

*The Gaussian has five forms, each its own parameters type with the same accessors, and a form folds a linearization in.*

**Rule.** A Gaussian is kept as `GaussianParams` ($\Sigma$), `SqrtGaussianParams` (lower $S$, $S S^T = \Sigma$), `InfoGaussianParams` ($\Lambda$ and $\eta$ about a reference [covariance-reset]), `SqrtInfoGaussianParams` (upper $R$, $R^T R = \Lambda$), or `UdGaussianParams` (unit upper $U$ and diagonal $D$, $U D U^T = \Sigma$). The stored matrix is the invariant; the rest is derived on request through the same fallible accessors and `to*()` conversions, and only the factorization is cached. A failure is a `GaussianError`, never a silent repair. Each form folds the one linearization [linearization-forms] in its own way; a prior with no information in a direction gives an innovation of infinite covariance. The square-root and U-D forms are components [component-first] and `UncertainInput`s by their roots; the information forms, with no moments for a flat prior, are neither; a step of each returns as [fallible-steps] says. Each form states the triangle of its `covarianceRoot()` and `precisionRoot()` as `RootTriangle`, `Eigen::Lower` or `Eigen::Upper`, which generic code reads through `rootTriangle<Form>` rather than inferring it from the other flags. The U-D form's roots are the upper $U D^{1/2}$ and $D^{-1/2} U^{-1}$, which its factors give without a factorization, and it collapses a mixture by the modified weighted Gram-Schmidt algorithm over each component's factors and its spread of means, without forming a covariance. It folds a linearization in one scalar at a time by Bierman's update, after the noise is made diagonal by its own factors, and propagates by the modified weighted Gram-Schmidt algorithm, so neither step forms the covariance, subtracts, or takes a square root; a sigma-point method that names no axes spreads its points from the form's own, $U D^{1/2}$ as the factors give it [sigma-point-axes]. It has no repair, since its factors stand for a positive semidefinite covariance by construction.

**Why.** Each form has one operation that is free and one that can fail, and they rotate (a flat prior is impossible as a covariance and $\Lambda = 0$ as information), so the choice belongs to the problem; shared spaces and accessors make it cheap, and return types differ because the differences are why the forms exist. Splitting at the linearization puts each inverse where it is held and lets one recursion serve five states. A flat prior takes the update, since taking it is the point of the information form. A root as an input admits a user's root-only type. The U-D form stands beside the square-root form because their errors differ: the square-root update triangularizes an array that holds the prior's root beside the noise's, so its error is relative to the larger of the two, while Bierman's update forms each new entry of $D$ as a product and a quotient of positive terms. In single precision, on Thornton's example of a measurement many orders more precise than the prior, the U-D filter keeps the posterior to rounding where the square-root filter loses digits and the covariance form loses positive definiteness; the forms' errors differ, and neither is the smaller on every such measurement (`emrys_filter_kfcore_benchmark`). Each form states its triangle because no pair of flags decides it once the U-D form, neither an information nor a square-root form, holds upper roots, and a stated triangle is one that a user's own form can't leave to be guessed. The U-D form is a component and an input because a mixture or a model needs only its moments, a collapse, and a root, which its factors give, and the collapse folds the spread of means in as a weighted column, as the propagation folds in the noise.

**Rejected.** A form flag on `GaussianParams`: the invariant differs, and every member would check it. One triangle for every root, which factorizes twice in the crossing accessors. A trait `hasUpperRoots` beside `IsInfoForm` and `IsSqrtForm`, which still left the triangle to be inferred. A U-D collapse that forms the covariance and factorizes it, which gives up what the form is for. Views for the information forms' marginals, which would own their matrices anyway. Caching every derived matrix: three $n \times n$ caches more in each parameters type. Refusing a sigma-point method in the U-D form: the points need only a root, which the factors give as $U D^{1/2}$, and the filter would otherwise serve affine and linearized models alone.

**Evidence.** `tests/Distributions/gaussian_forms.cpp`, `tests/Distributions/ud_gaussian.cpp`, `tests/Core/ud_factorization.cpp`, `tests/Filters/info_filter.cpp`, `tests/Filters/sqrt_filters.cpp`, `tests/Filters/sqrt_filter_methods.cpp`, `tests/Filters/ud_filter.cpp`, whose test of Thornton's example compares the three covariance-side filters in `float`, `tests/Filters/ud_filter_methods.cpp`, `tests/Filters/ud_filter_attitude.cpp`, and `tests/allocation_forms.cpp`.

**Where.** `Distributions/GaussianForm.h` and the form headers beside it, `Models/FormSteps.h`, `Models/UdSteps.h`, `Core/UdFactorization.h`.

### roots-and-factors

*A root is square and a factor need not be; the Gaussian forms' matrices are named as roots.*

**Rule.** A root of a covariance $\Sigma$ is a square $C$ with $C C^T = \Sigma$, and a root of a precision $\Lambda$ a square $P$ with $P^T P = \Lambda$, so that $P$ whitens. A factor is any $F$, possibly wide, with $F F^T = \Sigma$, such as the array a square-root step triangularizes; `rootFromFactor()` takes one. A product's components are also its factors [product-factors], a separate sense. Every Gaussian form has the fallible pair `covarianceRoot()` and `precisionRoot()` [gaussian-forms]. Beside them, as `covarianceLower()` is beside `covariance()` [params-and-density], the square-root form's stored $S$ is `root()` and the square-root information form's stored $R$ is `infoRoot()`. Internal names follow the same rule, as `lowerTriangularRoot()` gives the lower-triangular root of $F F^T$. Prose keeps "Cholesky factor" for the triangle of that factorization, as the literature does. The U-D form's stored pair is neither a root nor a factor in these senses: it is `ud()`, a `UdFactors` of `unitUpper()` and `diagonal()`, and prose calls $U$ and $D$ the factors of the factorization $U D U^T$, as the literature does.

**Why.** The library already used "root" for the square matrix: `roots::` makes them, axes return one from `root(cov)`, and the form filters' read blocks and the transform's linearization expose `root()`. Naming the stored $S$ `factor()` gave it a second name, the same one as $R$ in another form and a product's component, so the transform could not read $S$ by one name from both the parameters and the read blocks. $R$ takes `infoRoot()` because it is a root of the precision, not the covariance: code that reads `root()` as a root of $\Sigma$ would take the wrong matrix without an error, and `precisionRoot()` is already every form's fallible accessor.

**Rejected.** `factor()` for the stored matrices, which gave "factor" three meanings. `root()` for $R$, for the reason above. `precisionRoot()` returning $R$ by reference in that form alone: generic code would have no single return type. `whitener()` for $R$, a term the library uses nowhere else.

**Where.** `Distributions/SqrtGaussian.h`, `Distributions/SqrtInfoGaussian.h`, `Distributions/UdGaussian.h`, `Distributions/GaussianForm.h`, `Distributions/Roots.h`.

### form-densities

*The five forms are read alike through their densities, where nothing fails, and their parameters keep the failures.*

**Rule.** The `GaussianForm` concept covers the parameters, whose operations fail differently by form: an information form's mean, moments, and marginal fail while its precision is not positive definite. Code generic over the forms reads them through `toDensity()`, the one check, after which nothing fails: `FormGaussian` has what `Gaussian` has but `covarianceLower()`, and its marginals are parameters of the same form. The covariance form's `GaussianMarginal` view is a `GaussianForm` too. A `Product` takes any form as a factor, checked by `toDensity()`.

**Why.** At the parameter level a form's failures are part of its meaning: an information form with no information in some direction is valid, and its marginal over that direction is not. Once `toDensity()` has succeeded the precision is positive definite, so the forms' densities share one contract without a `std::expected` that never holds an error.

**Rejected.** A `marginalCopy<Path>()` on `GaussianParams` so that every form's parameters return parameters: it adds a copy, and generic code would still unwrap a `std::expected` per form. Requiring `moments()` of a `Product` factor's parameters, which would reject the forms.

**Evidence.** `tests/Distributions/gaussian_forms.cpp` (`FormDensitiesReadAsTheGaussian`, `InfoDensityMarginalIsTheSchurComplement`, `GaussianMarginalAccessors`), `tests/Distributions/product.cpp` (`TakesEveryFormOfTheGaussian`).

**Where.** `Distributions/GaussianForm.h`, `Distributions/Gaussian.h` (`GaussianMarginal`), the three form headers, `Distributions/Product.h`.

### element-marginals

*A marginal reads its source rather than copying it, and a marginal of a distribution made of elements iterates them.*

**Rule.** `marginal<Path>()` returns a view of its source wherever it can read the source without computing anything, and `copy()` on the view gives parameters. A distribution made of elements (a mixture's components, a hybrid's modes, a particle set's particles) gives a marginal that is a random-access range over the elements, each made when read and holding its log-weight and its own marginal. The selection is resolved once, by the range, and every element borrows it, so an element must not outlive its range. Marginals that must compute their result stay values: the square-root and information forms, a categorical or grid over one axis, and the small distributions that are their own parameters.

**Why.** Most marginals were copies, and a marginal of a mixture was a copy of every component. A range gives what such a marginal is, a weighted set of the elements' marginals, lets the caller read one component's marginal without copying the others, and allocates nothing even for a space sized at run time.

**Rejected.** A `std::generator`, whose frame is allocated [allocation]. A composition of standard views, which can't hold the shared selection, `space()`, and `copy()`, and has no name for error messages.

**Where.** `Distributions/Mixture.h`, `Distributions/Hybrid.h`, `Distributions/ParticleSet.h`. The Rao-Blackwellized states don't have element marginals yet (rao-blackwellized-filters.md Q9).

### categorical-params

*A categorical distribution has parameters, whose weights are written unchecked and checked once by `toDensity()`.*

**Rule.** `CategoricalParams` holds one log-weight per value, which need not sum to one, and is written without a check, by every value, by one value, or by adding log-likelihoods. Its `toDensity()` returns a `WeightError` if the weights are all zero or one is NaN or $+\infty$, and otherwise a `Categorical` that reads each log-probability as a log-weight less their total. `update(logLikelihoods)` stays on the parameters, checks before and after, and returns the log-evidence. Everything that held a `Categorical` holds parameters, including a `Hybrid`'s modes, whose weights need not sum to one. The library's own steps produce normalized weights and read them without a check that can't fail.

**Why.** The invariant, that the weights don't all vanish, is one that no single write keeps or breaks alone: filling a histogram, ruling a value out, or adding several sensors' likelihoods before one normalization passes through states that fail it. A check at every write forced all of that into plain arrays without the space's indexing. A covariance has the same split for another reason (a check costs a factorization), and the categorical adds a second: a check that only the finished set of values can pass. Mixtures and particle sets already stored weights that need not sum to one. The view keeps the log of the total, rather than the parameters caching it, so that `toDensity()` stays `const` and writes nothing.

**Rejected.** Normalizing at every write, as `Categorical` did. A `StudentTParams`, until a filter writes a Student-t after building it; `Gamma` and `Uniform` have no invariant across values that a write could break part way.

**Where.** `Distributions/Categorical.h`.

### checked-factories

*A condition the caller can check value by value is asserted, and a build that takes the library's own computation to check returns a `std::expected`.*

**Rule.** A condition that each value meets on its own, and that the caller checks with one comparison per value, such as a sign, a range, or finiteness, is a precondition: the constructor asserts it, the code after the assertion stays defined [value-preconditions], and the type is built with braces [braces-and-factories]. A condition on several values together, which takes the library's own computation to check, such as a matrix that must be positive definite, a chain that must be irreducible, or rows that must each sum to one, is reported: the type is built by a static `create()`, or a named static function [named-values], that returns a `std::expected` with the type's own error enum, and its constructor that takes checked values is private. Such a factory reports the simple conditions of its call in the same error rather than asserting them, and a constructor that cannot fail stays public. A condition the library reports where it uses the value needs no checked build: a covariance given to a filter is factored at the step that uses it, which returns the error [innovation-cholesky], so `GaussianParams`, a model's noise, and `RandomWalk`'s spectral density are built with braces. A policy's parameters follow the same rule. What the types decide stays a `static_assert`. Each error prints in words [printing-and-simulation].

**Why.** The line is who can check. A caller confirms a probability, a sign, or an order of two bounds with one comparison, so a value that fails it is a mistake in the calling program, which an assertion in a Debug build stops at once; a `std::expected` for it would make every caller handle an outcome that a correct program never sees, and in a Release build the value still leaves the program defined. A caller cannot confirm that a matrix is positive definite or a chain irreducible without the factorization or the search that the library does anyway, and a value computed from data can fail them with no mistake in the program, so the failure is an outcome to handle, and a constructor cannot return one. Where a value comes from does not decide it: a shape estimated from data is checked by its caller with one comparison. A check made where the value is used is not made again when it is built, which would factor a covariance twice.

**Rejected.** A checked build for every value a user may compute at run time, the rule until 2026-12-08: it gave `Gamma` and `Uniform` a `std::expected` for a sign and an order, and would have given one to every model with a variance and to policies such as `reductions::gate(p)`. A public constructor beside a checked factory, which would leave the unchecked path open. A `StudentTError` that is a variant of `GaussianError` and an error for the degrees of freedom: one flat enum lets a caller switch on one type, at the cost of two cases that repeat a `GaussianError`'s.

**Where.** Reported: `Distributions/StudentT.h`, `Distributions/Categorical.h`, `Distributions/ContinuousTimeMarkovChain.h`, `Models/Emission.h` (`EmissionTable`). Asserted: `Distributions/Gamma.h`, `Distributions/Uniform.h`, `Models/Emission.h` (`PoissonEmission`, `ArrivalInterval`), `Models/ProcessModel.h` (`OrnsteinUhlenbeck`, `Zero`), `Distributions/UniformMixture.h` (`UniformGrid`), `Models/Reduction.h` (`Gate`).

### product-factors

*A product's factors are placed by path with no space, as `Factors`, and one factor may cover every repetition of a block.*

**Rule.** `Factors{on<A>(a), onEach<B>(b)}` holds a product's factors placed by tag path in no space. It is not a distribution, since it has no sizes. `Product{space, factors}` places them in one space instance, the only way to place them, as `Product{space, on<A>(a), ...}` does. `onEach<Path>(f)` takes a factor in the space of one repetition of a repeated block and places it on every repetition the instance has, as an `EachRepetition`, so a Gaussian factor gives the block $I \otimes R$. Each `onEach` takes its own block's count, so the factors follow a space with several resizable blocks. A path may name the whole space, and `onEach<>(f)`, with none, covers every repetition of a space that has no tag, such as a measurement model's inferred output space. `on()` and `onEach()` belong to the tag paths, and place a matrix too, in a linear model's `affine()` [linear-sensors], and a model's noise in `additiveNoise()` and `continuousNoise()`, which take the placed parts themselves rather than a `Factors` [model-arguments].

**Why.** A product resolved its factors against one instance when built, so it could not follow a space whose counts change, and a factor on a repeated block had to cover the whole block, so "each landmark independently" could not be said. Additive measurement noise whose size follows the state's counts needs both [measurement-space-functions].

**Rejected.** Sensors and noise taking `on<>()` arguments directly: a second spelling of a product. `additiveNoise(Product{...})` for such noise: bound to one count. Inferring the repetition from a factor's space being the block's element space: the call site would not say what it covers [tag-addressing]. The name `Unplaced...`: an adjective for what the object lacks.

**Evidence.** `tests/Distributions/product.cpp`: an `onEach` factor's moments, log-density, and draws, and one `Factors` placed in spaces of two counts.

**Where.** `Distributions/Product.h`, `Spaces/TagPath.h`.

### covariance-repair

*A covariance that fails to factorize is repaired only on request, by a repair given as an argument, and the parameters then hold the repaired matrix.*

**Rule.** `toDensity()` and `factorize()` take no argument, are `const`, never change the covariance, and return `GaussianError::NotPositiveDefinite`. Their overloads that take a `Repair` (`g.toDensity(roots::ridge())`), and `upkeep::repairCovariance(repair)` on a filter's `state()` [upkeep], retry that failure on the repaired matrix and, if it factorizes, store it as the covariance; otherwise nothing changes. `roots::ridge()` adds to the diagonal the Gershgorin bound on the most negative eigenvalue plus a relative margin, so a zero matrix still fails. A user's repair is any type with `repaired(cov)` [user-extension-points]; axes are refused at compile time. A mixture or a hybrid repairs every component or none. The library's own factorizations of a caller's matrix take no repair, an innovation covariance's is [innovation-cholesky]'s, and only the covariance form repairs [gaussian-forms].

**Why.** A repair changes the distribution, so the caller asks for it where it reads, and the density evaluated afterward is the one the parameters hold. The repairs are the ones a sigma-point root falls back on [sigma-point-sets], so one concept serves both. Gershgorin's bound needs no eigensolver. The square-root form is positive semidefinite by construction, and a ridge means nothing in the information forms.

**Rejected.** A repair inside the plain `toDensity()`: a model error would be ridged at every step and reported nowhere. A closed list of repairs as a template argument: it took no repair of the user's own. Axes with fallbacks in place of a repair: they keep no repaired matrix, and axes that cannot fail would hide a covariance that is not positive definite.

**Evidence.** The ridge and repair tests of `tests/Distributions/gaussian.cpp` and `gaussian_mixture.cpp`, and the `GAUSSIAN_DENSITY_GIVEN_AXES` negative compile test.

**Where.** `Distributions/Gaussian.h` (`factorize(R const &)`), `Distributions/Mixture.h`, `Distributions/Roots.h` (`Repair`, `roots::Ridge`).

### sigma-point-axes

*A sigma-point method is a rule spread by axes the caller may choose, and one that names none spreads each input from the axes its form states, the triangular root the form holds, falling back to a pivoted root.*

**Rule.** A sigma-point method is a rule, its unit points and weights, and its axes, the root $S$, $S S^T = P$, that carries them into the input: the library's in `roots` or a user's own meeting `Axes` [user-extension-points]. Axes that can fail take a flat list of fallbacks, each a repair or other axes: `roots::cholesky(roots::ridge(), roots::pivoted())`. A rule meets its axes once, in `methods::spread(rule, axes)`, and they spread the input marked by `withCross()`, the state in a filter's step, while the other inputs take their own. A rule that names none spreads each input from its own axes: each Gaussian form states them as `Axes` [gaussian-forms], `roots::Triangular` in the triangle of its roots falling back to `roots::Pivoted`, so the lower `cholesky(pivoted())` in the covariance and square-root forms and the upper `triangular<Eigen::Upper>(pivoted())` in the U-D form and the information forms, and an input that states none takes `roots::DefaultAxes`, `cholesky(pivoted())`. A held root reaches its axes as a factor, which axes of its own triangle take as it is, and a measurement that reads some blocks spreads from the form's axes of their marginal, the root of its triangle from the held root's rows there. Every other root the library takes, of a noise, a kernel, or a conditional's given block, uses `DefaultAxes`. On a group the points spread from the space's differences, in the frame its type names [lie-groups], whatever the update's carry [covariance-carries]. In `transform()` and `propagate()` a list whose last entry can fail is a compile error; an update, which returns a `std::expected`, takes one, roots the blocks it reads first, and reports the axes' error, unless its `affine()` [affine-coordinates] spreads over part of them.

**Why.** Every root of $P$ is $L Q$ with $Q$ orthogonal, and a rule's moments depend on $Q$ once $f$ is not integrated exactly, so the axes are a choice that moves a filter's moments. A form's own axes cost it nothing: the root it holds, or gets without a second factorization, is the root, where any other axes triangularize or factorize again at every step; and an unscented update in a U-D filter is then the U-D filter's own, as an information filter folds by the information recursion without asking for it. Triangular axes are the unique root in their triangle with a positive diagonal, analytic in $P$, and the cheapest to take. The axes are stated beside `RootTriangle`, not derived from it, because a form held in principal axes, $V \Lambda^{1/2}$, would be in no triangle and would state `roots::Principal`; `GaussianForm` requiring a `RootTriangle` is the gap such a form would meet, left until there is one. Behind the triangle, `pivoted` gives a semidefinite input an exact root and an indefinite one the root of its positive semidefinite part, so the default never fails and never repairs [covariance-repair]. A transform is an integral, which cannot fail on valid inputs, so axes that can fail there are the caller's explicit choice.

**Rejected.** One default for every form, the lower Cholesky factor, so that every form spreads the same points: the U-D and information forms triangularized their roots at every sigma-point step for it, and forms whose rounding differs anyway gain nothing from agreeing in their points; a caller who wants them names `cholesky(pivoted())`. A pivoted default: its root turns by a large rotation when two pivots swap, moving a filter's moments for no reason in the data. `symmetric`, the one basis-independent root, at an eigensolve per root. Nested fallbacks. Axes that name a group's frame [covariance-carries]. Reports on transforms and filters: a caller diagnosing one calls `squareRootWithReport()` on the same covariance with the same axes.

**Where.** `Distributions/Roots.h`, each form's `Axes` and `Distributions/GaussianForm.h`, `Models/Methods.h` (`spread()`), `Models/Linearization.h` (`InputAxes`), `Models/TransformArgs.h`, `Models/Transform.h`, `Models/MeasurementReads.h`; tests in `tests/Distributions/roots.cpp`, `tests/Models/spread.cpp`, the form filters against the Kalman filter spread from their axes in `tests/Filters/sqrt_filter_methods.cpp`, `tests/Filters/info_filter.cpp`, `tests/Filters/ud_filter_methods.cpp`, and `tests/Models/iterated_forms.cpp`, the frames in `tests/Models/carries.cpp`, and `tests/user_axes.h`.

### conditional-evidence

*`conditional()` returns a plain distribution; the evidence of the given values stays in the conditional's weights, or comes beside a single Gaussian from `conditionalWithEvidence()`.*

**Rule.** A conditional keeps the log-density of the given values, its evidence, wherever its type has weights to keep it in: a mixture's, a particle set's, and a categorical's conditional leave their weights unnormalized, so the total weight is the source's times the evidence. A single Gaussian has no weight, so `conditional<Path>(v)` returns parameters alone, and `conditionalWithEvidence<Path>(v)` returns a `GaussianConditional`, the same conditional and its `logEvidence`, in a `std::expected` that fails where $\Sigma_{bb}$ is not positive definite [innovation-cholesky]. The information forms have no `conditionalWithEvidence()`: their conditional reads a block of the precision, and the evidence needs the given block's marginal covariance, which they don't hold.

**Why.** A Rao-Blackwellized update weights each particle or grid point by exactly that number, which conditioning computes anyway. A second function keeps `conditional()` the same kind of result in every distribution, and infallible for a single Gaussian, which needs no likelihood.

**Rejected.** `conditional()` returning the pair on the Gaussian alone: generic code over distributions would branch on the result. Dropping the evidence, as `GaussianParams` once did: the caller would evaluate the marginal's density again.

**Evidence.** `tests/Distributions/gaussian_subspace.cpp`.

**Where.** `Distributions/Gaussian.h`, `Spaces/Indexing.h` (`internal::conditionMomentsWithEvidence()`).

### random-draws

*A density draws from the caller's generator through the standard distributions, so a seed fixes the draws within one standard library only.*

**Rule.** Sampling is free functions over densities: `drawSamples()`, `drawSample()`, and their `WithLogDensity` forms. Parameters don't sample, as they don't evaluate [params-and-density]. The bit generator is the caller's, and the normal, uniform, gamma, and discrete draws come from `std::normal_distribution` and its siblings, whose algorithms the standard leaves to the implementation: one seed gives the same draws under MSVC's library, with Clang on Windows too, and other draws under libstdc++. Tests compare statistics, never fixed draws. A draw in a scalar that is not a standard floating-point type fails a `static_assert`. A mixture's draws pick components independently (`resamplers::Multinomial`), while `ParticleSet::resample()` defaults to the systematic resampler.

**Why.** Parameters hold values that may be invalid, and the density is the proof that they are not: a caller makes it once, checks it, and draws, which keeps the factorization out of every draw. Engines and distributions of the library's own would be a second numerics library, for a reproducibility across standard libraries that no filter needs. A draw is a sample, whose picks are independent; a resample replaces a set, which the systematic resampler does with less added variance.

**Rejected.** `drawSamples()` on parameters, returning `std::expected<SampleSet, GaussianError>`: it would factorize at each call. A Philox engine and Box–Muller transform of the library's own: C++26's `std::philox4x32` is the counter-based engine (#74). Eigen's generators: `Random()` calls `std::rand()`, and `NormalRandomGenerator`, in the unsupported Tensor module, is built on `internal::` functions and keeps mutable state that every call shares.

**Where.** `Distributions/Sampling.h` and each distribution's header; checking.md tells a user what a seed fixes.

## Models

### generator-arguments

*A call that draws takes the generator after the arguments it requires and before those it may leave out.*

**Rule.** Every public function, member function, and function object that draws takes the caller's bit generator after the execution policy, if it has one [execution-policies], and after the arguments the call requires, and before those it may leave out: a defaulted argument, an argument that only another overload takes, and a trailing pack. So `drawSamples(kde, n, rng, resampler)`; a particle filter's `propagate(policy, dt, rng, inputs...)`, its `step(dt, measurement, rng, inputs...)`, and, with a fixed-step model, `propagate(rng, Steps{n}, inputs...)`; `simulate(space, x, model, dt, rng, inputs...)` and a continuous-time chain's `simulate(from, chain, dt, rng)`; `particles.resample(rng, newSize, resampler)` and `upkeep::roughen(rng, scale)`. An upkeep object holds the generator it was made with and is called on the state alone. Private members and functions in `internal` are not held to the rule.

**Why.** With one rule, a reader who knows the arguments a call requires knows where its generator goes. The required arguments say what the call does and the generator supplies its randomness, so it follows them, as in `std::shuffle(first, last, g)`; what may be left out has to trail, and a pack has to come last. A time step is required, so a particle filter's propagation is a Kalman filter's `propagate(dt, inputs...)` with the generator after the step.

**Rejected.** The generator first in member functions and last in free functions and function objects, which particle-filter.md took to be the practice: `simulate()`, `MixtureFitter::run()`, and the upkeep factories don't follow it, and it gives two places to learn. The generator last unless the function ends in a pack: a defaulted resampler or allocator would need overloads in place of a default argument, and `propagate()` would still put it first.

**Where.** `Filters/ParticleFilter.h`, `Filters/RbParticleFilter.h`, `Models/Simulation.h`, and every header that draws; particle-filter.md Q3.

### method-per-measurement

*Each measurement chooses its transform method.*

**Rule.** The method (`Linearized`, `Unscented` and the other sigma-point sets, `Iterated`), made by its factory in `methods` [policy-factories], belongs to the measurement, not to the filter, so one filter can take an extended update from one sensor and an unscented update from another. A process model's method is the filter's, or a fixed-step model's own [fixed-step-models], and each mode's model in a switching model may have its own [switching-models].

**Why.** How well a linearization serves depends on the sensor against the prior, not on the filter: a precise range and bearing may need an iterated update where a position fix needs none.

**Rejected.** A method as a parameter of the filter's type, which would make every sensor of a filter use one method. Aliases named for the textbook filters, such as `ExtendedKalmanFilter` and `UnscentedKalmanFilter`: the process model, each mode's model in a switching model, and each measurement choose their methods independently, so no one name describes the filter. An alias could name only the propagation, the one method the filter owns, and a reader would take it to apply to the measurements too. The user documentation says which methods make each textbook filter instead.

**Where.** `Models/MeasurementModel.h` (`observe()`), `Models/MeasurementReads.h`, `Models/Methods.h`, `Models/Transform.h`.

### additive-noise

*Additive noise is explicit, and it may be a mixture.*

**Rule.** A measurement model's noise is `additiveNoise()` ($z = h(x) \boxplus v$) [model-arguments], or an uncertain input of the call that its function reads by tag (noise that passes through $h$) [sensors], and which it has is part of the measurement's type. For additive noise, $h$ is transformed once, and each noise component then costs only $S_k = \Sigma_{yy} + R_k$ and a gain. Additive noise may be a Gaussian mixture, whose components may have nonzero offsets, for outliers from a separate source (multipath, misassociation). An uncertain input is one Gaussian. `additiveNoise(R)` of a covariance alone is zero-mean Gaussian noise, unplaced or placed on a block with `on<Path>(R)` or `onEach<Path>(R)`; it has no space of its own, so a model whose output space would be its noise's measures in a Linear sized by its function's result [sensors].

**Why.** A two-component outlier model under an unscented transform should cost one pass of sigma points, not two; without the additive structure visible to the transform, every component needs its own. The kind in the type lets the update choose its code path at compile time. Additive noise is nearly always zero-mean, and a mean of zeros written out at every model says nothing.

**Rejected.** Mixture input noise, which would need a transform per component. A kind of noise for an uncertain input (`inputNoise()`): it is a thing the function reads, like a block of the state. A scalar variance for every axis, as `continuousNoise()` takes, which reads as a standard deviation as easily as a variance.

**Where.** `Models/NamedArguments.h` (`internal::placeNoise()`), `Models/MeasurementReads.h`.

### diagonal-noise

*Noise given by its variances stays an Eigen diagonal matrix, and the code that reads it branches on that type.*

**Rule.** A covariance given as a diagonal, `variances.asDiagonal()`, to `additiveNoise()`, `on()`, or `onEach()` is held as an `Eigen::DiagonalMatrix`. Additive noise of a diagonal alone, or of parts placed by path that are all diagonal, reaches the update as that diagonal; a dense part beside a diagonal one makes the whole a dense Gaussian, and a block-diagonal noise is dense. Each reader of the noise takes either covariance through a few overloads in `internal`: the mean it shifts the prediction by (none, for a covariance alone), its covariance added to a matrix (on the diagonal alone), its log-density (a closed form, with no factorization), and a draw (each normal times a standard deviation, the draw the dense noise makes from the same normals). A measurement's linearization, $S_0 = \Omega + R$, keeps the diagonal where $\Omega$ is zero by type, a linear method with no uncertain inputs, and the forms take it as it is: the information forms divide by the variances where they would solve by a Cholesky factor, and the U-D update reads $H$ and $r$ where they are, with no copy to decorrelate. A reader that has no use for the diagonal, such as a likelihood widened by uncertain inputs, adds it to a dense matrix. `affine()` reads a diagonal placed as columns as the dense matrix it is, and `continuousNoise()` adds a diagonal density to a dense $Q$, since a model's dynamics couple what a density leaves independent. A process model's $Q$ follows the same rule: `noiseOver()` of a model whose one source of noise is a diagonal `additiveNoise()` is a diagonal, a composite's is one where every part's is, and a fixed step holds $Q$ and its factor as diagonals (`FixedStepModel::NoiseMatrix`), so that $P' = F P F^T + Q$ adds it on the diagonal, the square-root forms stack its standard deviations, and the U-D form weighs the identity's columns by its variances; a repetition placed by `onEach()` reads it as its dense matrix. Mixture components and noise by mode are `GaussianParams`.

**Why.** A diagonal is the common case of noise, independent readings, and a dense matrix of it is added, factored, and copied in full where its variances would do (#61). Eigen's `DiagonalMatrix` already stores the variances alone, adds to a dense matrix on its diagonal, and scales rows and columns, so the type says what the noise is and nothing of the library's own needs to.

**Rejected.** A distribution of the library's own for diagonal noise, whose accessors would mimic `GaussianParams`'s: it saves no reader any code that an overload on Eigen's type doesn't. A covariance storage parameter of `GaussianParams`: a state's covariance is dense after its first update, so it would reach every use of a Gaussian to serve only the noise. A run-time check for a diagonal: the storage and copies stay dense, and every path gains a branch. An isotropic case, $\sigma^2 I$: it would save storing the other variances, and a scalar alone reads as a standard deviation as easily as a variance [additive-noise].

**Evidence.** `tests/Models/diagonal_noise.cpp`.

**Where.** `Spaces/TagPath.h` (`internal::HeldOf`), `Models/NamedArguments.h` (`internal::placeNoise()` and the overloads after it), `Models/MeasurementReads.h` (`innovationCovariancePlus()`), `Models/FormSteps.h` (`internal::assembleLinearization()`), `Models/UdSteps.h` (`internal::foldIntoUd()`), `Core/Cholesky.h` (`internal::DiagonalFactorization`), `Models/ProcessModel.h` (`noiseOver()`, `internal::processNoise()`, `FixedStepModel`), `Distributions/Roots.h` (`internal::defaultRoot()`), `Models/Simulation.h`.

### weighted-branches

*An update returns weighted branches.*

**Rule.** The core update is prior plus measurement to a set of branches, each with a normalized log-weight, a posterior, its innovation, a `mode`, and a `component` (the noise component), plus the total log-likelihood. A single Gaussian noise is one branch, held in a `std::array` so that it allocates nothing. The total is read through `logLikelihood()` alone, which is the one branch's where there is one, and otherwise the evidence the weighting computed, held privately, since outside the weighting that value means nothing for a single branch (models review). A filter that tracks modes sets `mode` as a label in its result; `component` stays separate so that an outlier-robust filter can collapse across components while a Markov outlier model promotes a component to a mode. Both are `Eigen::Index`, the type of a flat index [discrete-spaces], so a branch's `mode` passes to `conditional(mode)` and `SwitchingModel::visit(mode, f)` as it is.

**Why.** If the Kalman update returned one Gaussian, mixture noise and the IMM would each need a second code path in every filter. The branch weights are the per-component probabilities (inlier or outlier, per mode), worth exposing as diagnostics.

**Rejected.** The word "hypothesis" for a branch, which stays free for the data-association hypotheses of multiple-hypothesis tracking. A label stored in a mixture's components: a labeled state is a `HybridGaussian`, and a branch's mode is a flat index into its mode space [discrete-spaces].

**Where.** `Models/MeasurementUpdate.h`, `Models/Measurement.h`, `Models/Reduction.h`.

### switching-models

*A switching process model is a set of per-mode models plus a chain over their step.*

**Rule.** A `SwitchingModel` holds a chain on the modes and the motion, one process model or a `byMode` of them [by-mode], which a filter over a hybrid takes first: `ImmFilter{chain, motion, prior}`. With models stepped by a time step the chain is a `ContinuousTimeMarkovChain`, moving the mode by $\Pi = e^{Q \Delta t}$ over each propagation; with fixed-step models it is a `MarkovChain`, and a continuous-time chain given there is taken over their step. A `MarkovChain` with models stepped by a time step doesn't compile. All modes share one state space, and each mode's model writes all of it, a block the mode doesn't use included [unused-blocks]. A mode's model propagates by the filter's method unless it carries its own, as a fixed-step model does or through `withMethod(model, method)`, which only a switching model takes. The filter's `method()` is that of the modes that carry none: `Linearized` by default, `ModelsMethod`, the empty tag, when every model is fixed-step.

**Why.** A common space is the standard approach; mixing Gaussians of different dimensions is messy. A method per model, because a constant-velocity mode is exact under `Linearized` while a coordinated-turn mode beside it may need `Unscented`. The chain follows the models' step because the mode and the state move over the same interval [continuous-time-noise].

**Rejected.** A `MarkovChain` beside models stepped by a time step, one $\Pi$ per propagation: a changing rate silently changed the switching rate, and `propagate(0.0)` moved the mode. Resizable spaces for dimensions that depend on the mode. One method for every mode. `withMethod()` as a process model every filter takes: outside a switching model it only moves the filter's method into the model. The first model's method as the filter's `method()`. A transform shared by modes differing only in $Q$ (claimed once, never built): each mode transforms its own mixed component.

**Where.** `Models/SwitchingModel.h`; the modes' propagations in `Filters/ImmFilter.h` and `Filters/RbParticleFilter.h`.

### by-mode

*A part of a model that depends on the mode is `byMode<Axis>()` of alternatives labeled by value.*

**Rule.** `byMode<Axis>(when<Value>(part), ...)` gives one alternative per value of a mode axis, in any order, each labeled by its value; on a named axis, a value named twice, left out, or not the axis's fails to compile, and `otherwise(part)` serves the values not named. On an axis whose values have no names the alternatives are positional, their count checked. A filter whose mode space has the axis gives each mode its value's alternative, the chain giving the probabilities. `additiveNoise(byMode<Axis>(...))` of one `GaussianParams` type is noise by mode axis [imm]; a filter without the axis reads it as the mixture of the alternatives by their `.weight(w)`, and refuses it without weights. A `byMode` of measurements and a switching model's motion [switching-models] take no weights, and only a filter holding hybrids takes them. Alternatives nest, each reading its own axis; an axis chooses once along a nesting; a mode's update has one type.

**Why.** One spelling for every part that varies by mode, where before noise and measurements each had their own and did not combine. Labels make the order irrelevant and let the compiler check that each value is served once. Nesting keeps each part at the axis it depends on, so the spelling grows with how parts depend on axes, not with the number of axes. Weights beside their values keep one sensor model for both readings.

**Rejected.** A positional list on a named axis, whose order the reader must know. A map literal, whose values have one type and whose keys are checked at run time. `otherwise()` implied for a missing value, turning a forgotten one into a silent default. Deducing the axis from the tags, since a tag may name a value of two axes. A choice by the same axis inside another. Weighted measurements read as a mixture of models by a filter without the axis, and noise by mode inside a process model, which saves only writing a model twice: neither saves computation, and their use doesn't justify the branches across measurement types and the process-noise mixtures they need.

**Where.** `Models/ByMode.h`, `Models/NamedArguments.h` (`ModeNoise`), `Models/SwitchingModel.h` (the motion, `observe()`), `Filters/ImmFilter.h` (`forMode()`).

### unused-blocks

*A block a mode doesn't use is held where the quantity persists and reset where it is zero.*

**Rule.** Each mode's model in a `SwitchingModel` writes the whole state [switching-models], and says what a block the mode doesn't use is in that mode: held, by `Constant` or `RandomWalk`, where the quantity persists through the mode, such as a sensor bias, and reset by `Zero<Path>{variance}` where it is zero in the mode, such as a constant-velocity mode's acceleration. `Zero` sets its block to zero with the variance on each coordinate and no covariance with the rest of the state, over any step. Where the mode's measurements don't read the block, the variance changes nothing within the mode: it sets what the mode hands to the others at mixing, and what the merged estimate reports.

**Why.** No one treatment suits every block: a held acceleration returns to the constant-acceleration mode at the next mixing, with covariances that only that mode's dynamics made, and a reset bias loses its estimate at every switch. A reset whatever the step is `OrnsteinUhlenbeck`'s limit as $\tau \to 0$, for any positive step.

**Rejected.** Holding every unused block. `OrnsteinUhlenbeck` with a short $\tau$ as the reset: it keeps $e^{-\Delta t / \tau}$ of the block, nearly all of it over a short step. Filling the block at mixing from the modes that use it, as IMMs on states of unequal dimension do: a mode's model writes its whole component, and mixing knows no blocks.

**Evidence.** `ImmFilter.ACruiseModeResetsTheAccelerationItDoesNotUse`; `ModelMethodTest.ZeroResetsItsBlockWhateverTheStep` in `tests/Models/models.cpp`.

**Where.** `Models/ProcessModel.h` (`Zero`), `Models/SwitchingModel.h`.

### templated-measurements

*Heterogeneous sensors use templates, not type erasure.*

**Rule.** A filter owns its process model as a type parameter, but measurement models are not part of its type: a measurement arrives with its data, its model, and its noise, and `update()` is a function template over it. Different sensors are different measurement types. A user who receives a mixed stream dispatches with `std::visit` over a variant of their own. The filter never erases a measurement's type.

**Why.** Systems run a fixed motion model and many sensors whose models and geometry change per observation. Measurement models stay small and ad hoc, because they are never built into the filter's type, and every update compiles to the sensor's own code.

**Rejected.** Registering measurement types in the filter's type, and a type-erased measurement interface, which would cost a virtual call and an allocation per update and hide the noise kind from the compiler [additive-noise].

**Where.** `Models/MeasurementModel.h`, `Models/Measurement.h`.

### sensors

*A measurement model predicts the observation from what it reads, and a measurement is the model observed by a method.*

**Rule.** `measurementModel(h, arguments...)` is the model of $z = h(x) \boxplus v$: `h(inSpace, outSpace, x)` reads the blocks it needs from `x` in the input space that `reads()` defines [model-arguments] with `block<Tag>(inSpace, x)` [tag-addressing], or the whole state without `reads()` [whole-state-models], and returns the predicted measurement in the output space `outSpace`, generic in the scalar of `x` or with its Jacobian [returned-jacobians]. The call's inputs are matched to `reads()` by tag, and one the model does not read is refused. `observe(method, model, z, arguments...)` is the measurement a filter takes [method-per-measurement], optionally with a covariance form [covariance-update-forms] and a repair [innovation-cholesky]; `observe(model, z, ...)` is for filters that only weight points. The residual $z \boxminus \hat z$ is formed in the output space, so a bearing wraps, and a constraint $g(z, x) = 0$ is a model returning $g$, observed at zero.

**Why.** $h(x)$ is the form every text writes: a hand Jacobian is the textbook $H$, a generic function captures no observation to cast, and one model serves the filter, the simulation [printing-and-simulation], and the Cramér-Rao bound [cramer-rao-bound]. Addressing by tag reads a call's input and a state's block alike, so noise passed through the function is an input, not a kind of noise. The method is given where the measurement is applied: it is the rule for the prior.

**Rejected.** A measurement that supplies its innovation $z \boxminus h(x)$: each autodiff innovation cast the observation, each hand Jacobian was $-H$, simulation and the bound needed $h$ again, and an innovation could not live in a space whose values and differences differ. A hand-written model contract, or a block per parameter of `h` in order, a second place to err. `observe(method, prior, model, z)` returning the posterior: a measurement is applied to any prior.

**Evidence.** `tests/Models/measurement_model.cpp`, `tests/Models/models.cpp`, `tests/Filters/*`.

**Where.** `Models/MeasurementModel.h`, `Models/MeasurementReads.h`, `Models/Measurement.h`.

### linear-sensors

*A linear measurement is a model without a function, its matrix's columns by block in `affine()`, which reads blocks whose values add.*

**Rule.** `measurementModel(affine(onEach<B>(H_B), on<A>(H_A), [offset(...)]), [outputSpace(space),] noise)` is the model of $z = H x \boxplus v$, $H$ a matrix per block, placed by path [product-factors], and the blocks it names read, with no `reads()`; `offset()` adds $c$ [affine-coordinates], and `affine(H)` of one matrix is the whole state's [whole-state-models]. An `onEach` block repeats the measurement ($I \otimes H_B$) and an `on` block is read into every repetition; the space is then computed at each update [measurement-space-functions]. The map returns $H x$ with $H$ as its Jacobian [returned-jacobians], so every method, form, and covariance update takes it exactly. Blocks read and the output space have no `plus()` of their own. A block may be placed on selected repetitions, `onEach(path<Landmarks>[seen], h)` [placed-selected-values].

**Why.** A position fix was a lambda returning its argument, which reads as an approximation and differentiates a matrix; a linear measurement is its $H$. Each landmark's position relative to the vehicle is linear, but no one matrix fits every count of landmarks.

**Rejected.** A method such as `Exact{}` asserting the function is affine: nothing can check it. A default method for every model, which would hide an approximation; only a model without a function defaults, to `Linearized`. A separate `linearModel()`, where the matrix already says it is linear. `measurementModel(H, reads(...))` and `Columns{...}`, the forms before 17zt: two spellings of `affine()` alone. One container for `Factors` and the columns: a product's paths name rows and columns of one space, a model's only the state's columns of $H$. $H$ on a quaternion's tangent space, where no function of the value has a constant Jacobian.

**Evidence.** `tests/Models/linear_measurement.cpp`, `tests/allocation.cpp`.

**Where.** `Models/MeasurementModel.h` (`LinearFunction`, `ColumnsFunction`).

### measurement-space-functions

*A measurement model's output space may be a function of the state's space, computed once per update and passed to the function as `outSpace`.*

**Rule.** `outputSpace()` takes a space, or a function object from the state's space instance to the output space instance [model-arguments]. Every update, likelihood, simulation, and form computes the space once, at its start, passes it to the function as `outSpace`, and places additive noise given by path [product-factors] in it. `CountFrom<Path, MeasurementSpace>{}` gives one measurement block per repetition of a state block, checked at compile time. A linear model whose columns repeat computes its space the same way [linear-sensors]. A function that returns a vector of run-time size without `writes()` or `outputSpace()` is refused.

**Why.** A measurement whose size follows the state's resizable blocks had no way to say so: the caller worked out the sizes again for the space and the noise, and rebuilt the model whenever a count changed. The function takes the whole state's space so that it can name any block by path, read or not.

**Rejected.** A function that returns its space with each value: built at every call, and too late to size the output. A space function given the read blocks' spaces in order: `CountFrom` could not tell which is its block. A model that maps over the repetitions of one block (`Each<>`): the size may follow several blocks. Inferring a count from the blocks read [several-resizable-blocks]. A second level of placement (`Rows{on<Fix>(Columns{...}), ...}`) and noise as a function of the output space: a model built per measurement takes both with an ordinary matrix and noise, and noise that varies by measurement is built with the measurement anyway.

**Evidence.** `tests/Models/computed_space.cpp`.

**Where.** `Models/MeasurementModel.h` (`CountFrom`), `Models/MeasurementReads.h` (`internal::ResolvedMeasurement::outputType()`).

### continuous-time-noise

*Process noise is continuous-time, discretized exactly by each model.*

**Rule.** The built-in models take continuous-time parameters and discretize them exactly over the step: `RandomWalk` takes a white-noise spectral density over its block's differences, `Kinematic` (two blocks or more, with `ConstantVelocity`, `ConstantAcceleration`) one on its last derivative, `OrnsteinUhlenbeck` a time constant and a stationary variance, and `Constant` nothing; `Zero`, which resets its block [unused-blocks], takes the variance it resets to, the same over every step. A model of the user's own gives `continuousNoise()`, spectral densities by block of its output discretized as $Q_c \, \Delta t$, or `additiveNoise()`, the $Q$ of one step [fixed-step-models], or neither; never both, and never a mixture. `OrnsteinUhlenbeck` takes one $\tau$ and $\sigma^2$, by name, for every coordinate of its block, so coordinates that differ are blocks of their own; `RevertingTo<M>` reverts it to $m$ by $x' = \phi x + (1 - \phi) m$, $m$ read from the state or the call. `RandomWalk` is a model of its own, which takes a block whose differences have another size than its values, such as a `UnitQuaternion`; a `Kinematic` chain has two blocks at least, of one fixed size whose differences are its values'. The parts of a blockwise model write every coordinate of the state once, which `propagate()` checks: at compile time where the space is fixed-size, and otherwise in a debug assertion.

**Why.** Continuous parameters keep a model valid when the step varies, which is the usual case with asynchronous sensors. A filter at a fixed rate shouldn't pay to discretize the same step every time; [fixed-step-models] caches it. A user's noise is declared, not computed in a member, so that a blockwise model can place each part's on the blocks it writes without calling anything. A chain adds a value to a value, which a quaternion cannot take, and a random walk adds only noise on the differences, which it can. Named parameters cannot swap, as two numbers of one type would; `RevertingTo` names the mean because the second argument is the scalar.

**Rejected.** A diagonal or a vector of time constants for `OrnsteinUhlenbeck`, which can be added later without breaking anything; a one-block chain as the random walk; reverting where values do not add, $m \boxplus \phi (x \boxminus m)$, whose noise is not exact off a line, a user's function.

**Where.** `Models/ProcessModel.h`.

### propagation-inputs

*Propagation takes inputs by the tag of their space, uncertain or sure.*

**Rule.** `propagate(method, prior, model, dt, args...)` takes, after the step, the inputs that the model's `reads()` names and the state lacks, each matched by the tag of its space and given once: an uncertain input, a Gaussian over a tagged space, independent of the state and the other inputs, whose uncertainty passes through the dynamics; or a sure one, `sure<Tag>(value)`, such as a control or a gravity vector, read as it is. The function reads either as a block of its input, `block<Tag>(inSpace, x)`. An argument the model does not read, an input it reads that the call does not give, and an untagged input fail to compile. A `linearizedAbout(reference)`, where the state is linearized, is a named argument given anywhere among them [linearization-reference]. `observe()` takes a measurement model's inputs by the same rules.

**Why.** Navigation filters drive the state with inertial measurements rather than modeling the motion, and the sensors' noise has to go through the same, often nonlinear, mechanization as the state, which an uncertain input does and an added $Q$ can't. Matching by tag rather than by position lets each part of a blockwise model read the inputs it names, whatever the others take, and lets the library refuse an input nothing reads, which a positional pack passed on in silence.

**Where.** `Models/ProcessModel.h`.

### model-arguments

*A model is a function with named arguments given as calls, and a blockwise model's method is given at the call.*

**Rule.** A process model and a measurement model have one shape: a function over Eigen vectors, the only positional argument, then named arguments [argument-wrappers] in any order. The function is `f(inSpace, outSpace, x[, dt])`, `f(inSpace, x[, dt])`, or `f(x[, dt])`, each the full form with leading spaces removed and told apart by its argument count; a batched function takes its output `Y` last [batched-functions]. Each named argument is a call named for what it declares, given at most once: `reads(items...)`, `writes(paths...)`, `affine(names...)`, `additiveNoise(...)`, `continuousNoise(...)`, `logLikelihood(g)`, `sample(g)`, `outputSpace(x)`, and, of the function, `batched()` and `writesJacobians()` [argument-wrappers]. An argument that is none of them is refused with a message naming them. The method is never a named argument of a model: it is given at the call, `propagate(method, ...)` and `observe(method, ...)`, since it is the filter's rule for pushing the joint prior through the model, and a blockwise model is one model. An input of a call is named by the tag of its space, as a distribution or as `sure<Tag>(value)`. An item of `reads()` or `writes()` may select repetitions of a repeated block [selected-reads], [selected-writes].

**Why.** With nothing positional but the function, an argument named by its call reads at the call site and cannot land in the wrong slot, and a model reads what it names wherever those blocks sit. The space comes before the vector, as in `block<Tag>(inSpace, x)`, so each short form is the full one with leading arguments dropped, and the count tells them apart for generic lambdas, since a wrong count fails overload resolution before a body is instantiated.

**Rejected.** A contract of member types and functions on a hand-written struct, which spelled a model's shape twice and by position. A `Reads<...>` type the function names, since the function and the named arguments sit in one expression. The method as a named argument of each part, which made a blockwise model's parts independent transforms. A mark or a factory per form, or forms told apart by argument types, which a generic lambda does not declare. A check that a two-argument function's input and output spaces are equal.

**Where.** `Models/NamedArguments.h`, `Models/Methods.h` (`internal::callForm()`).

### function-scalars

*A function the library calls with a vector may take the vector's scalar as its one template parameter, which the call supplies.*

**Rule.** A model's function, a `logLikelihood()` or `sample()` function, and a function given to `transform()` may be written `[]<typename T>(auto const & inSpace, auto const & outSpace, auto const & x)`: the library calls it with the scalar of `x` (`double`, `float`, or the dual numbers of automatic differentiation) as its explicit template argument, in each form of [model-arguments], and calls a function without a template parameter list as it is. A function fills its output from `zeros<T>(outSpace)`, a zero vector in `outSpace`. A function that the user's own code also calls deduces its scalar instead, `ScalarOf<decltype(x)>`, since nothing supplies `T` at that call, and so does a plain function, which takes no template argument.

**Why.** A function that is differentiated automatically builds its result in the scalar of its input, and `using T = ScalarOf<decltype(x)>;` opened most of them. `T` can't be deduced from `x`, which may be an expression, a block, or a map that keeps its scalar as a member type, and a concept constrains a parameter without deducing one. The library knows the scalar at every call.

**Rejected.** Deducing `T` from a constrained `x`, which C++ does not do. An argument carrying the type, which adds a parameter to every function. Mixing `AutoDiffScalar` with `double` operands to spare the casts, which silently drops the derivatives where a result takes its scalar from a `double` operand. `vectorIn(outSpace, x)`, which took its scalar from `x` and read as a copy of `x`.

**Evidence.** `tests/Models/whole_state_models.cpp` tells each form with and without the parameter and checks the scalar the call supplies; `tests/Models/simulation.cpp` and `tests/Models/batched.cpp` cover `sample()` and `logLikelihood()`.

**Where.** `Models/Methods.h` (`internal::WithScalar`, `internal::callForm()`), `Models/TransformArgs.h`, `Models/MeasurementReads.h`, `Models/Placement.h`; `Spaces/TagPath.h` (`zeros()`).

### model-placement

*A model is placed on a block by prefixing its paths, on every repetition by onEach, and blockwise models sit side by side.*

**Rule.** `on<Path>(model, renames...)` places a model on the block `Path` names: every item of its `reads()` that starts in that block, and every block it writes, is prefixed; its function is untouched. Any other item keeps its path and selection, read from the state where the state has it and otherwise an input of the call by its one tag, so two placements share it, unless a rename `on<Name>(path<Tag>)` reads it by another tag, selecting nothing. `onEach<Path>(model, renames...)` places one copy of a process model on every repetition of a repeated block, each with its own noise; an input renamed to a `Repeated` tag has a value per repetition, any other is shared. `blockwise(models...)` of measurement models measures the blocks they write side by side: the union of their reads, their noise on their blocks, and the sum of their log-likelihoods where each has one. Parts of a blockwise model of process models that state a scalar state the same one; a part that states none joins any. A model is placed on selected repetitions by a path value too, `on(path<Fleet>[k], model)` [placed-repetitions], and models placed on parts of one pose write them side by side [pose-parts].

**Why.** A model is written once for the block it moves, a vehicle or a sensor, and placed where the state holds it, so a two-vehicle state is two placements of one model. Sharing an input, gravity or a common clock, is the common need, so it is the default, and a rename handles each vehicle's specific force. A `Repeated` tag is the spelling a state already uses for a fleet. A blockwise model is one model of one state, with one scalar, so a part in another scalar is a slip that would mix precisions silently.

**Rejected.** Prefixing the inputs too, which makes sharing the special case. Every item outside the block an input by its name: a model on one vehicle could not read another vehicle or a landmark, and a path of several tags kept only its last. A separate spelling for an input every repetition shares. Parts of different scalars, with the blockwise model in their common type. `Blockwise::part<I>()`: a part has no tag, and with no setters it could only assign a whole new part, which composing a new model does too. `compose()` for models side by side, the name until 2026-12-13: `compose()` is the group product [lie-groups], one value after another, as composition means in mathematics and in GTSAM and manif. `sideBySide()`, `stack()`, `join()`, `assemble()`, and `composeModels()` for `blockwise()`, which says what the model does to the state's blocks.

**Where.** `Models/Placement.h`, `Models/ProcessModel.h` (`blockwise()` of process models).

### selected-reads

*A model reads selected repetitions under the tag of their space, and holds the selection.*

**Rule.** `reads()` takes a selected path [repetition-selections] wherever it takes a path into the state. One repetition, `path<Landmarks>[k]`, is read under the repetition's tag, or under the path's last tag where it goes on inside; a sequence or a list under the repeated block's own tag, and the function's `block<Landmarks>(inSpace, x, i)` is the `i`th repetition read, not the state's. A space without a tag, a repetition declared as a library space or a block inside each of several, takes `on<Name>(...)`, as two selections of one block do. A name may be a repeated tag of the same repetition with a smaller bound, `struct Sighted : Repeated<Landmark, 8> {}`, which sizes the input for what is read rather than for the state's block. `reads()` holds each selection by value, so a model is built for each measurement whose selection differs, and one without a selection keeps its type and size. The selection meets the state when the model is resolved: an index outside the block's count and a coordinate read by two items are asserted then.

**Why.** A sigma-point method spreads over what a model reads, so a model of one landmark that had to read every landmark spread over all of them, and `affine()` factors out only whole items. A model is a value that holds its function and noise, and one whose geometry changes is already built per measurement, so the selection belongs with them.

**Rejected.** The selection given at the call that uses the model, `observe(method, model, z, element<Landmarks>(k))`: every call would supply it, a filter's process model at every propagation, and two selections of one block would need named indices. A count for the output inferred from the selection: a count is never inferred from what a model reads [several-resizable-blocks].

**Evidence.** `tests/Models/selected_reads.cpp`: each update equals the update on a state written with one tag per repetition, which has the same coordinates.

**Where.** `Models/NamedArguments.h` (`ReadItem`, `Reads`), `Models/ResolvedReads.h` (`ReadBlocks`).

### selected-writes

*A process model writes selected repetitions under the tag of their space, and holds the selection.*

**Rule.** A process model's `writes()` takes what `reads()` takes [selected-reads]: a path, a selected path, and `on<Name>(...)` of either, each named as `reads()` names it. `writes()` of whole blocks under their own tags stays a `Writes`, which holds nothing; any other is a `WritesItems`, which holds the selections. The coordinates not written are carried, as a block not written is, and the parts of a blockwise model may write different repetitions of one block, so long as the writes partition the state, which is then known only when the model meets it. A measurement model's `writes()` names blocks of its measurement space and takes neither form.

**Why.** A blockwise model must write every coordinate once, so a part that moves one landmark needs a part that carries the others; a part that writes the whole block would write that landmark twice, and one that reads it beside the first reads it twice [composed-selections]. One repetition and a sequence whose increment is one are one run of rows, which the block code writes as it is. A list is written through the indices of its coordinates, in code compiled only for a model that writes one.

**Evidence.** `tests/Models/selected_writes.cpp`: each propagation equals the one on a state written with one tag per repetition, and writes that do not partition assert.

**Where.** `Models/NamedArguments.h` (`WritesItems`), `Models/ProcessModel.h` (`outputOf()`, `writesPartition()`, `ResolvedProcess`), `Models/Placement.h` (`placedWrites()`).

### placed-selected-values

*A factor, a sensor's matrix, or noise is placed on selected repetitions by a selected path.*

**Rule.** `on(path<Landmarks>[k], x)` places a value on one repetition, in the space of the block that is repeated, and `on(path<Landmarks>[repetitions], x)` on several as one block, a repeated block of their count; `onEach(path<Landmarks>[repetitions], x)` places a value given for one repetition on each repetition of a sequence or a list. They stand where `on<Path>(x)` and `onEach<Path>(x)` do [product-factors], [linear-sensors]: a factor of `Factors` or `Product`, a block of a model's `affine()`, a part of `additiveNoise()`, and, `on()` alone, a part of `continuousNoise()`. The blocks of `affine()` read what each block's path value names, so an `onEach()` of a list measures the repetitions listed in its order, and the measurement space it infers has the list's count. `consider()` takes a selected path [consider-states], each repetition considered one run of rows, and `given<Path>(space, value, selection)` gives the repetitions selected as one block, in the order selected. `conditional<Path>(values, repetitions)` conditions on whole repetitions, its result in the space with them erased; a block inside each repetition is refused, which would leave each a part.

**Why.** One spelling places a model and a value on repetitions [placed-repetitions]. A product's factors partition its space, which its constructor asserts, so selections that place two factors on one repetition, or leave one uncovered, assert there when the space is known. Continuous noise is a sum of its parts, as it is for blocks.

**Evidence.** `tests/Distributions/product.cpp`, `tests/Models/linear_measurement.cpp`, `tests/Models/selected_writes.cpp`, and `tests/Models/consider.cpp`: each equals its form on the blocks or the hand-built matrices, and a coordinate considered twice asserts.

**Where.** `Spaces/TagPath.h` (`OnPath`, `OnEach` with a selection), `Distributions/Product.h` (`PlacedFactor`), `Models/MeasurementModel.h` (`ColumnsOf`, `repeatedColumnsSpace()`), `Models/NamedArguments.h` (`noiseFactor()`, `ConsiderItems`), `Models/ProcessModel.h` (`addContinuousPart()`), `Models/Condition.h` (`ConsideredRows`), `Models/Measurement.h` (`GivenBlock`, `PinnedMeasurement`).

### placed-repetitions

*A model is placed on one repetition, or on each of several, by a selected path.*

**Rule.** `on(path<Fleet>[k], model, renames...)` places a process or a measurement model on repetition `k`, as `on<Path>()` places it on a block [model-placement]: each item of its `reads()` and `writes()` in the repetition becomes the joined path, `path<Fleet, Position>[k]`, under the same placed name, and the rest are inputs of the call. A path that goes on inside the repetition, `path<Fleet, Body>[k]`, places it on that block. `onEach(path<Fleet>[repetitions], model, renames...)` places a process model on each repetition of a sequence or a list, read and written as a repeated block of their count under the block's tag, so an input renamed to a `Repeated` tag has a value per repetition selected, in their order. A repetition holds no repeated block, so the model's own `reads()` and `writes()` select no repetitions, and the forms that take a type, `on<Path>()` and `onEach<Path>()`, stay. A value is placed the same way [placed-selected-values].

**Why.** The path value is what `reads()` takes [selected-reads], so a placement takes it too, and a part that moves vehicle `k` stands beside `onEach()` of the others, which carries them. The name a placement on one repetition gives a block is the same for every `k`, since `k` is a value; two placements on different repetitions that read a block under one name are refused as two parts that read one name with two selections are [composed-selections], and `onEach()` covers them.

**Rejected.** `on<Fleet>(k, model)`: the selection as a separate argument, beside a path that `reads()` spells differently.

**Evidence.** `tests/Models/placed_repetitions.cpp`: each propagation and update equals that of the model placed on the block written with one tag per repetition.

**Where.** `Models/Placement.h` (`placeProcess()`, `placeMeasurement()`, `placeEach()`).

### composed-selections

*A blockwise model reads each name with one selection, and a placement keeps its model's selections.*

**Rule.** `blockwise()` reads each name once [model-placement], with the selection of the first part that reads it [selected-reads]. Parts that read under one name read in one way, a whole block, one repetition, or several, which the types check, and select the same repetitions in the same order, however each spells them, which is asserted when the blockwise model meets a state. The parts together read no coordinate twice, as one model does not. `on<Path>(model)` prefixes the path of an item that selects repetitions of a block of the model's block and keeps its selection, and keeps any other item's [model-placement]; `onEach<Path>(model)` refuses a selection only inside one repetition, which holds no repeated block. A selected item the state lacks is refused, since an input of the call has no repetitions.

**Why.** Each part's function reads its input by name from the one input gathered for the whole, so a name has one block behind it. A sequence that counts from the block's end names no repetition until it meets a count, and a sequence and a list may name the same repetitions, so the selections are compared resolved, against the state.

**Rejected.** One selection type for a name, compared when the blockwise model is built: `Eigen::seqN(1, 2)` and the list `{1, 2}` are the same repetitions, and two sequences that count from the end cannot be compared without a count.

**Not yet.** Overlapping reads, which change every method that forms the joint (2026-11-23).

**Evidence.** `tests/Models/selected_placement.cpp`: each update and each propagation equals the one on a state written with one tag per repetition, and parts that disagree assert, in a blockwise model and in one that is placed.

**Where.** `Models/ProcessModel.h` (`ReadUnion`, `unionReads()`, `partsSelectionsAgree()`), `Models/Placement.h` (`Placement`), `Models/ResolvedReads.h` (`selectionsAgree()`).

### whole-state-models

*A model given without `reads()` and `writes()` reads and writes the whole state, and is neither placed nor put side by side.*

**Rule.** A process model with neither `reads()` nor `writes()`, and a measurement model without `reads()`, read the whole state of the filter they are given to: the function's input space is the state's space and its input vector the whole state, and a process model's output space is the state's too. A process model is given both or neither. Its noise is over the whole state, `continuousNoise(Qc)` of a matrix or `additiveNoise()` of a covariance or a Gaussian; `processModel(affine(F), noise)` is the matrix model, whose map returns $F x$ with $F$ as its Jacobian, so that every method propagates it exactly, as `measurementModel(affine(H), noise)` updates exactly [linear-sensors]; its $F$ is of one step, so only `fixedStep()` takes it [fixed-step-models]. Such a model takes no inputs of the call and no `affine()`, and `on()`, `onEach()`, and `blockwise()` refuse it at compile time. A batched function of one writes its Jacobian whole, `jacobian(Y, j)` or `jacobian(Y)`.

**Why.** The Kalman filter as a textbook writes it, $F$, $H$, $Q$, and $R$ on `Linear<4>`, is the first filter most users write, and tags are worth their cost once a state has blocks. The whole state is the one block every state has, so nothing is inferred from a size. Placement and `blockwise()` work through the paths of `reads()` and `writes()`, which such a model has none of, and two whole-state process models side by side in `blockwise()` would each write every coordinate.

**Rejected.** Inferring `reads()` from the state's blocks; reading `Linear<4>` as a Composite of one block; a `reads(wholeState)` mark for what is the default; whole-state models in a blockwise model.

**Evidence.** `tests/Models/whole_state_models.cpp`: a constant-velocity filter on `Linear<4>` equals the tagged one on `Composite<Position, Velocity>`, a fix by function and by matrix equals the tagged fix, and the matrix models are the textbook Kalman filter.

**Where.** `Models/ResolvedReads.h` (`internal::ReadsWhole`), `Models/ProcessModel.h` (`internal::LinearStep`), `Models/MeasurementModel.h`, `Models/Batched.h`.

### transform-arguments

*`transform()` takes a measurement model's named arguments before its inputs, matches its inputs by tag, and takes no process model.*

**Rule.** `transform(method, f, arguments..., inputs...)` takes `f` in any of the three forms [model-arguments] and a measurement model's named arguments, every one before every input: `reads()`, `writes()` or `outputSpace()`, `affine()`, `additiveNoise()`, one Gaussian, `batched()`, and `writesJacobians()`. Without `reads()`, `f` reads its one uncertain input whole. With it, each item is one tag and names an input, a tagged distribution, `sure<Tag>(v)`, or one of them marked by `withCross()`, matched by tag in any order; an input no item reads, an item no input gives, and two inputs with one tag are refused. `outputSpace()` takes an instance or a function of the input space, and `linearizedAbout(reference, input)` marks the one input linearized about a reference. `transform(method, model, inputs...)` takes a measurement model for the function and its named arguments, so that a model's predicted measurement is `transform()` of it at the blocks it reads.

**Why.** A transform with positional arguments and its output space as an argument was a second convention beside the models'. With the models' named arguments, a measurement model is a transform with its inputs left unbound, and `affine()` and `additiveNoise()` work in both. Matched by tag, an input cannot be in the wrong position, and one that nothing reads is caught.

**Rejected.** Positional inputs beside `reads()`; the output-space argument and `transform<OutputSpace>()`; a process model, whose step scatters into a state, which is `propagate()`'s. `update(prior, propagated, z)` for the conditioning of a marked input, beside `update(prior, measurement)`: one name for results of different shapes, so it is `condition(prior, propagated, z)`, and `update` is left for measurements.

**Evidence.** `tests/Models/transform.cpp`: the predicted measurement of a model and `transform()` of it agree, with `affine()` and `additiveNoise()` as `observe()` takes them.

**Where.** `Models/Transform.h` (`transform()`, `internal::ModelTransform`, `internal::transformBy()`).

### affine-coordinates

*A model declares the inputs it is affine in, and every sigma-point method factors them out.*

**Rule.** `affine(names...)` names the inputs a model's function is affine in given the rest, $y = g(x_n) + H(x_n) \, x_a$. A sigma-point method spreads its points over $x_n$ alone; at each point $x_a$ given $x_n$ is Gaussian and goes through $f$ exactly, adding $H P_{a|n} H^T$, with $H$ from the returned Jacobian or automatic differentiation in the affine coordinates, one call per point. A coordinate is factored out where it is a block of the state or an uncertain input; a `sure` input is skipped. On a block that is not linear, such as a `PoseGroup`, `affine()` is defined by $\boxplus$: $f(x \boxplus \delta) \boxminus f(x) = F \delta$ at every $x$, which on a linear block is the affine map, and which group-affine dynamics satisfy over the differences in either frame; under `Linearized` such a model's step Jacobian is the same at every state, which a fixed step caches [fixed-step-models]. A sigma-point method factors such a block out as it factors a linear one, with $x_a = \mu_a \boxplus \delta_a$ and $\delta_a$ given $x_n$ Gaussian in the chart at $\mu_a$, and carries each point's Jacobian, taken in the point's own chart and in the chart of its output $y_k$, to those its moments are taken in: $R_y^{-1} H R_k$, with $R_k$ the input's reset Jacobian [covariance-reset] at the point's step $G \delta_n$ and $R_y$ the output's at its mean and $y_k \boxminus \bar{y}$. The carry is first order in $P_{a|n}$, so on a block or an output that is not linear the factoring is not exact: what it leaves out is of fourth order in the spread, the order at which a rule of degree three over every coordinate errs, and on linear blocks and a linear output, where both reset Jacobians are the identity, it is exact as before. `shared(path<Name>)` is a block whose $H$ is the same at every point of a call, asked for once and, as a constant item's, read in closed form. `on<Name>(H)` and `offset(...)` give a constant part $H x + c$ the function leaves out, read as affine and added by `plus()`, which holds a process model to one step [fixed-step-models]; a blockwise model's affine set is the names every part reading them declares. `Linearized`, `Iterated`, the square-root and information steps, the update given a block, and the Rao-Blackwellized propagation ignore the declaration.

**Why.** The declaration sits with the function that knows it, and the method stays a choice made at the call [model-arguments]: a bilinear model and noise scaled by the state get exact moments from every sigma-point method, and a model whose only nonlinear part is a heading spreads its points over the heading alone. Nothing is inferred, and a coordinate left out still gets sigma points, which costs evaluations but is never wrong.

**Rejected.** A method naming state paths with a Jacobian of its own, or `affineInput()` marking an input at the call: both put the model's structure into the method, which a blockwise model's parts cannot share. An `affine<Paths...>(f)` wrapper around the function. Naming the nonlinear blocks instead, which would treat anything forgotten as affine. A Jacobian of the affine columns alone: a second Jacobian shape `Linearized` cannot use. Evaluating $f$ along the columns of $P_{a|n}$'s root: $(2n + 1)(a + 1)$ calls, more than the full transform's $2(n + a) + 1$. A debug-build check of affinity by second differences: calls and a tolerance beyond the method's work. Spreading over a block that is not linear, as the library did until 2026-12-14: it ignores a declaration the user made, and costs the points of the block's coordinates, where the factoring's error is of the order the rule's own is. Factoring such a block with each point's Jacobian used in the charts it is taken in: the conditional of $x_a$ given a point's $x_n$ is a Gaussian in the chart at $\mu_a$, not at the point's own $\mu_a \boxplus G \delta_n$, so each point's $H P_{a|n} H^T$ errs at the order of $|G \delta_n| \, P_{a|n}$; summed over the points that is of fourth order too, but larger than the carried factoring's. An opt-out: a model declared affine in nothing gets the full transform. The name `affineIn()`, the named argument's in 0.2.0: `affineIn(H)` of a matrix reads as affine in $H$, and `affineIn(on<Name>(H))` sets two prepositions side by side; `affine()` names the property of the function, as `methods::linearized()` names a method's treatment of it.

**Where.** `Models/NamedArguments.h` (`affine()`, `offset()`), `Models/AffineConstants.h`, `Models/ResolvedReads.h` (the coordinates), `Models/Transform.h` (the factored transform, `withFactoredPoints()`), `Models/TransformArgs.h` (`resetJacobianIn()`), `Models/Batched.h` (a block that is not linear differentiated in its chart), `Models/ProcessModel.h`, `Models/MeasurementReads.h`.

### group-models

*The library's models on a group return their Jacobians and name the carry their form matches, and where a Jacobian does not depend on the estimate nothing is differentiated at each step.*

**Rule.** `localVelocity()` propagates a pose by a twist in its local frame, $X \, \mathrm{Exp}(\omega \, \Delta t)$; `observedInParent()` measures a point fixed in the local frame in the parent frame, $y = X b$, and `observedInLocal()` a point fixed in the parent frame in the local frame, $y = X^{-1} b$. Each takes the pose in either frame [lie-groups], returns its Jacobian over the pose's differences in it [returned-jacobians], and states `DefaultMethod`, `Linearized`, and `DefaultCarry`, `carries::local()` for `observedInParent()` and `carries::parent()` for `observedInLocal()`, which an update under `Linearized`, alone or iterated, takes where it names none [covariance-carries]. A model may declare a group block `affine()`, defined by $\boxplus$ [affine-coordinates]. Where a Jacobian does not depend on the estimate, the library does not differentiate at each step: a filter of these models differentiates nothing, and a fixed step caches the transition of a group block that is `affine()` over the space's differences [fixed-step-models]. A claim about the cost of an invariant filter's step is made only with a benchmark [benchmarks].

**Why.** What an invariant filter gains is a Jacobian that does not depend on the estimate (Barrau and Bonnabel 2017); differentiating it at each step spends what that saves, and a user who writes $y = X b$ by hand gets that Jacobian only by deriving it. A model knows whether it observes in the parent frame or the local one, so it names the carry its form matches, and a caller overrides it at the update; the carry is the invariant filter's under linearization, and a sigma-point method, which does not use that Jacobian, takes the reset unless it names one. The library's `Linearized` default for these is the published filter.

**Rejected.** Differentiating the library's own models as a user's are. `bodyVelocity()`, `observedInWorld()`, and `observedInBody()`, names that fit only a pose from body to world coordinates [lie-groups].

**Evidence.** `tests/Models/group_models.cpp`, which counts the differentiations of an invariant filter and checks each model against its function; `examples/invariant_ekf.cpp`.

**Where.** `Models/GroupModels.h`.

### covariance-update-forms

*The measurement chooses the form of the covariance update, and Joseph rests on the statistical linearization.*

**Rule.** An update's covariance takes one of three forms: `updates::Standard` ($P - K \Sigma_{xy}^T$, the default), `updates::Symmetric` ($P - K S K^T$, made exactly symmetric), or `updates::Joseph` ($(I - KH) P (I - KH)^T + K R K^T$), each made by its factory [policy-factories]. A measurement chooses by an argument of `observe()` [sensors], and every Kalman-family update honors it. The Joseph form's $H$ and $R$ come from the public `statisticalLinearization()` of a transform's result, read from the parts the result keeps apart [linearization-forms], with each noise component's $R_k$ added.

**Why.** How well an update is conditioned depends on the sensor against the prior: a precise sensor needs the Joseph form, and others don't need its cost. With a prior of variance $10^6$ and a fix of variance $10^{-12}$, the standard and symmetric forms return a posterior variance of exactly zero and Joseph returns $10^{-12}$. Additive noise is kept apart because recovering $R$ from $\Sigma_{yy}$ by subtraction cancels the digits that make a precise measurement hard. The standard form is the default because it is the cheapest and is what hand-written filters do [benchmarks]. `statisticalLinearization()` is public because the information forms [gaussian-forms], the iterated filters [iterated-update], [sigma-point-sets], and splitting [splitting-hooks] use it too.

**Rejected.** A template parameter on the filters: it adds a parameter to five filter types and still doesn't let two sensors differ. The cross-covariance form of Joseph, $P - K\Sigma_{xy}^T - \Sigma_{xy}K^T + KSK^T$: it subtracts rather than adds two positive semidefinite terms, losing the guarantee that motivates the form. Square-root forms as update forms: they change what the filter stores [gaussian-forms].

**Where.** `Models/MeasurementModel.h`, `Models/Condition.h`.

### consider-states

*A measurement can consider blocks of the state rather than estimate them, by an argument of `observe()`, and the covariance, square-root, and U-D forms carry it out.*

**Rule.** `observe(method, model, z, consider(path<Bias>, ...))` updates the state by the Schmidt-Kalman update: the gain's rows at the blocks named are zeroed, so their mean and their covariance block $P_{cc}$ stay the prior's, and every other entry of the posterior, the cross-covariance $P_{xc}$ included, is the full update's. The paths resolve against the state's space, not the model's `reads()`, so a block the model never reads is considered through its covariance with the blocks it does. The innovation is the full one, so the NIS, the log-likelihood, a gate, and the NIS monitor see the honest $S$. `updates::Standard` and `updates::Symmetric`, right only for the optimal gain, form the full update and write back the prior's $P_{cc}$; `updates::Joseph` takes the zeroed gain whole, so the result stays a sum of positive semidefinite terms. The step has no component in $c$, so the reset [covariance-reset] leaves $c$'s block alone. Every update that runs `kalmanConditionInPlace()` takes it: the Kalman filter, mixture noise, the Gaussian mixture and IMM filters, and `Iterated`, whose iterates keep $c$ at the prior. The square-root form takes it by the Joseph form, $P^+ = (I - \tilde K H) P (I - \tilde K H)^T + \tilde K R \tilde K^T$ with $\tilde K$ the gain with its rows at $c$ zeroed, whose root is $[\,(I - \tilde K H) S \;\; \tilde K R^{1/2}\,]$ triangularized: positive semidefinite by construction, with $S$'s rows and zeros at $c$, so $P_{cc}$ is the prior's to rounding; the gain comes from the full innovation, and its `Iterated` keeps $c$ at the prior and, in the root it spreads points by, at its prior covariance, as the covariance form's does. That is one triangularization of $n \times (n + m)$ in place of the form's usual fold, for a measurement that considers a block. The U-D form takes it by the same Joseph form, as `modifiedWeightedGramSchmidt()` of $[\,(I - \tilde K H') U \;\; \tilde K\,]$ with the weights $(D, D_R)$, in the coordinates $U_R^{-1}$ decorrelates; its usual scalar-at-a-time fold can't zero each scalar's gain, since a later scalar would see the prior's $P_{cc}$ where the full update's sees it reduced, so the scalars are folded as for the full update and the whole measurement's gain accumulates beside them. The information forms refuse it at compile time: their update adds $H^T R^{-1} H$ to the precision and forms no gain whose rows they could zero. So do the filters that weight points and the updates given a block. The smoother, whose history never sees a measurement, smooths $c$ as if estimated, assuming an optimal filter.

**Why.** A sensor's bias known only statistically makes the filter overconfident when dropped and absorbs errors it doesn't cause when estimated; the consider update keeps its effect in $P_{xc}$ without moving it (see `Consider`). An argument of `observe()` sits beside the covariance form and the repair, which are also per-measurement choices [method-per-measurement], so one sensor can consider a block another calibrates, and the filter and recursion types don't change.

**Rejected.** A wrapper over the model, `consider<Paths...>(model)`, which would make the model carry a choice of the update. A decoupled filter, which drops $P_{xc}$ and is not consistent. A square-root consider update that keeps $P_{cc}$ out of the array form's triangularization, which the usual fold, right only for the optimal gain, cannot do; the Joseph form's root takes any gain. A U-D consider update that zeroes each scalar's gain, which is not the consider update of the whole measurement. A consider update in the information forms, which form no gain.

### linearization-forms

*A transform's result keeps its linearization in the form its method computes, with the parts of its covariance apart.*

**Rule.** A transform with an input marked by `withCross()` returns an `OutputWithCross<InputSpace, OutputSpace, Form, Scalar>`, whose `Form` the method fixes: `JacobianForm` from `methods::linearized()` and a Jacobian returned with the value, holding $H$ and $\Sigma_{xy} = P H^T$, and `RootForm` from every sigma-point method, factoring a model's affine coordinates or not [affine-coordinates], holding the root $S$ that spread the points and $\Psi = S^{-1} \Sigma_{xy}$. Both hold the output covariance's parts apart, each a product of quantities of its own size: $H P H^T$, what the marked input explains; $N$, what the other uncertain inputs explain, split from the joint $J$ or $\Psi$ by input; and $\Omega$, what neither explains, the covariance of the fit's residuals at the points. The output covariance is their sum. A consumer reads what it needs and derives the rest as `OutputWithCross`'s table says; no update factorizes the prior again or subtracts to get back a part the transform computed.

**Why.** $\Sigma_{yy}$ alone makes every consumer that needs more than the moments take it apart again by a solve against $P$ and a subtraction, which loses about $\epsilon \lVert H P H^T \rVert$: for a fix of variance $10^{-12}$ against a prior of $10^6$, everything. The residuals' $\Omega$ errs by about $\epsilon^2$ of that, and keeping $N$ apart treats noise passed as an input as additive noise is.

**Rejected.** A form holding $\Sigma_{xy}$ alone, today's cost with $\Omega$ by subtraction. Accessors that compute on first use and cache, when the method and the consumer are known at compile time. A form the caller chooses, which only converts. An `additiveNoise()` argument to the low-level `update()`, which passes $R$ twice and still subtracts input noise. A solve by the axes that took the root: the result keeps the root, not the axes, and only a root other than a Cholesky factor gains.

**Evidence.** `tests/Models/linearization_forms.cpp`, `tests/Filters/precise_input_noise.cpp`.

**Where.** `Models/Linearization.h`, `Models/Condition.h`, `Models/Transform.h`, `Models/Measurement.h`.

### fixed-step-models

*A fixed time step is a model, which caches what the step fixes, bound to the state's space by the filter given it.*

**Rule.** `FixedStepModel{model, space, dt, [method], [stepCaches<...>]}` takes a process model over one step and computes once the matrices its `StepCaches` parameter names, none by default: $Q$ (`Noise`); $F$ (`Transition`), under `Linearized` for a model that reads only the state, is `affine()` everything it reads, and returns its Jacobian, the step that fixes it (`FixesTransition`), over the space's differences [group-models]; a factor of $Q$ (`NoiseRoot`); and the inverse of $F$ (`TransitionInverse`). Noise placed in the other frame than its group's is held as given and turned at each step's mean [pose-parts], and a factor of it taken there. A filter keeps the model with those its form reads: the covariance and information forms $Q$ and $F$, the square-root form and the particle filter the factor too, and the square-root information form the factor and the inverse too. Each deduction guide binds the model with them (`internal::stepCachesFor`, whose table for the forms is in `FormSteps.h` beside the propagations that read them), and a model built by hand converts to that type when given to the filter. A filter's propagation that reads a cache its model lacks fails to compile, so a filter whose model type is named by hand names the caches its form reads. The free `propagate(prior, model)` and `propagateJoint(prior, model)` compute $Q$ and $F$, and `simulate(space, x, model, rng)` $Q$, for the call where the model lacks them, as a propagation over a given step computes them, and `noise()` or `transition()` of a model that doesn't hold it fails to compile. A filter that owns one has `propagate(inputs...)` and `propagate(Steps{n}, inputs...)` [time-steps] in place of `propagate(dt, inputs...)`, never both, and refuses a leading number or `TimeStep`, which would be read as an input. It takes its method from the model, and another method doesn't compile. A `SwitchingModel` is fixed-step when all its models are, with one shared step. `fixedStep(model, dt, [method])` names no space: each filter's deduction guide binds it to the state's space and scalar, and the free `propagate()` and `propagateJoint()` to the prior's. Only it takes a process model's `additiveNoise()`, one step's $Q$.

**Why.** The cache belongs to the pair of model and step, not to a filter, so every filter uses it without a time member of its own, sized by the space the prior already names. A per-step propagation rebuilds $Q$ with `pow` and `exp` per entry and gets $F$ again. The method goes in the model because it decides what can be cached, and an unused $n \times n$ matrix costs memory on a microcontroller. For the same reason the form decides the factor and the inverse: a covariance-form EKF reads neither, and while every fixed step cached both it linked a pivoted LU and a Cholesky with an LDLT fallback that it never ran, much of its code on a microcontroller, and held both matrices (issue #34). The scalar is the state's, as the space is, so neither is named again.

**Rejected.** A model that remembers the last step: mutable state in a `const` model. Deducing the scalar from the step's type, which a `std::chrono` duration lacks, or from the model's `Scalar`, which is its parameters' and which a model of `processModel()` lacks. A second filter constructor constrained on the model's kind: it made Clang's deduction through the aliases ambiguous. `fixedStep<State>(model, dt)`: it names the space twice. A filter constructor that deduces the model: it outranks the binding guide, so `ParticleFilter` and `RbPointMassFilter` take `std::type_identity_t<Model_>`. Computing the factor and the inverse on first use: mutable storage in a `const` model, and a first step that costs more than the rest. Keeping them in the filter beside a model of $Q$ and $F$ alone: every filter would hold a second member for what the pair of model and step fixes. A filter's propagation that computes a cache its model lacks: a filter named by hand with the wrong caches would factorize, or relinearize, at every step without a word. A default of $Q$ and $F$ for a model built by hand: a model holds what it is asked for, a model kept for a step that reads neither would hold two $n \times n$ matrices it never reads, and the binding gives every filter the ones it reads. Computing the caches at compile time with `constexpr`: Eigen 5.0's expressions and decompositions are not `constexpr`, nor is `std::sqrt` before C++26, so it waits for Eigen to be.

**Where.** `Models/ProcessModel.h` (`UnboundFixedStep`, `StepCaches`, `internal::BoundStep`), `Models/FormSteps.h` (`internal::stepCachesRead`), the filters' deduction guides.

### innovation-statistics

*An update's statistics are derived from its innovation, when asked for.*

**Rule.** An update branch carries its `Innovation`, the residual and its covariance $S$. The NIS and the log-likelihood are member functions, computed when first asked for and kept. An update computes them itself only where it needs them (to weight the branches of mixture noise, or when a filter's policy reads them), and then from the factorization of $S$ that the gain already made. A filter's `update()` returns a `FilterUpdate` whose branches hold innovations and weights but not posteriors, since the posterior is what went into the state. Under mixture noise it is a `ReusableFilterUpdate`, which keeps its last fill as scratch, so that refilling allocates nothing [allocation].

**Why.** Computing the statistics eagerly cost an ordinary extended update a log-determinant and a triangular solve that most callers never read, about 5% of an update at the benchmark's largest size [benchmarks], and the returned posterior was a second copy of the state.

**Where.** `Models/MeasurementUpdate.h`, `Models/Measurement.h`.

### returned-jacobians

*A function that knows its Jacobian writes it into its output with its value, and nothing differentiates by fixed steps.*

**Rule.** A function that knows its Jacobian is given with the named argument `writesJacobians()` [argument-wrappers] and takes its output `y` last, `h(inSpace, outSpace, x, y)`: it writes `value(y)` and, for each block the method wants, `jacobian<Name>(y)` whole, zeros included (rows in `outSpace`'s differences), or `jacobian(y)` whole when `wantsJacobians(y)`, as a batched function writes [batched-functions]; its output's space is known before the call. A step that reads the value alone wants none. `Linearized` calls it once, at the means or about a `linearizedAbout()` point. A blockwise model whose parts all return theirs returns the whole's and is never differentiated. Any other function is differentiated automatically and must be generic in its scalar; the built-in models return theirs.

**Why.** A value and its Jacobian usually share their work, as a range and its unit direction share the difference to the anchor, and at the benchmark's small sizes [benchmarks] computing it twice was the largest cost left in the user's own code: differentiating the attitude benchmark's step took 4,317 instructions, and returning its Jacobian 1,073, against the hand code's 1,000. One function keeps the value and the Jacobian from drifting apart and receives exactly the value's arguments, and the named argument tells the method at compile time whether there is a Jacobian. The output written in place lets a call want none, or some blocks, without a second function, and spells both forms alike.

**Rejected.** `Linearized{jacobian}`, a separate Jacobian function: it received the joint vector rather than the blocks a measurement reads. The `Affine` method, which differentiated by a unit step in each coordinate: exact only for an affine function, and on a space with its own `plus()` a step of one radian is not small. `jacobian()` and `propagateWithJacobian()` members beside `propagate()`, which spell the step twice. Returning `withJacobian(value, J)`, the form before 17zt, which computes the whole Jacobian where only the value is read. Telling the form by an extra argument alone, which [batched-functions] rejects too.

**Where.** `Models/Methods.h`, `Models/Transform.h`, `Models/ProcessModel.h`, `Models/MeasurementReads.h`.

### increment-models

*A process model's function may return the increment of the blocks it writes, which the library applies with `plus()`.*

**Rule.** `returnsIncrement()` among a process model's named arguments says that its function returns $\delta$, a vector in the differences of its output space, in place of the new values of the blocks it writes, and the next value of each is $x \boxplus \delta$ by the block's own `plus()`. The function fills $\delta$ from `zeroDifferences<T>(outSpace)` with `diffBlock<Name>(outSpace, d)`, or returns the one block's difference vector. The model reads each block it writes, by the same path under the same name with the same selection, which `processModel()` checks at compile time; a whole-state model's increment is over the whole state. A function differentiated automatically is differentiated through `plus()` with the rest of it. A Jacobian the function writes, given `writesJacobians()`, is the increment's, $J_\delta$, and the library returns the new values' Jacobian $A E + B J_\delta$ [returned-jacobians]: $E$ is the identity in the columns of the blocks read and written, and $A$ and $B$ are the derivatives of $x \boxplus \delta$ in $x$ and in $\delta$, block by block, both the identity on a linear block; $B$ is the reset Jacobian [covariance-reset], and $A$ is found by automatic differentiation of the block's `plus()` and `minus()`. Given `writesHessians()`, a function returns the increment only of linear blocks, whose `plus()` adds no curvature, and `affine()` names inputs of such a model only when every block it writes is linear, and so then does `shared()` in it, since $A$ and $B$ change from point to point. Given `batched()` [batched-functions], the function writes each point's increment into `values(y)`, a column per point in the differences of the output space, and with `writesJacobians()` the increments' Jacobians; the library writes the increments in the first rows of the values' own storage, which a space's differences never outnumber, and moves the columns from the last to the first, so that a column's values cover only increments already moved, and the batch takes no other storage. A model whose new value is not a step from the old one, such as a block set from an input, keeps the value form, and a blockwise model may hold parts of both.

**Why.** Most process functions compute $x \boxplus \delta$ block by block: the function reads the block, builds its output, applies `plus()`, and writes the block back, naming its tag three times. The increment names it once, in `writes()`, and an attitude's propagation becomes the same line as a heading's, since `plus()` on a unit quaternion is $q \otimes \mathrm{Exp}(\delta)$. The increment is a difference, so its size is the differences', and the derivatives of a group's `plus()` belong to the space, not to each function that writes a Jacobian. It is a named argument because it combines with `writesJacobians()` and `batched()` on one function [argument-wrappers], and `withFunctionCall()` reads the three together and holds the function in one object that moves the blocks: a `BatchedFunction` that carries the fact, whose `batchBody()` moves each column, or for a function at one point an `IncrementFunction` or an `IncrementJacobiansFunction`. A function is called from many places, a model's step, its parts in `blockwise()`, `on<>()`, and `onEach()`, and a transform's model, all through those objects, so every method, blockwise model, placement, and filter reads a function that returns values, without changing one of them.

**Rejected.** `increment(f)`, a wrapper of the function: it would stack with `writesJacobians()` in an order the user must remember [argument-wrappers]. An object of its own around the function, built apart from the one that `batched()` and `writesJacobians()` make, the form until 2026-12-13: it hid a batched function from the code that looks for one, and an object that holds no storage could not write a batch's increments anywhere. A buffer of the increments beside the batch's values: the batch would take storage it does not need. Moving each column's increment where every path calls a batched function: those paths are many, and each would have to know of it. Blocks written and read without being named in `reads()`: the function's input would hold a block it did not ask for, and nothing would check that the block read is the one written. A written Jacobian of the new values: a function that returns the increment would differentiate the group's `plus()` by hand. The name "step", which the library uses for the time step.

**Evidence.** `tests/Models/increment_models.cpp`: each model propagates as its value form under every method, on a unit quaternion, an angle, linear blocks, the whole state, and a selected repetition, with and without a written Jacobian, and batched, in calls of every size, with several blocks' increments moved in place, over a mixture's components in one call, and with `shared()` Jacobians; the refusals are cases of `tests/Models/compile_errors.cpp`.

**Where.** `Models/Increments.h`, `Models/IncrementBlocks.h`, `Models/Batched.h` (`IncrementBatchBody`, `moveByIncrements()`), `Models/NamedArguments.h` (`returnsIncrement()`, `withFunctionCall()`), `Spaces/TagPath.h` (`zeroDifferences()`).

### emissions

*A discrete measurement is an emission model, and a modulated arrival is observed by the propagation.*

**Rule.** An emission model writes $\log p(z \mid v)$ for every value $v$ into a buffer sized by the cardinality, and `update(prior, emission)` on `CategoricalParams` returns the posterior and the log-evidence, or a `WeightError` when no value can explain the measurement, which `HiddenMarkovFilter` reports as no density [update-outcomes]. The filter owns a `MarkovChain`, with `propagate()`, or a `ContinuousTimeMarkovChain`, with `propagate(dt)`, never both. A Markov-modulated Poisson arrival is observed by the propagation, `propagate(dt, ArrivalInterval{rates})`, through $p\, e^{(Q - \Lambda) \Delta t} \Lambda$ (Fischer and Meier-Hellstern 1993). Smoothing [smoothing] reads the filtered and propagated distributions and a matrix $K$ per step, and `mostProbableSequence()` is Viterbi over the same record.

**Why.** An emission is the discrete form of a likelihood, so it needs no innovation, noise, or method, only a number per value. A count or an inter-arrival time depends on the chain's path inside the interval, not only on the value at its end, and only the sub-stochastic step accounts for that; putting it in the propagation keeps an emission a function of one value. A joint that carries $K$ rather than the chain serves all three kinds of step, including the arrival's, whose $K$ is no chain's. A smoother over filtered and propagated distributions, rather than the forward and backward variables of Rabiner (1989), keeps no likelihoods and is the same backward pass as the Gaussian smoothers'.

**Rejected.** Poisson emissions after an exact propagation as the modulated filter: they hold the value fixed over the interval, an error of first order in its length, which the tests measure. Baum-Welch re-estimation here: it is model identification [analysis-project].

**Where.** `Models/Emission.h`, `Distributions/ContinuousTimeMarkovChain.h`, `Filters/HiddenMarkovFilter.h`.

### iterated-update

*The iterated update is a method that wraps the method it relinearizes, and iterates in the prior's chart.*

**Rule.** `iterated(linearized())`, an `Iterated<Linearized>`, is the iterated extended Kalman filter (Bell and Cathey 1993), a method a measurement takes like any other [method-per-measurement]. Each iteration linearizes at the iterate $x_i = \mu \boxplus \delta_i$ and takes the Kalman update from the unchanged prior under that linearization, Gauss-Newton on the maximum a posteriori problem in the prior's own chart; the update under the last linearization is the result, except the covariance under an invariant carry on the measurement whose form matches it, which is the prior's [covariance-carries]. It stops when a step moves no coordinate by more than its tolerance of its prior standard deviation, or at its iteration cap, both run-time values given to `iterated()` [policy-factories], and every branch reports `iterations` and `converged`. Every Gaussian form takes it [gaussian-forms]. A transform, a propagation, and the Rao-Blackwellized given-block updates refuse it at compile time; it refuses a reference [linearization-reference], and it ignores a model's affine() [affine-coordinates].

**Why.** What it changes is how an innovation becomes a linearization, which [method-per-measurement] puts with the measurement, so one filter can iterate a precise range and bearing and take a plain update from a position fix, and every filter over a Gaussian gets it unchanged. The prior's chart keeps the prior's residual and covariance as they are, at the cost of a reset Jacobian per iteration, nothing on a space whose reset is the identity. A stopping rule scaled by the prior serves meters and radians with one tolerance. A factored iteration is refused because the combination is subtler than it looks: posterior linearization over the nonlinear coordinates, with the affine ones conditioned exactly at each point, has no published analysis [published-algorithms-only].

**Rejected.** A filter or a reduction policy: a policy acts on branches after they are made, too late to change where they were linearized. A parameter of `Linearized`, which would not give one spelling for the iterated form of every method [sigma-point-sets]. The chart at each iterate (Hertzberg et al. 2013), which would carry the prior's residual and covariance into each chart.

**Where.** `Models/Methods.h`, `Models/Transform.h`, `Models/IteratedUpdate.h`.

### linearization-reference

*A step may be linearized about a point or a distribution the caller gives, in its input's chart.*

**Rule.** `linearizedAbout(reference)` names a point, copied, or a distribution, borrowed, as where a step linearizes in place of its input's own mean and spread. A propagation, an update, and a `KalmanFilter`'s update take it as a named argument, anywhere among their arguments, for the state; a transform takes `linearizedAbout(reference, input)`, a mark on the one input it is for [argument-wrappers]. Every Gaussian form takes it on both steps [gaussian-forms]. Linearized takes the Jacobian at the reference's point, a sigma-point method the statistical linear regression over its distribution (García-Fernández et al. 2015); either is carried to the input's chart by the reset Jacobian, its value moved back to the input's mean as an Iterated iterate's is, and applied to the input's own moments. About the input itself each step is the step without one. A sigma-point method refuses a point, and an Iterated method any reference, at compile time.

**Why.** One operation serves three uses: a shadow tracker linearized about the main tracker's estimate, the linearized Kalman filter of Gelb (1974) about a nominal supplied each step; an iterated update's next iteration; and an iterated smoother's relinearization about the smoothed estimates. Iteration without a measurement is then a loop over it, and `Iterated` stays a measurement's method, the one place it has a posterior to converge to. An argument, so that a step that does not take one fails to compile rather than ignoring it; a named argument of a propagation, which the filters pass on unchanged, so `propagate()` needs no overload. The prior's chart, for [iterated-update]'s reasons.

**Rejected.** `Iterated` in `transform()`, which has nothing to converge to: it would be one linearization or need a second argument, which is this one. A reference carried by the measurement, which a step that does not linearize, such as a particle filter's, would ignore silently. A reference that is always a distribution, which would make a Linearized caller invent a covariance it never reads. An Iterated update started at the reference, until a problem needs it. A reference given right before the input it is for, and first among a propagation's arguments, the form until 2026-12-08: the only arguments the library told apart by their position [argument-wrappers].

**Where.** `Models/TransformArgs.h`, `Models/Transform.h`, `Models/ProcessModel.h`, `Models/Measurement.h`, `Models/FormSteps.h`, `Filters/KalmanFilter.h`; `tests/Models/linearized_about.cpp`.

### sigma-point-sets

*Sigma-point sets are methods beside Unscented, and an iterated one linearizes over the posterior.*

**Rule.** `Cubature` (Arasaratnam and Haykin 2009), `SphericalSimplex<CenterWeight>` (Julier 2003), and `GaussHermite<Order>` (Ito and Xiong 2000) are methods beside `Unscented`, each a set of weighted points on the axes of [sigma-point-axes], accepted wherever a sigma-point method is, as is any type meeting `PointSet` [user-extension-points]. A type meeting `UnscentedRule` shares `Unscented`'s code by giving $\alpha$, $\beta$, and $\kappa$ for each number $L$ of coordinates the points spread over, as `FourthMomentUnscented`'s $\kappa = 3 - L$ (Julier and Uhlmann 2004) does. `Iterated` over one is the iterated posterior linearization filter (García-Fernández, Svensson, Morelande, and Särkkä 2015, algorithm 1), stopping by the step in the mean [iterated-update]. A rule's numbers are compile-time template arguments; `Iterated`'s tolerance and iteration cap, which set how much work is done, are run-time values [policy-factories].

**Why.** Sibling methods, because the cubature rule's authors distinguish it from the unscented transform, which it equals only at particular parameters. Posterior linearization, because it is derived from a criterion and reduces to the iterated extended Kalman filter over `Linearized`, so one wrapper means one thing. Parameters by $L$, because $L$ is each transform's joint input, which a parameter chosen by hand for the state misses in every update that reads other blocks or noise. Compile-time numbers, because a `float` filter holds and computes no `double` [embedded-builds], and a rule is configuration fixed when the filter is written.

**Rejected.** A point-set parameter, `Unscented<PointSet>`, or a rule parameter, `Unscented<Rule>`. The iterated sigma-point filters of Sibley, Sukhatme, and Matthies (2006) and Zhan and Wan (2007): they mix a linearization over the prior with an analytical one, or correct repeatedly under ad hoc conditions. The paper's stopping rule by the divergence between successive posteriors: one rule serves every method. A damped iteration (Raitoharju et al. 2018), until a problem oscillates.

**Where.** `Models/Methods.h`, `Models/Transform.h`; `tests/user_point_set.h`, `tests/user_unscented_rule.h`.

### second-order-methods

*The second-order extended Kalman filter is a method beside Linearized, in its Gaussian form, with the Hessians from any source `hessians()` takes.*

**Rule.** `methods::secondOrder()` expands the function at the inputs' means to second order and takes the moments of the quadratic terms under their Gaussian: Algorithm 5.3 of Särkkä (2013), which as a prediction and an update is the second-order extended Kalman filter of Athans, Wishner, and Bertolini (1968), as given in Särkkä's Algorithm 5.6. The mean moves by $\tfrac12 \operatorname{tr}(H_k \Sigma)$ in each output coordinate, the cross-covariance is Linearized's, and the output covariance adds $\Omega_{kl} = \tfrac12 \operatorname{tr}(H_k \Sigma H_l \Sigma)$, which the result keeps as the part no input explains [linearization-forms]. Its Hessians come from the sources `hessians()` takes, and from the same default [splitting-hooks]: the function's own where its model is given `writesHessians()`, else automatic differentiation forward over forward, and differences only when named, `secondOrder(finiteDifferences())` or `secondOrder(sigmaPointDifferences())`. A process model may now be given `writesHessians()`; a function that fits no source is refused with a message naming the difference sources. The method is accepted wherever Linearized is: by every form of the Kalman filter, by the filters built on it, and by a particle filter's proposal. The covariance forms take $\Omega$ as a covariance; a root form, square-root, square-root information, and U-D, takes it as a factor with a column per pair $i \le j$ of the input's root, $\tfrac{1}{\sqrt 2} (L^T H_k L)_{jj}$ in the column of $(j, j)$ and $(L^T H_k L)_{ij}$ in that of $(i, j)$, $i > j$, stacked beside $J L$ and the noise's root. `Iterated` over it is refused at compile time.

**Why.** The Gaussian form, because its $\Omega$ is a sum of squares and so positive semidefinite, and its moments are exact for a quadratic function under a Gaussian input, mean and covariance both. The truncated form leaves out the fourth moments that make $\Omega$ one, and its covariance can be indefinite. The Hessians come from the same sources as `hessians()`, so one function given `writesHessians()` serves the split by nonlinearity and the filter alike. A root form factors $\Omega$ from the input's root, so the filter never forms a covariance to take a root of. The second-order filter is not a linearization at a point, since its moments need the input's covariance, so `linearizedAbout()` takes only a distribution for it, as it does for a sigma-point method [linearization-reference]. Where a filter uses the predicted measurement's density as an evidence, a Rao-Blackwellized filter's weight or a mixture's, the second-order moments give an approximate evidence that no source analyzes; that composition is the user's, and its documentation says it has no source [published-compositions].

**Rejected.** The truncated second-order filter. An iterated second-order filter: no published source iterates it [published-algorithms-only]. Differences chosen when automatic differentiation fails, which would hide a function meant to be generic [splitting-hooks]. A factor of $\Omega$ from an eigendecomposition or a Cholesky factorization of it: the pair columns need neither, and stay exact when $\Omega$ is singular.

**Where.** `Models/Methods.h` (`SecondOrder`, `secondOrder()`), `Models/Expansion.h` (the Hessians by each source), `Models/Transform.h` (the moments and their factor), `Models/Measurement.h`, `Models/FormSteps.h`, `Models/UdSteps.h`; #48.

### divided-difference-methods

*The divided-difference filters DD1 and DD2 are methods beside the sigma-point methods, in their root form, along each form's own root.*

**Rule.** `methods::dividedDifference<Order, IntervalSquared = 3.0>()` evaluates the function at the inputs' means and at $\mu \boxplus \pm h S_j$ for each column of a root $S$ of the joint covariance, $2L + 1$ calls over $L$ coordinates, and takes the moments of the first- or second-order interpolating polynomial through them: the approximations of Nørgaard, Poulsen, and Ravn (2000), as their report (2004) gives them, §3.1 and §3.2, which as a prediction and an update are its DD1 and DD2 filters, §4.2 and §4.3. With $d_{\pm j}$ the output differences from the value at the mean, taken in the output space, $S^{(1)}_j = (d_{+j} - d_{-j}) / 2h$ and, for DD2, $S^{(2)}_j = \sqrt{h^2 - 1} / 2h^2 \, (d_{+j} + d_{-j})$; the result is the sigma-point methods' root form [linearization-forms] with $\Psi = S^{(1)T}$ and $\Omega = S^{(2)} S^{(2)T}$, zero for DD1, and DD2's mean moves by $\sum_j (d_{+j} + d_{-j}) / 2h^2$. $h^2$ is a compile-time constant, at least 1. The method is accepted wherever a sigma-point method is: by every form of the Kalman filter, by the filters built on them, the Rao-Blackwellized ones among them, and by a particle filter's proposal; `linearizedAbout()` takes only a distribution for it, and an input marked by `withSecondDifferences()` keeps $\tfrac12 (d_{+j} + d_{-j})$ [splitting-hooks]. A root form's propagation stacks $S^{(1)}$ and $S^{(2)}$ beside the noise's root and triangularizes them, as the report's filters do, equations (98) and (108). Each form spreads the points along its own root [sigma-point-axes]. Its steps of several Gaussians are staged as a sigma-point method's, the function called once per batch of every Gaussian's points, and a square-root form's staged propagation stacks each Gaussian's factors from its own outputs [batched-functions]. `Iterated` over it and `methods::spread()` of it are refused at compile time.

**Why.** It needs no derivative, so a function that is not generic in its scalar or not differentiable at a point takes it, and its $2L + 1$ calls are a sigma-point method's. The root form, because the method computes factors: $\Sigma_{xy} = S S^{(1)T}$ is the report's (102), and a root form never forms the covariance it would take a root of. $S^{(2)} S^{(2)T}$ is a sum of squares, so DD2's covariance is positive semidefinite whatever $h$. The report allows any Cholesky factor for $S$, equation (22), and the moments depend on the one chosen, so each form takes its own, as a sigma-point method does. The report augments the state with the noise, equation (95); the library adds an additive noise in closed form, which is the same, since a divided difference of an affine term is exact and adds nothing to $S^{(2)}$. $h^2$ is a compile-time constant as Unscented's parameters are, so a `float` filter holds no `double` [policy-factories]. Where a filter uses the predicted measurement's density as an evidence, the divided-difference moments give an approximate evidence that no source analyzes; that composition is the user's, and its documentation says it has no source [published-compositions].

**Rejected.** An iterated divided-difference filter: the library takes none [published-algorithms-only]. Points along a root other than the input's own, through `methods::spread()`: the report takes the points along a Cholesky factor of the covariance. A run-time $h$, as for Unscented's parameters. A point set [sigma-point-sets]: neither DD1's mean, the value at the mean, nor $S^{(2)}$, a difference of the points rather than a deviation about the mean, is a weighted sum over the points.

**Where.** `Models/Methods.h` (`DividedDifference`, `dividedDifference()`), `Models/Transform.h` (the moments and their factors), `Models/FormSteps.h`, `Models/UdSteps.h`, `Filters/ParticleFilter.h`; #48.

### cramer-rao-bound

*The posterior Cramér-Rao bound is an information recursion fed by Jacobians at the true states.*

**Rule.** `PosteriorCramerRaoBound` holds the Fisher information $J_k$, the inverse of the lower bound on any estimator's mean squared error, starting from $J_0 = P_0^{-1}$. Its `propagate()` and `update()` implement Proposition 1 of Tichavský, Muravchik, and Nehorai (1998) for additive Gaussian noise, with each expectation estimated by the mean over true states the caller draws with `simulate()` and passes as the columns of a `SampleSet`. The Jacobians are the library's, through `Linearized` at each truth, so a space with its own `plus()` gets the bound in its tangent space (Chahbazian et al. 2024, Proposition 2). Through a singular $Q$, a model that gives its transition matrix $F$ takes the covariance form of Bergman (1999), Theorem 4.6, $J \leftarrow (F J^{-1} F^T + Q)^{-1}$, with $J^{-1}$ from `covariance()`; any other model is refused. A step whose matrices don't factorize returns `std::unexpected`. Process noise placed in the other frame than its group's [pose-parts] is a compile error: it turns with the true state, and a transition density whose covariance depends on the state adds terms that the recursion does not have. `covariance()` reports `Singular` unless $J - 8 n \epsilon \operatorname{diag}(s)$ is positive definite, with $s_i$ the size of the terms that formed coordinate $i$ of $J$.

**Why.** The bound is a pure function of the library's types and allocates nothing beyond its count-sized averaging, so it belongs here beside NEES, which it complements: NEES says whether a filter's covariance is honest, the bound how far its error is from the best possible. A recursion on $J$ rather than its inverse, because the paper's is, $J$ starts at zero for an unknown state, and the propagation needs $J$. The truths are the caller's because a simulation interleaves them with measurements and filters, and the average over truths must be formed inside the recursion. The test of rounding, because from no information a propagation's terms cancel to about $\epsilon$ times their size, not to zero, and a positive pivot alone took that for information (the measurements are in `CramerRao.h`). The covariance form for a singular $Q$ because it inverts $J$ and never $Q$, and Bergman proves it for linear state evolution with any measurement; it is taken only where $Q$ has no inverse, so a positive definite $Q$ keeps the paper's form and its results. A noiseless block reached nonlinearly has no exact recursion in the sources read, only the limit of Tichavský et al., eq. (79) (issue #60).

**Rejected.** A Monte Carlo runner or report here, which belong to the analysis project [analysis-project]. The paper's Jacobian at the pair of states, where the library takes it at $f(x_k)$: the same on `Linear`, and agreeing to first order elsewhere, the order of the paper's own truncation. Terms that cancel to exact zeros, which no order of operations gives for every model.

**Where.** `Models/CramerRao.h`. The rest of a singular $Q$ (the paper's Section IV) is issue #60.

### innovation-cholesky

*An innovation covariance must be positive definite, and an update that finds one that is not returns an error unless its measurement repairs it.*

**Rule.** Every update factors its innovation covariance $S$ by Cholesky, takes the gain, NIS, and log-determinant from that factor, and returns `GaussianError::NotPositiveDefinite` when it fails, leaving the state as [update-outcomes] says. A factorization of the prior (a conditional's $\Sigma_{bb}$, the smoother's gain) keeps the pivoted LDLT, since a block known exactly makes it singular and $\Sigma_{ab}$ is zero where its pivot is; a conditional that also needs the density of its given values [conditional-evidence] factors $\Sigma_{bb}$ by Cholesky and returns the same error. A measurement may instead repair $S$ by a `Repair` type given to `observe()` [sensors], such as the ridge [covariance-repair]: a failed factorization is retried once on the repaired $S$, which the returned innovation holds. Only the covariance form repairs [gaussian-forms].

**Why.** A pivoted LDLT of $S$ hid a singular $S$: it divided by pivots that were only rounding, and gave a log-likelihood of $+\infty$ for a zero pivot and NaN for a negative one. An $S$ singular in exact arithmetic needs a noiseless measurement of something the prior knows exactly, which a small noise, a constrained space, or a projection avoids; one from valid inputs that is not positive definite is a failure to report. A filter of several components fails the whole step, so no failure reads as a gate's rejection. The caller cannot reach $S$, so the repair is the measurement's.

**Rejected.** A pivoted LDLT of $S$ as an option: Cholesky is no slower, and it needs a degenerate Gaussian's likelihood to be right. Factoring $S$ by axes with fallbacks, `cholesky(ridge())`: their root keeps no repaired matrix for the gain, posterior, and innovation to share. A repair held by value: a type is a trait every wrapper forwards. Repairing a caller's own matrices: the caller can, and a failure there is a mistake in the model. A degenerate Gaussian's density on its support: membership needs a tolerance, and densities of different rank can't be compared.

**Where.** `Models/Measurement.h`, `Models/Linearization.h`, `Models/FormSteps.h`, `Filters/RbUpdate.h`, `Spaces/Indexing.h`.

### likelihood-measurements

*A measurement may be known only by its likelihood, which the filters that weight points take, and a measurement's own likelihood wins over its noise.*

**Rule.** A measurement known only by its likelihood is `measurementModel(reads(...), logLikelihood(g))`, with `g(inSpace, x, z)` the log-likelihood of `z` at the state `x` [model-arguments], and no function, noise, or method; `simulate()` needs it to carry `sample(g)`, a draw of the observation at `x`. A model with a function draws through its function and noise, refuses `sample(g)`, and may carry `logLikelihood(g)`. The filters that weight points take either kind, and a model's own `logLikelihood(g)` weights them whatever its noise says; the Kalman-family filters require a function and a method. A likelihood in a Rao-Blackwellized filter reads only the gridded or sampled block. A model with neither additive noise nor `logLikelihood(g)` has no likelihood at a point, and where its function's value or Jacobian is not finite the likelihood is NaN.

**Why.** An error distribution that is neither a Gaussian nor a mixture, such as quantization convolved with Gaussian noise, enters a filter only through its likelihood, and a grid weights its cells exactly for any likelihood (Bucy and Senne 1971; Bergman 1999); a placeholder noise and method made users invent a Gaussian nothing used. A likelihood of the pinned block alone leaves the rest's conditional exact; one that reads the rest has no exact update. The likelihood wins in every filter, so one rule holds. A draw in the model keeps a simulation from drifting from the likelihood the filter weights by. Noise through the function gives a likelihood only where the model is affine in it, so a model needs additive noise or its own likelihood. A NaN says the model is undefined at the point; $-\infty$ would take a grid cell's weight for good.

**Rejected.** A `LikelihoodModel` concept beside the measurement model's: one shape of model, whose named arguments say what it has, serves both. Falling back to the Kalman update in a Rao-Blackwellized filter when a measurement with noise and `logLikelihood(g)` reads the rest: the same measurement would be weighted two ways in two filters.

**Where.** `Models/MeasurementModel.h`, `Models/Likelihood.h`, `Filters/RbUpdate.h`.

## Filters

### reduction-policies

*Filters reduce branches with a policy.*

**Rule.** A filter whose representation is poorer than an update's result reduces the branches with a policy: `Collapse` (moment-match them into one Gaussian, soft outlier rejection), `Select` (keep the most probable, hard rejection), `Keep` (retain every branch, for a mixture filter), and `Gate`, which passes those within a chi-squared threshold to another, each made by its factory in `reductions` [policy-factories]. A policy is given the branches, of an update or of one mode, as an rvalue, and may move their posteriors out. It returns the one component it keeps in a `std::optional`, standing for every branch it was given, or adds what it keeps to the filter's output by `out.add(logWeight, component)`, `logWeight` being the log-probability among the branches of those the component stands for; keeping none rejects. A filter of several components, modes, or points weights each kept one by its prior weight, its likelihood, and that log-weight; the evidence stays over every branch. `Gate` hands its inner policy the passing branches through their indices, weights unchanged. `ReductionPolicy<P, Update, State>` is the contract for an output of one component, `MixtureReductionPolicy` for a mixture filter's of several; `update()` requires its filter's, so `Keep` in a Kalman filter fails at the call, and a policy of the user's own meets it by its interface [user-extension-points].

**Why.** One update returns weighted branches [weighted-branches], and each filter keeps what its state can hold; a policy object lets every filter take the same policies. Adding to the output moves each kept posterior once, into the state, building nothing per component, and its weight makes a dropped branch impossible; the evidence describes the model before any policy.

**Rejected.** Grouping by mode labels inside the policy: the IMM updates each mode apart. A returned mixture, built and copied per component; `logPassingWeight()` and `forEachKept()`, hooks beside the result; a gate that gathered its survivors into a new update, allocating and copying.

**Where.** `Models/Reduction.h`, and the updates of `Filters/KalmanFilter.h`, `MixtureFilter.h`, `ImmFilter.h`, and `RbUpdate.h`.

### composed-features

*Optional features compose with the filter instead of mixing into it.*

**Rule.** A feature that intervenes in an update is a reduction policy: `reductions::gate(probability, inner)` or `reductions::gate(NisThreshold{t}, inner)` drops branches whose NIS exceeds the chi-squared quantile for the innovation's degrees of freedom, hands the survivors to the inner policy, and rejects the measurement when none survive. A feature that only observes lives outside the filter and reads the `FilterUpdate` that `update()` returns, as `NisMonitor` and the smoothing histories [smoothing] do. A gate and mixture noise compose: the gate tests each branch against its own innovation covariance with no outlier model, while mixture noise compares branches with each other.

**Why.** Policies and outside observers cost nothing when unused and need no extension mechanism. Policies take only the update, not the prior, since returning nothing already means "keep the prior".

**Rejected.** A mixin or plugin layer, which would fix the hook points and their order before the features are known; a run-time one is the type erasure [templated-measurements] rules out. A gate that caches its quantile: in the gate, which is usually built in the call, it saves nothing, and in a process-wide table it is shared mutable state in a header-only library; a threshold computed once is a `NisThreshold`. For a filter of several components, a monitor of the NIS of a branch drawn by its posterior probability, which stays chi-squared: the caller tests the dominant branch's NIS.

**Where.** `Models/Reduction.h`, `Models/Consistency.h`.

### mixture-filter

*The Gaussian mixture filter reduces per component and reweights by its likelihood.*

**Rule.** `MixtureFilter` updates each component, hands its branches to the policy, and gives each component the policy keeps the weight $w_i \, p(z \mid i)$ times its share among the branches [reduction-policies]; the weights are then normalized. With `Keep` and affine models it carries the exact posterior. A component the policy rejects is dropped; if every component is rejected, the measurement is rejected and the prior kept. Growth from `Keep` is controlled by the caller between steps [upkeep], not by the filter.

**Why.** Reducing per component keeps the policies usable unchanged: `Collapse` and `Select` keep the mixture's size, and a gate tests each component against its own innovation covariance. The right mixture reduction (truncation, merging by a cost, refitting) depends on the problem, so it stays outside the filter [composed-features].

**Rejected.** Keeping a gated-out component with its prior, which would leave a component the measurement contradicts with a weight it can't be given consistently.

**Where.** `Filters/MixtureFilter.h`.

### imm

*IMM keeps one Gaussian per mode in a hybrid, and switches models and measurements by mode axis.*

**Rule.** The IMM's state is a `Hybrid`: mode weights over a discrete mode space and one component per mode. Its `SwitchingModel` holds a model per value of a mode axis, or one shared (`ImmFilter{chain, byMode<Maneuver>(when<Cruise>(cruise), when<Turn>(turn)), prior}`), and its chain moves over the models' step [switching-models]. `propagate()` mixes each mode's Gaussian through the chain and propagates it by its mode's model; `update()` updates each mode, reduces with a policy that keeps one Gaussian (`Keep` doesn't compile), and reweights by $p(z \mid m)$, a rejected mode keeping its Gaussian at probability zero. Noise by mode axis, `additiveNoise(byMode<Axis>(...))` [by-mode], is the Markov outlier model: in any filter whose mode space has the axis, each mode updates by its value's Gaussian, weighted by the chain alone; with no mode space it is the memoryless mixture by the alternatives' weights; a mode space without the axis fails to compile. A `byMode` of measurements updates each mode by its value's, of one update type. Each mode's measurement takes a block given as `update(prior, measurement, given)` does [rb-point-mass], [rb-particle-filter].

**Why.** Every filter that tracks modes keeps one Gaussian per mode, and the mode space fixes the set, so a rejected mode keeps its place for the chain to restore. Selecting by mode axis keeps a two-model maneuver set at two models when a two-state sensor joins the mode, and lets the mode change a measurement's function, not only its noise, without index arithmetic. Naming the axis in the noise chooses once, where the sensor is modeled. Without a mode space it can mean only the memoryless model, so one measurement serves the robust filter and the IMM; a mode space lacking it is a mistake.

**Rejected.** A labeled `GaussianMixtureParams`, which would allow several components per mode. `update<Path>()`, naming the axis at each call: a forgotten axis was left to the chain. An error without a mode space, which splits one sensor model in two. The mode as an item of `reads()`, whose items are continuous blocks.

**Where.** `Filters/ImmFilter.h`, `Models/SwitchingModel.h`, `Models/NamedArguments.h`, `Distributions/Hybrid.h`.

### rb-point-mass

*The Rao-Blackwellized point-mass filter fixes one block at points and never moves them.*

**Rule.** `RbPointMassFilter`, the Rao-Blackwellized point-mass filter (Šmídl and Gašperin 2013; Duník et al. 2019) without its propagation between cells, represents $p(x) = \sum_c P(c) \, \delta(x_p - p_c) \, \mathcal{N}(x_r; \mu_c, \Sigma_c)$: a block named by a tag path sits at fixed points, and the rest is a Kalman filter per point. The process model covers the rest only. A cell may have a covariance about its center (no source), an independent uncertain input to each update. With `SharedCovariance` (the default), one transform at the most probable cell serves every cell, exact when the rest is affine with the same Jacobian in every cell; `PerPointCovariance` makes each cell its own filter. Under a `SwitchingModel` each cell holds a `HybridGaussian` and is an IMM filter given its center (no source; a composition [published-algorithms-only]), with `PerPointCovariance`, the cells run in order. `PointMassFilter`, the Bayesian grid filter, is the same filter with nothing left Gaussian: an update multiplies each cell's probability by its likelihood, and `propagate()` changes nothing.

**Why.** The use is a coarse position with a linear remainder, over thousands to tens of thousands of cells. With the points fixed, the cell weights are exact for any measurement nonlinear in the fixed block, and the shared covariance makes the linear case cost little more than evaluating the measurement once per cell. Motion belongs in the Gaussian part, or in the particles [rb-particle-filter]. A grid filter is then exactly this filter with an empty rest, so a second filter would only duplicate it.

**Rejected.** Moving probability between cells by a transition kernel, as the published point-mass filters propagate (roadmap, Deferred): it costs a convolution over the whole grid every step, smears the density by the cell spacing, and revives the cells that pruning removed. Refining only the cells near the probability mass, which needs a covariance per cell [rao-blackwellized-core]. Correlating successive innovations through the untracked offset from a cell's center, left as an approximation.

**Where.** `Filters/RbPointMassFilter.h`, `Distributions/GridGaussian.h`.

### rb-particle-filter

*The Rao-Blackwellized particle filter propagates each particle with its Gaussian and conditions on the draw.*

**Rule.** `RbParticleFilter`'s state is a particle set over a block named by a tag path with a Gaussian over the rest per particle [rao-blackwellized-core]. `propagate()` transforms each particle's Gaussian over the rest through the whole process model, with the particle as a known input, draws the particle's new value from the propagated marginal of the block, and conditions the rest on the draw. The draws are taken first. `update()` is the update given every point [rao-blackwellized-core] and reweights as the particle filter does; a rejected particle keeps its Gaussian with weight zero. Resampling copies each particle's Gaussian by its ancestor. Under a `SwitchingModel` each particle holds a `HybridGaussian`: `propagate()` mixes the modes, draws the particle from the mixture of the modes' propagations, and conditions every mode on the draw, weighting it by the draw's density; `update()` is `ImmRecursion`'s given a block [imm], with the particles run in order.

**Why.** Drawing the block from its propagated marginal and conditioning the rest on the draw is the marginalized particle filter's time update (Schön, Gustafsson, and Nordlund 2005), the "measurement" of the rest by the block's motion, which is how a velocity is learned from positions. One transform of the whole state lets any process model and method serve, with the model written once as for the other filters. Passing the particle as a known input keeps a zero-variance direction out of the transform, which `Unscented` couldn't factor. A hybrid particle drawn from its propagated mixture keeps its weight, and what the draw says of the mode goes into the mode probabilities.

**Rejected.** The linear sub-models $f_p$, $A_p$, $f_r$, $A_r$ of the paper, written by the caller. A pseudo-density for a mode whose block covariance is singular, which compares densities of different dimensions; that propagation fails.

**Where.** `Filters/RbParticleFilter.h`, `Distributions/ParticleGaussian.h`.

### smoothing

*Smoothing is a backward pass over a record the caller keeps of the forward pass.*

**Rule.** A smoother is an observer [composed-features]. The caller records the forward pass in a history outside the filter, which owns its buffers with an allocator [allocation], and a backward pass over it gives the smoothed estimates. The one addition to the filters is `propagateJoint()`: the step's starting Gaussian, its propagation, and their cross-covariance. A history keeps every step, or the newest $L$ with `Lag{L}`, as a list that recycles its nodes. The backward step is Rauch-Tung-Striebel in the tangent space, applied by each family as its state allows: the IMM by Nadarajah (2009, §8.2.1) with Barber's (2006) expectation correction, the mixture filter by Rahmathullah, Svensson, and Svensson (2014) over its `MixtureLineage`, and the particle filter by ancestor tracing (Kitagawa 1996), told by `ParticleSet::resampleCount()` when ancestors are new, or by backward simulation (Godsill et al. 2004) given the caller's transition density; a Gaussian record also by two filters, an `InfoFilter` run backward, and by iteration [linearization-reference].

**Why.** Every smoother needs the same two things from the filter, the posterior and the propagated joint at each step. A history inside the filter would fix a window and a storage policy before the use is known and make every filter pay for smoothing it may not do. The joint holds the cross-covariance, not a Jacobian, because the sigma-point methods produce it and the per-mode and per-component steps consume it. The joint carries its starting Gaussian because `filter.state()` after the propagation is the moved state. A list never moves a recorded step, asks a pool for one node of known size per step, and makes a full fixed-lag window allocate nothing. Only the mixture sees every merge, split, and removal, so it keeps the lineage.

**Rejected.** The two-filter IMM smoother (Helmick, Blair, and Hoffman 1995): it needs backward-time dynamics the process models don't have. Smoothing each mixture component against the next step's collapsed moments: it has no source and mixes every component's evidence. A flag the caller passes to the particle history: it can be forgotten without a sign. A growing vector for the history.

**Where.** `Smoothers/`, whose headers state where each smoother departs from its source.

### filters-and-recursions

*A filter holds a state and runs a recursion, and the mixture filter is generic in its component.*

**Rule.** A recursion is a filter without its state: the model, the method, and any scratch, acting in place on a state passed in. `KalmanRecursion` acts on one component, `ImmRecursion` on a `Hybrid`, and a component names its recursion. The filters hold a state and a recursion each: `KalmanFilter<Component, Model, Method, Recursion, Upkeep>`, and `MixtureFilter` and `ImmFilter` with an `Allocator` before the `Recursion`, the propagation method in the type and deduced from the constructor, so `propagate()` is as short as the process model it drives. The recursion is the last parameter but the upkeep, the component's unless given one, and `Filter{recursion, state}` deduces it from any type meeting the public `Recursion` concept, so a step of the user's own runs over one state or over each component of a mixture [user-extension-points]. A `MixtureFilter` over hybrids is a mixture of IMM filters, each component mixed, propagated, and updated as an IMM is (the Gaussian sum filter of Alspach and Sorenson with mode-matched components, as Pasha, Vo, Tuan, and Ma 2009 carry each target). A recursion that writes scratch is not reentrant, so a mixture of hybrids under a policy other than `Sequential` doesn't compile. The rule is for the filters whose state is a component: the particle filter has no recursion, since the record its steps keep belongs to its particles and follows them through a resampling [particle-steps].

**Why.** The mixture filter's per-component work was the Kalman step written inline, so a mixture of IMMs would have needed the IMM written inline too, and every form after it again. With the step an object, each structure composes with each atom's step once. A recursion, rather than a bank of filters, because the model, the method, and the scratch are one per filter, and the state belongs to the mixture. An object, rather than free functions, because the IMM's scratch is owned and reused [allocation].

**Rejected.** `GaussianMixtureFilter` as an alias: MSVC (19.50) silently mis-deduces through an alias whose parameters sit inside a nested template argument, so it is a derived class with its own deduction guides (style.md, Types).

**Where.** `Filters/Recursion.h`, `Filters/KalmanFilter.h`, `Filters/MixtureFilter.h`, `Filters/ImmFilter.h`; `tests/user_recursion.h`.

### autonomous-multiple-model

*The autonomous multiple model estimator is the IMM on the identity chain, and a floor on the mode probabilities is upkeep.*

**Rule.** `AmmFilter` derives from `ImmFilter` and adds only a constructor that builds the identity chain on the state's modes. The IMM's propagation skips mixing when its chain is exactly the identity. `upkeep::floorModes(probability)` is an upkeep action [upkeep] that raises every mode below the floor to it and shares the rest in proportion, flooring again any mode the sharing takes below it. It floors a hybrid's modes, a `CategoricalParams`'s values, and the modes of each component of a mixture of hybrids, which it checks all before changing any.

**Why.** The estimator of Magill (1965), as Athans et al. (1977) §V restate it, is the IMM with $\Pi = I$, so a separate filter would repeat the IMM's steps, scratch, and results. A derived class gives the algorithm its name, supplies the argument that makes it the AMM so that the chain can't be written wrong, and deduces on every compiler [filters-and-recursions]. The floor is Athans et al. §V-F: under Bayes' rule a probability of zero never returns, and a tiny one takes as much evidence to return as it took to fall. The paper doesn't say how the sum is kept at one; proportional sharing keeps every mode at the floor and the others' ratios unchanged. It is upkeep because it changes the distribution on purpose, at a moment the caller chooses, and serves the IMM too. A hidden Markov filter whose chain has an identity block, and a mixture of AMM filters, lose a mode the same way, and an overload, unlike a loop the caller writes, is a value a filter or a trigger can hold.

**Rejected.** An alias or a factory function for the AMM. A floor as a filter option.

**Where.** `Filters/AmmFilter.h`, `Distributions/Upkeep.h`.

### state-access

*Every filter has a mutable `state()` to change its state in place and `setState()` to replace it.*

**Rule.** Every filter has three members for its state: `state() const` reads it; a mutable `state()` hands it out to be changed where it is between steps, by upkeep [upkeep] or by the caller, as when inflating a covariance after a gap in the measurements; and `setState(state)` replaces it. Through the mutable `state()` the state must keep its space and its allocator, and a state that must not be empty must stay so. `setState()` takes any state the constructor would: it makes the constructor's checks again, and the filter's scratch follows the new state's allocator and capacity.

**Why.** The filters differed only by history: the ones whose states take upkeep had a mutable `state()` and no `setState()`, the Kalman and hidden Markov filters the reverse, and the IMM gained both when `floorModes()` arrived. No filter needs to differ. A change in place is what upkeep is, and without it a Kalman filter's user copies the state out and back to edit it. A replacement can bring a space, an allocator, or a capacity other than the one the filter's scratch was made for, and only the filter can make its scratch again; an assignment through `state()` cannot.

**Rejected.** A mutable `state()` alone, with replacement by assignment: the constructor's checks are skipped, and under an allocator that propagates on assignment the scratch stays on the old one. `setState()` alone: resampling a particle set would copy it out and back.

**Where.** Every header of `Filters/` that defines a filter; `tests/Filters/`, `tests/allocation_mixtures.cpp`, `tests/allocation_particles.cpp`.

### update-outcomes

*Every filter's update reports one of four outcomes in one shape, and no filter copies its state to undo one.*

**Rule.** Every filter's `update()` returns a `std::expected` of a result with `bool accepted` and `logLikelihood()`, the observation's log-likelihood under the prior. The update *conditions* the state, on every part or on those its policy passed: `accepted`. Its policy *rejects* every part, or the model gives the observation *no density* under any part of nonzero weight: not `accepted`, the state as it was, and `logLikelihood()` finite over every part or $-\infty$. Or the number *cannot be computed*: a `NumericError` [innovation-cholesky], the state valid; a likelihood over particles, cells, or discrete values that is NaN or $+\infty$ is `NonFinite`. An update decides each part from quantities sized by the measurement before it writes that part (a `Gate` on the NIS, in every form [gaussian-forms]) and writes the weights last, so a rejection copies nothing; after an error, parts updated in place stay updated, with the weights as they were. A recursion whose update is not `accepted` has not written its state [filters-and-recursions]. `NisMonitor` counts rejected updates.

**Why.** A run's score is the sum of `logLikelihood()`. A rejected update still predicted the observation, so its log-likelihood is its score; skipping it would make the tightest gate the best model. A copy to undo a failure would cost as much as the update, on every update. A NIS test that skips rejections hides a diverged filter behind its gate, and is low even for a consistent one.

**Rejected.** An impossible observation as an error: it is the model's verdict on the data, not a failure to compute it, as a NaN or $+\infty$ likelihood is. A NaN likelihood at one part read as $-\infty$, so that a measurement undefined at some cells or particles still updates the others: a grid would remove those cells for good when only the model, not the state, is undefined there, and a likelihood measurement [likelihood-measurements] already lets the user return $-\infty$ where they decide the state can't be. Rolling back a failed update of several parts: it needs a copy, or a second pass that keeps each part's gain. A `logLikelihood` field on some results: generic code needs one spelling. Undefined weights as a precondition: a caller's matrix that does not factorize is an error, and so are its weights. A `std::variant` or a class in place of one enumeration with two names: a comparison with an enumerator would not compile.

**Where.** `Core/NumericError.h`, `Filters/Recursion.h`, each filter's `update()`, the acceptors in `Models/FormSteps.h` and `Models/Reduction.h`; `tests/Filters/update_outcomes.cpp`.

## Project

### layered-headers

*Headers are grouped in layered directories, under one namespace, with checks for tests apart.*

**Rule.** The headers live in layered directories under `include/EmrysFilter/`, each a layer that includes only from itself and the layers before it: `Core/`, `Spaces/`, `Distributions/`, `Models/`, `Filters/`, and `Smoothers/`. Each has an umbrella header beside it, and `EmrysFilter.h` includes every umbrella header. A header includes another as `<EmrysFilter/Spaces/Space.h>`, never by a relative path, and `tools/check_layers.py` fails on an include from a later layer. Within a directory, a parameters type and its view may include each other. `tests/` mirrors the directories. The library keeps one namespace, `Emrys`, but for checks a test runs, such as `checkGroup()`: they live in `Checks/`, after the layers and in no umbrella header, in `Emrys::checks`, so no program gets one unasked, and for features whose review is not done, which live in `Emrys::experimental` [experimental-features]. The headers stay the primary interface; a C++23 module, if one comes, is an addition beside them.

**Why.** A flat directory of every header no longer told a reader where to look or what depends on what, and directories make a violation of the layering visible in an include path. Eigen is one namespace with module directories, which is the shape to follow, and the umbrella headers map onto partitions of a module if one is added. The smoothers are a layer after the filters because each history reads its filter's joints and no filter reads a history; in one header among the filters, a Kalman smoother included every filter.

**Rejected.** Nested namespaces: the space customization points (`plus()`, `minus()`, the `has...<>` traits) are found by lookup from every layer, and users' spaces live in users' namespaces, so a `Filters` namespace calling a `Spaces` function would need qualified calls throughout, and qualified names in deduction guides would not help MSVC's fragile deduction through aliases. A module in place of the headers: a template-heavy build spends its time instantiating and generating code, which a module doesn't share between translation units, so precompiled headers and explicit instantiation serve the slow builds better, and the embedded toolchains [embedded-builds] are the furthest from modules.

**Where.** `tools/check_layers.py`.

### experimental-features

*A feature whose review is not done lives in `Emrys::experimental`, built and tested with the rest, in no umbrella header and under no stability promise, and leaves it by a rename.*

**Rule.** A feature is implemented as soon as it can be, so that the API is shaped by every feature planned before 1.0, and is reviewed afterward. Until its review is done, the names it adds live in `Emrys::experimental`. Its headers sit in the layer their includes put them in [layered-headers], and no umbrella header includes them: a program includes each by its path. Its code meets every rule the rest of the library meets, and the tests, CI, coverage, and static analysis cover it as they cover the rest. No name outside `Emrys::experimental` depends on one inside it. A change the feature needs in an existing name, such as a concept that admits a new kind of model or scalar, lands in `Emrys`, since that change is what implementing early is meant to test, and that name's documentation calls the capability experimental until the feature's review is done.

A feature's review is done when its area's design review in `docs/guide/` has no open question about it and its algorithm has been checked against its source [published-algorithms-only]. It then leaves `experimental` by a rename into `Emrys` and an include in its layer's umbrella header, with no alias left behind, and the CHANGELOG says what to write instead. A name in `Emrys::experimental` may change or be removed in any release, before 1.0 or after, and the CHANGELOG records each change as it does for any other name. The reference lists the experimental names in a group of their own, and each one's documentation says it is experimental.

**Why.** An API shaped by some of the planned features can have to break to admit the rest, and the cheapest time to find that out is before 1.0; but implementing every feature early leaves more code than can be reviewed by the launch. The namespace lets a release promise only what has been reviewed while all the code shares one history and one CI, so the API on `dev` is the one tested against every feature. A program that calls an experimental name writes `experimental::` and includes its header by path, so no program depends on unreviewed code without saying so, and the rename shows the move where the name is used. The objection to nested namespaces [layered-headers] does not apply: code in `Emrys::experimental` finds the names of `Emrys` by ordinary lookup, and nothing outside it calls into it. Leaving the umbrella headers spares programs that don't use a feature its compile cost.

**Rejected.** A review branch from which features move to `dev` as each passes its review: `dev` would hold an API tested against only the features that had moved, each feature would carry the API changes it forced and the conflicts in shared headers, in any order, onto a history that moves only by fast-forward, and CI would cover only one of the two trees. A configuration macro that enables the features: it would not survive a move to a module [allocation], and a call would not show whether it is reviewed. A mark in the documentation only: nothing in a program's code would show that it depends on unreviewed code. An `Experimental/` directory: the features span every layer, and leaving it would move the file and change every include of it.

**Where.** `Emrys::experimental` in the headers, beside `Emrys::checks` [layered-headers].

### analysis-project

*Analysis tools live in one separate project; the libraries keep the numerics.*

**Rule.** The tools for analyzing data, identifying models, building filters and trackers from them, and verifying accuracy and consistency live in one analysis project that depends on this library and the tracker. Each library keeps the numerics a tool needs that are a pure function of its types: header-only, no I/O, allocating nothing the library doesn't already allocate (innovation statistics, NEES and NIS, log-likelihoods, `simulate()`, the Cramér-Rao bound). Everything with I/O, dependencies, or a run-time configuration surface is the analysis project's: readers for recorded data, noise identification (Allan variance, $Q$ and $R$ from data), a factory from parameters and configuration to a filter, Monte Carlo runners, reports, plots, and a finite-difference check of a model's Jacobians. Any Python lives there, never in the libraries. Execution speed is benchmarked here [benchmarks].

**Why.** The numerics are what the test suites and a coding agent's fastest loop consume, so they must not sit behind a second repository. The pipeline from data to model to estimator to verification is one pipeline, and tools split by library would cut across every stage. File formats, plotting, and Python would blur what the library is and load its CI. Each additional analysis project would add version coupling along a chain where every API change already ripples.

**Rejected.** An analysis project per library. A project of its own for identification from data, until an audience that never touches a filter appears.

### benchmarks

*Speed is benchmarked in this repository against hand-rolled Eigen.*

**Rule.** Benchmarks live in `benchmarks/` here. Each implements one problem twice, with EmrysFilter and from scratch in plain Eigen as a careful user would write it, each with an automatic and an analytic Jacobian: a 2×2 design that separates the library's overhead from the cost of differentiation. The hand code uses fixed sizes, Eigen's lazy products, and the library's update form and factorization. It is the fastest implementation of the algorithm that we know how to write, as Clang compiles it, and is kept so: when the library measures faster, the hand code is at fault and is rewritten before the numbers are published. It is not tuned for each compiler, and the results say where another compiler makes slower code of it than of the library. Each pair must agree in state and covariance, and pass an NEES check, before any timing counts. Reproducible measures (Callgrind instruction counts, heap allocations per step, `.text` size, and stack use on Cortex-M) show a regression to look into, and a change is judged by [no-unneeded-work]; wall-clock time is reported as a ratio to the hand code, for users to run on their own hardware. Where another library runs the same problem, it is one more implementation, written as its users write it, under the same agreement and NEES checks, and a reference beside the hand code rather than in its place. Where its estimate does not agree with EmrysFilter's, the pair is timed all the same and its numbers are marked, once a test shows the difference to be the other library's: EmrysFilter's side stays with the estimate on which the implementations that agree do, or the other library's filter fails a check that does not involve EmrysFilter. The results name the cause and give the size of the difference beside the marked numbers. A difference that is EmrysFilter's is a bug, fixed before anything is timed. A branch that adds or changes a design whose cost a benchmark backs, such as a space's representation, a form, or a step's arithmetic, runs that benchmark against its hand code before it lands on `next`, and its handoff gives the result; a design with no benchmark yet gets one first, if benchmarks.md has a claim it touches.

**Why.** A library's claim to efficiency is credible only against the code its users would otherwise write; a one-sided benchmark is a strawman. With the hand code kept the faster of the two, a ratio is the price of the library and nothing else; a ratio below 1 would measure how carelessly the reference was written. Instruction and allocation counts are deterministic; ratios carry across machines better than nanoseconds. Another library's pair is marked rather than left out because a reader comes for the number at the precision they run that library in, and TinyEKF and OpenCV's `cv::KalmanFilter` run in `float` unless told otherwise; leaving the pair out hid both the time and the loss of accuracy that it buys. A design is measured before it lands because a cost found after it reaches `dev` is a redesign of public work: the Lie group spaces reached `dev` with every difference in the local frame, and the invariant EKF's benchmark, run afterwards, found its step paying adjoint products that the hand code, which keeps its covariance in the parent frame, does not ([lie-groups]).

**Where.** `benchmarks/`; [benchmarks.md](benchmarks.md) is the plan, and the rule that a test checks the implementation while a benchmark backs a claim; AGENTS.md's "Before starting work" for the measurement before `next`.

### no-unneeded-work

*The run-time machinery does no work its result does not need, and does at compile time what it can.*

**Rule.** A step does no run-time work its result does not need: no zero-fill of a matrix about to be written in full, no copy where a view or a move serves, and no dynamic size or run-time index where the size or index is known at compile time. Each is removed where it starts, in the type or accessor every caller uses, whether or not a benchmark shows it. A fact known at compile time is used there, even at a cost in compile time ([speed-before-build-time]), and a function is `constexpr` wherever it can be. The rule binds the internal machinery most strongly. The public API may change for speed too, but the bar is higher: the change must save a large share of a step, which a named property in the literature explains, and the call must stay natural to write and to read. Inside, the code stays reviewable, and a removal that makes the internal API hard to read is weighed against what it saves. A loop is unrolled at compile time when its variable is an argument to something `constexpr` or `consteval`, such as a fixed block size or an index into a tuple; otherwise unrolling trades code size for time and has no default. A benchmark count that falls is not by itself a reason for a change, and one that moves against expectation is a clue to work the rule missed.

**Why.** The benchmarks cover a few cases of many, and a change tuned to one is often worse for another, while a principle holds in every case. The 0.3.0 rerun (#119) followed changes driven by instruction counts (#42, #113, #132): it found many cases faster, but the attitude EKF's time against its hand code rose to 1.62 and 1.71 while its instructions fell, and the Cortex-M4F step at 2D with 4 anchors in Release rose from 3,242 to 5,328 cycles. Unrolling is singled out because it trades space for time, and on a microcontroller space is the budget, except where the loop's index must be a compile-time value. `triangularize()` takes each column's blocks at fixed sizes set by the column's index, so it unrolls at every fixed size.

**Where.** `include/EmrysFilter/`; #58 for compile-time computation; [benchmarks] for the measures that find what the rule missed.

### speed-before-build-time

*No change to the headers trades a filter's speed for compile time.*

**Rule.** A change made to shorten the build, of the tests, of CI, or of a user's program, must leave the benchmarks' instruction counts where they were at every size; one that raises them is not made, however much build time it saves. A change to the headers for compile time is measured by the benchmark runners' counts as well as by compile time, before it lands. Build time is found in the build: in how the tests are split into translation units, in what they instantiate, and in how CI runs them.

**Why.** A user's filter runs on every step for the life of their product, and the small fixed sizes where a template's sizes matter most are the embedded ones, where the step's time is the budget. Compile time is paid by the developer, once per build. `9db4414` moved `triangularize()` onto one map of dynamic size to share its instantiations, which took 9 of 50 seconds from a test file and made the square-root EKF's step at 2D with 4 anchors 43% more instructions and 16 to 37% more time; `ab1b0b9` reverted it.

**Rejected.** A size above which a template is shared through a dynamic-size view: the test files instantiate the small sizes almost only, so it saves no build time, and it still costs a step at the sizes where sharing begins.

**Where.** [benchmarks.md](benchmarks.md) for how the counts are taken.

### coverage

*Full coverage is instantiation, region, and axis coverage, measured per instantiation.*

**Rule.** Coverage is measured with Clang's source-based coverage per instantiation, restricted to the library's headers, and "full" means three things: every public entity is instantiated by the tests (checked against the Doxygen entity list); every region executes in at least one instantiation; and each generic component is instantiated across its axes (plain and manifold spaces, fixed and dynamic sizes, `float`, `double`, and an autodiff scalar, default and custom allocators), a checklist enforced by typed test suites. Each claimed compile-time error has a negative compile test, counted separately. A region inside a macro's expansion is not counted: it is almost always the failure path of an assertion, which correct code never takes. Nor is code the compiler evaluates and never runs: a function only evaluated at compile time is `consteval`, which the entity check leaves out, and a `constexpr` variable's initializer is left out. A branch no input reaches is not kept: one that guards an invariant becomes an assertion, one that a compile-time value rules out `if constexpr`.

**Why.** Line coverage misleads in a template library: a line counts if any instantiation runs it, so a branch exercised only for `Linear<3>` counts for a quaternion, and a template nothing instantiates produces no code and is invisible rather than zero. Instantiation coverage is also what makes the no-exceptions build [embedded-builds] evidence, since a compiler vouches only for what it instantiates.

**Where.** `tools/coverage.py` runs the tests of a `clang-coverage` build and reports regions, branch outcomes, lines, functions, and instantiations run, by layer; given the Doxygen XML, it checks the public functions against the instantiations. Regions merge across programs by where they start, as the assertion override's ends some elsewhere. A claimed compile error is a static_assert with a message or a deleted function; its negative compile test is a case in `tests/<Layer>/compile_errors.cpp`, run by the compile-errors workflows [check-stages] and counted by the report, and `tools/check_compile_errors.py` checks that each claim has one or a reason no misuse reaches it. CI's `coverage` job runs the tests and the report, and the `layers` job the check. The axis checklist is not built yet (roadmap, Verification).

### reference-values

*A test's expected values are computed independently, ahead of time, by a script kept beside the tests, and written into the test.*

**Rule.** An expected value in a test is a closed form written in the test, the result of an independent implementation in the test itself (the filters' recursions in plain Eigen), or a literal computed by a script in `tools/` that the test's comment names. Such a script computes in exact or arbitrary-precision arithmetic: Python's `fractions` and `decimal`, or mpmath, by a method other than the code's where one exists. A reference computed by the code's own method checks its rounding, not its method, and the test says so. A double-precision library, NumPy or SciPy, may cross-check but sets no tolerance tighter than its own accuracy. No test runs Python. A script's packages are pinned in `tools/requirements-references.txt` and installed into a virtual environment, `.venv` at the checkout's root, which git ignores.

**Why.** A test runs wherever the library builds, under QEMU for the Cortex-M and through the vcpkg and Conan packages among them, and must give the same verdict on each, which a literal does and a package installed at test time need not. The script beside it lets anyone recompute and review the literal. A reference by another method is what catches a wrong method: the incomplete gamma function's references at large shapes are a quadrature, not the asymptotic expansion that the code evaluates.

**Rejected.** Python packages at test time, in a virtual environment the tests build: every test platform would need Python and a network, and a package update could change a verdict. SciPy or NumPy as the standard: they compute in double, and SciPy's incomplete gamma takes the library's expansion. FilterPy for the filters: another double-precision implementation, unreleased since 2018, where the recursion in plain Eigen in each test is more independent.

**Where.** The scripts in `tools/`, named for the tests they serve, as `chi_squared_reference.py` for `tests/Core/chi_squared.cpp`; `tools/requirements-references.txt`; `.venv` in `.gitignore`.

### check-stages

*Checks run in stages chosen by what each can catch, and the diff decides which a change needs.*

**Rule.** A change passes checks at three stages: `land` (onto `next`), `pr` (`next` to `dev`), and `ci` (before a release). A check's stage is set by what it alone can catch: Clang and the checks that take seconds at `land`; the other compiler families, the negative compile tests, the sanitizers, Doxygen, coverage, and Release builds at `pr`, run by CI on the pull request and not locally first; the builds only CI runs (no exceptions, libc++, arm64, macOS, Cortex-M) and the static analysis [static-analysis] at `ci`. A check moves to an earlier stage when the change touches what only it tests, as a deduction guide does MSVC, a claimed compile error Clang's negative compile tests, or a `throw` the build without exceptions, and a check is skipped when the change touches nothing it tests. `tools/required_checks.py` holds the rules and reads the diff, here and in CI on each pull request to `dev`. The pull request's run ends in the check `CI passed`, and a ruleset on `dev` takes a push only of a commit with that check passed, so the fast-forward to `dev` needs no second run. The `ci` stage is a run dispatched with `all`, which ends in the check `Release CI passed`, and a ruleset on `main` requires that check, so a release is a commit that passed every job. The negative compile tests run once per compiler, by the `clang-`, `gcc-`, and `msvc-compile-errors` workflows in those builds, and in no sanitizer or coverage build, which cannot change a compile's result.

**Why.** Measured in a Clang Debug build on 2026-11-02, compiling the test translation units takes about 1,300 CPU-seconds and the 182 negative compile cases 416 more, while the other tests run in under 40; one test at a time, the per-test processes alone made a run 51 s, and eight at a time 12.7 s. The cost is compiles times configurations, so the stages ration configurations, and the compiles are skipped where an earlier result still holds; a header change rebuilds every case.

**Rejected.** Levels by run time, which saves almost nothing when running is a few percent of the cost. Rules in prose, which were applied from memory and let the negative tests go unrun on GCC and MSVC through six new claims. CI by hand alone, as until 2026-11-17, which let a required job go unrun. Running only the tests of the translation units that were rebuilt: the run is seconds, and the build already skips the rest. The negative tests in every build, as until 2026-11-12, which made `land` pay for them on each header change. The `pr` checks run locally before the pull request, as until 2026-12-08, which repeated CI's jobs one after another on the one machine, at several times CI's wall time, and held up the `land` checks meanwhile. The `pr` jobs again on each push to `dev`, as from 2026-11-26 until 2026-12-09, which ran the pull request's jobs a second time on the same commit, to show the result in the README's badge.

**Where.** `tools/required_checks.py`, `.github/workflows/ci.yml`, `.github/workflows/dev.yml`, the rulesets on `dev` and `main` (Settings, Rules), `tests/compile_errors.cmake`, `CMakePresets.json`, and AGENTS.md's "Build and test".

### static-analysis

*clang-tidy analyzes the headers through every test, example, and benchmark, before each release.*

**Rule.** clang-tidy runs the checks in `.clang-tidy`: the `bugprone`, `cert`, `clang-analyzer` (Clang's static analyzer), `misc`, `performance`, and `portability` families, less the checks that report what the library does on purpose, each listed there with its reason, and a few single checks (members left uninitialized, `[[nodiscard]]`, duplicate includes). A header is analyzed through the translation units that include it, so a template is analyzed in each instantiation the tests make [coverage], and findings are reported in the headers, tests, examples, and benchmarks, not in Eigen or GoogleTest. Every finding is fixed, or, where the code means it, suppressed at its line with `NOLINTNEXTLINE(check)` and the reason. It runs at `ci`, before a release, and at `pr` when `.clang-tidy` or its runner changes [check-stages].

**Why.** It finds what the compilers' warnings don't: a member left uninitialized, a read after a move, a reference that can dangle, a dead store. Its first run found two public result types whose `component` was uninitialized when default-constructed. The OpenSSF Best Practices badge requires a static analysis tool run before each release. A run costs about as much as compiling the tests, 70 minutes three units at a time (117 units, measured 2026-11-16), so it waits with the CI builds.

**Rejected.** cppcheck, whose parser lags C++20 and C++23 and Eigen's templates. CodeQL, whose C++ queries look for untrusted input, which the library does not read, and whose front end is untried here on C++23 and Eigen 5. Analyzing one unit that includes every header, which takes 30 s but sees no template instantiated. Running at `land` or `pr`, which would add an hour to every change.

**Where.** `.clang-tidy`, `tools/clang_tidy.py`, CI's `clang-tidy` job, and `tools/required_checks.py`.

### splitting-hooks

*A component is split by its nonlinearity as the binomial Gaussian mixture filter splits it, from pieces that serve other uses too.*

**Rule.** The library splits a Gaussian mixture's components before a scalar measurement's update as the binomial Gaussian mixture filter of Raitoharju, Ali-Löytty, and Piché (2015) does. `upkeep::splitByNonlinearity(model, nonlinearityLimit, componentLimit)` is an upkeep action [upkeep] that holds the measurement model. It splits each component whose nonlinearity $\operatorname{tr}(PHPH)/R$ (eq. 41) is at least the limit into at most $\max(1, \lfloor w M \rfloor)$ components, for its weight $w$ and the component limit $M$ (Algorithm 3). The filter's step is that action, then the mixture filter's update with the same model. The action is built from public functions, each usable alone:

- `chooseSplit(gaussian, model, nonlinearityLimit, componentLimit)` returns a `SplitChoice`: the root $A = L V$ of the covariance, with $V$ the eigenvectors of $L^T H L / \sqrt{R}$, a count per column of $A$, and the nonlinearity. It returns `GaussianError::NotPositiveDefinite` when the covariance has no Cholesky factor.
- `splitCounts(curvatures, nonlinearityLimit, componentLimit)` gives the counts of Algorithm 1 for those eigenvalues.
- `splitAlongRoot(parent, root, counts, split)` is the children of eqs. 20–22 as a range computed as it is read, for `MixtureParams::split()`. They lie at $\mu \boxplus A s$ with covariance $A \, \mathrm{diag}(1/m_i) A^T$, and their offsets and weights come per column from a `UnivariateSplit`, the binomial one, `splits::binomial()`, unless the caller gives one of its own.
- `hessians(sigmaPointDifferences(), f, ...)` differences the function along the columns of the Cholesky factor of the inputs' covariance (eq. 47, from Raitoharju and Ali-Löytty 2012), in $n^2 + n + 1$ evaluations, and is the action's source of the Hessian unless `hessiansAtMean()` or `finiteDifferences()` is given.

The model is a measurement model of one coordinate with additive noise of one Gaussian, and any other is refused at compile time. A measurement of more coordinates is given as a model per coordinate, whitened first when its noise is correlated (§4.2). The reduction Algorithm 3 follows the split with, Runnalls' merge, is a separate action, `mergeToSize()` or `mergeBelow()` [upkeep]. Where the paper is ambiguous, the library reads it this way: Algorithm 3, line 11 tests $\operatorname{tr}(\hat Q \hat Q)$ without the $\gamma^4$ that §4.1 divides it by, and the action tests eq. 41; Algorithm 1 sorts the eigenvalues by absolute value without saying in which order, and only the ascending order passes the budget a small eigenvalue leaves on to the larger ones, as the treatment of zero eigenvalues first in lines 11–14 implies.

The library also keeps the hooks that a split chosen another way needs, a problem still open (research.md item 6). `withSecondDifferences(x)` marks an input as `withCross()` does, and the result, an `OutputWithSecondDifferences`, is the root form with $\tfrac12 (e_{+j} + e_{-j}) - e_0$ per column $j$ of the input's root, from the deviations about the mean. A method declares the layout it needs, a center and a symmetric pair on each axis: every `UnscentedRule` has it, and a `PointSet` declares it by a static `axisPairs(n, j)` returning the indices of the center and the pair (`AxisPairedPointSet`), which `GaussHermite` of an odd order of 3 or more does with its outermost pair. `Cubature`, `SphericalSimplex`, `Linearized`, and a set that declares nothing are refused at compile time, and so is the mark inside `linearizedAbout()`, whose reference replaces the spread the differences are taken across. Under a model's `affine()` the factored transform gives them along the columns its points spread over, and zero along a declared affine coordinate, which is affine by the declaration. There the result is an `OutputWithMixedSecondDifferences`, which also keeps the mixed block, `mixedSecondDifferences()`: $\tfrac12 (h_{+j} - h_{-j})$ of the Jacobians $h$ in the affine coordinates that the factored transform evaluates at each point, a block per output coordinate with a row per column of the input's root and a column per affine coordinate, zero in a column whose Jacobian the model shares. It is $c \, S_j^T \partial^2 f_k / \partial x \, \partial x_a$, the coupling that the second differences, zero along $x_a$, leave out. No second mark asks for it, and on a transform without `affine()` it is refused at compile time. An additive noise leaves both unchanged.

`hessians(f, args...)` takes the function and inputs `transform()` takes, with no method and no mark, and returns a `SecondOrderExpansion` at the inputs' means: the value, the Jacobian, and a Hessian per output difference coordinate, each in the joint differences of the uncertain inputs in the order given, with a sure input held fixed and the additive noise left out. The source of the Hessians is never chosen in place of another: a function whose model is given `writesHessians()`, which takes the place of `writesJacobians()`, writes `hessian(y, k)` when `wantsHessians(y)`; any other is differentiated forward over forward, Eigen's `AutoDiffScalar` nested, and must be generic in its scalar; and differences run only when named: central finite differences, `hessians(finiteDifferences(), f, ...)`, with the step along each coordinate $\epsilon^{1/4}$ of its standard deviation, or the multiple of it the caller gives, and the differences along the root, `sigmaPointDifferences()`. A function that fits neither of the first two is refused with a message that names the sources. `writesHessians()` is refused beside `batched()` and beside a constant term of `affine()`; a process model given it writes the Hessians of its step, which the second-order prediction reads [second-order-methods].

**Why.** The paper publishes the whole action, when to split, along which directions, into how many, and the split, so the library implements it [published-algorithms-only]. As an upkeep action it runs when the caller asks, before the update it serves, and never inside a filter; the split does not depend on the measurement's value, so the action needs only the model. Each piece is public because each serves without the others: the Hessians for a second-order filter, the counts for another estimate of the curvature, and the split for a direction the caller chose, with a univariate split of the caller's own. The sigma-point differences are the default source because they need no derivative of the function and are exact on a quadratic, as the paper's method is. Algorithm 1 spends a budget over the directions, so a direction of little curvature takes one child and leaves its share to the others: the split is along every eigenvector only in the count, which is one for most. A component's limit is its share of $M$ by weight, so that a light component cannot spend the budget. The remaining hooks are useful alone too: second differences cost only their storage, since the points were evaluated for the moments; a function writes its Hessians into its output as it writes its Jacobians [returned-jacobians], so one function serves every call and the library holds the storage. The second difference's truncation error grows as $h^2$ and its rounding error as $\epsilon / h^2$, so their sum is least near $h \propto \epsilon^{1/4}$, and the standard deviation is the scale of each coordinate that the caller already holds.

**Rejected.** Keeping the action outside the library until a criterion was published: the paper is that publication. The reduction inside the action, which would fix the merge to the split [upkeep]. A vector measurement split jointly, for which the paper gives no criterion: it whitens and splits per coordinate. A split along one direction, the earlier plan: the paper splits along as many as the budget pays for. Keeping every point output, $(2n + 1) m$ values for $n$ read. `Linearized` with axes, for directional second derivatives. The name `withCurvature()`. A rule's flag that it has a center and pairs, in place of their indices: a set whose pairs are not in a fixed place, as a Gauss-Hermite grid's are not, could not declare them. Refusing the mark on a model that declares `affine()`: the range-bearing case, with an affine velocity, is the one the hooks are for. A function that returns `withHessian(value, jacobian, hessians)`: a function writes its Jacobian into its output, and its Hessians follow it. The name `differences()` for the finite-difference source, which reads as the difference coordinates of a space. Finite differences in place of a function that cannot be differentiated, which would hide a function that was meant to be generic.

**Where.** `Models/NonlinearSplit.h` (`upkeep::splitByNonlinearity()`, `chooseSplit()`, `SplitChoice`, `splitCounts()`, `hessiansAtMean()`), `Distributions/Splitting.h` (`splitAlongRoot()`, `UnivariateSplit`, `splits::binomial()`), `Models/Hessians.h` (`hessians()`), `Models/Expansion.h` (`SecondOrderExpansion`), `Models/Transform.h` (`withSecondDifferences()`, the methods), `Models/Linearization.h` (`OutputWithSecondDifferences`, `OutputWithMixedSecondDifferences`), `Models/Methods.h` (`AxisPoints`, `AxisPairedPointSet`, `finiteDifferences()`, `sigmaPointDifferences()`), `Models/PointOutput.h` (`writesHessians()`, `wantsHessians()`, `hessian()`); [research.md](../research.md) item 6; #47.

### distributed-fusion

*Distributed fusion is factor operations and filter steps here, node bookkeeping in the tracker, and no project of its own.*

**Rule.** An operation of distributed fusion that is a pure function of this library's types lives here; one that keeps state per sensor or object, or decides which track goes with which, lives in the tracker. Here, as factor operations: divide, the inverse of multiply, which is the decorrelation step and Drummond's tracklet (1997); fusion of two estimates with a known cross-covariance (Bar-Shalom and Campo 1986) or by covariance intersection (Julier and Uhlmann 1997); and the Kullback-Leibler average (Battistelli and Chisci 2014). Here, on the filters: out-of-sequence measurements through the smoother's history (Bar-Shalom 2002; Bar-Shalom, Chen, and Mallick 2004), a consensus step over neighbors' messages (Battistelli et al. 2015; Olfati-Saber 2009), and the channel filter (Grime and Durrant-Whyte 1994) as an example. In the tracker: shadow trackers, tracklet extraction from a track stream, track-to-track association, handoff, and the topologies.

**Why.** The question fusion adds, which information two estimates already share, is answered by Gaussian algebra, so it belongs beside the Gaussian. A single-target distributed problem, a sensor network or a team of robots estimating one state, then uses this library alone. The library has no notion of a node or a link and needs none, since a message is a distribution and a weight.

**Rejected.** A fusion project between the library and the tracker, which would add a link to the version chain [analysis-project] argues against.

**Where.** Not built yet (#51).

### eigen-partner

*The library is a partner to Eigen, not part of it.*

**Rule.** EmrysFilter is fully C++23, apart from Eigen's family, and named for its organization: EmrysFilter, in the namespace `Emrys`, capitalized as `Eigen` is, with the implementation in `Emrys::internal`. It keeps Eigen's naming conventions, so that client code reads as one, and uses Eigen's facilities (`Eigen::numext`, `unsupported/Eigen/SpecialFunctions`, `unsupported/Eigen/MatrixFunctions`) in place of hand-rolled ones. A general-purpose piece that Eigen lacks is written here so that it can be offered upstream (roadmap, "Upstream to Eigen"). The source follows its own `.clang-format`, not Eigen's.

**Why.** Joining Eigen would hold the library to Eigen's language support. Matching its conventions keeps the two reading alike where users mix them.

**Rejected.** The name eigen-filter, which suggested a part of Eigen.

**Where.** style.md; the roadmap's "Upstream to Eigen".

### published-algorithms-only

*The library implements only algorithms from the public literature.*

**Rule.** Every algorithm in the library implements one published in the public literature and cites it (style.md, Documentation), saying what the code takes from the source and where it departs. The library invents nothing, and its user documentation says so. A method with no source yet stays outside, as a problem on the research page, with only its published hooks inside [splitting-hooks]. A foundational concept, such as a distribution or a divergence, links its Wikipedia article. When a composition of published parts needs a source of its own is [published-compositions]. A citation separates credit from provenance: the original is cited for the method, and equation and section numbers come only from a source that was read, named beside the original when the original was not (the bibliography's opening).

**Why.** A user can check every algorithm against its source, and the library and its documentation can accompany a graduate course in state estimation. A feature request therefore brings its literature (CONTRIBUTING.md).

**Rejected.** Shipping the maintainer's own methods, such as the criterion for splitting by nonlinearity, before they are published. Citing only originals, with locators recalled rather than read: a paywalled original's section numbers could not be checked by anyone. Confirming a published result again before building on it, such as that the invariant filter converges from errors where the conventional one does not: the result is the reason to build, an example may show it, and no test depends on it.

**Where.** [CONTRIBUTING.md](../../CONTRIBUTING.md), [research.md](../research.md), `docs/reference/bibliography.md`.

### published-compositions

*A composition of published parts needs a source of its own when one part's approximation reaches a place where another part's source assumed exactness.*

**Rule.** A composition is one of three kinds. An *equivalent computation* (a square-root form, a scalar type, an execution policy, an allocator, a batched evaluation) is the same algorithm in exact arithmetic and needs no source. An *exact composition* joins published parts by an identity of probability (conditioning, marginalization, the product rule) with each part inside its own assumptions, so its error is its parts' errors, each described by its source; it cites the parts and says it composes them. A composition in which an approximate quantity (a linearized evidence, a collapsed moment, a kernel width) reaches a part whose source treats that quantity as exact is a new method, and so is one that uses a part outside an assumption its source states, with no approximate quantity involved, such as a sigma-point update spread in one frame and carried by another frame's error: what the library ships, names, or makes a default of it needs a source, or is an exception marked in its documentation with its reason, or stays out [published-algorithms-only]. The rule is on what the library ships and claims, not on what its types allow: where a user can assemble a new method from parts, the documentation of the part says it has no source. A review follows each approximate quantity to where it is used.

**Why.** A modular library composes more than its sources state, and most of it is sound: each part's guarantees hold where its inputs meet its assumptions, which the probability calculus preserves. They fail where an approximation's error enters a place its source never analyzed, most often an approximate evidence used as an exact weight.

**Rejected.** A source for every composition: Rao-Blackwellizing a published filter, or running it in square-root form, would need a paper of its own. Refusing every new method at compile time: the types cannot tell an exact composition from an inexact one.

**Where.** A sigma-point update on a Lie group under the carry of the other frame than the space's, which keeps an error its points were not spread in: it compiles when the user names the carry, since each step is still correct to first order, and the reference of the carries (`Spaces/Reset.h`) gives the table of the pairs that have a source [covariance-carries]. The point-mass filter's two exceptions [rb-point-mass]: an IMM per cell, whose evidence, from the IMM's mixing approximation, reweights the cells, where its sources take an exact likelihood, and a cell's covariance about its center; a Kalman filter per cell is exact.

### user-extension-points

*What the library won't implement, a user must be able to, against public contracts and without touching it.*

**Rule.** [published-algorithms-only] keeps every unpublished method out, so the library owes a user a place to add one: every kind of piece a filter is built from has a public contract that a user's own type meets by its interface, with no specialization of an `internal` trait, no edit to a header, and no reading of a filter's private helpers. The contracts are a process model's function and a measurement model's function and `logLikelihood(g)`, each with its policies and always in the object `processModel()` or `measurementModel()` returns, never a struct of the user's own; a space; an execution policy; a reduction policy; an upkeep operation; a recursion; and a transform method, among them a sigma-point set and a rule for the unscented parameters. Each is a concept or a documented set of members, with a user-written instance in `tests/` and a user's page that writes one. A contract kept closed, as `Component` is, says so and why. A gap filled from outside the filter, as a consistency check over a mixture's components, is a recipe in usage.md.

**Why.** The library stops at the published algorithms, and many users' needs sit one step past them; an academic in particular is here to write that step. A library that invents nothing and also can't be extended leaves such a user forking it.

**Rejected.** Virtual hook points on the components or the filters: a derived component's fields don't survive a merge or a collapse, and a hook fixes its moment before the methods that need it are known [composed-features]. Opening `Component`: its traits encode the collapse, which a wrong specialization corrupts silently.

**Evidence.** `tests/user_*.h`, run through the filters and transforms; the reduction policy of recursions.md and the recipe of checking.md; the upkeep operation of `examples/gaussian_mixture.cpp`.

**Where.** Every contract's header; recursions.md and sigma-points.md.

### user-skills

*Skills for a user's agent install from the library, at its version, into the directory the user's project names.*

**Rule.** The skills for a user's coding agent are directories in `skills/`, in the Agent Skills format (agentskills.io), each named `emrys-filter-<name>` and using only the format's own frontmatter fields. A project installs them with `emrys_filter_add_skills_target(DESTINATION <dir>...)`, whose target `emrys_filter_skills` is never part of `ALL`, or with `tools/install_skills.cmake` under `cmake -P`; both run the script. An installed skill holds its `SKILL.md` with the library's version, and copies of the user's pages, the bibliography, and the examples, and reads nothing outside its directory. The install owns the `emrys-filter-*` directories of its destination and nothing else there. A skill states a procedure and points to usage.md, choosing.md, and the examples for the facts.

**Why.** A skill must describe the version the project builds against, and only an install from that version's source does. Agents read different directories (in November 2026, Claude Code reads `.claude/skills/`, Codex and Gemini CLI `.agents/skills/`, and Copilot and Cursor both), so no default serves every agent, and the project names the one its agents read. Facts kept only in the user's pages and the examples can't diverge between the page and a skill.

**Rejected.** A Claude Code plugin or marketplace: its version is the plugin's rather than the library's the project fetched, and it serves one agent. Fields only Claude Code reads, which other agents reject. Committed copies of the user's pages and the examples inside `skills/`, which would drift.

**Where.** `skills/`, `tools/install_skills.cmake`, `cmake/EmrysFilterSkills.cmake`, the tests `skills.install` and `example.consumer`, and `examples/consumer/`, which installs into `.claude/skills/` unless configured with `AGENT_SKILLS_DIRECTORY`.

### cmake-package

*The install is a CMake package, and installs a fetched Eigen beside it.*

**Rule.** With `EMRYS_FILTER_INSTALL`, on by default only at the top level, `cmake --install` writes the headers to `include/` and, under `share/EmrysFilter/`, the package `EmrysFilterConfig.cmake` with `EmrysFilter::EmrysFilter` and `emrys_filter_add_skills_target()`, and the files the skills install from. A request for 0.1 takes only 0.1.x. The package finds Eigen 5.0 with `find_dependency`, looking first where CMake always looks and then in its own prefix. When the configure fetched Eigen rather than finding it, the install writes Eigen's headers and Eigen's own package beside EmrysFilter's; when it found Eigen, it installs none. The fetched Eigen never enters the user's package registry, and without `EMRYS_FILTER_INSTALL` it installs nothing.

**Why.** Distributions ship Eigen 3.4, so few machines that install EmrysFilter have Eigen 5.0 installed; a package that found no Eigen would install but not load. Eigen's own package, rather than a copy under EmrysFilter's name, keeps `Eigen3::Eigen` one target for a project that also finds Eigen itself. Eigen 5.0 building its package registers its build tree in the user's registry by default, where it outlives the build and answers other projects' `find_package(Eigen3)`.

**Rejected.** Requiring an installed Eigen before installing EmrysFilter, which turns away most machines. Eigen's headers inside EmrysFilter's include directory, which shadows another Eigen.

**Where.** The top-level `CMakeLists.txt`, `cmake/`, the test `example.consumer`, which builds `examples/consumer/` against an install, and `docs/install.md`.
