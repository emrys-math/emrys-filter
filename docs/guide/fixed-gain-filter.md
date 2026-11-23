# Fixed-gain filters

Review notes on the filter that carries no covariance: `FixedGainFilter` predicts an estimate through a process model and corrects it by a gain that each measurement brings. The document covers the filter and its state, the steady-state gain that `steadyState()` computes, gains given by hand, the alpha-beta and alpha-beta-gamma gains, and what the filter does on spaces and models that are not linear. Questions are marked **Q*n*** and collected at the end.

Headers reviewed: `Filters/FixedGainFilter.h`, `Models/FixedGain.h`, `Models/SteadyState.h`, `Models/AlphaBeta.h`, and the two functions of `Core/Math.h` that §2a adds. Tests: `tests/Filters/fixed_gain_filter.cpp`, `tests/Models/steady_state.cpp`, and the cases named `FIXED_GAIN_*`, `STEADY_STATE_*`, `ALPHA_BETA_*`, and `KALMAN_UPDATE_FIXED_GAIN` in `tests/Filters/compile_errors.cpp` and `tests/Models/compile_errors.cpp`. Roadmap step 17zm.

This is the review of a first implementation, written with it, on the branch `fixed-gain` (2026-11-21). Nothing here has landed on `next`, and no decision of it is in decisions.md yet. What was checked: the two test files, 18 tests, were each compiled and run alone with Clang 21 (MSVC's library), GCC 14 (in WSL), and MSVC, with warnings as errors, and pass with all three; the 13 negative compile cases were compiled with Clang, and each fails with the message it names; clang-format, `check_layers.py`, `check_decisions.py`, and `check_compile_errors.py` pass; and Doxygen, run with the main checkout's configuration over this branch's headers, gives no warning, and `check_policies.py` passes over its XML. What was not: no workflow preset has run, so the rest of the suite has not been built against the two headers this branch changes (`Models/Measurement.h` and `Models/MeasurementModel.h`, by one `static_assert` and one trait).

Every example below was compiled and run with those three compilers, in one scratch program outside the repository, and the outputs in comments are the printed results. The three print the same digits wherever no random draw is involved. The runs that draw (the tables of §3) differ under GCC, whose library draws other normals from one seed [random-draws]; the text gives Clang's and MSVC's, which agree, and says what GCC's were.

The examples share these declarations:

```cpp
struct Position : Linear<2> {};
struct Velocity : Linear<2> {};
using State = Composite<Position, Velocity>;

double const dt = 0.5;
Eigen::Matrix2d const R{{0.8, 0.3}, {0.3, 1.5}};
auto const motion = fixedStep(ConstantVelocity<Position, Velocity>{0.4}, dt);
auto const radar = measurementModel(Eigen::Matrix2d::Identity(), reads(path<Position>), additiveNoise(R));
```

## Decisions so far

The maintainer agreed to these four on 2026-11-21, before the implementation. They are not in decisions.md yet; roadmap 17zm asks for them there once the questions below are answered.

- **The state is the estimate alone.** The filter holds no covariance and reports none. The alternative, a `GaussianParams` holding the steady state's covariance, would state a covariance that is wrong in the filter's first steps, between a prediction and an update, and for any gain given by hand (§3 shows the first of these in numbers).
- **The gain belongs to the measurement.** `observe(gain, model, z)` takes it in a method's place, so the filter knows no sensor, as no other filter does, and each sensor brings its own gain.
- **The alpha-beta gains come in two parts.** The coefficients of a tracking index are tested on the model they are derived for, written with its matrices. A closed form for a built-in block comes from a source that derives it for that block's noise, and until one is read the block's gain is `steadyState()`'s.
- **`steadyState()` iterates the filter's covariance recursion.** A doubling algorithm could replace the loop later behind the same signature.

And these on 2026-11-22:

- **A steady state computed by the compiler comes from a function of its own,** `steadyStateAtCompileTime()`, which is `consteval`. It is not an overload of `steadyState()`: C++ does not overload on `consteval`, and an overload on matrix arguments would make "given as matrices" mean "only at compile time", which leaves out a caller whose $R$ comes from a calibration at start-up.
- **Where `steadyState()` returns an error, `steadyStateAtCompileTime()` fails to compile.** It returns the `SteadyState` itself, so no check of a `std::expected` can be left out.
- **The filter holds its state's space, and its state is a vector (Q1).** There is no `Point` type: a type made for this filter alone was not worth adding, and `Sure` already is a value with its space, the better one for a known input (§1).

These are in decisions.md and taken as given:

- **[filters-and-recursions], [state-access]: the filter is spelled as `KalmanFilter` is**, a class owning its model and its state, deduced from its constructor arguments, with `state()` const and mutable and `setState()`.
- **[update-outcomes]: an update reports `accepted` and `logLikelihood()`, and a rejection writes nothing.** The filter follows it where the gain has its innovation covariance, and departs from it where it has none (Q2).
- **[method-per-measurement], [sensors]: what an update does with a model is an argument of `observe()`.** A gain takes the method's place there.
- **[fixed-step-models]: a fixed step is a model**, and a filter given one has `predict()` with no step. The filter takes `fixedStep(model, dt)` but does not bind it to a `FixedStepModel` (Q7).
- **[linear-sensors]: a linear measurement is a model given its matrix.** `steadyState()` takes only such a model.
- **[published-algorithms-only]: every algorithm cites its source.** Three of this step's sources are cited from descriptions and were not read (§9).

## 1. Differences from the Kalman filter

A Kalman filter's update computes its gain from the covariance of its state, and then updates that covariance. On a linear model with a fixed step, observed by the same measurement model once per step, the covariance does not depend on the measurements' values, and it converges to a constant; so does the gain. A fixed-gain filter is given that gain, or another, and does the two steps for the estimate alone:

$$ x \leftarrow f(x), \qquad x \leftarrow x \boxplus K \, (z \boxminus h(x)). $$

| | `KalmanFilter` | `FixedGainFilter` |
|---|---|---|
| State | `GaussianParams<State>` | a vector, a value in the space the filter holds |
| Prediction | the model by the filter's method, mean and covariance | the model's function at the estimate |
| Update's argument | `observe(method, model, z)` | `observe(gain, model, z)` |
| Gain | computed from the prior, at each update | given, by `fixedGain()`, `steadyState()`, or `alphaBeta()` |
| Update returns | a `FilterUpdate` in a `std::expected` | the same, where the gain has its innovation covariance; a `FixedGainUpdate` where it has none |
| Reports its error | by its covariance | not at all; the steady state's covariances describe it after the first steps, on the model the gain was designed for |
| A fixed step | bound to a `FixedStepModel`, which caches $Q$, its root, $F$, and $F^{-1}$ | held as given; none of the four is computed |
| Size of the filter, in this document's example | 976 bytes with Clang, 960 with MSVC, 944 with GCC | 128, 128, and 96 |

A vector names no space, and the library never infers a space from a size, so the filter is given its space beside the estimate: `FixedGainFilter{motion, State{}, mean}`, with an instance of the space, which for one sized at run time carries its sizes. The filter holds the space, `space()` reads it, and its state is the vector: `state()` reads it, the mutable `state()` changes it in place, `setState(x)` replaces it, and `setState(space, x)` replaces both, as when reinitializing over a space of other sizes. The constructor and `setState()` normalize the value in the space.

> ~~**Q1.** `Point` is a placeholder name, and the type sits in `Filters/FixedGainFilter.h`. It is not a distribution, so it does not belong beside `GaussianParams`; it is a value with its space, which nothing else in the library is. Is `Point` its name, and is `Spaces/` or `Filters/` its home? And should `filter.state()` return the `Point`, as now, or the vector, with the space read from the filter?~~ *Decided (2026-11-22): no `Point`. The filter holds the space and its state is the vector. A type made for this filter alone was not worth its name, and a value with its space is not new to the library: `Sure`, what `sure()` makes, is one, and is the better type for the use a second one would have, a known input, since its name says how a filter treats it and it requires the tag that matches the input to the model's reads. `Sure` does not serve as this state either: an estimate is not known exactly, a state's space need not be tagged, and a state must stay normalized, which a struct with public members cannot keep.*

## 2. The steady state

`steadyState<State>(motion, sensor)` returns the limit of the Kalman filter's covariance recursion for one prediction by `motion` followed by one update by `sensor`:

```cpp
auto const steady = steadyState<State>(motion, radar);  // a std::expected
// steady.has_value(): true, after 50 cycles (steady->iterations())

// steady->gain().gain(), K, 4 by 2:
//    0.511299 -0.0235435
//  -0.0235435   0.456364
//    0.359854 -0.0362489
//  -0.0362489   0.275273

// steady->innovationCovariance(), S:
//   1.61377 0.481951
//  0.481951  2.73833

// steady->predictedCovariance().diagonal(): 0.813773  1.23833 0.672488 0.768565
// steady->updatedCovariance().diagonal():   0.401976 0.677483 0.472488 0.568565
```

`gain()` is a `FixedGain` that holds $K$ and $S$, with $S$ factorized once, and is what `observe()` takes. The off-diagonal entries of $K$ come from the correlated noise $R$: the gain of a position block is a multiple of the identity only when $R$ is (Q10).

The recursion is written in `Models/SteadyState.h` in plain Eigen. With $F$ and $Q$ the model's transition and noise over its step and $H$ and $R$ the sensor's matrix and noise, each cycle is

$$ S = H P^- H^T + R, \quad K = P^- H^T S^{-1}, \quad P^+ = (I - K H) P^- (I - K H)^T + K R K^T,
   \quad P^- \leftarrow F P^+ F^T + Q, $$

started from $P^- = Q$, the prediction of a state known exactly, and stopped when no entry of $P^-$ or of $K$ changes by more than `tolerance` times its matrix's largest entry (1024 $\epsilon$ by default) from one cycle to the next, or after `maxIterations` cycles (100,000). The cycle is the covariance recursion of [Kalman (1960)](../reference/bibliography.md#kalman1960) with constant matrices; the update is in the Joseph form so that rounding over many cycles keeps $P$ symmetric and positive semidefinite. $F$ and $Q$ are read from a `FixedStepModel`, and $H$ and $R$ from the sensor through the function the Cramér-Rao bound and the information forms linearize a measurement by (`internal::linearizeMeasurementAtPoint()`).

The test `SteadyState.EqualsTheKalmanFilterOnceItHasConverged` runs a `KalmanFilter` for 2000 steps from a wide prior and finds its covariance before and after the update within $10^{-10}$ of the two above. How fast it gets there, from variances of 100 and 25, as the largest difference of its predicted covariance from the steady one over the steady one's largest entry:

| Steps | 1 | 2 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|---|
| Relative difference | 85.2 | 18.8 | 0.82 | 0.017 | $5.5 \times 10^{-5}$ | $5.1 \times 10^{-10}$ |

On a scalar random walk observed directly, the steady state has a closed form, which the test `SteadyState.EqualsTheScalarRiccatiSolution` checks to $10^{-12}$: the predicted variance solves $p^2 - q p - q r = 0$, and the gain is $p / (p + r)$.

What the function accepts is checked at compile time (§7): a process model over a fixed step whose transition the step fixes, which is `FixedStepModel::CachesTransition`, true for the built-in models and a model given its matrix; and a measurement model given its matrix, with additive Gaussian noise of one component. Two sensors observed in the same cycle are one model, by `compose()`.

Two cases have no gain worth fixing, and the function says so in two ways.

```cpp
// A position that only its velocity's measurement constrains: its variance grows at every step.
auto const doppler = measurementModel(Eigen::Matrix2d::Identity(), reads(path<Velocity>), additiveNoise(R));
auto const unbounded = steadyState<State>(motion, doppler);
// unbounded.has_value(): false; unbounded.error() == SteadyStateError::NotConverged

// A block that no process noise reaches: Constant<Offset>, read by the sensor beside the position.
// withConstant->gain().gain(), 5 by 2: the four rows of K above, and a last row of zeros
```

The second is right and may surprise. A Kalman filter on a constant, from any prior, has a variance that falls as one over the number of updates, so its gain goes to zero and it stops correcting the block. The recursion starts from no uncertainty, so it is at that limit from its first cycle.

> **Q4.** `SteadyStateError` is an enumeration of its own, with `NotConverged` and `NotPositiveDefinite`. [update-outcomes] keeps one enumeration, `NumericError`, so that every comparison reads one type. Should `NotConverged` join `NumericError`, which `Iterated` could then use too, or does a design function that no filter's step calls keep its own?

> **Q5.** The recursion's start and its stopping test are choices of this implementation, not of a source. The start $P^- = Q$ gives the smallest solution; for a model with an unstable mode that no noise reaches, a Kalman filter from a positive prior converges to another one, which this function does not find. The test compares successive cycles, so where convergence is slow it stops early by a factor of $1 / (1 - \rho)$, $\rho$ the rate. Should the options take a starting covariance? And when does the doubling algorithm replace the loop: now, or when a user meets a model that needs more than 100,000 cycles?

## 2a. The steady state computed by the compiler

An embedded target wants the gain as a constant, with no code of the recursion in the program. `steadyStateAtCompileTime<State, Linear<2>>(F, Q, H, R)` computes the `SteadyState` of §2 in the compiler. It is `consteval`, so the compiler evaluates every call:

```cpp
constexpr double q = 0.4;  // ConstantVelocity's spectral density
constexpr Eigen::Matrix4d F{{1.0, 0.0, dt, 0.0}, {0.0, 1.0, 0.0, dt}, {0.0, 0.0, 1.0, 0.0}, {0.0, 0.0, 0.0, 1.0}};
constexpr Eigen::Matrix4d Q{{q * dt * dt * dt / 3, 0.0, q * dt * dt / 2, 0.0}, /* ... */};
constexpr Eigen::Matrix<double, 2, 4> H{{1.0, 0.0, 0.0, 0.0}, {0.0, 1.0, 0.0, 0.0}};
constexpr Eigen::Matrix2d R{{0.8, 0.3}, {0.3, 1.5}};

constexpr auto steady = steadyStateAtCompileTime<State, Linear<2>>(F, Q, H, R);
// steady.iterations(): 50, as steadyState()'s; the gain and the covariances of §2 within 1e-12
auto const updated = filter.update(observe(std::cref(steady.gain()), radar, z));
```

The test `SteadyState.AtCompileTimeEqualsAtRunTime` compares it with `steadyState<State>(motion, radar)`: the same type, the same 50 cycles, and every matrix within $10^{-12}$, with Clang 21, GCC 14, and MSVC. `AtCompileTimeGivesTheStatisticsOfItsGain` finds the NIS, the log-determinant, and a filter's update by the gain within $10^{-12}$ of the run-time gain's.

What the function is, and why:

- **It takes the four matrices, not the models.** Eigen 5's fixed-size `Matrix` can be built from coefficients, copied, and indexed in a constant expression, but none of its expressions can: `Zero()`, `Identity()`, `+`, `*`, and `LLT` are not `constexpr`, so neither are the models' functions. A caller writes each matrix by its coefficients, and $Q$ of a built-in block from its formula, as above for `ConstantVelocity` (Q15).
- **Both spaces are named,** since the library does not infer a space from a size. A sensor given its matrix without `outputSpace()` measures in `Linear<m>`, so with `Linear<2>` the result has the type `steadyState()` returns for the radar; the test checks that.
- **One recursion serves both functions.** `internal::steadyStateRecursion()` is written once over a set of operations: Eigen's expressions for `steadyState()`, and loops over the coefficients for this function. The loops are `constexpr`, not `consteval`, because MSVC does not let a `constexpr` template become `consteval` by calling one (P2564, C++23; error C7595), where Clang and GCC do. The test `CoefficientOperationsAgreeWithEigensAtRunTime` runs the loops at run time against the expressions, failures included. That also keeps them in the coverage: Clang's coverage records a function that only the compiler evaluated as one that never ran.
- **The square root and the logarithm are the library's own,** `internal::newtonSqrt()` and `internal::seriesLog()` in `Core/Math.h`. `std::sqrt` and `std::log` are not `constexpr` in C++23, and no library tested makes them so at C++26 either: `__cpp_lib_constexpr_cmath` is defined by none of libstdc++, libc++, and MSVC's library, GCC evaluates them as an extension, and MSVC's library does not make even `std::fabs` `constexpr`, which C++23 requires. `compileTimeSqrt()` now calls `newtonSqrt()`.
- **A gain holds its factor as a matrix.** `internal::FactorizedInnovation` held an `Eigen::LLT`, which is not a literal type; it now holds the Cholesky factor as a plain matrix, a flag, and the log-determinant, so a factorization the compiler computed is a constant like the gain. `fixedGain(K)` is `constexpr` too, so a gain given as a constant matrix is a constant (`FixedGainFilter.AGainOfAConstantMatrixIsAConstant`). `fixedGain(K, S)` is not, since it factorizes $S$ with Eigen (Q16).
- **A failure is a compile error.** The recursion stops at `internal::steadyStateDidNotConverge()` or `internal::innovationCovarianceNotPositiveDefinite()`, functions declared and never defined, and each compiler's diagnostic names the function and `SteadyState.h`. Such a claim is a new kind of negative compile test, `// constant: <header>: <function>`, which `tests/compile_errors.cmake` runs and `tools/check_compile_errors.py` counts.
- **The compiler limits the work.** The 4-state example needs more evaluation steps than the default limit of Clang and of MSVC, 1,048,576 each; Clang needs between $10^6$ and $10^7$. `tests/CMakeLists.txt` raises both to $10^8$ for `steady_state.cpp`, and the function's documentation names the flags. GCC's default is enough. A model that converges slowly, such as Q5's, would not fit in any limit a user would set; a doubling algorithm would.
- **GCC and a matrix of one column.** Under GCC 14, a `constexpr` Eigen matrix of one column at namespace scope, such as `constexpr Eigen::Matrix<double, 1, 1> one{{1.0}};`, is not a constant: Eigen's list constructor compares the address of the list with `nullptr` on that path, which GCC does not take as a constant there. Inside a function it compiles, and Clang and MSVC take both. The negative compile tests use $2 \times 2$ matrices for that reason.

> **Q15.** A caller of `steadyStateAtCompileTime()` writes $F$ and $Q$ of a built-in block from its formula, which the model already knows. Should the kinematic blocks give their matrices over a step as constants, such as a `constexpr` function of the step on `ConstantVelocity`, written in coefficient loops, so that the call reads `steadyStateAtCompileTime<State, Linear<2>>(ConstantVelocity<Position, Velocity>::transitionOver(dt), ...)`? The exponential of the Singer and Ornstein-Uhlenbeck blocks would need a `constexpr` exponential as well.

> **Q16.** `fixedGain(K, S)` of constant matrices is not a constant, since it factorizes $S$ by Eigen's `LLT`. A gain computed offline and written into the program as $K$ and $S$ would want it. It could factorize by the coefficient loops under `if consteval`, which leaves a branch that the coverage counts as never run, or come from a function of its own, `fixedGainAtCompileTime(K, S)`, as the steady state does. Which, if either?

> **Q12.** The function takes no input of a call. A process model that reads a control, given as `sure<Tag>(u)` to `predict()`, has a transition that does not depend on the control, yet `CachesTransition` is false for it, so `steadyState()` refuses it; and an uncertain input, such as noise that enters through the model's function, would add a constant term to $Q$ or $R$ that the function has no argument for. Should `steadyState()` take the inputs' covariances, as `predict()` and `observe()` take the inputs?

## 3. The filter

```cpp
auto filter = FixedGainFilter{motion, State{}, Eigen::Vector4d::Zero()};
filter.predict();
auto const updated = filter.update(observe(std::cref(steady->gain()), radar, z));
// updated.has_value(), updated->accepted, updated->logLikelihood(), updated->branches.front().nis()
filter.state();  // the estimate
```

The update returns what a `KalmanFilter`'s does, a `FilterUpdate` of one branch in a `std::expected`, with the innovation, its NIS $r^T S^{-1} r$, and the observation's log-likelihood $\log \mathcal{N}(r; 0, S)$, both under the gain's $S$. A `NisMonitor` takes it, and a `reductions::gate()` decides on the NIS before the estimate is written (§4). The `std::expected` is empty only when $S$ is not positive definite, which a gain from `steadyState()` never is.

`std::cref()` makes the measurement refer to the gain. Without it the gain is copied into the measurement, $K$ and the factorization of $S$, at each update.

> **Q6.** `observe()` holds what it is given by copy, and by reference for `std::cref()`, and the gain follows that rule. A gain is $n \times m$ numbers and a factorization, read at every update and never changed, so the plain spelling `observe(steady->gain(), radar, z)` copies them every time. Should a gain be held by reference unless told otherwise, against the rule, or is `std::cref()` the answer and the documentation the fix?

Beside a Kalman filter on the same data, both started at zero, the Kalman filter with variances of 100 and 25 and the truth near the origin (Clang and MSVC; one run of 400 steps):

| Step | Distance between the two estimates | Fixed-gain error | Kalman error |
|---|---|---|---|
| 1 | 1.31 | 1.57 | 2.50 |
| 2 | 3.01 | 1.62 | 2.64 |
| 5 | 0.805 | 2.14 | 2.13 |
| 10 | 0.118 | 0.968 | 0.915 |
| 20 | 0.0069 | 1.11 | 1.11 |
| 40 | $2.2 \times 10^{-5}$ | 1.55 | 1.55 |
| 400 | $3.0 \times 10^{-13}$ | 0.705 | 0.705 |

The two agree once the Kalman filter's gain has converged, at the rate of §2's table. In the first steps they differ: the fixed-gain filter applies the converged gain from its first update, and the Kalman filter, with its wide prior, starts with gains near one. In this run both start at zero, which is near the truth, so the Kalman filter follows the noise of the first measurements and the fixed-gain filter is the closer of the two at steps 1 and 2. No run from a start far from the truth was compared. GCC's run shows the same pattern with other numbers (1.17, 2.80, 0.839, 0.081, 0.0036, $9.3 \times 10^{-6}$, and $2.5 \times 10^{-13}$ in the first column). The test `FixedGainFilter.EqualsTheKalmanFilterOnceItHasConverged` starts the fixed-gain filter at a converged Kalman filter's mean and finds the estimates within $10^{-9}$, and the NIS and log-likelihoods within $10^{-8}$, over 200 steps.

The filter reports no covariance. After its first steps, on the model the gain was designed for, its error has the steady state's, so a NEES test builds the Gaussian from the two:

```cpp
auto const estimate = GaussianParams<State>{filter.state(), steady->updatedCovariance()};
monitor.add(truth, estimate);
```

Over 500 runs, each started 3 units from the truth in one coordinate, the NEES of the estimate after 60 steps averages 1.02 per degree of freedom and `verdict(0.999)` is `Consistent`. The same runs read after 3 steps average 2.16, and the verdict is `Overconfident` (GCC: 1.02 and 2.26, the same verdicts). That is the first decision above in numbers: the steady state's covariance is a statement about the filter after its first steps, and a state that held it would state it from the first one. The NIS has the same limit: over steps 41 to 400 of the run in the table it averages 0.996 per degree of freedom and is consistent.

A filter that starts with the Kalman filter and continues with a fixed gain is two filters, the second made from the first's mean when the caller decides the first has converged: `FixedGainFilter{motion, State{}, kalman.state().mean()}`.

The process model is held as it is given. A `FixedGainFilter` over `fixedStep(model, dt)` has `predict()` and `predict(Steps{n})`, one over a plain process model has `predict(dt)`, and one over a `FixedStepModel` behaves as the first; the test `PredictsOverAFixedOrAGivenStep` checks the three against each other. Inputs of the call go to the model as `Emrys::propagate()` passes them: a sure one as it is, an uncertain one at its mean.

> **Q7.** `KalmanFilter{fixedStep(model, dt), prior}` binds the step to a `FixedStepModel`, and `filter.model()` returns that. `FixedGainFilter{fixedStep(model, dt), point}` keeps what `fixedStep()` returned, since the `FixedStepModel` computes $Q$, a root of it, $F$, and $F^{-1}$, four matrices the filter never reads, and `filter.model()` returns the unbound step. The two filters therefore give one argument two types. Is that right, or should the filter bind a lighter model of its own? A cached $F$ would also make an affine model's prediction one matrix product, where the filter now calls the model's function; which is faster was not measured.

## 4. Gains by hand

A gain of the caller's is a matrix over the whole state, or a matrix per block.

```cpp
Eigen::Vector4d const mean{1.0, 2.0, 0.5, -0.5};
Eigen::Vector2d const z{1.4, 1.1};
auto filter = FixedGainFilter{motion, State{}, mean};

Eigen::Matrix<double, 4, 2> const k{{0.5, 0.0}, {0.0, 0.5}, {0.2, 0.0}, {0.0, 0.2}};
auto const updated = filter.update(observe(fixedGain(k), radar, z));
// updated.residual: 0.4 -0.9; updated.accepted: true
// filter.state(): 1.2 1.55 0.58 -0.68

// the same gain by rows, from the same start: 1.2 1.55 0.58 -0.68
auto const rows = fixedGain(Rows{on<Position>(0.5 * Eigen::Matrix2d::Identity()),
                                 on<Velocity>(0.2 * Eigen::Matrix2d::Identity())});
```

`fixedGain(K)` checks the matrix against the state's space and the measurement's when an update applies it: a row per difference coordinate of the state, a column per coordinate of the residual. `Rows` gives the gain as `Columns` gives a linear model's matrix, a matrix per block placed with `on<Block>()`. A block that is not named is not corrected, so one gain serves every state that has the blocks it names; the test `AnAlphaBetaGainCorrectsThePositionAndTheVelocity` applies a gain over a position and a velocity to a state that also holds a bias, which stays as it was.

Such a gain has no innovation covariance, and its update returns a `FixedGainUpdate`, a struct with `accepted`, always true, and `residual`. It is not in a `std::expected`, since nothing in it can fail, and it has no `logLikelihood()`.

> **Q2.** [update-outcomes] says every filter's update returns a `std::expected` of a result with `accepted` and `logLikelihood()`. An update by a gain without $S$ returns neither: the gain states no noise, so the observation has no likelihood under it. The alternatives are to require $S$ of every gain, which a gain set by coefficients cannot give; to return a log-likelihood of NaN; or to keep this second result type, as now. Which? Generic code over filters cannot take a `FixedGainFilter` with such a gain as it stands.

`fixedGain(K, S)` gives the gain its innovation covariance, of which only the lower triangle is read, and the update then has the statistics and takes a gate:

```cpp
auto const refused = filter.update(observe(std::cref(steady->gain()), radar, Eigen::Vector2d{40.0, -30.0}),
                                   reductions::gate(0.99));
// refused->accepted: false; refused->branches.front().nis(): 1676.82
// filter.state(): 1 2 0.5 -0.5, as it was
```

An $S$ that is not positive definite makes every update by that gain return `GaussianError::NotPositiveDefinite`, with the estimate unchanged.

> **Q3.** The result of an update with $S$ is the `FilterUpdate` the Kalman filter returns, whose `Innovation` owns its covariance. So each update copies $S$, $m \times m$ numbers that never change, into its result. A result that refers to the gain's $S$ would copy nothing, but would be a third result type and would dangle if it outlived the gain. Is the copy acceptable for the sake of one result type, or does the filter's purpose, the least work per step, ask for the other?

## 5. The alpha-beta gains

The alpha-beta filter corrects a position by $\alpha$ times the position residual and its velocity by $\beta / T$ times it, for the step $T$; the alpha-beta-gamma filter adds an acceleration, corrected by $\gamma / T^2$ times it.

```cpp
auto const gain = alphaBeta<Position, Velocity>(AlphaBetaCoefficients{.alpha = 0.5, .beta = 0.2}, dt);
auto filter = FixedGainFilter{motion, State{}, Eigen::Vector4d{1.0, 2.0, 0.5, -0.5}};
filter.predict();
auto const updated = filter.update(observe(gain, radar, Eigen::Vector2d{1.9, 1.2}));
// updated.residual: 0.65 -0.55
// filter.state(): 1.575 1.475 0.76 -0.72
```

The gain is a `Rows` of two multiples of the identity, over two blocks of the same fixed number of coordinates, and has no innovation covariance. `alphaBeta()` asserts that the coefficients make the filter stable on a constant-velocity prediction: the characteristic polynomial of its error is $z^2 + (\alpha + \beta - 2) z + (1 - \alpha)$, whose roots are inside the unit circle exactly when $\alpha > 0$, $\beta > 0$, and $4 - 2 \alpha - \beta > 0$. `alphaBetaGamma<Position, Velocity, Acceleration>()` asserts only that its coefficients are positive.

`alphaBetaCoefficients(TrackingIndex{index})` gives the coefficients of the tracking index $\Lambda = \sigma_w T^2 / \sigma_v$ of [Kalata (1984)](../reference/bibliography.md#kalata1984), and `alphaBetaGammaCoefficients()` those of [Gray and Murray (1993)](../reference/bibliography.md#gray1993). Neither paper was read. The formulas are the ones printed in [Alpha beta filter](https://en.wikipedia.org/wiki/Alpha_beta_filter), which does not state the model they are derived for. The tests find it: with $\Gamma = (T^2 / 2, \; T)^T$ and $Q = \sigma_w^2 \, \Gamma \Gamma^T$, an acceleration held constant over each step and independent from step to step, and a position measurement of variance $\sigma_v^2$, the coefficients equal `steadyState()`'s gain to $10^{-9}$ at indices from 0.01 to 10; and so do the alpha-beta-gamma ones with $\Gamma = (T^2 / 2, \; T, \; 1)^T$.

That model is not the built-in blocks'. `ConstantVelocity` and `ConstantAcceleration` are white noise in continuous time, discretized exactly [continuous-time-noise]. With $\sigma_v = 3$, and the block given the spectral density $\sigma_w^2 T$, which adds the same velocity variance per step:

| Index | Model | $\alpha$ | $\beta$ |
|---|---|---|---|
| 0.1 | held acceleration, and `alphaBetaCoefficients()` | 0.36 | 0.08 |
| 0.1 | `ConstantVelocity`, by `steadyState()` | 0.360592 | 0.079963 |
| 1 | held acceleration, and `alphaBetaCoefficients()` | 0.75 | 0.5 |
| 1 | `ConstantVelocity`, by `steadyState()` | 0.756738 | 0.493216 |

The two are within 1.4% of each other here and are not the same, so the test the roadmap first asked for, Kalata's gains against the built-in blocks, would have failed. For a built-in block the gain to use is `steadyState()`'s, which also gives the innovation covariance.

> **Q9.** Three things about the alpha-beta gains are open. *Sources.* Closed forms exist for the continuous white-noise models; I recall one for the alpha-beta case in Bar-Shalom, Li, and Kirubarajan (2001) and do not know one for white-noise jerk (Fitzgerald 1981 is where I would look). None was read, so none is built. *The factor on $\gamma$.* The page read prints the acceleration update with $2 \gamma / T^2$ and the coefficient as $\gamma = \beta^2 / (2 \alpha)$. With that coefficient the steady-state gain of the model above is $\gamma / T^2$, which the test confirms and the library uses; the page's two statements cannot both be Kalata's, and which is must be read from the paper. *Names.* The coefficients are plain structs with named fields, `AlphaBetaCoefficients{.alpha = 0.5, .beta = 0.2}`. The first draft had `Alpha{0.5}` and `Beta{0.2}`, as `TimeConstant{}` is spelled, and `Gamma` collided with the Gamma distribution. Are the structs right?

> **Q10.** An alpha-beta gain corrects every coordinate of the position alike, which is the steady state only when the measurement noise is the same on each and uncorrelated; §2's gain, for a correlated $R$, has other entries on each coordinate and off the diagonal. Should `alphaBeta()` take coefficients per coordinate, or is a gain that is not a multiple of the identity always `steadyState()`'s or `fixedGain()`'s?

## 6. Spaces and models that are not linear

The residual is formed in the measurement space and the correction applied in the state's, by the spaces' own `minus()` and `plus()`, so an angle wraps:

```cpp
struct Heading : RadiansPi<1> {};
struct TurnRate : Linear<1> {};
struct Compass : RadiansPi<1> {};
using Turning = Composite<Heading, TurnRate>;

auto const turning = fixedStep(ConstantVelocity<Heading, TurnRate>{0.01}, dt);
auto const compass = measurementModel(Eigen::Matrix<double, 1, 1>{1.0}, reads(path<Heading>),
                                      outputSpace(Compass{}), additiveNoise(Eigen::Matrix<double, 1, 1>{0.01}));
auto const steady = steadyState<Turning>(turning, compass);
// steady->gain().gain(): 0.568659 0.464403

auto filter = FixedGainFilter{turning, Turning{}, Eigen::Vector2d{pi - 0.05, 0.0}};
Eigen::Matrix<double, 1, 1> const reading{-pi + 0.15};
auto const updated = filter.update(observe(std::cref(steady->gain()), compass, reading));
// residual: 0.2, across the seam; heading after the update: -3.07786, in [-pi, pi)
```

Neither step of the filter needs a linear model. The prediction is the process model's function at the estimate, and the update evaluates the measurement model's function there, moved by the mean of its additive noise. With a gain that does not depend on the state, on models that do, it is the constant-gain extended Kalman filter of [Safonov and Athans (1978)](../reference/bibliography.md#safonov1978), whose abstract was read and whose paper was not. `steadyState()` does not compute a gain for such a model. A caller who wants one linearizes the models at an operating point and gives `steadyState()` the matrices, as `processModel(F, additiveNoise(Q))` and `measurementModel(H, additiveNoise(R))`. No test runs the filter on a nonlinear model yet.

## 7. What misuse looks like

Each of these is a `static_assert` with a negative compile test. Clang's first error for each:

A Kalman filter given a measurement observed with a gain:

```text
EmrysFilter/Models/Measurement.h:77:9: error: static assertion failed due to requirement '!isFixedGain<Emrys::FixedGain<Eigen::Matrix<double, 4, 2, 0, 4, 2>, Emrys::internal::NoInnovationCovariance>>': a Kalman update computes its gain from the prior; a measurement observed with a fixed gain is a FixedGainFilter's
```

A `FixedGainFilter` given a measurement observed with a method:

```text
EmrysFilter/Filters/FixedGainFilter.h:336:13: error: static assertion failed due to requirement 'internal::isFixedGain<Emrys::methods::Linearized>': a FixedGainFilter's update applies the gain its measurement brings: observe(gain, model, z)
```

A gate on an update whose gain has no innovation covariance:

```text
EmrysFilter/Filters/FixedGainFilter.h:409:17: error: static assertion failed due to requirement '!internal::acceptsByNis<Emrys::internal::AcceptByGate<Emrys::reductions::Gate<Emrys::reductions::Collapse, double>>>': a Gate tests the NIS, which a gain without its innovation covariance does not give: fixedGain(K, S)
```

`steadyState()` given a process model with no fixed step, and a measurement model given a function:

```text
EmrysFilter/Models/SteadyState.h:309:9: error: static assertion failed due to requirement 'isFixedStep<Emrys::Kinematic<double, (anonymous namespace)::Position, (anonymous namespace)::Velocity>> || isUnboundStep<Emrys::Kinematic<double, (anonymous namespace)::Position, (anonymous namespace)::Velocity>>': steadyState() takes a process model over one fixed step, fixedStep(model, dt): a steady state belongs to a step that never changes
```

```text
EmrysFilter/Models/SteadyState.h:200:9: error: static assertion failed due to requirement 'internal::isLinearFunction<(anonymous namespace)::(lambda at ...)>': steadyState() takes a linear measurement model, given its matrix as measurementModel(H, ...), whose Jacobian is the same at every state
```

The others, each with a case: a fixed step whose transition is not cached, as under a sigma-point method; mixture noise, in `steadyState()` and in the filter's update; a policy other than `Collapse`, `Select`, or a `Gate` over one; `consider()` in a fixed-gain measurement, where the gain's rows already say what is corrected; a model known by its likelihood alone; and alpha-beta blocks of different sizes.

> **Q8.** Only the covariance form's update refuses a fixed-gain measurement with a message. The square-root and information forms' updates have no such check, and their errors for one were not looked at. The filters that weight points take the measurement and ignore its gain, as they ignore a method, which is correct for them and may surprise. Should every update that computes a gain refuse one by the same message, and should the point filters refuse it too?

## 8. Cost

One run on this machine, not a benchmark: 2,000,000 predictions and updates of the 4-state example with Clang at `-O2` with `NDEBUG`, three times, in nanoseconds per prediction and update.

| | `KalmanFilter` | `FixedGainFilter`, gain with $S$ | gain without $S$ |
|---|---|---|---|
| ns per step | 118 to 122 | 42 to 46 | 43 to 47 |

The fixed-gain filter takes a little over a third of the Kalman filter's time on this problem, and the statistics from $S$ cost nothing that this measurement can see. The ratio should grow with the state's size, since the Kalman filter's work is cubic in it and the fixed-gain filter's is the models' own and one product by the gain. No claim in the headers or the user's page rests on these numbers, and benchmarks.md's rule is that a claim needs a benchmark.

> **Q13.** Should the filter have a row in the benchmarks, against the Kalman filter and against a hand-written `x = F * x; x += K * (z - H * x);`, in instructions as the ranging rows are? The Cortex-M build is where its size and time matter most.

## 9. Smaller notes

- **Sources not read.** Kalata (1984) and Gray and Murray (1993) are cited through the page that prints their formulas, and Safonov and Athans (1978) through its abstract. `steadyState()`'s comment links the algebraic Riccati equation's page and states no condition for convergence, because no source read states one; what §2 says of the two cases is what the tests show.
- **The square-root forms.** `steadyState()` works on covariances. A steady state has no conditioning problem that a root would cure at these sizes, and none was looked for.
- **`float`.** `steadyState<State, float>()` and a filter given a `float` vector hold no `double`, with models spelled in `float`, as every `float` filter is. The default tolerance in `float` is $1.2 \times 10^{-4}$.
- **`NDEBUG`.** Compiling the examples with `NDEBUG` showed one parameter of the new headers read only by an assertion, now marked `[[maybe_unused]]`. It also showed four such warnings in headers this branch does not touch (`ContinuousTimeMarkovChain.h:96`, `Divergence.h:283`, and `Gamma.h:362`), which the roadmap's Verification section already expects of a release build.

> **Q14.** `steady->gain().gain()` reads badly: `SteadyState::gain()` returns the `FixedGain`, and `FixedGain::gain()` returns $K$, which is a matrix or a `Rows`. Which of the two takes another name?

> **Q11.** What the filter lacks beside the others, each small, none built: upkeep held by the filter and `maintain()`, which every other filter has; a description when printed ([printing-and-simulation]); cases in `tests/allocation.cpp`, though nothing in it allocates on a fixed-size space; an example program; and a `Recursion`, so that an `AmmFilter` could run a bank of steady-state filters, each with its constant innovation covariance, which is the estimator of [Athans et al. (1977)](../reference/bibliography.md#athans1977) as `AmmFilter.h` describes it. The last needs a component with a constant covariance, which the first decision above set aside for the filter itself. Which of these does the step need before it is done?

## Questions

1. ~~**Q1.** `Point`: its name, its header, and whether `state()` returns it or the vector.~~ Decided: no `Point`; the filter holds the space, and its state is the vector.
2. **Q2.** An update by a gain without $S$ returns a `FixedGainUpdate`, with no `std::expected` and no `logLikelihood()`, against [update-outcomes].
3. **Q3.** An update with $S$ copies $S$ into its result.
4. **Q4.** `SteadyStateError` beside `NumericError`.
5. **Q5.** The recursion's start, its stopping test, and when a doubling algorithm replaces it.
6. **Q6.** A gain is copied into each measurement unless given by `std::cref()`.
7. **Q7.** The filter holds `fixedStep()`'s result unbound, where `KalmanFilter` binds it.
8. **Q8.** Which other updates refuse a fixed-gain measurement.
9. **Q9.** The alpha-beta gains: sources for the built-in blocks, the factor on $\gamma$, and the coefficients' spelling.
10. **Q10.** Alpha-beta coefficients per coordinate.
11. **Q11.** Upkeep, printing, allocation cases, an example, and a recursion for a bank of steady-state filters.
12. **Q12.** Inputs of a call in `steadyState()`.
13. **Q13.** A benchmark row for the filter.
14. **Q14.** `SteadyState::gain()` and `FixedGain::gain()`, one name for two things.
15. **Q15.** The matrices of the built-in blocks over a step, as constants for `steadyStateAtCompileTime()`.
16. **Q16.** `fixedGain(K, S)` of constant matrices as a constant.
