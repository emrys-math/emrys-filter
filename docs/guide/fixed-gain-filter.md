# Fixed-gain filters

Review notes on the filter that carries no covariance: `FixedGainFilter` propagates an estimate through a process model and corrects it by a gain that each measurement brings. The document covers the filter and its state, the steady-state gain that `steadyState()` computes, gains given by hand, the alpha-beta and alpha-beta-gamma gains, what the filter does on spaces and models that are not linear, and the change to `FixedStepModel`'s caches that the filter brought. Questions are marked **Q*n*** and collected at the end; Q1 to Q20 are decided, and new questions of the review start at Q21.

Headers reviewed: `Filters/FixedGainFilter.h`, `Models/FixedGain.h`, `Models/SteadyState.h`, `Models/AlphaBeta.h`, and the `StepCaches` and `FixedStepModel` of `Models/ProcessModel.h`. Tests: `tests/Filters/fixed_gain_filter.cpp`, `tests/Models/steady_state.cpp`, `tests/pages/fixed_gain.cpp`, the filter's case in `tests/allocation.cpp`, and the cases named `FIXED_GAIN_*`, `STEADY_STATE_*`, `ALPHA_BETA_*`, `FIXED_STEP_*_NOT_HELD`, `FIXED_STEP_CACHES_OVER_DYNAMIC_SPACE`, and `KALMAN_UPDATE_FIXED_GAIN` in `tests/Filters/compile_errors.cpp` and `tests/Models/compile_errors.cpp`. The user's page is [fixed-gain.md](../fixed-gain.md), and the example program [fixed_gain.cpp](../../examples/fixed_gain.cpp). Issue #18.

This revision (2026-12-12) describes the code after the answers of 2026-12-08, on the branch `fixed-gain`, one commit on `next` 792f1f04; nothing of it is on `next` yet. **It has not been compiled since that rebase**, which waits for a compile slot, so nothing below has been run against this commit. Before the rebase, on `next` 161bf226, the two test files (28 tests) passed with Clang 21 and GCC 14, compiled alone, and the 16 negative cases of the rework failed with their messages under Clang; the full suite was never built, and the rebase found about 30 sites in it that the change of §9 breaks, now fixed and not compiled. The outputs in comments below come from the scratch program of 2026-11-22, run with Clang, GCC, and MSVC, and each is one the rework cannot change: the gains and covariances are the same numbers (the closed form of §2 agrees with the doubling within $2.3 \times 10^{-16}$), and the estimates are arithmetic on them. What the rework did change is said where it appears: `doublings()`, the update's result, the compile errors of §7, which are quoted from the source's messages, and the timings of §8, which are of the code before it. Each output is printed again from this commit before the review closes.

The examples share these declarations:

```cpp
struct Position : Linear<2> {};
struct Velocity : Linear<2> {};
using State = Composite<Position, Velocity>;

double const dt = 0.5;
Eigen::Matrix2d const R{{0.8, 0.3}, {0.3, 1.5}};
auto const motion = fixedStep(ConstantVelocity<Position, Velocity>{0.4}, dt);
auto const radar = measurementModel(affine(on<Position>(Eigen::Matrix2d::Identity())), additiveNoise(R));
```

## Decisions so far

Agreed on 2026-11-21 and 2026-11-22, before and with the first implementation:

- **The state is the estimate alone.** The filter holds no covariance and reports none. A `GaussianParams` holding the steady state's covariance would state a covariance that is wrong in the filter's first steps, between a propagation and an update, and for any gain given by hand (§3 shows the first in numbers).
- **The gain belongs to the measurement.** `observe(K, model, z)` takes it in a method's place, so the filter knows no sensor, as no other filter does, and each sensor brings its own gain.
- **The filter holds its state's space, and its state is a vector (Q1).** There is no `Point` type. A value with its space is not new to the library: `Sure` is one, and is the better type for a known input.
- **`steadyState()` is the structure-preserving doubling algorithm**, in plain Eigen, with closed forms for two blocks (§2).
- **A steady state computed by the compiler is not part of this step.** It moved on 2026-12-04 to #58, which takes up computation at compile time as a whole; Q15 and Q16 went with it. What this step builds is kept computable by products and solves, so that #58 can reuse it: the stability check of §2 is the instance.

Decided on 2026-12-08, from the questions of the first revision, and built:

- **A gain measurement is its own type (Q8, Q14).** `observe(K, model, z)` and `observe(K, factoredS, model, z)` make a `GainMeasurement`, which is not a `Measurement`, so every other filter's update refuses it by its concept and a filter written later refuses it too. `FixedGain`, `fixedGain()`, and `internal::FactorizedInnovation` are gone: $K$ is a matrix or a `Rows`, and $S$ comes as a `CholeskyFactorization` that the caller checks [own-cholesky].
- **An update cannot fail, and returns no `std::expected` (Q2, Q3).** Without $S$ it returns the residual; with $S$, a `FixedGainUpdate` of `accepted`, the residual, and the NIS, with no copy of $S$ and no log-likelihood, since $\log |S|$ would cost $m$ logarithms per update that nothing caches. [update-outcomes] takes an exception for this filter, written with the decision below.
- **`SteadyStateError` is its own enumeration (Q4)**, with `NotConverged`, `NotPositiveDefinite`, and `Unstable`.
- **No starting covariance; the result is checked for stability (Q5)**, by squaring the closed loop (§2).
- **Arguments are held by copy unless given by `std::cref()` (Q6)**, as every argument of `observe()` is; the documentation passes a kept gain by `std::cref()`.
- **The filter binds a fixed step as every filter does (Q7)**, with no cache, and `FixedStepModel` holds no cache by default (§9).
- **The closed forms are `steadyState()`'s (Q9, Q17)**, an equivalent computation [published-compositions] needing no source of their own. The public `alphaBeta(block, dt, R)` is gone. No closed form for `ConstantAcceleration` yet. The acceleration is corrected by $\gamma / T^2$, documented with the other factors in print.
- **No alpha-beta coefficients per coordinate (Q10)**: a `Rows` of diagonal matrices, shown in the documentation.
- **Printing, allocation cases, and an example; no upkeep (Q11).** Every action of `upkeep` acts on a distribution, and this state is one vector; [upkeep] takes the exception. A `Recursion` for a bank of steady-state filters is not built and has no issue.
- **`steadyState()` takes the call's inputs, with options first (Q12)** [propagation-inputs].
- **A benchmark row on host and Cortex-M (Q13)**, with WPILib's `SteadyStateKalmanFilter` as #35's outside library and SciPy's `solve_discrete_are` for reference values [reference-values]. Not built yet.

Decided on 2026-12-12:

- **The space is the constructor's first argument, as an instance (Q19)**: `FixedGainFilter{State{}, motion, mean}`, in `steadyState()`'s order (§1).
- **The schedule is documented, not enforced (Q20).** Coasting and updates by several sensors, each with its own gain, are allowed; several sensors is a composition with no source, on which the library makes no claim and shows no example (§3). It is the exception to [published-compositions] marked in the documentation.

None of these is in decisions.md yet. After this review they go there: a decision of the filter's own, and amendments to [update-outcomes], [upkeep], and [fixed-step-models].

These are in decisions.md and taken as given: [filters-and-recursions] and [state-access], the filter spelled as `KalmanFilter` is; [method-per-measurement] and [sensors], what an update does with a model is an argument of `observe()`; [fixed-step-models]; [linear-sensors], a linear measurement is a model of `affine()` alone; [fallible-steps]; [propagation-vocabulary], so the time step is `propagate()` and $P^-$ is the propagated covariance; and [published-algorithms-only] with [published-compositions].

## 1. Differences from the Kalman filter

A Kalman filter's update computes its gain from the covariance of its state, and then updates that covariance. On a linear model with a fixed step, observed by the same measurement model once per step, the covariance does not depend on the measurements' values, and it converges to a constant; so does the gain. A fixed-gain filter is given that gain, or another, and does the two steps for the estimate alone:

$$ x \leftarrow f(x), \qquad x \leftarrow x \boxplus K \, (z \boxminus h(x)). $$

| | `KalmanFilter` | `FixedGainFilter` |
|---|---|---|
| State | `GaussianParams<State>` | a vector, a value in the space the filter holds |
| Propagation | the model by the filter's method, mean and covariance | the model's function at the estimate |
| Update's argument | `observe(method, model, z)`, a `Measurement` | `observe(K, model, z)` or `observe(K, factoredS, model, z)`, a `GainMeasurement` |
| Gain | computed from the prior, at each update | given: `steadyState()`'s, `alphaBeta()`'s, or the caller's |
| Update returns | a `FilterUpdate` in a `std::expected` | the residual; with $S$, a `FixedGainUpdate`; neither can fail |
| Reports its error | by its covariance | not at all; the steady state's covariances describe it after the first steps, on the model the gain was designed for |
| A fixed step | bound to a `FixedStepModel` holding $Q$ and $F$, and the factor or inverse its form reads | bound to a `FixedStepModel` holding nothing |
| Size of the filter, in this document's example | 976 bytes with Clang, 960 with MSVC, 944 with GCC | 128, 128, and 96 (before the rework, which bound no step) |

A vector names no space, and the library never infers a space from a size, so the filter is given its space, ahead of the model and the estimate: `FixedGainFilter{State{}, motion, mean}`, with an instance of the space, which for one sized at run time carries its sizes. The filter holds the space, `space()` reads it, and its state is the vector: `state()` reads it, the mutable `state()` changes it in place, `setState(x)` replaces it, and `setState(space, x)` replaces both, as when reinitializing over a space of other sizes. The constructor and `setState()` normalize the value in the space.

The space comes first, as it does in `steadyState(space, motion, sensor)` and in each distribution's constructor, `GaussianParams(space, mean, cov)`, so the calls that build a steady state and its filter read alike. The space is an instance and not a template argument: a space sized at run time carries its sizes, and C++ deduces no class template's arguments once one is named, so `FixedGainFilter<State>{motion, mean}` would need `Model_` spelled out too (Q19).

## 2. The steady state

`steadyState<State>(motion, sensor)` returns the limit of the Kalman filter's covariance recursion for one propagation by `motion` followed by one update by `sensor`, as a `std::expected<SteadyState, SteadyStateError>`:

```cpp
auto const steady = steadyState<State>(motion, radar);
// steady.has_value(): true; steady->doublings(): 0, from the closed form (the doubling took 7)

// steady->gain(), K, 4 by 2:
//    0.511299 -0.0235435
//  -0.0235435   0.456364
//    0.359854 -0.0362489
//  -0.0362489   0.275273

// steady->innovationCovariance(), S:
//   1.61377 0.481951
//  0.481951  2.73833

// steady->propagatedCovariance().diagonal(): 0.813773  1.23833 0.672488 0.768565
// steady->updatedCovariance().diagonal():    0.401976 0.677483 0.472488 0.568565
```

`gain()` is $K$, a plain matrix, and `innovationCholesky()` the `CholeskyFactorization` of $S$, which the constructor of `SteadyState` asserts positive definite; the update takes both (§3). The off-diagonal entries of $K$ come from the correlated noise $R$: the gain of a position block is a multiple of the identity only when $Q_c$ and $R$ are proportional.

The function has four spellings: `steadyState(space, motion, sensor, inputs...)` for any space, `steadyState<State>(motion, sensor, inputs...)` for a fixed-size one, and each with `SteadyStateOptions` first, `steadyState<State>({.maxDoublings = 20}, motion, sensor)`. The scalar is `double` unless named after the space, `steadyState<State, float>(...)`.

**The doubling.** With $F$ and $Q$ the model's transition and noise over its step and $H$ and $R$ the sensor's matrix and noise, each cycle of the Kalman filter is

$$ S = H P^- H^T + R, \quad K = P^- H^T S^{-1}, \quad P^+ = (I - K H) P^- (I - K H)^T + K R K^T,
   \quad P^- \leftarrow F P^+ F^T + Q, $$

the covariance recursion of [Kalman (1960)](../reference/bibliography.md#kalman1960) with constant matrices. On $P^-$ alone it is the Riccati recursion $P^- \leftarrow F P^- (I + C P^-)^{-1} F^T + Q$, with $C = H^T R^{-1} H$. The function runs the structure-preserving doubling algorithm of [Chu, Fan, Lin, and Wang (2004)](../reference/bibliography.md#chu2004), as given in [Guo, Chu, Liang, and Lin (2020)](../reference/bibliography.md#guo2020), §2, eq. (4), whose doubling $k$ is the recursion's propagated covariance at cycle $2^k$: with $A_0 = F^T$, $G_0 = C$, and $P_0 = Q$,

$$ W = I + G_k P_k, \quad A_{k+1} = A_k W^{-1} A_k, \quad G_{k+1} = G_k + A_k W^{-1} G_k A_k^T,
   \quad P_{k+1} = P_k + A_k^T P_k W^{-1} A_k. $$

It starts from $P^- = Q$, the propagation of a state known exactly, and stops when no entry of $P^-$ changes by more than `tolerance` times its largest entry (1024 $\epsilon$ by default) from one doubling to the next, or after `maxDoublings` doublings (40, which reach cycle $2^{40}$). Its convergence is quadratic, so the last change bounds its error. The gain, $S$, and $P^+$ are computed once from the settled $P^-$, the update in the Joseph form. `SteadyState.DoublingComputesThePropagatedCovarianceAtCycleTwoToTheK` checks the first doubling against cycle 2 of a plain-Eigen recursion, and the settled one against cycle $2^k$, both within $10^{-12}$.

On a slow model the doubling is what makes the function usable. On a scalar random walk with $r = 1$ and a process noise $q$ far smaller, a loop over cycles converges at the rate $1 - \sqrt{q}$ or so, and would need more than 100,000 cycles from $q = 10^{-8}$ down. The doublings, for the model written as `processModel(affine(F), additiveNoise(Q))`, since a `RandomWalk` takes the closed form below:

| $q$ | $10^{-4}$ | $10^{-8}$ | $10^{-12}$ |
|---|---|---|---|
| Doublings | 12 | 19 | 25 |
| Relative error of $p$ | 0 | $5.3 \times 10^{-13}$ | $3.1 \times 10^{-11}$ |

**The closed forms.** Where the state is one `RandomWalk` or one `ConstantVelocity` block, the call gives no inputs, and the sensor's $H$ is exactly the identity on the position (and zero on a velocity), checked at run time, the function solves in closed form and `doublings()` is 0; otherwise it doubles. The generalized eigenvectors $X$ of $Q_c x = \lambda R x$, scaled so that $X^T R X = I$, make $X^T Q_c X = \Lambda$ diagonal too, and in the coordinates $X^T x$ the block is one scalar filter per coordinate with measurement variance 1. A random walk's coordinate has process variance $\lambda_i T$ and propagated variance $p_i = (\lambda_i T + \sqrt{\lambda_i^2 T^2 + 4 \lambda_i T}) / 2$; a `ConstantVelocity` coordinate is an alpha-beta filter with the coefficients of §5 at $L_i = \sqrt{\lambda_i T^3}$ and $c = -1/6$. With $X^{-T} = R X$ a gain block is $R X \, \mathrm{diag}(k_i) \, X^T$ and a covariance block $R X \, \mathrm{diag}(p_i) \, X^T R$. A coordinate that $Q_c$ does not reach, an eigenvalue within rounding of 0, gets no gain, as the doubling gives it none. The tests check each closed form against the doubling of the same model written as `processModel(affine(F), additiveNoise(Q))`, which does not take the closed form: `ARandomWalkHasAClosedForm`, `AConstantVelocityBlockHasAClosedForm` (for a $Q_c$ the same on both coordinates, and for one that differs between them and is correlated across them, whose gain blocks are then not symmetric), and `AOneCoordinateBlockAtATrackingIndex`. A model with another block, such as `blockwise(ConstantVelocity<...>{q}, RandomWalk<Bias>{b})`, doubles, though the closed form would serve its kinematic part.

**The checks of the result.** $C$ needs $R^{-1}$, so the measurement noise must be positive definite: a sensor with no noise on one coordinate is `NotPositiveDefinite` (`RefusesMeasurementNoiseThatIsNotPositiveDefinite`), and so is a closed form's $Q_c$ with a negative eigenvalue beyond rounding (`RefusesNoisesThatAreNotPositive`). The remedy for the first is a small noise on the coordinate. Where the measurements leave the covariance unbounded, the doubling can stall: on a position measured only through its velocity, the variance grows as the cube of the cycles, and by about doubling 60 rounding has lost its growth, so that the doubling settles on a matrix with negative variances. The result is therefore checked to be a limit, with no variance negative and one cycle of the filter from it returning it within the tolerance, and the stalled matrix fails; the default of 40 doublings ends before the stall, with `NotConverged` (`DoesNotConvergeWhereTheMeasurementsDoNotBoundTheCovariance`).

Then every result, closed or doubled, is checked for stability. The filter's error is carried from cycle to cycle by $M = F (I - K H)$. The check squares $C_0 = M / (1 + \delta)$, $\delta$ the tolerance, $C_{j+1} = C_j^2$, until its largest entry falls below $2^{-20}$ of $C_0$'s, which is stable, or rises above $2^{20}$ times it or leaves the finite numbers, which is `Unstable`; reaching `maxDoublings` squarings, when $\rho(M)$ is within rounding of $1 + \delta$, is stable. A mode with $|\lambda| = 1$, such as a `Constant` block's, grows at most as a power of the step count, which $(1 + \delta)^N$ overtakes, so it is accepted. It needs only products, so #58's compile-time path can make the same check. The case it exists for is a mode that grows and that no process noise reaches: from $Q$ its gain is zero, the filter's error in it grows without bound, and one cycle returns the matrix, so the limit check passes it. `IsUnstableWhereAVelocityIsNotCorrected` gives `ConstantVelocity` a density of zero on one velocity coordinate, whose position then drifts uncorrected, and finds `Unstable` from the closed form and from the doubling alike.

Two cases have no gain worth fixing, and the function says so differently:

```cpp
// A position that only its velocity's measurement constrains: its variance grows at every step.
auto const doppler = measurementModel(affine(on<Velocity>(Eigen::Matrix2d::Identity())), additiveNoise(R));
auto const unbounded = steadyState<State>(motion, doppler);
// unbounded.has_value(): false; unbounded.error() == SteadyStateError::NotConverged

// A block that no process noise reaches: Constant<Offset>, read by the sensor beside the position.
// withConstant->gain(), 5 by 2: the four rows of K above, and a last row of zeros
```

The second is right and may surprise. A Kalman filter on a constant, from any prior, has a variance that falls as one over the number of updates, so its gain goes to zero and it stops correcting the block. The recursion starts from no uncertainty, so it is at that limit from its first doubling (`GivesNoGainToABlockNoNoiseReaches`). Its mode has $|\lambda| = 1$, so the stability check accepts it.

**Inputs.** The process model's inputs follow the sensor, in any order, matched to its `reads()` by tag as `propagate()` matches them [propagation-inputs]. $F$ is read as the cross-covariance of a propagation from an identity covariance, and $Q$ as the covariance of one from none, both with the inputs, which is exact for a model affine in what it reads: a sure input moves no covariance, and an uncertain one adds its $G \Sigma_u G^T$ to $Q$ (`TakesTheCallsInputs`). Q12's answer also had an input of the sensor's add to $R$; the sensor is `affine(H)` alone, which reads no input, so none reaches it. A call with inputs doubles, even where its model has a closed form.

What the function accepts is checked at compile time (§7): a fixed step, from `fixedStep()` or a `FixedStepModel`, propagated by `Linearized`, of a model affine in everything it reads, as the built-in models and a model of `affine()` alone are; and a sensor of `affine()` alone, with additive Gaussian noise of one component. Two sensors observed in the same cycle would be one model, by `blockwise()`, which needs each to name its output with `writes()`; no test has run `steadyState()` on one.

The test `SteadyState.EqualsTheKalmanFilterOnceItHasConverged` runs a `KalmanFilter` for 2000 steps from a wide prior and finds its covariances before and after the update within $10^{-10}$ of the steady state's. How fast it gets there, from variances of 100 and 25, as the largest difference of its propagated covariance from the steady one over the steady one's largest entry:

| Steps | 1 | 2 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|---|
| Relative difference | 85.2 | 18.8 | 0.82 | 0.017 | $5.5 \times 10^{-5}$ | $5.1 \times 10^{-10}$ |

## 3. The filter

```cpp
auto filter = FixedGainFilter{State{}, motion, Eigen::Vector4d::Zero()};
filter.propagate();
auto const updated =
    filter.update(observe(std::cref(steady->gain()), std::cref(steady->innovationCholesky()), radar, z));
// updated.accepted, updated.residual, updated.nis: a FixedGainUpdate
filter.state();  // the estimate
```

With the factorization of $S$, the update returns a `FixedGainUpdate`: `accepted`, the residual $r = z \boxminus h(x)$ at the estimate before the update, and its NIS $r^T S^{-1} r$. A `NisMonitor` takes it as `monitor.add(updated.nis, updated.residual.size())`, and a `reductions::gate()` after the measurement decides on the NIS before the estimate is written (§4). The policy is `Collapse`, `Select`, or a `Gate` over one; the update has one outcome, so the others do not compile. `observe()` asserts that the factorization is positive definite [value-preconditions], so an update cannot fail, and none returns a `std::expected` [fallible-steps]; `steadyState()` never gives another.

`std::cref()` makes the measurement refer to the gain and the factorization; without it, both are copied into each measurement. `HoldsItsGainByCopyOrByReference` checks that the two spellings give the same update, bitwise.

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

The two agree once the Kalman filter's gain has converged, at the rate of §2's last table. In the first steps they differ: the fixed-gain filter applies the converged gain from its first update, and the Kalman filter, with its wide prior, starts with gains near one. Here both start near the truth, so the Kalman filter follows the noise of the first measurements and the fixed-gain filter is the closer at steps 1 and 2. No run from a start far from the truth was compared. GCC draws other normals from one seed [random-draws] and shows the same pattern with other numbers (1.17, 2.80, 0.839, 0.081, 0.0036, $9.3 \times 10^{-6}$, and $2.5 \times 10^{-13}$ in the first column). `FixedGainFilter.EqualsTheKalmanFilterOnceItHasConverged` starts the fixed-gain filter at a converged Kalman filter's mean and finds the estimates within $10^{-9}$ and the NIS within $10^{-8}$ over 200 steps; the page's test starts a Kalman filter at `updatedCovariance()`, where its covariance never moves, and finds the two filters' estimates within $10^{-12}$.

The filter reports no covariance. After its first steps, on the model the gain was designed for, its error has the steady state's, so a NEES test builds the Gaussian from the two:

```cpp
auto const estimate = GaussianParams<State>{filter.state(), steady->updatedCovariance()};
monitor.add(truth, estimate);
```

Over 500 runs, each started 3 units from the truth in one coordinate, the NEES after 60 steps averages 1.02 per degree of freedom and `verdict(0.999)` is `Consistent`. The same runs read after 3 steps average 2.16, and the verdict is `Overconfident` (GCC: 1.02 and 2.26, the same verdicts). That is the first decision in numbers: the steady state's covariance is a statement about the filter after its first steps. The NIS has the same limit: over steps 41 to 400 of the table's run it averages 0.996 per degree of freedom and is consistent. The same transient decides where a gate can go: before the starting error has decayed, $S$ understates the innovations, so a gate refuses the measurements that would bring the estimate in and the filter diverges. [fixed_gain.cpp](../../examples/fixed_gain.cpp) gates only after 30 steps; gating from the start, it diverged.

A steady state belongs to one schedule: a propagation over the model's step, then an update by the sensor it was computed for, every cycle. Ordinary use departs from it: the starting error is not the steady state's, a propagation with no update (a coast through a missed measurement) moves the error away from it, and a plain process model propagates over any step. The filter enforces none of it, and need not, since a user of a fixed gain has already accepted that its optimality holds only on that schedule. Updates by several sensors, each with a gain computed for it alone, are allowed too, and are a composition that no source analyzes [published-compositions]: on that schedule the Kalman filter's gains are periodic at best (the periodic Riccati equation), not one per sensor. `steadyState()`, the class comment, and the user's page say so, the library makes no claim on such a filter's error or stability, and no example, page, or comment shows one. Sensors observed together each cycle are one sensor by `blockwise()`, with one steady state, which is fine to show (Q20).

A filter that starts with the Kalman filter and continues with a fixed gain is two filters, the second made from the first's mean when the caller decides the first has converged: `FixedGainFilter{State{}, motion, kalman.state().mean()}`.

A process model made by `fixedStep()` is bound to the state's space as every filter binds one [fixed-step-models], to a `FixedStepModel` with no cache (§9): the filter reads neither $Q$ nor $F$. A filter over a fixed step has `propagate()` and `propagate(Steps{n})`, and one over a plain process model has `propagate(dt)`; `PropagatesOverAFixedOrAGivenStep` checks the three against each other. Inputs of the call go to the model as `Emrys::propagate()` passes them: a sure one as it is, an uncertain one at its mean. The propagation calls the model's function; whether a cached $F$ would be faster on an affine model is for the benchmark row.

`std::cout << filter` prints the filter's name and its estimate (`Describes`), and its steps allocate nothing, with a gain and a factorization, with `Rows`, and on a bounded state with a gain sized by the bound (`tests/allocation.cpp`). In `float`, `steadyState<State, float>()` and a filter given a `float` vector hold no `double` (`InFloat`); the default tolerance there is $1.2 \times 10^{-4}$.

## 4. Gains by hand

A gain of the caller's is a matrix over the whole state, or a matrix per block:

```cpp
Eigen::Vector4d const mean{1.0, 2.0, 0.5, -0.5};
Eigen::Vector2d const z{1.4, 1.1};
auto filter = FixedGainFilter{State{}, motion, mean};

Eigen::Matrix<double, 4, 2> const k{{0.5, 0.0}, {0.0, 0.5}, {0.2, 0.0}, {0.0, 0.2}};
Eigen::Vector2d const residual = filter.update(observe(k, radar, z));
// residual: 0.4 -0.9
// filter.state(): 1.2 1.55 0.58 -0.68

// the same gain by rows, from the same start: 1.2 1.55 0.58 -0.68
auto const rows = Rows{on<Position>(0.5 * Eigen::Matrix2d::Identity()), on<Velocity>(0.2 * Eigen::Matrix2d::Identity())};
```

A matrix has a row per difference coordinate of the state and a column per coordinate of the residual, asserted when an update applies it. `Rows` gives the gain as `affine()` gives a linear model's matrix, a matrix per block placed with `on<Block>()`. A block that is not named is not corrected, so one gain serves every state that has the blocks it names; `AnAlphaBetaGainCorrectsThePositionAndTheVelocity` applies a gain over a position and a velocity to a state that also holds a bias, which stays as it was.

Such a gain states no noise, so its update has no NIS and returns the residual alone, the measurement's difference vector, not in a `std::expected`, since nothing in it can fail. A `Gate` on it does not compile. A gain chosen by hand that has an $S$ to go with it, as one designed elsewhere may, takes `observe(k, factoredS, model, z)` with `CholeskyFactorization<Eigen::Matrix2d>{s}`, checked by `isPositiveDefinite()` before the call, and then has the NIS and the gate:

```cpp
auto const refused = filter.update(
    observe(std::cref(steady->gain()), std::cref(steady->innovationCholesky()), radar, Eigen::Vector2d{40.0, -30.0}),
    reductions::gate(0.99));
// refused.accepted: false; refused.nis: 1676.82
// filter.state(): 1 2 0.5 -0.5, as it was
```

A factorization that is not positive definite is a precondition: `observe()` asserts it (`AnIndefiniteInnovationCovarianceIsAPrecondition`).

## 5. The alpha-beta gains

The alpha-beta filter corrects a position by $\alpha$ times the position residual and its velocity by $\beta / T$ times it, for the step $T$; the alpha-beta-gamma filter adds an acceleration, corrected by $\gamma / T^2$ times it.

```cpp
auto const gain = alphaBeta<Position, Velocity>(AlphaBetaCoefficients{.alpha = 0.5, .beta = 0.2}, dt);
auto filter = FixedGainFilter{State{}, motion, Eigen::Vector4d{1.0, 2.0, 0.5, -0.5}};
filter.propagate();
Eigen::Vector2d const residual = filter.update(observe(gain, radar, Eigen::Vector2d{1.9, 1.2}));
// residual: 0.65 -0.55
// filter.state(): 1.575 1.475 0.76 -0.72
```

The gain is a `Rows` of two multiples of the identity, over two blocks of the same fixed number of coordinates (`AGainOfCoefficientsIsRowsOfTheBlocks`). It has no innovation covariance, so the update returns the residual. `alphaBeta()` asserts that the coefficients make the filter stable on a constant-velocity propagation: the characteristic polynomial of its error is $z^2 + (\alpha + \beta - 2) z + (1 - \alpha)$, whose roots are inside the unit circle exactly when $\alpha > 0$, $\beta > 0$, and $4 - 2 \alpha - \beta > 0$. `alphaBetaGamma<Position, Velocity, Acceleration>()` asserts only that its coefficients are positive. Coefficients that differ by coordinate are a `Rows` of diagonal matrices, which `alphaBeta()`'s documentation shows.

`alphaBetaCoefficients(TrackingIndex{index})` gives the coefficients of the tracking index $\Lambda = \sigma_w T^2 / \sigma_v$ of [Kalata (1984)](../reference/bibliography.md#kalata1984), and `alphaBetaGammaCoefficients()` those of [Gray and Murray (1993)](../reference/bibliography.md#gray1993). Neither paper was read. The formulas are those printed in [Alpha beta filter](https://en.wikipedia.org/wiki/Alpha_beta_filter), which does not state the model they are derived for. The tests find it: with $\Gamma = (T^2 / 2, \; T)^T$ and $Q = \sigma_w^2 \, \Gamma \Gamma^T$, an acceleration held constant over each step and independent from step to step, and a position measurement of variance $\sigma_v^2$, the coefficients equal `steadyState()`'s gain to $10^{-9}$ at indices from 0.01 to 10; and so do the alpha-beta-gamma ones with $\Gamma = (T^2 / 2, \; T, \; 1)^T$, under the factor $\gamma / T^2$. `AnAlphaBetaFilterOfATrackingIndexHasTheSteadyStateError` runs the filter on that model, written with its matrices, and finds its mean squared position error over a long run within 10% of the steady state's updated variance.

That model is not the built-in blocks'. `ConstantVelocity` and `ConstantAcceleration` are white noise in continuous time, discretized exactly [continuous-time-noise]. With $\sigma_v = 3$, and the block given the spectral density $\sigma_w^2 T$, which adds the same velocity variance per step:

| Index | Model | $\alpha$ | $\beta$ |
|---|---|---|---|
| 0.1 | held acceleration, and `alphaBetaCoefficients()` | 0.36 | 0.08 |
| 0.1 | `ConstantVelocity`, by `steadyState()` | 0.360592 | 0.079963 |
| 1 | held acceleration, and `alphaBetaCoefficients()` | 0.75 | 0.5 |
| 1 | `ConstantVelocity`, by `steadyState()` | 0.756738 | 0.493216 |

The two models differ in one number. For $F = \begin{pmatrix} 1 & T \\ 0 & 1 \end{pmatrix}$, a position measurement of variance $r$, and any noise $Q$, write $s = p^-_{11} + r$, so that $\alpha = p^-_{11} / s$ and $\beta / T = p^-_{12} / s$, and eliminate the covariance from the Riccati equation. The three equations of the steady state reduce to two:

$$ \frac{\beta^2}{1 - \alpha} = L^2 = \frac{q_{22} T^2}{r}, \qquad
   \alpha^2 + \alpha \beta - 2 \beta = c \, \beta^2, \quad c = \frac{q_{11} - q_{12} T}{q_{22} T^2}. $$

The held acceleration has $c = -1/4$, `ConstantVelocity` has $c = -1/6$, and $c \ge -1/4$ for any positive semidefinite $Q$. With $u = \sqrt{1 - \alpha}$ and $\beta = L u$ the two are the palindromic quartic $u^4 - L u^3 - (2 + c L^2) u^2 - L u + 1 = 0$, a quadratic in $u + 1/u$:

$$ u + \frac{1}{u} = \frac{L + \sqrt{(1 + 4 c) L^2 + 16}}{2}, \qquad \alpha = 1 - u^2, \qquad
   \beta = L u. $$

At $c = -1/4$ this is Kalata's formula written another way, and `alphaBetaCoefficients()` computes it so, avoiding the cancellation of $(4 + \Lambda - \sqrt{8 \Lambda + \Lambda^2}) / 4$ at large indices. At $c = -1/6$ it is `ConstantVelocity`'s, which `steadyState()`'s closed form uses per decoupled coordinate (§2): at index 1 it gives 0.756738 and 0.493216, the table's row. The derivation is mine; no source read states it. It is an equivalent computation of the doubling's result [published-compositions], the steady state of Kalman (1960) in closed form, so it needs no source of its own (Q9), and the tests check it against the doubling.

## 6. Spaces and models that are not linear

The residual is formed in the measurement space and the correction applied in the state's, by the spaces' own `minus()` and `plus()`, so an angle wraps (`FormsTheResidualInTheMeasurementSpace`):

```cpp
struct Heading : RadiansPi<1> {};
struct TurnRate : Linear<1> {};
struct Compass : RadiansPi<1> {};
using Turning = Composite<Heading, TurnRate>;

auto const turning = fixedStep(ConstantVelocity<Heading, TurnRate>{0.01}, dt);
auto const compass = measurementModel(affine(on<Heading>(Eigen::Matrix<double, 1, 1>{1.0})), outputSpace(Compass{}),
                                      additiveNoise(Eigen::Matrix<double, 1, 1>{0.01}));
auto const steady = steadyState<Turning>(turning, compass);
// steady->gain(): 0.568659 0.464403

auto filter = FixedGainFilter{Turning{}, turning, Eigen::Vector2d{pi - 0.05, 0.0}};
Eigen::Matrix<double, 1, 1> const reading{-pi + 0.15};
auto const updated =
    filter.update(observe(std::cref(steady->gain()), std::cref(steady->innovationCholesky()), compass, reading));
// updated.residual: 0.2, across the seam; heading after the update: -3.07786, in [-pi, pi)
```

Neither step of the filter needs a linear model. The propagation is the process model's function at the estimate, and the update evaluates the measurement model's function there, moved by the mean of its additive noise. With a gain that does not depend on the state, on models that do, it is the constant-gain extended Kalman filter of [Safonov and Athans (1978)](../reference/bibliography.md#safonov1978), whose abstract was read and whose paper was not. `steadyState()` computes no gain for such a model; a caller who wants one linearizes the models at an operating point and gives `steadyState()` the matrices, as `fixedStep(processModel(affine(F), additiveNoise(Q)), dt)` and `measurementModel(affine(H), additiveNoise(R))`. No test runs the filter on a nonlinear model yet.

## 7. What misuse looks like

Each of these is a `static_assert` or a concept with a negative compile test. The messages below are the source's; the compilers' full errors are printed again from this commit before the review closes.

- **Another filter given a gain measurement** (`KALMAN_UPDATE_FIXED_GAIN`): a `GainMeasurement` is not a `Measurement`, so the update's constraint fails, and the error is the concept's. No message of the library's names the fixed-gain filter there, which is the price of refusing by type (Q8).
- **The filter given a measurement observed with a method** (`FIXED_GAIN_NO_GAIN`): "a FixedGainFilter's update applies the gain its measurement brings: observe(K, model, z), or observe(K, factoredS, model, z)".
- **A gate without $S$** (`FIXED_GAIN_GATE_WITHOUT_NIS`): "a Gate tests the NIS, which a gain without its innovation covariance does not give: observe(K, factoredS, model, z)".
- **A policy with more than one outcome** (`FIXED_GAIN_POLICY`): "a FixedGainFilter's update has one outcome and takes Collapse, Select, or a Gate over one of them".
- **A model known by its likelihood alone, and mixture noise** (`FIXED_GAIN_LIKELIHOOD`, `FIXED_GAIN_MIXTURE_NOISE`): the update needs the model's function to form the residual, and takes noise of one component, since one gain corrects for one hypothesis of the noise.
- **Arguments of a covariance's update in a gain measurement** (`FIXED_GAIN_CONSIDER`, `FIXED_GAIN_UPDATE_FORM`, `FIXED_GAIN_REPAIR`): "a fixed gain already says how much each block is corrected: leave a block out of the gain's Rows, or zero ..." for `consider()`; a fixed gain's update writes no covariance and factorizes no innovation covariance, so it takes no update form and no repair.
- **`steadyState()`'s models** (`STEADY_STATE_FREE_STEP`, `STEADY_STATE_NOT_AFFINE`, `STEADY_STATE_NONLINEAR_SENSOR`, `STEADY_STATE_MIXTURE_NOISE`): "steadyState() takes a process model over one fixed step, fixedStep(model, dt): a steady state belongs to a step that never changes"; a process model affine in everything it reads, propagated by `Linearized`; a sensor of `affine()` alone; additive Gaussian noise of one component.
- **Alpha-beta blocks of different sizes** (`ALPHA_BETA_BLOCK_SIZES`, `ALPHA_BETA_GAMMA_BLOCK_SIZES`).
- **A `FixedStepModel`'s cache it does not hold** (`FIXED_STEP_NOISE_NOT_HELD`, `FIXED_STEP_TRANSITION_NOT_HELD`, `FIXED_STEP_CACHES_OVER_DYNAMIC_SPACE`), §9: "the model holds no process noise to read: name it, FixedStepModel{model, space, dt, stepCaches<StepCaches::Noise>}", the same for the transition, and for a space sized at run time "a FixedStepModel over a space sized at run time has no space to compute a cache it lacks over: name the caches the filter reads, FixedStepModel{model, space, dt, stepCaches<...>}".

## 8. Cost

One run before the rework, not a benchmark: 2,000,000 propagations and updates of the 4-state example with Clang at `-O2` with `NDEBUG`, three times, in nanoseconds per propagation and update.

| | `KalmanFilter` | `FixedGainFilter`, gain with $S$ | gain without $S$ |
|---|---|---|---|
| ns per step | 118 to 122 | 42 to 46 | 43 to 47 |

The update with $S$ then also computed a log-likelihood, from a cached $\log |S|$; it now computes the NIS alone. The ratio should grow with the state's size, since the Kalman filter's work is cubic in it and the fixed-gain filter's is the models' own and one product by the gain. No claim in the headers or the user's page rests on these numbers; the benchmark row decided in Q13 is what would back one, and it is not built.

## 9. Fixed-step models hold no cache by default

This section's change is no longer part of the filter: it was taken out on 2026-12-12 as its own change, "Name a FixedStepModel's caches, none by default", so that the shelved filter breaks nothing when it returns. That change also makes a filter whose model type is named by hand fail to compile without the transition its form reads, where it relinearized at every step, and amends [fixed-step-models]; `FixedStepModel::FixesTransition` and `CachesTransition` split as below. The filter's branch is on top of it.

Q7's answer bound the fixed-gain filter's step as every filter's is, and to let it hold nothing, `StepCaches` gained `Noise` ($Q$) and `Transition` ($F$, where the model fixes it) beside `NoiseRoot` and `TransitionInverse`. Each form names what its fixed-step propagation reads (`internal::stepCachesRead`): `Noise | Transition` for the covariance, information, and U-D forms, with `NoiseRoot` for the square-root and U-D forms and `TransitionInverse` for the square-root information form; a filter binds `fixedStep()`'s result to a `FixedStepModel` with those, and the fixed-gain filter with `None`.

The default of `FixedStepModel` itself, for a model built by hand, became `None` too, so `FixedStepModel{model, State{}, dt}` computes neither $Q$ nor $F$. A filter given it adds what its form reads, converting it once at construction; the free `propagate(prior, model)` and `propagateJoint(prior, model)` compute what they read for the call where the model lacks it, with the same results. A model names its caches by a last constructor argument its type is deduced from: `FixedStepModel{model, State{}, dt, stepCaches<StepCaches::Noise | StepCaches::Transition>}`, also after a method. Reading `noise()` or `transition()` from a model that lacks them fails to compile with a message naming that argument, and so does a filter given a model over a space sized at run time without the caches it reads, since the conversion has no space to compute them over. `FixedStepModel::FixesTransition` says whether the model's transition is fixed, apart from whether it is cached. The changelog states the break.

Two smaller changes came with it in the rebase onto `next`: the conversion that moves a model ([moved-models], from `next`) computes a missing $Q$ or $F$ from the model it moved in, and moves $Q$ where both models hold it; and the U-D form, which `next` added after this branch began, names `Noise | Transition` as the other forms do, since its fixed-step propagation reads `transition()` and `noise()`.

What the default costs showed in the rebase. The library's own tests read `noise()` or `transition()` from a model built by hand at about 30 sites, as a quick way to get the step's $Q$ or $F$: each now names its caches. Four static assertions of `CachesTransition` on a bare model meant "the transition is fixed" and now assert `FixesTransition`. One user's page, [smoothers.md](../smoothers.md)'s backward simulation, reads both, and gained two lines:

```cpp
using enum Emrys::StepCaches;
auto const caches = Emrys::stepCaches<Noise | Transition>;
auto const step = Emrys::FixedStepModel{motion, State{}, dt, caches};
```

> **Q18.** Is the default of `None` for a model built by hand worth what it costs? What it buys is narrower than Q7's answer assumed: a filter's deduction guide adds its own needs to whatever a given `FixedStepModel` holds (`internal::BoundStep`), and a `FixedGainFilter` binds `fixedStep(model, dt)` with `None` under either default, so the default saves computing and holding $Q$ and $F$ only for a model built by hand and then given to a `FixedGainFilter`, or held outside any filter; those are two matrices computed once, not work per step. What it costs is the reading above: a hand-built model's `noise()` and `transition()` stop compiling without `stepCaches<...>`, which 30 test sites and one user's page did, and a breaking change in the changelog. The alternative keeps `Noise | Transition` as the default, so that `FixedStepModel{model, State{}, dt}` reads as before, and leaves `stepCaches<StepCaches::None>` for the caller who wants a model with nothing; the fixed-gain filter is unaffected, since it binds `fixedStep()`'s result itself. The `Noise` and `Transition` values, `stepCaches<...>`, `FixesTransition`, and the free propagation's computing what a model lacks are useful under either default and would stay.
>
> Decided (2026-12-12): keep `None`. A model built by hand holds what it names, and the break stands as the changelog states it.

## 10. Smaller notes

- **Sources not read.** Kalata (1984) and Gray and Murray (1993) are cited through the page that prints their formulas, and Safonov and Athans (1978) through its abstract. The doubling is implemented from §2 of Guo, Chu, Liang, and Lin (2020), the sections that state it, and credits Chu, Fan, Lin, and Wang (2004), which was not read. `steadyState()`'s comment links the algebraic Riccati equation's page and states no condition for convergence, because no source read states one; what §2 says of the two failing cases is what the tests show.
- **The square-root forms.** `steadyState()` works on covariances. A steady state has no conditioning problem that a root would cure at these sizes, and none was looked for.
- **`propagatedCovariance()`.** `SteadyState`'s $P^-$ was `predictedCovariance()` until the rebase, renamed under [propagation-vocabulary] with the filter's `propagate()`.
- **The class comment's spelling.** `FixedGainFilter`'s and `GainMeasurement`'s examples write `steadyState(State{}, motion, radar)`, and `steadyState()`'s own and the user's page `steadyState<State>(motion, radar)`; both are right, and the second is the one to show first for a fixed-size state.

## Questions

1. ~~**Q1.** `Point`: its name, its header, and whether `state()` returns it or the vector.~~ Decided: no `Point`; the filter holds the space, and its state is the vector.
2. ~~**Q2.** An update by a gain without $S$ returns a `FixedGainUpdate`, against [update-outcomes].~~ Decided: it returns the bare residual.
3. ~~**Q3.** An update with $S$ copies $S$ into its result.~~ Decided: a plain result with no copy of $S$ and no log-likelihood; $S$ comes factorized (Q14).
4. ~~**Q4.** `SteadyStateError` beside `NumericError`.~~ Decided: it stays its own enumeration.
5. ~~**Q5.** The recursion's start, and the check that the result is a limit.~~ Decided: no starting covariance; `SteadyStateError::Unstable` by squaring the closed loop.
6. ~~**Q6.** A gain is copied into each measurement unless given by `std::cref()`.~~ Decided: as every argument of `observe()`; the documentation shows `std::cref()`.
7. ~~**Q7.** The filter holds `fixedStep()`'s result unbound.~~ Decided: it binds it with no cache; `StepCaches` names $Q$ and $F$ (§9, Q18).
8. ~~**Q8.** Which other updates refuse a fixed-gain measurement.~~ Decided: all, by its type, `GainMeasurement`.
9. ~~**Q9.** Sources for the closed forms, `ConstantAcceleration`, the factor on $\gamma$, and the coefficients' spelling.~~ Decided: an equivalent computation; none yet; $\gamma / T^2$; the structs stay.
10. ~~**Q10.** Alpha-beta coefficients per coordinate.~~ Decided: none; a `Rows` of diagonal matrices.
11. ~~**Q11.** Upkeep, printing, allocation cases, an example, and a recursion for a bank of filters.~~ Decided: printing, allocation cases, and an example; no upkeep; no recursion.
12. ~~**Q12.** Inputs of a call in `steadyState()`.~~ Decided: by tag, with the options first.
13. ~~**Q13.** A benchmark row.~~ Decided: host and Cortex-M; WPILib as #35's outside library; SciPy for reference values. Not built.
14. ~~**Q14.** `SteadyState::gain()` and `FixedGain::gain()`.~~ Decided: no `FixedGain`; `observe()` takes $K$, and $S$ as a `CholeskyFactorization`.
15. ~~**Q15.** The built-in blocks' matrices as constants.~~ Moved to #58.
16. ~~**Q16.** `fixedGain(K, S)` as a constant.~~ Moved to #58.
17. ~~**Q17.** `alphaBeta(block, dt, R)`, the refusal of a singular $R$, and a random walk's closed form.~~ Decided: the closed forms are `steadyState()`'s; the refusal stays.
18. ~~**Q18.** `FixedStepModel`'s default of `None` for a model built by hand, against `Noise | Transition` (§9).~~ Decided: `None` stays.
19. ~~**Q19.** The place of the space among the constructor's arguments, and a space given as a template argument (§1).~~ Decided: an instance, first: `FixedGainFilter{space, model, state}`.
20. ~~**Q20.** Coasting and updates by several sensors, each with its own gain, off the schedule a steady state was computed for (§3).~~ Decided: allowed and documented as a composition with no source and no claim; no example shows several sensors.
