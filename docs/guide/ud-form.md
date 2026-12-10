# The U-D form

Review notes on the fifth form of the Gaussian and the filter over it: a mean and the factors $U$ and $D$ of the covariance, $\Sigma = U D U^T$, with $U$ unit upper triangular and $D$ diagonal. The document covers the parameters type and its conversions, the three kernels the form is built on, the filter's two steps, the accuracy the form buys beside the covariance and square-root forms, and what a misuse looks like. Questions are marked **Q*n*** and collected at the end.

Headers reviewed: `Core/UdFactorization.h`, `Distributions/UdGaussian.h`, `Models/UdSteps.h`, and `Filters/UdKalmanFilter.h`, with the trait `rootTriangle` in `Distributions/GaussianForm.h` and the code that reads it in `SqrtGaussian.h`, `SqrtInfoGaussian.h`, and `Divergence.h`, and the form's `ComponentTraits` and the input it gives in `Models/Linearization.h`. Tests: `tests/Core/ud_factorization.cpp`, `tests/Distributions/ud_gaussian.cpp`, `tests/Distributions/component.cpp`, `tests/Models/transform.cpp`, `tests/Filters/mixture_filter.cpp`, `tests/Filters/ud_filter.cpp`, `ud_filter_methods.cpp`, and `ud_filter_attitude.cpp`, and the cases that name the form in `tests/Distributions/divergence.cpp`, `tests/printing.cpp`, `tests/allocation_forms.cpp`, and the `compile_errors.cpp` files.

Other documents own the pieces this one uses. The forms' shared accessors, their densities, and the names of roots are decided in [gaussian-forms], [form-densities], and [roots-and-factors]; the Kalman recursion and its filters in [filters-and-recursions]; and the linearization every form folds in, in [linearization-forms] and [covariance-update-forms]. This document says what the U-D form does with them.

Every example was compiled and run with Clang 21 and GCC 14 on Linux against the branch `ud-form`, off `next` of 2026-12-10, and the outputs in comments are the printed results; the two compilers print the same digits throughout. The scratch program is outside the repository. Where an example has a hand computation, the text gives it.

## Decisions so far

These are recorded in decisions.md and taken as given here.

- **[gaussian-forms]: the form is a parameters type of its own with the accessors every form has.** `UdGaussianParams` keeps $U$ and $D$ as its invariant and derives the covariance, the precision, and the two roots on request. A failure is a `GaussianError`, never a silent repair.
- **[gaussian-forms]: no one triangle for every root.** The decision rejects a root that costs a factorization to give in a fixed triangle, so this form's `covarianceRoot()` is $U D^{1/2}$ and its `precisionRoot()` is $D^{-1/2} U^{-1}$, both upper triangular, where the covariance and square-root forms' are lower triangular.
- **[roots-and-factors]: the stored pair is `ud()`.** It is neither a root nor a factor in that decision's senses, and prose calls $U$ and $D$ the factors of the factorization $U D U^T$, as the literature does.
- **[form-densities]: generic code reads a form through `toDensity()`.** `UdGaussian` is `FormGaussian<UdGaussianParams>`, with what the other forms' densities have.
- **[filters-and-recursions]: the filter is a `KalmanFilter` over the form, spelled space first.** `UdKalmanFilter` is a derived class with nothing added, as `SqrtKalmanFilter` is, so that its arguments deduce on every compiler.
- **[fixed-step-models]: a fixed-step model keeps only the caches its filter's form reads.** The U-D filter reads the root of the noise, `StepCaches::NoiseRoot`, as the square-root filter does.
- **[innovation-cholesky], [update-outcomes]: an update that can't be made returns the error with the state unchanged,** and a gate decides before the state is written.

## 1. The form: `UdGaussianParams`

The parameters are a mean, a unit upper-triangular $U$, and the diagonal of $D$ as a vector. `toUd()` gives them from any other form.

```cpp
struct Pair : Linear<2>
{};

Eigen::Matrix2d const cov{{4.0, 2.0}, {2.0, 3.0}};
auto const g = GaussianParams<Pair>{Eigen::Vector2d{1.0, -1.0}, cov};
auto const ud = toUd(g).value();
std::cout << ud.unitUpper() << "\n" << ud.diagonal().transpose() << "\n";
//        1 0.666667
//        0        1
// 2.66667       3
std::cout << ud.covariance().value() << "\n";
// 4 2
// 2 3
std::cout << ud.covarianceRoot().value() << "\n";
// 1.63299  1.1547
//       0 1.73205
std::cout << ud.precisionRoot().value() << "\n";
//  0.612372 -0.408248
//         0   0.57735
std::cout << toSqrt(ud).value().root() << "\n";
//       2       0
//       1 1.41421
std::cout << ud << "\n";
// U-D Gaussian of dimension 2
//   mean: 1 -1
//   covariance:
//     4 2
//     2 3
```

By hand, the factorization works from the last column: $d_2 = p_{22} = 3$, $u_{12} = p_{12} / d_2 = 2/3$, and $d_1 = p_{11} - d_2 u_{12}^2 = 4 - 4/3 = 8/3$. The covariance root is $U D^{1/2}$, whose second column is $\sqrt{3}\,(2/3, 1)$.

`toUd()` of a covariance form factorizes its covariance with `udFactorize()`. Of a square-root or information form it takes `covarianceRoot()` and runs the modified weighted Gram-Schmidt algorithm on it with unit weights, so the covariance is never formed; an information form's root lives at its reference, and on a space with a reset Jacobian it is carried to the mean first [covariance-reset], as `toSqrt()` carries it. In the other direction `toGaussian()`, `toSqrt()`, `toInfo()`, and `toSqrtInfo()` take the form through the accessors: `toSqrt()` triangularizes $U D^{1/2}$ to the lower-triangular root, and `toSqrtInfo()` takes $D^{-1/2} U^{-1}$ as it is, since it is already upper triangular.

The accessors fail as the factors allow. A zero in $D$ is a valid state, a direction with no variance, so `covariance()` and `covarianceRoot()` never fail, while `precision()`, `precisionRoot()`, and `toDensity()` return `GaussianError::NotPositiveDefinite`:

```cpp
auto const flat =
    UdGaussianParams<Pair>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity(), Eigen::Vector2d{1.0, 0.0}};
flat.covariance().has_value();                                        // true
flat.precision().error() == GaussianError::NotPositiveDefinite;       // true
flat.toDensity().error() == GaussianError::NotPositiveDefinite;       // true
```

A negative entry of $D$ is a programmer error and asserts in the constructor and in `setUd()`: no step of the filter can produce one, so it can only come from the caller. The constructor and `setUd()` read the part of $U$ above its diagonal and write the ones and zeros of the rest, so a caller may pass a matrix with anything there. `factorize()` caches the log-determinant, $\sum_j \log d_j$, and has no overload that takes a repair.

The density has what the other forms' have. Its whitening solves with $U$ and divides by $D^{1/2}$, and a draw multiplies normals by $D^{1/2}$ and then by $U$:

```cpp
ud.toDensity().value().logDensity(Eigen::Vector2d::Zero());   // -3.5651
g.toDensity().value().logDensity(Eigen::Vector2d::Zero());    // -3.5651
```

`marginal<Path>()` returns a `UdGaussianParams` over the kept blocks, by the modified weighted Gram-Schmidt algorithm on the kept rows of $U$ with the weights of $D$, which again forms no covariance.

> **Q1.** [gaussian-forms] rejects one triangle for every root, so this form's two roots are upper triangular and the trait `hasUpperRoots<Form>` tells generic code which triangle it reads; `toSqrt()`, `toSqrtInfo()`, and the divergences branch on it where they branched on `isInfoForm`. Before this form the triangle followed from the two flags `IsInfoForm` and `IsSqrtForm`. Is a third constant the right spelling, or should each form state its triangle, for example `static constexpr auto RootTriangle = Eigen::Upper`, so that no code infers it?
>
> *Decided [gaussian-forms]: each form states its triangle as `RootTriangle`, with Eigen's constants, and `rootTriangle<Form>` reads it.*

> **Q2.** The stored pair is `ud()`, set by `setUd()`, and its type is `UdFactors`, with the functions `udFactorize()` and, internally, `udFactorsOf()`. The first names avoid "factor", which [roots-and-factors] gives two other senses, and the type and functions keep it, as the literature does. Is that split right, or should the type be `Ud` and the pair's parts stay `unitUpper` and `diagonal`?
>
> *Decided: the names stay.*

> **Q3.** The form is not a `Component` and not an `UncertainInput`: no `MixtureFilter` or `ImmFilter` runs over it, and a model can't take it as an input with uncertainty. The square-root form is both. A component needs the moments and a collapse, which this form could give at the cost of forming a covariance in the collapse; an input needs only a root, which it has. Should it be either?
>
> *Decided [gaussian-forms], [component-first]: both, as the square-root form is. The collapse forms no covariance: it folds each component's factors and its mean's deviation into the factors of the sum by the modified weighted Gram-Schmidt algorithm.*

## 2. The kernels

`Core/UdFactorization.h` holds three functions on Eigen matrices, with no space or distribution.

`udFactorize(matrix)` is the square-root-free Cholesky factorization of [Thornton (1976)](../reference/bibliography.md#thornton1976), Appendix A.1. It reads the lower triangle and returns a `UdFactors`, or `NumericError::NotPositiveDefinite` for a negative pivot. The source factorizes a positive definite matrix; here a pivot that is exactly zero leaves its column of $U$ zero above the diagonal, which is the factorization of a positive semidefinite matrix whose singular directions are exact, such as a noise covariance with a zero on its diagonal.

`biermanUpdate(factors, coefficients, variance, unweightedGain)` folds one scalar measurement $z = a^T x + v$, $v \sim N(0, r)$, into the factors, by the update of [Bierman (1977)](../reference/bibliography.md#bierman1977) as given in [Thornton (1976)](../reference/bibliography.md#thornton1976), Section 2.5. It returns the innovation's variance $\alpha = a^T P a + r$ and writes $\bar K = P a$, so the gain is $\bar K / \alpha$. The source takes $r > 0$; here $r$ may be zero, with the two quotients taken at their limits.

```cpp
auto factors = udFactorize(cov).value();
Eigen::Vector2d gain;
double const alpha = biermanUpdate(factors, Eigen::Vector2d{1.0, 0.0}, 1.0, gain);
// alpha: 5
// gain / alpha: 0.8 0.4
// factors.unitUpper:
//        1 0.181818
//        0        1
// factors.diagonal: 0.727273      2.2
// U D U^T:
// 0.8 0.4
// 0.4 2.2
```

By hand, with $a = (1, 0)$ and $r = 1$: $\alpha = p_{11} + r = 5$, the gain is $P a / \alpha = (4, 2) / 5$, and the posterior $P - P a a^T P / \alpha$ is $\begin{pmatrix} 0.8 & 0.4 \\ 0.4 & 2.2 \end{pmatrix}$, whose factors are $d_2 = 2.2$, $u_{12} = 0.4 / 2.2$, and $d_1 = 0.8 - 2.2\, u_{12}^2 = 8/11$.

`modifiedWeightedGramSchmidt(rows, weights)` returns the factors of $W D_w W^T$ for a wide $W$ and positive weights, the time update of [Thornton (1976)](../reference/bibliography.md#thornton1976), Section 3.3. It overwrites `rows`. With $W = [\,F U \;\; G\,]$ and the weights of $D$ beside the noise's variances, it propagates the factors:

```cpp
Eigen::Matrix2d const transition{{1.0, 1.0}, {0.0, 1.0}};
Eigen::Matrix<double, 2, 3> stacked;
stacked << transition * factors.unitUpper, Eigen::Vector2d{0.0, 1.0};
Eigen::Vector3d const weights{factors.diagonal(0), factors.diagonal(1), 0.5};
auto const propagated = modifiedWeightedGramSchmidt(stacked, weights);
// propagated.unitUpper:
//        1 0.962963
//        0        1
// propagated.diagonal: 1.2963    2.7
// F P F^T + Q:
// 3.8 2.6
// 2.6 2.7
// largest difference of U D U^T from it: 4.44089e-16
```

> **Q4.** The three kernels are public, in the namespace `Emrys`, where the triangularization the square-root forms are built on is internal. They are public because a user with a hand-written filter in U-D form has a use for exactly these, and because the tests check them against the source's equations one at a time. Should they be internal until someone asks?
>
> *Decided: the split stays. The triangular solve of fixed size takes `Eigen::UnitUpper` and `Eigen::UnitLower` without dividing by the diagonal, which the form's whitening and precision root use. A `udFactorize()` that updates a whole column at a time, as the Cholesky factorization of fixed size does, was measured slower than the entry-at-a-time loop at the sizes the fast path covers, and was not kept.*

## 3. The filter's steps

`UdKalmanFilter filter{model, *toUd(initial)}` is the `KalmanFilter` over the form. Both steps are in `Models/UdSteps.h`.

**Propagation** stacks $W = [\,F U \;\; C\,]$ and runs the modified weighted Gram-Schmidt algorithm with the weights of $D$ and of the noise's columns $C$. The noise's columns and weights are its own factors, $Q = U_Q D_Q U_Q^T$; a noise that `udFactorize()` refuses, which rounding can make of a singular one, falls back to its pivoted root with unit weights, so a process noise never fails the step. $F$ is the model's transition for a model that gives one, the Jacobian the model returns, or the Jacobian of the step under `Linearized`. Under a sigma-point method the points spread from the lower-triangular root of the covariance, $U D^{1/2}$ triangularized, which is the Cholesky factor the covariance form spreads by, and the weighted deviations of the propagated points are stacked with unit weights; an `Unscented` with a negative center weight goes through the formed covariance and its factorization, and is the one propagation that can fail.

**The update** takes the measurement's linearization, $r = H \delta + v$ with $v \sim N(0, S_0)$, from the measurement's own method [covariance-update-forms]. It factorizes $S_0 = U_R D_R U_R^T$ and multiplies the measurement by $U_R^{-1}$, which leaves components with the independent variances $D_R$ ([Ramos et al. (2022)](../reference/bibliography.md#ramos2022), Appendix III.D), then folds each row in by `biermanUpdate()`. The mean's step accumulates as $\delta \leftarrow \delta + \bar K_i e_i / \alpha_i$ with $e_i$ the scalar's innovation given those before it. The statistics come from the scalars: the NIS is $\sum_i e_i^2 / \alpha_i$ and the log-determinant of the innovation covariance is $\sum_i \log \alpha_i$, since $U_R$ has unit determinant. On a space with a reset Jacobian $G$ the factors are carried to the new mean by the algorithm on $G U$ with the weights of $D$ [covariance-reset].

The filter equals `KalmanFilter` to rounding. Fifty steps of a constant-velocity model with a position fix under `Unscented`:

```cpp
auto kalman = KalmanFilter{model, initial};
auto filter = UdKalmanFilter{model, toUd(initial).value()};
for (int k = 0; k < 50; ++k)
{
    Eigen::Vector2d const z{1.0 * k + 0.3 * std::sin(1.0 * k), 0.5 * k - 0.2 * std::cos(2.0 * k)};
    kalman.propagate(1.0);
    auto const stepped = filter.propagate(1.0);
    auto const expected = kalman.update(observe(methods::unscented(), fixModel, z));
    auto const result = filter.update(observe(methods::unscented(), fixModel, z));
    // ...
}
std::cout << filter << "\n";
// U-D Kalman filter
//   U-D Gaussian of dimension 4
//     mean: 48.7963 24.5938 0.900372 0.550301
//     covariance:
//        0.546667 0.0937597  0.211216 0.0268573
//       0.0937597  0.452907 0.0268573  0.184358
//        0.211216 0.0268573  0.207116 0.0134008
//       0.0268573  0.184358 0.0134008  0.193715
// largest difference from KalmanFilter in a mean or covariance entry below 1e-12: true
// largest difference in an update's log-likelihood below 1e-12: true
```

`propagate()` and `update()` return a `std::expected`, as every form filter's do. An update fails, with the state unchanged, when a scalar's innovation has no variance or when the measurement's noise has no factorization. Measurement noise has one component, and the policy is `Collapse`, `Select`, or a `Gate` over them, which decides on the NIS before the state is written. There is no `propagateJoint()`, so no smoother (smoothing.md, Q3, asks that of every form).

> **Q5.** Issue #46 left open whether a sigma-point method goes through a conversion or is refused. It goes through: the points need a root, which the factors give by one triangularization, and the propagated deviations are a wide factor, which the Gram-Schmidt algorithm takes directly. The update is the same statistical linearization the other forms fold in. The cost is that triangularization per step, and a covariance formed for a negative center weight. Is that the right answer, or should the form take `Linearized` alone and leave the rest to `SqrtKalmanFilter`?
>
> *Decided: the form takes sigma-point methods, and spreads their points from its own axes, $U D^{1/2}$ as held, without the triangularization; each form's axes are #88, which changes this section.*

> **Q6.** A measurement noise that `udFactorize()` refuses fails the update with `GaussianError::NotPositiveDefinite`, where a process noise falls back to its pivoted root. The two differ because a pivoted root of the measurement noise does not make it diagonal, which the scalar updates need; an eigendecomposition would. Is the error right, given that a caller's noise covariance is rarely indefinite, or should the update fall back to the eigenvectors?
>
> *Decided: the error stays; a decomposition as costly as the eigenvectors is out of place in this form.*

> **Q7.** The form refuses `consider()` and a repair of the innovation covariance at compile time, as the square-root form does, and `upkeep::RepairCovariance` does not apply to it. Is anything among these wanted in this form?
>
> *Decided: no repair, since the factors need none. `consider()` in the square-root and U-D forms is #85.*

## 4. Accuracy beside the other forms

The example of [Thornton (1976)](../reference/bibliography.md#thornton1976), Section 2.6, is a pair known poorly, $P_0 = \sigma^2 I$ with $\sigma = 1/\epsilon$, measured twice with unit variance through the rows $(1, \epsilon)$ and $(1, 1)$, where $\epsilon^2$ is below the rounding of one. In `float`, with $\epsilon = 10^{-4}$:

```cpp
float const epsilon = 1e-4F;
float const sigma = 1.0F / epsilon;
Eigen::Matrix<float, 2, 2> const rows{{1.0F, epsilon}, {1.0F, 1.0F}};
Eigen::Vector2f const readings{3.0F, -1.0F};
// ... the two updates in KalmanFilter (double), and in float KalmanFilter, SqrtKalmanFilter, and UdKalmanFilter
// double, KalmanFilter:
//  1.0002 -1.0003
// -1.0003  2.0004
// float, KalmanFilter:
// -1.0002       1
//       1       0
// float, SqrtKalmanFilter:
//          1 -1.0000432
// -1.0000432  1.9995728
// float, UdKalmanFilter:
//    1.0002   -1.0003
//   -1.0003 2.0004001
// float, KalmanFilter has a density: false
// relative error, SqrtKalmanFilter: 3.5e-04, UdKalmanFilter: 1.3e-08
```

The covariance form's posterior is not a covariance. The square-root form's is one, and is right to about half of `float`'s digits. The U-D form's is right to rounding.

The square-root filter's error has a cause that is not particular to this example. Its update triangularizes an array that holds the prior's root, of size $\sigma$, beside the noise's, of size one, by Householder reflections, whose error is relative to the array's largest entries; the posterior's root has size one, so it keeps about $\epsilon_{\text{machine}}\, \sigma$ in relative error, which is what the example shows. Bierman's update forms each new entry of $D$ as $d_j \alpha_{j-1} / \alpha_j$, a product and a quotient of sums of positive terms, so its error is relative to each entry. Section 2.6 of the source compares the conventional and the stabilized covariance updates with the factorization updates it treats, the U-D update and Carlson's square-root update among them, and finds every factorization update accurate on this example; it has no array update to compare.

> **Q8.** docs/choosing.md now advises `UdKalmanFilter` in `float` for a measurement many orders more precise than the prior, citing this example in `tests/Filters/ud_filter.cpp`. benchmarks.md's rule is that a test checks the implementation and a benchmark backs a claim. Should the advice wait for a benchmark, for example the error of the three filters in `float` over a sweep of $\sigma$ on this problem and on the ranging problem, or is the test enough for one sentence?
>
> *Decided: the sentence stays, and the sweep is written with the KFCore pair (Q10). The sweep narrowed it: on the ranging problem's first update from a prior of metres to far more precise ranges, both U-D filters' mean and covariance in `float` are further from the `double` filter's than the square-root filter's are, though the two agree in `double`, so choosing.md now gives Thornton's example as one case and not a rule.*

> **Q9.** The same example says something about `SqrtKalmanFilter`: its update loses accuracy in proportion to the ratio of the prior's spread to the noise's. A square-root update that folds in one scalar at a time, such as Carlson's, which the source finds accurate on this example, might not. Is that worth an issue of its own, or is the U-D form the answer for that case?
>
> *Decided: an issue, #86.*

> **Q10.** design/benchmarks.md names [KFCore](https://github.com/jnz/KFCore), a C library whose filter is in U-D form, as the library paired with this filter, for a user who wants a U-D filter in `float` on a microcontroller, and the pair waited for the filter. Nothing here measures speed. Is the pair written now (#35), on the Cortex-M boards as well as the host, and does Q8's accuracy sweep go with it?
>
> *Decided: yes to all three, on this branch.*

## 5. What misuse looks like

Each of these is a compile error with a message, and has a negative case in a `compile_errors.cpp` file.

```cpp
auto filter = UdKalmanFilter{model, UdGaussianParams<State>{State{}}};
filter.update(observe(methods::linearized(), fixModel, z, consider(path<Velocity>)));
// error: static assertion failed: a consider() update is the covariance form's: the U-D form keeps no block's
// covariance as it was (decisions.md [consider-states]); filter in a Gaussian

filter.update(observe(methods::linearized(), fixModel, z, roots::ridge()));
// error: static assertion failed: repairing the innovation covariance is the covariance form's (decisions.md
// [gaussian-forms])

filter.update(observe(fixModel, z));
// error: static assertion failed: a Kalman update pushes the prior through the model by a method:
// observe(method, model, z)

UdGaussianParams<Pair>{Pair{}}.factorize(roots::ridge());
// error: static assertion failed: a U-D form's factors stand for a positive semidefinite covariance by
// construction and have no repair; repairing a covariance is the covariance form's (decisions.md [gaussian-forms])

using Fixed = FixedStepModel<State, Model>;
auto fixed = UdKalmanFilter<State, Fixed>{Fixed{model, State{}, 1.0}, UdGaussianParams<State>{State{}}};
fixed.propagate();
// error: static assertion failed: a U-D filter's fixed-step model keeps the root of its noise: give the filter
// fixedStep(model, dt), or name its model with StepCaches::NoiseRoot
```

A density of a temporary, `UdGaussianParams<Pair>{}.toDensity()`, selects a deleted function, as in every form. A matrix where a kernel takes a vector (the weights, the coefficients, the gain) fails a static assertion that names the argument.

## 6. Smaller notes

- **Allocation.** On a fixed-size or bounded space the accessors, the conversions, the density, the marginals, and the filter's steps under every method allocate nothing (`tests/allocation_forms.cpp`).
- **Selections of a repeated block.** `tests/Filters/selected_filters.cpp` runs the other four forms' filters through models that read or write `path<Landmarks>[k]`; this form is not among them yet.
- **The fixed-step model's cache.** The filter reads `noiseRoot()` and gives its columns unit weights. A cache of the noise's own U-D factors would add a value to `StepCaches` for no gain: the algorithm takes a root's columns with unit weights as it takes the factors' columns with theirs.
- **Compile cost.** The filter's tests are in `tests/Filters/ud_filter.cpp`, `ud_filter_methods.cpp`, and `ud_filter_attitude.cpp`, because as one file they took nearly the memory of `tests/Filters/sqrt_filters.cpp`, the largest test file, to compile, and a test file's memory follows the filters it instantiates (#54). `tools/compile_cost.py` measures them.

## Questions

1. ~~The roots are upper triangular; a third constant, or each form naming its triangle? (§1)~~ *Decided [gaussian-forms]: each form names it, `RootTriangle`.*
2. ~~`ud()` and `setUd()` beside `UdFactors` and `udFactorize()`: is the split of names right? (§1)~~ *Decided: the names stay.*
3. ~~The form is neither a `Component` nor an `UncertainInput`; should it be either? (§1)~~ *Decided [gaussian-forms]: both.*
4. ~~The three kernels are public in `Core/`; internal until someone asks? (§2)~~ *Decided: public.*
5. ~~Sigma-point methods go through a triangularized root, where #46 left "conversion or refused" open; keep? (§3)~~ *Decided: kept, spread from the form's own axes by #88.*
6. ~~A measurement noise with no U-D factorization fails the update; fall back to an eigendecomposition? (§3)~~ *Decided: the error stays.*
7. ~~No `consider()`, no repair, no `RepairCovariance`; is any wanted in this form? (§3)~~ *Decided: no repair; `consider()` is #85.*
8. ~~choosing.md's advice rests on a test; wait for a benchmark over a sweep? (§4)~~ *Decided: the sentence stays, narrowed by the sweep.*
9. ~~`SqrtKalmanFilter`'s array update loses accuracy with the ratio of the prior's spread to the noise's; an issue for a scalar square-root update? (§4)~~ *Decided: #86.*
10. ~~Write the KFCore pair now (#35), on the Cortex-M boards too, with Q8's sweep? (§4)~~ *Decided: yes.*
