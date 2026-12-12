# Pushing a distribution through a function

`transform()` pushes independent uncertain inputs through a function $y = f(x) \boxplus v$ and returns the distribution of $y$ as a Gaussian. A process model maps a state to a later state; a measurement model maps a state to a measurement in its measurement space, whose `minus()` forms the residual of an observation. The function and its named arguments are a measurement model's: *f* takes `f(x)`, `f(inSpace, x)`, or `f(inSpace, outSpace, x)`, and the named arguments, each a call before the inputs, are `reads()`, `writes()` or `outputSpace()`, `affine()`, and `additiveNoise()`, one Gaussian $v$. A measurement model is a transform with its inputs left unbound, and `transform(method, model, inputs...)` takes one in place of the function and its named arguments.

<!-- snippet: tests/pages/measurement_models.cpp transform -->
```cpp
auto const rangeBearing = []<typename T>(auto const & x) {
    return Eigen::Matrix<T, 2, 1>{
        Eigen::numext::sqrt(x.template head<2>().squaredNorm()),
        Eigen::numext::atan2(x(1), x(0))};
};
auto const predicted = Emrys::transform(
    Emrys::methods::linearized(),
    rangeBearing,
    Emrys::outputSpace(RangeBearing{}),
    Emrys::additiveNoise(noise),
    Emrys::withCross(state));
auto const updated = Emrys::condition(state, predicted, z);
// updated->posterior; updated->logLikelihood() and
// updated->innovation.nis() when wanted, or updated.error() when the
// predicted measurement's covariance is not positive definite
```

## The inputs

The inputs reach *f* as one vector $x$:

- without `reads()`, $x$ is the one uncertain input (see `UncertainInput`: a `GaussianParams`, a `Gaussian`, a marginal of one, or a `SqrtGaussianParams`), whole;
- with `reads()`, each input is an uncertain input over a tagged space or `sure<Tag>(value)`, a value known exactly, matched to the items of `reads()` by tag in any order, and $x$ is a vector in the `Composite` of the items' names, read with `block<Tag>(inSpace, x)`. Uncertain inputs are independent of each other, so their joint space is the concatenation of their spaces.

The rules for the inputs: all uncertain inputs share one scalar; at least one input is uncertain; a marginal is an uncertain input in its tag's space. Two marginals of one Gaussian passed as two inputs are taken as independent, losing their correlation, so a state is passed once and its blocks selected inside *f*. `withCross()` refuses a temporary, a marginal made in the call included, so that nothing they mark dangles. A function's returned Eigen expression is evaluated at the call, while the arguments it refers to are alive.

## The result

The result is a Gaussian in the output space. Marking one uncertain input with `withCross()`, usually the state, also returns its cross-covariance with *y* (see `OutputWithCross`), and `condition()` then conditions that input on an observation of *y*: the Kalman update. The other uncertain inputs are nuisance parameters, such as noise or an uncertain sensor position, whose correlations are not tracked; anything worth tracking belongs in the state. `withSecondDifferences()` marks an input as `withCross()` does and also keeps the second differences of the output along each axis of the input's root, from the points the method evaluates anyway: the method needs a center and a symmetric pair of points on each axis, so `methods::cubature()`, `methods::sphericalSimplex()`, and `methods::linearized()` refuse it. `hessians()` takes the same function and inputs with no method and returns the value, the Jacobian, and the Hessians at the inputs' means.

The output space is `outputSpace()`'s, an instance or a function of the input space; else the `Composite` of `writes()`; else the space of the additive noise; and otherwise `Linear`, sized by *f*'s return type.

## The methods

The method is any `TransformMethod`, made by a factory in `methods`. They differ in what they cost and what they ask of *f*; $L$ is the difference dimension of the joint uncertain input:

| Method | Calls of *f* | Exact for the mean and covariance when *f* is |
|---|---|---|
| `methods::linearized()` | 1 | affine |
| `methods::secondOrder()` | 1 | quadratic, with a Gaussian input |
| `methods::dividedDifference<1>()` | $2L + 1$ | affine |
| `methods::dividedDifference<2>()` | $2L + 1$ | affine; quadratic, for the mean |
| `methods::unscented()` | $2L + 1$ | affine, or with the defaults quadratic |
| `methods::fourthMomentUnscented()`, a user's `UnscentedRule` | $2L + 1$ | affine, or one coordinate squared |
| `methods::cubature()` | $2L$ | affine; quadratic, for the mean |
| `methods::sphericalSimplex()` | $L + 2$ | affine; quadratic, for the mean |
| `methods::gaussHermite<N>()` | $N^L$ | of degree $2N - 1$ per coordinate, for the mean |
| a user's `PointSet` | its `pointCount(L)` | as its points integrate |

`Linearized` calls *f* once with dual numbers carrying $L$ derivatives, or with plain scalars when *f* returns its Jacobian; `SecondOrder` calls it once with dual numbers nested twice, or with plain scalars when *f* writes its Hessians, or takes differences of its values, $2L^2 + 1$ calls by `secondOrder(finiteDifferences())` and $L^2 + L + 1$ by `secondOrder(sigmaPointDifferences())`; every other method takes any callable. A point set over a fixed $L$ has at most 4096 points. A model's `affine()` factors the coordinates it names out of every sigma-point method, and `methods::iterated()` is a measurement update's method, which `transform()` refuses. For $x^2$ the third-degree rules get the mean and miss the variance, which needs the fourth moment; `methods::unscented()` gets it through $\beta = 2$ (see `statisticalLinearization()`). A sigma-point rule is spread by the axes of `methods::spread()`, or otherwise by each input's own, the axes its form states; a divided-difference method always by each input's own.

## A function that Linearized differentiates

To be differentiated by `Linearized`, *f* must be generic in its scalar type: take uncertain input as `const auto&` and build outputs with `ScalarOf`. A sure input reaches *f* in the input vector's scalar; captured constants may stay `double`, as Eigen mixes `double` with its dual numbers, but a `float` filter holds its constants in `float`. An *f* that knows its Jacobian writes it with its value instead, given `writesJacobians()`, one matrix over the input's differences, and need not be generic; the sigma-point methods take the value and ignore the Jacobian, so one function serves every method. Given `writesHessians()` in its place, it writes `hessian(y, k)` for each output coordinate too when `wantsHessians(y)`, which `methods::secondOrder()` and `hessians()` read.

## Sources

The methods are the standard ones: the Kalman filter's affine case ([Kalman (1960)](reference/bibliography.md#Kalman1960)), the first-order linearization of the extended Kalman filter ([Bar-Shalom, Li, and Kirubarajan (2001)](reference/bibliography.md#BarShalom2001)), the second-order expansion of the second-order extended Kalman filter ([Athans, Wishner, and Bertolini (1968)](reference/bibliography.md#Athans1968)), and the unscented transform of [Julier and Uhlmann (2004)](reference/bibliography.md#Julier2004); [Särkkä (2013)](reference/bibliography.md#Sarkka2013), chapters 5 and 6, gives all four in one notation, the second-order one as Algorithms 5.3 and 5.6. The transform's job of carrying several independent inputs and a marked cross-covariance through one function, so that a measurement update is a conditioning of the joint, is how [Hertzberg et al. (2013)](reference/bibliography.md#Hertzberg2013) phrase the Kalman update on a manifold.
