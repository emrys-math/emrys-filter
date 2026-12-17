# Writing sigma-point sets, unscented rules, and axes

A sigma-point method is a rule, a set of weighted points, spread along axes, the columns of a root of the covariance. The rule, the unscented method's parameters, the axes, and the repair a root falls back on can each be a type of your own. This page shows each.

## Writing a sigma-point set

A sigma-point method is a set of weighted points in the coordinates of a root of the covariance, and `methods::cubature()`, `sphericalSimplex()`, and `gaussHermite()` make the library's. Any type that meets `Emrys::PointSet` (`Models/Methods.h`) is one too, and so a method that `observe()`, a filter's propagation, or `Emrys::methods::factored()` takes: two static members, the number of points over $n$ coordinates, a constant expression so that a fixed-size input's points are sized at compile time, and the points and weights themselves, filled into matrices the transform has sized. This one is the symmetric set with a center weight, which `methods::unscented<1, 0, kappa>()` reproduces:

<!-- snippet: tests/pages/extending.cpp symmetric-set symmetric-set-use -->
```cpp
template <double CenterWeight>
struct SymmetricSet {
    static constexpr Eigen::Index pointCount(Eigen::Index n) {
        return 2 * n + 1;
    }

    // points is n by pointCount(n), weights has pointCount(n) entries, both
    // in the transform's scalar; returns the index of the point the output
    // mean is taken about, as a tangent-space mean.
    template <typename Points, typename Weights>
    static Eigen::Index
    unitPoints(Eigen::Index n, Points & points, Weights & weights) {
        using Scalar = typename Points::Scalar;
        Scalar const center = Scalar(CenterWeight);
        Scalar const radius =
            Eigen::numext::sqrt(Scalar(n) / (Scalar(1) - center));
        points.setZero();
        for (Eigen::Index i = 0; i < n; ++i) {
            points(i, 1 + i) = radius;
            points(i, 1 + n + i) = -radius;
        }
        weights(0) = center;
        weights.tail(2 * n).setConstant((Scalar(1) - center) / Scalar(2 * n));
        return 0;
    }
};

auto const updated =
    filter.update(Emrys::observe(SymmetricSet<0.5>{}, range, z));
```

The weights must sum to one and give the points mean zero and identity covariance, which is what makes the points of a root $S$ of $P$ have mean $\mu$ and covariance $P$; the transform handles an input of no coordinates itself. A fixed-size input arrives in fixed-size matrices, so a set may compute its constants at compile time, as `methods::Cubature` does in `Models/Methods.h`. `tests/user_point_set.h` is this set, and the tests run it through every check the library's sets pass.

## Choosing the unscented parameters by the dimension

`methods::unscented<Alpha, Beta, Kappa>()` uses the same parameters whatever the number $L$ of coordinates its points spread over. That number is the joint uncertain input of each transform: the blocks a measurement model reads and its noise, or the state and the process noise, or the coordinates a `methods::factored()` does not factor out. So a $\kappa$ written for the state's size is wrong for most of them. `Emrys::methods::fourthMomentUnscented()` uses $\kappa = 3 - L$, which puts the points at $\sqrt 3$ standard deviations and matches a Gaussian's fourth moment along each axis, with a negative center weight above three coordinates. A rule of your own is any type that meets `Emrys::UnscentedRule` (`Models/Methods.h`): one static member that gives $\alpha$, $\beta$, and $\kappa$ over $n$ coordinates, computed in the transform's scalar so that a `float` filter computes no `double`. This one keeps the center weight nonnegative:

<!-- snippet: tests/pages/extending.cpp clamped-fourth-moment clamped-fourth-moment-use -->
```cpp
struct ClampedFourthMoment {
    template <typename Scalar>
    static constexpr Emrys::UnscentedParams<Scalar> params(Eigen::Index n) {
        // alpha, beta, kappa
        return {Scalar(1), Scalar(0), n < 3 ? Scalar(3 - n) : Scalar(0)};
    }
};

auto const updated =
    filter.update(Emrys::observe(ClampedFourthMoment{}, range, z));
```

`params()` must be a constant expression for a constant $n$. Over a fixed number of coordinates in `float` or `double`, the compiler computes the weights from it, and parameters with $\alpha^2 (n + \kappa) \le 0$ fail to compile. Over a dynamic number, they are computed on each transform, and an assertion checks them. `tests/user_unscented_rule.h` is this rule.

## Writing axes

A sigma-point rule puts its points along the columns of a root $S$ of the covariance, $S S^T = P$, and the root is the method's to choose. A rule that names none spreads each input from its own axes, those its form states as `Axes`: the triangular root the form holds, and the pivoted root where that fails, so they never fail. They are lower, `roots::cholesky(roots::pivoted())`, the Cholesky factor, in `KalmanFilter` and `SqrtKalmanFilter`, and upper, `roots::triangular<Eigen::Upper>(roots::pivoted())`, in `UdKalmanFilter`, `InfoFilter`, and `SqrtInfoFilter`, so each filter spreads from the root it already has. An input of your own type takes `cholesky(pivoted())` unless it states `Axes`, and every other root the library takes, of a noise or a kernel, uses `cholesky(pivoted())`. `Emrys::methods::spread(rule, axes)` gives a rule other axes, any of `roots::cholesky()`, `triangular<Eigen::Upper>()`, `pivoted()`, `principal()` (the eigenvectors, scaled), `symmetric()` (the symmetric square root), and `along(d, ...)` (one column along a direction), and the rule stays the rule: `spread(cubature(), roots::principal())` is a method wherever `cubature()` is, as a measurement's method, a filter's propagation method, the points of `factored()`, or the method `iterated()` relinearizes. The axes apply to the input marked by `withCross()`, the state, and the other inputs take their own. Axes that can fail, as Cholesky does off the positive definite cone, take a list of fallbacks tried in order, each a repair of the covariance (`roots::ridge()`) or other axes: `roots::cholesky(roots::ridge(), roots::pivoted())`. A transform returns no `std::expected`, so it refuses axes that can fail at compile time, with a message, unless their list ends in axes that can't. `roots::squareRoot(axes, cov)` takes the root alone, as a matrix, or a `std::expected` of one when the axes can fail, and `roots::squareRootWithReport()` adds what each entry did.

Axes of your own are any type that meets `Emrys::Axes` (`Distributions/Roots.h`): `canFail`, and `root(cov)`, reading only the lower triangle. This one is the reversed Cholesky root, upper triangular so that the last coordinate's column varies alone, which the library has as `roots::triangular<Eigen::Upper>()`; written out, it shows the members:

<!-- snippet: tests/pages/extending.cpp reversed-cholesky reversed-cholesky-use -->
```cpp
struct ReversedCholesky {
    // Cholesky fails off the positive definite cone.
    static constexpr bool canFail = true;

    // U with U U^T = P, upper triangular: J L J for the Cholesky factor L of
    // J P J, J the reversal.
    template <typename Derived>
    [[nodiscard]] std::
        expected<Emrys::roots::RootMatrix<Derived>, Emrys::GaussianError>
        root(Eigen::MatrixBase<Derived> const & cov) const {
        using Matrix = Emrys::roots::RootMatrix<Derived>;
        Matrix const full = cov.template selfadjointView<Eigen::Lower>();
        auto const llt = Eigen::LLT<Matrix>{Matrix{full.reverse()}};
        if (llt.info() != Eigen::Success) {
            return std::unexpected{Emrys::GaussianError::NotPositiveDefinite};
        }
        Matrix const lower = llt.matrixL();
        return Matrix{lower.reverse()};
    }
};

// a std::expected
auto const upper = Emrys::roots::squareRoot(ReversedCholesky{}, cov);
auto const axes = Emrys::roots::withFallbacks(
    ReversedCholesky{},
    Emrys::roots::pivoted());
// cannot fail
auto const method =
    Emrys::methods::spread(Emrys::methods::cubature(), axes);
auto const updated = filter.update(Emrys::observe(method, range, z));
```

A repair of your own meets `Emrys::Repair`: `repaired(cov)`, the covariance to retry as a `std::expected`, such as an eigenvalue floor. Either may add a second overload taking a sink for a report of what it did. `tests/user_axes.h` is both, and the tests run the axes through the roots and the transforms.

A repair, the library's or your own, also repairs a covariance that fails to factorize in two other places, and both refuse axes. A density: `params.toDensity(Emrys::roots::ridge())` keeps the repaired covariance in `params`. A measurement's innovation covariance: the repair is an argument of the call, `Emrys::observe(method, model, z, Emrys::roots::ridge())`, in any order with a covariance update form such as `Emrys::updates::joseph()`. A measurement names its repair by its type and default-constructs it where an update needs one, so such a repair holds no state.
