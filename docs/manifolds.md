# Attitude and other curved spaces

Some states are not vectors: an attitude is a rotation, a heading wraps, and a scale factor stays positive. The library estimates such a state as a value on its space with the uncertainty in a small vector beside it: a step is applied by the space's `plus()`, an error is taken by its `minus()`, and the covariance is over those differences ([spaces.md](spaces.md)). No filter is written for one space: every filter, smoother, and check of the library calls the space's operations, so an attitude is estimated by declaring a block of the state a `UnitQuaternion`.

<!-- snippet: tests/pages/manifolds.cpp attitude-state -->
```cpp
// The attitude takes vectors in the body frame to the world frame.
struct Attitude : Emrys::UnitQuaternion<> {};
// The gyroscope's reading, an input of each propagation, and its bias, which
// is an error of a reading and so a difference of readings.
struct Gyro : Emrys::Linear<3> {};
struct Bias : Emrys::DifferenceSpace<Gyro> {};
// 7 values and 6 differences: the covariance is 6 by 6.
using State = Emrys::Composite<Attitude, Bias>;
```

This page takes the attitude first, since it is the curved space most states have, as far as a running filter and its error, in the code of [attitude.cpp](../examples/attitude.cpp). It then says what a Gaussian on such a space is, and how to write a space of your own.

## An attitude's values and differences

A `UnitQuaternion` block has four coordinates, a quaternion of unit norm, and three differences, a rotation vector in radians about the body's axes. Its coordinates are in the order (x, y, z, w), which is the order of `Eigen::Quaternion::coeffs()` and not the order of Eigen's four-scalar constructor, so build one with `UnitQuaternion<>::identity()`, `UnitQuaternion<>::coefficientsOf(q)`, or `UnitQuaternion<>::exp(rotationVector)` rather than by writing four numbers.

<!-- snippet: tests/pages/manifolds.cpp attitude-values -->
```cpp
// The attitude of a rotation by the vector (0.3, -0.2, 1.0) radians.
Eigen::Quaterniond const q = Emrys::UnitQuaternion<>::exp(
    Emrys::DifferenceVector<Attitude>{0.3, -0.2, 1.0});
// A value holds it as (x, y, z, w), the order of Eigen's coeffs().
Emrys::ValueVector<State> mean;
mean << Emrys::UnitQuaternion<>::coefficientsOf(q), 0.0, 0.0, 0.0;
// The variances are of the three rotation coordinates and the bias's.
Emrys::DifferenceVector<State> const
    variances{0.01, 0.01, 0.01, 1e-4, 1e-4, 1e-4};
auto const prior =
    Emrys::GaussianParams<State>{mean, variances.asDiagonal()};

// A step of the state: 0.1 rad about the body's z axis, the bias as is.
Emrys::DifferenceVector<State> const step{0.0, 0.0, 0.1, 0.0, 0.0, 0.0};
Emrys::ValueVector<State> const turned = Emrys::plus<State>(mean, step);
// The error between two states: its attitude part is a rotation vector.
Emrys::DifferenceVector<State> const error =
    Emrys::minus<State>(turned, mean);
Eigen::Vector3d const rotation = Emrys::diffBlock<State, Attitude>(error);
```

A step turns the attitude on the right, in the body frame, $q \boxplus \delta = q \otimes \mathrm{Exp}(\delta)$, and a difference is $q \boxminus p = \mathrm{Log}(p^{-1} \otimes q)$, taken the short way round, so its norm is at most a half turn. The product is Eigen's, Hamilton's. A quaternion and its negative are one rotation, and the space holds one of the two: wherever the library takes a value from outside, such as a mean or a model's output, it scales the block to unit norm with $w$ positive, so a model need not.

## Models on an attitude

A model reads and writes the attitude block as it does any block ([process-models.md](process-models.md)). The library has no gyroscope model built in, and this one integrates the reading with the space's own operations, which keeps it right for automatic differentiation and for sigma points alike:

<!-- snippet: tests/pages/manifolds.cpp gyro-model -->
```cpp
// Turns the attitude by the gyroscope's reading less the bias, over the step.
auto gyroIntegration(double noiseDensity) {
    auto const turn = []<typename T>(
                          auto const & inSpace,
                          auto const & outSpace,
                          auto const & x,
                          double dt) {
        using Emrys::block;
        auto const rate =
            Emrys::less<Gyro>(block<Gyro>(inSpace, x), block<Bias>(inSpace, x));
        // A rate times a time is a rotation vector, a difference of
        // attitudes, and plus() applies it: q Exp(angle).
        Emrys::DifferenceVector<Attitude, T> const angle = rate * dt;
        auto y = Emrys::zeros<T>(outSpace);
        block<Attitude>(outSpace, y) =
            Emrys::plus<Attitude>(block<Attitude>(inSpace, x), angle);
        return y;
    };
    return Emrys::processModel(
        turn,
        Emrys::reads(
            Emrys::path<Attitude>,
            Emrys::path<Bias>,
            Emrys::path<Gyro>),
        Emrys::writes(Emrys::path<Attitude>),
        // The reading's white noise, on the attitude's rotation vector.
        Emrys::continuousNoise(Emrys::on<Attitude>(noiseDensity)));
}
```

Bare arithmetic on the four coordinates would be wrong here: a quaternion plus a rate times a time is not a rotation. Where a model needs the rotation itself, `UnitQuaternion<>::map()` views the block as an `Eigen::Quaternion` over the same memory:

<!-- snippet: tests/pages/manifolds.cpp reference-model -->
```cpp
// A sensor that reads a fixed vector of the world in the body frame, as an
// accelerometer reads gravity and a magnetometer the Earth's field.
auto referenceModel(Eigen::Vector3d const & reference) {
    auto const reading = [reference]<typename T>(
                             auto const & inSpace,
                             auto const &,
                             auto const & x) {
        // The attitude block as an Eigen quaternion, without a copy.
        auto const q =
            Emrys::UnitQuaternion<>::map(Emrys::block<Attitude>(inSpace, x));
        Emrys::ValueVector<Reading, T> const v = q.conjugate() * reference;
        return v;
    };
    return Emrys::measurementModel(
        reading,
        Emrys::reads(Emrys::path<Attitude>),
        Emrys::additiveNoise(4e-4 * Eigen::Matrix3d::Identity()));
}
```

## Running the filter

The filter is a `KalmanFilter` like any other, with the bias's random walk beside the attitude's model in `blockwise()`:

<!-- snippet: tests/pages/manifolds.cpp attitude-filter -->
```cpp
auto const motion =
    Emrys::blockwise(gyroIntegration(1e-6), Emrys::RandomWalk<Bias>{1e-8});
// Gravity alone leaves the heading unobserved, which the field supplies.
auto const accelerometer = referenceModel(Eigen::Vector3d::UnitZ());
auto const magnetometer =
    referenceModel(Eigen::Vector3d{0.5, 0.0, -std::sqrt(0.75)});
auto const method = Emrys::methods::linearized();
auto filter = Emrys::KalmanFilter{motion, prior};
```

Each step gives the propagation the gyroscope's reading as an input ([process-models.md](process-models.md)) and updates with the two readings of the reference vectors:

<!-- snippet: tests/pages/manifolds.cpp attitude-step -->
```cpp
// The reading is an input the model reads, known exactly: its noise
// is the model's.
filter.propagate(dt, Emrys::sure<Gyro>(gyro));
if (!filter.update(Emrys::observe(method, accelerometer, gravity))
    || !filter.update(Emrys::observe(method, magnetometer, field))) {
    break;
}
```

An estimate's error is taken by `minus()`, never by subtracting the means, and the checks of [checking.md](checking.md) do so themselves:

<!-- snippet: tests/pages/manifolds.cpp attitude-error -->
```cpp
// The error of the estimate, by the space's minus(): the attitude's part
// is a rotation vector in radians, about the body's axes.
Emrys::DifferenceVector<State> const error =
    Emrys::minus<State>(truth, filter.state().mean());
double const angle = Emrys::diffBlock<State, Attitude>(error).norm();
```

## What a Gaussian on a curved space is

A `GaussianParams` over such a space is a Gaussian in the differences about its mean: the density of a value $x$ is the usual Gaussian density of $x \boxminus \mu$. The filters work in that tangent space throughout.

- **A covariance moves with its mean.** An update computes the covariance about the prior mean and then moves the mean, so the library carries the covariance to the tangent space at the new mean by the space's reset Jacobian, as a hand-written error-state filter does. A space whose steps are additions needs nothing, and the code compiles to nothing there.
- **Smoothers do the same.** Each backward step takes its residual by `minus()` and applies its correction by `plus()`, so a smoothed attitude stays a unit quaternion ([smoothers.md](smoothers.md)).
- **Weighted means are taken in the differences.** The mean of sigma points or of particles is taken through `minus()` and `plus()`, not over the coordinates: headings on either side of the seam average to a heading at the seam, and on the positive scale below the mean is the geometric mean.
- **The spread must be small against the space.** A heading known to within a fraction of a turn is a Gaussian, also when its mean is at the seam, since a residual takes the short way round. A heading that could be anywhere on the circle, or an attitude that could be a half turn off, is not a distribution that a Gaussian holds: use particles, a grid, or a mixture ([choosing.md](choosing.md), [trust.md](trust.md)).

## A pose as one group

An attitude and the vectors that turn with it, such as a velocity and a position, may be one block, a Lie group, in place of blocks side by side:

<!-- snippet: tests/pages/manifolds.cpp pose-state -->
```cpp
struct Body : Emrys::PoseGroup<Attitude, Velocity, Position> {};
using State = Emrys::Composite<Body, Bias>;
```

It holds the same values as `Composite<Attitude, Velocity, Position>` and names them by the same tags, so a model that reads or writes `Position` is written the same for both. What differs is the covariance: a vector's differences are steps on the pose's right side, which for this pose are steps in the body frame at the mean, not in the world frame, so `Emrys::plus<Body>(x, delta)` moves the position by the attitude's rotation of `delta`'s position part. A prior's variances for a vector, the covariance read back for one, and a matrix of noise placed on one are all in that frame. The Kalman filter on this space is the invariant extended Kalman filter, which converges from a large initial attitude error where the filter on the `Composite` grows overconfident, though not from one near a half turn. A measurement of a point fixed in the world and seen from the body, such as a landmark or a magnetic field, is `Emrys::observedInLocal<Body>(point, Emrys::on<Position>(1.0), noise)`, each vector the point is weighted by an `on()` among the arguments and one element of a `Repeated` vector `on(path<Feet>[k], c)`, and one of a point fixed in the body and seen in the world, such as a position fix, is `Emrys::observedInParent<Body>(...)`; each is observed with no method, `observe(model, z)`, as in [invariant_ekf.cpp](../examples/invariant_ekf.cpp). A process model that names the whole pose in `affine(path<Body>)` says that its dynamics are group-affine, $f(X \boxplus \delta) \boxminus f(X) = F \delta$ at every $X$, as an inertial unit's are with its readings known and a bias's are not; under `methods::linearized()` a fixed step then caches $F$, which the model's function writes (`writesJacobians()`), and a sigma-point method still spreads its points over the pose. This part of the library is a prototype (docs/guide/groups.md), and its names may change.

## The other curved coordinates

The periodic coordinates `RadiansPi`, `Radians2Pi`, `Degrees180`, and `Degrees360` are angles of a circle, each with the range its name gives, and their differences wrap into `[-pi, pi)` or `[-180, 180)`. A model may compute on them with bare arithmetic where it returns the angle as a value, which the filter wraps, and must take a difference of two angles by `minus()` ([spaces.md](spaces.md)). Several attitudes, or several of any block, are a `Repeated` of it ([space-sizes.md](space-sizes.md)).

## A space of your own

A space is a type that gives its sizes and, where its steps are not additions, its own `plus()` and `minus()`. This one holds a positive quantity:

<!-- snippet: tests/pages/manifolds.cpp own-space -->
```cpp
// A positive quantity, such as a scale factor. A step multiplies it by the
// exponential of a difference, so no step makes it negative, and the
// difference of two values is the logarithm of their ratio.
struct Scale {
    static constexpr int FixedValueDimension = 1;
    static constexpr int ValueDimensionStep = 0;  // the size is fixed
    static constexpr int MaxValueDimension = 1;
    // A covariance needs no change when this plus() moves its mean.
    static constexpr bool identityReset = true;

    static constexpr Eigen::Index valueDimension() { return 1; }

    // The space of its differences: plain numbers.
    Emrys::Linear<1> difference() const { return {}; }

    // Each takes blocks, a sample to a column, and writes through out.
    template <typename X, typename D, typename Out>
    void plus(
        Eigen::MatrixBase<X> const & x,
        Eigen::MatrixBase<D> const & d,
        Eigen::MatrixBase<Out> const & out) const {
        Emrys::writable(out) = (x.array() * d.array().exp()).matrix();
    }

    template <typename A, typename B, typename Out>
    void minus(
        Eigen::MatrixBase<A> const & a,
        Eigen::MatrixBase<B> const & b,
        Eigen::MatrixBase<Out> const & out) const {
        Emrys::writable(out) = (a.array() / b.array()).log().matrix();
    }

    friend bool operator==(Scale const &, Scale const &) = default;
};

// A block of that kind, named as any other.
struct Gain : Scale {};
using Calibration = Emrys::Composite<Gain>;
static_assert(Emrys::Space<Gain> && !Emrys::isLinear<Gain>);
```

The three constants and `valueDimension()` give its size; a space with a `plus()` has a `minus()` and a `difference()` too, and it has value semantics, with equality. `plus()` and `minus()` are const member templates that take Eigen blocks by const reference, because the library calls them on blocks of many columns, such as every particle at once. A member that is not of this form keeps the type from being a `Space`, and one that the library cannot see at all, such as a misspelled name, counts as missing, which leaves a plain vector. A space whose values need bringing into a canonical form, as an angle into its range, has a `normalize()` of the same kind. The `Space` concept in the reference lists what a space provides.

A covariance is carried to a moved mean by the space's reset Jacobian, and a space states it in one of three ways: `identityReset`, where it is the identity as here; a `resetJacobian()` member in closed form, as `UnitQuaternion` has; or nothing, and the library differentiates `plus()` and `minus()` automatically, which must then compute in the scalar they are given.

The space then serves everywhere a built-in one does:

<!-- snippet: tests/pages/manifolds.cpp own-space-use -->
```cpp
// A Gaussian over it is a Gaussian of the logarithm about the mean's,
// and every draw from it is positive.
auto const prior = Emrys::GaussianParams<Calibration>{
    Emrys::ValueVector<Calibration>{2.0},
    Emrys::DifferenceMatrix<Calibration>{0.01}};
auto const density = prior.toDensity();
if (!density) {
    return;
}
Eigen::MatrixXd const draws = Emrys::drawSamples(*density, 200, rng);

// A filter estimates it as any block. The sensor reads three times the
// gain, and the update moves the mean by plus().
auto const sensor = Emrys::measurementModel(
    []<typename T>(auto const & inSpace, auto const & x) {
        return T{3.0 * Emrys::block<Gain>(inSpace, x)(0)};
    },
    Emrys::reads(Emrys::path<Gain>),
    Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{0.01}));
auto filter = Emrys::KalmanFilter{Emrys::RandomWalk<Gain>{1e-4}, prior};
filter.propagate(1.0);
auto const updated = filter.update(
    Emrys::observe(
        Emrys::methods::unscented(),
        sensor,
        Eigen::Matrix<double, 1, 1>{6.6}));
```

A space written from scratch is one block: a path can name it, as `path<Gain>` does, but not reach inside it.

## Sources

The $\boxplus$ and $\boxminus$ operators over a state space are those of [Hertzberg, Wagner, Frese, and Schröder (2013)](reference/bibliography.md#Hertzberg2013), and the attitude's are the right-hand ones of [Solà, Deray, and Atchuthan (2018)](reference/bibliography.md#Sola2018) on SO(3), whose right Jacobian is its reset Jacobian.
