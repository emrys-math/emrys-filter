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

It holds the same values as `Composite<Attitude, Velocity, Position>` and names them by the same tags, so a model that reads or writes `Position` is written the same for both. What differs is the product of two values, a rigid motion after another, and so its steps: a vector's differences are steps of the pose, and for this pose a step of the position is a step in the body frame at the mean, so `Emrys::plus<Body>(x, delta)` moves the position by the attitude's rotation of `delta`'s position part. A prior's variances for a vector, the covariance read back for one, and a matrix of noise placed on one are all in that frame. The Kalman filter on this space is the invariant extended Kalman filter of [Barrau and Bonnabel (2017)](reference/bibliography.md#Barrau2017), which converges from a large initial attitude error where the filter on the `Composite` grows overconfident, though not from one near a half turn, as [invariant_ekf.cpp](../examples/invariant_ekf.cpp) shows.

### The family of poses

`PoseGroup<R, Members...>` is a rotation `R` followed by the vectors it turns, then the poses that hang from it:

- **The rotation** is a `UnitQuaternion`, which makes the group of space: $SE(3)$ with one vector, $SE_2(3)$ with two, and more for more. A `Periodic` heading in any unit makes the groups of the plane, one period being one turn. A rotation of your own heads a pose when it gives the three members that the `Rotation` concept lists.
- **The vectors** are linear blocks of the size the rotation turns, `Linear<3>` or a `Repeated` of it, whose count is known at run time, as the contact points of [Hartley et al. (2020)](reference/bibliography.md#Hartley2020) or a map's landmarks are. They share the pose's rotation: a vector is the only way to share one.
- **A child** is a `PoseGroup`, or a `Repeated` of them, whose rotation and vectors are in its parent's frame, the transform from the parent to the child, as a leg's joint is. Its steps are its own, so a pose with children is the product of its nodes' groups. Two bodies estimated each in the world are not parent and child but siblings, blocks of a `Composite`.
- **`Join<P...>`** is the pose of poses that share a rotation: `Join<Body, Legs>` with the same attitude in both is one pose of the body's vectors and the legs'.

Every member of another kind is a compile error.

### The local frame and the parent frame

A group whose product does not commute takes the frame of its differences as its last template parameter. `frames::Local`, the default, steps a value on its right, $X \boxplus \delta = X \, \mathrm{Exp}(\delta)$, so a pose's differences are in its own frame, a body's. `frames::Parent` steps it on its left, $\mathrm{Exp}(\delta) \, X$, so they are in the frame its value is written in, the world's. A pose's rotation is in the pose's frame, and so is each child:

<!-- snippet: tests/pages/manifolds.cpp robot-state -->
```cpp
// The attitude and position as one group, SE(3), with its differences in
// the parent frame, the world's: X [+] d = Exp(d) X.
struct WorldAttitude : Emrys::UnitQuaternion<Emrys::frames::Parent> {};
struct Robot
    : Emrys::PoseGroup<WorldAttitude, Position, Emrys::frames::Parent> {};
using State = Emrys::Composite<Robot>;

// Odometry's reading: the turn rate and the velocity in the robot's frame.
struct Twist : Emrys::Linear<6> {};
// A point's three coordinates, as a sensor reads them.
struct Point : Emrys::Linear<3> {};
```

The frame changes no extended filter's estimate: the two frames' differences at a mean are related exactly by the group's adjoint, and `Emrys::asSpace<Target>(gaussian)` turns a Gaussian from one to the other, refusing any target but the same space with its frames changed. What the frame decides is the cost of each update, below: the update that keeps the error of the space's own frame carries its covariance by the identity. A filter whose updates are mostly landmarks seen from the body is cheapest in the parent frame, and one whose updates are mostly position fixes in the local frame. A group whose product commutes, such as a `Linear` or a `Periodic` block, has one frame and takes none (`isAbelian<S>`).

### Models on a pose

A model reads and writes a pose's parts by their tags, as it does a `Composite`'s, with the Jacobian over each block's own differences, and the library turns it into the pose's; models side by side in `blockwise()` may each write some parts of one pose. A matrix of noise placed on a pose's part names the frame it is in, `localFrame(Q)` or `parentFrame(Q)`, and the library turns it into the space's frame at each step; a number, noise equal on every axis, is the same in either frame and needs none. A process model that names the whole pose in `affine(path<Body>)` says that its dynamics are group-affine, $f(X \boxplus \delta) \boxminus f(X) = F \delta$ at every $X$, as an inertial unit's are with its readings known and a bias's are not; under `methods::linearized()` a fixed step then caches $F$, which the model's function writes (`writesJacobians()`).

Three models are built in, each with its Jacobian in closed form, so nothing is differentiated at each step. `localVelocity<Group, Velocity>()` moves a group by a velocity in its local frame, such as odometry's, $X \, \mathrm{Exp}(u \, \Delta t)$. `observedInLocal<Pose>(b, ...)` measures a point fixed in the parent frame, such as a landmark, from the pose, $X^{-1} b$; `observedInParent<Pose>(b, ...)` measures a point fixed on the pose, such as an antenna, in the parent frame, $X b$. Each `on()` among their arguments weights a vector the point moves with, and one element of a `Repeated` vector is `on(path<Feet>[k], c)`:

<!-- snippet: tests/pages/manifolds.cpp robot-models -->
```cpp
// The robot moves by the twist over the step, X Exp(u dt). Odometry's
// noise is in the robot's frame, which localFrame() says, and the library
// turns it into the world's at each step; noise equal on every axis is the
// same in either frame and is given as a number.
auto motion() {
    Eigen::Matrix3d const slip = Eigen::Vector3d{1e-4, 1e-4, 1e-3}.asDiagonal();
    return Emrys::localVelocity<Robot, Twist>(Emrys::continuousNoise(
        Emrys::on<WorldAttitude>(1e-5),
        Emrys::on<Position>(Emrys::localFrame(slip))));
}

// A landmark fixed in the world, seen from the robot: X^-1 b.
auto sighting(Eigen::Vector3d const & landmark) {
    return Emrys::observedInLocal<Robot>(
        landmark,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Point{}),
        Emrys::additiveNoise(0.01 * Eigen::Matrix3d::Identity()));
}

// A satellite fix of an antenna fixed on the robot, at `antenna` in the
// robot's frame, seen in the world: X b.
auto fix(Eigen::Vector3d const & antenna) {
    return Emrys::observedInParent<Robot>(
        antenna,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Point{}),
        Emrys::additiveNoise(0.25 * Eigen::Matrix3d::Identity()));
}
```

### The filter on a pose

The filter is a `KalmanFilter` like any other:

<!-- snippet: tests/pages/manifolds.cpp robot-filter -->
```cpp
// At the origin facing along x, the heading known to 0.5 rad and the
// position to 1 m, both in the world's frame.
Emrys::ValueVector<State> mean;
mean << Emrys::UnitQuaternion<>::identity(), 0.0, 0.0, 0.0;
Emrys::DifferenceVector<State> const
    variances{0.01, 0.01, 0.25, 1.0, 1.0, 1.0};
auto const prior =
    Emrys::GaussianParams<State>{mean, variances.asDiagonal()};
auto filter = Emrys::KalmanFilter{motion(), prior};
```

An update computes its covariance at the prior mean and then moves the mean, and on a group what carries the covariance to the new mean is the update's choice, an argument of `observe()`: `carries::reset()`, the reset Jacobian, as on every other space; `carries::local()`, which keeps the local frame's error, the update of the left-invariant extended Kalman filter; or `carries::parent()`, which keeps the parent frame's, the right-invariant one's. A measurement whose Jacobian does not depend on the estimate under one of them is of a form that matches it, and `observedInParent()` and `observedInLocal()` name theirs, `local()` and `parent()`, so one filter mixes the two forms and each update needs neither a method nor a carry:

<!-- snippet: tests/pages/manifolds.cpp robot-step -->
```cpp
filter.propagate(dt, Emrys::sure<Twist>(twist));
// Each model names its form, so it needs no method and no carry: the
// sighting keeps the world frame's error, the fix the robot's.
if (!filter.update(Emrys::observe(sighting(landmark), seen))
    || !filter.update(Emrys::observe(fix(antenna), fixed))) {
    break;
}
```

Under `methods::iterated(methods::linearized())` the mean iterates and the covariance follows the carry, after the iterated invariant filter of [Goffin et al. (2024)](reference/bibliography.md#Goffin2024). A sigma-point method spreads its points in the space's frame, and its update carries by the reset unless it names a carry; under the carry of the space's own frame it is the unscented filter on Lie groups of [Brossard, Barrau, and Bonnabel (2020)](reference/bibliography.md#Brossard2020), and the reference of `carries` says where it departs from theirs:

<!-- snippet: tests/pages/manifolds.cpp robot-carry -->
```cpp
// A sigma-point method spreads its points in the space's frame, and
// its update carries the covariance by the reset unless it names a
// carry, here the one that keeps the world frame's error.
auto const spread = Emrys::update(
    filter.state(),
    Emrys::observe(
        Emrys::methods::unscented(),
        sighting(landmark),
        seen,
        Emrys::carries::parent()));
```

The square-root and U-D forms take every carry by carrying their factors; the information forms take only the reset, since even the identity carry moves their reference to the posterior mean, which they do not solve for. A smoother takes a carry too, the reset by default, and under `local()` or `parent()` its step is the invariant Rauch-Tung-Striebel smoother of [van der Laan et al. (2020)](reference/bibliography.md#VanDerLaan2020) ([smoothers.md](smoothers.md)); every other step that moves a mean resets.

### Parts of a pose as distributions

A part of a pose is its rotation alone, or its rotation with any of its vectors, or any node of its tree: `marginal<Position>()` of a state over `Body` is a Gaussian over the pose of its attitude and position, in the pose's frame, and is exact. A pose's vectors without its rotation are not a part, since a step of a vector is a step of the pose, and so are not a marginal; a conditional given the rotation is the Gaussian of the vectors in their own coordinates, and `asComposite()` turns a Gaussian over a pose into one over the `Composite` of its blocks, each vector's differences turned into its own coordinates at the mean, which `asPose<P>()` undoes; both are first order. `independent()` and `join()` put parts together whose errors are independent, and `insert<Path>(state, element, method, model, inputs...)` grows a `Repeated` block by what a model computes from the state, such as a new landmark seen from the pose, with its correlation with the pose:

<!-- snippet: tests/pages/manifolds.cpp robot-local robot-parts -->
```cpp
// The same group with its differences in its local frame, the robot's.
struct Attitude : Emrys::UnitQuaternion<> {};
struct LocalRobot : Emrys::PoseGroup<Attitude, Position> {};

auto const & state = filter.state();
// The position's covariance in the world's coordinates, its lower
// triangle: asComposite() turns each vector's differences into its own
// coordinates at the mean.
auto const blocks = Emrys::asComposite(state);
Eigen::Matrix3d const where = blocks.marginal<Position>().covarianceLower();
// Given the attitude, the position is a Gaussian in its coordinates.
Eigen::Vector4d const attitude = state.mean().head<4>();
auto const given =
    state.conditional<Emrys::TagPath<Robot, WorldAttitude>>(attitude);
// The same estimate in the robot's frame, exact at the mean.
auto const local = Emrys::asSpace<Emrys::Composite<LocalRobot>>(state);
```

### A rotation's chart

A `UnitQuaternion`'s differences are rotation vectors by default, and its second template parameter names another chart, a vectorial parameterization of rotation in the sense of [Bauchau and Trainelli (2003)](reference/bibliography.md#Bauchau2003), written as [Barfoot, Forbes, and D'Eleuterio (2021)](reference/bibliography.md#Barfoot2021) write them: `charts::Cayley<m>`, the higher-order Cayley transforms, of which `Cayley<1>` is the Gibbs vector and `Cayley<2>` the modified Rodrigues parameters, and `charts::GeneralizedRodrigues<a>`, the attitude error of the unscented filter of [Crassidis and Markley (2003)](reference/bibliography.md#Crassidis2003). Every chart agrees with the rotation vector to first order, so it changes no extended filter's estimate, but it changes where a sigma-point method puts its points. A pose takes its rotation's chart:

<!-- snippet: tests/pages/manifolds.cpp rotation-chart -->
```cpp
// An attitude whose differences are modified Rodrigues parameters, as some
// unscented attitude filters spread them, in place of a rotation vector.
struct RodriguesAttitude
    : Emrys::UnitQuaternion<Emrys::frames::Local, Emrys::charts::Cayley<2>> {};
```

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
    [[nodiscard]] Emrys::Linear<1> difference() const { return {}; }

    // Each takes blocks, a sample to a column, and writes through out.
    template <typename X, typename D, Emrys::WritableMatrix Out>
    void plus(
        Eigen::MatrixBase<X> const & x,
        Eigen::MatrixBase<D> const & d,
        Out && out) const {
        out = (x.array() * d.array().exp()).matrix();
    }

    template <typename A, typename B, Emrys::WritableMatrix Out>
    void minus(
        Eigen::MatrixBase<A> const & a,
        Eigen::MatrixBase<B> const & b,
        Out && out) const {
        out = (a.array() / b.array()).log().matrix();
    }

    friend bool operator==(Scale const &, Scale const &) = default;
};

// A block of that kind, named as any other.
struct Gain : Scale {};
using Calibration = Emrys::Composite<Gain>;
static_assert(Emrys::Space<Gain> && !Emrys::isLinear<Gain>);
```

The three constants and `valueDimension()` give its size; a space with a `plus()` has a `minus()` and a `difference()` too, and it has value semantics, with equality. `plus()` and `minus()` are const member templates that take Eigen blocks, because the library calls them on blocks of many columns, such as every particle at once: the inputs by const reference, and `out` as a forwarding reference constrained by `Emrys::WritableMatrix`, which binds a matrix and a temporary block alike and refuses a `const` one. A member that is not of this form keeps the type from being a `Space`, and one that the library cannot see at all, such as a misspelled name, counts as missing, which leaves a plain vector. A space whose values need bringing into a canonical form, as an angle into its range, has a `normalize()` of the same kind. The `Space` concept in the reference lists what a space provides.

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

A space of your own is a Lie group, and serves where the library needs one, such as in `localVelocity()`, when it also gives the members the `LieGroup` concept lists: the product, the inverse, the identity, the exponential and the logarithm, the adjoint, and the right Jacobian, each writing through `out` as `plus()` does, and a frame if its product does not commute. `Checks/GroupChecks.h`, which no umbrella header includes, checks those members against each other and against `plus()` and `minus()`; `Emrys::checks::checkGroup(space, a, b, d)` runs every relation at two values and a step, for a test of your own to call.

## Sources

The $\boxplus$ and $\boxminus$ operators over a state space are those of [Hertzberg, Wagner, Frese, and Schröder (2013)](reference/bibliography.md#Hertzberg2013), and a group's in its local frame are the right-hand ones of [Solà, Deray, and Atchuthan (2018)](reference/bibliography.md#Sola2018), whose right Jacobian is the attitude's reset Jacobian. The groups of a rotation and its vectors, the invariant filters on them, and the two frames' errors are those of [Barrau and Bonnabel (2017)](reference/bibliography.md#Barrau2017).
