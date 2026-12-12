# State spaces

A filter's state is a vector in a space whose shape the library knows: which coordinates are plain values, which wrap, which are rotations, and how long its values and its differences are. This page says how to declare a space and how to compute on its values and differences.

## Declaring a space

A state is a `Composite` of blocks, each a type derived from a coordinate type so that models can name it:

```cpp
struct Position : Emrys::Linear<2> {};
struct Heading : Emrys::RadiansPi<1> {};   // periodic, in [-pi, pi)
struct Attitude : Emrys::UnitQuaternion {};
using State = Emrys::Composite<Position, Heading>;
```

The coordinate types are `Linear<N>`, the periodic `RadiansPi`, `Radians2Pi`, `Degrees180`, and `Degrees360`, and `UnitQuaternion`. A fixed-size space is an empty type, so it is named, not passed: `GaussianParams<State>{mean, cov}`, `Emrys::minus<State>(a, b)`, and `Emrys::simulate<State>(...)`. A space that holds a count, one with a `Repeated` block, is passed as an instance, `Emrys::minus(space, a, b)`, wherever its size can't be read from the vectors.

## Values and differences

A space's values and its differences can differ: a heading's differences wrap into [-pi, pi), and a unit quaternion's four coordinates have three-coordinate rotation vectors as differences. A covariance is over the differences, so an attitude-and-bias state has 7 values and a 6 by 6 covariance. Take an error with `Emrys::minus<State>(a, b)`, never `a - b`, and apply a correction with `Emrys::plus<State>(x, delta)`; a space with a count is passed instead, `Emrys::minus(space, a, b)`. The space sizes its Eigen types, so no dimension is written out: `Emrys::ValueVector<State>` is a value, such as a mean or a true state, `Emrys::DifferenceVector<State>` a difference, such as an error or a covariance's diagonal, and `Emrys::DifferenceMatrix<State>` a covariance; `DifferenceMatrix<Position, State>` is a matrix from the state's differences to a measurement's, such as `H`. A block names its own, `ValueVector<Position>`, and a resizable space's are dynamic with its bound. A covariance given by its variances is `variances.asDiagonal()`, as in `GaussianParams<State>{mean, Emrys::DifferenceVector<State>{4.0, 4.0, 1.0, 1.0}.asDiagonal()}`.

## Differences in your models

Writing a model's arithmetic with the space's operations is recommended, not required. The examples keep track of which vectors are values and which are differences. A block that is a difference of another quantity, such as a gyroscope's bias, is declared in that quantity's difference space, `struct Bias : Emrys::DifferenceSpace<Gyro> {};`, and the model applies differences with the space's operations: `Emrys::less<Gyro>(reading, bias)` for a reading less its bias, `Emrys::plus<Heading>(heading, turn)` for a step, and `Emrys::minus<Position>(a, b)` for the difference of two values. Doing so keeps a model right on every space and when a space changes, so we recommend it. You may leave it out. On a `Linear` space `plus()`, `less()`, and `minus()` are `+`, `-`, and `-`, and the filter normalizes the values a model returns, so bare arithmetic is also right on an angle that the model returns as a value: `block<Gyro>(inSpace, x) - block<Bias>(inSpace, x)` and `heading + dt * turnRate` both work. Bare arithmetic goes wrong on a space whose `plus()` is not addition, such as a unit quaternion, and on a difference of angles that the model uses itself, such as a steering command `gain * (goal - heading)`, which turns the long way round across the seam at pi. Where your spaces are linear, or you have checked those cases, plainer code can be the better trade.

## Scalars

Everything takes its scalar from its parameters, `double` by default. A `float` filter is spelled with `float` parameters throughout.
