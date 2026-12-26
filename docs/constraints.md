# Constraining a filter's state

Some knowledge of a state is not a measurement: a car is on its road, a quantity is never negative, a set of fractions sums to one. When the model already keeps such a constraint, it belongs in the state's space, which then has only the coordinates the constraint leaves free: a unit quaternion is a rotation's four numbers with their norm held to one, and its covariance is over the three directions the norm leaves. A linear equality $D x = d$ is the same kind of object, a flat surface whose tangent space is the null space of $D$, and a state that always meets it can be given in coordinates along that surface. `Emrys::constrain()` is for the constraints a model doesn't keep: one the user knows and the model doesn't, one that holds at some times and not others, or one across blocks the user would rather keep whole. It applies a constraint to a filter's `state()` between steps, where the caller chooses, as upkeep is ([upkeep.md](upkeep.md)).

## Equalities

<!-- snippet: tests/pages/filters.cpp constrain-tags constrain-equality -->
```cpp
struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
using State = Emrys::Composite<Position, Velocity>;

// The car is on the road y = x / 2.
auto const onRoad = Emrys::equality<Position>(
    Eigen::RowVector2d{0.5, -1.0},
    Eigen::Matrix<double, 1, 1>{0.0});
auto const projected = Emrys::constrain(filter.state(), onRoad);
```

`Emrys::equality<Paths...>(D, d)` names the blocks that $D$'s columns are the coordinates of, in the order of its columns, and $D$ has a row per constraint. `constrain()` projects the estimate onto the surface $D x = d$ in the metric of its covariance, the projection of [Simon and Chia (2002)](reference/bibliography.md#Simon2002) as [Gupta and Hauser (2007)](reference/bibliography.md#Gupta2007), §3.1, give it: the mean moves to the point of the surface the estimate makes most probable, and the covariance loses the directions $D$ fixes, so that $D P D^T = 0$ after it. That is the Kalman update by $D x$ observed with no noise, which each form takes a row at a time as it takes a measurement, without the small noise that would stand in for zero and the ill-conditioning it brings.

The projected covariance is singular along $D$. That is the result, not a failure: sigma-point methods spread from the pivoted root where the triangular one fails ([sigma-points.md](sigma-points.md)), and the next propagation adds the process noise back. A density read before then fails to factorize, and `toDensity(Emrys::roots::ridge())` repairs it, widening the constrained directions by the ridge it adds; a ridge inside `constrain()` would undo the constraint it applied, so there is none.

## Inequalities

<!-- snippet: tests/pages/filters.cpp constrain-inequality -->
```cpp
// It never drives backward along the road, (2, 1).
double const inf = std::numeric_limits<double>::infinity();
auto const forward = Emrys::inequality<Velocity>(
    Eigen::RowVector2d{2.0, 1.0},
    Eigen::Matrix<double, 1, 1>{0.0},
    Eigen::Matrix<double, 1, 1>{inf});
auto const truncated = Emrys::constrain(filter.state(), forward);
```

`Emrys::inequality<Paths...>(D, lower, upper)` bounds each row of $D x$ between its entries of `lower` and `upper`, an infinity where a row has one bound. A Gaussian truncated at the bounds is not a Gaussian, so `constrain()` replaces it with the truncated density's mean and covariance, the density truncation of [Simon and Simon (2010)](reference/bibliography.md#Simon2010), one row at a time in the order of $D$'s rows. The result depends on that order, and it moves an estimate that already meets the bounds toward their inside, as the truncated density's mean lies inside them; an estimate far from either bound barely moves.

## Across blocks

A constraint's paths may name several blocks, and $D$'s columns then run through the first block's coordinates, then the next's:

<!-- snippet: tests/pages/filters.cpp constrain-across -->
```cpp
// Half a second ahead, p + v / 2, it is on the road too.
auto const ahead = Emrys::equality<Position, Velocity>(
    Eigen::RowVector4d{0.5, -1.0, 0.25, -0.5},
    Eigen::Matrix<double, 1, 1>{0.0});
```

Each block's values must form a vector space: a `Periodic` coordinate or a group such as `UnitQuaternion<>` has no linear constraint, and naming one is a compile error. A block with a reset elsewhere in the state is fine: when the projection moves it through its correlation with the constrained blocks, its reset carries the covariance as an update's does.

## Which states take a constraint

- `KalmanFilter`, `SqrtKalmanFilter`, and `UdKalmanFilter` take both kinds. `InfoFilter` and `SqrtInfoFilter` refuse both at compile time, since an equality makes the precision infinite along $D$; convert the state with `toGaussian()` or `toSqrt()`, constrain it, and convert it back ([kalman-forms.md](kalman-forms.md)).
- A mixture, such as a `MixtureFilter`'s state, and a hybrid, such as an `ImmFilter`'s, constrain each component and reweight it by what the constraint says of it: by the density of $d$ under the component for an equality, the exact conditioning of the mixture on $D x = d$, and by the mass the component gives the bounds for an inequality. A component that cannot meet the constraint is removed from a mixture, and takes weight zero in a hybrid.
- A `ParticleFilter`'s particles take an inequality exactly: each particle outside the bounds loses its weight. An equality, which no particle meets, moves each particle onto the surface by the projection the Gaussians take, in the metric of the particles' weighted covariance, keeping the weights and the particles' spread along the surface.
- An `RbParticleFilter`'s or an `RbPointMassFilter`'s constraint names the sampled block alone, or the rest alone. On the sampled block, an `RbParticleFilter`'s particles are constrained as a particle set's are; on a grid, an inequality removes the cells whose centers lie outside the bounds, and an equality projects the centers of a grid of points (`pointGrid()`), which a regular grid, its centers fixed by its spacing, refuses at compile time. On the rest, each Gaussian is constrained and its particle or cell reweighted, as a mixture's components are. A state whose Gaussians share one covariance takes only an equality there, and only on a rest with no reset, since a truncation or a reset would give each its own.

## Errors

`constrain()` returns `std::expected<void, Emrys::NumericError>`, and an error leaves the state as it was. A row the state is already certain of, as after the same equality was applied before, changes nothing if the state meets it, so a constraint applied after every update costs nothing once the dynamics preserve it; a certain row the state contradicts is `NotPositiveDefinite` for an equality and `ZeroSum` for an inequality. A mixture none of whose components can meet a constraint, and particles none of which lie inside an inequality's bounds, are `ZeroSum`.
