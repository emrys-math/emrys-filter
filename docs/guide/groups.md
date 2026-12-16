# Lie groups and the invariant EKF

Review notes on Lie groups as spaces, the family of poses, the policy that carries a covariance
through an update, the models that read and write a pose, and the invariant extended Kalman filter
that `KalmanFilter` becomes on them. Each section says what a piece does, shows what using it looks
like, and raises questions marked **Q*n***, which are collected at the end. §1 to §4 cover the
spaces; §5 the carry; §6 and §7 the models; §8 the sigma-point methods; §9 a pose whose size is
known at run time; §10 the example; §11 the evidence gathered before any of this was built; §12
what was checked and what is missing.

This review differs from the others here in what it reviews: a prototype, on the branch
`groups-prototype`, of roadmap step 17zf. Nothing in it has landed. It was built on 2026-11-19 to
try the design's open questions against code, so every question below is followed by the answer the
prototype implements, marked *Proposed*, and each is open until it is marked decided. Where this document disagrees
with [lie-groups], [covariance-reset], [model-placement], and [unit-quaternion] in
[decisions.md](../design/decisions.md), this document is the newer one; "Decisions so far" lists
what was decided and is not yet written there.

Headers reviewed: `Spaces/Group.h`, `Checks/GroupChecks.h`, `Spaces/ExtendedPose.h`, the group
members of `Spaces/UnitQuaternion.h`, the carries in `Spaces/Reset.h` and `Models/Condition.h`,
`roots::leftSide()` in `Distributions/Roots.h`, `Models/GroupModels.h`, `Models/Insertion.h`, and
what changed for a pose's parts in `Models/ResolvedReads.h`, `Models/MeasurementReads.h`,
`Models/ProcessModel.h`, `Models/NamedArguments.h`, `Spaces/Indexing.h`, and `Distributions/Gaussian.h`.
Tests: `tests/Spaces/group.cpp` and `tests/Models/carries.cpp`, `group_parts.cpp`,
`group_run_time.cpp`, and `group_models.cpp`. Example: `examples/invariant_ekf.cpp`. Roadmap: step
17zf.

The examples were run against the commit that added this document (`groups-prototype`,
2026-11-21), with Clang 21.1 (MSVC's library), GCC 14.3 (Linux), and MSVC 19.50. Outputs shown in
comments are the printed results, the same on the three compilers except for residuals at rounding
size, which are Clang's, and for §10's example, whose random draws depend on the standard library.
These were the prototype's first compiles with GCC and MSVC, and each rejected code that Clang
takes: GCC a lambda's return type named through an alias inside a function that a member
declaration evaluates, and a lambda repeated by a pack expansion that names the class's members;
MSVC a `requires` expression inside a `static_assert` in a generic lambda. The same commit rewrote
the three. Compiler errors are quoted from Clang.

## Decisions so far

These are in decisions.md and are taken as given: a space is a set with $\boxplus$ and $\boxminus$
[difference-spaces]; `UnitQuaternion` applies its increment on the right [unit-quaternion]; an
update that moves the mean resets the covariance to the tangent space at the new mean
[covariance-reset]; blocks are named by the user's tags [tag-addressing]; a state may hold several
blocks of run-time size [several-resizable-blocks]; a function may return its Jacobian
[returned-jacobians]; a sigma-point rule spreads along axes that are a policy [sigma-point-axes];
and the library implements published algorithms [published-algorithms-only].

These were decided for this step on 2026-11-18 and 2026-11-19 and are not yet in decisions.md.
They go there, and [lie-groups], [covariance-reset], [model-placement], and [unit-quaternion]
change, when the questions below are closed.

- **No space has a side.** Every group applies its increment on the right,
  $X = \hat{X} \cdot \mathrm{Exp}(\xi)$, so every difference is a step on the right side (§2).
  *Reversed 2026-12-14 by Q14:* a group space says which frame its differences are in, the
  local frame by default.
  [lie-groups] says each pose space has "the side its increment is applied on".
- **The sides are named right and left**, for where $\mathrm{Exp}(\delta)$ sits in the product
  (§2), wherever the text means a side: "right-side differences". *Amended 2026-12-13 by Q9:* the API's
  names say the frame instead, local or parent, as `frames::Parent` and `carries::parent()` do.
  Body and world fit only a pose from body to world coordinates, and say only what a side means
  for one, or what a sensor measures (decided 2026-11-19, recorded 2026-11-27).
- **The side belongs to the update, as a policy** (§5). [covariance-reset] has the reset alone.
- **A group may have a size known only at run time, from the start** (§3, §9). [lie-groups] names
  $SE(3)$ and $SE_2(3)$.
- **`Linear` and `Periodic` are Lie groups**, under addition (§1).
- **The adjoint carry on a space that is not a group is a compile error** (§5).
- **A part's differences are steps on the pose's right side, everywhere in the API** (§4).
- **Separate models write parts of one pose, and a read of its vectors takes the smaller pose** of
  the rotation and the vectors read, not the whole pose (§6, Q1; decided 2026-12-13).
- **A pose is a rotation and the vectors that share it, and its children** (§3, decided
  2026-12-13; children and `Join` built 2026-12-14). Poses with rotations of their own, each to the world, are siblings in a
  `Composite`; a child is the transform from its parent's frame. A vector is the only way to share a
  rotation. The group of a tree is the product of its nodes' groups; `Join<P...>` is the pose of
  poses that share a rotation.
- **A marginal keeps the rotation, a conditional is given it, and parts are put together by
  `independent()` or `join()`** (§4, Q2; decided 2026-12-13; built 2026-12-14).
- **`asComposite()` and `asPose<>()` convert between a pose and the `Composite` of its blocks**,
  to first order (§4, Q10; decided 2026-12-13, built for a Gaussian in moments).
- **A pose's own frame is its local frame, and the one it is expressed in its parent frame**, in
  every name and wherever the text means one; noise placed as a matrix names `localFrame()` on a
  pose and nothing on a `Composite` (§6, Q11; decided 2026-12-13, built).
- **`PoseGroup`, `localVelocity()`, `carries::local()`, `parent()`, and `reset()`,
  `observedInParent()` and `observedInLocal()`** (§3, §5, §7, Q5; decided and built 2026-12-13).
- **Every `Periodic` space of one coordinate heads a pose**, one period being one turn (§3, Q6;
  decided 2026-12-13).
- **Every pair of root and carry compiles; a default always has a source, and a table in the
  documentation says which pairs have one** (§8, Q9; decided 2026-12-13, not built). With it
  [published-compositions] gained a part used outside an assumption its source states.
- **A carry is a policy of a filter's update; the reset applies wherever else a mean moves**, and
  the smoother follows the invariant RTS smoother (§5, Q4; decided 2026-12-13, built 2026-12-14).
- **`affine()` extends to a group block, defined by $\boxplus$**; $b$'s weights are variadic
  `on<>()` items; a claim about cost needs a benchmark (§7, Q8; decided 2026-12-13, not built).
- **Under `Iterated`, an invariant carry takes the covariance from the prior's Jacobian, and the
  reset from the last iterate's**, after Goffin et al. (2024) (§5, Q12; decided 2026-12-13, not
  built).
- **`compose(space, a, b)` is the group product**, as in GTSAM and manif, and as "composition"
  means in mathematics: one after the other. **The models' `compose()` is now `blockwise()`** and
  `Composition` is `Blockwise`: `blockwise(range, bearing)` measures `Composite<Range, Bearing>`,
  block by block. It never means "this model on every block", which is `onEach`.
  **`UnitQuaternion::exponential()` and `logarithm()` are now `exp()` and `log()`**, the names of
  the concept's members. Rejected: `times()` for the product, which is not the field's name and
  reads oddly on `Linear`; `sideBySide()`, `stack()`, `join()`, `assemble()`, and `composeModels()`
  for the models; `composeGroups()` and `composeSpaces()`, which would mean building a product
  space, as `Composite` does.
- **Where a Jacobian does not depend on the estimate, the library does not differentiate at each
  step** (§7).
- **A sigma-point method gets the left side** (§8).
- **Noise in a frame other than the body's is an uncertain input** that the dynamics read
  [propagation-inputs], not a new kind of noise (§6).
- **A published result is not confirmed again before building.** That the invariant filter does
  better than a conventional one from a large initial error, and that contact points and landmarks
  belong inside the group, are the literature's. The example shows the first; no test depends on
  either.

## 1. Spaces and groups

A **space** is a set of values where a value can be moved by a small difference,
$x \boxplus \delta$, and two values have a difference, $a \boxminus b$
([Hertzberg et al. (2013)](../reference/bibliography.md#hertzberg2013), [difference-spaces]). That
is all the `Space` concept asks for.

A **group** is a space where two values also combine into a third, every value has an inverse, and
one value is the identity. In a Lie group the product determines the other two operations
([Solà, Deray, and Atchuthan (2018)](../reference/bibliography.md#sola2018), whose right-side
$\oplus$ and $\ominus$ these are):

$$x \boxplus \delta = x \cdot \mathrm{Exp}(\delta), \qquad
  a \boxminus b = \mathrm{Log}(b^{-1} \cdot a).$$

"Space" stays the word every user meets. "Group" names the added capability, as the concept
`LieGroup`, which refines `Space`.

| Space | A group? | Product |
| --- | --- | --- |
| `Linear` | yes | addition |
| `Periodic` | yes | addition modulo the period |
| `UnitQuaternion` | yes | the quaternion product |
| `Composite`, `Repeated` | when every block is | block by block |
| `ExtendedPose` (§3) | yes | a rotation acting on vectors |
| `Finite`, `Named`, `DiscreteProduct` | no | sets of labels |
| a user's space | not necessarily | a unit direction vector cannot be one |

- **Not every space is a group.** The 2-sphere has no continuous group operation, and a unit
  direction (a gravity direction, a bearing) is a common state. It still has a $\boxplus$ and a
  $\boxminus$, so `Space` stays the broader concept.
- **The same values can form different groups.** `Composite<Attitude, Position>` and a pose hold
  the same seven numbers. The composite adds a position increment directly; the pose rotates it by
  the attitude first (§3).

A space with a `plus()` of its own is a group when it also has the members `compose(a, b, out)`,
`inverse(a, out)`, `identity(out)`, `exp(d, out)`, `log(a, out)`, `adjoint(a, out)`, and
`rightJacobian(d, out)`. Each takes one column per operand and writes coefficients through its last
argument, as `plus()` does. `UnitQuaternion` and `ExtendedPose` have them. `Linear`, `Periodic`,
`Composite`, and `Repeated` have none: the free functions add, or go block by block.

The library and its users call the free functions `compose()`, `inverse()`, `identity()`, `exp()`,
`log()`, `adjoint()`, `rightJacobian()`, and `leftJacobian()`, which return coefficient vectors and
matrices. Each takes the space first, since a group of run-time size keeps its count in the
instance, and a fixed-size group may be named as a template argument instead:

```cpp
struct Attitude : UnitQuaternion<> {};
struct Bias : Linear<3> {};
struct Heading : RadiansPi<> {};
using AttitudeAndBias = Composite<Attitude, Bias>;

static_assert(LieGroup<Bias> && LieGroup<Heading> && LieGroup<Attitude> && LieGroup<AttitudeAndBias>);

Eigen::Vector4d const a = UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs();
Eigen::Vector4d const b = UnitQuaternion<>::exp(Eigen::Vector3d{-1.1, 0.3, 0.2}).coeffs();
Eigen::Vector3d const d{0.3, 0.5, -0.4};

// x [+] d is x Exp(d), and a [-] b is Log(b^-1 a).
Eigen::Vector4d const moved = Emrys::compose<Attitude>(a, Emrys::exp<Attitude>(d));
apart(Emrys::plus<Attitude>(a, d), moved);                                      // 0.0e+00
Eigen::Vector3d const between = Emrys::log<Attitude>(Emrys::compose<Attitude>(Emrys::inverse<Attitude>(b), a));
apart(Emrys::minus<Attitude>(a, b), between);                                   // 5.6e-17

// The adjoint moves a step from the right of a value to its left: a Exp(d) = Exp(Ad_a d) a.
Eigen::Vector3d const turned = Emrys::adjoint<Attitude>(a) * d;
apart(Emrys::compose<Attitude>(Emrys::exp<Attitude>(turned), a), moved);        // 1.1e-16

// A heading composes by addition and wraps.
Emrys::compose<Heading>(Eigen::Matrix<double, 1, 1>{3.0}, Eigen::Matrix<double, 1, 1>{1.0});   // -2.2832
```

`apart()` is the scratch program's largest absolute difference of two vectors or matrices. The
adjoint of a `Composite` is its blocks' adjoints on the diagonal, and a `Linear` block's is the
identity. For `Composite<Attitude, Bias>` at `a` with any bias:

```
 0.425 -0.820 -0.383  0.000  0.000  0.000
 0.573  0.571 -0.588  0.000  0.000  0.000
 0.701  0.031  0.713  0.000  0.000  0.000
 0.000  0.000  0.000  1.000  0.000  0.000
 0.000  0.000  0.000  0.000  1.000  0.000
 0.000  0.000  0.000  0.000  0.000  1.000
```

`isAbelian<S>` is true of a space whose product commutes, so that its adjoint is the identity at
every value: a group under addition, or a `Composite` or `Repeated` of such. The adjoint carry
(§5) does nothing there, and such a group takes no frame (Q14).

`Checks/GroupChecks.h` checks a group's members against each other, for the author of a group written from
scratch to run in a test. No umbrella header includes it, and its functions are in `Emrys::checks`.
Each relation has a function that takes only what the relation needs and returns its residual, the
largest absolute coordinate of what should be zero: `checkIdentity(space, a)` and
`checkInverse(space, a)`, on both sides; `checkAssociativity(space, a, b, d)`, with the third value
$\mathrm{Exp}(d)$; `checkLogOfExp(space, d)`; `checkPlus(space, a, d)` and `checkMinus(space, a,
b)`, against the two formulas above; `checkAdjoint(space, a, d)`, against the product; and
`checkRightJacobian(space, d)` and `checkLeftJacobian(space, d)`, against the automatic derivatives
of $\mathrm{Log}(\mathrm{Exp}(d)^{-1} \mathrm{Exp}(d + \epsilon))$ and $\mathrm{Log}(\mathrm{Exp}(d
+ \epsilon) \mathrm{Exp}(d)^{-1})$. `checkGroup(space, a, b, d)` runs all nine:

```cpp
Emrys::checks::GroupCheck const check = Emrys::checks::checkGroup(Attitude{}, a, b, d);
check.largestResidual();   // the largest of the nine

// One relation at more values: the right Jacobian along a line of steps.
for (double t = 0.5; t < 3.0; t += 0.5)
{
    Emrys::checks::checkRightJacobian(Attitude{}, Eigen::Vector3d{t * d});
}
```

*Since the rebase.* The user decided that the checks are in `Checks/` and `Emrys::checks`, out of
the umbrella headers, one function per relation, with the left Jacobian and the inverse on the left
added, and `worst()` renamed `largestResidual()` (decisions.md [layered-headers]).

The tests call it on every group in the table, on a pose of run-time size, and on a planar pose in
degrees.

`UnitQuaternion` keeps `exp(d)` returning Eigen's quaternion and `log(q)` taking one, beside
`map()`, as overloads of one argument fewer than the members. No other group has a typed view,
because Eigen has no type for one.

> **Q7.** *Decided 2026-11-27.* As above. The members write through `out`, as a space's `plus()`,
> `minus()`, and `resetJacobian()` do; that precedent is enough. `UnitQuaternion` keeps its typed
> overloads. The free functions keep the names `exp` and `log` in `Emrys`, beside `std::exp` under
> `using namespace Emrys`, which overload resolution tells apart. Whether the free functions should
> take and return `Eigen::Quaternion` for a unit quaternion has good arguments each way: they keep
> returning coefficients, and the question waits on users' feedback
> ([user-questions.md](../design/user-questions.md)).

> **Q15.** Should the chart in which a filter steps and spreads a rotation's differences be a choice
> apart from `exp()` and `log()`? *Raised 2026-12-15* by the attitude benchmark's pair against
> sfwa/ukf (#17), which follows USQUE,
> [Crassidis and Markley (2003)](https://doi.org/10.2514/2.5102): its attitude error is a vector of
> generalized Rodrigues parameters, where `UnitQuaternion`'s is a rotation vector.
>
> A chart here is a map $R$ from a 3-vector to a rotation with $q \boxplus \delta = q \otimes
> R(\delta)$, $R(0) = I$, $R(-\delta) = R(\delta)^{-1}$, and the identity as its derivative at zero,
> so `less()` undoes `plus()` exactly in every chart and every chart agrees with the rotation vector
> to first order. An extended filter's estimate depends on the chart only at second order, since a
> model's Jacobian at the mean is the same in all of them. An unscented filter's depends on it at its
> sigma points: at an angle $\theta$ from the mean, the modified Rodrigues parameters differ from the
> rotation vector by about $\theta^3/48$ and the Gibbs vector by about $\theta^3/12$, and two
> unscented filters that differ only in their chart give different estimates with neither wrong.
>
> [Barfoot, Forbes, and D'Eleuterio (2021)](https://arxiv.org/abs/2103.07309) write each such chart
> by a generating function: the chart's vector of a rotation by $\theta$ about the unit axis $a$ is
> $\phi(\theta)\, a$, with $\phi(\theta)/\theta \to 1$ (eq. 16), and the rotation and its Jacobian
> follow from $\phi$ (eqs. 19 and 22). Two families of one parameter hold the charts in use:
>
> | Family | $\phi(\theta)$ | Members |
> | --- | --- | --- |
> | Barfoot et al., eq. 44 | $2m \tan(\theta / 2m)$ | $m = 1$ the Gibbs vector, $m = 2$ the modified Rodrigues parameters, $m \to \infty$ the rotation vector |
> | Crassidis and Markley | $2(a + 1) \sin(\theta/2) / (a + \cos(\theta/2))$ | $a = 0$ the Gibbs vector, $a = 1$ the modified Rodrigues parameters |
>
> The Gibbs vector and the modified Rodrigues parameters are rational in the quaternion both ways
> but for a square root in the Gibbs vector's inverse; the modified Rodrigues parameters of a
> quaternion with $w \ge 0$, which the space keeps, are $4 q_v / (1 + w)$ and never reach their
> singularity.
>
> A pose's step is not block by block, $\mathrm{Exp}(\rho, \phi) = (\mathrm{Exp}(\phi), V(\phi)
> \rho)$, so a rotation's chart does not say how a pose moves its vectors. Barfoot et al. extend
> each chart to SE(3) as $(C(\phi), J(\phi)\, \rho)$, with $J$ the chart's SO(3) Jacobian (eqs. 34
> and 39); with the rotation vector it is $\mathrm{Exp}$. A scratch program checked on 2026-12-15,
> for the rotation vector, the Gibbs vector, the modified Rodrigues parameters, and $a = 0.5$, that
> it satisfies $T(-\xi) = T(\xi)^{-1}$ to $10^{-15}$ and has the identity as its derivative at zero,
> and that $J$ has the closed forms $(I + \phi^\wedge/2)/(1 + t^2)$, $t^2 = |\phi|^2/4$, for the
> Gibbs vector and $I/(1 + t^2) + \phi^\wedge/(2(1 + t^2)^2) + \phi^{\wedge 2}/(8(1 + t^2)^2)$,
> $t^2 = |\phi|^2/16$, for the modified Rodrigues parameters. No source found uses a chart other
> than the rotation vector for a pose in a filter.
>
> *Decided 2026-12-15, built 2026-12-15:*
> - The chart is a template parameter of the space after the frame that Q14 adds,
>   `UnitQuaternion<frames::Local, charts::Cayley<2>>`, and `charts::RotationVector` by default.
>   `plus()`, `minus()`, and the reset Jacobian follow the chart; `exp()`, `log()`, `compose()`, the
>   inverse, and the adjoint stay the group's.
> - A chart is a concept, `RotationChart`, that a user's chart satisfies by giving $\phi$,
>   $d\phi/d\theta$, $d^2\phi/d\theta^2$, and $\theta(\phi)$. The second derivative, which the
>   decision did not name, is what a pose's reset Jacobian takes: the block below the rotation's
>   columns differentiates the chart's Jacobian. The rotation, its Jacobian, a pose's step, and the
>   reset are written once from these, and are the definition; a built-in chart specializes them in
>   closed form, and a test checks each specialization against the generic path and the reset
>   against central differences of `plus()` and `minus()`.
> - The first family is `charts::Cayley<m>`, the higher-order Cayley transforms of
>   [Bauchau and Trainelli (2003)](../reference/bibliography.md#bauchau2003), with $m$ a positive
>   integer, as Barfoot et al. give it: `Cayley<1>` is the Cayley transform, the Gibbs vector, and
>   `Cayley<2>` the modified Rodrigues parameters. The second is `charts::GeneralizedRodrigues<a>`,
>   with $a \ge 0$ a floating-point template parameter, whose $a = 0$ and $a = 1$ resolve to
>   `Cayley<1>` and `Cayley<2>`, so that two spaces with the same chart are one space. The rotation
>   vector is a type of its own, by today's `exp()` and `log()`, and the reference says it is the
>   first family's limit as $m$ grows, which the paper does not state.
> - A `PoseGroup` takes its rotation's chart, and steps as Barfoot et al.'s
>   $(C(\phi), J(\phi)\, \rho)$, each vector of an extended pose by $J(\phi)$ times its own part. A
>   pose that overrode its rotation's chart would put the marginal of its rotation (Q2) in another
>   chart than the rotation's space says. The rotation block of the step does not depend on $\rho$,
>   so the marginal is in the rotation's chart.
> - The adjoint relates the two frames' differences exactly in every chart, since conjugation turns
>   a chart's vector as it turns a rotation vector, so the carries and `asSpace()` are unchanged;
>   `asSpace()` refuses a target whose rotation is in another chart.

## 2. One side

Every group puts its increment on the right, $X = \hat{X} \cdot \mathrm{Exp}(\xi)$, as
`UnitQuaternion` did before this step. The differences are then steps on the right side, which for
a pose from body to world coordinates are steps in the body frame; the left side,
$X = \mathrm{Exp}(\zeta) \cdot \hat{X}$, has them in the world frame. Body and world fit only that
kind of pose, so the library's names and this document say "right side" and "left side". In the
papers' vocabulary the right side is the *left-invariant* error $\hat{X}^{-1} X$; the names are
crossed, and this document keeps "left-invariant" and "right-invariant" for the published filters
([Barrau and Bonnabel (2017)](../reference/bibliography.md#barrau2017), as given in
[Brossard, Barrau, and Bonnabel (2020)](../reference/bibliography.md#brossard2020) and
[Solà, Deray, and Atchuthan (2018)](../reference/bibliography.md#sola2018)).

There is no side parameter on any space, for two reasons.

- With the reset, the choice changes no estimate. The two error coordinates are related exactly,
  $\mathrm{Exp}(\mathrm{Ad}_{\hat{X}} \xi) \cdot \hat{X} = \hat{X} \cdot \mathrm{Exp}(\xi)$, and the
  reset preserves the relation $P_\text{left} = \mathrm{Ad}_{\hat{X}} P_\text{right}
  \mathrm{Ad}_{\hat{X}}^T$ through every step. §11's first table measures it: under `Linearized`
  the two sides' means agree to $10^{-14}$ rad over 1000 steps.
- A parameter that changes only the frame the covariance and the process noise are expressed in
  would be chosen wrongly without any visible error.

Without the reset the side does matter, and the two published invariant filters omit the reset. In
one set of coordinates they and the library's filter differ only in the matrix that carries the
covariance after an update. That is why the side is a policy of the update (§5).

> **Q14.** Should a group space say which frame its differences are in? *Raised 2026-12-14* by the
> invariant filter's benchmark ([benchmarks.md](../design/benchmarks.md), 2b). It runs the
> right-invariant EKF, which the library writes as a pose with differences in its local frame and
> `carries::parent()`: each update multiplies the covariance by
> $\mathrm{Ad}_{\mathrm{Exp}(-\delta)}$ on both sides, and each propagation forms $F P F^T$ with
> $F = \mathrm{Ad}_{\mathrm{Exp}(-\omega \Delta t)}$. The hand-written filter keeps its covariance
> over differences in the parent frame, where both matrices are the identity, and a Callgrind
> breakdown found those products the largest part of what the library's step costs over the hand
> code's.
>
> The first reason above against a side, that the side changes no estimate, is the reason a choice
> of frame is safe to offer: the frame is a representation, chosen for its cost, as a Gaussian form
> is. The second, that a parameter changing the frame of the covariance and the process noise would
> be chosen wrongly with no visible error, holds only if what the user writes changes meaning with
> it, and it need not: noise names its frame, `localFrame(Q)` (Q11), a model writes its Jacobian
> over its blocks' own differences (§6), and a carry names the frame whose error it keeps (§5).
>
> Three other answers were weighed and rejected. *The group chooses the carry*, or *the group's
> frame is the default carry*: §11's consistency table has the carry that matches a measurement's
> form the most consistent and the other invariant carry the least, at wide priors, so a carry
> fixed by the space would give every measurement of the other form the worst of the three.
> *Carries removed*, the update keeping the error of the space's frame where the model's form
> matches it and resetting otherwise: that keeps less API, gives up the best carry for the
> measurements of the other form in a filter that mixes forms, and drops a published filter that
> mixes them. The carry stays the update's, the model's form stays its default under
> `Linearized`, and the frame decides only what each carry costs.
>
> *Decided 2026-12-14, not built:*
> - `InParentFrame<G>`, for any `LieGroup` `G`, is `G` with its increment on the left,
>   $X = \mathrm{Exp}(\zeta) \cdot \hat{X}$, and its differences in the parent frame; `G` keeps its
>   increment on the right and its differences in the local frame, the default. It is a space, so a
>   tag derives from it and it sits in a `Composite` beside biases:
>   `struct Body : InParentFrame<PoseGroup<Attitude, Position>> {};`. The spelling is proposed.
> - Each carry keeps the same error in either frame, and the library computes its $G$ in the
>   space's: on differences in the parent frame `carries::parent()` is the identity and costs
>   nothing, `carries::local()` is $\mathrm{Ad}_{\mathrm{Exp}(\delta)}$, and `carries::reset()` is
>   that space's reset Jacobian. Under `Linearized` and its iterated form the frame changes no
>   estimate. A user chooses the frame whose carry is the identity for the measurements that
>   dominate: landmarks seen from the body take the parent frame, position fixes the local one.
> - What a user writes keeps its meaning in either frame. A matrix of noise names its frame,
>   `localFrame(Q)` or a new `parentFrame(Q)`, and the library turns it into the space's
>   differences, by the adjoint at the step's mean; a model's Jacobian over its blocks' own
>   differences is turned likewise; a prior, and a covariance read back, are over the space's
>   differences, and a conversion between `G` and `InParentFrame<G>`, exact at the mean,
>   $P' = \mathrm{Ad}_{\hat{X}} P \, \mathrm{Ad}_{\hat{X}}^T$, takes one to the other.
> - A part's differences are steps in the space's frame (§4). The smaller pose of the rotation and
>   some of its vectors stays exact, since dropping vectors is a homomorphism and commutes with
>   $\mathrm{Exp}$ on either side.
> - A sigma-point method spreads from the space's differences. `roots::local()` and
>   `roots::parent()` are removed, with Q9's table of root and carry: the two spreads are roots of
>   one covariance in two frames, which the space's frame now chooses. A model's `DefaultCarry`
>   is the default under `Linearized` alone, since what it buys is a Jacobian that does not depend
>   on the estimate; under a sigma-point method the default is the reset, and UKF-M is the update
>   that names the carry of the space's own frame.
> - A fixed step caches $F$ over the space's differences; noise given in the other frame is turned
>   at each step and not cached.
> - The square-root and U-D forms take the carry of the space's own frame, the identity, so the
>   matched invariant filter runs in each covariance form; #110 gives them the other carries. The
>   information forms refuse every carry but the reset, as #110 decided: even the identity carry
>   needs the reference moved to the posterior mean, which those forms do not solve for in an
>   update and cannot where the precision is singular.
> - `localVelocity()`, `observedInParent()`, and `observedInLocal()` return their Jacobians in
>   either frame, in closed form.
> - [lie-groups], [covariance-carries], [pose-parts], [group-models], [sigma-point-axes], and
>   [fixed-step-models] are rewritten with the code, and the benchmark's EmrysFilter side becomes a
>   pose in the parent frame.
>
> *Spelled 2026-12-15:* the frame is a template parameter of each group whose product does not
> commute, the types `frames::Local`, the default, and `frames::Parent`, in place of
> `InParentFrame<G>`: `struct WorldAttitude : UnitQuaternion<frames::Parent> {};` and
> `PoseGroup<WorldAttitude, Position, frames::Parent>`, the pose's frame last. A group that commutes
> takes none, and one written from scratch that declares both `abelian` and a `Frame` is a compile
> error. `hasIdentityAdjoint<S>` is renamed `isAbelian<S>`. The conversion is `asSpace<Target>(g)`,
> exact, refusing any target but the same group in the other frame. An iterated sigma-point method
> moves each iterate's spread by the reset and carries the last linearization's posterior once, over
> the whole step; no source gives it, and one iteration is the update without iterating. A particle
> filter and the Cramér-Rao bound refuse noise in the other frame, which would turn with each
> particle or true state.

Sigma-point methods are the exception to "changes no estimate". Under `Unscented` and `Cubature`
the two sides differ, by up to 0.9 rad in the first step at a prior of 1.2 rad standard deviation
and by $8 \times 10^{-7}$ rad at a prior 50 times narrower (§11). Neither side is more correct: the
points are spread by a different square root of the same covariance. §8 gives those methods the
other side.

## 3. The pose family

One family stands where [lie-groups] planned $SE(3)$ and $SE_2(3)$: a rotation followed by any
number of vectors that turn with it. The parts are the user's tags, as in a `Composite`
[tag-addressing], and a `Repeated` may be among the vectors, so the size may be known only at run
time (§9).

```cpp
struct Attitude : UnitQuaternion<> {};
struct Velocity : Linear<3> {};
struct Position : Linear<3> {};

struct Pose : ExtendedPose<Attitude, Position> {};                  // SE(3)
struct Navigation : ExtendedPose<Attitude, Velocity, Position> {};  // SE_2(3)
using Separate = Composite<Attitude, Position>;

static_assert(LieGroup<Pose> && LieGroup<Navigation>);
static_assert(std::is_empty_v<Navigation>);
static_assert(valueDimensionAtCompileTime<Navigation> == 10);
static_assert(valueDimensionAtCompileTime<DifferenceSpace<Navigation>> == 9);
```

With no vectors the family is the rotation's group, with one $SE(3)$, with two $SE_2(3)$, and with
two plus a run of feet the group of
[Hartley et al. (2020)](../reference/bibliography.md#hartley2020). `ExtendedPose` derives from
`Composite` of the same blocks, so it holds the same values at the same paths, and `block<>()`,
`idx<>()`, `insert()`, and `erase()` work on it unchanged. It differs in the product, and so in its
$\boxplus$, $\boxminus$, reset, and adjoint. With $J$ the left Jacobian of the rotation:

$$(R, v_1, \dots, v_k) \boxplus (\phi, \rho_1, \dots, \rho_k) =
  (R \, \mathrm{Exp}(\phi), \; v_1 + R J(\phi) \rho_1, \; \dots, \; v_k + R J(\phi) \rho_k).$$

```cpp
// A body at (10, 0, 0) that has turned a quarter turn about z, so its first axis points along the world's y.
Eigen::Matrix<double, 7, 1> x;
x << UnitQuaternion<>::exp(Eigen::Vector3d{0.0, 0.0, quarter}).coeffs(), 10.0, 0.0, 0.0;

// One unit in the first row of the position's difference.
Eigen::Matrix<double, 6, 1> ahead;
ahead << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
Emrys::plus<Separate>(x, ahead);   // position 11.0000 0.0000 0.0000: one unit along the world's x
Emrys::plus<Pose>(x, ahead);       // position 10.0000 1.0000 0.0000: one unit along the body's first axis

// A quarter turn and one unit ahead in one difference: the pose moves along an arc of length one.
Eigen::Matrix<double, 6, 1> arc;
arc << 0.0, 0.0, quarter, 1.0, 0.0, 0.0;
Eigen::Matrix<double, 7, 1> const swept = Emrys::plus<Pose>(x, arc);   // position 9.3634 0.6366 0.0000
Emrys::minus<Pose>(swept, x);      // 0.0000 0.0000 1.5708 1.0000 0.0000 0.0000
```

The tests compare the product, inverse, exponential, $\boxplus$, and adjoint of $SE(3)$ with
Eigen's 4 by 4 homogeneous matrices and its matrix exponential, an implementation independent of
the space's.

- **A separate block cannot stand in for a vector of the group.** The adjoint of the group has
  entries between the rotation's columns and each vector's rows, which a `Composite`'s
  block-by-block carry cannot produce, and in the group a vector's correction is coupled to the
  attitude's at second order. This is from the algebra; no run has checked it.
- **The right Jacobian is a closed form under the library's rotations only.** The family's reset
  is $J_r(\delta) = \int_0^1 \mathrm{Ad}_{\mathrm{Exp}(-s\delta)} \, ds$. Under a
  `UnitQuaternion` it is in closed form, with the block below the rotation's columns Barfoot's
  $Q$, and under a heading in closed form too (Q8, built). A rotation written from scratch gives
  it in closed form only with two more members; without them a 12-point Gauss-Legendre rule
  integrates it, which a test finds agrees with the closed forms to $10^{-12}$ for steps of up to
  2.5 radians.

> **Q5.** Names: the family, the carry policy and its three values (§5), and the action of a value
> on a point (§7).
>
> *Proposed for the family.* `ExtendedPose`, the literature's term for $SE_k(3)$. It reads oddly
> for the cases at the ends: `ExtendedPose<Attitude>` is a rotation alone, and
> `ExtendedPose<Compass, Place>` is the plane's plain pose.
>
> *Decided 2026-12-13, for all three parts, and built as `474025fa` and `83ddc374`.* The family is
> **`PoseGroup`**: with children it is more than $SE_k(3)$, and `PoseGroup<Compass, Place>` is what
> it reads as. `Pose` was chosen first and set aside the same day, since it is the tag a user is
> likeliest to write, and under `using namespace Emrys` a user's `struct Pose` is ambiguous with the
> library's. `bodyVelocity()` became `localVelocity()` with it. The carries are named for
> the frame whose error they keep across the step: **`carries::local()`** (was `none()`), since the
> differences are the local-frame error $\log(\hat{X}^{-1} X)$, and **`carries::parent()`** (was
> `adjoint()`), since keeping the parent-frame error $X \hat{X}^{-1}$ across
> $\hat{X}^+ = \hat{X} \, \mathrm{Exp}(\delta)$ gives $\xi^+ = \mathrm{Ad}(\mathrm{Exp}(-\delta)) \, \xi$;
> **`carries::reset()`** keeps neither and stays. The frame is the side, so `carries::parent()` also
> says what it does to a sigma-point method's spread. The measurement models are
> **`observedInParent()`** and **`observedInLocal()`**; a point fixed in the parent frame and observed
> in the local one, $y = X^{-1} b$, takes `carries::parent()`, which each model's documentation says.

### What heads the family

The first part may be any rotation that acts on the vectors. The `Rotation` concept is a fixed-size
`LieGroup` with the size of the vectors it turns, `ActionDimension`, and three members:
`rotationMatrix(q, out)`, the matrix that turns a vector; `integratedRotation(d, out)`,
$V(d) = \int_0^1 R(\mathrm{Exp}(s d)) \, ds$, which for a `UnitQuaternion` is the left Jacobian of
$SO(3)$ and for a heading a 2 by 2 matrix; and `actionJacobian(v, out)`, the derivative of the
turned vector in the rotation's step. The family's product, exponential, and adjoint are written
from these alone. A `Periodic` space of one coordinate is a rotation without members of its own,
its period one turn, so the same template is $SE_k(2)$ in any unit of angle:

```cpp
struct Compass : Degrees360<> {};
struct Place : Linear<2> {};
struct PlanarPose : ExtendedPose<Compass, Place> {};

static_assert(Rotation<Attitude> && Rotation<Compass> && !Rotation<Position>);

// At 90 degrees and (10, 0): a quarter turn and one unit ahead, the arc of the example above.
Emrys::plus<PlanarPose>(Eigen::Vector3d{90.0, 10.0, 0.0}, Eigen::Vector3d{90.0, 1.0, 0.0});
// 180.0000 9.3634 0.6366
```

The heading's column of the adjoint is then per degree, which a test checks.

### Siblings, shared rotations, and children

*Decided 2026-12-13. Children and `Join` built 2026-12-14; the code below is the decision's sketch, and the tests hold the compiled form.* A
pose is a collection, as a `Composite` is, whose first member is a rotation that acts on the others.
As built, a pose's members are its vectors and then its children, each a `PoseGroup` or a
`Repeated` of one, which is a compile error otherwise; the order is the values' and says nothing of
the group. Each child's $\boxplus$, adjoint, and right Jacobian are its own, a path names a child's
parts through it, and `asComposite()` turns each child's vectors by the child's own rotation. Tests
find a pose with a child the same, in its group operations, marginals, conversions, conditional
given the parent's rotation, and a measurement of the child's parts, as the `Composite` of its
nodes. Rigid bodies stand in
three relationships, and each has one structure:

- **Siblings** are poses with rotations of their own, each from the world to its body: blocks of a
  `Composite`. Two bodies estimated in the world frame are siblings.
- **Vectors that share a rotation** are one pose, an `ExtendedPose`. A velocity or a foot's
  position is in the same frame as the position and turns with the same rotation; it is not a child
  of the position. A vector is the only way to share a rotation: there is no child whose rotation is
  fixed at the identity.
- **A child** is the transform from its parent's frame to its own: a pose whose rotation, position,
  and vectors are in its parent's frame. A pose's members are its vectors and its children, to any
  depth. The root's parent is the world, so a pose without children is the `ExtendedPose` above.

```cpp
struct Body : ExtendedPose<Attitude, Velocity, Position> {};
struct Legs : ExtendedPose<Attitude, LeftFoot, RightFoot> {};
struct Robot : Join<Body, Legs> {};       // the group of ExtendedPose<Attitude, Velocity, Position, LeftFoot, RightFoot>
struct Cars : Composite<Car1, Car2> {};   // two bodies, each with its own attitude
```

The group of a tree is the product of its nodes' groups. A child's product does not involve its
parent: a parent acting on its child, by conjugation, gives the group of the children's world poses,
which are siblings. So the hierarchy adds no group structure, and $\boxplus$, the adjoint, and the
Jacobians are each node's, as in a `Composite` of the nodes. It adds three things:

- **Paths** through the tree, such as `path<Robot, LeftLeg, Shin, Foot>`.
- **Exact marginals** of any set of nodes, since the group is a product: a subtree, or a node
  without its parent.
- **Forward kinematics**: a node's world pose is the product of the transforms on its path. That map
  is not a homomorphism, so a descendant's world pose as a distribution is first order, and needs
  the covariance of every node on the path.

What the invariant filter gains from the group, a log-linear error and dynamics affine in the group,
holds within each node and not across the tree: a child's error and its parent's combine only through
the kinematics. Bodies that need it in the world are siblings.

`Join<P1, P2>` is the pose of poses that share a rotation, the fiber product $P_1 \times_{SO(3)} P_2$,
named after the natural join of tables, which identifies the columns two tables share. Every input's
rotation is the same tag type and appears once; the inputs' vectors are disjoint and follow in
order; a `Join` of `Join`s flattens. Each is a compile error otherwise. A `Join` derives from the
flattened `ExtendedPose` and keeps its inputs' names, so `marginal<Legs>()` returns a Gaussian
over `Legs`. As built, a path names a vector of a `Join` by its own tag, `path<LeftFoot>`, and
`path<Legs, LeftFoot>` is not one: an input's tag is a name for `marginal<>()` and `join()` only. An input's values are not contiguous in the
`Join`'s, a gap of other vectors between its rotation and its own, so `block<>()` reaches the
rotation and single vectors, and an input is reached through `marginal<>()`.

Taken apart, a pose gives its rotation alone, or its rotation with any of its vectors, and any node
or subtree. Its vectors without its rotation are not a part: dropping the rotation is not a
homomorphism, since the product $v + R v'$ needs $R$.

> **Q6.** What must a rotation provide to head the family? Enough for a `Periodic` heading to act
> on `Linear<2>` vectors, including one measured in degrees.
>
> *Proposed.* The three members above, which sufficed for both rotations. One part of the answer
> is too broad: every `Periodic` space of one coordinate satisfies `Rotation`, so a phase or a time
> of day could head a pose of `Linear<2>` vectors and nothing would object. A heading may need to
> say that it is one.
>
> *Decided 2026-12-13.* The three members, as proposed, and every `Periodic` space of one
> coordinate heads a pose as the circle group, one period being one turn. The group and its action
> on the plane are the same in any unit, and uses that are not a heading are real: a signal's phase
> turns an I/Q pair, and a time of day is an angle about the Earth's axis. Nothing is refused, since
> no one makes a space the first member of a `Pose` by accident; the documentation of `Rotation`
> says what heads one. A `Join`'s inputs' rotations are of one type (Q2).

## 4. Right-side differences

Each part owns its part of a difference, as a block of a `Composite` does. A step in one vector's part
alone moves only that vector, by the step turned to the world:

$$\hat{X} \cdot \mathrm{Exp}(0, \dots, \rho_i, \dots, 0) =
  (\hat{R}, \dots, \hat{v}_i + \hat{R} \rho_i, \dots).$$

So a vector's differences are steps of that vector on the pose's right side at the mean, which for a
body's pose are steps in the body frame, and they mean that everywhere in the API:

- `covariance<Position>()` is the covariance of the right-side step. To first order the covariance
  of the position's own error is $\hat{R} P_{\rho\rho} \hat{R}^T$.
- A prior over a pose gives its vectors' variances over these differences.
- Noise placed on a part is over these differences, which for a body's pose is body-frame noise, what an
  accelerometer's and a gyro's is (§6).
- Erasing a vector drops its rows, which is exact. Inserting one takes its covariance and
  cross-covariance over these differences (§9).

```cpp
// The body of §3's example, with its position known to 2 along the body's first axis and to 0.5 across it.
Eigen::Matrix<double, 9, 1> variances;
variances << 0.01, 0.01, 0.01, 1.0, 1.0, 1.0, 4.0, 0.25, 0.25;
auto const state = GaussianParams<Navigation>{mean, variances.asDiagonal()};

Eigen::Matrix3d const bodyFrame = state.covariance<Position>();     // diagonal 4.0000 0.2500 0.2500
Eigen::Matrix3d const turn = Eigen::Quaterniond{Eigen::Vector4d{state.mean().head<4>()}}.toRotationMatrix();
Eigen::Matrix3d const worldFrame = turn * bodyFrame * turn.transpose();   // diagonal 0.2500 4.0000 0.2500
```

Three 3 by 3 matrices can be called "the position's covariance", and they differ. The library
returns the first: $P_{\rho\rho}$, over the pose's differences. The second, $\hat{R} P_{\rho\rho}
\hat{R}^T$, is the covariance of $p - \hat{p}$ to first order, which is what a plot or a gate in
the world frame wants; the caller forms it, as above. The third is the position's block of
$\mathrm{Ad}_{\hat{X}} P \mathrm{Ad}_{\hat{X}}^T$, the covariance in left-side differences of the
pose, whose position part is $\delta p + \hat{p} \times \phi_w$ and so include the attitude's
uncertainty times the distance from the origin.

A Gaussian over a part's own space, in the vector's own coordinates, is not what a marginal
returns under the part's name; a conditional given the rotation is (Q2). The marginal over the
rotation and a vector is over the smaller pose of the two, and a vector named without the rotation
is a compile error:

```cpp
auto const marginal = state.marginal<Attitude, Position>();
static_assert(std::is_same_v<std::remove_cvref_t<decltype(marginal.space())>, PoseGroup<Attitude, Position>>);
marginal.mean();              // 7 values: 0.000 0.000 0.707 0.707 10.000 0.000 0.000
marginal.covarianceLower();   // 6 by 6: the attitude's and the position's, and their cross-covariance

auto const attitude = state.marginal<Attitude>();   // 4 values, differences of size 3: the rotation's marginal is its own
```

It is exact, not first order: dropping the other vectors is a homomorphism of the group, so a
state moved by a difference has the smaller pose moved by that difference's part, which a test
checks at a large step. A conditional given the rotation returns the vectors and the other blocks
in their own coordinates, exactly, and one given a vector does not compile:

```cpp
auto const rest = state.conditional<Attitude>(attitude);   // a Gaussian over the vectors' own values
auto const given = state.conditional<Position>(Eigen::Vector3d{10.0, 0.5, 0.0});   // a compile error
```

```
error: static assertion failed due to requirement 'posePartOf<Navigation, Position> ==
PosePart::none': a conditional given a part of a PoseGroup is given its rotation, and of a
GaussianParams or a Gaussian (docs/guide/groups.md, question 2): a vector's differences are in the pose's
local frame, so its value alone gives no residual in them. Condition on the rotation, or on the pose
whole, or update by a measurement of the part
```

> **Q2.** What is a distribution over a part? `covariance<>()` of a part is settled above. What
> `marginal<>`, a conditional, and an `on<>()` factor return for a part is not: a Gaussian labeled
> with the part's own space would be read as one in the vector's own coordinates.
>
> *Decided 2026-12-13, not built.* The rotation is what makes a pose's vectors a group, so each
> operation treats it apart from the vectors:
>
> - **`marginal<>()`** names the rotation with any of the vectors, the rotation alone, or any node
>   or subtree (§3), and is exact. Naming a vector without its rotation is a compile error, where the
>   prototype adds the rotation unasked, as above.
> - **`conditional<>()`** is given values of a part that holds the rotation of every pose whose
>   vectors remain, and returns a Gaussian over the rest, the same kind of result as a marginal's.
>   Once the rotation is given, the remaining vectors are plain vectors: $v = \hat{v} + \hat{R}
>   J(e_\phi) \rho$ is affine in $\rho$ for a fixed $e_\phi$, so the result is exact and in each
>   vector's own coordinates, a space that `marginal<>()` refuses. The children of a given node
>   remain poses. Given vectors without their rotation, the rest is not Gaussian, and the call is a
>   compile error.
> - **`independent(a, b)`** puts siblings together over a `Composite`, the product density, under
>   the name `CategoricalParams::independent()` already has.
> - **`join(a, b)`** puts poses that share a rotation together over a `Join` (§3): the Markov
>   combination over the rotation, conditionally independent given it
>   ([Dawid and Lauritzen (1993)](https://doi.org/10.1214/aos/1176349260)). It takes the rotation's
>   marginal from `a`, which is the composition $a \triangleright b$ of
>   [Jiroušek (2011)](https://doi.org/10.1080/03081079.2011.562627) when the two disagree. It is
>   exact when the rotations' means are equal; otherwise `b`'s vectors' differences are expanded again
>   about `a`'s mean, to first order. A `join` of poses whose rotations differ in type, or whose
>   vectors overlap, is a compile error; separate names, not one inferred from the inputs, keep that
>   check at compile time.
>
> Taking apart and putting back together is not lossless: `join` of the two marginals over
> $(R, P)$ and $(R, F)$ loses the covariance of $P$ and $F$ given $R$, which is the loss of any
> product density. A marginal and a conditional do not put a state back together, here or on a
> linear space, since a conditional is given one value.
>
> *The `on<>()` factor, decided 2026-12-13, built 2026-12-14 (#111).* A `Product` is a density of values, with no
> mean and no differences, so a factor on a pose's part is a density of the part's values: the rotation's,
> and each vector's in its own coordinates, the parent frame; a factor in the local frame has no
> mean to be local to. It is exact: rotating a vector keeps its volume, so the pose's Haar measure
> is the product of its parts', and the `Product` over a pose is the same function as over the
> `Composite` of the same blocks. Gaussian factors are not a Gaussian over the pose, whose prior is
> built by `independent()` and `asPose<>()` (Q10), which `Product`'s documentation says. The rule
> for marginals is therefore: a distribution over differences, any Gaussian form, keeps the rotation; a
> distribution of values may drop it, and a `Product`'s marginal of a vector is its factor. A
> `Product` over a pose has no `moments()`, which is a compile error: its factors give no
> covariance over the pose's differences.

> **Q10.** Should the library turn a vector's covariance between the pose's right-side differences and the
> vector's own coordinates? A prior goes in as variances over the differences and a covariance comes out in
> them, and for equal variances on the three axes the two agree, which is why the example's prior is
> the same numbers on both spaces. For anything else the caller multiplies by $\hat{R}$ on each
> side, in each direction, and nothing in a type says which coordinates a 3 by 3 matrix is in. A
> function of the state and a path that returns $\hat{R} P_{\rho\rho} \hat{R}^T$, and its inverse
> for a prior, would cover both.
>
> *Decided 2026-12-13, not built.* One pair of conversions, between a pose and the `Composite` of
> the same blocks: `asComposite(state)` and `asPose<Pose>(gaussian)`. The values are the same; the
> differences are the rotation's, the same right-side steps in both, and each vector's own coordinates in
> the `Composite`, so the covariance is $T P T^T$ with $T = \mathrm{blockdiag}(I, \hat{R}, \dots,
> \hat{R})$, cross-covariances between the vectors and with the rotation included. A round trip at
> one mean is exact, since $T$ is invertible. The conversion is first order as a statement about the
> distribution, since $v - \hat{v} = \hat{R} J(\phi) \rho$, and its documentation says so; it is the
> only approximation, and the rest is what a `Composite` already does:
>
> - One vector out: `asComposite(state).marginal<Position>()`, a Gaussian over `Position` whose
>   space says its coordinates. Several vectors out: the marginal over them, with or without the
>   rotation.
> - A prior in: a Gaussian over the `Composite`, by `independent()` or with cross-covariances, then
>   `asPose<Pose>()`. `independent()` stays exact; the prior needs no name of its own.
> - A child's own coordinates are its parent's frame, and the same pair converts them. World
>   coordinates along a path are the forward kinematics of §3, a separate operation.
>
> The exact Gaussian over a vector in its own coordinates is the conditional given the rotation
> (Q2).

## 5. The covariance carry

An update computes the posterior covariance in the tangent space at the prior mean and moves the
mean by a step $\delta$. What it then does to the covariance is $P^+ \leftarrow G P^+ G^T$, and
three choices of $G$ give three filters on the same right-side space:

| Carry | $G$ | Filter |
| --- | --- | --- |
| `carries::none()` | $I$ | the published left-invariant EKF |
| `carries::reset()` | the right Jacobian $J_r(\delta) = \sum_k (-\mathrm{ad}_\delta)^k / (k+1)!$ | the library before this step [covariance-reset]; the same filter on either side |
| `carries::adjoint()` | $\mathrm{Ad}(\mathrm{Exp}(-\delta)) = \sum_k (-\mathrm{ad}_\delta)^k / k!$ | the published right-invariant EKF, with its covariance in body coordinates |

To first order in $\delta$ the reset is halfway between the two published filters. The carry is an
argument of `observe()`, as the `updates::` forms are [covariance-update-forms], because which
carry suits depends on the measurement:

| Measurement | Form | Carry that suits it |
| --- | --- | --- |
| something fixed in the body, measured in the world: a position fix, a velocity fix | $y = X \cdot b$ | none |
| something fixed in the world, measured from the body: a landmark, a magnetic field, a gravity direction, a foot through the leg's kinematics | $y = X^{-1} \cdot b$ | adjoint |
| anything else, and any space that is not a group | | reset |

Each published filter pairs a measurement form with the error coordinates in which the
measurement's Jacobian and the covariance recursion do not depend on the estimate, apart from a
rotation of the measurement noise. A reset makes the covariance depend on the innovation, which is
the likely reason the papers omit it. It is not proved here that this explains §11's numbers.

```cpp
// Two landmarks seen from the body, y_i = R^T (l_i - p), on the Pose of §3.
auto const sightings = Emrys::measurementModel(
    []<typename T>(auto const & in, auto const & x) {
        Eigen::Quaternion<T> const q{UnitQuaternion<>::map(Emrys::block<Attitude>(in, x))};
        Eigen::Matrix<T, 6, 1> y;
        y.template head<3>() = q.conjugate() * (landmarkA - Emrys::block<Position>(in, x)).eval();
        y.template tail<3>() = q.conjugate() * (landmarkB - Emrys::block<Position>(in, x)).eval();
        return y;
    },
    Emrys::reads(Emrys::path<Attitude>, Emrys::path<Position>),
    Emrys::outputSpace(Sightings{}),
    Emrys::additiveNoise(Matrix6{Vector6{0.04, 0.09, 0.02, 0.05, 0.03, 0.08}.asDiagonal()})
);
auto const prior = GaussianParams<Pose>{mean, Vector6{0.25, 0.25, 0.25, 2.0, 2.0, 2.0}.asDiagonal()};

auto const none = Emrys::update(prior, Emrys::observe(methods::linearized(), sightings, z, carries::none()));
auto const reset = Emrys::update(prior, Emrys::observe(methods::linearized(), sightings, z));
auto const adjoint = Emrys::update(prior, Emrys::observe(methods::linearized(), sightings, z, carries::adjoint()));

// One mean, three covariances. The step: 0.476 -0.440 0.449 1.452 1.734 -2.441
// means apart: 0.0e+00, 0.0e+00
Matrix6 const p = full(none->branches[0].posterior);
Matrix6 const j = Emrys::rightJacobian<Pose>(step);
Matrix6 const ad = Emrys::adjoint<Pose>(Emrys::exp<Pose>((-step).eval()));
apart(full(reset->branches[0].posterior), j * p * j.transpose());       // 1.4e-16
apart(full(adjoint->branches[0].posterior), ad * p * ad.transpose());   // 3.6e-16
// position variances, none:    1.2584 0.1118 0.0977
// position variances, reset:   0.5665 0.1256 0.0197
// position variances, adjoint: 0.1849 0.1258 0.0256
```

`z` is the sightings from a pose well away from the prior mean, so that the step is large; at a
small step the three covariances agree. A filter's `update()` takes the same argument. The tests
compare `none()` with a left-invariant update written out in plain Eigen, to $10^{-11}$, and
`adjoint()` with a right-invariant update written out in left-side differences and brought back
by the adjoint at the posterior mean, to $10^{-10}$.

- **The default stays the reset.** It needs no knowledge of the measurement and is the only one
  defined for a space that is not a group. In §11's runs it was between the other two, except in
  the mean with landmarks at the widest prior, where a few runs dominate and its median was still
  between. A measurement model that names its form defaults to the carry that suits it (§7).
- **Biases are unaffected.** A `Composite` of a group and `Linear` bias blocks carries block by
  block, and a `Linear` block's adjoint is the identity. This is what the published filters with
  biases do, and a test checks it.
- **Prediction needs no carry.** A prediction's covariance is computed at the predicted mean.
- **The adjoint carry on a space that is not a `LieGroup` is a compile error** that names the
  block. For a state `Composite<Attitude, Direction>` with `Direction` a space with a `plus()` of
  its own and no group members:

```
error: static assertion failed due to requirement 'isLieGroup<Direction>()': carries::adjoint()
carries a covariance by a group's adjoint, and this block of the state is not a Lie group: its
space has a plus() of its own and no group members (see LieGroup). Use carries::reset()
```

The square-root and U-D forms take the carries by carrying their factors, $G S$ triangularized
again and $G U$ with $D$ by modified weighted Gram-Schmidt, and agree with the covariance form
(#110), the iterated update with the carry that matches its measurement included, which folds the
linearization at the prior into the factor and carries it once over the whole step. The information
forms take the reset alone, since a carry moves their reference to a posterior mean that their update
does not solve for:

```cpp
auto infoFilter = Emrys::InfoFilter{hold, Emrys::toInfo(prior).value()};
infoFilter.update(Emrys::observe(methods::linearized(), sightings, z, carries::parent()));
```

```
error: static assertion failed due to requirement 'std::is_same_v<Emrys::carries::Parent,
Emrys::carries::Reset> || hasIdentityReset<Pose>': an information form takes carries::reset()
alone (#110): its update adds information about its reference and never solves for the posterior
mean, which a carry moves the reference to and a singular precision has none of. Filter in a
Gaussian, a SqrtGaussian, or a UdGaussian to name another carry
```

> **Q4.** Where does the carry apply? Every Kalman-family update, presumably; the smoother, a
> Gaussian's conditional, and the information forms' reference are undecided.
>
> *Proposed.* The carry is a policy of a measurement's update and of nothing else. A conditional,
> the smoother, and the information forms' reference keep the reset: none of them has a measurement
> whose form a carry could suit, and the published invariant filters define none of them. The
> square-root and information forms' updates should take the carries; the prototype does not have
> them there.
>
> *Decided 2026-12-13, not built.* A carry is a premise of the invariant filters, which frame's
> error a filter keeps across its step (Q5), so it is a policy of a filter's update, and every other
> operation that moves a mean keeps the distribution, by the reset:
>
> - *A prediction* needs none: under linearization the local-frame and parent-frame errors'
>   Jacobians differ by $\mathrm{Ad}$ at each end, an exact change of differences, and under a sigma-point
>   method the root chooses (Q9).
> - *A conditional* (Q2) resets: given a pose's rotation its vectors are linear, and a child of a
>   given node, whose mean conditioning moves, is re-expressed about its new mean to first
>   order, which the conditional's documentation says.
> - *`join()` with rotation means that differ, `asPose<>()`, and the information forms' reference*
>   reset, being operations on a distribution.
> - *The smoother* has a source on a group: the invariant Rauch-Tung-Striebel smoother of
>   [van der Laan et al. (2020)](https://doi.org/10.1109/LRA.2020.3005132)
>   ([arXiv](https://arxiv.org/abs/2403.00075)), whose Jacobians do not depend on the estimate
>   where the filter's do not. The smoother follows it in the frame of the filter that produced its
>   inputs, which settles what it takes once the paper is read; until then it resets, and its
>   documentation says that a reset is not the paper's.
>
>   *Built 2026-12-14, once the paper was read.* Its left-invariant smoother, eqs. (10), (12), (33),
>   and (34), is the Rauch-Tung-Striebel step over differences in the local frame with no move of either
>   covariance between means, and its right-invariant one, eqs. (38) and (39), the same step in the
>   parent frame's differences, which in the local ones moves each covariance by
>   $\mathrm{Ad}_{\mathrm{Exp}(\pm\delta)}$. These are the carries' moves, so the smoother takes a
>   carry: `smoothStep(joint, next, carries::local())` and
>   `history.smooth(filter.state(), carries::parent())`, the reset by default. The two smoothers'
>   means are one, since $\log(\hat{X} \check{X}^{-1}) = \mathrm{Ad}_{\check{X}} \log(\check{X}^{-1}
>   \hat{X})$; their covariances are not. The paper does not say which a smoother over a filter that
>   used both carries takes; the caller names one.
> - *The other forms' updates* take the carries in #110; this step writes the covariance form's.
>   *Built 2026-12-14 in #110* for the square-root and U-D forms; the information forms refuse
>   every carry but the reset (Q14).

> **Q5, continued.** *Proposed for the carry.* `carries::reset()`, `carries::none()`, and
> `carries::adjoint()`, named for what each does to the covariance. These are the weakest names
> here. Under a sigma-point method `carries::adjoint()` also moves the spread to the left side
> (§8), which the name does not say, so what the argument chooses is the side and the carry is one
> consequence. Names by the published filter (`leftInvariant()`, `rightInvariant()`) or by the
> side would say that, at the cost of the papers' crossed vocabulary (§2).

> **Q12.** What is the carry under `Iterated`? The published filters are linearized, and so is
> every run of the carries in §11. The prototype applies the carry once, to the whole step from the
> prior mean to the last iterate, after the last iterate. No run has examined that and no test
> covers it.
>
> *Decided 2026-12-13, not built.* The source says, and its answer is in which linearization the
> covariance comes from as well as in the carry. The iterated invariant EKF of
> [Goffin et al. (2024)](https://arxiv.org/abs/2404.10665) iterates the mean in the prior's chart,
> as [iterated-update] does, with the Jacobian at each iterate; the covariance it updates "once and
> for all", $P_{k|k} = (I - K_k H_k) P_{k|k-1}$ with the prior's Jacobian $H_k = H_k^0$, since that
> Jacobian does not depend on the estimate, and one iteration is the invariant EKF. It derives the
> left-invariant version, $y = \chi d$ (`observedInParent()` with `carries::local()`), and calls
> the right-invariant one straightforward without deriving it. Its comparison, an iterated EKF on
> the group (its Algorithm 3), takes the last iterate's linearization and transports it by
> $\mathcal{J}_r$, which is [iterated-update] with `carries::reset()`. So under `Iterated`:
>
> | Carry | The covariance from | Source |
> | --- | --- | --- |
> | `carries::local()` | the prior's Jacobian, with no transport | Goffin et al. (2024), derived |
> | `carries::parent()` | the prior's Jacobian, then the carry once over the whole step | Goffin et al. (2024), stated, not derived |
> | `carries::reset()` | the last iterate's Jacobian, then the reset | Goffin et al. (2024), Algorithm 3; [iterated-update] |
>
> The first two rows hold where the paper's reason does: a measurement whose Jacobian does not
> depend on the estimate, of the form that matches its carry or `affine()` (Q8). An invariant carry
> on any other measurement under `Iterated` takes the last iterate's Jacobian, as
> [iterated-update] does, and is a pair without a source by Q9's rule. These go in Q9's table as a
> column for `iterated(linearized())`; an iterated sigma-point method follows Q9's rule, and the
> paper has no sigma-point version in the part read. A test checks that one iteration under
> `carries::local()` is the plain update, which the paper states.

## 6. Models on parts of a pose

The filter the roadmap names as the main use is `blockwise(imu, RandomWalk<Feet>{q})`: one model
writes the attitude, velocity, and position, and another the feet. So separate models must be able
to write parts of one group, and a measurement to read some of them. A model that names a part
sees the part's own values and differences, as it would in a `Composite`, and the library turns
between those and the part's differences in the pose. No model is written for a pose, and one model object serves a
pose and a `Composite` of the same blocks:

```cpp
struct Foot : Linear<3> {};
struct Bias : Linear<3> {};
struct Body : ExtendedPose<Attitude, Velocity, Position, Foot> {};
using State = Composite<Body, Bias>;
using Separate = Composite<Attitude, Velocity, Position, Foot, Bias>;

// The attitude turned by a known rate. The model writes its Jacobian over the attitude's own differences.
auto const turning = Emrys::processModel(
    [](auto const & in, auto const & out, auto const & x, double dt, auto & output) {
        Eigen::Quaterniond const step = UnitQuaternion<>::exp((dt * rate).eval());
        Eigen::Quaterniond const q{UnitQuaternion<>::map(block<Attitude>(in, x))};
        auto y = Emrys::zeros<double>(out);
        block<Attitude>(out, y) = (q * step).coeffs();
        Emrys::value(output) = y;
        if (Emrys::wantsJacobians(output))
        {
            Emrys::jacobian(output) = step.toRotationMatrix().transpose();
        }
    },
    Emrys::writesJacobians(),
    Emrys::reads(path<Attitude>),
    Emrys::writes(path<Attitude>),
    Emrys::continuousNoise(0.01 * Eigen::Matrix3d::Identity())
);
// Four models side by side, each naming the blocks it moves. None of them mentions the pose.
auto const motion = Emrys::blockwise(
    turning,
    Emrys::ConstantVelocity<Position, Velocity>{0.2},
    Emrys::RandomWalk<Foot>{0.05},
    Emrys::RandomWalk<Bias>{0.001}
);

// The prior covariance is the identity but for the foot's block, which is diag(1, 2, 3).
auto const onPose = Emrys::propagate(methods::linearized(), GaussianParams<State>{mean, covariance}, motion, dt);
auto const onSeparate = Emrys::propagate(methods::linearized(), GaussianParams<Separate>{mean, covariance}, motion, dt);
apart(onPose.mean(), onSeparate.mean());   // 0.0e+00: the same values

// The foot did not move in the world, and its differences are right-side steps, which turned.
onPose.covariance<Emrys::TagPath<Body, Foot>>();
//   1.2013 0.3190 0.3715
//   0.3190 1.9226 0.0261
//   0.3715 0.0261 2.9361     against R'^T R P R^T R' + q dt: 1.8e-15
onSeparate.covariance<Foot>();
//   1.0200 0.0000 0.0000
//   0.0000 2.0200 0.0000
//   0.0000 0.0000 3.0200
```

A foot's differences are right-side steps at the *new* attitude, which another model writes, so a random
walk on a foot has the Jacobian $\hat{R}'^T \hat{R}$ in the foot's rows, not the identity that
`RandomWalk` returns. What the library does to make that so:

- **A prediction already calls the models side by side as one function of the whole state** and
  takes differences in the state's space. So a model that is differentiated or spread over sigma
  points needed no change.
- **A process model that writes its Jacobian writes it over its blocks' own differences.** The
  library multiplies a vector's columns by $\hat{R}$ and a written vector's rows by $\hat{R}'^T$,
  and gives a vector the step does not write $\hat{R}'^T \hat{R}$ in place of the identity. These
  are products of 3 by 3 blocks, not a differentiation.
- **A read of a pose's vectors takes the smaller pose** of the rotation and the vectors read into
  the joint space it is pushed through, once however many of them are read, and no other vector of
  the pose. Differences and sigma points are then the smaller pose's, which is exact by §4's
  homomorphism. A rotation read with none of its vectors is its own block, since its differences in the
  pose are its own. A Jacobian or a matrix the model gives over a vector has its columns
  turned by $\hat{R}$.
- **Such a model's Jacobian over the state's differences depends on the rotation** even where the function
  is affine. So `affine()` does not factor a part out, and `FixedStepModel` does not cache the
  transition of a model that touches a part.

A measurement that reads the position alone, as an affine map and as a function:

```cpp
auto const fix = Emrys::measurementModel(
    Emrys::affine(Emrys::on<Emrys::TagPath<Body, Position>>(Eigen::Matrix3d::Identity())),
    Emrys::additiveNoise(Eigen::Matrix3d{0.04 * Eigen::Matrix3d::Identity()})
);
auto const byMatrix = Emrys::update(onPose, Emrys::observe(fix, z));
// fixByFunction returns block<Position>(in, x), with reads(path<Position>).
auto const byFunction = Emrys::update(onPose, Emrys::observe(methods::linearized(), fixByFunction, z));
// position after the fix: 2.4734 -1.0199 1.1741; matrix and function apart 0.0e+00
```

The tests compare each of these with the same model written over the whole state, which reads and
writes the pose as one block and is differentiated through the pose's own `plus()` and `minus()`.

> **Q1.** How do separate models write parts of one group? This is required, not optional: it is
> the intended use.
>
> *Decided 2026-12-13.* As above, and a read takes only the smaller pose of the rotation and the
> vectors read. That is exact, by §4's homomorphism, and cheaper: a position fix on a body with a
> velocity, a position, and $n$ feet differentiates, or spreads points, over the 6 differences of the
> attitude and the position, where the prototype took all $9 + 3n$ of the body's. Under sigma
> points the smaller pose changes the points, so an unscented update of a part agrees with the same
> update written over the whole state to the order the points capture, not to rounding; a
> linearized one agrees to rounding.
>
> *Since the rebase onto 0.2.0's `dev` (2026-11-27).* `dev` removed a measurement given its matrix
> and its reads, `measurementModel(H, reads(path<...>), noise)`, for an affine map,
> `measurementModel(affine(on<Name>(H)), noise)` (#13). The port spells the fix on a part as
> `affine(on<TagPath<Body, Position>>(H))`, and it equals the whole-state model as the matrix
> did, its columns turned by $\hat{R}$. A function that returns its Jacobian is now one that
> writes it, marked `writesJacobians()` (Q8's note). Not yet tested on a part: a batched function,
> and a composition of measurement parts that write their Jacobians.

### Noise

- **Noise over the pose's right-side differences is additive**, by `continuousNoise()` or
  `additiveNoise()` [continuous-time-noise], placed on the pose or on a part.
- **Noise in another frame is an uncertain input** that the dynamics read. Noise on the left side,
  read as $X' = \mathrm{Exp}(w) \cdot f(X)$, gave the estimate-dependent
  $\mathrm{Ad}(\hat{X}'^{-1}) \, Q \, \mathrm{Ad}(\hat{X}'^{-1})^T$ to $2 \times 10^{-14}$ in the
  scratch program of §11.
- **A defect is fixed:** `additiveNoise(on<Body>(Q))` did not compile on a block whose values and
  differences differ in size, since `placeNoise()` built a `Product` of the placed parts, which
  requires equal sizes. It now places each covariance over its block's differences.

A model that names a part therefore has two frames. Its function, and any Jacobian it returns, are
in the part's own differences, which for a vector are in the coordinates it is stored in. Noise it
places on the part is over the part's differences, which are on the pose's right side. For a scalar density
the two are the same, which is why `RandomWalk<Foot>{0.05}` above and the example's mechanization
mean the same on both spaces. For a matrix they are not:

```cpp
// A position that drifts along the world's first axis only, on a body turned a quarter turn about z.
Eigen::Matrix3d const alongWorldX = Eigen::Vector3d{1.0, 0.0, 0.0}.asDiagonal();
auto const drift = Emrys::processModel(
    []<typename T>(auto const & in, auto const & out, auto const & x, double) {
        auto y = Emrys::zeros<T>(out);
        block<Attitude>(out, y) = block<Attitude>(in, x);
        block<Position>(out, y) = block<Position>(in, x);
        return y;
    },
    Emrys::reads(path<Attitude>, path<Position>),
    Emrys::writes(path<Attitude>, path<Position>),
    Emrys::continuousNoise(Emrys::on<Position>(alongWorldX))
);
auto const separate = Emrys::propagate(methods::linearized(), GaussianParams<Separate>{facingY, sure}, drift, 1.0);
auto const pose = Emrys::propagate(methods::linearized(), GaussianParams<Pose>{facingY, sure}, drift, 1.0);
// Composite, world-frame variances of the position: 1.00 0.00 0.00
// Pose, world-frame variances of the position:      0.00 1.00 0.00
```

On the pose the drift is along the body's first axis, which points along the world's $y$.

> **Q11.** Should a matrix of noise placed on a vector of a pose be refused, or turned, or left as
> it is? As built, the same model object puts the same matrix in the vector's own coordinates on a
> `Composite` and over the pose's right-side differences on a pose, and nothing warns. The decisions cover
> each half: a part's differences are right-side differences everywhere, and noise in another frame is an
> uncertain input. What they do not cover is that a model written for a `Composite` changes meaning
> when the state's space changes, which the "one model object serves both" of Q1 invites. Three
> choices: leave it and document it; turn a matrix placed on a vector by $\hat{R}$, so that a model
> means the same on both spaces and noise over the pose's differences is placed on the pose or needs a
> spelling of its own; or refuse a matrix that is not a multiple of the identity there unless the
> placement names its frame.
>
> *Decided 2026-12-13, not built.* The third, with the frames named in general terms: a pose's
> **local** frame is its own, where its right-side differences are, and its **parent** frame is the one it
> is expressed in, where its vectors are written; a root's parent is whatever the root is expressed
> in. Body and world name them for one application only, and `reference()` already means the
> information forms' linearization point. A scalar density is placed on either space as it is. A
> matrix on a `Composite` is placed plain, in the vector's coordinates; on a pose it is placed as
> `on<Position>(localFrame(Q))`, over the pose's differences. Every other placement is a compile error: a
> plain matrix on a pose, whose message names `localFrame()` and, for noise in the parent frame, an
> uncertain input that the dynamics read; and `localFrame()` on a `Composite`, where a vector has no
> frame but its coordinates. A model whose noise is a matrix therefore serves only one of the two
> spaces, which is what that matrix means. There is no `parentFrame()`: on a pose it would be the
> uncertain input, and it would compile nowhere.

## 7. Jacobians that do not depend on the estimate

On group-affine dynamics the error's Jacobian does not depend on the estimate, and a measurement of
either form in §5's table has a Jacobian that needs no differentiation. This is the property the
invariant filters of [Barrau and Bonnabel (2017)](../reference/bibliography.md#barrau2017) are
built on. That paper was not read: the forms below were derived for this step, and the tests check
the measurements' against automatic differentiation and the motion's against the group's adjoint,
which a differentiated twist gives too. Where the property holds, the library does not
differentiate at each step. Before this step it would have: a function that does not return its
Jacobian is differentiated automatically at every call [returned-jacobians]. That gave the right
numbers in §11 and costs what the published filters avoid.

The Jacobians are over the library's right-side differences, with $c_i$ the weight of vector $i$ in $b$ and
$b_0$ its part that only rotates:

| Case | The Jacobian depends on | The library |
| --- | --- | --- |
| a fixed step and no input | nothing | computes it once and keeps it [fixed-step-models] |
| a motion driven by an input, $X' = X \cdot \mathrm{Exp}(u \, \Delta t)$ | the input and the step | forms $\mathrm{Ad}(\mathrm{Exp}(-u \, \Delta t))$ from them |
| $y = X \cdot b$ | the rotation at the mean | forms $\hat{R} \, [-b_0^\wedge, \; c_1 I, \dots, c_k I]$ |
| $y = X^{-1} \cdot b$ | the predicted measurement | forms $[\hat{y}_0^\wedge, \; -c_1 I, \dots, -c_k I]$, with $\hat{y}_0 = \hat{R}^T b_0$ |

A Jacobian that is the same for the whole run exists only in the first row. An inertial
mechanization's is constant on the left side, where it depends on gravity alone, and on the right
side it depends on the gyro and accelerometer readings. The left side is no cheaper: there the
process noise is $\mathrm{Ad}_{\hat{X}} \, Q \, \mathrm{Ad}_{\hat{X}}^T$ at every step, where on
the right side it is constant. Neither side differentiates.

`Models/GroupModels.h` has the last three rows as models that return their Jacobians
[returned-jacobians]:

```cpp
struct Twist : Linear<9> {};
struct Body : ExtendedPose<Attitude, Velocity, Position> {};
using State = Composite<Body, Bias>;

// X' = X Exp(u dt), with u an input of each prediction: the rate of each row of the body's difference.
auto const motion = Emrys::blockwise(Emrys::bodyVelocity<Body, Twist>(), Emrys::RandomWalk<Bias>{0.001});
Eigen::Matrix<double, 9, 9> const f = Emrys::adjoint<Body>(Emrys::exp<Body>((-dt * twist).eval()));
for (double const scale : {1.0, -2.0})   // two prior means far apart
{
    auto const prior = GaussianParams<State>{meanAt(scale), covariance};
    auto const predicted =
        Emrys::propagate(methods::linearized(), prior, motion, dt, GaussianParams<Twist>{twist, twistNoise});
    Eigen::Matrix<double, 9, 3> const cross = full(predicted).topRightCorner<9, 3>();
    apart(cross, f * covariance.topRightCorner<9, 3>());   // 0.0e+00 at both: one F at every estimate
}

// A landmark seen from the body, named by its form: a point fixed in the world, less the position.
auto const sight = Emrys::observedInBody<Body>(
    landmark,
    std::tuple{Emrys::on<Position>(1.0)},
    Emrys::outputSpace(Sighting{}),
    Emrys::additiveNoise(noise)
);
auto const formed = Emrys::update(prior, Emrys::observe(sight, z));   // no method, no carry
auto const differentiated =
    Emrys::update(prior, Emrys::observe(methods::linearized(), byFunction, z, carries::adjoint()));
apart(full(formed->branches[0].posterior), full(differentiated->branches[0].posterior));   // 1.1e-16

auto const withReset = Emrys::update(prior, Emrys::observe(sight, z, carries::reset()));
apart(full(formed->branches[0].posterior), full(withReset->branches[0].posterior));        // 9.8e-02
```

`byFunction` is the same measurement written as a function of the attitude and the position, which
the library differentiates. A model's function type may name a `DefaultCarry` and a
`DefaultMethod`, as a model given its matrix defaults to `Linearized` [linear-sensors], and the two
measurement models do: `observedInBody()` takes the adjoint carry and `observedInWorld()` none, so
`observe(model, z)` with neither is the published filter's update for that form. A carry or a
method named in `observe()` is taken instead, as the last two lines show.

Two more mechanisms were planned. A user's group-affine model writes its Jacobian, marked
`writesJacobians()`, over its blocks' own differences (§6); that works, and the inertial
mechanization, which is EmrysNavigation's [lie-groups], is such a model. `affine()` extended to a
group block, to mean that $f(x \boxplus \delta) \boxminus f(x) = F \delta$ with $F$ independent of
$x$, is not built: [affine-coordinates] still treats every block that is not linear as nonlinear.
Group-affine dynamics satisfy that property exactly, for a $\delta$ of any size, so with it
`FixedStepModel` would cache $F$ and a sigma-point method would factor the block out exactly.

> **Q8.** How does a model say that its Jacobian does not depend on the estimate? The requirement
> is decided; the mechanisms are proposals. The built-in measurement models also need a spelling
> for $b$: a constant vector and a weight on each vector, by tag.
>
> *Proposed.* The built-in models and `writesJacobians()`, with `DefaultCarry` and `DefaultMethod`.
> The requirement is only partly met. The example's mechanization (§10) is written as a function
> and differentiated at every step; the family's right Jacobian is a quadrature (§3); `affine()`
> on a group block is not built; and there is no benchmark of the invariant filter's step against
> a hand-written one, which "does not differentiate at each step" needs, being a claim about cost
> ([benchmarks.md](../design/benchmarks.md)). The spelling of $b$,
> `std::tuple{Emrys::on<Position>(1.0)}`, is clumsy, and a weight on one element of a `Repeated`
> block, such as one foot, has no spelling.
>
> *Since the rebase onto 0.2.0's `dev` (2026-11-27).* `dev` replaced a function that returns
> `withJacobian(y, J)`, now internal, by one marked `writesJacobians()` that writes `value(y)` and,
> when asked, `jacobian(y)` [returned-jacobians]. The port changes only the spelling: such a
> function writes its Jacobian over its blocks' own differences, as one that returned it did, and
> the library turns it as §6 says. `dev` also gave constant items to `affine()`
> (`affine(on<Name>(H))`), the spelling a group block's $F$ would take if `affine()` were
> extended to it; nothing of that is built.
>
> *Decided 2026-12-13, not built.*
>
> - *The mechanism:* the built-in models and `writesJacobians()`, as built, and `affine()` extended
>   to a group block, with [affine-coordinates] amended to define it by $\boxplus$:
>   $f(x \boxplus \delta) \boxminus f(x) = F \delta$ exactly, which on a linear space is the affine
>   map it is now. Group-affine dynamics, $f(ab) = f(a) \, f(I)^{-1} f(b)$, satisfy it over the local
>   differences for any $\delta$ and any mean, since $g(X) = f(I)^{-1} f(X)$ is a homomorphism and so
>   $f(\hat{X} \, \mathrm{Exp}(\xi)) = f(\hat{X}) \, \mathrm{Exp}(dg \, \xi)$. `FixedStepModel` then
>   caches $F$, and a sigma-point method factors the block out exactly, an exact composition
>   [published-compositions]. Dynamics that read a bias are not group-affine, as
>   [van der Laan et al. (2020)](https://doi.org/10.1109/LRA.2020.3005132) note, and the
>   documentation of `affine()` says so.
> - *The spelling of $b$:* the weights are variadic `on<>()` items, told apart by type as the other
>   named arguments are, and one element of a `Repeated` is weighted as `marginal<Path>(element)`
>   chooses one: `observedInLocal<Body>(zero, on<Position>(-1.0), on<Feet>(1.0, foot), ...)`.
>   *Built 2026-12-14* with the element spelled as the library already places a value on one
>   repetition [placed-repetitions], `on(path<Feet>[foot], 1.0)`, rather than by a second spelling
>   of the same thing. A weight on a whole `Repeated` vector, or on several of its elements in one
>   `on()`, is a compile error; a weight on several is one `on()` of each.
> - *What backs it:* "the library does not differentiate at each step" is behavior, which a test
>   checks by counting the evaluations in dual numbers, none. A claim about cost is made only with
>   the benchmark of the invariant filter's step against a hand-written one
>   ([benchmarks.md](../design/benchmarks.md)); until then no user's page makes it.
> - *Before the step lands:* the example's mechanization writes its Jacobian, and the family's right
>   Jacobian has a closed form, so that the requirement is met where this step shows it. Both are
>   built.
>
> *Built 2026-12-14, but the factoring.* `affine()` on a group block needed no new code for
> `Linearized`: a fixed step's `FixesTransition` asks only that the model name what it reads in
> `affine()`, read no input, and return its Jacobian, and a test finds that a fixed step caches a
> falling body's $F$ over the pose's local differences and steps with it as a step linearized at each mean
> does, to $10^{-13}$, at a mean far from where it was cached. A second test runs five steps of the
> invariant filter, an iterated update among them, and finds no call of the model in another scalar.
> [affine-coordinates] defines `affine()` on a group block by $\boxplus$, and `affine()`'s
> documentation says dynamics that read a bias are not group-affine. The factoring of a group block
> out of a sigma-point transform was left to Q13, since it is not exact as written above.

> **Q13.** How should a sigma-point method factor a group block that `affine()` names? The factored
> transform puts its points over $x_n$, gives $x_a$ at each point the conditional mean
> $\mu_a \boxplus G \delta_n$ with $G = P_{an} P_{nn}^{-1}$, evaluates there, and adds
> $H P_{a|n} H^T$ over that point's differences. On a linear block that is exact. On a group the conditional is
> a Gaussian over the differences at $\mu_a$, $\mu_a \boxplus (G \delta_n + \epsilon)$, and over the differences at
> $\mu_a \boxplus G \delta_n$ it is not a Gaussian; the per-point term errs at the order of
> $|G \delta_n| \, P_{a|n}$. Group-affinity gives an exact form instead:
> $f(x_n, \mu_a \boxplus \delta_a) = f(x_n, \mu_a) \boxplus F \delta_a$, so each point's output is
> $f(x_n, \mu_a) \boxplus (F G \delta_n + F \epsilon)$, a Gaussian over the output's differences at
> $\mu_a$ with its mean moved. The transform would then evaluate at $\mu_a$ and carry each point's
> output moments from those differences to the output's mean, which is the step every sigma-point method on
> a group already takes for its points, first order in the spread. Whether that is worth building, and
> under which name it is exact, is open. (§7)
>
> *Decided and built 2026-12-14.* A sigma-point method factors the block out, carrying each point's
> Jacobian to the charts at the block's mean and the output's mean; not exact, its error of fourth
> order in the spread. [affine-coordinates] gives the rule and its reasons.

> **Q5, continued.** *Proposed for the action.* No general action of a value on a point. The two
> measurement models stand in its place, named for where the point is observed:
> `observedInWorld<Pose>()` and `observedInBody<Pose>()`.

## 8. Sigma-point methods on a group

Nothing had to be built for an unscented filter on a group: `Unscented`, `Cubature`, and the other
point sets [sigma-point-sets] run on a group space as they ran on `UnitQuaternion`. The literature
has the filter
([Brossard, Barrau, and Bonnabel (2020)](../reference/bibliography.md#brossard2020), "UKF-M"), and
UKF-M's default uncertainty, $\chi = \hat\chi \exp(\xi)$, is the library's right-side $\boxplus$.

- **The side matters again, and the carry does not cover it.** With the reset, the two sides give
  the same filter under `Linearized` and different ones under a sigma-point method (§2). Since
  $\mathrm{Exp}(\zeta) \hat{X} = \hat{X} \, \mathrm{Exp}(\mathrm{Ad}_{\hat{X}}^{-1} \zeta)$, the
  left-side filter is, over right-side differences, the same filter with its points spread by another
  square root of the same covariance, $\mathrm{Ad}_{\hat{X}}^{-1} \,
  \mathrm{chol}(\mathrm{Ad}_{\hat{X}} P \mathrm{Ad}_{\hat{X}}^T)$, and with the adjoint carry. So
  the left side needs the root as well as the carry, in a prediction as well as an update. UKF-M
  offers both sides and reports the left side ahead on its inertial navigation example, with no
  general rule.
- **The library's filter is not UKF-M step for step.** UKF-M propagates the mean through the model
  without noise and uses the points for the covariance alone; the library takes a tangent-space
  mean of the propagated points. UKF-M spreads separate point sets over the state and the noise;
  the library spreads one over both. UKF-M applies no carry after an update and says that the
  transport is left to the user; the library resets. The reference documentation must name the
  algorithm the library implements and say where it departs from these
  [published-algorithms-only]; it does not yet.
- **On group-affine dynamics the points buy nothing in a prediction.** The map of the differences
  is exactly linear, so every point set returns the linearized result, at one evaluation per point.
  A test checks it for a twist under `Unscented`, to $10^{-9}$. What a sigma-point method adds is
  in the update, where $\mathrm{Exp}(\xi) \cdot b$ is not linear in $\xi$, and in the blocks beside
  the group, such as biases.
- **The matching side is a matter of the root too.** For $y = X \cdot b$ the points
  $\hat{X} \cdot \mathrm{Exp}(\xi_i) \cdot b$ are $\hat{X}$ acting on points that do not depend on
  the estimate, so the gain on the right side does not depend on it, as in the invariant EKF. For
  $y = X^{-1} \cdot b$ the same holds only with the points spread on the left side. This is from
  the algebra; no run has checked it.

`roots::leftSide(inner)` is axes [sigma-point-axes] whose root is
$\mathrm{Ad}_{\hat{X}}^{-1} S_w$, with $S_w$ the root by `inner` of the covariance in left-side
differences. Axes see a covariance and not a mean, so these have a second member,
`rootAt(space, mean, cov)`, which the transform calls at the mean of the input it spreads. A
measurement with `carries::adjoint()` under a sigma-point method spreads on the left side without
being told, and a prediction chooses by its method:

```cpp
// The sighting of §7 as a function, on the same prior.
auto const cubature = Emrys::update(prior, Emrys::observe(methods::cubature(), byFunction, z, carries::adjoint()));
auto const named = Emrys::update(
    prior,
    Emrys::observe(methods::spread(methods::cubature(), Emrys::roots::leftSide()), byFunction, z, carries::adjoint())
);
auto const rightSide = Emrys::update(prior, Emrys::observe(methods::cubature(), byFunction, z));
// cubature with carries::adjoint(), against leftSide() named: 0.0e+00
// cubature with the reset, on the right side, apart from it:    1.9e-01

// A motion that is not group-affine, so that the side shows.
// bend, as in tests/Models/carries.cpp, has additiveNoise(), the Q of one step, which only fixedStep() predicts.
auto const onBody = Emrys::propagate(prior, Emrys::fixedStep(bend, dt, methods::cubature()));
auto const onWorld =
    Emrys::propagate(prior, Emrys::fixedStep(bend, dt, methods::spread(methods::cubature(), Emrys::roots::leftSide())));
apart(full(onBody), full(onWorld));   // 9.5e-02
```

A test checks the identity in the first item of the list above: a cubature filter written out in
plain Eigen in left-side differences, with no carry there, agrees with the library's under
`carries::adjoint()` to $10^{-9}$. An iterated sigma-point method refuses the adjoint carry, since
its iterates are not spread on the left side:

```cpp
// The prior and the sightings of §5, on its Pose.
Emrys::update(prior, Emrys::observe(methods::iterated(methods::cubature()), sightings, z, carries::adjoint()));
```

```
error: static assertion failed due to requirement '!(isSigmaPointMethod<Emrys::methods::Cubature>
&& std::is_same_v<Emrys::carries::Adjoint, Emrys::carries::Adjoint> &&
!carriesNothing<Emrys::carries::Adjoint, Pose>)': carries::adjoint() is not yet taken by an
iterated sigma-point method (docs/guide/groups.md): iterate methods::linearized(), or use the
sigma-point method without iterating
```

The left side is also refused, at compile time, from a square-root form's factor and in a
transform that factors out `affine()` coordinates.

> **Q9.** How does a sigma-point method get the left side? That it does is decided. Undecided:
> whether the policy of the update is the side and not only the carry; how a prediction chooses,
> with no measurement to carry a policy; who builds the axes, which need the mean; what a model
> that reads some parts of a group spreads over, since the adjoint mixes the rotation's differences into
> every vector's; and which pairs of root and carry compile. UKF-M has the body root with no carry
> and the world root with the adjoint carry; the library before this step had the body root with
> the reset; the body root with the adjoint carry is a filter no paper describes
> [published-algorithms-only].
>
> *Proposed.* As built:
> - *The update's policy* is the side: `carries::adjoint()` brings the world root.
> - *A prediction* chooses by its method, `methods::spread(rule, roots::leftSide())`.
> - *The axes* are built by the library, through `rootAt()`. A user's axes may have one too, which
>   widens what axes are without having decided to.
> - *A model that reads some parts* reads the whole pose (§6), so the adjoint is over a group.
> - *Which pairs compile:* the body root with the adjoint carry can no longer be written in an
>   update. The world root with the reset or with no carry still compiles, in an update by naming
>   the axes and in any prediction. No paper describes either.
>
> *Decided 2026-12-13, not built.* Every API name says a frame, local or parent, and the text keeps
> right and left for the algebra: `roots::local()` and `roots::parent()`, beside Q5's carries. This
> amends "the sides are named right and left" above. Then:
>
> - *The update's policy* is the frame, of the spread as well as of the carry.
> - *A prediction* chooses by its method, `methods::spread(rule, roots::parent())`.
> - *The axes* are built by the library through `rootAt()`, which stays internal until a user
>   needs it.
> - *A model that reads some parts* reads the smaller pose (Q1), a group whose own adjoint serves.
> - *Which pairs compile:* every pair, by [published-compositions] as amended with this question:
>   a part used outside an assumption its source states is a new method, which the library may
>   let a user assemble but does not ship, name, or default to. A default is always a pair with a
>   source; a pair without one compiles only when the user names both the root and the carry, and
>   the documentation of `roots::` and `carries::` gives this table:
>
> | Carry | Linearized | Spread at `roots::local()` | Spread at `roots::parent()` |
> | --- | --- | --- | --- |
> | `carries::local()` | the left-invariant EKF ([Barrau and Bonnabel (2017)](../reference/bibliography.md#barrau2017)) | UKF-M, spread in the local frame ([Brossard et al. (2020)](../reference/bibliography.md#brossard2020)) | no source |
> | `carries::parent()` | the right-invariant EKF ([Barrau and Bonnabel (2017)](../reference/bibliography.md#barrau2017)) | no source | UKF-M, spread in the parent frame ([Brossard et al. (2020)](../reference/bibliography.md#brossard2020)) |
> | `carries::reset()` | the library before this step [covariance-reset] | the library before this step [covariance-reset] | no source |
>
> Each published pair keeps one frame's error from the spread through the carry; a pair without a
> source is correct step by step, and loses what its sources show for the matched pairs. Where the
> library's sigma-point filter departs from UKF-M (above) its documentation says so as well.

## 9. A pose of run-time size

Contact-aided estimation keeps one vector per foot in contact inside the group, and
right-invariant SLAM keeps the landmarks there. A `Repeated` among the vectors gives the pose a
count known at run time, and the members follow it:

```cpp
struct Foot : Linear<3> {};
struct Feet : Repeated<Foot> { using Repeated::Repeated; };
struct Leg : Linear<3> {};
struct Body : ExtendedPose<Attitude, Position, Feet> { using ExtendedPose::ExtendedPose; };
struct State : Composite<Body, Bias> { using Composite::Composite; };

// No foot in contact yet.
auto const space = State{Body{Attitude{}, Position{}, Feet{Foot{}, 0}}, Bias{}};
auto state = GaussianParams<State>{space, mean, Eigen::MatrixXd{0.3 * Eigen::MatrixXd::Identity(9, 9)}};
// no feet: 10 values, differences of size 9

// A foot touches down at the end of a leg: the position plus the leg's vector, measured in the body frame.
auto const touchdown = Emrys::measurementModel(
    []<typename T>(auto const & in, auto const & x) {
        Eigen::Quaternion<T> const q{UnitQuaternion<>::map(block<Attitude>(in, x))};
        Eigen::Matrix<T, 3, 1> const leg = block<Leg>(in, x);
        return Eigen::Matrix<T, 3, 1>{block<Position>(in, x) + q * leg};
    },
    Emrys::reads(path<Attitude>, path<Position>, path<Leg>),
    Emrys::outputSpace(Foot{})
);
for (Eigen::Vector3d const & leg : {Eigen::Vector3d{0.2, -0.1, -0.6}, Eigen::Vector3d{-0.2, 0.1, -0.6}})
{
    Eigen::Index const count = state.space().template block<0>().vectorCount() - 1;   // the feet so far
    Emrys::insert<Emrys::TagPath<Body, Feet>>(
        state, count, methods::linearized(), touchdown, GaussianParams<Leg>{leg, legNoise}
    );
}
// two feet: 16 values, differences of size 15
// the second foot: 1.5624 -1.7046 -0.0647
// the first foot's rows against the attitude's: minus the leg's cross-product matrix, times 0.3
//    0.0000 -0.1800  0.0300
//    0.1800  0.0000  0.0600
//   -0.0300 -0.0600  0.0000
Emrys::adjoint(state.space(), state.mean());   // 15 by 15
```

`insert<Path>(state, element, method, model, inputs...)` in `Models/Insertion.h` inserts into any
form of the Gaussian what the measurement model `model` would measure at the state, with the covariance and cross-covariance the
method gives. Among a pose's vectors the new differences are turned to the pose's right side: in them the
foot's step is $-l^\wedge \phi + \rho_p$ plus the leg's own error, with no rotation in it, which is
the block printed above. A model placed on each foot predicts beside the body's, a measurement reads
the run of feet, and a foot is erased:

```cpp
auto const motion = Emrys::blockwise(
    turning,   // turns the attitude and holds the position
    Emrys::onEach<Emrys::TagPath<Body, Feet>>(Emrys::RandomWalk<Foot>{0.05}),
    Emrys::RandomWalk<Bias>{0.001}
);
auto const predicted = Emrys::propagate(methods::linearized(), state, motion, 0.4);
// the second foot after the prediction: 1.5624 -1.7046 -0.0647

// The feet seen from the body through the legs, y_i = R^T (f_i - p): reads(path<Attitude>, path<Position>,
// path<Body, Feet>), with an output of run-time size.
auto updated =
    Emrys::update(predicted, Emrys::observe(methods::linearized(), kinematics, z, Emrys::carries::adjoint()));
// trace of the covariance before and after the legs' reading: 5.137, 5.039

updated->branches[0].posterior.erase<Emrys::TagPath<Body, Feet>>(0);   // the first foot lifts
// one foot: 13 values, differences of size 12
```

The run-time size needed no change to the design that the fixed size had not already needed: the
members belong to the instance, the parts are the user's tags, and `insert()` and `erase()` work on
a `Repeated` among the vectors as they do in a `Composite`. A test checks that erasing an inserted
foot restores the covariance, and that each foot's differences turn by $\hat{R}'^T \hat{R}$ in the
prediction.

The expression for the count of feet, `state.space().template block<0>().vectorCount() - 1`, is
the scratch program's: the pose's `vectorCount()` counts the position too.

> **Q3.** Inserting a vector as a function of the state. A new foot's position comes from the pose
> and the leg's kinematics, so it is correlated with the pose. `insert<Path>()` took a mean, a
> covariance, and a cross-covariance; nothing formed them from a model and its inputs.
>
> *Proposed.* The free function above. It acts on a `GaussianParams`; the other forms and a
> filter's own member are not written, so a `KalmanFilter` in contact-aided use has no way yet to
> gain a foot.
>
> *Decided 2026-12-13, built 2026-12-14.* Every Gaussian form inserts by a model. Each form's
> `insert(element, mean, jacobian, residual)` takes the new entries as an affine function of the
> state, which it folds into the parameters it stores, and the free function linearizes the model as
> the form's update does (#109). On a pose it inserts
> a vector that shares a node's rotation, whose model returns it in the parent frame and whose differences
> are turned into the local frame with their cross-covariance against the rotation, or a child,
> whose model returns its pose in its parent's frame and whose differences the method takes by
> $\boxminus$. Inserting by a model is the one way to put parts together that forms their
> cross-covariance, so the documentation of `join()` and `independent()` points to it for parts
> that are not independent.

## 10. The example

`examples/invariant_ekf.cpp`: an inertial mechanization at 100 Hz with a gyro bias, and three
landmarks seen from the body at 10 Hz, for 15 s, 40 runs, each from a truth drawn from the prior.
The prior has the heading known to 0.6 rad, the tilt to 0.2 rad, the velocity to 1 m/s, and the
position to 2 m. One filter has the attitude, velocity, and position as an `ExtendedPose` and takes
each sighting by `observedInBody()`, so by the adjoint carry. The other has them as blocks of a
`Composite`, with the same process model object and the same prior values, and takes each sighting
by the same measurement written as a function, which the library differentiates. The
mechanization writes its Jacobian over the blocks' own differences, `writesJacobians()`, which the
library turns into the group's differences, so neither filter differentiates it (Q8, built); a run in
dual numbers of the same function agrees with it to $10^{-15}$ in a propagated mean and
covariance, on both spaces, with the inputs uncertain.

```cpp
struct Body : Emrys::ExtendedPose<Attitude, Velocity, Position> {};
using GroupState = Emrys::Composite<Body, Bias>;
using BlockState = Emrys::Composite<Attitude, Velocity, Position, Bias>;

auto const motion = Emrys::blockwise(mechanization(gyroDensity, accelDensity), Emrys::RandomWalk<Bias>{biasDensity});
auto group = Emrys::KalmanFilter{motion, groupPrior};
auto blocks = Emrys::KalmanFilter{motion, blockPrior};

group.propagate(dt, Emrys::sure<Gyro>(gyro), Emrys::sure<Accel>(accel));
auto const sight = Emrys::observedInBody<Body>(
    landmark,
    std::tuple{Emrys::on<Position>(1.0)},
    Emrys::outputSpace(Sighting{}),
    Emrys::additiveNoise(sightingVariance * Emrys::DifferenceMatrix<Sighting>::Identity())
);
group.update(Emrys::observe(sight, z));
```

The two libraries draw different samples from the same seed, so each prints its own numbers:

| State | Attitude error, RMS at 15 s | NEES per degree of freedom (1 is ideal) |
| --- | --- | --- |
| `ExtendedPose`, MSVC's library (Clang, MSVC) | 0.252 degrees | 0.95 |
| `Composite`, MSVC's library | 0.602 degrees | 38.0 |
| `ExtendedPose`, libstdc++ (GCC 14, and Clang 21 on Linux) | 0.252 degrees | 0.85 |
| `Composite`, libstdc++ | 1.556 degrees | 146.0 |

This is the literature's result and is shown here, not relied on. The program returns nonzero
when the invariant filter's estimates are not consistent with their covariances at the 99.9%
level, and it is the ctest `example.invariant_ekf`.

The heading prior was 1 rad until this review ran the example on Linux. There it printed a NEES of
4.38 for the pose and failed, where on Windows it had printed 1.12 and passed. The difference was
one draw. Each run's NEES per degree of freedom under libstdc++'s draws, at a heading prior of
1 rad:

| Runs | Initial attitude error | `ExtendedPose` | `Composite` |
| --- | --- | --- | --- |
| 38 of 40 | 0.12 to 1.75 rad | 0.32 to 2.16 | 0.32 to 1240; 10 runs above 5 |
| 1 | 2.26 rad | 3.82 | 106 |
| 1 | 3.07 rad | 138 | 3301 |

From a start that faces nearly backward, the invariant filter's covariance does not match its
error either. With a prior of 1 rad such a start is a 3-sigma draw, which 40 runs contain or not
by the library that draws them, so the example's prior is now 0.6 rad.

## 11. Evidence from before the prototype

Two scratch programs backed the design's first claims, on 2026-11-18 and 2026-11-19. Neither is in
the repository. The tests in `tests/Models/carries.cpp` repeat the second program's comparisons on
the prototype; nothing repeats the first.

**Sides.** Attitude and gyro bias, `Composite<Attitude, Bias>`, with an accelerometer and a
magnetometer reading reference vectors in the body frame, 1000 steps. One run used
`UnitQuaternion`; the other a copy with $\boxplus = \mathrm{Exp}(\delta) \cdot q$, whose reset the
library found by autodiff. The motion was written as a quaternion product, the gyro noise was
isotropic, and the prior was mapped by the rotation at the mean. The numbers are the largest
difference of the mean attitude between the two runs.

| Method | Prior heading $\sigma$ 1.2 rad | Prior 50 times narrower |
| --- | --- | --- |
| `Linearized` | $2 \times 10^{-14}$ rad, covariance $2 \times 10^{-12}$ relative | $3 \times 10^{-14}$ rad |
| `Iterated`, default tolerance | $1 \times 10^{-5}$ rad | $3 \times 10^{-10}$ rad |
| `Iterated`, tolerance $10^{-13}$ | $4 \times 10^{-14}$ rad | $2 \times 10^{-14}$ rad |
| `Unscented` | 0.91 rad at step 0, $5 \times 10^{-4}$ rad at step 999 | $8 \times 10^{-7}$ rad |
| `Cubature` | 0.79 rad at step 0, $4 \times 10^{-4}$ rad at step 999 | $8 \times 10^{-7}$ rad |

The default `Iterated` tolerance is per coordinate in prior standard deviations, which differ
between the frames, so the two sides stop at different iterates.

**Carries.** $SE(3)$ with a known twist on the right, $X' = X \cdot \mathrm{Exp}(u \, \Delta t)
\cdot \mathrm{Exp}(w)$, and either a position fix or three landmarks seen from the body, each with
anisotropic noise. The library ran `Linearized` on a right-side $SE(3)$ space written for the test,
with its reset by autodiff or turned off by `identityReset`. Hand-written filters ran on either side
with and without a reset, and on the right side with the adjoint carry too. At full width the prior
is up to 1 rad in attitude and 3 m in position.

| Comparison | Largest difference, mean and covariance |
| --- | --- |
| library without reset, against the paper's matrix form (constant $F$, innovation $\hat{X}^{-1} y$, rotated noise) | $10^{-14}$ |
| library with reset, against the hand-written right-side filter with reset | $10^{-10}$, the accuracy of the hand filter's finite-difference Jacobian |
| right side against left side, both with reset | $10^{-10}$ |
| right side against left side, both without reset | 1.2 at full width, $4 \times 10^{-2}$ at 0.05 of it |
| right side with the adjoint carry, against left side without reset | $10^{-14}$ |

Normalized estimation error squared (NEES; 6 when the covariance matches the error), averaged over
the first five steps of 500 runs. Each cell gives the prior at 0.3, 0.5, and 1.0 of full width:

| Measurement | No carry | Reset | Adjoint carry |
| --- | --- | --- | --- |
| position fix | 6.1, 6.6, 17.5 | 6.8, 10.9, 57.7 | 8.6, 21.3, 164 |
| landmarks from the body | 9.1, 37.4, 2118 | 8.2, 25.8, 33706 | 7.8, 18.3, 498 |

At 0.1 of full width the three agree within 1%. With landmarks at full width a few runs dominate
the means; the medians are 82, 53, and 36, in the same order as at the narrower priors.

## 12. What was checked, and what is missing

**Checked.** With Clang on Windows, on 2026-11-19, 96 test files were each compiled and run as a
program of their own, the allocation tests as one program, and each example was built and run:
every test file but the negative compile tests and `tests/assert_override.cpp`. That run found one
error, in a matrix model on a whole-state filter; after its fix, the two files it broke and
fourteen others near the fix were run again. After the three rewrites that GCC and MSVC asked for
on 2026-11-21, the five group test files and nine test files of `Models/` near the rewrites were
run again with Clang, and the six scratch programs of this review and the example were compiled
and run with Clang, GCC 14, and MSVC. clang-format, the layer check, the decisions check, the
Doxygen build, and the policy check over its XML pass.

**Not checked.** No test file has been compiled with GCC or MSVC, and this review's six programs
found three constructs those compilers reject, so expect more. The `clang` workflow has not run,
nor the negative compile tests, the sanitizers, or libc++.

**Missing**: the benchmark of the invariant filter's step (§7). The carries in the other forms and
smoothers, with a spread in the parent frame from a square-root form's factor, are #110.

To land the step: close the questions, finish what is missing, write the decisions, and run the
`land` checks, with GCC and MSVC first, since they have not seen the tests.

## Questions

All are decided. The prototype implements the answer marked *Proposed* where the question is
raised, and the decision follows it.

1. *Decided 2026-12-13:* separate models write parts of one group as §6 shows, and a read of a
   pose's vectors takes only the smaller pose of the rotation and the vectors read. (§6)
2. *Decided 2026-12-13, built 2026-12-14 for a `GaussianParams` and a `Gaussian`:* a marginal keeps a pose's rotation, a conditional is given it
   and returns its vectors in their own coordinates, and `independent()` and `join()` put parts
   together; an `on<>()` factor of a part is a density of its values (#111). (§3, §4)
3. *Decided 2026-12-13, built 2026-12-14:* insertion by a model on every form, of a pose's vectors
   and of its children. (§9)
4. *Decided 2026-12-13, built 2026-12-14 for the covariance form:* on a filter's update, and the reset wherever else a mean moves;
   the smoother follows the invariant RTS smoother, and #110 has the other forms. (§5)
5. *Decided and built 2026-12-13:* `PoseGroup` and `localVelocity()`; `carries::local()`,
   `parent()`, and `reset()`; `observedInParent()` and `observedInLocal()`. (§3, §5, §7)
6. *Decided 2026-12-13:* a rotation provides the three members of §3, and every `Periodic`
   space of one coordinate is one, one period being one turn. (§3)
7. *Decided 2026-11-27:* members write through `out`, `UnitQuaternion` keeps its typed
   overloads, and the free functions keep their names and return coefficients, which waits on
   users' feedback ([user-questions.md](../design/user-questions.md)). (§1)
8. *Decided 2026-12-13, built 2026-12-14, the factoring by Q13:* `affine()` on a group block,
   defined by $\boxplus$; variadic `on<>()` weights with an element; a test for no differentiation, a
   claim about cost only with a benchmark; and the example's Jacobian and a closed right Jacobian
   before landing. (§7)
9. *Decided 2026-12-13, built but Q12's column; the roots removed by Q14:* `roots::local()` and `parent()`; the update's policy is the
   frame; every pair of root and carry compiles, a default always has a source, and a table says
   which do. (§8)
10. *Decided and built 2026-12-13:* `asComposite()` and `asPose<>()` convert between a pose and
    the `Composite` of its blocks, to first order, both ways. (§4)
11. *Decided and built 2026-12-13:* a matrix of noise is placed plain on a `Composite` and as
    `localFrame(Q)` on a pose, a scalar on either, and nothing else compiles; a pose's frames are
    named local and parent. (§6)
12. *Decided and built 2026-12-13 for `iterated(linearized())`:* under `Iterated` an invariant carry takes the covariance from
    the prior's Jacobian and the reset from the last iterate's, after Goffin et al. (2024). (§5)
13. *Decided and built 2026-12-14:* a sigma-point method factors a group block out, carrying each
    point's Jacobian to the charts at the block's mean and the output's mean; not exact, its error
    of fourth order in the spread. (§7)
14. *Decided 2026-12-14, spelled 2026-12-15, built 2026-12-15:* a group
    whose product does not commute takes the frame of its differences as a template parameter,
    `frames::Local` or `frames::Parent`; `isAbelian<S>`; the carries stay the update's, each the
    identity in its own frame; a sigma-point method spreads in the space's frame and defaults to
    the reset; noise names its frame, `localFrame(Q)` or `parentFrame(Q)`, and is turned at the
    step's mean. (§2)
15. *Decided 2026-12-15, not built, the first family's name open:* a rotation's chart is a
    template parameter, a generating function as in Barfoot et al. (2021), with two families
    of one parameter, the Gibbs vector and the modified Rodrigues parameters as aliases, and
    the rotation vector by default; a pose takes its rotation's chart, with $J(\phi)$ on its
    vectors. (§1)
