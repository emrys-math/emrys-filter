# Questions for users

Design questions that the maintainer could not settle by argument and that users' experience should settle: each had good reasons on both sides, so the library keeps what it does now, and the question waits here for feedback. A question an author can still settle by reasoning goes in the design review of its area (docs/guide/), not here.

Each entry says what the library does now, the choice, the argument for each side, and what feedback would decide it: what to ask, or what to watch for in users' code and issues. When users answer one, the answer is recorded as any decision is, in decisions.md or the review, and the entry is deleted.

## Free group functions on a unit quaternion

*From the design review of the groups, 2026-11-27 [lie-groups].*

**Now.** The free functions return coefficients for every group: `exp(UnitQuaternion<>{}, d)` and `exp<UnitQuaternion<>>(d)` are an `Eigen::Matrix<T, 4, 1>`, and `log(UnitQuaternion<>{}, a)` takes one. Typed results live on the class: `UnitQuaternion<>::exp(d)` returns an `Eigen::Quaternion`, `UnitQuaternion<>::log(q)` takes one, and `UnitQuaternion<>::map()` views a block as one.

**The choice.** Whether the free functions for `UnitQuaternion` should take and return `Eigen::Quaternion` too, as an overload or in place of the coefficients.

- *For coefficients only:* code written for any group gets the same kind of result from every group, and can write it into a mean or pass it to `log()` and `compose()` whatever the group; one group returning another type breaks such code for that group alone.
- *For typed results:* a user with an attitude reaches for `exp<UnitQuaternion<>>(d)` first and gets four numbers in an order (x, y, z, w) that must be remembered, where Eigen's quaternion says what it is and composes with `*`; two spellings of one operation that return different types is itself a surprise.

**What would decide it.** Whether users write code generic over the group, or code for an attitude; whether they call the free functions on a quaternion at all, or reach `UnitQuaternion<>::` and `map()`; and whether anyone reports the coefficient order, or a quaternion that would not convert, as a mistake they made.

## Moving a whole grid by a known displacement

*From the design review of the Rao-Blackwellized filters, 2026-12-26 [rb-point-mass].*

**Now.** A known displacement, such as a dead-reckoned step in terrain-aided navigation, moves the sampled block through the process model, whose propagation needs noise wide against the cells and loses probability at the grid's edge.

**The choice.** Whether a grid can move as a whole: every center shifted by the displacement, as Bergman (1999), §5.2.3, does before the convolution.

- *For:* the shift is exact, moves no probability between cells, and keeps the state from leaving the grid.
- *Against:* a caller can grid the error of the dead-reckoned position instead, which is static or drifts slowly, and capture the dead-reckoned position in each measurement. Nobody has asked for more.

**What would decide it.** Whether users grid a position that moves by known steps, and whether gridding the error serves them or they work around it.
