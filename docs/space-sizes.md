# Sizes, resizable spaces, and blocks by path

A space gives every vector and matrix over it its size, at compile time where the space's size is fixed. This page says which sizes a space has, how a space whose size changes at run time is built and bounded, and how code reads the block of a vector that a path names. [spaces.md](spaces.md) says how to declare a space.

## Two dimensions

A space's `valueDimension()` is the number of coordinates of a value. Its differences may have fewer, as a unit quaternion's four coordinates have three-coordinate rotation vectors as differences, so a distribution has two dimensions: `valueDimension()`, the length of a mean or a sample, and `differenceDimension()`, the rows of a covariance and the degrees of freedom. Generic code calls the free functions `valueDimension(space)` and `differenceDimension(space)`; a space implements only the member `valueDimension()`, and its difference dimension is its difference space's.

## Resizable spaces

A fixed-size space is an empty type whose value dimension is a compile-time constant. A resizable space (a `Repeated` block, a coordinate type with `Eigen::Dynamic` dimension, or a `Composite` with one) stores its value dimension. Any number of a `Composite`'s blocks may be resizable, at any depth of nested composites, such as a set of tracks and a set of landmarks. Distributions keep their space's value dimension in step with their data, and grow or shrink each resizable block in place with `insert()` and `erase()`.

A space with at most one resizable block can take its sizes from a length alone, so it has `resize(n)`, and a distribution can be built in it from a mean without a space. A space with several can't: the same length splits among the blocks in more than one way. A distribution in one is built from a space that carries its counts, and the space is grown block by block.

## Storage bounds

Every space exposes `FixedValueDimension` (the coordinates of its fixed part), `ValueDimensionStep` (nonzero if it is resizable: the coordinates of one element of its resizable part), and `MaxValueDimension` (the largest valid value dimension, or `Eigen::Dynamic` if unbounded). Like Eigen's matrices, the coordinate types take a dimension and a maximum dimension, and `Repeated` takes a maximum number of repetitions. Distributions use the space's `MaxValueDimension` as their storage bound, so a capped space gets fixed-capacity storage.

## Blocks by path

`idx<Path>(space)` turns a path (a tag or a `TagPath`) into an Eigen index set from the space's sizes. `idx<S, Path>()` gives the same index as a compile-time constant. Model code reads and writes the block a path names with `block<Path>(space, x)` on a vector of values, or a matrix whose columns are values, and `diffBlock<Path>(space, d)` on one of differences, each Eigen's block with the rows the space's type fixes, and the sizes checked against the space; `diffBlock<Row, Column>(rows, columns, m)` is a block of a covariance or a Jacobian, and `zeros()` the vector such code fills block by block. Where a call takes paths as arguments, a path is the value `path<Ownship, Position>`.
