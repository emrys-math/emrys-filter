#pragma once

// The cases of the ranging benchmark against mherb/kalman, which mherb_benchmark.cpp runs and
// prints in order. Their definitions are in mherb_benchmark_cases.h, and each filter kind's are
// instantiated in a translation unit of its own, mherb_benchmark_<kind>.cpp, over the six cases
// below and both scalars: a pair of filters has fixed-size Eigen types of its own, which GCC
// inlines and unrolls at -O3, and one unit of all of them took GCC several times as long to compile
// as any other unit of the project.
//
// The cases are 2D with 4, 8, and 16 anchors and 3D with 6, 12, and 24, as in benchmark.cpp.

#include "../harness.h"
#include "distance.h"
#include "scenario.h"

#include <cstddef>

namespace Ranging::Mherb
{

/// The steps in a simulated run; a timed filter starts over from the initial estimate at its end.
constexpr std::size_t TrajectoryLength = 1000;

/// The width of the timing table's first column: the dimension, the anchor count, the filter, the
/// scalar, and the mark of a pair that does not agree.
constexpr int LabelWidth = 27;

/// Benchmarks the filter \a Kind of both libraries at a dimension and anchor count, in double and
/// in float, and prints a row of the timing table for each. Reports that a pair disagrees, or that
/// those of a marked pair are further apart than disagreementBound, and returns false. With
/// options.count, it runs only the comparison pass of each pair.
template <int D, int A, FilterKind Kind>
[[nodiscard]] bool
benchmarkKind(Benchmark::Options const & options);

/// Prints the row of the float table for one case: the largest distance of each library's float EKF
/// from the double EmrysFilter EKF over the run.
template <int D, int A>
void
floatRow();

/// The largest distance between the two libraries' filters \a Kind over the run, in double.
template <int D, int A, FilterKind Kind>
[[nodiscard]] Distance
largestDifference();

/// Prints the row of a float UKF table for one case: the largest distance of each library's float
/// filter \a Kind from its own double one over the run.
template <int D, int A, FilterKind Kind>
void
floatUnscentedRow();

}  // namespace Ranging::Mherb
