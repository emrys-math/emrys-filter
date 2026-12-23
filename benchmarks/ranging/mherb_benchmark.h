#pragma once

// The cases of the ranging benchmark against mherb/kalman, which mherb_benchmark.cpp runs and
// prints in order. Their definitions are in mherb_benchmark_cases.h, and each filter kind's in each
// scalar are instantiated in a translation unit of their own, mherb_benchmark_<kind>_<scalar>.cpp,
// over the three sizes below. A pair of filters has fixed-size Eigen types of its own, which GCC
// inlines and unrolls at -O3, and the memory GCC takes to compile a unit grows with the filters it
// instantiates: one unit of all of them took GCC 14 15 GB, nearly all a CI runner has. So each
// filter is instantiated in one unit alone, and the tables that compare two filters compare their
// runs, which each unit returns in double, rather than the filters themselves. The square-root
// UKF's cases are split again by dimension, mherb_benchmark_sqrt_ukf_<scalar>_<d>d.cpp: with the
// triangularization of fixed-size matrices a column at a time, one unit of all its cases took GCC
// 8 GB, and the job that builds the benchmarks compiles two units at once on a 16 GB runner.
//
// The cases are the three sizes of scenario.h, as in benchmark.cpp; the 3D units of the square-root UKF hold the
// middle and large sizes.

#include "../harness.h"
#include "scenario.h"

#include <Eigen/Core>

#include <cstddef>
#include <vector>

namespace Ranging::Mherb
{

/// The steps in a simulated run; a timed filter starts over from the initial estimate at its end.
constexpr std::size_t TrajectoryLength = 1000;

/// The width of the timing table's first column: the dimension, the anchor count, the filter, the
/// scalar, and the mark of a pair that does not agree.
constexpr int LabelWidth = 27;

/// A filter's estimate after each step of the simulated run, in double: its mean, and its
/// covariance as distance() takes it (covarianceOf()).
struct Run
{
    std::vector<Eigen::VectorXd> means;        ///< one per step
    std::vector<Eigen::MatrixXd> covariances;  ///< one per step
};

/// Benchmarks the filter \a Kind of both libraries in \a Scalar at a dimension and anchor count,
/// and prints its row of the timing table, marked if the pair is one that does not agree. Reports
/// that the filters disagree, or that those of a marked pair are further apart than
/// disagreementBound, and returns false. With options.count, it runs only the comparison pass.
template <typename P, FilterKind Kind, typename Scalar>
[[nodiscard]] bool
benchmarkCase(Benchmark::Options const & options);

/// The run of EmrysFilter's filter \a Kind in \a Scalar over the simulated run of a dimension and
/// anchor count.
template <typename P, FilterKind Kind, typename Scalar>
[[nodiscard]] Run
emrysRun();

/// The run of mherb/kalman's filter \a Kind in \a Scalar over the simulated run of a dimension and
/// anchor count.
template <typename P, FilterKind Kind, typename Scalar>
[[nodiscard]] Run
mherbRun();

}  // namespace Ranging::Mherb
