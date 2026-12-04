// The cases of the ranging benchmark against mherb/kalman for the unscented Kalman filter: its
// timing rows at each dimension and anchor count, in double and in float, and its rows of the UKF
// tables.
// mherb_benchmark.h says why each kind has a translation unit of its own.

#include "mherb_benchmark_cases.h"

namespace Ranging::Mherb
{

template bool
benchmarkKind<2, 4, FilterKind::Ukf>(Benchmark::Options const &);
template bool
benchmarkKind<2, 8, FilterKind::Ukf>(Benchmark::Options const &);
template bool
benchmarkKind<2, 16, FilterKind::Ukf>(Benchmark::Options const &);
template bool
benchmarkKind<3, 6, FilterKind::Ukf>(Benchmark::Options const &);
template bool
benchmarkKind<3, 12, FilterKind::Ukf>(Benchmark::Options const &);
template bool
benchmarkKind<3, 24, FilterKind::Ukf>(Benchmark::Options const &);

template Distance
largestDifference<2, 4, FilterKind::Ukf>();
template Distance
largestDifference<2, 8, FilterKind::Ukf>();
template Distance
largestDifference<2, 16, FilterKind::Ukf>();
template Distance
largestDifference<3, 6, FilterKind::Ukf>();
template Distance
largestDifference<3, 12, FilterKind::Ukf>();
template Distance
largestDifference<3, 24, FilterKind::Ukf>();

template void
floatUnscentedRow<2, 4, FilterKind::Ukf>();
template void
floatUnscentedRow<2, 8, FilterKind::Ukf>();
template void
floatUnscentedRow<2, 16, FilterKind::Ukf>();
template void
floatUnscentedRow<3, 6, FilterKind::Ukf>();
template void
floatUnscentedRow<3, 12, FilterKind::Ukf>();
template void
floatUnscentedRow<3, 24, FilterKind::Ukf>();

}  // namespace Ranging::Mherb
