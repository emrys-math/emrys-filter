// The cases of the ranging benchmark against mherb/kalman for the square-root unscented Kalman
// filter: its timing rows at each dimension and anchor count, in double and in float, and its rows
// of the UKF tables.
// mherb_benchmark.h says why each kind has a translation unit of its own.

#include "mherb_benchmark_cases.h"

namespace Ranging::Mherb
{

template bool
benchmarkKind<2, 4, FilterKind::SqrtUkf>(Benchmark::Options const &);
template bool
benchmarkKind<2, 8, FilterKind::SqrtUkf>(Benchmark::Options const &);
template bool
benchmarkKind<2, 16, FilterKind::SqrtUkf>(Benchmark::Options const &);
template bool
benchmarkKind<3, 6, FilterKind::SqrtUkf>(Benchmark::Options const &);
template bool
benchmarkKind<3, 12, FilterKind::SqrtUkf>(Benchmark::Options const &);
template bool
benchmarkKind<3, 24, FilterKind::SqrtUkf>(Benchmark::Options const &);

template Distance
largestDifference<2, 4, FilterKind::SqrtUkf>();
template Distance
largestDifference<2, 8, FilterKind::SqrtUkf>();
template Distance
largestDifference<2, 16, FilterKind::SqrtUkf>();
template Distance
largestDifference<3, 6, FilterKind::SqrtUkf>();
template Distance
largestDifference<3, 12, FilterKind::SqrtUkf>();
template Distance
largestDifference<3, 24, FilterKind::SqrtUkf>();

template void
floatUnscentedRow<2, 4, FilterKind::SqrtUkf>();
template void
floatUnscentedRow<2, 8, FilterKind::SqrtUkf>();
template void
floatUnscentedRow<2, 16, FilterKind::SqrtUkf>();
template void
floatUnscentedRow<3, 6, FilterKind::SqrtUkf>();
template void
floatUnscentedRow<3, 12, FilterKind::SqrtUkf>();
template void
floatUnscentedRow<3, 24, FilterKind::SqrtUkf>();

}  // namespace Ranging::Mherb
