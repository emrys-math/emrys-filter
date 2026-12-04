// The cases of the ranging benchmark against mherb/kalman for the extended Kalman filter: its
// timing rows at each dimension and anchor count, in double and in float, and the rows of the float
// table, which compare each library's float EKF with the double EmrysFilter EKF.
// mherb_benchmark.h says why each kind has a translation unit of its own.

#include "mherb_benchmark_cases.h"

namespace Ranging::Mherb
{

template bool
benchmarkKind<2, 4, FilterKind::Ekf>(Benchmark::Options const &);
template bool
benchmarkKind<2, 8, FilterKind::Ekf>(Benchmark::Options const &);
template bool
benchmarkKind<2, 16, FilterKind::Ekf>(Benchmark::Options const &);
template bool
benchmarkKind<3, 6, FilterKind::Ekf>(Benchmark::Options const &);
template bool
benchmarkKind<3, 12, FilterKind::Ekf>(Benchmark::Options const &);
template bool
benchmarkKind<3, 24, FilterKind::Ekf>(Benchmark::Options const &);

template void
floatRow<2, 4>();
template void
floatRow<2, 8>();
template void
floatRow<2, 16>();
template void
floatRow<3, 6>();
template void
floatRow<3, 12>();
template void
floatRow<3, 24>();

}  // namespace Ranging::Mherb
