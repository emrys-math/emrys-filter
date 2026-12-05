// The cases of the ranging benchmark against mherb/kalman for the square-root extended Kalman filter in double:
// its timing rows at each dimension and anchor count, and both libraries' runs for the tables
// of distances. mherb_benchmark.h says why each kind in each scalar has a translation unit of
// its own.

#include "mherb_benchmark_cases.h"

namespace Ranging::Mherb
{

template bool
benchmarkCase<2, 4, FilterKind::SqrtEkf, double>(Benchmark::Options const &);
template bool
benchmarkCase<2, 8, FilterKind::SqrtEkf, double>(Benchmark::Options const &);
template bool
benchmarkCase<2, 16, FilterKind::SqrtEkf, double>(Benchmark::Options const &);
template bool
benchmarkCase<3, 6, FilterKind::SqrtEkf, double>(Benchmark::Options const &);
template bool
benchmarkCase<3, 12, FilterKind::SqrtEkf, double>(Benchmark::Options const &);
template bool
benchmarkCase<3, 24, FilterKind::SqrtEkf, double>(Benchmark::Options const &);

template Run
emrysRun<2, 4, FilterKind::SqrtEkf, double>();
template Run
emrysRun<2, 8, FilterKind::SqrtEkf, double>();
template Run
emrysRun<2, 16, FilterKind::SqrtEkf, double>();
template Run
emrysRun<3, 6, FilterKind::SqrtEkf, double>();
template Run
emrysRun<3, 12, FilterKind::SqrtEkf, double>();
template Run
emrysRun<3, 24, FilterKind::SqrtEkf, double>();

template Run
mherbRun<2, 4, FilterKind::SqrtEkf, double>();
template Run
mherbRun<2, 8, FilterKind::SqrtEkf, double>();
template Run
mherbRun<2, 16, FilterKind::SqrtEkf, double>();
template Run
mherbRun<3, 6, FilterKind::SqrtEkf, double>();
template Run
mherbRun<3, 12, FilterKind::SqrtEkf, double>();
template Run
mherbRun<3, 24, FilterKind::SqrtEkf, double>();

}  // namespace Ranging::Mherb
