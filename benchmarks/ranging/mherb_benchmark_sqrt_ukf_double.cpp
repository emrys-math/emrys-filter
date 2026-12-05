// The cases of the ranging benchmark against mherb/kalman for the square-root unscented Kalman filter in double:
// its timing rows at each dimension and anchor count, and both libraries' runs for the tables
// of distances. mherb_benchmark.h says why each kind in each scalar has a translation unit of
// its own.

#include "mherb_benchmark_cases.h"

namespace Ranging::Mherb
{

template bool
benchmarkCase<2, 4, FilterKind::SqrtUkf, double>(Benchmark::Options const &);
template bool
benchmarkCase<2, 8, FilterKind::SqrtUkf, double>(Benchmark::Options const &);
template bool
benchmarkCase<2, 16, FilterKind::SqrtUkf, double>(Benchmark::Options const &);
template bool
benchmarkCase<3, 6, FilterKind::SqrtUkf, double>(Benchmark::Options const &);
template bool
benchmarkCase<3, 12, FilterKind::SqrtUkf, double>(Benchmark::Options const &);
template bool
benchmarkCase<3, 24, FilterKind::SqrtUkf, double>(Benchmark::Options const &);

template Run
emrysRun<2, 4, FilterKind::SqrtUkf, double>();
template Run
emrysRun<2, 8, FilterKind::SqrtUkf, double>();
template Run
emrysRun<2, 16, FilterKind::SqrtUkf, double>();
template Run
emrysRun<3, 6, FilterKind::SqrtUkf, double>();
template Run
emrysRun<3, 12, FilterKind::SqrtUkf, double>();
template Run
emrysRun<3, 24, FilterKind::SqrtUkf, double>();

template Run
mherbRun<2, 4, FilterKind::SqrtUkf, double>();
template Run
mherbRun<2, 8, FilterKind::SqrtUkf, double>();
template Run
mherbRun<2, 16, FilterKind::SqrtUkf, double>();
template Run
mherbRun<3, 6, FilterKind::SqrtUkf, double>();
template Run
mherbRun<3, 12, FilterKind::SqrtUkf, double>();
template Run
mherbRun<3, 24, FilterKind::SqrtUkf, double>();

}  // namespace Ranging::Mherb
