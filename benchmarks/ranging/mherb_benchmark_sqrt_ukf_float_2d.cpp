// The 2D cases of the ranging benchmark against mherb/kalman for the square-root unscented Kalman filter in float:
// its timing rows at each dimension and anchor count, and both libraries' runs for the tables
// of distances. mherb_benchmark.h says why each kind in each scalar has a translation unit of
// its own, and this one a unit for each dimension.

#include "mherb_benchmark_cases.h"

namespace Ranging::Mherb
{

template bool
benchmarkCase<2, 4, FilterKind::SqrtUkf, float>(Benchmark::Options const &);
template bool
benchmarkCase<2, 8, FilterKind::SqrtUkf, float>(Benchmark::Options const &);
template bool
benchmarkCase<2, 16, FilterKind::SqrtUkf, float>(Benchmark::Options const &);

template Run
emrysRun<2, 4, FilterKind::SqrtUkf, float>();
template Run
emrysRun<2, 8, FilterKind::SqrtUkf, float>();
template Run
emrysRun<2, 16, FilterKind::SqrtUkf, float>();

template Run
mherbRun<2, 4, FilterKind::SqrtUkf, float>();
template Run
mherbRun<2, 8, FilterKind::SqrtUkf, float>();
template Run
mherbRun<2, 16, FilterKind::SqrtUkf, float>();

}  // namespace Ranging::Mherb
