// The 3D cases of the ranging benchmark against mherb/kalman for the square-root unscented Kalman filter in double:
// its timing rows at each size, and both libraries' runs for the tables
// of distances. mherb_benchmark.h says why each kind in each scalar has a translation unit of
// its own, and this one a unit for each dimension.

#include "mherb_benchmark_cases.h"

namespace Ranging::Mherb
{

template bool
benchmarkCase<Ranging::Middle, FilterKind::SqrtUkf, double>(Benchmark::Options const &);
template bool
benchmarkCase<Ranging::Large, FilterKind::SqrtUkf, double>(Benchmark::Options const &);

template Run
emrysRun<Ranging::Middle, FilterKind::SqrtUkf, double>();
template Run
emrysRun<Ranging::Large, FilterKind::SqrtUkf, double>();

template Run
mherbRun<Ranging::Middle, FilterKind::SqrtUkf, double>();
template Run
mherbRun<Ranging::Large, FilterKind::SqrtUkf, double>();

}  // namespace Ranging::Mherb
