// The cases of the ranging benchmark against mherb/kalman for the unscented Kalman filter in double:
// its timing rows at each size, and both libraries' runs for the tables
// of distances. mherb_benchmark.h says why each kind in each scalar has a translation unit of
// its own.

#include "mherb_benchmark_cases.h"

namespace Ranging::Mherb
{

template bool
benchmarkCase<Ranging::Small, FilterKind::Ukf, double>(Benchmark::Options const &);
template bool
benchmarkCase<Ranging::Middle, FilterKind::Ukf, double>(Benchmark::Options const &);
template bool
benchmarkCase<Ranging::Large, FilterKind::Ukf, double>(Benchmark::Options const &);

template Run
emrysRun<Ranging::Small, FilterKind::Ukf, double>();
template Run
emrysRun<Ranging::Middle, FilterKind::Ukf, double>();
template Run
emrysRun<Ranging::Large, FilterKind::Ukf, double>();

template Run
mherbRun<Ranging::Small, FilterKind::Ukf, double>();
template Run
mherbRun<Ranging::Middle, FilterKind::Ukf, double>();
template Run
mherbRun<Ranging::Large, FilterKind::Ukf, double>();

}  // namespace Ranging::Mherb
