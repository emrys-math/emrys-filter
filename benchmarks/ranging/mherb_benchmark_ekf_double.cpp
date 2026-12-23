// The cases of the ranging benchmark against mherb/kalman for the extended Kalman filter in double:
// its timing rows at each size, and both libraries' runs for the tables
// of distances. mherb_benchmark.h says why each kind in each scalar has a translation unit of
// its own.

#include "mherb_benchmark_cases.h"

namespace Ranging::Mherb
{

template bool
benchmarkCase<Ranging::Small, FilterKind::Ekf, double>(Benchmark::Options const &);
template bool
benchmarkCase<Ranging::Middle, FilterKind::Ekf, double>(Benchmark::Options const &);
template bool
benchmarkCase<Ranging::Large, FilterKind::Ekf, double>(Benchmark::Options const &);

template Run
emrysRun<Ranging::Small, FilterKind::Ekf, double>();
template Run
emrysRun<Ranging::Middle, FilterKind::Ekf, double>();
template Run
emrysRun<Ranging::Large, FilterKind::Ekf, double>();

template Run
mherbRun<Ranging::Small, FilterKind::Ekf, double>();
template Run
mherbRun<Ranging::Middle, FilterKind::Ekf, double>();
template Run
mherbRun<Ranging::Large, FilterKind::Ekf, double>();

}  // namespace Ranging::Mherb
