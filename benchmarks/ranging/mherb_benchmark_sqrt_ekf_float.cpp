// The cases of the ranging benchmark against mherb/kalman for the square-root extended Kalman filter in float:
// its timing rows at each size, and both libraries' runs for the tables
// of distances. mherb_benchmark.h says why each kind in each scalar has a translation unit of
// its own.

#include "mherb_benchmark_cases.h"

namespace Ranging::Mherb
{

template bool
benchmarkCase<Ranging::Small, FilterKind::SqrtEkf, float>(Benchmark::Options const &);
template bool
benchmarkCase<Ranging::Middle, FilterKind::SqrtEkf, float>(Benchmark::Options const &);
template bool
benchmarkCase<Ranging::Large, FilterKind::SqrtEkf, float>(Benchmark::Options const &);

template Run
emrysRun<Ranging::Small, FilterKind::SqrtEkf, float>();
template Run
emrysRun<Ranging::Middle, FilterKind::SqrtEkf, float>();
template Run
emrysRun<Ranging::Large, FilterKind::SqrtEkf, float>();

template Run
mherbRun<Ranging::Small, FilterKind::SqrtEkf, float>();
template Run
mherbRun<Ranging::Middle, FilterKind::SqrtEkf, float>();
template Run
mherbRun<Ranging::Large, FilterKind::SqrtEkf, float>();

}  // namespace Ranging::Mherb
