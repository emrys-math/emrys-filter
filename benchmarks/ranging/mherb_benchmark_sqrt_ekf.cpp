// The cases of the ranging benchmark against mherb/kalman for the square-root extended Kalman
// filter: its timing rows at each dimension and anchor count, in double and in float.
// mherb_benchmark.h says why each kind has a translation unit of its own.

#include "mherb_benchmark_cases.h"

namespace Ranging::Mherb
{

template bool
benchmarkKind<2, 4, FilterKind::SqrtEkf>(Benchmark::Options const &);
template bool
benchmarkKind<2, 8, FilterKind::SqrtEkf>(Benchmark::Options const &);
template bool
benchmarkKind<2, 16, FilterKind::SqrtEkf>(Benchmark::Options const &);
template bool
benchmarkKind<3, 6, FilterKind::SqrtEkf>(Benchmark::Options const &);
template bool
benchmarkKind<3, 12, FilterKind::SqrtEkf>(Benchmark::Options const &);
template bool
benchmarkKind<3, 24, FilterKind::SqrtEkf>(Benchmark::Options const &);

}  // namespace Ranging::Mherb
