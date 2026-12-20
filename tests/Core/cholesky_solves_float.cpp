// CholeskyFactorization ([own-cholesky], [innovation-cholesky]): its solves in float and in long double; in double in
// cholesky_solves.cpp.

#include <EmrysFilter/Core/Cholesky.h>

#include <gtest/gtest.h>

#include "Core/cholesky_problem.h"
#include "Core/cholesky_solves_problem.h"

using namespace EmrysTest::CholeskySolves;

// The solves through a factorization made here agree with Eigen's in float, with one right-hand side, a few, a number
// that is not a multiple of a packet, and more of them than the size, and in long double.
TEST(Cholesky, SolvesThroughTheFactorizationInFloatAndLongDouble)
{
    expectSolves<4, 3, float>();
    expectSolves<4, 4, float>();
    expectSolves<6, 6, float>();
    expectSolves<8, 3, float>();
    expectSolves<5, 9, float>();
    expectSolves<4, 6, long double>();
}
