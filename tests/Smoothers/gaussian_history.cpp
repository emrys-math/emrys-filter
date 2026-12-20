// A GaussianHistory ([smoothing]; Smoothers/GaussianHistory.h) matches plain-Eigen smoothing on each axis, tolerates
// a semidefinite propagation, has nothing to smooth when empty, and refuses a lag of zero.

#include "Smoothers/smoothing_problem.h"

using namespace EmrysTest::Smoothing;

namespace
{

template <typename Space_, typename Scalar_>
struct HistoryAxis
{
    using Space = Space_;
    using Scalar = Scalar_;
};

template <typename Axis>
class GaussianHistoryAxes : public ::testing::Test
{};

// Each axis once: a fixed size in float, and a run-time size with a bound in double (#139).
using HistoryAxes = ::testing::Types<HistoryAxis<Linear<3>, float>, HistoryAxis<Linear<Eigen::Dynamic, 4>, double>>;
TYPED_TEST_SUITE(GaussianHistoryAxes, HistoryAxes);

}  // namespace

// The history and the backward step on a fixed, a dynamic, and a bounded linear space, and in float:
// each space's smoothed Gaussians match the plain recursion.
TYPED_TEST(GaussianHistoryAxes, MatchPlainEigenSmoothing)
{
    using Scalar = typename TypeParam::Scalar;
    using Matrix = typename PlainChain<Scalar>::Matrix;
    using Vector = typename PlainChain<Scalar>::Vector;
    Matrix F = Matrix::Identity(3, 3);
    F(0, 1) = Scalar(0.5);
    F(1, 2) = Scalar(0.25);
    Matrix const Q = Scalar(0.05) * Matrix::Identity(3, 3);
    Matrix const Rn = Scalar(0.2) * Matrix::Identity(3, 3);
    Vector const m0 = Vector::LinSpaced(3, Scalar(-1), Scalar(1));
    Matrix const P0 = Scalar(2) * Matrix::Identity(3, 3);
    expectGaussianHistoryMatchesPlainSmoother<typename TypeParam::Space, Scalar>(
        F,
        Q,
        Rn,
        m0,
        P0,
        std::is_same_v<Scalar, float> ? Scalar(2e-3) : Scalar(1e-11)
    );
}

// A propagation whose covariance is singular: the second coordinate has no prior variance and no process
// noise, so the propagated covariance is diag(p, 0). The history's gain, from an LDLT that leaves the zero
// pivot out, is the pseudo-inverse's answer here, and the smoothed Gaussians are finite and match the
// plain recursion with the pseudo-inverse; the second coordinate keeps its prior mean and no variance.
TEST(Smoothing, GaussianSmootherToleratesASemidefinitePropagation)
{
    using Matrix = PlainChain<double>::Matrix;
    Matrix F = Matrix::Identity(2, 2);
    F(0, 1) = 0.5;
    Matrix Q = Matrix::Zero(2, 2);
    Q(0, 0) = 0.1;
    Matrix P0 = Matrix::Zero(2, 2);
    P0(0, 0) = 1.0;
    Matrix const Rn = Matrix::Identity(2, 2);
    expectGaussianHistoryMatchesPlainSmoother<Linear<2>, double>(F, Q, Rn, Eigen::Vector2d{0.5, 2.0}, P0, 1e-11);
}

// A Gaussian history with no steps has nothing to smooth.
TEST(Smoothing, AnEmptyGaussianHistoryHasNothingToSmooth)
{
    auto history = GaussianHistory<State>{};
    history.smooth(makeInitial());
    EXPECT_TRUE(history.empty());
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// A fixed-lag history keeps at least one step, so a lag of zero is refused.
TEST(SmoothingDeathTest, AGaussianHistoryRefusesALagOfZero)
{
    EXPECT_DEATH(GaussianHistory<State>{Lag{0}}, "keeps at least one step");
}
#endif
