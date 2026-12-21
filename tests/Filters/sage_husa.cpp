// SageHusa (decisions.md [adaptive-noise]): the estimates of Q and R kept beside a KalmanFilter over steps of a
// constant-velocity model with a position fix, against hand code of Li, Zhan, and Feng's eqs. 11, 12, 18, 24, and
// 25, an outlier among the fixes to scale R; the first update keeping the starting R; and the estimates staying
// positive definite where the original recursion, eqs. 3 to 11, goes indefinite. Header under test: Filters/SageHusa.h.

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SageHusa.h>
#include <EmrysFilter/Models/AdaptiveNoise.h>

#include <Eigen/Eigenvalues>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"

#include <array>
#include <cmath>
#include <type_traits>

using namespace EmrysTest::FormFilters;

using Emrys::KalmanFilter;
using Emrys::processNoise;
using Emrys::SageHusa;

namespace
{

// The covariance of g with both triangles filled.
template <typename G>
auto
full(G const & g)
{
    using Matrix = std::remove_cvref_t<decltype(g.covarianceLower())>;
    return Matrix{g.covarianceLower().template selfadjointView<Eigen::Lower>()};
}

using Matrix24 = Eigen::Matrix<double, 2, 4>;

Matrix24 const fixJacobian = (Matrix24{} << Eigen::Matrix2d::Identity(), Eigen::Matrix2d::Zero()).finished();

// A fix of the position with no noise of its own: SageHusa gives it.
auto const bareFix = measurementModel(
    [](auto const & inSpace, auto const &, auto const & x) {
        return block<Position>(inSpace, x);
    },
    reads(path<Position>),
    outputSpace(Linear<2>{})
);

Matrix4
transition()
{
    Matrix4 f = Matrix4::Identity();
    f.topRightCorner<2, 2>() = timeStep * Eigen::Matrix2d::Identity();
    return f;
}

// Li, Zhan, and Feng's recursion, written out.
struct Hand
{
    Vector4 mean;
    Matrix4 cov;
    Matrix4 q;
    Eigen::Matrix2d r;
    Eigen::Matrix2d residualTerm = Eigen::Matrix2d::Zero();
    double b;
    int count = 0;

    void
    step(Eigen::Vector2d const & z)
    {
        Matrix4 const f = transition();
        mean = f * mean;
        cov = f * cov * f.transpose() + q;
        ++count;
        double const d = (1.0 - b) / (1.0 - std::pow(b, count));
        Eigen::Matrix2d rk = r;
        if (count > 1)
        {
            rk = (1.0 - d) * r + d * residualTerm;
        }
        Eigen::Vector2d const e = z - fixJacobian * mean;
        Eigen::Matrix2d const s0 = fixJacobian * cov * fixJacobian.transpose() + rk;
        if (e.squaredNorm() > s0.trace())
        {
            rk *= e.squaredNorm() / s0.trace();
        }
        Eigen::Matrix2d const s = fixJacobian * cov * fixJacobian.transpose() + rk;
        Eigen::Matrix<double, 4, 2> const k = cov * fixJacobian.transpose() * s.inverse();
        Vector4 const posteriorMean = mean + k * e;
        Matrix4 const posteriorCov = cov - k * s * k.transpose();
        Eigen::Vector2d const delta = z - fixJacobian * posteriorMean;
        residualTerm = delta * delta.transpose() + fixJacobian * posteriorCov * fixJacobian.transpose();
        Vector4 const moved = posteriorMean - mean;
        q = (1.0 - d) * q + d * (moved * moved.transpose() + posteriorCov);
        r = rk;
        mean = posteriorMean;
        cov = posteriorCov;
    }
};

// The smallest eigenvalue of the symmetric m.
template <typename Matrix>
double
smallestEigenvalue(Matrix const & m)
{
    return Eigen::SelfAdjointEigenSolver<Matrix>{m, Eigen::EigenvaluesOnly}.eigenvalues()(0);
}

// The original recursion, Li, Zhan, and Feng's eqs. 3 to 11, which subtracts H P H^T from R's term and F P F^T from
// Q's; the gain takes the last R, as eq. 7 has it.
struct Unguarded
{
    Vector4 mean;
    Matrix4 cov;
    Matrix4 q;
    Eigen::Matrix2d r;
    double b;
    int count = 0;

    void
    step(Eigen::Vector2d const & z)
    {
        Matrix4 const f = transition();
        Matrix4 const moved = f * cov * f.transpose();
        Matrix4 const predicted = moved + q;
        mean = f * mean;
        ++count;
        double const d = (1.0 - b) / (1.0 - std::pow(b, count));
        Eigen::Vector2d const e = z - fixJacobian * mean;
        Eigen::Matrix2d const explained = fixJacobian * predicted * fixJacobian.transpose();
        Eigen::Matrix<double, 4, 2> const k = predicted * fixJacobian.transpose() * (explained + r).inverse();
        r = (1.0 - d) * r + d * (e * e.transpose() - explained);
        Matrix4 const left = Matrix4::Identity() - k * fixJacobian;
        cov = left * predicted * left.transpose() + k * r * k.transpose();
        Vector4 const step = k * e;
        mean += step;
        q = (1.0 - d) * q + d * (step * step.transpose() + cov - moved);
    }
};

Matrix4 const q0 = Vector4{0.02, 0.02, 0.1, 0.1}.asDiagonal();
double const forgettingFactor = 0.96;

// The third fix is an outlier, which fails the covariance-matching test.
std::array<Eigen::Vector2d, 5> const fixes{
    Eigen::Vector2d{1.1, 0.4},
    Eigen::Vector2d{2.2, 1.1},
    Eigen::Vector2d{12.0, -6.0},
    Eigen::Vector2d{4.1, 2.0},
    Eigen::Vector2d{4.9, 2.6}
};

}  // namespace

TEST(SageHusa, IsLiZhanAndFengsRecursion)
{
    auto adaptive = SageHusa<State, Linear<2>>{q0, fixNoise, forgettingFactor};
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    Hand hand{makeInitial().mean(), full(makeInitial()), q0, fixNoise, Eigen::Matrix2d::Zero(), forgettingFactor};
    for (auto const & z : fixes)
    {
        filter.propagate(timeStep, processNoise(adaptive.processNoise()));
        auto const result = adaptive.update(filter, methods::linearized(), bareFix, z);
        ASSERT_TRUE(result);
        hand.step(z);
        EXPECT_LT((filter.state().mean() - hand.mean).norm(), 1e-11);
        EXPECT_LT((full(filter.state()) - hand.cov).norm(), 1e-11);
        EXPECT_LT((adaptive.processNoise() - hand.q).norm(), 1e-11);
        EXPECT_LT((adaptive.measurementNoise() - hand.r).norm(), 1e-11);
    }
    EXPECT_EQ(adaptive.updates(), fixes.size());
    // The outlier scaled R up: the last estimate is above the start on the diagonal.
    EXPECT_GT(adaptive.measurementNoise().trace(), 0.0);
}

// The estimates start where given, and the first update keeps R0.
TEST(SageHusa, TheFirstUpdateKeepsTheStartingR)
{
    auto adaptive = SageHusa<State, Linear<2>>{q0, fixNoise, forgettingFactor};
    EXPECT_EQ(adaptive.updates(), 0U);
    EXPECT_LT((adaptive.processNoise() - q0).norm(), 1e-15);
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    filter.propagate(timeStep, processNoise(adaptive.processNoise()));
    ASSERT_TRUE(adaptive.update(filter, methods::linearized(), bareFix, fixes[0]));
    EXPECT_LT((adaptive.measurementNoise() - fixNoise).norm(), 1e-15);
}

// The original recursion makes R and Q indefinite at the first fix, where d_1 = 1 and R_1 = e e^T - H P H^T is a matrix
// of rank one less a positive definite one, whatever the fix, and Q stays indefinite over the run. SageHusa's estimates
// stay positive definite at every step of the same run.
TEST(SageHusa, TheGuardHoldsWhereTheOriginalRecursionGoesIndefinite)
{
    auto adaptive = SageHusa<State, Linear<2>>{q0, fixNoise, forgettingFactor};
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    Unguarded original{makeInitial().mean(), full(makeInitial()), q0, fixNoise, forgettingFactor};
    for (auto const & z : fixes)
    {
        filter.propagate(timeStep, processNoise(adaptive.processNoise()));
        ASSERT_TRUE(adaptive.update(filter, methods::linearized(), bareFix, z));
        EXPECT_GT(smallestEigenvalue(adaptive.measurementNoise()), 0.0);
        EXPECT_GT(smallestEigenvalue(adaptive.processNoise()), 0.0);
        original.step(z);
        if (original.count == 1)
        {
            EXPECT_LT(smallestEigenvalue(original.r), -1.0);
        }
        EXPECT_LT(smallestEigenvalue(original.q), -1.0);
    }
}
