// methods::dividedDifference() of Models/Methods.h and Models/Transform.h, the divided-difference transforms DD1 and
// DD2 of Nørgaard, Poulsen and Ravn ([divided-difference-methods]): over the Cholesky factor S of the input's
// covariance the transform's mean, covariance, and cross-covariance are the report's equations, (25), (27), and (29)
// for DD1 and (32), (41), and (43) for DD2, computed here in plain Eigen from the function at x +- h s_p, for a
// quadratic and for a function that is neither polynomial nor generic in its scalar, at the default h^2 = 3 and at
// another; on a quadratic DD1's covariance is J P J^T and DD2's mean is the exact one; and the second differences of
// an input marked by withSecondDifferences() are 1/2 (f+ + f-) - f0. The refusals are cases in compile_errors.cpp; the
// forms and the particle filters are in Filters/divided_difference_forms.cpp and
// Filters/divided_difference_particles.cpp.

#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <cmath>

namespace methods = Emrys::methods;

using Emrys::GaussianParams;
using Emrys::Linear;

namespace
{

using Three = Linear<3>;

[[nodiscard]] GaussianParams<Three>
makeInput()
{
    auto a = Eigen::Matrix3d{};
    a << 1.0, 0.0, 0.0, 0.6, 0.8, 0.0, -0.3, 0.5, 0.7;
    return {Eigen::Vector3d{1.0, -0.5, 2.0}, (a * a.transpose()).eval()};
}

[[nodiscard]] Eigen::Matrix3d
curvature(int k)
{
    auto a = Eigen::Matrix3d{};
    if (k == 0)
    {
        a << 2.0, 0.5, -1.0, 0.5, 1.0, 0.0, -1.0, 0.0, 3.0;
    }
    else
    {
        a << -1.0, 0.0, 0.25, 0.0, 4.0, 1.5, 0.25, 1.5, 0.5;
    }
    return a;
}

[[nodiscard]] Eigen::Matrix<double, 2, 3>
linearPart()
{
    auto b = Eigen::Matrix<double, 2, 3>{};
    b << 1.0, 0.0, -2.0, 0.0, 3.0, 0.0;
    return b;
}

// 1/2 x^T A_k x + b_k^T x, at a point of doubles: a divided difference needs no derivative.
auto const quadratic = [](Eigen::Vector3d const & x) {
    Eigen::Vector2d const linear = linearPart() * x;
    return Eigen::Vector2d{0.5 * x.dot(curvature(0) * x) + linear(0), 0.5 * x.dot(curvature(1) * x) + linear(1)};
};

// Neither a polynomial nor generic in its scalar.
auto const curved = [](Eigen::Vector3d const & x) {
    return Eigen::Vector2d{std::sin(x(0)) * std::exp(0.2 * x(1)), x(2) / (1.0 + x(0) * x(0))};
};

struct Expected
{
    Eigen::Vector2d mean;
    Eigen::Matrix2d covariance;
    Eigen::Matrix<double, 3, 2> cross;
    Eigen::Matrix<double, 2, 3> second;
};

// The report's DD1 and DD2 over the columns s_p of the Cholesky factor S of p with the squared interval h2
// (Nørgaard, Poulsen and Ravn, IMM-REP-1998-15, 2004): the mean (25), f(x), or (32), (h^2 - n)/h^2 f(x) + 1/(2h^2)
// sum (f+ + f-); the covariance (27), 1/(4h^2) sum (f+ - f-)(f+ - f-)^T, plus for DD2 the term of (41),
// (h^2 - 1)/(4h^4) sum (f+ + f- - 2 f)(f+ + f- - 2 f)^T; and the cross-covariance (29) and (43), 1/(2h) sum
// s_p (f+ - f-)^T.
template <typename F>
[[nodiscard]] Expected
dividedDifference(F const & f, Eigen::Vector3d const & mu, Eigen::Matrix3d const & p, int order, double h2)
{
    Eigen::Matrix3d const s = p.llt().matrixL();
    double const h = std::sqrt(h2);
    double const n = 3.0;
    Eigen::Vector2d const center = f(mu);
    Expected e{};
    Eigen::Vector2d sum = Eigen::Vector2d::Zero();
    e.covariance.setZero();
    e.cross.setZero();
    for (int j = 0; j < 3; ++j)
    {
        Eigen::Vector2d const plus = f((mu + h * s.col(j)).eval());
        Eigen::Vector2d const minus = f((mu - h * s.col(j)).eval());
        sum += plus + minus;
        e.covariance += (plus - minus) * (plus - minus).transpose() / (4.0 * h2);
        if (order == 2)
        {
            Eigen::Vector2d const curvatureTerm = plus + minus - 2.0 * center;
            e.covariance += (h2 - 1.0) / (4.0 * h2 * h2) * curvatureTerm * curvatureTerm.transpose();
        }
        e.cross += s.col(j) * (plus - minus).transpose() / (2.0 * h);
        e.second.col(j) = 0.5 * (plus + minus) - center;
    }
    e.mean = order == 1 ? center : Eigen::Vector2d{(h2 - n) / h2 * center + sum / (2.0 * h2)};
    return e;
}

template <typename Output>
void
expectMoments(Output const & output, Expected const & expected, double tolerance)
{
    Eigen::Matrix2d const covariance = output.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((output.mean() - expected.mean).norm(), tolerance);
    EXPECT_LT((covariance - expected.covariance).norm(), tolerance);
}

template <typename Method, typename F>
void
expectTheReport(Method const & method, F const & f, int order, double h2)
{
    auto const x = makeInput();
    Eigen::Matrix3d const p = x.covarianceLower().selfadjointView<Eigen::Lower>();
    auto const expected = dividedDifference(f, x.mean(), p, order, h2);
    expectMoments(Emrys::transform(method, f, x), expected, 1e-12);
    auto const crossed = Emrys::transform(method, f, Emrys::withCross(x));
    expectMoments(crossed.output(), expected, 1e-12);
    EXPECT_LT((crossed.crossCovariance() - expected.cross).norm(), 1e-12);
}

}  // namespace

// DD1 and DD2 are the report's equations, at the default h^2 = 3 and at h^2 = 2, on the quadratic and on a function
// that is neither polynomial nor generic.
TEST(DividedDifference, TheTransformIsTheReportsEquations)
{
    expectTheReport(methods::dividedDifference<1>(), quadratic, 1, 3.0);
    expectTheReport(methods::dividedDifference<2>(), quadratic, 2, 3.0);
    expectTheReport(methods::dividedDifference<1>(), curved, 1, 3.0);
    expectTheReport(methods::dividedDifference<2>(), curved, 2, 3.0);
    expectTheReport(methods::dividedDifference<1, 2.0>(), curved, 1, 2.0);
    expectTheReport(methods::dividedDifference<2, 2.0>(), curved, 2, 2.0);
}

// On a quadratic the central differences are the Jacobian at the mean, so DD1's covariance is J P J^T, and DD2's mean
// is the exact mean, f(mu) + 1/2 tr(A_k P), whatever the interval.
TEST(DividedDifference, OnAQuadraticTheDifferencesAreExact)
{
    auto const x = makeInput();
    Eigen::Matrix3d const p = x.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::Matrix<double, 2, 3> jacobian;
    Eigen::Vector2d mean = quadratic(x.mean());
    for (int k = 0; k < 2; ++k)
    {
        jacobian.row(k) = (curvature(k) * x.mean()).transpose() + linearPart().row(k);
        mean(k) += 0.5 * (curvature(k) * p).trace();
    }
    auto const first = Emrys::transform(methods::dividedDifference<1>(), quadratic, x);
    Eigen::Matrix2d const covariance = first.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((first.mean() - quadratic(x.mean())).norm(), 1e-12);
    EXPECT_LT((covariance - jacobian * p * jacobian.transpose()).norm(), 1e-11);
    EXPECT_LT((Emrys::transform(methods::dividedDifference<2>(), quadratic, x).mean() - mean).norm(), 1e-12);
    EXPECT_LT((Emrys::transform(methods::dividedDifference<2, 5.0>(), quadratic, x).mean() - mean).norm(), 1e-12);
}

// An input marked by withSecondDifferences() keeps 1/2 (f+ + f-) - f0 along each column of h S.
TEST(DividedDifference, TheSecondDifferencesAreAtThePoints)
{
    auto const x = makeInput();
    Eigen::Matrix3d const p = x.covarianceLower().selfadjointView<Eigen::Lower>();
    auto const expected = dividedDifference(curved, x.mean(), p, 2, 3.0);
    auto const y = Emrys::transform(methods::dividedDifference<2>(), curved, Emrys::withSecondDifferences(x));
    EXPECT_LT((y.secondDifferences() - expected.second).norm(), 1e-12);
    expectMoments(y.output(), expected, 1e-12);
}
