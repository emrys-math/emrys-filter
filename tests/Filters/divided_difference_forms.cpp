// The forms of the Kalman filter under methods::dividedDifference() ([divided-difference-methods], [gaussian-forms]).
// A divided difference depends on the root it spreads along, as a sigma-point method does ([sigma-point-axes]), and a
// divided difference over a function quadratic in the inputs does not for DD1: its central differences are the
// Jacobian at the mean, so DD1 is Linearized there. So, propagating through a process model quadratic in the velocity
// and updated by a fix quadratic in the position, each of the five forms under DD1 equals itself under Linearized in
// state and log-likelihood; the square-root filter, whose root is lower-triangular as the Kalman filter's Cholesky
// factor is, equals the Kalman filter under DD1 and DD2 with an update by range and bearing too, stacking S(1) and
// S(2) with the noise's root; and the U-D filter's DD2 propagation, which spreads along its own root U D^(1/2), is the
// report's equations along that root, with the noise of the Kalman filter's. The transform's equations are checked in
// Models/divided_difference.cpp.

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>

#include <gtest/gtest.h>

#include <cmath>
#include <type_traits>

#include "Filters/ud_filter.h"
#include "Models/second_order_problem.h"

using namespace EmrysTest::SecondOrderProblem;

namespace methods = Emrys::methods;

namespace
{

// Runs a filter of a form under DD1 and under Linearized from the same state, propagating through the quadratic drift
// and updating by the quadratic fix over four steps, and checks that the two agree.
template <typename First, typename Linearized>
void
expectFirstOrderIsLinearized(First first, Linearized linearized)
{
    // The Kalman filter's propagation cannot fail, and returns nothing.
    auto const propagate = [](auto & filter) {
        if constexpr (std::is_void_v<decltype(filter.propagate(timeStep))>)
        {
            filter.propagate(timeStep);
        }
        else
        {
            ASSERT_TRUE(filter.propagate(timeStep));
        }
    };
    for (int k = 1; k <= 4; ++k)
    {
        propagate(first);
        propagate(linearized);
        auto const byFirst = first.update(observe(methods::dividedDifference<1>(), quadraticFixModel(), fixAt(k)));
        auto const byLinearized = linearized.update(observe(methods::linearized(), quadraticFixModel(), fixAt(k)));
        ASSERT_TRUE(byFirst && byLinearized);
        EXPECT_NEAR(byFirst->logLikelihood(), byLinearized->logLikelihood(), 1e-9) << k;
        auto const expected = Emrys::toGaussian(linearized.state());
        ASSERT_TRUE(expected);
        expectSameState(first.state(), *expected, 1e-9);
    }
}

// The drift of quadraticDrift() at a point of doubles.
[[nodiscard]] Vector4
drift(Vector4 const & x)
{
    Eigen::Vector2d const v = x.tail<2>();
    Vector4 y;
    y << x.head<2>() + timeStep * v,
        v + timeStep * Eigen::Vector2d{0.5 * v.dot(velocityCurvature(0) * v), 0.5 * v.dot(velocityCurvature(1) * v)};
    return y;
}

struct Propagated
{
    Vector4 mean;
    Matrix4 covariance;
};

// The report's DD2 propagation of the drift without noise along the columns of a root s with h^2 = 3: the mean (107)
// and the covariance of the root (108) without the noise's columns.
[[nodiscard]] Propagated
reportDrift(Vector4 const & mu, Matrix4 const & s)
{
    double const h2 = 3.0;
    double const h = std::sqrt(h2);
    Vector4 const center = drift(mu);
    Propagated result{(h2 - 4.0) / h2 * center, Matrix4::Zero()};
    for (int j = 0; j < 4; ++j)
    {
        Vector4 const plus = drift((mu + h * s.col(j)).eval());
        Vector4 const minus = drift((mu - h * s.col(j)).eval());
        result.mean += (plus + minus) / (2.0 * h2);
        Vector4 const first = (plus - minus) / (2.0 * h);
        Vector4 const second = std::sqrt(h2 - 1.0) / (2.0 * h2) * (plus + minus - 2.0 * center);
        result.covariance += first * first.transpose() + second * second.transpose();
    }
    return result;
}

}  // namespace

// DD1 on the quadratic drift and fix is Linearized in each form.
TEST(DividedDifferenceForms, FirstOrderOnQuadraticsIsLinearizedInEachForm)
{
    auto const model = quadraticDrift();
    auto const dd1 = methods::dividedDifference<1>();
    expectFirstOrderIsLinearized(
        Emrys::KalmanFilter{model, makeInitial(), dd1},
        Emrys::KalmanFilter{model, makeInitial(), methods::linearized()}
    );
    auto const root = Emrys::toSqrt(makeInitial()).value();
    expectFirstOrderIsLinearized(
        Emrys::SqrtKalmanFilter{model, root, dd1},
        Emrys::SqrtKalmanFilter{model, root, methods::linearized()}
    );
    auto const info = Emrys::toInfo(makeInitial()).value();
    expectFirstOrderIsLinearized(
        Emrys::InfoFilter{model, info, dd1},
        Emrys::InfoFilter{model, info, methods::linearized()}
    );
    auto const rootInfo = Emrys::toSqrtInfo(makeInitial()).value();
    expectFirstOrderIsLinearized(
        Emrys::SqrtInfoFilter{model, rootInfo, dd1},
        Emrys::SqrtInfoFilter{model, rootInfo, methods::linearized()}
    );
    auto const ud = Emrys::toUd(makeInitial()).value();
    expectFirstOrderIsLinearized(
        Emrys::UdKalmanFilter{model, ud, dd1},
        Emrys::UdKalmanFilter{model, ud, methods::linearized()}
    );
}

// The square-root filter's lower-triangular root spreads the points as the Kalman filter's Cholesky factor does, a
// column's sign aside, which no divided difference reads, so the two agree under DD1 and DD2 through range and
// bearing too.
TEST(DividedDifferenceForms, TheSquareRootFilterEqualsTheKalmanFilter)
{
    auto const check = [](auto const & method) {
        auto kalman = Emrys::KalmanFilter{quadraticDrift(), makeInitial(), method};
        auto root = Emrys::SqrtKalmanFilter{quadraticDrift(), Emrys::toSqrt(makeInitial()).value(), method};
        for (int k = 1; k <= 4; ++k)
        {
            kalman.propagate(timeStep);
            ASSERT_TRUE(root.propagate(timeStep));
            expectSameState(root.state(), kalman.state(), 1e-9);
            auto const fix = observe(method, quadraticFixModel(), fixAt(k));
            auto const expectedFix = kalman.update(fix);
            auto const actualFix = root.update(fix);
            ASSERT_TRUE(expectedFix && actualFix);
            EXPECT_NEAR(actualFix->logLikelihood(), expectedFix->logLikelihood(), 1e-9) << k;
            auto const rangeBearing = makeRangeBearing(rangeBearingAt(k), method);
            auto const expectedRange = kalman.update(rangeBearing);
            auto const actualRange = root.update(rangeBearing);
            ASSERT_TRUE(expectedRange && actualRange);
            EXPECT_NEAR(actualRange->logLikelihood(), expectedRange->logLikelihood(), 1e-9) << k;
            expectSameState(root.state(), kalman.state(), 1e-9);
        }
    };
    check(methods::dividedDifference<1>());
    check(methods::dividedDifference<2>());
}

// The U-D filter's DD2 propagation spreads along its own root U D^(1/2) and stacks S(1) and S(2) with the noise's
// weighted columns: its state is the report's along that root, plus the noise, which is the Kalman filter's propagated
// covariance less the report's along the Cholesky factor.
TEST(DividedDifferenceForms, TheUdPropagationIsTheReportsAlongItsRoot)
{
    auto const dd2 = methods::dividedDifference<2>();
    auto const prior = makeInitial();
    Matrix4 const p = prior.covarianceLower().selfadjointView<Eigen::Lower>();
    auto kalman = Emrys::KalmanFilter{quadraticDrift(), prior, dd2};
    kalman.propagate(timeStep);
    Matrix4 const cholesky = p.llt().matrixL();
    Matrix4 const kalmanCovariance = kalman.state().covarianceLower().selfadjointView<Eigen::Lower>();
    Matrix4 const noise = kalmanCovariance - reportDrift(prior.mean(), cholesky).covariance;
    EXPECT_LT((kalman.state().mean() - reportDrift(prior.mean(), cholesky).mean).norm(), 1e-12);

    auto ud = Emrys::UdKalmanFilter{quadraticDrift(), Emrys::toUd(prior).value(), dd2};
    Matrix4 const upper = ud.state().covarianceRoot().value();
    auto const expected = reportDrift(prior.mean(), upper);
    ASSERT_TRUE(ud.propagate(timeStep));
    auto const gaussian = Emrys::toGaussian(ud.state());
    ASSERT_TRUE(gaussian);
    Matrix4 const covariance = gaussian->covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((gaussian->mean() - expected.mean).norm(), 1e-12);
    EXPECT_LT((covariance - (expected.covariance + noise)).norm(), 1e-11);
    EmrysTest::UdFilters::expectFactors(ud);
    // The two roots spread different points, so DD2's moments differ by the curvature.
    EXPECT_GT((covariance - kalmanCovariance).norm(), 1e-9);
}
