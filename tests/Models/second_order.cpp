// methods::secondOrder() of Models/Methods.h and Models/Transform.h, the second-order extended Kalman filter
// ([second-order-methods]): on a quadratic of a Gaussian its transform's mean and covariance are the closed form,
// E[q_k] = q_k(mu) + 1/2 tr(A_k P) and Cov(q_k, q_l) = g_k^T P g_l + 1/2 tr(A_k P A_l P), whose mean is also the
// unscented transform's, and its cross-covariance is P J^T, by every source of the Hessians: automatic differentiation,
// a function that writes them, finite differences, and the differences at the sigma points. A Kalman update by a
// measurement quadratic in the position is the closed-form update with the innovation covariance H P H^T + Omega + R,
// and a propagation through a process model quadratic in the velocity adds Omega and the mean's shift to Linearized's,
// by automatic differentiation and from a process model given writesHessians(). The refusals are cases in
// compile_errors.cpp; the forms and the particle filters are in Filters/second_order_forms.cpp and
// Filters/second_order_particles.cpp.

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include "Models/second_order_problem.h"

using namespace EmrysTest::SecondOrderProblem;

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

// 1/2 x^T A_k x + b_k^T x, generic in its scalar.
auto const quadratic = []<typename T>(auto const & x) {
    Eigen::Matrix<T, 3, 3> const a0 = curvature(0).cast<T>();
    Eigen::Matrix<T, 3, 3> const a1 = curvature(1).cast<T>();
    Eigen::Matrix<T, 2, 1> const linear = linearPart().cast<T>() * x;
    return Eigen::Matrix<T, 2, 1>{T(0.5) * x.dot(a0 * x) + linear(0), T(0.5) * x.dot(a1 * x) + linear(1)};
};

// The quadratic at a point, written with its Jacobian and Hessians.
auto const writtenQuadratic = [](auto const &, auto const &, auto const & x, auto & y) {
    Eigen::Vector3d const v = x;
    Eigen::Vector2d const linear = linearPart() * v;
    Emrys::value(y) =
        Eigen::Vector2d{0.5 * v.dot(curvature(0) * v) + linear(0), 0.5 * v.dot(curvature(1) * v) + linear(1)};
    if (Emrys::wantsJacobians(y))
    {
        Emrys::jacobian(y).row(0) = (curvature(0) * v).transpose() + linearPart().row(0);
        Emrys::jacobian(y).row(1) = (curvature(1) * v).transpose() + linearPart().row(1);
    }
    if (Emrys::wantsHessians(y))
    {
        Emrys::hessian(y, 0) = curvature(0);
        Emrys::hessian(y, 1) = curvature(1);
    }
};

// The quadratic's mean, covariance, and Jacobian under N(mu, p), in closed form: with g_k = A_k mu + b_k,
// E[q_k] = q_k(mu) + 1/2 tr(A_k P), and since a Gaussian's third central moments vanish and its fourth are
// E[e_i e_j e_k e_l] = P_ij P_kl + P_ik P_jl + P_il P_jk, Cov(q_k, q_l) = g_k^T P g_l + 1/2 tr(A_k P A_l P).
struct Moments
{
    Eigen::Vector2d mean;
    Eigen::Matrix2d covariance;
    Eigen::Matrix<double, 2, 3> jacobian;
};

[[nodiscard]] Moments
quadraticMoments(Eigen::Vector3d const & mu, Eigen::Matrix3d const & p)
{
    Moments m;
    Eigen::Vector2d const value = quadratic.operator()<double>(mu);
    for (int k = 0; k < 2; ++k)
    {
        m.jacobian.row(k) = (curvature(k) * mu).transpose() + linearPart().row(k);
        m.mean(k) = value(k) + 0.5 * (curvature(k) * p).trace();
    }
    for (int k = 0; k < 2; ++k)
    {
        for (int l = 0; l < 2; ++l)
        {
            m.covariance(k, l) = m.jacobian.row(k) * p * m.jacobian.row(l).transpose()
                               + 0.5 * (curvature(k) * p * curvature(l) * p).trace();
        }
    }
    return m;
}

template <typename Output>
void
expectMoments(Output const & output, Moments const & expected, double tolerance)
{
    Eigen::Matrix2d const covariance = output.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((output.mean() - expected.mean).norm(), tolerance);
    EXPECT_LT((covariance - expected.covariance).norm(), tolerance);
}

}  // namespace

// The transform of a quadratic is exact, mean and covariance. The unscented transform's mean is exact too, but not its
// covariance over more than one coordinate, whose mixed fourth moments its points miss; Linearized's mean is short by
// the trace terms.
TEST(SecondOrder, TheTransformOfAQuadraticIsExact)
{
    auto const x = makeInput();
    Eigen::Matrix3d const p = x.covarianceLower().selfadjointView<Eigen::Lower>();
    auto const expected = quadraticMoments(x.mean(), p);
    auto const y = Emrys::transform(methods::secondOrder(), quadratic, x);
    expectMoments(y, expected, 1e-12);
    EXPECT_LT((Emrys::transform(methods::unscented(), quadratic, x).mean() - expected.mean).norm(), 1e-10);
    auto const linearized = Emrys::transform(methods::linearized(), quadratic, x);
    EXPECT_GT((linearized.mean() - expected.mean).norm(), 1.0);
}

// Each source of the Hessians gives the exact moments: a function that writes them exactly, the differences at the
// sigma points to rounding, since they are exact on a quadratic, and finite differences to their truncation.
TEST(SecondOrder, EverySourceOfTheHessiansGivesTheMoments)
{
    auto const x = makeInput();
    Eigen::Matrix3d const p = x.covarianceLower().selfadjointView<Eigen::Lower>();
    auto const expected = quadraticMoments(x.mean(), p);
    auto const model =
        Emrys::measurementModel(writtenQuadratic, Emrys::writesHessians(), Emrys::outputSpace(Linear<2>{}));
    expectMoments(Emrys::transform(methods::secondOrder(), model, x), expected, 1e-12);
    expectMoments(Emrys::transform(methods::secondOrder(Emrys::sigmaPointDifferences()), quadratic, x), expected, 1e-9);
    expectMoments(Emrys::transform(methods::secondOrder(Emrys::finiteDifferences()), quadratic, x), expected, 1e-5);
    // A function that is not generic in its scalar is differenced when asked.
    auto const plain = [](Eigen::Vector3d const & v) {
        return quadratic.operator()<double>(v);
    };
    expectMoments(Emrys::transform(methods::secondOrder(Emrys::finiteDifferences()), plain, x), expected, 1e-5);
}

// With the input marked, the cross-covariance is P J^T, as Linearized's is, the part the input explains is J P J^T,
// and the part no input explains is Omega.
TEST(SecondOrder, TheCrossCovarianceIsTheJacobians)
{
    auto const x = makeInput();
    Eigen::Matrix3d const p = x.covarianceLower().selfadjointView<Eigen::Lower>();
    auto const expected = quadraticMoments(x.mean(), p);
    auto const y = Emrys::transform(methods::secondOrder(), quadratic, Emrys::withCross(x));
    Eigen::Matrix2d const explained = expected.jacobian * p * expected.jacobian.transpose();
    EXPECT_LT((y.crossCovariance() - p * expected.jacobian.transpose()).norm(), 1e-12);
    EXPECT_LT((y.explainedCovariance() - explained).norm(), 1e-12);
    EXPECT_LT((y.unexplainedCovariance() - (expected.covariance - explained)).norm(), 1e-12);
    expectMoments(y.output(), expected, 1e-12);
}

// A Kalman update by a measurement quadratic in the position is the closed-form update: the predicted measurement is
// the second-order mean, the innovation covariance H P H^T + Omega + R, and the gain P H^T S^-1, so the log-likelihood
// is that of the innovation under S.
TEST(SecondOrder, AKalmanUpdateIsTheClosedForm)
{
    auto const prior = makeInitial();
    Matrix4 const p = prior.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::Vector2d const z{3.0, -1.0};
    auto const expected = quadraticFixUpdate(prior.mean(), p, z);
    auto const check = [&](auto const & model) {
        auto filter = Emrys::KalmanFilter{makeModel(), prior};
        auto const updated = filter.update(observe(methods::secondOrder(), model, z));
        ASSERT_TRUE(updated);
        Matrix4 const posterior = filter.state().covarianceLower().template selfadjointView<Eigen::Lower>();
        EXPECT_LT((filter.state().mean() - expected.mean).norm(), 1e-12);
        EXPECT_LT((posterior - expected.covariance).norm(), 1e-12);
        EXPECT_NEAR(updated->logLikelihood(), expected.logLikelihood, 1e-12);
    };
    check(quadraticFixModel());
    check(writtenQuadraticFixModel());
}

// A propagation through a process model quadratic in the velocity is Linearized's with the mean moved by
// 1/2 tr(H_k P) and Omega added to the covariance, whether the Hessians are differentiated or written.
TEST(SecondOrder, APropagationAddsTheSecondOrderTerms)
{
    auto const prior = makeInitial();
    Matrix4 const p = prior.covarianceLower().selfadjointView<Eigen::Lower>();
    auto const linearized = Emrys::propagate(methods::linearized(), prior, quadraticDrift(), timeStep);
    auto const terms = driftTerms(p, timeStep);
    Matrix4 const expected = Matrix4{linearized.covarianceLower().selfadjointView<Eigen::Lower>()} + terms.omega;
    auto const check = [&](auto const & propagated) {
        Matrix4 const covariance = propagated.covarianceLower().template selfadjointView<Eigen::Lower>();
        EXPECT_LT((propagated.mean() - (linearized.mean() + terms.shift)).norm(), 1e-12);
        EXPECT_LT((covariance - expected).norm(), 1e-12);
    };
    check(Emrys::propagate(methods::secondOrder(), prior, quadraticDrift(), timeStep));
    check(Emrys::propagate(methods::secondOrder(), prior, writtenQuadraticDrift(), timeStep));
}
