#pragma once

// The problem shared by the tests of methods::secondOrder() (tests/Models/second_order.cpp,
// tests/Filters/second_order_forms.cpp, and second_order_particles.cpp; decisions.md [second-order-methods]), on the
// constant-velocity state of Filters/form_filters.h: a fix quadratic in the position, with its Kalman update in
// closed form, and a process model quadratic in the velocity, differentiated or writing its Hessians, with the terms
// the second-order method adds to Linearized's propagation in closed form.

#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include "Filters/form_filters.h"

#include <cmath>
#include <numbers>

namespace EmrysTest::SecondOrderProblem
{

using namespace EmrysTest::FormFilters;

// The curvature A_k and the linear part b_k of the fix z_k = 1/2 p^T A_k p + b_k^T p + v_k of the position p.
inline Eigen::Matrix2d
positionCurvature(int k)
{
    return k == 0 ? Eigen::Matrix2d{{0.4, 0.1}, {0.1, -0.2}} : Eigen::Matrix2d{{-0.3, 0.05}, {0.05, 0.5}};
}

inline Eigen::Matrix2d
positionLinear()
{
    return Eigen::Matrix2d{{1.0, 0.5}, {-0.5, 2.0}};
}

// The fix quadratic in the position, with the additive noise fixNoise.
inline auto
quadraticFixModel()
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            Eigen::Matrix<T, 2, 1> const p = block<Position>(inSpace, x);
            Eigen::Matrix<T, 2, 1> const linear = positionLinear().cast<T>() * p;
            return Eigen::Matrix<T, 2, 1>{
                T(0.5) * p.dot(positionCurvature(0).cast<T>() * p) + linear(0),
                T(0.5) * p.dot(positionCurvature(1).cast<T>() * p) + linear(1)
            };
        },
        reads(path<Position>),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), fixNoise})
    );
}

// quadraticFixModel() with its Jacobian and Hessians written, writesHessians().
inline auto
writtenQuadraticFixModel()
{
    return measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            Eigen::Vector2d const p = block<Position>(inSpace, x);
            Eigen::Vector2d const linear = positionLinear() * p;
            Emrys::value(y) = Eigen::Vector2d{
                0.5 * p.dot(positionCurvature(0) * p) + linear(0),
                0.5 * p.dot(positionCurvature(1) * p) + linear(1)
            };
            if (Emrys::wantsJacobians(y))
            {
                Emrys::jacobian(y).row(0) = (positionCurvature(0) * p).transpose() + positionLinear().row(0);
                Emrys::jacobian(y).row(1) = (positionCurvature(1) * p).transpose() + positionLinear().row(1);
            }
            if (Emrys::wantsHessians(y))
            {
                Emrys::hessian(y, 0) = positionCurvature(0);
                Emrys::hessian(y, 1) = positionCurvature(1);
            }
        },
        Emrys::writesHessians(),
        reads(path<Position>),
        outputSpace(Linear<2>{}),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), fixNoise})
    );
}

struct Posterior
{
    Vector4 mean;
    Matrix4 covariance;
    double logLikelihood = 0;
};

// The Kalman update of N(mu, p) by the quadratic fix z, in closed form: the predicted fix is
// z(mu_p) + 1/2 tr(A_k P_pp), its Jacobian H = [A_k mu_p + b_k, 0], and the innovation covariance
// H P H^T + Omega + R with Omega_kl = 1/2 tr(A_k P_pp A_l P_pp).
inline Posterior
quadraticFixUpdate(Vector4 const & mu, Matrix4 const & p, Eigen::Vector2d const & z)
{
    Eigen::Vector2d const position = mu.head<2>();
    Eigen::Matrix2d const ppp = p.topLeftCorner<2, 2>();
    Eigen::Vector2d predicted;
    Eigen::Matrix<double, 2, 4> h = Eigen::Matrix<double, 2, 4>::Zero();
    Eigen::Matrix2d omega;
    for (int k = 0; k < 2; ++k)
    {
        predicted(k) = 0.5 * position.dot(positionCurvature(k) * position) + positionLinear().row(k).dot(position)
                     + 0.5 * (positionCurvature(k) * ppp).trace();
        h.block<1, 2>(k, 0) = (positionCurvature(k) * position).transpose() + positionLinear().row(k);
        for (int l = 0; l < 2; ++l)
        {
            omega(k, l) = 0.5 * (positionCurvature(k) * ppp * positionCurvature(l) * ppp).trace();
        }
    }
    Eigen::Matrix2d const s = h * p * h.transpose() + omega + fixNoise;
    Eigen::Matrix<double, 4, 2> const gain = p * h.transpose() * s.inverse();
    Eigen::Vector2d const innovation = z - predicted;
    Posterior posterior;
    posterior.mean = mu + gain * innovation;
    posterior.covariance = p - gain * s * gain.transpose();
    posterior.logLikelihood = -0.5 * innovation.dot(s.inverse() * innovation) - 0.5 * std::log(s.determinant())
                            - std::log(2 * std::numbers::pi);
    return posterior;
}

// The curvature C_k of the velocity's drift, v' = v + dt q(v) with q_k(v) = 1/2 v^T C_k v.
inline Eigen::Matrix2d
velocityCurvature(int k)
{
    return k == 0 ? Eigen::Matrix2d{{0.2, 0.05}, {0.05, -0.1}} : Eigen::Matrix2d{{-0.15, 0.0}, {0.0, 0.25}};
}

// p' = p + dt v and v' = v + dt q(v), with the constant-velocity model's noise on the velocity.
inline auto
quadraticDrift()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            Eigen::Matrix<T, 2, 1> const p = block<Position>(inSpace, x);
            Eigen::Matrix<T, 2, 1> const v = block<Velocity>(inSpace, x);
            auto y = Emrys::zeros<T>(outSpace);
            block<Position>(outSpace, y) = p + T(dt) * v;
            block<Velocity>(outSpace, y) = v
                                         + T(dt)
                                               * Eigen::Matrix<T, 2, 1>{
                                                   T(0.5) * v.dot(velocityCurvature(0).cast<T>() * v),
                                                   T(0.5) * v.dot(velocityCurvature(1).cast<T>() * v)
                                               };
            return y;
        },
        reads(path<Position>, path<Velocity>),
        Emrys::writes(path<Position>, path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(accelDensity))
    );
}

// quadraticDrift() with its Jacobian and Hessians written, writesHessians().
inline auto
writtenQuadraticDrift()
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const &, auto const & x, double dt, auto & y) {
            Eigen::Vector2d const p = block<Position>(inSpace, x);
            Eigen::Vector2d const v = block<Velocity>(inSpace, x);
            Vector4 value;
            value << p + dt * v,
                v + dt * Eigen::Vector2d{0.5 * v.dot(velocityCurvature(0) * v), 0.5 * v.dot(velocityCurvature(1) * v)};
            Emrys::value(y) = value;
            if (Emrys::wantsJacobians(y))
            {
                Matrix4 jacobian = Matrix4::Identity();
                jacobian.topRightCorner<2, 2>() = dt * Eigen::Matrix2d::Identity();
                jacobian.block<1, 2>(2, 2) += dt * (velocityCurvature(0) * v).transpose();
                jacobian.block<1, 2>(3, 2) += dt * (velocityCurvature(1) * v).transpose();
                Emrys::jacobian(y) = jacobian;
            }
            if (Emrys::wantsHessians(y))
            {
                for (int k = 0; k < 4; ++k)
                {
                    auto h = Emrys::hessian(y, k);
                    h.setZero();
                    if (k >= 2)
                    {
                        h.template bottomRightCorner<2, 2>() = dt * velocityCurvature(k - 2);
                    }
                }
            }
        },
        Emrys::writesHessians(),
        reads(path<Position>, path<Velocity>),
        Emrys::writes(path<Position>, path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(accelDensity))
    );
}

struct DriftTerms
{
    Vector4 shift;
    Matrix4 omega;
};

// What the second-order method adds to Linearized's propagation through quadraticDrift() over dt from a covariance
// p: the Hessian of v'_k is dt C_k over the velocity, so the mean moves by 1/2 dt tr(C_k P_vv) and the covariance
// gains Omega_kl = 1/2 dt^2 tr(C_k P_vv C_l P_vv), both in the velocity's rows.
inline DriftTerms
driftTerms(Matrix4 const & p, double dt)
{
    Eigen::Matrix2d const pvv = p.bottomRightCorner<2, 2>();
    DriftTerms terms{Vector4::Zero(), Matrix4::Zero()};
    for (int k = 0; k < 2; ++k)
    {
        terms.shift(2 + k) = 0.5 * dt * (velocityCurvature(k) * pvv).trace();
        for (int l = 0; l < 2; ++l)
        {
            terms.omega(2 + k, 2 + l) =
                0.5 * dt * dt * (velocityCurvature(k) * pvv * velocityCurvature(l) * pvv).trace();
        }
    }
    return terms;
}

}  // namespace EmrysTest::SecondOrderProblem
