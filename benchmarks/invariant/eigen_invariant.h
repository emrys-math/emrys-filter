#pragma once

// The invariant filter's problem solved from scratch in plain Eigen, as a careful user would write it [benchmarks]:
// the right-invariant extended Kalman filter of Barrau and Bonnabel (2017), with a quaternion and a position for
// the mean and a 6×6 covariance over the right-invariant error, differences on the left side, in
// the world frame. Over those differences the motion's transition is the identity and a sighting's Jacobian is
// constant, so the propagation only adds the process noise, carried to the world frame by the adjoint of the new pose,
// which for noise equal on each axis needs no product of the rotation, and the update rotates each sighting's residual
// to the world frame, where its noise is the same. It takes the library's covariance update form and factorization (P -
// K Pxy^T, with a Cholesky factorization of S without square roots and the gain by substitution); with
// Factorization::EigenLlt it factorizes S by Eigen's LLT and solves for the gain by its solve() instead, as a user
// of Eigen writes it. Compare emrys_invariant.h, whose covariance is over right-side differences: the two agree
// after a change of differences by the adjoint of the pose.

#include "scenario.h"

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include <array>
#include <cstddef>

namespace Invariant
{

/// The right-invariant EKF in plain Eigen, factorizing the innovation covariance as \a F says.
template <Factorization F = Factorization::WrittenOut>
class EigenInvariant
{
public:

    using DifferenceMatrix = Scenario::DifferenceMatrix;

    explicit EigenInvariant(Scenario const & scenario)
        : m_landmarks{scenario.landmarks}
        , m_sightingVariance{scenario.sightingStdDev * scenario.sightingStdDev}
        , m_timeStep{scenario.timeStep}
        , m_turnNoise{scenario.turnDensity * scenario.timeStep}
        , m_translationNoise{scenario.translationDensity * scenario.timeStep}
        , m_attitude{Eigen::Vector4d{scenario.initialMean.head<4>()}}
        , m_position{scenario.initialMean.tail<3>()}
    {
        // The initial covariance is over right-side differences; the filter's are over left-side ones.
        DifferenceMatrix const toWorld = adjoint();
        m_cov = toWorld * scenario.initialCov * toWorld.transpose();
    }

    /// Moves the estimate forward by the scenario's time step dt through the twist \a twist: the pose moves on its
    /// right by SE(3)'s exponential of twist dt. The right-invariant error does not change, so the transition is
    /// the identity, and the process noise Q dt in the body frame adds Ad Q dt Ad^T, where Ad is the adjoint of the
    /// new pose: with noise a I in the rotation and b I in the translation, and M the skew-symmetric matrix of the
    /// new position, [a I, -a M; a M, -a M M + b I].
    void
    propagate(Scenario::DifferenceVector const & twist)
    {
        double const dt = m_timeStep;
        Eigen::Vector3d const turn = dt * twist.head<3>();
        m_position += m_attitude * (leftJacobian(turn) * (dt * twist.tail<3>())).eval();
        m_attitude = (m_attitude * exponential(turn)).normalized();

        Eigen::Matrix3d const m = skew(m_position);
        double const a = m_turnNoise;
        m_cov.diagonal().template head<3>().array() += a;
        m_cov.template topRightCorner<3, 3>() -= a * m;
        m_cov.template bottomLeftCorner<3, 3>() += a * m;
        m_cov.template bottomRightCorner<3, 3>().noalias() -= a * (m * m);
        m_cov.diagonal().template tail<3>().array() += m_translationNoise;
    }

    /// Conditions the estimate on each landmark's sighting in \a sightings in turn.
    void
    update(std::array<Eigen::Vector3d, LandmarkCount> const & sightings)
    {
        for (std::size_t i = 0; i < LandmarkCount; ++i)
        {
            updateBy(sightings[i], m_landmarks[i]);
        }
    }

    /// The current pose, a quaternion then a position.
    [[nodiscard]] Scenario::StateVector
    mean() const
    {
        return (Scenario::StateVector{} << m_attitude.coeffs(), m_position).finished();
    }

    /// The current covariance, over the right-invariant error: left-side differences, in the world frame.
    [[nodiscard]] DifferenceMatrix const &
    covariance() const
    {
        return m_cov;
    }

    /// The current covariance over right-side differences, in the body frame, as the library holds it.
    [[nodiscard]] DifferenceMatrix
    bodyCovariance() const
    {
        DifferenceMatrix const toBody = adjoint().inverse();
        return toBody * m_cov * toBody.transpose();
    }

private:

    using Matrix3 = Eigen::Matrix3d;
    using Vector6 = Scenario::DifferenceVector;

    /// The adjoint of the current pose, which takes right-side differences to left-side ones: [R, 0; M R, R],
    /// where R is the rotation and M the skew-symmetric matrix of the position.
    [[nodiscard]] DifferenceMatrix
    adjoint() const
    {
        Matrix3 const r = m_attitude.toRotationMatrix();
        DifferenceMatrix result = DifferenceMatrix::Zero();
        result.template topLeftCorner<3, 3>() = r;
        result.template bottomLeftCorner<3, 3>() = skew(m_position) * r;
        result.template bottomRightCorner<3, 3>() = r;
        return result;
    }

    /// Conditions the estimate on the reading \a z of the world-frame landmark \a landmark in the body frame.
    void
    updateBy(Eigen::Vector3d const & z, Eigen::Vector3d const & landmark)
    {
        // The residual turned to the world frame, R z - (l - p), and its Jacobian in the left-side error,
        // H = [L, -I], where L is the skew-symmetric matrix of the landmark. The noise, equal on each axis, is the
        // same in the world frame.
        Eigen::Vector3d const residual = m_attitude * z - (landmark - m_position);
        Matrix3 const l = skew(landmark);

        // Pxy = P H^T = -P_left L - P_right, since L^T = -L, and S = H Pxy + σ² I.
        Eigen::Matrix<double, 6, 3> cross;
        cross.noalias() = -m_cov.template leftCols<3>() * l;
        cross -= m_cov.template rightCols<3>();
        Matrix3 innovationCov = m_sightingVariance * Matrix3::Identity();
        innovationCov.noalias() += l * cross.template topRows<3>();
        innovationCov -= cross.template bottomRows<3>();

        Eigen::Matrix<double, 6, 3> gain;
        if constexpr (F == Factorization::EigenLlt)
        {
            // The gain Pxy S^-1 as a user of Eigen writes it: S^-1 Pxy^T by Eigen's LLT, transposed.
            gain = Eigen::LLT<Matrix3>{innovationCov}.solve(cross.transpose()).transpose();
        }
        else
        {
            // The Cholesky factorization of S without square roots, S = L D L^T with L unit lower triangular, a
            // column at a time, as the library takes it (CholeskyFactorization), with each column padded with a
            // zero to two packets; then the gain Pxy S^-1 by substitution, forward through L, a multiplication by
            // the reciprocals of the pivots, and backward through L^T, as the library solves it. The attitude
            // benchmark's plain-Eigen filter, eigen_attitude.h, says why at length.
            Eigen::Matrix<double, 4, 3> unscaled;
            Eigen::Matrix<double, 4, 3> unit;
            Eigen::Vector3d reciprocal;
            for (int k = 0; k < 3; ++k)
            {
                Eigen::Vector4d column = Eigen::Vector4d::Zero();
                column.head<3>() = innovationCov.col(k);
                for (int j = 0; j < k; ++j)
                {
                    column -= (unscaled(k, j) * reciprocal(j)) * unscaled.col(j);
                }
                reciprocal(k) = 1 / column(k);
                unscaled.col(k) = column;
                unit.col(k) = column * reciprocal(k);
            }
            for (int r = 0; r < 3; ++r)
            {
                gain.col(r) = cross.col(r);
                for (int c = 0; c < r; ++c)
                {
                    gain.col(r) -= unit(r, c) * gain.col(c);
                }
            }
            for (int r = 2; r >= 0; --r)
            {
                gain.col(r) *= reciprocal(r);
                for (int c = r + 1; c < 3; ++c)
                {
                    gain.col(r) -= unit(c, r) * gain.col(c);
                }
            }
        }
        Vector6 correction;
        correction.noalias() = gain * residual;
        m_cov.noalias() -= gain * cross.transpose();

        // The correction moves the pose on its left by SE(3)'s exponential, and the right-invariant error needs no
        // reset.
        Eigen::Vector3d const turn = correction.template head<3>();
        Eigen::Quaterniond const step = exponential(turn);
        m_position = step * m_position + leftJacobian(turn) * correction.template tail<3>();
        m_attitude = (step * m_attitude).normalized();
    }

    std::array<Eigen::Vector3d, LandmarkCount> m_landmarks;  ///< the landmarks' places in the world
    double m_sightingVariance;                               ///< variance of each sighting's coordinate
    double m_timeStep;                                       ///< the fixed time between steps
    double m_turnNoise;                                      ///< the rotation's noise variance per axis over the step
    double m_translationNoise;      ///< the translation's noise variance per axis over the step
    Eigen::Quaterniond m_attitude;  ///< the estimate's attitude
    Eigen::Vector3d m_position;     ///< the estimate's position
    DifferenceMatrix m_cov;         ///< the estimate's covariance, over the right-invariant error
};

}  // namespace Invariant
