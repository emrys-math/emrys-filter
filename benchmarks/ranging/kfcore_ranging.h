#pragma once

// The ranging problem solved with KFCore (https://github.com/jnz/KFCore), a C Kalman filter library
// for microcontrollers, in its U-D form: the extended filter over the factors U and D of the
// covariance, the counterpart of EmrysFilter's UdKalmanFilter in emrys_ranging_kinds.h, written as
// KFCore's header documents it. The propagation is kalman_udu_predict(), Thornton's modified
// weighted Gram-Schmidt algorithm over [Phi U, G] with the weights of D and of a diagonal process
// noise, so the process noise goes in by its own U-D factors, G their unit upper factor and Q their
// diagonal, factorized once here in double. The update is kalman_udu(), Bierman's update one range at a time,
// with the ranges' noise diagonal as it is. KFCore's update is linear: it takes z and the rows of H,
// and forms each scalar's innovation as z_i - H_i x from the mean the ranges before it left. So
// the caller passes z - h(x) + H x, computed at the propagated mean, and each scalar's innovation
// is then the EKF's, z_i - h_i(x) - H_i (x' - x). KFCore runs in float alone, and allocates
// nothing; its matrices are column-major arrays. There is no automatic differentiation, so the
// Jacobian is analytic only.

#include "scenario.h"

#include <Eigen/Core>

#include <cmath>
#include <cstddef>
#include <cstdlib>

#include <kalman_udu.h>

namespace Ranging
{

/// The ranging EKF with KFCore's U-D filter at the size \a Problem, in float, with the analytic Jacobian.
template <typename Problem>
class KfCoreRanging
{
public:

    static constexpr int Dimension = Problem::Dimension;
    static constexpr int AnchorCount = Problem::AnchorCount;
    using Scalar = float;
    using ScenarioType = ScenarioOf<Problem>;
    static constexpr int StateSize = ScenarioType::StateSize;
    using Ranges = Eigen::Matrix<Scalar, AnchorCount, 1>;
    using State = Eigen::Matrix<Scalar, StateSize, 1>;
    using Covariance = Eigen::Matrix<Scalar, StateSize, StateSize>;

    /// The filter at \a scenario's initial estimate. The step is fixed, so Phi, G, Q, and R are set
    /// once here, and the entries of the rows of H past the position, which stay zero.
    explicit KfCoreRanging(ScenarioType const & scenario)
    {
        for (int i = 0; i < AnchorCount; ++i)
        {
            for (int j = 0; j < Dimension; ++j)
            {
                m_anchors[at(j, i, Dimension)] = Scalar(scenario.anchors(j, i));
            }
        }
        // The process noise Q = G diag(q) G^T, with G unit upper triangular, factorized a column at a time from the
        // last: d_j is Q_jj less the columns after j, and column j of G is column j of Q less the same, over d_j.
        auto const transition = transitionOf<double>(scenario);
        auto const processNoise = processNoiseOf<double>(scenario);
        double factor[std::size_t(StateSize * StateSize)]{};
        double diagonal[std::size_t(StateSize)]{};
        for (int j = StateSize - 1; j >= 0; --j)
        {
            double pivot = processNoise(j, j);
            for (int k = j + 1; k < StateSize; ++k)
            {
                pivot -= diagonal[k] * factor[at(j, k)] * factor[at(j, k)];
            }
            diagonal[j] = pivot;
            factor[at(j, j)] = 1;
            for (int i = 0; i < j; ++i)
            {
                double entry = processNoise(i, j);
                for (int k = j + 1; k < StateSize; ++k)
                {
                    entry -= diagonal[k] * factor[at(i, k)] * factor[at(j, k)];
                }
                factor[at(i, j)] = entry / pivot;
            }
        }
        for (int i = 0; i < StateSize; ++i)
        {
            m_Q[i] = Scalar(diagonal[i]);
            for (int j = 0; j < StateSize; ++j)
            {
                m_Phi[at(i, j)] = Scalar(transition(i, j));
                m_G[at(i, j)] = Scalar(factor[at(i, j)]);
            }
        }
        Scalar const variance = Scalar(scenario.rangeStdDev * scenario.rangeStdDev);
        for (int i = 0; i < AnchorCount; ++i)
        {
            m_R[at(i, i, AnchorCount)] = variance;
        }
        // The initial covariance is diagonal: U is the identity and D its diagonal.
        for (int i = 0; i < StateSize; ++i)
        {
            m_x[i] = Scalar(scenario.initialMean(i));
            m_U[at(i, i)] = 1;
            m_d[i] = Scalar(scenario.initialCov(i, i));
        }
    }

    /// Moves the estimate forward by the scenario's time step. KFCore's propagation fails only when
    /// a new entry of D is not above its threshold, which a positive process noise rules out, so a
    /// failure stops the program.
    void
    propagate()
    {
        if (!tryPropagate())
        {
            std::abort();
        }
    }

    /// Conditions the estimate on the ranges \a z, one per anchor. KFCore's update fails only when a
    /// scalar's innovation variance is not positive, which a positive range noise rules out, so a
    /// failure stops the program.
    void
    update(Ranges const & z)
    {
        if (!tryUpdate(z))
        {
            std::abort();
        }
    }

    /// propagate(), which returns whether KFCore reported the propagation made: where it is not,
    /// it has set the entry of D that failed to zero and gone on.
    [[nodiscard]] bool
    tryPropagate()
    {
        return kalman_udu_predict(m_x, m_U, m_d, m_Phi, m_G, m_Q, StateSize, StateSize) == 0;
    }

    /// update(), which returns whether KFCore reported every range folded in: where one is not, it
    /// has skipped that range and gone on.
    [[nodiscard]] bool
    tryUpdate(Ranges const & z)
    {
        for (int i = 0; i < AnchorCount; ++i)
        {
            Scalar squared = 0;
            for (int j = 0; j < Dimension; ++j)
            {
                Scalar const d = m_x[j] - m_anchors[at(j, i, Dimension)];
                squared += d * d;
            }
            Scalar const range = std::sqrt(squared);
            // Row i of H, contiguous as KFCore's transposed Ht holds it, and H_i x beside it.
            Scalar * const row = m_Ht + i * StateSize;
            Scalar projected = 0;
            for (int j = 0; j < Dimension; ++j)
            {
                row[j] = (m_x[j] - m_anchors[at(j, i, Dimension)]) / range;
                projected += row[j] * m_x[j];
            }
            m_z[i] = z(i) - range + projected;
        }
        return kalman_udu(m_x, m_U, m_d, m_z, m_R, m_Ht, StateSize, AnchorCount, 0.0F, 0) == 0;
    }

    /// The current mean, position, velocity, then any acceleration.
    [[nodiscard]] State
    mean() const
    {
        return Eigen::Map<State const>{m_x};
    }

    /// The current covariance, U D U^T, formed in float as EmrysFilter's U-D filter forms it.
    [[nodiscard]] Covariance
    covariance() const
    {
        Eigen::Map<Covariance const> const unitUpper{m_U};
        Eigen::Map<State const> const diagonal{m_d};
        return unitUpper * diagonal.asDiagonal() * unitUpper.transpose();
    }

private:

    /// The index of entry (row, column) of a column-major array with \a rows rows.
    [[nodiscard]] static constexpr int
    at(int row, int column, int rows = StateSize)
    {
        return row + column * rows;
    }

    // The extents are converted, since GCC warns of a sign conversion at an int one.
    Scalar m_anchors[std::size_t(Dimension * AnchorCount)]{};  ///< one anchor per column
    Scalar m_Phi[std::size_t(StateSize * StateSize)]{};        ///< the state transition
    Scalar m_G[std::size_t(StateSize * StateSize)]{};          ///< the unit upper factor of the process noise
    Scalar m_Q[std::size_t(StateSize)]{};                      ///< the diagonal factor of the process noise
    Scalar m_R[std::size_t(AnchorCount * AnchorCount)]{};      ///< the range noise, diagonal
    Scalar m_Ht[std::size_t(StateSize * AnchorCount)]{};       ///< H transposed: one row of H per column
    Scalar m_z[std::size_t(AnchorCount)]{};                    ///< the ranges as KFCore's linear update takes them
    Scalar m_x[std::size_t(StateSize)]{};                      ///< the mean
    Scalar m_U[std::size_t(StateSize * StateSize)]{};          ///< the unit upper factor of the covariance
    Scalar m_d[std::size_t(StateSize)]{};                      ///< the diagonal factor of the covariance
};

}  // namespace Ranging
