#pragma once

/** \file
 * SageHusa: the Sage-Husa estimate of a filter's process and measurement noise, kept beside a Kalman
 * filter in the covariance form and updated from each of its updates, with the guards of Li, Zhan, and
 * Feng (2025) that keep the estimates positive definite (decisions.md [adaptive-noise]).
 */

#include <cmath>
#include <utility>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/AdaptiveNoise.h>
#include <EmrysFilter/Models/Measurement.h>

namespace Emrys
{

/** \ingroup Filters
 * \brief The Sage-Husa estimate of a Kalman filter's process noise \f$ Q \f$ and measurement noise
 * \f$ R \f$, which it gives the filter each step by processNoise() and measurementNoise() and updates
 * from each measurement, with the old evidence faded by a forgetting factor \f$ b \f$.
 *
 * At update \f$ k \f$, with \f$ d_k = (1 - b) / (1 - b^k) \f$ (\ref Li2025 "Li, Zhan, and Feng 2025",
 * eq. 11), the noise before the update is
 * \f[ R_k = (1 - d_k) R_{k-1} + d_k (\delta_{k-1} \delta_{k-1}^T + H P_{k-1|k-1} H^T) \f]
 * from the last update's posterior residual \f$ \delta_{k-1} = z_{k-1} - h(\hat x_{k-1|k-1}) \f$ (eq. 18);
 * where the innovation \f$ e_k \f$ fails \f$ e_k^T e_k \le \operatorname{tr}(H P_{k|k-1} H^T + R_k) \f$, the
 * noise is scaled by the ratio of the two sides (eqs. 24 and 25). After the update,
 * \f[ Q_k = (1 - d_k) Q_{k-1} + d_k (K e_k e_k^T K^T + P_{k|k}) \f]
 * (eq. 12), with \f$ K e_k \f$ the step of the mean. Each of these drops a term the original recursion
 * subtracts (eqs. 6 and 10, of \ref Sage1969 "Sage and Husa 1969"), which can make it indefinite. Without
 * the term \f$ F P_{k-1|k-1} F^T \f$ that eq. 10 subtracts, \f$ Q_k \f$ is too large and can keep growing over a
 * long run, so the filter is underconfident. The first update keeps \f$ R_0 \f$. Li et al. also adapt
 * \f$ b \f$ from the residuals (eqs. 19 to 21); this keeps it fixed, as eq. 11 has it. \f$ H P H^T \f$ is
 * the method's covariance of the predicted measurement, from the innovation covariance less \f$ R \f$.
 *
 * \code
 * auto adaptive = SageHusa<State, Linear<2>>{Q0, R0, 0.97};
 * filter.propagate(dt, processNoise(adaptive.processNoise()));
 * auto const result = adaptive.update(filter, methods::linearized(), ranger, z);
 * \endcode
 *
 * \tparam StateSpace        the filter's state space
 * \tparam MeasurementSpace  the space of the measurements it adapts \f$ R \f$ for
 * \tparam Scalar            the scalar
 */
template <Space StateSpace, Space MeasurementSpace, RealScalar Scalar = double>
class SageHusa
{
public:

    using StateMatrix = typename Moments<StateSpace, Scalar>::MatrixType;              ///< \f$ Q \f$
    using MeasurementMatrix = typename Moments<MeasurementSpace, Scalar>::MatrixType;  ///< \f$ R \f$

    /** The estimate starting from \a q and \a r, symmetric, of which only the lower triangles are read,
     * with the forgetting factor \a b, in \f$ (0, 1) \f$, which it asserts; Li et al. take it in
     * \f$ [0.95, 0.99] \f$.
     */
    SageHusa(StateMatrix const & q, MeasurementMatrix const & r, Scalar b)
        : m_q{q.template selfadjointView<Eigen::Lower>()}
        , m_r{r.template selfadjointView<Eigen::Lower>()}
        , m_b{b}
    {
        EMRYS_FILTER_ASSERT(b > Scalar(0) && b < Scalar(1) && "Sage-Husa's forgetting factor lies in (0, 1)");
    }

    /** \returns the estimate of \f$ Q \f$ for the next propagation */
    [[nodiscard]] StateMatrix const &
    processNoise() const
    {
        return m_q;
    }

    /** \returns the estimate of \f$ R \f$ that the last update used */
    [[nodiscard]] MeasurementMatrix const &
    measurementNoise() const
    {
        return m_r;
    }

    /** \returns the updates made */
    [[nodiscard]] std::size_t
    updates() const
    {
        return m_count;
    }

    /** Updates \a filter, a KalmanFilter in the covariance form, by <tt>observe(method, model, z,
     * args...)</tt> with the estimate of \f$ R \f$, and then the estimates from the update.
     *
     * \returns what the filter's update() returns; the estimates are updated only if it succeeded and
     *          accepted the measurement
     */
    template <typename Filter, typename Method, typename Model, typename Z, typename... Args>
    auto
    update(Filter & filter, Method const & method, Model const & model, Z const & z, Args const &... args)
    {
        auto const predicted = filter.state();
        std::size_t const k = m_count + 1;
        Scalar const d = (Scalar(1) - m_b) / (Scalar(1) - std::pow(m_b, Scalar(k)));
        MeasurementMatrix r = m_r;
        if (m_count > 0)
        {
            r = (Scalar(1) - d) * m_r + d * m_residualTerm;
        }
        // The innovation and H P H^T at the prediction, for the covariance-matching test.
        auto const before = Emrys::update(predicted, observe(method, model, z, args..., Emrys::measurementNoise(r)));
        if (before)
        {
            auto const & innovation = before->branches.front().innovation;
            Scalar const squared = innovation.residual().squaredNorm();
            Scalar const expected = innovation.covarianceLower().trace();
            if (squared > expected && expected > Scalar(0))
            {
                r *= squared / expected;
            }
        }
        auto result = filter.update(observe(method, model, z, args..., Emrys::measurementNoise(r)));
        if (!result || !result->accepted)
        {
            return result;
        }
        auto const & posterior = filter.state();
        auto const after = Emrys::update(posterior, observe(method, model, z, args..., Emrys::measurementNoise(r)));
        if (after)
        {
            auto const & innovation = after->branches.front().innovation;
            MeasurementMatrix const s = innovation.covarianceLower().template selfadjointView<Eigen::Lower>();
            m_residualTerm = s - r;
            m_residualTerm.noalias() += innovation.residual() * innovation.residual().transpose();
        }
        auto const step = Emrys::minus(posterior.space(), posterior.mean(), predicted.mean()).eval();
        StateMatrix spread = posterior.covarianceLower().template selfadjointView<Eigen::Lower>();
        spread.noalias() += step * step.transpose();
        m_q = (Scalar(1) - d) * m_q + d * spread;
        m_r = r;
        m_count = k;
        return result;
    }

private:

    StateMatrix m_q;                   ///< the estimate of \f$ Q \f$
    MeasurementMatrix m_r;             ///< the estimate of \f$ R \f$
    MeasurementMatrix m_residualTerm;  ///< \f$ \delta \delta^T + H P H^T \f$ of the last update
    Scalar m_b;                        ///< the forgetting factor \f$ b \f$
    std::size_t m_count = 0;           ///< the updates made
};

}  // namespace Emrys
