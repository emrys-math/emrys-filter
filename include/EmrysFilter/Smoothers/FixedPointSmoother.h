#pragma once

/** \file
 * Fixed-point smoothing of the Kalman family (decisions.md [smoothing]): FixedPointSmoother, which
 * refines the estimate of one past state as the filter goes on, from the PredictedJoint of each
 * prediction, in constant work per step and without a history. Read GaussianHistory.h first, whose
 * Rauch-Tung-Striebel gains it chains; the design review is docs/guide/smoothing.md.
 */

#include <utility>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Smoothers/GaussianHistory.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

/** \ingroup Smoothers
 * \brief The smoothed estimate of one past state of a Kalman filter, refined at every prediction:
 * \f$ p(x_j \mid z_{1:k}) \f$ for a fixed \f$ j \f$ as \f$ k \f$ grows.
 *
 * Made from the filter's state at the step to be smoothed, \f$ x_j \f$, it takes the PredictedJoint
 * of each later prediction by push(), and smoothed() gives the estimate of \f$ x_j \f$ given every
 * measurement up to the filter's current state:
 *
 * \code
 * auto point = FixedPointSmoother{filter.state()};  // x_j, as of now
 * for (auto const & z : measurements)
 * {
 *     point.push(filter.predictJoint(dt));
 *     if (!filter.update(fix(z))) { break; }
 *     use(point.smoothed(filter.state()));          // x_{j|k}
 * }
 * \endcode
 *
 * This is the general %Gaussian fixed-point smoother of \ref Sarkka2013 "Särkkä (2013)",
 * Algorithm 10.6: with the Rauch-Tung-Striebel gains \f$ G_i \f$ of the steps since \f$ j \f$
 * (internal::rtsGain()) chained as \f$ B_{j \mid k} = G_j \cdots G_{k-1} \f$,
 *
 * \f[ \hat x_{j \mid k} = \hat x_{j \mid k-1} + B_{j \mid k} (\hat x_{k \mid k} - \hat x_{k \mid k-1}), \qquad
 *     P_{j \mid k} = P_{j \mid k-1} + B_{j \mid k} (P_{k \mid k} - P_{k \mid k-1}) B_{j \mid k}^T, \f]
 *
 * which is the fixed-interval smoother's estimate of \f$ x_j \f$ over the same steps, since the
 * gains depend on the filtering results alone. The departure is the manifold, as in smoothStep():
 * each correction \f$ \hat x_{k \mid k} \boxminus \hat x_{k \mid k-1} \f$ is taken in the tangent space
 * at the prediction, with the filtered covariance carried there by the reset Jacobian, and the
 * corrections add in the tangent space at \f$ \hat x_{j \mid j} \f$, whose step \f$ \boxplus \f$
 * gives the smoothed mean, its covariance carried to it [covariance-reset]. On a space with an
 * identity reset the estimate is the fixed-interval one to rounding; on another it differs from it
 * by where the resets are taken.
 *
 * Updates between predictions need no recording, as in a GaussianHistory: the next joint's filtered
 * %Gaussian holds them, and smoothed() takes the latest posterior for those since the last push().
 * Each push() costs one gain and a product of two difference-sized matrices, and nothing is
 * allocated for a bounded space.
 *
 * \tparam Space_   the state space
 * \tparam Scalar_  scalar type, \c double by default
 *
 * \sa GaussianHistory, smoothStep(), KalmanFilter::predictJoint(), \ref Smoothers
 */
template <Space Space_, RealScalar Scalar_ = double>
class FixedPointSmoother
{
public:

    using Scalar = Scalar_;                                ///< the scalar type
    using SpaceType = Space_;                              ///< the state space
    using GaussianType = GaussianParams<Space_, Scalar_>;  ///< the smoothed %Gaussian's type
    using JointType = PredictedJoint<Space_, Scalar_>;     ///< what each push() takes
    using MatrixType = typename GaussianType::MatrixType;  ///< a matrix over differences
    using Index = Eigen::Index;                            ///< Eigen's index type

    /** Smooths the state \a fixed is the filter's estimate of, \f$ x_j \f$: the filter's state at
     * that step, as of now. An update at the same step after this is taken in by the next push() or
     * by smoothed().
     */
    explicit FixedPointSmoother(GaussianType fixed)
        : m_fixed{std::move(fixed)}
        , m_predicted{m_fixed}
    {
        Index const n = m_fixed.differenceDimension();
        m_offset.setZero(n);
        m_cov = m_fixed.covarianceLower().template selfadjointView<Eigen::Lower>();
        m_chain.setIdentity(n, n);
    }

    /** \returns the filter's estimate of the smoothed state as this smoother was made with it,
     * \f$ p(x_j \mid z_{1:j}) \f$
     */
    [[nodiscard]] GaussianType const &
    fixed() const
    {
        return m_fixed;
    }

    /** \returns the number of predictions recorded since \f$ x_j \f$, \f$ k - j \f$ */
    [[nodiscard]] Index
    steps() const
    {
        return m_steps;
    }

    /** Takes in the prediction \a joint, which a filter's predictJoint() returned: the updates
     * since the last push() through its filtered %Gaussian, then its gain.
     */
    void
    push(JointType const & joint)
    {
        EMRYS_FILTER_ASSERT(
            joint.filtered.differenceDimension() == m_fixed.differenceDimension()
            && "the joint must be over the space of the state being smoothed"
        );
        fold(joint.filtered, m_offset, m_cov);
        m_chain = internal::multiply(m_chain, internal::rtsGain(joint)).eval();
        m_predicted = joint.predicted;
        ++m_steps;
    }

    /** \returns \f$ p(x_j \mid z_{1:k}) \f$, given \a latest, the filter's state after the newest
     * push(), with any updates since it: the fixed-interval smoother's estimate of \f$ x_j \f$ over
     * the steps so far.
     */
    [[nodiscard]] GaussianType
    smoothed(GaussianType const & latest) const
    {
        EMRYS_FILTER_ASSERT(
            latest.differenceDimension() == m_fixed.differenceDimension()
            && "the latest state must be over the space of the state being smoothed"
        );
        typename GaussianType::DifferenceVectorType offset = m_offset;
        MatrixType cov = m_cov;
        fold(latest, offset, cov);
        auto const & space = m_fixed.space();
        typename GaussianType::VectorType mean = Emrys::plus(space, m_fixed.mean(), offset);
        internal::resetCovarianceAt(space, m_fixed.mean(), offset, mean, cov);
        return {space, std::move(mean), std::move(cov)};
    }

private:

    /** Adds to \a offset and \a cov, in the tangent space at the fixed state's mean, what
     * \a filtered, the posterior at the newest step, tells about \f$ x_j \f$ beyond the prediction
     * of that step: Algorithm 10.6's correction with the gain chain so far.
     */
    void
    fold(GaussianType const & filtered, typename GaussianType::DifferenceVectorType & offset, MatrixType & cov) const
    {
        auto const & space = m_predicted.space();
        typename GaussianType::DifferenceVectorType const correction =
            Emrys::minus(space, filtered.mean(), m_predicted.mean());
        MatrixType filteredCov = filtered.covarianceLower().template selfadjointView<Eigen::Lower>();
        internal::resetCovarianceAt<true>(space, m_predicted.mean(), correction, filtered.mean(), filteredCov);
        MatrixType const predictedCov = m_predicted.covarianceLower().template selfadjointView<Eigen::Lower>();
        offset.noalias() += internal::multiply(m_chain, correction);
        cov.noalias() +=
            internal::multiply(internal::multiply(m_chain, filteredCov - predictedCov), m_chain.transpose());
        cov = (Scalar_(0.5) * (cov + cov.transpose())).eval();
    }

    GaussianType m_fixed;      ///< \f$ p(x_j \mid z_{1:j}) \f$ as given
    GaussianType m_predicted;  ///< the newest joint's prediction, \f$ p(x_k \mid z_{1:k-1}) \f$, or the fixed state

    /** \f$ \hat x_{j \mid k-1} \boxminus \hat x_{j \mid j} \f$, the corrections so far */
    typename GaussianType::DifferenceVectorType m_offset;

    MatrixType m_cov;    ///< \f$ P_{j \mid k-1} \f$, in the tangent space at \f$ \hat x_{j \mid j} \f$
    MatrixType m_chain;  ///< \f$ B_{j \mid k} = G_j \cdots G_{k-1} \f$, the identity before any push()
    Index m_steps = 0;   ///< the pushes so far
};

/// \cond DEDUCTION_GUIDES
template <Space Space_, RealScalar Scalar_>
FixedPointSmoother(GaussianParams<Space_, Scalar_>) -> FixedPointSmoother<Space_, Scalar_>;
/// \endcond

}  // namespace Emrys
