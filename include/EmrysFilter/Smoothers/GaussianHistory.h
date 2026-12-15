#pragma once

/** \file
 * Smoothing the Kalman family (decisions.md [smoothing]): smoothStep(), the Rauch-Tung-Striebel
 * backward step in the tangent space; and GaussianHistory, the record of a Kalman filter's forward
 * pass that a caller keeps, whose smooth() runs the backward pass over it, fixed-interval or
 * fixed-lag, by Rauch-Tung-Striebel or, with backwardInfoStep(), by two filters. The filter is
 * unchanged but for propagateJoint() (see PropagatedJoint in ProcessModel.h). The other histories
 * follow its shape. Read KalmanFilter.h first, and HybridGaussianHistory.h next.
 */

#include <expected>
#include <list>
#include <optional>
#include <type_traits>
#include <utility>

#include <Eigen/Cholesky>
#include <Eigen/LU>

#include <EmrysFilter/Core/Allocation.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Smoothers/Lag.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

/** \ingroup Smoothers
 * \returns the smoothed %Gaussian at the start of \a joint's step, given \a smoothedNext, the
 * smoothed %Gaussian at its end: the Rauch-Tung-Striebel backward step in the tangent space, with
 * the gain \f$ G_k = C_k P_{k+1 \mid k}^{-1} \f$ from the joint's cross-covariance,
 *
 * \f[ \hat x_{k \mid N} = \hat x_{k \mid k} \boxplus G_k \,(\hat x_{k+1 \mid N} \boxminus \hat x_{k+1 \mid k}), \qquad
 *     P_{k \mid N} = P_{k \mid k} + G_k \,(P_{k+1 \mid N} - P_{k+1 \mid k})\, G_k^T. \f]
 *
 * The smoother of \ref Rauch1965 "Rauch, Tung, and Striebel (1965)", in the form of the %Gaussian
 * smoother of \ref Sarkka2013 "Särkkä (2013)", chapter 10, which writes the gain in terms of the
 * cross-covariance so that the same step serves the affine, linearized, and unscented
 * propagations. The departure is the manifold: the residual is \f$ \boxminus \f$ and the step
 * \f$ \boxplus \f$, so a unit quaternion's smoothed mean stays unit, and each covariance is moved to
 * the tangent space it is combined in (decisions.md [covariance-reset]). \f$ P_{k+1 \mid N} \f$, about the
 * smoothed mean, is carried back to the tangent space at the propagated mean by the inverse of the
 * reset Jacobian at the propagated mean and the correction, and the smoothed covariance, formed at
 * the filtered mean, is carried to the smoothed mean by resetCovariance(). On a space with an
 * identity reset both are nothing. \f$ P_{k+1 \mid k} \f$ is factorized by LDLT, which tolerates a
 * semidefinite propagation.
 *
 * On a group, \a carry says which error the two covariances are moved by, as it says for a filter's update (see
 * Emrys::carries): carries::reset(), the default, by the reset above; carries::local() by none, which is the
 * left-invariant smoother (L-IRTS) of \ref VanDerLaan2020 "van der Laan et al. (2020)", eqs. (10), (12), (33), and
 * (34); and carries::parent() by \f$ \mathrm{Ad}_{\mathrm{Exp}(\pm\delta)} \f$, which is its right-invariant smoother
 * (R-IRTS), eqs. (38) and (39), with its covariance over differences in the local frame. The two invariant smoothers'
 * means are the same, since \f$ \log(\hat{X} \check{X}^{-1}) = \mathrm{Ad}_{\check{X}} \log(\check{X}^{-1} \hat{X})
 * \f$; their covariances differ. The paper's smoother follows the filter that produced its inputs, so the carry to pass
 * is the one that filter's updates used.
 *
 * \sa GaussianHistory, PropagatedJoint, \ref Smoothers
 */
template <typename Space_, typename Scalar_, CovarianceCarry Carry = carries::Reset>
[[nodiscard]] GaussianParams<Space_, Scalar_>
smoothStep(
    PropagatedJoint<Space_, Scalar_> const & joint,
    typename GaussianParams<Space_, Scalar_>::MatrixType const & gain,
    GaussianParams<Space_, Scalar_> const & smoothedNext,
    Carry const & carry = {}
)
{
    static_cast<void>(carry);
    using GaussianType = GaussianParams<Space_, Scalar_>;
    using MatrixType = typename GaussianType::MatrixType;
    auto const & space = joint.filtered.space();
    EMRYS_FILTER_ASSERT(
        joint.cross.rows() == joint.filtered.differenceDimension()
        && joint.cross.cols() == joint.propagated.differenceDimension()
        && "the joint's cross-covariance has the wrong shape"
    );
    EMRYS_FILTER_ASSERT(
        gain.rows() == joint.filtered.differenceDimension() && gain.cols() == joint.propagated.differenceDimension()
        && "the gain has the wrong shape"
    );
    EMRYS_FILTER_ASSERT(
        smoothedNext.differenceDimension() == joint.propagated.differenceDimension()
        && "the smoothed Gaussian must be over the space the joint propagated"
    );
    MatrixType const propagatedCov = joint.propagated.covarianceLower().template selfadjointView<Eigen::Lower>();
    MatrixType nextCov = smoothedNext.covarianceLower().template selfadjointView<Eigen::Lower>();
    typename GaussianType::DifferenceVectorType const correction =
        Emrys::minus(joint.propagated.space(), smoothedNext.mean(), joint.propagated.mean());
    internal::carryCovarianceAt<Carry, true>(
        joint.propagated.space(),
        joint.propagated.mean(),
        correction,
        smoothedNext.mean(),
        nextCov
    );
    typename GaussianType::DifferenceVectorType const step = internal::multiply(gain, correction);
    typename GaussianType::VectorType mean = Emrys::plus(space, joint.filtered.mean(), step);
    MatrixType cov = joint.filtered.covarianceLower().template selfadjointView<Eigen::Lower>();
    cov.noalias() += internal::multiply(internal::multiply(gain, nextCov - propagatedCov), gain.transpose());
    internal::symmetrize(cov);
    internal::carryCovarianceAt<Carry>(space, joint.filtered.mean(), step, mean, cov);
    return {space, std::move(mean), std::move(cov)};
}

namespace internal
{

/** \returns the Rauch-Tung-Striebel gain of \a joint,
 * \f$ C_k = P_{k, k+1 \mid k} \, P_{k+1 \mid k}^{-1} \f$ from its cross-covariance and its
 * propagated covariance, which an LDLT factorizes, tolerating a semidefinite propagation. It depends
 * on the joint alone, so a history computes it once when it records the joint and applies it at
 * every smooth() rather than factorizing the propagation again each time (see \ref Allocation).
 */
template <typename Space_, typename Scalar_>
[[nodiscard]] typename GaussianParams<Space_, Scalar_>::MatrixType
rtsGain(PropagatedJoint<Space_, Scalar_> const & joint)
{
    using MatrixType = typename GaussianParams<Space_, Scalar_>::MatrixType;
    EMRYS_FILTER_ASSERT(
        joint.cross.rows() == joint.filtered.differenceDimension()
        && joint.cross.cols() == joint.propagated.differenceDimension()
        && "the joint's cross-covariance has the wrong shape"
    );
    MatrixType const propagatedCov = joint.propagated.covarianceLower().template selfadjointView<Eigen::Lower>();
    auto const ldlt = Eigen::LDLT<MatrixType>{propagatedCov};
    return internal::transposedSolve<MatrixType>(ldlt, joint.cross.transpose());
}

}  // namespace internal

/** \ingroup Smoothers
 * smoothStep() with the gain computed here, from \a joint alone (internal::rtsGain()): the form
 * for one step; a history keeps the gain with the step and applies it at every smooth().
 */
template <typename Space_, typename Scalar_, CovarianceCarry Carry = carries::Reset>
[[nodiscard]] GaussianParams<Space_, Scalar_>
smoothStep(
    PropagatedJoint<Space_, Scalar_> const & joint,
    GaussianParams<Space_, Scalar_> const & smoothedNext,
    Carry const & carry = {}
)
{
    return smoothStep(joint, internal::rtsGain(joint), smoothedNext, carry);
}

/** \ingroup Smoothers
 * \returns the information about the state at the start of \a joint's step that \a next holds
 * about the state at its end: the propagation step of the backward information filter of a
 * two-filter smoother, about the joint's filtered mean.
 *
 * \a next is information from the measurements after the step, \f$ p(z_{k+1:N} \mid x_{k+1}) \f$ up
 * to a constant, possibly none at all. The step is the joint's statistical linearization,
 * \f$ x_{k+1} \boxminus \hat x_{k+1 \mid k} = A (x_k \boxminus \hat x_{k \mid k}) + e \f$ with
 * \f$ A = C_k^T P_{k \mid k}^{-1} \f$ and \f$ e \sim N(0, Q) \f$, \f$ Q = P_{k+1 \mid k} - A C_k \f$,
 * which on an affine model is its transition and process noise. With \a next about the propagated
 * mean, precision \f$ \Lambda \f$ and information vector \f$ \eta \f$, integrating out \f$ e \f$ gives
 *
 * \f[ \Lambda_k = A^T (I + \Lambda Q)^{-1} \Lambda A, \qquad \eta_k = A^T (I + \Lambda Q)^{-1} \eta, \f]
 *
 * the backward recursion of \ref Fraser1969 "Fraser and Potter (1969)", whose information form
 * avoids the backward covariance that is infinite before the first measurement, as given in
 * \ref Sarkka2013 "Särkkä (2013)", §8.3, eqs. (8.18) and (8.20), for a linear step.
 * \f$ I + \Lambda Q \f$ is invertible whenever both are positive semidefinite, so a singular process
 * noise and a backward filter with no information need no inverse of either. The departures: the step is the forward
 * pass's linearization, taken from the joint, rather than the model's, so any propagation method
 * serves; and \f$ P_{k \mid k} \f$ must be positive definite, since \f$ A \f$ is solved with it.
 *
 * \sa GaussianHistory::smoothByTwoFilters(), InfoFilter, \ref Smoothers
 */
template <typename Space_, typename Scalar_>
[[nodiscard]] InfoGaussianParams<Space_, Scalar_>
backwardInfoStep(PropagatedJoint<Space_, Scalar_> const & joint, InfoGaussianParams<Space_, Scalar_> next)
{
    using MatrixType = typename GaussianParams<Space_, Scalar_>::MatrixType;
    using DifferenceVectorType = typename GaussianParams<Space_, Scalar_>::DifferenceVectorType;
    EMRYS_FILTER_ASSERT(
        joint.cross.rows() == joint.filtered.differenceDimension()
        && joint.cross.cols() == joint.propagated.differenceDimension()
        && "the joint's cross-covariance has the wrong shape"
    );
    EMRYS_FILTER_ASSERT(
        next.differenceDimension() == joint.propagated.differenceDimension()
        && "the backward information must be over the space the joint propagated"
    );
    next.setReference(joint.propagated.mean());
    MatrixType const filteredCov = joint.filtered.covarianceLower().template selfadjointView<Eigen::Lower>();
    MatrixType const propagatedCov = joint.propagated.covarianceLower().template selfadjointView<Eigen::Lower>();
    // A^T = P_{k|k}^{-1} C_k, and the noise the linearization leaves, P_{k+1|k} - C_k^T A^T.
    MatrixType const transitionTransposed = Eigen::LDLT<MatrixType>{filteredCov}.solve(joint.cross);
    MatrixType noise = propagatedCov - internal::multiply(joint.cross.transpose(), transitionTransposed);
    internal::symmetrize(noise);
    MatrixType const precision = next.infoMatrix().template selfadjointView<Eigen::Lower>();
    MatrixType widened = internal::multiply(precision, noise);
    widened.diagonal().array() += Scalar_(1);
    auto const lu = Eigen::PartialPivLU<MatrixType>{widened};
    MatrixType marginal = lu.solve(precision);
    internal::symmetrize(marginal);
    DifferenceVectorType const vector = lu.solve(next.infoVector());
    MatrixType info =
        internal::multiply(internal::multiply(transitionTransposed, marginal), transitionTransposed.transpose());
    internal::symmetrize(info);
    DifferenceVectorType infoVector = internal::multiply(transitionTransposed, vector);
    return {joint.filtered.space(), joint.filtered.mean(), std::move(info), std::move(infoVector)};
}

/** \ingroup Smoothers
 * \brief The record of a Kalman filter's forward pass that a smoother runs backward over: one
 * PropagatedJoint per propagation, each with room for its smoothed %Gaussian.
 *
 * The caller keeps it, outside the filter (decisions.md [smoothing]): push() records the PropagatedJoint
 * a filter's propagateJoint() returns, and smooth() takes the filter's current state, the latest
 * posterior, and fills every step's smoothed %Gaussian by smoothStep(), from the newest step back.
 * Updates between propagations need no recording: a step's filtered %Gaussian is the posterior at
 * the moment of the propagation that follows them.
 *
 * \code
 * GaussianHistory<State> history;
 * for (auto const & z : measurements)
 * {
 *     history.push(filter.propagateJoint(dt));
 *     if (!filter.update(fix(z))) { break; }
 * }
 * history.smooth(filter.state());
 * for (auto const & step : history) { use(step.smoothed); }  // x_{k|N}, oldest first
 * \endcode
 *
 * Without a Lag it keeps every step, for fixed-interval smoothing. With a Lag of \f$ L \f$ it
 * keeps the newest \f$ L \f$, for fixed-lag smoothing: once full, each push() reuses the oldest
 * step's node for the new one, so it allocates nothing after the first \f$ L \f$, and after
 * smooth() the oldest step, front(), holds \f$ \hat x_{k-L \mid k} \f$.
 *
 * Fixed-lag smoothing as the backward pass over the window is that of
 * \ref Sarkka2013 "Särkkä (2013)", chapter 10, which costs \f$ O(L) \f$ backward steps per filter
 * step; the history doesn't keep the smoothed Gaussians between calls, since a new measurement
 * changes every one of them.
 *
 * The steps live in a \c std::list from the allocator, one node per step, so recording never
 * moves the steps already recorded, and a growing history asks its allocator for one node per
 * push(), never for a larger block to copy into. Nothing else is allocated for a bounded space.
 *
 * \tparam Space_      the state space
 * \tparam Scalar_     scalar type, \c double by default
 * \tparam Allocator_  allocator for the steps, re-bound to the list's nodes (see \ref Allocation)
 *
 * \sa smoothStep(), PropagatedJoint, KalmanFilter::propagateJoint(), \ref Smoothers
 */
template <Space Space_, RealScalar Scalar_ = double, typename Allocator_ = DefaultAllocator>
class GaussianHistory
{
public:

    using Scalar = Scalar_;                                ///< the scalar type
    using SpaceType = Space_;                              ///< the state space
    using GaussianType = GaussianParams<Space_, Scalar_>;  ///< the smoothed %Gaussian's type
    using JointType = PropagatedJoint<Space_, Scalar_>;    ///< what each step records
    using allocator_type = Allocator_;                     ///< the allocator the steps come from
    using Index = Eigen::Index;                            ///< Eigen's index type

    /** One recorded propagation and its smoothed %Gaussian. */
    struct Step
    {
        JointType joint;  ///< the propagation as propagateJoint() returned it

        /** \f$ p(x_k \mid z_{1:N}) \f$ for the step's \f$ x_k \f$ (joint.filtered), as of the last
         * smooth(); a copy of joint.filtered until then
         */
        GaussianType smoothed;

        /** The step's Rauch-Tung-Striebel gain (internal::rtsGain()), made once at push(). */
        typename GaussianType::MatrixType gain;
    };

private:

    using StepAllocator = internal::ReBound<Allocator_, Step>;  ///< allocates the list's nodes
    using ListType = std::list<Step, StepAllocator>;            ///< the steps, oldest first

public:

    using const_iterator = typename ListType::const_iterator;  ///< iterates the steps, oldest first

    /** An empty history that keeps every step. */
    GaussianHistory() = default;

    /** An empty history that keeps every step, with nodes from \a allocator. */
    explicit GaussianHistory(Allocator_ const & allocator)
        : m_steps(StepAllocator(allocator))
    {}

    /** An empty history that keeps the newest \a lag steps, with nodes from \a allocator. */
    explicit GaussianHistory(Lag lag, Allocator_ const & allocator = {})
        : m_steps(StepAllocator(allocator))
        , m_lag{lag.steps}
    {
        EMRYS_FILTER_ASSERT(lag.steps > 0 && "a fixed-lag history keeps at least one step");
    }

    /** Copies the steps into nodes from \a other's allocator (see \ref Allocation). */
    GaussianHistory(GaussianHistory const & other)
        : GaussianHistory{other, other.get_allocator()}
    {}

    /** Copies \a other's steps into nodes from \a allocator. */
    GaussianHistory(GaussianHistory const & other, Allocator_ const & allocator)
        : m_steps(other.m_steps, StepAllocator(allocator))
        , m_lag{other.m_lag}
    {}

    /** Takes \a other's steps. */
    GaussianHistory(GaussianHistory && other) = default;

    /** Moves \a other's steps into nodes from \a allocator, taking its nodes when the allocators
     * are equal.
     */
    GaussianHistory(GaussianHistory && other, Allocator_ const & allocator)
        : m_steps(std::move(other.m_steps), StepAllocator(allocator))
        , m_lag{other.m_lag}
    {}

    /** Copies \a other's steps and lag. */
    GaussianHistory &
    operator=(GaussianHistory const & other) = default;

    /** Takes \a other's steps and lag, as \c std::list's move assignment does. */
    GaussianHistory &
    operator=(GaussianHistory && other) = default;

    ~GaussianHistory() = default;

    /** \returns the allocator the steps come from */
    [[nodiscard]] allocator_type
    get_allocator() const
    {
        return allocator_type(m_steps.get_allocator());
    }

    /** \returns the most steps a fixed-lag history keeps, or nothing if it keeps every step */
    [[nodiscard]] std::optional<Index>
    lag() const
    {
        return m_lag > 0 ? std::optional<Index>{m_lag} : std::nullopt;
    }

    /** \returns the number of steps recorded, at most lag() */
    [[nodiscard]] Index
    size() const
    {
        return Index(m_steps.size());
    }

    /** \returns whether no step is recorded */
    [[nodiscard]] bool
    empty() const
    {
        return m_steps.empty();
    }

    /** \returns the oldest step kept; the history must not be empty */
    [[nodiscard]] Step const &
    front() const
    {
        EMRYS_FILTER_ASSERT(!empty() && "the history is empty");
        return m_steps.front();
    }

    /** \returns the newest step; the history must not be empty */
    [[nodiscard]] Step const &
    back() const
    {
        EMRYS_FILTER_ASSERT(!empty() && "the history is empty");
        return m_steps.back();
    }

    /** \returns an iterator to the oldest step */
    [[nodiscard]] const_iterator
    begin() const
    {
        return m_steps.begin();
    }

    /** \returns an iterator past the newest step */
    [[nodiscard]] const_iterator
    end() const
    {
        return m_steps.end();
    }

    /** Records \a joint as the newest step. A full fixed-lag history drops its oldest step and
     * reuses its node.
     */
    void
    push(JointType joint)
    {
        if (m_lag > 0 && size() == m_lag)
        {
            m_steps.splice(m_steps.end(), m_steps, m_steps.begin());
            Step & step = m_steps.back();
            step.joint = std::move(joint);
            step.smoothed = step.joint.filtered;
            step.gain = internal::rtsGain(step.joint);
        }
        else
        {
            GaussianType smoothed = joint.filtered;
            typename GaussianType::MatrixType gain = internal::rtsGain(joint);
            m_steps.push_back(Step{std::move(joint), std::move(smoothed), std::move(gain)});
        }
    }

    /** Fills every step's smoothed %Gaussian by smoothStep(), from the newest back, given
     * \a latest, the filter's state after the newest step: its posterior \f$ p(x_N \mid z_{1:N}) \f$,
     * which is its own smoothed %Gaussian. On a group, \a carry is the one the filter's updates used, which makes the
     * pass the invariant smoother under carries::local() or carries::parent() (see smoothStep()).
     */
    template <CovarianceCarry Carry = carries::Reset>
    void
    smooth(GaussianType const & latest, Carry const & carry = {})
    {
        GaussianType const * next{&latest};
        for (auto step = m_steps.rbegin(); step != m_steps.rend(); ++step)
        {
            step->smoothed = smoothStep(step->joint, step->gain, *next, carry);
            next = &step->smoothed;
        }
    }

    /** Fills every step's smoothed %Gaussian by the two-filter smoother of
     * \ref Fraser1969 "Fraser and Potter (1969)": the filtered %Gaussian of each step combined with
     * the information a backward information filter gathered from the measurements after it.
     *
     * \a backward is an InfoFilter, or another filter whose state() is an InfoGaussianParams, which
     * gives the backward filter its updates; its state is replaced first by no information about
     * \a latest's mean, the filter's state after the newest step. \a fold, called as
     * <tt>fold(backward, k)</tt>, updates it with the measurements taken at step \a k's time, the
     * steps counted from 0 at front() and \a k equal to size() for \a latest's: from size() down to
     * 1, between backward steps. Between them, backwardInfoStep() carries the information to the
     * start of each step, where it is multiplied with the step's filtered %Gaussian (multiply()):
     * \f$ p(x_k \mid z_{1:N}) \propto p(x_k \mid z_{1:k}) \, p(z_{k+1:N} \mid x_k) \f$.
     *
     * \code
     * auto backward = InfoFilter{model, InfoGaussianParams<State>{}};
     * auto const smoothed = history.smoothByTwoFilters(filter.state(), backward, [&](auto & b, Eigen::Index k) {
     *     return b.update(fix(z[k]));
     * });
     * \endcode
     *
     * On an affine model with every measurement folded in, the estimates are smooth()'s to rounding.
     * The backward filter's updates are its own, linearized at its reference, the forward estimate,
     * until it has information enough to have a mean.
     *
     * \returns nothing, or the first GaussianError: of \a fold, where it returns a \c std::expected,
     *          or GaussianError::Singular where a step's filtered covariance or the combination
     *          has no inverse, leaving the steps before it as they were
     */
    template <typename Backward, typename Fold>
        requires std::is_same_v<
            std::remove_cvref_t<decltype(std::declval<Backward &>().state())>,
            InfoGaussianParams<Space_, Scalar_>>
    [[nodiscard]] std::expected<void, GaussianError>
    smoothByTwoFilters(GaussianType const & latest, Backward & backward, Fold && fold)
    {
        using InfoType = InfoGaussianParams<Space_, Scalar_>;
        Index const n = latest.differenceDimension();
        backward.state() = InfoType{
            latest.space(),
            latest.mean(),
            GaussianType::MatrixType::Zero(n, n),
            GaussianType::DifferenceVectorType::Zero(n)
        };
        auto const take = [&](Index k) -> std::expected<void, GaussianError> {
            using Outcome = decltype(fold(backward, k));
            if constexpr (std::is_void_v<Outcome>)
            {
                fold(backward, k);
            }
            else
            {
                auto outcome = fold(backward, k);
                if (!outcome)
                {
                    return std::unexpected{GaussianError(outcome.error())};
                }
            }
            return {};
        };
        Index k = size();
        if (auto const taken = take(k); !taken)
        {
            return taken;
        }
        for (auto step = m_steps.rbegin(); step != m_steps.rend(); ++step)
        {
            backward.state() = backwardInfoStep(step->joint, std::as_const(backward.state()));
            std::expected<InfoType, GaussianError> const forward = toInfo(step->joint.filtered);
            if (!forward)
            {
                return std::unexpected{forward.error()};
            }
            std::expected<GaussianType, GaussianError> smoothed =
                toGaussian(multiply(*forward, std::as_const(backward.state())));
            if (!smoothed)
            {
                return std::unexpected{smoothed.error()};
            }
            step->smoothed = *std::move(smoothed);
            --k;
            if (k > 0)
            {
                if (auto const taken = take(k); !taken)
                {
                    return taken;
                }
            }
        }
        return {};
    }

    /** Drops every step, keeping the lag. */
    void
    clear()
    {
        m_steps.clear();
    }

private:

    ListType m_steps;  ///< the steps, oldest first
    Index m_lag = 0;   ///< the most steps kept, or zero to keep every step
};

}  // namespace Emrys
