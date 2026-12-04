#pragma once

/** \file
 * FixedGain, a gain that an update applies as it is given, where a Kalman update computes its own from the prior's
 * covariance; fixedGain(), which makes one from a matrix over the whole state or from Rows, a matrix per block of the
 * state; and the observe() that takes a gain in a method's place, whose measurement a FixedGainFilter's update takes
 * (roadmap step 17zm). steadyState() computes the gain a Kalman filter converges to, and alphaBeta() gives the gains
 * of the tracking literature. Read SteadyState.h next.
 */

#include <cstddef>
#include <functional>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Models/Linearization.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

/** Whether \a T is a block of a gain's Rows: a matrix placed on a block of the state by on(). */
template <typename T>
inline constexpr bool isRowsBlock = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <MatrixExpression M, typename Path>
inline constexpr bool isRowsBlock<OnPath<M, Path>>{true};
/// \endcond

}  // namespace internal

/** \ingroup Models
 * \brief A gain by its rows: a matrix per block of the state corrected, each placed by tag path with on(), as
 * affineIn() gives a linear measurement model's matrix by its columns.
 *
 * The correction of block \f$ b \f$ is \f$ K_b r \f$ for the residual \f$ r \f$, so each matrix has a row per
 * difference coordinate of its block and a column per coordinate of the residual. A block that is not named is not
 * corrected, and the state may hold blocks the gain does not know of.
 *
 * \code
 * // an alpha-beta filter's gain: the position by alpha, the velocity by beta over the step
 * auto const gain = fixedGain(Rows{on<Position>(alpha * Eigen::Matrix2d::Identity()),
 *                                  on<Velocity>(beta / dt * Eigen::Matrix2d::Identity())});
 * \endcode
 *
 * \tparam Placed  the matrices, as on() returns them
 *
 * \sa fixedGain(), FixedGain
 */
template <typename... Placed>
    requires(sizeof...(Placed) > 0 && (internal::isRowsBlock<Placed> && ...))
class Rows
{
public:

    /// the scalar of the first block's matrix, which the others share
    using Scalar = typename decltype(std::declval<std::tuple_element_t<0, std::tuple<Placed...>>>().value)::Scalar;

    /** The gain whose rows are \a placed. */
    explicit Rows(Placed... placed)
        : m_placed{std::move(placed)...}
    {}

    /** \returns the matrices, as placed */
    [[nodiscard]] std::tuple<Placed...> const &
    placed() const
    {
        return m_placed;
    }

private:

    std::tuple<Placed...> m_placed;  ///< the matrices, as placed
};

namespace internal
{

/** What a FixedGain holds in place of an innovation covariance it was not given. */
struct NoInnovationCovariance
{};

/** The innovation covariance \f$ S \f$ a FixedGain was given, factorized once, so that an update's NIS is one
 * forward substitution and its log-likelihood needs no logarithm.
 *
 * The factor is a plain matrix, not an \c Eigen::LLT, so that one the compiler computed, as
 * steadyStateAtCompileTime() does, is a constant like the rest of the gain.
 */
template <typename Matrix>
struct FactorizedInnovation
{
    using Scalar = typename Matrix::Scalar;  ///< the scalar type

    /** \a covariance, of which only the lower triangle is read, with its Cholesky factorization by Eigen. */
    explicit FactorizedInnovation(Matrix covariance)
        : FactorizedInnovation{Eigen::LLT<Matrix>{covariance}, std::move(covariance)}
    {}

    /** \a covariance, with \a lowerFactor its Cholesky factor \f$ L \f$, \f$ S = L L^T \f$, if \a definite, and
     * \a logOfDeterminant \f$ \log |S| \f$, or NaN if not: a factorization computed elsewhere.
     */
    constexpr FactorizedInnovation(Matrix covariance, Matrix lowerFactor, bool definite, Scalar logOfDeterminant)
        : cov{std::move(covariance)}
        , lower{std::move(lowerFactor)}
        , positiveDefinite{definite}
        , logDeterminant{logOfDeterminant}
    {}

    Matrix cov;             ///< \f$ S \f$
    Matrix lower;           ///< its Cholesky factor \f$ L \f$, zero above the diagonal, if positiveDefinite
    bool positiveDefinite;  ///< whether \f$ S \f$ is positive definite, so that \f$ L \f$ is its factor
    Scalar logDeterminant;  ///< \f$ \log |S| \f$, or NaN if the factorization failed

private:

    /** \a covariance, with \a llt its factorization by Eigen. */
    FactorizedInnovation(Eigen::LLT<Matrix> const & llt, Matrix covariance)
        : FactorizedInnovation{
              std::move(covariance),
              Matrix{llt.matrixL()},
              llt.info() == Eigen::Success,
              llt.info() == Eigen::Success ? Scalar(Scalar(2) * llt.matrixLLT().diagonal().array().log().sum())
                                           : std::numeric_limits<Scalar>::quiet_NaN()
          }
    {}
};

/** Whether \a T is a Rows. */
template <typename T>
inline constexpr bool isRows = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Placed>
inline constexpr bool isRows<Rows<Placed...>>{true};

/// \endcond

/** Adds to \a correction, a difference of \a space, the rows of \a placed, a block of a gain's Rows, times
 * \a residual.
 */
template <typename Space_, MatrixExpression M, typename Path, typename Residual, typename Correction>
void
addGainRows(
    Space_ const & space,
    OnPath<M, Path> const & placed,
    Eigen::MatrixBase<Residual> const & residual,
    Correction & correction
)
{
    auto block = Emrys::diffBlock<Path>(space, correction);
    EMRYS_FILTER_ASSERT(
        placed.value.rows() == block.rows() && placed.value.cols() == residual.size()
        && "a gain's rows on a block have a row per difference coordinate of the block and a column per coordinate "
           "of the residual"
    );
    block += placed.value * residual;
}

/** \returns the correction \f$ K r \f$ of a state in \a space for the residual \a residual, by \a gain, a matrix
 * over the whole state's differences
 */
template <typename Scalar, typename Space_, MatrixExpression Gain, typename Residual>
[[nodiscard]] DifferenceVector<Space_, Scalar>
gainTimes([[maybe_unused]] Space_ const & space, Gain const & gain, Eigen::MatrixBase<Residual> const & residual)
{
    EMRYS_FILTER_ASSERT(
        gain.rows() == differenceDimension(space) && gain.cols() == residual.size()
        && "a gain has a row per difference coordinate of the state and a column per coordinate of the residual"
    );
    DifferenceVector<Space_, Scalar> correction = gain * residual;
    return correction;
}

/** \returns the correction of a state in \a space for the residual \a residual, by \a rows, a gain by its rows:
 * zero in every block they do not name
 */
template <typename Scalar, typename Space_, typename... Placed, typename Residual>
[[nodiscard]] DifferenceVector<Space_, Scalar>
gainTimes(Space_ const & space, Rows<Placed...> const & rows, Eigen::MatrixBase<Residual> const & residual)
{
    DifferenceVector<Space_, Scalar> correction = DifferenceVector<Space_, Scalar>::Zero(differenceDimension(space));
    std::apply(
        [&](auto const &... placed) {
            (addGainRows(space, placed, residual, correction), ...);
        },
        rows.placed()
    );
    return correction;
}

}  // namespace internal

/** \ingroup Models
 * \brief A fixed gain \f$ K \f$: what a FixedGainFilter's update multiplies the residual by, given once rather than
 * computed from a covariance at each update, with the innovation covariance \f$ S \f$ it was designed with, if
 * there is one.
 *
 * The update is \f$ x \leftarrow x \boxplus K (z \boxminus h(x)) \f$. With \f$ S \f$, factorized when the gain is
 * made, the update also gives the NIS \f$ r^T S^{-1} r \f$ and the observation's log-likelihood
 * \f$ \log \mathcal{N}(r; 0, S) \f$, and a Gate can refuse a measurement by its NIS. They are the statistics of the
 * filter the gain was designed for, in its steady state: steadyState() returns the gain with the innovation
 * covariance a Kalman filter converges to. A gain given without \f$ S \f$, such as one set by coefficients alone,
 * has neither statistic.
 *
 * fixedGain() makes one, and <tt>observe(gain, model, z)</tt> the measurement that carries it.
 *
 * \tparam Gain           \f$ K \f$: a plain matrix with a row per difference coordinate of the state and a column
 *                        per coordinate of the residual, or Rows, a matrix per block
 * \tparam InnovationCov  the plain matrix type of \f$ S \f$, or internal::NoInnovationCovariance
 *
 * \sa fixedGain(), steadyState(), alphaBeta(), FixedGainFilter
 */
template <typename Gain, typename InnovationCov = internal::NoInnovationCovariance>
class FixedGain
{
public:

    using GainType = Gain;                   ///< \f$ K \f$, a matrix or Rows
    using Scalar = typename Gain::Scalar;    ///< the scalar type
    using InnovationMatrix = InnovationCov;  ///< the type of \f$ S \f$, or internal::NoInnovationCovariance

    /// whether the gain was given its innovation covariance, and so gives the NIS and the log-likelihood
    static constexpr bool HasInnovationCovariance = !std::is_same_v<InnovationCov, internal::NoInnovationCovariance>;

    /** The gain \a gain, with no innovation covariance. */
    constexpr explicit FixedGain(Gain gain)
        requires(!HasInnovationCovariance)
        : m_gain{std::move(gain)}
    {}

    /** The gain \a gain with the innovation covariance \a innovationCovariance, of which only the lower triangle
     * is read, factorized here. If it is not positive definite, an update by this gain returns
     * GaussianError::NotPositiveDefinite.
     */
    FixedGain(Gain gain, InnovationCov innovationCovariance)
        requires HasInnovationCovariance
        : m_gain{std::move(gain)}
        , m_innovation{std::move(innovationCovariance)}
    {}

    /** The gain \a gain with the innovation covariance and its factorization \a innovation, computed elsewhere, as
     * steadyState() and steadyStateAtCompileTime() compute them.
     */
    constexpr FixedGain(Gain gain, internal::FactorizedInnovation<InnovationCov> innovation)
        requires HasInnovationCovariance
        : m_gain{std::move(gain)}
        , m_innovation{std::move(innovation)}
    {}

    /** \returns \f$ K \f$ */
    [[nodiscard]] constexpr Gain const &
    gain() const
    {
        return m_gain;
    }

    /** \returns \f$ S \f$; only its lower triangle is guaranteed to be read */
    [[nodiscard]] constexpr InnovationCov const &
    innovationCovarianceLower() const
        requires HasInnovationCovariance
    {
        return m_innovation.cov;
    }

    /** \returns whether \f$ S \f$ is positive definite, so that an update by this gain has its statistics */
    [[nodiscard]] constexpr bool
    factorized() const
        requires HasInnovationCovariance
    {
        return m_innovation.positiveDefinite;
    }

    /** \returns the NIS and the log-determinant of \a residual under \f$ S \f$, which must be factorized() */
    template <typename Residual>
    [[nodiscard]] internal::InnovationStatistics<Scalar>
    statistics(Eigen::MatrixBase<Residual> const & residual) const
        requires HasInnovationCovariance
    {
        EMRYS_FILTER_ASSERT(factorized() && "the innovation covariance must be positive definite");
        EMRYS_FILTER_ASSERT(
            residual.size() == m_innovation.cov.rows()
            && "the innovation covariance has a row per coordinate of the residual"
        );
        typename Residual::PlainObject whitened = residual;
        m_innovation.lower.template triangularView<Eigen::Lower>().solveInPlace(whitened);
        return {whitened.squaredNorm(), m_innovation.logDeterminant};
    }

private:

    /** What holds \f$ S \f$, or nothing. */
    using Innovation = std::conditional_t<
        HasInnovationCovariance,
        internal::FactorizedInnovation<InnovationCov>,
        internal::NoInnovationCovariance>;

    Gain m_gain;                                             ///< \f$ K \f$
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Innovation m_innovation;  ///< \f$ S \f$ and its factorization, or nothing
};

/** \ingroup Models
 * \returns the FixedGain of \a gain, a matrix \f$ K \f$ with a row per difference coordinate of the state it will
 * correct and a column per coordinate of the residual, with no innovation covariance. The sizes are checked against
 * the state's space and the measurement's when an update applies it. Given a plain fixed-size matrix that is a
 * constant, the gain is a constant too: <tt>constexpr auto gain = fixedGain(k);</tt>.
 */
template <MatrixExpression K>
[[nodiscard]] constexpr auto
fixedGain(K && gain)
{
    using Plain = typename internal::CrtpDerived<K>::PlainObject;
    return FixedGain<Plain>{Plain{std::forward<K>(gain)}};
}

/** \ingroup Models
 * \returns the FixedGain of \a gain, as fixedGain(gain) takes it, with the innovation covariance
 * \a innovationCovariance \f$ S \f$ that the gain was designed with, of which only the lower triangle is read: an
 * update by it gives the NIS and the log-likelihood, and takes a Gate.
 */
template <MatrixExpression K, MatrixExpression S>
[[nodiscard]] auto
fixedGain(K && gain, S && innovationCovariance)
{
    using Plain = typename internal::CrtpDerived<K>::PlainObject;
    using Cov = typename internal::CrtpDerived<S>::PlainObject;
    return FixedGain<Plain, Cov>{Plain{std::forward<K>(gain)}, Cov{std::forward<S>(innovationCovariance)}};
}

/** \ingroup Models
 * \returns the FixedGain of \a rows, a matrix per block of the state (see Rows), with no innovation covariance
 */
template <typename... Placed>
[[nodiscard]] auto
fixedGain(Rows<Placed...> rows)
{
    return FixedGain<Rows<Placed...>>{std::move(rows)};
}

/** \ingroup Models
 * \returns the FixedGain of \a rows, a matrix per block of the state (see Rows), with the innovation covariance
 * \a innovationCovariance, as fixedGain(gain, innovationCovariance) takes it
 */
template <typename... Placed, MatrixExpression S>
[[nodiscard]] auto
fixedGain(Rows<Placed...> rows, S && innovationCovariance)
{
    using Cov = typename internal::CrtpDerived<S>::PlainObject;
    return FixedGain<Rows<Placed...>, Cov>{std::move(rows), Cov{std::forward<S>(innovationCovariance)}};
}

namespace internal
{

/** A FixedGain held by reference in a method's place: what <tt>observe(std::cref(gain), model, z)</tt> holds, so
 * that an update copies neither the gain nor the factorization of its innovation covariance. Valid while the gain
 * is.
 */
template <typename Gain, typename InnovationCov>
struct FixedGainReference
{
    FixedGain<Gain, InnovationCov> const * gain;  ///< the gain
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Gain, typename InnovationCov>
inline constexpr bool isFixedGain<FixedGain<Gain, InnovationCov>>{true};

template <typename Gain, typename InnovationCov>
inline constexpr bool isFixedGain<FixedGainReference<Gain, InnovationCov>>{true};

/// \endcond

/** \returns the gain \a held, a measurement's, which holds it by copy */
template <typename Gain, typename InnovationCov>
[[nodiscard]] FixedGain<Gain, InnovationCov> const &
gainOf(FixedGain<Gain, InnovationCov> const & held)
{
    // NOLINTNEXTLINE(bugprone-return-const-ref-from-parameter): the identity case of the overloads
    return held;
}

/** \returns the gain \a held, a measurement's, refers to */
template <typename Gain, typename InnovationCov>
[[nodiscard]] FixedGain<Gain, InnovationCov> const &
gainOf(FixedGainReference<Gain, InnovationCov> const & held)
{
    return *held.gain;
}

}  // namespace internal

/** \ingroup Models
 * \returns the Measurement of \a observation, a value in the measurement space, by \a model, corrected for by the
 * fixed gain \a gain in place of a method, with the call's \a args after it as observe(method, model, observation,
 * args...) takes its inputs: what a FixedGainFilter's update takes. The update evaluates the model's function at
 * the state alone, so no method pushes a distribution through it. The gain is held by copy, or for
 * <tt>std::cref(gain)</tt> by reference to one that outlives the measurement, which copies neither \f$ K \f$ nor
 * the factorization of \f$ S \f$.
 *
 * \code
 * auto const updated = filter.update(observe(std::cref(steady->gain()), radar, z));
 * \endcode
 */
template <typename Gain, typename InnovationCov, typename M, MatrixExpression Z, typename... Args>
    requires MeasurementModel<std::unwrap_ref_decay_t<M>>
[[nodiscard]] auto
observe(FixedGain<Gain, InnovationCov> gain, M && model, Z && observation, Args &&... args)
{
    using Stored = std::unwrap_ref_decay_t<M>;
    using Observation = typename internal::CrtpDerived<Z>::PlainObject;
    return Observed<FixedGain<Gain, InnovationCov>, Stored, Observation, std::unwrap_ref_decay_t<Args>...>{
        std::move(gain),
        std::forward<M>(model),
        std::forward<Z>(observation),
        std::forward<Args>(args)...
    };
}

/** \ingroup Models
 * \returns the Measurement of \a observation by \a model with the fixed gain \a gain held by reference, as
 * observe(gain, model, observation, args...) makes it with a copy
 */
template <typename Gain, typename InnovationCov, typename M, MatrixExpression Z, typename... Args>
    requires MeasurementModel<std::unwrap_ref_decay_t<M>>
[[nodiscard]] auto
observe(
    std::reference_wrapper<FixedGain<Gain, InnovationCov> const> gain,
    M && model,
    Z && observation,
    Args &&... args
)
{
    using Stored = std::unwrap_ref_decay_t<M>;
    using Observation = typename internal::CrtpDerived<Z>::PlainObject;
    using Held = internal::FixedGainReference<Gain, InnovationCov>;
    return Observed<Held, Stored, Observation, std::unwrap_ref_decay_t<Args>...>{
        Held{&gain.get()},
        std::forward<M>(model),
        std::forward<Z>(observation),
        std::forward<Args>(args)...
    };
}

}  // namespace Emrys
