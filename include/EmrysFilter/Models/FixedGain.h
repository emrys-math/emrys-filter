#pragma once

/** \file
 * The measurement a FixedGainFilter's update takes (#18): Rows, a gain given a matrix per block of the
 * state; GainMeasurement, an observation with the gain \f$ K \f$ that corrects for it and, where the gain was
 * designed with one, the factorization of the innovation covariance \f$ S \f$; and the observe() overloads that
 * make one, observe(K, model, z) and observe(K, factoredS, model, z). A gain measurement is not a Measurement, so
 * every other filter's update refuses it. steadyState() computes the gain a Kalman filter converges to, and
 * alphaBeta() gives the gains of the tracking literature. Read SteadyState.h next.
 */

#include <cstddef>
#include <functional>
#include <tuple>
#include <type_traits>
#include <utility>

#include <Eigen/Core>

#include <EmrysFilter/Core/Cholesky.h>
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
 * affine() gives a linear measurement model's matrix by its columns.
 *
 * The correction of block \f$ b \f$ is \f$ K_b r \f$ for the residual \f$ r \f$, so each matrix has a row per
 * difference coordinate of its block and a column per coordinate of the residual. A block that is not named is not
 * corrected, and the state may hold blocks the gain does not know of.
 *
 * \code
 * // an alpha-beta filter's gain: the position by alpha, the velocity by beta over the step
 * auto const gain = Rows{on<Position>(alpha * Eigen::Matrix2d::Identity()),
 *                        on<Velocity>(beta / dt * Eigen::Matrix2d::Identity())};
 * filter.update(observe(gain, radar, z));
 * \endcode
 *
 * \tparam Placed  the matrices, as on() returns them
 *
 * \sa observe(K, model, z), alphaBeta(), FixedGainFilter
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

/** What a GainMeasurement holds in place of the factorization of an innovation covariance it was not given. */
struct NoInnovationFactor
{};

/** What a GainMeasurement holds of a gain argument of the decayed type \a K: a plain matrix for a matrix or an
 * expression, the Rows for a Rows.
 */
template <typename K>
struct HeldGainOf
{};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename K>
    requires MatrixExpression<K>
struct HeldGainOf<K>
{
    using type = typename CrtpDerived<K>::PlainObject;  ///< the plain matrix
};

template <typename... Placed>
struct HeldGainOf<Rows<Placed...>>
{
    using type = Rows<Placed...>;  ///< the Rows
};

template <typename T>
    requires(isRows<std::remove_const_t<T>> || MatrixExpression<T>)
struct HeldGainOf<std::reference_wrapper<T>>
{
    using type = std::remove_const_t<T> const &;  ///< a reference to the gain, for std::cref()
};

/// \endcond

/** What a GainMeasurement holds of a factorization argument of the decayed type \a F: the CholeskyFactorization,
 * or a reference to it for std::cref().
 */
template <typename F>
struct HeldFactorOf
{};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Matrix>
struct HeldFactorOf<CholeskyFactorization<Matrix>>
{
    using type = CholeskyFactorization<Matrix>;  ///< the factorization
};

template <typename Matrix>
struct HeldFactorOf<std::reference_wrapper<CholeskyFactorization<Matrix> const>>
{
    using type = CholeskyFactorization<Matrix> const &;  ///< a reference to the factorization
};

template <typename Matrix>
struct HeldFactorOf<std::reference_wrapper<CholeskyFactorization<Matrix>>>
{
    using type = CholeskyFactorization<Matrix> const &;  ///< a reference to the factorization
};

/// \endcond

/** What observe() takes as a gain: a matrix, an expression, or Rows, or std::cref() of a matrix or Rows. */
template <typename K>
concept GainArgument = requires { typename HeldGainOf<std::decay_t<K>>::type; };

/** What observe() takes as the factorization of an innovation covariance: a CholeskyFactorization, or std::cref()
 * of one.
 */
template <typename F>
concept InnovationFactorArgument = requires { typename HeldFactorOf<std::decay_t<F>>::type; };

/** \returns \a value */
template <typename T>
[[nodiscard]] T const &
unwrapped(T const & value)
{
    return value;
}

/** \returns what \a value refers to */
template <typename T>
[[nodiscard]] T const &
unwrapped(std::reference_wrapper<T> const & value)
{
    return value.get();
}

/** \returns \a factor, a factorization or a reference to one, which must be of a positive definite matrix */
template <typename F>
[[nodiscard]] F &&
checkedFactor(F && factor)
{
    EMRYS_FILTER_ASSERT(
        unwrapped(factor).isPositiveDefinite()
        && "the innovation covariance given with a gain must be positive definite: check isPositiveDefinite() "
           "where it is factorized"
    );
    return std::forward<F>(factor);
}

}  // namespace internal

/** \ingroup Models
 * \brief An observation with the fixed gain that corrects for it: what a FixedGainFilter's update takes, as
 * observe(K, model, z) and observe(K, factoredS, model, z) make it.
 *
 * It holds the observation of the model with the call's inputs, as an Observed with no method, since the update
 * evaluates the model's function at the estimate alone; the gain \f$ K \f$, a plain matrix with a row per difference
 * coordinate of the state and a column per coordinate of the residual, or Rows, a matrix per block; and, where the
 * gain was designed with an innovation covariance \f$ S \f$, its CholeskyFactorization, which gives the update the
 * NIS. The gain and the factorization are held by copy, or for std::cref() by reference to ones that outlive the
 * measurement.
 *
 * It is not a Measurement: no other filter's update takes it, and a FixedGainFilter's takes nothing else.
 *
 * \tparam Gain         \f$ K \f$ as held: a plain matrix, a Rows, or a const reference to either
 * \tparam Factor       the factorization of \f$ S \f$ as held, a const reference to one, or
 *                      internal::NoInnovationFactor
 * \tparam Observation  the observation, an Observed with internal::NoMethod
 *
 * \sa observe(K, model, z), FixedGainFilter
 */
template <typename Gain, typename Factor, typename Observation>
class GainMeasurement
{
public:

    using GainType = std::remove_cvref_t<Gain>;                     ///< \f$ K \f$: a plain matrix or Rows
    using FactorType = std::remove_cvref_t<Factor>;                 ///< the factorization's type, or nothing
    using ObservedType = Observation;                               ///< the observation, with no method
    using ModelType = typename Observation::ModelType;              ///< the measurement model's type
    using ObservationType = typename Observation::ObservationType;  ///< the observed value's type

    /// whether the gain was given the factorization of its innovation covariance, and so gives the NIS
    static constexpr bool HasInnovationCovariance = !std::is_same_v<FactorType, internal::NoInnovationFactor>;

    static_assert(
        std::is_same_v<typename Observation::FormType, updates::Standard>,
        "a fixed gain's update writes no covariance, so it takes no covariance update form"
    );
    static_assert(
        !internal::hasInnovationRepair<Observation>,
        "a fixed gain's update factorizes no innovation covariance, so it takes no repair of one"
    );
    static_assert(
        !internal::hasConsider<Observation>,
        "a fixed gain already says how much each block is corrected: leave a block out of the gain's Rows, or zero "
        "its rows, in place of consider()"
    );

    /** The observation \a observed, corrected for by the gain \a gain, with the factorization \a factor of its
     * innovation covariance or nothing.
     */
    template <typename K, typename F>
    GainMeasurement(K && gain, F && factor, Observation observed)
        : m_gain(std::forward<K>(gain))
        , m_factor(std::forward<F>(factor))
        , m_observed{std::move(observed)}
    {}

    /** \returns \f$ K \f$ */
    [[nodiscard]] GainType const &
    gain() const
    {
        return m_gain;
    }

    /** \returns the factorization of the innovation covariance \f$ S \f$ */
    [[nodiscard]] FactorType const &
    innovationCholesky() const
        requires HasInnovationCovariance
    {
        return m_factor;
    }

    /** \returns the observation, with its model and the call's inputs */
    [[nodiscard]] Observation const &
    observed() const
    {
        return m_observed;
    }

private:

    Gain m_gain;                                     ///< \f$ K \f$, or a reference to it
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Factor m_factor;  ///< the factorization of \f$ S \f$, a reference, or nothing
    Observation m_observed;                          ///< the observation
};

namespace internal
{

/** Whether \a T is a GainMeasurement. */
template <typename T>
inline constexpr bool isGainMeasurement = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Gain, typename Factor, typename Observation>
inline constexpr bool isGainMeasurement<GainMeasurement<Gain, Factor, Observation>>{true};

/// \endcond

/** \returns the GainMeasurement of \a observation by \a model, with the gain \a gain, the factorization \a factor or
 * nothing, and the call's \a args
 */
template <typename Factor, typename K, typename F, typename M, typename Z, typename... Args>
[[nodiscard]] auto
gainMeasurement(K && gain, F && factor, M && model, Z && observation, Args &&... args)
{
    using Stored = std::unwrap_ref_decay_t<M>;
    using Value = typename CrtpDerived<Z>::PlainObject;
    using Observation = Observed<NoMethod, Stored, Value, std::unwrap_ref_decay_t<Args>...>;
    using Gain = typename HeldGainOf<std::decay_t<K>>::type;
    return GainMeasurement<Gain, Factor, Observation>{
        std::forward<K>(gain),
        std::forward<F>(factor),
        Observation{NoMethod{}, std::forward<M>(model), std::forward<Z>(observation), std::forward<Args>(args)...}
    };
}

}  // namespace internal

/** \ingroup Models
 * \returns the GainMeasurement of \a observation, a value in the measurement space, by \a model, corrected for by the
 * fixed gain \a gain, with the call's \a args after it as observe(method, model, observation, args...) takes its
 * inputs: what a FixedGainFilter's update takes. The gain is a matrix with a row per difference coordinate of the
 * state and a column per coordinate of the residual, or Rows, held by copy, or for std::cref() by reference to one
 * that outlives the measurement. An update by it returns the residual, and nothing that needs a covariance.
 *
 * \code
 * filter.update(observe(Rows{on<Position>(alpha * I), on<Velocity>(beta / dt * I)}, radar, z));
 * \endcode
 */
template <typename K, typename M, MatrixExpression Z, typename... Args>
    requires internal::GainArgument<K> && MeasurementModel<std::unwrap_ref_decay_t<M>>
[[nodiscard]] auto
observe(K && gain, M && model, Z && observation, Args &&... args)
{
    return internal::gainMeasurement<internal::NoInnovationFactor>(
        std::forward<K>(gain),
        internal::NoInnovationFactor{},
        std::forward<M>(model),
        std::forward<Z>(observation),
        std::forward<Args>(args)...
    );
}

/** \ingroup Models
 * \returns the GainMeasurement of \a observation by \a model, corrected for by \a gain as observe(gain, model,
 * observation, args...) takes it, with \a factor, the CholeskyFactorization of the innovation covariance \f$ S \f$
 * the gain was designed with: an update by it also gives the NIS \f$ r^T S^{-1} r \f$, and takes a Gate. The
 * factorization must be of a positive definite matrix, which its maker checks by isPositiveDefinite() and this
 * asserts; it is held by copy, or for std::cref() by reference.
 *
 * \code
 * auto const steady = steadyState(space, motion, radar);  // a std::expected
 * filter.update(observe(std::cref(steady->gain()), std::cref(steady->innovationCholesky()), radar, z),
 *               reductions::gate(0.99));
 * \endcode
 */
template <typename K, typename F, typename M, MatrixExpression Z, typename... Args>
    requires internal::GainArgument<K> && internal::InnovationFactorArgument<F>
          && MeasurementModel<std::unwrap_ref_decay_t<M>>
[[nodiscard]] auto
observe(K && gain, F && factor, M && model, Z && observation, Args &&... args)
{
    using Factor = typename internal::HeldFactorOf<std::decay_t<F>>::type;
    return internal::gainMeasurement<Factor>(
        std::forward<K>(gain),
        internal::checkedFactor(std::forward<F>(factor)),
        std::forward<M>(model),
        std::forward<Z>(observation),
        std::forward<Args>(args)...
    );
}

}  // namespace Emrys
