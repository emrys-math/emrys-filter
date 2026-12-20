#pragma once

/** \file
 * Variance and StandardDeviation: the spread of a zero-mean %Gaussian on each axis, given by name as one scalar for
 * every axis or a vector of one entry per axis, so that a variance is never read as a standard deviation (decisions.md
 * [zero-mean-gaussians]). Each form of the %Gaussian takes one as its only argument, and on() and onEach() take one in
 * a Product and in additiveNoise(); internal::diagonalFrom() gives the diagonal each of them holds. Read
 * Allocation.h next.
 */

#include <concepts>
#include <type_traits>

#include <Eigen/Core>

#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>

namespace Emrys
{

namespace internal
{

/** Whether \a T is a plain column vector of a RealScalar, as Variance and StandardDeviation hold one entry per axis. */
template <typename T>
concept PlainColumnVector =
    requires { typename T::PlainObject; } && std::is_same_v<T, typename T::PlainObject>
    && std::derived_from<T, Eigen::MatrixBase<T>> && T::ColsAtCompileTime == 1 && RealScalar<typename T::Scalar>;

/** What a Variance or a StandardDeviation holds: a RealScalar, the same on every axis, or a PlainColumnVector, one
 * entry per axis.
 */
template <typename T>
concept VarianceValue = RealScalar<T> || PlainColumnVector<T>;

/** Whether \a T is a vector expression of a matrix or an array, with one column, however qualified: what Variance and
 * StandardDeviation take a vector from.
 */
template <typename T>
concept ColumnExpression =
    requires { typename CrtpDerived<T>; } && std::derived_from<std::remove_cvref_t<T>, Eigen::DenseBase<CrtpDerived<T>>>
    && std::remove_cvref_t<T>::ColsAtCompileTime == 1;

/** The plain column vector of the entries of \a T, a vector expression of a matrix or an array. */
template <typename T>
using PlainColumnOf = Eigen::Matrix<
    typename std::remove_cvref_t<T>::Scalar,
    std::remove_cvref_t<T>::RowsAtCompileTime,
    1,
    Eigen::ColMajor,
    std::remove_cvref_t<T>::MaxRowsAtCompileTime,
    1>;

/** Whether a Variance or a StandardDeviation holding \a X is built from \a V: a scalar from a value that converts to
 * it, and a vector from a vector expression.
 */
template <typename X, typename V>
concept HeldAs =
    (RealScalar<X> && std::is_convertible_v<V const &, X>) || (PlainColumnVector<X> && ColumnExpression<V>);

/** \returns \a given as an \a X: the scalar itself, or the entries of a vector expression as a plain column vector */
template <typename X, typename V>
[[nodiscard]] X
heldValue(V const & given)
{
    if constexpr (RealScalar<X>)
    {
        return X(given);
    }
    else
    {
        return X(given.matrix());
    }
}

/** \returns whether no entry of \a value, a scalar or a vector, is negative or not a number */
template <typename X>
[[nodiscard]] bool
nonnegative(X const & value)
{
    if constexpr (RealScalar<X>)
    {
        return value >= X(0);
    }
    else
    {
        return (value.array() >= typename X::Scalar(0)).all();
    }
}

}  // namespace internal

/** \ingroup Core
 * \brief The variance of a zero-mean %Gaussian on each axis, named so that it is not read as a standard deviation: a
 * scalar \f$ s \f$, the covariance \f$ s I \f$, or a vector \f$ v \f$, the diagonal covariance
 * \f$ \mathrm{diag}(v) \f$ (decisions.md [zero-mean-gaussians]).
 *
 * <tt>GaussianParams<Bias>{Variance{1e-4}}</tt> is the zero-mean %Gaussian over \c Bias with the covariance
 * \f$ 10^{-4} I \f$, and <tt>on<Bias>(Variance{1e-4})</tt> is the same %Gaussian as a factor of a Product or a part of
 * additiveNoise(), sized by the block it is placed on. A vector is given as an Eigen vector, or a vector expression of
 * a matrix or an array, such as <tt>Variance{sigmas.array().square()}</tt>, and is held as a plain column vector. No
 * entry may be negative, which the constructor asserts. A scalar is the variance itself, a \c double for an integer.
 *
 * \tparam X  a scalar, or a plain column vector of one entry per axis
 *
 * \sa StandardDeviation
 */
template <internal::VarianceValue X>
struct Variance
{
    X value;  ///< the variance on every axis, or one per axis

    /** \a given, a scalar or a vector expression, held as \a X. */
    template <typename V>
        requires internal::HeldAs<X, V>
    explicit Variance(V const & given)
        : value{internal::heldValue<X>(given)}
    {
        EMRYS_FILTER_ASSERT(internal::nonnegative(value) && "a variance is not negative");
    }
};

/** \ingroup Core
 * \brief The standard deviation of a zero-mean %Gaussian on each axis, named so that it is not read as a variance: a
 * scalar \f$ \sigma \f$, the covariance \f$ \sigma^2 I \f$, or a vector \f$ v \f$, the diagonal covariance of the
 * squares of its entries (decisions.md [zero-mean-gaussians]).
 *
 * It is taken wherever a Variance is: <tt>on<Range>(StandardDeviation{1.0})</tt> is the range's noise of one unit,
 * and <tt>SqrtGaussianParams<Bias>{StandardDeviation{sigmas}}</tt> holds \a sigmas as its root, not their squares'
 * roots. No entry may be negative, which the constructor asserts.
 *
 * \tparam X  a scalar, or a plain column vector of one entry per axis
 *
 * \sa Variance
 */
template <internal::VarianceValue X>
struct StandardDeviation
{
    X value;  ///< the standard deviation on every axis, or one per axis

    /** \a given, a scalar or a vector expression, held as \a X. */
    template <typename V>
        requires internal::HeldAs<X, V>
    explicit StandardDeviation(V const & given)
        : value{internal::heldValue<X>(given)}
    {
        EMRYS_FILTER_ASSERT(internal::nonnegative(value) && "a standard deviation is not negative");
    }
};

/// \cond DEDUCTION_GUIDES
template <typename V>
    requires std::is_arithmetic_v<V>
Variance(V) -> Variance<internal::DeducedScalar<V>>;

template <typename V>
    requires(RealScalar<V> && !std::is_arithmetic_v<V> && !internal::ColumnExpression<V>)
Variance(V) -> Variance<V>;

template <internal::ColumnExpression V>
Variance(V) -> Variance<internal::PlainColumnOf<V>>;

template <typename V>
    requires std::is_arithmetic_v<V>
StandardDeviation(V) -> StandardDeviation<internal::DeducedScalar<V>>;

template <typename V>
    requires(RealScalar<V> && !std::is_arithmetic_v<V> && !internal::ColumnExpression<V>)
StandardDeviation(V) -> StandardDeviation<V>;

template <internal::ColumnExpression V>
StandardDeviation(V) -> StandardDeviation<internal::PlainColumnOf<V>>;

/// \endcond

namespace internal
{

/** Whether \a T is a Variance. */
template <typename T>
inline constexpr bool isVariance = false;

/** Whether \a T is a StandardDeviation. */
template <typename T>
inline constexpr bool isStandardDeviation = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename X>
inline constexpr bool isVariance<Variance<X>>{true};

template <typename X>
inline constexpr bool isStandardDeviation<StandardDeviation<X>>{true};

/// \endcond

/** Whether \a T, however qualified, is a Variance or a StandardDeviation. */
template <typename T>
concept VarianceArgument = isVariance<std::remove_cvref_t<T>> || isStandardDeviation<std::remove_cvref_t<T>>;

/** Whether \a T is a Variance or a StandardDeviation that holds one scalar for every axis. */
template <typename T>
inline constexpr bool holdsScalar = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <VarianceArgument T>
inline constexpr bool holdsScalar<T> = RealScalar<std::remove_cvref_t<decltype(std::declval<T const &>().value)>>;

/// \endcond

/** The scalar of \a X, what a Variance or a StandardDeviation holds: the scalar itself, or a vector's. */
template <typename X>
struct VarianceScalarOf
{
    /** The scalar itself. */
    using type = X;
};

/** A vector's scalar. */
template <PlainColumnVector X>
struct VarianceScalarOf<X>
{
    /** The vector's scalar. */
    using type = typename X::Scalar;
};

/** The scalar of what the Variance or StandardDeviation \a T holds. */
template <VarianceArgument T>
using VarianceScalar = typename VarianceScalarOf<std::remove_cvref_t<decltype(std::declval<T const &>().value)>>::type;

/** What internal::diagonalFrom() gives of a Variance or a StandardDeviation, the diagonal that a form of the %Gaussian
 * holds.
 */
enum class DiagonalOf
{
    variances,           ///< \f$ \sigma_i^2 \f$, a covariance
    standardDeviations,  ///< \f$ \sigma_i \f$, a root of the covariance
    precisions,          ///< \f$ 1 / \sigma_i^2 \f$, a precision
    precisionRoots       ///< \f$ 1 / \sigma_i \f$, a root of the precision
};

/** \returns the diagonal \a What of \a given, a Variance or a StandardDeviation, over \a n axes, in \a Scalar: a
 * scalar repeated on every axis, or a vector's entries, of which there are \a n. A standard deviation given is a
 * root's entry as it is, and a variance given is a covariance's; the other is computed from it. A precision needs every
 * entry positive, which is asserted.
 */
template <DiagonalOf What, typename Scalar, int Size, int MaxSize, VarianceArgument T>
[[nodiscard]] Eigen::DiagonalMatrix<Scalar, Size, MaxSize>
diagonalFrom(T const & given, Eigen::Index n)
{
    constexpr bool Deviations = isStandardDeviation<std::remove_cvref_t<T>>;
    if constexpr (!holdsScalar<T>)
    {
        EMRYS_FILTER_ASSERT(
            given.value.size() == n && "a Variance or a StandardDeviation of a vector has an entry per axis"
        );
    }
    auto entries = uninitialized<Eigen::Matrix<Scalar, Size, 1, Eigen::ColMajor, MaxSize, 1>>();
    entries.resize(n);
    for (Eigen::Index i = 0; i < n; ++i)
    {
        Scalar const entry = [&] {
            if constexpr (holdsScalar<T>)
            {
                return Scalar(given.value);
            }
            else
            {
                return Scalar(given.value(i));
            }
        }();
        if constexpr (What == DiagonalOf::variances)
        {
            entries(i) = Deviations ? Scalar(entry * entry) : entry;
        }
        else if constexpr (What == DiagonalOf::standardDeviations)
        {
            entries(i) = Deviations ? entry : Scalar(Eigen::numext::sqrt(entry));
        }
        else
        {
            EMRYS_FILTER_ASSERT(
                entry > Scalar(0) && "an information form takes a positive variance or standard deviation"
            );
            if constexpr (What == DiagonalOf::precisions)
            {
                entries(i) = Scalar(1) / (Deviations ? Scalar(entry * entry) : entry);
            }
            else
            {
                entries(i) = Scalar(1) / (Deviations ? entry : Scalar(Eigen::numext::sqrt(entry)));
            }
        }
    }
    return Eigen::DiagonalMatrix<Scalar, Size, MaxSize>(entries);
}

}  // namespace internal

}  // namespace Emrys
