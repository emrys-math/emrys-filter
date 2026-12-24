#pragma once

/** \file
 * The scaled identity, \f$ s I \f$, as a type: internal::ScaledIdentity, a diagonal matrix whose entries are one
 * scalar, which measurement noise that is equal on every axis is held as (decisions.md [diagonal-noise]), and
 * internal::ScaledIdentityExpression, the Eigen expressions that say by their type that they are one. Read Variance.h
 * next.
 */

#include <memory>
#include <type_traits>

#include <Eigen/Core>

#include <EmrysFilter/Core/Forwarding.h>

namespace Emrys::internal
{

/** Whether \a T is an Eigen expression of the identity, or of the identity times or over a scalar, as
 * <tt>Matrix::Identity()</tt> and <tt>s * Matrix::Identity()</tt> are, of any size.
 */
template <typename T>
inline constexpr bool isIdentityExpression = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Scalar, typename Plain>
inline constexpr bool isIdentityExpression<Eigen::CwiseNullaryOp<Eigen::internal::scalar_identity_op<Scalar>, Plain>>{
    true
};

template <typename A, typename B, typename Scalar, typename Plain, typename Matrix>
inline constexpr bool isIdentityExpression<Eigen::CwiseBinaryOp<
    Eigen::internal::scalar_product_op<A, B>,
    Eigen::CwiseNullaryOp<Eigen::internal::scalar_constant_op<Scalar>, Plain> const,
    Matrix>> = isIdentityExpression<std::remove_const_t<Matrix>>;

template <typename A, typename B, typename Scalar, typename Plain, typename Matrix>
inline constexpr bool isIdentityExpression<Eigen::CwiseBinaryOp<
    Eigen::internal::scalar_product_op<A, B>,
    Matrix,
    Eigen::CwiseNullaryOp<Eigen::internal::scalar_constant_op<Scalar>, Plain> const>> =
    isIdentityExpression<std::remove_const_t<Matrix>>;

template <typename A, typename B, typename Scalar, typename Plain, typename Matrix>
inline constexpr bool isIdentityExpression<Eigen::CwiseBinaryOp<
    Eigen::internal::scalar_quotient_op<A, B>,
    Matrix,
    Eigen::CwiseNullaryOp<Eigen::internal::scalar_constant_op<Scalar>, Plain> const>> =
    isIdentityExpression<std::remove_const_t<Matrix>>;

/// \endcond

/** A matrix expression that is a scaled identity by its type, however qualified: isIdentityExpression. */
template <typename T>
concept ScaledIdentityExpression = MatrixExpression<T> && isIdentityExpression<std::remove_cvref_t<T>>;

/** A ScaledIdentityExpression that is square, with its size fixed at compile time: what on(), onEach(), and
 * additiveNoise() hold as a ScaledIdentity. One of a size known only at run time may have more columns than rows, as a
 * block of affine() may, so it is held as the dense matrix it is.
 */
template <typename T>
concept SquareScaledIdentity =
    ScaledIdentityExpression<T> && std::remove_cvref_t<T>::RowsAtCompileTime != Eigen::Dynamic
    && int(std::remove_cvref_t<T>::RowsAtCompileTime) == int(std::remove_cvref_t<T>::ColsAtCompileTime);

template <typename Scalar, int Size, int MaxSize>
class ScaledIdentity;

}  // namespace Emrys::internal

/// \cond INTERNAL_SPECIALIZATIONS
/** What Eigen reads of a ScaledIdentity: a diagonal expression, copied where an expression holds it. */
template <typename Scalar_, int Size, int MaxSize>
struct Eigen::internal::traits<Emrys::internal::ScaledIdentity<Scalar_, Size, MaxSize>>
    : Eigen::internal::traits<Eigen::Matrix<Scalar_, Size, Size, Eigen::ColMajor, MaxSize, MaxSize>>
{
    using DiagonalVectorType =
        typename Eigen::Matrix<Scalar_, Size, 1, Eigen::ColMajor, MaxSize, 1>::ConstantReturnType;
    using StorageKind = Eigen::DiagonalShape;

    enum
    {
        Flags = Eigen::NoPreferredStorageOrderBit
    };
};

/// \endcond

namespace Emrys::internal
{

/** The matrix \f$ s I \f$, held as \f$ s \f$: an Eigen diagonal expression, so whatever reads a diagonal reads it, its
 * diagonal() an expression of one constant with no entries in memory. A reader that can use that the entries are equal
 * tells it by isScaledIdentity.
 *
 * \tparam Scalar_  the scalar
 * \tparam Size     the rows and columns, or Eigen::Dynamic
 * \tparam MaxSize  a bound on them, or Eigen::Dynamic
 */
template <typename Scalar_, int Size, int MaxSize = Size>
class ScaledIdentity : public Eigen::DiagonalBase<ScaledIdentity<Scalar_, Size, MaxSize>>
{
public:

    /// the scalar
    using Scalar = Scalar_;

    /// the diagonal, an expression of a constant
    using DiagonalVectorType = typename Eigen::internal::traits<ScaledIdentity>::DiagonalVectorType;

    /** The zero matrix, with no rows where the size is not fixed. */
    ScaledIdentity()
        : ScaledIdentity{Scalar(0), Size == Eigen::Dynamic ? 0 : Size}
    {}

    /** \a scale times the identity of \a n rows. */
    ScaledIdentity(Scalar scale, Eigen::Index n)
        : m_diagonal{n, 1, Eigen::internal::scalar_constant_op<Scalar>{scale}}
    {}

    /** The matrix \a expression is. */
    template <SquareScaledIdentity Expression>
        requires(int(Expression::RowsAtCompileTime) == Size)
    ScaledIdentity(Expression const & expression)
        : ScaledIdentity{Scalar(expression.coeff(0, 0)), Size}
    {}

    /** Copies \a other. */
    ScaledIdentity(ScaledIdentity const & other) = default;

    /** Copies \a other: Eigen's expression of a constant cannot be assigned, so it is made again. */
    ScaledIdentity &
    operator=(ScaledIdentity const & other)
    {
        if (this != &other)
        {
            std::destroy_at(&m_diagonal);
            std::construct_at(&m_diagonal, other.m_diagonal);
        }
        return *this;
    }

    /** \returns the scalar \f$ s \f$ */
    [[nodiscard]] Scalar
    scale() const
    {
        return m_diagonal.functor()();
    }

    /** \returns the diagonal, \f$ s \f$ in every entry */
    [[nodiscard]] DiagonalVectorType const &
    diagonal() const
    {
        return m_diagonal;
    }

    /** \returns the number of rows */
    [[nodiscard]] Eigen::Index
    rows() const
    {
        return m_diagonal.rows();
    }

    /** \returns the number of columns */
    [[nodiscard]] Eigen::Index
    cols() const
    {
        return m_diagonal.rows();
    }

private:

    DiagonalVectorType m_diagonal;  ///< the diagonal
};

/** Whether \a T is a ScaledIdentity: a diagonal whose entries are equal by type. */
template <typename T>
inline constexpr bool isScaledIdentity = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Scalar, int Size, int MaxSize>
inline constexpr bool isScaledIdentity<ScaledIdentity<Scalar, Size, MaxSize>>{true};

/// \endcond

}  // namespace Emrys::internal
