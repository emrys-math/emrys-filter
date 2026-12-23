#pragma once

/** \file
 * Fixed-size matrices kept off Eigen's general paths: multiply() is \f$ A B \f$ by Eigen's
 * coefficient-based product wherever both operands have a fixed size, which Eigen itself chooses
 * only while no dimension reaches eight; asTriangular() is a triangular factor as a dense matrix to
 * multiply by, which a triangular view never is; and uninitialized() is a matrix to be written
 * whole, which `Matrix{}` zero-fills first. Everything here is in `internal`. Read Cholesky.h next.
 */

#include <concepts>

#include <Eigen/Core>

namespace Emrys::internal
{

/** The fixed dimension from which Eigen counts a product as large and sends it to its run-time
 * matrix-vector or blocked matrix product, `EIGEN_CACHEFRIENDLY_PRODUCT_THRESHOLD`.
 */
inline constexpr int largeProductSize = EIGEN_CACHEFRIENDLY_PRODUCT_THRESHOLD;

/** Whether a product of a \a rows by \a depth matrix and a \a depth by \a cols one, each size fixed
 * at compile time or `Eigen::Dynamic`, has the shape that isLargeFixedProduct describes.
 */
[[nodiscard]] consteval bool
isLargeFixedShape(int rows, int depth, int cols)
{
    if (rows == Eigen::Dynamic || depth == Eigen::Dynamic || cols == Eigen::Dynamic)
    {
        return false;
    }
    return depth > 1 && !(rows == 1 && cols == 1)
        && (depth >= largeProductSize || (rows >= largeProductSize && cols >= largeProductSize));
}

/** Whether the product of \a Lhs and \a Rhs has every dimension fixed at compile time and a
 * shape that Eigen sends to its run-time matrix-vector or blocked matrix product: an inner
 * dimension of at least largeProductSize, or two outer ones of at least that, and neither an
 * inner product (one row by one column) nor an outer product (an inner dimension of one), whose
 * own kernels keep the sizes fixed (Eigen's `product_type_selector`).
 */
template <typename Lhs, typename Rhs>
inline constexpr bool isLargeFixedProduct =
    isLargeFixedShape(Lhs::RowsAtCompileTime, Lhs::ColsAtCompileTime, Rhs::ColsAtCompileTime);

/** \returns the product \f$ A B \f$ of \a lhs and \a rhs, Eigen expressions such as dense
 * matrices or triangular views, as an expression to assign.
 *
 * Eigen's product picks its kernel by the operands' sizes at compile time: while every dimension
 * is fixed and below largeProductSize it multiplies coefficient by coefficient with the sizes
 * fixed, and from there it calls a matrix-vector or blocked matrix kernel whose loops are sized at
 * run time, fixed sizes or not. Where both are dense and every dimension is fixed this is Eigen's
 * `lazyProduct()`, its fixed-size product, whatever the size; anything else, a triangular view
 * among them (see asTriangular()), is the product `*` makes.
 *
 * Like `lazyProduct()`, and unlike `*`, the product of two fixed operands is not evaluated into a
 * temporary first, so it must not be assigned to a matrix it reads.
 */
template <typename Lhs, typename Rhs>
[[nodiscard]] auto
multiply(Eigen::EigenBase<Lhs> const & lhs, Eigen::EigenBase<Rhs> const & rhs)
{
    if constexpr (std::derived_from<Lhs, Eigen::MatrixBase<Lhs>> && std::derived_from<Rhs, Eigen::MatrixBase<Rhs>>
                  && isLargeFixedProduct<Lhs, Rhs>)
    {
        return lhs.derived().lazyProduct(rhs.derived());
    }
    else
    {
        return lhs.derived() * rhs.derived();
    }
}

/** \returns the \a Mode triangle of \a matrix (`Eigen::Lower` or `Eigen::Upper`), to multiply
 * by: a copy with zeros in the other triangle where \a matrix has a fixed size, and its triangular
 * view otherwise.
 *
 * Eigen sends a product with a triangular view to an out-of-line matrix-vector kernel or to its
 * blocked matrix product whatever the size, while a product of fixed-size dense matrices has its
 * fixed-size path (multiply()); the zeros of the copy change no value. \a matrix must outlive the
 * product, which the view refers to.
 */
template <int Mode, typename Derived>
[[nodiscard]] auto
asTriangular(Eigen::MatrixBase<Derived> const & matrix)
{
    if constexpr (Derived::RowsAtCompileTime != Eigen::Dynamic && Derived::ColsAtCompileTime != Eigen::Dynamic)
    {
        typename Derived::PlainObject result = matrix.template triangularView<Mode>();
        return result;
    }
    else
    {
        return matrix.template triangularView<Mode>();
    }
}

/** Whether \a T is an Eigen matrix or array that holds its coefficients. */
template <typename T>
concept EigenPlainObject = std::derived_from<T, Eigen::PlainObjectBase<T>>;

/** \returns a \a T whose contents the caller writes before reading: an Eigen matrix or array with
 * its coefficients left uninitialized, and any other type value-initialized, as `T{}` makes it.
 *
 * `Matrix{}` value-initializes, and since Eigen's `Matrix()` is defaulted, value-initialization
 * zero-fills every coefficient before the caller writes them, in Debug and Release builds alike, which
 * Eigen keeps on purpose (#124). The optimizer drops the zeros only where it sees each coefficient
 * written after them, which it does not for a large matrix written by a loop: a 24×24 innovation
 * covariance zeroed and then overwritten by its product cost more than the rest of a diagonal-noise
 * update's difference from a dense one (#113). A matrix that must start at zero says so, by
 * `Matrix::Zero()`. A dynamic-size matrix holds nothing until it is resized, either way.
 *
 * A matrix of at most 32 bytes, such as four doubles, is zeroed all the same: it is returned in
 * registers on x86-64 and arm64, where the return copies it rather than building it in the caller,
 * and copying uninitialized coefficients is an error under GCC's `-Wuninitialized`; zeroing it is a
 * store or two.
 */
template <typename T>
[[nodiscard]] T
uninitialized()
{
    if constexpr (EigenPlainObject<T> && sizeof(T) > 32)
    {
        // The one local declared bare (style.md): default-initialized, so left for the caller to write.
        T result;
        return result;
    }
    else if constexpr (EigenPlainObject<T>)
    {
        if constexpr (T::SizeAtCompileTime != Eigen::Dynamic)
        {
            // Zeroed explicitly, since GCC's -Wuninitialized rejects copying uninitialized coefficients on
            // return. T{} would zero them too, but only because Eigen's Matrix() is defaulted (#124).
            return T::Zero();
        }
        else
        {
            return T{};
        }
    }
    else
    {
        return T{};
    }
}

/** \returns a \a T holding \a expression, a dense expression or another matrix: \a expression itself where it
 * is a \a T, else a \a T written from it without being zeroed first.
 *
 * In Eigen 5.0.1, copy-initialization from an expression, `Matrix m = expression;`, takes the constructor from
 * an `EigenBase`, which value-initializes the storage, so a fixed-size matrix is zero-filled before it is
 * written, as uninitialized() describes for `Matrix{}` (#124). Eigen's master branch no longer value-initializes
 * there, and this function goes once the library requires a release with that fix (#185).
 */
template <typename T, typename Expression>
[[nodiscard]] T
plainFrom(Expression && expression)
{
    using Given = std::remove_cvref_t<Expression>;
    if constexpr (EigenPlainObject<T> && !std::is_same_v<Given, T>
                  && std::derived_from<Given, Eigen::MatrixBase<Given>>)
    {
        T result = uninitialized<T>();
        result.resize(expression.rows(), expression.cols());
        result.noalias() = expression;
        return result;
    }
    else
    {
        return T(std::forward<Expression>(expression));
    }
}

}  // namespace Emrys::internal
