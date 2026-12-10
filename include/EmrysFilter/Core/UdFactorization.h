#pragma once

/** \file
 * The U-D factorization \f$ P = U D U^T \f$ of a covariance, with \f$ U \f$ unit upper triangular and \f$ D \f$
 * diagonal, and the three algorithms that keep a covariance in it without forming the covariance or taking a square
 * root: udFactorize(), which factorizes a matrix; modifiedWeightedGramSchmidt(), which factorizes
 * \f$ W \bar D W^T \f$ from \f$ W \f$ and \f$ \bar D \f$, as a time update needs; and biermanUpdate(), the update by
 * one scalar measurement. The U-D form of the %Gaussian (decisions.md [gaussian-forms]) is built on them. Read
 * Multiply.h next.
 */

#include <concepts>
#include <expected>
#include <type_traits>

#include <Eigen/Core>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/NumericError.h>

namespace Emrys
{

/** \ingroup Core
 * \brief The factors of a symmetric positive semidefinite matrix \f$ P = U D U^T \f$: \f$ U \f$ unit upper
 * triangular and \f$ D \f$ diagonal with no negative entry.
 *
 * It is the factorization of \ref Bierman1977 "Bierman (1977)", as given in
 * \ref Thornton1976 "Thornton (1976)", Eq. (2.48). \f$ U D^{1/2} \f$ is an upper-triangular root of \f$ P \f$, so
 * the factors hold what a square-root form holds, and the algorithms that update them take no square root. A zero
 * in \f$ D \f$ makes \f$ P \f$ singular.
 *
 * \tparam Matrix  the plain square Eigen matrix that holds \f$ U \f$
 *
 * \sa udFactorize(), modifiedWeightedGramSchmidt(), biermanUpdate()
 */
template <typename Matrix>
struct UdFactors
{
    using Scalar = typename Matrix::Scalar;  ///< the scalar type

    /** The diagonal of \f$ D \f$, a vector with \a Matrix's rows. */
    using DiagonalType =
        Eigen::Matrix<Scalar, Matrix::RowsAtCompileTime, 1, Eigen::ColMajor, Matrix::MaxRowsAtCompileTime, 1>;

    Matrix unitUpper;       ///< \f$ U \f$, with ones on its diagonal and zeros below it
    DiagonalType diagonal;  ///< the diagonal of \f$ D \f$
};

/** \ingroup Core
 * \returns the UdFactors of the symmetric positive semidefinite \a matrix, of which only the lower triangle is
 * read, or NumericError::NotPositiveDefinite if a pivot is negative, or NumericError::NonFinite if one is not
 * finite.
 *
 * This is the square-root-free Cholesky decomposition of \ref Thornton1976 "Thornton (1976)", Appendix A.1,
 * Eqs. (A.2) to (A.5): for \f$ j = n, \ldots, 1 \f$,
 * \f[ d_j = p_{jj} - \sum_{k=j+1}^{n} d_k u_{jk}^2, \qquad
 *     u_{ij} = \frac{1}{d_j} \Bigl( p_{ij} - \sum_{k=j+1}^{n} d_k u_{ik} u_{jk} \Bigr), \quad i = 1, \ldots, j - 1. \f]
 * The source factorizes a positive definite matrix. Here a pivot \f$ d_j \f$ that is exactly zero leaves column
 * \f$ j \f$ of \f$ U \f$ zero above its diagonal, as the source's modifiedWeightedGramSchmidt() does, which is the
 * factorization of a positive semidefinite matrix whose singular directions rounding has left exact, such as a
 * noise covariance with a zero on its diagonal. A pivot that rounding has made slightly positive or negative is
 * taken as it is.
 */
template <typename Derived>
[[nodiscard]] std::expected<UdFactors<typename Derived::PlainObject>, NumericError>
udFactorize(Eigen::MatrixBase<Derived> const & matrix)
{
    using Scalar = typename Derived::Scalar;
    using Result = UdFactors<typename Derived::PlainObject>;
    Eigen::Index const n = matrix.rows();
    EMRYS_FILTER_ASSERT(matrix.cols() == n && "a U-D factorization is of a square matrix");
    auto factors = Result{};
    factors.unitUpper.setIdentity(n, n);
    factors.diagonal.setZero(n);
    auto & upper = factors.unitUpper;
    auto & diagonal = factors.diagonal;
    for (Eigen::Index j = n - 1; j >= 0; --j)
    {
        Scalar pivot = matrix(j, j);
        for (Eigen::Index k = j + 1; k < n; ++k)
        {
            pivot -= diagonal(k) * upper(j, k) * upper(j, k);
        }
        if (!isFinite(pivot))
        {
            return std::unexpected{NumericError::NonFinite};
        }
        if (pivot < Scalar(0))
        {
            return std::unexpected{NumericError::NotPositiveDefinite};
        }
        diagonal(j) = pivot;
        if (pivot == Scalar(0))
        {
            continue;
        }
        for (Eigen::Index i = 0; i < j; ++i)
        {
            Scalar sum = matrix(j, i);
            for (Eigen::Index k = j + 1; k < n; ++k)
            {
                sum -= diagonal(k) * upper(i, k) * upper(j, k);
            }
            upper(i, j) = sum / pivot;
        }
    }
    return factors;
}

/** \ingroup Core
 * \returns the UdFactors of \f$ W \bar D W^T \f$ for the \f$ n \times m \f$ matrix \a rows, \f$ W \f$, and the
 * diagonal \a weights of \f$ \bar D \f$, a vector of \f$ m \f$ entries, none negative, without forming the product.
 * \a rows is overwritten.
 *
 * It is how a covariance in U-D factors is carried through a step: with \f$ W = [\,F U \;\; G\,] \f$ and
 * \f$ \bar D = \mathrm{diag}(D, Q) \f$ the product is \f$ F P F^T + G Q G^T \f$, and with the rows of \f$ U \f$ at
 * some coordinates it is their marginal covariance.
 *
 * This is the modified weighted Gram-Schmidt factorization of \ref Thornton1976 "Thornton (1976)", Section 3.3,
 * Eqs. (3.28) to (3.30), in the mechanization of its Appendix D.2, which writes each row over the last: for
 * \f$ j = n, \ldots, 1 \f$, with \f$ w_i \f$ the rows of \f$ W \f$ and
 * \f$ \langle a, b \rangle_{\bar D} = a^T \bar D b \f$,
 * \f[ d_j = \langle w_j, w_j \rangle_{\bar D}, \qquad
 *     u_{ij} = \frac{1}{d_j} \langle w_i, w_j \rangle_{\bar D}, \qquad
 *     w_i \leftarrow w_i - u_{ij} w_j, \quad i = 1, \ldots, j - 1. \f]
 * Where \f$ d_j \f$ is zero, column \f$ j \f$ of \f$ U \f$ is left zero above its diagonal, as in the source's
 * mechanization. The source states the algorithm for a \f$ W \f$ of full rank; given fewer independent rows than
 * \f$ n \f$, a \f$ d_j \f$ that should be zero is whatever rounding leaves.
 *
 * The work is in \a rows and a row of scratch the width of \a rows, sized by its compile-time bound, so a matrix
 * with a bounded size allocates nothing [allocation]. \a rows may be any writable Eigen matrix or expression; a
 * <tt>const</tt> one is rejected rather than written through.
 */
template <typename W, typename Weights, typename Derived = std::remove_cvref_t<W>>
    requires std::derived_from<Derived, Eigen::MatrixBase<Derived>> && (!std::is_const_v<std::remove_reference_t<W>>)
          && ((Derived::Flags & Eigen::LvalueBit) != 0)
[[nodiscard]] UdFactors<Eigen::Matrix<
    typename Derived::Scalar,
    Derived::RowsAtCompileTime,
    Derived::RowsAtCompileTime,
    Eigen::ColMajor,
    Derived::MaxRowsAtCompileTime,
    Derived::MaxRowsAtCompileTime>>
modifiedWeightedGramSchmidt(W && rows, Eigen::MatrixBase<Weights> const & weights)
{
    static_assert(Weights::ColsAtCompileTime == 1, "the weights are a column vector, the diagonal of a matrix");
    Derived & w = rows;
    using Scalar = typename Derived::Scalar;
    using Square = Eigen::Matrix<
        Scalar,
        Derived::RowsAtCompileTime,
        Derived::RowsAtCompileTime,
        Eigen::ColMajor,
        Derived::MaxRowsAtCompileTime,
        Derived::MaxRowsAtCompileTime>;
    using WeightedRow =
        Eigen::Matrix<Scalar, 1, Derived::ColsAtCompileTime, Eigen::RowMajor, 1, Derived::MaxColsAtCompileTime>;
    Eigen::Index const n = w.rows();
    Eigen::Index const m = w.cols();
    EMRYS_FILTER_ASSERT(weights.size() == m && "there is a weight for each column");
    auto factors = UdFactors<Square>{};
    factors.unitUpper.setIdentity(n, n);
    factors.diagonal.setZero(n);
    WeightedRow weighted(m);
    for (Eigen::Index j = n - 1; j >= 0; --j)
    {
        weighted = w.row(j).cwiseProduct(weights.transpose());
        Scalar const pivot = weighted.dot(w.row(j));
        factors.diagonal(j) = pivot;
        if (pivot == Scalar(0))
        {
            continue;
        }
        for (Eigen::Index i = 0; i < j; ++i)
        {
            Scalar const entry = weighted.dot(w.row(i)) / pivot;
            factors.unitUpper(i, j) = entry;
            w.row(i) -= entry * w.row(j);
        }
    }
    return factors;
}

/** \ingroup Core
 * Conditions the covariance \f$ P = U D U^T \f$ in \a factors on one scalar measurement
 * \f$ z = a^T x + \nu \f$ with \f$ \mathrm{E}[\nu^2] = r \f$, in place: \a coefficients is \f$ a \f$, a vector
 * with a coefficient per row of \f$ U \f$, and \a variance is \f$ r \f$, not negative. \a unweightedGain is set to
 * \f$ \bar K = P a \f$, so that the Kalman gain is \f$ \bar K / \alpha \f$ for the returned \f$ \alpha \f$.
 *
 * This is the U-D measurement update of \ref Bierman1977 "Bierman (1977)", as given in
 * \ref Thornton1976 "Thornton (1976)", Section 2.5, Eqs. (2.69) to (2.79), in the mechanization of its
 * Appendix D.1: with \f$ f = U^T a \f$, \f$ v_j = d_j f_j \f$, and \f$ \alpha_0 = r \f$, for
 * \f$ j = 1, \ldots, n \f$,
 * \f[ \alpha_j = \alpha_{j-1} + v_j f_j, \qquad
 *     \hat d_j = d_j \frac{\alpha_{j-1}}{\alpha_j}, \qquad
 *     \hat U_j = U_j - \frac{f_j}{\alpha_{j-1}} \bar K_{j-1}, \qquad
 *     \bar K_j = \bar K_{j-1} + v_j U_j, \f]
 * where \f$ U_j \f$ is column \f$ j \f$. Each \f$ \alpha_j \f$ is a sum of terms that are not negative, so no
 * \f$ \hat d_j \f$ comes from a difference, and the updated covariance is positive semidefinite by construction.
 *
 * The source takes \f$ r > 0 \f$, so that no \f$ \alpha_j \f$ is zero. Here \f$ r \f$ may be zero, for a
 * measurement with no noise, and the two quotients are taken at their limits: while \f$ \alpha_{j-1} \f$ is zero
 * \f$ \bar K_{j-1} \f$ is zero too, and column \f$ j \f$ is left as it is; and while \f$ \alpha_j \f$ is zero
 * \f$ d_j \f$ is left as it is. If the returned \f$ \alpha \f$ is zero, the innovation has no variance, nothing
 * in \a factors has changed, and there is no gain.
 *
 * \returns \f$ \alpha = a^T P a + r \f$, the variance of the innovation
 */
template <typename Matrix, typename Coefficients, typename Gain>
[[nodiscard]] typename Matrix::Scalar
biermanUpdate(
    UdFactors<Matrix> & factors,
    Eigen::MatrixBase<Coefficients> const & coefficients,
    std::type_identity_t<typename Matrix::Scalar> variance,
    Eigen::MatrixBase<Gain> & unweightedGain
)
{
    static_assert(Coefficients::IsVectorAtCompileTime, "the coefficients of a scalar measurement are a vector");
    static_assert(Gain::IsVectorAtCompileTime, "the gain of a scalar measurement is a vector");
    using Scalar = typename Matrix::Scalar;
    using Vector = typename UdFactors<Matrix>::DiagonalType;
    auto & upper = factors.unitUpper;
    auto & diagonal = factors.diagonal;
    Eigen::Index const n = diagonal.size();
    EMRYS_FILTER_ASSERT(coefficients.size() == n && unweightedGain.size() == n);
    EMRYS_FILTER_ASSERT(variance >= Scalar(0) && "a measurement's variance must not be negative");

    Vector f(n);
    Vector v(n);
    for (Eigen::Index j = 0; j < n; ++j)
    {
        Scalar sum = coefficients(j);
        for (Eigen::Index k = 0; k < j; ++k)
        {
            sum += coefficients(k) * upper(k, j);
        }
        f(j) = sum;
        v(j) = diagonal(j) * sum;
    }

    Scalar alpha = variance;
    for (Eigen::Index j = 0; j < n; ++j)
    {
        Scalar const previous = alpha;
        alpha += v(j) * f(j);
        if (alpha != Scalar(0))
        {
            diagonal(j) *= previous / alpha;
        }
        if (previous != Scalar(0))
        {
            Scalar const lambda = -f(j) / previous;
            for (Eigen::Index i = 0; i < j; ++i)
            {
                Scalar const entry = upper(i, j);
                upper(i, j) = entry + unweightedGain(i) * lambda;
                unweightedGain(i) += v(j) * entry;
            }
        }
        else
        {
            for (Eigen::Index i = 0; i < j; ++i)
            {
                unweightedGain(i) += v(j) * upper(i, j);
            }
        }
        unweightedGain(j) = v(j);
    }
    return alpha;
}

}  // namespace Emrys
