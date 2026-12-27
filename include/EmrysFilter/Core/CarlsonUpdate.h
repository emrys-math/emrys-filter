#pragma once

/** \file
 * carlsonUpdate(), the update of a lower-triangular root of a covariance by one scalar measurement, which forms no
 * covariance and no array of the prior's root beside the noise's. The square-root form of the %Gaussian folds a
 * measurement in by it under updates::Carlson (decisions.md [covariance-update-forms]). Read UdFactorization.h next,
 * whose biermanUpdate() is the same update without square roots.
 */

#include <type_traits>

#include <Eigen/Core>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>

namespace Emrys
{

/** \ingroup Core
 * Conditions the covariance \f$ P = S S^T \f$, held as its lower-triangular root \f$ S \f$ in \a root, on one scalar
 * measurement \f$ z = a^T x + \nu \f$ with \f$ \mathrm{E}[\nu^2] = r \f$, in place: \a coefficients is \f$ a \f$, a
 * vector with a coefficient per row of \f$ S \f$, and \a variance is \f$ r \f$, not negative. \a unweightedGain is set
 * to \f$ \bar K = P a \f$, so that the Kalman gain is \f$ \bar K / \alpha \f$ for the returned \f$ \alpha \f$. Only the
 * lower triangle of \a root is read and written, and a diagonal with no negative entry keeps none.
 *
 * This is the measurement update of \ref Carlson1973 "Carlson (1973)", as given in \ref Thornton1976 "Thornton (1976)",
 * Section 2.4, Eqs. (2.39) to (2.46). The source states it for an upper-triangular root and takes the columns from the
 * first; a lower-triangular root is an upper-triangular one with the coordinates in reverse order, so the columns are
 * taken from the last: with \f$ f = S^T a \f$, \f$ \alpha_{n+1} = r \f$, and \f$ \bar K_{n+1} = 0 \f$, for
 * \f$ j = n, \ldots, 1 \f$,
 * \f[ \alpha_j = \alpha_{j+1} + f_j^2, \qquad
 *     \beta_j = \sqrt{\alpha_{j+1} / \alpha_j}, \qquad
 *     \hat S_j = \beta_j S_j - \frac{f_j}{\beta_j \alpha_j} \bar K_{j+1}, \qquad
 *     \bar K_j = \bar K_{j+1} + f_j S_j, \f]
 * where \f$ S_j \f$ is column \f$ j \f$. Each \f$ \alpha_j \f$ is a sum of terms that are not negative, so the
 * diagonal of \f$ \hat S \f$ is a product and a quotient of such terms; an entry below it is a difference, which can
 * cancel. \f$ \beta_j \f$ is computed as \f$ \sqrt{\alpha_{j+1}} / \sqrt{\alpha_j} \f$ and
 * \f$ \beta_j \alpha_j \f$ as \f$ \sqrt{\alpha_{j+1}} \sqrt{\alpha_j} \f$, which takes one square root for each column
 * as the source does and does not underflow where a very precise measurement makes \f$ \alpha_{j+1} / \alpha_j \f$.
 *
 * The source takes \f$ r > 0 \f$. Here \f$ r \f$ may be zero, for a measurement with no noise, and the quotients are
 * taken at their limits: at the first \f$ f_j \f$ that is not zero \f$ \beta_j \f$ and \f$ \bar K_{j+1} \f$ are zero,
 * and column \f$ j \f$ becomes zero; and while \f$ \alpha_j \f$ is zero, column \f$ j \f$ is left as it is. If the
 * returned \f$ \alpha \f$ is zero, the innovation has no variance, nothing in \a root has changed, and there is no
 * gain.
 *
 * \returns \f$ \alpha = a^T P a + r \f$, the variance of the innovation
 */
template <typename Matrix, typename Coefficients, typename Gain>
[[nodiscard]] typename Matrix::Scalar
carlsonUpdate(
    Eigen::PlainObjectBase<Matrix> & root,
    Eigen::MatrixBase<Coefficients> const & coefficients,
    std::type_identity_t<typename Matrix::Scalar> variance,
    Eigen::MatrixBase<Gain> & unweightedGain
)
{
    static_assert(Coefficients::IsVectorAtCompileTime, "the coefficients of a scalar measurement are a vector");
    static_assert(Gain::IsVectorAtCompileTime, "the gain of a scalar measurement is a vector");
    using Scalar = typename Matrix::Scalar;
    Eigen::Index const n = root.rows();
    EMRYS_FILTER_ASSERT(root.cols() == n && "a root of a covariance is square");
    EMRYS_FILTER_ASSERT(coefficients.size() == n && unweightedGain.size() == n);
    EMRYS_FILTER_ASSERT(variance >= Scalar(0) && "a measurement's variance must not be negative");

    unweightedGain.setZero();
    Scalar alpha = variance;
    Scalar deviation = Eigen::numext::sqrt(alpha);
    for (Eigen::Index j = n - 1; j >= 0; --j)
    {
        // Column j is not yet changed, so f_j is computed where it is used.
        Scalar f = Scalar(0);
        for (Eigen::Index i = j; i < n; ++i)
        {
            f += root(i, j) * coefficients(i);
        }
        Scalar const previous = deviation;
        alpha += f * f;
        if (alpha == Scalar(0))
        {
            continue;
        }
        deviation = Eigen::numext::sqrt(alpha);
        Scalar const beta = previous / deviation;
        Scalar const lambda = previous == Scalar(0) ? Scalar(0) : Scalar(-(f / deviation) / previous);
        for (Eigen::Index i = j; i < n; ++i)
        {
            Scalar const entry = root(i, j);
            root(i, j) = beta * entry + lambda * unweightedGain(i);
            unweightedGain(i) += f * entry;
        }
    }
    return alpha;
}

}  // namespace Emrys
