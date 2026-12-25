#pragma once

/** \file
 * mardia(), the multivariate skewness and kurtosis of a particle set, which say whether its mean and
 * covariance describe it (decisions.md [mardia-statistics]), and MardiaStatistics, the two together.
 * Read Fitting.h next.
 */

#include <cstddef>
#include <expected>
#include <utility>

#include <Eigen/Core>

#include <EmrysFilter/Core/Cholesky.h>
#include <EmrysFilter/Core/Execution.h>
#include <EmrysFilter/Core/NumericError.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Roots.h>
#include <EmrysFilter/Distributions/Statistics.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

/** \ingroup Distributions
 * \brief Mardia's multivariate skewness and kurtosis, which mardia() returns.
 */
template <typename Scalar = double>
struct MardiaStatistics
{
    Scalar skewness;  ///< \f$ b_1 \ge 0 \f$, zero for a %Gaussian and for any distribution symmetric about its mean
    Scalar kurtosis;  ///< \f$ b_2 \ge d^2 \f$ in \f$ d \f$ dimensions, \f$ d (d + 2) \f$ for a %Gaussian
};

namespace internal
{

/** \returns the pairs \f$ k \le l \f$ of \a size coordinates, or Eigen::Dynamic where \a size is or
 * where a matrix of \a size rows and that many columns is larger than Eigen lets a function hold on
 * the stack.
 */
template <typename Scalar>
[[nodiscard]] constexpr int
coordinatePairs(int size)
{
    if (size == Eigen::Dynamic)
    {
        return Eigen::Dynamic;
    }
    // Eigen reads a limit of zero as none.
    constexpr std::size_t limit = EIGEN_STACK_ALLOCATION_LIMIT;
    std::size_t const rows = std::size_t(size);
    std::size_t const pairs = rows * (rows + 1) / 2;
    return limit == 0 || rows * pairs * sizeof(Scalar) <= limit ? int(pairs) : Eigen::Dynamic;
}

/** The sums over whitened points \f$ y_i \f$ with weights \f$ w_i \f$ that give MardiaStatistics:
 * the third moments \f$ \sum_i w_i y_i y_{ik} y_{il} \f$, a column for each pair \f$ k \le l \f$,
 * and \f$ \sum_i w_i \|y_i\|^4 \f$. The third moments are held in place up to the largest matrix
 * Eigen lets a function hold on the stack, and on the heap beyond it.
 *
 * \tparam Vector  the vector of a whitened point
 */
template <typename Vector>
class MardiaSums
{
public:

    using Scalar = typename Vector::Scalar;  ///< the scalar

    /** Sums left uninitialized, for reduceRanges() to assign a chunk's to. */
    MardiaSums() = default;

    /** The sums over no points, of \a size coordinates each. */
    explicit MardiaSums(Eigen::Index size)
        : m_thirds(ThirdsType::Zero(size, size * (size + 1) / 2))
    {}

    /** Adds the point \a y of weight \a weight. */
    void
    add(Scalar weight, Vector const & y)
    {
        Eigen::Index column = 0;
        for (Eigen::Index l = 0; l < y.size(); ++l)
        {
            for (Eigen::Index k = 0; k <= l; ++k)
            {
                m_thirds.col(column++) += (weight * y(k) * y(l)) * y;
            }
        }
        Scalar const squaredLength = y.squaredNorm();
        m_fourth += weight * squaredLength * squaredLength;
    }

    /** Adds the sums of other points. */
    MardiaSums &
    operator+=(MardiaSums const & other)
    {
        m_thirds += other.m_thirds;
        m_fourth += other.m_fourth;
        return *this;
    }

    /** \returns the skewness, the sum of the squares of all \f$ d^3 \f$ third moments, in which a
     *           column of \f$ k < l \f$ counts twice, and the kurtosis
     */
    [[nodiscard]] MardiaStatistics<Scalar>
    statistics() const
    {
        Scalar skewness = 0;
        Eigen::Index column = 0;
        for (Eigen::Index l = 0; l < m_thirds.rows(); ++l)
        {
            for (Eigen::Index k = 0; k <= l; ++k)
            {
                skewness += Scalar(k == l ? 1 : 2) * m_thirds.col(column++).squaredNorm();
            }
        }
        return {skewness, m_fourth};
    }

private:

    static constexpr int Size = Vector::SizeAtCompileTime;             ///< the coordinates, or Eigen::Dynamic
    static constexpr int MaxSize = Vector::MaxSizeAtCompileTime;       ///< a bound on them, or Eigen::Dynamic
    static constexpr int Pairs = coordinatePairs<Scalar>(Size);        ///< the columns, or Eigen::Dynamic
    static constexpr int MaxPairs = coordinatePairs<Scalar>(MaxSize);  ///< a bound on them, or Eigen::Dynamic

    /// a third moment per row and column
    using ThirdsType = Eigen::Matrix<Scalar, Size, Pairs, Eigen::ColMajor, MaxSize, MaxPairs>;

    ThirdsType m_thirds;  ///< the third moments
    Scalar m_fourth{0};   ///< the weighted sum of the fourth powers of the lengths
};

/** \returns whether the covariance that \a cholesky factorized is singular to rounding: whether a
 * pivot, the variance a coordinate has given the ones before it, is at most
 * \f$ 8 d \epsilon \f$ of that coordinate's variance. The covariance of \f$ d \f$ or fewer distinct
 * points is singular, and rounding can leave its pivots positive.
 */
template <typename MatrixType>
[[nodiscard]] bool
singularToRounding(CholeskyFactorization<MatrixType> const & cholesky, MatrixType const & covarianceLower)
{
    using Scalar = typename MatrixType::Scalar;
    Scalar const tolerance = Scalar(8) * Scalar(covarianceLower.rows()) * Scalar(Eigen::NumTraits<Scalar>::epsilon());
    MatrixType const lower = cholesky.lower();
    return !(lower.diagonal().array().square() > tolerance * covarianceLower.diagonal().array()).all();
}

}  // namespace internal

/** \ingroup Distributions
 * \returns Mardia's multivariate skewness and kurtosis of \a particles, which say whether their
 * moments() describe them. With \f$ \mu \f$ and \f$ \Sigma = L L^T \f$ those moments,
 * \f$ \hat w_i \f$ the normalized weights, and \f$ y_i = L^{-1} (x_i \boxminus \mu) \f$ the whitened
 * particles in \f$ d \f$ dimensions,
 * \f[ b_1 = \sum_{i,j} \hat w_i \hat w_j (y_i^T y_j)^3
 *         = \sum_{j,k,l} \Big( \sum_i \hat w_i\, y_{ij}\, y_{ik}\, y_{il} \Big)^2, \qquad
 *     b_2 = \sum_i \hat w_i \|y_i\|^4. \f]
 * Fails with a WeightError if the weights cannot be normalized, with GaussianError::NonFinite if the
 * covariance is not finite, and with GaussianError::NotPositiveDefinite if it is singular, as that
 * of \f$ d \f$ or fewer distinct particles is.
 *
 * A %Gaussian has \f$ b_1 = 0 \f$ and \f$ b_2 = d (d + 2) \f$. Particles bent along a curve or
 * with a tail to one side raise \f$ b_1 \f$, long tails raise \f$ b_2 \f$, and two equal peaks far
 * apart lower it. Neither changes under an invertible affine map of the particles. Values near a
 * Gaussian's do not prove that the particles are near one, since other distributions share them.
 *
 * The statistics are returned without a verdict. The significance tests built on them
 * assume independent draws of equal weight, which particles are not after an update or a
 * resampling, and with thousands of particles they reject departures too small to matter. The
 * asymptotic result behind those tests gives the size of the noise: the \f$ b_1 \f$ of \f$ N \f$
 * independent equally weighted draws of a %Gaussian averages about \f$ d (d + 1) (d + 2) / N \f$, and
 * \f$ b_2 \f$ has a standard deviation of about \f$ \sqrt{8 d (d + 2) / N} \f$. A small ess() can
 * therefore look like skewness.
 *
 * In a nonlinear space the statistics are of the differences from the mean, in its tangent space.
 * They exclude the kernels, as moments() does. The cost is linear in the particles, with
 * \f$ d^2 (d + 1) / 2 \f$ products for each. The first form of \f$ b_1 \f$ is Mardia's definition,
 * a sum over pairs of particles, and expanding its cube gives the second, which is computed. On a bounded space it
 * allocates nothing under execution::sequential while the third moments fit in the largest matrix that Eigen keeps on
 * the stack, by default up to 31 dimensions in \c double.
 *
 * The statistics are those of \ref Mardia1970 "Mardia (1970)", as
 * \ref Ebner2020 "Ebner and Henze (2020)" give them in eq. (8.1), with their limits for a
 * %Gaussian; there every weight is \f$ 1 / N \f$, and here it is \f$ \hat w_i \f$, so a particle of
 * twice the weight counts as two.
 *
 * \sa ParticleSet::moments(), ParticleSet::ess(), kullbackLeiblerCollapseBounds() for a mixture
 */
template <typename Space_, typename Kernels, typename Scalar, typename Allocator>
[[nodiscard]] std::expected<MardiaStatistics<Scalar>, NumericError>
mardia(ParticleSet<Space_, Kernels, Scalar, Allocator> const & particles)
{
    return mardia(execution::sequential, particles);
}

/** \ingroup Distributions
 * mardia() under \a policy: reductions over the particles, which match Sequential's to rounding
 * (see \ref Execution).
 */
template <ExecutionPolicy P, typename Space_, typename Kernels, typename Scalar, typename Allocator>
[[nodiscard]] std::expected<MardiaStatistics<Scalar>, NumericError>
mardia(P && policy, ParticleSet<Space_, Kernels, Scalar, Allocator> const & particles)
{
    using Particles = ParticleSet<Space_, Kernels, Scalar, Allocator>;
    using MomentsType = typename Particles::MomentsType;
    using DifferenceVectorType = typename Particles::DifferenceVectorType;
    using MatrixType = typename Particles::MatrixType;
    using Sums = internal::MardiaSums<DifferenceVectorType>;
    auto const logTotal = particles.logTotalWeight(policy);
    if (!logTotal)
    {
        return std::unexpected{logTotal.error()};
    }
    auto const & space = particles.space();
    auto const states = particles.states();
    auto const logWeights = particles.logWeights();
    MomentsType const moments = internal::weightedMomentsIn<MomentsType>(policy, space, states, logWeights, *logTotal);
    MatrixType const & covariance = moments.covarianceLower();
    if (!internal::lowerFinite(covariance))
    {
        return std::unexpected{NumericError::NonFinite};
    }
    auto const cholesky = CholeskyFactorization<MatrixType>{covariance};
    if (!cholesky.isPositiveDefinite() || internal::singularToRounding(cholesky, covariance))
    {
        return std::unexpected{NumericError::NotPositiveDefinite};
    }
    Sums const sums = internal::reduceRanges(
        policy,
        particles.size(),
        [&](Eigen::Index begin, Eigen::Index length) {
            auto partial = Sums{differenceDimension(space)};
            for (Eigen::Index i = begin; i < begin + length; ++i)
            {
                Scalar const logWeight = logWeights(i);
                // A particle of zero weight is left out whatever its value, as moments() leaves it.
                if (logWeight > -Eigen::NumTraits<Scalar>::infinity())
                {
                    auto whitened = DifferenceVectorType{Emrys::minus(space, states.col(i), moments.mean())};
                    cholesky.whitenInPlace(whitened);
                    partial.add(Eigen::numext::exp(Scalar(logWeight - *logTotal)), whitened);
                }
            }
            return partial;
        },
        [](Sums a, Sums const & b) {
            a += b;
            return a;
        }
    );
    return sums.statistics();
}

}  // namespace Emrys
