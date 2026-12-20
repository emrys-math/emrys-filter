#pragma once

/** \file
 * InverseWishart: the inverse-Wishart distribution of a covariance over a space's differences, the
 * conjugate prior of a Gaussian's unknown covariance, with a parameterization by mean and degrees of
 * freedom, and its draws. An immutable value, its own parameters, built only by named factories that
 * check the scale matrix is positive definite (decisions.md [params-and-density], [checked-factories],
 * [named-values]).
 */

#include <cmath>
#include <concepts>
#include <expected>
#include <limits>
#include <random>
#include <utility>

#include <EmrysFilter/Core/Cholesky.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/NumericError.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

/** \ingroup Distributions
 * \brief The inverse-Wishart distribution of a covariance over the differences of a space, for an
 * unknown covariance, such as a sensor's noise that a filter learns as it runs.
 *
 * The [inverse-Wishart distribution](https://en.wikipedia.org/wiki/Inverse-Wishart_distribution) of a
 * symmetric positive definite \f$ p \times p \f$ matrix \f$ X \f$, with \f$ \nu \f$ degrees of
 * freedom and the scale matrix \f$ V \f$, symmetric positive definite:
 * \f[ p(X) = \frac{|V|^{\nu/2}}{2^{\nu p/2}\, \Gamma_p(\nu/2)} |X|^{-(\nu + p + 1)/2}
 *     e^{-\frac12 \operatorname{tr}(V X^{-1})}, \f]
 * with \f$ \Gamma_p \f$ the multivariate gamma function, and mean \f$ V / (\nu - p - 1) \f$ for
 * \f$ \nu > p + 1 \f$. \f$ p \f$ is the difference dimension of \a Space_, so a value is a covariance
 * over the space's differences, as a %Gaussian's on it is.
 *
 * As the prior of a covariance, it is given by its mean, the nominal covariance, and its degrees of
 * freedom, the measurements' worth of confidence in it (see fromMeanAndDegreesOfFreedom()). Each
 * measurement a variational Bayes update conditions on adds one degree of freedom
 * (methods::VariationalBayes).
 *
 * \code
 * auto noise = InverseWishart<Linear<2>>::fromMeanAndDegreesOfFreedom(R0, 10.0).value();
 * filter.update(observe(methods::variationalBayes(), ranger, z, measurementNoise(noise, forgetting(0.98))));
 * \endcode
 *
 * An InverseWishart is an immutable value that owns its parameters, built by a factory named for the
 * values it takes [named-values]. The degrees of freedom bound is one comparison, which a factory
 * asserts; whether the matrix is positive definite takes a factorization to check, so a factory
 * returns NumericError::NotPositiveDefinite when it isn't [checked-factories].
 *
 * \tparam Space_   space whose differences the covariance is over (see \ref Spaces)
 * \tparam Scalar_  scalar type, \c double by default
 *
 * \sa drawSample(InverseWishart const &, G &), InverseGamma
 */
template <Space Space_, RealScalar Scalar_ = double>
class InverseWishart
{
public:

    using Scalar = Scalar_;                                            ///< the scalar type
    using Index = Eigen::Index;                                        ///< Eigen's index type
    using SpaceType = Space_;                                          ///< the space whose differences it is over
    using MatrixType = typename Moments<Space_, Scalar_>::MatrixType;  ///< a covariance over differences

    /// the rows of a covariance, or Eigen::Dynamic
    static constexpr int DifferenceDimensionAtCompileTime = Moments<Space_, Scalar_>::DifferenceDimensionAtCompileTime;

    /** \returns the InverseWishart with the scale matrix \a scale, of which only the lower triangle is
     * read, and \a dof degrees of freedom, greater than \f$ p - 1 \f$, over the differences of
     * \a space; or NumericError::NotPositiveDefinite if \a scale isn't positive definite
     */
    template <typename Derived>
    [[nodiscard]] static std::expected<InverseWishart, NumericError>
    fromScaleAndDegreesOfFreedom(Space_ space, Eigen::MatrixBase<Derived> const & scale, Scalar dof)
    {
        [[maybe_unused]] Index const p = Emrys::differenceDimension(space);
        EMRYS_FILTER_ASSERT(scale.rows() == p && scale.cols() == p && "the scale matrix is not the space's size");
        EMRYS_FILTER_ASSERT(
            isFinite(dof) && dof > Scalar(p - 1) && "an inverse Wishart's degrees of freedom exceed p - 1"
        );
        MatrixType symmetric = scale.template selfadjointView<Eigen::Lower>();
        auto factor = CholeskyFactorization<MatrixType>{symmetric};
        if (!factor.isPositiveDefinite())
        {
            return std::unexpected{NumericError::NotPositiveDefinite};
        }
        return InverseWishart{std::move(space), std::move(symmetric), factor.lower(), dof};
    }

    /** fromScaleAndDegreesOfFreedom() in the default space. */
    template <typename Derived>
        requires internal::SizedByLength<Space_>
    [[nodiscard]] static std::expected<InverseWishart, NumericError>
    fromScaleAndDegreesOfFreedom(Eigen::MatrixBase<Derived> const & scale, Scalar dof)
    {
        Space_ space{};
        internal::fitValueDimension(space, scale.rows());
        return fromScaleAndDegreesOfFreedom(std::move(space), scale, dof);
    }

    /** \returns the InverseWishart with the mean \a mean, of which only the lower triangle is read, and
     * \a dof degrees of freedom, greater than \f$ p + 1 \f$, where the mean exists, over the differences
     * of \a space: the scale matrix \f$ (\nu - p - 1) \bar X \f$; or NumericError::NotPositiveDefinite
     * if \a mean isn't positive definite
     */
    template <typename Derived>
    [[nodiscard]] static std::expected<InverseWishart, NumericError>
    fromMeanAndDegreesOfFreedom(Space_ space, Eigen::MatrixBase<Derived> const & mean, Scalar dof)
    {
        Index const p = Emrys::differenceDimension(space);
        EMRYS_FILTER_ASSERT(isFinite(dof) && dof > Scalar(p + 1) && "an inverse Wishart's mean needs dof above p + 1");
        MatrixType const scale = (dof - Scalar(p + 1)) * mean;
        return fromScaleAndDegreesOfFreedom(std::move(space), scale, dof);
    }

    /** fromMeanAndDegreesOfFreedom() in the default space. */
    template <typename Derived>
        requires internal::SizedByLength<Space_>
    [[nodiscard]] static std::expected<InverseWishart, NumericError>
    fromMeanAndDegreesOfFreedom(Eigen::MatrixBase<Derived> const & mean, Scalar dof)
    {
        Space_ space{};
        internal::fitValueDimension(space, mean.rows());
        return fromMeanAndDegreesOfFreedom(std::move(space), mean, dof);
    }

    /** \returns \f$ p \f$, the rows of a covariance */
    [[nodiscard]] Index
    differenceDimension() const
    {
        return m_scale.rows();
    }

    /** \returns the space whose differences the covariance is over */
    [[nodiscard]] Space_ const &
    space() const
    {
        return m_space;
    }

    /** \returns the degrees of freedom \f$ \nu \f$ */
    [[nodiscard]] Scalar
    degreesOfFreedom() const
    {
        return m_dof;
    }

    /** \returns the scale matrix \f$ V \f$, symmetric */
    [[nodiscard]] MatrixType const &
    scaleMatrix() const
    {
        return m_scale;
    }

    /** \returns the lower Cholesky factor of the scale matrix */
    [[nodiscard]] MatrixType const &
    scaleLower() const
    {
        return m_scaleLower;
    }

    /** \returns the mean \f$ V / (\nu - p - 1) \f$, infinite where \f$ \nu \le p + 1 \f$, where it
     * doesn't exist
     */
    [[nodiscard]] MatrixType
    mean() const
    {
        Scalar const excess = m_dof - Scalar(differenceDimension() + 1);
        if (!(excess > Scalar(0)))
        {
            return MatrixType::Constant(
                differenceDimension(),
                differenceDimension(),
                std::numeric_limits<Scalar>::infinity()
            );
        }
        return m_scale / excess;
    }

    /** \returns the log of the density at the covariance \a x, of which only the lower triangle is
     * read, \f$ -\infty \f$ where it isn't positive definite
     */
    template <typename Derived>
    [[nodiscard]] Scalar
    logDensity(Eigen::MatrixBase<Derived> const & x) const
    {
        Index const p = differenceDimension();
        EMRYS_FILTER_ASSERT(x.rows() == p && x.cols() == p);
        MatrixType const symmetric = x.template selfadjointView<Eigen::Lower>();
        auto const factor = CholeskyFactorization<MatrixType>{symmetric};
        if (!factor.isPositiveDefinite())
        {
            return -std::numeric_limits<Scalar>::infinity();
        }
        // tr(V X^-1) = |L_X^-1 C|_F^2, with V = C C^T and X = L_X L_X^T.
        MatrixType const lower = factor.lower();
        MatrixType const whitened = lower.template triangularView<Eigen::Lower>().solve(m_scaleLower);
        Scalar const trace = whitened.squaredNorm();
        return m_logNormalizer - Scalar(0.5) * (m_dof + Scalar(p + 1)) * factor.logDeterminant() - Scalar(0.5) * trace;
    }

    /** \returns the density at \a x */
    template <typename Derived>
    [[nodiscard]] Scalar
    density(Eigen::MatrixBase<Derived> const & x) const
    {
        return Eigen::numext::exp(logDensity(x));
    }

private:

    /** The InverseWishart over \a space with the scale \a scale, its lower Cholesky factor \a lower,
     * and \a dof degrees of freedom; only the factories call this.
     */
    InverseWishart(Space_ space, MatrixType scale, MatrixType lower, Scalar dof)
        : m_space{std::move(space)}
        , m_scale{std::move(scale)}
        , m_scaleLower{std::move(lower)}
        , m_dof{dof}
    {
        Index const p = differenceDimension();
        Scalar const half = Scalar(0.5) * m_dof;
        Scalar logMultivariateGamma = Scalar(0.25) * Scalar(p * (p - 1)) * Eigen::numext::log(pi<Scalar>());
        for (Index j = 0; j < p; ++j)
        {
            logMultivariateGamma += logGamma<Scalar>(half - Scalar(0.5) * Scalar(j));
        }
        Scalar const logDeterminant = Scalar(2) * m_scaleLower.diagonal().array().log().sum();
        m_logNormalizer =
            half * logDeterminant - half * Scalar(p) * Eigen::numext::log(Scalar(2)) - logMultivariateGamma;
    }

    EMRYS_FILTER_NO_UNIQUE_ADDRESS Space_ m_space;  ///< the space whose differences it is over
    MatrixType m_scale;                             ///< the scale matrix \f$ V \f$
    MatrixType m_scaleLower;                        ///< its lower Cholesky factor \f$ C \f$
    Scalar m_dof;                                   ///< the degrees of freedom \f$ \nu \f$
    Scalar m_logNormalizer = 0;  ///< \f$ \frac\nu2 \log|V| - \frac{\nu p}2 \log 2 - \log\Gamma_p(\nu/2) \f$
};

/** \ingroup Distributions
 * \returns one draw from \a inverseWishart, the inverse of a Wishart draw by the Bartlett
 * decomposition: with \f$ V = C C^T \f$ and \f$ A \f$ lower triangular, \f$ A_{ii} \f$ the root of a
 * \f$ \chi^2_{\nu - i} \f$ draw (\f$ i \f$ from 0) and \f$ A_{ij} \f$ standard normal below the
 * diagonal, \f$ X = (C A^{-T})(C A^{-T})^T \f$.
 */
template <typename Scalar, typename Space, std::uniform_random_bit_generator G>
[[nodiscard]] typename InverseWishart<Space, Scalar>::MatrixType
drawSample(InverseWishart<Space, Scalar> const & inverseWishart, G & rng)
{
    static_assert(std::floating_point<Scalar>, "sampling requires a standard floating-point scalar");
    using Matrix = typename InverseWishart<Space, Scalar>::MatrixType;
    Eigen::Index const p = inverseWishart.differenceDimension();
    Matrix bartlett = Matrix::Zero(p, p);
    auto normal = std::normal_distribution<Scalar>{};
    for (Eigen::Index j = 0; j < p; ++j)
    {
        bartlett(j, j) =
            std::sqrt(std::chi_squared_distribution<Scalar>{inverseWishart.degreesOfFreedom() - Scalar(j)}(rng));
        for (Eigen::Index i = j + 1; i < p; ++i)
        {
            bartlett(i, j) = normal(rng);
        }
    }
    // B^T = A^-1 C^T, so B = C A^-T and X = B B^T.
    Matrix const factorTransposed =
        bartlett.template triangularView<Eigen::Lower>().solve(Matrix{inverseWishart.scaleLower().transpose()});
    Matrix result = factorTransposed.transpose() * factorTransposed;
    return result;
}

}  // namespace Emrys
