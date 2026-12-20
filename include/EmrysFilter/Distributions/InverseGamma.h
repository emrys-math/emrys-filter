#pragma once

/** \file
 * InverseGamma: independent inverse-gamma distributions on the coordinates, the conjugate prior of
 * a Gaussian's unknown variances, with a parameterization by mean and degrees of freedom, and its
 * draws. An immutable value, its own parameters, built only by named factories, whose positive
 * shapes and scales are the caller's to give (decisions.md [params-and-density], [checked-factories],
 * [named-values]). Read InverseWishart.h next.
 */

#include <cmath>
#include <concepts>
#include <limits>
#include <random>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Distributions/Gamma.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/SampleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

/** \ingroup Distributions
 * \brief Independent inverse-gamma distributions on the coordinates, for unknown variances, such as
 * those of a sensor's noise that a filter learns as it runs.
 *
 * The [inverse-gamma distribution](https://en.wikipedia.org/wiki/Inverse-gamma_distribution) in its
 * shape and scale parameterization. Coordinate \f$ i \f$ has shape \f$ \alpha_i \f$ and scale
 * \f$ \beta_i \f$:
 * \f[ p(x_i) = \frac{\beta_i^{\alpha_i}}{\Gamma(\alpha_i)} x_i^{-\alpha_i - 1} e^{-\beta_i / x_i}, \quad x_i > 0, \f]
 * with mean \f$ \beta_i / (\alpha_i - 1) \f$ for \f$ \alpha_i > 1 \f$ and variance
 * \f$ \beta_i^2 / ((\alpha_i - 1)^2 (\alpha_i - 2)) \f$ for \f$ \alpha_i > 2 \f$. \f$ 1 / x_i \f$ is
 * Gamma with shape \f$ \alpha_i \f$ and scale \f$ 1 / \beta_i \f$.
 *
 * As the prior of a variance, it is given by its mean, the nominal variance, and its degrees of
 * freedom \f$ \nu \f$, the measurements' worth of confidence in it: shape \f$ \nu / 2 \f$ and
 * scale \f$ \bar\sigma^2 (\nu - 2) / 2 \f$, the scaled inverse \f$ \chi^2 \f$ (see
 * fromMeanAndDegreesOfFreedom()). Each measurement a variational Bayes update conditions on adds
 * \f$ 1/2 \f$ to the shape, one degree of freedom (methods::VariationalBayes).
 *
 * \code
 * auto const variances = InverseGamma<Linear<2>>::fromMeanAndDegreesOfFreedom(Eigen::Vector2d{0.25, 0.01}, 4.0);
 * auto const noise = observe(methods::variationalBayes(), ranger, z, measurementNoise(variances));
 * \endcode
 *
 * Every coordinate's space must contain all of <tt>[0, ∞)</tt> without wrapping it, as Linear
 * does, as Gamma's must. An InverseGamma is an immutable value that owns its parameters, built by a
 * factory named for the values it takes [named-values]. Every shape and scale must be positive and
 * finite, and the degrees of freedom above 2, where the mean exists, which the caller checks with one
 * comparison each, so a factory asserts it rather than returning an error [checked-factories].
 * Without assertions, an invalid one gives a NaN density and NaN draws.
 *
 * \tparam Space_   space of the coordinates (see \ref Spaces)
 * \tparam Scalar_  scalar type, \c double by default
 *
 * \sa drawSamples(InverseGamma const &, Eigen::Index, G &), InverseWishart
 */
template <Space Space_, RealScalar Scalar_ = double>
class InverseGamma
{
public:

    using Scalar = Scalar_;                               ///< the scalar type
    using Index = Eigen::Index;                           ///< Eigen's index type
    using SpaceType = Space_;                             ///< the space the values live in
    using MomentsType = Moments<Space_, Scalar_>;         ///< a mean and covariance together
    using VectorType = typename MomentsType::VectorType;  ///< a value
    using MatrixType = typename MomentsType::MatrixType;  ///< a matrix over differences

    /// the length of a value, or Eigen::Dynamic
    static constexpr int ValueDimensionAtCompileTime = MomentsType::ValueDimensionAtCompileTime;

    /// a bound on the length of a value, or Eigen::Dynamic
    static constexpr int MaxValueDimensionAtCompileTime = MomentsType::MaxValueDimensionAtCompileTime;

    /// the length of a difference and the rows of a covariance, or Eigen::Dynamic
    static constexpr int DifferenceDimensionAtCompileTime = MomentsType::DifferenceDimensionAtCompileTime;

    /// a bound on the length of a difference, or Eigen::Dynamic
    static constexpr int MaxDifferenceDimensionAtCompileTime = MomentsType::MaxDifferenceDimensionAtCompileTime;

    static_assert(
        internal::hasEqualSizes<Space_>,
        "an inverse-gamma distribution needs a space whose values and differences have the same coordinates"
    );
    static_assert(
        internal::holdsHalfLine<Space_>(),
        "an inverse-gamma distribution needs every coordinate to contain [0, inf) without folding it"
    );

    /** \returns the InverseGamma with shape \a shape and scale \a scale in \a space, each positive
     * and finite. Each is a vector with one entry per coordinate, or a scalar shared by every
     * coordinate. A space with one resizable block is resized to a vector parameter's size; with only
     * scalars it keeps its own size.
     */
    template <typename Shape, typename Scale>
    [[nodiscard]] static InverseGamma
    fromShapeAndScale(Space_ space, Shape const & shape, Scale const & scale)
    {
        Index const n = parameterSize(shape, scale, Emrys::valueDimension(space));
        internal::fitValueDimension(space, n);
        VectorType shapes = broadcast(shape, n);
        VectorType scales = broadcast(scale, n);
        EMRYS_FILTER_ASSERT(isValid(shapes) && isValid(scales) && "a shape or scale is not positive and finite");
        return InverseGamma{std::move(space), std::move(shapes), std::move(scales)};
    }

    /** fromShapeAndScale() in the default space. */
    template <typename Shape, typename Scale>
        requires internal::SizedByLength<Space_>
    [[nodiscard]] static InverseGamma
    fromShapeAndScale(Shape const & shape, Scale const & scale)
    {
        return fromShapeAndScale(Space_{}, shape, scale);
    }

    /** \returns the InverseGamma with mean \a mean, positive and finite, and \a dof degrees of
     * freedom, above 2, in \a space: shape \f$ \nu / 2 \f$ and scale \f$ \bar x (\nu - 2) / 2 \f$, the
     * scaled inverse \f$ \chi^2 \f$ with \f$ \nu \f$ degrees of freedom whose mean is \f$ \bar x \f$.
     * Each is a vector with one entry per coordinate, or a scalar shared by every coordinate.
     */
    template <typename Mean, typename Dof>
    [[nodiscard]] static InverseGamma
    fromMeanAndDegreesOfFreedom(Space_ space, Mean const & mean, Dof const & dof)
    {
        Index const n = parameterSize(mean, dof, Emrys::valueDimension(space));
        VectorType const mu = broadcast(mean, n);
        VectorType const nu = broadcast(dof, n);
        bool const valid = isValid(mu) && allFinite(nu) && (nu.array() > Scalar(2)).all();
        EMRYS_FILTER_ASSERT(valid && "a mean is not positive and finite, or a degrees of freedom not above 2");
        VectorType shapes = (Scalar(0.5) * nu.array()).matrix();
        VectorType scales = (Scalar(0.5) * mu.array() * (nu.array() - Scalar(2))).matrix();
        if (valid)
        {
            // A shape or scale can still overflow, which fromShapeAndScale() reports.
            return fromShapeAndScale(std::move(space), shapes, scales);
        }
        // An invalid argument is reported once, and its coordinates draw NaN [value-preconditions].
        internal::fitValueDimension(space, n);
        return InverseGamma{std::move(space), std::move(shapes), std::move(scales)};
    }

    /** fromMeanAndDegreesOfFreedom() in the default space. */
    template <typename Mean, typename Dof>
        requires internal::SizedByLength<Space_>
    [[nodiscard]] static InverseGamma
    fromMeanAndDegreesOfFreedom(Mean const & mean, Dof const & dof)
    {
        return fromMeanAndDegreesOfFreedom(Space_{}, mean, dof);
    }

    /** \returns the number of coordinates */
    [[nodiscard]] Index
    valueDimension() const
    {
        return m_shape.size();
    }

    /** \returns the same: the coordinates have plain differences */
    [[nodiscard]] Index
    differenceDimension() const
    {
        return m_shape.size();
    }

    /** \returns the space the coordinates are in, with its sizes */
    [[nodiscard]] Space_ const &
    space() const
    {
        return m_space;
    }

    /** \returns the shape \f$ \alpha \f$ of each coordinate */
    [[nodiscard]] VectorType const &
    shape() const
    {
        return m_shape;
    }

    /** \returns the scale \f$ \beta \f$ of each coordinate */
    [[nodiscard]] VectorType const &
    scale() const
    {
        return m_scale;
    }

    /** \returns the log of the density at \a x, \f$ -\infty \f$ if any coordinate is not positive */
    template <typename Derived>
    [[nodiscard]] Scalar
    logDensity(Eigen::MatrixBase<Derived> const & x) const
    {
        static_assert(Derived::IsVectorAtCompileTime, "logDensity() expects a vector");
        EMRYS_FILTER_ASSERT(x.size() == valueDimension());
        Scalar result = m_logNormalizer;
        for (Index i = 0; i < valueDimension(); ++i)
        {
            Scalar const xi = x(i);
            if (!(xi > Scalar(0)))
            {
                return -std::numeric_limits<Scalar>::infinity();
            }
            result -= (m_shape(i) + Scalar(1)) * Eigen::numext::log(xi) + m_scale(i) / xi;
        }
        return result;
    }

    /** \returns the density at \a x */
    template <typename Derived>
    [[nodiscard]] Scalar
    density(Eigen::MatrixBase<Derived> const & x) const
    {
        return Eigen::numext::exp(logDensity(x));
    }

    /** \returns the mean \f$ \beta / (\alpha - 1) \f$ and the diagonal covariance
     * \f$ \beta^2 / ((\alpha - 1)^2 (\alpha - 2)) \f$; infinite where the shape is at most 1 or 2,
     * where they don't exist
     */
    [[nodiscard]] MomentsType
    moments() const
    {
        auto result = MomentsType{valueDimension(), differenceDimension()};
        auto const infinity = std::numeric_limits<Scalar>::infinity();
        result.covarianceLower().setZero();
        for (Index i = 0; i < valueDimension(); ++i)
        {
            Scalar const a = m_shape(i);
            Scalar const mean = a > Scalar(1) ? m_scale(i) / (a - Scalar(1)) : infinity;
            result.mean()(i) = mean;
            result.covarianceLower()(i, i) = a > Scalar(2) ? mean * mean / (a - Scalar(2)) : infinity;
        }
        return result;
    }

private:

    /** The InverseGamma with the shapes \a shape and scales \a scale in \a space, which has their
     * size; only the factories call this.
     */
    InverseGamma(Space_ space, VectorType shape, VectorType scale)
        : m_space{std::move(space)}
        , m_shape{std::move(shape)}
        , m_scale{std::move(scale)}
    {
        for (Index i = 0; i < m_shape.size(); ++i)
        {
            m_logNormalizer += m_shape(i) * Eigen::numext::log(m_scale(i)) - logGamma<Scalar>(m_shape(i));
        }
    }

    /** \returns whether every entry of \a parameter is positive and finite */
    [[nodiscard]] static bool
    isValid(VectorType const & parameter)
    {
        return allFinite(parameter) && (parameter.array() > Scalar(0)).all();
    }

    /** Whether a parameter \a P is one number shared by every coordinate rather than a vector. */
    template <typename P>
    static constexpr bool isScalar = std::is_arithmetic_v<P>;

    /** \returns the size of whichever parameter is a vector, or \a spaceSize if both are scalars */
    template <typename A, typename B>
    [[nodiscard]] static Index
    parameterSize(A const & a, B const & b, Index spaceSize)
    {
        if constexpr (!isScalar<A>)
        {
            if constexpr (!isScalar<B>)
            {
                EMRYS_FILTER_ASSERT(a.size() == b.size() && "the parameters differ in size");
            }
            return a.size();
        }
        else if constexpr (!isScalar<B>)
        {
            return b.size();
        }
        else
        {
            return spaceSize;
        }
    }

    /** \returns the parameter \a p as a vector of \a n entries: repeated if it is one number */
    template <typename P>
    [[nodiscard]] static VectorType
    broadcast(P const & p, Index n)
    {
        if constexpr (isScalar<P>)
        {
            return VectorType::Constant(n, Scalar(p));
        }
        else
        {
            EMRYS_FILTER_ASSERT(p.size() == n);
            return VectorType{p};
        }
    }

    EMRYS_FILTER_NO_UNIQUE_ADDRESS Space_ m_space;  ///< the space the coordinates are in
    VectorType m_shape;                             ///< each coordinate's shape \f$ \alpha \f$
    VectorType m_scale;                             ///< each coordinate's scale \f$ \beta \f$
    Scalar m_logNormalizer = 0;                     ///< \f$ \sum_i (\alpha_i \log\beta_i - \log\Gamma(\alpha_i)) \f$
};

/** \ingroup Distributions
 * \returns one draw from \a inverseGamma, the reciprocal of a <tt>std::gamma_distribution</tt> draw
 * of shape \f$ \alpha \f$ and scale \f$ 1 / \beta \f$ on each coordinate, in a vector sized by the
 * space.
 */
template <typename Scalar, typename Space, std::uniform_random_bit_generator G>
[[nodiscard]] typename Moments<Space, Scalar>::VectorType
drawSample(InverseGamma<Space, Scalar> const & inverseGamma, G & rng)
{
    static_assert(std::floating_point<Scalar>, "sampling requires a standard floating-point scalar");
    auto sample = internal::uninitialized<typename Moments<Space, Scalar>::VectorType>();
    sample.resize(inverseGamma.valueDimension());
    for (Eigen::Index i = 0; i < sample.size(); ++i)
    {
        Scalar const shape = inverseGamma.shape()(i);
        Scalar const scale = inverseGamma.scale()(i);
        sample(i) = internal::isGammaParameterValid(shape, scale)
                      ? Scalar(1) / std::gamma_distribution<Scalar>{shape, Scalar(1) / scale}(rng)
                      : std::numeric_limits<Scalar>::quiet_NaN();
    }
    return sample;
}

/** \ingroup Distributions
 * \returns \a n independent draws from \a inverseGamma, one per column, each as drawSample() draws it.
 */
template <typename Scalar, typename Space, std::uniform_random_bit_generator G>
[[nodiscard]] SampleSet<Space, Scalar>
drawSamples(InverseGamma<Space, Scalar> const & inverseGamma, Eigen::Index n, G & rng)
{
    EMRYS_FILTER_ASSERT(n >= 0);
    auto samples = SampleSet<Space, Scalar>{inverseGamma.valueDimension(), n};
    for (Eigen::Index j = 0; j < n; ++j)
    {
        samples.col(j) = drawSample(inverseGamma, rng);
    }
    return samples;
}

}  // namespace Emrys
