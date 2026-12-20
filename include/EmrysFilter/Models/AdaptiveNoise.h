#pragma once

/** \file
 * The named arguments of a call that replace or adapt a model's noise for that call: measurementNoise()
 * of observe(), with forgetting(), uncertainPrediction() of observe(), and processNoise() of
 * propagate() (decisions.md [adaptive-noise]). Read MeasurementModel.h next.
 */

#include <cstddef>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Variance.h>
#include <EmrysFilter/Distributions/InverseGamma.h>
#include <EmrysFilter/Distributions/InverseWishart.h>
#include <EmrysFilter/Models/NamedArguments.h>

namespace Emrys
{

/** \ingroup NamedArguments
 * \brief How much of an adapted noise's evidence carries to the next update, as forgetting() gives
 * it: the factor \f$ \rho \in (0, 1] \f$ by which the noise's posterior is spread before the next
 * update, so that old measurements count for less (\ref Sarkka2009 "Särkkä and Nummenmaa 2009",
 * eq. 8; \ref Sarkka2013b "Särkkä and Hartikainen 2013", eq. 14). 1 holds the noise fixed in time.
 *
 * \tparam Scalar  the scalar it is held in
 */
template <RealScalar Scalar = double>
struct Forgetting
{
    Scalar factor = Scalar(1);  ///< \f$ \rho \f$
};

/** \ingroup NamedArguments
 * \returns the Forgetting of the factor \a rho, in \f$ (0, 1] \f$, which it asserts
 */
template <RealScalar Scalar>
[[nodiscard]] Forgetting<Scalar>
forgetting(Scalar rho)
{
    EMRYS_FILTER_ASSERT(rho > Scalar(0) && rho <= Scalar(1) && "a forgetting factor lies in (0, 1]");
    return {rho};
}

namespace internal
{

/** Whether \a T is an InverseGamma. */
template <typename T>
inline constexpr bool isInverseGamma = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename S, typename Scalar>
inline constexpr bool isInverseGamma<InverseGamma<S, Scalar>> = true;

/// \endcond

/** Whether \a T is a prior of an adapted noise: an InverseGamma or an InverseWishart. */
template <typename T>
inline constexpr bool isNoisePrior = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename S, typename Scalar>
inline constexpr bool isNoisePrior<InverseGamma<S, Scalar>> = true;

template <typename S, typename Scalar>
inline constexpr bool isNoisePrior<InverseWishart<S, Scalar>> = true;

/// \endcond

}  // namespace internal

/** \ingroup NamedArguments
 * \brief A measurement's noise for one observe(), as measurementNoise() gives it, in place of its
 * model's: a fixed covariance, which any method takes, or the prior of an adapted noise, which
 * methods::VariationalBayes updates and writes its posterior back to (decisions.md [adaptive-noise],
 * [output-parameters]).
 *
 * \tparam Part  the covariance, Variance, or StandardDeviation held, or the InverseGamma or
 *               InverseWishart prior, held by reference
 */
template <typename Part>
class MeasurementNoise
{
public:

    using PartType = Part;  ///< what it holds

    /// whether it is the prior of an adapted noise, whose posterior the update writes back
    static constexpr bool Adaptive = internal::isNoisePrior<std::remove_cvref_t<Part>>;

    /** The fixed noise \a part. */
    explicit MeasurementNoise(Part part)
        requires(!Adaptive)
        : m_part{std::move(part)}
    {}

    /** The prior \a prior, which the update writes its posterior to, carried with \a forgetting. */
    template <typename Scalar>
    MeasurementNoise(Part prior, Forgetting<Scalar> forgetting)
        requires(Adaptive)
        : m_part{&prior}
        , m_forgetting{double(forgetting.factor)}
    {}

    /** \returns what it holds: the fixed noise, or the prior, which the update writes */
    [[nodiscard]] auto &
    part() const
    {
        if constexpr (Adaptive)
        {
            return *m_part;
        }
        else
        {
            return m_part;
        }
    }

    /** \returns the forgetting factor \f$ \rho \f$ of an adapted noise */
    [[nodiscard]] double
    forgetting() const
    {
        return m_forgetting;
    }

    /** \returns the fixed noise as additive noise over the whole output space */
    [[nodiscard]] auto
    additive() const
        requires(!Adaptive)
    {
        return AdditiveNoise<std::remove_cvref_t<Part> const &>{m_part};
    }

private:

    /// the fixed noise, or the prior's address
    std::conditional_t<Adaptive, std::remove_reference_t<Part> *, std::remove_cvref_t<Part>> m_part;
    double m_forgetting = 1;  ///< \f$ \rho \f$
};

/** \ingroup NamedArguments
 * \returns the MeasurementNoise of \a prior, an InverseGamma of the variances or an InverseWishart of
 * the covariance, for methods::VariationalBayes, which writes the noise's posterior back to it, carried
 * to the next update with \a rho, forgetting(1) by default (decisions.md [adaptive-noise]):
 * <tt>observe(methods::variationalBayes(), model, z, measurementNoise(noise, forgetting(0.98)))</tt>
 */
template <typename Prior, RealScalar Scalar = double>
    requires internal::isNoisePrior<Prior>
[[nodiscard]] MeasurementNoise<Prior &>
measurementNoise(Prior & prior, Forgetting<Scalar> rho = {})
{
    return MeasurementNoise<Prior &>{prior, rho};
}

/** \ingroup NamedArguments
 * Refused: an adapted noise's prior is given by reference, so that the update writes its posterior
 * back to it.
 */
template <typename Prior, RealScalar Scalar = double>
    requires internal::isNoisePrior<Prior>
void
measurementNoise(Prior const &&, Forgetting<Scalar> = {}) = delete;

/** \ingroup NamedArguments
 * \returns the MeasurementNoise of \a part, a covariance over the output's differences, a Variance, or a
 * StandardDeviation, zero-mean noise for this observe() in place of the model's, by any method:
 * <tt>observe(methods::linearized(), model, z, measurementNoise(R))</tt>, as SageHusa gives its estimate
 */
template <typename Part>
    requires(!internal::isNoisePrior<std::remove_cvref_t<Part>>)
[[nodiscard]] MeasurementNoise<std::remove_cvref_t<Part>>
measurementNoise(Part && part)
{
    static_assert(
        internal::isNoiseCovariance<std::remove_cvref_t<Part>> || internal::VarianceArgument<std::remove_cvref_t<Part>>,
        "measurementNoise() takes a covariance, a Variance, or a StandardDeviation, zero-mean noise for this call; or "
        "an InverseGamma or an InverseWishart, the prior of an adapted noise, by reference"
    );
    return MeasurementNoise<std::remove_cvref_t<Part>>{std::forward<Part>(part)};
}

/** \ingroup NamedArguments
 * \brief That the predicted covariance of the state is itself uncertain at one update, as
 * uncertainPrediction() gives it: an InverseWishart about the filter's own with \f$ n + \tau + 1 \f$
 * degrees of freedom and the scale \f$ \tau P \f$, whose mean is \f$ P \f$, which methods::VariationalBayes
 * infers with the state and an adapted measurement noise (\ref Huang2018 "Huang et al. 2018", eqs. 9 to 11).
 *
 * \tparam Scalar  the scalar \f$ \tau \f$ is held in
 */
template <RealScalar Scalar = double>
struct UncertainPrediction
{
    Scalar tau = Scalar(3);  ///< \f$ \tau \ge 0 \f$, the confidence in the predicted covariance
};

/** \ingroup NamedArguments
 * \returns the UncertainPrediction of \a tau, not negative, which it asserts. Huang et al. tune it in
 * \f$ [2, 6] \f$ and use 3, the default.
 */
template <RealScalar Scalar = double>
[[nodiscard]] UncertainPrediction<Scalar>
uncertainPrediction(Scalar tau = Scalar(3))
{
    EMRYS_FILTER_ASSERT(tau >= Scalar(0) && "an uncertain prediction's tau must not be negative");
    return {tau};
}

/** \ingroup NamedArguments
 * \brief A process model's noise for one propagate(), as processNoise() gives it, in place of the
 * model's: a covariance over the whole state's differences, dense, of which the lower triangle is read,
 * or diagonal, zero-mean (decisions.md [adaptive-noise]).
 *
 * \tparam Part  the covariance held
 */
template <typename Part>
class ProcessNoise
{
public:

    using PartType = Part;  ///< what it holds

    /** The noise \a part. */
    explicit ProcessNoise(Part part)
        : m_part{std::move(part)}
    {}

    /** \returns the noise */
    [[nodiscard]] Part const &
    part() const
    {
        return m_part;
    }

private:

    Part m_part;  ///< the noise
};

/** \ingroup NamedArguments
 * \returns the ProcessNoise of \a part, a covariance over the whole state's differences, dense or
 * diagonal, for this propagate() in place of the model's \f$ Q \f$, by a filter in the covariance form:
 * <tt>filter.propagate(dt, processNoise(Qk))</tt>, as SageHusa gives its estimate
 */
template <typename Part>
[[nodiscard]] ProcessNoise<std::remove_cvref_t<Part>>
processNoise(Part && part)
{
    static_assert(
        CovarianceExpression<std::remove_cvref_t<Part>>,
        "processNoise() takes a covariance over the state's differences, a dense matrix or a diagonal, the step's Q"
    );
    return ProcessNoise<std::remove_cvref_t<Part>>{std::forward<Part>(part)};
}

namespace internal
{

/** Whether \a T is a MeasurementNoise. */
template <typename T>
inline constexpr bool isMeasurementNoise = false;

/** Whether \a T is an UncertainPrediction. */
template <typename T>
inline constexpr bool isUncertainPrediction = false;

/** Whether \a T is a ProcessNoise. */
template <typename T>
inline constexpr bool isProcessNoise = false;

/** Whether one of \a Args is a ProcessNoise. */
template <typename... Args>
inline constexpr bool givesProcessNoise = (isProcessNoise<std::remove_cvref_t<Args>> || ...);

/** \returns the step's process noise \f$ Q \f$: the processNoise() among \a args as the dense \a Matrix,
 * or \a modelNoise, the model's, as it is, where none is given
 */
template <typename Matrix, typename Noise, typename... Args>
[[nodiscard]] decltype(auto)
processNoiseOr(Noise const & modelNoise, Args const &... args)
{
    static_assert(
        (std::size_t{isProcessNoise<std::remove_cvref_t<Args>>} + ... + 0) <= 1,
        "give the step's processNoise() once"
    );
    if constexpr (givesProcessNoise<Args...>)
    {
        Matrix result;
        auto const take = [&](auto const & arg) {
            if constexpr (isProcessNoise<std::remove_cvref_t<decltype(arg)>>)
            {
                result = denseCovariance<Matrix>(arg.part());
            }
        };
        (take(args), ...);
        return result;
    }
    else
    {
        return (modelNoise);
    }
}

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Part>
inline constexpr bool isMeasurementNoise<MeasurementNoise<Part>> = true;

template <typename Scalar>
inline constexpr bool isUncertainPrediction<UncertainPrediction<Scalar>> = true;

template <typename Part>
inline constexpr bool isProcessNoise<ProcessNoise<Part>> = true;

/// \endcond

}  // namespace internal

}  // namespace Emrys
