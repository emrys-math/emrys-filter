#pragma once

/** \file
 * The alpha-beta and alpha-beta-gamma filters' gains (#18): alphaBeta() and alphaBetaGamma(), which
 * make the gain of a position block and its derivatives from the coefficients, as a Rows that observe() takes, and
 * alphaBetaCoefficients() and alphaBetaGammaCoefficients(), the coefficients of a TrackingIndex. steadyState() gives
 * a ConstantVelocity block's gain in closed form. Read Filters/FixedGainFilter.h next.
 */

#include <type_traits>

#include <Eigen/Core>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Time.h>
#include <EmrysFilter/Models/FixedGain.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SteadyState.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

/** \ingroup Models
 * \brief The tracking index \f$ \Lambda = \sigma_w T^2 / \sigma_v \f$ of \ref Kalata1984 "Kalata (1984)": the
 * position uncertainty that the target's maneuvers add over a step \f$ T \f$, for an acceleration of standard
 * deviation \f$ \sigma_w \f$ held over the step, against the standard deviation \f$ \sigma_v \f$ of the position
 * measurement.
 */
template <RealScalar Scalar = double>
struct TrackingIndex
{
    Scalar value;  ///< \f$ \Lambda \f$, positive
};

/// \cond DEDUCTION_GUIDES
template <typename Value>
    requires std::is_arithmetic_v<Value>
TrackingIndex(Value) -> TrackingIndex<internal::DeducedScalar<Value>>;

/// \endcond

/** \ingroup Models
 * \brief The coefficients of an alpha-beta filter, as alphaBetaCoefficients() returns them.
 */
template <RealScalar Scalar = double>
struct AlphaBetaCoefficients
{
    Scalar alpha;  ///< \f$ \alpha \f$: the position is corrected by \f$ \alpha \f$ times the position residual
    Scalar beta;   ///< \f$ \beta \f$: the velocity is corrected by \f$ \beta / T \f$ times it, for the step \f$ T \f$
};

/** \ingroup Models
 * \brief The coefficients of an alpha-beta-gamma filter, as alphaBetaGammaCoefficients() returns them.
 */
template <RealScalar Scalar = double>
struct AlphaBetaGammaCoefficients
{
    Scalar alpha;  ///< \f$ \alpha \f$, as AlphaBetaCoefficients::alpha
    Scalar beta;   ///< \f$ \beta \f$, as AlphaBetaCoefficients::beta

    /** \f$ \gamma \f$: the acceleration is corrected by \f$ \gamma / T^2 \f$ times the position residual.
     * Sources differ in this factor, some writing \f$ 2 \gamma / T^2 \f$ or \f$ \gamma / (2 T^2) \f$, so a
     * coefficient taken from one is converted first.
     */
    Scalar gamma;
};

/** \ingroup Models
 * \returns the coefficients of the alpha-beta filter that is the steady-state Kalman filter at the tracking index
 * \a index, for one position coordinate:
 * \f[ u + \frac{1}{u} = \frac{\Lambda + 4}{2}, \qquad \alpha = 1 - u^2, \qquad \beta = \Lambda u, \f]
 * with \f$ u \f$ the root below 1, which is \f$ \sqrt{1 - \alpha} \f$.
 *
 * The model is a position and a velocity whose acceleration is constant over each step and independent from step
 * to step, \f$ Q = \sigma_w^2 \, \Gamma \Gamma^T \f$ with \f$ \Gamma = (T^2 / 2, \; T)^T \f$, and a position
 * measurement of variance \f$ \sigma_v^2 \f$. It is not the model of ConstantVelocity, whose noise is white in
 * continuous time; steadyState() gives that model's gain, in closed form where the position is measured directly.
 *
 * Any noise \f$ Q \f$ on this model has a steady state that satisfies, with \f$ L^2 = q_{22} T^2 / r \f$ and
 * \f$ c = (q_{11} - q_{12} T) / (q_{22} T^2) \f$,
 * \f[ \frac{\beta^2}{1 - \alpha} = L^2, \qquad \alpha^2 + \alpha \beta - 2 \beta = c \, \beta^2, \f]
 * found by eliminating the covariance from the Riccati equation of \ref Kalman1960 "Kalman (1960)". With
 * \f$ u = \sqrt{1 - \alpha} \f$ and \f$ \beta = L u \f$ the two are the palindromic quartic
 * \f$ u^4 - L u^3 - (2 + c L^2) u^2 - L u + 1 = 0 \f$, which is a quadratic in \f$ u + 1/u \f$:
 * \f[ u + \frac{1}{u} = \frac{L + \sqrt{(1 + 4 c) L^2 + 16}}{2}. \f]
 * An acceleration held over the step has \f$ c = -1/4 \f$ and \f$ L = \Lambda \f$, and the result is the closed
 * form of \ref Kalata1984 "Kalata (1984)", as given in
 * [Alpha beta filter](https://en.wikipedia.org/wiki/Alpha_beta_filter), written another way: there
 * \f$ \sqrt{1 - \alpha} = (4 + \Lambda - \sqrt{8 \Lambda + \Lambda^2}) / 4 \f$. The tests check both against
 * steadyState().
 */
template <RealScalar Scalar>
[[nodiscard]] AlphaBetaCoefficients<Scalar>
alphaBetaCoefficients(TrackingIndex<Scalar> index)
{
    EMRYS_FILTER_ASSERT(index.value > Scalar(0) && "a tracking index is positive");
    auto const [alpha, beta] = internal::alphaBetaOfIndex(index.value, Scalar(-0.25));
    return {alpha, beta};
}

/** \ingroup Models
 * \returns the coefficients of the alpha-beta-gamma filter that is the steady-state Kalman filter at the tracking
 * index \a index, for one position coordinate: with \f$ s \f$ the real root between 0 and 1 of
 * \f[ s^3 + b s^2 + c s - 1 = 0, \qquad b = \frac{\Lambda}{2} - 3, \quad c = \frac{\Lambda}{2} + 3, \f]
 * found in closed form,
 * \f[ \alpha = 1 - s^2, \qquad \beta = 2 (1 - s)^2, \qquad \gamma = \frac{\beta^2}{2 \alpha}. \f]
 *
 * The model is a position, a velocity, and an acceleration whose acceleration takes an independent increment of
 * standard deviation \f$ \sigma_w \f$ over each step, held over the step,
 * \f$ Q = \sigma_w^2 \, \Gamma \Gamma^T \f$ with \f$ \Gamma = (T^2 / 2, \; T, \; 1)^T \f$, and a position
 * measurement of variance \f$ \sigma_v^2 \f$. It is not the model of ConstantAcceleration, whose jerk is white in
 * continuous time; steadyState() gives that model's gain.
 *
 * The tracking index is \ref Kalata1984 "Kalata's (1984)" and the closed form
 * \ref Gray1993 "Gray and Murray's (1993)", as given in
 * [Alpha beta filter](https://en.wikipedia.org/wiki/Alpha_beta_filter). The tests check it against steadyState()
 * on the model above, whose gain is \f$ (\alpha, \; \beta / T, \; \gamma / T^2) \f$.
 */
template <RealScalar Scalar>
[[nodiscard]] AlphaBetaGammaCoefficients<Scalar>
alphaBetaGammaCoefficients(TrackingIndex<Scalar> index)
{
    Scalar const lambda = index.value;
    EMRYS_FILTER_ASSERT(lambda > Scalar(0) && "a tracking index is positive");
    Scalar const b = lambda / Scalar(2) - Scalar(3);
    Scalar const c = lambda / Scalar(2) + Scalar(3);
    Scalar const d = Scalar(-1);
    // Cardano's formula for the depressed cubic t^3 + p t + q = 0, with s = t - b / 3.
    Scalar const p = c - b * b / Scalar(3);
    Scalar const q = Scalar(2) * b * b * b / Scalar(27) - b * c / Scalar(3) + d;
    Scalar const v = Eigen::numext::sqrt(Scalar(q * q + Scalar(4) * p * p * p / Scalar(27)));
    Scalar const z = -Eigen::numext::cbrt(Scalar((q + v) / Scalar(2)));
    Scalar const s = z - p / (Scalar(3) * z) - b / Scalar(3);
    Scalar const alpha = Scalar(1) - s * s;
    Scalar const beta = Scalar(2) * (Scalar(1) - s) * (Scalar(1) - s);
    Scalar const gamma = beta * beta / (Scalar(2) * alpha);
    return {alpha, beta, gamma};
}

namespace internal
{

/** The number of difference coordinates of the block \a Tag, which an alpha-beta gain needs fixed by its type. */
template <typename Tag>
inline constexpr int alphaBetaDimension = valueDimensionAtCompileTime<DifferenceSpace<Tag>>;

/** \returns \a factor times the identity over the differences of the block \a Tag, in \a Scalar */
template <typename Tag, typename Scalar>
[[nodiscard]] auto
scaledIdentity(Scalar factor)
{
    using Matrix = Eigen::Matrix<Scalar, alphaBetaDimension<Tag>, alphaBetaDimension<Tag>>;
    Matrix result = factor * Matrix::Identity();
    return result;
}

}  // namespace internal

/** \ingroup Models
 * \returns the gain of the alpha-beta filter with the coefficients \a coefficients over the step \a dt, for a
 * state with the blocks \a Position and \a Velocity, each coordinate of the position measured directly: the
 * position is corrected by \f$ \alpha \f$ times the residual and the velocity by \f$ \beta / T \f$ times it, the
 * same on every coordinate. It is a Rows of the two blocks' rows of the gain, which observe() takes.
 *
 * \code
 * auto const gain = alphaBeta<Position, Velocity>(AlphaBetaCoefficients{.alpha = 0.5, .beta = 0.2}, dt);
 * auto filter = FixedGainFilter{State{}, fixedStep(ConstantVelocity<Position, Velocity>{q}, dt), mean};
 * filter.propagate();
 * filter.update(observe(gain, radar, z));
 * \endcode
 *
 * The coefficients state no noise, so there is no innovation covariance to give observe(), and the update returns
 * the bare residual. The two blocks have the same fixed number of coordinates; other blocks of the state are not
 * corrected. Coefficients that differ by coordinate are a Rows of diagonal matrices, written directly:
 *
 * \code
 * auto const gain = Rows{on<Position>(alpha.asDiagonal().toDenseMatrix()),
 *                        on<Velocity>((beta / dt).asDiagonal().toDenseMatrix())};
 * \endcode
 *
 * The alpha-beta filter, as given in [Alpha beta filter](https://en.wikipedia.org/wiki/Alpha_beta_filter). On a
 * constant-velocity propagation its error has the characteristic polynomial
 * \f$ z^2 + (\alpha + \beta - 2) z + (1 - \alpha) \f$, whose roots are inside the unit circle exactly when
 * \f$ \alpha > 0 \f$, \f$ \beta > 0 \f$, and \f$ 4 - 2 \alpha - \beta > 0 \f$, which is asserted.
 *
 * \sa alphaBetaCoefficients(), alphaBetaGamma(), FixedGainFilter
 */
template <typename Position, typename Velocity, RealScalar Scalar>
[[nodiscard]] auto
alphaBeta(AlphaBetaCoefficients<Scalar> coefficients, TimeStep<Scalar> auto const & dt)
{
    static_assert(
        internal::alphaBetaDimension<Position> != Eigen::Dynamic
            && internal::alphaBetaDimension<Position> == internal::alphaBetaDimension<Velocity>,
        "an alpha-beta gain is for a position block and a velocity block of the same fixed number of coordinates"
    );
    Scalar const step = internal::toScalarTime<Scalar>(dt);
    EMRYS_FILTER_ASSERT(step > Scalar(0) && "an alpha-beta gain is over a positive step");
    EMRYS_FILTER_ASSERT(
        coefficients.alpha > Scalar(0) && coefficients.beta > Scalar(0)
        && Scalar(4) - Scalar(2) * coefficients.alpha - coefficients.beta > Scalar(0)
        && "the coefficients of an alpha-beta filter must make it stable"
    );
    return Rows{
        on<Position>(internal::scaledIdentity<Position, Scalar>(coefficients.alpha)),
        on<Velocity>(internal::scaledIdentity<Velocity, Scalar>(coefficients.beta / step))
    };
}

/** \ingroup Models
 * \returns the gain of the alpha-beta-gamma filter with the coefficients \a coefficients over the step \a dt, for
 * a state with the blocks \a Position, \a Velocity, and \a Acceleration, each coordinate of the position measured
 * directly: alphaBeta()'s corrections, and the acceleration corrected by \f$ \gamma / T^2 \f$ times the residual.
 *
 * The alpha-beta-gamma filter, as given in [Alpha beta filter](https://en.wikipedia.org/wiki/Alpha_beta_filter),
 * with the factor on \f$ \gamma \f$ under which alphaBetaGammaCoefficients() gives the steady-state gain (see
 * AlphaBetaGammaCoefficients::gamma). The coefficients must be positive, which is asserted; their stability is the
 * caller's to check.
 *
 * \sa alphaBetaGammaCoefficients(), alphaBeta(), FixedGainFilter
 */
template <typename Position, typename Velocity, typename Acceleration, RealScalar Scalar>
[[nodiscard]] auto
alphaBetaGamma(AlphaBetaGammaCoefficients<Scalar> coefficients, TimeStep<Scalar> auto const & dt)
{
    static_assert(
        internal::alphaBetaDimension<Position> != Eigen::Dynamic
            && internal::alphaBetaDimension<Position> == internal::alphaBetaDimension<Velocity>
            && internal::alphaBetaDimension<Position> == internal::alphaBetaDimension<Acceleration>,
        "an alpha-beta-gamma gain is for position, velocity, and acceleration blocks of the same fixed number of "
        "coordinates"
    );
    Scalar const step = internal::toScalarTime<Scalar>(dt);
    EMRYS_FILTER_ASSERT(step > Scalar(0) && "an alpha-beta-gamma gain is over a positive step");
    EMRYS_FILTER_ASSERT(
        coefficients.alpha > Scalar(0) && coefficients.beta > Scalar(0) && coefficients.gamma > Scalar(0)
        && "the coefficients of an alpha-beta-gamma filter are positive"
    );
    return Rows{
        on<Position>(internal::scaledIdentity<Position, Scalar>(coefficients.alpha)),
        on<Velocity>(internal::scaledIdentity<Velocity, Scalar>(coefficients.beta / step)),
        on<Acceleration>(internal::scaledIdentity<Acceleration, Scalar>(coefficients.gamma / (step * step)))
    };
}

}  // namespace Emrys
