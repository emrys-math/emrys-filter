#pragma once

/** \file
 * TransitionDensity and transitionDensity(): the density \f$ p(x_{k+1} \mid x_k) \f$ of a process
 * model over a step with a positive definite process noise, which a particle smoother's backward
 * simulation weighs states by (#22). It is the density of the state simulate() draws. Read
 * Simulation.h next.
 */

#include <expected>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Core/Cholesky.h>
#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/NumericError.h>
#include <EmrysFilter/Core/Time.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/Roots.h>
#include <EmrysFilter/Models/Linearization.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

namespace internal
{

struct TransitionDensityAccess;

}  // namespace internal

/** \ingroup Models
 * \brief The density of a process model's next state given its present one over a fixed step,
 * \f$ p(x_{k+1} \mid x_k) \f$: the density of the state that simulate() draws.
 *
 * A process model's step is \f$ x_{k+1} = f(x_k) \boxplus w \f$ with
 * \f$ w \sim \mathcal{N}(0, Q) \f$, so the density is the %Gaussian of the residual
 * \f$ d = x_{k+1} \boxminus f(x_k) \f$ under \f$ Q \f$, in the tangent space at \f$ f(x_k) \f$
 * (decisions.md [tangent-gaussians]):
 * \f[ \log p(x_{k+1} \mid x_k) = -\tfrac12 d^T Q^{-1} d - \tfrac12 \log \det(2 \pi Q). \f]
 *
 * It is made by transitionDensity(), which factorizes \f$ Q \f$ once and returns
 * NumericError::NotPositiveDefinite where \f$ Q \f$ is singular, as it is beside a Constant block
 * or where one acceleration drives a position and a velocity [transition-density]. Such a model's
 * next state lies on the directions the noise reaches, so every present state but the one it was
 * drawn from has a density of zero for it, and a backward simulation by that density keeps each
 * particle's own ancestor, as ancestor tracing does (\ref Lindsten2015 "Lindsten, Bunch, Singh, and
 * Schön (2015)", §5.3, after \ref Lindsten2013 "Lindsten and Schön (2013)", §4.6).
 *
 * The model is in discrete time, and its noise is the same for every state: a model given
 * returnsTimeDerivative() has no density over a step in closed form, and simulate() draws it by
 * the Euler-Maruyama method, so it is refused at compile time; and process noise placed in the
 * other frame than its group's turns with the state, which a filter of particles refuses too
 * (internal::particleNoise()). The call's inputs are sure ones, <tt>sure<Tag>(value)</tt>, as
 * simulate() takes the true inputs: an uncertain input passes noise through the function, and the
 * density of that has no closed form, so it is refused at compile time too.
 *
 * \code
 * auto const transition = transitionDensity(space, model, dt).value();
 * double const logDensity = transition.logDensity(from, to);
 *
 * // Many next states from one present state: the function is evaluated once.
 * auto const mean = transition.mean(from);
 * double const first = transition.logDensityAbout(mean, to);
 * \endcode
 *
 * It holds a copy of the model and the inputs, and the model resolved against the space, which
 * refers to them: a copy resolves the model again, and a density is not assigned.
 *
 * \tparam Space_          the state space (see \ref Spaces)
 * \tparam Scalar_         scalar type
 * \tparam Model_          the process model, which partitions the space
 * \tparam Factorization_  the factorization of \f$ Q \f$: a diagonal one where the model gives its
 *                         noise by its variances (decisions.md [diagonal-noise]), and a Cholesky
 *                         factorization otherwise
 * \tparam Inputs          the call's sure inputs
 *
 * \sa transitionDensity(), simulate()
 */
template <Space Space_, RealScalar Scalar_, typename Model_, typename Factorization_, typename... Inputs>
class TransitionDensity
{
    /// the model with the call's inputs, as a propagation reads a model
    using Call = decltype(internal::modelWith(std::declval<Model_ const &>(), std::declval<Inputs const &>()...));

public:

    using Scalar = Scalar_;                                            ///< the scalar type
    using SpaceType = Space_;                                          ///< the state space
    using ModelType = Model_;                                          ///< the process model
    using VectorType = typename Moments<Space_, Scalar_>::VectorType;  ///< a state value

    /// a difference of two state values
    using DifferenceVectorType = typename Moments<Space_, Scalar_>::DifferenceVectorType;

    /** A copy of \a other, its model resolved again against the copy's own space. */
    TransitionDensity(TransitionDensity const & other)
        : m_space{other.m_space}
        , m_call{other.m_call}
        , m_resolved{internal::resolveProcess(m_call, m_space)}
        , m_step{other.m_step}
        , m_factorization{other.m_factorization}
        , m_logNormalizer{other.m_logNormalizer}
    {}

    /** Not assigned: the resolved model refers to the density's own space and call. */
    TransitionDensity &
    operator=(TransitionDensity const &) = delete;

    /** \returns the state space */
    [[nodiscard]] Space_ const &
    space() const
    {
        return m_space;
    }

    /** \returns \f$ f(x_k) \f$ for the present state \a from: the model's step without its noise,
     * normalized, which the density of the next state is centered on
     */
    template <typename From>
    [[nodiscard]] VectorType
    mean(Eigen::MatrixBase<From> const & from) const
    {
        EMRYS_FILTER_ASSERT(from.size() == valueDimension(m_space) && "the state does not fit the space");
        VectorType moved{m_resolved.propagateValue(from.derived(), m_step)};
        Emrys::normalizeValues(m_space, moved);
        return moved;
    }

    /** \returns \f$ \log p(x_{k+1} \mid x_k) \f$ for the present state \a from and the next state
     * \a to
     */
    template <typename From, typename To>
    [[nodiscard]] Scalar_
    logDensity(Eigen::MatrixBase<From> const & from, Eigen::MatrixBase<To> const & to) const
    {
        return logDensityAbout(mean(from), to);
    }

    /** \returns \f$ \log p(x_{k+1} \mid x_k) \f$ for the next state \a to, given \a mean, the
     * mean() of the present state: logDensity() without evaluating the model's function, for the
     * density of many next states from one present state.
     */
    template <typename Mean, typename To>
    [[nodiscard]] Scalar_
    logDensityAbout(Eigen::MatrixBase<Mean> const & mean, Eigen::MatrixBase<To> const & to) const
    {
        EMRYS_FILTER_ASSERT(mean.size() == valueDimension(m_space) && "the mean does not fit the space");
        EMRYS_FILTER_ASSERT(to.size() == valueDimension(m_space) && "the state does not fit the space");
        DifferenceVectorType const residual = Emrys::minus(m_space, to, mean);
        return m_logNormalizer - Scalar_(0.5) * m_factorization.inverseQuadraticForm(residual);
    }

private:

    friend struct internal::TransitionDensityAccess;  ///< transitionDensity() makes one, through it

    /** The density of \a model's step over \a step in \a space, with the call's sure \a inputs and
     * \a factorization, that of the process noise over the step, which is positive definite.
     */
    TransitionDensity(
        Space_ space,
        Model_ const & model,
        Scalar_ step,
        Factorization_ factorization,
        Inputs const &... inputs
    )
        : m_space{std::move(space)}
        , m_call{internal::modelWith(model, inputs...)}
        , m_resolved{internal::resolveProcess(m_call, m_space)}
        , m_step{step}
        , m_factorization{std::move(factorization)}
        , m_logNormalizer{
              -Scalar_(0.5) * (Scalar_(m_factorization.rows()) * log2Pi<Scalar_>() + m_factorization.logDeterminant())
          }
    {}

    Space_ m_space;                                      ///< the state space
    Call m_call;                                         ///< the model and the call's inputs
    internal::ResolvedProcess<Call, Space_> m_resolved;  ///< the call resolved against the space, once
    Scalar_ m_step;                                      ///< the time step
    Factorization_ m_factorization;                      ///< the factorization of the process noise
    Scalar_ m_logNormalizer;                             ///< the density's logarithm at a zero residual
};

namespace internal
{

/** Makes a TransitionDensity, whose constructor is private, for transitionDensity(). */
struct TransitionDensityAccess
{
    /** \returns the density of \a model's step over \a step in \a space with the call's sure
     * \a inputs, its process noise \a noise factorized; NumericError::NonFinite where \a noise holds
     * NaN or infinity, and NumericError::NotPositiveDefinite where it is not positive definite
     */
    template <typename Scalar, typename Space_, typename Model, typename Noise, typename... Inputs>
    [[nodiscard]] static auto
    make(Space_ const & space, Model const & model, Scalar step, Noise const & noise, Inputs const &... inputs)
    {
        using MatrixType = typename Moments<Space_, Scalar>::MatrixType;
        using Factorization = decltype(covarianceFactorization<MatrixType>(noise));
        using Density = TransitionDensity<Space_, Scalar, Model, Factorization, Inputs...>;
        using Result = std::expected<Density, NumericError>;
        bool finite = false;
        if constexpr (DiagonalExpression<Noise>)
        {
            finite = noise.diagonal().allFinite();
        }
        else
        {
            finite = lowerFinite(noise);
        }
        if (!finite)
        {
            return Result{std::unexpect, NumericError::NonFinite};
        }
        auto factorization = covarianceFactorization<MatrixType>(noise);
        if (!factorization.isPositiveDefinite())
        {
            return Result{std::unexpect, NumericError::NotPositiveDefinite};
        }
        return Result{Density{space, model, step, std::move(factorization), inputs...}};
    }
};

/** Whether \a Model, resolved against \a Space_ with the call's \a Inputs, is in continuous time. */
template <typename Space_, typename Model, typename... Inputs>
inline constexpr bool transitionInContinuousTime =
    ResolvedProcess<decltype(modelWith(std::declval<Model const &>(), std::declval<Inputs const &>()...)), Space_>::
        ContinuousTime;

/** Refuses an uncertain input and a model in continuous time, as transitionDensity() does.
 * \returns whether the call is taken, so that a refused call stops at its refusal
 */
template <typename Space_, typename Model, typename... Inputs>
[[nodiscard]] constexpr bool
checkTransition()
{
    static_assert(
        (!UncertainInput<Inputs> && ...),
        "an uncertain input passes noise through the function, and the density of that has no closed form: a "
        "transition density takes a model's sure inputs, sure<Tag>(value), as simulate() takes the true ones"
    );
    static_assert(
        !transitionInContinuousTime<Space_, Model, Inputs...>,
        "a model in continuous time, given returnsTimeDerivative(), has no transition density in closed form over a "
        "step, and simulate() draws it by the Euler-Maruyama method: a transition density takes a discrete-time model"
    );
    return (!UncertainInput<Inputs> && ...) && !transitionInContinuousTime<Space_, Model, Inputs...>;
}

}  // namespace internal

/** \ingroup Models
 * \returns the density of the next state given the present one, under the process model \a model
 * over the time step \a dt in \a space, with the call's sure \a inputs (see TransitionDensity):
 * the density of the state that <tt>simulate(space, x, model, dt, rng, inputs...)</tt> draws.
 * NumericError::NotPositiveDefinite where the process noise over the step is singular, and
 * NumericError::NonFinite where it holds NaN or infinity [transition-density], [checked-factories].
 *
 * \a dt is any TimeStep, converted to \a Scalar (see \ref Time), \c double unless given:
 * <tt>transitionDensity<float>(space, model, dt)</tt>.
 *
 * \code
 * auto const transition = transitionDensity(space, model, 0.1).value();
 * double const logDensity = transition.logDensity(from, to);
 * \endcode
 */
template <RealScalar Scalar = double, Space Space_, ProcessModel Model, typename... Inputs>
    requires(!isFixedStep<Model> && !isUnboundStep<Model>)
[[nodiscard]] auto
transitionDensity(Space_ const & space, Model const & model, TimeStep<Scalar> auto const & dt, Inputs const &... inputs)
{
    if constexpr (internal::checkTransition<Space_, Model, Inputs...>())
    {
        internal::assertPartitions(model, space);
        Scalar const step = internal::toScalarTime<Scalar>(dt);
        auto const call = internal::modelWith(std::cref(model), inputs...);
        auto const resolved = internal::resolveProcess(call, space);
        return internal::TransitionDensityAccess::make(
            space,
            model,
            step,
            internal::particleNoise(resolved.template noise<Scalar>(step)),
            inputs...
        );
    }
}

/** \ingroup Models
 * \returns the density of the next state given the present one over the step of the fixed-step
 * model \a model in \a space, with the call's sure \a inputs: transitionDensity(space, model, dt,
 * inputs...) of the model it steps, over its step and in its scalar, with its process noise: held,
 * or computed for the call where the model holds none.
 */
template <Space Space_, typename Model, typename... Inputs>
    requires isFixedStep<Model>
[[nodiscard]] auto
transitionDensity(Space_ const & space, Model const & model, Inputs const &... inputs)
{
    using Stepped = std::remove_cvref_t<decltype(model.model())>;
    using Scalar = std::remove_cvref_t<decltype(model.timeStep())>;
    if constexpr (internal::checkTransition<Space_, Stepped, Inputs...>())
    {
        internal::assertPartitions(model, space, "the model must fit the state space");
        Scalar const step = model.timeStep();
        if constexpr (Model::HoldsNoise)
        {
            return internal::TransitionDensityAccess::make(
                space,
                model.model(),
                step,
                internal::particleNoise(model.noise()),
                inputs...
            );
        }
        else
        {
            auto const call = internal::modelWith(std::cref(model.model()), inputs...);
            auto const resolved = internal::resolveProcess(call, space);
            return internal::TransitionDensityAccess::make(
                space,
                model.model(),
                step,
                internal::particleNoise(resolved.template noise<Scalar>(step)),
                inputs...
            );
        }
    }
}

/** \ingroup Models
 * \returns the density of the next state given the present one over one step of \a step, made by
 * fixedStep(model, dt), in \a space, with the call's sure \a inputs: the density of the
 * FixedStepModel that \a step makes over \a space and \a Scalar, \c double unless given, as a
 * filter binds it.
 */
template <RealScalar Scalar = double, Space Space_, typename Step, typename... Inputs>
    requires isUnboundStep<Step>
[[nodiscard]] auto
transitionDensity(Space_ const & space, Step const & step, Inputs const &... inputs)
{
    using Bound = internal::BoundStep<Step, Space_, Scalar>;
    return transitionDensity(space, Bound{step.model(), space, step.timeStep(), step.method()}, inputs...);
}

}  // namespace Emrys
