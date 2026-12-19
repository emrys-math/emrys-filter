#pragma once

/** \file
 * KalmanRecursion and KalmanFilter (decisions.md [templated-measurements] and [filters-and-recursions]): the Kalman
 * steps over one component as a recursion, a process model and a propagation method acting on a state passed in, and
 * the filter that owns a component and runs that recursion on it, with updates by any measurement reduced to one
 * component by a policy. The shape every other filter follows, and internal::RecursionFor, which names the recursion a
 * filter over a component runs unless it is given one of the user's own (Recursion.h). Its propagateJoint() records a
 * step for the smoother in GaussianHistory.h [smoothing]. Over a square-root, information, or U-D form of the
 * %Gaussian the same recursion runs that form's steps (FormSteps.h and UdSteps.h, [gaussian-forms]), which
 * InfoFilter.h, SqrtKalmanFilter.h, SqrtInfoFilter.h, and UdKalmanFilter.h spell. Read MixtureFilter.h next.
 */

#include <concepts>
#include <cstddef>
#include <expected>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Distributions/Component.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Filters/FilterUpkeep.h>
#include <EmrysFilter/Filters/Recursion.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Models/UdSteps.h>
#include <EmrysFilter/Core/Print.h>

namespace Emrys
{

namespace internal
{

/** Whether \a C is a Component or evaluates a GaussianForm: what KalmanState says, as a variable
 * so that the concept's definition is one name.
 */
template <typename C>
inline constexpr bool isKalmanState = Component<C> || (GaussianForm<Params<C>> && std::same_as<Density<Params<C>>, C>);

}  // namespace internal

/** \ingroup Filters
 * What a KalmanFilter holds and a KalmanRecursion acts on: a Component, such as a Gaussian, or a
 * square-root, information, or U-D form of the %Gaussian (see GaussianForm, decisions.md [gaussian-forms]), whose
 * steps FormSteps.h and UdSteps.h supply.
 */
template <typename C>
concept KalmanState = requires { requires internal::isKalmanState<C>; };

namespace internal
{

/** \returns the type a KalmanRecursion's update() of \a C by \a M returns, as a type_identity: the
 * FilterUpdate of the covariance form's branches, or what the form's updateInPlace() returns, in
 * a \c std::expected (decisions.md [innovation-cholesky])
 */
template <typename C, typename M>
[[nodiscard]] consteval auto
kalmanUpdateType()
{
    if constexpr (isOtherGaussianForm<C>)
    {
        return std::type_identity<decltype(updateInPlace<false>(std::declval<C &>(), std::declval<M const &>()))>{};
    }
    else
    {
        using Measured =
            typename decltype(Emrys::update(std::declval<C const &>(), std::declval<M const &>()))::value_type;
        return std::type_identity<std::expected<
            FilterUpdateWithScratch<
                typename C::SpaceType,
                typename Measured::MeasurementSpaceType,
                Measured::BranchCount,
                typename C::Scalar,
                DefaultAllocator>,
            GaussianError>>{};
    }
}

/** Whether \a Input, an input of a step(), is carried with the state through the update: an UncertainInput,
 * not a sure input or a named argument such as linearizedAbout().
 */
template <typename Input>
inline constexpr bool isCarriedInput = UncertainInput<Input>;

/** The number of the inputs \a Inputs of a step() that it carries with the state (isCarriedInput). */
template <typename... Inputs>
inline constexpr std::size_t carriedInputCount = (std::size_t{0} + ... + std::size_t{isCarriedInput<Inputs>});

/** \returns \a input in a tuple of one reference where whether it is carried (isCarriedInput) is \a Carried, and
 * otherwise an empty tuple: one term of inputsWhere()
 */
template <bool Carried, typename Input>
[[nodiscard]] auto
inputWhere(Input const & input)
{
    if constexpr (isCarriedInput<Input> == Carried)
    {
        return std::tuple<Input const &>{input};
    }
    else
    {
        return std::tuple<>{};
    }
}

/** \returns the inputs among \a inputs that a step() carries with the state, for \a Carried true, or the rest, for
 * \a Carried false, as a tuple of references in their order
 */
template <bool Carried, typename... Inputs>
[[nodiscard]] auto
inputsWhere(Inputs const &... inputs)
{
    return std::tuple_cat(inputWhere<Carried>(inputs)...);
}

/** The Composite of the blocks in the tuple type \a Blocks followed by \a Tags: the space a step() updates in, the
 * state's blocks with each carried input's space after them.
 */
template <typename Blocks, typename... Tags>
struct AppendedCompositeOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Blocks, typename... Tags>
struct AppendedCompositeOf<std::tuple<Blocks...>, Tags...>
{
    using type = Composite<Blocks..., Tags...>;  ///< the blocks, then the tags
};

/// \endcond

/** \returns the %Gaussian over the blocks of \a state, a GaussianParams over a Composite, followed by the spaces
 * of \a carried, uncertain inputs independent of it and of each other: their means stacked and their covariances
 * on the diagonal, which a step() propagates and updates together
 */
template <typename Params, typename... Carried>
[[nodiscard]] auto
carryingState(Params const & state, Carried const &... carried)
{
    using StateBlocks = CompositeBlocks<typename Params::SpaceType>;
    using Space = typename AppendedCompositeOf<StateBlocks, typename Carried::SpaceType...>::type;
    using Result = GaussianParams<Space, typename Params::Scalar>;
    using Vector = typename Result::VectorType;
    using Matrix = typename Result::MatrixType;
    auto const & stateSpace = state.space();
    auto space = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return Space{stateSpace.template block<I>()..., carried.space()...};
    }(std::make_index_sequence<std::tuple_size_v<StateBlocks>>{});
    auto mean = uninitialized<Vector>();
    mean.resize(valueDimension(space));
    Matrix covariance = Matrix::Zero(differenceDimension(space), differenceDimension(space));
    Eigen::Index value = state.valueDimension();
    Eigen::Index difference = state.differenceDimension();
    mean.head(value) = state.mean();
    covariance.topLeftCorner(difference, difference) = state.covarianceLower();
    (
        [&] {
            Eigen::Index const values = carried.valueDimension();
            Eigen::Index const differences = carried.differenceDimension();
            mean.segment(value, values) = carried.mean();
            covariance.block(difference, difference, differences, differences) = covarianceLowerOf(carried);
            value += values;
            difference += differences;
        }(),
        ...
    );
    return Result{std::move(space), std::move(mean), std::move(covariance)};
}

}  // namespace internal

/** \ingroup Filters
 * \brief The Kalman filter's steps over one component, without the state: a process model and a
 * propagation method, acting on a component passed in (decisions.md [filters-and-recursions]).
 *
 * KalmanFilter owns a component and runs this on it; MixtureFilter runs it on each %Gaussian of a
 * mixture, and ImmFilter mixes around it. It holds no scratch, so its steps
 * on different components may run at once (\c Reentrant).
 *
 * The filter of \ref Kalman1960 "Kalman (1960)"; with the Linearized method it is the extended
 * Kalman filter and with Unscented the unscented Kalman filter of
 * \ref Julier2004 "Julier and Uhlmann (2004)" (\ref Sarkka2013 "Särkkä (2013)", chapters 4 to
 * 6). Mixture noise with Collapse is the probabilistic data association filter of
 * \ref BarShalom1975 "Bar-Shalom and Tse (1975)".
 *
 * update() returns a \c std::expected, empty when the innovation covariance is not positive
 * definite, with the state unchanged (decisions.md [innovation-cholesky]). An update of one branch
 * under Collapse, Select, or a Gate over them conditions the state where it is, the gate deciding on
 * the NIS before the state is written, so a rejected measurement copies nothing [update-outcomes].
 * Over a square-root, information, or U-D form of the %Gaussian [gaussian-forms] the steps are the form's
 * own (FormSteps.h, UdSteps.h): propagate() then returns a \c std::expected that says whether the form could take
 * the step, update() takes measurement noise of one component and those policies alone, and there is
 * no propagateJoint(), since the smoother's history holds the covariance form.
 *
 * \tparam Component_  the component the steps act on (see Component), such as a Gaussian, or a
 *                     form of the %Gaussian (see GaussianForm)
 * \tparam Model_      the process model, a ProcessModel or a FixedStepModel, which
 *                     partition the component's space
 * \tparam Method_     the propagation method; a FixedStepModel's own
 *
 * \sa KalmanFilter
 */
template <KalmanState Component_, typename Model_, typename Method_ = DefaultMethodFor<Model_>>
class KalmanRecursion
{
    static_assert(
        internal::propagatesBy<Model_, Method_>,
        "a filter with a fixed-step model propagates by the model's method"
    );
    static_assert(internal::checkPropagationMethod<Method_>());

    /// whether the state is a form other than the covariance form, whose steps are FormSteps.h's or UdSteps.h's
    static constexpr bool IsForm = internal::isOtherGaussianForm<Params<Component_>>;

    /// whether the state is the square-root form, whose steps may be staged; a U-D component takes its steps alone
    static constexpr bool IsSqrtGaussian = std::is_same_v<
        Params<Component_>,
        SqrtGaussianParams<typename Params<Component_>::SpaceType, typename Params<Component_>::Scalar>>;

public:

    using Scalar = typename Params<Component_>::Scalar;        ///< the scalar type
    using SpaceType = typename Params<Component_>::SpaceType;  ///< the state space
    using ModelType = Model_;                                  ///< the process model
    using MethodType = Method_;                                ///< the propagation method
    using StateType = Params<Component_>;                      ///< the state the steps act on
    static constexpr bool Reentrant = true;                    ///< the steps hold no scratch

    /** What update() with \a M returns: a FilterUpdate in a \c std::expected (decisions.md [innovation-cholesky]). */
    template <Measurement M>
    using UpdateType = typename decltype(internal::kalmanUpdateType<Params<Component_>, M>())::type;

    /** What update() with \a M fills when given a result: the FilterUpdate of UpdateType. */
    template <Measurement M>
    using ResultType = typename UpdateType<M>::value_type;

    /** The recursion with process model \a model, copied, and propagation method \a method; a fixed-step
     * model carries its own, so there is none to give.
     */
    explicit KalmanRecursion(Model_ const & model, MethodFor<Model_, Method_> method = {})
        : m_model{model}
        , m_method{internal::propagationMethod(m_model, std::move(method))}
    {}

    /** As KalmanRecursion(model, method), with \a model moved into the recursion once
     * (decisions.md [moved-models]).
     */
    explicit KalmanRecursion(Model_ && model, MethodFor<Model_, Method_> method = {})
        : m_model{std::move(model)}
        , m_method{internal::propagationMethod(m_model, std::move(method))}
    {}

    /** \returns the process model */
    [[nodiscard]] Model_ const &
    model() const
    {
        return m_model;
    }

    /** \returns the process model, to change its parameters */
    [[nodiscard]] Model_ &
    model()
    {
        return m_model;
    }

    /** \returns the propagation method */
    [[nodiscard]] Method_ const &
    method() const
    {
        return m_method;
    }

    /** \returns whether the model's writes partition \a space, which a state must be in */
    [[nodiscard]] bool
    partitions(SpaceType const & space) const
    {
        return m_model.partitions(space);
    }

    /** Moves \a state forward by \a dt, any TimeStep (see \ref Time), through the process model,
     * with \a inputs passed to its model as in Emrys::propagate(): an uncertain input carries its
     * uncertainty through the dynamics, and anything else is known.
     *
     * \returns nothing for a Gaussian; for a form of the %Gaussian, a \c std::expected that is
     *          empty when the form could not take the step (decisions.md [gaussian-forms]), such as an
     *          information form with no information asked to propagate through its moments
     */
    template <typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] auto
    propagate(Params<Component_> & state, TimeStep<Scalar> auto const & dt, Inputs const &... inputs) const
    {
        return internal::propagateInPlace(m_method, state, m_model, internal::toScalarTime<Scalar>(dt), inputs...);
    }

    /** Moves \a state forward by the fixed-step model's step, with \a inputs passed as in
     * Emrys::propagate(), returning as propagate(state, dt, inputs...) does.
     */
    template <typename... Inputs>
        requires isFixedStep<Model_>
    [[nodiscard]] auto
    propagate(Params<Component_> & state, Inputs const &... inputs) const
    {
        return internal::propagateInPlace(state, m_model, inputs...);
    }

    /** Whether propagateEach() moves %Gaussians with \a Inputs, in the covariance or the square-root form, by one
     * call of the model's batched function per batch (internal::stagesPropagation, decisions.md [batched-functions]).
     * The information forms are no mixture's components, and the U-D form's steps are not staged, so none of the
     * three takes a step of several.
     */
    template <typename... Inputs>
    static constexpr bool StagesPropagation = [] {
        if constexpr (!isGaussian<Params<Component_>> && !IsSqrtGaussian)
        {
            return false;
        }
        else if constexpr (isFixedStep<Model_>)
        {
            return internal::stagesFixedStepPropagation<SpaceType, Model_, Inputs...>;
        }
        else
        {
            return internal::stagesPropagation<Method_, SpaceType, Model_, Inputs...>;
        }
    }();

    /** Moves \a count states in \a space forward by \a dt as propagate(state, dt, inputs...) moves each, the
     * model's batched function called once per batch of their means or their points
     * (internal::propagateEachInPlace(), and internal::propagateRootsEach() for a form of the %Gaussian):
     * \a stateAt(i) gives state \a i, \a forEachState(policy, f) calls <tt>f(i, state)</tt> for
     * each under \a policy, and \a scratch, a buffer of scalars from the filter's allocator, holds the
     * batches. For the square-root form, \a f returns what propagate() does, which \a forEachState passes on.
     */
    template <typename P, typename StateAt, typename ForEachState, typename Scratch, typename... Inputs>
        requires(!isFixedStep<Model_> && StagesPropagation<Inputs...>)
    void
    propagateEach(
        P && policy,
        SpaceType const & space,
        Eigen::Index count,
        StateAt const & stateAt,
        ForEachState const & forEachState,
        Scratch & scratch,
        Scalar dt,
        Inputs const &... inputs
    ) const
    {
        if constexpr (IsSqrtGaussian)
        {
            internal::propagateRootsEach(
                std::forward<P>(policy),
                m_method,
                space,
                m_model,
                dt,
                count,
                stateAt,
                forEachState,
                scratch,
                inputs...
            );
        }
        else
        {
            internal::propagateEachInPlace(
                std::forward<P>(policy),
                m_method,
                space,
                m_model,
                dt,
                count,
                stateAt,
                forEachState,
                scratch,
                inputs...
            );
        }
    }

    /** Moves \a count states in \a space forward by the fixed-step model's step as propagate(state,
     * inputs...) moves each, staged as propagateEach(policy, space, count, stateAt, forEachState, scratch,
     * dt, inputs...) stages them.
     */
    template <typename P, typename StateAt, typename ForEachState, typename Scratch, typename... Inputs>
        requires(isFixedStep<Model_> && StagesPropagation<Inputs...>)
    void
    propagateEach(
        P && policy,
        SpaceType const & space,
        Eigen::Index count,
        StateAt const & stateAt,
        ForEachState const & forEachState,
        Scratch & scratch,
        Inputs const &... inputs
    ) const
    {
        if constexpr (IsSqrtGaussian)
        {
            internal::propagateRootsEach(
                std::forward<P>(policy),
                space,
                m_model,
                count,
                stateAt,
                forEachState,
                scratch,
                inputs...
            );
        }
        else
        {
            internal::propagateEachInPlace(
                std::forward<P>(policy),
                space,
                m_model,
                count,
                stateAt,
                forEachState,
                scratch,
                inputs...
            );
        }
    }

    /** Moves \a state forward as propagate(state, dt, inputs...) does.
     *
     * \returns the step as a PropagatedJoint: the state before it, the state after it, and their
     * cross-covariance, for a GaussianHistory to record
     */
    template <typename... Inputs>
        requires(!isFixedStep<Model_> && !IsForm)
    [[nodiscard]] PropagatedJoint<SpaceType, Scalar>
    propagateJoint(Params<Component_> & state, TimeStep<Scalar> auto const & dt, Inputs const &... inputs) const
    {
        auto joint = Emrys::propagateJoint(m_method, state, m_model, dt, inputs...);
        state = joint.propagated;
        return joint;
    }

    /** Moves \a state forward as propagate(state, inputs...) does with a fixed-step model.
     *
     * \returns the step as a PropagatedJoint, as propagateJoint(state, dt, inputs...) does
     */
    template <typename... Inputs>
        requires(isFixedStep<Model_> && !IsForm)
    [[nodiscard]] PropagatedJoint<SpaceType, Scalar>
    propagateJoint(Params<Component_> & state, Inputs const &... inputs) const
    {
        auto joint = Emrys::propagateJoint(state, m_model, inputs...);
        state = joint.propagated;
        return joint;
    }

    /** Moves \a state forward by \a dt and conditions it on \a measurement, as propagate(state, dt, inputs...) and
     * update(state, measurement) in turn do, except that each uncertain input among \a inputs is carried with the
     * state through the update. The step propagates the state with those inputs appended to its blocks, through
     * the model with each input held constant, so their correlation with the new state is kept; the measurement,
     * whose model may read such an input by its tag, then updates them together, and the inputs are dropped. One
     * noisy reading that drives the dynamics and also enters the measurement, such as odometry, is so counted once,
     * where giving it to propagate() and to observe() takes it as two independent draws. Noise of the process
     * correlated with the measurement's, \f$ \mathrm{E}[w_{k-1} v_k^T] = S \f$, is such an input: a %Gaussian over
     * both noises with \f$ S \f$ between them, which the process model adds to the state it writes and the
     * measurement model to its output.
     *
     * The propagation is by the recursion's method and the update by the measurement's own, as in the two calls.
     * The state with its inputs appended is the state augmentation of \ref Sarkka2013 "Särkkä (2013)", §12.3.1,
     * eqs. (12.33) to (12.35), there of a parameter that the dynamics and the measurement both read and that is
     * held constant; here an input is held for one step and dropped after its update, so the singular dynamics of
     * a parameter held for good, which that section warns of, never accumulate. For linear models the steps are
     * exact, and with an input over both noises they give the gain with the noises' cross-covariance,
     * \f$ K = (P H^T + C)(H P H^T + R + H C + C^T H^T)^{-1} \f$, of \ref Petovello2009 "Petovello et al. (2009)", as
     * given in \ref Miller2010 "Miller (2010)", eqs. (3.15) to (3.18). A step with no uncertain input is the two
     * calls (decisions.md [carried-inputs]).
     *
     * \returns as update(state, measurement) does. Where the update fails or is rejected, \a state is left
     *          propagated, as the two calls leave it.
     */
    template <Measurement M, typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] auto
    step(
        Params<Component_> & state,
        TimeStep<Scalar> auto const & dt,
        M const & measurement,
        Inputs const &... inputs
    ) const
    {
        Scalar const time = internal::toScalarTime<Scalar>(dt);
        if constexpr (internal::carriedInputCount<Inputs...> == 0)
        {
            return updateAfter(state, measurement, [&] {
                return propagate(state, time, inputs...);
            });
        }
        else
        {
            return stepCarrying(state, m_model, m_method, time, measurement, inputs...);
        }
    }

    /** Moves \a state forward by the fixed-step model's step and conditions it on \a measurement, as
     * step(state, dt, measurement, inputs...) does. A step that carries an input takes the fixed-step model's
     * model over its step, since the matrices it holds are over the state alone.
     *
     * \returns as step(state, dt, measurement, inputs...) does
     */
    template <Measurement M, typename... Inputs>
        requires isFixedStep<Model_>
    [[nodiscard]] auto
    step(Params<Component_> & state, M const & measurement, Inputs const &... inputs) const
    {
        if constexpr (internal::carriedInputCount<Inputs...> == 0)
        {
            return updateAfter(state, measurement, [&] {
                return propagate(state, inputs...);
            });
        }
        else
        {
            return stepCarrying(state, m_model.model(), m_model.method(), m_model.timeStep(), measurement, inputs...);
        }
    }

    /** Conditions \a state on \a measurement, by the measurement's own method, and reduces the
     * branches to the new state with \a policy, a ReductionPolicy to the component (Collapse,
     * Select, or a Gate). If the policy keeps nothing, it rejects the measurement and the state is
     * unchanged.
     *
     * \returns the update before reduction, without its posteriors, and whether it was accepted
     * (see FilterUpdate): each noise component's posterior probability, such as the probability
     * that the measurement is an outlier, and its innovation, from which the observation's
     * log-likelihood and the NIS follow when asked for (decisions.md [innovation-statistics]). The update is in a
     * \c std::expected, empty, with the state unchanged, when an innovation covariance is not
     * positive definite [innovation-cholesky] or a form could not take the update [gaussian-forms].
     */
    template <Measurement M, typename Policy = reductions::Collapse>
        requires(
            (IsForm || ReductionPolicy<Policy, internal::MeasuredUpdate<Params<Component_>, M>, Params<Component_>>)
            && !internal::isLinearizedAbout<Policy>
        )
    [[nodiscard]] UpdateType<M>
    update(Params<Component_> & state, M const & measurement, Policy const & policy = {}) const
    {
        return updateAbout(state, measurement, internal::NoReference{}, policy);
    }

    /** Conditions \a state on \a measurement as update(state, measurement, policy) does, with the
     * measurement linearized about \a about, a point or a distribution (see linearizedAbout()), rather
     * than at the state (decisions.md [linearization-reference]): a shadow filter's update about the main
     * filter's state. An Iterated measurement refuses a reference at compile time.
     *
     * \returns as update(state, measurement, policy) does
     */
    template <Measurement M, typename Reference, typename Policy = reductions::Collapse>
        requires(IsForm || ReductionPolicy<Policy, internal::MeasuredUpdate<Params<Component_>, M>, Params<Component_>>)
    [[nodiscard]] UpdateType<M>
    update(
        Params<Component_> & state,
        M const & measurement,
        LinearizedAbout<Reference> const & about,
        Policy const & policy = {}
    ) const
    {
        return updateAbout(state, measurement, about, policy);
    }

    /** update(state, measurement, policy) into \a result, a ResultType: the form every recursion
     * has, so that a MixtureFilter reuses one slot per component. A result of a run-time number of
     * branches (a ReusableFilterUpdate) is refilled within its storage, so with the same result at
     * every step an update allocates nothing once it has been as large (see \ref Allocation).
     *
     * \returns nothing, or the error update(state, measurement, policy) would return, with
     *          \a state unchanged and \a result unspecified
     */
    template <Measurement M, typename Policy, typename Result>
        requires(
            (IsForm || ReductionPolicy<Policy, internal::MeasuredUpdate<Params<Component_>, M>, Params<Component_>>)
            && !internal::isLinearizedAbout<Policy>
        )
    [[nodiscard]] std::expected<void, GaussianError>
    update(Params<Component_> & state, M const & measurement, Policy const & policy, Result & result) const
    {
        return updateAboutInto(state, measurement, internal::NoReference{}, policy, result);
    }

    /** update(state, measurement, about, policy) into \a result, as
     * update(state, measurement, policy, result) fills it.
     *
     * \returns nothing, or the error update(state, measurement, about, policy) would return, with
     *          \a state unchanged and \a result unspecified
     */
    template <Measurement M, typename Reference, typename Policy, typename Result>
        requires(IsForm || ReductionPolicy<Policy, internal::MeasuredUpdate<Params<Component_>, M>, Params<Component_>>)
    [[nodiscard]] std::expected<void, GaussianError>
    update(
        Params<Component_> & state,
        M const & measurement,
        LinearizedAbout<Reference> const & about,
        Policy const & policy,
        Result & result
    ) const
    {
        return updateAboutInto(state, measurement, about, policy, result);
    }

    /** Whether an update by \a M of several %Gaussians, in the covariance or the square-root form, takes one call of
     * the model's batched function per batch of their means or their sigma points, evaluateForUpdate(), each state's
     * update then given its evaluation by updateGiven() (internal::stagesAnyUpdate, decisions.md [batched-functions]).
     */
    template <typename M>
    static constexpr bool StagesUpdate = [] {
        if constexpr (isGaussian<Params<Component_>> || IsSqrtGaussian)
        {
            return internal::stagesAnyUpdate<Scalar, SpaceType, M>;
        }
        else
        {
            return false;
        }
    }();

    /** The first stages of an update by \a measurement of \a count states in \a space, \a stateAt(i) state \a i:
     * the model's batched function called once per batch of their means or their sigma points under \a policy,
     * into \a scratch, a buffer of scalars from the filter's allocator (internal::evaluateForUpdate(), and
     * internal::evaluateRootsForUpdate() for the square-root form). \returns the staged evaluations, whose given(i)
     * updateGiven() takes for state \a i.
     */
    template <typename P, Measurement M, typename StateAt, typename Scratch>
        requires StagesUpdate<M>
    [[nodiscard]] auto
    evaluateForUpdate(
        P && policy,
        M const & measurement,
        SpaceType const & space,
        Eigen::Index count,
        StateAt const & stateAt,
        Scratch & scratch
    ) const
    {
        if constexpr (IsSqrtGaussian)
        {
            return internal::evaluateRootsForUpdate<Scalar>(
                std::forward<P>(policy),
                measurement,
                space,
                count,
                stateAt,
                scratch
            );
        }
        else
        {
            return internal::evaluateForUpdate<Scalar>(
                std::forward<P>(policy),
                measurement,
                space,
                count,
                stateAt,
                scratch
            );
        }
    }

    /** update(state, measurement, policy), with the function evaluated at the state already, \a given,
     * a StagedEvaluations::given(), a StagedPoints::given(), or a StagedIterates::given() of
     * internal::evaluateForUpdate(), in place of evaluating it: the same update, bitwise.
     */
    template <Measurement M, typename Given, typename Policy>
        requires(
            StagesUpdate<M>
            && (internal::isGivenEvaluation<Given> || internal::isGivenPoints<Given> || internal::isGivenIterate<Given>)
        )
    [[nodiscard]] UpdateType<M>
    updateGiven(Params<Component_> & state, M const & measurement, Given const & given, Policy const & policy) const
    {
        return updateAbout(state, measurement, given, policy);
    }

    /** update(state, measurement, policy, result) with the evaluation \a given, as
     * updateGiven(state, measurement, given, policy) takes it.
     */
    template <Measurement M, typename Given, typename Policy, typename Result>
        requires(
            StagesUpdate<M>
            && (internal::isGivenEvaluation<Given> || internal::isGivenPoints<Given> || internal::isGivenIterate<Given>)
        )
    [[nodiscard]] std::expected<void, GaussianError>
    updateGiven(
        Params<Component_> & state,
        M const & measurement,
        Given const & given,
        Policy const & policy,
        Result & result
    ) const
    {
        return updateAboutInto(state, measurement, given, policy, result);
    }

private:

    /** update(state, measurement) after \a propagateState(), which propagates \a state: step() with no input to
     * carry. \returns the propagation's error where a form could not take it, and otherwise the update's result.
     */
    template <Measurement M, typename Propagate>
    [[nodiscard]] UpdateType<M>
    updateAfter(Params<Component_> & state, M const & measurement, Propagate const & propagateState) const
    {
        if constexpr (std::is_void_v<decltype(propagateState())>)
        {
            propagateState();
        }
        else
        {
            auto const propagated = propagateState();
            if (!propagated)
            {
                return std::unexpected{propagated.error()};
            }
        }
        return update(state, measurement);
    }

    /** The body of a step() that carries the uncertain inputs among \a inputs: \a state with them appended,
     * propagated by \a dt through \a model, with each input held constant, by \a method, updated by
     * \a measurement, and cut back to the state's own blocks.
     */
    template <Measurement M, typename Model, typename Method, typename... Inputs>
    [[nodiscard]] auto
    stepCarrying(
        Params<Component_> & state,
        Model const & model,
        Method const & method,
        Scalar dt,
        M const & measurement,
        Inputs const &... inputs
    ) const
    {
        static_assert(
            !IsForm,
            "step() carries an uncertain input through the update in the covariance form alone: give a form the "
            "input in propagate() and the measurement in update() apart, or filter the covariance form"
        );
        static_assert(
            internal::IsComposite<SpaceType>,
            "step() carries an uncertain input with the state by appending it to the state's blocks, which needs a "
            "Composite state space"
        );
        // Past a refusal, nothing more is compiled, so the message above is the only error.
        if constexpr (!IsForm && internal::IsComposite<SpaceType>)
        {
            auto const carried = internal::inputsWhere<true>(inputs...);
            auto carrying = std::apply(
                [&](auto const &... each) {
                    return internal::carryingState(state, each...);
                },
                carried
            );
            using Carrying = std::remove_cvref_t<decltype(carrying)>;
            auto carryingModel = std::apply(
                [&]<typename... Each>(Each const &...) {
                    return Emrys::blockwise(model, Constant<typename Each::SpaceType>{}...);
                },
                carried
            );
            auto const recursion =
                KalmanRecursion<Density<Carrying>, decltype(carryingModel), Method>{std::move(carryingModel), method};
            std::apply(
                [&](auto const &... rest) {
                    recursion.propagate(carrying, dt, rest...);
                },
                internal::inputsWhere<false>(inputs...)
            );
            auto result = recursion.update(carrying, measurement);
            // An update that fails or is rejected leaves the carrying state as propagated, so the state is the
            // propagation then, as propagate() and update() in turn leave it.
            Eigen::Index const differences = state.differenceDimension();
            state.setMean(carrying.mean().head(state.valueDimension()));
            state.setCovariance(carrying.covarianceLower().topLeftCorner(differences, differences));
            return result;
        }
        else
        {
            return UpdateType<M>{std::unexpected{typename UpdateType<M>::error_type{}}};
        }
    }

    /** The body of update(state, measurement, policy), linearized about \a reference, a
     * LinearizedAbout or internal::NoReference, or with the function evaluated already, a
     * GivenEvaluation or GivenPoints.
     */
    template <Measurement M, typename Reference, typename Policy>
    [[nodiscard]] UpdateType<M>
    updateAbout(
        Params<Component_> & state,
        M const & measurement,
        Reference const & reference,
        Policy const & policy
    ) const
    {
        constexpr bool Statistics = internal::policyReadsStatistics<Policy>;
        if constexpr (IsForm)
        {
            static_assert(
                internal::isOneBranchInPlacePolicy<Policy>,
                "a square-root, information, or U-D form has one branch and takes Collapse, Select, or a Gate over "
                "them; a policy of the user's own is the covariance form's (decisions.md [gaussian-forms])"
            );
            return internal::updateInPlace<Statistics>(
                state,
                measurement,
                reference,
                internal::oneBranchAcceptor(policy)
            );
        }
        else
        {
            using Measured = typename decltype(internal::updateBranches<Statistics>(state, measurement))::value_type;
            if constexpr (internal::isOneBranchInPlacePolicy<Policy> && Measured::BranchCount == 1)
            {
                // One branch is its own collapse, and is the new state, conditioned where it is
                // (decisions.md [borrowed-intermediates]); a gate decides on its NIS before the state
                // is written, so a rejection copies nothing [update-outcomes].
                return internal::updateInPlace<Statistics>(
                    state,
                    measurement,
                    reference,
                    internal::oneBranchAcceptor(policy)
                );
            }
            else if constexpr (Measured::BranchCount == std::dynamic_extent)
            {
                auto result = UpdateType<M>{};
                auto const reduced = reduceBranches(state, measurement, reference, policy, *result);
                if (!reduced)
                {
                    return std::unexpected{reduced.error()};
                }
                return result;
            }
            else
            {
                auto measured = internal::updateBranches<Statistics>(state, measurement, reference);
                if (!measured)
                {
                    return std::unexpected{measured.error()};
                }
                // The policy writes what it keeps to the state, which it never reads.
                auto out = internal::OneComponentOutput<Params<Component_>, Scalar>{state};
                internal::reduceInto(policy, std::move(measured->branches), out);
                auto result = internal::filterUpdate(std::move(*measured), out.added);
                internal::MixtureEvidenceAccess::setLogKeptWeight(result, out.logWeight);
                return result;
            }
        }
    }

    /** The body of update(state, measurement, policy, result), linearized about \a reference, a
     * LinearizedAbout or internal::NoReference.
     */
    template <Measurement M, typename Reference, typename Policy, typename Result>
    [[nodiscard]] std::expected<void, GaussianError>
    updateAboutInto(
        Params<Component_> & state,
        M const & measurement,
        Reference const & reference,
        Policy const & policy,
        Result & result
    ) const
    {
        if constexpr (!IsForm && Result::BranchCount == std::dynamic_extent)
        {
            return reduceBranches(state, measurement, reference, policy, result);
        }
        else
        {
            auto updated = updateAbout(state, measurement, reference, policy);
            if (!updated)
            {
                return std::unexpected{updated.error()};
            }
            result = std::move(*updated);
            return {};
        }
    }

    /** The update of \a state by \a measurement, linearized about \a reference, whose noise has a
     * run-time number of components, reduced by \a policy into \a result, whose scratch holds the
     * branches between calls.
     *
     * \returns nothing, or the update's error, with \a state unchanged
     */
    template <Measurement M, typename Reference, typename Policy, typename Result>
    [[nodiscard]] std::expected<void, GaussianError>
    reduceBranches(
        Params<Component_> & state,
        M const & measurement,
        Reference const & reference,
        Policy const & policy,
        Result & result
    ) const
    {
        constexpr bool Statistics = internal::policyReadsStatistics<Policy>;
        auto const measured = internal::updateBranchesInto<Statistics>(state, measurement, result.measured, reference);
        if (!measured)
        {
            return measured;
        }
        // The policy writes what it keeps to the state, which it never reads.
        auto out = internal::OneComponentOutput<Params<Component_>, Scalar>{state};
        internal::reduceInto(policy, std::move(result.measured.branches), out);
        internal::filterUpdateInto(result.measured, out.added, result);
        internal::MixtureEvidenceAccess::setLogKeptWeight(result, out.logWeight);
        return {};
    }

    Model_ m_model;                                   ///< the process model
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Method_ m_method;  ///< the propagation method
};

namespace internal
{

/** The recursion a filter over \a Component_ runs its steps with (decisions.md [filters-and-recursions]): the
 * KalmanRecursion for a Gaussian and any other single component, and, by the specialization in
 * ImmFilter.h, the ImmRecursion for a Hybrid. \a Allocator is the state's,
 * for a recursion whose scratch is sized by the elements.
 */
template <KalmanState Component_, typename Model, typename Method, typename Allocator>
struct RecursionFor
{
    using type = KalmanRecursion<Component_, Model, Method>;  ///< the recursion
};

/** The recursion RecursionFor names. */
template <KalmanState Component_, typename Model, typename Method, typename Allocator>
using RecursionForType = typename RecursionFor<Component_, Model, Method, Allocator>::type;

}  // namespace internal

/** \ingroup Filters
 * \brief A Kalman filter: a %Gaussian state and the KalmanRecursion that propagates it through a
 * process model and conditions it on measurements.
 *
 * Propagation uses \a Method (Linearized, SecondOrder, or a sigma-point method; Linearized is
 * exact for the built-in models). Each update uses its measurement's own method, and its branches are
 * reduced to one %Gaussian by a policy, Collapse by default. With %Gaussian measurement noise
 * there is one branch and the policy has nothing to do; with mixture noise, such as an
 * inlier and an outlier component, the filter is outlier-robust.
 *
 * The filter of \ref Kalman1960 "Kalman (1960)"; with the Linearized method it is the extended
 * Kalman filter and with Unscented the unscented Kalman filter of
 * \ref Julier2004 "Julier and Uhlmann (2004)" (\ref Sarkka2013 "Särkkä (2013)", chapters 4 to
 * 6). Mixture noise with Collapse is the probabilistic data association filter of
 * \ref BarShalom1975 "Bar-Shalom and Tse (1975)".
 *
 * With a FixedStepModel the filter propagates over the model's step, by the model's method, and
 * propagate() takes no time step. Given fixedStep(model, dt), it binds the step to its state's space:
 *
 * \code
 * auto filter = KalmanFilter{fixedStep(ConstantVelocity<Position, Velocity>{0.1}, 0.01), initial};
 * filter.propagate();
 * \endcode
 *
 * The filter adds nothing to the free update() of its state but storage, so what it doesn't do is
 * done on state() and stored with setState(). The free update() returns the MeasurementUpdate,
 * posteriors included, which is how a caller looks before it commits, as nearest-neighbor data
 * association does, keeping the most likely of several detections:
 *
 * \code
 * auto best = std::optional<std::remove_cvref_t<decltype(*update(filter.state(), observe(method, gps, zs[0])))>>{};
 * for (auto const & z : zs)
 * {
 *     auto candidate = update(filter.state(), observe(method, gps, z));
 *     if (candidate && (!best || candidate->logLikelihood() > best->logLikelihood())) { best = std::move(*candidate); }
 * }
 * if (best) { filter.setState(*reductions::collapse()(*std::move(best))); }
 * \endcode
 *
 * Upkeep (see \ref Upkeep) applies to state() between steps, as to any filter's: a covariance that
 * rounding has left not positive definite, as the standard update can after a measurement far more
 * precise than the prior, is repaired by
 *
 * \code
 * auto const repair = upkeep::repairCovariance();  // roots::ridge() unless given another repair
 * auto const repaired = repair(filter.state());    // true if it was not positive definite
 * \endcode
 *
 * or by the filter's own upkeep, given last to the constructor and run by maintain() where the caller
 * calls it, as every filter holds one:
 *
 * \code
 * auto filter = KalmanFilter{model, initial, upkeep::repairCovariance()};
 * filter.propagate(dt);
 * (void)filter.update(fix);
 * auto const repaired = filter.maintain();
 * \endcode
 *
 * Over a square-root, information, or U-D form of the %Gaussian (decisions.md [gaussian-forms]) it is the
 * square-root, information, square-root information, or U-D filter, which SqrtKalmanFilter, InfoFilter,
 * SqrtInfoFilter, and UdKalmanFilter spell space first; see KalmanRecursion for what changes in the steps.
 *
 * The scalar is `float` or `double`. The filter is not run over an Eigen::AutoDiffScalar, which
 * the densities of Distributions/ admit but whose steps do not compile. A space of unbounded run-time
 * size, such as a Repeated block with no bound, is an axis of the filter and is tested.
 *
 * \tparam Component_  the state's type (see Component), a Gaussian over the state space (see
 *                     \ref Spaces), or a form of the %Gaussian (see GaussianForm)
 * \tparam Model_      the process model, a ProcessModel or a FixedStepModel, which
 *                     partition the space
 * \tparam Method_     the propagation method; a FixedStepModel's own
 * \tparam Recursion_  the recursion that runs the steps (see Recursion): the KalmanRecursion over the
 *                     component unless given one, as <tt>KalmanFilter{recursion, state}</tt> deduces
 * \tparam Upkeep_     the upkeep maintain() runs on the state (see \ref Upkeep), upkeep::None unless given
 *                     one
 *
 * \sa propagate(), update(), KalmanRecursion, Recursion, \ref Filters
 */
template <
    KalmanState Component_,
    typename Model_,
    typename Method_ = DefaultMethodFor<Model_>,
    RecursionOver<Component_> Recursion_ = KalmanRecursion<Component_, Model_, Method_>,
    typename Upkeep_ = upkeep::None>
    requires std::same_as<typename Recursion_::ModelType, Model_>
          && std::same_as<typename Recursion_::MethodType, Method_>
class KalmanFilter
    : public internal::HeldUpkeep<KalmanFilter<Component_, Model_, Method_, Recursion_, Upkeep_>, Upkeep_>
{
    using UpkeepBase = internal::HeldUpkeep<KalmanFilter, Upkeep_>;  ///< what holds the upkeep

    /// whether the state is a square-root or information form, whose steps are FormSteps.h's
    static constexpr bool IsForm = internal::isOtherGaussianForm<Params<Component_>>;

public:

    using Scalar = typename Params<Component_>::Scalar;        ///< the scalar type
    using SpaceType = typename Params<Component_>::SpaceType;  ///< the state space
    using ModelType = Model_;                                  ///< the process model
    using MethodType = Method_;                                ///< the propagation method
    using StateType = Params<Component_>;                      ///< the state the filter owns
    using RecursionType = Recursion_;                          ///< the steps it runs (see Recursion)

    /** What update() with \a M returns: the recursion's UpdateType (see Recursion). */
    template <Measurement M>
    using UpdateType = typename RecursionType::template UpdateType<M>;

    /** What update() with \a M fills when given a result: the value of UpdateType. */
    template <Measurement M>
    using ResultType = typename UpdateType<M>::value_type;

    /** A filter with process model \a model, initial state \a state, propagation method \a method, and
     * upkeep \a upkeep, which maintain() runs; a fixed-step model carries its own method, so there is
     * none to give.
     */
    KalmanFilter(
        Model_ model,
        Params<Component_> state,
        MethodFor<Model_, Method_> method = {},
        std::type_identity_t<Upkeep_> upkeep = {}
    )
        : KalmanFilter{std::in_place, std::move(model), std::move(state), std::move(method), std::move(upkeep)}
    {}

    /** A filter with process model \a model, initial state \a state, the default propagation method,
     * and upkeep \a upkeep, which maintain() runs.
     */
    KalmanFilter(Model_ model, Params<Component_> state, std::type_identity_t<Upkeep_> upkeep)
        requires(!std::same_as<Upkeep_, Emrys::upkeep::None>)
        : KalmanFilter{
              std::in_place,
              std::move(model),
              std::move(state),
              MethodFor<Model_, Method_>{},
              std::move(upkeep)
          }
    {}

    /** A filter that runs \a recursion, the library's or one of the user's own (see Recursion), on
     * the initial state \a state, whose space the recursion's model must partition, with upkeep
     * \a upkeep, which maintain() runs.
     */
    KalmanFilter(Recursion_ recursion, StateType state, std::type_identity_t<Upkeep_> upkeep = {})
        : UpkeepBase{std::move(upkeep)}
        , m_recursion{std::move(recursion)}
        , m_state{std::move(state)}
    {
        internal::assertPartitions(m_recursion.model(), m_state.space());
    }

    /** \returns the current state estimate */
    [[nodiscard]] StateType const &
    state() const
    {
        return m_state;
    }

    /** \returns the current state estimate, to change where it is between steps, as when inflating
     * its covariance after a gap in the measurements. It must keep its space; setState() replaces it
     * with another, and checks it.
     */
    [[nodiscard]] StateType &
    state()
    {
        return m_state;
    }

    /** Replaces the state estimate, as when reinitializing, with one whose space the process model's
     * writes partition, as the constructor's must.
     */
    void
    setState(StateType state)
    {
        internal::assertPartitions(m_recursion.model(), state.space());
        m_state = std::move(state);
    }

    /** \returns the recursion: the model and method the steps run with */
    [[nodiscard]] RecursionType const &
    recursion() const
    {
        return m_recursion;
    }

    /** \returns the process model */
    [[nodiscard]] Model_ const &
    model() const
    {
        return m_recursion.model();
    }

    /** \returns the process model, to change its parameters */
    [[nodiscard]] Model_ &
    model()
    {
        return m_recursion.model();
    }

    /** \returns the propagation method */
    [[nodiscard]] Method_ const &
    method() const
    {
        return m_recursion.method();
    }

    /** Moves the state forward by \a dt, any TimeStep (see \ref Time), through the process model,
     * with \a inputs passed to its model as in Emrys::propagate(): an uncertain input carries its
     * uncertainty through the dynamics, and anything else is known. A linearizedAbout() reference
     * first among \a inputs linearizes the step about it rather than at the state
     * (decisions.md [linearization-reference]), as a shadow filter's step is linearized about another
     * filter's state.
     *
     * \returns nothing for a Gaussian; for a form of the %Gaussian, a \c std::expected that is
     *          empty when the form could not take the step (see KalmanRecursion::propagate())
     */
    template <typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] auto
    propagate(TimeStep<Scalar> auto const & dt, Inputs const &... inputs)
    {
        return m_recursion.propagate(m_state, internal::toScalarTime<Scalar>(dt), inputs...);
    }

    /** Moves the state forward by the fixed-step model's step, with \a inputs passed as in
     * Emrys::propagate(), returning as propagate(dt, inputs...) does.
     */
    template <typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithSteps<Inputs...>)
    [[nodiscard]] auto
    propagate(Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        return m_recursion.propagate(m_state, inputs...);
    }

    /** Moves the state forward by \a steps of the fixed-step model, as that many calls of
     * propagate(inputs...) do, with \a inputs at every step.
     *
     * \returns as propagate(inputs...) does; where that is a \c std::expected, as a form's is and a
     *          recursion of the user's own may be (see Recursion), the error of the first step that
     *          could not be taken, which leaves the state as that step left it, with no step taken after it
     */
    template <typename... Inputs>
        requires isFixedStep<Model_>
    [[nodiscard]] auto
    propagate(Steps steps, Inputs const &... inputs)
    {
        EMRYS_FILTER_ASSERT(steps.count >= 0 && "the number of steps must be nonnegative");
        using Result = decltype(m_recursion.propagate(m_state, inputs...));
        if constexpr (std::is_void_v<Result>)
        {
            for (Eigen::Index i = 0; i < steps.count; ++i)
            {
                m_recursion.propagate(m_state, inputs...);
            }
        }
        else
        {
            for (Eigen::Index i = 0; i < steps.count; ++i)
            {
                if (Result result = m_recursion.propagate(m_state, inputs...); !result)
                {
                    return result;
                }
            }
            return Result{};
        }
    }

    /** Moves the state forward as propagate(dt, inputs...) does.
     *
     * \returns the step as a PropagatedJoint: the state before it, the state after it, and their
     * cross-covariance, for a GaussianHistory to record
     */
    template <typename... Inputs>
        requires(!isFixedStep<Model_> && !IsForm)
    [[nodiscard]] PropagatedJoint<SpaceType, Scalar>
    propagateJoint(TimeStep<Scalar> auto const & dt, Inputs const &... inputs)
    {
        return m_recursion.propagateJoint(m_state, dt, inputs...);
    }

    /** Moves the state forward as propagate(inputs...) does with a fixed-step model.
     *
     * \returns the step as a PropagatedJoint, as propagateJoint(dt, inputs...) does
     */
    template <typename... Inputs>
        requires(isFixedStep<Model_> && !IsForm && !internal::leadsWithSteps<Inputs...>)
    [[nodiscard]] PropagatedJoint<SpaceType, Scalar>
    propagateJoint(Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        return m_recursion.propagateJoint(m_state, inputs...);
    }

    /** Moves the state forward by \a dt and conditions it on \a measurement, as propagate(dt, inputs...) and
     * update(measurement) in turn do, except that each uncertain input among \a inputs is carried with the state
     * through the update, so a measurement model that reads the input sees its correlation with the propagated
     * state (see KalmanRecursion::step()).
     *
     * \code
     * // Odometry drives the dynamics, and the wheel-slip sensor reads it too: one noisy reading, counted once.
     * auto const result = filter.step(dt, Emrys::observe(method, slip, z), GaussianParams<Odometry>{...});
     * \endcode
     *
     * \returns as update(measurement) does; where the update fails or is rejected, the state is left propagated
     */
    template <Measurement M, typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] auto
    step(TimeStep<Scalar> auto const & dt, M const & measurement, Inputs const &... inputs)
    {
        return m_recursion.step(m_state, internal::toScalarTime<Scalar>(dt), measurement, inputs...);
    }

    /** Moves the state forward by the fixed-step model's step and conditions it on \a measurement, as
     * step(dt, measurement, inputs...) does.
     *
     * \returns as step(dt, measurement, inputs...) does
     */
    template <Measurement M, typename... Inputs>
        requires isFixedStep<Model_>
    [[nodiscard]] auto
    step(M const & measurement, Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        return m_recursion.step(m_state, measurement, inputs...);
    }

    /** Conditions the state on \a measurement, by the measurement's own method, and reduces the
     * branches to the new state with \a policy, a ReductionPolicy to the component (Collapse,
     * Select, or a Gate). If the policy
     * rejects the measurement, the state is unchanged.
     *
     * \returns the update before reduction, without its posteriors, and whether it was accepted
     * (see FilterUpdate): each noise component's posterior probability, such as the probability
     * that the measurement is an outlier, and its innovation, from which the observation's
     * log-likelihood and the NIS follow when asked for (decisions.md [innovation-statistics]), in a \c std::expected
     * that is empty, with the state unchanged, when the update could not be taken (see
     * KalmanRecursion::update())
     */
    template <Measurement M, typename Policy = reductions::Collapse>
        requires(!internal::isLinearizedAbout<Policy>)
    [[nodiscard]] auto
    update(M const & measurement, Policy const & policy = {})
    {
        return m_recursion.update(m_state, measurement, policy);
    }

    /** Conditions the state on \a measurement as update(measurement, policy) does, with the
     * measurement linearized about \a about, a point or a distribution (see linearizedAbout()),
     * rather than at the state (decisions.md [linearization-reference]): a shadow filter's update about
     * another filter's state, which with propagate(dt, about) runs the shadow's whole step about it.
     *
     * \returns as update(measurement, policy) does
     */
    template <Measurement M, typename Reference, typename Policy = reductions::Collapse>
    [[nodiscard]] auto
    update(M const & measurement, LinearizedAbout<Reference> const & about, Policy const & policy = {})
    {
        return m_recursion.update(m_state, measurement, about, policy);
    }

    /** update(measurement, about, policy) with the reference given after the policy: it is a named
     * argument, given anywhere after the measurement (decisions.md [argument-wrappers]).
     */
    template <Measurement M, typename Policy, typename Reference>
        requires(!internal::isLinearizedAbout<Policy>)
    [[nodiscard]] auto
    update(M const & measurement, Policy const & policy, LinearizedAbout<Reference> const & about)
    {
        return m_recursion.update(m_state, measurement, about, policy);
    }

    /** As update(measurement, policy), but into \a result, the update inside the
     * \c std::expected that update() returns, whose storage is reused: with the same result at
     * every step, an update under mixture noise, whose branches are a run-time count, allocates
     * nothing once the result has held as many (see \ref Allocation).
     *
     * \returns nothing, or the error update(measurement, policy) would return
     */
    template <Measurement M, typename Policy, typename Result>
        requires(!internal::isLinearizedAbout<Policy> && !internal::isLinearizedAbout<std::remove_const_t<Result>>)
    [[nodiscard]] std::expected<void, GaussianError>
    update(M const & measurement, Policy const & policy, Result & result)
    {
        return m_recursion.update(m_state, measurement, policy, result);
    }

    /** As update(measurement, about, policy), but into \a result, as update(measurement, policy, result)
     * fills it.
     *
     * \returns nothing, or the error update(measurement, about, policy) would return
     */
    template <Measurement M, typename Reference, typename Policy, typename Result>
    [[nodiscard]] std::expected<void, GaussianError>
    update(M const & measurement, LinearizedAbout<Reference> const & about, Policy const & policy, Result & result)
    {
        return m_recursion.update(m_state, measurement, about, policy, result);
    }

    /** update(measurement, about, policy, result) with the reference given after the policy. */
    template <Measurement M, typename Policy, typename Reference, typename Result>
        requires(!internal::isLinearizedAbout<Policy>)
    [[nodiscard]] std::expected<void, GaussianError>
    update(M const & measurement, Policy const & policy, LinearizedAbout<Reference> const & about, Result & result)
    {
        return m_recursion.update(m_state, measurement, about, policy, result);
    }

    /** \returns an empty result for update(measurement, policy, result) with a measurement of type
     * \a M, \c const and references aside: the update inside the \c std::expected that
     * update(measurement) returns. The other filters' emptyUpdate() reserves room for their
     * components or modes; a result here holds one update, and its branches under mixture noise
     * are the measurement's to count, so the first fill sizes them.
     */
    template <typename M>
        requires Measurement<M>
    [[nodiscard]] auto
    emptyUpdate() const
    {
        using Update = decltype(std::declval<RecursionType &>().update(
            std::declval<StateType &>(),
            std::declval<std::remove_cvref_t<M> const &>(),
            reductions::collapse()
        ));
        return typename Update::value_type{};
    }

protected:

    /** The constructor the public ones and the square-root and information filters forward to: each argument by
     * rvalue reference, so that the model moves once, from the public constructor's parameter into the recursion
     * (decisions.md [moved-models]).
     */
    KalmanFilter(
        std::in_place_t,
        Model_ && model,
        Params<Component_> && state,
        MethodFor<Model_, Method_> && method,
        Upkeep_ && upkeep
    )
        : UpkeepBase{std::move(upkeep)}
        , m_recursion{std::move(model), std::move(method)}
        , m_state{std::move(state)}
    {
        internal::assertPartitions(m_recursion.model(), m_state.space());
    }

private:

    RecursionType m_recursion;  ///< the model and method the steps run with
    StateType m_state;          ///< the state estimate
};

/// \cond DEDUCTION_GUIDES
template <typename P, typename Model>
    requires KalmanState<Density<P>> && (!Recursion<Model>)
KalmanFilter(Model, P) -> KalmanFilter<
    Density<P>,
    internal::BoundStep<Model, typename P::SpaceType, typename P::Scalar, internal::stepCachesFor<P>()>,
    DefaultMethodFor<Model>>;

template <typename P, Recursion R>
    requires KalmanState<Density<P>> && std::same_as<typename R::StateType, P>
KalmanFilter(R, P) -> KalmanFilter<Density<P>, typename R::ModelType, typename R::MethodType, R>;

// A third argument is a method or an upkeep, told apart by its type.
template <typename P, typename Model, typename X>
    requires KalmanState<Density<P>> && (!Recursion<Model>)
KalmanFilter(Model, P, X) -> KalmanFilter<
    Density<P>,
    internal::BoundStep<Model, typename P::SpaceType, typename P::Scalar, internal::stepCachesFor<P>()>,
    internal::MethodArgumentFor<Model, X>,
    KalmanRecursion<
        Density<P>,
        internal::BoundStep<Model, typename P::SpaceType, typename P::Scalar, internal::stepCachesFor<P>()>,
        internal::MethodArgumentFor<Model, X>>,
    internal::UpkeepArgumentFor<X>>;

template <typename P, typename Model, typename Method, typename U>
    requires KalmanState<Density<P>>
KalmanFilter(Model, P, Method, U) -> KalmanFilter<
    Density<P>,
    internal::BoundStep<Model, typename P::SpaceType, typename P::Scalar, internal::stepCachesFor<P>()>,
    Method,
    KalmanRecursion<
        Density<P>,
        internal::BoundStep<Model, typename P::SpaceType, typename P::Scalar, internal::stepCachesFor<P>()>,
        Method>,
    U>;

template <typename P, Recursion R, typename U>
    requires KalmanState<Density<P>> && std::same_as<typename R::StateType, P> && internal::UpkeepArgument<U>
KalmanFilter(R, P, U) -> KalmanFilter<Density<P>, typename R::ModelType, typename R::MethodType, R, U>;
/// \endcond

}  // namespace Emrys

#ifndef EMRYS_FILTER_NO_IO

namespace Emrys
{

namespace internal
{

/** Describes \a filter: its name, and its state nested under it. */
template <typename Component_, typename Model_, typename Method_, typename Recursion_, typename Upkeep_>
void
describe(
    std::ostream & stream,
    KalmanFilter<Component_, Model_, Method_, Recursion_, Upkeep_> const & filter,
    Indent indent
)
{
    describeFilter(stream, "Kalman filter", filter.state(), indent);
}

}  // namespace internal

}  // namespace Emrys

#endif  // EMRYS_FILTER_NO_IO
