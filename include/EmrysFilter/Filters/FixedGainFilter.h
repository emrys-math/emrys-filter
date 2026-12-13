#pragma once

/** \file
 * FixedGainFilter, the filter whose update applies a gain it is given (#18): FixedGainUpdate, what an
 * update by a gain with the factorization of its innovation covariance returns; and the filter, whose state is an
 * estimate with no covariance, which it propagates through a process model and corrects by each measurement's own
 * gain. The measurement is Models/FixedGain.h's GainMeasurement, and the gains are steadyState()'s and alphaBeta()'s.
 */

#include <type_traits>
#include <utility>

#include <Eigen/Core>

#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Print.h>
#include <EmrysFilter/Core/Time.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Models/FixedGain.h>
#include <EmrysFilter/Models/Linearization.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/MeasurementReads.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

/** \ingroup Filters
 * \brief What a FixedGainFilter's update returns when its measurement has the factorization of the gain's
 * innovation covariance \f$ S \f$: the residual, its NIS, and whether the policy accepted it.
 *
 * An update by a gain without \f$ S \f$ returns the residual alone. Neither is in a \c std::expected, since nothing
 * in either update can fail (decisions.md [fallible-steps]). A NisMonitor takes the NIS as
 * <tt>monitor.add(updated.nis, updated.residual.size())</tt>.
 *
 * \tparam MeasurementSpace  the measurement space
 * \tparam Scalar_           the scalar type
 */
template <Space MeasurementSpace, RealScalar Scalar_ = double>
struct FixedGainUpdate
{
    using Scalar = Scalar_;                                          ///< the scalar type
    using MeasurementSpaceType = MeasurementSpace;                   ///< the measurement space
    using VectorType = DifferenceVector<MeasurementSpace, Scalar_>;  ///< the residual's type

    bool accepted = true;  ///< whether the policy accepted the measurement and the estimate was corrected
    VectorType residual;   ///< \f$ r = z \boxminus h(x) \f$, at the estimate before the update
    Scalar nis{};          ///< \f$ r^T S^{-1} r \f$
};

/** \ingroup Filters
 * \brief A fixed-gain filter: an estimate with no covariance, propagated through a process model and corrected by
 * each measurement with a gain the measurement brings.
 *
 * Its two steps are the Kalman filter's for the mean alone:
 * \f[ x \leftarrow f(x), \qquad x \leftarrow x \boxplus K \, (z \boxminus h(x)), \f]
 * with \f$ K \f$ the gain given to observe(K, model, z). No covariance of the state is held or computed, which is
 * the reason to use it: on a model whose Kalman gain converges, the filter with that gain does the Kalman filter's
 * work on the mean alone and, once the Kalman filter has converged, gives the same estimates. steadyState()
 * computes that gain, and alphaBeta() and alphaBetaGamma() give the tracking literature's.
 *
 * \code
 * auto const motion = fixedStep(ConstantVelocity<Position, Velocity>{q}, dt);
 * auto const radar = measurementModel(affine(on<Position>(Eigen::Matrix2d::Identity())), additiveNoise(R));
 * auto const steady = steadyState(State{}, motion, radar);  // a std::expected
 * auto filter = FixedGainFilter{State{}, motion, mean};
 * filter.propagate();
 * auto const updated = filter.update(observe(std::cref(steady->gain()), radar, z));  // the residual
 * \endcode
 *
 * The filter holds its state's space, given as an instance, which for a space sized at run time carries its sizes,
 * and its state is a value in that space: a vector, since the filter carries no covariance. The covariance of its
 * error is not the filter's to report: from a start the gain was not designed for, and with a gain that is not a
 * Kalman filter's limit, it is not the design's. Once a steady-state gain's filter has run past its transient on the
 * model it was designed for, its error covariance is SteadyState::updatedCovariance() after an update and
 * SteadyState::propagatedCovariance() before one, and a NEES test takes <tt>GaussianParams<State>{filter.state(),
 * steady->updatedCovariance()}</tt>.
 *
 * A steady-state gain is the Kalman filter's only on the schedule steadyState() computes it for, and ordinary use
 * departs from that schedule: the starting error is not the steady state's, and a propagation with no update moves
 * the error away from it. The filter does not enforce the schedule. It propagates without a measurement, over a given
 * step when its model is not bound to one, and it updates by whatever sensor a measurement names, each with its own
 * gain. A gain computed for each of several sensors alone and applied as each reports is a composition that no source
 * analyzes (decisions.md [published-compositions]): the library makes no claim on its error or its stability. On
 * that schedule the Kalman filter's gains do not settle to one per sensor, and are periodic at best. Two sensors
 * observed in the same cycle are one sensor, made by blockwise(), with one steady state.
 *
 * The models need not be linear: the propagation is the process model's function at the estimate, with each
 * uncertain input at its mean, and the residual is formed in the measurement space, so an angle wraps. A gain for
 * such a model is the caller's to compute; steadyState() takes linear ones.
 *
 * update() takes a GainMeasurement. Without the factorization of the gain's innovation covariance it returns the
 * residual; with it, a FixedGainUpdate with the NIS, and it takes a Gate, which decides on the NIS before the
 * estimate is written.
 *
 * A process model made by fixedStep() is bound to the state's space as every filter binds one
 * (decisions.md [fixed-step-models]), with no cached matrix (StepCaches::None): the filter reads neither the
 * process noise nor the transition. propagate() then takes no step.
 *
 * With a gain that does not depend on the state, on models that do, this is the constant-gain extended Kalman
 * filter of \ref Safonov1978 "Safonov and Athans (1978)".
 *
 * \tparam Space_   the state's space
 * \tparam Model_   the process model: a ProcessModel, or a FixedStepModel
 * \tparam Scalar_  the scalar type
 *
 * \sa GainMeasurement, steadyState(), alphaBeta(), KalmanFilter
 */
template <Space Space_, typename Model_, RealScalar Scalar_ = double>
class FixedGainFilter
{
    /// whether the model fixes its step, so that propagate() takes none
    static constexpr bool FixesStep = isFixedStep<Model_>;

public:

    using Scalar = Scalar_;                          ///< the scalar type
    using SpaceType = Space_;                        ///< the state's space
    using ModelType = Model_;                        ///< the process model
    using StateType = ValueVector<Space_, Scalar_>;  ///< the state the filter owns, a value in its space

    /** A filter over \a space with process model \a model and initial estimate \a state, a value in the space,
     * whose partition the model's writes must be. The value is normalized in the space, as values from outside are.
     * The scalar type is the value's, by the deduction guide alone.
     */
    template <MatrixExpression V>
    FixedGainFilter(std::type_identity_t<Space_> space, Model_ model, V && state)
        : m_model{std::move(model)}
        , m_space{std::move(space)}
        , m_state{std::forward<V>(state)}
    {
        internal::assertPartitions(steppedModel(), m_space);
        assertInSpace(m_state);
        normalizeValues(m_space, m_state);
    }

    /** \returns the state's space */
    [[nodiscard]] Space_ const &
    space() const
    {
        return m_space;
    }

    /** \returns the current estimate */
    [[nodiscard]] StateType const &
    state() const
    {
        return m_state;
    }

    /** \returns the current estimate, to change where it is between steps. It must stay a value in the filter's
     * space, normalized there; setState() replaces it with another, and normalizes it.
     */
    [[nodiscard]] StateType &
    state()
    {
        return m_state;
    }

    /** Replaces the estimate, as when reinitializing, with \a state, a value in the filter's space, normalized
     * there.
     */
    template <MatrixExpression V>
    void
    setState(V && state)
    {
        assertInSpace(state);
        m_state = std::forward<V>(state);
        normalizeValues(m_space, m_state);
    }

    /** Replaces the space and the estimate, as when reinitializing over a space of other sizes, with \a state, a
     * value in \a space, whose partition the process model's writes must be, as the constructor's are.
     */
    template <MatrixExpression V>
    void
    setState(Space_ space, V && state)
    {
        internal::assertPartitions(steppedModel(), space);
        EMRYS_FILTER_ASSERT(
            state.size() == Emrys::valueDimension(space) && "a fixed-gain filter's state must be a value in its space"
        );
        m_space = std::move(space);
        m_state = std::forward<V>(state);
        normalizeValues(m_space, m_state);
    }

    /** \returns the process model: for fixedStep()'s result, the FixedStepModel it was bound to */
    [[nodiscard]] Model_ const &
    model() const
    {
        return m_model;
    }

    /** Moves the estimate forward by \a dt, any TimeStep (see \ref Time), through the process model's function,
     * with \a inputs passed to the model as in Emrys::propagate(): a sure input as it is, and an uncertain one at
     * its mean.
     */
    template <typename... Inputs>
        requires(!FixesStep)
    void
    propagate(TimeStep<Scalar_> auto const & dt, Inputs const &... inputs)
    {
        step(internal::toScalarTime<Scalar_>(dt), inputs...);
    }

    /** Moves the estimate forward by the model's fixed step, with \a inputs passed as in propagate(dt, inputs...). */
    template <typename... Inputs>
        requires(FixesStep && !internal::leadsWithSteps<Inputs...>)
    void
    propagate(Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        step(m_model.timeStep(), inputs...);
    }

    /** Moves the estimate forward by \a steps of the model's fixed step, as that many calls of propagate(inputs...)
     * do, with \a inputs at every step.
     */
    template <typename... Inputs>
        requires FixesStep
    void
    propagate(Steps steps, Inputs const &... inputs)
    {
        EMRYS_FILTER_ASSERT(steps.count >= 0 && "the number of steps must be nonnegative");
        for (Eigen::Index i = 0; i < steps.count; ++i)
        {
            step(m_model.timeStep(), inputs...);
        }
    }

    /** Corrects the estimate by \a measurement, made by observe(K, model, z) or observe(K, factoredS, model, z):
     * \f$ x \leftarrow x \boxplus K (z \boxminus h(x)) \f$, with \f$ h \f$ at the estimate and each uncertain input
     * of the call at its mean, moved by the mean of the model's additive noise.
     *
     * With the factorization of the gain's innovation covariance \f$ S \f$, \a policy is Collapse, Select, or a
     * Gate over one, and a Gate refuses a measurement whose NIS \f$ r^T S^{-1} r \f$ is over its threshold, leaving
     * the estimate as it was. Without \f$ S \f$ there is no NIS, and a Gate does not compile.
     *
     * \returns with \f$ S \f$, a FixedGainUpdate: \c accepted, the residual, and its NIS; without \f$ S \f$, the
     *          residual \f$ z \boxminus h(x) \f$ at the estimate before the update. Neither can fail.
     */
    template <typename Gain, typename Factor, typename Observation, typename Policy = reductions::Collapse>
    [[nodiscard]] auto
    update(GainMeasurement<Gain, Factor, Observation> const & measurement, Policy const & policy = {})
    {
        using Measured = GainMeasurement<Gain, Factor, Observation>;
        static_assert(
            internal::isOneBranchInPlacePolicy<Policy>,
            "a FixedGainFilter's update has one outcome and takes Collapse, Select, or a Gate over one of them"
        );
        auto const resolved = internal::resolveMeasurement(measurement.observed(), m_space);
        using Resolved = std::remove_cvref_t<decltype(resolved)>;
        static_assert(
            Resolved::HasFunction,
            "a FixedGainFilter's update needs the model's function, to form the residual; a model known by its "
            "likelihood alone serves the filters that weight points"
        );
        static_assert(
            !Resolved::MixtureNoise,
            "a FixedGainFilter's update takes measurement noise of one component: one gain corrects for one "
            "hypothesis of the noise"
        );
        using MeasurementSpace = typename Resolved::Out;
        using Predicted = typename Moments<MeasurementSpace, Scalar_>::VectorType;
        auto const & measurementSpace = resolved.space();
        Predicted predicted = internal::valueOf(resolved.evaluateAtState(m_state)).eval();
        normalizeValues(measurementSpace, predicted);
        if constexpr (Resolved::HasAdditiveNoise)
        {
            predicted = Emrys::plus(
                measurementSpace,
                predicted,
                resolved.noise().distribution().mean().template cast<Scalar_>()
            );
        }
        auto residual = internal::observedResidual<Scalar_>(resolved, measurementSpace, predicted);
        auto const accept = internal::oneBranchAcceptor(policy);
        if constexpr (Measured::HasInnovationCovariance)
        {
            auto const & factor = measurement.innovationCholesky();
            EMRYS_FILTER_ASSERT(
                factor.rows() == residual.size() && "the innovation covariance has a row per coordinate of the residual"
            );
            Scalar_ const nis = Scalar_(factor.inverseQuadraticForm(residual));
            bool const accepted = accept(nis, residual.size());
            if (accepted)
            {
                correct(measurement.gain(), residual);
            }
            return FixedGainUpdate<MeasurementSpace, Scalar_>{accepted, std::move(residual), nis};
        }
        else
        {
            static_assert(
                !internal::acceptsByNis<std::remove_cvref_t<decltype(accept)>>,
                "a Gate tests the NIS, which a gain without its innovation covariance does not give: "
                "observe(K, factoredS, model, z)"
            );
            correct(measurement.gain(), residual);
            return residual;
        }
    }

    /** Refuses a measurement observed with a method, at compile time: a fixed-gain filter's update applies a
     * gain, observe(K, model, z).
     */
    template <Measurement M, typename Policy = reductions::Collapse>
    void
    update(M const &, Policy const & = {})
    {
        static_assert(
            internal::isGainMeasurement<M>,
            "a FixedGainFilter's update applies the gain its measurement brings: observe(K, model, z), or "
            "observe(K, factoredS, model, z)"
        );
    }

private:

    /** \returns the process model the steps run: for a FixedStepModel, the model it takes over the step */
    [[nodiscard]] decltype(auto)
    steppedModel() const
    {
        if constexpr (FixesStep)
        {
            return (m_model.model());
        }
        else
        {
            return (m_model);
        }
    }

    /** Moves the estimate forward by \a dt through the process model, with \a inputs. */
    template <typename... Inputs>
    void
    step(Scalar_ dt, Inputs const &... inputs)
    {
        StateType moved = Emrys::propagate(m_space, m_state, steppedModel(), dt, inputs...);
        m_state = std::move(moved);
        normalizeValues(m_space, m_state);
    }

    /** Adds \a gain times \a residual to the estimate. */
    template <typename Gain, typename Residual>
    void
    correct(Gain const & gain, Residual const & residual)
    {
        DifferenceVector<Space_, Scalar_> const correction = internal::gainTimes<Scalar_>(m_space, gain, residual);
        StateType corrected = Emrys::plus(m_space, m_state, correction);
        m_state = std::move(corrected);
        normalizeValues(m_space, m_state);
    }

    /** Asserts that \a state is a value in the filter's space. */
    template <typename V>
    void
    assertInSpace([[maybe_unused]] V const & state) const
    {
        EMRYS_FILTER_ASSERT(
            state.size() == Emrys::valueDimension(m_space) && "a fixed-gain filter's state must be a value in its space"
        );
    }

    Model_ m_model;                                 ///< the process model, bound for a fixed step
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Space_ m_space;  ///< the state's space, with its sizes
    StateType m_state;                              ///< the estimate, a value in the space
};

/// \cond DEDUCTION_GUIDES
template <Space Space_, typename Model, MatrixExpression V>
FixedGainFilter(Space_, Model, V &&) -> FixedGainFilter<
    Space_,
    internal::BoundStep<Model, Space_, typename internal::CrtpDerived<V>::Scalar, StepCaches::None>,
    typename internal::CrtpDerived<V>::Scalar>;
/// \endcond

}  // namespace Emrys

#ifndef EMRYS_FILTER_NO_IO

namespace Emrys
{

namespace internal
{

/** Describes \a filter: its name, and its estimate nested under it. */
template <typename Space_, typename Model_, typename Scalar_>
void
describe(std::ostream & stream, FixedGainFilter<Space_, Model_, Scalar_> const & filter, Indent indent)
{
    Indent const estimate = indent.deeper();
    stream << indent << "fixed-gain filter\n" << estimate << "estimate";
    printDimension(stream, Emrys::valueDimension(filter.space()), Emrys::differenceDimension(filter.space()));
    stream << '\n';
    printRow(stream, estimate.deeper(), "value", filter.state());
}

}  // namespace internal

}  // namespace Emrys

#endif  // EMRYS_FILTER_NO_IO
