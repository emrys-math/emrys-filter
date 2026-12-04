#pragma once

/** \file
 * FixedGainFilter, the filter whose update applies a gain it is given (roadmap step 17zm): FixedGainUpdate, what an
 * update by a gain without an innovation covariance returns; and the filter, whose state is an estimate with no
 * covariance, which it predicts through a process model and corrects by each measurement's own FixedGain. The gains are
 * Models/FixedGain.h's, Models/SteadyState.h's, and Models/AlphaBeta.h's.
 */

#include <array>
#include <expected>
#include <type_traits>
#include <utility>

#include <Eigen/Core>

#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/NumericError.h>
#include <EmrysFilter/Core/Time.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Models/FixedGain.h>
#include <EmrysFilter/Models/Linearization.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/MeasurementReads.h>
#include <EmrysFilter/Models/MeasurementUpdate.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

/** \ingroup Filters
 * \brief What a FixedGainFilter's update returns when its gain has no innovation covariance: the residual it
 * corrected by, and nothing that needs a covariance.
 *
 * It has no log-likelihood and no NIS, which are statistics of a noise model the gain was not given; an update by a
 * gain with its innovation covariance returns a FilterUpdate, which has both.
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

    bool accepted = true;  ///< true: nothing can refuse a measurement whose NIS is unknown
    VectorType residual;   ///< \f$ r = z \boxminus h(x) \f$, at the state before the update
};

namespace internal
{

/** What a FixedGainFilter whose model has no fixed step holds in place of the step. */
struct NoStepTime
{};

/** Whether \a Model fixes its step: a FixedStepModel, or what fixedStep() returns. */
template <typename Model>
inline constexpr bool fixesStep = isFixedStep<Model> || isUnboundStep<Model>;

/** \returns the process model that \a model, which fixes its step, takes over it, or \a model itself */
template <typename Model>
[[nodiscard]] decltype(auto)
steppedModel(Model const & model)
{
    if constexpr (fixesStep<Model>)
    {
        return (model.model());
    }
    else
    {
        return (model);
    }
}

/** \returns the step of \a model in \a Scalar, or nothing for a model that does not fix one */
template <typename Scalar, typename Model>
[[nodiscard]] auto
steppedTime([[maybe_unused]] Model const & model)
{
    if constexpr (fixesStep<Model>)
    {
        return toScalarTime<Scalar>(model.timeStep());
    }
    else
    {
        return NoStepTime{};
    }
}

}  // namespace internal

/** \ingroup Filters
 * \brief A fixed-gain filter: an estimate with no covariance, predicted through a process model and corrected by
 * each measurement with a gain the measurement brings.
 *
 * Its two steps are the Kalman filter's for the mean alone:
 * \f[ x \leftarrow f(x), \qquad x \leftarrow x \boxplus K \, (z \boxminus h(x)), \f]
 * with \f$ K \f$ the FixedGain given to observe() in a method's place. No covariance of the state is held or
 * computed, which is the reason to use it: on a model whose Kalman gain converges, the filter with that gain does
 * the Kalman filter's work on the mean alone and, once the Kalman filter has converged, gives the same estimates.
 * steadyState() computes that gain, and alphaBeta() and alphaBetaGamma() give the tracking literature's.
 *
 * \code
 * auto const motion = fixedStep(ConstantVelocity<Position, Velocity>{q}, dt);
 * auto const radar = measurementModel(affineIn(on<Position>(Eigen::Matrix2d::Identity())), additiveNoise(R));
 * auto const steady = steadyState<State>(motion, radar);  // a std::expected
 * auto filter = FixedGainFilter{motion, State{}, mean};
 * filter.predict();
 * auto const updated = filter.update(observe(std::cref(steady->gain()), radar, z));
 * \endcode
 *
 * The filter holds its state's space, given as an instance, which for a space sized at run time carries its sizes,
 * and its state is a value in that space: a vector, since the filter carries no covariance. The covariance of its error
 * is not the filter's to report: from a start the gain was not designed for, and with a gain that is not a Kalman
 * filter's limit, it is not the design's. Once a steady-state gain's filter has run past its transient on the model it
 * was designed for, its error covariance is SteadyState::updatedCovariance() after an update and
 * SteadyState::predictedCovariance() before one, and a NEES test takes <tt>GaussianParams<State>{filter.state(),
 * steady->updatedCovariance()}</tt>.
 *
 * The models need not be linear: the prediction is the process model's function at the estimate, with each
 * uncertain input at its mean, and the residual is formed in the measurement space, so an angle wraps. A gain for
 * such a model is the caller's to compute; steadyState() takes linear ones.
 *
 * update() takes a measurement observed with a gain. With the gain's innovation covariance it returns a
 * FilterUpdate, as a KalmanFilter's does, with the NIS and the observation's log-likelihood under that covariance,
 * and takes a Gate, which decides on the NIS before the state is written; a NisMonitor takes the result. Without
 * one it returns a FixedGainUpdate.
 *
 * A process model made by fixedStep() is held as it is, with predict() taking no step; the filter needs neither
 * the process noise nor the transition that a FixedStepModel computes, so it computes neither.
 *
 * With a gain that does not depend on the state, on models that do, this is the constant-gain extended Kalman
 * filter of \ref Safonov1978 "Safonov and Athans (1978)".
 *
 * \tparam Space_   the state's space
 * \tparam Model_   the process model: a ProcessModel, what fixedStep() returns, or a FixedStepModel
 * \tparam Scalar_  the scalar type
 *
 * \sa FixedGain, steadyState(), alphaBeta(), KalmanFilter
 */
template <Space Space_, typename Model_, RealScalar Scalar_ = double>
class FixedGainFilter
{
    /// whether the model fixes its step, so that predict() takes none
    static constexpr bool FixesStep = internal::fixesStep<Model_>;

public:

    using Scalar = Scalar_;                          ///< the scalar type
    using SpaceType = Space_;                        ///< the state's space
    using ModelType = Model_;                        ///< the process model, as given
    using StateType = ValueVector<Space_, Scalar_>;  ///< the state the filter owns, a value in its space

    /** A filter with process model \a model and initial estimate \a state, a value in \a space, whose partition
     * the model's writes must be. The value is normalized in the space, as values from outside are. The scalar
     * type is the value's, by the deduction guide alone.
     */
    template <MatrixExpression V>
    FixedGainFilter(Model_ model, std::type_identity_t<Space_> space, V && state)
        : m_model{std::move(model)}
        , m_space{std::move(space)}
        , m_state{std::forward<V>(state)}
        , m_timeStep{internal::steppedTime<Scalar_>(m_model)}
    {
        internal::assertPartitions(internal::steppedModel(m_model), m_space);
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
        internal::assertPartitions(internal::steppedModel(m_model), space);
        EMRYS_FILTER_ASSERT(
            state.size() == Emrys::valueDimension(space) && "a fixed-gain filter's state must be a value in its space"
        );
        m_space = std::move(space);
        m_state = std::forward<V>(state);
        normalizeValues(m_space, m_state);
    }

    /** \returns the process model, as given */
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
    predict(TimeStep<Scalar_> auto const & dt, Inputs const &... inputs)
    {
        step(internal::toScalarTime<Scalar_>(dt), inputs...);
    }

    /** Moves the estimate forward by the model's fixed step, with \a inputs passed as in predict(dt, inputs...). */
    template <typename... Inputs>
        requires(FixesStep && !internal::leadsWithSteps<Inputs...>)
    void
    predict(Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        step(m_timeStep, inputs...);
    }

    /** Moves the estimate forward by \a steps of the model's fixed step, as that many calls of predict(inputs...)
     * do, with \a inputs at every step.
     */
    template <typename... Inputs>
        requires FixesStep
    void
    predict(Steps steps, Inputs const &... inputs)
    {
        EMRYS_FILTER_ASSERT(steps.count >= 0 && "the number of steps must be nonnegative");
        for (Eigen::Index i = 0; i < steps.count; ++i)
        {
            step(m_timeStep, inputs...);
        }
    }

    /** Corrects the estimate by \a measurement, which observe() made with a FixedGain in a method's place:
     * \f$ x \leftarrow x \boxplus K (z \boxminus h(x)) \f$, with \f$ h \f$ at the estimate and each uncertain input
     * of the call at its mean, moved by the mean of the model's additive noise.
     *
     * With a gain that has its innovation covariance \f$ S \f$, \a policy is Collapse, Select, or a Gate over one,
     * and a Gate refuses a measurement whose NIS \f$ r^T S^{-1} r \f$ is over its threshold, leaving the estimate
     * as it was. Without \f$ S \f$ there is no NIS, and a Gate does not compile.
     *
     * \returns with \f$ S \f$, the update as a FilterUpdate of one branch, with \c accepted, the innovation, its
     *          NIS, and the observation's log-likelihood under \f$ S \f$, in a \c std::expected that holds
     *          GaussianError::NotPositiveDefinite, with the estimate unchanged, when \f$ S \f$ is not positive
     *          definite; without \f$ S \f$, a FixedGainUpdate, which cannot fail
     */
    template <Measurement M, typename Policy = reductions::Collapse>
    [[nodiscard]] auto
    update(M const & measurement, Policy const & policy = {})
    {
        static_assert(
            internal::isFixedGain<typename M::MethodType>,
            "a FixedGainFilter's update applies the gain its measurement brings: observe(gain, model, z)"
        );
        static_assert(
            internal::isOneBranchInPlacePolicy<Policy>,
            "a FixedGainFilter's update has one outcome and takes Collapse, Select, or a Gate over one of them"
        );
        static_assert(
            !internal::hasConsider<M>,
            "a FixedGainFilter's gain already says how much each block is corrected: leave a block out of the gain's "
            "Rows, or zero its rows, in place of consider()"
        );
        auto const & gain = internal::gainOf(measurement.method());
        using Gain = std::remove_cvref_t<decltype(gain)>;
        auto const resolved = internal::resolveMeasurement(measurement, m_space);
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
        if constexpr (Gain::HasInnovationCovariance)
        {
            using Update = FilterUpdate<MeasurementSpace, 1, Scalar_>;
            using Outcome = std::expected<Update, GaussianError>;
            if (!gain.factorized())
            {
                return Outcome{std::unexpected{GaussianError::NotPositiveDefinite}};
            }
            auto const statistics = internal::InnovationStatistics<Scalar_>{gain.statistics(residual)};
            bool const accepted = accept(statistics.nis, residual.size());
            if (accepted)
            {
                correct(gain, residual);
            }
            using Branch = typename Update::BranchType;
            return Outcome{Update{
                typename Update::Container{Branch{
                    Scalar_(0),
                    Innovation<MeasurementSpace, Scalar_>{
                        std::move(residual),
                        gain.innovationCovarianceLower(),
                        statistics
                    }
                }},
                Scalar_(0),
                accepted
            }};
        }
        else
        {
            static_assert(
                !internal::acceptsByNis<std::remove_cvref_t<decltype(accept)>>,
                "a Gate tests the NIS, which a gain without its innovation covariance does not give: fixedGain(K, S)"
            );
            correct(gain, residual);
            return FixedGainUpdate<MeasurementSpace, Scalar_>{true, std::move(residual)};
        }
    }

private:

    /** Moves the estimate forward by \a dt through the process model, with \a inputs. */
    template <typename... Inputs>
    void
    step(Scalar_ dt, Inputs const &... inputs)
    {
        StateType moved = Emrys::propagate(m_space, m_state, internal::steppedModel(m_model), dt, inputs...);
        m_state = std::move(moved);
        normalizeValues(m_space, m_state);
    }

    /** Adds \a gain times \a residual to the estimate. */
    template <typename Gain, typename Residual>
    void
    correct(Gain const & gain, Residual const & residual)
    {
        DifferenceVector<Space_, Scalar_> const correction =
            internal::gainTimes<Scalar_>(m_space, gain.gain(), residual);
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

    /// the step in the filter's scalar, or nothing
    using StepTime = std::conditional_t<FixesStep, Scalar_, internal::NoStepTime>;

    Model_ m_model;                                      ///< the process model, as given
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Space_ m_space;       ///< the state's space, with its sizes
    StateType m_state;                                   ///< the estimate, a value in the space
    EMRYS_FILTER_NO_UNIQUE_ADDRESS StepTime m_timeStep;  ///< the model's fixed step, converted once
};

/// \cond DEDUCTION_GUIDES
template <typename Model, Space Space_, MatrixExpression V>
FixedGainFilter(Model, Space_, V &&) -> FixedGainFilter<Space_, Model, typename internal::CrtpDerived<V>::Scalar>;
/// \endcond

}  // namespace Emrys
