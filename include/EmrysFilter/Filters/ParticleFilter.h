#pragma once

/** \file
 * ParticleFilter (decisions.md [upkeep]): a ParticleSet moved by sampling the process model and
 * its noise, weighted by the measurement likelihood, with upkeep left to the caller, and
 * ParticleFilterUpdate; its steps also run under an execution policy [execution-policies]. Read
 * RbUpdate.h next.
 */

#include <atomic>
#include <concepts>
#include <expected>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Core/Allocation.h>
#include <EmrysFilter/Core/Execution.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Distributions/SampleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/CarriedInputs.h>
#include <EmrysFilter/Filters/FilterUpkeep.h>
#include <EmrysFilter/Filters/Recursion.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Core/Weights.h>
#include <EmrysFilter/Core/Print.h>

namespace Emrys
{

/** \ingroup Filters
 * \brief What a particle filter's update did: the observation's log-likelihood under the
 * particles and at each particle, and whether it was accepted.
 *
 * When \c accepted is false, the observation had zero likelihood at every particle, its
 * log-likelihood is \f$ -\infty \f$, and the weights were left as they were (decisions.md
 * [update-outcomes]).
 *
 * logLikelihoods() is a view of the filter's scratch, where the update computed them, so it costs
 * nothing and holds no memory of its own: it is valid until the next call of a member of the
 * filter that is not const, and while the filter lives (decisions.md [allocation]).
 */
template <typename Scalar = double>
class ParticleFilterUpdate
{
public:

    using ArrayType = Eigen::Map<Eigen::Array<Scalar, Eigen::Dynamic, 1> const>;  ///< a per-particle array

    /** \returns \f$ \log \sum_i \hat w_i \, p(z \mid x_i) \f$, with the prior weights normalized */
    [[nodiscard]] Scalar
    logLikelihood() const
    {
        return m_logLikelihood;
    }

    /** \returns \f$ \log p(z \mid x_i) \f$ at each particle, in the order of the filter's
     * particles: at its state for update(), and at the state it was moved to for step() and
     * auxiliaryStep(), before the proposal's correction of the weight. A view of the filter's
     * scratch, valid until the next call of a member of the filter that is not const.
     */
    [[nodiscard]] ArrayType
    logLikelihoods() const
    {
        return ArrayType{m_logLikelihoodData, m_count};
    }

    bool accepted = false;  ///< whether any particle could explain the observation

private:

    friend struct internal::UpdateAccess;

    Scalar m_logLikelihood = 0;                    ///< the observation's log-likelihood
    Scalar const * m_logLikelihoodData = nullptr;  ///< each particle's, in the filter's scratch
    Eigen::Index m_count = 0;                      ///< the number of particles
};

namespace internal
{

/** An input to a particle filter's propagation that it draws for each particle: an uncertain input or a
 * sampled one (SampledInput), each taking its rows of a particle's draws in turn. A known input never
 * reaches a propagation as an input to draw: the resolved call holds only the drawn ones
 * (ResolvedReads::inputs()), and the draw of a known one is its value, read from the call's arguments.
 */
template <typename Input>
struct DrawnInput;

/** An uncertain input to a particle filter's propagation: an independent draw for each particle,
 * from rows of that particle's standard normal draws.
 */
template <UncertainInput Input>
struct DrawnInput<Input>
{
    using Space = typename Input::SpaceType;  ///< the input's space
    using Scalar = typename Input::Scalar;    ///< the input's scalar type

    /** Factorizes \a uncertain's covariance once, and takes the draws' rows from \a row on, one per
     * difference coordinate, advancing \a row past them.
     */
    DrawnInput(Input const & uncertain, Eigen::Index & row)
        : input{uncertain}
        , factor{defaultRoot(covarianceLowerOf(uncertain))}
        , firstRow{row}
    {
        row += input.differenceDimension();
    }

    /// the rows of a particle's draws it takes at compile time, or \c Eigen::Dynamic
    static constexpr int RowsAtCompileTime = rowsAtCompileTime<true, Space>;

    /// the bound on those rows, or \c Eigen::Dynamic
    static constexpr int MaxRowsAtCompileTime = maxValueDimensionAtCompileTime<DifferenceSpace<Space>>;

    Input const & input;  ///< the uncertain input

    /** A factor \f$ F \f$ of its covariance, \f$ F F^T = \Sigma \f$. */
    typename Moments<Space, Scalar>::MatrixType factor;

    Eigen::Index firstRow;  ///< the first row of a particle's draws that this input takes

    /** Fills this input's rows of one particle's \a draws with standard normals from \a normal and
     * \a rng.
     */
    template <typename Derived, typename G>
    void
    fill(Derived && draws, G & rng, std::normal_distribution<Scalar> & normal) const
    {
        fillStandardNormal(middleRowsOf<RowsAtCompileTime>(draws, firstRow, input.differenceDimension()), rng, normal);
    }

    /** \returns the draw \f$ \mu \boxplus F z \f$ from the input, with \f$ z \f$ its rows of one
     * particle's standard normal \a draws
     */
    template <typename Derived>
    [[nodiscard]] typename Moments<Space, Scalar>::VectorType
    at(Eigen::MatrixBase<Derived> const & draws) const
    {
        typename Moments<Space, Scalar>::DifferenceVectorType const z =
            middleRowsOf<RowsAtCompileTime>(draws.derived(), firstRow, input.differenceDimension());
        return Emrys::plus(input.space(), input.mean(), multiply(factor, z));
    }
};

/** A sampled input to a particle filter's propagation, one that is not %Gaussian (SampledInput): an
 * independent draw for each particle by its drawSample(), kept in rows of that particle's draws, a
 * row per value coordinate, which the inputs take in turn (decisions.md [sampled-inputs]).
 */
template <SampledInput Input>
struct DrawnInput<Input>
{
    using Space = typename Input::SpaceType;  ///< the input's space
    using Scalar = typename Input::Scalar;    ///< the input's scalar type

    /** Refers to \a sampled, and takes the draws' rows from \a row on, one per value coordinate,
     * advancing \a row past them.
     */
    DrawnInput(Input const & sampled, Eigen::Index & row)
        : input{sampled}
        , firstRow{row}
    {
        row += valueDimension(input.space());
    }

    /// the rows of a particle's draws it takes at compile time, or \c Eigen::Dynamic
    static constexpr int RowsAtCompileTime = rowsAtCompileTime<false, Space>;

    /// the bound on those rows, or \c Eigen::Dynamic
    static constexpr int MaxRowsAtCompileTime = maxValueDimensionAtCompileTime<Space>;

    Input const & input;  ///< the sampled input

    Eigen::Index firstRow;  ///< the first row of a particle's draws that this input takes

    /** Writes a draw of the input by \a rng into its rows of one particle's \a draws. The draw
     * takes its numbers from \a rng by the input's own drawSample(), so \a normal is left as it is.
     */
    template <typename Derived, typename G, typename Normal>
    void
    fill(Derived && draws, G & rng, Normal & /*normal*/) const
    {
        using Column = typename std::remove_cvref_t<Derived>::Scalar;
        typename Moments<Space, Scalar>::VectorType const value = drawSample(input, rng);
        middleRowsOf<RowsAtCompileTime>(draws, firstRow, value.size()) = value.template cast<Column>();
    }

    /** \returns the draw kept in this input's rows of one particle's \a draws */
    template <typename Derived>
    [[nodiscard]] typename Moments<Space, Scalar>::VectorType
    at(Eigen::MatrixBase<Derived> const & draws) const
    {
        return middleRowsOf<RowsAtCompileTime>(draws.derived(), firstRow, valueDimension(input.space()))
            .template cast<Scalar>();
    }
};

/** \returns the rows of a particle's draws that \a input takes: its difference dimension if it is
 * uncertain, and its value dimension if it is sampled.
 */
template <typename Input>
    requires(UncertainInput<Input> || SampledInput<Input>)
[[nodiscard]] Eigen::Index
drawnRows(Input const & input)
{
    if constexpr (UncertainInput<Input>)
    {
        return input.differenceDimension();
    }
    else
    {
        return valueDimension(input.space());
    }
}

}  // namespace internal

/** \ingroup Filters
 * \brief A particle filter: a weighted set of state points, moved by sampling the process model
 * and weighted by the measurement likelihood.
 *
 * propagate() moves each particle through the process model and adds a draw of its process noise,
 * so it needs no transform method and the model may be as nonlinear as it likes. update()
 * multiplies each particle's weight by \f$ p(z \mid x_i) \f$ from logLikelihoods(), which any
 * measurement with additive noise provides, including mixture noise, and a model with its own
 * logLikelihood(g), such as one known only by its likelihood, supplies itself (decisions.md
 * [likelihood-measurements]).
 *
 * An update is rejected only where the likelihood is zero at every particle, which %Gaussian noise
 * never gives. An outlier far from every particle is therefore accepted, and puts nearly all the
 * weight on the particle nearest it, which a resample then copies in place of the rest. Where the
 * sensor has outliers, give the measurement mixture noise with a wide component, or a
 * logLikelihood(g) with heavy tails: the filter has no gate.
 *
 * The filter never resamples on its own. Upkeep, such as resampling when the effective
 * sample size drops, is applied by the caller to state(), when it fits the problem: once after
 * the last update before a propagation, not after each of several updates at one time.
 *
 * With Resample applied by the caller this is the bootstrap filter of
 * \ref Gordon1993 "Gordon, Salmond, and Smith (1993)", the sequential importance resampling
 * filter of \ref Arulampalam2002 "Arulampalam et al. (2002)", §IV.B, with the transition prior
 * as the proposal.
 *
 * Both steps also take an execution policy first (see \ref Execution). A propagation draws every
 * particle's standard normals and sampled inputs before it moves any, in the order a sequential
 * propagation draws them, so the particles then move as a for-each and match Sequential's from the
 * same generator.
 * The normals come from \c std::normal_distribution, so a seed fixes the run within one standard
 * library only (decisions.md [random-draws]).
 * An update's likelihoods are a for-each and its evidence a reduction.
 *
 * Under Sequential a propagation draws one particle's normals at a time, in a vector sized by the
 * noise and the inputs, so it takes no scratch, and an update's likelihoods go into
 * scratch from the state's allocator, reused across updates. On a bounded space its steps
 * therefore allocate nothing under Sequential once it has run one at a steady number of particles
 * (see \ref Allocation). Under another policy the draws go into scratch from the state's
 * allocator too, reserved for the noise and reused, which the first propagation with an uncertain
 * input grows. step(), auxiliaryStep(), and metropolisMove() draw every particle's normals first
 * under every policy, and keep them, the proposals, and the record a move reads in scratch from
 * the state's allocator, which the first of them grows and the rest reuse, so that a filter that
 * never steps by the measurement holds none of it.
 *
 * \code
 * auto filter = ParticleFilter{ConstantVelocity<Position, Velocity>{0.1}, initial};
 * auto const upkeep = upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng), upkeep::roughen(rng));
 * filter.propagate(dt, rng);
 * filter.update(fix);
 * filter.update(range);
 * upkeep(filter.state());   // resampled and roughened if the ESS is below half
 * filter.propagate(std::execution::par, dt, rng);   // the same, on every core
 * \endcode
 *
 * The filter can hold its upkeep, given last to the constructor, and run it where the caller calls
 * maintain():
 *
 * \code
 * auto filter = ParticleFilter{model, initial, upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng),
 *                                                              upkeep::roughen(rng))};
 * filter.propagate(dt, rng);
 * filter.update(fix);
 * (void)filter.maintain();   // the same as filter.upkeep()(filter.state())
 * \endcode
 *
 * \tparam Space_   the state space (see \ref Spaces)
 * \tparam Model_   the process model, a ProcessModel or a FixedStepModel, which
 *                  partition the space; with a FixedStepModel, propagate() takes no time step
 * \tparam Scalar_     scalar type, \c double by default
 * \tparam Allocator_  the particles' allocator (see \ref Allocation)
 * \tparam Upkeep_     the upkeep maintain() runs on the particles (see \ref Upkeep), upkeep::None unless
 *                     given one
 *
 * \sa ParticleSet, WhenEss, Resample, \ref Filters
 */
template <
    Space Space_,
    typename Model_,
    RealScalar Scalar_ = double,
    typename Allocator_ = DefaultAllocator,
    typename Upkeep_ = upkeep::None>
class ParticleFilter
    : public internal::HeldUpkeep<ParticleFilter<Space_, Model_, Scalar_, Allocator_, Upkeep_>, Upkeep_>
{
    using UpkeepBase = internal::HeldUpkeep<ParticleFilter, Upkeep_>;  ///< what holds the upkeep

public:

    using Scalar = Scalar_;                                                    ///< the scalar type
    using SpaceType = Space_;                                                  ///< the state space
    using ModelType = Model_;                                                  ///< the process model
    using StateType = ParticleSet<Space_, SharedKernel, Scalar_, Allocator_>;  ///< the state the filter owns
    using allocator_type = Allocator_;                                         ///< the state's allocator

    /** A filter with process model \a model, initial particles \a state, which must not be empty,
     * and upkeep \a upkeep, which maintain() runs. Its scratch comes from the state's allocator, with
     * room for the state's capacity if it has one. The model is not deduced from here, so that the
     * deduction guide below, which binds fixedStep()'s result to the state's space, deduces the
     * filter's arguments.
     */
    ParticleFilter(std::type_identity_t<Model_> model, StateType state, std::type_identity_t<Upkeep_> upkeep = {})
        : UpkeepBase{std::move(upkeep)}
        , m_model{std::move(model)}
        , m_state{std::move(state)}
        , m_logLikelihoods(ScalarAllocator(m_state.get_allocator()))
        , m_draws(ScalarAllocator(m_state.get_allocator()))
        , m_batch(ScalarAllocator(m_state.get_allocator()))
        , m_centers(ScalarAllocator(m_state.get_allocator()))
        , m_proposals(ScalarAllocator(m_state.get_allocator()))
        , m_increments(ScalarAllocator(m_state.get_allocator()))
        , m_ratios(ScalarAllocator(m_state.get_allocator()))
        , m_lookAheads(ScalarAllocator(m_state.get_allocator()))
        , m_spare(ScalarAllocator(m_state.get_allocator()))
    {
        EMRYS_FILTER_ASSERT(!m_state.empty() && "the initial particle set must have a particle");
        internal::assertPartitions(m_model, m_state.space());
        reserveScratch();
    }

    /** A filter with process model \a model, initial particles read from \a draws, the range
     * drawSamples() returns, which must not be empty, into the state's storage, and upkeep \a upkeep:
     * <tt>ParticleFilter{model, drawSamples(prior, count, rng)}</tt>. It takes the range rather than
     * what made it, so it holds for any argument drawSamples() takes.
     */
    template <typename R>
        requires internal::ValueDraws<R> && std::constructible_from<StateType, R &&>
    ParticleFilter(std::type_identity_t<Model_> model, R && draws, std::type_identity_t<Upkeep_> upkeep = {})
        : ParticleFilter{std::move(model), StateType{std::forward<R>(draws)}, std::move(upkeep)}
    {}

    /** \returns the allocator of the particles and scratch */

    [[nodiscard]] allocator_type
    get_allocator() const
    {
        return m_state.get_allocator();
    }

    /** \returns the current particles */
    [[nodiscard]] StateType const &
    state() const
    {
        return m_state;
    }

    /** \returns the current particles, to change where they are between steps, as upkeep such as
     * resampling does. The set must keep its space, its allocator, and at least one particle;
     * setState() replaces it with another, and checks it.
     */
    [[nodiscard]] StateType &
    state()
    {
        return m_state;
    }

    /** Replaces the particles, as when reinitializing, with a set that has at least one and whose
     * space the process model's writes partition, as the constructor's must. The scratch follows
     * the new set's allocator and capacity.
     */
    void
    setState(StateType state)
    {
        EMRYS_FILTER_ASSERT(!state.empty() && "the particle set must have a particle");
        internal::assertPartitions(m_model, state.space());
        m_state = std::move(state);
        if (m_logLikelihoods.get_allocator() != ScalarAllocator(m_state.get_allocator()))
        {
            // The assignment carried the new set's allocator in, so the scratch follows it.
            m_logLikelihoods = internal::Buffer<Scalar_, Allocator_>(ScalarAllocator(m_state.get_allocator()));
            m_draws = internal::Buffer<Scalar_, Allocator_>(ScalarAllocator(m_state.get_allocator()));
            m_batch = internal::Buffer<Scalar_, Allocator_>(ScalarAllocator(m_state.get_allocator()));
            m_centers = internal::Buffer<Scalar_, Allocator_>(ScalarAllocator(m_state.get_allocator()));
            m_proposals = internal::Buffer<Scalar_, Allocator_>(ScalarAllocator(m_state.get_allocator()));
            m_increments = internal::Buffer<Scalar_, Allocator_>(ScalarAllocator(m_state.get_allocator()));
            m_ratios = internal::Buffer<Scalar_, Allocator_>(ScalarAllocator(m_state.get_allocator()));
            m_lookAheads = internal::Buffer<Scalar_, Allocator_>(ScalarAllocator(m_state.get_allocator()));
            m_spare = internal::Buffer<Scalar_, Allocator_>(ScalarAllocator(m_state.get_allocator()));
        }
        m_recorded = false;
        reserveScratch();
    }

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

    /** Moves each particle forward by \a dt, any TimeStep (see \ref Time), through the process
     * model and adds an independent draw of the process noise \f$ Q \f$, drawn with \a rng.
     * \a inputs reach the model as in Emrys::propagate(), except that each uncertain input
     * is drawn once per particle rather than carried as a covariance, and that an input which is
     * not %Gaussian, a SampledInput such as a mixture's density, is also taken and drawn once per
     * particle by its drawSample() (decisions.md [sampled-inputs]). The weights are unchanged.
     *
     * \f$ Q \f$ may be singular, as for a Constant model, whose coordinates then move only as the
     * dynamics move them. Each particle's noise is drawn before its inputs, which are drawn in the
     * order the model reads them.
     *
     * \code
     * filter.propagate(dt, rng, slips.toDensity().value());   // slips: a GaussianMixtureParams<Slip>
     * \endcode
     */
    template <std::uniform_random_bit_generator G, typename... Inputs>
        requires(!isFixedStep<Model_>)
    void
    propagate(TimeStep<Scalar_> auto const & dt, G & rng, Inputs const &... inputs)
    {
        propagate(execution::sequential, dt, rng, inputs...);
    }

    /** propagate(dt, rng, inputs...) under \a policy: the draws are taken first, as the sequential
     * propagation takes them, and the particles then move as a for-each, so the result is
     * Sequential's (see \ref Execution). The process model's propagate() then runs for several
     * particles at once.
     */
    template <ExecutionPolicy P, std::uniform_random_bit_generator G, typename... Inputs>
        requires(!isFixedStep<Model_>)
    void
    propagate(P && policy, TimeStep<Scalar_> auto const & dt, G & rng, Inputs const &... inputs)
    {
        auto const & space = m_state.space();
        Scalar_ const step = internal::toScalarTime<Scalar_>(dt);
        auto const call = internal::modelWith(std::cref(m_model), inputs...);
        auto const resolved = internal::resolveDrawnProcess(call, space);
        if constexpr (std::remove_cvref_t<decltype(resolved)>::DrawsFromState)
        {
            static_assert(
                internal::carriedInputCount<Inputs...> == 0 && !(SampledInput<Inputs> || ... || false),
                "propagate() through a model given returnsTimeDerivative(), or discretized(), takes a model's sure "
                "inputs alone, sure<Tag>(value), since it draws from each particle's state by its own integrator"
            );
            propagateFromState(std::forward<P>(policy), rng, resolved, step);
        }
        else
        {
            std::apply(
                [&](auto const &... uncertain) {
                    if constexpr (std::remove_cvref_t<decltype(resolved)>::BatchedFunction)
                    {
                        propagateInBatches(
                            std::forward<P>(policy),
                            rng,
                            internal::defaultRoot(internal::particleNoise(resolved.template noise<Scalar_>(step))),
                            resolved,
                            step,
                            internal::inputOf(uncertain)...
                        );
                    }
                    else
                    {
                        propagateParticles(
                            std::forward<P>(policy),
                            rng,
                            internal::defaultRoot(internal::particleNoise(resolved.template noise<Scalar_>(step))),
                            [&](auto const & x, auto const &... in) {
                                return resolved.propagateValue(x, step, in...);
                            },
                            internal::inputOf(uncertain)...
                        );
                    }
                },
                resolved.inputs()
            );
        }
    }

    /** Moves each particle forward by the fixed-step model's step, as propagate(dt, rng, inputs...)
     * does, with the model's cached factor of \f$ Q \f$ (FixedStepModel::noiseRoot()).
     */
    template <std::uniform_random_bit_generator G, typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithSteps<Inputs...>)
    void
    propagate(G & rng, Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        propagate(execution::sequential, rng, inputs...);
    }

    /** propagate(rng, inputs...) with a fixed-step model, under \a policy, as
     * propagate(policy, dt, rng, inputs...) runs.
     */
    template <ExecutionPolicy P, std::uniform_random_bit_generator G, typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithSteps<Inputs...>)
    void
    propagate(P && policy, G & rng, Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        static_assert(
            Model_::HoldsNoiseRoot,
            "a particle filter's fixed-step model keeps the factor of its noise: give the filter fixedStep(model, dt), "
            "or name its model with StepCaches::NoiseRoot"
        );
        if constexpr (Model_::HoldsNoiseRoot)
        {
            auto const & space = m_state.space();
            auto const call = internal::modelWith(std::cref(m_model.model()), inputs...);
            auto const resolved = internal::resolveDrawnProcess(call, space);
            std::apply(
                [&](auto const &... uncertain) {
                    if constexpr (std::remove_cvref_t<decltype(resolved)>::BatchedFunction)
                    {
                        propagateInBatches(
                            std::forward<P>(policy),
                            rng,
                            internal::particleNoise(m_model.noiseRoot()),
                            resolved,
                            m_model.timeStep(),
                            internal::inputOf(uncertain)...
                        );
                    }
                    else
                    {
                        propagateParticles(
                            std::forward<P>(policy),
                            rng,
                            internal::particleNoise(m_model.noiseRoot()),
                            [&](auto const & x, auto const &... in) {
                                return resolved.propagateValue(x, m_model.timeStep(), in...);
                            },
                            internal::inputOf(uncertain)...
                        );
                    }
                },
                resolved.inputs()
            );
        }
    }

    /** Moves each particle forward by \a steps of the fixed-step model, as that many calls of
     * propagate(rng, inputs...) do, with \a inputs at every step and the draws in the same order.
     */
    template <std::uniform_random_bit_generator G, typename... Inputs>
        requires isFixedStep<Model_>
    void
    propagate(G & rng, Steps steps, Inputs const &... inputs)
    {
        propagate(execution::sequential, rng, steps, inputs...);
    }

    /** propagate(rng, steps, inputs...) under \a policy, as that many calls of
     * propagate(policy, rng, inputs...) run.
     */
    template <ExecutionPolicy P, std::uniform_random_bit_generator G, typename... Inputs>
        requires isFixedStep<Model_>
    void
    propagate(P && policy, G & rng, Steps steps, Inputs const &... inputs)
    {
        EMRYS_FILTER_ASSERT(steps.count >= 0 && "the number of steps must be nonnegative");
        for (Eigen::Index i = 0; i < steps.count; ++i)
        {
            propagate(policy, rng, inputs...);
        }
    }

    /** Multiplies each particle's weight by the observation's likelihood there,
     * \f$ p(z \mid x_i) \f$, and normalizes the weights. If no particle can explain the
     * observation, the weights are unchanged and the measurement is rejected, with log-likelihood
     * \f$ -\infty \f$ (decisions.md [update-outcomes]).
     *
     * \returns the observation's log-likelihood under the particles and whether it was accepted
     * (see ParticleFilterUpdate), or the WeightError of prior weights that fail to define a
     * distribution, as weights set to zero by the caller do, or WeightError::NonFinite if the
     * likelihood at some particle is NaN or \f$ +\infty \f$, with the state unchanged
     */
    template <internal::WeighsPoints M>
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    update(M const & measurement)
    {
        return update(execution::sequential, measurement);
    }

    /** update() under \a policy: the likelihoods are a for-each over the particles and the
     * evidence and the total weight reductions, which match Sequential's to rounding (see
     * \ref Execution). The measurement's measure() then runs for several particles at once.
     */
    template <ExecutionPolicy P, internal::WeighsPoints M>
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    update(P && policy, M const & measurement)
    {
        m_recorded = false;
        auto const logTotal = m_state.logTotalWeight(policy);
        if (!logTotal)
        {
            return std::unexpected{logTotal.error()};
        }
        m_logLikelihoods.resize(std::size_t(m_state.size()));
        auto logLikelihoods = Eigen::Map<typename StateType::WeightArrayType>{m_logLikelihoods.data(), m_state.size()};
        internal::fillLogLikelihoods(policy, measurement, m_state.space(), m_state.states(), logLikelihoods, m_batch);
        // An expression over the scratch, which keeps the log-likelihoods the result views; each
        // weight is written from its own coefficient alone.
        auto const logWeights = logLikelihoods + (m_state.logWeights() - *logTotal);
        // A NaN log-likelihood at any particle makes the evidence NaN.
        Scalar_ const logLikelihood = logSumExp(std::forward<P>(policy), logWeights);
        if (!(logLikelihood < Eigen::NumTraits<Scalar_>::infinity()))
        {
            return std::unexpected{WeightError::NonFinite};
        }
        auto result = ParticleFilterUpdate<Scalar_>{};
        internal::UpdateAccess::logLikelihood(result) = logLikelihood;
        internal::UpdateAccess::viewLogLikelihoods(result, m_logLikelihoods.data(), m_state.size());
        result.accepted = logLikelihood > -Eigen::NumTraits<Scalar_>::infinity();
        if (result.accepted)
        {
            internal::ParticleSetAccess::setNormalizedLogWeights(m_state, logWeights - logLikelihood);
        }
        return result;
    }

    /** One step with the measurement in hand: moves each particle forward by \a dt, any TimeStep,
     * drawing it from a proposal that uses \a measurement, and weights it by the measurement, in one
     * call (decisions.md [particle-steps]).
     *
     * A particle's next state is \f$ x' = f(x) \boxplus F c \f$, for the factor \f$ F F^T = Q \f$
     * that propagate() draws with and the particle's draws \f$ c \f$. A measurement observed with a
     * method, <tt>observe(method, model, z)</tt>, chooses the proposal: the method linearizes the
     * measurement about \f$ f(x) \f$ as it does for a Kalman update, by its Jacobian (Linearized) or
     * by sigma points spread by \f$ F \f$, which gives the %Gaussian of the draws given the
     * observation, and the particle draws \f$ c \f$ from it. Its weight is multiplied by
     * \f$ p(z \mid x') \, \mathcal{N}(c; 0, I) / q(c) \f$, which corrects for the proposal whatever
     * the linearization's error. This is the importance function by local linearization of
     * \ref DoucetGodsill2000 "Doucet, Godsill, and Andrieu (2000)", and with a sigma-point method the
     * proposal of the unscented particle filter of \ref VanDerMerwe2000 "van der Merwe et al. (2000)".
     * For a measurement affine in the state with additive %Gaussian noise, such as a model given its
     * matrix, which carries Linearized without being told (decisions.md [linear-sensors]), it is
     * the optimal importance function: the weight is \f$ p(z \mid x) \f$, whatever the draw. The
     * proposal is over the draws rather than the state, so a singular \f$ Q \f$ needs no special
     * case: a direction the noise does not reach is a zero column of \f$ F \f$. Under
     * methods::secondOrder() or methods::dividedDifference() the proposal is the %Gaussian of the method's
     * moments, which no source proposes; the weight still corrects for it (decisions.md [published-compositions],
     * [second-order-methods], [divided-difference-methods]).
     *
     * A measurement observed without a method, <tt>observe(model, z)</tt>, draws from the process
     * model alone, and the step is propagate() followed by update(), with the same draws.
     *
     * The filter keeps a record of the step, which metropolisMove() reads: each particle's state
     * moved without noise, \f$ f(x) \f$, and its weight's factor. propagate(), update(), and
     * setState() end it. Several measurements at one time are a step with one of them and an update
     * with each of the others, after which no move follows.
     *
     * Each uncertain input among \a inputs is carried with the particle through the update
     * (decisions.md [carried-inputs]), as KalmanFilter::step() carries it: a measurement model that
     * reads it by its tag sees the draw the particle moved by, so one noisy reading that drives the
     * dynamics and enters the measurement is counted once, and process noise correlated with the
     * measurement noise, given as one input over both noises, is the type II dependence of
     * \ref Saha2012 "Saha and Gustafsson (2012)", whose particle filter this is. The state's space
     * must then be a Composite, to which the inputs are appended as blocks, and the particle's draws
     * are those of the process noise and then of each input, as propagate() takes them. Without a
     * method the particle and its inputs are drawn from the process model and the inputs, and its
     * weight is multiplied by \f$ p(z \mid x', u) \f$: their prior proposal (Corollary 3). With one,
     * the proposal is over all of those draws, the step's map from them taken from the process
     * model's Jacobian at the particle and the inputs' means, so the model's function must be one
     * Linearized differentiates; for an affine measurement and a step affine in the noise and the
     * inputs it is their optimal proposal (Corollary 4), and otherwise a linearization of it, for
     * which the weight corrects. A step that carries an input leaves no record for metropolisMove(),
     * and auxiliaryStep() refuses one at compile time.
     *
     * \returns what update() returns: the observation's log-likelihood under the particles and
     * whether it was accepted, or the WeightError of prior weights that define no distribution, or
     * WeightError::NonFinite if the likelihood at some particle is NaN or \f$ +\infty \f$, with the
     * state unchanged. A guided step also returns NumericError::NotPositiveDefinite, with the state
     * unchanged, if at some particle the innovation covariance \f$ S \f$ of the method's
     * linearization or the measurement noise \f$ S_0 \f$ in it is singular: the second makes the
     * proposal's covariance singular, as a measurement with no noise in some direction does. If no
     * particle can explain the observation, the particles move as propagate() moves them, by the
     * same draws, the weights are unchanged, and the measurement is rejected.
     */
    template <internal::WeighsPoints M, std::uniform_random_bit_generator G, typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    step(TimeStep<Scalar_> auto const & dt, M const & measurement, G & rng, Inputs const &... inputs)
    {
        return step(execution::sequential, dt, measurement, rng, inputs...);
    }

    /** step(dt, measurement, rng, inputs...) under \a policy: every particle's draws are taken
     * first, in order, and the particles then move as a for-each, so the result is Sequential's
     * (see \ref Execution).
     */
    template <ExecutionPolicy P, internal::WeighsPoints M, std::uniform_random_bit_generator G, typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    step(P && policy, TimeStep<Scalar_> auto const & dt, M const & measurement, G & rng, Inputs const &... inputs)
    {
        return stepOver(std::forward<P>(policy), false, dt, measurement, rng, inputs...);
    }

    /** One step of the fixed-step model with the measurement in hand, as
     * step(dt, measurement, rng, inputs...) takes one, with the model's cached factor of \f$ Q \f$.
     */
    template <internal::WeighsPoints M, std::uniform_random_bit_generator G, typename... Inputs>
        requires isFixedStep<Model_>
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    step(M const & measurement, G & rng, Inputs const &... inputs)
    {
        return step(execution::sequential, measurement, rng, inputs...);
    }

    /** step(measurement, rng, inputs...) with a fixed-step model, under \a policy. */
    template <ExecutionPolicy P, internal::WeighsPoints M, std::uniform_random_bit_generator G, typename... Inputs>
        requires isFixedStep<Model_>
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    step(P && policy, M const & measurement, G & rng, Inputs const &... inputs)
    {
        return stepFixed(std::forward<P>(policy), false, measurement, rng, inputs...);
    }

    /** One step of the auxiliary particle filter of \ref Pitt1999 "Pitt and Shephard (1999)":
     * step(), with each particle's weight first multiplied by how well it is about to explain
     * \a measurement, and the filter's upkeep run, before the particles move
     * (decisions.md [particle-steps]).
     *
     * The first stage multiplies each weight by the particle's look-ahead likelihood: the
     * likelihood of the observation at \f$ f(x) \f$, the particle moved without noise, or, for a
     * measurement observed with a method, the %Gaussian likelihood of the innovation that the
     * method's linearization about \f$ f(x) \f$ gives. maintain() then runs the upkeep the filter
     * holds, which is where the caller's resampling takes place: <tt>upkeep::resample(rng)</tt> at
     * every step, as the source resamples, or under a trigger such as whenEss(). The particles then
     * move as in step(), and each weight is divided by the look-ahead likelihood of the state it
     * moved from. The filter resamples nowhere else, and not at all without an upkeep that does.
     * Look-ahead likelihoods that are all zero leave the first stage out.
     *
     * \returns as step() does, with the log-likelihood the sum of the two stages' logarithms; a
     * failure in the second stage leaves the particles as the first stage and the upkeep left them
     */
    template <internal::WeighsPoints M, std::uniform_random_bit_generator G, typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    auxiliaryStep(TimeStep<Scalar_> auto const & dt, M const & measurement, G & rng, Inputs const &... inputs)
    {
        return auxiliaryStep(execution::sequential, dt, measurement, rng, inputs...);
    }

    /** auxiliaryStep(dt, measurement, rng, inputs...) under \a policy, as step() runs under one. */
    template <ExecutionPolicy P, internal::WeighsPoints M, std::uniform_random_bit_generator G, typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    auxiliaryStep(
        P && policy,
        TimeStep<Scalar_> auto const & dt,
        M const & measurement,
        G & rng,
        Inputs const &... inputs
    )
    {
        rejectCarriedInputs<Inputs...>();
        return stepOver(std::forward<P>(policy), true, dt, measurement, rng, inputs...);
    }

    /** One auxiliary step of the fixed-step model, as auxiliaryStep(dt, measurement, rng, inputs...)
     * takes one, with the model's cached factor of \f$ Q \f$.
     */
    template <internal::WeighsPoints M, std::uniform_random_bit_generator G, typename... Inputs>
        requires isFixedStep<Model_>
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    auxiliaryStep(M const & measurement, G & rng, Inputs const &... inputs)
    {
        return auxiliaryStep(execution::sequential, measurement, rng, inputs...);
    }

    /** auxiliaryStep(measurement, rng, inputs...) with a fixed-step model, under \a policy. */
    template <ExecutionPolicy P, internal::WeighsPoints M, std::uniform_random_bit_generator G, typename... Inputs>
        requires isFixedStep<Model_>
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    auxiliaryStep(P && policy, M const & measurement, G & rng, Inputs const &... inputs)
    {
        rejectCarriedInputs<Inputs...>();
        return stepFixed(std::forward<P>(policy), true, measurement, rng, inputs...);
    }

    /** Moves each particle by one Metropolis-Hastings step that leaves the posterior as it is: the
     * move of the resample-move algorithm of \ref Gilks2001 "Gilks and Berzuini (2001)", which,
     * after a resampling has left copies of one particle, makes the copies that move distinct again
     * without inflating the set's spread, as roughening inflates it (decisions.md [particle-steps]).
     *
     * It follows the step() or auxiliaryStep() that brought the particles to the present time, and
     * is given the same \a measurement; the filter's record of that step holds the rest. Between
     * the two the particles may be resampled once, as the filter's upkeep or the caller's does, and
     * not otherwise changed. Each particle proposes a new state from its state moved without noise,
     * \f$ f(x) \f$, by the proposal the step drew from, and takes it with probability
     * \f$ \min(1, w' / w) \f$, the ratio of the proposed state's weight factor
     * \f$ p(z \mid x') \, \mathcal{N}(c'; 0, I) / q(c') \f$ to the present state's: an independence
     * sampler (\ref Tierney1994 "Tierney (1994)") whose target is the density of the particle's
     * state given the state it moved from and the observation. The weights are unchanged. It may be
     * called again for another sweep.
     *
     * \returns the number of particles that moved
     */
    template <internal::WeighsPoints M, std::uniform_random_bit_generator G>
    [[nodiscard]] Eigen::Index
    metropolisMove(M const & measurement, G & rng)
    {
        return metropolisMove(execution::sequential, measurement, rng);
    }

    /** metropolisMove(measurement, rng) under \a policy: every particle's draws are taken first, in
     * order, and the proposals are then made as a for-each, so the result is Sequential's (see
     * \ref Execution).
     */
    template <ExecutionPolicy P, internal::WeighsPoints M, std::uniform_random_bit_generator G>
    [[nodiscard]] Eigen::Index
    metropolisMove(P && policy, M const & measurement, G & rng)
    {
        using Vector = ValueVector<Space_, Scalar_>;
        using Difference = DifferenceVector<Space_, Scalar_>;
        using States = Eigen::Matrix<Scalar_, Eigen::Dynamic, Eigen::Dynamic>;
        using Weights = typename StateType::WeightArrayType;
        constexpr bool Guided = M::HasMethod;
        EMRYS_FILTER_ASSERT(m_recorded && "a Metropolis move follows the step() or auxiliaryStep() of its measurement");
        EMRYS_FILTER_ASSERT(
            m_recordedGuided == Guided && "a Metropolis move is given the measurement of the step it follows"
        );
        auto const & space = m_state.space();
        auto const sensor = internal::resolveMeasurement<Scalar_>(measurement, space);
        Eigen::Index const count = m_state.size();
        Eigen::Index const rows = valueDimension(space);
        Eigen::Index const noiseRows = differenceDimension(space);
        followResampling();
        // A particle's normals, then the uniform it accepts by.
        m_draws.resize(std::size_t((noiseRows + 1) * count));
        auto draws = Eigen::Map<States>{m_draws.data(), noiseRows + 1, count};
        auto normal = std::normal_distribution<Scalar_>{};
        auto uniform = std::uniform_real_distribution<Scalar_>{};
        for (Eigen::Index j = 0; j < count; ++j)
        {
            internal::fillStandardNormal(draws.col(j).head(noiseRows), rng, normal);
            draws(noiseRows, j) = uniform(rng);
        }
        m_proposals.resize(std::size_t(rows * count));
        m_ratios.resize(std::size_t(count));
        m_logLikelihoods.resize(std::size_t(count));
        auto const centers = Eigen::Map<States const>{m_centers.data(), rows, count};
        auto proposals = Eigen::Map<States>{m_proposals.data(), rows, count};
        auto ratios = Eigen::Map<Weights>{m_ratios.data(), count};
        internal::forEachIndex(policy, count, [&](Eigen::Index j) {
            Vector const center = centers.col(j);
            Difference const normals = draws.col(j).head(noiseRows);
            auto const drawn = proposeDraws<Guided>(space, sensor, center, m_noiseFactor, normals);
            if (!drawn)
            {
                // Not reached: the step that wrote the record proposed from the same centers and
                // factor. The particle stays.
                proposals.col(j) = center;
                ratios(j) = -Eigen::NumTraits<Scalar_>::infinity();
                return;
            }
            Vector next = Emrys::plus(space, center, Difference{internal::multiply(m_noiseFactor, drawn->draws)});
            Emrys::normalizeValues(space, next);
            proposals.col(j) = next;
            ratios(j) = drawn->logRatio;
        });
        auto candidates = Eigen::Map<Weights>{m_logLikelihoods.data(), count};
        internal::fillLogLikelihoods(
            std::forward<P>(policy),
            measurement,
            space,
            Eigen::Map<States const>{m_proposals.data(), rows, count},
            candidates,
            m_batch
        );
        candidates += ratios;
        auto increments = Eigen::Map<Weights>{m_increments.data(), count};
        Eigen::Index moves = 0;
        for (Eigen::Index j = 0; j < count; ++j)
        {
            if (Eigen::numext::log(draws(noiseRows, j)) < candidates(j) - increments(j))
            {
                m_state.setState(j, proposals.col(j));
                increments(j) = candidates(j);
                ++moves;
            }
        }
        m_recordedChanges = internal::ParticleSetAccess::changes(m_state);
        return moves;
    }

private:

    using ScalarAllocator = internal::ReBound<Allocator_, Scalar_>;  ///< allocates the scratch

    /** A particle's draws from a proposal, over the differences of \a S, the state's space or the space a step
     * carries its inputs in: the draws, and what the weight needs of them.
     */
    template <typename S>
    struct ProposedDrawsOver
    {
        DifferenceVector<S, Scalar_> draws;  ///< \f$ c \f$, which the noise's factor carries to the state
        Scalar_ logRatio = 0;                ///< \f$ \log \mathcal{N}(c; 0, I) - \log q(c) \f$
        Scalar_ logLookAhead = 0;            ///< the innovation's %Gaussian log-likelihood; zero without a method
    };

    using ProposedDraws = ProposedDrawsOver<Space_>;  ///< a particle's draws over the state's differences

    /** \returns the linearization of the measurement \a sensor, resolved against \a space, the state's
     * space or the space a step carries its inputs in, about \a center by its method, as a Kalman update
     * takes it: by the Jacobian at \a center for Linearized, and otherwise over the spread of \a factor, a
     * factor of the draws' covariance in \a space, about \a center at the blocks the measurement reads: by
     * sigma points, or by SecondOrder's expansion with its \f$ \Omega \f$ added to \f$ S_0 \f$
     */
    template <typename S, typename Sensor, typename Factor>
    [[nodiscard]] static auto
    linearizeAbout(
        S const & space,
        Sensor const & sensor,
        ValueVector<S, Scalar_> const & center,
        Factor const & factor
    )
    {
        using Method = std::remove_cvref_t<decltype(sensor.method())>;
        if constexpr (internal::isLinearMethod<Method>)
        {
            return internal::linearizeMeasurementAtPoint<Scalar_>(space, center, sensor);
        }
        else
        {
            auto const & reads = sensor.reads();
            return internal::linearizeMeasurementAtRoot<Scalar_>(
                space,
                reads,
                internal::readRootOf(reads, center, factor),
                sensor
            );
        }
    }

    /** \returns a particle's draws \f$ c \f$ from its proposal, made from the standard normals
     * \a normals, for the particle moved without noise to \a center in \a space and the factor \a factor
     * that carries the draws to it, \f$ F F^T = Q \f$ for the process noise alone. A step that carries
     * inputs passes the space with them appended, its center, and the factor of its draws of the noise
     * and of the inputs (stepCarried()).
     *
     * When \a Guided, the measurement \a sensor has a method, and the proposal is the %Gaussian the
     * draws have given the observation under the method's linearization
     * \f$ z \approx \hat z + H F c + e \f$, \f$ e \sim \mathcal{N}(0, S_0) \f$: with
     * \f$ G = H F \f$ and \f$ S = G G^T + S_0 = L L^T \f$,
     * \f[ q(c) = \mathcal{N}(G^T S^{-1} r, \; I - G^T S^{-1} G), \f]
     * whose covariance is positive definite whatever the rank of \f$ Q \f$ when \f$ S_0 \f$ is, and
     * the look-ahead likelihood is \f$ \mathcal{N}(r; 0, S) \f$. Both come from the array form of
     * the Kalman update of the draws' prior (\ref Kaminski1971 "Kaminski, Bryson, and Schmidt
     * (1971)"), so that a measurement far more precise than the process noise, whose proposal's
     * covariance is nearly singular, keeps its precision. Otherwise the proposal is the prior of the
     * draws, and \f$ c \f$ is \a normals.
     *
     * \returns the draws, or NumericError::NotPositiveDefinite if \f$ S \f$ or \f$ S_0 \f$ is
     * singular, the second of which makes the proposal's covariance singular
     */
    template <bool Guided, typename S, typename Sensor, typename Factor>
    [[nodiscard]] static std::expected<ProposedDrawsOver<S>, NumericError>
    proposeDraws(
        [[maybe_unused]] S const & space,
        [[maybe_unused]] Sensor const & sensor,
        [[maybe_unused]] ValueVector<S, Scalar_> const & center,
        [[maybe_unused]] Factor const & factor,
        DifferenceVector<S, Scalar_> const & normals
    )
    {
        auto result = ProposedDrawsOver<S>{};
        if constexpr (!Guided)
        {
            result.draws = normals;
        }
        else
        {
            using Method = std::remove_cvref_t<decltype(sensor.method())>;
            static_assert(
                internal::isLinearMethod<Method> || internal::isSecondOrderMethod<Method>
                    || internal::isDividedDifference<Method> || internal::isSigmaPointMethod<Method>,
                "a particle filter's step() proposes by a measurement's method that linearizes once, Linearized, "
                "SecondOrder, DividedDifference, or a sigma-point method; observe the measurement without a method to "
                "draw from the "
                "process model alone"
            );
            static_assert(
                !Sensor::HasAdditiveNoise || !Sensor::MixtureNoise,
                "a particle filter's step() proposes by a measurement with noise of one component; observe a "
                "measurement with mixture noise without a method, and the step draws from the process model alone"
            );
            using Matrix = typename Moments<S, Scalar_>::MatrixType;
            auto const linearization = linearizeAbout(space, sensor, center, factor);
            using Linearization = std::remove_cvref_t<decltype(linearization)>;
            using Jacobian = typename Linearization::JacobianMatrix;
            using Innovation = typename Linearization::NoiseMatrix;
            using Residual = typename Linearization::InnovationVector;
            constexpr int M = Jacobian::RowsAtCompileTime;
            constexpr int N = Jacobian::ColsAtCompileTime;
            constexpr int MMax = Jacobian::MaxRowsAtCompileTime;
            constexpr int NMax = Jacobian::MaxColsAtCompileTime;
            using StateColumns =
                internal::MatrixOf<Scalar_, internal::sizeSum<M, N>, N, internal::sizeSum<MMax, NMax>, NMax>;
            using NoiseColumns =
                internal::MatrixOf<Scalar_, internal::sizeSum<M, N>, M, internal::sizeSum<MMax, NMax>, MMax>;
            using Gain = internal::MatrixOf<Scalar_, N, M, NMax, MMax>;
            Eigen::Index const n = normals.size();
            Eigen::Index const m = linearization.residual.size();
            // The array form of the update of the draws' prior, whose root is I, by the
            // observation z = z^ + G c + e: W = [S_0^{1/2}, G; 0, I], with G = H F, whose
            // reflections leave the innovation's factor L, the gain's factor below it, and a root
            // of the proposal's covariance I - G^T S^{-1} G, without forming it.
            Innovation const noiseRoot = internal::lowerNoiseRoot(linearization.noise);
            StateColumns columns(m + n, n);
            columns.topRows(m).noalias() = internal::multiply(linearization.jacobian, factor);
            columns.bottomRows(n).setIdentity();
            NoiseColumns lower(m + n, m);
            lower.topRows(m) = noiseRoot;
            lower.bottomRows(n).setZero();
            internal::reflectNoiseColumns(columns, lower);
            auto const innovationLower = internal::blockOf<M, M>(lower, 0, 0, m, m);
            // A zero in L makes S singular, and a zero in S_0^{1/2} makes the proposal's covariance
            // singular, since its determinant is det S_0 / det S.
            if ((innovationLower.diagonal().array() == Scalar_(0)).any()
                || (noiseRoot.diagonal().array() == Scalar_(0)).any())
            {
                return std::unexpected{NumericError::NotPositiveDefinite};
            }
            Residual residual = linearization.residual;
            internal::solveInPlace(innovationLower.template triangularView<Eigen::Lower>(), residual);
            Gain const gain = internal::blockOf<N, M>(lower, m, 0, n, m);
            Matrix const root = internal::blockOf<N, N>(columns, m, 0, n, n);
            result.draws.noalias() = internal::multiply(gain, residual);
            result.draws.noalias() += internal::multiply(root, normals);
            Scalar_ const logInnovationRoot = innovationLower.diagonal().array().log().sum();
            Scalar_ const logNoiseRoot = noiseRoot.diagonal().array().abs().log().sum();
            // log |det root| = log det S_0^{1/2} - log det L.
            result.logRatio =
                Scalar_(0.5) * (normals.squaredNorm() - result.draws.squaredNorm()) + logNoiseRoot - logInnovationRoot;
            result.logLookAhead = -Scalar_(0.5) * residual.squaredNorm() - logInnovationRoot
                                - Scalar_(0.5) * Scalar_(m) * log2Pi<Scalar_>();
        }
        return result;
    }

    /** Refuses an uncertain input to an auxiliary step, whose look-ahead has no draw of it. */
    template <typename... Inputs>
    static constexpr void
    rejectCarriedInputs()
    {
        static_assert(
            internal::carriedInputCount<Inputs...> == 0,
            "auxiliaryStep() of a particle filter takes a model's sure inputs, sure<Tag>(value); step() carries an "
            "uncertain one through the measurement"
        );
    }

    /** Moves each particle forward by \a step through \a resolved, a model whose draw depends on the particle's state
     * (DrawsFromState): a continuous-time model by the Euler-Maruyama method, or a discretized() one with the noise
     * integrated from the particle (decisions.md [time-derivative-models]). The draws are taken first, particle by
     * particle as the sequential propagation takes them, so the result is Sequential's (see \ref Execution).
     */
    template <typename P, typename G, typename R>
    void
    propagateFromState(P && policy, G & rng, R const & resolved, Scalar_ step)
    {
        m_recorded = false;
        Eigen::Index const count = m_state.size();
        EMRYS_FILTER_ASSERT(count > 0 && "the particle set must have a particle");
        Eigen::Index const rows = resolved.drawRows(step);
        auto normal = std::normal_distribution<Scalar_>{};
        Eigen::Matrix<Scalar_, Eigen::Dynamic, Eigen::Dynamic> draws(rows, count);
        for (Eigen::Index j = 0; j < count; ++j)
        {
            internal::fillStandardNormal(draws.col(j), rng, normal);
        }
        internal::forEachIndex(policy, count, [&](Eigen::Index i) {
            m_state.setState(i, resolved.sampleWithNormals(std::as_const(m_state).state(i), step, draws.col(i)));
        });
    }

    /** The body of step() and, with \a lookAhead, of auxiliaryStep(), over \a dt. */
    template <typename P, typename M, typename G, typename... Inputs>
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    stepOver(
        P && policy,
        [[maybe_unused]] bool lookAhead,
        TimeStep<Scalar_> auto const & dt,
        M const & measurement,
        G & rng,
        Inputs const &... inputs
    )
    {
        Scalar_ const step = internal::toScalarTime<Scalar_>(dt);
        if constexpr (internal::carriedInputCount<Inputs...> > 0)
        {
            return stepCarrying(std::forward<P>(policy), m_model, step, NoFactor{}, measurement, rng, inputs...);
        }
        else
        {
            return stepOverSure(std::forward<P>(policy), lookAhead, step, measurement, rng, inputs...);
        }
    }

    /** stepOver() with no input to carry, over the step \a step. */
    template <typename P, typename M, typename G, typename... Inputs>
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    stepOverSure(P && policy, bool lookAhead, Scalar_ step, M const & measurement, G & rng, Inputs const &... inputs)
    {
        auto const call = internal::modelWith(std::cref(m_model), inputs...);
        auto const process = internal::resolveProcess(call, m_state.space());
        static_assert(
            !std::remove_cvref_t<decltype(process)>::DrawsFromState,
            "step() and auxiliaryStep() propose from the step's value and one factor of its noise for every particle; "
            "a model given returnsTimeDerivative(), or discretized(), draws from each particle's state: give it to "
            "propagate(dt, rng) and then update()"
        );
        return stepBy(
            std::forward<P>(policy),
            lookAhead,
            process,
            step,
            internal::defaultRoot(internal::particleNoise(process.template noise<Scalar_>(step))),
            measurement,
            rng
        );
    }

    /** The body of step() and, with \a lookAhead, of auxiliaryStep(), with a fixed-step model. */
    template <typename P, typename M, typename G, typename... Inputs>
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    stepFixed(P && policy, [[maybe_unused]] bool lookAhead, M const & measurement, G & rng, Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        static_assert(
            Model_::HoldsNoiseRoot,
            "a particle filter's fixed-step model keeps the factor of its noise: give the filter fixedStep(model, dt), "
            "or name its model with StepCaches::NoiseRoot"
        );
        if constexpr (Model_::HoldsNoiseRoot && internal::carriedInputCount<Inputs...> > 0)
        {
            return stepCarrying(
                std::forward<P>(policy),
                m_model.model(),
                m_model.timeStep(),
                internal::denseOf(internal::particleNoise(m_model.noiseRoot())),
                measurement,
                rng,
                inputs...
            );
        }
        else if constexpr (Model_::HoldsNoiseRoot)
        {
            auto const call = internal::modelWith(std::cref(m_model.model()), inputs...);
            auto const process = internal::resolveProcess(call, m_state.space());
            return stepBy(
                std::forward<P>(policy),
                lookAhead,
                process,
                m_model.timeStep(),
                internal::denseOf(internal::particleNoise(m_model.noiseRoot())),
                measurement,
                rng
            );
        }
        else
        {
            return std::unexpected{WeightError::NonFinite};
        }
    }

    /** Where stepCarrying() takes the factor of the process noise from the carrying model's noise over its step,
     * which a fixed-step model holds instead.
     */
    struct NoFactor
    {};

    /** The body of a step() that carries the uncertain inputs among \a inputs (decisions.md [carried-inputs]): the
     * state's blocks and the inputs' spaces form one Composite, the space the step carries the inputs in, and
     * \a model, borrowed beside a Constant for each input, moves it over \a step. \a factor is the factor of the
     * process noise over the state's differences, or NoFactor for the factor of the carrying model's noise there.
     */
    template <
        typename P,
        typename Model,
        typename TimeScalar,
        typename Factor,
        typename M,
        typename G,
        typename... Inputs>
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    stepCarrying(
        P && policy,
        Model const & model,
        TimeScalar step,
        Factor const & factor,
        M const & measurement,
        G & rng,
        Inputs const &... inputs
    )
    {
        static_assert(
            internal::IsComposite<Space_>,
            "step() of a particle filter carries an uncertain input with the state by appending it to the state's "
            "blocks, which needs a Composite state space"
        );
        // Past the refusal, nothing more is compiled, so its message is the only error.
        if constexpr (internal::IsComposite<Space_>)
        {
            auto const & space = m_state.space();
            return std::apply(
                [&](auto const &... carried) {
                    auto const carrying = internal::carriedAfter(space, carried...);
                    // The model is borrowed for the step, not copied, beside a Constant for each input, which this
                    // scope holds.
                    auto const constants = internal::carriedConstants(carried...);
                    auto const carryingModel = std::apply(
                        [&](auto const &... constant) {
                            return internal::borrowedBlockwise(model, constant...);
                        },
                        constants
                    );
                    auto const call = std::apply(
                        [&](auto const &... sure) {
                            return internal::modelWith(std::cref(carryingModel), sure...);
                        },
                        internal::inputsWhere<false>(inputs...)
                    );
                    auto const process = internal::resolveProcess(call, carrying);
                    static_assert(
                        !std::remove_cvref_t<decltype(process)>::DrawsFromState,
                        "step() and auxiliaryStep() propose from the step's value and one factor of its noise for "
                        "every particle; a model given returnsTimeDerivative(), or discretized(), draws from each "
                        "particle's state: give it to propagate(dt, rng) and then update()"
                    );
                    auto const stateFactor = [&] {
                        if constexpr (std::is_same_v<Factor, NoFactor>)
                        {
                            // The carrying model's noise is the model's on the state's blocks and zero on the
                            // inputs, which a Constant holds without noise.
                            using Matrix = typename Moments<Space_, Scalar_>::MatrixType;
                            Eigen::Index const n = differenceDimension(space);
                            Matrix const noise =
                                internal::denseOf(internal::particleNoise(process.template noise<Scalar_>(step)))
                                    .topLeftCorner(n, n);
                            return internal::defaultRoot(noise);
                        }
                        else
                        {
                            return factor;
                        }
                    }();
                    return stepCarried(
                        std::forward<P>(policy),
                        carrying,
                        process,
                        step,
                        stateFactor,
                        measurement,
                        rng,
                        carried...
                    );
                },
                internal::inputsWhere<true>(inputs...)
            );
        }
        else
        {
            return std::unexpected{WeightError::NonFinite};
        }
    }

    /** One step that carries the uncertain inputs \a carried, Saha and Gustafsson's (2012) for process noise
     * correlated with the measurement's, \f$ \mathrm{E}[w_{k-1} v_k^T] \ne 0 \f$, their type II dependence: each
     * particle's draws are those of the process noise, \f$ c \f$, through the factor \a factor of it, and those of
     * each input, \f$ u = \mu \boxplus L z_u \f$ with \f$ L L^T \f$ its covariance, in that order, as propagate()
     * draws them. The particle and the inputs drawn move by \a process, the resolved model over \a carrying that
     * holds each input constant over \a step, to \f$ (f(x, u) \boxplus F c, u) \f$, and its weight is multiplied by
     * \f$ p(z \mid x', u) \, \mathcal{N}(d; 0, I) / q(d) \f$ for its draws \f$ d = (c, z_u) \f$, which the
     * measurement, resolved over \a carrying, gives whatever it reads of the inputs. Without a method the proposal
     * is the prior of the draws, and the weight the likelihood: the prior proposal of their Corollary 3. With one,
     * the proposal is proposeDraws()'s, over the draws, with the step's map from the draws to the carrying space
     * taken from the process model's Jacobian at the particle and the inputs' means, \f$ J \f$, as
     * \f$ \Phi = [\,(F; 0),\; J_u L\,] \f$: for an affine measurement and a step affine in the noise and the
     * inputs, the optimal proposal of their Corollary 4, and otherwise its linearization, for which the weight
     * corrects. The step leaves no record for metropolisMove().
     */
    template <
        typename P,
        typename Carrying,
        typename Process,
        typename TimeScalar,
        typename Factor,
        typename M,
        typename G,
        typename... Carried>
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    stepCarried(
        P && policy,
        Carrying const & carrying,
        Process const & process,
        TimeScalar step,
        Factor const & factor,
        M const & measurement,
        G & rng,
        Carried const &... carried
    )
    {
        using Vector = ValueVector<Space_, Scalar_>;
        using Difference = DifferenceVector<Space_, Scalar_>;
        using CarryingVector = ValueVector<Carrying, Scalar_>;
        using CarryingDifference = DifferenceVector<Carrying, Scalar_>;
        using CarryingMatrix = typename Moments<Carrying, Scalar_>::MatrixType;
        using States = Eigen::Matrix<Scalar_, Eigen::Dynamic, Eigen::Dynamic>;
        using Weights = typename StateType::WeightArrayType;
        constexpr bool Guided = M::HasMethod;
        constexpr int NoiseRows = internal::rowsAtCompileTime<true, Space_>;
        Scalar_ const infinity = Eigen::NumTraits<Scalar_>::infinity();
        m_recorded = false;
        auto const & space = m_state.space();
        auto const sensor = internal::resolveMeasurement<Scalar_>(measurement, carrying);
        Eigen::Index const rows = valueDimension(space);
        Eigen::Index const noiseRows = differenceDimension(space);
        Eigen::Index const carryingRows = valueDimension(carrying);
        Eigen::Index const carryingDifferences = differenceDimension(carrying);
        // Initialized in order, each input taking its rows of a particle's draws after those before it, which are
        // its rows of the carrying space's differences too.
        [[maybe_unused]] Eigen::Index row = noiseRows;
        auto const drawn = std::tuple{internal::DrawnInput<Carried>{carried, row}...};
        EMRYS_FILTER_ASSERT(row == carryingDifferences);
        auto const total = m_state.logTotalWeight(policy);
        if (!total)
        {
            return std::unexpected{total.error()};
        }
        Eigen::Index const count = m_state.size();
        m_draws.resize(std::size_t(carryingDifferences * count));
        auto draws = Eigen::Map<States>{m_draws.data(), carryingDifferences, count};
        auto normal = std::normal_distribution<Scalar_>{};
        for (Eigen::Index j = 0; j < count; ++j)
        {
            auto column = draws.col(j);
            internal::fillStandardNormal(internal::middleRowsOf<NoiseRows>(column, 0, noiseRows), rng, normal);
            std::apply(
                [&](auto const &... inputDraws) {
                    (inputDraws.fill(column, rng, normal), ...);
                },
                drawn
            );
        }
        // Particle j with its inputs at the draws d: the carrying space's value before the step.
        auto const startOf = [&](Eigen::Index j, CarryingDifference const & d) {
            auto start = internal::uninitialized<CarryingVector>();
            start.resize(carryingRows);
            start.head(rows) = std::as_const(m_state).state(j);
            Eigen::Index value = rows;
            std::apply(
                [&](auto const &... inputDraws) {
                    ((start.segment(value, inputDraws.input.valueDimension()) = inputDraws.at(d),
                      value += inputDraws.input.valueDimension()),
                     ...);
                },
                drawn
            );
            return start;
        };
        // Particle j moved by its draws d: the step from its start, and the process noise on the state's blocks.
        auto const movedBy = [&](Eigen::Index j, CarryingDifference const & d) {
            CarryingVector next{process.propagateValue(startOf(j, d), step)};
            Vector state = next.head(rows);
            Difference const c = internal::middleRowsOf<NoiseRows>(d, 0, noiseRows);
            state = Emrys::plus(space, state, Difference{internal::multiply(factor, c)});
            Emrys::normalizeValues(space, state);
            next.head(rows) = state;
            return next;
        };
        m_proposals.resize(std::size_t(carryingRows * count));
        m_increments.resize(std::size_t(count));
        m_ratios.resize(std::size_t(count));
        m_logLikelihoods.resize(std::size_t(count));
        auto proposals = Eigen::Map<States>{m_proposals.data(), carryingRows, count};
        auto increments = Eigen::Map<Weights>{m_increments.data(), count};
        auto ratios = Eigen::Map<Weights>{m_ratios.data(), count};
        auto failed = std::atomic_flag{};
        internal::forEachIndex(policy, count, [&](Eigen::Index j) {
            CarryingDifference const normals = draws.col(j);
            if constexpr (Guided)
            {
                // The step's map from the draws to the carrying space, linearized at the inputs' means.
                CarryingDifference const zero = CarryingDifference::Zero(carryingDifferences);
                CarryingVector const start = startOf(j, zero);
                auto const f = internal::ProcessStep{process, step};
                using Point = internal::PointInput<Carrying, Scalar_>;
                using Problem = internal::Transform<decltype(f) const, Carrying, Point>;
                auto const point = Point{carrying, start};
                auto const linearized = internal::linearizeAt(methods::linearized(), Problem{f, carrying, point});
                CarryingVector center = linearized.mean;
                Emrys::normalizeValues(carrying, center);
                CarryingMatrix map = CarryingMatrix::Zero(carryingDifferences, carryingDifferences);
                map.topLeftCorner(noiseRows, noiseRows) = factor;
                std::apply(
                    [&](auto const &... inputDraws) {
                        ((map.middleCols(inputDraws.firstRow, inputDraws.input.differenceDimension()).noalias() =
                              linearized.jacobian
                                  .middleCols(inputDraws.firstRow, inputDraws.input.differenceDimension())
                              * inputDraws.factor),
                         ...);
                    },
                    drawn
                );
                auto const proposed = proposeDraws<true>(carrying, sensor, center, map, normals);
                if (!proposed)
                {
                    failed.test_and_set();
                    return;
                }
                proposals.col(j) = movedBy(j, proposed->draws);
                ratios(j) = proposed->logRatio;
            }
            else
            {
                proposals.col(j) = movedBy(j, normals);
                ratios(j) = 0;
            }
        });
        if (failed.test())
        {
            return std::unexpected{NumericError::NotPositiveDefinite};
        }
        auto logLikelihoods = Eigen::Map<Weights>{m_logLikelihoods.data(), count};
        internal::fillLogLikelihoods(
            policy,
            measurement,
            carrying,
            Eigen::Map<States const>{m_proposals.data(), carryingRows, count},
            logLikelihoods,
            m_batch
        );
        increments = logLikelihoods + ratios;
        // An expression over the scratch, which keeps the log-likelihoods the result views; each
        // weight is written from its own coefficient alone.
        auto const logWeights = increments + m_state.logWeights() - *total;
        // A NaN log-likelihood at any particle makes the evidence NaN.
        Scalar_ const logLikelihood = logSumExp(policy, logWeights);
        if (!(logLikelihood < infinity))
        {
            return std::unexpected{WeightError::NonFinite};
        }
        auto result = ParticleFilterUpdate<Scalar_>{};
        internal::UpdateAccess::logLikelihood(result) = logLikelihood;
        internal::UpdateAccess::viewLogLikelihoods(result, m_logLikelihoods.data(), count);
        result.accepted = logLikelihood > -infinity;
        if (result.accepted)
        {
            m_state.forEach(std::forward<P>(policy), [&](auto & particle) {
                particle.setState(proposals.col(particle.index()).head(rows));
            });
            internal::ParticleSetAccess::setNormalizedLogWeights(m_state, logWeights - logLikelihood);
        }
        else
        {
            // No particle explains the observation: the particles move by their draws from the process model and
            // the inputs.
            if constexpr (Guided)
            {
                internal::forEachIndex(policy, count, [&](Eigen::Index j) {
                    proposals.col(j) = movedBy(j, CarryingDifference{draws.col(j)});
                });
            }
            m_state.forEach(std::forward<P>(policy), [&](auto & particle) {
                particle.setState(proposals.col(particle.index()).head(rows));
            });
        }
        return result;
    }

    /** The body of every step(): with \a lookAhead the auxiliary step's first stage, multiplying
     * each weight by the particle's look-ahead likelihood and running the held upkeep; then every
     * particle's standard normals, drawn in order, as propagate() draws them; each particle's
     * proposal, its state moved by \a process over \a step with the factor \a factor of the
     * process noise, and its weight's factor, into scratch; and only then, when the weights are
     * finite, the particles moved and the record that metropolisMove() reads written.
     */
    template <typename P, typename Process, typename TimeScalar, typename Factor, typename M, typename G>
    [[nodiscard]] std::expected<ParticleFilterUpdate<Scalar_>, WeightError>
    stepBy(
        P && policy,
        bool lookAhead,
        Process const & process,
        TimeScalar step,
        Factor const & factor,
        M const & measurement,
        G & rng
    )
    {
        using Vector = ValueVector<Space_, Scalar_>;
        using Difference = DifferenceVector<Space_, Scalar_>;
        using States = Eigen::Matrix<Scalar_, Eigen::Dynamic, Eigen::Dynamic>;
        using Weights = typename StateType::WeightArrayType;
        constexpr bool Guided = M::HasMethod;
        Scalar_ const infinity = Eigen::NumTraits<Scalar_>::infinity();
        m_recorded = false;
        auto const & space = m_state.space();
        auto const sensor = internal::resolveMeasurement<Scalar_>(measurement, space);
        Eigen::Index const rows = valueDimension(space);
        Eigen::Index const noiseRows = differenceDimension(space);
        // The state moved without noise, normalized: the center of a particle's proposal.
        auto const centerOf = [&](Eigen::Index i) {
            Vector center{process.propagateValue(std::as_const(m_state).state(i), step)};
            Emrys::normalizeValues(space, center);
            return center;
        };
        Scalar_ logFirstStage = 0;
        bool divided = false;
        if (lookAhead)
        {
            auto const initialTotal = m_state.logTotalWeight(policy);
            if (!initialTotal)
            {
                return std::unexpected{initialTotal.error()};
            }
            Eigen::Index const count = m_state.size();
            m_lookAheads.resize(std::size_t(count));
            m_logLikelihoods.resize(std::size_t(count));
            m_centers.resize(std::size_t(rows * count));
            auto lookAheads = Eigen::Map<Weights>{m_lookAheads.data(), count};
            auto centers = Eigen::Map<States>{m_centers.data(), rows, count};
            Difference const zero = Difference::Zero(noiseRows);
            auto failed = std::atomic_flag{};
            internal::forEachIndex(policy, count, [&](Eigen::Index i) {
                Vector const center = centerOf(i);
                if constexpr (Guided)
                {
                    auto const drawn = proposeDraws<true>(space, sensor, center, factor, zero);
                    if (!drawn)
                    {
                        failed.test_and_set();
                        return;
                    }
                    lookAheads(i) = drawn->logLookAhead;
                }
                else
                {
                    centers.col(i) = center;
                }
            });
            if (failed.test())
            {
                return std::unexpected{NumericError::NotPositiveDefinite};
            }
            if constexpr (!Guided)
            {
                internal::fillLogLikelihoods(
                    policy,
                    measurement,
                    space,
                    Eigen::Map<States const>{m_centers.data(), rows, count},
                    lookAheads,
                    m_batch
                );
            }
            auto first = Eigen::Map<Weights>{m_logLikelihoods.data(), count};
            first = lookAheads + m_state.logWeights() - *initialTotal;
            Scalar_ const logSum = logSumExp(policy, first);
            if (!(logSum < infinity))
            {
                return std::unexpected{WeightError::NonFinite};
            }
            if (logSum > -infinity)
            {
                internal::ParticleSetAccess::setNormalizedLogWeights(m_state, first - logSum);
                logFirstStage = logSum;
                divided = true;
                if constexpr (requires { this->maintain(); })
                {
                    [[maybe_unused]] auto const maintained = this->maintain();
                }
            }
        }
        auto const total = m_state.logTotalWeight(policy);
        if (!total)
        {
            return std::unexpected{total.error()};
        }
        Eigen::Index const count = m_state.size();
        m_draws.resize(std::size_t(noiseRows * count));
        auto draws = Eigen::Map<States>{m_draws.data(), noiseRows, count};
        auto normal = std::normal_distribution<Scalar_>{};
        for (Eigen::Index j = 0; j < count; ++j)
        {
            internal::fillStandardNormal(draws.col(j), rng, normal);
        }
        m_centers.resize(std::size_t(rows * count));
        m_proposals.resize(std::size_t(rows * count));
        m_increments.resize(std::size_t(count));
        m_ratios.resize(std::size_t(count));
        m_lookAheads.resize(std::size_t(count));
        m_logLikelihoods.resize(std::size_t(count));
        auto centers = Eigen::Map<States>{m_centers.data(), rows, count};
        auto proposals = Eigen::Map<States>{m_proposals.data(), rows, count};
        auto increments = Eigen::Map<Weights>{m_increments.data(), count};
        auto ratios = Eigen::Map<Weights>{m_ratios.data(), count};
        auto lookAheads = Eigen::Map<Weights>{m_lookAheads.data(), count};
        auto failed = std::atomic_flag{};
        internal::forEachIndex(policy, count, [&](Eigen::Index j) {
            Vector const moved{process.propagateValue(std::as_const(m_state).state(j), step)};
            Vector center = moved;
            Emrys::normalizeValues(space, center);
            centers.col(j) = center;
            Difference const normals = draws.col(j);
            auto const drawn = proposeDraws<Guided>(space, sensor, center, factor, normals);
            if (!drawn)
            {
                failed.test_and_set();
                return;
            }
            // From the step itself, so that without a method the particle is propagate()'s, bitwise.
            Vector next = Emrys::plus(space, moved, Difference{internal::multiply(factor, drawn->draws)});
            Emrys::normalizeValues(space, next);
            proposals.col(j) = next;
            ratios(j) = drawn->logRatio;
            if constexpr (Guided)
            {
                lookAheads(j) = drawn->logLookAhead;
            }
        });
        if (failed.test())
        {
            return std::unexpected{NumericError::NotPositiveDefinite};
        }
        auto logLikelihoods = Eigen::Map<Weights>{m_logLikelihoods.data(), count};
        internal::fillLogLikelihoods(
            policy,
            measurement,
            space,
            Eigen::Map<States const>{m_proposals.data(), rows, count},
            logLikelihoods,
            m_batch
        );
        increments = logLikelihoods + ratios;
        if constexpr (!Guided)
        {
            if (divided)
            {
                internal::fillLogLikelihoods(
                    policy,
                    measurement,
                    space,
                    Eigen::Map<States const>{m_centers.data(), rows, count},
                    lookAheads,
                    m_batch
                );
            }
        }
        // The weights go in the ratios' scratch, which increments now hold, so that the scratch of the
        // log-likelihoods keeps them for the result to view.
        auto logWeights = Eigen::Map<Weights>{m_ratios.data(), count};
        logWeights = increments + m_state.logWeights() - *total;
        if (divided)
        {
            logWeights -= lookAheads;
        }
        // A NaN log-likelihood at any particle makes the evidence NaN.
        Scalar_ const logSecondStage = logSumExp(policy, logWeights);
        if (!(logSecondStage < infinity))
        {
            return std::unexpected{WeightError::NonFinite};
        }
        auto result = ParticleFilterUpdate<Scalar_>{};
        internal::UpdateAccess::logLikelihood(result) = logFirstStage + logSecondStage;
        internal::UpdateAccess::viewLogLikelihoods(result, m_logLikelihoods.data(), count);
        result.accepted = logSecondStage > -infinity;
        if (result.accepted)
        {
            m_state.forEach(std::forward<P>(policy), [&](auto & particle) {
                particle.setState(proposals.col(particle.index()));
            });
            internal::ParticleSetAccess::setNormalizedLogWeights(m_state, logWeights - logSecondStage);
            m_noiseFactor = factor;
            m_recorded = true;
            m_recordedGuided = Guided;
            m_recordedResamplings = m_state.resampleCount();
            m_recordedChanges = internal::ParticleSetAccess::changes(m_state);
        }
        else
        {
            // No particle explains the observation: the particles move by their draws from the
            // process model, and a first stage's look-ahead likelihoods are divided out again.
            m_state.forEach(std::forward<P>(policy), [&](auto & particle) {
                Eigen::Index const j = particle.index();
                Difference const normals = draws.col(j);
                particle.setState(
                    Emrys::plus(space, Vector{centers.col(j)}, Difference{internal::multiply(factor, normals)})
                );
            });
            if (divided)
            {
                logWeights = m_state.logWeights() - lookAheads;
                Scalar_ const logSum = logSumExp(execution::sequential, logWeights);
                if (logSum > -infinity && logSum < infinity)
                {
                    internal::ParticleSetAccess::setNormalizedLogWeights(m_state, logWeights - logSum);
                }
            }
        }
        return result;
    }

    /** Carries the record of the last step through the one resampling since it, if there was one,
     * by the set's ancestors(): particle \a j's record becomes its ancestor's.
     */
    void
    followResampling()
    {
        using States = Eigen::Matrix<Scalar_, Eigen::Dynamic, Eigen::Dynamic>;
        using Weights = typename StateType::WeightArrayType;
        Eigen::Index const resamplings = m_state.resampleCount() - m_recordedResamplings;
        EMRYS_FILTER_ASSERT(
            (resamplings == 0 || resamplings == 1)
            && "resample at most once between a step and the Metropolis move after it"
        );
        EMRYS_FILTER_ASSERT(
            (resamplings == 1 || internal::ParticleSetAccess::changes(m_state) == m_recordedChanges)
            && "the particles changed between a step and the Metropolis move after it other than by a resampling"
        );
        if (resamplings == 1)
        {
            auto const ancestors = m_state.ancestors();
            Eigen::Index const count = m_state.size();
            Eigen::Index const rows = m_state.valueDimension();
            Eigen::Index const recorded = Eigen::Index(m_increments.size());
            m_spare.resize(std::size_t((rows + 1) * count));
            auto const from = Eigen::Map<States const>{m_centers.data(), rows, recorded};
            auto to = Eigen::Map<States>{m_spare.data(), rows, count};
            auto weights = Eigen::Map<Weights>{m_spare.data() + rows * count, count};
            auto const recordedWeights = Eigen::Map<Weights const>{m_increments.data(), recorded};
            for (Eigen::Index j = 0; j < count; ++j)
            {
                Eigen::Index const ancestor = ancestors[std::size_t(j)];
                EMRYS_FILTER_ASSERT(ancestor >= 0 && ancestor < recorded);
                [[assume(ancestor >= 0 && ancestor < recorded)]];
                to.col(j) = from.col(ancestor);
                weights(j) = recordedWeights(ancestor);
            }
            m_centers.resize(std::size_t(rows * count));
            m_increments.resize(std::size_t(count));
            Eigen::Map<States>{m_centers.data(), rows, count} = to;
            Eigen::Map<Weights>{m_increments.data(), count} = weights;
            m_recordedResamplings = m_state.resampleCount();
        }
        EMRYS_FILTER_ASSERT(
            Eigen::Index(m_increments.size()) == m_state.size() && "the particles changed since the step"
        );
    }

    /** Reserves the scratch for the state's capacity, or its size if it has none. */
    void
    reserveScratch()
    {
        auto const count = std::size_t(m_state.capacity().value_or(m_state.size()));
        m_logLikelihoods.reserve(count);
        m_draws.reserve(std::size_t(m_state.differenceDimension()) * count);
    }

    /** Moves each particle by \a propagate, given the particle and a draw of each of \a inputs,
     * and adds a draw of the process noise through \a noiseFactor, a factor \f$ G \f$ of it with
     * \f$ G G^T = Q \f$ (see internal::defaultRoot()): the body of every form of propagate().
     * It takes the factor rather than \f$ Q \f$ so that a fixed-step model's, computed once, is
     * not computed again at every step.
     *
     * A particle's draws are a column with a row per difference coordinate of the noise and of
     * each uncertain input, and per value coordinate of each sampled input, fixed in size where
     * theirs are: the noise's standard normals, then each input's rows in the order the model reads
     * them, each filled as one draw. Under Sequential each particle's column is drawn
     * on the stack and the particle moved before the next is drawn, so a propagation takes no
     * scratch. Under another policy every column is drawn first, particle by particle, into the
     * filter's scratch, reserved for the noise's rows and grown once if the inputs need more, and
     * the loop that follows reads only its particle's column; the draws are the same.
     */
    template <typename P, typename G, typename Derived, typename Propagate, typename... Inputs>
    void
    propagateParticles(
        P && policy,
        G & rng,
        Eigen::EigenBase<Derived> const & noiseFactor,
        Propagate const & propagate,
        Inputs const &... inputs
    )
    {
        m_recorded = false;
        using Vector = ValueVector<Space_, Scalar_>;
        using Difference = DifferenceVector<Space_, Scalar_>;
        constexpr int NoiseRows = internal::rowsAtCompileTime<true, Space_>;
        constexpr int Rows = internal::sizeSum<NoiseRows, internal::DrawnInput<Inputs>::RowsAtCompileTime...>;
        constexpr int MaxRows = internal::sizeSum<
            maxValueDimensionAtCompileTime<DifferenceSpace<Space_>>,
            internal::DrawnInput<Inputs>::MaxRowsAtCompileTime...>;
        auto const & space = m_state.space();
        Eigen::Index const count = m_state.size();
        EMRYS_FILTER_ASSERT(count > 0 && "the particle set must have a particle");
        Eigen::Index const noiseRows = differenceDimension(space);
        // Initialized in order, each input taking its rows after those before it.
        [[maybe_unused]] Eigen::Index row = noiseRows;
        auto const drawn = std::tuple{internal::DrawnInput<Inputs>{inputs, row}...};
        Eigen::Index const rows = noiseRows + (Eigen::Index{0} + ... + internal::drawnRows(inputs));
        EMRYS_FILTER_ASSERT(row == rows);
        // One distribution for every draw, which may keep a value between them, so that the draws
        // are those of filling every particle's column at once.
        auto normal = std::normal_distribution<Scalar_>{};
        auto const draw = [&](auto && column) {
            internal::fillStandardNormal(internal::middleRowsOf<NoiseRows>(column, 0, noiseRows), rng, normal);
            std::apply(
                [&](auto const &... inputDraws) {
                    (inputDraws.fill(column, rng, normal), ...);
                },
                drawn
            );
        };
        // Particle i moved by its column of draws.
        auto const moved = [&](Eigen::Index i, auto const & column) {
            Difference const z = internal::middleRowsOf<NoiseRows>(column, 0, noiseRows);
            Vector const propagated = std::apply(
                [&](auto const &... inputDraws) {
                    return Vector{propagate(m_state.state(i), inputDraws.at(column)...)};
                },
                drawn
            );
            return Vector{Emrys::plus(space, propagated, Difference{internal::multiply(noiseFactor, z)})};
        };
        if constexpr (internal::isSequential<P>)
        {
            auto column = internal::uninitialized<internal::MatrixOf<Scalar_, Rows, 1, MaxRows, 1>>();
            column.resize(rows);
            for (Eigen::Index i = 0; i < count; ++i)
            {
                draw(column);
                m_state.setState(i, moved(i, column));
            }
        }
        else
        {
            using Draws = internal::MatrixOf<Scalar_, Rows, Eigen::Dynamic, MaxRows, Eigen::Dynamic>;
            m_draws.resize(std::size_t(rows * count));
            auto draws = Eigen::Map<Draws>{m_draws.data(), rows, count};
            for (Eigen::Index i = 0; i < count; ++i)
            {
                draw(draws.col(i));
            }
            // Through the set's forEach(), which records the change once, before the loop: its
            // setState(i, x) records it at every call, a write each thread would make.
            m_state.forEach(std::forward<P>(policy), [&](auto & particle) {
                particle.setState(moved(particle.index(), draws.col(particle.index())));
            });
        }
    }

    /** Moves each particle as propagateParticles() does, by \a resolved, a resolved call of a process
     * model whose function is batched, over \a dt: every particle's draws are taken first, in the
     * order propagateParticles() takes them, and the function is then called once per batch of
     * particles, of its batchSize() under Sequential (internal::forEachBatch(), decisions.md
     * [batched-functions]), its input and output in the filter's scratch, one batch's under
     * Sequential.
     */
    template <typename P, typename G, typename Derived, typename R, typename TimeScalar, typename... Inputs>
    void
    propagateInBatches(
        P && policy,
        G & rng,
        Eigen::EigenBase<Derived> const & noiseFactor,
        R const & resolved,
        TimeScalar dt,
        Inputs const &... inputs
    )
    {
        m_recorded = false;
        using Difference = DifferenceVector<Space_, Scalar_>;
        constexpr int NoiseRows = internal::rowsAtCompileTime<true, Space_>;
        constexpr int Rows = internal::sizeSum<NoiseRows, internal::DrawnInput<Inputs>::RowsAtCompileTime...>;
        constexpr int MaxRows = internal::sizeSum<
            maxValueDimensionAtCompileTime<DifferenceSpace<Space_>>,
            internal::DrawnInput<Inputs>::MaxRowsAtCompileTime...>;
        using Draws = internal::MatrixOf<Scalar_, Rows, Eigen::Dynamic, MaxRows, Eigen::Dynamic>;
        using X = typename R::template Columns<typename R::In, Scalar_>;
        using Y = typename R::template Columns<typename R::Out, Scalar_>;
        auto const & space = m_state.space();
        Eigen::Index const count = m_state.size();
        EMRYS_FILTER_ASSERT(count > 0 && "the particle set must have a particle");
        Eigen::Index const noiseRows = differenceDimension(space);
        [[maybe_unused]] Eigen::Index row = noiseRows;
        auto const drawn = std::tuple{internal::DrawnInput<Inputs>{inputs, row}...};
        Eigen::Index const rows = noiseRows + (Eigen::Index{0} + ... + internal::drawnRows(inputs));
        EMRYS_FILTER_ASSERT(row == rows);
        auto normal = std::normal_distribution<Scalar_>{};
        m_draws.resize(std::size_t(rows * count));
        auto draws = Eigen::Map<Draws>{m_draws.data(), rows, count};
        for (Eigen::Index i = 0; i < count; ++i)
        {
            auto column = draws.col(i);
            internal::fillStandardNormal(internal::middleRowsOf<NoiseRows>(column, 0, noiseRows), rng, normal);
            std::apply(
                [&](auto const &... inputDraws) {
                    (inputDraws.fill(column, rng, normal), ...);
                },
                drawn
            );
        }
        Eigen::Index const inRows = valueDimension(resolved.in());
        Eigen::Index const outRows = valueDimension(resolved.out());
        Eigen::Index const size = resolved.batchSize();
        Eigen::Index const columns = internal::batchColumns<P>(count, size);
        m_batch.resize(std::size_t((inRows + outRows) * columns));
        internal::forEachBatch(
            std::forward<P>(policy),
            count,
            size,
            [&](Eigen::Index begin, Eigen::Index length, Eigen::Index slot) {
                auto x = Eigen::Map<X>{m_batch.data() + inRows * slot, inRows, length};
                auto y = Eigen::Map<Y>{m_batch.data() + inRows * columns + outRows * slot, outRows, length};
                for (Eigen::Index j = 0; j < length; ++j)
                {
                    std::apply(
                        [&](auto const &... inputDraws) {
                            resolved.template gatherColumn<Scalar_>(
                                x.col(j),
                                m_state.state(begin + j),
                                inputDraws.at(draws.col(begin + j))...
                            );
                        },
                        drawn
                    );
                }
                resolved.stepBatch(Eigen::Map<X const>{x.data(), inRows, length}, dt, y);
                for (Eigen::Index j = 0; j < length; ++j)
                {
                    Eigen::Index const i = begin + j;
                    auto const column = draws.col(i);
                    Difference const z = internal::middleRowsOf<NoiseRows>(column, 0, noiseRows);
                    auto const moved = resolved.scattered(m_state.state(i), y.col(j));
                    m_state.setState(i, Emrys::plus(space, moved, Difference{internal::multiply(noiseFactor, z)}));
                }
            }
        );
    }

    Model_ m_model;                                          ///< the process model
    StateType m_state;                                       ///< the particles
    internal::Buffer<Scalar_, Allocator_> m_logLikelihoods;  ///< scratch, reused across updates
    internal::Buffer<Scalar_, Allocator_> m_draws;    ///< standard normal draws under a policy, a column per particle
    internal::Buffer<Scalar_, Allocator_> m_batch;    ///< a batched function's input and output, batchColumns() columns
    internal::Buffer<Scalar_, Allocator_> m_centers;  ///< the record: each particle's last step without noise
    internal::Buffer<Scalar_, Allocator_> m_proposals;   ///< each particle's proposed state, a column each
    internal::Buffer<Scalar_, Allocator_> m_increments;  ///< the record: each particle's log weight factor
    internal::Buffer<Scalar_, Allocator_> m_ratios;      ///< the log ratio of each particle's draws' prior to proposal
    internal::Buffer<Scalar_, Allocator_> m_lookAheads;  ///< each particle's log look-ahead likelihood
    internal::Buffer<Scalar_, Allocator_> m_spare;       ///< where a move carries the record through a resampling
    typename Moments<Space_, Scalar_>::MatrixType m_noiseFactor;  ///< the record: the last step's factor of the noise
    Eigen::Index m_recordedResamplings = 0;  ///< the state's resampleCount() when the record was made
    unsigned m_recordedChanges = 0;          ///< the state's count of changes when the record was made
    bool m_recorded = false;                 ///< whether the last step left the record that a move reads
    bool m_recordedGuided = false;           ///< whether that step's measurement had a method
};

/// \cond DEDUCTION_GUIDES
template <typename Space, typename Model, typename Scalar, typename Allocator>
ParticleFilter(Model, ParticleSet<Space, SharedKernel, Scalar, Allocator>) -> ParticleFilter<
    Space,
    internal::BoundStep<Model, Space, Scalar, internal::propagationStepCaches | StepCaches::NoiseRoot>,
    Scalar,
    Allocator>;

template <typename Space, typename Model, typename Scalar, typename Allocator, typename U>
ParticleFilter(Model, ParticleSet<Space, SharedKernel, Scalar, Allocator>, U) -> ParticleFilter<
    Space,
    internal::BoundStep<Model, Space, Scalar, internal::propagationStepCaches | StepCaches::NoiseRoot>,
    Scalar,
    Allocator,
    U>;

template <typename Model, typename R>
    requires internal::ValueDraws<R>
ParticleFilter(Model, R &&) -> ParticleFilter<
    typename std::remove_cvref_t<R>::SpaceType,
    internal::BoundStep<
        Model,
        typename std::remove_cvref_t<R>::SpaceType,
        typename std::remove_cvref_t<R>::Scalar,
        internal::propagationStepCaches | StepCaches::NoiseRoot>,
    typename std::remove_cvref_t<R>::Scalar>;

template <typename Model, typename R, typename U>
    requires internal::ValueDraws<R>
ParticleFilter(Model, R &&, U) -> ParticleFilter<
    typename std::remove_cvref_t<R>::SpaceType,
    internal::BoundStep<
        Model,
        typename std::remove_cvref_t<R>::SpaceType,
        typename std::remove_cvref_t<R>::Scalar,
        internal::propagationStepCaches | StepCaches::NoiseRoot>,
    typename std::remove_cvref_t<R>::Scalar,
    DefaultAllocator,
    U>;
/// \endcond


}  // namespace Emrys

#ifndef EMRYS_FILTER_NO_IO

namespace Emrys
{

namespace internal
{

/** Describes \a filter: its name, and its state nested under it. */
template <typename Space_, typename Model_, typename Scalar_, typename Allocator_, typename Upkeep_>
void
describe(
    std::ostream & stream,
    ParticleFilter<Space_, Model_, Scalar_, Allocator_, Upkeep_> const & filter,
    Indent indent
)
{
    describeFilter(stream, "particle filter", filter.state(), indent);
}

}  // namespace internal

}  // namespace Emrys

#endif  // EMRYS_FILTER_NO_IO
