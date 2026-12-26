#pragma once

/** \file
 * RbParticleFilter (decisions.md [rb-particle-filter]): particles for one block of the state, each
 * carrying a Kalman filter over the rest, or an IMM filter under a switching model, with a coupled
 * propagation that draws the block from the propagated joint and conditions the rest on it. Read
 * RbPointMassFilter.h next.
 */

#include <expected>
#include <optional>
#include <random>
#include <type_traits>
#include <utility>

#include <Eigen/Cholesky>

#include <EmrysFilter/Core/Allocation.h>
#include <EmrysFilter/Core/Execution.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/NumericError.h>
#include <EmrysFilter/Core/Print.h>
#include <EmrysFilter/Core/Weights.h>
#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/SampleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/CarriedInputs.h>
#include <EmrysFilter/Filters/FilterUpkeep.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/RbForms.h>
#include <EmrysFilter/Filters/RbUpdate.h>
#include <EmrysFilter/Filters/Recursion.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Models/Transform.h>

namespace Emrys
{

namespace internal
{

/** A particle's distribution by default under \a Model over \a Rest, the rest of the state: a %Gaussian, or a
 * hybrid over the switching model's modes from \a Allocator.
 */
template <typename Rest, typename Scalar, typename Allocator, typename Model, bool = isSwitchingPointModel<Model>>
struct ParticleComponentOf
{
    using type = Gaussian<Rest, Scalar>;  ///< the component
};

/** A switching model's particles each hold a hybrid of Gaussians, from the state's allocator. */
template <typename Rest, typename Scalar, typename Allocator, typename Model>
struct ParticleComponentOf<Rest, Scalar, Allocator, Model, true>
{
    using type = Hybrid<Gaussian<Rest, Scalar>, typename Model::ModeSpaceType, Allocator>;  ///< the component
};

}  // namespace internal

/** \ingroup Filters
 * \brief What a Rao-Blackwellized particle filter's update did, per particle and in total.
 *
 * A particle whose update the policy rejected has log-likelihood \f$ -\infty \f$ and NIS NaN, and
 * weight zero afterwards. When \c accepted is false, no particle could explain the observation,
 * and the state was left as it was.
 *
 * The result owns its per-particle arrays, in storage from \a Allocator. An update into a result
 * (RbParticleFilter::update(measurement, result)) refills that storage, so a result kept across
 * steps allocates nothing once it has held as many particles (see \ref Allocation).
 */
template <typename Scalar = double, typename Allocator = DefaultAllocator>
class RbParticleFilterUpdate
{
public:

    using ArrayType = Eigen::Map<Eigen::Array<Scalar, Eigen::Dynamic, 1> const>;  ///< a per-particle array

    /** An empty result whose arrays come from \a allocator. */
    explicit RbParticleFilterUpdate(Allocator const & allocator = {})
        : m_points{allocator}
    {}

    /** \returns \f$ \log p(z \mid i) \f$ per particle */
    [[nodiscard]] ArrayType
    logLikelihoods() const
    {
        return m_points.logLikelihoods();
    }

    /** \returns each particle's NIS; with mixture noise, its most probable branch's, and with a
     * hybrid per particle, its most probable mode's after the update
     */
    [[nodiscard]] ArrayType
    nis() const
    {
        return m_points.nis();
    }

    /** \returns the difference dimension of the innovation */
    [[nodiscard]] Eigen::Index
    innovationSize() const
    {
        return m_points.innovationSize;
    }

    /** \returns the allocator the per-particle arrays come from */
    [[nodiscard]] Allocator
    get_allocator() const
    {
        return Allocator(m_points.logLikelihoodData.get_allocator());
    }

    /** \returns \f$ \log \sum_i \hat w_i \, p(z \mid i) \f$, with the prior weights normalized */
    [[nodiscard]] Scalar
    logLikelihood() const
    {
        return m_logLikelihood;
    }

    bool accepted = false;  ///< whether any particle could explain the observation

private:

    friend struct internal::PointLikelihoodsAccess;
    friend struct internal::UpdateAccess;

    Scalar m_logLikelihood = 0;  ///< the observation's log-likelihood

    internal::PointLikelihoods<Scalar, Allocator> m_points;  ///< the per-particle arrays
};

/** \ingroup Filters
 * \brief A Rao-Blackwellized particle filter: particles for one block of the state, each carrying
 * a Kalman filter over the rest.
 *
 * The state is a ParticleGaussianParams, whose density, a ParticleGaussian, is
 * \f$ p(x) = \sum_i w_i \, \delta(x_p - p_i) \, \mathcal{N}(x_r; \mu_i, \Sigma_i) \f$. The
 * process model covers the whole state, and the sampled block's motion may depend on the rest,
 * as a position moves with a velocity kept %Gaussian.
 *
 * propagate() moves each particle with its %Gaussian: it propagates the whole state given the
 * particle by the filter's method, with the process noise, which gives a %Gaussian over the new
 * state; draws the particle's new value from that %Gaussian's marginal on the sampled block; and
 * conditions the rest on the draw. The draw's offset tells the rest about the block's motion, as a
 * measurement would: a velocity is learned from the positions it moves. The weights don't change.
 * update() conditions each particle's %Gaussian on a measurement given the particle (see
 * update(prior, measurement, given)) and multiplies its weight by \f$ p(z \mid i) \f$.
 *
 * With \a Covariance_ SharedCovariance, every particle's %Gaussian has the same covariance: one
 * transform, at the heaviest particle, serves every particle in propagate() and in update(), and
 * each particle costs a propagation or a measurement and a mean update, its mean moved by the model's function alone,
 * without a sigma-point method's correction of the mean. This is exact when the
 * dynamics and the measurement are affine in the rest of the state with the same Jacobian at every
 * particle, as in the classic mixed linear/nonlinear model; the measurement may depend on the
 * sampled block arbitrarily. Its noise must be one %Gaussian. With PerPointCovariance, each particle
 * is its own Kalman filter, propagated and updated by its own transform, and an update's branches
 * are reduced by a policy (Collapse, Select, or a Gate) as a KalmanFilter's are. A measurement
 * known only by its likelihood of the sampled block (a model with logLikelihood(g) and no
 * function) multiplies each particle's weight by it and leaves the Gaussians alone.
 *
 * With \a Model_ a SwitchingModel over the whole state, each particle holds a HybridGaussian over
 * the rest, an IMM filter's state, so each particle is an IMM filter given its value. propagate()
 * mixes each particle's modes through the chain, propagates the whole state given the particle
 * through each mode's model, draws a mode from the propagated mode probabilities and the particle's
 * new value from that mode's propagation, and conditions every mode's %Gaussian on the draw, with
 * each mode's probability multiplied by the density of the draw under that mode's propagation: the
 * draw tells the modes apart, as it tells the rest about the block's motion. The weights don't
 * change. update() updates each particle as ImmRecursion::update(state, measurement, given,
 * policy) does and multiplies its weight by \f$ p(z \mid i) = \sum_m P(m \mid i) \, p(z \mid m, i) \f$,
 * so noise by mode axis (ModeNoise) updates each mode with the component its value names, as in
 * an ImmFilter. The covariance form is then PerPointCovariance. state().modes() sums the particles' modes.
 *
 * The sampled block is static when the process model's writes() name every block of the
 * fixed-size state but the sampled one, as for a parameter the dynamics read and never change.
 * propagate() then draws nothing: each particle keeps its value, and its %Gaussian over the rest
 * becomes the rest's block of the propagation given it, which is exact because the block is known.
 * This is a grid filter's propagation (see RbPointMassFilter) with the points chosen by sampling, and
 * the particles may hold kernels of their own (DiagonalKernels or FullKernels), which a resampler
 * built by resampler() splits where the probability gathers (decisions.md [resampler-shape]); a
 * moved child keeps its parent's %Gaussian, the approximation of \ref He2019 "He, Khedher, and
 * Spreij (2019)". step() and auxiliaryStep() have no value to propose and are refused.
 *
 * The particles' Gaussians may be held in the square-root or U-D form (decisions.md [gaussian-forms]), as the state
 * given holds them: <tt>drawParticleGaussian<Position>(sqrtPrior, 500, rng)</tt> draws one from a joint
 * SqrtGaussianParams. Each particle's whole state is then propagated in the form, conditioned on its draw within the
 * propagated factors, and updated as a SqrtKalmanFilter or a UdKalmanFilter updates, with no covariance formed, and
 * propagate() returns a \c std::expected, since a sigma-point method with a negative center weight may leave no
 * factors. The model's function is called for each particle on its own, or for its sigma points together, rather than
 * for a batch of particles (decisions.md [batched-functions]). The information forms are refused: a particle with no
 * information has no likelihood to weight it by.
 *
 * The filter never resamples on its own; the caller applies upkeep to state() (see
 * \ref Upkeep), as with ParticleFilter.
 *
 * step() propagates and updates in one call, drawing each particle's new value from the update by
 * the measurement of its propagation rather than from the propagation alone, as ParticleFilter's
 * step() draws from a proposal that uses the measurement; auxiliaryStep() is the auxiliary particle
 * filter's step, and metropolisMove() resample-move's move (decisions.md [particle-steps]). Where the process noise
 * on the sampled block is small and a measurement precise, propagate() and update() leave most of the weight on few
 * particles at every step, and resampling makes many copies of them, whose spread can fall far below the error;
 * step() draws the particles where the measurement puts them.
 *
 * The Rao-Blackwellized particle filter of \ref Doucet2000 "Doucet et al. (2000)" and the
 * marginalized particle filter of \ref Schon2005 "Schön, Gustafsson, and Nordlund (2005)",
 * whose §IV gives the propagation that draws the nonlinear substate from the propagated joint and
 * conditions the linear one on the draw.
 *
 * Its scratch (the draws, the posterior Gaussians, and the per-particle likelihoods) comes from
 * the state's allocator and is reused, so its steps allocate nothing once it has run one at a
 * steady number of particles (see \ref Allocation), except that an update of hybrid particles
 * allocates the IMM result it reuses from particle to particle, that an update under mixture noise allocates each
 * particle's branches, and that under a policy other than
 * Sequential each batch of hybrid particles allocates its own IMM scratch and result. The scratch of step(),
 * auxiliaryStep(), and metropolisMove(), with the record of a step, is grown by the first of them.
 *
 * \code
 * using State = Composite<Position, Velocity>;
 * auto initial = drawParticleGaussian<Position>(prior, 500, rng);
 * auto filter =
 *     RbParticleFilter{ConstantVelocity<Position, Velocity>{0.1}, std::move(initial)};
 * filter.propagate(dt, rng);
 * auto const updated = filter.update(range);  // nonlinear in Position
 * upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng))(filter.state());
 * filter.state().toDensity()->collapsed();
 * \endcode
 *
 * \tparam Space_       the whole state space
 * \tparam Path_        the block the particles sample, as a tag or a TagPath
 * \tparam Model_       the process model over the whole state, a ProcessModel or a
 *                      FixedStepModel; with a FixedStepModel, propagate() takes no time step; a
 *                      SwitchingModel gives each particle a hybrid
 * \tparam Covariance_  SharedCovariance or PerPointCovariance; PerPointCovariance under a
 *                      SwitchingModel
 * \tparam Kernels_     the particles' kernels: SharedKernel, the default, or with a static block DiagonalKernels or
 *                      FullKernels (see ParticleSet)
 * \tparam Method_      the propagation method: Linearized, SecondOrder, or a sigma-point method; a FixedStepModel's
 *                      own; under a SwitchingModel, that of each mode whose model carries
 *                      none of its own (see withMethod()), and ModelsMethod with fixed-step models
 * \tparam Scalar_      scalar type, \c double by default
 * \tparam Allocator_   the state's allocator (see \ref Allocation)
 * \tparam Upkeep_      the upkeep maintain() runs on the state (see \ref Upkeep), upkeep::None unless given
 *                      one
 * \tparam Component_   a particle's distribution over the rest, the state's: a Gaussian, a SqrtGaussian, or a
 *                      UdGaussian, or a Hybrid of one of them under a SwitchingModel; a Gaussian or a Hybrid of it by
 *                      default
 *
 * \sa ParticleGaussianParams, ParticleFilter, RbPointMassFilter, \ref Filters
 */
template <
    Space Space_,
    typename Path_,
    typename Model_,
    typename Covariance_ = internal::PointCovarianceFor<Model_>,
    typename Kernels_ = SharedKernel,
    typename Method_ = DefaultMethodFor<Model_>,
    RealScalar Scalar_ = double,
    typename Allocator_ = DefaultAllocator,
    typename Upkeep_ = upkeep::None,
    typename Component_ = typename internal::
        ParticleComponentOf<typename internal::BlockSplit<Space_, Path_>::RestSpace, Scalar_, Allocator_, Model_>::type>
class RbParticleFilter
    : public internal::HeldUpkeep<
          RbParticleFilter<
              Space_,
              Path_,
              Model_,
              Covariance_,
              Kernels_,
              Method_,
              Scalar_,
              Allocator_,
              Upkeep_,
              Component_>,
          Upkeep_>
{
    using UpkeepBase = internal::HeldUpkeep<RbParticleFilter, Upkeep_>;  ///< what holds the upkeep

    static constexpr bool Shared = std::is_same_v<Covariance_, SharedCovariance>;  ///< one covariance for all particles

    /** Whether each particle holds a hybrid, an IMM filter's state, under a switching model. */
    static constexpr bool Switching = internal::isSwitchingPointModel<Model_>;

    /** Whether the sampled block is static: the process model writes every coordinate of the rest once and none of
     * the block, so propagate() draws nothing and keeps each particle's value (decisions.md [resampler-shape]).
     */
    static constexpr bool StaticBlock = !Switching && internal::leavesBlock<Model_, Space_, Path_>();

    /** \returns whether a propagation given a particle leaves the sampled block independent of the rest, by the model's
     * types (internal::stepsBlockAlone()), so that the rest is conditioned on no draw
     */
    [[nodiscard]] static consteval bool
    stepsSampledAlone()
    {
        if constexpr (Switching || StaticBlock)
        {
            return false;
        }
        else
        {
            return internal::stepsBlockAlone<Model_, Space_, Path_>();
        }
    }

    static_assert(
        std::is_same_v<Kernels_, SharedKernel> || StaticBlock,
        "kernels per particle need a static block: a process model whose writes() name every block of the fixed-size "
        "state but the sampled one, which a propagation would otherwise move away from its kernel"
    );

    using RestSpace = typename internal::BlockSplit<Space_, Path_>::RestSpace;  ///< the rest of the state

    static_assert(
        Switching != internal::PointGaussian<Params<Component_>>,
        "a switching model takes a state whose particles each hold a hybrid over its modes, and any other model one "
        "whose particles each hold a Gaussian"
    );

    /** The %Gaussian a particle holds, itself or each mode's, and the whole state's in the same form. */
    using RestGaussian = typename internal::GaussianIn<Params<Component_>>::type;
    using WholeGaussian = internal::FormOver<RestGaussian, Space_>;  ///< the whole state's
    using WholeForm = internal::PointForm<WholeGaussian>;            ///< how the whole state is conditioned
    using RbForm = internal::RbForm<WholeGaussian>;                  ///< the form's steps
    using Outcome = typename RbForm::Outcome;                        ///< what a step of the whole state gives
    using PropagationResult = typename RbForm::Result;               ///< nothing, or a \c std::expected for factors

    /** Whether the particles' Gaussians hold factors of their covariances. */
    static constexpr bool Factors = internal::RootPointGaussian<RestGaussian>;

    static_assert(
        internal::propagatesBy<Model_, Method_>,
        "a filter with a fixed-step model propagates by the model's method"
    );
    static_assert(internal::checkPropagationMethod<Method_>());

public:

    using Scalar = Scalar_;      ///< the scalar type
    using SpaceType = Space_;    ///< the state space
    using ModelType = Model_;    ///< the process model
    using MethodType = Method_;  ///< the propagation method
    /** The state the filter owns: a %Gaussian per particle, or a hybrid under a switching model. */
    using StateType = ParticleGaussianParams<Space_, Path_, Covariance_, Kernels_, Scalar_, Allocator_, Component_>;
    using ConditionalType = typename StateType::ConditionalType;  ///< a particle's distribution over the rest
    using allocator_type = Allocator_;                            ///< the state's allocator

    /** A filter with process model \a model over the whole state, initial state \a state, propagation
     * method \a method, which a fixed-step model carries instead, and upkeep \a upkeep, which
     * maintain() runs. Its scratch comes from the state's allocator, with room for the state's
     * capacity if it has one. The model is not deduced from here, so that the deduction guide below,
     * which binds fixedStep()'s result to the state's space, deduces the filter's arguments.
     */
    RbParticleFilter(
        std::type_identity_t<Model_> model,
        StateType state,
        MethodFor<Model_, Method_> method = {},
        std::type_identity_t<Upkeep_> upkeep = {}
    )
        : RbParticleFilter{std::in_place, std::move(model), std::move(state), std::move(method), std::move(upkeep)}
    {}

    /** A filter with process model \a model over the whole state, initial state \a state, the
     * default propagation method, and upkeep \a upkeep, which maintain() runs.
     */
    RbParticleFilter(std::type_identity_t<Model_> model, StateType state, std::type_identity_t<Upkeep_> upkeep)
        requires(!std::same_as<Upkeep_, Emrys::upkeep::None>)
        : RbParticleFilter{
              std::in_place,
              std::move(model),
              std::move(state),
              MethodFor<Model_, Method_>{},
              std::move(upkeep)
          }
    {}

    /** As the constructor that takes a switching model, with the SwitchingModel of the chain \a chain on
     * the modes and the motion \a motion, one process model or a byMode() of them [by-mode]:
     * <tt>RbParticleFilter{chain, motion, particles}</tt>. The arguments after them are that constructor's.
     */
    template <typename Chain, typename Motion, typename... Rest>
        requires internal::isModeChain<Chain>
    RbParticleFilter(Chain chain, Motion motion, StateType state, Rest &&... rest)
        : RbParticleFilter{
              Model_(SwitchingModel{std::move(chain), std::move(motion)}),
              std::move(state),
              std::forward<Rest>(rest)...
          }
    {}

    /** \returns the allocator of the state and scratch */
    [[nodiscard]] allocator_type
    get_allocator() const
    {
        return m_state.get_allocator();
    }

    /** \returns the particles and their Gaussians */
    [[nodiscard]] StateType const &
    state() const
    {
        return m_state;
    }

    /** \returns the state, to change where it is between steps, as upkeep such as resampling does.
     * It must keep its space and allocator; setState() replaces it with another, and checks it.
     */
    [[nodiscard]] StateType &
    state()
    {
        return m_state;
    }

    /** Replaces the state, as when reinitializing, with one whose space the process model's writes
     * partition, as the constructor's must. The scratch follows the new state's allocator and
     * capacity.
     */
    void
    setState(StateType state)
    {
        assertModelPartitions(state);
        m_state = std::move(state);
        m_recorded = false;
        if (m_normals.get_allocator() != ScalarAllocator(m_state.get_allocator()))
        {
            // The assignment carried the new state's allocator in, so the scratch follows it.
            m_posterior = decltype(m_posterior){m_state.m_conditionals, m_state.get_allocator()};
            m_candidates = decltype(m_candidates){m_state.m_conditionals, m_state.get_allocator()};
            m_candidateResult = UpdateType{m_state.get_allocator()};
            m_normals = internal::Buffer<Scalar_, Allocator_>(ScalarAllocator(m_state.get_allocator()));
            m_moved = internal::Buffer<Scalar_, Allocator_>(ScalarAllocator(m_state.get_allocator()));
            for (auto * buffer : {&m_batch, &m_ratios, &m_lookAheads, &m_held, &m_spare, &m_record})
            {
                *buffer = internal::Buffer<Scalar_, Allocator_>(ScalarAllocator(m_state.get_allocator()));
            }
            if constexpr (Switching)
            {
                m_steps.resetScratch(m_state.get_allocator());
            }
        }
        reserveScratch();
    }

    /** \returns the process model */
    [[nodiscard]] Model_ const &
    model() const
    {
        return m_steps.model();
    }

    /** \returns the process model, to change its parameters */
    [[nodiscard]] Model_ &
    model()
    {
        return m_steps.model();
    }

    /** \returns the propagation method */
    [[nodiscard]] Method_ const &
    method() const
    {
        return m_steps.method();
    }

    /** Moves each particle and its %Gaussian forward by \a dt, any TimeStep (see \ref Time):
     * propagates the whole state given the particle through the process model, with \a inputs
     * passed as in Emrys::propagate(), draws the particle's new value from the propagation's marginal
     * on the sampled block with \a rng, and conditions the rest on it. The weights are unchanged.
     *
     * The draws are taken first, one standard normal vector per particle. With a hybrid per
     * particle, one uniform draw per particle follows, in order, by which each draws its mode.
     *
     * \returns nothing for one %Gaussian per particle that holds its covariance; otherwise a
     * \c std::expected, with the state unchanged on an error: for factors, in the square-root or U-D form,
     * NotPositiveDefinite where a negative center weight leaves a propagated covariance indefinite, and with a
     * hybrid per particle, also where a mode the chain reaches propagates the sampled block with a covariance that is
     * not positive definite, so that the draw has no density under it (decisions.md [fallible-steps])
     */
    template <std::uniform_random_bit_generator G, typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] auto
    propagate(TimeStep<Scalar_> auto const & dt, G & rng, Inputs const &... inputs)
    {
        return propagate(execution::sequential, dt, rng, inputs...);
    }

    /** propagate(dt, rng, inputs...) under \a policy: the draws are taken first, as the sequential
     * propagation takes them, and each particle and its %Gaussian then move as a for-each, so the
     * result is Sequential's (see \ref Execution). The process model's propagate() then runs for
     * several particles at once.
     */
    template <ExecutionPolicy P, std::uniform_random_bit_generator G, typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] auto
    propagate(P && policy, TimeStep<Scalar_> auto const & dt, G & rng, Inputs const &... inputs)
    {
        Scalar_ const step = internal::toScalarTime<Scalar_>(dt);
        if constexpr (Switching)
        {
            auto const chainOverStep = m_steps.model().transition(step);
            return moveHybridParticles(policy, rng, chainOverStep, modesOverInterval(step, inputs...));
        }
        else
        {
            return propagateOne(std::forward<P>(policy), rng, step, inputs...);
        }
    }

    /** Moves each particle and its %Gaussian forward by the fixed-step model's step, as
     * propagate(dt, rng, inputs...) does, with the model's cached \f$ Q \f$. Under a cached
     * transition and with no inputs, the propagation given each particle is
     * \f$ F_r P_i F_r^T + Q \f$, with \f$ F_r \f$ the transition's columns for the rest of the
     * state, rather than a transform; with a hybrid per particle, each mode propagates by its model's
     * transform.
     *
     * \returns as propagate(dt, rng, inputs...) does
     */
    template <std::uniform_random_bit_generator G, typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithSteps<Inputs...>)
    [[nodiscard]] auto
    propagate(G & rng, Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        return propagate(execution::sequential, rng, inputs...);
    }

    /** propagate(rng, inputs...) under \a policy, as propagate(policy, dt, rng, inputs...) runs. */
    template <ExecutionPolicy P, std::uniform_random_bit_generator G, typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithSteps<Inputs...>)
    [[nodiscard]] auto
    propagate(P && policy, G & rng, Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        if constexpr (Switching)
        {
            return moveHybridParticles(policy, rng, m_steps.model().transition(), modesOverFixedStep(inputs...));
        }
        else
        {
            return propagateOneFixed(std::forward<P>(policy), rng, inputs...);
        }
    }

    /** Moves each particle and its %Gaussian forward by \a steps of the fixed-step model, as that
     * many calls of propagate(rng, inputs...) do, with \a inputs at every step and the draws in the
     * same order.
     *
     * \returns as propagate(rng, inputs...) does; where that may fail, the first failed step's error, the steps after
     * it not taken
     */
    template <std::uniform_random_bit_generator G, typename... Inputs>
        requires isFixedStep<Model_>
    [[nodiscard]] auto
    propagate(G & rng, Steps steps, Inputs const &... inputs)
    {
        return propagate(execution::sequential, rng, steps, inputs...);
    }

    /** propagate(rng, steps, inputs...) under \a policy, as that many calls of
     * propagate(policy, rng, inputs...) run.
     */
    template <ExecutionPolicy P, std::uniform_random_bit_generator G, typename... Inputs>
        requires isFixedStep<Model_>
    [[nodiscard]] auto
    propagate(P && policy, G & rng, Steps steps, Inputs const &... inputs)
    {
        EMRYS_FILTER_ASSERT(steps.count >= 0 && "the number of steps must be nonnegative");
        if constexpr (Switching || Factors)
        {
            for (Eigen::Index i = 0; i < steps.count; ++i)
            {
                if (auto moved = propagate(policy, rng, inputs...); !moved)
                {
                    return moved;
                }
            }
            return std::expected<void, NumericError>{};
        }
        else
        {
            for (Eigen::Index i = 0; i < steps.count; ++i)
            {
                propagate(policy, rng, inputs...);
            }
        }
    }

    /** The result of update(): the per-particle arrays from the filter's allocator. */
    using UpdateType = RbParticleFilterUpdate<Scalar, Allocator_>;

    /** Conditions each particle's %Gaussian on \a measurement given the particle, by the
     * measurement's own method, and multiplies each particle's weight by \f$ p(z \mid i) \f$.
     * With SharedCovariance, the measurement's noise must be one %Gaussian, and each particle's predicted measurement
     * is the model's function at its mean, without a sigma-point method's correction of that mean, which is zero for a
     * measurement affine in the rest; with
     * PerPointCovariance, each particle's branches are collapsed, as update(measurement, policy)
     * does with Collapse. If no particle can explain the observation, the state is unchanged.
     *
     * Under methods::secondOrder() or methods::dividedDifference(), \f$ p(z \mid i) \f$ is the density of the
     * method's moments, an approximate evidence that weights the particles, a composition no source analyzes
     * (decisions.md [published-compositions], [second-order-methods], [divided-difference-methods]).
     *
     * A measurement whose model supplies its own logLikelihood(g), with or without a function,
     * instead multiplies each particle's weight by that likelihood at the particle and leaves every
     * particle's %Gaussian as it was (decisions.md [likelihood-measurements]). Every block it reads
     * must lie in the sampled block, which is checked at compile time: given the rest, the rest
     * would no longer be %Gaussian. Its result has NIS NaN and an innovation of size 0.
     *
     * \returns each particle's log-likelihood and NIS, the total log-likelihood, and whether the
     * measurement was accepted (see RbParticleFilterUpdate), in arrays from the filter's
     * allocator; or the WeightError of particle weights that cannot be normalized, or
     * WeightError::NonFinite if the likelihood at a particle is NaN or +inf, with the state
     * unchanged (decisions.md [update-outcomes]), or, if a particle's update failed, as one whose innovation covariance
     * is not positive definite does, its error, either with the state unchanged (decisions.md [innovation-cholesky],
     * [update-outcomes]), or with a hybrid per particle, which is updated where it is, with the particles before the
     * failed one, or under a policy other than Sequential some of the others, updated and the weights as they were
     */
    template <internal::WeighsPointsOrModes M>
    [[nodiscard]] std::expected<UpdateType, NumericError>
    update(M const & measurement)
    {
        return update(execution::sequential, measurement);
    }

    /** update() under \a executionPolicy: each particle's update is a for-each and the evidence a
     * reduction, which matches Sequential's to rounding (see \ref Execution).
     */
    template <ExecutionPolicy P, internal::WeighsPointsOrModes M>
    [[nodiscard]] std::expected<UpdateType, NumericError>
    update(P && executionPolicy, M const & measurement)
    {
        auto result = UpdateType{get_allocator()};
        auto const updated = update(std::forward<P>(executionPolicy), measurement, result);
        if (!updated)
        {
            return std::unexpected{updated.error()};
        }
        return result;
    }

    /** As update(measurement), but into \a result, whose storage is reused: an update into a
     * result kept across steps allocates nothing once it has held as many particles.
     *
     * \returns nothing, or the error update(measurement) would return
     */
    template <internal::WeighsPointsOrModes M, typename ResultAllocator>
    [[nodiscard]] std::expected<void, NumericError>
    update(M const & measurement, RbParticleFilterUpdate<Scalar, ResultAllocator> & result)
    {
        return update(execution::sequential, measurement, result);
    }

    /** update(measurement, result) under \a executionPolicy, as update(executionPolicy,
     * measurement) runs.
     */
    template <ExecutionPolicy P, internal::WeighsPointsOrModes M, typename ResultAllocator>
    [[nodiscard]] std::expected<void, NumericError>
    update(P && executionPolicy, M const & measurement, RbParticleFilterUpdate<Scalar, ResultAllocator> & result)
    {
        static_assert(internal::checkOneNoisePosterior<M>());
        static_assert(
            Switching || !internal::isByModePart<M>,
            "a measurement per value of a mode axis, byMode<Axis>(), updates the modes of a hybrid, so it takes a "
            "filter "
            "whose points each hold one, under a switching model"
        );
        m_recorded = false;
        if constexpr (!internal::hasOwnLikelihood<M> && !Shared)
        {
            return update(std::forward<P>(executionPolicy), measurement, reductions::collapse(), result);
        }
        else
        {
            if (auto const total = m_state.logTotalWeight(executionPolicy); !total)
            {
                return std::unexpected{total.error()};
            }
            auto & points = internal::PointLikelihoodsAccess::points(result);
            if constexpr (internal::hasOwnLikelihood<M>)
            {
                internal::updateGivenLikelihood(
                    executionPolicy,
                    m_state.points(),
                    m_state.m_conditionals,
                    measurement,
                    points
                );
                return finish<false>(std::forward<P>(executionPolicy), result);
            }
            else
            {
                auto const updated = internal::updateGivenShared(
                    executionPolicy,
                    m_state.points(),
                    m_state.m_conditionals,
                    m_state.mostProbable(),
                    measurement,
                    points,
                    m_posterior
                );
                if (!updated)
                {
                    return std::unexpected{updated.error()};
                }
                return finish(std::forward<P>(executionPolicy), result);
            }
        }
    }

    /** As update(measurement), with PerPointCovariance, but with each particle's branches reduced
     * by \a policy (Collapse, Select, or a Gate); a particle whose update the policy rejects keeps
     * its %Gaussian and gets weight zero. A measurement weighted by its own likelihood has no
     * branches, so it takes no policy.
     */
    template <internal::WeighsPointsOrModes M, typename Policy>
    [[nodiscard]] std::expected<UpdateType, NumericError>
    update(M const & measurement, Policy const & policy)
        requires(!Shared)
    {
        return update(execution::sequential, measurement, policy);
    }

    /** update(measurement, policy) under \a executionPolicy: each particle's Kalman update and
     * reduction by \a policy is a for-each, and the evidence a reduction, which matches
     * Sequential's to rounding (see \ref Execution).
     */
    template <ExecutionPolicy P, internal::WeighsPointsOrModes M, typename Policy>
    [[nodiscard]] std::expected<UpdateType, NumericError>
    update(P && executionPolicy, M const & measurement, Policy const & policy)
        requires(!Shared)
    {
        auto result = UpdateType{get_allocator()};
        auto const updated = update(std::forward<P>(executionPolicy), measurement, policy, result);
        if (!updated)
        {
            return std::unexpected{updated.error()};
        }
        return result;
    }

    /** With SharedCovariance, one innovation covariance and one gain serve every particle, so there is no reduction of
     * a particle's own branches to choose: a compile error that names PerPointCovariance.
     */
    template <internal::WeighsPointsOrModes M, typename Policy, typename... Results>
    [[nodiscard]] std::expected<void, NumericError>
    update(M const & /*measurement*/, Policy const & /*policy*/, Results &... /*result*/)
        requires Shared
    {
        static_assert(
            internal::alwaysFalse<M>,
            "a SharedCovariance filter takes no reduction policy; use PerPointCovariance for a gate or a mixture"
        );
        return {};
    }

    /** The same under an execution policy. */
    template <ExecutionPolicy P, internal::WeighsPointsOrModes M, typename Policy, typename... Results>
    [[nodiscard]] std::expected<void, NumericError>
    update(P && /*executionPolicy*/, M const & /*measurement*/, Policy const & /*policy*/, Results &... /*result*/)
        requires Shared
    {
        static_assert(
            internal::alwaysFalse<M>,
            "a SharedCovariance filter takes no reduction policy; use PerPointCovariance for a gate or a mixture"
        );
        return {};
    }

    /** As update(measurement, policy), but into \a result, whose storage is reused (see
     * update(measurement, result)).
     *
     * \returns nothing, or the error update(measurement, policy) would return
     */
    template <internal::WeighsPointsOrModes M, typename Policy, typename ResultAllocator>
    [[nodiscard]] std::expected<void, NumericError>
    update(M const & measurement, Policy const & policy, RbParticleFilterUpdate<Scalar, ResultAllocator> & result)
        requires(!Shared)
    {
        return update(execution::sequential, measurement, policy, result);
    }

    /** update(measurement, policy, result) under \a executionPolicy, as update(executionPolicy,
     * measurement, policy) runs.
     */
    template <ExecutionPolicy P, internal::WeighsPointsOrModes M, typename Policy, typename ResultAllocator>
    [[nodiscard]] std::expected<void, NumericError>
    update(
        P && executionPolicy,
        M const & measurement,
        Policy const & policy,
        RbParticleFilterUpdate<Scalar, ResultAllocator> & result
    )
        requires(!Shared)
    {
        static_assert(
            !internal::hasOwnLikelihood<M>,
            "a measurement weighted by its own logLikelihood() has no branches to reduce, so it takes no policy"
        );
        static_assert(
            Switching || !internal::isByModePart<M>,
            "a measurement per value of a mode axis, byMode<Axis>(), updates the modes of a hybrid, so it takes a "
            "filter "
            "whose points each hold one, under a switching model"
        );
        m_recorded = false;
        // Weights the caller left undefined fail the update before any particle is conditioned.
        if (auto const total = m_state.logTotalWeight(executionPolicy); !total)
        {
            return std::unexpected{total.error()};
        }
        // A gate's threshold is computed once here, not once per particle.
        auto const & reducing = internal::withThresholdsFor<Scalar>(policy, measurement, m_state.space());
        if constexpr (Switching && internal::dependsOnMode<M>)
        {
            // Each mode's measurement holds its own noise component, so the recursion resolves it.
            return updateParticles(
                std::forward<P>(executionPolicy),
                [&] {
                    return m_steps.template emptyGivenUpdate<M, Space_, Path_>(get_allocator(), modeCount());
                },
                [&](auto & hybrid, auto const & sampled, auto & scratch, auto & one) {
                    using Value = std::remove_cvref_t<decltype(sampled)>;
                    return m_steps.updateWith(
                        scratch,
                        hybrid,
                        measurement,
                        GivenBlock<Space_, Path_, Value>{m_state.space(), sampled},
                        reducing,
                        one
                    );
                },
                result
            );
        }
        else if constexpr (Switching)
        {
            auto const f = internal::BlockGivenMeasurement<Scalar_, Space_, Path_, M>{m_state.space(), measurement};
            return updateParticles(
                std::forward<P>(executionPolicy),
                [&] {
                    return m_steps.template emptyGivenUpdate<M, Space_, Path_>(get_allocator(), modeCount());
                },
                [&](auto & hybrid, auto const & sampled, auto & scratch, auto & one) {
                    return m_steps.updateGivenWith(scratch, hybrid, f, sampled, reducing, one);
                },
                result
            );
        }
        else
        {
            auto const updated = internal::updateGivenEach(
                executionPolicy,
                m_state.points(),
                m_state.m_conditionals,
                measurement,
                reducing,
                internal::PointLikelihoodsAccess::points(result),
                m_posterior,
                m_batch
            );
            if (!updated)
            {
                return std::unexpected{updated.error()};
            }
            return finish(std::forward<P>(executionPolicy), result);
        }
    }

    /** Moves each particle and its %Gaussian forward by \a dt with the measurement in hand,
     * drawing the particle's new value from a proposal that uses \a measurement, and updates by it,
     * in one call (decisions.md [particle-steps]).
     *
     * For a measurement a Kalman update takes, observed with a method, each particle's propagation
     * over the whole state, as propagate() makes it, is updated by the measurement's method, and
     * the particle draws its new value from that update's marginal on the sampled block rather
     * than from the propagation's. Its weight is multiplied by the propagation's marginal density
     * over the update's at the draw, which corrects for the proposal; the rest of the state is
     * conditioned on the draw under the propagation, as propagate() conditions it, and update()
     * then runs. With SharedCovariance the proposal is still each particle's own, and the rest's
     * conditioning is shared, as in propagate(). This is the optimal importance function of
     * \ref DoucetGodsill2000 "Doucet, Godsill, and Andrieu (2000)" for a measurement affine in the
     * state with additive %Gaussian noise, and an approximation of it otherwise. The measurement's
     * noise must be one %Gaussian, and the propagation's marginal on the sampled block positive
     * definite.
     *
     * Under a switching model each particle draws its mode as propagate() does, and its value from
     * that mode's proposal; the weight's correction is the mixture over the modes of the
     * propagations' marginal densities over the mixture of their proposals', so every mode's
     * proposal is computed.
     *
     * A measurement known only by its likelihood of the sampled block (a model with
     * logLikelihood(g)) takes no proposal: the step is propagate() followed by update(), with the
     * same draws.
     *
     * The filter keeps a record of the step, which metropolisMove() reads; propagate(), update(),
     * and setState() end it. \a inputs are passed as in propagate().
     *
     * An uncertain input, a %Gaussian given for an input of the model, is carried rather than drawn
     * (decisions.md [carried-inputs]): the input is appended to the state's blocks and to each
     * particle's %Gaussian over the rest, independent of it, and the step above runs over that
     * state, with the model's other inputs, constant over the step, and with the measurement, which
     * may read the input by its tag; each particle then keeps its %Gaussian's marginal on the rest.
     * The rest conditioned on the drawn block carries the input's correlation with the process
     * noise into the measurement, the dependence \f$ \mathrm{E}[w_{k-1} e_k^T] \ne 0 \f$ that
     * \ref Saha2012 "Saha and Gustafsson (2012)" name type II, and the step is the marginalized
     * particle filter of \ref Schon2005 "Schön, Gustafsson, and Nordlund (2005)" over the state
     * with the input appended (decisions.md [filled-in-details]). A fixed-step model that holds its
     * \f$ Q \f$ keeps it, padded with zeros on the input. A switching model's hybrids take no
     * carried input; such a step keeps no record for metropolisMove(), and auxiliaryStep() takes a
     * model's sure inputs alone.
     *
     * \returns what update() returns, with the log-likelihood the sum of the proposal's
     * correction's and the update's logarithms, or an error with the state unchanged: the
     * WeightError of prior weights that define no distribution, NumericError::NotPositiveDefinite
     * if at some particle the propagation's or the proposal's marginal on the sampled block is not
     * positive definite, or the error of a particle's update of its propagation. An error of the
     * update itself, after the particles moved, leaves them moved and weighted as the proposal
     * leaves them, which represent the propagation.
     */
    template <internal::WeighsPointsOrModes M, std::uniform_random_bit_generator G, typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] std::expected<UpdateType, NumericError>
    step(TimeStep<Scalar_> auto const & dt, M const & measurement, G & rng, Inputs const &... inputs)
    {
        return step(execution::sequential, dt, measurement, rng, inputs...);
    }

    /** step(dt, measurement, rng, inputs...) under \a policy: every particle's draws are taken
     * first, in order, and the particles then move as a for-each, so the result is Sequential's
     * (see \ref Execution).
     */
    template <
        ExecutionPolicy P,
        internal::WeighsPointsOrModes M,
        std::uniform_random_bit_generator G,
        typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] std::expected<UpdateType, NumericError>
    step(P && policy, TimeStep<Scalar_> auto const & dt, M const & measurement, G & rng, Inputs const &... inputs)
    {
        Scalar_ const interval = internal::toScalarTime<Scalar_>(dt);
        return intoNewResult([&](UpdateType & result) {
            if constexpr (CarriesInputs<Inputs...>)
            {
                return stepCarrying(std::forward<P>(policy), measurement, result, rng, interval, inputs...);
            }
            else
            {
                return stepWith<false>(policy, measurement, rng, overInterval(interval, inputs...), result);
            }
        });
    }

    /** One step of the fixed-step model with the measurement in hand, as
     * step(dt, measurement, rng, inputs...) takes one, with the model's cached \f$ Q \f$.
     */
    template <internal::WeighsPointsOrModes M, std::uniform_random_bit_generator G, typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithSteps<Inputs...>)
    [[nodiscard]] std::expected<UpdateType, NumericError>
    step(M const & measurement, G & rng, Inputs const &... inputs)
    {
        return step(execution::sequential, measurement, rng, inputs...);
    }

    /** step(measurement, rng, inputs...) with a fixed-step model, under \a policy. */
    template <
        ExecutionPolicy P,
        internal::WeighsPointsOrModes M,
        std::uniform_random_bit_generator G,
        typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithSteps<Inputs...>)
    [[nodiscard]] std::expected<UpdateType, NumericError>
    step(P && policy, M const & measurement, G & rng, Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        return intoNewResult([&](UpdateType & result) {
            if constexpr (CarriesInputs<Inputs...>)
            {
                return stepCarrying(std::forward<P>(policy), measurement, result, rng, Scalar_(0), inputs...);
            }
            else
            {
                return stepWith<false>(policy, measurement, rng, overFixedStep(inputs...), result);
            }
        });
    }

    /** One step of the auxiliary particle filter of \ref Pitt1999 "Pitt and Shephard (1999)":
     * step(), with each particle's weight first multiplied by how well it is about to explain
     * \a measurement, and the filter's upkeep run, before the particles move
     * (decisions.md [particle-steps]).
     *
     * The first stage multiplies each weight by the particle's look-ahead likelihood, the
     * likelihood \f$ \mathcal{N}(z; \hat z, S) \f$ of the observation under the update of its
     * propagation over the whole state by the measurement's method. maintain() then runs the upkeep
     * the filter holds, which is where the caller's resampling takes place. The particles are then
     * propagated again and move as in step(), and each weight is divided by the look-ahead
     * likelihood of the particle it moved from. The filter resamples nowhere else. Look-ahead
     * likelihoods that are all zero leave the first stage out. The measurement must be one a
     * Kalman update takes, observed with a method, and without a switching model.
     *
     * \returns as step() does, with the log-likelihood the sum of the two stages' logarithms; a
     * failure in the second stage leaves the particles as the first stage and the upkeep left them
     */
    template <internal::WeighsPointsOrModes M, std::uniform_random_bit_generator G, typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] std::expected<UpdateType, NumericError>
    auxiliaryStep(TimeStep<Scalar_> auto const & dt, M const & measurement, G & rng, Inputs const &... inputs)
    {
        return auxiliaryStep(execution::sequential, dt, measurement, rng, inputs...);
    }

    /** auxiliaryStep(dt, measurement, rng, inputs...) under \a policy, as step() runs under one. */
    template <
        ExecutionPolicy P,
        internal::WeighsPointsOrModes M,
        std::uniform_random_bit_generator G,
        typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] std::expected<UpdateType, NumericError>
    auxiliaryStep(
        P && policy,
        TimeStep<Scalar_> auto const & dt,
        M const & measurement,
        G & rng,
        Inputs const &... inputs
    )
    {
        rejectCarriedInputs<Inputs...>();
        Scalar_ const interval = internal::toScalarTime<Scalar_>(dt);
        return intoNewResult([&](UpdateType & result) {
            return stepWith<true>(policy, measurement, rng, overInterval(interval, inputs...), result);
        });
    }

    /** One auxiliary step of the fixed-step model, as auxiliaryStep(dt, measurement, rng, inputs...)
     * takes one, with the model's cached \f$ Q \f$.
     */
    template <internal::WeighsPointsOrModes M, std::uniform_random_bit_generator G, typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithSteps<Inputs...>)
    [[nodiscard]] std::expected<UpdateType, NumericError>
    auxiliaryStep(M const & measurement, G & rng, Inputs const &... inputs)
    {
        return auxiliaryStep(execution::sequential, measurement, rng, inputs...);
    }

    /** auxiliaryStep(measurement, rng, inputs...) with a fixed-step model, under \a policy. */
    template <
        ExecutionPolicy P,
        internal::WeighsPointsOrModes M,
        std::uniform_random_bit_generator G,
        typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithSteps<Inputs...>)
    [[nodiscard]] std::expected<UpdateType, NumericError>
    auxiliaryStep(P && policy, M const & measurement, G & rng, Inputs const &... inputs)
    {
        rejectCarriedInputs<Inputs...>();
        internal::rejectTimeStep<Inputs...>();
        return intoNewResult([&](UpdateType & result) {
            return stepWith<true>(policy, measurement, rng, overFixedStep(inputs...), result);
        });
    }

    /** As step(dt, measurement, rng, inputs...), but into \a result, whose storage is reused, as
     * update(measurement, result) reuses it: steps into a result kept across them allocate nothing
     * once they have held as many particles.
     *
     * \returns nothing, or the error step(dt, measurement, rng, inputs...) would return
     */
    template <
        internal::WeighsPointsOrModes M,
        typename ResultAllocator,
        std::uniform_random_bit_generator G,
        typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] std::expected<void, NumericError>
    step(
        TimeStep<Scalar_> auto const & dt,
        M const & measurement,
        RbParticleFilterUpdate<Scalar, ResultAllocator> & result,
        G & rng,
        Inputs const &... inputs
    )
    {
        return step(execution::sequential, dt, measurement, result, rng, inputs...);
    }

    /** step(dt, measurement, result, rng, inputs...) under \a policy. */
    template <
        ExecutionPolicy P,
        internal::WeighsPointsOrModes M,
        typename ResultAllocator,
        std::uniform_random_bit_generator G,
        typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] std::expected<void, NumericError>
    step(
        P && policy,
        TimeStep<Scalar_> auto const & dt,
        M const & measurement,
        RbParticleFilterUpdate<Scalar, ResultAllocator> & result,
        G & rng,
        Inputs const &... inputs
    )
    {
        Scalar_ const interval = internal::toScalarTime<Scalar_>(dt);
        if constexpr (CarriesInputs<Inputs...>)
        {
            return stepCarrying(std::forward<P>(policy), measurement, result, rng, interval, inputs...);
        }
        else
        {
            return stepWith<false>(policy, measurement, rng, overInterval(interval, inputs...), result);
        }
    }

    /** As step(measurement, rng, inputs...) with a fixed-step model, but into \a result. */
    template <
        internal::WeighsPointsOrModes M,
        typename ResultAllocator,
        std::uniform_random_bit_generator G,
        typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithSteps<Inputs...>)
    [[nodiscard]] std::expected<void, NumericError>
    step(
        M const & measurement,
        RbParticleFilterUpdate<Scalar, ResultAllocator> & result,
        G & rng,
        Inputs const &... inputs
    )
    {
        return step(execution::sequential, measurement, result, rng, inputs...);
    }

    /** step(measurement, result, rng, inputs...) with a fixed-step model, under \a policy. */
    template <
        ExecutionPolicy P,
        internal::WeighsPointsOrModes M,
        typename ResultAllocator,
        std::uniform_random_bit_generator G,
        typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithSteps<Inputs...>)
    [[nodiscard]] std::expected<void, NumericError>
    step(
        P && policy,
        M const & measurement,
        RbParticleFilterUpdate<Scalar, ResultAllocator> & result,
        G & rng,
        Inputs const &... inputs
    )
    {
        internal::rejectTimeStep<Inputs...>();
        if constexpr (CarriesInputs<Inputs...>)
        {
            return stepCarrying(std::forward<P>(policy), measurement, result, rng, Scalar_(0), inputs...);
        }
        else
        {
            return stepWith<false>(policy, measurement, rng, overFixedStep(inputs...), result);
        }
    }

    /** As auxiliaryStep(dt, measurement, rng, inputs...), but into \a result, whose storage is
     * reused, as step(dt, measurement, result, rng, inputs...) reuses it.
     */
    template <
        internal::WeighsPointsOrModes M,
        typename ResultAllocator,
        std::uniform_random_bit_generator G,
        typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] std::expected<void, NumericError>
    auxiliaryStep(
        TimeStep<Scalar_> auto const & dt,
        M const & measurement,
        RbParticleFilterUpdate<Scalar, ResultAllocator> & result,
        G & rng,
        Inputs const &... inputs
    )
    {
        return auxiliaryStep(execution::sequential, dt, measurement, result, rng, inputs...);
    }

    /** auxiliaryStep(dt, measurement, result, rng, inputs...) under \a policy. */
    template <
        ExecutionPolicy P,
        internal::WeighsPointsOrModes M,
        typename ResultAllocator,
        std::uniform_random_bit_generator G,
        typename... Inputs>
        requires(!isFixedStep<Model_>)
    [[nodiscard]] std::expected<void, NumericError>
    auxiliaryStep(
        P && policy,
        TimeStep<Scalar_> auto const & dt,
        M const & measurement,
        RbParticleFilterUpdate<Scalar, ResultAllocator> & result,
        G & rng,
        Inputs const &... inputs
    )
    {
        rejectCarriedInputs<Inputs...>();
        Scalar_ const interval = internal::toScalarTime<Scalar_>(dt);
        return stepWith<true>(policy, measurement, rng, overInterval(interval, inputs...), result);
    }

    /** As auxiliaryStep(measurement, rng, inputs...) with a fixed-step model, but into \a result. */
    template <
        internal::WeighsPointsOrModes M,
        typename ResultAllocator,
        std::uniform_random_bit_generator G,
        typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithSteps<Inputs...>)
    [[nodiscard]] std::expected<void, NumericError>
    auxiliaryStep(
        M const & measurement,
        RbParticleFilterUpdate<Scalar, ResultAllocator> & result,
        G & rng,
        Inputs const &... inputs
    )
    {
        return auxiliaryStep(execution::sequential, measurement, result, rng, inputs...);
    }

    /** auxiliaryStep(measurement, result, rng, inputs...) with a fixed-step model, under \a policy. */
    template <
        ExecutionPolicy P,
        internal::WeighsPointsOrModes M,
        typename ResultAllocator,
        std::uniform_random_bit_generator G,
        typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithSteps<Inputs...>)
    [[nodiscard]] std::expected<void, NumericError>
    auxiliaryStep(
        P && policy,
        M const & measurement,
        RbParticleFilterUpdate<Scalar, ResultAllocator> & result,
        G & rng,
        Inputs const &... inputs
    )
    {
        rejectCarriedInputs<Inputs...>();
        internal::rejectTimeStep<Inputs...>();
        return stepWith<true>(policy, measurement, rng, overFixedStep(inputs...), result);
    }

    /** Moves each particle by one Metropolis-Hastings step that leaves the posterior as it is, the
     * move of the resample-move algorithm of \ref Gilks2001 "Gilks and Berzuini (2001)", as
     * ParticleFilter::metropolisMove() does (decisions.md [particle-steps]).
     *
     * It follows the step() or auxiliaryStep() that brought the particles to the present time, and
     * is given the same \a measurement; the filter's record of that step holds each particle's
     * propagation over the whole state and its proposal. Between the two the particles may be
     * resampled once, and not otherwise changed. Each particle proposes a new value from its
     * proposal, conditions the rest of the state on it under its propagation, and updates the rest
     * by \a measurement, as step() does; it takes the new value and %Gaussian with probability
     * \f$ \min(1, w' / w) \f$, the ratio of the proposed value's weight factor to the present
     * one's. The weights are unchanged. It may be called again for another sweep. Not under a
     * switching model.
     *
     * \returns the number of particles that moved
     */
    template <internal::WeighsPointsOrModes M, std::uniform_random_bit_generator G>
    [[nodiscard]] Eigen::Index
    metropolisMove(M const & measurement, G & rng)
    {
        return metropolisMove(execution::sequential, measurement, rng);
    }

    /** metropolisMove(measurement, rng) under \a policy: every particle's draws are taken first, in
     * order, and the proposals are then made and updated as for-eaches, so the result is
     * Sequential's to rounding (see \ref Execution).
     */
    template <ExecutionPolicy P, internal::WeighsPointsOrModes M, std::uniform_random_bit_generator G>
    [[nodiscard]] Eigen::Index
    metropolisMove(P && policy, M const & measurement, G & rng)
    {
        static_assert(!Switching, "a Metropolis move of hybrid particles is not supported");
        if constexpr (!Switching)
        {
            return moveByMetropolis(policy, measurement, rng);
        }
        else
        {
            return 0;
        }
    }

private:

    /** The constructor the public ones forward to: each argument by rvalue reference, so that the model moves
     * once, from the public constructor's parameter into the steps (decisions.md [moved-models]).
     */
    RbParticleFilter(
        std::in_place_t,
        Model_ && model,
        StateType && state,
        MethodFor<Model_, Method_> && method,
        Upkeep_ && upkeep
    )
        : UpkeepBase{std::move(upkeep)}
        , m_steps{std::move(model), std::move(method), state.get_allocator()}
        , m_state{std::move(state)}
        , m_posterior{m_state.m_conditionals, m_state.get_allocator()}
        , m_normals(ScalarAllocator(m_state.get_allocator()))
        , m_moved(ScalarAllocator(m_state.get_allocator()))
        , m_batch(ScalarAllocator(m_state.get_allocator()))
        , m_ratios(ScalarAllocator(m_state.get_allocator()))
        , m_lookAheads(ScalarAllocator(m_state.get_allocator()))
        , m_held(ScalarAllocator(m_state.get_allocator()))
        , m_spare(ScalarAllocator(m_state.get_allocator()))
        , m_record(ScalarAllocator(m_state.get_allocator()))
        , m_candidates{m_state.m_conditionals, m_state.get_allocator()}
        , m_candidateResult{m_state.get_allocator()}
    {
        assertModelPartitions(m_state);
        reserveScratch();
    }

    using ScalarAllocator = internal::ReBound<Allocator_, Scalar_>;  ///< allocates the draw scratch

    /** Asserts that the process model's writes, or every mode's under a switching model, partition
     * \a state's space: the check of the constructor and of setState().
     */
    void
    assertModelPartitions([[maybe_unused]] StateType const & state) const
    {
        // A static block's partition of the rest held at compile time, where StaticBlock was decided.
        if constexpr (!StaticBlock)
        {
            internal::assertPartitions(
                m_steps.model(),
                state.space(),
                Switching ? "every mode's process model must write every coordinate of the state space once"
                          : "the process model must write every coordinate of the state space once"
            );
        }
    }

    /** \returns the number of modes of a hybrid particle */
    [[nodiscard]] Eigen::Index
    modeCount() const
        requires Switching
    {
        return m_steps.modeSpace().cardinality();
    }

    /** Moves the particles by the process model, \a step forward, with \a inputs: the body of
     * propagate(policy, dt, rng, inputs...) without a switching model.
     */
    template <typename P, typename G, typename... Inputs>
    PropagationResult
    propagateOne(P && policy, G & rng, Scalar_ step, Inputs const &... inputs)
    {
        auto const call = internal::modelWith(std::cref(m_steps.model()), inputs...);
        auto const resolved = internal::resolveProcess(call, m_state.space());
        return std::apply(
            [&](auto const &... uncertain) {
                return moveParticles(
                    std::forward<P>(policy),
                    rng,
                    internal::particleNoise(resolved.template noise<Scalar_>(step)),
                    [&] {
                        // A batched model's step evaluates batches (ProcessStepValues); an unbatched one's is the call
                        // alone, as before staging, so that its path is unchanged (decisions.md [batched-functions]).
                        using R = std::remove_cvref_t<decltype(resolved)>;
                        // One whose function writes its Hessians hands them on through it too (decisions.md
                        // [second-order-methods]).
                        if constexpr (R::BatchedFunction || R::WritesHessians)
                        {
                            return internal::ProcessStepValues<R, std::remove_cvref_t<decltype(step)>>{resolved, step};
                        }
                        else
                        {
                            return [&](auto const & x, auto const &... in) {
                                return resolved.propagateValue(x, step, in...);
                            };
                        }
                    }(),
                    internal::inputOf(uncertain)...
                );
            },
            resolved.inputs()
        );
    }

    /** Moves the particles by the fixed-step model's step, with \a inputs: the body of
     * propagate(policy, rng, inputs...) without a switching model.
     */
    template <typename P, typename G, typename... Inputs>
    PropagationResult
    propagateOneFixed(P && policy, G & rng, Inputs const &... inputs)
    {
        auto const & model = m_steps.model();
        auto const call = internal::modelWith(std::cref(model.model()), inputs...);
        auto const resolved = internal::resolveProcess(call, m_state.space());
        return std::apply(
            [&](auto const &... uncertain) {
                return moveParticles(
                    std::forward<P>(policy),
                    rng,
                    internal::particleNoise(model.noise()),
                    [&] {
                        // A batched model's step evaluates batches (ProcessStepValues); an unbatched one's is the call
                        // alone, as before staging, so that its path is unchanged (decisions.md [batched-functions]).
                        using R = std::remove_cvref_t<decltype(resolved)>;
                        // One whose function writes its Hessians hands them on through it too (decisions.md
                        // [second-order-methods]).
                        if constexpr (R::BatchedFunction || R::WritesHessians)
                        {
                            return internal::ProcessStepValues<R, std::remove_cvref_t<decltype(model.timeStep())>>{
                                resolved,
                                model.timeStep()
                            };
                        }
                        else
                        {
                            return [&](auto const & x, auto const &... in) {
                                return resolved.propagateValue(x, model.timeStep(), in...);
                            };
                        }
                    }(),
                    internal::inputOf(uncertain)...
                );
            },
            resolved.inputs()
        );
    }

    /** \returns the whole state propagated given a particle at \a sampled with \a conditional over the
     * rest, through \a propagate (the whole state's step) by \a method with \a inputs, with the
     * process noise \a noise, as the form adds it, its factors in the order \a order; or the form's error
     */
    template <
        typename M,
        typename Noise,
        typename Propagate,
        typename SampledVector,
        typename Order,
        typename... Inputs>
    [[nodiscard]] typename RbForm::template OutcomeIn<Order>
    propagateWhole(
        M const & method,
        Noise const & noise,
        Propagate const & propagate,
        SampledVector const & sampled,
        RestGaussian const & conditional,
        Order const & order,
        Inputs const &... inputs
    ) const
    {
        auto const & split = m_state.m_split;
        auto const f = internal::PointGivenStep<Propagate, std::remove_cvref_t<decltype(split)>, SampledVector>{
            propagate,
            split,
            sampled
        };
        return RbForm::step(method, f, m_state.space(), conditional, noise, order, inputs...);
    }

    /** Moves each particle's value and hybrid forward: the body of every form of propagate() under a
     * switching model. \a stepOf(model, method, propagateBy) calls \a propagateBy(method, noise,
     * propagate, inputs...) with one mode's propagation method, which is the model's own where it
     * carries one and the filter's otherwise [switching-models], process noise, whole state's step,
     * and uncertain inputs.
     *
     * The standard normal draws are taken first, one vector per particle, and then one uniform draw per particle. Then,
     * the particles a for-each under \a policy, each mode's component is mixed through the chain as
     * ImmRecursion::propagate() mixes it, a mode is drawn from the propagated mode probabilities with the uniform draw,
     * and the whole state is propagated given the particle through each mode's model, the drawn mode's first. The
     * particle's new value is drawn from the drawn mode's propagation, every mode's %Gaussian over the
     * rest is conditioned on it, and every mode's probability is multiplied by the density of the
     * draw under that mode's propagation. The new hybrids are built in the posterior store and swapped
     * in once every particle has moved, when \a Commit; otherwise they and the new values are left in
     * scratch for commitProposals().
     *
     * When \a Guided, step()'s proposal: each reachable mode's propagation is updated by
     * \a measurement, the value is drawn from the drawn mode's update's marginal on the sampled block
     * rather than its propagation's, and the log of the mixture over the modes of the propagations'
     * marginal densities at the draw over the mixture of the updates' is written to the ratio
     * scratch, the mixtures weighted by the propagated mode probabilities.
     *
     * \returns nothing, or NotPositiveDefinite if a mode the chain reaches propagates the sampled block
     * with a covariance that is not positive definite, or its update leaves one, or the error of a
     * mode's update or, for factors, of its propagation, with the state unchanged
     */
    template <
        bool Guided = false,
        bool Commit = true,
        typename P,
        typename G,
        typename Chain,
        typename StepOf,
        typename M = int>
    [[nodiscard]] std::expected<void, NumericError>
    moveHybridParticles(
        P && policy,
        G & rng,
        Chain const & chain,
        StepOf const & stepOf,
        [[maybe_unused]] M const * measurement = nullptr
    )
    {
        using SampledSpace = typename StateType::SampledSpace;
        using BlockSamples = SampleSet<SampledSpace, Scalar_>;
        using BlockNormals = SampleSet<DifferenceSpace<SampledSpace>, Scalar_>;
        using SampledVector = typename Moments<SampledSpace, Scalar_>::VectorType;
        using RestVector = typename Moments<RestSpace, Scalar_>::VectorType;
        using ComponentType = typename ConditionalType::ComponentType;
        using ModesType = typename ConditionalType::ModesType;
        constexpr int SampledValues = valueDimensionAtCompileTime<SampledSpace>;
        constexpr Scalar_ none = -Eigen::NumTraits<Scalar_>::infinity();
        m_recorded = false;
        auto const & split = m_state.m_split;
        BlockRows const rows = split.sampledRows();
        Eigen::Index const count = m_state.size();
        Eigen::Index const normalSize = split.sampledDifferenceRows().size;
        m_normals.resize(std::size_t(normalSize * count));
        auto z = Eigen::Map<BlockNormals>{m_normals.data(), normalSize, count};
        internal::fillStandardNormal(z, rng);
        m_moved.resize(std::size_t(rows.size * count));
        auto moved = Eigen::Map<BlockSamples>{m_moved.data(), rows.size, count};
        if (m_posterior.size() != count)
        {
            m_posterior = m_state.m_conditionals;
        }
        auto const & model = m_steps.model();
        auto const & transitions = chain.matrix();
        // Under the identity chain, each mode starts from its own component, as ImmRecursion's does.
        bool const mixes = !transitions.isIdentity(Scalar_(0));
        Eigen::Index const modes = modeCount();
        using Weights = Eigen::Array<Scalar_, Eigen::Dynamic, 1>;
        m_ratios.resize(std::size_t(count));
        m_lookAheads.resize(std::size_t(count));
        auto ratios = Eigen::Map<Weights>{m_ratios.data(), count};
        auto uniforms = Eigen::Map<Weights>{m_lookAheads.data(), count};
        auto uniform = std::uniform_real_distribution<Scalar_>{};
        for (Eigen::Index i = 0; i < count; ++i)
        {
            uniforms(i) = uniform(rng);
        }
        // Factors are made in the order their conditioning reads, so that they are factored once, but for a proposal,
        // which is an update of the whole state in its own.
        auto const order = [&] {
            if constexpr (Guided)
            {
                return internal::StateOrder{};
            }
            else
            {
                return WholeForm::orderOf(split);
            }
        }();
        using Propagated = typename RbForm::template OutcomeIn<std::remove_cvref_t<decltype(order)>>;
        auto failure = internal::FirstError{};
        // Moves particle i, with room for a value per mode of each kind.
        using ModeArray = typename ModesType::ArrayType;
        auto const moveOne = [&](Eigen::Index i,
                                 ModeArray & logMixing,
                                 ModeArray & logLikelihoods,
                                 [[maybe_unused]] ModeArray & logProposals) {
            auto const & prior = m_state.m_conditionals.conditional(i);
            auto & posterior = m_posterior.conditional(i);
            SampledVector const sampled = m_state.particle(i);
            ModesType propagatedModes = mixes ? Emrys::propagate(prior.modes(), chain) : prior.modes();
            auto const logTotal = propagatedModes.logTotalWeight();
            if (!logTotal)
            {
                failure.set(logTotal.error());
                return;
            }
            Eigen::Index const drawn = internal::indexAt(
                modes,
                [&](Eigen::Index m) {
                    return Eigen::numext::exp(propagatedModes.logWeight(m) - *logTotal);
                },
                uniforms(i)
            );
            logLikelihoods.setConstant(none);
            logProposals.setConstant(none);
            for (Eigen::Index pass = 0; pass < modes; ++pass)
            {
                // The drawn mode first, since every mode is conditioned on its draw.
                Eigen::Index const j = pass == 0 ? drawn : (pass - 1 < drawn ? pass - 1 : pass);
                bool const reachable = propagatedModes.logWeight(j) > none;
                auto const propagateFrom = [&](ComponentType const & start) {
                    auto propagated = std::optional<Propagated>{};
                    model.visit(j, m_steps.method(), [&](auto const & mode, auto const & modeMethod) {
                        propagated.emplace(stepOf(
                            mode,
                            modeMethod,
                            [&](auto const & method, auto const & noise, auto const & propagate, auto const &... in) {
                                return propagateWhole(
                                    method,
                                    internal::wholeNoise<WholeGaussian>(noise),
                                    propagate,
                                    sampled,
                                    start,
                                    order,
                                    in...
                                );
                            }
                        ));
                    });
                    return std::move(*propagated);
                };
                Propagated const outcome = [&] {
                    if (!mixes)
                    {
                        return propagateFrom(prior.conditional(j));
                    }
                    // A mode the chain can't reach starts from its own component, which is never weighted.
                    for (Eigen::Index m = 0; m < modes; ++m)
                    {
                        logMixing(m) = reachable ? Eigen::numext::log(transitions(m, j)) + prior.modes().logWeight(m)
                                                 : (m == j ? Scalar_(0) : none);
                    }
                    ComponentType const mixed = ComponentTraits<ComponentType>::collapse(
                        modes,
                        [&](Eigen::Index m) -> ComponentType const & {
                            return prior.conditional(m);
                        },
                        [&](Eigen::Index m) {
                            return logMixing(m);
                        }
                    );
                    return propagateFrom(mixed);
                }();
                if (!internal::holdsValue(outcome))
                {
                    failure.set(internal::errorOf(outcome));
                    return;
                }
                auto const & propagated = internal::heldValue(outcome);
                auto conditioning = internal::conditionPropagated(split, propagated);
                auto const sampledMean =
                    internal::middleRowsOf<SampledValues>(propagated.mean(), rows.start, rows.size);
                auto mean = internal::uninitialized<RestVector>();
                if constexpr (Guided)
                {
                    // The drawn mode is reachable, so its update is made before the draw.
                    if (reachable)
                    {
                        auto const updated = RbForm::updated(propagated, *measurement);
                        if (!updated)
                        {
                            failure.set(updated.error());
                            return;
                        }
                        auto const & proposal = updated->posterior;
                        auto const marginal = RbForm::sampledMarginal(split, WholeForm::spreadOf(proposal));
                        auto const proposalMean =
                            internal::middleRowsOf<SampledValues>(proposal.mean(), rows.start, rows.size);
                        if (pass == 0)
                        {
                            moved.col(i) = Emrys::plus(split.sampledSpace(), proposalMean, marginal.offsetOf(z.col(i)));
                        }
                        auto const fromProposal = Emrys::minus(split.sampledSpace(), moved.col(i), proposalMean).eval();
                        auto const logProposal = marginal.logDensity(fromProposal);
                        if (!logProposal)
                        {
                            failure.set(logProposal.error());
                            return;
                        }
                        logProposals(j) = *logProposal;
                    }
                }
                else if (pass == 0)
                {
                    internal::drawSampledBlock(split, conditioning, propagated.mean(), z.col(i), moved.col(i), mean);
                }
                auto const offset = Emrys::minus(split.sampledSpace(), moved.col(i), sampledMean).eval();
                if (Guided || pass != 0)
                {
                    mean = Emrys::plus(
                        split.restSpace(),
                        propagated.mean()(split.restIndices()),
                        internal::multiply(conditioning.gain, offset)
                    );
                }
                if (reachable)
                {
                    auto const logDensity = RbForm::sampledLogDensity(split, propagated, conditioning, offset);
                    if (!logDensity)
                    {
                        failure.set(logDensity.error());
                        return;
                    }
                    logLikelihoods(j) = *logDensity;
                }
                posterior.setConditional(
                    j,
                    ComponentType{split.restSpace(), std::move(mean), std::move(conditioning.spread)}
                );
            }
            if constexpr (Guided)
            {
                // The mixtures' weights share the propagated modes' total, which cancels.
                auto target = LogSumExp<Scalar_>{};
                auto proposed = LogSumExp<Scalar_>{};
                for (Eigen::Index m = 0; m < modes; ++m)
                {
                    if (propagatedModes.logWeight(m) > none)
                    {
                        target.add(propagatedModes.logWeight(m) + logLikelihoods(m));
                        proposed.add(propagatedModes.logWeight(m) + logProposals(m));
                    }
                }
                ratios(i) = target.value() - proposed.value();
            }
            else
            {
                ratios(i) = 0;
            }
            // The drawn mode has a finite density, so the posterior modes define a distribution.
            [[maybe_unused]] auto const evidence = propagatedModes.update(logLikelihoods);
            EMRYS_FILTER_ASSERT(evidence && "the draw's mode has a density");
            posterior.setModes(std::move(propagatedModes));
        };
        auto const moveBatch = [&](Eigen::Index begin, Eigen::Index length) {
            auto logMixing = internal::uninitialized<ModeArray>();
            logMixing.resize(modes);
            auto logLikelihoods = internal::uninitialized<ModeArray>();
            logLikelihoods.resize(modes);
            auto logProposals = internal::uninitialized<ModeArray>();
            logProposals.resize(modes);
            for (Eigen::Index i = begin; i < begin + length && !failure.failed(); ++i)
            {
                moveOne(i, logMixing, logLikelihoods, logProposals);
            }
        };
        if constexpr (internal::isSequential<P>)
        {
            moveBatch(Eigen::Index{0}, count);
        }
        else
        {
            internal::forEachBatch(
                std::forward<P>(policy),
                count,
                internal::hybridBatchSize,
                [&](Eigen::Index begin, Eigen::Index length, Eigen::Index) {
                    moveBatch(begin, length);
                }
            );
        }
        if (auto const result = failure.result(); !result)
        {
            return result;
        }
        if constexpr (Commit)
        {
            // The particles and their hybrids change here, so a density of the state is stale.
            m_state.m_stamp.touchValues();
            m_state.m_conditionals.swap(m_posterior);
            m_state.m_particles.setStates(moved);
        }
        return {};
    }

    /** Updates each particle's hybrid where it is by \a updateOne(hybrid, sampled, scratch, oneResult), with a
     * \a oneResult that \a emptyResult() makes and the particles reuse, the particles a for-each under \a policy, then
     * reweights the particles by their
     * evidence as finish() does: the body of every hybrid update but one by a likelihood alone (see
     * internal::updateHybridsGiven()).
     *
     * \returns nothing, or a failed particle's error, the first's under Sequential
     */
    template <typename P, typename EmptyResult, typename UpdateOne, typename ResultAllocator>
    [[nodiscard]] std::expected<void, NumericError>
    updateParticles(
        P && policy,
        EmptyResult const & emptyResult,
        UpdateOne const & updateOne,
        RbParticleFilterUpdate<Scalar, ResultAllocator> & result
    )
    {
        // Each particle's hybrid is updated in place below, so a density of the state is stale.
        m_state.m_stamp.touchValues();
        auto const updated = internal::updateHybridsGiven(
            policy,
            m_steps,
            m_state.points(),
            m_state.m_conditionals,
            internal::PointLikelihoodsAccess::points(result),
            emptyResult,
            updateOne
        );
        if (!updated)
        {
            return updated;
        }
        return finish<false>(std::forward<P>(policy), result);
    }

    /** Reserves the scratch for the particles' capacity, or their number if they have none. */
    void
    reserveScratch()
    {
        Eigen::Index const count = m_state.particles().capacity().value_or(m_state.size());
        m_posterior.reserve(count);
        m_normals.reserve(std::size_t(m_state.sampledDifferenceRows().size * count));
        m_moved.reserve(std::size_t(m_state.sampledRows().size * count));
    }

    /** Whether moveParticles() steps the particles' whole states, each with a covariance of its own, by
     * \a Propagate with \a Inputs in one call of the model's batched function per batch of particles,
     * as a staged propagation does (internal::stagesPropagation, decisions.md [batched-functions]):
     * no cached transition that wholePropagation() takes, and a batched function, which under
     * Linearized writes its Jacobians, with no uncertain input, or under a sigma-point or divided-difference
     * method whose transform runs in stages (internal::stagesPoints) is called once per batch of every
     * particle's points. Particles that hold factors are stepped each by its own call.
     */
    template <typename Propagate, typename... Inputs>
    [[nodiscard]] static consteval bool
    stagesPropagation()
    {
        if constexpr (Shared || Factors || (internal::cachesTransition<Model_> && sizeof...(Inputs) == 0))
        {
            return false;
        }
        else if constexpr (internal::isProcessStepValues<Propagate>)
        {
            using R = std::remove_cvref_t<decltype(std::declval<Propagate const &>().resolved())>;
            if constexpr (std::is_same_v<Method_, methods::Linearized>)
            {
                return sizeof...(Inputs) == 0 && R::BatchedWithJacobians;
            }
            else
            {
                return internal::stagesPoints<Method_> && R::BatchedFunction;
            }
        }
        else
        {
            return false;
        }
    }

    /// stagesPropagation(), a function template since MSVC 19.52 instantiates the discarded branches of a
    /// lambda here for a step that is not a ProcessStepValues
    template <typename Propagate, typename... Inputs>
    static constexpr bool StagesPropagation = stagesPropagation<Propagate, Inputs...>();

    /** Draws each particle's new value from the propagation given it, by \a propagate (the whole
     * state's step) with \a inputs and the process noise \a noise, and conditions the rest on the
     * draw, the particles a for-each under \a policy: the body of every form of propagate(). With a
     * shared covariance and a step that evaluates batches, every particle's mean is moved by its
     * resolved model in batches of the function's batchSize() under Sequential, its input and output
     * in the filter's scratch (internal::forEachBatch(), decisions.md [batched-functions]); with a
     * covariance per particle, where StagesPropagation says so, every particle's mean or sigma points
     * are stepped in batches likewise first, and each particle's transform finishes from its own.
     *
     * \returns nothing, or for factors, with the state unchanged, the error of a particle whose propagation failed, the
     *          first's under Sequential
     */
    template <typename P, typename G, typename Derived, typename Propagate, typename... Inputs>
    PropagationResult
    moveParticles(
        P && policy,
        G & rng,
        Derived const & processNoise,
        Propagate const & propagate,
        Inputs const &... inputs
    )
    {
        using BlockSamples = SampleSet<typename StateType::SampledSpace, Scalar_>;
        using BlockNormals = SampleSet<DifferenceSpace<typename StateType::SampledSpace>, Scalar_>;
        m_recorded = false;
        auto const & space = m_state.space();
        auto const & split = m_state.m_split;
        Eigen::Index const count = m_state.size();
        Eigen::Index const sampledSize = split.sampledRows().size;
        Eigen::Index const normalSize = split.sampledDifferenceRows().size;
        // A static block is not drawn: each particle keeps its value, and its rest is the propagation's.
        Eigen::Index const drawn = StaticBlock ? 0 : count;
        m_normals.resize(std::size_t(normalSize * drawn));
        auto z = Eigen::Map<BlockNormals>{m_normals.data(), normalSize, drawn};
        internal::fillStandardNormal(z, rng);
        // The particles and their Gaussians change below, so a density of the state is stale.
        m_state.m_stamp.touchValues();
        auto & conditionals = m_state.m_conditionals;
        auto const noise = internal::wholeNoise<WholeGaussian>(processNoise);
        // Factors are made in the order their conditioning reads, so that they are factored once.
        auto const order = [&] {
            if constexpr (StaticBlock)
            {
                return internal::StateOrder{};
            }
            else
            {
                return WholeForm::orderOf(split);
            }
        }();
        [[maybe_unused]] auto const propagateGiven = wholePropagation(noise, order, propagate, inputs...);

        m_moved.resize(std::size_t(sampledSize * drawn));
        auto moved = Eigen::Map<BlockSamples>{m_moved.data(), sampledSize, drawn};
        // Where the model moves the block by itself, the block's covariance is the noise's at every particle, so it is
        // factorized once, and the rest is conditioned on no draw. An uncertain input may enter both, and factors are
        // conditioned with no factorization.
        constexpr bool independent = stepsSampledAlone() && !Factors && sizeof...(Inputs) == 0;
        [[maybe_unused]] auto const blockRoot = [&] {
            if constexpr (independent)
            {
                using Types = internal::SplitMatrices<std::remove_cvref_t<decltype(split)>, Scalar_>;
                using SampledMatrix = typename Types::SampledMatrix;
                auto const rows = split.sampledDifferenceRows();
                auto const dense =
                    internal::denseCovariance<typename Moments<Space_, Scalar_>::MatrixType>(processNoise);
                return internal::defaultRoot(
                    SampledMatrix{
                        internal::blockOf<Types::P, Types::P>(dense, rows.start, rows.start, rows.size, rows.size)
                    }
                );
            }
            else
            {
                return internal::NoCache{};
            }
        }();
        // How the rest depends on the block under a propagation's covariance, as the form holds it: conditioned on the
        // block's draw, or, with a block independent of it or a static one known exactly, the rest's own block.
        auto const conditioningOf = [&](auto const & propagated) {
            if constexpr (StaticBlock)
            {
                return WholeForm::restOf(split, WholeForm::spreadOf(propagated));
            }
            else if constexpr (independent)
            {
                auto rest = WholeForm::restOf(split, WholeForm::spreadOf(propagated));
                return internal::IndependentConditioning<
                    std::remove_cvref_t<decltype(blockRoot)>,
                    decltype(rest.spread)>{blockRoot, std::move(rest.spread)};
            }
            else
            {
                return internal::conditionPropagated(split, propagated);
            }
        };
        // Writes particle i's rest mean given the propagation's whole mean, and its draw of the block.
        auto const place = [&]([[maybe_unused]] Eigen::Index i,
                               [[maybe_unused]] auto const & conditioning,
                               auto const & mean,
                               auto && restMean) {
            if constexpr (StaticBlock)
            {
                restMean = mean(split.restIndices());
            }
            else
            {
                internal::drawSampledBlock(split, conditioning, mean, z.col(i), moved.col(i), restMean);
            }
        };
        if constexpr (Shared)
        {
            auto const shared = propagateGiven(m_state.mostProbable());
            if constexpr (Factors)
            {
                if (!shared)
                {
                    return std::unexpected{shared.error()};
                }
            }
            auto const conditioning = conditioningOf(internal::heldValue(shared));
            auto means = conditionals.means();
            if constexpr (internal::isProcessStepValues<Propagate>)
            {
                auto const & resolved = propagate.resolved();
                using R = std::remove_cvref_t<decltype(resolved)>;
                using X = typename R::template Columns<typename R::In, Scalar_>;
                using Y = typename R::template Columns<typename R::Out, Scalar_>;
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
                            Eigen::Index const i = begin + j;
                            resolved.template gatherColumn<Scalar_>(
                                x.col(j),
                                split.assemble(means.col(i), m_state.particle(i)),
                                inputs.mean()...
                            );
                        }
                        resolved.stepBatch(Eigen::Map<X const>{x.data(), inRows, length}, propagate.timeStep(), y);
                        for (Eigen::Index j = 0; j < length; ++j)
                        {
                            Eigen::Index const i = begin + j;
                            auto mean = resolved.scattered(split.assemble(means.col(i), m_state.particle(i)), y.col(j));
                            normalizeValues(space, mean);
                            place(i, conditioning, mean, means.col(i));
                        }
                    }
                );
            }
            else
            {
                internal::forEachIndex(std::forward<P>(policy), count, [&](Eigen::Index i) {
                    auto mean = propagate(split.assemble(means.col(i), m_state.particle(i)), inputs.mean()...);
                    normalizeValues(space, mean);
                    place(i, conditioning, mean, means.col(i));
                });
            }
            conditionals.sharedSpread() = conditioning.spread;
        }
        else
        {
            // Factors are written to scratch, so that a particle that fails leaves the state as it was.
            auto & conditioned = [&]() -> auto & {
                if constexpr (Factors)
                {
                    return m_posterior;
                }
                else
                {
                    return conditionals;
                }
            }();
            [[maybe_unused]] auto const conditionOn = [&](Eigen::Index i, auto const & propagated) {
                auto mean =
                    internal::uninitialized<typename Moments<typename StateType::RestSpace, Scalar_>::VectorType>();
                auto conditioning = conditioningOf(propagated);
                place(i, conditioning, propagated.mean(), mean);
                conditioned.conditional(i) =
                    ConditionalType{split.restSpace(), std::move(mean), std::move(conditioning.spread)};
            };
            if constexpr (StagesPropagation<Propagate, Inputs...> && !std::is_same_v<Method_, methods::Linearized>)
            {
                // Every particle's points are stepped by one call per batch first, and each particle's
                // transform then takes its moments from its own outputs (decisions.md [batched-functions]).
                using SampledVector = typename Moments<typename StateType::SampledSpace, Scalar_>::VectorType;
                using Split = std::remove_cvref_t<decltype(split)>;
                using Step = internal::PointGivenStep<Propagate, Split, SampledVector>;
                using Problem = internal::Transform<Step const, Space_, GaussianParams<RestSpace, Scalar_>, Inputs...>;
                auto const & method = m_steps.method();
                // A point's whole state, assembled from the rest at the point and the particle's value.
                auto const wholeAt = [&](Eigen::Index i, auto const & point) {
                    SampledVector const sampled = m_state.particle(i);
                    return split.assemble(point, sampled);
                };
                auto const staged = internal::evaluatePointsForEach<Scalar_>(
                    policy,
                    method,
                    count,
                    [&](Eigen::Index i, auto const & use) {
                        SampledVector const sampled = m_state.particle(i);
                        auto const f = Step{propagate, split, sampled};
                        use(Problem{internal::SizedOutput{}, f, space, conditionals.conditional(i), inputs...});
                    },
                    m_batch,
                    internal::ProcessColumns<
                        std::remove_cvref_t<decltype(propagate.resolved())>,
                        std::remove_cvref_t<decltype(propagate.timeStep())>,
                        decltype(wholeAt)>{propagate.resolved(), propagate.timeStep(), wholeAt}
                );
                internal::forEachIndex(std::forward<P>(policy), count, [&](Eigen::Index i) {
                    SampledVector const sampled = m_state.particle(i);
                    auto const f = Step{propagate, split, sampled};
                    auto propagated = internal::transformGivenPoints(
                        method,
                        staged.given(i),
                        f,
                        space,
                        conditionals.conditional(i),
                        inputs...
                    );
                    propagated.setCovariance(internal::plusCovariance(propagated.covarianceLower(), noise.covariance));
                    conditionOn(i, propagated);
                });
            }
            else if constexpr (StagesPropagation<Propagate, Inputs...>)
            {
                // Every particle's whole state is stepped by one call per batch first, and each
                // particle's transform then linearizes from its own (decisions.md [batched-functions]).
                auto const & resolved = propagate.resolved();
                auto const wholeAt = [&](Eigen::Index i) {
                    return split.assemble(conditionals.conditional(i).mean(), m_state.particle(i));
                };
                auto const evaluations = internal::evaluateEachForStep<Scalar_>(
                    policy,
                    resolved,
                    Scalar_(propagate.timeStep()),
                    count,
                    wholeAt,
                    m_batch
                );
                internal::forEachIndex(std::forward<P>(policy), count, [&](Eigen::Index i) {
                    using SampledVector = typename Moments<typename StateType::SampledSpace, Scalar_>::VectorType;
                    SampledVector const sampled = m_state.particle(i);
                    auto const & conditional = conditionals.conditional(i);
                    auto const given = evaluations.given(i);
                    auto step =
                        resolved.stepFrom(split.assemble(conditional.mean(), sampled), given.value, given.jacobian);
                    auto const f =
                        internal::PointGivenStep<Propagate, std::remove_cvref_t<decltype(split)>, SampledVector>{
                            propagate,
                            split,
                            sampled
                        };
                    auto propagated = internal::transformGiven(
                        internal::GivenEvaluation<decltype(step.value) const &, decltype(step.jacobian) const &>{
                            step.value,
                            step.jacobian
                        },
                        f,
                        m_state.space(),
                        conditional
                    );
                    propagated.setCovariance(internal::plusCovariance(propagated.covarianceLower(), noise.covariance));
                    conditionOn(i, propagated);
                });
            }
            else if constexpr (Factors)
            {
                m_posterior.resizeLike(conditionals);
                auto failure = internal::FirstError{};
                internal::forEachIndex(std::forward<P>(policy), count, [&](Eigen::Index i) {
                    if (auto const propagated = propagateGiven(i); propagated)
                    {
                        conditionOn(i, *propagated);
                    }
                    else
                    {
                        failure.set(propagated.error());
                    }
                });
                if (auto const result = failure.result(); !result)
                {
                    return result;
                }
                conditionals.swap(m_posterior);
            }
            else if constexpr (independent && internal::cachesTransition<Model_>)
            {
                // Each particle's Gaussian takes the step of the rest alone, by the rest's block of the transition and
                // of the noise, taken once: the rows of the block it is independent of are never formed.
                using RestMatrix = typename ConditionalType::MatrixType;
                using RestForm = internal::RbForm<ConditionalType>;
                auto const & rest = split.restDifferenceIndices();
                internal::RestColumnsOf<ConditionalType, ConditionalType> const transition =
                    m_steps.model().transition()(rest, rest);
                RestMatrix const restNoise =
                    internal::denseCovariance<typename Moments<Space_, Scalar_>::MatrixType>(processNoise)(rest, rest);
                auto const added = internal::wholeNoise<ConditionalType>(restNoise);
                auto const draw =
                    internal::IndependentConditioning<std::remove_cvref_t<decltype(blockRoot)>, internal::NoCache>{
                        blockRoot,
                        {}
                    };
                internal::forEachIndex(std::forward<P>(policy), count, [&](Eigen::Index i) {
                    auto & conditional = conditionals.conditional(i);
                    auto mean = propagate(split.assemble(conditional.mean(), m_state.particle(i)));
                    normalizeValues(space, mean);
                    auto restMean = internal::uninitialized<typename ConditionalType::VectorType>();
                    place(i, draw, mean, restMean);
                    conditional = RestForm::affineStep(
                        split.restSpace(),
                        std::move(restMean),
                        transition,
                        conditional,
                        added,
                        internal::StateOrder{}
                    );
                });
            }
            else
            {
                internal::forEachIndex(std::forward<P>(policy), count, [&](Eigen::Index i) {
                    conditionOn(i, propagateGiven(i));
                });
            }
        }
        if constexpr (!StaticBlock)
        {
            m_state.m_particles.setStates(moved);
        }
        return PropagationResult();
    }

    /** \returns a function of a particle's index that propagates the whole state given the
     * particle, by \a propagate (the whole state's step) with \a inputs and the process noise
     * \a noise, as the form adds it: \f$ F_r P_i F_r^T + Q \f$ under a cached transition without inputs, and a
     * transform by the filter's method otherwise, its factors in the order \a order. Valid while its arguments and the
     * state are.
     */
    template <typename Derived, typename Order, typename Propagate, typename... Inputs>
    [[nodiscard]] auto
    wholePropagation(
        Derived const & noise,
        Order const & order,
        Propagate const & propagate,
        Inputs const &... inputs
    ) const
    {
        using SampledVector = typename Moments<typename StateType::SampledSpace, Scalar_>::VectorType;
        using WholeMoments = Moments<Space_, Scalar_>;
        // The transition's columns for the rest.
        using RestColumns = internal::RestColumnsOf<WholeGaussian, RestGaussian>;
        constexpr bool cached = internal::cachesTransition<Model_> && sizeof...(Inputs) == 0;
        auto restColumns = [&] {
            if constexpr (cached)
            {
                return RestColumns{
                    m_steps.model().transition()(Eigen::placeholders::all, m_state.m_split.restDifferenceIndices())
                };
            }
            else
            {
                return internal::NoTransition{};
            }
        }();
        return [this, &noise, order, &propagate, restColumns = std::move(restColumns), &... held = inputs](
                   Eigen::Index i
               ) -> typename RbForm::template OutcomeIn<Order> {
            auto const & space = m_state.space();
            auto const & split = m_state.m_split;
            SampledVector const sampled = m_state.particle(i);
            auto const & conditional = m_state.m_conditionals.conditional(i);
            if constexpr (cached)
            {
                typename WholeMoments::VectorType mean = propagate(split.assemble(conditional.mean(), sampled));
                normalizeValues(space, mean);
                return RbForm::affineStep(space, std::move(mean), restColumns, conditional, noise, order);
            }
            else
            {
                static_cast<void>(restColumns);
                return propagateWhole(m_steps.method(), noise, propagate, sampled, conditional, order, held...);
            }
        };
    }

    /** \returns a function of a particle's index that gives the whole state propagated given the
     * particle, as wholePropagation() does; with SharedCovariance, with each particle's own mean and
     * the covariance of the heaviest particle's propagation, which every particle shares, as
     * propagate() shares it; for factors, that propagation's error at every index if it failed. Factors are in the
     * state's order, since a proposal updates the whole state.
     */
    template <typename Derived, typename Propagate, typename... Inputs>
    [[nodiscard]] auto
    priorsGiven(Derived const & noise, Propagate const & propagate, Inputs const &... inputs) const
    {
        auto each = wholePropagation(noise, internal::StateOrder{}, propagate, inputs...);
        if constexpr (Shared)
        {
            using WholeMoments = Moments<Space_, Scalar_>;
            Outcome shared = each(m_state.mostProbable());
            return [this, &propagate, shared = std::move(shared), &... held = inputs](Eigen::Index i) -> Outcome {
                if constexpr (Factors)
                {
                    if (!shared)
                    {
                        return std::unexpected{shared.error()};
                    }
                }
                auto const & space = m_state.space();
                typename WholeMoments::VectorType mean = propagate(
                    m_state.m_split.assemble(m_state.m_conditionals.mean(i), m_state.particle(i)),
                    held.mean()...
                );
                normalizeValues(space, mean);
                return WholeGaussian{space, std::move(mean), WholeForm::spreadOf(internal::heldValue(shared))};
            };
        }
        else
        {
            return each;
        }
    }

    /** Whether a step proposes by \a M: a measurement a Kalman update takes, observed with a method,
     * rather than one known by its likelihood alone.
     */
    template <typename M>
    static constexpr bool ProposesBy = !internal::hasOwnLikelihood<M> && requires { requires M::HasMethod; };

    /** \returns the \a stepOf of moveHybridParticles() for every mode's model over \a interval with
     * \a inputs. Valid while its arguments are.
     */
    template <typename... Inputs>
    [[nodiscard]] auto
    modesOverInterval(Scalar_ interval, Inputs const &... inputs) const
    {
        return [this, interval, &... held = inputs](auto const & model, auto const & method, auto const & propagateBy) {
            auto const call = internal::modelWith(std::cref(model), held...);
            auto const resolved = internal::resolveProcess(call, m_state.space());
            return std::apply(
                [&](auto const &... uncertain) {
                    return propagateBy(
                        method,
                        internal::particleNoise(resolved.template noise<Scalar_>(interval)),
                        [&] {
                            // A batched model's step evaluates batches (ProcessStepValues); an unbatched one's is the
                            // call alone, as before staging, so that its path is unchanged (decisions.md
                            // [batched-functions]).
                            using R = std::remove_cvref_t<decltype(resolved)>;
                            // One whose function writes its Hessians hands them on through it too (decisions.md
                            // [second-order-methods]).
                            if constexpr (R::BatchedFunction || R::WritesHessians)
                            {
                                return internal::ProcessStepValues<R, std::remove_cvref_t<decltype(interval)>>{
                                    resolved,
                                    interval
                                };
                            }
                            else
                            {
                                return [&](auto const & x, auto const &... in) {
                                    return resolved.propagateValue(x, interval, in...);
                                };
                            }
                        }(),
                        internal::inputOf(uncertain)...
                    );
                },
                resolved.inputs()
            );
        };
    }

    /** As modesOverInterval(), for every mode's fixed-step model's step with its cached \f$ Q \f$. */
    template <typename... Inputs>
    [[nodiscard]] auto
    modesOverFixedStep(Inputs const &... inputs) const
    {
        return [this, &... held = inputs](auto const & model, auto const & method, auto const & propagateBy) {
            auto const call = internal::modelWith(std::cref(model.model()), held...);
            auto const resolved = internal::resolveProcess(call, m_state.space());
            return std::apply(
                [&](auto const &... uncertain) {
                    return propagateBy(
                        method,
                        internal::particleNoise(model.noise()),
                        [&] {
                            // A batched model's step evaluates batches (ProcessStepValues); an unbatched one's is the
                            // call alone, as before staging, so that its path is unchanged (decisions.md
                            // [batched-functions]).
                            using R = std::remove_cvref_t<decltype(resolved)>;
                            // One whose function writes its Hessians hands them on through it too (decisions.md
                            // [second-order-methods]).
                            if constexpr (R::BatchedFunction || R::WritesHessians)
                            {
                                return internal::ProcessStepValues<R, std::remove_cvref_t<decltype(model.timeStep())>>{
                                    resolved,
                                    model.timeStep()
                                };
                            }
                            else
                            {
                                return [&](auto const & x, auto const &... in) {
                                    return resolved.propagateValue(x, model.timeStep(), in...);
                                };
                            }
                        }(),
                        internal::inputOf(uncertain)...
                    );
                },
                resolved.inputs()
            );
        };
    }

    /** \returns \a over(body) for the process model over \a interval with \a inputs: \a body is
     * called with the process noise, the whole state's step, and the uncertain inputs; under a
     * switching model, with the chain over the interval and the \a stepOf of moveHybridParticles().
     */
    template <typename... Inputs>
    [[nodiscard]] auto
    overInterval(Scalar_ interval, Inputs const &... inputs) const
    {
        if constexpr (Switching)
        {
            return [this, interval, &... held = inputs](auto const & body) {
                auto const chainOverStep = m_steps.model().transition(interval);
                return body(chainOverStep, modesOverInterval(interval, held...));
            };
        }
        else
        {
            return overIntervalOne(interval, inputs...);
        }
    }

    /** overInterval() without a switching model. */
    template <typename... Inputs>
    [[nodiscard]] auto
    overIntervalOne(Scalar_ interval, Inputs const &... inputs) const
    {
        return [this, interval, &... held = inputs](auto const & body) {
            auto const call = internal::modelWith(std::cref(m_steps.model()), held...);
            auto const resolved = internal::resolveProcess(call, m_state.space());
            return std::apply(
                [&](auto const &... uncertain) {
                    return body(
                        internal::particleNoise(resolved.template noise<Scalar_>(interval)),
                        [&](auto const & x, auto const &... in) {
                            return resolved.propagateValue(x, interval, in...);
                        },
                        internal::inputOf(uncertain)...
                    );
                },
                resolved.inputs()
            );
        };
    }

    /** As overInterval(), for the fixed-step model's step with its cached \f$ Q \f$. */
    template <typename... Inputs>
    [[nodiscard]] auto
    overFixedStep(Inputs const &... inputs) const
    {
        if constexpr (Switching)
        {
            return [this, &... held = inputs](auto const & body) {
                return body(m_steps.model().transition(), modesOverFixedStep(held...));
            };
        }
        else
        {
            return overFixedStepOne(inputs...);
        }
    }

    /** overFixedStep() without a switching model. */
    template <typename... Inputs>
    [[nodiscard]] auto
    overFixedStepOne(Inputs const &... inputs) const
    {
        return [this, &... held = inputs](auto const & body) {
            auto const & model = m_steps.model();
            auto const call = internal::modelWith(std::cref(model.model()), held...);
            auto const resolved = internal::resolveProcess(call, m_state.space());
            return std::apply(
                [&](auto const &... uncertain) {
                    return body(
                        internal::particleNoise(model.noise()),
                        [&](auto const & x, auto const &... in) {
                            return resolved.propagateValue(x, model.timeStep(), in...);
                        },
                        internal::inputOf(uncertain)...
                    );
                },
                resolved.inputs()
            );
        };
    }

    /** The body of every step() and auxiliaryStep(), with the process given by \a over (see
     * overInterval()): with \a Auxiliary the first stage, the look-ahead likelihoods and the held
     * upkeep; then the proposal, into scratch; and only then, when the weights are finite, the
     * particles moved and updated, and the record that metropolisMove() reads written.
     */
    template <bool Auxiliary, typename P, typename M, typename G, typename Over, typename ResultAllocator>
    [[nodiscard]] std::expected<void, NumericError>
    stepWith(
        P & policy,
        M const & measurement,
        G & rng,
        Over const & over,
        RbParticleFilterUpdate<Scalar, ResultAllocator> & result
    )
    {
        constexpr bool Guided = ProposesBy<M>;
        static_assert(
            !StaticBlock,
            "a static block keeps each particle's value, so a step has no value to propose: propagate() and update()"
        );
        static_assert(
            !Auxiliary || Guided,
            "an auxiliary step looks ahead by a Kalman update of each particle's propagation: observe the measurement "
            "with a method"
        );
        static_assert(
            !Auxiliary || !Switching,
            "an auxiliary step of hybrid particles is not supported: step() them, or propagate() and update()"
        );
        Scalar_ const infinity = Eigen::NumTraits<Scalar_>::infinity();
        m_recorded = false;
        if (auto const total = m_state.logTotalWeight(policy); !total)
        {
            return std::unexpected{total.error()};
        }
        Scalar_ logFirstStage = 0;
        bool divide = false;
        if constexpr (Auxiliary)
        {
            auto const looked = over([&](auto const & noise, auto const & propagate, auto const &... in) {
                auto const wholeNoise = internal::wholeNoise<WholeGaussian>(noise);
                return lookAhead(policy, measurement, priorsGiven(wholeNoise, propagate, in...));
            });
            if (!looked)
            {
                return std::unexpected{looked.error()};
            }
            using Weights = Eigen::Array<Scalar_, Eigen::Dynamic, 1>;
            auto const lookAheads = Eigen::Map<Weights const>{m_lookAheads.data(), m_state.size()};
            auto const [logSum, accepted] = m_state.reweight(policy, lookAheads);
            if (accepted)
            {
                divide = true;
                logFirstStage = logSum;
                if constexpr (requires { this->maintain(); })
                {
                    [[maybe_unused]] auto const maintained = this->maintain();
                }
            }
            else if (logSum > -infinity || logSum != logSum)
            {
                return std::unexpected{WeightError::NonFinite};
            }
        }
        auto const proposed = [&] {
            if constexpr (Switching)
            {
                return over([&](auto const & chain, auto const & stepOf) {
                    return moveHybridParticles<Guided, false>(policy, rng, chain, stepOf, &measurement);
                });
            }
            else
            {
                return over([&](auto const & noise, auto const & propagate, auto const &... in) {
                    auto const wholeNoise = internal::wholeNoise<WholeGaussian>(noise);
                    return proposeParticles<Guided>(
                        policy,
                        rng,
                        measurement,
                        divide,
                        priorsGiven(wholeNoise, propagate, in...)
                    );
                });
            }
        }();
        if (!proposed)
        {
            return std::unexpected{proposed.error()};
        }
        return commitProposals<Guided>(policy, measurement, divide, logFirstStage, result);
    }

    /** \returns a new result filled by \a fill(result), or its error */
    template <typename Fill>
    [[nodiscard]] std::expected<UpdateType, NumericError>
    intoNewResult(Fill const & fill)
    {
        auto result = UpdateType{get_allocator()};
        if (auto const filled = fill(result); !filled)
        {
            return std::unexpected{filled.error()};
        }
        return result;
    }

    /** Writes each particle's look-ahead likelihood, \f$ \log \mathcal{N}(z; \hat z, S) \f$ of the
     * update by \a measurement of its propagation \a priorOf(i), into the look-ahead scratch, the
     * particles a for-each under \a policy. It checks that the propagation's and the update's
     * marginals on the sampled block are positive definite, as the proposal that follows needs, so
     * that a step that would fail there fails before its first stage changes the weights.
     *
     * \returns nothing, the error of a particle's update, or NotPositiveDefinite
     */
    template <typename P, typename M, typename PriorOf>
    [[nodiscard]] std::expected<void, NumericError>
    lookAhead(P & policy, M const & measurement, PriorOf const & priorOf)
    {
        using Weights = Eigen::Array<Scalar_, Eigen::Dynamic, 1>;
        using SampledDifference = typename Moments<typename StateType::SampledSpace, Scalar_>::DifferenceVectorType;
        auto const & split = m_state.m_split;
        Eigen::Index const count = m_state.size();
        m_lookAheads.resize(std::size_t(count));
        auto lookAheads = Eigen::Map<Weights>{m_lookAheads.data(), count};
        auto const zero = SampledDifference::Zero(split.sampledDifferenceRows().size).eval();
        auto error = internal::FirstError{};
        internal::forEachIndex(policy, count, [&](Eigen::Index i) {
            Outcome const outcome = priorOf(i);
            if (!internal::holdsValue(outcome))
            {
                error.set(internal::errorOf(outcome));
                return;
            }
            WholeGaussian const & prior = internal::heldValue(outcome);
            auto const updated = RbForm::updated(prior, measurement);
            if (!updated)
            {
                error.set(updated.error());
                return;
            }
            auto const hasDensity = [&](WholeGaussian const & whole) {
                return RbForm::sampledMarginal(split, WholeForm::spreadOf(whole)).logDensity(zero).has_value();
            };
            if (!hasDensity(prior) || !hasDensity(updated->posterior))
            {
                error.set(NumericError::NotPositiveDefinite);
                return;
            }
            lookAheads(i) = updated->logLikelihood;
        });
        return error.result();
    }

    /** \returns the length of a particle's record: its propagation's mean and covariance, as the form packs it into a
     * square matrix, its proposal's, and its weight's factor
     */
    [[nodiscard]] Eigen::Index
    recordStride() const
    {
        Eigen::Index const values = valueDimension(m_state.space());
        Eigen::Index const differences = differenceDimension(m_state.space());
        return 2 * (values + differences * differences) + 1;
    }

    /** Writes \a gaussian, over the whole state, to \a column from row \a at: its mean, then its
     * covariance, as the form packs it into a square matrix, column-major.
     */
    template <typename Column>
    void
    writeRecord(Column && column, Eigen::Index at, WholeGaussian const & gaussian) const
    {
        using Matrix = Eigen::Matrix<Scalar_, Eigen::Dynamic, Eigen::Dynamic>;
        Eigen::Index const values = valueDimension(m_state.space());
        Eigen::Index const differences = differenceDimension(m_state.space());
        column.segment(at, values) = gaussian.mean();
        RbForm::pack(
            Eigen::Map<Matrix>{column.data() + at + values, differences, differences},
            WholeForm::spreadOf(gaussian)
        );
    }

    /** \returns the %Gaussian over the whole state that writeRecord() wrote to \a column at \a at */
    template <typename Column>
    [[nodiscard]] WholeGaussian
    readRecord(Column const & column, Eigen::Index at) const
    {
        using WholeMoments = Moments<Space_, Scalar_>;
        using Matrix = Eigen::Matrix<Scalar_, Eigen::Dynamic, Eigen::Dynamic>;
        Eigen::Index const values = valueDimension(m_state.space());
        Eigen::Index const differences = differenceDimension(m_state.space());
        typename WholeMoments::VectorType mean = column.segment(at, values);
        return {
            m_state.space(),
            std::move(mean),
            RbForm::unpacked(Eigen::Map<Matrix const>{column.data() + at + values, differences, differences})
        };
    }

    /** Draws each particle's new value and conditions the rest on it into scratch, with \a priorOf(i)
     * each particle's propagation over the whole state (see priorsGiven()), the particles a
     * for-each under \a policy after every particle's standard normals are drawn, in order: the
     * proposal of step() and of auxiliaryStep()'s second stage.
     *
     * When \a Guided, the propagation is updated by \a measurement, the value drawn from the
     * update's marginal on the sampled block, and the log of the propagation's marginal density
     * over the update's at the draw written to the ratio scratch, and the update's look-ahead
     * likelihood to the look-ahead scratch; otherwise the value is drawn as propagate() draws it,
     * and the ratio is zero. The rest's distribution given the draw, the drawn values, and the
     * record are written to scratch; the state is not changed.
     *
     * \returns nothing, or NotPositiveDefinite if a marginal on the sampled block is not positive
     * definite, or the error of a particle's update or, for factors, of its propagation
     */
    template <bool Guided, typename P, typename G, typename M, typename PriorOf>
    [[nodiscard]] std::expected<void, NumericError>
    proposeParticles(
        P & policy,
        G & rng,
        [[maybe_unused]] M const & measurement,
        [[maybe_unused]] bool divide,
        PriorOf const & priorOf
    )
    {
        using SampledSpace = typename StateType::SampledSpace;
        using BlockSamples = SampleSet<SampledSpace, Scalar_>;
        using BlockNormals = SampleSet<DifferenceSpace<SampledSpace>, Scalar_>;
        using RestVector = typename Moments<RestSpace, Scalar_>::VectorType;
        using Weights = Eigen::Array<Scalar_, Eigen::Dynamic, 1>;
        using Records = Eigen::Matrix<Scalar_, Eigen::Dynamic, Eigen::Dynamic>;
        constexpr int SampledValues = valueDimensionAtCompileTime<SampledSpace>;
        auto const & split = m_state.m_split;
        BlockRows const rows = split.sampledRows();
        BlockRows const differenceRows = split.sampledDifferenceRows();
        Eigen::Index const count = m_state.size();
        Eigen::Index const values = valueDimension(m_state.space());
        Eigen::Index const differences = differenceDimension(m_state.space());
        Eigen::Index const stride = recordStride();
        m_normals.resize(std::size_t(differenceRows.size * count));
        auto z = Eigen::Map<BlockNormals>{m_normals.data(), differenceRows.size, count};
        internal::fillStandardNormal(z, rng);
        m_moved.resize(std::size_t(rows.size * count));
        auto moved = Eigen::Map<BlockSamples>{m_moved.data(), rows.size, count};
        m_ratios.resize(std::size_t(count));
        auto ratios = Eigen::Map<Weights>{m_ratios.data(), count};
        m_lookAheads.resize(std::size_t(count));
        auto lookAheads = Eigen::Map<Weights>{m_lookAheads.data(), count};
        m_record.resize(std::size_t(stride * count));
        auto record = Eigen::Map<Records>{m_record.data(), stride, count};
        m_posterior.resizeLike(m_state.m_conditionals);
        // With a shared covariance the rest is conditioned on every draw by one factorization.
        auto const first = [&] {
            if constexpr (Shared)
            {
                return priorOf(0);
            }
            else
            {
                return 0;
            }
        }();
        if (!internal::holdsValue(first))
        {
            return std::unexpected{internal::errorOf(first)};
        }
        auto const sharedConditioning = [&] {
            if constexpr (Shared)
            {
                return WholeForm::condition(split, WholeForm::spreadOf(internal::heldValue(first)));
            }
            else
            {
                return 0;
            }
        }();
        auto error = internal::FirstError{};
        internal::forEachIndex(policy, count, [&](Eigen::Index i) {
            Outcome const outcome = priorOf(i);
            if (!internal::holdsValue(outcome))
            {
                error.set(internal::errorOf(outcome));
                return;
            }
            WholeGaussian const & prior = internal::heldValue(outcome);
            auto const ownConditioning = [&] {
                if constexpr (Shared)
                {
                    return 0;
                }
                else
                {
                    return WholeForm::condition(split, WholeForm::spreadOf(prior));
                }
            }();
            auto const & conditioning = [&]() -> auto const & {
                if constexpr (Shared)
                {
                    return sharedConditioning;
                }
                else
                {
                    return ownConditioning;
                }
            }();
            auto restMean = internal::uninitialized<RestVector>();
            if constexpr (Guided)
            {
                auto const updated = RbForm::updated(prior, measurement);
                if (!updated)
                {
                    error.set(updated.error());
                    return;
                }
                auto const & proposal = updated->posterior;
                lookAheads(i) = updated->logLikelihood;
                auto const marginal = RbForm::sampledMarginal(split, WholeForm::spreadOf(proposal));
                auto const offset = marginal.offsetOf(z.col(i));
                moved.col(i) = Emrys::plus(
                    split.sampledSpace(),
                    internal::middleRowsOf<SampledValues>(proposal.mean(), rows.start, rows.size),
                    offset
                );
                auto const priorOffset = Emrys::minus(
                                             split.sampledSpace(),
                                             moved.col(i),
                                             internal::middleRowsOf<SampledValues>(prior.mean(), rows.start, rows.size)
                )
                                             .eval();
                auto const logPrior = RbForm::sampledLogDensity(split, prior, conditioning, priorOffset);
                auto const logProposal = marginal.logDensity(offset);
                if (!logPrior || !logProposal)
                {
                    error.set(NumericError::NotPositiveDefinite);
                    return;
                }
                ratios(i) = *logPrior - *logProposal;
                restMean = Emrys::plus(
                    split.restSpace(),
                    prior.mean()(split.restIndices()),
                    internal::multiply(conditioning.gain, priorOffset)
                );
                writeRecord(record.col(i), values + differences * differences, proposal);
            }
            else
            {
                internal::drawSampledBlock(split, conditioning, prior.mean(), z.col(i), moved.col(i), restMean);
                ratios(i) = 0;
                lookAheads(i) = 0;
                writeRecord(record.col(i), values + differences * differences, prior);
            }
            writeRecord(record.col(i), 0, prior);
            if constexpr (Shared)
            {
                m_posterior.means().col(i) = restMean;
            }
            else
            {
                m_posterior.conditional(i) =
                    ConditionalType{split.restSpace(), std::move(restMean), conditioning.spread};
            }
        });
        if constexpr (Shared)
        {
            m_posterior.sharedSpread() = sharedConditioning.spread;
        }
        return error.result();
    }

    /** Puts the proposal that proposeParticles() wrote to scratch in place and updates by
     * \a measurement: multiplies each weight by its ratio, less its look-ahead likelihood when
     * \a divide, moves the particles and their Gaussians, runs update() into \a result, and adds
     * \a logFirstStage and the ratios' log-evidence to its log-likelihood. When the update is
     * accepted, it completes the record that metropolisMove() reads with each particle's weight
     * factor.
     *
     * \returns nothing, WeightError::NonFinite with the state unchanged if the ratios' evidence is
     * not finite, or the update's error, with the particles moved
     */
    template <bool Guided, typename P, typename M, typename ResultAllocator>
    [[nodiscard]] std::expected<void, NumericError>
    commitProposals(
        P & policy,
        M const & measurement,
        bool divide,
        Scalar_ logFirstStage,
        RbParticleFilterUpdate<Scalar, ResultAllocator> & result
    )
    {
        using BlockSamples = SampleSet<typename StateType::SampledSpace, Scalar_>;
        using Weights = Eigen::Array<Scalar_, Eigen::Dynamic, 1>;
        using Records = Eigen::Matrix<Scalar_, Eigen::Dynamic, Eigen::Dynamic>;
        Eigen::Index const count = m_state.size();
        auto const ratios = Eigen::Map<Weights const>{m_ratios.data(), count};
        Scalar_ logCorrection = 0;
        if (Guided || divide)
        {
            auto factors = Eigen::Map<Weights>{m_lookAheads.data(), count};
            if (divide)
            {
                factors = ratios - factors;
            }
            else
            {
                factors = ratios;
            }
            auto const [logSum, accepted] = m_state.reweight(policy, factors);
            if (!accepted)
            {
                return std::unexpected{WeightError::NonFinite};
            }
            logCorrection = logSum;
        }
        // The particles and their Gaussians change here, so a density of the state is stale.
        m_state.m_stamp.touchValues();
        m_state.m_conditionals.swap(m_posterior);
        m_state.m_particles.setStates(
            Eigen::Map<BlockSamples const>{m_moved.data(), m_state.sampledRows().size, count}
        );
        if (auto const updated = update(policy, measurement, result); !updated)
        {
            return updated;
        }
        internal::UpdateAccess::logLikelihood(result) += logFirstStage + logCorrection;
        if (result.accepted && !Switching)
        {
            Eigen::Index const stride = recordStride();
            auto record = Eigen::Map<Records>{m_record.data(), stride, count};
            record.row(stride - 1) = (ratios + result.logLikelihoods()).matrix().transpose();
            m_recorded = true;
            m_recordedResamplings = m_state.m_particles.resampleCount();
        }
        return {};
    }

    /** Reorders the record of the step by the ancestors of the one resampling since it, if there
     * was one, so that each particle's record is its ancestor's.
     */
    void
    followResampling()
    {
        using Records = Eigen::Matrix<Scalar_, Eigen::Dynamic, Eigen::Dynamic>;
        Eigen::Index const resamplings = m_state.m_particles.resampleCount() - m_recordedResamplings;
        EMRYS_FILTER_ASSERT(
            (resamplings == 0 || resamplings == 1)
            && "resample at most once between a step and the Metropolis move after it"
        );
        Eigen::Index const stride = recordStride();
        if (resamplings == 1)
        {
            auto const ancestors = m_state.m_particles.ancestors();
            Eigen::Index const count = m_state.size();
            Eigen::Index const recorded = Eigen::Index(m_record.size()) / stride;
            m_spare.resize(std::size_t(stride * count));
            auto const from = Eigen::Map<Records const>{m_record.data(), stride, recorded};
            auto to = Eigen::Map<Records>{m_spare.data(), stride, count};
            for (Eigen::Index j = 0; j < count; ++j)
            {
                Eigen::Index const ancestor = ancestors[std::size_t(j)];
                EMRYS_FILTER_ASSERT(ancestor >= 0 && ancestor < recorded);
                [[assume(ancestor >= 0 && ancestor < recorded)]];
                to.col(j) = from.col(ancestor);
            }
            m_record.resize(std::size_t(stride * count));
            Eigen::Map<Records>{m_record.data(), stride, count} = to;
            m_recordedResamplings = m_state.m_particles.resampleCount();
        }
        EMRYS_FILTER_ASSERT(
            Eigen::Index(m_record.size()) == stride * m_state.size() && "the particles changed since the step"
        );
    }

    /** The body of metropolisMove() without a switching model. Each particle's candidate is drawn
     * from its recorded proposal and the rest conditioned on it under its recorded propagation; the
     * candidates then take the particles' place while they are updated by \a measurement, as
     * update() updates them, and each particle keeps its candidate or returns to its value and
     * %Gaussian by its uniform draw.
     */
    template <typename P, typename M, typename G>
    [[nodiscard]] Eigen::Index
    moveByMetropolis(P & policy, M const & measurement, G & rng)
    {
        using SampledSpace = typename StateType::SampledSpace;
        using BlockSamples = SampleSet<SampledSpace, Scalar_>;
        using BlockNormals = SampleSet<DifferenceSpace<SampledSpace>, Scalar_>;
        using RestVector = typename Moments<RestSpace, Scalar_>::VectorType;
        using Weights = Eigen::Array<Scalar_, Eigen::Dynamic, 1>;
        using Records = Eigen::Matrix<Scalar_, Eigen::Dynamic, Eigen::Dynamic>;
        constexpr int SampledValues = valueDimensionAtCompileTime<SampledSpace>;
        EMRYS_FILTER_ASSERT(m_recorded && "a Metropolis move follows the step() or auxiliaryStep() of its measurement");
        followResampling();
        auto const & split = m_state.m_split;
        BlockRows const rows = split.sampledRows();
        BlockRows const differenceRows = split.sampledDifferenceRows();
        Eigen::Index const count = m_state.size();
        Eigen::Index const values = valueDimension(m_state.space());
        Eigen::Index const differences = differenceDimension(m_state.space());
        Eigen::Index const stride = recordStride();
        auto record = Eigen::Map<Records>{m_record.data(), stride, count};
        // A particle's normals, then the uniform it accepts by.
        m_normals.resize(std::size_t(differenceRows.size * count));
        m_lookAheads.resize(std::size_t(count));
        auto z = Eigen::Map<BlockNormals>{m_normals.data(), differenceRows.size, count};
        auto uniforms = Eigen::Map<Weights>{m_lookAheads.data(), count};
        auto normal = std::normal_distribution<Scalar_>{};
        auto uniform = std::uniform_real_distribution<Scalar_>{};
        for (Eigen::Index j = 0; j < count; ++j)
        {
            internal::fillStandardNormal(z.col(j), rng, normal);
            uniforms(j) = uniform(rng);
        }
        // The particles' values, to return to, and their candidates.
        m_held.resize(std::size_t(rows.size * count));
        auto held = Eigen::Map<BlockSamples>{m_held.data(), rows.size, count};
        held = m_state.m_particles.states();
        m_moved.resize(std::size_t(rows.size * count));
        auto moved = Eigen::Map<BlockSamples>{m_moved.data(), rows.size, count};
        m_ratios.resize(std::size_t(count));
        auto ratios = Eigen::Map<Weights>{m_ratios.data(), count};
        m_posterior.resizeLike(m_state.m_conditionals);
        auto const sharedConditioning = [&] {
            if constexpr (Shared)
            {
                return WholeForm::condition(split, WholeForm::spreadOf(readRecord(record.col(0), 0)));
            }
            else
            {
                return 0;
            }
        }();
        internal::forEachIndex(policy, count, [&](Eigen::Index j) {
            auto const prior = readRecord(record.col(j), 0);
            auto const proposal = readRecord(record.col(j), values + differences * differences);
            auto const ownConditioning = [&] {
                if constexpr (Shared)
                {
                    return 0;
                }
                else
                {
                    return WholeForm::condition(split, WholeForm::spreadOf(prior));
                }
            }();
            auto const & conditioning = [&]() -> auto const & {
                if constexpr (Shared)
                {
                    return sharedConditioning;
                }
                else
                {
                    return ownConditioning;
                }
            }();
            auto const marginal = RbForm::sampledMarginal(split, WholeForm::spreadOf(proposal));
            auto const offset = marginal.offsetOf(z.col(j));
            moved.col(j) = Emrys::plus(
                split.sampledSpace(),
                internal::middleRowsOf<SampledValues>(proposal.mean(), rows.start, rows.size),
                offset
            );
            auto const priorOffset = Emrys::minus(
                                         split.sampledSpace(),
                                         moved.col(j),
                                         internal::middleRowsOf<SampledValues>(prior.mean(), rows.start, rows.size)
            )
                                         .eval();
            auto const logPrior = RbForm::sampledLogDensity(split, prior, conditioning, priorOffset);
            auto const logProposal = marginal.logDensity(offset);
            // Not reached unless the step failed: it factored the same covariances.
            ratios(j) = logPrior && logProposal ? *logPrior - *logProposal : -Eigen::NumTraits<Scalar_>::infinity();
            RestVector restMean = Emrys::plus(
                split.restSpace(),
                prior.mean()(split.restIndices()),
                internal::multiply(conditioning.gain, priorOffset)
            );
            if constexpr (Shared)
            {
                m_posterior.means().col(j) = restMean;
            }
            else
            {
                m_posterior.conditional(j) =
                    ConditionalType{split.restSpace(), std::move(restMean), conditioning.spread};
            }
        });
        if constexpr (Shared)
        {
            m_posterior.sharedSpread() = sharedConditioning.spread;
        }
        // The candidates and their Gaussians take the particles' place; the particles' Gaussians
        // wait in the posterior store.
        m_state.m_stamp.touchValues();
        m_state.m_conditionals.swap(m_posterior);
        m_state.m_particles.setStates(moved);
        auto & candidates = internal::PointLikelihoodsAccess::points(m_candidateResult);
        bool updated = true;
        if constexpr (internal::hasOwnLikelihood<M>)
        {
            internal::updateGivenLikelihood(policy, m_state.points(), m_state.m_conditionals, measurement, candidates);
        }
        else if constexpr (Shared)
        {
            updated = internal::updateGivenShared(
                          policy,
                          m_state.points(),
                          m_state.m_conditionals,
                          m_state.mostProbable(),
                          measurement,
                          candidates,
                          m_candidates
            )
                          .has_value();
        }
        else
        {
            // A particle whose update fails keeps log-likelihood -inf, and is not moved.
            [[maybe_unused]] auto const each = internal::updateGivenEach(
                policy,
                m_state.points(),
                m_state.m_conditionals,
                measurement,
                reductions::collapse(),
                candidates,
                m_candidates,
                m_batch
            );
        }
        auto const & updatedStore = [&]() -> auto const & {
            if constexpr (internal::hasOwnLikelihood<M>)
            {
                return m_state.m_conditionals;
            }
            else
            {
                return m_candidates;
            }
        }();
        Eigen::Index moves = 0;
        if (updated)
        {
            auto const logLikelihoods = candidates.logLikelihoods();
            for (Eigen::Index j = 0; j < count; ++j)
            {
                Scalar_ const candidate = ratios(j) + logLikelihoods(j);
                if (Eigen::numext::log(uniforms(j)) < candidate - record(stride - 1, j))
                {
                    record(stride - 1, j) = candidate;
                    if constexpr (Shared)
                    {
                        m_posterior.means().col(j) = updatedStore.means().col(j);
                    }
                    else
                    {
                        m_posterior.conditional(j) = updatedStore.conditional(j);
                    }
                    ++moves;
                }
                else
                {
                    moved.col(j) = held.col(j);
                }
            }
        }
        else
        {
            moved = held;
        }
        m_state.m_conditionals.swap(m_posterior);
        m_state.m_particles.setStates(moved);
        m_recordedResamplings = m_state.m_particles.resampleCount();
        return moves;
    }

    /** Reweights the particles by the likelihoods just computed into \a result, under \a policy,
     * swaps the posterior Gaussians in where \a Posterior says the update wrote them there, and
     * records the total in \a result. An update that changes no Gaussian, as a measurement weighted
     * by its own likelihood does, passes false, and the Gaussians stay where they are.
     *
     * \returns nothing, or WeightError::NonFinite if the likelihood is NaN or +inf, with the weights as they were
     */
    template <bool Posterior = true, typename P, typename ResultAllocator>
    [[nodiscard]] std::expected<void, NumericError>
    finish(P && policy, RbParticleFilterUpdate<Scalar, ResultAllocator> & result)
    {
        auto & points = internal::PointLikelihoodsAccess::points(result);
        auto const [logLikelihood, accepted] = [&] {
            if constexpr (Posterior)
            {
                return m_state.reweight(std::forward<P>(policy), points.logLikelihoods(), m_posterior);
            }
            else
            {
                return m_state.reweight(std::forward<P>(policy), points.logLikelihoods());
            }
        }();
        if (!accepted && logLikelihood != -Eigen::NumTraits<Scalar>::infinity())
        {
            return std::unexpected{WeightError::NonFinite};
        }
        internal::UpdateAccess::logLikelihood(result) = logLikelihood;
        result.accepted = accepted;
        return {};
    }

    /** Whether a step() with the inputs \a Inputs carries one (stepCarrying()); a static block's step() is refused
     * whatever its inputs, by stepWith().
     */
    template <typename... Inputs>
    static constexpr bool CarriesInputs = internal::carriedInputCount<Inputs...> > 0 && !StaticBlock;

    /** Refuses an uncertain input to an auxiliary step, whose look-ahead and upkeep run before the step that would
     * carry it.
     */
    template <typename... Inputs>
    static constexpr void
    rejectCarriedInputs()
    {
        static_assert(
            internal::carriedInputCount<Inputs...> == 0,
            "auxiliaryStep() of a Rao-Blackwellized particle filter takes a model's sure inputs, sure<Tag>(value); "
            "step() carries an uncertain one through the measurement"
        );
    }

    /** The body of a step() that carries the uncertain inputs among \a inputs (decisions.md [carried-inputs]),
     * into \a result: over \a interval, or the fixed-step model's step, which ignores it.
     */
    template <typename P, typename M, typename ResultAllocator, typename G, typename... Inputs>
    [[nodiscard]] std::expected<void, NumericError>
    stepCarrying(
        P && policy,
        M const & measurement,
        RbParticleFilterUpdate<Scalar, ResultAllocator> & result,
        G & rng,
        [[maybe_unused]] Scalar_ interval,
        Inputs const &... inputs
    )
    {
        static_assert(
            !Switching,
            "step() under a switching model takes a model's sure inputs alone, sure<Tag>(value): an uncertain input is "
            "carried in each particle's Gaussian over the rest, which a hybrid does not hold"
        );
        // Past the refusal, nothing more is compiled, so its message is the only error.
        if constexpr (!Switching)
        {
            return std::apply(
                [&](auto const &... carried) {
                    return stepCarried(
                        std::forward<P>(policy),
                        measurement,
                        result,
                        rng,
                        interval,
                        internal::inputsWhere<false>(inputs...),
                        carried...
                    );
                },
                internal::inputsWhere<true>(inputs...)
            );
        }
        else
        {
            return std::unexpected{NumericError::NotPositiveDefinite};
        }
    }

    /** One step() that carries the uncertain inputs \a carried, the sure ones \a sure in a tuple, into \a result
     * (decisions.md [carried-inputs], [filled-in-details]). Each input is appended to the state's blocks and to each
     * particle's %Gaussian over the rest, independent of it; a filter over that state, whose model is the filter's,
     * borrowed, beside a Constant for each input, steps as step() does, with the measurement, which may read the
     * inputs by their tags; and the state takes back its particles and the marginal of each %Gaussian on the rest.
     * The marginalized particle filter of \ref Saha2012 "Saha and Gustafsson (2012)", §IV, is given for their type I
     * dependence, \f$ \mathrm{E}[w_k e_k^T] \ne 0 \f$; for the type II dependence that a carried input states,
     * \f$ \mathrm{E}[w_{k-1} e_k^T] \ne 0 \f$, which they name and do not work out, it is this step of
     * \ref Schon2005 "Schön, Gustafsson, and Nordlund (2005)" over the state with the input appended: the
     * propagation conditions the input with the rest on the drawn block, as their time update conditions the rest on
     * it, and the update conditions both on the measurement. A fixed-step model that holds its \f$ Q \f$ keeps it and
     * its factor, padded with zeros on the inputs.
     */
    template <typename P, typename M, typename ResultAllocator, typename G, typename Sure, typename... Carried>
    [[nodiscard]] std::expected<void, NumericError>
    stepCarried(
        P && policy,
        M const & measurement,
        RbParticleFilterUpdate<Scalar, ResultAllocator> & result,
        G & rng,
        [[maybe_unused]] Scalar_ interval,
        Sure const & sure,
        Carried const &... carried
    )
    {
        auto const & space = m_state.space();
        auto const carrying = internal::carriedAfter(space, carried...);
        using CarryingSpace = std::remove_cvref_t<decltype(carrying)>;
        // The particles' form of the Gaussian over the rest with the inputs appended.
        using CarryingRest = typename internal::BlockSplit<CarryingSpace, Path_>::RestSpace;
        using CarryingGaussian = internal::FormOver<RestGaussian, CarryingRest>;
        using CarryingForm = internal::RbForm<CarryingGaussian>;
        using CarryingComponent = Density<CarryingGaussian>;
        // A filter that steps holds no static block, so its particles share one kernel.
        using CarryingState = ParticleGaussianParams<
            CarryingSpace,
            Path_,
            Covariance_,
            SharedKernel,
            Scalar_,
            Allocator_,
            CarryingComponent>;
        using CarryingVector = typename Moments<CarryingRest, Scalar_>::VectorType;
        auto const carryingRest = internal::BlockSplit<CarryingSpace, Path_>{carrying}.restSpace();
        Eigen::Index const restRows = valueDimension(m_state.restSpace());
        Eigen::Index const restDifferences = differenceDimension(m_state.restSpace());
        Eigen::Index const carryingRows = valueDimension(carryingRest);
        Eigen::Index const carryingDifferences = differenceDimension(carryingRest);
        // The inputs follow the rest's blocks in the rest of the state with them appended.
        auto inputMeans = internal::uninitialized<CarryingVector>();
        inputMeans.resize(carryingRows);
        auto inputSpread = CarryingForm::zeroSpread(carryingDifferences);
        {
            Eigen::Index value = restRows;
            Eigen::Index difference = restDifferences;
            auto const place = [&](auto const & input) {
                using InputMatrix =
                    typename Moments<typename std::remove_cvref_t<decltype(input)>::SpaceType, Scalar_>::MatrixType;
                Eigen::Index const values = input.valueDimension();
                Eigen::Index const differences = input.differenceDimension();
                inputMeans.segment(value, values) = input.mean();
                InputMatrix const covariance = internal::symmetricFromLower<InputMatrix>(covarianceLowerOf(input));
                CarryingForm::place(inputSpread, difference, CarryingForm::spreadOfCovariance(covariance));
                value += values;
                difference += differences;
            };
            (place(carried), ...);
            EMRYS_FILTER_ASSERT(value == carryingRows && difference == carryingDifferences);
        }
        // A particle's %Gaussian over the rest with the inputs appended, from its mean there and its covariance or
        // factors.
        auto const appended = [&](auto const & mean, auto const & spread) {
            CarryingVector joint = inputMeans;
            joint.head(restRows) = mean;
            auto jointSpread = inputSpread;
            CarryingForm::place(jointSpread, 0, spread);
            return std::pair{std::move(joint), std::move(jointSpread)};
        };
        auto carryingState = [&] {
            if constexpr (Shared)
            {
                auto const & conditionals = m_state.m_conditionals;
                Eigen::Index const count = m_state.size();
                Eigen::Matrix<Scalar_, Eigen::Dynamic, Eigen::Dynamic> means(carryingRows, count);
                means.topRows(restRows) = conditionals.means();
                means.bottomRows(carryingRows - restRows).colwise() = inputMeans.tail(carryingRows - restRows);
                auto const spread = appended(conditionals.means().col(0), conditionals.sharedSpread()).second;
                return CarryingState{carrying, m_state.m_particles, means, spread};
            }
            else
            {
                auto const conditionalOf = [&](Eigen::Index i) {
                    auto const & conditional = m_state.m_conditionals.conditional(i);
                    auto [mean, spread] =
                        appended(conditional.mean(), internal::PointForm<RestGaussian>::spreadOf(conditional));
                    return typename CarryingState::ConditionalType{carryingRest, std::move(mean), std::move(spread)};
                };
                auto state = CarryingState{carrying, m_state.m_particles, conditionalOf(0)};
                for (Eigen::Index i = 1; i < state.size(); ++i)
                {
                    state.m_conditionals.conditional(i) = conditionalOf(i);
                }
                return state;
            }
        }();
        auto const constants = internal::carriedConstants(carried...);
        // Steps the carrying state by \a stepModel, the filter's own borrowed beside a Constant for each input, which
        // this scope holds, and takes the state back: the step's result. \a fixed is the fixed-step model \a stepModel
        // was taken from, or nullptr, a parameter so that a branch it has no member for is not checked.
        auto const stepWithModel = [&](auto const & stepModel,
                                       [[maybe_unused]] auto const & fixed) -> std::expected<void, NumericError> {
            auto carryingModel = std::apply(
                [&borrowed = stepModel](auto const &... constant) {
                    return internal::borrowedBlockwise(borrowed, constant...);
                },
                constants
            );
            if constexpr (isFixedStep<Model_> && internal::reusesFixedNoise<Model_>)
            {
                using Stepped = FixedStepModel<
                    CarryingSpace,
                    decltype(carryingModel),
                    typename Model_::MethodType,
                    Scalar_,
                    Model_::Caches>;
                using NoiseMatrix = typename Stepped::NoiseMatrix;
                Eigen::Index const size = differenceDimension(carrying);
                auto noiseRoot = [&] {
                    if constexpr (Stepped::HoldsNoiseRoot && Model_::HoldsNoiseRoot)
                    {
                        return internal::paddedNoise<NoiseMatrix>(fixed.rawNoiseRoot(), size, 0);
                    }
                    else if constexpr (Stepped::HoldsNoiseRoot)
                    {
                        // The filter's model caches its Q and not its factor, which the step over the state with the
                        // inputs appended holds: the factor of that Q, padded as the Q is.
                        return internal::paddedNoise<NoiseMatrix>(internal::defaultRoot(fixed.rawNoise()), size, 0);
                    }
                    else
                    {
                        return NoiseMatrix{};
                    }
                }();
                auto filter = RbParticleFilter<
                    CarryingSpace,
                    Path_,
                    Stepped,
                    Covariance_,
                    SharedKernel,
                    Method_,
                    Scalar_,
                    Allocator_,
                    Emrys::upkeep::None,
                    CarryingComponent>{
                    Stepped{
                        internal::GivenNoise{},
                        std::move(carryingModel),
                        carrying,
                        fixed.timeStep(),
                        fixed.method(),
                        internal::paddedNoise<NoiseMatrix>(fixed.rawNoise(), size, 0),
                        std::move(noiseRoot)
                    },
                    std::move(carryingState)
                };
                auto const stepped = std::apply(
                    [&](auto const &... known) {
                        return filter.step(std::forward<P>(policy), measurement, result, rng, known...);
                    },
                    sure
                );
                takeCarried(filter.m_state);
                return stepped;
            }
            else
            {
                using Method = std::remove_cvref_t<decltype(m_steps.method())>;
                Scalar_ const step = [&] {
                    if constexpr (isFixedStep<Model_>)
                    {
                        return Scalar_(fixed.timeStep());
                    }
                    else
                    {
                        return interval;
                    }
                }();
                auto filter = RbParticleFilter<
                    CarryingSpace,
                    Path_,
                    decltype(carryingModel),
                    Covariance_,
                    SharedKernel,
                    Method,
                    Scalar_,
                    Allocator_,
                    Emrys::upkeep::None,
                    CarryingComponent>{std::move(carryingModel), std::move(carryingState), m_steps.method()};
                auto const stepped = std::apply(
                    [&](auto const &... known) {
                        return filter.step(std::forward<P>(policy), step, measurement, result, rng, known...);
                    },
                    sure
                );
                takeCarried(filter.m_state);
                return stepped;
            }
        };
        if constexpr (isFixedStep<Model_>)
        {
            return stepWithModel(m_steps.model().model(), m_steps.model());
        }
        else
        {
            return stepWithModel(m_steps.model(), nullptr);
        }
    }

    /** Takes back from \a carrying, the state of a step() that carried inputs (stepCarried()), the particles and the
     * marginal of each %Gaussian on the rest, which leads its rest.
     */
    template <typename CarryingState>
    void
    takeCarried(CarryingState & carrying)
    {
        using RestVector = typename Moments<RestSpace, Scalar_>::VectorType;
        using RestForm = internal::RbForm<RestGaussian>;
        Eigen::Index const restRows = valueDimension(m_state.restSpace());
        Eigen::Index const restDifferences = differenceDimension(m_state.restSpace());
        m_recorded = false;
        m_state.m_stamp.touchValues();
        m_state.m_particles = std::move(carrying.m_particles);
        auto & conditionals = m_state.m_conditionals;
        auto const & from = carrying.m_conditionals;
        if constexpr (Shared)
        {
            conditionals.means() = from.means().topRows(restRows);
            conditionals.sharedSpread() = RestForm::leading(from.sharedSpread(), restDifferences);
        }
        else
        {
            for (Eigen::Index i = 0; i < m_state.size(); ++i)
            {
                auto const & joint = from.conditional(i);
                conditionals.conditional(i) = ConditionalType{
                    m_state.restSpace(),
                    RestVector{joint.mean().head(restRows)},
                    RestForm::leading(
                        internal::PointForm<std::remove_cvref_t<decltype(joint)>>::spreadOf(joint),
                        restDifferences
                    )
                };
            }
        }
    }

    /** A filter over the state with a step's carried inputs appended reads and takes its state from here. */
    template <Space, typename, typename, typename, typename, typename, RealScalar, typename, typename, typename>
    friend class RbParticleFilter;

    /** The particles' steps: the model and the method, or under a switching model the IMM
     * recursion, which holds them and the scratch of the hybrid updates.
     */
    using StepsType = std::conditional_t<
        Switching,
        ImmRecursion<Density<RestGaussian>, Model_, Method_, Allocator_>,
        internal::PointSteps<Model_, Method_>>;

    StepsType m_steps;  ///< the process model over the whole state and the propagation method
    StateType m_state;  ///< the particles and their distributions

    // Scratch, reused across steps.

    typename StateType::ConditionalsType m_posterior;  ///< the updated or propagated distributions
    internal::Buffer<Scalar_, Allocator_> m_normals;   ///< standard normal draws, one column per particle
    internal::Buffer<Scalar_, Allocator_> m_moved;     ///< the particles' new values
    internal::Buffer<Scalar_, Allocator_> m_batch;     ///< a batched step's input and output, batchColumns() columns

    // The scratch of step(), auxiliaryStep(), and metropolisMove(), grown by the first of them.

    internal::Buffer<Scalar_, Allocator_> m_ratios;      ///< each proposal's log-ratio of marginal densities
    internal::Buffer<Scalar_, Allocator_> m_lookAheads;  ///< look-ahead log-likelihoods, or a move's uniforms
    internal::Buffer<Scalar_, Allocator_> m_held;        ///< the particles' values during a Metropolis move
    internal::Buffer<Scalar_, Allocator_> m_spare;       ///< the record reordered by a resampling

    /** The step's record, a column per particle (see recordStride()): its propagation's mean and
     * covariance, its proposal's, and its weight's factor.
     */
    internal::Buffer<Scalar_, Allocator_> m_record;
    typename StateType::ConditionalsType m_candidates;  ///< a Metropolis move's updated candidates
    UpdateType m_candidateResult;                       ///< a Metropolis move's candidates' likelihoods
    bool m_recorded = false;                            ///< whether the record is that of the last step
    Eigen::Index m_recordedResamplings = 0;             ///< the state's resampling count at the record
};

/// \cond DEDUCTION_GUIDES
// One guide with a defaulted method rather than one per arity, its parameters in the class's
// order: otherwise MSVC deduces the scalar as the method. The state's component is carried
// over, which names the form the particles hold.
template <
    typename Space,
    typename Path,
    typename Model,
    typename Covariance,
    typename Kernels,
    typename Method = DefaultMethodFor<Model>,
    typename Scalar,
    typename Allocator,
    typename Component>
    requires(!internal::UpkeepArgument<Method>)
RbParticleFilter(
    Model,
    ParticleGaussianParams<Space, Path, Covariance, Kernels, Scalar, Allocator, Component>,
    Method = {}
)
    -> RbParticleFilter<
        Space,
        Path,
        internal::BoundStep<Model, Space, Scalar>,
        Covariance,
        Kernels,
        Method,
        Scalar,
        Allocator,
        upkeep::None,
        Component>;

template <
    typename Space,
    typename Path,
    typename Chain,
    typename Motion,
    typename Covariance,
    typename Kernels,
    typename Method = DefaultMethodFor<internal::SwitchingModelOf<Chain, Motion>>,
    typename Scalar,
    typename Allocator,
    typename Component>
    requires(internal::isModeChain<Chain> && (!internal::UpkeepArgument<Method>))
RbParticleFilter(
    Chain,
    Motion,
    ParticleGaussianParams<Space, Path, Covariance, Kernels, Scalar, Allocator, Component>,
    Method = {}
)
    -> RbParticleFilter<
        Space,
        Path,
        internal::BoundStep<internal::SwitchingModelOf<Chain, Motion>, Space, Scalar>,
        Covariance,
        Kernels,
        Method,
        Scalar,
        Allocator,
        upkeep::None,
        Component>;

template <
    typename Space,
    typename Path,
    typename Model,
    typename Covariance,
    typename Kernels,
    typename Scalar,
    typename Allocator,
    typename Component,
    typename U>
    requires internal::UpkeepArgument<U>
RbParticleFilter(Model, ParticleGaussianParams<Space, Path, Covariance, Kernels, Scalar, Allocator, Component>, U)
    -> RbParticleFilter<
        Space,
        Path,
        internal::BoundStep<Model, Space, Scalar>,
        Covariance,
        Kernels,
        DefaultMethodFor<Model>,
        Scalar,
        Allocator,
        U,
        Component>;

template <
    typename Space,
    typename Path,
    typename Chain,
    typename Motion,
    typename Covariance,
    typename Kernels,
    typename Scalar,
    typename Allocator,
    typename Component,
    typename U>
    requires(internal::isModeChain<Chain> && (internal::UpkeepArgument<U>))
RbParticleFilter(
    Chain,
    Motion,
    ParticleGaussianParams<Space, Path, Covariance, Kernels, Scalar, Allocator, Component>,
    U
)
    -> RbParticleFilter<
        Space,
        Path,
        internal::BoundStep<internal::SwitchingModelOf<Chain, Motion>, Space, Scalar>,
        Covariance,
        Kernels,
        DefaultMethodFor<internal::SwitchingModelOf<Chain, Motion>>,
        Scalar,
        Allocator,
        U,
        Component>;

template <
    typename Space,
    typename Path,
    typename Model,
    typename Covariance,
    typename Kernels,
    typename Method,
    typename Scalar,
    typename Allocator,
    typename Component,
    typename U>
RbParticleFilter(
    Model,
    ParticleGaussianParams<Space, Path, Covariance, Kernels, Scalar, Allocator, Component>,
    Method,
    U
)
    -> RbParticleFilter<
        Space,
        Path,
        internal::BoundStep<Model, Space, Scalar>,
        Covariance,
        Kernels,
        Method,
        Scalar,
        Allocator,
        U,
        Component>;
template <
    typename Space,
    typename Path,
    typename Chain,
    typename Motion,
    typename Covariance,
    typename Kernels,
    typename Method,
    typename Scalar,
    typename Allocator,
    typename Component,
    typename U>
    requires internal::isModeChain<Chain>
RbParticleFilter(
    Chain,
    Motion,
    ParticleGaussianParams<Space, Path, Covariance, Kernels, Scalar, Allocator, Component>,
    Method,
    U
)
    -> RbParticleFilter<
        Space,
        Path,
        internal::BoundStep<internal::SwitchingModelOf<Chain, Motion>, Space, Scalar>,
        Covariance,
        Kernels,
        Method,
        Scalar,
        Allocator,
        U,
        Component>;

/// \endcond

}  // namespace Emrys

#ifndef EMRYS_FILTER_NO_IO

namespace Emrys
{

namespace internal
{

/** Describes \a filter: its name, and its state nested under it. */
template <
    typename Space_,
    typename Path_,
    typename Model_,
    typename Covariance_,
    typename Kernels_,
    typename Method_,
    typename Scalar_,
    typename Allocator_,
    typename Upkeep_,
    typename Component_>
void
describe(
    std::ostream & stream,
    RbParticleFilter<
        Space_,
        Path_,
        Model_,
        Covariance_,
        Kernels_,
        Method_,
        Scalar_,
        Allocator_,
        Upkeep_,
        Component_> const & filter,
    Indent indent
)
{
    describeFilter(stream, "Rao-Blackwellized particle filter", filter.state(), indent);
}

}  // namespace internal

}  // namespace Emrys

#endif  // EMRYS_FILTER_NO_IO
