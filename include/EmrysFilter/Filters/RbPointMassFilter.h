#pragma once

/** \file
 * RbPointMassFilter (decisions.md [rb-point-mass] and [rao-blackwellized-core]): fixed points for one block of the
 * state, each carrying a Kalman filter over the rest, or an IMM filter under a switching model, with the
 * PointMassFilter alias for a grid that covers the whole state. The last header to read.
 */

#include <expected>
#include <span>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Core/Allocation.h>
#include <EmrysFilter/Core/Execution.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GridGaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Filters/FilterUpkeep.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Filters/RbUpdate.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Core/Print.h>

namespace Emrys
{

namespace internal
{

/** A cell's distribution under \a Model over the rest of \a Grid's state: a %Gaussian, or a hybrid
 * over the switching model's modes.
 */
template <typename Grid, typename Model, bool = isSwitchingPointModel<Model>>
struct CellComponentOf
{
    using type = Gaussian<typename Grid::RestSpace, typename Grid::Scalar>;  ///< the component
};

/** A switching model's cells each hold a hybrid of Gaussians, from the grid's allocator. */
template <typename Grid, typename Model>
struct CellComponentOf<Grid, Model, true>
{
    /// the component
    using type = Hybrid<
        Gaussian<typename Grid::RestSpace, typename Grid::Scalar>,
        typename Model::ModeSpaceType,
        typename Grid::allocator_type>;
};

}  // namespace internal

/** \ingroup Filters
 * \brief What a Rao-Blackwellized point-mass filter's update did, per live cell and in total.
 *
 * The arrays have one entry per cell that was alive when the update began, in the order of
 * cells(). A cell whose update the policy rejected has log-likelihood \f$ -\infty \f$ and NIS
 * NaN, and has been removed from the state.
 *
 * The result owns its cells and arrays, in storage from \a Allocator. An update into a result
 * (RbPointMassFilter::update(measurement, result)) refills that storage, so a result kept across
 * steps allocates nothing once it has held as many cells (see \ref Allocation).
 */
template <typename Scalar = double, typename Allocator = DefaultAllocator>
class RbPointMassFilterUpdate
{
public:

    using ArrayType = Eigen::Map<Eigen::Array<Scalar, Eigen::Dynamic, 1> const>;  ///< a per-cell array
    using allocator_type = Allocator;  ///< where the cells and per-cell arrays come from

    /** An empty result whose cells and arrays come from \a allocator. */
    explicit RbPointMassFilterUpdate(Allocator const & allocator = {})
        : m_cells(internal::ReBound<Allocator, Eigen::Index>(allocator))
        , m_points{allocator}
    {}

    /** \returns the flat index of each cell updated */
    [[nodiscard]] std::span<Eigen::Index const>
    cells() const
    {
        return {m_cells.data(), m_cells.size()};
    }

    /** \returns \f$ \log p(z \mid c) \f$ per cell */
    [[nodiscard]] ArrayType
    logLikelihoods() const
    {
        return m_points.logLikelihoods();
    }

    /** \returns each cell's NIS; with mixture noise, its most probable branch's, and with a hybrid
     * per cell, its most probable mode's after the update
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

    /** \returns the allocator the cells and per-cell arrays come from */
    [[nodiscard]] allocator_type
    get_allocator() const
    {
        return allocator_type(m_cells.get_allocator());
    }

    /** \returns \f$ \log p(z) = \log \sum_c P(c) \, p(z \mid c) \f$ */
    [[nodiscard]] Scalar
    logLikelihood() const
    {
        return m_logLikelihood;
    }

    bool accepted = false;  ///< whether any cell accepted the measurement

private:

    friend struct internal::PointLikelihoodsAccess;
    friend struct internal::UpdateAccess;

    Scalar m_logLikelihood = 0;  ///< the observation's log-likelihood

    internal::Buffer<Eigen::Index, Allocator> m_cells;       ///< the cells updated
    internal::PointLikelihoods<Scalar, Allocator> m_points;  ///< the per-cell arrays
};

/** \ingroup Filters
 * \brief A Rao-Blackwellized point-mass filter: fixed points for one block of the state, such as
 * a coarse position, each carrying a Kalman filter over the rest.
 *
 * The state is a GridGaussianParams, whose density, a GridGaussian, is
 * \f$ p(x) = \sum_c P(c) \, \delta(x_p - p_c) \, \mathcal{N}(x_r; \mu_c, \Sigma_c) \f$:
 * the block \f$ x_p \f$ named by the grid's path sits at the cell's center \f$ p_c \f$, and the
 * rest \f$ x_r \f$ is %Gaussian given the cell. It is a Rao-Blackwellized particle filter whose
 * particles never move: the points are fixed, the process model moves only the rest, and no
 * probability passes between cells. propagate() moves each cell's %Gaussian through the process
 * model, which covers the rest of the state. update() updates each cell's %Gaussian given its
 * center (see update(prior, measurement, given)) and multiplies each cell's probability by
 * \f$ p(z \mid c) \f$, so measurements nonlinear in the fixed block, such as ranges or a terrain
 * map, weigh the cells exactly, while the rest gets Kalman updates.
 *
 * With \a Covariance_ SharedCovariance, every cell has the same covariance: one transform, at the
 * most probable cell, gives the innovation covariance and gain for all of them, and each cell
 * costs an evaluation of the measurement function and a mean update. This is exact when the dynamics and
 * the measurement are affine in the rest of the state with the same Jacobian in every cell; the
 * measurement may depend on the fixed block arbitrarily. Its noise must be one %Gaussian. With
 * PerPointCovariance, each cell is its own Kalman filter, its measurement transformed and its
 * branches reduced by a policy (Collapse, Select, or a Gate) as a KalmanFilter's are. A
 * measurement known only by its likelihood of the fixed block (a model with logLikelihood(g) and
 * no function) multiplies each cell's probability by it and leaves the Gaussians alone.
 *
 * Each update evaluates the measurement at a cell's center, as the point-mass filter of
 * \ref Bucy1971 "Bucy and Senne (1971)" does, and a cell's extent enters no update: its covariance
 * about its center (see PointGrid) serves the collapse and moments alone (decisions.md
 * [rb-point-mass]). A cell wide against the measurement's resolution then skews the weights, as a
 * likelihood that varies across the cell is read at one point of it. A grid that fine is the
 * remedy, and a cell wide enough to matter may need its offset estimated as a block of the rest.
 * A measurement of a Rao-Blackwellized filter may consider() blocks of the rest (decisions.md
 * [consider-states]), so an offset block held in the rest at its prior N(0, K), K the cell's
 * covariance, and considered at each update widens the innovation by the cell's extent and carries
 * its correlation with the rest. That use has no published source, and is imperfect: the offset is
 * never updated, though successive measurements say something of it, and the weights are still read
 * at the center. A PointMassFilter has no rest, so it takes no consider().
 *
 * Only live cells are stored, and a cell whose probability becomes zero is removed. The caller
 * keeps the number of live cells in bounds through state() (see \ref Upkeep): PruneBelow,
 * PruneTail, and PruneToSize remove the improbable cells. The cells don't move or split: to resolve the fixed block
 * more finely where the probability has gathered, an RbParticleFilter over a static block holds a kernel per
 * particle that a resampler splits (decisions.md [resampler-shape]).
 *
 * With \a Model_ a SwitchingModel over the rest, each cell holds a HybridGaussian over the rest,
 * an IMM filter's state, so each cell is an IMM filter given its center: propagate() mixes each
 * cell's modes, propagates each through its mode's model, and steps the chain, and update() updates
 * each cell as ImmRecursion::update(state, measurement, given, policy) does and multiplies each
 * cell's probability by \f$ p(z \mid c) = \sum_m P(m \mid c) \, p(z \mid m, c) \f$, so noise by
 * mode axis (ModeNoise) updates each mode with the component its value names, as in an ImmFilter.
 * The covariance form is then PerPointCovariance, and the cells' steps share the recursion's scratch,
 * so they run one at a time: propagate() and update() take Sequential alone, except an update by a
 * likelihood alone, which leaves the hybrids as they were. state().modes() sums the cells' modes.
 * No publication found states this form: it composes the IMM filter, given a cell's center, with
 * the Rao-Blackwellized point-mass filter, and is one of two exceptions to
 * [published-algorithms-only].
 *
 * The Rao-Blackwellized point-mass filter of \ref Smidl2013 "Šmídl and Gašperin (2013)" and
 * \ref Dunik2019 "Duník et al. (2019)", as given in \ref Pocoma2023 "Pocoma et al. (2023)",
 * §II-C and §II-D: a grid over one block and a Kalman filter per cell. The update given each
 * cell is the Rao-Blackwellized update the particle filters share (see RbUpdate.h); where the
 * measurement does not depend on the rest it reduces to Pocoma et al.'s correction, Algorithm 1,
 * equations (17) and (18). It departs from the published filter in its propagation, which moves
 * only the rest: the published one also moves probability between cells, with the rest as noise
 * on the block (§III-D) [rb-point-mass]. The cell covariance about each center has no source and
 * is the other exception to [published-algorithms-only].
 *
 * The state and the filter's scratch come from the grid's allocator (see \ref Allocation), and the
 * scratch is reused, so steps allocate nothing once one has run with as many live cells, except
 * that an update of hybrid cells allocates the IMM result it reuses from cell to cell.
 *
 * \code
 * using State = Composite<Position, ClockBias>;
 * auto const grid = regularGrid<State, Position>(first, spacing, {200, 200});
 * auto filter = RbPointMassFilter{RandomWalk<ClockBias>{0.01}, grid, initialBias};
 * filter.propagate(dt);
 * auto const updated = filter.update(range);  // reads Position and ClockBias
 * filter.state().marginal<GridAxis<Position, 0>>();
 * filter.state().toDensity()->collapsed();    // the whole state as one GaussianParams
 * upkeep::pruneBelow(1e-12)(filter.state());
 * \endcode
 *
 * \tparam Grid_        the fixed points (see PointGrid)
 * \tparam Model_       the process model over the rest of the state, such as a ProcessModel, or
 *                      a FixedStepModel over the grid's restSpace(), with which propagate() takes
 *                      no time step; a SwitchingModel gives each cell a hybrid
 * \tparam Covariance_  SharedCovariance or PerPointCovariance; PerPointCovariance under a
 *                      SwitchingModel
 * \tparam Method_      the propagation method; a FixedStepModel's own; under a SwitchingModel,
 *                      that of each mode whose model carries none of its own (see withMethod()),
 *                      and ModelsMethod with fixed-step models
 * \tparam Upkeep_      the upkeep maintain() runs on the state (see \ref Upkeep), upkeep::None unless given
 *                      one, such as pruning
 *
 * \sa GridGaussianParams, PointGrid, update(prior, measurement, given), \ref Filters
 */
template <
    typename Grid_,
    typename Model_,
    typename Covariance_ = internal::PointCovarianceFor<Model_>,
    typename Method_ = DefaultMethodFor<Model_>,
    typename Upkeep_ = upkeep::None>
class RbPointMassFilter
    : public internal::HeldUpkeep<RbPointMassFilter<Grid_, Model_, Covariance_, Method_, Upkeep_>, Upkeep_>
{
    using UpkeepBase = internal::HeldUpkeep<RbPointMassFilter, Upkeep_>;  ///< what holds the upkeep

    static constexpr bool Shared = std::is_same_v<Covariance_, SharedCovariance>;  ///< one covariance for all cells

    /** Whether each cell holds a hybrid, an IMM filter's state, under a switching model. */
    static constexpr bool Switching = internal::isSwitchingPointModel<Model_>;

    /** A compile-time error unless the cells' steps may run under \a P. */
    template <typename P>
    static constexpr void
    assertCellsRunUnder()
    {
        static_assert(
            !Switching || internal::isSequential<P>,
            "a cell's IMM step writes the recursion's scratch, so the cells of a hybrid grid run in order: pass "
            "Sequential"
        );
    }

    static_assert(
        internal::propagatesBy<Model_, Method_>,
        "a filter with a fixed-step model propagates by the model's method"
    );
    static_assert(internal::checkPropagationMethod<Method_>());

public:

    using GridType = Grid_;                       ///< the fixed points
    using Scalar = typename Grid_::Scalar;        ///< the scalar type
    using SpaceType = typename Grid_::SpaceType;  ///< the state space
    using ModelType = Model_;                     ///< the process model
    using MethodType = Method_;                   ///< the propagation method
    /** The state the filter owns: a %Gaussian per cell, or a hybrid under a switching model. */
    using StateType = GridGaussianParams<Grid_, Covariance_, typename internal::CellComponentOf<Grid_, Model_>::type>;
    using ConditionalType = typename StateType::ConditionalType;  ///< a cell's distribution over the rest
    using allocator_type = typename StateType::allocator_type;    ///< the state's allocator

    /** A filter with process model \a model over the rest of the state, points \a grid,
     * \a conditional as every cell's %Gaussian over the rest, or its hybrid under a switching
     * model, with every cell equally probable, propagation method \a method, which a fixed-step
     * model carries instead, and upkeep \a upkeep, which maintain() runs. The model is not deduced
     * from here, so that the deduction guide below, which binds fixedStep()'s result to the rest of
     * the state, deduces the filter's arguments.
     */
    RbPointMassFilter(
        std::type_identity_t<Model_> model,
        Grid_ grid,
        ConditionalType const & conditional,
        Covariance_ = {},
        MethodFor<Model_, Method_> method = {}
    )
        : RbPointMassFilter{std::in_place, std::move(model), std::move(grid), conditional, std::move(method), Upkeep_{}}
    {}

    /** As RbPointMassFilter(model, grid, conditional, covariance, method), with upkeep \a upkeep, which
     * maintain() runs.
     */
    RbPointMassFilter(
        std::type_identity_t<Model_> model,
        Grid_ grid,
        ConditionalType const & conditional,
        Covariance_,
        MethodFor<Model_, Method_> method,
        std::type_identity_t<Upkeep_> upkeep
    )
        : RbPointMassFilter{
              std::in_place,
              std::move(model),
              std::move(grid),
              conditional,
              std::move(method),
              std::move(upkeep)
          }
    {}

    /** As RbPointMassFilter(model, grid, conditional), with upkeep \a upkeep, which maintain() runs. */
    RbPointMassFilter(
        std::type_identity_t<Model_> model,
        Grid_ grid,
        ConditionalType const & conditional,
        std::type_identity_t<Upkeep_> upkeep
    )
        requires(!std::same_as<Upkeep_, Emrys::upkeep::None>)
        : RbPointMassFilter{
              std::in_place,
              std::move(model),
              std::move(grid),
              conditional,
              MethodFor<Model_, Method_>{},
              std::move(upkeep)
          }
    {}

    /** As RbPointMassFilter(model, grid, conditional, covariance), with upkeep \a upkeep, which
     * maintain() runs.
     */
    RbPointMassFilter(
        std::type_identity_t<Model_> model,
        Grid_ grid,
        ConditionalType const & conditional,
        Covariance_,
        std::type_identity_t<Upkeep_> upkeep
    )
        requires(!std::same_as<Upkeep_, Emrys::upkeep::None>)
        : RbPointMassFilter{
              std::in_place,
              std::move(model),
              std::move(grid),
              conditional,
              MethodFor<Model_, Method_>{},
              std::move(upkeep)
          }
    {}

    /** As the constructor that takes a switching model, with the SwitchingModel of the chain \a chain on
     * the modes and the motion \a motion, one process model or a byMode() of them [by-mode]:
     * <tt>RbPointMassFilter{chain, motion, grid, conditional}</tt>. The arguments after them are that constructor's.
     */
    template <typename Chain, typename Motion, typename... Rest>
        requires internal::isModeChain<Chain>
    RbPointMassFilter(Chain chain, Motion motion, Grid_ grid, ConditionalType const & conditional, Rest &&... rest)
        : RbPointMassFilter{
              Model_(SwitchingModel{std::move(chain), std::move(motion)}),
              std::move(grid),
              conditional,
              std::forward<Rest>(rest)...
          }
    {}

    /** A filter whose points cover the whole state (see PointMassFilter), with every cell equally
     * probable.
     */
    explicit RbPointMassFilter(Grid_ grid, Covariance_ = {})
        requires(std::is_same_v<typename Grid_::RestSpace, Linear<0>> && std::is_same_v<Model_, NoProcessModel>)
        : UpkeepBase{Upkeep_{}}
        , m_state{std::move(grid), ConditionalType{}}
        , m_posterior{m_state.m_conditionals, m_state.get_allocator()}
    {
        reserve();
    }

    /** As RbPointMassFilter(grid, covariance), with upkeep \a upkeep, which maintain() runs. */
    RbPointMassFilter(Grid_ grid, Covariance_, std::type_identity_t<Upkeep_> upkeep)
        requires(!std::same_as<Upkeep_, Emrys::upkeep::None> && std::is_same_v<Model_, NoProcessModel>
                 && std::is_same_v<typename Grid_::RestSpace, Linear<0>>)
        : UpkeepBase{std::move(upkeep)}
        , m_state{std::move(grid), ConditionalType{}}
        , m_posterior{m_state.m_conditionals, m_state.get_allocator()}
    {
        reserve();
    }

    /** As RbPointMassFilter(grid), with upkeep \a upkeep, which maintain() runs. */
    RbPointMassFilter(Grid_ grid, std::type_identity_t<Upkeep_> upkeep)
        requires(
            !std::same_as<Upkeep_, Emrys::upkeep::None> && std::is_same_v<Model_, NoProcessModel>
            && std::is_same_v<typename Grid_::RestSpace, Linear<0>>
        )
        : RbPointMassFilter{std::move(grid), Covariance_{}, std::move(upkeep)}
    {}

    /** \returns the allocator of the state and scratch: the grid's */
    [[nodiscard]] allocator_type
    get_allocator() const
    {
        return m_state.get_allocator();
    }

    /** \returns the live cells, their probabilities, and their Gaussians */
    [[nodiscard]] StateType const &
    state() const
    {
        return m_state;
    }

    /** \returns the state, to change where it is between steps, as upkeep such as pruning or
     * normalizing does. It must keep its space and allocator; setState() replaces it with another,
     * and checks it.
     */
    [[nodiscard]] StateType &
    state()
    {
        return m_state;
    }

    /** Replaces the state, as when reinitializing, with one whose rest space the process model's
     * writes partition, as the constructor's must. The scratch follows the new state's allocator
     * and its number of live cells.
     */
    void
    setState(StateType state)
    {
        if constexpr (!std::is_same_v<Model_, NoProcessModel>)
        {
            assertModelPartitions(state);
        }
        auto const before = m_state.get_allocator();
        m_state = std::move(state);
        if (m_state.get_allocator() != before)
        {
            // The assignment carried the new state's allocator in, so the scratch follows it.
            m_posterior = decltype(m_posterior){m_state.m_conditionals, m_state.get_allocator()};
            m_batch = decltype(m_batch){internal::ReBound<allocator_type, Scalar>(m_state.get_allocator())};
            if constexpr (Switching)
            {
                m_steps.resetScratch(m_state.get_allocator());
            }
        }
        reserve();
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

    /** Moves each live cell's %Gaussian forward by \a dt, any TimeStep (see \ref Time), through the
     * process model, with \a inputs passed as in Emrys::propagate(). The points and their
     * probabilities don't change.
     */
    template <typename... Inputs>
        requires(!isFixedStep<Model_>)
    void
    propagate(TimeStep<Scalar> auto const & dt, Inputs const &... inputs)
    {
        propagate(execution::sequential, dt, inputs...);
    }

    /** propagate(dt, inputs...) under \a policy, a for-each over the live cells, so the result is
     * Sequential's (see \ref Execution). The process model's function then runs for several
     * cells at once. A PointMassFilter, whose points cover the whole state, has nothing to move.
     * Hybrid cells take Sequential alone.
     */
    template <ExecutionPolicy P, typename... Inputs>
        requires(!isFixedStep<Model_>)
    void
    propagate([[maybe_unused]] P && policy, TimeStep<Scalar> auto const & dt, [[maybe_unused]] Inputs const &... inputs)
    {
        [[maybe_unused]] Scalar const step = internal::toScalarTime<Scalar>(dt);
        if constexpr (Switching)
        {
            assertCellsRunUnder<P>();
            m_state.m_stamp.touchValues();
            for (Eigen::Index i = 0; i < m_state.size(); ++i)
            {
                m_steps.propagate(m_state.m_conditionals.conditional(i), step, inputs...);
            }
        }
        else if constexpr (StagesPropagation<Inputs...>)
        {
            propagateStaged(std::forward<P>(policy), step, inputs...);
        }
        else if constexpr (!std::is_same_v<Model_, NoProcessModel>)
        {
            moveCells(
                std::forward<P>(policy),
                [&](auto const & cell) {
                    return Emrys::propagate(m_steps.method(), cell, m_steps.model(), step, inputs...);
                },
                [&](auto & means) {
                    moveMeans(policy, means, m_steps.model(), step, inputs...);
                }
            );
        }
        else
        {
            static_assert(sizeof...(Inputs) == 0, "a point-mass filter over the whole state takes no input");
        }
    }

    /** Moves each live cell's %Gaussian forward by the fixed-step model's step, with \a inputs
     * passed as in Emrys::propagate(). The points and their probabilities don't change.
     */
    template <typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithPolicy<Inputs...> && !internal::leadsWithSteps<Inputs...>)
    void
    propagate(Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        propagate(execution::sequential, inputs...);
    }

    /** propagate(inputs...) under \a policy, as propagate(policy, dt, inputs...) runs. */
    template <ExecutionPolicy P, typename... Inputs>
        requires(isFixedStep<Model_> && !internal::leadsWithSteps<Inputs...>)
    void
    propagate(P && policy, Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        if constexpr (Switching)
        {
            assertCellsRunUnder<P>();
            m_state.m_stamp.touchValues();
            for (Eigen::Index i = 0; i < m_state.size(); ++i)
            {
                m_steps.propagate(m_state.m_conditionals.conditional(i), inputs...);
            }
        }
        else if constexpr (StagesPropagation<Inputs...>)
        {
            propagateStaged(std::forward<P>(policy), inputs...);
        }
        else
        {
            moveCells(
                std::forward<P>(policy),
                [&](auto const & cell) {
                    return Emrys::propagate(cell, m_steps.model(), inputs...);
                },
                [&](auto & means) {
                    moveMeans(policy, means, m_steps.model().model(), m_steps.model().timeStep(), inputs...);
                }
            );
        }
    }

    /** Moves each live cell's %Gaussian forward by \a steps of the fixed-step model, as that many
     * calls of propagate(inputs...) do, with \a inputs at every step.
     */
    template <typename... Inputs>
        requires isFixedStep<Model_>
    void
    propagate(Steps steps, Inputs const &... inputs)
    {
        propagate(execution::sequential, steps, inputs...);
    }

    /** propagate(steps, inputs...) under \a policy, as that many calls of propagate(policy, inputs...)
     * run.
     */
    template <ExecutionPolicy P, typename... Inputs>
        requires isFixedStep<Model_>
    void
    propagate(P && policy, Steps steps, Inputs const &... inputs)
    {
        EMRYS_FILTER_ASSERT(steps.count >= 0 && "the number of steps must be nonnegative");
        for (Eigen::Index i = 0; i < steps.count; ++i)
        {
            propagate(policy, inputs...);
        }
    }

    /** The result of update(): the cells and per-cell arrays from the filter's allocator. */
    using UpdateType = RbPointMassFilterUpdate<Scalar, allocator_type>;

    /** Conditions each live cell's %Gaussian on \a measurement given the cell's center, by the
     * measurement's own method, and multiplies each cell's probability by \f$ p(z \mid c) \f$.
     * With SharedCovariance, the measurement's noise must be one %Gaussian; with
     * PerPointCovariance, each cell's branches are collapsed, as update(measurement, policy) does
     * with Collapse. If every cell has likelihood zero, the state is unchanged.
     *
     * Under methods::secondOrder() or methods::dividedDifference(), \f$ p(z \mid c) \f$ is the density of the
     * method's moments, an approximate evidence that weights the cells, a composition no source analyzes
     * (decisions.md [published-compositions], [second-order-methods], [divided-difference-methods]).
     *
     * A measurement whose model supplies its own logLikelihood(g), with or without a function,
     * instead multiplies each cell's probability by that likelihood at the cell's center and leaves every
     * cell's %Gaussian as it was (decisions.md [likelihood-measurements]). Every block it reads must
     * lie in the grid's block, which is checked at compile time: given the rest, the rest would no
     * longer be %Gaussian. Its result has NIS NaN and an innovation of size 0. A cell's covariance
     * about its center is ignored, so a likelihood narrower than the cells needs finer cells.
     *
     * \returns the cells updated, each one's log-likelihood and NIS, the total log-likelihood, and
     * whether the measurement was accepted (see RbPointMassFilterUpdate), in storage from the
     * filter's allocator; or WeightError::NonFinite if the likelihood at a cell is NaN or +inf,
     * with the state unchanged (decisions.md [update-outcomes]), or, if a cell's update failed, as one whose innovation
     * covariance is not positive definite does, its error (decisions.md [innovation-cholesky]), with the state
     * unchanged, or with a hybrid per cell, which is updated where it is, with the cells before the
     * failed one updated and the probabilities as they were [update-outcomes]
     */
    template <internal::WeighsPointsOrModes M>
    [[nodiscard]] std::expected<UpdateType, NumericError>
    update(M const & measurement)
    {
        return update(execution::sequential, measurement);
    }

    /** update() under \a executionPolicy: each cell's update is a for-each and the evidence a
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
     * result kept across steps allocates nothing once it has held as many cells.
     *
     * \returns nothing, or the error update(measurement) would return
     */
    template <internal::WeighsPointsOrModes M, typename ResultAllocator>
    [[nodiscard]] std::expected<void, NumericError>
    update(M const & measurement, RbPointMassFilterUpdate<Scalar, ResultAllocator> & result)
    {
        return update(execution::sequential, measurement, result);
    }

    /** update(measurement, result) under \a executionPolicy, as update(executionPolicy,
     * measurement) runs.
     */
    template <ExecutionPolicy P, internal::WeighsPointsOrModes M, typename ResultAllocator>
    [[nodiscard]] std::expected<void, NumericError>
    update(P && executionPolicy, M const & measurement, RbPointMassFilterUpdate<Scalar, ResultAllocator> & result)
    {
        static_assert(internal::checkOneNoisePosterior<M>());
        static_assert(
            !(std::is_same_v<typename Grid_::RestSpace, Linear<0>> && internal::considersAny<M>),
            "a PointMassFilter has no Gaussian part, so nothing to consider; consider() names a block of a "
            "Rao-Blackwellized filter's rest (decisions.md [consider-states])"
        );
        static_assert(
            Switching || !internal::isByModePart<M>,
            "a measurement per value of a mode axis, byMode<Axis>(), updates the modes of a hybrid, so it takes a "
            "filter "
            "whose points each hold one, under a switching model"
        );
        if constexpr (!internal::hasOwnLikelihood<M> && !Shared)
        {
            return update(std::forward<P>(executionPolicy), measurement, reductions::collapse(), result);
        }
        else
        {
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

    /** As update(measurement), with PerPointCovariance, but with each cell's branches reduced by
     * \a policy (Collapse, Select, or a Gate); a cell whose update the policy rejects is removed.
     * A measurement weighted by its own likelihood has no branches, so it takes no policy.
     */
    template <internal::WeighsPointsOrModes M, typename Policy>
    [[nodiscard]] std::expected<UpdateType, NumericError>
    update(M const & measurement, Policy const & policy)
        requires(!Shared)
    {
        return update(execution::sequential, measurement, policy);
    }

    /** update(measurement, policy) under \a executionPolicy: each cell's Kalman update and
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

    /** As update(measurement, policy), but into \a result, whose storage is reused (see
     * update(measurement, result)).
     *
     * \returns nothing, or the error update(measurement, policy) would return
     */
    template <internal::WeighsPointsOrModes M, typename Policy, typename ResultAllocator>
    [[nodiscard]] std::expected<void, NumericError>
    update(M const & measurement, Policy const & policy, RbPointMassFilterUpdate<Scalar, ResultAllocator> & result)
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
        RbPointMassFilterUpdate<Scalar, ResultAllocator> & result
    )
        requires(!Shared)
    {
        static_assert(
            !(std::is_same_v<typename Grid_::RestSpace, Linear<0>> && internal::considersAny<M>),
            "a PointMassFilter has no Gaussian part, so nothing to consider; consider() names a block of a "
            "Rao-Blackwellized filter's rest (decisions.md [consider-states])"
        );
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
        // A gate's threshold is computed once here, not once per cell.
        auto const & reducing = internal::withThresholdsFor<Scalar>(policy, measurement, m_state.grid().space());
        if constexpr (Switching && internal::dependsOnMode<M>)
        {
            // Each mode's measurement holds its own noise component, so the recursion resolves it.
            using PathType = typename Grid_::PathType;
            return updateCells(
                std::forward<P>(executionPolicy),
                m_steps.template emptyGivenUpdate<M, SpaceType, PathType>(get_allocator(), modeCount()),
                [&](auto & cell, auto const & pinned, auto & cellResult) {
                    using Value = std::remove_cvref_t<decltype(pinned)>;
                    return m_steps.update(
                        cell,
                        measurement,
                        GivenBlock<SpaceType, PathType, Value>{m_state.grid().space(), pinned},
                        reducing,
                        cellResult
                    );
                },
                result
            );
        }
        else if constexpr (Switching)
        {
            auto const f = internal::PinnedMeasurement<Scalar, SpaceType, typename Grid_::PathType, M>{
                m_state.grid().space(),
                measurement
            };
            return updateCells(
                std::forward<P>(executionPolicy),
                m_steps.template emptyGivenUpdate<M, SpaceType, typename Grid_::PathType>(get_allocator(), modeCount()),
                [&](auto & cell, auto const & pinned, auto & cellResult) {
                    return m_steps.updateGiven(cell, f, pinned, reducing, cellResult);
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

private:

    /** The constructor the public ones that take a model forward to: each argument by rvalue reference, so that
     * the model and the grid move once, from the public constructor's parameters into the filter (decisions.md
     * [moved-models]).
     */
    RbPointMassFilter(
        std::in_place_t,
        Model_ && model,
        Grid_ && grid,
        ConditionalType const & conditional,
        MethodFor<Model_, Method_> && method,
        Upkeep_ && upkeep
    )
        : UpkeepBase{std::move(upkeep)}
        , m_steps{std::move(model), std::move(method), grid.get_allocator()}
        , m_state{std::move(grid), conditional}
        , m_posterior{m_state.m_conditionals, m_state.get_allocator()}
    {
        assertModelPartitions(m_state);
        reserve();
    }

    /** Asserts that the process model's writes, or every mode's under a switching model, partition
     * the rest of \a state's space: the check of the constructor that takes a model, and of
     * setState().
     */
    void
    assertModelPartitions([[maybe_unused]] StateType const & state) const
    {
        if constexpr (Switching)
        {
            EMRYS_FILTER_ASSERT(
                m_steps.partitions(state.grid().restSpace())
                && "every mode's process model must write every coordinate of the rest of the state once"
            );
        }
        else
        {
            internal::assertPartitions(
                m_steps.model(),
                state.grid().restSpace(),
                "the process model must write every coordinate of the rest of the state once"
            );
        }
    }

    /** \returns the number of modes of a hybrid cell */
    [[nodiscard]] Eigen::Index
    modeCount() const
        requires Switching
    {
        return m_steps.modeSpace().cardinality();
    }

    /** Updates each live cell's hybrid where it is by \a updateCell(cell, pinned, cellResult), with
     * the cell's center as \a pinned and \a cellResult reused from cell to cell, then
     * reweights the cells by their evidence as finish() does. A cell no mode accepts keeps its
     * hybrid, which the recursion leaves as it was, and gets likelihood zero, so a measurement no
     * cell accepts leaves the state as it was. Nothing is copied to undo a failure (decisions.md
     * [update-outcomes]): a cell whose update fails keeps its hybrid, and the cells before it keep
     * theirs updated, with the probabilities as they were.
     *
     * \returns nothing, or the first failed cell's error
     */
    template <typename P, typename CellResult, typename UpdateCell, typename ResultAllocator>
    [[nodiscard]] std::expected<void, NumericError>
    updateCells(
        P && policy,
        CellResult cellResult,
        UpdateCell const & updateCell,
        RbPointMassFilterUpdate<Scalar, ResultAllocator> & result
    )
    {
        assertCellsRunUnder<P>();
        // Each cell's hybrid is updated in place below, so a density of the state is stale.
        m_state.m_stamp.touchValues();
        auto const updated = internal::updateHybridsGiven(
            m_state.points(),
            m_state.m_conditionals,
            internal::PointLikelihoodsAccess::points(result),
            cellResult,
            updateCell
        );
        if (!updated)
        {
            return updated;
        }
        return finish<false>(std::forward<P>(policy), result);
    }

    /** Whether propagate() moves the cells' Gaussians, each its own, with \a Inputs by one call of
     * the model's batched function per batch of cells (internal::stagesPropagation, decisions.md
     * [batched-functions]); a shared covariance moves every mean in one call already (moveMeans()).
     */
    template <typename... Inputs>
    static constexpr bool StagesPropagation = [] {
        if constexpr (Shared || Switching || std::is_same_v<Model_, NoProcessModel>)
        {
            return false;
        }
        else if constexpr (isFixedStep<Model_>)
        {
            return internal::stagesFixedStepPropagation<typename Grid_::RestSpace, Model_, Inputs...>;
        }
        else
        {
            return internal::stagesPropagation<Method_, typename Grid_::RestSpace, Model_, Inputs...>;
        }
    }();

    /** Moves each live cell's %Gaussian as propagate() moves it, over the time step and with the
     * inputs in \a arguments, in stages (internal::propagateEachInPlace()): the model's batched
     * function is called once per batch of the cells' means, or under a sigma-point method of their
     * points, what it gives held in the filter's scratch, and each cell then takes its step, the cells
     * a for-each under \a policy.
     */
    template <typename P, typename... Arguments>
    void
    propagateStaged(P && policy, Arguments const &... arguments)
    {
        m_state.m_stamp.touchValues();
        auto & conditionals = m_state.m_conditionals;
        Eigen::Index const count = conditionals.size();
        auto const stateAt = [&](Eigen::Index i) -> auto const & {
            return conditionals.conditional(i);
        };
        auto const forEachCell = [&]<typename Q, typename F>(Q && cellPolicy, F const & f) {
            internal::forEachIndex(std::forward<Q>(cellPolicy), count, [&](Eigen::Index i) {
                f(i, conditionals.conditional(i));
            });
        };
        auto const & space = m_state.grid().restSpace();
        if constexpr (isFixedStep<Model_>)
        {
            internal::propagateEachInPlace(
                std::forward<P>(policy),
                space,
                m_steps.model(),
                count,
                stateAt,
                forEachCell,
                m_batch,
                arguments...
            );
        }
        else
        {
            // The time step first, then the inputs.
            [&](Scalar dt, auto const &... inputs) {
                internal::propagateEachInPlace(
                    std::forward<P>(policy),
                    m_steps.method(),
                    space,
                    m_steps.model(),
                    dt,
                    count,
                    stateAt,
                    forEachCell,
                    m_batch,
                    inputs...
                );
            }(arguments...);
        }
    }

    /** Moves each live cell's %Gaussian by \a propagateCell, or under SharedCovariance, the most
     * probable cell's by \a propagateCell for the shared covariance and every mean by
     * \a propagateMeans: the body of every form of propagate(), the cells a for-each under \a policy.
     */
    template <typename P, typename PropagateCell, typename PropagateMeans>
    void
    moveCells(P && policy, PropagateCell const & propagateCell, PropagateMeans const & propagateMeans)
    {
        m_state.m_stamp.touchValues();
        auto & conditionals = m_state.m_conditionals;
        static_assert(!Switching);
        if constexpr (Shared)
        {
            ConditionalType const propagated = propagateCell(conditionals.conditional(m_state.mostProbable()));
            auto means = conditionals.means();
            propagateMeans(means);
            normalizeValues(m_state.grid().restSpace(), means);
            conditionals.sharedCovariance() = propagated.covarianceLower();
        }
        else
        {
            internal::forEachIndex(std::forward<P>(policy), conditionals.size(), [&](Eigen::Index i) {
                auto & cell = conditionals.conditional(i);
                cell = propagateCell(cell);
            });
        }
    }

    /** Moves each of \a means, a column per cell in the rest space, forward by \a dt through \a model with
     * \a inputs, each uncertain one read at its mean, before process noise, not normalized: the
     * cells a for-each under \a policy, or, where the model's function is batched, in batches of its
     * batchSize() under Sequential, its input and output in the filter's scratch
     * (internal::forEachBatch(), decisions.md [batched-functions]).
     */
    template <typename P, typename Means, typename Model, typename TimeScalar, typename... Inputs>
    void
    moveMeans(P && policy, Means & means, Model const & model, TimeScalar dt, Inputs const &... inputs)
    {
        auto const & space = m_state.grid().restSpace();
        auto const call = internal::modelWith(std::cref(model), inputs...);
        auto const resolved = internal::resolveProcess(call, space);
        using R = std::remove_cvref_t<decltype(resolved)>;
        auto const step = internal::toScalarTime<Scalar>(dt);
        Eigen::Index const count = means.cols();
        if constexpr (R::BatchedFunction)
        {
            using X = typename R::template Columns<typename R::In, Scalar>;
            using Y = typename R::template Columns<typename R::Out, Scalar>;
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
                        resolved.template gatherColumn<Scalar>(x.col(j), means.col(begin + j));
                    }
                    resolved.stepBatch(Eigen::Map<X const>{x.data(), inRows, length}, step, y);
                    for (Eigen::Index j = 0; j < length; ++j)
                    {
                        means.col(begin + j) = resolved.scattered(means.col(begin + j), y.col(j));
                    }
                }
            );
        }
        else
        {
            internal::forEachIndex(std::forward<P>(policy), count, [&](Eigen::Index i) {
                means.col(i) = resolved.propagateValue(means.col(i), step);
            });
        }
    }

    /** Reserves the scratch for the current number of live cells. */
    void
    reserve()
    {
        m_posterior.reserve(m_state.size());
    }

    /** Records the cells updated in \a result, reweights them by the likelihoods just computed
     * into it, under \a policy, swaps the posterior Gaussians in where \a Posterior says the update
     * wrote them there, and records the total in \a result. An update that wrote the cells where
     * they are, or changed none, passes false.
     *
     * \returns nothing, or WeightError::NonFinite if the likelihood is NaN or +inf, with the weights as they were
     */
    template <bool Posterior = true, typename P, typename ResultAllocator>
    [[nodiscard]] std::expected<void, NumericError>
    finish(P && policy, RbPointMassFilterUpdate<Scalar, ResultAllocator> & result)
    {
        auto const cells = m_state.cells();
        internal::PointLikelihoodsAccess::cells(result).assign(cells.begin(), cells.end());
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

    /** The cells' steps: the model and the method, or under a switching model the IMM recursion,
     * which holds them and its scratch.
     */
    using StepsType = std::conditional_t<
        Switching,
        ImmRecursion<Gaussian<typename Grid_::RestSpace, Scalar>, Model_, Method_, allocator_type>,
        internal::PointSteps<Model_, Method_>>;

    StepsType m_steps;  ///< the model and the method, and the IMM's scratch
    StateType m_state;  ///< the live cells and their distributions

    // Scratch, reused across steps.
    typename StateType::ConditionalsType m_posterior;  ///< the updated distributions
    /// a batched step's input and output, batchColumns() columns
    internal::Buffer<Scalar, allocator_type> m_batch{
        internal::ReBound<allocator_type, Scalar>(m_state.get_allocator())
    };
};

namespace internal
{

/** Whether \a U, given to a point-mass filter's constructor where a covariance form or a propagation
 * method may stand, is the filter's upkeep instead.
 */
template <typename U>
concept GridUpkeepArgument =
    UpkeepArgument<U> && !std::same_as<U, SharedCovariance> && !std::same_as<U, PerPointCovariance>;

}  // namespace internal

/// \cond DEDUCTION_GUIDES
// The method argument's type depends on the model, so it is deduced here; the parameters are in
// the class's order so MSVC also deduces through the PointMassFilter alias. An upkeep, given last,
// is told from a covariance form or a method by its type.
template <
    typename Grid_,
    typename Model_,
    typename Covariance_ = internal::PointCovarianceFor<Model_>,
    typename Method_ = DefaultMethodFor<Model_>,
    typename Conditional>
    requires(!internal::GridUpkeepArgument<Covariance_> && !internal::UpkeepArgument<Method_>)
RbPointMassFilter(Model_, Grid_, Conditional, Covariance_ = {}, Method_ = {}) -> RbPointMassFilter<
    Grid_,
    internal::BoundStep<Model_, typename Grid_::RestSpace, typename Grid_::Scalar>,
    Covariance_,
    Method_>;

template <
    typename Grid_,
    typename Chain,
    typename Motion,
    typename Covariance_ = internal::PointCovarianceFor<internal::SwitchingModelOf<Chain, Motion>>,
    typename Method_ = DefaultMethodFor<internal::SwitchingModelOf<Chain, Motion>>,
    typename Conditional>
    requires(
        internal::isModeChain<Chain>
        && (!internal::GridUpkeepArgument<Covariance_> && !internal::UpkeepArgument<Method_>)
    )
RbPointMassFilter(Chain, Motion, Grid_, Conditional, Covariance_ = {}, Method_ = {}) -> RbPointMassFilter<
    Grid_,
    internal::BoundStep<internal::SwitchingModelOf<Chain, Motion>, typename Grid_::RestSpace, typename Grid_::Scalar>,
    Covariance_,
    Method_>;

template <
    typename Grid_,
    typename Model_,
    typename Covariance_ = internal::PointCovarianceFor<Model_>,
    typename Method_ = DefaultMethodFor<Model_>,
    typename Upkeep_,
    typename Conditional>
    requires internal::GridUpkeepArgument<Upkeep_>
RbPointMassFilter(Model_, Grid_, Conditional, Upkeep_) -> RbPointMassFilter<
    Grid_,
    internal::BoundStep<Model_, typename Grid_::RestSpace, typename Grid_::Scalar>,
    Covariance_,
    Method_,
    Upkeep_>;

template <
    typename Grid_,
    typename Chain,
    typename Motion,
    typename Covariance_ = internal::PointCovarianceFor<internal::SwitchingModelOf<Chain, Motion>>,
    typename Method_ = DefaultMethodFor<internal::SwitchingModelOf<Chain, Motion>>,
    typename Upkeep_,
    typename Conditional>
    requires(internal::isModeChain<Chain> && (internal::GridUpkeepArgument<Upkeep_>))
RbPointMassFilter(Chain, Motion, Grid_, Conditional, Upkeep_) -> RbPointMassFilter<
    Grid_,
    internal::BoundStep<internal::SwitchingModelOf<Chain, Motion>, typename Grid_::RestSpace, typename Grid_::Scalar>,
    Covariance_,
    Method_,
    Upkeep_>;

template <
    typename Grid_,
    typename Model_,
    typename Covariance_,
    typename Method_ = DefaultMethodFor<Model_>,
    typename Upkeep_,
    typename Conditional>
    requires(!internal::GridUpkeepArgument<Covariance_> && internal::GridUpkeepArgument<Upkeep_>)
RbPointMassFilter(Model_, Grid_, Conditional, Covariance_, Upkeep_) -> RbPointMassFilter<
    Grid_,
    internal::BoundStep<Model_, typename Grid_::RestSpace, typename Grid_::Scalar>,
    Covariance_,
    Method_,
    Upkeep_>;

template <
    typename Grid_,
    typename Chain,
    typename Motion,
    typename Covariance_,
    typename Method_ = DefaultMethodFor<internal::SwitchingModelOf<Chain, Motion>>,
    typename Upkeep_,
    typename Conditional>
    requires(
        internal::isModeChain<Chain>
        && (!internal::GridUpkeepArgument<Covariance_> && internal::GridUpkeepArgument<Upkeep_>)
    )
RbPointMassFilter(Chain, Motion, Grid_, Conditional, Covariance_, Upkeep_) -> RbPointMassFilter<
    Grid_,
    internal::BoundStep<internal::SwitchingModelOf<Chain, Motion>, typename Grid_::RestSpace, typename Grid_::Scalar>,
    Covariance_,
    Method_,
    Upkeep_>;

template <
    typename Grid_,
    typename Model_,
    typename Covariance_,
    typename Method_,
    typename Upkeep_,
    typename Conditional>
RbPointMassFilter(Model_, Grid_, Conditional, Covariance_, Method_, Upkeep_) -> RbPointMassFilter<
    Grid_,
    internal::BoundStep<Model_, typename Grid_::RestSpace, typename Grid_::Scalar>,
    Covariance_,
    Method_,
    Upkeep_>;

template <
    typename Grid_,
    typename Chain,
    typename Motion,
    typename Covariance_,
    typename Method_,
    typename Upkeep_,
    typename Conditional>
    requires internal::isModeChain<Chain>
RbPointMassFilter(Chain, Motion, Grid_, Conditional, Covariance_, Method_, Upkeep_) -> RbPointMassFilter<
    Grid_,
    internal::BoundStep<internal::SwitchingModelOf<Chain, Motion>, typename Grid_::RestSpace, typename Grid_::Scalar>,
    Covariance_,
    Method_,
    Upkeep_>;

// The whole-state guides take PointMassFilter's parameters first, in its order, so that MSVC
// 19.52 deduces through the alias; the model and the method follow, since MSVC 19.50 deduces
// through it only a guide that names them as parameters.
template <
    typename Grid_,
    typename Covariance_ = SharedCovariance,
    typename Upkeep_ = upkeep::None,
    typename Model_ = NoProcessModel,
    typename Method_ = methods::Linearized>
    requires(!internal::GridUpkeepArgument<Covariance_>)
RbPointMassFilter(Grid_, Covariance_ = {}) -> RbPointMassFilter<Grid_, Model_, Covariance_, Method_, Upkeep_>;

template <
    typename Grid_,
    typename Covariance_ = SharedCovariance,
    typename Upkeep_ = upkeep::None,
    typename Model_ = NoProcessModel,
    typename Method_ = methods::Linearized>
    requires internal::GridUpkeepArgument<Upkeep_>
RbPointMassFilter(Grid_, Upkeep_) -> RbPointMassFilter<Grid_, Model_, Covariance_, Method_, Upkeep_>;

template <
    typename Grid_,
    typename Covariance_,
    typename Upkeep_,
    typename Model_ = NoProcessModel,
    typename Method_ = methods::Linearized>
    requires(!internal::GridUpkeepArgument<Covariance_> && internal::GridUpkeepArgument<Upkeep_>)
RbPointMassFilter(Grid_, Covariance_, Upkeep_) -> RbPointMassFilter<Grid_, Model_, Covariance_, Method_, Upkeep_>;
/// \endcond

/** \ingroup Filters
 * \brief A Bayesian grid filter: an RbPointMassFilter whose points cover the whole
 * state, so nothing is left %Gaussian.
 *
 * The state is \f$ p(x) = \sum_c P(c) \, \delta(x - p_c) \f$ over the grid's cells, and an update
 * multiplies each cell's probability by \f$ p(z \mid c) \f$. As in the Rao-Blackwellized filter,
 * no probability passes between cells, so the filter suits a state that doesn't move, or moves
 * little against the cell spacing, such as a receiver's position or a fixed bias. The grid's path
 * names a block that is the whole state: <tt>regularGrid<Composite<Position>, Position>(...)</tt>.
 * Cells may have covariances about their centers as in PointGrid. Mixture noise and gates need
 * PerPointCovariance, under which each cell's innovation is evaluated on its own. A measurement
 * known only by its likelihood (a model with logLikelihood(g) and no function), whatever the shape
 * of its error, weights the cells exactly under either form (decisions.md [likelihood-measurements]).
 *
 * The point-mass filter of \ref Bucy1971 "Bucy and Senne (1971)" for a state that does not
 * move, as \ref Bergman1999 "Bergman (1999)", chapter 5, uses it for a position on a terrain
 * map.
 *
 * \code
 * auto filter = PointMassFilter{regularGrid<Composite<Position>, Position>(first, spacing, {200, 200})};
 * filter.update(range);                       // reads Position
 * filter.state().marginal<GridAxis<Position, 0>>();
 * \endcode
 *
 * Its upkeep, given last, is run by maintain():
 *
 * \code
 * auto pruning = PointMassFilter{grid, upkeep::sequence(upkeep::pruneBelow(1e-6), upkeep::pruneToSize(1000))};
 * (void)pruning.update(range);
 * (void)pruning.maintain();   // pruned below the threshold, then to at most 1000 cells
 * \endcode
 */
template <typename Grid_, typename Covariance_ = SharedCovariance, typename Upkeep_ = upkeep::None>
using PointMassFilter = RbPointMassFilter<Grid_, NoProcessModel, Covariance_, methods::Linearized, Upkeep_>;

}  // namespace Emrys

#ifndef EMRYS_FILTER_NO_IO

namespace Emrys
{

namespace internal
{

/** Describes \a filter: its name, and its state nested under it. */
template <typename Grid_, typename Model_, typename Covariance_, typename Method_, typename Upkeep_>
void
describe(
    std::ostream & stream,
    RbPointMassFilter<Grid_, Model_, Covariance_, Method_, Upkeep_> const & filter,
    Indent indent
)
{
    describeFilter(stream, "Rao-Blackwellized point-mass filter", filter.state(), indent);
}

}  // namespace internal

}  // namespace Emrys

#endif  // EMRYS_FILTER_NO_IO
