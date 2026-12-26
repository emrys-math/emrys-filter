#pragma once

/** \file
 * RbPointMassFilter (decisions.md [rb-point-mass] and [rao-blackwellized-core]): a grid of points for one block of
 * the state, each carrying a Kalman filter over the rest, or an IMM filter under a switching model, with the
 * PointMassFilter for a grid that covers the whole state. The last header to read.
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
#include <EmrysFilter/Filters/RbForms.h>
#include <EmrysFilter/Filters/RbUpdate.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Core/Print.h>

namespace Emrys
{

namespace internal
{

/** A cell's distribution by default under \a Model over the rest of \a Grid's state: a %Gaussian, or a hybrid
 * over the switching model's modes. Nothing where \a Grid is no grid, as when a deduction guide is tried on a process
 * model, which so fails to match.
 */
template <typename Grid, typename Model, bool = isSwitchingPointModel<Model>>
struct CellComponentOf
{};

/** Any other model's cells each hold a %Gaussian. */
template <typename Grid, typename Model>
    requires requires { typename Grid::RestSpace; }
struct CellComponentOf<Grid, Model, false>
{
    using type = Gaussian<typename Grid::RestSpace, typename Grid::Scalar>;  ///< the component
};

/** A switching model's cells each hold a hybrid of Gaussians, from the grid's allocator. */
template <typename Grid, typename Model>
    requires requires { typename Grid::RestSpace; }
struct CellComponentOf<Grid, Model, true>
{
    /// the component
    using type = Hybrid<
        Gaussian<typename Grid::RestSpace, typename Grid::Scalar>,
        typename Model::ModeSpaceType,
        typename Grid::allocator_type>;
};

/** Whether \a Grid is a PointGrid. */
template <typename Grid>
inline constexpr bool isPointGrid = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Space_, typename Path_, typename Cells_, typename Covariance_, typename Scalar_, typename Allocator_>
inline constexpr bool isPointGrid<PointGrid<Space_, Path_, Cells_, Covariance_, Scalar_, Allocator_>> = true;

/// \endcond

/** Whether \a Grid is a PointGrid over the whole state, so that its rest is empty. */
template <typename Grid>
inline constexpr bool isWholeStateGrid = [] {
    if constexpr (isPointGrid<Grid>)
    {
        return std::is_same_v<typename Grid::RestSpace, Linear<0>>;
    }
    else
    {
        return false;
    }
}();

/** \returns whether the process model \a Model, or the one a fixed-step model takes over its step, moves the block
 * that \a Grid divides into cells: any model, where the grid covers the whole state, and otherwise one whose
 * writes(), by their types, are every coordinate of the fixed-size state once, the block's included. A model without
 * writes() is one over the rest, and so is one whose types don't decide it.
 */
template <typename Grid, typename Model>
consteval bool
movesSampledBlock()
{
    if constexpr (!isPointGrid<Grid> || std::is_same_v<Model, NoProcessModel> || isSwitchingPointModel<Model>)
    {
        return false;
    }
    else if constexpr (isWholeStateGrid<Grid>)
    {
        return true;
    }
    else if constexpr (requires { typename Model::ModelType; })
    {
        return movesSampledBlock<Grid, typename Model::ModelType>();
    }
    else if constexpr (!requires { Model::template has<NamedArgumentKind::writes>; })
    {
        return false;
    }
    else if constexpr (writesWholeState<Model>)
    {
        return false;
    }
    else
    {
        return staticPartition<Model, typename Grid::SpaceType>() == StaticPartition::holds;
    }
}

/** The space that a point-mass filter's process model writes: the rest of the state, or the whole state where the
 * model moves the sampled block. It has no type where \a Grid is no grid, so that a deduction guide naming it drops
 * out.
 */
template <typename Grid, typename Model>
struct GridStepSpaceOf
{};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Grid, typename Model>
    requires isPointGrid<Grid>
struct GridStepSpaceOf<Grid, Model>
{
    using type =
        std::conditional_t<movesSampledBlock<Grid, Model>(), typename Grid::SpaceType, typename Grid::RestSpace>;
};

/// \endcond

/** The space that a point-mass filter's process model writes (GridStepSpaceOf). */
template <typename Grid, typename Model>
using GridStepSpace = typename GridStepSpaceOf<Grid, Model>::type;

/** The covariance form a point-mass filter over \a Grid with \a Model takes by default: PerPointCovariance where the
 * model moves the block, since the cells' Gaussians are merged, unless there is no rest; and otherwise
 * PointCovarianceFor.
 */
template <typename Grid, typename Model>
using GridCovarianceFor = std::conditional_t<
    movesSampledBlock<Grid, Model>() && !isWholeStateGrid<Grid>,
    PerPointCovariance,
    PointCovarianceFor<Model>>;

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
    [[nodiscard]] Allocator
    get_allocator() const
    {
        return Allocator(m_cells.get_allocator());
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
 * \brief A Rao-Blackwellized point-mass filter: a grid of points for one block of the state, such as
 * a coarse position, each carrying a Kalman filter over the rest.
 *
 * The state is a GridGaussianParams, whose density, a GridGaussian, is
 * \f$ p(x) = \sum_c P(c) \, \delta(x_p - p_c) \, \mathcal{N}(x_r; \mu_c, \Sigma_c) \f$:
 * the block \f$ x_p \f$ named by the grid's path sits at the cell's center \f$ p_c \f$, and the
 * rest \f$ x_r \f$ is %Gaussian given the cell. The centers never move. What the process model writes says
 * whether the block does:
 *
 * - A model of the rest alone leaves the block as it is. propagate() moves each cell's %Gaussian through the
 *   model, and no probability passes between cells.
 * - A model whose writes() are the whole state moves the block. propagate() passes probability between the
 *   cells, as below.
 *
 * update() updates each cell's %Gaussian given its
 * center (see update(prior, measurement, given)) and multiplies each cell's probability by
 * \f$ p(z \mid c) \f$, so measurements nonlinear in the sampled block, such as ranges or a terrain
 * map, weigh the cells exactly, while the rest gets Kalman updates.
 *
 * Where the model moves the block, propagate() is the published filter's, \ref Pocoma2023 "Pocoma et al. (2023)",
 * Algorithm 1 and §III-D. Each live cell \f$ c \f$ propagates the whole state given its center, by the filter's
 * method, to a %Gaussian whose block has mean \f$ m_c \f$ and covariance \f$ S_c \f$, and the cell with center
 * \f$ p_j \f$ gets the probability
 * \f$ P(j) \propto \sum_c P(c) \, \mathcal{N}(p_j; m_c, S_c) \f$ (equations (21) and (22)). The rest given that move is
 * the %Gaussian conditioned on the block at \f$ p_j \f$ (equations (23) and (24)), and the Gaussians that reach a cell
 * are merged into one with their mean and covariance (equations (25) and (26)). With nothing left %Gaussian
 * it is the propagation of \ref Bucy1971 "Bucy and Senne (1971)". The grid must be regular, as the sum gives every
 * cell the same volume, and the covariance PerPointCovariance, as the merge gives each cell its own.
 * It has these limits:
 *
 * - The sum reads the block's density at the centers alone, so it needs \f$ S_c \f$ wide against the cells: a
 *   standard deviation of at least about half the spacing along each axis. Below that the probabilities and the
 *   spread are wrong, and nothing reports it. \f$ S_c \f$ holds the process noise on the block over the step and the
 * rest's own uncertainty as it moves the block, so a longer step widens it. An RbParticleFilter has no such limit.
 * - The grid stays where it is. Probability that moves off its edge is lost, and the rest is normalized.
 * - Every cell of the grid sums over every live cell, so a step costs their product: prune between steps. A cell
 * farther than rounding from every source gets nothing and is not live.
 * - A switching model covers the rest alone.
 *
 * With \a Covariance_ SharedCovariance, every cell has the same covariance: one transform, at the
 * most probable cell, gives the innovation covariance and gain for all of them, and each cell
 * costs an evaluation of the measurement function and a mean update. propagate() likewise takes the covariance from
 * one propagation, at that cell, and moves every mean by the model's function alone, without a sigma-point method's
 * correction of the mean. This is exact when the dynamics and
 * the measurement are affine in the rest of the state with the same Jacobian in every cell; the
 * measurement may depend on the sampled block arbitrarily. Its noise must be one %Gaussian. With
 * PerPointCovariance, each cell is its own Kalman filter, its measurement transformed and its
 * branches reduced by a policy (Collapse, Select, or a Gate) as a KalmanFilter's are. A
 * measurement known only by its likelihood of the sampled block (a model with logLikelihood(g) and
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
 * PruneTail, and PruneToSize remove the improbable cells. The cells don't split: to resolve a sampled block
 * more finely where the probability has gathered, an RbParticleFilter over a static block holds a kernel per
 * particle that a resampler splits (decisions.md [resampler-shape]).
 *
 * With \a Model_ a SwitchingModel over the rest, each cell holds a HybridGaussian over the rest,
 * an IMM filter's state, so each cell is an IMM filter given its center: propagate() mixes each
 * cell's modes, propagates each through its mode's model, and steps the chain, and update() updates
 * each cell as ImmRecursion::update(state, measurement, given, policy) does and multiplies each
 * cell's probability by \f$ p(z \mid c) = \sum_m P(m \mid c) \, p(z \mid m, c) \f$, so noise by
 * mode axis (ModeNoise) updates each mode with the component its value names, as in an ImmFilter.
 * The covariance form is then PerPointCovariance. state().modes() sums the cells' modes.
 * No publication found states this filter: it composes the IMM filter, given a cell's center, with
 * the Rao-Blackwellized point-mass filter, and is one of two exceptions to
 * [published-algorithms-only].
 *
 * The Rao-Blackwellized point-mass filter of \ref Smidl2013 "Šmídl and Gašperin (2013)" and
 * \ref Dunik2019 "Duník et al. (2019)", as given in \ref Pocoma2023 "Pocoma et al. (2023)",
 * §II-C and §II-D: a grid over one block and a Kalman filter per cell. The update given each
 * cell is the Rao-Blackwellized update the particle filters share (see RbUpdate.h); where the
 * measurement does not depend on the rest it reduces to Pocoma et al.'s correction, Algorithm 1,
 * equations (17) and (18). A model of the rest alone is the published filter's propagation for a block that does
 * not move, without its sum over cells [rb-point-mass]. The cell covariance about each center has no source and
 * is the other exception to [published-algorithms-only].
 *
 * The cells' Gaussians may be held in the square-root or U-D form (decisions.md [gaussian-forms]), as the state given
 * holds them: <tt>GridGaussianParams{grid, SqrtGaussianParams{...}}</tt>. Each cell is then propagated and updated as a
 * SqrtKalmanFilter or a UdKalmanFilter is, with no covariance formed, one innovation covariance and gain serving every
 * cell under SharedCovariance as above, and where the model moves the block the Gaussians are conditioned and merged in
 * their factors. propagate() then returns a \c std::expected, since a sigma-point method with a negative center weight
 * may leave no factors. The model's function is called for each cell on its own, or for its sigma points together,
 * rather than for a batch of cells (decisions.md [batched-functions]). The information forms are refused: a cell with
 * no information has no likelihood to weight it by.
 *
 * A cell starts as probable as any other, and GridGaussianParams::setWeights() gives a prior that is not uniform before
 * the filter takes the state.
 *
 * The state and the filter's scratch come from the grid's allocator (see \ref Allocation), and the
 * scratch is reused, so steps allocate nothing once one has run with as many live cells, except
 * that an update of hybrid cells allocates the IMM result it reuses from cell to cell, that an update under mixture
 * noise allocates each cell's branches, and that
 * under a policy other than Sequential each batch of hybrid cells allocates its own IMM scratch and result.
 *
 * \code
 * using State = Composite<Position, ClockBias>;
 * auto const grid = regularGrid<State, Position>(first, spacing, {200, 200});
 * auto filter = RbPointMassFilter{RandomWalk<ClockBias>{0.01}, GridGaussianParams{grid, initialBias}};
 * filter.propagate(dt);
 * auto const updated = filter.update(range);  // reads Position and ClockBias
 * filter.state().marginal<GridAxis<Position, 0>>();
 * filter.state().toDensity()->collapsed();    // the whole state as one GaussianParams
 * upkeep::pruneBelow(1e-12)(filter.state());
 *
 * // A block that moves: the model writes the position and the velocity.
 * auto moving = RbPointMassFilter{
 *     ConstantVelocity<Position, Velocity>{q},
 *     GridGaussianParams{positions, initialVelocity, PerPointCovariance{}}
 * };
 * if (!moving.propagate(dt)) { ... }   // no probability reached the grid: the state is unchanged
 * \endcode
 *
 * \tparam Grid_        the fixed points (see PointGrid)
 * \tparam Model_       the process model over the rest of the state, or over the whole state for a block that
 *                      moves, such as a ProcessModel, or a FixedStepModel over the grid's restSpace() or
 *                      space(), with which propagate() takes no time step; a SwitchingModel gives each cell a hybrid
 * \tparam Covariance_  SharedCovariance or PerPointCovariance; PerPointCovariance under a
 *                      SwitchingModel, or where the model moves the block
 * \tparam Method_      the propagation method; a FixedStepModel's own; under a SwitchingModel,
 *                      that of each mode whose model carries none of its own (see withMethod()),
 *                      and ModelsMethod with fixed-step models
 * \tparam Upkeep_      the upkeep maintain() runs on the state (see \ref Upkeep), upkeep::None unless given
 *                      one, such as pruning
 * \tparam Component_   a cell's distribution over the rest, the state's: a Gaussian, a SqrtGaussian, or a UdGaussian,
 *                      or a Hybrid of one of them under a SwitchingModel; a Gaussian or a Hybrid of it by default
 *
 * \sa GridGaussianParams, PointGrid, update(prior, measurement, given), \ref Filters
 */
template <
    typename Grid_,
    typename Model_,
    typename Covariance_ = internal::GridCovarianceFor<Grid_, Model_>,
    typename Method_ = DefaultMethodFor<Model_>,
    typename Upkeep_ = upkeep::None,
    typename Component_ = typename internal::CellComponentOf<Grid_, Model_>::type>
class RbPointMassFilter
    : public internal::HeldUpkeep<RbPointMassFilter<Grid_, Model_, Covariance_, Method_, Upkeep_, Component_>, Upkeep_>
{
    using UpkeepBase = internal::HeldUpkeep<RbPointMassFilter, Upkeep_>;  ///< what holds the upkeep

    /** The %Gaussian a cell holds, itself or each mode's, and the whole state's in the same form. */
    using CellGaussian = typename internal::GaussianIn<Params<Component_>>::type;
    using WholeGaussian = internal::FormOver<CellGaussian, typename Grid_::SpaceType>;  ///< the whole state's
    using RbForm = internal::RbForm<WholeGaussian>;                                     ///< the form's steps
    using PropagationResult = typename RbForm::Result;  ///< nothing, or a \c std::expected for factors

    /** Whether the cells' Gaussians hold factors of their covariances. */
    static constexpr bool Factors = internal::RootPointGaussian<CellGaussian>;

    static constexpr bool Shared = std::is_same_v<Covariance_, SharedCovariance>;  ///< one covariance for all cells

    /** Whether each cell holds a hybrid, an IMM filter's state, under a switching model. */
    static constexpr bool Switching = internal::isSwitchingPointModel<Model_>;

    /** Whether the grid covers the whole state, so that nothing is left %Gaussian. */
    static constexpr bool WholeState = internal::isWholeStateGrid<Grid_>;

    /** Whether the process model moves the sampled block, so that propagate() passes probability between cells. */
    static constexpr bool MovesBlock = internal::movesSampledBlock<Grid_, Model_>();

    static_assert(
        !MovesBlock || Grid_::Regular,
        "a process model that moves the sampled block needs a regular grid, regularGrid(): the sum over cells that "
        "propagates it gives each the same volume (decisions.md [rb-point-mass])"
    );
    static_assert(
        !MovesBlock || WholeState || !Shared,
        "a process model that moves the sampled block merges the Gaussians that reach each cell, which gives each a "
        "covariance of its own: give the state PerPointCovariance (decisions.md [rb-point-mass])"
    );

    static_assert(
        Switching != internal::PointGaussian<Params<Component_>>,
        "a switching model takes a state whose cells each hold a hybrid over its modes, and any other model one whose "
        "cells each hold a Gaussian"
    );
    static_assert(
        !WholeState || !internal::RootPointGaussian<Params<Component_>>,
        "a grid over the whole state leaves nothing Gaussian, so there is no form to hold it in: use a PointMassFilter"
    );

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
    using StateType = GridGaussianParams<Grid_, Covariance_, Component_>;
    using ConditionalType = typename StateType::ConditionalType;  ///< a cell's distribution over the rest
    using allocator_type = typename StateType::allocator_type;    ///< the state's allocator

    /** A filter with process model \a model over the rest of the state, or the whole state where it moves the sampled
     * block, initial state \a state, propagation method \a method, which a fixed-step model carries instead, and
     * upkeep \a upkeep, which maintain() runs. The state holds a hybrid per cell under a switching model, and
     * PerPointCovariance where the model moves the block. Its scratch comes from the state's allocator. The model is
     * not deduced from here, so that the deduction guides below, which bind fixedStep()'s result to the space the
     * model steps, deduce the filter's arguments.
     */
    RbPointMassFilter(
        std::type_identity_t<Model_> model,
        StateType state,
        MethodFor<Model_, Method_> method = {},
        std::type_identity_t<Upkeep_> upkeep = {}
    )
        requires(!std::is_same_v<Model_, NoProcessModel>)
        : RbPointMassFilter{std::in_place, std::move(model), std::move(state), std::move(method), std::move(upkeep)}
    {}

    /** As RbPointMassFilter(model, state), with the default propagation method and upkeep \a upkeep, which maintain()
     * runs.
     */
    RbPointMassFilter(std::type_identity_t<Model_> model, StateType state, std::type_identity_t<Upkeep_> upkeep)
        requires(!std::same_as<Upkeep_, Emrys::upkeep::None> && !std::is_same_v<Model_, NoProcessModel>)
        : RbPointMassFilter{
              std::in_place,
              std::move(model),
              std::move(state),
              MethodFor<Model_, Method_>{},
              std::move(upkeep)
          }
    {}

    /** As the constructor that takes a switching model, with the SwitchingModel of the chain \a chain on
     * the modes and the motion \a motion, one process model or a byMode() of them [by-mode]:
     * <tt>RbPointMassFilter{chain, motion, state}</tt>. The arguments after them are that constructor's.
     */
    template <typename Chain, typename Motion, typename... Rest>
        requires internal::isModeChain<Chain>
    RbPointMassFilter(Chain chain, Motion motion, StateType state, Rest &&... rest)
        : RbPointMassFilter{
              Model_(SwitchingModel{std::move(chain), std::move(motion)}),
              std::move(state),
              std::forward<Rest>(rest)...
          }
    {}

    /** A filter whose points cover the whole state (see PointMassFilter), which does not move, with every cell equally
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

    /** Replaces the state, as when reinitializing, with one whose rest, or whole state where the process model moves
     * the block, the model's writes partition, as the constructor's must. The scratch follows the new state's allocator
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
            m_moves = decltype(m_moves){internal::ReBound<allocator_type, CellMove>(m_state.get_allocator())};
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

    /** Moves the sampled block and the rest forward by \a dt, any TimeStep (see \ref Time), through the process
     * model, which writes the whole state, with \a inputs passed as in Emrys::propagate(): every cell's probability
     * and %Gaussian become those that the live cells' propagations give it (see the class). A PointMassFilter takes
     * sure inputs alone.
     *
     * \returns nothing; or, with the state unchanged, NumericError::NotPositiveDefinite if the block's propagated
     *          covariance is not positive definite, as without process noise on the block, NumericError::ZeroSum if no
     *          cell gets any probability, as when the state has left the grid, or NumericError::NonFinite if a
     *          probability is NaN
     */
    template <typename... Inputs>
        requires(!isFixedStep<Model_> && MovesBlock)
    [[nodiscard]] std::expected<void, NumericError>
    propagate(TimeStep<Scalar> auto const & dt, Inputs const &... inputs)
    {
        return propagate(execution::sequential, dt, inputs...);
    }

    /** propagate(dt, inputs...) of a model that moves the block, under \a policy: a for-each over the live cells and
     * then over the grid's, so the result matches Sequential's to the rounding of the total probability (see
     * \ref Execution). The process model's function then runs for several cells at once.
     */
    template <ExecutionPolicy P, typename... Inputs>
        requires(!isFixedStep<Model_> && MovesBlock)
    [[nodiscard]] std::expected<void, NumericError>
    propagate(P && policy, TimeStep<Scalar> auto const & dt, Inputs const &... inputs)
    {
        Scalar const step = internal::toScalarTime<Scalar>(dt);
        auto const call = internal::modelWith(std::cref(m_steps.model()), inputs...);
        auto const resolved = internal::resolveProcess(call, m_state.grid().space());
        return moveBetweenCells(policy, resolved, internal::particleNoise(resolved.template noise<Scalar>(step)), step);
    }

    /** Moves the sampled block and the rest forward by the fixed-step model's step, as propagate(dt, inputs...) does,
     * and returns what it does.
     */
    template <typename... Inputs>
        requires(
            isFixedStep<Model_> && MovesBlock
            && !internal::leadsWithPolicy<Inputs...> && !internal::leadsWithSteps<Inputs...>
        )
    [[nodiscard]] std::expected<void, NumericError>
    propagate(Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        return propagate(execution::sequential, inputs...);
    }

    /** propagate(inputs...) of a model that moves the block, under \a policy, as propagate(policy, dt, inputs...)
     * runs.
     */
    template <ExecutionPolicy P, typename... Inputs>
        requires(isFixedStep<Model_> && MovesBlock && !internal::leadsWithSteps<Inputs...>)
    [[nodiscard]] std::expected<void, NumericError>
    propagate(P && policy, Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        auto const & model = m_steps.model();
        auto const call = internal::modelWith(std::cref(model.model()), inputs...);
        auto const resolved = internal::resolveProcess(call, m_state.grid().space());
        return moveBetweenCells(policy, resolved, internal::particleNoise(model.noise()), model.timeStep());
    }

    /** Moves the sampled block and the rest forward by \a steps of the fixed-step model, as that many calls of
     * propagate(inputs...) do, with \a inputs at every step.
     *
     * \returns nothing, or the first failed step's error, with the state as the steps before it left it
     */
    template <typename... Inputs>
        requires(isFixedStep<Model_> && MovesBlock)
    [[nodiscard]] std::expected<void, NumericError>
    propagate(Steps steps, Inputs const &... inputs)
    {
        return propagate(execution::sequential, steps, inputs...);
    }

    /** propagate(steps, inputs...) of a model that moves the block, under \a policy, as that many calls of
     * propagate(policy, inputs...) run.
     */
    template <ExecutionPolicy P, typename... Inputs>
        requires(isFixedStep<Model_> && MovesBlock)
    [[nodiscard]] std::expected<void, NumericError>
    propagate(P && policy, Steps steps, Inputs const &... inputs)
    {
        EMRYS_FILTER_ASSERT(steps.count >= 0 && "the number of steps must be nonnegative");
        for (Eigen::Index i = 0; i < steps.count; ++i)
        {
            if (auto const moved = propagate(policy, inputs...); !moved)
            {
                return moved;
            }
        }
        return {};
    }

    /** Moves each live cell's %Gaussian forward by \a dt, any TimeStep (see \ref Time), through the
     * process model, with \a inputs passed as in Emrys::propagate(). The points and their
     * probabilities don't change, as the model leaves the block as it is.
     *
     * \returns nothing for Gaussians that hold their covariance; for those that hold its factors, in the square-root or
     *          U-D form, a \c std::expected with NumericError::NotPositiveDefinite where a negative center weight
     * leaves a propagated covariance indefinite, with the state unchanged, or with a hybrid per cell, with the modes
     *          that failed as ImmRecursion::propagate() leaves them (decisions.md [fallible-steps])
     */
    template <typename... Inputs>
        requires(!isFixedStep<Model_> && !MovesBlock)
    [[nodiscard]] auto
    propagate(TimeStep<Scalar> auto const & dt, Inputs const &... inputs)
    {
        return propagate(execution::sequential, dt, inputs...);
    }

    /** propagate(dt, inputs...) under \a policy, a for-each over the live cells, so the result is
     * Sequential's (see \ref Execution). The process model's function then runs for several
     * cells at once, and with a hybrid per cell its allocator is called from several threads. A PointMassFilter
     * without a process model has nothing to move.
     */
    template <ExecutionPolicy P, typename... Inputs>
        requires(!isFixedStep<Model_> && !MovesBlock)
    [[nodiscard]] auto
    propagate([[maybe_unused]] P && policy, TimeStep<Scalar> auto const & dt, [[maybe_unused]] Inputs const &... inputs)
    {
        [[maybe_unused]] Scalar const step = internal::toScalarTime<Scalar>(dt);
        if constexpr (Switching)
        {
            auto const chainOverStep = m_steps.model().transition(step);
            return moveHybrids(std::forward<P>(policy), [&](auto & hybrid, auto & scratch) {
                return m_steps.propagateWith(scratch, hybrid, chainOverStep, step, inputs...);
            });
        }
        else if constexpr (StagesPropagation<Inputs...>)
        {
            propagateStaged(std::forward<P>(policy), step, inputs...);
        }
        else if constexpr (!std::is_same_v<Model_, NoProcessModel>)
        {
            return moveCells(
                std::forward<P>(policy),
                [&](auto & cell) {
                    if constexpr (Factors)
                    {
                        return internal::propagateInPlace(m_steps.method(), cell, m_steps.model(), step, inputs...);
                    }
                    else
                    {
                        cell = Emrys::propagate(m_steps.method(), cell, m_steps.model(), step, inputs...);
                    }
                },
                [&](auto & means) {
                    moveMeans(policy, means, m_steps.model(), step, inputs...);
                }
            );
        }
        else
        {
            static_assert(
                sizeof...(Inputs) == 0,
                "a point-mass filter over the whole state without a process model takes no input"
            );
        }
    }

    /** Moves each live cell's %Gaussian forward by the fixed-step model's step, with \a inputs
     * passed as in Emrys::propagate(), and returns what propagate(dt, inputs...) does. The points and their
     * probabilities don't change.
     */
    template <typename... Inputs>
        requires(
            isFixedStep<Model_> && !MovesBlock
            && !internal::leadsWithPolicy<Inputs...> && !internal::leadsWithSteps<Inputs...>
        )
    [[nodiscard]] auto
    propagate(Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        return propagate(execution::sequential, inputs...);
    }

    /** propagate(inputs...) under \a policy, as propagate(policy, dt, inputs...) runs. */
    template <ExecutionPolicy P, typename... Inputs>
        requires(isFixedStep<Model_> && !MovesBlock && !internal::leadsWithSteps<Inputs...>)
    [[nodiscard]] auto
    propagate(P && policy, Inputs const &... inputs)
    {
        internal::rejectTimeStep<Inputs...>();
        if constexpr (Switching)
        {
            return moveHybrids(std::forward<P>(policy), [&](auto & hybrid, auto & scratch) {
                return m_steps.propagateWith(scratch, hybrid, inputs...);
            });
        }
        else if constexpr (StagesPropagation<Inputs...>)
        {
            propagateStaged(std::forward<P>(policy), inputs...);
        }
        else
        {
            return moveCells(
                std::forward<P>(policy),
                [&](auto & cell) {
                    if constexpr (Factors)
                    {
                        return internal::propagateInPlace(cell, m_steps.model(), inputs...);
                    }
                    else
                    {
                        cell = Emrys::propagate(cell, m_steps.model(), inputs...);
                    }
                },
                [&](auto & means) {
                    moveMeans(policy, means, m_steps.model().model(), m_steps.model().timeStep(), inputs...);
                }
            );
        }
    }

    /** Moves each live cell's %Gaussian forward by \a steps of the fixed-step model, as that many
     * calls of propagate(inputs...) do, with \a inputs at every step.
     *
     * \returns what propagate(inputs...) does: for factors, the first failed step's error, the steps after it not taken
     */
    template <typename... Inputs>
        requires(isFixedStep<Model_> && !MovesBlock)
    [[nodiscard]] auto
    propagate(Steps steps, Inputs const &... inputs)
    {
        return propagate(execution::sequential, steps, inputs...);
    }

    /** propagate(steps, inputs...) under \a policy, as that many calls of propagate(policy, inputs...)
     * run.
     */
    template <ExecutionPolicy P, typename... Inputs>
        requires(isFixedStep<Model_> && !MovesBlock)
    [[nodiscard]] auto
    propagate(P && policy, Steps steps, Inputs const &... inputs) -> PropagationResult
    {
        EMRYS_FILTER_ASSERT(steps.count >= 0 && "the number of steps must be nonnegative");
        for (Eigen::Index i = 0; i < steps.count; ++i)
        {
            if constexpr (Factors)
            {
                if (auto const moved = propagate(policy, inputs...); !moved)
                {
                    return moved;
                }
            }
            else
            {
                propagate(policy, inputs...);
            }
        }
        return PropagationResult();
    }

    /** The result of update(): the cells and per-cell arrays from the filter's allocator. */
    using UpdateType = RbPointMassFilterUpdate<Scalar, allocator_type>;

    /** Conditions each live cell's %Gaussian on \a measurement given the cell's center, by the
     * measurement's own method, and multiplies each cell's probability by \f$ p(z \mid c) \f$.
     * With SharedCovariance, the measurement's noise must be one %Gaussian, and each cell's predicted measurement is
     * the model's function at its mean, without a sigma-point method's correction of that mean, which is zero for a
     * measurement affine in the rest; with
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
     * failed one, or under a policy other than Sequential some of the others, updated and the probabilities as they
     * were [update-outcomes]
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

    /** With SharedCovariance, one innovation covariance and one gain serve every cell, so there is no reduction of
     * a cell's own branches to choose: a compile error that names PerPointCovariance.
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
                [&] {
                    return m_steps.template emptyGivenUpdate<M, SpaceType, PathType>(get_allocator(), modeCount());
                },
                [&](auto & cell, auto const & sampled, auto & scratch, auto & cellResult) {
                    using Value = std::remove_cvref_t<decltype(sampled)>;
                    return m_steps.updateWith(
                        scratch,
                        cell,
                        measurement,
                        GivenBlock<SpaceType, PathType, Value>{m_state.grid().space(), sampled},
                        reducing,
                        cellResult
                    );
                },
                result
            );
        }
        else if constexpr (Switching)
        {
            using PathType = typename Grid_::PathType;
            auto const f =
                internal::BlockGivenMeasurement<Scalar, SpaceType, PathType, M>{m_state.grid().space(), measurement};
            return updateCells(
                std::forward<P>(executionPolicy),
                [&] {
                    return m_steps.template emptyGivenUpdate<M, SpaceType, PathType>(get_allocator(), modeCount());
                },
                [&](auto & cell, auto const & sampled, auto & scratch, auto & cellResult) {
                    return m_steps.updateGivenWith(scratch, cell, f, sampled, reducing, cellResult);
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

protected:

    /** The constructor the public ones that take a model, and PointMassFilter's, forward to: each argument by rvalue
     * reference, so that the model and the state move once, from the public constructor's parameters into the filter
     * (decisions.md [moved-models]).
     */
    RbPointMassFilter(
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
    {
        assertModelPartitions(m_state);
        reserve();
    }

private:

    /** Asserts that the process model's writes, or every mode's under a switching model, partition
     * the rest of \a state's space, or the whole of it where the model moves the block: the check of the constructor
     * that takes a model, and of setState().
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
        else if constexpr (MovesBlock)
        {
            internal::assertPartitions(m_steps.model(), state.grid().space());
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

    /** Moves each live cell's hybrid where it is by \a moveCell(hybrid, scratch), the cells a for-each under
     * \a policy in batches, each with the scratch its steps write (internal::forEachHybridBatch()).
     *
     * \returns nothing, or for factors the error of a cell whose move failed, the first's under Sequential
     */
    template <typename P, typename MoveCell>
    PropagationResult
    moveHybrids(P && policy, MoveCell const & moveCell)
    {
        m_state.m_stamp.touchValues();
        auto failure = internal::FirstError{};
        internal::forEachHybridBatch(
            std::forward<P>(policy),
            m_state.size(),
            m_steps,
            [&](Eigen::Index begin, Eigen::Index length, auto & scratch) {
                for (Eigen::Index i = begin; i < begin + length; ++i)
                {
                    if constexpr (Factors)
                    {
                        if (auto const moved = moveCell(m_state.m_conditionals.conditional(i), scratch); !moved)
                        {
                            failure.set(moved.error());
                        }
                    }
                    else
                    {
                        moveCell(m_state.m_conditionals.conditional(i), scratch);
                    }
                }
            }
        );
        if constexpr (Factors)
        {
            return failure.result();
        }
    }

    /** Updates each live cell's hybrid where it is by \a updateCell(cell, sampled, scratch, cellResult), with
     * the cell's center as \a sampled and a \a cellResult that \a emptyResult() makes and the cells reuse (see
     * internal::updateHybridsGiven()), the cells a for-each under \a policy, then
     * reweights the cells by their evidence as finish() does. A cell no mode accepts keeps its
     * hybrid, which the recursion leaves as it was, and gets likelihood zero, so a measurement no
     * cell accepts leaves the state as it was. Nothing is copied to undo a failure (decisions.md
     * [update-outcomes]): a cell whose update fails keeps its hybrid, and the cells updated before it keep
     * theirs updated, with the probabilities as they were.
     *
     * \returns nothing, or a failed cell's error, the first's under Sequential
     */
    template <typename P, typename EmptyResult, typename UpdateCell, typename ResultAllocator>
    [[nodiscard]] std::expected<void, NumericError>
    updateCells(
        P && policy,
        EmptyResult const & emptyResult,
        UpdateCell const & updateCell,
        RbPointMassFilterUpdate<Scalar, ResultAllocator> & result
    )
    {
        // Each cell's hybrid is updated in place below, so a density of the state is stale.
        m_state.m_stamp.touchValues();
        auto const updated = internal::updateHybridsGiven(
            policy,
            m_steps,
            m_state.points(),
            m_state.m_conditionals,
            internal::PointLikelihoodsAccess::points(result),
            emptyResult,
            updateCell
        );
        if (!updated)
        {
            return updated;
        }
        return finish<false>(std::forward<P>(policy), result);
    }

    using WholeForm = internal::PointForm<WholeGaussian>;            ///< how the whole state is conditioned
    using SampledVector = typename Grid_::SampledVector;             ///< a value of the sampled block
    using RestMoments = Moments<typename Grid_::RestSpace, Scalar>;  ///< a mean and covariance of the rest
    /** A gain from the sampled block's differences to the rest's. */
    using BlockGain = internal::MatrixOf<
        Scalar,
        RestMoments::DifferenceDimensionAtCompileTime,
        Moments<typename Grid_::SampledSpace, Scalar>::DifferenceDimensionAtCompileTime,
        RestMoments::MaxDifferenceDimensionAtCompileTime,
        Moments<typename Grid_::SampledSpace, Scalar>::MaxDifferenceDimensionAtCompileTime>;

    /** \returns how the rest depends on the block that \a split samples under the whole state's propagation
     * \a propagated; nothing where there is no rest
     */
    template <typename Propagated>
    [[nodiscard]] static auto
    conditioningOf(
        [[maybe_unused]] internal::BlockSplit<SpaceType, typename Grid_::PathType> const & split,
        [[maybe_unused]] Propagated const & propagated
    )
    {
        if constexpr (WholeState)
        {
            return internal::NoReference{};
        }
        else
        {
            return internal::conditionPropagated(split, propagated);
        }
    }

    /** A live cell's propagation over the whole state, as the cells it reaches read it: where it puts the block, and
     * the rest given the block there.
     */
    struct CellMove
    {
        /// the density of the block, from its covariance or a factor of it
        using Block = typename RbForm::template BlockDensity<internal::BlockSplit<SpaceType, typename Grid_::PathType>>;

        Scalar logWeight = 0;                           ///< the cell's log-probability
        Block block{};                                  ///< the block propagated
        typename RestMoments::VectorType restMean{};    ///< the rest's propagated mean
        internal::SpreadOf<CellGaussian> restSpread{};  ///< the rest's covariance given the block, as the form holds it
        BlockGain gain{};                               ///< how the block's offset from its mean moves the rest's mean

        /** \returns the log of the cell's probability times the density at \a center of the block propagated from it;
         * \f$ -\infty \f$ farther from its mean than where the density has fallen by the scalar's rounding, so that a
         * cell no source reaches is not live
         */
        [[nodiscard]] Scalar
        logArrivalAt(SampledVector const & center) const
        {
            Scalar const reach = Scalar(-2) * Eigen::numext::log(Eigen::NumTraits<Scalar>::epsilon());
            Scalar const distance = block.squaredDistance(center);
            // A NaN distance is not beyond the reach, so it goes on to the total, which reports it.
            return distance > reach ? -Eigen::NumTraits<Scalar>::infinity()
                                    : Scalar(logWeight + block.logPeak() - Scalar(0.5) * distance);
        }
    };

    /** \returns the CellMove of the live cell at position \a i through \a propagate, the whole state's step, with the
     * process noise \a noise, as the form adds it, and the uncertain inputs \a inputs, or NotPositiveDefinite if the
     * block's covariance is not positive definite
     */
    template <typename Split, typename Noise, typename Propagate, typename... Inputs>
    [[nodiscard]] std::expected<CellMove, NumericError>
    moveOf(
        Eigen::Index i,
        Split const & split,
        Noise const & noise,
        Propagate const & propagate,
        Inputs const &... inputs
    ) const
    {
        using WholeMoments = Moments<SpaceType, Scalar>;
        constexpr int BlockValues = valueDimensionAtCompileTime<typename Grid_::SampledSpace>;
        auto const & space = m_state.grid().space();
        SampledVector const sampled = m_state.center(i);
        // The factors are made in the order their conditioning reads, so that they are factored once.
        [[maybe_unused]] auto const order = WholeForm::orderOf(split);
        auto const outcome = [&]() -> typename RbForm::template OutcomeIn<std::remove_cvref_t<decltype(order)>> {
            if constexpr (WholeState)
            {
                static_assert(
                    sizeof...(Inputs) == 0,
                    "a PointMassFilter's propagation has no Gaussian part to carry an uncertain input: "
                    "give it as a sure input, and its covariance as process noise"
                );
                typename WholeMoments::VectorType mean =
                    propagate(split.assemble(m_state.conditional(i).mean(), sampled));
                normalizeValues(space, mean);
                return {
                    space,
                    std::move(mean),
                    internal::denseCovariance<typename WholeMoments::MatrixType>(noise.covariance)
                };
            }
            else
            {
                auto const step = internal::PointGivenStep<Propagate, Split, SampledVector>{propagate, split, sampled};
                return RbForm::step(
                    m_steps.method(),
                    step,
                    space,
                    m_state.m_conditionals.conditional(i),
                    noise,
                    order,
                    inputs...
                );
            }
        }();
        if (!internal::holdsValue(outcome))
        {
            return std::unexpected{internal::errorOf(outcome)};
        }
        auto const & whole = internal::heldValue(outcome);
        BlockRows const rows = split.sampledRows();
        auto conditioning = conditioningOf(split, whole);
        auto block = RbForm::blockDensity(
            split,
            whole,
            conditioning,
            internal::middleRowsOf<BlockValues>(whole.mean(), rows.start, rows.size)
        );
        if (!block)
        {
            return std::unexpected{block.error()};
        }
        auto move = CellMove{};
        move.logWeight = m_state.logWeight(i);
        move.block = *std::move(block);
        if constexpr (!WholeState)
        {
            move.restMean = whole.mean()(split.restIndices());
            move.restSpread = std::move(conditioning.spread);
            move.gain = std::move(conditioning.gain);
        }
        return move;
    }

    /** Passes probability between the cells by the resolved process model \a resolved over \a step, with the process
     * noise \a noise: the body of every form of propagate() of a model that moves the block, \ref Pocoma2023
     * "Pocoma et al. (2023)", Algorithm 1, equations (21) to (26). The state is written once the total probability is
     * known to be finite and nonzero.
     */
    template <typename P, typename Resolved, typename Noise, typename TimeScalar>
    [[nodiscard]] std::expected<void, NumericError>
    moveBetweenCells(P && policy, Resolved const & resolved, Noise const & noise, TimeScalar step)
    {
        auto const & grid = m_state.grid();
        auto const split = internal::BlockSplit<SpaceType, typename Grid_::PathType>{grid.space()};
        auto const propagate = internal::wholeStep(resolved, step);
        auto const formNoise = internal::wholeNoise<WholeGaussian>(noise);
        Eigen::Index const sources = m_state.size();
        m_moves.resize(std::size_t(sources));
        auto failure = internal::FirstError{};
        internal::forEachIndex(policy, sources, [&](Eigen::Index i) {
            auto move = std::apply(
                [&](auto const &... uncertain) {
                    return moveOf(i, split, formNoise, propagate, internal::inputOf(uncertain)...);
                },
                resolved.inputs()
            );
            if (move)
            {
                m_moves[std::size_t(i)] = *std::move(move);
            }
            else
            {
                failure.set(move.error());
            }
        });
        if (auto const moved = failure.result(); !moved)
        {
            return moved;
        }
        // Each cell's probability, equations (21) and (22). The cells' volume is the same, so it is left to the total.
        m_batch.resize(std::size_t(grid.size()));
        internal::forEachIndex(policy, grid.size(), [&](Eigen::Index c) {
            SampledVector const center = grid.center(c);
            auto arriving = LogSumExp<Scalar>{};
            for (CellMove const & move : m_moves)
            {
                arriving.add(move.logArrivalAt(center));
            }
            m_batch[std::size_t(c)] = arriving.value();
        });
        auto const arrived = std::span<Scalar const>{m_batch.data(), m_batch.size()};
        auto const total = internal::logTotalWeight<Scalar>(policy, arrived);
        if (!total)
        {
            return std::unexpected{total.error()};
        }
        m_state.setCells(arrived, *total);
        if constexpr (!WholeState)
        {
            // The rest at each live cell: the Gaussians conditioned on the block there, equations (23) and (24), merged
            // by their moments, equations (25) and (26).
            internal::forEachIndex(policy, m_state.size(), [&](Eigen::Index i) {
                SampledVector const center = m_state.center(i);
                m_state.m_conditionals.conditional(i) = internal::PointForm<ConditionalType>::merge(
                    split.restSpace(),
                    sources,
                    [&](Eigen::Index k) {
                        CellMove const & move = m_moves[std::size_t(k)];
                        typename RestMoments::VectorType mean = Emrys::plus(
                            split.restSpace(),
                            move.restMean,
                            internal::multiply(
                                move.gain,
                                Emrys::minus(split.sampledSpace(), center, move.block.mean()).eval()
                            )
                        );
                        return mean;
                    },
                    [&](Eigen::Index k) -> auto const & {
                        return m_moves[std::size_t(k)].restSpread;
                    },
                    [&](Eigen::Index k) {
                        return m_moves[std::size_t(k)].logArrivalAt(center);
                    },
                    arrived[std::size_t(m_state.cell(i))]
                );
            });
        }
        return {};
    }

    /** Whether propagate() moves the cells' Gaussians, each its own, with \a Inputs by one call of
     * the model's batched function per batch of cells (internal::stagesPropagation, decisions.md
     * [batched-functions]); a shared covariance moves every mean in one call already (moveMeans()), and a cell that
     * holds factors calls the function itself.
     */
    template <typename... Inputs>
    static constexpr bool StagesPropagation = [] {
        if constexpr (Shared || Switching || Factors || std::is_same_v<Model_, NoProcessModel>)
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

    /** Moves each live cell's %Gaussian by \a moveCell, which moves one where it is, or under SharedCovariance, the
     * most probable cell's by \a moveCell for the shared covariance and every mean by
     * \a propagateMeans: the body of every form of propagate(), the cells a for-each under \a policy.
     *
     * \returns nothing, or for factors, with the state unchanged, the error of a cell whose move failed, the first's
     *          under Sequential
     */
    template <typename P, typename MoveCell, typename PropagateMeans>
    PropagationResult
    moveCells(P && policy, MoveCell const & moveCell, [[maybe_unused]] PropagateMeans const & propagateMeans)
    {
        m_state.m_stamp.touchValues();
        auto & conditionals = m_state.m_conditionals;
        static_assert(!Switching);
        if constexpr (Shared)
        {
            ConditionalType propagated = conditionals.conditional(m_state.mostProbable());
            if constexpr (Factors)
            {
                if (auto const moved = moveCell(propagated); !moved)
                {
                    return std::unexpected{moved.error()};
                }
            }
            else
            {
                moveCell(propagated);
            }
            auto means = conditionals.means();
            propagateMeans(means);
            normalizeValues(m_state.grid().restSpace(), means);
            conditionals.sharedSpread() = internal::PointForm<ConditionalType>::spreadOf(propagated);
            return PropagationResult();
        }
        else if constexpr (Factors)
        {
            // The moved cells are built in the scratch, so that a cell that fails leaves the state as it was.
            m_posterior.resizeLike(conditionals);
            auto failure = internal::FirstError{};
            internal::forEachIndex(std::forward<P>(policy), conditionals.size(), [&](Eigen::Index i) {
                auto & cell = m_posterior.conditional(i);
                cell = conditionals.conditional(i);
                if (auto const moved = moveCell(cell); !moved)
                {
                    failure.set(moved.error());
                }
            });
            if (auto const moved = failure.result(); !moved)
            {
                return moved;
            }
            conditionals.swap(m_posterior);
            return {};
        }
        else
        {
            internal::forEachIndex(std::forward<P>(policy), conditionals.size(), [&](Eigen::Index i) {
                moveCell(conditionals.conditional(i));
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
        ImmRecursion<Density<CellGaussian>, Model_, Method_, allocator_type>,
        internal::PointSteps<Model_, Method_>>;

    StepsType m_steps;  ///< the model and the method, and the IMM's scratch
    StateType m_state;  ///< the live cells and their distributions

    // Scratch, reused across steps.
    typename StateType::ConditionalsType m_posterior;  ///< the updated distributions
    /// the live cells' propagations, where the model moves the block
    internal::Buffer<CellMove, allocator_type> m_moves{
        internal::ReBound<allocator_type, CellMove>(m_state.get_allocator())
    };
    /// a batched step's input and output, batchColumns() columns, or each cell's probability in a move between cells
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
// The method argument's type depends on the model, so it is deduced here; the parameters are in the class's order, and
// the state's component is carried over, whose form names what a fixed-step model caches. An upkeep, given last, is
// told from a method by its type.
template <
    typename Grid_,
    typename Model_,
    typename Covariance_,
    typename Method_ = DefaultMethodFor<Model_>,
    typename Component_>
    requires(!internal::UpkeepArgument<Method_>)
RbPointMassFilter(Model_, GridGaussianParams<Grid_, Covariance_, Component_>, Method_ = {}) -> RbPointMassFilter<
    Grid_,
    internal::BoundStep<
        Model_,
        internal::GridStepSpace<Grid_, Model_>,
        typename Grid_::Scalar,
        internal::pointStepCaches<Component_>()>,
    Covariance_,
    Method_,
    upkeep::None,
    Component_>;

template <
    typename Grid_,
    typename Chain,
    typename Motion,
    typename Covariance_,
    typename Method_ = DefaultMethodFor<internal::SwitchingModelOf<Chain, Motion>>,
    typename Component_>
    requires(internal::isModeChain<Chain> && !internal::UpkeepArgument<Method_>)
RbPointMassFilter(Chain, Motion, GridGaussianParams<Grid_, Covariance_, Component_>, Method_ = {}) -> RbPointMassFilter<
    Grid_,
    internal::BoundStep<
        internal::SwitchingModelOf<Chain, Motion>,
        typename Grid_::RestSpace,
        typename Grid_::Scalar,
        internal::pointStepCaches<Component_>()>,
    Covariance_,
    Method_,
    upkeep::None,
    Component_>;

template <typename Grid_, typename Model_, typename Covariance_, typename Upkeep_, typename Component_>
    requires(internal::UpkeepArgument<Upkeep_>)
RbPointMassFilter(Model_, GridGaussianParams<Grid_, Covariance_, Component_>, Upkeep_) -> RbPointMassFilter<
    Grid_,
    internal::BoundStep<
        Model_,
        internal::GridStepSpace<Grid_, Model_>,
        typename Grid_::Scalar,
        internal::pointStepCaches<Component_>()>,
    Covariance_,
    DefaultMethodFor<Model_>,
    Upkeep_,
    Component_>;

template <typename Grid_, typename Chain, typename Motion, typename Covariance_, typename Upkeep_, typename Component_>
    requires(internal::isModeChain<Chain> && internal::UpkeepArgument<Upkeep_>)
RbPointMassFilter(Chain, Motion, GridGaussianParams<Grid_, Covariance_, Component_>, Upkeep_) -> RbPointMassFilter<
    Grid_,
    internal::BoundStep<
        internal::SwitchingModelOf<Chain, Motion>,
        typename Grid_::RestSpace,
        typename Grid_::Scalar,
        internal::pointStepCaches<Component_>()>,
    Covariance_,
    DefaultMethodFor<internal::SwitchingModelOf<Chain, Motion>>,
    Upkeep_,
    Component_>;

template <
    typename Grid_,
    typename Model_,
    typename Covariance_,
    typename Method_,
    typename Upkeep_,
    typename Component_>
    requires(internal::UpkeepArgument<Upkeep_>)
RbPointMassFilter(Model_, GridGaussianParams<Grid_, Covariance_, Component_>, Method_, Upkeep_) -> RbPointMassFilter<
    Grid_,
    internal::BoundStep<
        Model_,
        internal::GridStepSpace<Grid_, Model_>,
        typename Grid_::Scalar,
        internal::pointStepCaches<Component_>()>,
    Covariance_,
    Method_,
    Upkeep_,
    Component_>;

template <
    typename Grid_,
    typename Chain,
    typename Motion,
    typename Covariance_,
    typename Method_,
    typename Upkeep_,
    typename Component_>
    requires(internal::isModeChain<Chain> && internal::UpkeepArgument<Upkeep_>)
RbPointMassFilter(Chain, Motion, GridGaussianParams<Grid_, Covariance_, Component_>, Method_, Upkeep_)
    -> RbPointMassFilter<
        Grid_,
        internal::BoundStep<
            internal::SwitchingModelOf<Chain, Motion>,
            typename Grid_::RestSpace,
            typename Grid_::Scalar,
            internal::pointStepCaches<Component_>()>,
        Covariance_,
        Method_,
        Upkeep_,
        Component_>;

// A grid alone, over the whole state.
template <typename Grid_, typename Covariance_ = SharedCovariance>
    requires(internal::isPointGrid<Grid_> && !internal::GridUpkeepArgument<Covariance_>)
RbPointMassFilter(Grid_, Covariance_ = {})
    -> RbPointMassFilter<Grid_, NoProcessModel, Covariance_, methods::Linearized>;

template <typename Grid_, typename Upkeep_>
    requires(internal::isPointGrid<Grid_> && internal::GridUpkeepArgument<Upkeep_>)
RbPointMassFilter(Grid_, Upkeep_)
    -> RbPointMassFilter<Grid_, NoProcessModel, SharedCovariance, methods::Linearized, Upkeep_>;

template <typename Grid_, typename Covariance_, typename Upkeep_>
    requires(
        internal::isPointGrid<Grid_> && !internal::GridUpkeepArgument<Covariance_>
        && internal::GridUpkeepArgument<Upkeep_>
    )
RbPointMassFilter(Grid_, Covariance_, Upkeep_)
    -> RbPointMassFilter<Grid_, NoProcessModel, Covariance_, methods::Linearized, Upkeep_>;

/// \endcond

/** \ingroup Filters
 * \brief A Bayesian grid filter: an RbPointMassFilter whose points cover the whole
 * state, so nothing is left %Gaussian.
 *
 * The state is \f$ p(x) = \sum_c P(c) \, \delta(x - p_c) \f$ over the grid's cells, and an update
 * multiplies each cell's probability by \f$ p(z \mid c) \f$. Given a grid alone, the state doesn't move, as a
 * receiver's position or a fixed bias doesn't, and propagate() changes nothing. Given a process model before the grid,
 * propagate() passes probability between the cells, as RbPointMassFilter describes, with the limits it lists: the
 * process noise over a step needs a standard deviation of at least about half the spacing. The grid's path names a
 * block that is the whole state: <tt>regularGrid<Composite<Position>, Position>(...)</tt>. Cells may have covariances
 * about their centers as in PointGrid. Mixture noise and gates need PerPointCovariance, under which each cell's
 * innovation is evaluated on its own. A measurement known only by its likelihood (a model with logLikelihood(g) and no
 * function), whatever the shape of its error, weights the cells exactly under either form (decisions.md
 * [likelihood-measurements]).
 *
 * The point-mass filter of \ref Bucy1971 "Bucy and Senne (1971)", as given in \ref Bergman1999 "Bergman (1999)",
 * chapter 5, for a position on a terrain map. Bergman's grid is translated by a known displacement, and refined and
 * coarsened as the probability gathers and spreads (§5.2.3); this one is fixed.
 *
 * \code
 * auto filter = PointMassFilter{regularGrid<Composite<Position>, Position>(first, spacing, {200, 200})};
 * filter.update(range);                       // reads Position
 * filter.state().marginal<GridAxis<Position, 0>>();
 * \endcode
 *
 * A state that moves:
 *
 * \code
 * auto moving = PointMassFilter{RandomWalk<Position>{q}, grid};
 * if (!moving.propagate(dt)) { ... }          // no probability reached the grid: the state is unchanged
 * \endcode
 *
 * Its upkeep, given last, is run by maintain():
 *
 * \code
 * auto pruning = PointMassFilter{grid, upkeep::sequence(upkeep::pruneBelow(1e-6), upkeep::pruneToSize(1000))};
 * (void)pruning.update(range);
 * (void)pruning.maintain();   // pruned below the threshold, then to at most 1000 cells
 * \endcode
 *
 * It is the RbPointMassFilter it names with nothing added, as a derived class rather than an alias so that its
 * arguments deduce on every compiler, a fixed-step model's own method included (decisions.md [rb-point-mass]).
 *
 * \tparam Grid_        the PointGrid over the whole state
 * \tparam Covariance_  SharedCovariance or PerPointCovariance
 * \tparam Upkeep_      the upkeep maintain() runs on the state (see \ref Upkeep), upkeep::None unless given one
 * \tparam Model_       the process model that moves the state, or NoProcessModel
 * \tparam Method_      the propagation method; a FixedStepModel's own
 */
template <
    typename Grid_,
    typename Covariance_ = SharedCovariance,
    typename Upkeep_ = upkeep::None,
    typename Model_ = NoProcessModel,
    typename Method_ = DefaultMethodFor<Model_>>
class PointMassFilter : public RbPointMassFilter<Grid_, Model_, Covariance_, Method_, Upkeep_>
{
public:

    /// The filter this is.
    using Base = RbPointMassFilter<Grid_, Model_, Covariance_, Method_, Upkeep_>;

    /** A filter over the points \a grid of a state that does not move, with every cell equally probable. Nothing is
     * deduced from the constructors, so that the deduction guides below deduce the filter's arguments.
     */
    explicit PointMassFilter(std::type_identity_t<Grid_> grid, std::type_identity_t<Covariance_> = {})
        requires(internal::isWholeStateGrid<Grid_> && std::is_same_v<Model_, NoProcessModel>)
        : Base{std::move(grid), Covariance_{}}
    {}

    /** As PointMassFilter(grid, covariance), with upkeep \a upkeep, which maintain() runs. */
    PointMassFilter(
        std::type_identity_t<Grid_> grid,
        std::type_identity_t<Covariance_>,
        std::type_identity_t<Upkeep_> upkeep
    )
        requires(
            internal::isWholeStateGrid<Grid_> && std::is_same_v<Model_, NoProcessModel>
            && !std::same_as<Upkeep_, Emrys::upkeep::None>
        )
        : Base{std::move(grid), Covariance_{}, std::move(upkeep)}
    {}

    /** As PointMassFilter(grid), with upkeep \a upkeep, which maintain() runs. */
    PointMassFilter(std::type_identity_t<Grid_> grid, std::type_identity_t<Upkeep_> upkeep)
        requires(
            internal::isWholeStateGrid<Grid_> && std::is_same_v<Model_, NoProcessModel>
            && !std::same_as<Upkeep_, Emrys::upkeep::None>
        )
        : Base{std::move(grid), Covariance_{}, std::move(upkeep)}
    {}

    /** A filter over the points \a grid of a state that \a model moves, with every cell equally probable, propagation
     * method \a method, which a fixed-step model carries instead, and upkeep \a upkeep, which maintain() runs.
     */
    PointMassFilter(
        std::type_identity_t<Model_> model,
        std::type_identity_t<Grid_> grid,
        std::type_identity_t<Covariance_> = {},
        MethodFor<Model_, Method_> method = {},
        std::type_identity_t<Upkeep_> upkeep = {}
    )
        requires(internal::isWholeStateGrid<Grid_> && !std::is_same_v<Model_, NoProcessModel>)
        : Base{
              std::in_place,
              std::move(model),
              typename Base::StateType{std::move(grid), typename Base::ConditionalType{}},
              std::move(method),
              std::move(upkeep)
          }
    {}

    /** As PointMassFilter(model, grid, covariance), with upkeep \a upkeep, which maintain() runs. */
    PointMassFilter(
        std::type_identity_t<Model_> model,
        std::type_identity_t<Grid_> grid,
        std::type_identity_t<Covariance_> covariance,
        std::type_identity_t<Upkeep_> upkeep
    )
        requires(
            internal::isWholeStateGrid<Grid_> && !std::is_same_v<Model_, NoProcessModel>
            && !std::same_as<Upkeep_, Emrys::upkeep::None>
        )
        : PointMassFilter{
              std::move(model),
              std::move(grid),
              covariance,
              MethodFor<Model_, Method_>{},
              std::move(upkeep)
          }
    {}

    /** As PointMassFilter(model, grid), with upkeep \a upkeep, which maintain() runs. */
    PointMassFilter(
        std::type_identity_t<Model_> model,
        std::type_identity_t<Grid_> grid,
        std::type_identity_t<Upkeep_> upkeep
    )
        requires(
            internal::isWholeStateGrid<Grid_> && !std::is_same_v<Model_, NoProcessModel>
            && !std::same_as<Upkeep_, Emrys::upkeep::None>
        )
        : PointMassFilter{
              std::move(model),
              std::move(grid),
              Covariance_{},
              MethodFor<Model_, Method_>{},
              std::move(upkeep)
          }
    {}
};

/// \cond DEDUCTION_GUIDES
// A grid alone, then a process model before it, each with a covariance form and an upkeep after it or not.
template <typename Grid_, typename Covariance_ = SharedCovariance>
    requires(internal::isPointGrid<Grid_> && !internal::GridUpkeepArgument<Covariance_>)
PointMassFilter(Grid_, Covariance_ = {}) -> PointMassFilter<Grid_, Covariance_>;

template <typename Grid_, typename Upkeep_>
    requires(internal::isPointGrid<Grid_> && internal::GridUpkeepArgument<Upkeep_>)
PointMassFilter(Grid_, Upkeep_) -> PointMassFilter<Grid_, SharedCovariance, Upkeep_>;

template <typename Grid_, typename Covariance_, typename Upkeep_>
    requires(
        internal::isPointGrid<Grid_> && internal::CovarianceForm<Covariance_> && internal::GridUpkeepArgument<Upkeep_>
    )
PointMassFilter(Grid_, Covariance_, Upkeep_) -> PointMassFilter<Grid_, Covariance_, Upkeep_>;

template <
    typename Model_,
    typename Grid_,
    typename Covariance_ = SharedCovariance,
    typename Method_ = DefaultMethodFor<Model_>>
    requires(
        internal::isPointGrid<Grid_> && internal::CovarianceForm<Covariance_> && !internal::UpkeepArgument<Method_>
    )
PointMassFilter(Model_, Grid_, Covariance_ = {}, Method_ = {}) -> PointMassFilter<
    Grid_,
    Covariance_,
    upkeep::None,
    internal::BoundStep<Model_, internal::GridStepSpace<Grid_, Model_>, typename Grid_::Scalar>,
    Method_>;

template <typename Model_, typename Grid_, typename Upkeep_>
    requires(internal::isPointGrid<Grid_> && internal::GridUpkeepArgument<Upkeep_>)
PointMassFilter(Model_, Grid_, Upkeep_) -> PointMassFilter<
    Grid_,
    SharedCovariance,
    Upkeep_,
    internal::BoundStep<Model_, internal::GridStepSpace<Grid_, Model_>, typename Grid_::Scalar>,
    DefaultMethodFor<Model_>>;

template <typename Model_, typename Grid_, typename Covariance_, typename Upkeep_>
    requires(
        internal::isPointGrid<Grid_> && internal::CovarianceForm<Covariance_> && internal::GridUpkeepArgument<Upkeep_>
    )
PointMassFilter(Model_, Grid_, Covariance_, Upkeep_) -> PointMassFilter<
    Grid_,
    Covariance_,
    Upkeep_,
    internal::BoundStep<Model_, internal::GridStepSpace<Grid_, Model_>, typename Grid_::Scalar>,
    DefaultMethodFor<Model_>>;

template <typename Model_, typename Grid_, typename Covariance_, typename Method_, typename Upkeep_>
    requires(internal::isPointGrid<Grid_> && internal::CovarianceForm<Covariance_>)
PointMassFilter(Model_, Grid_, Covariance_, Method_, Upkeep_) -> PointMassFilter<
    Grid_,
    Covariance_,
    Upkeep_,
    internal::BoundStep<Model_, internal::GridStepSpace<Grid_, Model_>, typename Grid_::Scalar>,
    Method_>;
/// \endcond

}  // namespace Emrys

#ifndef EMRYS_FILTER_NO_IO

namespace Emrys
{

namespace internal
{

/** Describes \a filter: its name, and its state nested under it. */
template <
    typename Grid_,
    typename Model_,
    typename Covariance_,
    typename Method_,
    typename Upkeep_,
    typename Component_>
void
describe(
    std::ostream & stream,
    RbPointMassFilter<Grid_, Model_, Covariance_, Method_, Upkeep_, Component_> const & filter,
    Indent indent
)
{
    describeFilter(stream, "Rao-Blackwellized point-mass filter", filter.state(), indent);
}

}  // namespace internal

}  // namespace Emrys

#endif  // EMRYS_FILTER_NO_IO
