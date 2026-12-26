#pragma once

/** \file
 * The particle set: ParticleSet, the weighted samples, with resampling, upkeep of
 * weights and particles, insert() and erase() on a resizable block, and a kernel bandwidth shared by
 * the particles (SharedKernel) or a kernel per particle (DiagonalKernels, FullKernels); the particles
 * a resampler's function per child reads and writes, ParentParticle and ChildParticle, and their
 * batches; its marginal view ParticleSetMarginal; drawParticleSet(), a set drawn from a density; and Silverman's
 * bandwidth. It includes KernelDensity.h, the view toDensity() returns. The particle filter's state [upkeep]. Read
 * KernelDensity.h next.
 */

#include <algorithm>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <Eigen/Cholesky>

#include <EmrysFilter/Core/Allocation.h>
#include <EmrysFilter/Core/ChiSquared.h>
#include <EmrysFilter/Core/Execution.h>
#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Print.h>
#include <EmrysFilter/Core/Resampling.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Core/Stamp.h>
#include <EmrysFilter/Core/Weights.h>
#include <EmrysFilter/Distributions/Draws.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/KernelDensity.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/Roots.h>
#include <EmrysFilter/Distributions/SampleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Distributions/Statistics.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Indexing.h>
#include <EmrysFilter/Spaces/Selection.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/Subspace.h>

namespace Emrys
{

/** \ingroup Distributions
 * \brief The kernels of a ParticleSet whose particles share one, the bandwidth of its kernel density estimate:
 * the default (decisions.md [resampler-shape]).
 */
struct SharedKernel
{};

/** \ingroup Distributions
 * \brief The kernels of a ParticleSet whose particles each have one, a covariance about the particle with no
 * correlation between differences, held as its variances, one per difference: the spread of a box along each axis,
 * as a lattice's cells have (decisions.md [resampler-shape]).
 */
struct DiagonalKernels
{};

/** \ingroup Distributions
 * \brief The kernels of a ParticleSet whose particles each have one, a covariance of its own about the particle
 * (decisions.md [resampler-shape]).
 */
struct FullKernels
{};

namespace internal
{

/** SharedKernel, DiagonalKernels, or FullKernels. */
template <typename K>
concept KernelForm =
    std::is_same_v<K, SharedKernel> || std::is_same_v<K, DiagonalKernels> || std::is_same_v<K, FullKernels>;

}  // namespace internal

template <Space Space_, typename Kernels_, RealScalar Scalar_, typename Allocator_>
class ParticleSet;

template <typename Set>
class ParentParticle;

template <typename Set, bool WritesWeights, bool WritesKernels>
class ChildParticle;

template <typename Set>
class ParentBatch;

template <typename Set, bool WritesWeights, bool WritesKernels>
class ChildBatch;

template <typename Source, typename Selection, typename SubSpace>
class ParticleSetMarginal;

namespace internal
{

/** Write access to a particle set's log-weights for an update that leaves them normalized, so that
 * the set records their log total as zero rather than summing them again: ParticleFilter::update().
 * Also how many changes a set has had, by which a particle filter checks that the particles are
 * those its record of the last step describes.
 */
struct ParticleSetAccess
{
    /** \returns how many changes of any kind \a set has had (decisions.md [view-stamp]) */
    template <typename Set>
    [[nodiscard]] static unsigned
    changes(Set const & set)
    {
        return set.m_stamp.values();
    }

    /** Sets the log-weights of \a set to \a logWeights, whose log total the caller has made zero. */
    template <typename Set, typename Derived>
    static void
    setNormalizedLogWeights(Set & set, Eigen::DenseBase<Derived> const & logWeights)
    {
        set.setLogWeights(logWeights);
        set.m_logTotalWeight = typename Set::Scalar(0);
    }

    /** Prunes \a set by \a rule, as its pruneBelow(), pruneTail(), and pruneToSize() do, calling
     * \a onKept with the position of each particle kept, in order, so that a Rao-Blackwellized
     * state keeps the same particles' Gaussians.
     */
    template <typename Set, typename Rule, typename OnKept>
    [[nodiscard]] static std::expected<typename Set::Scalar, WeightError>
    prune(Set & set, Rule const & rule, OnKept const & onKept)
    {
        return set.pruneParticles(rule, onKept);
    }

    /** Replaces the particles of \a set with \a count, equally weighted, whose values \a write(states) writes
     * into the set's storage, one per column, for code that writes something else of each particle beside it.
     */
    template <typename Set, typename Write>
    static void
    assignBy(Set & set, Eigen::Index count, Write const & write)
    {
        set.assignBy(set.valueDimension(), count, write);
    }
};

}  // namespace internal

namespace internal
{

/** Silverman's rule-of-thumb bandwidth for the columns of \a states, from their
 * covariance in \a space. Does not validate the weights; invalid weights give a
 * non-finite result. See Emrys::silvermanBandwidth() for the formula and its source.
 */
template <typename MomentsType, ExecutionPolicy P, typename Space, typename StatesDerived, typename WeightsDerived>
[[nodiscard]] typename MomentsType::MatrixType
silvermanBandwidth(
    P && policy,
    Space const & space,
    Eigen::MatrixBase<StatesDerived> const & states,
    Eigen::ArrayBase<WeightsDerived> const & logWeights
)
{
    using Scalar = typename MomentsType::Scalar;
    Scalar const logTotal = logSumExp<Scalar>(policy, logWeights.size(), [&](Eigen::Index i) {
        return logWeights.derived()(i);
    });
    Scalar const d = Scalar(differenceDimension(space));
    Scalar const factor = Eigen::numext::pow(
        Scalar(4) / (ess(policy, logWeights, logTotal) * (d + Scalar(2))),
        Scalar(2) / (d + Scalar(4))
    );
    return factor * weightedMomentsIn<MomentsType>(policy, space, states, logWeights, logTotal).covarianceLower();
}

/** silvermanBandwidth() under Sequential. */
template <typename MomentsType, typename Space, typename StatesDerived, typename WeightsDerived>
[[nodiscard]] typename MomentsType::MatrixType
silvermanBandwidth(
    Space const & space,
    Eigen::MatrixBase<StatesDerived> const & states,
    Eigen::ArrayBase<WeightsDerived> const & logWeights
)
{
    return silvermanBandwidth<MomentsType>(execution::sequential, space, states, logWeights);
}

/** Shared implementation of the particle set and KernelDensity conditionals.
 *
 * Each kernel \f$ \mathcal{N}(x_i, H) \f$ is conditioned on the entries \a given
 * equal to \a values: its center becomes \f$ x_{a,i} + K (v - x_{b,i}) \f$ with
 * \f$ K = H_{ab} H_{bb}^{-1} \f$, its weight gains \f$ \log \mathcal{N}(v; x_{b,i}, H_{bb}) \f$,
 * and the shared bandwidth becomes \f$ H_{aa} - K H_{ba} \f$. The result takes the source's
 * allocator. Each kernel's conditional is the %Gaussian one of internal::conditionMoments(), with
 * the solve against \f$ H_{bb} \f$ shared by every kernel, but for the covariance reset
 * (decisions.md [covariance-reset]): the kernels' centers move by different steps and share one bandwidth, so the
 * bandwidth is not reset, which is exact where the target space has an identity reset.
 *
 * \returns the conditional set, or GaussianError::NotPositiveDefinite if \f$ H_{bb} \f$ is not
 *          positive definite, as a kernel needs it to be to have a density (decisions.md [innovation-cholesky])
 */
template <
    typename Source,
    typename BandwidthDerived,
    typename Target,
    typename Given,
    typename Derived,
    typename TargetSpace,
    typename GivenSpace>
[[nodiscard]] auto
conditionalParticlesIn(
    Source const & source,
    Eigen::MatrixBase<BandwidthDerived> const & bandwidth,
    Target const & target,
    Given const & given,
    Eigen::MatrixBase<Derived> const & values,
    TargetSpace const & targetSpace,
    GivenSpace const & givenSpace
)
{
    using Scalar = typename Source::Scalar;
    EMRYS_FILTER_ASSERT(distinctIndices(target.values, given.values) && "target and given indices must be distinct");
    EMRYS_FILTER_ASSERT(values.size() == given.values.size());
    constexpr int TargetSize = valueDimensionAtCompileTime<DifferenceSpace<TargetSpace>>;
    constexpr int TargetMaxSize = maxValueDimensionAtCompileTime<DifferenceSpace<TargetSpace>>;
    constexpr int GivenSize = valueDimensionAtCompileTime<DifferenceSpace<GivenSpace>>;
    constexpr int GivenMaxSize = maxValueDimensionAtCompileTime<DifferenceSpace<GivenSpace>>;
    using GivenMatrix = MatrixOf<Scalar, GivenSize, GivenSize, GivenMaxSize, GivenMaxSize>;
    using CrossMatrix = MatrixOf<Scalar, TargetSize, GivenSize, TargetMaxSize, GivenMaxSize>;
    using GivenOffsets = SampleSet<DifferenceSpace<GivenSpace>, Scalar>;
    using TargetStates = SampleSet<TargetSpace, Scalar>;

    using Result = ParticleSet<TargetSpace, SharedKernel, Scalar, typename Source::allocator_type>;

    auto const cholesky = CholeskyFactorization<GivenMatrix>{
        GivenMatrix{lowerSymmetricBlock(bandwidth, given.differences, given.differences)}
    };
    if (!cholesky.isPositiveDefinite())
    {
        return std::expected<Result, GaussianError>{std::unexpected{GaussianError::NotPositiveDefinite}};
    }
    CrossMatrix const cross = lowerSymmetricBlock(bandwidth, target.differences, given.differences);
    CrossMatrix const gain = transposedSolve<CrossMatrix>(cholesky, cross.transpose());

    GivenOffsets offsets = Emrys::minus(givenSpace, source.states()(given.values, Eigen::placeholders::all), values);
    GivenOffsets solved = offsets;
    cholesky.solveInPlace(solved);
    Eigen::Array<Scalar, 1, Eigen::Dynamic> const squaredDistance = (offsets.array() * solved.array()).colwise().sum();
    Scalar const log2Pi = Emrys::log2Pi<Scalar>();
    Scalar const logNormalizer = Scalar(-0.5) * (Scalar(given.differences.size()) * log2Pi + cholesky.logDeterminant());

    TargetStates const centers =
        Emrys::plus(targetSpace, source.states()(target.values, Eigen::placeholders::all), -(gain * offsets));
    auto result = Result{
        targetSpace,
        centers,
        Eigen::Array<Scalar, Eigen::Dynamic, 1>{
            source.logWeights() + logNormalizer - Scalar(0.5) * squaredDistance.transpose()
        },
        source.get_allocator()
    };
    result.setBandwidth(
        lowerSymmetricBlock(bandwidth, target.differences, target.differences) - multiply(gain, cross.transpose())
    );
    return std::expected<Result, GaussianError>{std::move(result)};
}

/** Shared implementation of conditional<GivenPath>(); see tagConditional(). */
template <typename GivenPath, typename Source, typename BandwidthDerived, typename Derived, typename... Repetitions>
[[nodiscard]] auto
tagConditionalParticles(
    Source const & source,
    Eigen::MatrixBase<BandwidthDerived> const & bandwidth,
    Eigen::MatrixBase<Derived> const & values,
    Repetitions const &... repetitions
)
{
    return tagConditional<GivenPath>(
        source.space(),
        [&](auto const & target, auto const & given, auto const & targetSpace, auto const & givenSpace) {
            return conditionalParticlesIn(source, bandwidth, target, given, values, targetSpace, givenSpace);
        },
        repetitions...
    );
}

}  // namespace internal

/** \ingroup Distributions
 * \brief A set of weighted samples: the empirical distribution
 * \f[ \hat p(x) = \sum_i \hat w_i \, \delta(x - x_i), \qquad \hat w_i = w_i / \textstyle\sum_j w_j. \f]
 *
 * The weighted particle approximation of \ref Arulampalam2002 "Arulampalam et al. (2002)", §II,
 * kept as a matrix of states and an array of log-weights.
 *
 * Particle states are the columns of states(), with valueDimension() rows; their log-weights are
 * logWeights(). Both are maps over storage the set keeps through its allocator (see
 * \ref Allocation), valid until the set's particles are added, removed, or resized. Weights
 * need not be normalized; a log-weight of -inf is a zero weight. Particles are addressed by
 * index, and the set has no begin() and end(): loop over the indices, or call forEach(). Removal may reorder the
 * remaining particles. Statistics that need normalized weights, such as moments(), return a WeightError if the weights
 * cannot be normalized (see logTotalWeight()).
 *
 * A set given a Capacity reserves room for that many particles once, along with the scratch that
 * resample() uses, so that resampling and replacing particles at a steady size allocate nothing.
 * Holding more particles than the capacity is a precondition violation.
 *
 * A set with \a Kernels_ SharedKernel, the default, may carry a kernel bandwidth: the shared covariance
 * \f$ H \f$ of the %Gaussian kernels in its kernel density estimate, with differenceDimension() rows.
 * kdeBandwidth() is the stored bandwidth if there is one, and Silverman's rule otherwise.
 * Conditionals store their exact bandwidth this way. resample() clears a stored bandwidth, since
 * it describes the cloud before the draw; other changes of the states keep it, so it can go stale;
 * call clearBandwidth() to return to Silverman's rule.
 *
 * A set with DiagonalKernels or FullKernels instead keeps a kernel per particle, its covariance about the
 * particle, read with kernel() and written with setKernel(), as the cells of a lattice each have a box of their own
 * (decisions.md [resampler-shape]). A kernel follows its particle wherever the particle moves, and a particle
 * added without one has a zero kernel, a point mass. The kernels shape the regularized resampler's draws and are
 * what a resampler's function per child reads and writes; moments() leaves them out, as it leaves out a shared
 * bandwidth. Such a set has no kernel density estimate of its own, so toDensity(), conditional(), and the bandwidth
 * belong to a set with a shared kernel alone.
 *
 * A set of weighted points has no density of its own, so toDensity() returns its kernel density
 * estimate: it validates the weights, factorizes a bandwidth, and returns a KernelDensity, which
 * checks this object for changes: reading it after this object has changed in any way is a
 * programmer error caught by \c EMRYS_FILTER_ASSERT (decisions.md [view-stamp]). So is changing the set from
 * inside a forEach() or removeIf() callback.
 *
 * marginal() returns a read-only view of a subset of the state entries, which checks only this
 * object's size and structure: states, weights, and bandwidth may change under it, but reading it
 * after particles are added, removed, resampled, or resized, or this object is assigned to, is a
 * programmer error. Neither view may outlive this object, and neither may be made from a temporary.
 *
 * The space's size always matches the states'. insert() and erase() grow and shrink one
 * resizable block of the space in place, and resizeParticles() resizes a space with a
 * single resizable block.
 *
 * \tparam Space_      space of the states, which sets their dimensions and storage bounds
 *                     (see \ref Spaces): states are normalized when stored, and moments
 *                     are tangent-space moments
 * \tparam Kernels_    SharedKernel, the default, DiagonalKernels, or FullKernels
 * \tparam Scalar_     scalar type, \c double by default
 * \tparam Allocator_  allocator for the states, weights, kernels, and scratch (see \ref Allocation)
 *
 * \sa class KernelDensity, \ref Resamplers
 */
template <
    Space Space_,
    typename Kernels_ = SharedKernel,
    RealScalar Scalar_ = double,
    typename Allocator_ = DefaultAllocator>
class ParticleSet
{
    static_assert(
        internal::KernelForm<Kernels_>,
        "a particle set's kernels are SharedKernel, DiagonalKernels, or FullKernels"
    );

public:

    /** A mean and covariance together. */
    using MomentsType = Moments<Space_, Scalar_>;
    /** The scalar type. */
    using Scalar = typename MomentsType::Scalar;
    /** Eigen's index type. */
    using Index = typename MomentsType::Index;
    /** A value, such as a state. */
    using VectorType = typename MomentsType::VectorType;
    /** A difference. */
    using DifferenceVectorType = typename MomentsType::DifferenceVectorType;
    /** A matrix over differences, such as a bandwidth. */
    using MatrixType = typename MomentsType::MatrixType;

    /** A plain matrix of particle states as columns, laid out as states() is. */
    using SampleSetType = SampleSet<Space_, Scalar_>;

    /** The particle states as columns: a map over the set's storage. */
    using StatesType = ConstSampleSetMap<Space_, Scalar_>;

    /** One particle's state: a column of states(). */
    using ConstStateType = Eigen::Block<StatesType const, SampleSetType::RowsAtCompileTime, 1, true>;

    /** An array of one entry per particle. */
    using WeightArrayType = Eigen::Array<Scalar, Eigen::Dynamic, 1>;

    /** The log-weights: a map over the set's storage. */
    using LogWeightsType = Eigen::Map<WeightArrayType const>;

    /** The states' space. */
    using SpaceType = Space_;
    /** SharedKernel, DiagonalKernels, or FullKernels. */
    using KernelsType = Kernels_;
    /** The allocator, re-bound per buffer. */
    using allocator_type = Allocator_;

    /// whether the particles share one kernel, the bandwidth, rather than having one each
    static constexpr bool HasSharedKernel = std::is_same_v<Kernels_, SharedKernel>;

    /// whether each particle's kernel is held as its variances, DiagonalKernels
    static constexpr bool HasDiagonalKernels = std::is_same_v<Kernels_, DiagonalKernels>;

    /// the view toDensity() returns, a set with a shared kernel's; one with a kernel per particle has none
    using DensityType = std::conditional_t<HasSharedKernel, KernelDensity<Space_, Scalar_, Allocator_>, void>;

    /// the length of a state, or Eigen::Dynamic
    static constexpr int ValueDimensionAtCompileTime = MomentsType::ValueDimensionAtCompileTime;

    /// a bound on the length of a state, or Eigen::Dynamic
    static constexpr int MaxValueDimensionAtCompileTime = MomentsType::MaxValueDimensionAtCompileTime;

    /// the length of a difference and the rows of a bandwidth, or Eigen::Dynamic
    static constexpr int DifferenceDimensionAtCompileTime = MomentsType::DifferenceDimensionAtCompileTime;

    /// a bound on the length of a difference, or Eigen::Dynamic
    static constexpr int MaxDifferenceDimensionAtCompileTime = MomentsType::MaxDifferenceDimensionAtCompileTime;

    static constexpr bool IsParams = true;  ///< parameters, which views check

    /** One particle's kernel: its variances, with DiagonalKernels, or its covariance, with FullKernels. */
    using KernelType = std::conditional_t<
        HasDiagonalKernels,
        Eigen::Matrix<Scalar, DifferenceDimensionAtCompileTime, 1>,
        Eigen::Matrix<Scalar, DifferenceDimensionAtCompileTime, DifferenceDimensionAtCompileTime>>;

    /** One particle's kernel, a map over the set's storage. */
    using ConstKernelType = Eigen::Map<KernelType const>;

    /** One particle's kernel, writable, a map over the set's storage. */
    using KernelMapType = Eigen::Map<KernelType>;

    /** Result of removeIf(): the log of the removed fraction of the total weight,
     * or nothing when \a ReturnRemovedWeight is false.
     */
    template <bool ReturnRemovedWeight>
    using RemovalResult = std::conditional_t<ReturnRemovedWeight, std::expected<Scalar, WeightError>, void>;

    /** \brief Writable access to one particle during forEach().
     *
     * Exists only for the duration of the callback; it cannot be copied or moved.
     */
    class MutableParticle
    {
    public:

        MutableParticle(MutableParticle const &) = delete;  ///< lives only inside the callback

        /** Lives only inside the callback. */
        MutableParticle &
        operator=(MutableParticle const &) = delete;

        /** \returns the particle's index in the set */
        [[nodiscard]] Index
        index() const
        {
            return m_index;
        }

        /** \returns the particle's log-weight */
        [[nodiscard]] Scalar
        logWeight() const
        {
            return m_set.logWeight(m_index);
        }

        /** \returns the particle's state */
        [[nodiscard]] ConstStateType
        state() const
        {
            return m_set.state(m_index);
        }

        /** Sets the particle's state, normalized by the space. */
        template <typename Derived>
        void
        setState(Eigen::MatrixBase<Derived> const & state)
        {
            EMRYS_FILTER_ASSERT(state.size() == m_set.valueDimension());
            m_set.statesMap().col(m_index) = state;
            normalizeValues(m_set.m_space, m_set.statesMap().col(m_index));
        }

        /** \returns the particle's kernel, in a set with a kernel per particle (see ParticleSet::kernel()) */
        [[nodiscard]] ConstKernelType
        kernel() const
            requires(!HasSharedKernel)
        {
            return m_set.kernel(m_index);
        }

        /** Sets the particle's kernel, in a set with a kernel per particle (see ParticleSet::setKernel()). */
        template <typename Kernel>
        void
        setKernel(Kernel const & kernel)
            requires(!HasSharedKernel)
        {
            m_set.writeKernel(m_index, kernel);
        }

    private:

        friend ParticleSet;  ///< the set makes these in forEach()

        /** Refers to particle \a index of \a set for the duration of a callback. */
        MutableParticle(ParticleSet & set, Index index)
            : m_set{set}
            , m_index{index}
        {}

        ParticleSet & m_set;  ///< the set
        Index m_index;        ///< the particle's index
    };

    ParticleSet() = default;

    /** Constructs an empty set that allocates through \a allocator. */
    explicit ParticleSet(Allocator_ const & allocator)
        : m_states(StateAllocator(allocator))
        , m_logWeights(StateAllocator(allocator))
        , m_kernels(StateAllocator(allocator))
        , m_stateScratch(StateAllocator(allocator))
        , m_weightScratch(StateAllocator(allocator))
        , m_kernelScratch(StateAllocator(allocator))
        , m_resamplerScratch(StateAllocator(allocator))
        , m_ancestors(IndexAllocator(allocator))
        , m_counts(IndexAllocator(allocator))
        , m_batch(StateAllocator(allocator))
        , m_rankScratch(IndexAllocator(allocator))
        , m_binTable(IndexAllocator(allocator))
    {
        m_rows = Emrys::valueDimension(m_space);
    }

    /** Constructs an empty set in a FixedSizeSpace that reserves room for \a capacity particles.
     * A space that holds values is given: ParticleSet(space, capacity, allocator).
     */
    explicit ParticleSet(Capacity capacity, Allocator_ const & allocator = {})
        requires FixedSizeSpace<Space_>
        : ParticleSet{allocator}
    {
        setCapacity(capacity.count);
    }

    /** Constructs an empty set whose particles will have \a valueDimension coordinates. */
    explicit ParticleSet(Index valueDimension, Allocator_ const & allocator = {})
        requires internal::SizedByLength<Space_>
        : ParticleSet{allocator}
    {
        m_rows = valueDimension;
        fitSpace();
    }

    /** Constructs a set from the columns of \a states, with equal weights summing to one. */
    template <typename StatesDerived>
        requires internal::SizedByLength<Space_>
    explicit ParticleSet(Eigen::MatrixBase<StatesDerived> const & states, Allocator_ const & allocator = {})
        : ParticleSet{allocator}
    {
        assign(states);
    }

    /** Constructs a set from the columns of \a states with the log-weights \a logWeights. */
    template <typename StatesDerived, typename WeightsDerived>
        requires internal::SizedByLength<Space_>
    ParticleSet(
        Eigen::MatrixBase<StatesDerived> const & states,
        Eigen::DenseBase<WeightsDerived> const & logWeights,
        Allocator_ const & allocator = {}
    )
        : ParticleSet{allocator}
    {
        assign(states, logWeights);
    }

    /** Constructs a set of the draws \a draws, the range drawSamples() returns, with equal weights
     * summing to one. The set takes its space and dimension from the draws and reads each into its
     * own storage, from \a allocator, so that they never sit in a matrix of their own and, on a
     * bounded space, nothing is allocated outside \a allocator. It takes the range rather than what
     * made it, so it holds for any argument drawSamples() takes.
     */
    template <typename R>
        requires internal::ValueDraws<R> && std::same_as<typename std::remove_cvref_t<R>::SpaceType, Space_>
              && std::same_as<typename std::remove_cvref_t<R>::Scalar, Scalar_>
    explicit ParticleSet(R && draws, Allocator_ const & allocator = {})
        : ParticleSet{Space_(draws.space()), draws.valueDimension(), allocator}
    {
        assignDraws(draws);
    }

    /** Constructs an empty set in \a space. */

    explicit ParticleSet(Space_ space, Allocator_ const & allocator = {})
        : ParticleSet{allocator}
    {
        m_space = std::move(space);
        m_rows = Emrys::valueDimension(m_space);
    }

    /** Constructs an empty set in \a space that reserves room for \a capacity particles. */
    ParticleSet(Space_ space, Capacity capacity, Allocator_ const & allocator = {})
        : ParticleSet{std::move(space), allocator}
    {
        setCapacity(capacity.count);
    }

    /** Constructs an empty set in \a space whose particles will have \a valueDimension
     * coordinates. A space with one resizable block is resized to \a valueDimension; any other
     * must already have that many.
     */
    ParticleSet(Space_ space, Index valueDimension, Allocator_ const & allocator = {})
        : ParticleSet{allocator}
    {
        m_space = std::move(space);
        m_rows = valueDimension;
        fitSpace();
    }

    /** Constructs a set in \a space from the columns of \a states, with equal weights summing to one. */
    template <typename StatesDerived>
    ParticleSet(Space_ space, Eigen::MatrixBase<StatesDerived> const & states, Allocator_ const & allocator = {})
        : ParticleSet{allocator}
    {
        m_space = std::move(space);
        assign(states);
    }

    /** Constructs a set in \a space from the columns of \a states with the log-weights
     * \a logWeights.
     */
    template <typename StatesDerived, typename WeightsDerived>
    ParticleSet(
        Space_ space,
        Eigen::MatrixBase<StatesDerived> const & states,
        Eigen::DenseBase<WeightsDerived> const & logWeights,
        Allocator_ const & allocator = {}
    )
        : ParticleSet{allocator}
    {
        m_space = std::move(space);
        assign(states, logWeights);
    }

    /** Constructs a set in \a space from the columns of \a states with the log-weights \a logWeights and the
     * kernels \a kernels, in a set with a kernel per particle: with DiagonalKernels, a matrix whose column \c i
     * holds particle \c i's variances, and with FullKernels, the particles' covariances side by side,
     * differenceDimension() columns each, of which the lower triangles are read. A lattice of points with a box
     * each is a prior this way (decisions.md [resampler-shape]).
     */
    template <typename StatesDerived, typename WeightsDerived, typename KernelsDerived>
        requires(!HasSharedKernel)
    ParticleSet(
        Space_ space,
        Eigen::MatrixBase<StatesDerived> const & states,
        Eigen::DenseBase<WeightsDerived> const & logWeights,
        Eigen::MatrixBase<KernelsDerived> const & kernels,
        Allocator_ const & allocator = {}
    )
        : ParticleSet{allocator}
    {
        m_space = std::move(space);
        assign(states, logWeights);
        setKernels(kernels);
    }

    /** Copies the particles and any stored bandwidth into storage from \a other's allocator, with
     * its capacity (see \ref Allocation). The copy has no resample record: it is a new set, which
     * views of \a other do not see, so its resampleCount() is zero and its ancestors() empty.
     */
    ParticleSet(ParticleSet const & other)
        : ParticleSet{other, other.get_allocator()}
    {}

    /** Copies the particles and any stored bandwidth into storage from \a allocator, with
     * \a other's capacity and no resample record.
     */
    ParticleSet(ParticleSet const & other, Allocator_ const & allocator)
        : ParticleSet{allocator}
    {
        m_capacity = other.m_capacity;
        reserveRows(other.m_rows);
        copyFrom(other);
    }

    /** Takes \a other's particles and storage; a view of \a other may not be read afterward. */
    ParticleSet(ParticleSet && other) noexcept
        : m_rows{other.m_rows}
        , m_states{std::move(other.m_states)}
        , m_logWeights{std::move(other.m_logWeights)}
        , m_kernels{std::move(other.m_kernels)}
        , m_space{std::move(other.m_space)}
        , m_bandwidth{std::move(other.m_bandwidth)}
        , m_capacity{other.m_capacity}
        , m_stateScratch{std::move(other.m_stateScratch)}
        , m_weightScratch{std::move(other.m_weightScratch)}
        , m_kernelScratch{std::move(other.m_kernelScratch)}
        , m_resamplerScratch{std::move(other.m_resamplerScratch)}
        , m_ancestors{std::move(other.m_ancestors)}
        , m_counts{std::move(other.m_counts)}
        , m_batch{std::move(other.m_batch)}
        , m_rankScratch{std::move(other.m_rankScratch)}
        , m_binTable{std::move(other.m_binTable)}
        , m_resampleCount{other.m_resampleCount}
        , m_logTotalWeight{other.m_logTotalWeight}
    {
        other.touchShape();
    }

    /** Moves \a other's particles into storage from \a allocator, taking its storage when the
     * allocators are equal.
     */
    ParticleSet(ParticleSet && other, Allocator_ const & allocator)
        : m_rows{other.m_rows}
        , m_states{std::move(other.m_states), StateAllocator(allocator)}
        , m_logWeights{std::move(other.m_logWeights), StateAllocator(allocator)}
        , m_kernels{std::move(other.m_kernels), StateAllocator(allocator)}
        , m_space{std::move(other.m_space)}
        , m_bandwidth{std::move(other.m_bandwidth)}
        , m_capacity{other.m_capacity}
        , m_stateScratch{std::move(other.m_stateScratch), StateAllocator(allocator)}
        , m_weightScratch{std::move(other.m_weightScratch), StateAllocator(allocator)}
        , m_kernelScratch{std::move(other.m_kernelScratch), StateAllocator(allocator)}
        , m_resamplerScratch{std::move(other.m_resamplerScratch), StateAllocator(allocator)}
        , m_ancestors{std::move(other.m_ancestors), IndexAllocator(allocator)}
        , m_counts{std::move(other.m_counts), IndexAllocator(allocator)}
        , m_batch{std::move(other.m_batch), StateAllocator(allocator)}
        , m_rankScratch{std::move(other.m_rankScratch), IndexAllocator(allocator)}
        , m_binTable{std::move(other.m_binTable), IndexAllocator(allocator)}
        , m_resampleCount{other.m_resampleCount}
        , m_logTotalWeight{other.m_logTotalWeight}
    {
        other.touchShape();
    }

    /** Copies \a other's particles, weights, space, and bandwidth into this set's storage, which
     * keeps its allocator and capacity, and clears its resample record, as a copy has none.
     */
    ParticleSet &
    operator=(ParticleSet const & other)
    {
        touchShape();
        if (this != &other)
        {
            copyFrom(other);
        }
        return *this;
    }

    /** Takes \a other's storage when the allocators are equal or propagate, otherwise copies into
     * this set's storage, which keeps its capacity; either way it takes \a other's resample
     * record. A view of either object may not be read afterward.
     */
    ParticleSet &
    operator=(ParticleSet && other) noexcept
    {
        touchShape();
        other.touchShape();
        if (this == &other)
        {
            return *this;
        }
        if constexpr (std::allocator_traits<Allocator_>::propagate_on_container_move_assignment::value)
        {
            takeStorage(other);
        }
        else
        {
            if (get_allocator() == other.get_allocator())
            {
                takeStorage(other);
            }
            else
            {
                copyFrom(other);
                m_ancestors.assign(other.m_ancestors.begin(), other.m_ancestors.end());
                m_resampleCount = other.m_resampleCount;
            }
        }
        return *this;
    }

    /** \returns the allocator the set's storage comes from */
    [[nodiscard]] allocator_type
    get_allocator() const
    {
        return allocator_type(m_states.get_allocator());
    }

    /** \returns the number of particles */
    [[nodiscard]] Index
    size() const
    {
        return Index(m_logWeights.size());
    }

    /** \returns whether there are no particles */
    [[nodiscard]] bool
    empty() const
    {
        return size() == 0;
    }

    /** \returns the most particles the set holds without growing its storage, if it has a capacity */
    [[nodiscard]] std::optional<Index>
    capacity() const
    {
        return m_capacity;
    }

    /** Reserves room for \a capacity particles, and for the scratch resample() uses, and makes
     * holding more a precondition violation. It must be at least size().
     */
    void
    setCapacity(Index capacity)
    {
        EMRYS_FILTER_ASSERT(capacity >= size() && "the capacity is smaller than the set");
        m_capacity = capacity;
        reserveRows(m_rows);
    }

    /** \returns the number of coordinates of every particle state (see \ref Spaces) */
    [[nodiscard]] Index
    valueDimension() const
    {
        return m_rows;
    }

    /** \returns the number of rows and columns of a bandwidth or covariance (see \ref Spaces) */
    [[nodiscard]] Index
    differenceDimension() const
    {
        return Emrys::differenceDimension(m_space);
    }

    /** \returns the states' space, with its sizes */
    [[nodiscard]] Space_ const &
    space() const
    {
        return m_space;
    }

    /** \returns the particle states, one per column */
    [[nodiscard]] StatesType
    states() const
    {
        return StatesType{m_states.data(), m_rows, size()};
    }

    /** \returns the particles' log-weights */
    [[nodiscard]] LogWeightsType
    logWeights() const
    {
        return LogWeightsType{m_logWeights.data(), size()};
    }

    /** \returns particle \a i's state, a column of states() */
    [[nodiscard]] ConstStateType
    state(Index i) const
    {
        StatesType const all = states();
        return ConstStateType{all, i};
    }

    /** \returns particle \a i's log-weight */
    [[nodiscard]] Scalar
    logWeight(Index i) const
    {
        assertIndex(i);
        return m_logWeights[std::size_t(i)];
    }

    /** \returns particle \a i's kernel, in a set with a kernel per particle: its variances, with DiagonalKernels,
     * or its covariance, with FullKernels, whose lower triangle is the one written
     */
    [[nodiscard]] ConstKernelType
    kernel(Index i) const
        requires(!HasSharedKernel)
    {
        assertIndex(i);
        Index const d = differenceDimension();
        if constexpr (HasDiagonalKernels)
        {
            return ConstKernelType{m_kernels.data() + kernelSize() * i, d};
        }
        else
        {
            return ConstKernelType{m_kernels.data() + kernelSize() * i, d, d};
        }
    }

    /** Sets particle \a i's kernel to \a kernel, in a set with a kernel per particle: with DiagonalKernels,
     * a vector of its variances or a diagonal matrix such as <tt>variances.asDiagonal()</tt>, and with FullKernels,
     * a covariance, of which the lower triangle is read, or a diagonal matrix.
     */
    template <typename Kernel>
    void
    setKernel(Index i, Kernel const & kernel)
        requires(!HasSharedKernel)
    {
        m_stamp.touchValues();
        assertIndex(i);
        writeKernel(i, kernel);
    }

    /** Sets every particle's kernel from \a kernels: with DiagonalKernels, a matrix whose column \c i holds
     * particle \c i's variances, and with FullKernels, the particles' covariances side by side,
     * differenceDimension() columns each, of which the lower triangles are read.
     */
    template <typename Derived>
    void
    setKernels(Eigen::MatrixBase<Derived> const & kernels)
        requires(!HasSharedKernel)
    {
        m_stamp.touchValues();
        Index const d = differenceDimension();
        if constexpr (HasDiagonalKernels)
        {
            EMRYS_FILTER_ASSERT(
                kernels.rows() == d && kernels.cols() == size() && "give each particle's variances as a column"
            );
            kernelColumns() = kernels;
        }
        else
        {
            EMRYS_FILTER_ASSERT(
                kernels.rows() == d && kernels.cols() == d * size()
                && "give each particle's covariance, its columns side by side"
            );
            for (Index i = 0; i < size(); ++i)
            {
                writeKernel(i, kernels.middleCols(d * i, d));
            }
        }
    }

    /** \returns the stored kernel bandwidth, if any, in a set with a shared kernel */
    [[nodiscard]] std::optional<MatrixType> const &
    bandwidth() const
        requires HasSharedKernel
    {
        return m_bandwidth;
    }

    /** \returns the bandwidth a kernel density estimate uses: the stored bandwidth, or
     * Silverman's rule if none is stored, which fails with a WeightError if the weights cannot be
     * normalized
     */
    [[nodiscard]] std::expected<MatrixType, WeightError>
    kdeBandwidth() const
        requires HasSharedKernel
    {
        return kdeBandwidth(execution::sequential);
    }

    /** kdeBandwidth() under \a policy: Silverman's rule's total weight, effective sample size, and
     * covariance are reductions over the particles (see \ref Execution).
     */
    template <ExecutionPolicy P>
    [[nodiscard]] std::expected<MatrixType, WeightError>
    kdeBandwidth(P && policy) const
        requires HasSharedKernel
    {
        if (m_bandwidth)
        {
            return *m_bandwidth;
        }
        return silvermanBandwidth(std::forward<P>(policy), *this);
    }

    /** Stores \a bandwidth as the kernel covariance. Only its lower triangle is read. */
    template <MatrixExpression Bandwidth>
    void
    setBandwidth(Bandwidth && bandwidth)
        requires HasSharedKernel
    {
        m_stamp.touchValues();
        EMRYS_FILTER_ASSERT(bandwidth.rows() == differenceDimension() && bandwidth.cols() == differenceDimension());
        m_bandwidth = MatrixType{std::forward<Bandwidth>(bandwidth)};
    }

    /** Forgets the stored bandwidth, so kdeBandwidth() returns to Silverman's rule. */
    void
    clearBandwidth()
        requires HasSharedKernel
    {
        m_stamp.touchValues();
        m_bandwidth.reset();
    }

    /** Resizes every particle state to \a n coordinates and clears the bandwidth, or sets every kernel to zero
     * in a set with a kernel per particle. States are unspecified afterward. A space with several resizable blocks
     * grows and shrinks through insert() and erase() instead.
     */
    void
    resizeParticles(Index n)
        requires internal::SizedByLength<Space_>
    {
        touchShape();
        internal::fitValueDimension(m_space, n);
        m_rows = n;
        reserveRows(m_rows);
        m_states.resize(std::size_t(m_rows * size()));
        m_bandwidth.reset();
        if constexpr (!HasSharedKernel)
        {
            m_kernels.assign(std::size_t(kernelSize() * size()), Scalar(0));
        }
    }

    /** Inserts the state entries \a states, one column per particle, into the resizable block
     * named by the tag path \a Path, before its element \a element. The space's block grows to
     * match. A stored bandwidth no longer fits and is cleared, so kdeBandwidth() returns to
     * Silverman's rule; a kernel per particle grows by zeros, so the inserted entries are exact.
     * See GaussianParams::insert() for what an element is.
     */
    template <typename Path, typename Derived>
    void
    insert(Index element, Eigen::MatrixBase<Derived> const & states)
    {
        touchShape();
        EMRYS_FILTER_ASSERT(states.cols() == size() && "insert one column per particle");
        auto const rows = internal::growBlock<Path>(m_space, element, states.rows());
        Index const newRows = m_rows + states.rows();
        reserveRows(newRows);
        m_stateScratch.resize(std::size_t(newRows * size()));
        auto grown = SampleSetMap<Space_, Scalar_>{m_stateScratch.data(), newRows, size()};
        grown.topRows(rows.start) = this->states().topRows(rows.start);
        grown.middleRows(rows.start, rows.count) = states;
        grown.bottomRows(m_rows - rows.start) = this->states().bottomRows(m_rows - rows.start);
        Index const oldDifferences = differenceDimension() - rows.differenceCount;
        m_states.swap(m_stateScratch);
        m_rows = newRows;
        normalizeValues(m_space, statesMap());
        m_bandwidth.reset();
        if constexpr (!HasSharedKernel)
        {
            resizeKernels(oldDifferences, [&](Index k) {
                return k < rows.differenceStart                        ? k
                     : k < rows.differenceStart + rows.differenceCount ? Index(-1)
                                                                       : k - rows.differenceCount;
            });
        }
    }

    /** Removes the elements \a elements of the resizable block named by the tag path \a Path from
     * every particle: one element's index, an Eigen sequence, or a list of indices, as
     * GaussianParams::erase() takes. A stored bandwidth is marginalized, which keeps the kernel
     * density estimate exact, and so is a kernel per particle.
     */
    template <typename Path, internal::RepetitionChoice Choice>
    void
    erase(Choice const & elements)
    {
        touchShape();
        internal::forEachErasedRun<Path>(m_space, elements, [&](Index element, Index count) {
            auto const rows = internal::shrinkBlock<Path>(m_space, element, count);
            Index const newRows = m_rows - rows.count;
            m_stateScratch.resize(std::size_t(newRows * size()));
            auto shrunk = SampleSetMap<Space_, Scalar_>{m_stateScratch.data(), newRows, size()};
            shrunk.topRows(rows.start) = states().topRows(rows.start);
            shrunk.bottomRows(newRows - rows.start) = states().bottomRows(newRows - rows.start);
            m_states.swap(m_stateScratch);
            m_rows = newRows;
            if (m_bandwidth)
            {
                internal::eraseSymmetric(*m_bandwidth, rows.differenceStart, rows.differenceCount);
            }
            if constexpr (!HasSharedKernel)
            {
                resizeKernels(differenceDimension() + rows.differenceCount, [&](Index k) {
                    return k < rows.differenceStart ? k : k + rows.differenceCount;
                });
            }
        });
    }

    /** Removes every particle; the space, bandwidth, capacity, and scratch stay. */
    void
    clear()
    {
        touchShape();
        m_states.clear();
        m_logWeights.clear();
        m_kernels.clear();
    }

    /** Replaces the particles with the columns of \a states, with equal weights summing
     * to one. Clears the bandwidth if the number of coordinates changes; a kernel per particle is zero.
     */
    template <typename StatesDerived>
    void
    assign(Eigen::MatrixBase<StatesDerived> const & states)
    {
        touchShape();
        copyStates(states);
        logWeightsMap().setConstant(-Eigen::numext::log(Scalar(size())));
        fitSpace();
        zeroKernels();
    }

    /** Replaces the particles and weights. Clears the bandwidth if the number of coordinates
     * changes; a kernel per particle is zero.
     */
    template <typename StatesDerived, typename WeightsDerived>
    void
    assign(Eigen::MatrixBase<StatesDerived> const & states, Eigen::DenseBase<WeightsDerived> const & logWeights)
    {
        touchShape();
        EMRYS_FILTER_ASSERT(logWeights.size() == states.cols());
        copyStates(states);
        logWeightsMap() = logWeights.derived().array();
        fitSpace();
        zeroKernels();
    }

    /** Replaces the particles with the draws \a draws, the range drawSamples() returns, read into
     * the set's storage, with equal weights summing to one. Clears the bandwidth if the number of
     * coordinates changes; a kernel per particle is zero.
     */
    template <typename R>
        requires internal::ValueDraws<R> && std::same_as<typename std::remove_cvref_t<R>::SpaceType, Space_>
              && std::same_as<typename std::remove_cvref_t<R>::Scalar, Scalar_>
    void
    assign(R && draws)
    {
        assignDraws(draws);
    }

    /** Appends a particle, with a zero kernel in a set with a kernel per particle. Without a capacity it may
     * grow the storage, which costs O(size()).
     *
     * \returns the index of the new particle
     */
    template <typename Derived>
    Index
    add(Scalar logWeight, Eigen::MatrixBase<Derived> const & state)
    {
        touchShape();
        EMRYS_FILTER_ASSERT(state.size() == valueDimension());
        // Copied first: growing the storage would move a state read from this set.
        VectorType const value = state;
        Index const i = size();
        setCount(i + 1);
        statesMap().col(i) = value;
        normalizeValues(m_space, statesMap().col(i));
        m_logWeights[std::size_t(i)] = logWeight;
        if constexpr (!HasSharedKernel)
        {
            std::fill_n(m_kernels.begin() + std::ptrdiff_t(kernelSize() * i), kernelSize(), Scalar(0));
        }
        return i;
    }

    /** Appends a particle with the kernel \a kernel, in a set with a kernel per particle, as setKernel() takes
     * it.
     *
     * \returns the index of the new particle
     */
    template <typename Derived, typename Kernel>
    Index
    add(Scalar logWeight, Eigen::MatrixBase<Derived> const & state, Kernel const & kernel)
        requires(!HasSharedKernel)
    {
        // Copied first, as add() copies the state.
        KernelType const copied = kernelOf(kernel);
        Index const i = add(logWeight, state);
        writeKernel(i, copied);
        return i;
    }

    /** Appends copies of \a other's particles, which must be in the same space. */
    template <typename OtherAllocator>
    void
    append(ParticleSet<Space_, Kernels_, Scalar_, OtherAllocator> const & other)
    {
        touchShape();
        EMRYS_FILTER_ASSERT(other.space() == m_space && "cannot append a set in a different space");
        Index const n = size();
        Index const m = other.size();
        // Read after growing, which may move this set's storage when other is this set.
        auto const * source = &other;
        setCount(n + m);
        statesMap().rightCols(m) = source->states().leftCols(m);
        logWeightsMap().tail(m) = source->logWeights().head(m);
        if constexpr (!HasSharedKernel)
        {
            for (Index i = 0; i < m; ++i)
            {
                writeKernel(n + i, source->kernel(i));
            }
        }
    }

    /** Removes particle \a i by moving the last particle into its place. */
    void
    remove(Index i)
    {
        touchShape();
        assertIndex(i);
        Index const last = size() - 1;
        if (i != last)
        {
            statesMap().col(i) = states().col(last);
            m_logWeights[std::size_t(i)] = m_logWeights[std::size_t(last)];
            moveKernel(last, i);
        }
        setCount(last);
    }

    /** Sets particle \a i's state, normalized by the space. */
    template <typename Derived>
    void
    setState(Index i, Eigen::MatrixBase<Derived> const & state)
    {
        m_stamp.touchValues();
        assertIndex(i);
        EMRYS_FILTER_ASSERT(state.size() == valueDimension());
        statesMap().col(i) = state;
        normalizeValues(m_space, statesMap().col(i));
    }

    /** Sets every state at once. \a states must have the current dimensions. */
    template <typename Derived>
    void
    setStates(Eigen::MatrixBase<Derived> const & states)
    {
        m_stamp.touchValues();
        EMRYS_FILTER_ASSERT(states.rows() == valueDimension() && states.cols() == size());
        statesMap() = states;
        normalizeValues(m_space, statesMap());
    }

    /** Sets particle \a i's log-weight. */
    void
    setLogWeight(Index i, Scalar logWeight)
    {
        touchWeights();
        assertIndex(i);
        m_logWeights[std::size_t(i)] = logWeight;
    }

    /** Sets every log-weight at once; \a logWeights has one entry per particle. */
    template <typename Derived>
    void
    setLogWeights(Eigen::DenseBase<Derived> const & logWeights)
    {
        touchWeights();
        EMRYS_FILTER_ASSERT(logWeights.size() == size());
        logWeightsMap() = logWeights.derived().array();
    }

    /** Multiplies the weight of particle \a i by \f$ e^{\mathrm{logScale}} \f$. */
    void
    scaleWeight(Index i, Scalar logScale)
    {
        touchWeights();
        assertIndex(i);
        m_logWeights[std::size_t(i)] += logScale;
    }

    /** Multiplies every weight by \f$ e^{\mathrm{logScale}} \f$. */
    void
    scaleWeights(Scalar logScale)
    {
        touchWeights();
        logWeightsMap() += logScale;
    }

    /** Multiplies weight \c i by \f$ e^{\mathrm{logScales}_i} \f$, e.g. by per-particle likelihoods. */
    template <typename Derived>
    void
    scaleWeights(Eigen::DenseBase<Derived> const & logScales)
    {
        touchWeights();
        EMRYS_FILTER_ASSERT(logScales.size() == size());
        logWeightsMap() += logScales.derived().array();
    }

    /** \returns the log of the sum of the weights, or a WeightError if the set is
     *          empty, the weights sum to zero, or a log-weight is NaN or +inf.
     *
     * After normalize(), resample(), or a ParticleFilter update, and until the weights next
     * change, it is zero, the total those scaled the weights to, without the rounding that summing
     * them again would add; the operations that need the total, such as ess() and moments(), read
     * that rather than taking a pass over the weights.
     */
    [[nodiscard]] std::expected<Scalar, WeightError>
    logTotalWeight() const
    {
        return logTotalWeight(execution::sequential);
    }

    /** logTotalWeight() under \a policy: a reduction over the particles (see \ref Execution). */
    template <ExecutionPolicy P>
    [[nodiscard]] std::expected<Scalar, WeightError>
    logTotalWeight(P && policy) const
    {
        if (m_logTotalWeight)
        {
            return *m_logTotalWeight;
        }
        return internal::logTotalWeight<Scalar>(
            std::forward<P>(policy),
            std::span<Scalar const>{m_logWeights.data(), m_logWeights.size()}
        );
    }

    /** Scales the weights so they sum to one. On failure the weights are unchanged.
     *
     * \sa logTotalWeight()
     */
    [[nodiscard]] std::expected<void, WeightError>
    normalize()
    {
        return normalize(execution::sequential);
    }

    /** normalize() under \a policy: the total is a reduction over the particles, and scaling the
     * weights a whole-array operation (see \ref Execution).
     */
    template <ExecutionPolicy P>
    [[nodiscard]] std::expected<void, WeightError>
    normalize(P && policy)
    {
        touchWeights();
        auto const total = logTotalWeight(std::forward<P>(policy));
        if (!total)
        {
            return std::unexpected{total.error()};
        }
        scaleWeights(-*total);
        m_logTotalWeight = Scalar(0);
        return {};
    }

    /** \returns the normalized linear weights \f$ \hat w_i \f$, or a WeightError if the
     *          weights cannot be normalized
     */
    [[nodiscard]] std::expected<WeightArrayType, WeightError>
    normalizedWeights() const
    {
        return logTotalWeight().transform([this](Scalar total) {
            return WeightArrayType{(logWeights() - total).exp()};
        });
    }

    /** \returns the effective sample size \f$ 1 / \sum_i \hat w_i^2 \f$, between 1 and
     *          size(), or a WeightError if the weights cannot be normalized; see
     *          internal::ess() for its source
     */
    [[nodiscard]] std::expected<Scalar, WeightError>
    ess() const
    {
        return ess(execution::sequential);
    }

    /** ess() under \a policy: two reductions over the particles (see \ref Execution). */
    template <ExecutionPolicy P>
    [[nodiscard]] std::expected<Scalar, WeightError>
    ess(P && policy) const
    {
        return logTotalWeight(policy).transform([&](Scalar total) {
            return internal::ess(policy, logWeights(), total);
        });
    }

    /** \returns the weighted mean and covariance,
     * \f$ \mu = \sum_i \hat w_i x_i \f$ and \f$ \Sigma = \sum_i \hat w_i (x_i - \mu)(x_i - \mu)^T \f$,
     * or a WeightError if the weights cannot be normalized.
     *
     * The covariance is the plain weighted (biased) estimate and is exactly symmetric.
     * It excludes any kernel bandwidth; see KernelDensity::moments() for that. In a
     * non-linear space these are tangent-space moments.
     *
     * \sa mardia(), whether these moments describe the particles
     */
    [[nodiscard]] std::expected<MomentsType, WeightError>
    moments() const
    {
        return moments(execution::sequential);
    }

    /** moments() under \a policy: reductions over the particles, which match Sequential's to
     * rounding (see \ref Execution).
     */
    template <ExecutionPolicy P>
    [[nodiscard]] std::expected<MomentsType, WeightError>
    moments(P && policy) const
    {
        return logTotalWeight(policy).transform([&](Scalar total) {
            return internal::weightedMomentsIn<MomentsType>(policy, m_space, states(), logWeights(), total);
        });
    }

    /** Calls \a f on each particle as a \c MutableParticle&, returning nothing; reweight() takes
     * one that returns a log scale factor. \a f may modify the particle it is given but not the
     * set, which is a programmer error caught when \a f returns. Views of the set may not be read
     * afterward.
     */
    template <typename F>
    void
    forEach(F && f)
    {
        forEach(execution::sequential, std::forward<F>(f));
    }

    /** forEach() under \a policy, a for-each over the particles (see \ref Execution). Under a
     * parallel policy \a f runs for several particles at once, so it must read and write nothing but
     * the particle it is given and what no other call writes.
     */
    template <ExecutionPolicy P, typename F>
    void
    forEach(P && policy, F && f)
    {
        static_assert(
            std::is_void_v<std::invoke_result_t<F &, MutableParticle &>>,
            "forEach() takes a callback that returns nothing; one that returns a log scale factor goes to reweight()"
        );
        visitParticles(std::forward<P>(policy), [&](MutableParticle & particle, Index) {
            std::invoke(f, particle);
        });
    }

    /** Calls \a f on each particle as a \c MutableParticle&, as forEach() does, and adds what it
     * returns, a log scale factor in a floating-point type, to that particle's log-weight.
     */
    template <typename F>
    void
    reweight(F && f)
    {
        reweight(execution::sequential, std::forward<F>(f));
    }

    /** reweight() under \a policy, as forEach() under it runs. */
    template <ExecutionPolicy P, typename F>
    void
    reweight(P && policy, F && f)
    {
        static_assert(
            std::floating_point<std::remove_cvref_t<std::invoke_result_t<F &, MutableParticle &>>>,
            "reweight() takes a callback that returns a log scale factor, a floating-point number"
        );
        visitParticles(std::forward<P>(policy), [&](MutableParticle & particle, Index i) {
            m_logWeights[std::size_t(i)] += Scalar(std::invoke(f, particle));
        });
    }

    /** Removes every particle for which \a pred(logWeight, state) is true.
     *
     * \tparam ReturnRemovedWeight  if true, returns the log of the removed fraction
     *         of the total weight. This requires normalizing the weights; if that
     *         fails, nothing is removed and the WeightError is returned.
     */
    template <bool ReturnRemovedWeight = false, typename Pred>
        requires(!ReturnRemovedWeight && !ExecutionPolicy<Pred>)
    void
    removeIf(Pred pred)
    {
        removeParticlesIf<false>(execution::sequential, std::move(pred));
    }

    /** As above, returning the log of the removed fraction of the total weight, or the
     * WeightError that left the set unchanged.
     */
    template <bool ReturnRemovedWeight, typename Pred>
        requires(ReturnRemovedWeight && !ExecutionPolicy<Pred>)
    [[nodiscard]] std::expected<Scalar, WeightError>
    removeIf(Pred pred)
    {
        return removeParticlesIf<true>(execution::sequential, std::move(pred));
    }

    /** removeIf() under \a policy: \a pred runs as a for-each over the particles, and the
     * particles kept are compacted, in order, through the scratch (see \ref Execution). The
     * particles left are Sequential's; the removed weight matches it to rounding. Under a parallel
     * policy \a pred runs for several particles at once, so it must not write shared state.
     */
    template <bool ReturnRemovedWeight = false, ExecutionPolicy P, typename Pred>
        requires(!ReturnRemovedWeight)
    void
    removeIf(P && policy, Pred pred)
    {
        removeParticlesIf<false>(std::forward<P>(policy), std::move(pred));
    }

    /** As above, returning the log of the removed fraction of the total weight, or the
     * WeightError that left the set unchanged.
     */
    template <bool ReturnRemovedWeight, ExecutionPolicy P, typename Pred>
        requires ReturnRemovedWeight
    [[nodiscard]] std::expected<Scalar, WeightError>
    removeIf(P && policy, Pred pred)
    {
        return removeParticlesIf<true>(std::forward<P>(policy), std::move(pred));
    }

    /** Removes every particle whose normalized log-weight is below \a logThreshold, and normalizes
     * the weights of the rest; the heaviest particle is always kept, the first of them if several
     * are. The threshold is absolute: a caller who wants it relative to something, such as the
     * heaviest particle, makes it so. The particles keep their order, and a stored bandwidth is
     * kept, as removeIf() keeps it. upkeep::pruneBelow() calls it.
     *
     * \returns the log of the removed fraction of the total weight, -inf if nothing was removed, or,
     *          with nothing changed, the WeightError of logTotalWeight()
     *
     * \sa pruneTail(), pruneToSize()
     */
    [[nodiscard]] std::expected<Scalar, WeightError>
    pruneBelow(Scalar logThreshold)
    {
        return pruneParticles(internal::PruneBelowRule<Scalar>{logThreshold}, [](Index) {});
    }

    /** Removes the lightest particles, as many as can be while their combined normalized weight
     * stays below \f$ e^{\mathrm{logFraction}} \f$, and normalizes the weights of the rest. The
     * fraction is below one, so a particle is always kept. Of particles equally heavy, those later
     * in order go first. upkeep::pruneTail() calls it.
     *
     * \returns the log of the removed fraction of the total weight, -inf if nothing was removed, or,
     *          with nothing changed, the WeightError of logTotalWeight()
     *
     * \sa pruneBelow(), pruneToSize()
     */
    [[nodiscard]] std::expected<Scalar, WeightError>
    pruneTail(Scalar logFraction)
    {
        return pruneParticles(internal::PruneTailRule<Scalar>{logFraction}, [](Index) {});
    }

    /** Removes the lightest particles until at most \a maxSize, at least one, remain, and
     * normalizes the weights of the rest. Of particles equally heavy, as after a resample, those
     * later in order go first. upkeep::pruneToSize() calls it.
     *
     * \returns the log of the removed fraction of the total weight, -inf if nothing was removed, or,
     *          with nothing changed, the WeightError of logTotalWeight()
     *
     * \sa pruneBelow(), pruneTail()
     */
    [[nodiscard]] std::expected<Scalar, WeightError>
    pruneToSize(Index maxSize)
    {
        return pruneParticles(internal::PruneToSizeRule{maxSize}, [](Index) {});
    }

    /** Replaces the particles with \a newSize children of particles chosen by \a resampler in proportion to their
     * weights, each a copy of its parent with weight \f$ 1/\mathrm{newSize} \f$ unless \a resampler writes it (see
     * \ref Resamplers). A stored bandwidth is cleared, since it describes the particles before the draw; a kernel per
     * particle goes with its particle to each of its children. An offspring() resampler's number of children
     * follows from its counts, so it is called without \a newSize.
     *
     * \a rng is used only during this call. Scratch storage is kept between calls, and passed to
     * a \a resampler that takes it (ResamplerWithScratch), so repeated resampling at a steady size
     * does not allocate; a function per child given batched() has scratch made by the first call and reused.
     *
     * \returns nothing on success, or a WeightError (with the set unchanged) if
     *          the weights cannot be normalized.
     *
     * \sa \ref Resamplers
     */
    template <std::uniform_random_bit_generator G, typename R = resamplers::Systematic>
        requires ParticleSetResampler<R, Scalar, G>
    [[nodiscard]] std::expected<void, WeightError>
    resample(G & rng, Index newSize, R const & resampler = {})
    {
        return resample(execution::sequential, rng, newSize, resampler);
    }

    /** Resamples to the current size(), or, by an offspring() resampler, to as many children as its counts give. */
    template <std::uniform_random_bit_generator G, typename R = resamplers::Systematic>
        requires ParticleSetResampler<R, Scalar, G>
    [[nodiscard]] std::expected<void, WeightError>
    resample(G & rng, R const & resampler = {})
    {
        return resample(execution::sequential, rng, resampler);
    }

    /** resample() under \a policy: the total weight is a reduction, the linear weights a
     * whole-array expression on each chunk, the gather of the ancestors' states a for-each, and
     * \a resampler runs under \a policy if it
     * can (see ResamplerUnder), drawing from \a rng in the order the sequential form does. Its
     * ancestors may differ from Sequential's by rounding (see \ref Resamplers). An offspring() resampler's counts
     * are laid out by a scan, and a function per child runs as a for-each over the children, or over their
     * batches given batched(); one that draws runs under Sequential alone.
     */
    template <ExecutionPolicy P, std::uniform_random_bit_generator G, typename R = resamplers::Systematic>
        requires ParticleSetResampler<R, Scalar, G>
    [[nodiscard]] std::expected<void, WeightError>
    resample(P && policy, G & rng, Index newSize, R const & resampler = {})
    {
        static_assert(
            !ByOffspring<R>,
            "an offspring() resampler's number of children follows from its counts: resample without a size"
        );
        EMRYS_FILTER_ASSERT(newSize > 0);
        return resampleTo(std::forward<P>(policy), rng, newSize, resampler);
    }

    /** resample() to the current size() under \a policy, or, by an offspring() resampler, to as many children as
     * its counts give.
     */
    template <ExecutionPolicy P, std::uniform_random_bit_generator G, typename R = resamplers::Systematic>
        requires ParticleSetResampler<R, Scalar, G>
    [[nodiscard]] std::expected<void, WeightError>
    resample(P && policy, G & rng, R const & resampler = {})
    {
        return resampleTo(std::forward<P>(policy), rng, size(), resampler);
    }

    /** Replaces the particles with as many draws, in proportion to their weights, as KLD-sampling
     * asks for, at most the set's capacity, then sets every weight to one over their number: the
     * KLD-resampling of \ref Li2013 "Li, Sun, and Sattar (2013)", Algorithm 1, which runs the
     * KLD-sampling of \ref Fox2003 "Fox (2003)" as the set resamples.
     *
     * The draws are taken one at a time, each an independent draw of an index from the weights, and
     * each falls in the bin that \a binSizes, one size per value coordinate, cut the space into: bin
     * \f$ \lfloor x_i / s_i \rfloor \f$ in coordinate \f$ i \f$, so that an infinite size leaves a
     * coordinate out, as Li, Sun, and Sattar bin the position alone. With \f$ k \f$ bins occupied,
     * the draws stop once there are at least
     * \f[ n(k) = \frac{k - 1}{2 \epsilon} \left( 1 - \frac{2}{9 (k - 1)}
     *     + \sqrt{\frac{2}{9 (k - 1)}} \, z_{1 - \delta} \right)^3, \f]
     * their eq. (4), Fox's bound with the chi-squared quantile by the Wilson-Hilferty transformation:
     * the number at which, with probability \f$ 1 - \delta \f$, the Kullback-Leibler divergence of
     * the draws' histogram from the histogram of the weights is at most \a epsilon, with
     * \f$ z_{1 - \delta} \f$ the standard normal's \f$ 1 - \delta \f$ quantile; or at the capacity,
     * their \f$ N_{max} \f$. So the count follows the spread of the weighted particles over the bins:
     * a set whose weight lies in few bins resamples to few particles. The draws also continue to
     * \a minimum, which Algorithm 1 lacks: with every draw in one bin it stops at one particle.
     *
     * The draws are independent, as the bound needs, so no resampler is given, and they run in order.
     * The set must have a capacity (setCapacity()), and \a minimum must be positive and at most
     * it; \a epsilon must be positive and \a delta in \f$ (0, 1/2) \f$. The occupied bins are kept in
     * scratch from the set's allocator, a table sized by the capacity, made by the first call and
     * reused, so that repeated calls allocate nothing (see \ref Allocation).
     *
     * \returns nothing on success, or a WeightError, with the set unchanged, if the weights cannot be
     *          normalized
     */
    template <std::uniform_random_bit_generator G, typename BinSizes>
    [[nodiscard]] std::expected<void, WeightError>
    kldResample(G & rng, Eigen::MatrixBase<BinSizes> const & binSizes, Scalar epsilon, Scalar delta, Index minimum)
    {
        EMRYS_FILTER_ASSERT(m_capacity && "KLD-sampling draws at most the set's capacity: give the set one");
        EMRYS_FILTER_ASSERT(
            binSizes.size() == m_rows && (binSizes.array() > Scalar(0)).all()
            && "KLD-sampling takes a positive bin size for each value coordinate"
        );
        EMRYS_FILTER_ASSERT(
            epsilon > Scalar(0) && delta > Scalar(0) && delta < Scalar(0.5)
            && "KLD-sampling takes a positive epsilon and a delta between 0 and 1/2"
        );
        EMRYS_FILTER_ASSERT(
            minimum > 0 && minimum <= *m_capacity && "KLD-sampling's minimum is positive and at most the capacity"
        );
        auto const total = logTotalWeight();
        if (!total)
        {
            return std::unexpected{total.error()};
        }
        touchShape();
        Index const count = size();
        Index const maximum = *m_capacity;
        // The cumulative weights, which each draw searches.
        m_weightScratch.resize(std::size_t(count));
        Scalar running = 0;
        for (Index i = 0; i < count; ++i)
        {
            running += Eigen::numext::exp(m_logWeights[std::size_t(i)] - *total);
            m_weightScratch[std::size_t(i)] = running;
        }
        Scalar const quantile = Eigen::numext::sqrt(chiSquaredQuantile<Scalar>(Scalar(1) - Scalar(2) * delta, 1));
        // An open-addressing table of the occupied bins: a slot is a flag and a key per coordinate,
        // and there are at least twice as many slots as draws.
        Index const slots = Index(std::bit_ceil(std::size_t(2 * maximum)));
        Index const stride = m_rows + 1;
        m_binTable.resize(std::size_t(stride * slots));
        for (Index s = 0; s < slots; ++s)
        {
            m_binTable[std::size_t(stride * s)] = 0;
        }
        m_ancestors.resize(std::size_t(maximum));
        auto uniform = std::uniform_real_distribution<Scalar>{Scalar(0), running};
        auto const cumulative = std::span<Scalar const>{m_weightScratch.data(), std::size_t(count)};
        Index drawn = 0;
        Index bins = 0;
        Scalar target = 0;
        while (drawn < maximum && (drawn < minimum || Scalar(drawn) < target))
        {
            Scalar const u = uniform(rng);
            auto const found = std::upper_bound(cumulative.begin(), cumulative.end(), u) - cumulative.begin();
            Index const ancestor = std::min(Index(found), count - 1);
            m_ancestors[std::size_t(drawn)] = ancestor;
            ++drawn;
            if (occupyBin(states().col(ancestor), binSizes, slots))
            {
                ++bins;
                if (bins > 1)
                {
                    Scalar const k = Scalar(bins - 1);
                    Scalar const spread = Scalar(2) / (Scalar(9) * k);
                    Scalar const cube = Scalar(1) - spread + Eigen::numext::sqrt(spread) * quantile;
                    target = k / (Scalar(2) * epsilon) * cube * cube * cube;
                }
            }
        }
        m_ancestors.resize(std::size_t(drawn));
        m_stateScratch.resize(std::size_t(m_rows * drawn));
        internal::gather(
            execution::sequential,
            std::span<Index const>{m_ancestors.data(), std::size_t(drawn)},
            states(),
            SampleSetMap<Space_, Scalar_>{m_stateScratch.data(), m_rows, drawn}
        );
        gatherKernels(execution::sequential, drawn);
        m_states.swap(m_stateScratch);
        swapKernels();
        m_logWeights.resize(std::size_t(drawn));
        std::fill(m_logWeights.begin(), m_logWeights.end(), -Eigen::numext::log(Scalar(drawn)));
        m_logTotalWeight = Scalar(0);
        m_bandwidth.reset();
        ++m_resampleCount;
        return {};
    }

    /** \returns the ancestor indices chosen by the last successful resample(): particle \a j is a
     * child of the particle at <tt>ancestors()[j]</tt> before it, a copy of it unless the resampler's
     * function per child wrote it (see \ref Resamplers)
     */
    [[nodiscard]] std::span<Index const>
    ancestors() const
    {
        return {m_ancestors.data(), m_ancestors.size()};
    }

    /** \returns how many times resample() has succeeded on this set, including on the sets it was
     * moved from (a copy starts at zero). An observer that saw an earlier count can tell from it
     * whether ancestors() is new since then, as ParticleHistory does (decisions.md [smoothing]).
     */
    [[nodiscard]] Index
    resampleCount() const
    {
        return m_resampleCount;
    }

    /** marginal() of the subspace named by the tag path \a Path (see idx()), whose space is
     * that subspace with its parameters.
     */
    template <typename Path>
    [[nodiscard]] auto
    marginal() const &
    {
        return internal::valuesMarginal<ParticleSetMarginal, Path>(*this);
    }

    /** A marginal of a temporary would outlive it. */
    template <typename Path>
    void
    marginal() const && = delete;

    /** marginal() of one repetition of a repeated block; see GaussianParams::marginal(element). */
    template <typename Path, internal::RepetitionChoice Choice>
    [[nodiscard]] auto
    marginal(Choice const & element) const &
    {
        return internal::elementMarginal<ParticleSetMarginal, Path>(*this, element);
    }

    /** A marginal of a temporary would outlive it. */
    template <typename Path, internal::RepetitionChoice Choice>
    void
    marginal(Choice const & element) const && = delete;

    /** \returns a copy of the kernel density estimate's distribution of the other coordinates
     * given that the subspace named by the path \a GivenPath equals \a values, in the space of
     * the remaining blocks (see GaussianParams::conditional()), with this set's allocator.
     *
     * Uses kdeBandwidth(). The conditional of a %Gaussian KDE is again a %Gaussian KDE: each center
     * becomes \f$ x_{a,i} \boxplus K (v \boxminus x_{b,i}) \f$, each weight gains
     * \f$ \mathcal{N}(v; x_{b,i}, H_{bb}) \f$, and the shared bandwidth becomes
     * \f$ H_{aa} - K H_{ba} \f$, with \f$ K = H_{ab} H_{bb}^{-1} \f$. The weights are not normalized,
     * and the result stores the exact conditional bandwidth, so a KDE built from it with its
     * stored bandwidth reproduces this conditional; Silverman's rule would re-smooth it.
     *
     * \returns the conditional set, or GaussianError::NotPositiveDefinite if \f$ H_{bb} \f$ is not
     *          positive definite, as Silverman's rule makes it for particles that coincide in the
     *          given block (decisions.md [innovation-cholesky]), or GaussianError::NonFinite if
     *          no bandwidth is stored and the weights cannot be normalized
     */
    template <typename GivenPath, typename Derived, internal::RepetitionChoice... Repetitions>
        requires(sizeof...(Repetitions) <= 1 && HasSharedKernel)
    [[nodiscard]] auto
    conditional(Eigen::MatrixBase<Derived> const & values, Repetitions const &... repetitions) const
    {
        auto const bandwidth = kdeBandwidth();
        using Result =
            decltype(internal::tagConditionalParticles<GivenPath>(*this, *bandwidth, values, repetitions...));
        if (!bandwidth)
        {
            return Result{std::unexpected{GaussianError::NonFinite}};
        }
        return internal::tagConditionalParticles<GivenPath>(*this, *bandwidth, values, repetitions...);
    }

    /** Validates the weights and builds a kernel density estimate with kdeBandwidth():
     * the stored bandwidth if there is one, otherwise Silverman's rule. A conditional
     * stores its exact bandwidth, so its density is exact.
     *
     * \returns a KernelDensity that checks this object, or a NumericError if the weights
     *          cannot be normalized or the bandwidth is not positive definite (for example,
     *          Silverman's rule when every particle has the same state).
     */
    [[nodiscard]] std::expected<DensityType, NumericError>
    toDensity() const &
        requires HasSharedKernel
    {
        auto const total = logTotalWeight();
        if (!total)
        {
            return std::unexpected{total.error()};
        }
        // The weights are valid, so the bandwidth is found.
        return kernelDensity(*total, *kdeBandwidth());
    }

    /** A density of a temporary would outlive it. */
    void
    toDensity() const && = delete;

    /** Validates the weights and builds a kernel density estimate with bandwidth
     * \a bandwidth, of which only the lower triangle is read.
     *
     * \returns a KernelDensity that checks this object, or a NumericError if the weights
     *          cannot be normalized or \a bandwidth is not positive definite.
     */
    template <MatrixExpression Bandwidth>
    [[nodiscard]] std::expected<DensityType, NumericError>
    toDensity(Bandwidth && bandwidth) const &
        requires HasSharedKernel
    {
        auto const total = logTotalWeight();
        if (!total)
        {
            return std::unexpected{total.error()};
        }
        return kernelDensity(*total, std::forward<Bandwidth>(bandwidth));
    }

    /** A density of a temporary would outlive it. */
    template <MatrixExpression Bandwidth>
    void
    toDensity(Bandwidth && bandwidth) const && = delete;

private:

    /** A marginal checks the stamp. */
    template <typename>
    friend class internal::ShapeCheck;

    /** The kernel density checks the stamp. */
    template <typename>
    friend class internal::ValuesCheck;

    /** A filter's update records the log total weight it normalized to. */
    friend struct internal::ParticleSetAccess;

    /** Whether \a R chooses its parents by offspring counts, which give the number of children. */
    template <typename R>
    static constexpr bool ByOffspring = internal::resamplesByOffspring<R>;

    /** \returns the resampler of \a resampler's ancestors: its parents, its inner resampler, or itself. */
    template <typename R>
    [[nodiscard]] static auto const &
    ancestorResamplerOf(R const & resampler)
    {
        if constexpr (internal::isComposedResampler<R>)
        {
            return resampler.parents();
        }
        else if constexpr (internal::isRegularized<R>)
        {
            return resampler.inner;
        }
        else
        {
            return resampler;
        }
    }

    /** The form of \a R's function per child, given parents \a Parent and children \a Child, the batches where it
     * is batched, and the generator \a G: the number of arguments it takes, 2 to 5, or 0 for none of the forms
     * (see ComposedResampler).
     */
    template <typename R, typename G, typename Parent, typename Child, typename Rank>
    static constexpr int ChildFormOf = [] {
        using F = typename R::ChildType;
        if constexpr (requires(F const & f, Parent const & p, Child & c, Rank const & r, G & g) { f(p, r, r, c, g); })
        {
            return 5;
        }
        else if constexpr (requires(F const & f, Parent const & p, Child & c, Rank const & r) { f(p, r, r, c); })
        {
            return 4;
        }
        else if constexpr (requires(F const & f, Parent const & p, Child & c, G & g) { f(p, c, g); })
        {
            return 3;
        }
        else if constexpr (requires(F const & f, Parent const & p, Child & c) { f(p, c); })
        {
            return 2;
        }
        else
        {
            return 0;
        }
    }();

    /** The form of \a R's function per child with generator \a G (ChildFormOf), with the parent and child types
     * it is called with, one at a time or in batches.
     */
    template <typename R, typename G>
    static constexpr int ChildForm = [] {
        if constexpr (!internal::isComposedResampler<R>)
        {
            return 0;
        }
        else if constexpr (!R::HasChild)
        {
            return 0;
        }
        else if constexpr (R::ChildIsBatched)
        {
            return ChildFormOf<
                R,
                G,
                ParentBatch<ParticleSet>,
                ChildBatch<ParticleSet, R::ChildWritesWeights, R::ChildWritesKernels>,
                std::span<Index const>>;
        }
        else
        {
            return ChildFormOf<
                R,
                G,
                ParentParticle<ParticleSet>,
                ChildParticle<ParticleSet, R::ChildWritesWeights, R::ChildWritesKernels>,
                Index>;
        }
    }();

    /** The body of resample(): chooses the parents by \a resampler, \a newSize of them unless by offspring counts,
     * gathers the children, and, where \a resampler says so, moves them by their kernels or writes them by its
     * function per child.
     */
    template <ExecutionPolicy P, typename G, typename R>
    [[nodiscard]] std::expected<void, WeightError>
    resampleTo(P && policy, G & rng, Index newSize, R const & resampler)
    {
        constexpr bool Composed = internal::isComposedResampler<R>;
        constexpr bool Regularizes = internal::isRegularized<R>;
        constexpr int Form = ChildForm<R, G>;
        static_assert(std::floating_point<Scalar>, "sampling requires a standard floating-point scalar");
        if constexpr (Composed)
        {
            static_assert(
                !R::HasChild || Form != 0,
                "a resampler's function per child is called as f(parent, child), f(parent, child, rng), "
                "f(parent, rank, count, child), or f(parent, rank, count, child, rng), with batches of parents and "
                "children given batched()"
            );
            static_assert(
                !(Form == 3 || Form == 5) || internal::isSequential<P>,
                "a function per child that draws takes the generator in the children's order: resample under "
                "Sequential (drawing under another policy waits for a stream of draws per child, #74)"
            );
            static_assert(
                !R::ChildWritesKernels || !HasSharedKernel,
                "writesKernels() writes a kernel per particle, which a set with a shared kernel has not: give the set "
                "DiagonalKernels or FullKernels"
            );
        }
        touchShape();
        auto const total = logTotalWeight(policy);
        if (!total)
        {
            return std::unexpected{total.error()};
        }
        // The regularized resampler draws from the kernel of the set it resamples, before the draw
        // (Arulampalam et al. 2002, Algorithm 6). The weights are valid, so the bandwidth is found.
        using SharedRoot = std::conditional_t<Regularizes && HasSharedKernel, MatrixType, std::monostate>;
        SharedRoot sharedRoot{};
        if constexpr (Regularizes && HasSharedKernel)
        {
            sharedRoot = internal::defaultRoot(*(kdeBandwidth(policy)));
        }

        Index const count = size();
        m_weightScratch.resize(std::size_t(count));
        auto linearWeights = Eigen::Map<WeightArrayType>{m_weightScratch.data(), count};
        internal::forEachChunk(policy, count, [&](Index begin, Index length) {
            linearWeights.segment(begin, length) = (logWeights().segment(begin, length) - *total).exp();
        });
        auto const weights = std::span<Scalar const>{m_weightScratch};
        Index children = newSize;
        if constexpr (ByOffspring<R>)
        {
            children = layOffspring(policy, rng, weights, resampler.parents());
        }
        else
        {
            assertCapacity(newSize);
            m_ancestors.resize(std::size_t(newSize));
            auto const & ancestorResampler = ancestorResamplerOf(resampler);
            using A = std::remove_cvref_t<decltype(ancestorResampler)>;
            static_assert(
                Resampler<A, Scalar, G>,
                "a resampler's parents are chosen by a resampler called as r(weights, ancestors, rng), such as "
                "resamplers::systematic(), or by offspring()"
            );
            auto const ancestors = std::span<Index>{m_ancestors};
            if constexpr (ResamplerUnder<A, P, Scalar, G> && !internal::isSequential<P>)
            {
                ancestorResampler(policy, weights, ancestors, rng);
            }
            else if constexpr (ResamplerWithScratch<A, Scalar, G>)
            {
                m_resamplerScratch.resize(std::size_t(count + newSize));
                ancestorResampler(weights, ancestors, rng, std::span<Scalar>{m_resamplerScratch});
            }
            else
            {
                ancestorResampler(weights, ancestors, rng);
            }
            // A child reads its rank among its siblings, which are then adjacent.
            if constexpr (Form >= 4)
            {
                if (!std::is_sorted(m_ancestors.begin(), m_ancestors.end()))
                {
                    std::sort(m_ancestors.begin(), m_ancestors.end());
                }
            }
        }

        auto const ancestors = std::span<Index const>{m_ancestors.data(), std::size_t(children)};
        m_stateScratch.resize(std::size_t(m_rows * children));
        internal::gather(
            policy,
            ancestors,
            states(),
            SampleSetMap<Space_, Scalar_>{m_stateScratch.data(), m_rows, children}
        );
        gatherKernels(policy, children);
        // The linear weights are read no more, so their storage takes the children's log-weights.
        m_weightScratch.resize(std::size_t(children));
        internal::fill(policy, std::span<Scalar>{m_weightScratch}, -Eigen::numext::log(Scalar(children)));
        if constexpr (Regularizes)
        {
            moveByKernels(policy, rng, children, sharedRoot);
        }
        else if constexpr (Composed)
        {
            if constexpr (R::HasChild)
            {
                writeChildren<Form>(policy, rng, *total, children, resampler);
            }
        }
        m_states.swap(m_stateScratch);
        m_logWeights.swap(m_weightScratch);
        swapKernels();
        m_logTotalWeight.reset();
        if constexpr (!Composed)
        {
            m_logTotalWeight = Scalar(0);
        }
        else if constexpr (!R::ChildWritesWeights)
        {
            m_logTotalWeight = Scalar(0);
        }
        m_bandwidth.reset();
        ++m_resampleCount;
        return {};
    }

    /** Writes each particle's number of children by \a offspring's function, from the normalized linear weights
     * \a weights and, where it draws, \a rng, and lays the children out by a scan of the counts, each parent's
     * adjacent and in the parents' order, into the ancestors.
     *
     * \returns the number of children
     */
    template <typename P, typename G, typename O>
    [[nodiscard]] Index
    layOffspring(P const & policy, G & rng, std::span<Scalar const> weights, O const & offspring)
    {
        Index const count = size();
        m_counts.resize(std::size_t(count));
        auto const counts = std::span<Index>{m_counts};
        auto const & g = offspring.function;
        StatesType const parents = states();
        if constexpr (O::FunctionReadsStates)
        {
            if constexpr (requires { g(parents, weights, counts, rng); })
            {
                g(parents, weights, counts, rng);
            }
            else if constexpr (requires { g(parents, weights, counts); })
            {
                g(parents, weights, counts);
            }
            else
            {
                static_assert(
                    internal::alwaysFalse<O>,
                    "offspring() given readsStates() takes g(states, weights, counts) or g(states, weights, counts, "
                    "rng)"
                );
            }
        }
        else
        {
            if constexpr (requires { g(weights, counts, rng); })
            {
                g(weights, counts, rng);
            }
            else if constexpr (requires { g(weights, counts); })
            {
                g(weights, counts);
            }
            else
            {
                static_assert(
                    internal::alwaysFalse<O>,
                    "offspring() takes g(weights, counts) or g(weights, counts, rng), or with readsStates() the "
                    "states first"
                );
            }
        }
        // Each count becomes the end of its parent's children.
        internal::cumulativeSum(policy, std::span<Index const>{m_counts}, counts);
        Index const children = count == 0 ? Index{0} : m_counts.back();
        EMRYS_FILTER_ASSERT(children > 0 && "the offspring counts sum to at least one");
        assertCapacity(children);
        m_ancestors.resize(std::size_t(children));
        internal::forEachIndex(policy, count, [&](Index i) {
            Index const begin = i == 0 ? Index{0} : m_counts[std::size_t(i - 1)];
            Index const end = m_counts[std::size_t(i)];
            EMRYS_FILTER_ASSERT(end >= begin && "an offspring count is at least zero");
            std::fill_n(m_ancestors.begin() + begin, end - begin, i);
        });
        return children;
    }

    /** Moves each of the \a children gathered in the scratch by a draw from its parent's kernel: of covariance
     * \a sharedRoot's square in a set with a shared kernel, and its own otherwise. The normals are drawn first, in
     * the children's order, and the moves are a for-each under \a policy.
     */
    template <typename P, typename G, typename SharedRoot>
    void
    moveByKernels(P const & policy, G & rng, Index children, SharedRoot const & sharedRoot)
    {
        static_assert(std::floating_point<Scalar>, "sampling requires a standard floating-point scalar");
        Index const d = differenceDimension();
        m_resamplerScratch.resize(std::size_t(d * children));
        using Normals = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
        auto normals = Eigen::Map<Normals>{m_resamplerScratch.data(), d, children};
        internal::fillStandardNormal(normals, rng);
        auto moved = SampleSetMap<Space_, Scalar_>{m_stateScratch.data(), m_rows, children};
        internal::forEachIndex(policy, children, [&](Index j) {
            DifferenceVectorType step = [&] {
                if constexpr (HasSharedKernel)
                {
                    return DifferenceVectorType{internal::multiply(sharedRoot, normals.col(j))};
                }
                else if constexpr (HasDiagonalKernels)
                {
                    auto const variances = scratchKernel(j);
                    return DifferenceVectorType{
                        (variances.array().max(Scalar(0)).sqrt() * normals.col(j).array()).matrix()
                    };
                }
                else
                {
                    return DifferenceVectorType{
                        internal::multiply(internal::defaultRoot(scratchKernel(j)), normals.col(j))
                    };
                }
            }();
            VectorType const value = Emrys::plus(m_space, moved.col(j), step);
            moved.col(j) = value;
            normalizeValues(m_space, moved.col(j));
        });
    }

    /** Writes each of the \a children gathered in the scratch by \a resampler's function per child, of form
     * \a Form (ChildForm), its parent read from the set, whose log total weight is \a logTotal: one at a time
     * under \a policy, or in batches given batched().
     */
    template <int Form, typename P, typename G, typename R>
    void
    writeChildren(P const & policy, G & rng, Scalar logTotal, Index children, R const & resampler)
    {
        constexpr bool W = R::ChildWritesWeights;
        constexpr bool K = R::ChildWritesKernels;
        auto const & f = resampler.child();
        auto const ancestors = std::span<Index const>{m_ancestors.data(), std::size_t(children)};
        // A child's first sibling and its parent's number of children, from the sorted ancestors.
        auto const siblings = [&](Index j) {
            Index const parent = ancestors[std::size_t(j)];
            auto const first = std::lower_bound(ancestors.begin(), ancestors.end(), parent);
            auto const last = std::upper_bound(first, ancestors.end(), parent);
            return std::pair<Index, Index>{Index(first - ancestors.begin()), Index(last - first)};
        };
        Scalar * const kernels = HasSharedKernel ? nullptr : m_kernelScratch.data();
        if constexpr (R::ChildIsBatched)
        {
            Index const size = resampler.batchSize();
            Index const columns = internal::batchColumns<P>(children, size);
            Index const k = kernelSize();
            m_batch.resize(std::size_t((m_rows + 1 + k) * columns));
            m_rankScratch.resize(std::size_t(Form >= 4 ? 2 * columns : 0));
            internal::forEachBatch(policy, children, size, [&](Index begin, Index length, Index slot) {
                auto parentValues = SampleSetMap<Space_, Scalar_>{m_batch.data() + m_rows * slot, m_rows, length};
                Scalar * const parentLogWeights = m_batch.data() + m_rows * columns + slot;
                Scalar * const parentKernels = m_batch.data() + (m_rows + 1) * columns + k * slot;
                for (Index j = 0; j < length; ++j)
                {
                    Index const parent = ancestors[std::size_t(begin + j)];
                    parentValues.col(j) = states().col(parent);
                    parentLogWeights[j] = m_logWeights[std::size_t(parent)] - logTotal;
                    if constexpr (!HasSharedKernel)
                    {
                        std::copy_n(m_kernels.data() + k * parent, k, parentKernels + k * j);
                    }
                }
                auto const parents = ParentBatch<ParticleSet>{
                    ConstSampleSetMap<Space_, Scalar_>{parentValues.data(), m_rows, length},
                    parentLogWeights,
                    parentKernels,
                    differenceDimension()
                };
                auto batch = ChildBatch<ParticleSet, W, K>{
                    SampleSetMap<Space_, Scalar_>{m_stateScratch.data() + m_rows * begin, m_rows, length},
                    m_weightScratch.data() + begin,
                    HasSharedKernel ? nullptr : kernels + k * begin,
                    differenceDimension()
                };
                if constexpr (Form >= 4)
                {
                    Index * const ranks = m_rankScratch.data() + slot;
                    Index * const counts = m_rankScratch.data() + columns + slot;
                    for (Index j = 0; j < length; ++j)
                    {
                        auto const [first, n] = siblings(begin + j);
                        ranks[j] = begin + j - first;
                        counts[j] = n;
                    }
                    auto const rankSpan = std::span<Index const>{ranks, std::size_t(length)};
                    auto const countSpan = std::span<Index const>{counts, std::size_t(length)};
                    if constexpr (Form == 4)
                    {
                        f(parents, rankSpan, countSpan, batch);
                    }
                    else
                    {
                        f(parents, rankSpan, countSpan, batch, rng);
                    }
                }
                else if constexpr (Form == 2)
                {
                    f(parents, batch);
                }
                else
                {
                    f(parents, batch, rng);
                }
                auto written = SampleSetMap<Space_, Scalar_>{m_stateScratch.data() + m_rows * begin, m_rows, length};
                normalizeValues(m_space, written);
            });
        }
        else
        {
            auto written = SampleSetMap<Space_, Scalar_>{m_stateScratch.data(), m_rows, children};
            Index const k = kernelSize();
            internal::forEachIndex(policy, children, [&](Index j) {
                auto const parent = ParentParticle<ParticleSet>{*this, ancestors[std::size_t(j)], logTotal};
                auto child = ChildParticle<ParticleSet, W, K>{
                    written,
                    j,
                    m_weightScratch.data() + j,
                    HasSharedKernel ? nullptr : kernels + k * j,
                    differenceDimension()
                };
                if constexpr (Form == 2)
                {
                    f(parent, child);
                }
                else if constexpr (Form == 3)
                {
                    f(parent, child, rng);
                }
                else
                {
                    auto const [first, n] = siblings(j);
                    if constexpr (Form == 4)
                    {
                        f(parent, j - first, n, child);
                    }
                    else
                    {
                        f(parent, j - first, n, child, rng);
                    }
                }
                normalizeValues(m_space, written.col(j));
            });
        }
    }

    /** \returns the number of scalars of one particle's kernel: its variances or its covariance, or none for a
     * shared kernel
     */
    [[nodiscard]] Index
    kernelSize() const
    {
        if constexpr (HasSharedKernel)
        {
            return 0;
        }
        else if constexpr (HasDiagonalKernels)
        {
            return differenceDimension();
        }
        else
        {
            return differenceDimension() * differenceDimension();
        }
    }

    /** \returns the kernels as a matrix with a particle's variances per column, with DiagonalKernels */
    [[nodiscard]] auto
    kernelColumns()
        requires HasDiagonalKernels
    {
        using Columns = Eigen::Matrix<Scalar, DifferenceDimensionAtCompileTime, Eigen::Dynamic>;
        return Eigen::Map<Columns>{m_kernels.data(), differenceDimension(), size()};
    }

    /** \returns the kernel \a i of the scratch the children are gathered into */
    [[nodiscard]] KernelMapType
    scratchKernel(Index i)
        requires(!HasSharedKernel)
    {
        Index const d = differenceDimension();
        if constexpr (HasDiagonalKernels)
        {
            return KernelMapType{m_kernelScratch.data() + kernelSize() * i, d};
        }
        else
        {
            return KernelMapType{m_kernelScratch.data() + kernelSize() * i, d, d};
        }
    }

    /** \returns \a kernel as this set's kernel type: a vector of variances or a diagonal matrix's diagonal, with
     * DiagonalKernels, or a covariance mirrored from its lower triangle or a diagonal matrix, with FullKernels
     */
    template <typename Kernel>
    [[nodiscard]] KernelType
    kernelOf(Kernel const & kernel) const
    {
        Index const d = differenceDimension();
        constexpr bool GivenDiagonal = std::is_base_of_v<Eigen::DiagonalBase<Kernel>, Kernel>;
        if constexpr (HasDiagonalKernels)
        {
            if constexpr (GivenDiagonal)
            {
                EMRYS_FILTER_ASSERT(kernel.rows() == d && "a kernel has a row per difference");
                return KernelType{kernel.diagonal()};
            }
            else
            {
                EMRYS_FILTER_ASSERT(
                    kernel.cols() == 1 && kernel.rows() == d
                    && "a diagonal kernel is given as its variances, one per difference, or as a diagonal matrix"
                );
                return KernelType{kernel};
            }
        }
        else
        {
            KernelType full = KernelType::Zero(d, d);
            if constexpr (GivenDiagonal)
            {
                EMRYS_FILTER_ASSERT(kernel.rows() == d && "a kernel has a row per difference");
                full.diagonal() = kernel.diagonal();
            }
            else
            {
                EMRYS_FILTER_ASSERT(kernel.rows() == d && kernel.cols() == d && "a kernel has a row per difference");
                full.template triangularView<Eigen::Lower>() = kernel.template triangularView<Eigen::Lower>();
                full.template triangularView<Eigen::StrictlyUpper>() =
                    kernel.template triangularView<Eigen::StrictlyLower>().transpose();
            }
            return full;
        }
    }

    /** Writes \a kernel as particle \a i's, as setKernel() takes it, without touching the stamp. */
    template <typename Kernel>
    void
    writeKernel(Index i, Kernel const & kernel)
    {
        static_assert(!HasSharedKernel);
        KernelType const value = kernelOf(kernel);
        std::copy_n(value.data(), kernelSize(), m_kernels.data() + kernelSize() * i);
    }

    /** Sets every particle's kernel to zero, a point mass, for the space's current size. */
    void
    zeroKernels()
    {
        if constexpr (!HasSharedKernel)
        {
            m_kernels.assign(std::size_t(kernelSize() * size()), Scalar(0));
        }
    }

    /** Copies particle \a from's kernel to particle \a to's. */
    void
    moveKernel([[maybe_unused]] Index from, [[maybe_unused]] Index to)
    {
        if constexpr (!HasSharedKernel)
        {
            Index const k = kernelSize();
            std::copy_n(m_kernels.data() + k * from, k, m_kernels.data() + k * to);
        }
    }

    /** Gathers the kernels of the first \a children ancestors into the kernel scratch, under \a policy. */
    template <typename P>
    void
    gatherKernels([[maybe_unused]] P const & policy, [[maybe_unused]] Index children)
    {
        if constexpr (!HasSharedKernel)
        {
            Index const k = kernelSize();
            m_kernelScratch.resize(std::size_t(k * children));
            internal::forEachIndex(policy, children, [&](Index j) {
                std::copy_n(m_kernels.data() + k * m_ancestors[std::size_t(j)], k, m_kernelScratch.data() + k * j);
            });
        }
    }

    /** Swaps the kernel scratch in, after gatherKernels(). */
    void
    swapKernels()
    {
        if constexpr (!HasSharedKernel)
        {
            m_kernels.swap(m_kernelScratch);
        }
    }

    /** Rebuilds every kernel for the current difference dimension from kernels of \a oldDimension differences,
     * difference \c k of the new taking \a oldIndex(k) of the old, or zero where that is negative.
     */
    template <typename OldIndex>
    void
    resizeKernels(Index oldDimension, OldIndex const & oldIndex)
    {
        Index const d = differenceDimension();
        Index const oldSize = HasDiagonalKernels ? oldDimension : oldDimension * oldDimension;
        m_kernelScratch.assign(std::size_t(kernelSize() * size()), Scalar(0));
        for (Index i = 0; i < size(); ++i)
        {
            Scalar const * const from = m_kernels.data() + oldSize * i;
            Scalar * const to = m_kernelScratch.data() + kernelSize() * i;
            for (Index c = 0; c < (HasDiagonalKernels ? 1 : d); ++c)
            {
                Index const oldC = HasDiagonalKernels ? 0 : oldIndex(c);
                if (oldC < 0)
                {
                    continue;
                }
                for (Index r = 0; r < d; ++r)
                {
                    Index const oldR = oldIndex(r);
                    if (oldR >= 0)
                    {
                        to[r + d * c] = from[oldR + oldDimension * oldC];
                    }
                }
            }
        }
        m_kernels.swap(m_kernelScratch);
    }

    /** The body of removeIf(), returning the removed weight if \a ReturnRemovedWeight. */
    template <bool ReturnRemovedWeight, ExecutionPolicy P, typename Pred>
    RemovalResult<ReturnRemovedWeight>
    removeParticlesIf(P && policy, Pred pred)
    {
        touchShape();
        [[maybe_unused]] Scalar logTotal = 0;
        if constexpr (ReturnRemovedWeight)
        {
            auto const total = logTotalWeight(policy);
            if (!total)
            {
                return std::unexpected{total.error()};
            }
            logTotal = *total;
        }
        auto const guard = internal::CallbackGuard{m_stamp};
        auto const checked = [&](Scalar logWeight, ConstStateType const & state) {
            bool const remove = static_cast<bool>(std::invoke(pred, logWeight, state));
            guard.check();
            return remove;
        };
        [[maybe_unused]] Scalar removed = 0;
        if constexpr (internal::isSequential<P>)
        {
            removed = compact([&](Index i) {
                return checked(m_logWeights[std::size_t(i)], state(i));
            });
        }
        else
        {
            removed = compact(policy, checked, ReturnRemovedWeight);
        }
        if constexpr (ReturnRemovedWeight)
        {
            return removed - logTotal;
        }
    }

    /** The body of pruneBelow(), pruneTail(), and pruneToSize(): removes the particles that
     * \a rule's cut removes, ordering their weights in the scratch where it needs to, calls
     * \a onKept with the position of each particle kept, in order, and normalizes the rest.
     *
     * \returns the log of the removed fraction of the total weight, or the WeightError of
     *          logTotalWeight() with nothing changed
     */
    template <typename Rule, typename OnKept>
    [[nodiscard]] std::expected<Scalar, WeightError>
    pruneParticles(Rule const & rule, OnKept const & onKept)
    {
        auto const total = logTotalWeight();
        if (!total)
        {
            return std::unexpected{total.error()};
        }
        touchShape();
        auto cut = rule(
            size(),
            [&](Index i) {
                return m_logWeights[std::size_t(i)];
            },
            *total,
            m_weightScratch
        );
        Scalar const removed = compact([&](Index i) {
            bool const remove = cut.removes(m_logWeights[std::size_t(i)]);
            if (!remove)
            {
                onKept(i);
            }
            return remove;
        });
        // The kept particles include one of positive weight, so their total is finite.
        static_cast<void>(normalize());
        return removed - *total;
    }

    /** The loop of forEach() and reweight(): calls \a visit with each particle's MutableParticle
     * and its index, under \a policy, checking after each that the callback left the set alone.
     */
    template <ExecutionPolicy P, typename Visit>
    void
    visitParticles(P && policy, Visit const & visit)
    {
        touchWeights();
        auto const guard = internal::CallbackGuard{m_stamp};
        internal::forEachIndex(std::forward<P>(policy), size(), [&](Index i) {
            auto particle = MutableParticle{*this, i};
            visit(particle, i);
            guard.check();
        });
    }

    /** Records a change of the weights, which the recorded log total weight no longer describes. */
    void
    touchWeights()
    {
        m_stamp.touchValues();
        m_logTotalWeight.reset();
    }

    /** Records a change of size or structure, which changes the weights too. */
    void
    touchShape()
    {
        m_stamp.touchShape();
        m_logTotalWeight.reset();
    }

    using StateAllocator = internal::ReBound<Allocator_, Scalar>;  ///< allocates states, weights, and scratch
    using IndexAllocator = internal::ReBound<Allocator_, Index>;   ///< allocates the ancestors

    /** A programmer error if \a count particles would exceed the capacity, when there is one. */
    void
    assertCapacity([[maybe_unused]] Index count) const
    {
        EMRYS_FILTER_ASSERT(
            (!m_capacity || count <= *m_capacity) && "the set would hold more particles than its capacity"
        );
    }

    /** \returns the states as a writable map over the storage */
    [[nodiscard]] SampleSetMap<Space_, Scalar_>
    statesMap()
    {
        return {m_states.data(), m_rows, size()};
    }

    /** \returns the log-weights as a writable map over the storage */
    [[nodiscard]] Eigen::Map<WeightArrayType>
    logWeightsMap()
    {
        return {m_logWeights.data(), size()};
    }

    /** Makes room for \a count particles of the current dimension. */
    void
    setCount(Index count)
    {
        assertCapacity(count);
        m_states.resize(std::size_t(m_rows * count));
        m_logWeights.resize(std::size_t(count));
        if constexpr (!HasSharedKernel)
        {
            m_kernels.resize(std::size_t(kernelSize() * count));
        }
    }

    /** Reserves the capacity, if any, for states of \a rows coordinates, or of the space's
     * largest size if it is bounded.
     */
    void
    reserveRows(Index rows)
    {
        if (!m_capacity)
        {
            return;
        }
        Index const bound = maxValueDimensionAtCompileTime<Space_> == Eigen::Dynamic
                              ? rows
                              : Index(maxValueDimensionAtCompileTime<Space_>);
        auto const count = std::size_t(*m_capacity);
        m_states.reserve(std::size_t(bound) * count);
        m_stateScratch.reserve(std::size_t(bound) * count);
        m_logWeights.reserve(count);
        m_weightScratch.reserve(count);
        m_resamplerScratch.reserve(2 * count);
        m_ancestors.reserve(count);
        m_counts.reserve(count);
        if constexpr (!HasSharedKernel)
        {
            Index const differences = maxValueDimensionAtCompileTime<DifferenceSpace<Space_>> == Eigen::Dynamic
                                        ? differenceDimension()
                                        : Index(maxValueDimensionAtCompileTime<DifferenceSpace<Space_>>);
            Index const k = HasDiagonalKernels ? differences : differences * differences;
            m_kernels.reserve(std::size_t(k) * count);
            m_kernelScratch.reserve(std::size_t(k) * count);
        }
    }

    /** Replaces the particles with \a draws, read in order into the set's storage, with equal
     * weights summing to one, clearing the bandwidth if their dimension changes; a kernel per
     * particle is zero.
     */
    template <typename R>
    void
    assignDraws(R & draws)
    {
        assignBy(draws.valueDimension(), draws.size(), [&](auto && states) {
            Index j = 0;
            for (auto const & draw : draws)
            {
                states.col(j) = draw;
                ++j;
            }
        });
    }

    /** Replaces the particles with \a count of \a rows coordinates, equally weighted, whose values
     * \a write(states) writes into the set's storage, as assignDraws() replaces them.
     */
    template <typename Write>
    void
    assignBy(Index rows, Index count, Write const & write)
    {
        touchShape();
        if (rows != m_rows)
        {
            m_bandwidth.reset();
        }
        m_rows = rows;
        reserveRows(m_rows);
        setCount(count);
        write(statesMap());
        logWeightsMap().setConstant(-Eigen::numext::log(Scalar(size())));
        fitSpace();
        zeroKernels();
    }

    /** Replaces the states with the columns of \a states, clearing the bandwidth if their
     * dimension changes.
     */

    template <typename StatesDerived>
    void
    copyStates(Eigen::MatrixBase<StatesDerived> const & states)
    {
        if (states.rows() != m_rows)
        {
            m_bandwidth.reset();
        }
        m_rows = states.rows();
        reserveRows(m_rows);
        setCount(states.cols());
        statesMap() = states;
    }

    /** Marks the bin of the state \a x, cut by \a binSizes, occupied in the table of kldResample(),
     * of \a slots slots, a power of two.
     *
     * \returns whether the bin was empty
     */
    template <typename X, typename BinSizes>
    bool
    occupyBin(X const & x, Eigen::MatrixBase<BinSizes> const & binSizes, Index slots)
    {
        // Each key is clamped well inside Index, so a state far out, or NaN, has a bin at the edge.
        Scalar const limit = Scalar(std::numeric_limits<Index>::max() / 4);
        Index const stride = m_rows + 1;
        std::uint64_t hash = 0;
        for (Index i = 0; i < m_rows; ++i)
        {
            hash = (hash ^ std::uint64_t(binKey(x(i), binSizes(i), limit))) * 0x9E3779B97F4A7C15ULL;
        }
        hash ^= hash >> 29;
        auto slot = Index(hash & std::uint64_t(slots - 1));
        while (true)
        {
            Index * const entry = m_binTable.data() + stride * slot;
            if (entry[0] == 0)
            {
                entry[0] = 1;
                for (Index i = 0; i < m_rows; ++i)
                {
                    entry[i + 1] = binKey(x(i), binSizes(i), limit);
                }
                return true;
            }
            bool same = true;
            for (Index i = 0; i < m_rows && same; ++i)
            {
                same = entry[i + 1] == binKey(x(i), binSizes(i), limit);
            }
            if (same)
            {
                return false;
            }
            slot = (slot + 1) & (slots - 1);
        }
    }

    /** \returns the bin of the coordinate \a value cut by \a size, \f$ \lfloor v / s \rfloor \f$,
     * clamped to \f$ [-\mathrm{limit}, \mathrm{limit}] \f$, with NaN at \f$ -\mathrm{limit} \f$
     */
    [[nodiscard]] static Index
    binKey(Scalar value, Scalar size, Scalar limit)
    {
        Scalar const bin = std::floor(value / size);
        if (!(bin > -limit))
        {
            return Index(-limit);
        }
        return bin < limit ? Index(bin) : Index(limit);
    }

    /** Copies \a other's particles, weights, space, and bandwidth into this set's storage, and
     * clears the resample record.
     */
    void
    copyFrom(ParticleSet const & other)
    {
        m_rows = other.m_rows;
        m_space = other.m_space;
        m_bandwidth = other.m_bandwidth;
        setCount(other.size());
        m_states.assign(other.m_states.begin(), other.m_states.end());
        m_logWeights.assign(other.m_logWeights.begin(), other.m_logWeights.end());
        m_kernels.assign(other.m_kernels.begin(), other.m_kernels.end());
        m_logTotalWeight = other.m_logTotalWeight;
        m_ancestors.clear();
        m_resampleCount = 0;
    }

    /** Takes \a other's storage, scratch, and capacity. */
    void
    takeStorage(ParticleSet & other)
    {
        m_rows = other.m_rows;
        m_states = std::move(other.m_states);
        m_logWeights = std::move(other.m_logWeights);
        m_kernels = std::move(other.m_kernels);
        m_logTotalWeight = other.m_logTotalWeight;
        m_space = std::move(other.m_space);
        m_bandwidth = std::move(other.m_bandwidth);
        m_capacity = other.m_capacity;
        m_stateScratch = std::move(other.m_stateScratch);
        m_weightScratch = std::move(other.m_weightScratch);
        m_kernelScratch = std::move(other.m_kernelScratch);
        m_resamplerScratch = std::move(other.m_resamplerScratch);
        m_ancestors = std::move(other.m_ancestors);
        m_counts = std::move(other.m_counts);
        m_batch = std::move(other.m_batch);
        m_rankScratch = std::move(other.m_rankScratch);
        m_binTable = std::move(other.m_binTable);
        m_resampleCount = other.m_resampleCount;
    }

    /** \returns the KernelDensity over this set with \a bandwidth, or its GaussianError as a
     * NumericError
     */
    template <MatrixExpression Bandwidth>
    [[nodiscard]] std::expected<DensityType, NumericError>
    kernelDensity(Scalar logTotalWeight, Bandwidth && bandwidth) const
    {
        auto kde = DensityType::create(*this, logTotalWeight, std::forward<Bandwidth>(bandwidth));
        if (!kde)
        {
            return std::unexpected{kde.error()};
        }
        return std::move(*kde);
    }

    /** A programmer error unless \a i is a particle's index. */
    void
    assertIndex([[maybe_unused]] Index i) const
    {
        Eigen::Index const count = size();
        EMRYS_FILTER_ASSERT(i >= 0 && i < count && "particle index out of range");
        [[assume(i >= 0 && i < count)]];
    }

    /** Resizes a space with one resizable block to the states, checks that the sizes match, and
     * normalizes the states.
     */
    void
    fitSpace()
    {
        internal::fitValueDimension(m_space, valueDimension());
        normalizeValues(m_space, statesMap());
    }

    /** Removes particles whose index satisfies \a removeAtIndex, keeping the rest in order.
     *
     * \returns the log of the sum of the removed weights
     */
    template <typename RemoveAtIndex>
    Scalar
    compact(RemoveAtIndex removeAtIndex)
    {
        auto removed = LogSumExp<Scalar>{};
        Index out = 0;
        for (Index i = 0; i < size(); ++i)
        {
            if (removeAtIndex(i))
            {
                removed.add(m_logWeights[std::size_t(i)]);
                continue;
            }
            if (out != i)
            {
                statesMap().col(out) = states().col(i);
                m_logWeights[std::size_t(out)] = m_logWeights[std::size_t(i)];
                moveKernel(i, out);
            }
            ++out;
        }
        setCount(out);
        return removed.value();
    }

    /** compact() under a parallel \a policy, removing the particles for which
     * \a pred(logWeight, state) holds: \a pred runs as a for-each into flags, the kept particles
     * are copied in order into the scratch, which is swapped in, and the removed weight is a
     * reduction, taken only if \a sumRemoved.
     *
     * \returns the log of the sum of the removed weights, or -inf if not \a sumRemoved
     */
    template <ExecutionPolicy P, typename Pred>
    Scalar
    compact(P && policy, Pred const & pred, bool sumRemoved)
    {
        Index const count = size();
        auto remove = internal::scratchVector<char>(policy, static_cast<std::size_t>(count));
        internal::forEachIndex(policy, count, [&](Index i) {
            remove[std::size_t(i)] = static_cast<bool>(std::invoke(pred, m_logWeights[std::size_t(i)], state(i)));
        });
        Scalar const removed = sumRemoved ? logSumExp<Scalar>(
                                                policy,
                                                count,
                                                [&](Index i) {
                                                    return remove[std::size_t(i)]
                                                             ? m_logWeights[std::size_t(i)]
                                                             : -Eigen::NumTraits<Scalar>::infinity();
                                                }
                                            )
                                          : -Eigen::NumTraits<Scalar>::infinity();
        m_stateScratch.resize(m_states.size());
        m_weightScratch.resize(m_logWeights.size());
        m_kernelScratch.resize(m_kernels.size());
        auto kept = SampleSetMap<Space_, Scalar_>{m_stateScratch.data(), m_rows, count};
        Index const k = kernelSize();
        Index const keptCount = internal::copyIfIndex(
            std::forward<P>(policy),
            count,
            [&](Index i) {
                return remove[std::size_t(i)] == 0;
            },
            [&](Index i, Index j) {
                kept.col(j) = states().col(i);
                m_weightScratch[std::size_t(j)] = m_logWeights[std::size_t(i)];
                if constexpr (!HasSharedKernel)
                {
                    std::copy_n(m_kernels.data() + k * i, k, m_kernelScratch.data() + k * j);
                }
            }
        );
        m_states.swap(m_stateScratch);
        m_logWeights.swap(m_weightScratch);
        m_kernels.swap(m_kernelScratch);
        setCount(keptCount);
        return removed;
    }

    Index m_rows = valueDimensionAtCompileTime<Space_> == Eigen::Dynamic
                     ? 0
                     : valueDimensionAtCompileTime<Space_>;  ///< coordinates per state
    internal::Buffer<Scalar, Allocator_> m_states;           ///< valueDimension() by size(), column-major
    internal::Buffer<Scalar, Allocator_> m_logWeights;       ///< one per particle
    internal::Buffer<Scalar, Allocator_> m_kernels;          ///< kernelSize() per particle, with a kernel per particle
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Space_ m_space;           ///< the states' space, kept in step with m_rows
    std::optional<MatrixType> m_bandwidth;                   ///< the stored kernel bandwidth, if any
    std::optional<Index> m_capacity;                         ///< the most particles allowed, if set

    // Scratch, kept between calls so that steady-size resampling and resizing don't allocate.
    internal::Buffer<Scalar, Allocator_> m_stateScratch;  ///< states being rebuilt, swapped in when done

    internal::Buffer<Scalar, Allocator_> m_weightScratch;     ///< linear weights for the resampler
    internal::Buffer<Scalar, Allocator_> m_kernelScratch;     ///< kernels being rebuilt, swapped in when done
    internal::Buffer<Scalar, Allocator_> m_resamplerScratch;  ///< scratch for a resampler that takes it, and normals
    internal::Buffer<Index, Allocator_> m_ancestors;          ///< the last resample's ancestors
    internal::Buffer<Index, Allocator_> m_counts;             ///< offspring counts, then their ends
    internal::Buffer<Scalar, Allocator_> m_batch;             ///< the parents of a batched function per child
    internal::Buffer<Index, Allocator_> m_rankScratch;        ///< ranks and counts of a batched function per child
    internal::Buffer<Index, Allocator_> m_binTable;           ///< kldResample()'s occupied bins, made by its first call
    Index m_resampleCount = 0;                                ///< successful resample() calls
    std::optional<Scalar> m_logTotalWeight;                   ///< the log total weight, where known without a pass
    internal::Stamp m_stamp;                                  ///< what views check [view-stamp]
};

/// \cond DEDUCTION_GUIDES
template <typename R>
    requires internal::ValueDraws<R>
ParticleSet(R &&)
    -> ParticleSet<typename std::remove_cvref_t<R>::SpaceType, SharedKernel, typename std::remove_cvref_t<R>::Scalar>;

template <typename R, typename Allocator>
    requires internal::ValueDraws<R>
ParticleSet(R &&, Allocator) -> ParticleSet<
    typename std::remove_cvref_t<R>::SpaceType,
    SharedKernel,
    typename std::remove_cvref_t<R>::Scalar,
    Allocator>;

/// \endcond


namespace internal
{

/** The members of a resampler's views of its parents and children that the free functions on them reach. */
struct ResampleViewAccess
{
    /** \returns the value of the view \a v, of one particle */
    template <typename V>
    [[nodiscard]] static decltype(auto)
    value(V & v)
    {
        return v.value();
    }

    /** \returns the log-weight of the view \a v, of one particle */
    template <typename V>
    [[nodiscard]] static decltype(auto)
    logWeight(V & v)
    {
        return v.logWeight();
    }

    /** \returns the values of the batch \a v */
    template <typename V>
    [[nodiscard]] static decltype(auto)
    values(V & v)
    {
        return v.values();
    }

    /** \returns the log-weights of the batch \a v */
    template <typename V>
    [[nodiscard]] static decltype(auto)
    logWeights(V & v)
    {
        return v.logWeights();
    }

    /** \returns the kernel of the view \a v, at \a j... */
    template <typename V, typename... J>
    [[nodiscard]] static decltype(auto)
    kernel(V & v, J... j)
    {
        return v.kernel(j...);
    }
};

}  // namespace internal

/** \ingroup Resamplers
 * \brief The parent a resampler's function per child reads (see ComposedResampler): a particle of the set before
 * the draw, read through value(), logWeight(), and, in a set with a kernel per particle, kernel().
 */
template <typename Set>
class ParentParticle
{
public:

    using Scalar = typename Set::Scalar;  ///< the scalar type

    /** Particle \a index of \a set, whose log total weight is \a logTotal; \a set outlives this. */
    ParentParticle(Set const & set, Eigen::Index index, Scalar logTotal)
        : m_set{set}
        , m_index{index}
        , m_logTotal{logTotal}
    {}

    /** \returns the parent's index in the set before the draw */
    [[nodiscard]] Eigen::Index
    index() const
    {
        return m_index;
    }

private:

    friend struct internal::ResampleViewAccess;

    /** \returns the parent's value */
    [[nodiscard]] auto
    value() const
    {
        return m_set.state(m_index);
    }

    /** \returns the parent's normalized log-weight */
    [[nodiscard]] Scalar
    logWeight() const
    {
        return m_set.logWeight(m_index) - m_logTotal;
    }

    /** \returns the parent's kernel */
    [[nodiscard]] auto
    kernel() const
    {
        return m_set.kernel(m_index);
    }

    Set const & m_set;     ///< the set before the draw
    Eigen::Index m_index;  ///< the parent's index
    Scalar m_logTotal;     ///< the set's log total weight
};

/** \ingroup Resamplers
 * \brief The child a resampler's function per child writes (see ComposedResampler), which starts as a copy of its
 * parent with a log-weight of \f$ -\log M \f$: its value through value(), and its log-weight through logWeight()
 * given writesWeights() and its kernel through kernel() given writesKernels().
 */
template <typename Set, bool WritesWeights, bool WritesKernels>
class ChildParticle
{
public:

    using Scalar = typename Set::Scalar;  ///< the scalar type

    /** Child \a index, of the children's states \a states, with its log-weight at \a logWeight and its kernel at
     * \a kernel, null with a shared kernel, of \a differences differences; all outlive this.
     */
    ChildParticle(
        SampleSetMap<typename Set::SpaceType, Scalar> const & states,
        Eigen::Index index,
        Scalar * logWeight,
        Scalar * kernel,
        Eigen::Index differences
    )
        : m_states{states}
        , m_index{index}
        , m_logWeight{logWeight}
        , m_kernel{kernel}
        , m_differences{differences}
    {}

    /** \returns the child's index among the children */
    [[nodiscard]] Eigen::Index
    index() const
    {
        return m_index;
    }

private:

    friend struct internal::ResampleViewAccess;

    /** \returns the child's value, writable */
    [[nodiscard]] auto
    value()
    {
        return m_states.col(m_index);
    }

    /** \returns the child's log-weight, writable */
    [[nodiscard]] Scalar &
    logWeight()
    {
        return *m_logWeight;
    }

    /** \returns the child's kernel, writable */
    [[nodiscard]] auto
    kernel()
    {
        if constexpr (Set::HasDiagonalKernels)
        {
            return typename Set::KernelMapType{m_kernel, m_differences};
        }
        else
        {
            return typename Set::KernelMapType{m_kernel, m_differences, m_differences};
        }
    }

    SampleSetMap<typename Set::SpaceType, Scalar> m_states;  ///< the children's states
    Eigen::Index m_index;                                    ///< the child's index
    Scalar * m_logWeight;                                    ///< the child's log-weight
    Scalar * m_kernel;                                       ///< the child's kernel, or null
    Eigen::Index m_differences;                              ///< the differences of a kernel
};

/** \ingroup Resamplers
 * \brief The parents of a batch of children a batched function per child reads (see ComposedResampler): column
 * \c j is child \c j's parent, read through values(), logWeights(), and, in a set with a kernel per particle,
 * kernel(parents, j).
 */
template <typename Set>
class ParentBatch
{
public:

    using Scalar = typename Set::Scalar;  ///< the scalar type

    /** The parents with values \a values, normalized log-weights at \a logWeights, and kernels at \a kernels, of
     * \a differences differences; all outlive this.
     */
    ParentBatch(
        ConstSampleSetMap<typename Set::SpaceType, Scalar> const & values,
        Scalar const * logWeights,
        Scalar const * kernels,
        Eigen::Index differences
    )
        : m_values{values}
        , m_logWeights{logWeights}
        , m_kernels{kernels}
        , m_differences{differences}
    {}

    /** \returns the number of parents, one per child of the batch */
    [[nodiscard]] Eigen::Index
    size() const
    {
        return m_values.cols();
    }

private:

    friend struct internal::ResampleViewAccess;

    /** \returns the parents' values, a column each */
    [[nodiscard]] ConstSampleSetMap<typename Set::SpaceType, Scalar> const &
    values() const
    {
        return m_values;
    }

    /** \returns the parents' normalized log-weights */
    [[nodiscard]] auto
    logWeights() const
    {
        return Eigen::Map<typename Set::WeightArrayType const>{m_logWeights, size()};
    }

    /** \returns parent \a j's kernel */
    [[nodiscard]] auto
    kernel(Eigen::Index j) const
    {
        EMRYS_FILTER_ASSERT(j >= 0 && j < size() && "a batch's column out of range");
        Eigen::Index const d = m_differences;
        if constexpr (Set::HasDiagonalKernels)
        {
            return typename Set::ConstKernelType{m_kernels + d * j, d};
        }
        else
        {
            return typename Set::ConstKernelType{m_kernels + d * d * j, d, d};
        }
    }

    ConstSampleSetMap<typename Set::SpaceType, Scalar> m_values;  ///< the parents' values
    Scalar const * m_logWeights;                                  ///< their normalized log-weights
    Scalar const * m_kernels;                                     ///< their kernels, or null
    Eigen::Index m_differences;                                   ///< the differences of a kernel
};

/** \ingroup Resamplers
 * \brief A batch of children a batched function per child writes (see ComposedResampler), each starting as a
 * copy of its parent: their values through values(), and their log-weights through logWeights() given
 * writesWeights() and child \c j's kernel through kernel(children, j) given writesKernels().
 */
template <typename Set, bool WritesWeights, bool WritesKernels>
class ChildBatch
{
public:

    using Scalar = typename Set::Scalar;  ///< the scalar type

    /** The children with values \a values, log-weights at \a logWeights, and kernels at \a kernels, null with a
     * shared kernel, of \a differences differences; all outlive this.
     */
    ChildBatch(
        SampleSetMap<typename Set::SpaceType, Scalar> const & values,
        Scalar * logWeights,
        Scalar * kernels,
        Eigen::Index differences
    )
        : m_values{values}
        , m_logWeights{logWeights}
        , m_kernels{kernels}
        , m_differences{differences}
    {}

    /** \returns the number of children of the batch */
    [[nodiscard]] Eigen::Index
    size() const
    {
        return m_values.cols();
    }

private:

    friend struct internal::ResampleViewAccess;

    /** \returns the children's values, a column each, writable */
    [[nodiscard]] SampleSetMap<typename Set::SpaceType, Scalar> &
    values()
    {
        return m_values;
    }

    /** \returns the children's log-weights, writable */
    [[nodiscard]] auto
    logWeights()
    {
        return Eigen::Map<typename Set::WeightArrayType>{m_logWeights, size()};
    }

    /** \returns child \a j's kernel, writable */
    [[nodiscard]] auto
    kernel(Eigen::Index j)
    {
        EMRYS_FILTER_ASSERT(j >= 0 && j < size() && "a batch's column out of range");
        Eigen::Index const d = m_differences;
        if constexpr (Set::HasDiagonalKernels)
        {
            return typename Set::KernelMapType{m_kernels + d * j, d};
        }
        else
        {
            return typename Set::KernelMapType{m_kernels + d * d * j, d, d};
        }
    }

    SampleSetMap<typename Set::SpaceType, Scalar> m_values;  ///< the children's values
    Scalar * m_logWeights;                                   ///< their log-weights
    Scalar * m_kernels;                                      ///< their kernels, or null
    Eigen::Index m_differences;                              ///< the differences of a kernel
};

/** \ingroup Resamplers
 * \returns \a parent's value
 */
template <typename Set>
[[nodiscard]] auto
value(ParentParticle<Set> const & parent)
{
    return internal::ResampleViewAccess::value(parent);
}

/** \ingroup Resamplers
 * \returns \a parent's normalized log-weight
 */
template <typename Set>
[[nodiscard]] typename Set::Scalar
logWeight(ParentParticle<Set> const & parent)
{
    return internal::ResampleViewAccess::logWeight(parent);
}

/** \ingroup Resamplers
 * \returns \a parent's kernel, in a set with a kernel per particle (see ParticleSet::kernel())
 */
template <typename Set>
[[nodiscard]] auto
kernel(ParentParticle<Set> const & parent)
{
    static_assert(
        !Set::HasSharedKernel,
        "a set with a shared kernel has no kernel per particle: give the set DiagonalKernels or FullKernels"
    );
    return internal::ResampleViewAccess::kernel(parent);
}

/** \ingroup Resamplers
 * \returns \a child's value, writable, which the set normalizes after the function returns
 */
template <typename Set, bool W, bool K>
[[nodiscard]] auto
value(ChildParticle<Set, W, K> & child)
{
    return internal::ResampleViewAccess::value(child);
}

/** \ingroup Resamplers
 * \returns \a child's log-weight, writable, given writesWeights()
 */
template <typename Set, bool W, bool K>
[[nodiscard]] typename Set::Scalar &
logWeight(ChildParticle<Set, W, K> & child)
{
    static_assert(W, "a resampler's function per child writes logWeight(child) given writesWeights()");
    return internal::ResampleViewAccess::logWeight(child);
}

/** \ingroup Resamplers
 * \returns \a child's kernel, writable, given writesKernels(): its variances, with DiagonalKernels, or its
 * covariance, whose lower triangle is read, with FullKernels
 */
template <typename Set, bool W, bool K>
[[nodiscard]] auto
kernel(ChildParticle<Set, W, K> & child)
{
    static_assert(K, "a resampler's function per child writes kernel(child) given writesKernels()");
    return internal::ResampleViewAccess::kernel(child);
}

/** \ingroup Resamplers
 * \returns \a parents' values, a column each
 */
template <typename Set>
[[nodiscard]] decltype(auto)
values(ParentBatch<Set> const & parents)
{
    return internal::ResampleViewAccess::values(parents);
}

/** \ingroup Resamplers
 * \returns \a parents' normalized log-weights
 */
template <typename Set>
[[nodiscard]] auto
logWeights(ParentBatch<Set> const & parents)
{
    return internal::ResampleViewAccess::logWeights(parents);
}

/** \ingroup Resamplers
 * \returns parent \a j's kernel, in a set with a kernel per particle
 */
template <typename Set>
[[nodiscard]] auto
kernel(ParentBatch<Set> const & parents, Eigen::Index j)
{
    static_assert(
        !Set::HasSharedKernel,
        "a set with a shared kernel has no kernel per particle: give the set DiagonalKernels or FullKernels"
    );
    return internal::ResampleViewAccess::kernel(parents, j);
}

/** \ingroup Resamplers
 * \returns \a children's values, a column each, writable; the set normalizes them after the function returns
 */
template <typename Set, bool W, bool K>
[[nodiscard]] decltype(auto)
values(ChildBatch<Set, W, K> & children)
{
    return internal::ResampleViewAccess::values(children);
}

/** \ingroup Resamplers
 * \returns \a children's log-weights, writable, given writesWeights()
 */
template <typename Set, bool W, bool K>
[[nodiscard]] auto
logWeights(ChildBatch<Set, W, K> & children)
{
    static_assert(W, "a resampler's function per child writes logWeights(children) given writesWeights()");
    return internal::ResampleViewAccess::logWeights(children);
}

/** \ingroup Resamplers
 * \returns child \a j's kernel, writable, given writesKernels()
 */
template <typename Set, bool W, bool K>
[[nodiscard]] auto
kernel(ChildBatch<Set, W, K> & children, Eigen::Index j)
{
    static_assert(K, "a resampler's function per child writes kernel(children, j) given writesKernels()");
    return internal::ResampleViewAccess::kernel(children, j);
}

/** \ingroup Distributions
 * \brief Read-only view of a subset of the state entries of a ParticleSet.
 *
 * Obtained from marginal(), and held by \c auto: its Selection is internal, so its type is never
 * spelled, and a function that takes one takes it as a template parameter. It checks the source's
 * shape. Weights are those of the source.
 * A stored bandwidth is marginalized too, which keeps the kernel density estimate
 * exact: the marginal of a KDE is the KDE of the marginal particles with bandwidth
 * \f$ H_{aa} \f$. So is a kernel per particle, in copy().
 *
 * It is a random-access range over the particles, as the marginal of a mixture is over the
 * components (decisions.md [element-marginals]): each element, made when read, holds a particle's log-weight and
 * the selected entries of its state, read in place, so iterating copies nothing.
 *
 * \code
 * for (auto const & [logWeight, position] : particles.marginal<Position>())
 * {
 *     position.norm();   // the particle's position, read in place
 * }
 * \endcode
 *
 * \tparam Source     ParticleSet
 * \tparam Selection  an internal::Coordinates of the index sets of the selected block, from
 *                    idx() for the states and diffIdx() for the bandwidth
 * \tparam SubSpace   space of the selected block
 */
template <typename Source, typename Selection, typename SubSpace>
class ParticleSetMarginal
{
public:

    using Scalar = typename Source::Scalar;  ///< the scalar type
    using Index = Eigen::Index;              ///< Eigen's index type

    /// the length of a marginal state, or Eigen::Dynamic
    static constexpr int ValueDimensionAtCompileTime = valueDimensionAtCompileTime<SubSpace>;

    /// a bound on the length of a marginal state, or Eigen::Dynamic
    static constexpr int MaxValueDimensionAtCompileTime = maxValueDimensionAtCompileTime<SubSpace>;

    /// the length of a difference and the rows of the marginal bandwidth, or Eigen::Dynamic
    static constexpr int DifferenceDimensionAtCompileTime = valueDimensionAtCompileTime<DifferenceSpace<SubSpace>>;

    /// a bound on the length of a difference, or Eigen::Dynamic
    static constexpr int MaxDifferenceDimensionAtCompileTime =
        maxValueDimensionAtCompileTime<DifferenceSpace<SubSpace>>;

    using SpaceType = SubSpace;                              ///< the selected block's space
    using allocator_type = typename Source::allocator_type;  ///< the source's allocator
    /// what copy() returns
    using ParamsType = ParticleSet<SubSpace, typename Source::KernelsType, Scalar, allocator_type>;
    using MatrixType = typename ParamsType::MatrixType;            ///< a matrix over the marginal's differences
    using WeightArrayType = typename ParamsType::WeightArrayType;  ///< one entry per particle
    using LogWeightsType = typename Source::LogWeightsType;        ///< the source's log-weights map

    /** The selected state entries' indices. */
    using IndexVectorType = internal::IndexedSize<
        decltype(Selection::values),
        Source::ValueDimensionAtCompileTime,
        Source::MaxValueDimensionAtCompileTime>;

    /** The selected bandwidth rows' indices. */
    using DifferenceIndexVectorType = internal::IndexedSize<
        decltype(Selection::differences),
        Source::DifferenceDimensionAtCompileTime,
        Source::MaxDifferenceDimensionAtCompileTime>;

    /** The selected entries of one particle's state, a lazy expression that reads the source. */
    using StateType = decltype(std::declval<Source const &>().state(Index{})(std::declval<IndexVectorType const &>()));

    /** One particle's log-weight, as in the source, and the selected entries of its state. */
    struct Element
    {
        Scalar logWeight;  ///< the particle's log-weight
        StateType state;   ///< the selected entries of its state, read in place
    };

    using value_type = Element;                                             ///< an element, made when read
    using const_iterator = internal::ElementIterator<ParticleSetMarginal>;  ///< iterates the particles
    using iterator = const_iterator;  ///< iterates the particles; they are read-only

    /** Selects \a selection's coordinates, which form \a space. */
    ParticleSetMarginal(Source const & source, Selection const & selection, SubSpace space)
        : m_holder{source}
        , m_indices{internal::resolveIndices<
              Source::ValueDimensionAtCompileTime,
              Source::MaxValueDimensionAtCompileTime>(source.valueDimension(), selection.values)}
        , m_differenceIndices{internal::resolveIndices<
              Source::DifferenceDimensionAtCompileTime,
              Source::MaxDifferenceDimensionAtCompileTime>(source.differenceDimension(), selection.differences)}
        , m_space{std::move(space)}
    {
        EMRYS_FILTER_ASSERT(
            internal::distinctIndices(m_indices) && internal::distinctIndices(m_differenceIndices)
            && "marginal indices must be distinct"
        );
    }

    /** \returns the selected block's space, with its parameters and size */
    [[nodiscard]] SubSpace const &
    space() const
    {
        return m_space;
    }

    /** \returns the source's allocator */
    [[nodiscard]] allocator_type
    get_allocator() const
    {
        return source().get_allocator();
    }

    /** \returns the number of particles */
    [[nodiscard]] Index
    size() const
    {
        return source().size();
    }

    /** \returns the number of coordinates of every marginal particle */
    [[nodiscard]] Index
    valueDimension() const
    {
        return m_indices.size();
    }

    /** \returns the number of rows and columns of the marginal bandwidth */
    [[nodiscard]] Index
    differenceDimension() const
    {
        return m_differenceIndices.size();
    }

    /** \returns the source's state entries this marginal selects */
    [[nodiscard]] IndexVectorType const &
    indices() const
    {
        return m_indices;
    }

    /** \returns the source's bandwidth rows this marginal selects */
    [[nodiscard]] DifferenceIndexVectorType const &
    differenceIndices() const
    {
        return m_differenceIndices;
    }

    /** \returns the selected rows of the source's states, as a lazy expression */
    [[nodiscard]] auto
    states() const
    {
        return source().states()(m_indices, Eigen::placeholders::all);
    }

    /** \returns the selected entries of particle \a i's state, as a lazy expression */
    [[nodiscard]] auto
    state(Index i) const
    {
        return source().state(i)(m_indices);
    }

    /** \returns the source's log-weights, unchanged by the marginal */
    [[nodiscard]] LogWeightsType
    logWeights() const
    {
        return source().logWeights();
    }

    /** \returns particle \a i's log-weight, as in the source */
    [[nodiscard]] Scalar
    logWeight(Index i) const
    {
        return source().logWeight(i);
    }

    /** \returns particle \a i's log-weight and the selected entries of its state, which must not
     * outlive this view
     */
    [[nodiscard]] Element
    operator[](Index i) const
    {
        return Element{logWeight(i), state(i)};
    }

    /** \returns an iterator to the first particle's element */
    [[nodiscard]] const_iterator
    begin() const
    {
        return const_iterator{*this, 0};
    }

    /** \returns an iterator past the last particle's element */
    [[nodiscard]] const_iterator
    end() const
    {
        return const_iterator{*this, size()};
    }

    /** \returns the marginal of the stored bandwidth, if the source has one, with a shared kernel */
    [[nodiscard]] std::optional<MatrixType>
    bandwidth() const
        requires Source::HasSharedKernel
    {
        auto const & full = source().bandwidth();
        if (!full)
        {
            return std::nullopt;
        }
        return MatrixType{internal::lowerSymmetricBlock(*full, m_differenceIndices, m_differenceIndices)};
    }

    /** \returns an independent ParticleSet holding this marginal, with the
     * source's weights, the marginal of any stored bandwidth or of each particle's kernel, and the source's
     * allocator
     */
    [[nodiscard]] ParamsType
    copy() const
    {
        return copy(get_allocator());
    }

    /** copy() with storage from \a allocator. */
    [[nodiscard]] ParamsType
    copy(allocator_type const & allocator) const
    {
        auto result = ParamsType{m_space, states(), logWeights(), allocator};
        if constexpr (Source::HasSharedKernel)
        {
            if (auto const h = bandwidth())
            {
                result.setBandwidth(*h);
            }
        }
        else if constexpr (Source::HasDiagonalKernels)
        {
            for (Index i = 0; i < size(); ++i)
            {
                result.setKernel(i, typename ParamsType::KernelType{source().kernel(i)(m_differenceIndices)});
            }
        }
        else
        {
            for (Index i = 0; i < size(); ++i)
            {
                result.setKernel(
                    i,
                    internal::lowerSymmetricBlock(source().kernel(i), m_differenceIndices, m_differenceIndices)
                );
            }
        }
        return result;
    }

private:

    /** \returns the viewed source */
    [[nodiscard]] Source const &
    source() const
    {
        return m_holder.get();
    }

    internal::HolderFor<Source> m_holder;           ///< the check of the particle set
    IndexVectorType m_indices;                      ///< the selected state entries
    DifferenceIndexVectorType m_differenceIndices;  ///< the selected bandwidth rows
    SubSpace m_space;                               ///< the selected block's space
};

/** \ingroup Distributions
 * \returns Silverman's rule-of-thumb bandwidth
 * \f[ H = \left(\frac{4}{N_\mathrm{eff}\,(d + 2)}\right)^{2/(d+4)} \Sigma, \f]
 * where \f$ \Sigma \f$ is the particles' weighted covariance, \f$ d \f$ their
 * dimension, and \f$ N_\mathrm{eff} \f$ their effective sample size; or a WeightError
 * if the weights cannot be normalized.
 *
 * The normal reference rule of \ref Silverman1986 "Silverman (1986)", as given in
 * [Multivariate KDE](https://en.wikipedia.org/wiki/Multivariate_kernel_density_estimation#Rule_of_thumb),
 * for a %Gaussian kernel with the data's covariance as its shape, with the effective sample size
 * in place of the sample count for weighted particles. Near-optimal for roughly %Gaussian
 * particle clouds; scale it down for multimodal ones.
 */
template <typename Scalar, typename Space, typename Kernels, typename Allocator>
[[nodiscard]] std::expected<typename ParticleSet<Space, Kernels, Scalar, Allocator>::MatrixType, WeightError>
silvermanBandwidth(ParticleSet<Space, Kernels, Scalar, Allocator> const & particles)
{
    return silvermanBandwidth(execution::sequential, particles);
}

/** \ingroup Distributions
 * silvermanBandwidth() under \a policy: the total weight, effective sample size, and covariance
 * are reductions over the particles (see \ref Execution).
 */
template <ExecutionPolicy P, typename Scalar, typename Space, typename Kernels, typename Allocator>
[[nodiscard]] std::expected<typename ParticleSet<Space, Kernels, Scalar, Allocator>::MatrixType, WeightError>
silvermanBandwidth(P && policy, ParticleSet<Space, Kernels, Scalar, Allocator> const & particles)
{
    using MomentsType = typename ParticleSet<Space, Kernels, Scalar, Allocator>::MomentsType;
    return particles.logTotalWeight(policy).transform([&](Scalar) {
        return internal::silvermanBandwidth<MomentsType>(
            policy,
            particles.space(),
            particles.states(),
            particles.logWeights()
        );
    });
}

/** \ingroup Distributions
 * \returns \a count equally weighted particles drawn from \a density by \a rng into storage from
 * \a allocator: <tt>ParticleSet{drawSamples(density, count, rng), allocator}</tt>, in the density's
 * space, with a shared kernel. It names the set, as drawParticleGaussian() names the state it
 * draws: one distribution made of many draws.
 */
template <typename D, std::uniform_random_bit_generator G, typename Allocator = DefaultAllocator>
    requires internal::DrawsSingly<std::remove_cvref_t<D>, G>
[[nodiscard]] auto
drawParticleSet(D && density, Eigen::Index count, G & rng, Allocator const & allocator = {})
{
    using Density = std::remove_cvref_t<D>;
    return ParticleSet<typename Density::SpaceType, SharedKernel, typename Density::Scalar, Allocator>{
        Emrys::drawSamples(std::forward<D>(density), count, rng),
        allocator
    };
}

}  // namespace Emrys

#ifndef EMRYS_FILTER_NO_IO


namespace Emrys
{

namespace internal
{

/** Describes \a particles: their count, dimension, and effective sample size, and their weighted
 * mean and covariance, not the particles themselves.
 */
template <typename Space_, typename Kernels_, typename Scalar_, typename Allocator_>
void
describe(std::ostream & stream, ParticleSet<Space_, Kernels_, Scalar_, Allocator_> const & particles, Indent indent)
{
    stream << indent << "particle set of ";
    printCount(stream, particles.size(), "particle");
    printDimension(stream, particles.valueDimension(), particles.differenceDimension());
    if (auto const ess = particles.ess())
    {
        stream << ", effective sample size " << *ess;
    }
    printMoments(stream, indent.deeper(), particles.moments());
}

}  // namespace internal

}  // namespace Emrys

#endif  // EMRYS_FILTER_NO_IO
