#pragma once

/** \file
 * Process models as functions with reads and writes (decisions.md [model-arguments], [continuous-time-noise],
 * [propagation-inputs], [time-steps]): the ProcessFunction that processModel() builds from a function and its named
 * arguments; the built-in models RandomWalk, the Kinematic chains ConstantVelocity and ConstantAcceleration,
 * OuProcess, Constant, and Zero, each the same object, and, written with no path, a piece of a ColoredNoise
 * (ColoredNoise.h); ouCascade(), which stacks OuProcess blocks that each revert to the next, discretized exactly, and
 * OuCascadeOf, the type of a cascade of pieces; blockwise(), which puts process models side by side; the
 * ProcessModel concept; propagate(), which moves a %Gaussian through one by any transform method with the discretized
 * process noise added, and propagateJoint(), which also keeps the %Gaussian it started from and its cross-covariance
 * with the propagation, a PropagatedJoint, which is what a smoother records [smoothing]; propagate(), the noise-free
 * step; and FixedStepModel, a model over one step with the work that depends only on the step done once. How a
 * propagation reads a model is internal::ResolvedProcess, built on ResolvedReads.h. Read Measurement.h next.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include <Eigen/LU>
#include <unsupported/Eigen/MatrixFunctions>

#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Core/Time.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Models/AffineConstants.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Increments.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Models/PointOutput.h>
#include <EmrysFilter/Models/NamedArguments.h>
#include <EmrysFilter/Models/ResolvedReads.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Selection.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/Subspace.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

/** The process noise \f$ Q \f$ in \a Scalar over the differences of \a Space held as a diagonal, as a model whose
 * additive noise is diagonal gives it (decisions.md [diagonal-noise]).
 */
template <typename Space, typename Scalar>
using NoiseDiagonal = Eigen::DiagonalMatrix<
    Scalar,
    Moments<Space, Scalar>::MatrixType::RowsAtCompileTime,
    Moments<Space, Scalar>::MatrixType::MaxRowsAtCompileTime>;

/** Counts how many of a process model's written blocks own each value coordinate of a space, as
 * the blocks' rows are pushed, in storage sized by the space: a bounded space's needs no heap, so
 * the partition check that propagate() asserts allocates nothing.
 */
template <typename Space>
class RowCoverage
{
public:

    /** Starts with every coordinate of \a space unowned. */
    explicit RowCoverage(Space const & space)
        : m_counts{CountsType::Zero(valueDimension(space))}
    {}

    /** Counts a block that owns \a rows; rows outside the space fail the check. */
    void
    push_back(BlockRows const & rows)
    {
        if (rows.start < 0 || rows.size < 0 || rows.start + rows.size > m_counts.size())
        {
            m_inRange = false;
        }
        else
        {
            // A coefficient at a time: a segment sized at run time takes Eigen's vectorized loop, whose packet
            // branches GCC at -O2 reads past a small array's end (#133).
            for (Eigen::Index i = rows.start; i < rows.start + rows.size; ++i)
            {
                ++m_counts[i];
            }
        }
    }

    /** \returns whether every coordinate was owned exactly once */
    [[nodiscard]] bool
    partitioned() const
    {
        return m_inRange && (m_counts == 1).all();
    }

private:

    /** One count per coordinate, in the space's own storage bound. */
    using CountsType = Eigen::
        Array<int, valueDimensionAtCompileTime<Space>, 1, Eigen::ColMajor, maxValueDimensionAtCompileTime<Space>, 1>;

    CountsType m_counts;    ///< how many blocks own each coordinate
    bool m_inRange = true;  ///< whether every block's rows lay within the space
};

/** What the types of a process model and a space say about whether the model writes every
 * coordinate of the space exactly once: that it does, that it doesn't, or nothing, so that the
 * check is left to run time.
 */
enum class StaticPartition
{
    unknown,  ///< the space is resizable, or the model's types do not decide it
    holds,    ///< every coordinate is written exactly once
    fails     ///< some coordinate is written twice or not at all
};

/** \returns whether the paths of \a Lists, each a TagPaths of the blocks a model writes, own every
 * value coordinate of the fixed-size \a Space exactly once
 */
template <typename Space, typename... Lists>
consteval bool
pathsPartition()
{
    auto counts = std::array<int, std::size_t(Space::FixedValueDimension)>{};
    [[maybe_unused]] auto const count = [&]<typename... Paths>(TagPaths<Paths...> *) {  // unused for no Lists
        (
            [&] {
                constexpr ResolvedIndex rows = ResolvePath<Space, Paths>::value;
                for (int i = rows.offset; i < rows.offset + rows.size; ++i)
                {
                    ++counts[std::size_t(i)];
                }
            }(),
            ...
        );
    };
    (count(static_cast<Lists *>(nullptr)), ...);
    return std::ranges::all_of(counts, [](int owners) {
        return owners == 1;
    });
}

/** \returns what the type \a Model, through its staticPartition() where it has one, says about
 * whether it writes every coordinate of \a Space exactly once
 */
template <typename Model, typename Space>
consteval StaticPartition
staticPartition()
{
    if constexpr (requires { Model::template staticPartition<Space>(); })
    {
        return Model::template staticPartition<Space>();
    }
    else
    {
        return StaticPartition::unknown;
    }
}

/** Checks that \a model writes every coordinate of \a space exactly once: at compile time where the
 * types decide it (decisions.md [continuous-time-noise]), in every build, and otherwise by \a model.partitions() in an
 * assertion with \a message.
 */
template <typename Model, typename Space>
void
assertPartitions(
    [[maybe_unused]] Model const & model,
    [[maybe_unused]] Space const & space,
    [[maybe_unused]] char const * message = "the process model must write every coordinate of the state space once"
)
{
    constexpr StaticPartition known = staticPartition<Model, Space>();
    static_assert(
        known != StaticPartition::fails,
        "the process model must write every coordinate of the state space exactly once: a block it writes twice, or "
        "one no model writes, is not a partition"
    );
    if constexpr (known == StaticPartition::unknown)
    {
        EMRYS_FILTER_ASSERT(model.partitions(space) && message);
    }
}

/** \returns whether the paths of \a Paths, a TagPaths, write every coordinate of \a Space once, as
 * the types say, for a model whose writes are \a Paths
 */
template <typename Space, typename Paths>
consteval StaticPartition
staticPartitionOfWrites()
{
    if constexpr (Space::ValueDimensionStep == 0)
    {
        return pathsPartition<Space, Paths>() ? StaticPartition::holds : StaticPartition::fails;
    }
    else
    {
        return StaticPartition::unknown;
    }
}


/** The paths of the TagPaths \a P as a tuple type. */
template <typename P>
struct PathsOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Paths>
struct PathsOf<TagPaths<Paths...>>
{
    using type = std::tuple<Paths...>;
};

/// \endcond

/** Whether the process model \a Model writes the whole state: it was given no writes(), and so
 * no reads() either (decisions.md [whole-state-models]).
 */
template <typename Model>
inline constexpr bool writesWholeState = !Model::template has<NamedArgumentKind::writes>;

/** The paths a model \a Model writes, a TagPaths, from its writes() named argument. */
template <typename Model>
using WritePathsOf = typename Model::template NamedArgumentType<NamedArgumentKind::writes>::PathList;

/** The output space of a model \a Model, from its writes() named argument: the Composite of the blocks'
 * names, one per path written.
 */
template <typename Model>
using OutputSpaceOf = typename Model::template NamedArgumentType<NamedArgumentKind::writes>::OutputSpace;

/** The path written at position \a K by \a Model. */
template <typename Model, std::size_t K>
using WritePathAt = std::tuple_element_t<K, typename PathsOf<WritePathsOf<Model>>::type>;

/** The name of the block written at position \a K by \a Model: its block of the output space. */
template <typename Model, std::size_t K>
using WriteNameAt = std::tuple_element_t<K, CompositeBlocks<OutputSpaceOf<Model>>>;

/** How many blocks \a Model writes. */
template <typename Model>
inline constexpr std::size_t writeCount = std::tuple_size_v<typename PathsOf<WritePathsOf<Model>>::type>;

/** The items of the writes() named argument \a W as a tuple type of ReadItem, each a path, the name it is
 * written under, and the type of its selection of repetitions: a Writes, whose blocks are whole and
 * named by their paths' last tags; a WritesAs, whose blocks are whole under the names of its output
 * space; or a WritesItems, which holds its items.
 */
template <typename W>
struct WriteItemsOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Paths>
struct WriteItemsOf<Writes<Paths...>>
{
    using type = std::tuple<ReadItem<Paths, PathTag<Paths>>...>;
};

template <typename... Paths, typename Out>
struct WriteItemsOf<WritesAs<TagPaths<Paths...>, Out>>
{
    using type = decltype([]<typename... Names>(std::tuple<Names...> *) {
        return std::tuple<ReadItem<Paths, Names>...>{};
    }(static_cast<CompositeBlocks<Out> *>(nullptr)));
};

template <typename... Items>
struct WriteItemsOf<WritesItems<Items...>>
{
    using type = std::tuple<Items...>;
};

/// \endcond

/** The item written at position \a K by \a Model: its path, its name, and its selection's type. */
template <typename Model, std::size_t K>
using WriteItemAt = std::tuple_element_t<
    K,
    typename WriteItemsOf<typename Model::template NamedArgumentType<NamedArgumentKind::writes>>::type>;

/** Whether an item of the writes() of \a Model selects repetitions of a repeated block, so that its
 * path names more than it writes; false for a whole-state model.
 */
template <typename Model>
inline constexpr bool writesSelected =
    requires { requires Model::template NamedArgumentType<NamedArgumentKind::writes>::Selected; };

/** \returns the selection that the writes() named argument \a named holds for its item at position \a K,
 * or NoSelection for a named argument of whole blocks
 */
template <std::size_t K, typename W>
[[nodiscard]] decltype(auto)
writeSelection([[maybe_unused]] W const & named)
{
    if constexpr (requires { named.template selection<K>(); })
    {
        return (named.template selection<K>());
    }
    else
    {
        return NoSelection{};
    }
}

/** Whether the rows of a state that \a Model writes are one run for each item of its writes()
 * (readsOneRun): no item writes a list of repetitions, whose rows are written through their indices.
 */
template <typename Model>
inline constexpr bool writesRuns = []<std::size_t... K>(std::index_sequence<K...>) {
    return (readsOneRun<WriteItemAt<Model, K>> && ... && true);
}(std::make_index_sequence<writeCount<Model>>{});

/** \returns whether the blocks that \a model writes, with the repetitions its writes() selects,
 * cover every coordinate of \a space once
 */
template <typename Model, typename Space>
[[nodiscard]] bool
writesPartition(Model const & model, Space const & space)
{
    auto coverage = RowCoverage<Space>{space};
    auto const & writes = model.template namedArgument<NamedArgumentKind::writes>();
    [&]<std::size_t... K>(std::index_sequence<K...>) {
        (
            [&] {
                using Item = WriteItemAt<Model, K>;
                if constexpr (readsOneRun<Item>)
                {
                    coverage.push_back(itemRun<Item, false>(space, writeSelection<K>(writes)));
                }
                else
                {
                    for (auto const row :
                         selectionCoordinates<false, typename Item::PathType>(space, writeSelection<K>(writes)))
                    {
                        coverage.push_back(BlockRows{row, 1});
                    }
                }
            }(),
            ...
        );
    }(std::make_index_sequence<writeCount<Model>>{});
    return coverage.partitioned();
}

/** \returns what the types say about whether \a Model, which writes blocks, writes every coordinate
 * of \a Space once: nothing where its writes() selects repetitions, whose paths name more than is
 * written
 */
template <typename Model, typename Space>
consteval StaticPartition
staticPartitionOfModel()
{
    if constexpr (writesSelected<Model>)
    {
        return StaticPartition::unknown;
    }
    else
    {
        return staticPartitionOfWrites<Space, WritePathsOf<Model>>();
    }
}

/** \returns whether the types of the process model \a Model, or of the one a fixed-step model takes
 * over its step, say that it writes every coordinate of the fixed-size \a Space once except those of
 * the block at \a Path, which it writes none of: the model of a filter whose sampled block stays as
 * it is, a static block (decisions.md [resampler-shape]). False where the types don't decide it: a
 * resizable space, a whole-state model, or writes() that select repetitions.
 */
template <typename Model, typename Space, typename Path>
consteval bool
leavesBlock()
{
    if constexpr (requires { typename Model::ModelType; })
    {
        return leavesBlock<typename Model::ModelType, Space, Path>();
    }
    else if constexpr (!requires { Model::template has<NamedArgumentKind::writes>; })
    {
        return false;
    }
    else if constexpr (writesWholeState<Model> || writesSelected<Model> || Space::ValueDimensionStep != 0)
    {
        return false;
    }
    else
    {
        return pathsPartition<Space, WritePathsOf<Model>, TagPaths<Path>>();
    }
}

/** The output space of the process model \a Model in the state space \a Space: the Composite of the
 * blocks written, or the state's space for a whole-state model.
 */
template <typename Model, typename Space>
using OutputSpaceIn = typename decltype([] {
    if constexpr (writesWholeState<Model>)
    {
        return std::type_identity<Space>{};
    }
    else
    {
        return std::type_identity<OutputSpaceOf<Model>>{};
    }
}())::type;

/** The output space instance of the process model \a model in the state space \a space: a block per
 * item written, each the state's block there, or the repetitions of it that the item selects, under
 * the output's name for it, or the state's space itself for a whole-state model.
 */
template <typename Model, typename Space>
[[nodiscard]] OutputSpaceIn<Model, Space>
outputOf([[maybe_unused]] Model const & model, Space const & space)
{
    if constexpr (writesWholeState<Model>)
    {
        return space;
    }
    else
    {
        auto const & writes = model.template namedArgument<NamedArgumentKind::writes>();
        return [&]<std::size_t... K>(std::index_sequence<K...>) {
            return OutputSpaceOf<Model>{
                nameOf<WriteNameAt<Model, K>>(itemSpace<WriteItemAt<Model, K>>(space, writeSelection<K>(writes)))...
            };
        }(std::make_index_sequence<writeCount<Model>>{});
    }
}

/** \returns the instance of the Composite \a Target from \a source, a Composite instance with a block
 * per block of \a Target in order and the same leaves: the same blocks under other names, as a
 * placed model's function gives the model it places
 */
template <typename Target, typename Source>
[[nodiscard]] Target
renamedInstance(Source const & source)
{
    if constexpr (std::is_same_v<Target, Source>)
    {
        return source;
    }
    else
    {
        return []<typename... Names, typename... Blocks>(
                   Source const & from,
                   std::tuple<Names...> *,
                   std::tuple<Blocks...> *
               ) {
            return Target{nameOf<Names>(pathBlock<Blocks>(from))...};
        }(source, static_cast<CompositeBlocks<Target> *>(nullptr), static_cast<CompositeBlocks<Source> *>(nullptr));
    }
}

/** Whether \a T is an OnPath, a value placed on one block by on<Path>(). */
template <typename T>
inline constexpr bool isOnPath = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename X, typename Path, typename Selection>
inline constexpr bool isOnPath<OnPath<X, Path, Selection>>{true};

/// \endcond

/** Adds \a value, a spectral density over a block's differences, times \a dt to the diagonal block
 * of \a q at \a rows: a scalar on every axis, or a matrix.
 */
template <typename Matrix, typename Value, typename Scalar>
void
addSpectralDensity(Matrix & q, BlockRows const & rows, Value const & value, Scalar dt)
{
    if constexpr (MatrixExpression<Value>)
    {
        EMRYS_FILTER_ASSERT(
            value.rows() == rows.size && value.cols() == rows.size
            && "a spectral density matrix is over the block's differences"
        );
        q.block(rows.start, rows.start, rows.size, rows.size) += dt * value.template cast<Scalar>();
    }
    else if constexpr (DiagonalExpression<Value>)
    {
        EMRYS_FILTER_ASSERT(value.rows() == rows.size && "a spectral density matrix is over the block's differences");
        q.block(rows.start, rows.start, rows.size, rows.size).diagonal() +=
            dt * value.diagonal().template cast<Scalar>();
    }
    else
    {
        q.block(rows.start, rows.start, rows.size, rows.size).diagonal().array() += dt * Scalar(noiseScalar(value));
    }
}

/** Adds the part \a part of continuousNoise(), discretized over \a dt as \f$ Q_c \, \Delta t \f$, to
 * \a q, a matrix over the differences of the output space \a outSpace: on the block its path names, or
 * on the whole space for an unplaced part.
 */
template <typename Out, typename Matrix, typename Part, typename Scalar>
void
addContinuousPart(Out const & outSpace, Matrix & q, Part const & part, Scalar dt)
{
    checkNoiseFrame<Out, Part>();
    if constexpr (isOnPath<Part>)
    {
        [&]<typename X, typename Path, typename Selection>(OnPath<X, Path, Selection> const & placed) {
            if constexpr (std::is_same_v<Selection, NoSelection>)
            {
                addSpectralDensity(q, differenceBlockRows<Path>(outSpace), placed.value, dt);
            }
            else if constexpr (RepetitionIndex<Selection>)
            {
                addSpectralDensity(q, repetitionBlockRows<true, Path>(outSpace, placed.selection), placed.value, dt);
            }
            else
            {
                // The repetitions selected need not be one run: the density goes on their coordinates.
                auto const rows = selectionCoordinates<true, Path>(outSpace, placed.selection);
                if constexpr (MatrixExpression<X>)
                {
                    EMRYS_FILTER_ASSERT(
                        placed.value.rows() == rows.size() && placed.value.cols() == rows.size()
                        && "a spectral density matrix is over the block's differences"
                    );
                    q(rows, rows) += dt * placed.value.template cast<Scalar>();
                }
                else if constexpr (DiagonalExpression<X>)
                {
                    EMRYS_FILTER_ASSERT(
                        placed.value.rows() == rows.size()
                        && "a spectral density matrix is over the block's differences"
                    );
                    for (Eigen::Index i = 0; i < rows.size(); ++i)
                    {
                        q(rows(i), rows(i)) += dt * Scalar(placed.value.diagonal()(i));
                    }
                }
                else
                {
                    for (Eigen::Index i = 0; i < rows.size(); ++i)
                    {
                        q(rows(i), rows(i)) += dt * Scalar(noiseScalar(placed.value));
                    }
                }
            }
        }(part);
    }
    else if constexpr (isPlacedByPath<Part>)
    {
        static_assert(
            std::is_void_v<Part>,
            "continuousNoise() takes no onEach<Path>(q); place the model on each repetition with onEach<Path>(model), "
            "and "
            "give it continuousNoise(q) for one repetition"
        );
    }
    else
    {
        addSpectralDensity(q, BlockRows{0, differenceDimension(outSpace)}, part, dt);
    }
}

/** Whether the function \a F integrates the process noise of its step, as a function given returnsTimeDerivative()
 * does (TimeDerivativeIntegrator::noiseFrom()).
 */
template <typename F>
inline constexpr bool integratesNoise = requires { requires F::IntegratesNoise; };

/** Whether the part \a Part of continuousNoise() is placed on a tag in \a Names, the tags of the noise a function
 * given returnsTimeDerivative() reads, rather than on a block the model writes.
 */
template <typename Part, typename Names>
inline constexpr bool isNoiseTagPart = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename X, typename Path, typename Names>
inline constexpr bool isNoiseTagPart<OnPath<X, Path, NoSelection>, Names> = namesHave<PathTag<Path>, Names>;
/// \endcond

/** Whether the process noise of \a Model depends on the state its step starts from (ProcessFunction::HasStateNoise):
 * a model given returnsTimeDerivative() and continuousNoise(), whose \f$ Q \f$ the function integrates from the
 * prior mean.
 */
template <typename Model>
inline constexpr bool hasStateNoise = requires { requires Model::HasStateNoise; };

/** Whether \a T, a process model or its function, is a continuous-time model: given returnsTimeDerivative() and
 * not discretized(), so that a method other than linearization integrates its moments (decisions.md
 * [time-derivative-models]).
 */
template <typename T>
inline constexpr bool isContinuousTime = requires { requires T::ContinuousTime; };

/** Checks at compile time that a placement takes \a Model, a step of the state:
 * \returns true, for a static_assert.
 */
template <typename Model>
consteval bool
composesAsStep()
{
    static_assert(
        !isContinuousTime<Model>,
        "a model given returnsTimeDerivative() is a continuous-time model, which a placement takes only as a step: "
        "give it as discretized(model)"
    );
    return true;
}

/** Checks at compile time that a fixed step takes \a Model, whose one \f$ Q \f$ does not depend on the state:
 * \returns true, for a static_assert.
 */
template <typename Model>
consteval bool
fixedStepTakes()
{
    static_assert(
        !hasStateNoise<Model>,
        "a fixed-step model computes one Q for every state, and the Q of a model given returnsTimeDerivative() and "
        "continuousNoise() depends on the state the step starts from; propagate the model itself"
    );
    return true;
}

/** \returns a zero spectral density over the differences of the Composite of the tags in the tuple \a Names, a
 * matrix in \a Scalar: an empty one for no tags
 */
template <typename Scalar, typename Names>
[[nodiscard]] auto
zeroNoiseOfTags()
{
    if constexpr (std::tuple_size_v<Names> == 0)
    {
        return Eigen::Matrix<Scalar, 0, 0>{};
    }
    else
    {
        using NoiseSpace = typename CompositeOfNames<Names>::type;
        Eigen::Index const n = differenceDimension(NoiseSpace{});
        using Matrix = typename Moments<NoiseSpace, Scalar>::MatrixType;
        Matrix result = Matrix::Zero(n, n);
        return result;
    }
}

/** Adds the part \a part of continuousNoise(), placed on a tag in the tuple \a Names, to \a q, a spectral density
 * over the differences of the Composite of those tags.
 */
template <typename Names, typename Q, typename Part>
void
addNoiseTagPart(Q & q, Part const & part)
{
    using NoiseSpace = typename CompositeOfNames<Names>::type;
    addContinuousPart(NoiseSpace{}, q, part, typename Q::Scalar(1));
}

/** Whether no tag in the tuple \a Names, the tags of the noise a function given returnsTimeDerivative() reads, is
 * a block of the state space \a Space at any depth.
 */
template <typename Names, typename Space>
inline constexpr bool tagsOutsideState = []<typename... Tags>(std::tuple<Tags...> *) {
    return ((countTag<Tags, Space>() == 0) && ...);
}(static_cast<Names *>(nullptr));

/** The tags of the noise the function \a F reads, a tuple: none for a function that reads none. */
template <typename F>
struct NoiseNamesOfFunction
{
    using type = std::tuple<>;  ///< none
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename F>
    requires requires { typename F::NoiseNamesType; }
struct NoiseNamesOfFunction<F>
{
    using type = typename F::NoiseNamesType;  ///< the function's
};

/// \endcond

/** Checks the named arguments \a Set of a process model: reads() and writes() both or neither; no
 * logLikelihood() or outputSpace(), which are a measurement model's; one kind of noise; and no
 * affine() without reads(), since a whole-state model's input has no names (decisions.md
 * [whole-state-models]).
 *
 * \returns true, when it compiles
 */
template <typename Set>
[[nodiscard]] consteval bool
checkProcessNamedArguments()
{
    static_assert(
        Set::template has<NamedArgumentKind::reads> || !Set::template has<NamedArgumentKind::writes>,
        "a process model that writes blocks with writes() says what it reads with reads(); give neither to read and "
        "write the whole state"
    );
    static_assert(
        Set::template has<NamedArgumentKind::writes> || !Set::template has<NamedArgumentKind::reads>,
        "a process model that reads blocks with reads() says which blocks of the state it writes with writes(); give "
        "neither to read and write the whole state"
    );
    static_assert(
        Set::template has<NamedArgumentKind::reads> || !Set::template has<NamedArgumentKind::affine>,
        "affine() names items of reads(), and a model without reads() reads the whole state under no names"
    );
    static_assert(
        !Set::template has<NamedArgumentKind::logLikelihood>,
        "logLikelihood(g) is a measurement model's; a process model has no observation to weight points by"
    );
    static_assert(
        !Set::template has<NamedArgumentKind::sample>,
        "sample(g) is a measurement model's; a process model's draw is its step and its noise"
    );
    static_assert(
        !Set::template has<NamedArgumentKind::outputSpace>,
        "a process model's output is the blocks of the state it writes, whose spaces the state has, so it takes no "
        "outputSpace()"
    );
    static_assert(
        !(Set::template has<NamedArgumentKind::continuousNoise> && Set::template has<NamedArgumentKind::additiveNoise>),
        "a process model's noise is continuousNoise(), discretized over the step, or additiveNoise(), a fixed Q, not "
        "both"
    );
    static_assert(
        !isUnsizedModeNoise<typename Set::template Type<NamedArgumentKind::additiveNoise>>,
        "additiveNoise(byMode<Axis>(...)) is a measurement model's noise, whose output space sizes it"
    );
    return true;
}

/** The function of a linear whole-state process model, \f$ x_{k+1} = F x_k \f$ for the matrix
 * \a Matrix over the state (decisions.md [whole-state-models]): its value with \f$ F \f$ beside it as
 * its Jacobian, so that nothing is differentiated and every method propagates it exactly.
 */
template <typename Matrix>
class LinearStep
{
public:

    static constexpr bool IsAffine = true;  ///< affine in the whole state, so its Jacobian is the same everywhere

    /// its \f$ F \f$ is of one step, so that only fixedStep() takes it (internal::holdsOneStep)
    static constexpr bool HoldsOneStep = true;

    /** The function of \a matrix. */
    explicit LinearStep(Matrix matrix)
        : m_matrix{std::move(matrix)}
    {}

    /** \returns \f$ F \f$ */
    [[nodiscard]] Matrix const &
    matrix() const
    {
        return m_matrix;
    }

    /** \returns \f$ F x \f$ for \a x, a vector in the state space \a inSpace, with \f$ F \f$ as its
     * Jacobian; the step is not read, and the state's coordinates must add their values
     */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    operator()([[maybe_unused]] In const & inSpace, Out const &, X const & x, TimeScalar) const
    {
        static_assert(
            blocksAddValues<In>,
            "a matrix process model moves a state whose coordinates add their values; a state with a block such as a "
            "unit quaternion takes a function"
        );
        static_assert(
            Matrix::ColsAtCompileTime == Eigen::Dynamic || valueDimensionAtCompileTime<In> == Eigen::Dynamic
                || (Matrix::ColsAtCompileTime == valueDimensionAtCompileTime<In>
                    && Matrix::RowsAtCompileTime == valueDimensionAtCompileTime<In>),
            "a matrix process model's matrix is square, with a row and a column per coordinate of the state"
        );
        EMRYS_FILTER_ASSERT(
            m_matrix.rows() == x.size() && m_matrix.cols() == x.size()
            && "a matrix process model's matrix is square, with a row and a column per coordinate of the state"
        );
        using T = typename X::Scalar;
        using Value = Eigen::Matrix<T, Matrix::RowsAtCompileTime, 1, Eigen::ColMajor, Matrix::MaxRowsAtCompileTime, 1>;
        Value value = m_matrix.template cast<T>() * x;
        return WithJacobian<Value, Matrix const &>{std::move(value), m_matrix};
    }

private:

    Matrix m_matrix;  ///< \f$ F \f$
};

/** The noise input of linearTimeDerivative(A): none, so that its noise enters every coordinate. */
struct IdentityInput
{};

/** The function of the linear time-invariant model \f$ \dot x = A x + L w \f$ that linearTimeDerivative() gives,
 * with \a Matrix \f$ A \f$ and \a Input \f$ L \f$, or IdentityInput where the noise enters every coordinate
 * (decisions.md [time-derivative-models]): its step is \f$ e^{A \Delta t} x \f$, with that transition as its
 * Jacobian, and its process noise Van Loan's (vanLoanNoise()), both exact.
 */
template <typename Matrix, typename Input>
class LinearTimeDerivativeStep
{
public:

    static constexpr bool IsAffine = true;  ///< affine in the whole state, so its Jacobian is the same everywhere

    /// its process noise is vanLoanNoise() of the spectral densities of continuousNoise()
    static constexpr bool VanLoanNoise = true;

    /// whether the noise enters through \f$ L \f$, rather than every coordinate
    static constexpr bool HasInput = !std::is_same_v<Input, IdentityInput>;

    /** The function of \a matrix \f$ A \f$ and \a input \f$ L \f$. */
    LinearTimeDerivativeStep(Matrix matrix, Input input)
        : m_matrix{std::move(matrix)}
        , m_input{std::move(input)}
    {}

    /** \returns \f$ A \f$ */
    [[nodiscard]] Matrix const &
    matrix() const
    {
        return m_matrix;
    }

    /** \returns \f$ L \f$ */
    [[nodiscard]] Input const &
    input() const
    {
        return m_input;
    }

    /** \returns the transition \f$ e^{A \Delta t} \f$ over \a dt, in \a Scalar */
    template <typename Scalar, typename TimeScalar>
    [[nodiscard]] auto
    transition(TimeScalar dt) const
    {
        using Result = Eigen::Matrix<
            Scalar,
            Matrix::RowsAtCompileTime,
            Matrix::ColsAtCompileTime,
            Eigen::ColMajor,
            Matrix::MaxRowsAtCompileTime,
            Matrix::MaxColsAtCompileTime>;
        Result const scaled = m_matrix.template cast<Scalar>() * Scalar(dt);
        Result result = scaled.exp();
        return result;
    }

    /** \returns \f$ e^{A \Delta t} x \f$ for \a x, a vector in the state space \a inSpace, with the transition as
     * its Jacobian; the state's coordinates must add their values
     */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    operator()([[maybe_unused]] In const & inSpace, Out const &, X const & x, TimeScalar dt) const
    {
        static_assert(
            blocksAddValues<In>,
            "linearTimeDerivative(A) moves a state whose coordinates add their values; a state with a block such as a "
            "unit quaternion takes a function given returnsTimeDerivative()"
        );
        EMRYS_FILTER_ASSERT(
            m_matrix.rows() == x.size() && m_matrix.cols() == x.size()
            && "linearTimeDerivative(A) takes a square A, with a row and a column per coordinate of the state"
        );
        using T = typename X::Scalar;
        using Value = Eigen::Matrix<T, Matrix::RowsAtCompileTime, 1, Eigen::ColMajor, Matrix::MaxRowsAtCompileTime, 1>;
        auto const phi = transition<typename Matrix::Scalar>(dt);
        Value value = phi.template cast<T>() * x;
        return WithJacobian<Value, std::remove_cvref_t<decltype(phi)>>{std::move(value), phi};
    }

    /** \returns Van Loan's process noise over \a dt, a matrix in \a Scalar over the state's differences:
     * \f$ Q = \Phi \, (e^{C \Delta t})_{12} \f$ with \f$ C = \begin{pmatrix} -A & D \\ 0 & A^T \end{pmatrix} \f$ and
     * \f$ \Phi = (e^{C \Delta t})_{22}^T = e^{A \Delta t} \f$, for \a diffusion \f$ D = L Q_c L^T \f$, exactly the
     * integral of \f$ e^{A s} D e^{A^T s} \f$ over the step (\ref VanLoan1978 "Van Loan (1978)")
     */
    template <typename Scalar, typename D, typename TimeScalar>
    [[nodiscard]] Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>
    vanLoanNoise(D const & diffusion, TimeScalar dt) const
    {
        using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
        Eigen::Index const n = m_matrix.rows();
        Scalar const step = Scalar(dt);
        Dense c = Dense::Zero(2 * n, 2 * n);
        c.topLeftCorner(n, n) = -step * m_matrix.template cast<Scalar>();
        c.topRightCorner(n, n) = step * diffusion.template cast<Scalar>();
        c.bottomRightCorner(n, n) = step * m_matrix.template cast<Scalar>().transpose();
        Dense const e = c.exp();
        Dense q = e.bottomRightCorner(n, n).transpose() * e.topRightCorner(n, n);
        Dense symmetric = (q + q.transpose()) / Scalar(2);
        return symmetric;
    }

private:

    Matrix m_matrix;                               ///< \f$ A \f$
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Input m_input;  ///< \f$ L \f$
};

/** Whether \a F is a LinearTimeDerivativeStep, whose process noise is Van Loan's. */
template <typename F>
inline constexpr bool hasVanLoanNoise = requires { requires F::VanLoanNoise; };

/** What a process model writes, from its writes() named argument \a Writes: its paths and the Composite
 * of its blocks. A specialization rather than a branch, so that a whole-state model's NoNamedArgument is
 * never asked for either.
 */
template <bool Whole, typename Writes>
struct ProcessWrites
{
    /** the paths of the blocks written */
    using Paths = typename Writes::PathList;
    /** the Composite of the blocks written */
    using OutputSpace = typename Writes::OutputSpace;
};

/** A whole-state model writes the whole space. */
template <typename Writes>
struct ProcessWrites<true, Writes>
{
    /** the whole space */
    using Paths = TagPaths<WholeSpace>;
    /** the state's space, named by the filter */
    using OutputSpace = WholeSpace;
};

}  // namespace internal

namespace internal
{

/** Whether the process model or function \a T holds one step (decisions.md [fixed-step-models]):
 * it has additiveNoise(), a \f$ Q \f$ of one step, or a part of it does, so that only
 * fixedStep(model, dt) takes it. A type that does not say holds none.
 */
template <typename T>
inline constexpr bool holdsOneStep = requires { requires bool(T::HoldsOneStep); };

}  // namespace internal

/** \ingroup Models
 * The linear time-invariant equation \f$ \dot x = A x + L w \f$ that linearTimeDerivative() gives, for
 * processModel(): \a Matrix \f$ A \f$, and \a Input \f$ L \f$, or internal::IdentityInput where the noise enters every
 * coordinate.
 */
template <typename Matrix, typename Input = internal::IdentityInput>
struct LinearTimeDerivative
{
    Matrix matrix;  ///< \f$ A \f$
    Input input;    ///< \f$ L \f$
};

namespace internal
{

/** Whether \a T is a LinearTimeDerivative. */
template <typename T>
inline constexpr bool isLinearTimeDerivative = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Matrix, typename Input>
inline constexpr bool isLinearTimeDerivative<LinearTimeDerivative<Matrix, Input>> = true;
/// \endcond

}  // namespace internal

/** \ingroup Models
 * \returns the linear time-invariant equation \f$ \dot x = A x + w \f$ of the square matrix \a matrix \f$ A \f$ over
 * the state's coordinates, for processModel(), whose continuousNoise() gives the spectral density of \f$ w \f$
 * (decisions.md [time-derivative-models])
 */
template <MatrixExpression Matrix>
[[nodiscard]] LinearTimeDerivative<internal::PlainResult<std::remove_cvref_t<Matrix>>>
linearTimeDerivative(Matrix && matrix)
{
    return {internal::PlainResult<std::remove_cvref_t<Matrix>>{std::forward<Matrix>(matrix)}, {}};
}

/** \ingroup Models
 * \returns the linear time-invariant equation \f$ \dot x = A x + L w \f$ of the square matrix \a matrix \f$ A \f$ over
 * the state's coordinates and the matrix \a input \f$ L \f$, a row per coordinate and a column per coordinate of
 * the noise, for processModel(), whose continuousNoise() gives the spectral density of \f$ w \f$ over \f$ L \f$'s
 * columns (decisions.md [time-derivative-models])
 */
template <MatrixExpression Matrix, MatrixExpression Input>
[[nodiscard]] LinearTimeDerivative<
    internal::PlainResult<std::remove_cvref_t<Matrix>>,
    internal::PlainResult<std::remove_cvref_t<Input>>>
linearTimeDerivative(Matrix && matrix, Input && input)
{
    EMRYS_FILTER_ASSERT(
        matrix.rows() == matrix.cols() && input.rows() == matrix.rows()
        && "linearTimeDerivative(A, L) takes a square A and an L with a row per coordinate of the state"
    );
    return {
        internal::PlainResult<std::remove_cvref_t<Matrix>>{std::forward<Matrix>(matrix)},
        internal::PlainResult<std::remove_cvref_t<Input>>{std::forward<Input>(input)}
    };
}

/** \ingroup Models
 * \brief A process model: a function \f$ f \f$ of its input and the step, with the named arguments that say
 * what it reads, what it writes, and what it is affine in, and its noise (decisions.md
 * [model-arguments], [continuous-time-noise]).
 *
 * processModel() builds one, and the built-in models are ones; a user never spells the type. The
 * function is called as <tt>f(inSpace, outSpace, x, dt)</tt>, <tt>f(inSpace, x, dt)</tt>, or <tt>f(x, dt)</tt>,
 * whichever it takes, with \a inSpace the instance of the input space that reads() defines, \a outSpace the
 * instance of the output space that writes() defines, built from the state's blocks, \a x a vector
 * in \a inSpace, which it reads with <tt>block<Name>(inSpace, x)</tt>, and \a dt the step in the filter's
 * scalar (see \ref Time); it returns a vector in \a outSpace, which it may fill block by block from
 * <tt>zeros<T>(outSpace)</tt>, either generic in the scalar of \a x or with its Jacobian beside it
 * (writesJacobians(), decisions.md [returned-jacobians]), rows in \a outSpace's differences and columns in
 * \a inSpace's. A function generic in the scalar may take it as its one template parameter,
 * <tt>[]\<typename T\>(auto const & inSpace, auto const & outSpace, auto const & x, double dt)</tt>, which the
 * call supplies (decisions.md [function-scalars]). The next state is the state with the written blocks replaced.
 * Given returnsIncrement(), the function returns instead the increment of the blocks it writes, a vector in
 * \a outSpace's differences, and each is moved by plus() (decisions.md [increment-models]). A
 * model without reads() and writes() reads and writes the whole state of the filter it is given to, and both spaces are
 * the state's (decisions.md [whole-state-models]).
 *
 * \tparam F         the function
 * \tparam NamedArguments  the named arguments, each at most once
 *
 * \sa processModel(), propagate(), ProcessModel
 */
template <typename F, typename... NamedArguments>
class ProcessFunction
{
    /** The named arguments, found by kind. */
    using Set = internal::NamedArgumentSet<NamedArguments...>;

public:

    /** the function */
    using FunctionType = F;

    static constexpr bool IsModel = true;      ///< a model, for internal::isModel
    static constexpr bool HasFunction = true;  ///< a process model always has a function

    /** Whether the named argument of kind \a K was given. */
    template <internal::NamedArgumentKind K>
    static constexpr bool has = Set::template has<K>;

    /** The named argument of kind \a K, or internal::NoNamedArgument. */
    template <internal::NamedArgumentKind K>
    using NamedArgumentType = typename Set::template Type<K>;

    // processModel() and the placements give both reads() and writes(), or neither.
    static_assert(has<internal::NamedArgumentKind::reads> == has<internal::NamedArgumentKind::writes>);

    /// whether the model reads and writes the whole state (decisions.md [whole-state-models])
    static constexpr bool Whole = !has<internal::NamedArgumentKind::writes>;

    /** Whether the model holds one step: its additiveNoise() is a \f$ Q \f$ of one step, or a part's
     * is, so that only fixedStep() takes it (decisions.md [fixed-step-models]).
     */
    static constexpr bool HoldsOneStep = has<internal::NamedArgumentKind::additiveNoise> || internal::holdsOneStep<F>;

    /** The paths of the blocks written, a TagPaths; the whole space for a whole-state model. */
    using WritePaths =
        typename internal::ProcessWrites<Whole, NamedArgumentType<internal::NamedArgumentKind::writes>>::Paths;

    /** The output space: the Composite of the blocks written, in order; for a whole-state model,
     * which has its state's space as its output, internal::WholeSpace.
     */
    using OutputSpace =
        typename internal::ProcessWrites<Whole, NamedArgumentType<internal::NamedArgumentKind::writes>>::OutputSpace;

    /** The model of \a function with \a namedArguments, each moved in or copied once [moved-models]. */
    template <typename G, typename... Ns>
        requires(internal::constructsEach<std::tuple<F, NamedArguments...>, G, Ns...>)
    explicit ProcessFunction(G && function, Ns &&... namedArguments)
        : m_function{std::forward<G>(function)}
        , m_namedArguments{std::forward<Ns>(namedArguments)...}
    {}

    /** \returns the function */
    [[nodiscard]] F const &
    function() const
    {
        return m_function;
    }

    /** \returns the named argument of kind \a K, which the model must have */
    template <internal::NamedArgumentKind K>
    [[nodiscard]] NamedArgumentType<K> const &
    namedArgument() const
    {
        return Set::template get<K>(m_namedArguments);
    }

    /** \returns every named argument, as given */
    [[nodiscard]] std::tuple<NamedArguments...> const &
    namedArguments() const
    {
        return m_namedArguments;
    }

    /** \returns the process noise \f$ Q \f$ over the step \a dt, a matrix in \a Scalar over the
     * differences of the output space instance \a outSpace: a built-in model's closed form, the spectral
     * densities of continuousNoise() times the step, a fixed \f$ Q \f$ from additiveNoise(), or zero. A
     * fixed \f$ Q \f$ given by its variances is an internal::NoiseDiagonal (decisions.md [diagonal-noise]).
     */
    template <typename Scalar, typename Out>
    [[nodiscard]] auto
    noiseOver(Out const & outSpace, [[maybe_unused]] Scalar dt) const
    {
        if constexpr (diagonalNoiseOver<Scalar, Out>())
        {
            auto const placed =
                internal::placeNoise(outSpace, namedArgument<internal::NamedArgumentKind::additiveNoise>());
            return internal::NoiseDiagonal<Out, Scalar>{placed.distribution().diagonal().template cast<Scalar>()};
        }
        else
        {
            return denseNoiseOver<Scalar>(outSpace, dt);
        }
    }

    /** Whether the process noise depends on the state the step starts from: the function, given
     * returnsTimeDerivative(), integrates it through the stages of its step from the state (noiseFrom()), where the
     * model has continuousNoise() (decisions.md [time-derivative-models]).
     */
    static constexpr bool HasStateNoise =
        (internal::integratesNoise<F> && has<internal::NamedArgumentKind::continuousNoise>)
        || internal::hasStateNoise<F>;

    /** \returns the process noise \f$ Q \f$ of the step \a dt from \a x, a vector in the input space instance
     * \a inSpace, a matrix in \a Scalar over the differences of the output space instance \a outSpace: the
     * covariance equation the function integrates through its stages, with the spectral densities of the parts of
     * continuousNoise() on the blocks written as \f$ Q_w \f$ and those on the tags of the noise the function reads
     * as \f$ Q_c \f$
     */
    template <typename Scalar, typename In, typename Out, typename X>
        requires HasStateNoise
    [[nodiscard]] auto
    noiseFrom(In const & inSpace, Out const & outSpace, X const & x, Scalar dt) const
    {
        if constexpr (internal::hasStateNoise<F>)
        {
            // A placement, or a blockwise model, whose models integrate their own noise.
            return m_function.template noiseFrom<Scalar>(inSpace, outSpace, x, dt);
        }
        else
        {
            return integratedNoise(inSpace, outSpace, x, dt);
        }
    }

    /** \returns the process noise \f$ Q \f$ of noiseFrom() for a function that integrates it itself, given the
     * spectral densities of continuousNoise()
     */
    template <typename Scalar, typename In, typename Out, typename X>
    [[nodiscard]] auto
    integratedNoise(In const & inSpace, Out const & outSpace, X const & x, Scalar dt) const
    {
        auto const [written, noise] = spectralDensities<Scalar>(outSpace);
        return m_function.template noiseFrom<Scalar>(inSpace, outSpace, x, dt, written, noise);
    }

    /// whether the model is a continuous-time one, given returnsTimeDerivative() and not discretized()
    static constexpr bool ContinuousTime = internal::isContinuousTime<F>;

    /** \returns how many equal steps of its integrator a continuous-time model takes over \a dt */
    template <typename TimeScalar>
        requires ContinuousTime
    [[nodiscard]] Eigen::Index
    stepsOver(TimeScalar dt) const
    {
        return m_function.stepsOver(dt);
    }

    /** \returns the time derivative \f$ f(x) \f$ of a continuous-time model at \a x, a vector in the input space
     * instance \a inSpace, with its noise at zero: a vector in the differences of the output space instance
     * \a outSpace
     */
    template <typename In, typename Out, typename X>
        requires ContinuousTime
    [[nodiscard]] auto
    timeDerivativeAt(In const & inSpace, Out const & outSpace, X const & x) const
    {
        return m_function.timeDerivative(inSpace, outSpace, x);
    }

    /** \returns \f$ L(x) Q_c L(x)^T + Q_w \f$ of a continuous-time model at \a x, a vector in the input space
     * instance \a inSpace, over the differences of the output space instance \a outSpace, a matrix in \a Scalar:
     * the covariance its noise adds per unit of time, with the spectral densities of continuousNoise()
     */
    template <typename Scalar, typename In, typename Out, typename X>
        requires ContinuousTime
    [[nodiscard]] auto
    diffusionAt(In const & inSpace, Out const & outSpace, X const & x) const
    {
        auto const [written, noise] = spectralDensities<Scalar>(outSpace);
        return m_function.template diffusion<Scalar>(inSpace, outSpace, x, written, noise);
    }

    /** \returns what the types say about whether noiseOver() of the output space instance \a Out is a diagonal:
     * where its one source is additiveNoise() and that noise, placed, is diagonal
     */
    template <typename Scalar, typename Out>
    [[nodiscard]] static consteval bool
    diagonalNoiseOver()
    {
        if constexpr (requires(F const & f, Out const & out, Scalar step) { f.template noiseOver<Scalar>(out, step); }
                      || has<internal::NamedArgumentKind::discreteNoise>
                      || has<internal::NamedArgumentKind::continuousNoise>
                      || !has<internal::NamedArgumentKind::additiveNoise>)
        {
            return false;
        }
        else
        {
            using Placed = decltype(internal::placeNoise(
                std::declval<Out const &>(),
                std::declval<NamedArgumentType<internal::NamedArgumentKind::additiveNoise> const &>()
            ));
            return DiagonalExpression<std::remove_cvref_t<typename Placed::Distribution>>;
        }
    }

private:

    /** \returns \f$ L Q_c L^T \f$ of linearTimeDerivative(A, L), with \f$ Q_c \f$ the one spectral density of
     * continuousNoise() over \f$ L \f$'s columns, or for linearTimeDerivative(A) the spectral densities of
     * continuousNoise() over the differences of the output space instance \a outSpace; zero without it
     */
    template <typename Scalar, typename Out>
    [[nodiscard]] typename Moments<Out, Scalar>::MatrixType
    vanLoanDiffusion(Out const & outSpace) const
    {
        using Matrix = typename Moments<Out, Scalar>::MatrixType;
        using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
        Eigen::Index const n = differenceDimension(outSpace);
        Matrix diffusion = Matrix::Zero(n, n);
        if constexpr (has<internal::NamedArgumentKind::continuousNoise>)
        {
            auto const & parts = namedArgument<internal::NamedArgumentKind::continuousNoise>().parts();
            if constexpr (F::HasInput)
            {
                auto const & input = m_function.input();
                Dense qc = Dense::Zero(input.cols(), input.cols());
                std::apply(
                    [&](auto const &... part) {
                        static_assert(
                            ((!internal::isOnPath<std::remove_cvref_t<decltype(part)>>
                              && !internal::isPlacedByPath<std::remove_cvref_t<decltype(part)>>)
                             && ...),
                            "continuousNoise() of linearTimeDerivative(A, L) is the spectral density of the noise L "
                            "takes, over L's columns, with no block"
                        );
                        (internal::addSpectralDensity(qc, BlockRows{0, input.cols()}, part, Scalar(1)), ...);
                    },
                    parts
                );
                Dense const l = input.template cast<Scalar>();
                diffusion = l * qc * l.transpose();
            }
            else
            {
                std::apply(
                    [&](auto const &... part) {
                        (internal::addContinuousPart(outSpace, diffusion, part, Scalar(1)), ...);
                    },
                    parts
                );
            }
        }
        return diffusion;
    }

    /** \returns the spectral densities of continuousNoise() in \a Scalar, a pair: \f$ Q_w \f$, those of the parts on
     * the blocks written, over the differences of the output space instance \a outSpace, and \f$ Q_c \f$, those of
     * the parts on the tags of the noise the function reads, over the differences of their Composite; zero
     * without continuousNoise()
     */
    template <typename Scalar, typename Out>
    [[nodiscard]] auto
    spectralDensities(Out const & outSpace) const
    {
        using Matrix = typename Moments<Out, Scalar>::MatrixType;
        using NoiseNames = typename internal::NoiseNamesOfFunction<F>::type;
        Eigen::Index const n = differenceDimension(outSpace);
        Matrix written = Matrix::Zero(n, n);
        auto noise = internal::zeroNoiseOfTags<Scalar, NoiseNames>();
        if constexpr (has<internal::NamedArgumentKind::continuousNoise>)
        {
            std::apply(
                [&](auto const &... parts) {
                    (
                        [&](auto const & part) {
                            if constexpr (internal::isNoiseTagPart<std::remove_cvref_t<decltype(part)>, NoiseNames>)
                            {
                                internal::addNoiseTagPart<NoiseNames>(noise, part);
                            }
                            else
                            {
                                internal::addContinuousPart(outSpace, written, part, Scalar(1));
                            }
                        }(parts),
                        ...
                    );
                },
                namedArgument<internal::NamedArgumentKind::continuousNoise>().parts()
            );
        }
        return std::pair{std::move(written), std::move(noise)};
    }

    /** noiseOver() as a dense matrix. */
    template <typename Scalar, typename Out>
    [[nodiscard]] typename Moments<Out, Scalar>::MatrixType
    denseNoiseOver(Out const & outSpace, [[maybe_unused]] Scalar dt) const
    {
        using Matrix = typename Moments<Out, Scalar>::MatrixType;
        Eigen::Index const n = differenceDimension(outSpace);
        Matrix q = Matrix::Zero(n, n);
        if constexpr (internal::hasVanLoanNoise<F>)
        {
            q = m_function.template vanLoanNoise<Scalar>(vanLoanDiffusion<Scalar>(outSpace), dt);
        }
        else if constexpr (requires { m_function.template noiseOver<Scalar>(outSpace, dt); })
        {
            q = m_function.template noiseOver<Scalar>(outSpace, dt);
        }
        else if constexpr (has<internal::NamedArgumentKind::discreteNoise>)
        {
            q = namedArgument<internal::NamedArgumentKind::discreteNoise>().function(outSpace, dt);
        }
        else if constexpr (has<internal::NamedArgumentKind::continuousNoise>)
        {
            // The parts on the tags of the noise the function reads are noiseFrom()'s alone.
            using NoiseNames = typename internal::NoiseNamesOfFunction<F>::type;
            std::apply(
                [&](auto const &... parts) {
                    (
                        [&](auto const & part) {
                            if constexpr (!internal::isNoiseTagPart<std::remove_cvref_t<decltype(part)>, NoiseNames>)
                            {
                                internal::addContinuousPart(outSpace, q, part, dt);
                            }
                        }(parts),
                        ...
                    );
                },
                namedArgument<internal::NamedArgumentKind::continuousNoise>().parts()
            );
        }
        else if constexpr (has<internal::NamedArgumentKind::additiveNoise>)
        {
            auto const placed =
                internal::placeNoise(outSpace, namedArgument<internal::NamedArgumentKind::additiveNoise>());
            using Placed = std::remove_cvref_t<decltype(placed)>;
            static_assert(
                !internal::isGaussianMixture<typename Placed::Distribution>,
                "a process model's additive noise is one Gaussian; for noise drawn from a mixture at each step, "
                "write a byMode() of process models, one per component, under a chain whose rows are the weights"
            );
            internal::addNoiseCovariance(q, placed.distribution());
        }
        return q;
    }

public:

    /** \returns what the types say about whether the model writes every coordinate of \a Space
     * exactly once (internal::StaticPartition)
     */
    template <typename Space>
    [[nodiscard]] static consteval internal::StaticPartition
    staticPartition()
    {
        if constexpr (Whole)
        {
            return internal::StaticPartition::holds;
        }
        else
        {
            return internal::staticPartitionOfModel<ProcessFunction, Space>();
        }
    }

    /** \returns whether the model writes every coordinate of \a space exactly once, as a whole-state
     * model always does
     */
    template <typename Space>
    [[nodiscard]] bool
    partitions([[maybe_unused]] Space const & space) const
    {
        if constexpr (Whole)
        {
            return true;
        }
        else
        {
            return internal::writesPartition(*this, space);
        }
    }

private:

    EMRYS_FILTER_NO_UNIQUE_ADDRESS F m_function;     ///< the function
    std::tuple<NamedArguments...> m_namedArguments;  ///< the named arguments
};

/** \ingroup Models
 * \returns the process model whose function is \a function, <tt>f(inSpace, outSpace, x, dt)</tt>,
 * <tt>f(inSpace, x, dt)</tt>, or <tt>f(x, dt)</tt>, told apart by the count of its arguments, with
 * \a namedArguments, each a call such as reads(), writes(), affine(), continuousNoise(),
 * additiveNoise(), batched(), writesJacobians(), or returnsIncrement(), in any order and each at most once
 * (decisions.md [model-arguments]). A model reads what reads() names and writes the blocks of the state that writes()
 * names; a model with neither reads and writes the whole state of the filter it is given to, its noise over the whole
 * state, and takes no inputs of the call, nor is it placed or put side by side (decisions.md [whole-state-models]). A
 * model with no noise named argument adds no noise, as one driven by a measured input does.
 *
 * \code
 * // Constant velocity on a Linear<4> state of position and velocity, as a whole-state model.
 * auto const cv = processModel(
 *     [](auto const & x, double dt) {
 *       auto y = x.eval();
 *       y.template head<2>() += dt * x.template tail<2>();
 *       return y;
 *     },
 *     continuousNoise(Q));
 * \endcode
 *
 * \code
 * auto const kinematics = processModel(
 *     []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
 *       auto const v = block<Velocity>(inSpace, x);
 *       auto const a = less<SpecificForce>(block<SpecificForce>(inSpace, x), block<AccelBias>(inSpace, x));
 *       auto y = zeros<T>(outSpace);
 *       block<Position>(outSpace, y) = block<Position>(inSpace, x) + dt * v + (dt * dt / 2) * a;
 *       block<Velocity>(outSpace, y) = v + dt * a;
 *       return y;
 *     },
 *     reads(path<Position>, path<Velocity>, path<AccelBias>, path<SpecificForce>),
 *     writes(path<Position>, path<Velocity>),
 *     continuousNoise(on<Velocity>(q)));
 * \endcode
 */
template <typename F, typename... NamedArguments>
    requires(
        !MatrixExpression<F> && !internal::NamedArgument<F> && !internal::isLinearTimeDerivative<std::remove_cvref_t<F>>
    )
[[nodiscard]] auto
processModel(F && function, NamedArguments &&... namedArguments)
{
    if constexpr ((internal::isFunctionCall<NamedArguments> || ...))
    {
        // batched(), writesJacobians(), and returnsIncrement() say how the function is called, which
        // withFunctionCall() holds in one object before affine() rewrites it.
        return internal::withFunctionCall(
            [](auto && made, auto &&... others) {
                return processModel(std::forward<decltype(made)>(made), std::forward<decltype(others)>(others)...);
            },
            std::forward<F>(function),
            std::forward<NamedArguments>(namedArguments)...
        );
    }
    else if constexpr (internal::hasAffineShared<NamedArguments...>)
    {
        // shared() items of affine() are a named argument of their own (decisions.md [affine-coordinates]).
        return internal::withSharedSplit(
            [](auto && made, auto const &... split) {
                return processModel(std::forward<decltype(made)>(made), split...);
            },
            std::forward<F>(function),
            namedArguments...
        );
    }
    else if constexpr (internal::hasAffineConstants<NamedArguments...>)
    {
        // Constant items of affine() become inputs read and factored as any affine one, and the
        // function adds their term (Models/AffineConstants.h); the model then holds one step.
        return internal::withAffineConstants(
            [](auto && made, auto &&... rewritten) {
                return processModel(
                    std::forward<decltype(made)>(made),
                    std::forward<decltype(rewritten)>(rewritten)...
                );
            },
            std::forward<F>(function),
            namedArguments...
        );
    }
    else
    {
        using Set = internal::NamedArgumentSet<std::remove_cvref_t<NamedArguments>...>;
        static_assert(internal::checkProcessNamedArguments<Set>());
        return ProcessFunction<std::decay_t<F>, std::remove_cvref_t<NamedArguments>...>{
            std::forward<F>(function),
            std::forward<NamedArguments>(namedArguments)...
        };
    }
}

/** \ingroup Models
 * \returns the whole-state process model of the linear time-invariant equation \f$ \dot x = A x + L w \f$ that
 * \a derivative, linearTimeDerivative(A) or linearTimeDerivative(A, L), gives, with \a namedArguments, its noise:
 * continuousNoise(), the spectral density of \f$ w \f$, over \f$ L \f$'s columns, or for
 * linearTimeDerivative(A) over the state's differences as any model's. Its step is
 * \f$ e^{A \Delta t} x \f$ and its process noise Van Loan's, both exact over any step, so every method propagates
 * it exactly (decisions.md [time-derivative-models]). The state's coordinates must add their values.
 *
 * \code
 * // Constant velocity in one coordinate, white acceleration of density q.
 * auto const cv = processModel(linearTimeDerivative(Eigen::Matrix2d{{0, 1}, {0, 0}}, Eigen::Vector2d{0, 1}),
 *                              continuousNoise(Eigen::Matrix<double, 1, 1>{q}));
 * \endcode
 */
template <typename Matrix, typename Input, typename... NamedArguments>
[[nodiscard]] auto
processModel(LinearTimeDerivative<Matrix, Input> derivative, NamedArguments &&... namedArguments)
{
    using Set = internal::NamedArgumentSet<std::remove_cvref_t<NamedArguments>...>;
    static_assert(
        !Set::template has<internal::NamedArgumentKind::reads>
            && !Set::template has<internal::NamedArgumentKind::writes>
            && !Set::template has<internal::NamedArgumentKind::additiveNoise>,
        "linearTimeDerivative(A) is over the whole state, with its noise continuousNoise(): it takes no reads(), "
        "writes(), or additiveNoise()"
    );
    static_assert(internal::checkProcessNamedArguments<Set>());
    using Step = internal::LinearTimeDerivativeStep<Matrix, Input>;
    return ProcessFunction<Step, std::remove_cvref_t<NamedArguments>...>{
        Step{std::move(derivative.matrix), std::move(derivative.input)},
        std::forward<NamedArguments>(namedArguments)...
    };
}

/** \ingroup Models
 * \returns \a model, a continuous-time model given returnsTimeDerivative(), as a step of the state: a process model
 * whose function returns the values of the blocks it writes after the step, integrated by the same RK4 steps, and
 * whose process noise is the covariance equation integrated through them from the state the step starts from
 * (decisions.md [time-derivative-models]). Every method takes it as it takes any model: <tt>methods::unscented()</tt>
 * propagates its sigma points through the integrated step, where on \a model itself it integrates the moment
 * equations of the continuous-discrete filter. A placement takes \a model only discretized, and a blockwise model
 * takes it as it is only beside Constant parts.
 *
 * \code
 * auto const step = discretized(processModel(f, returnsTimeDerivative(IntegrationStep{0.01}), reads(...),
 * writes(...)));
 * \endcode
 */
template <typename F, typename... NamedArguments>
[[nodiscard]] auto
discretized(ProcessFunction<F, NamedArguments...> const & model)
{
    static_assert(
        internal::isContinuousTime<F>,
        "discretized() takes a model given returnsTimeDerivative(), and once: any other model is a step already"
    );
    if constexpr (internal::isContinuousTime<F>)
    {
        return std::apply(
            [&](auto const &... namedArguments) {
                return ProcessFunction<typename F::DiscretizedType, NamedArguments...>{
                    model.function().discretizedFunction(),
                    namedArguments...
                };
            },
            model.namedArguments()
        );
    }
}

namespace internal
{

/** Declared here, defined below: the linear whole-state model of a matrix. */
template <MatrixExpression Matrix, typename... NamedArguments>
[[nodiscard]] auto
processModelOfMatrix(Matrix && matrix, NamedArguments &&... namedArguments);

}  // namespace internal

/** \ingroup Models
 * \returns the process model without a function whose map is affine() among \a namedArguments
 * (decisions.md [whole-state-models], [affine-coordinates]): of one matrix,
 * <tt>processModel(affine(F), additiveNoise(Q))</tt>, the whole state's step \f$ F x \f$; or of
 * constant items, <tt>processModel(affine(on<Position>(I), on<Velocity>(dt * I)), writes(path<Position>),
 * ...)</tt>, the blocks writes() names as \f$ \sum_k H_k x_k + c \f$. Either holds one step, so only
 * fixedStep() propagates it, and FixedStepModel caches its \f$ F \f$.
 */
template <internal::NamedArgument... NamedArguments>
[[nodiscard]] auto
processModel(NamedArguments &&... namedArguments)
{
    static_assert(
        !internal::NamedArgumentSet<std::remove_cvref_t<NamedArguments>...>::callsFunction,
        "batched(), writesJacobians(), and returnsIncrement() say how a model's function is called, so a model "
        "without a function takes none of them"
    );
    static_assert(
        internal::hasAffineMap<NamedArguments...>,
        "a process model is a function with its named arguments, or affine() of its matrices with its named arguments"
    );
    auto const & affineArgument = internal::affineMapAmong(namedArguments...);
    using AffineArgument = std::remove_cvref_t<decltype(affineArgument)>;
    auto const others = internal::othersThanAffine(namedArguments...);
    if constexpr (internal::isAffineMatrix<AffineArgument>)
    {
        return std::apply(
            [&](auto const &... other) {
                return internal::processModelOfMatrix(affineArgument.matrix, other...);
            },
            others
        );
    }
    else
    {
        static_assert(
            internal::hasNamedArgument<internal::NamedArgumentKind::writes, NamedArguments...>,
            "a process model without a function names the blocks its affine() gives with writes()"
        );
        return internal::modelOfAffineMap(
            [](auto && function, auto &&... made) {
                using Set = internal::NamedArgumentSet<std::remove_cvref_t<decltype(made)>...>;
                static_assert(internal::checkProcessNamedArguments<Set>());
                return ProcessFunction<std::remove_cvref_t<decltype(function)>, std::remove_cvref_t<decltype(made)>...>{
                    std::forward<decltype(function)>(function),
                    std::forward<decltype(made)>(made)...
                };
            },
            affineArgument,
            others
        );
    }
}

namespace internal
{

/** \returns the linear whole-state process model \f$ x_{k+1} = F x_k \f$ of the matrix \a matrix over
 * the state's coordinates, with \a namedArguments, its noise (decisions.md [whole-state-models]): its
 * function returns \f$ F x \f$ with \f$ F \f$ as its Jacobian, so every method propagates it exactly,
 * as the matrix measurement model updates exactly. The state's coordinates must add their values, as
 * a Linear state's do, and \f$ F \f$ is the same over every step; a model whose matrix depends on the
 * step is a function.
 *
 * \code
 * auto const cv = fixedStep(processModel(affine(F), additiveNoise(Q)), dt);  // F and Q are 4 by 4
 * \endcode
 */
template <MatrixExpression Matrix, typename... NamedArguments>
[[nodiscard]] auto
processModelOfMatrix(Matrix && matrix, NamedArguments &&... namedArguments)
{
    using Plain = internal::PlainResult<std::remove_cvref_t<Matrix>>;
    using Set = internal::NamedArgumentSet<std::remove_cvref_t<NamedArguments>...>;
    static_assert(
        !Set::template has<internal::NamedArgumentKind::reads>
            && !Set::template has<internal::NamedArgumentKind::writes>,
        "a matrix process model is over the whole state, so it takes no reads() or writes(); give a function for a "
        "model of some blocks"
    );
    static_assert(internal::checkProcessNamedArguments<Set>());
    return ProcessFunction<internal::LinearStep<Plain>, std::remove_cvref_t<NamedArguments>...>{
        internal::LinearStep<Plain>{Plain{std::forward<Matrix>(matrix)}},
        std::forward<NamedArguments>(namedArguments)...
    };
}

}  // namespace internal

namespace internal
{

/** Declared, never defined: true for a pointer to a ProcessFunction or a type derived from one. */
template <typename F, typename... NamedArguments>
std::true_type
processFunctionBase(ProcessFunction<F, NamedArguments...> const *);

/** The fallback for anything else. */
std::false_type
processFunctionBase(void const *);

/** The reads() named argument of one block, the path \a Path, read under its last tag. */
template <typename Path>
using ReadsOne = Reads<ReadItem<AsTagPath<Path>, PathTag<Path>>>;

/** The reads() named argument of the blocks \a Paths, each read under its last tag. */
template <typename... Paths>
using ReadsOf = Reads<ReadItem<AsTagPath<Paths>, PathTag<Paths>>...>;

/** The writes() named argument of the blocks \a Paths. */
template <typename... Paths>
using WritesOf = Writes<AsTagPath<Paths>...>;

/** \returns whether the Jacobian that the function \a F returns for the input space \a In has, in the columns of the
 * input's block \a Name, the identity onto the output's block of that name and zeros in its other rows, whatever the
 * point: a function says so by a static member <tt>identityColumns<Name, In>()</tt>, and one that has none does not.
 * A step whose every block of the state read is so is the identity in the state's differences, which the propagation
 * then skips (ResolvedProcess::identityTransition()).
 */
template <typename F, typename Name, typename In>
[[nodiscard]] consteval bool
identityColumnsOf()
{
    if constexpr (requires { F::template identityColumns<Name, In>(); })
    {
        return F::template identityColumns<Name, In>();
    }
    else
    {
        return false;
    }
}

/** The function of a model that leaves its blocks as they are, \f$ y = x \f$, with the identity as
 * its Jacobian: RandomWalk's and Constant's.
 */
struct IdentityStep
{
    /** \returns whether the Jacobian's columns of the input's block \a Name are the identity onto the output's block of
     * that name and zero in its other rows (identityColumnsOf()): every block's are
     */
    template <typename Name, typename In>
    [[nodiscard]] static consteval bool
    identityColumns()
    {
        return true;
    }

    /** \returns \a x in \a outSpace, with the identity Jacobian over its differences */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    operator()(In const &, Out const & outSpace, X const & x, TimeScalar) const
    {
        using T = ScalarOf<X>;
        using JacobianMatrix = typename Moments<Out, TimeScalar>::MatrixType;
        Eigen::Index const n = differenceDimension(outSpace);
        return withJacobian(typename Moments<Out, T>::VectorType{x}, JacobianMatrix{JacobianMatrix::Identity(n, n)});
    }
};

/** The noise of a RandomWalk over a step: \f$ Q_c \, \Delta t \f$ over the block's differences. */
template <int Dimension, typename Scalar>
struct RandomWalkNoise
{
    Eigen::Matrix<Scalar, Dimension, Dimension> spectralDensity;  ///< \f$ Q_c \f$

    /** \returns \f$ Q_c \, \Delta t \f$ */
    template <typename Out, typename TimeScalar>
    [[nodiscard]] typename Moments<Out, TimeScalar>::MatrixType
    operator()(Out const &, TimeScalar dt) const
    {
        return typename Moments<Out, TimeScalar>::MatrixType{dt * spectralDensity.template cast<TimeScalar>()};
    }
};

/** \returns \f$ n! \f$, with \f$ 0! = 1 \f$, an integer, so that it converts exactly to any scalar */
[[nodiscard]] constexpr int
factorial(int n)
{
    return n <= 1 ? 1 : n * factorial(n - 1);
}

/** \returns \f$ \Delta t^k \f$ for each \f$ k < N \f$, by multiplication, which is cheaper than
 * \c std::pow for the small powers of a chain
 */
template <std::size_t N, typename TimeScalar>
[[nodiscard]] std::array<TimeScalar, N>
powersOf(TimeScalar dt)
{
    auto result = std::array<TimeScalar, N>{};
    result[0] = TimeScalar(1);
    for (std::size_t k = 1; k < N; ++k)
    {
        result[k] = result[k - 1] * dt;
    }
    return result;
}

/** The function of a Kinematic chain over the tags \a Tags, each block of dimension \a Dimension:
 * block \f$ i \f$ gains \f$ \Delta t^{j-i} / (j-i)! \f$ times each later block \f$ j \f$, with
 * the same coefficients on the identity as its Jacobian.
 */
template <int Dimension, typename... Tags>
struct KinematicStep
{
    static constexpr int Order = int(sizeof...(Tags));  ///< the number of blocks in the chain

    /** \returns the chain's step of \a x in \a outSpace, with its Jacobian over the differences */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    operator()(In const & inSpace, Out const & outSpace, X const & x, TimeScalar dt) const
    {
        using T = ScalarOf<X>;
        using Vector = typename Moments<Out, T>::VectorType;
        using JacobianMatrix = typename Moments<Out, TimeScalar>::MatrixType;
        auto const starts = std::array<Eigen::Index, sizeof...(Tags)>{blockRows<Tags>(inSpace).start...};
        auto const differenceStarts =
            std::array<Eigen::Index, sizeof...(Tags)>{differenceBlockRows<Tags>(outSpace).start...};
        auto const dtPowers = powersOf<sizeof...(Tags)>(dt);
        Eigen::Index const n = differenceDimension(outSpace);
        Vector y{x};
        JacobianMatrix jacobian = JacobianMatrix::Identity(n, n);
        for (int i = 0; i < Order; ++i)
        {
            for (int j = i + 1; j < Order; ++j)
            {
                TimeScalar const scale = dtPowers[std::size_t(j - i)] / TimeScalar(factorial(j - i));
                y.template segment<Dimension>(starts[std::size_t(i)]) +=
                    T(scale) * x.template segment<Dimension>(starts[std::size_t(j)]);
                jacobian
                    .template block<Dimension, Dimension>(
                        differenceStarts[std::size_t(i)],
                        differenceStarts[std::size_t(j)]
                    )
                    .diagonal()
                    .setConstant(scale);
            }
        }
        return withJacobian(std::move(y), std::move(jacobian));
    }
};

/** The noise of a Kinematic chain over a step: the exact discretization of white noise with
 * spectral density \f$ Q_c \f$ on the last derivative,
 * \f$ Q_{ij} = \Delta t^k / (k \, (N-1-i)! \, (N-1-j)!) \, Q_c \f$ with \f$ k = 2N - 1 - i - j \f$.
 */
template <int Dimension, typename Scalar, typename... Tags>
struct KinematicNoise
{
    static constexpr int Order = int(sizeof...(Tags));  ///< the number of blocks in the chain

    Eigen::Matrix<Scalar, Dimension, Dimension> spectralDensity;  ///< \f$ Q_c \f$

    /** \returns the denominator of the coefficient of \f$ \Delta t^k Q_c \f$ in noise block
     * \f$ Q_{ij} \f$, \f$ k \, (N-1-i)! \, (N-1-j)! \f$ with \f$ k = 2N - 1 - i - j \f$
     */
    [[nodiscard]] static constexpr int
    denominator(int i, int j)
    {
        return (2 * Order - 1 - i - j) * factorial(Order - 1 - i) * factorial(Order - 1 - j);
    }

    /** \returns \f$ Q \f$ over \a dt, over the differences of \a outSpace */
    template <typename Out, typename TimeScalar>
    [[nodiscard]] typename Moments<Out, TimeScalar>::MatrixType
    operator()(Out const & outSpace, TimeScalar dt) const
    {
        using Matrix = typename Moments<Out, TimeScalar>::MatrixType;
        auto const starts = std::array<Eigen::Index, sizeof...(Tags)>{differenceBlockRows<Tags>(outSpace).start...};
        auto const dtPowers = powersOf<2 * sizeof...(Tags)>(dt);
        Eigen::Index const n = differenceDimension(outSpace);
        Matrix q = Matrix::Zero(n, n);
        for (int i = 0; i < Order; ++i)
        {
            for (int j = 0; j < Order; ++j)
            {
                TimeScalar const scale = dtPowers[std::size_t(2 * Order - 1 - i - j)] / TimeScalar(denominator(i, j));
                q.template block<Dimension, Dimension>(starts[std::size_t(i)], starts[std::size_t(j)]) =
                    scale * spectralDensity.template cast<TimeScalar>();
            }
        }
        return q;
    }
};

/** The function of an OuProcess model: \f$ y = \phi x \f$ with \f$ \phi = e^{-\Delta t / \tau} \f$,
 * and \f$ \phi \f$ on the diagonal as its Jacobian.
 */
template <typename Scalar>
struct OuStep
{
    Scalar timeConstant;  ///< \f$ \tau \f$

    /** \returns \f$ \phi = e^{-\Delta t / \tau} \f$, in the scalar of \a dt */
    template <typename TimeScalar>
    [[nodiscard]] TimeScalar
    decay(TimeScalar dt) const
    {
        return Eigen::numext::exp(TimeScalar(-dt / TimeScalar(timeConstant)));
    }

    /** \returns the block decayed, with \f$ \phi I \f$ as its Jacobian */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    operator()(In const &, Out const & outSpace, X const & x, TimeScalar dt) const
    {
        using T = ScalarOf<X>;
        using JacobianMatrix = typename Moments<Out, TimeScalar>::MatrixType;
        TimeScalar const phi = decay(dt);
        Eigen::Index const n = differenceDimension(outSpace);
        return withJacobian(
            typename Moments<Out, T>::VectorType{T(phi) * x},
            JacobianMatrix{phi * JacobianMatrix::Identity(n, n)}
        );
    }
};

/** The noise of an OuProcess model over a step: \f$ \sigma^2 (1 - \phi^2) \f$ on each
 * coordinate.
 */
template <typename Scalar>
struct OuNoise
{
    Scalar timeConstant;  ///< \f$ \tau \f$
    Scalar variance;      ///< \f$ \sigma^2 \f$

    /** \returns \f$ \sigma^2 (1 - \phi^2) I \f$ over the differences of \a outSpace */
    template <typename Out, typename TimeScalar>
    [[nodiscard]] typename Moments<Out, TimeScalar>::MatrixType
    operator()(Out const & outSpace, TimeScalar dt) const
    {
        using Matrix = typename Moments<Out, TimeScalar>::MatrixType;
        TimeScalar const phi = Eigen::numext::exp(TimeScalar(-dt / TimeScalar(timeConstant)));
        Eigen::Index const n = differenceDimension(outSpace);
        return Matrix{TimeScalar(variance) * (1 - phi * phi) * Matrix::Identity(n, n)};
    }
};

/** The function of a Zero model: \f$ y = 0 \f$, with the zero matrix as its Jacobian. */
struct ZeroStep
{
    /** \returns zero in \a outSpace, with the zero Jacobian over its differences */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    operator()(In const &, Out const & outSpace, X const &, TimeScalar) const
    {
        using T = ScalarOf<X>;
        using JacobianMatrix = typename Moments<Out, TimeScalar>::MatrixType;
        Eigen::Index const n = differenceDimension(outSpace);
        return withJacobian(
            typename Moments<Out, T>::VectorType{zeros<T>(outSpace)},
            JacobianMatrix{JacobianMatrix::Zero(n, n)}
        );
    }
};

/** The noise of a Zero model, whatever the step: \f$ \sigma^2 \f$ on each coordinate. */
template <typename Scalar>
struct ZeroNoise
{
    Scalar variance;  ///< \f$ \sigma^2 \f$

    /** \returns \f$ \sigma^2 I \f$ over the differences of \a outSpace */
    template <typename Out, typename TimeScalar>
    [[nodiscard]] typename Moments<Out, TimeScalar>::MatrixType
    operator()(Out const & outSpace, TimeScalar) const
    {
        using Matrix = typename Moments<Out, TimeScalar>::MatrixType;
        Eigen::Index const n = differenceDimension(outSpace);
        return Matrix{TimeScalar(variance) * Matrix::Identity(n, n)};
    }
};

/** The block of one coordinate that a built-in model written with no path names, \a K counting its blocks from zero:
 * such a model, <tt>OuProcess<></tt>, is a piece of a ColoredNoise, which places it, and moves no state of its own
 * (decisions.md [colored-noise]).
 */
template <int K>
struct UnplacedBlock : Linear<1>
{};

/** Whether \a T is an UnplacedBlock. */
template <typename T>
inline constexpr bool isUnplacedBlock = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <int K>
inline constexpr bool isUnplacedBlock<UnplacedBlock<K>> = true;
/// \endcond

}  // namespace internal

/** \ingroup Models
 * \brief A model driven by white noise alone: \f$ x' = x \f$, with noise \f$ Q_c \, \Delta t \f$
 * on its differences.
 *
 * \a Path is a tag or a TagPath to a fixed-size block, such as a sensor bias. The spectral
 * density \f$ Q_c \f$ is a \f$ d \times d \f$ matrix over the block's differences, so it applies
 * as well to a block whose differences have another size than its values: a random walk on a
 * UnitQuaternion attitude holds the attitude and adds the noise to its rotation vector
 * (decisions.md [continuous-time-noise]). It is the exact discretization of a Wiener process. The model is affine in
 * its block and returns its Jacobian, the identity, so Linearized propagates it exactly without differentiating.
 * Written with no path, <tt>RandomWalk<>{q}</tt>, it is a piece of a ColoredNoise, with \f$ Q_c \f$ that of each
 * coordinate (decisions.md [colored-noise]).
 *
 * \a Scalar_ is the type of \f$ Q_c \f$. The step computes in the scalar of the step it is given,
 * the filter's, converting \f$ Q_c \f$ to it where the two differ.
 */
template <typename Path = internal::UnplacedBlock<0>, RealScalar Scalar_ = double>
class RandomWalk
    : public ProcessFunction<
          internal::IdentityStep,
          internal::ReadsOne<Path>,
          internal::WritesOf<Path>,
          Affine<internal::PathTag<Path>>,
          internal::DiscreteNoise<internal::RandomWalkNoise<
              internal::DifferenceSpaceOf<internal::PathTag<Path>>::type::FixedValueDimension,
              Scalar_>>>
{
    /** The space of the block's differences, which sets the dimension. */
    using Differences = typename internal::DifferenceSpaceOf<internal::PathTag<Path>>::type;

    static_assert(Differences::ValueDimensionStep == 0, "the block of a random walk must have a fixed size");

    /** The noise function. */
    using Noise = internal::RandomWalkNoise<Differences::FixedValueDimension, Scalar_>;

    /** The model this is. */
    using Base = ProcessFunction<
        internal::IdentityStep,
        internal::ReadsOne<Path>,
        internal::WritesOf<Path>,
        Affine<internal::PathTag<Path>>,
        internal::DiscreteNoise<Noise>>;

public:

    /** Dimension of the block's differences. */
    static constexpr int Dimension = Differences::FixedValueDimension;

    /** the scalar type of the spectral density */
    using Scalar = Scalar_;

    /** The spectral density's type: \f$ d \times d \f$ over the block's differences. */
    using SpectralDensityMatrix = Eigen::Matrix<Scalar_, Dimension, Dimension>;

    /** Spectral density \a spectralDensity on every axis, independently. */
    explicit RandomWalk(Scalar_ spectralDensity)
        : RandomWalk{SpectralDensityMatrix{spectralDensity * SpectralDensityMatrix::Identity()}}
    {}

    /** Spectral density matrix \a spectralDensity. */
    explicit RandomWalk(SpectralDensityMatrix const & spectralDensity)
        : Base{
              internal::IdentityStep{},
              internal::ReadsOne<Path>{},
              internal::WritesOf<Path>{},
              Affine<internal::PathTag<Path>>{},
              internal::DiscreteNoise<Noise>{Noise{spectralDensity}}
          }
    {}

    /** \returns the spectral density \f$ Q_c \f$ of the white noise on the block */
    [[nodiscard]] SpectralDensityMatrix const &
    spectralDensity() const
    {
        return this->template namedArgument<internal::NamedArgumentKind::discreteNoise>().function.spectralDensity;
    }
};

/** \ingroup Models
 * \brief A chain of two or more derivatives whose last one is driven by white noise: constant
 * velocity and constant acceleration.
 *
 * \a Paths name the chain in order, such as position and then velocity. Each is a tag or a
 * TagPath to a fixed-size block, and all have the same dimension \f$ d \f$. A chain adds one
 * block's value to another's, so each block's differences must have the size of its values. A
 * single block is a RandomWalk, which adds nothing and takes any block. Over a step
 * \f$ \Delta t \f$, block \f$ i \f$ of an \f$ N \f$-block chain moves by
 * \f$ x_i' = \sum_{j \ge i} \frac{\Delta t^{j-i}}{(j-i)!} x_j \f$, and the noise is
 * \f[ Q_{ij} = \frac{\Delta t^{k}}{k \, (N-1-i)! \, (N-1-j)!} \, Q_c, \qquad k = 2N - 1 - i - j, \f]
 * the exact discretization of white noise with spectral density \f$ Q_c \f$ (a \f$ d \times d \f$
 * matrix) on the last derivative. The model is affine in its blocks and returns its Jacobian, so
 * Linearized propagates it exactly without differentiating.
 *
 * These are the continuous white noise acceleration and jerk models of
 * \ref BarShalom2001 "Bar-Shalom, Li, and Kirubarajan (2001)", for any number of derivatives:
 * the closed form of the exact discretization (as given in
 * [Discretization](https://en.wikipedia.org/wiki/Discretization#Discretization_of_linear_state_space_models)),
 * \f$ \int_0^{\Delta t} e^{A s} G Q_c G^T e^{A^T s}\,ds \f$ for the chain's
 * nilpotent \f$ A \f$.
 *
 * \a Scalar_ is the type of \f$ Q_c \f$, and comes before the paths, as a type ending in a pack
 * takes it; the aliases take it last, \c double by default. The step computes in the scalar of the
 * step it is given, the filter's, converting \f$ Q_c \f$ to it where the two differ.
 *
 * \sa RandomWalk, ConstantVelocity, ConstantAcceleration
 */
template <RealScalar Scalar_, typename... Paths>
class Kinematic
    : public ProcessFunction<
          internal::KinematicStep<
              internal::PathTag<std::tuple_element_t<0, std::tuple<Paths...>>>::FixedValueDimension,
              internal::PathTag<Paths>...>,
          internal::ReadsOf<Paths...>,
          internal::WritesOf<Paths...>,
          Affine<internal::PathTag<Paths>...>,
          internal::DiscreteNoise<internal::KinematicNoise<
              internal::PathTag<std::tuple_element_t<0, std::tuple<Paths...>>>::FixedValueDimension,
              Scalar_,
              internal::PathTag<Paths>...>>>
{
    static_assert(sizeof...(Paths) > 1, "a kinematic chain needs at least two blocks; one block is a RandomWalk");

    /** The first block's space, which sets the dimension. */
    using First = internal::PathTag<std::tuple_element_t<0, std::tuple<Paths...>>>;

public:

    /** Number of blocks in the chain. */
    static constexpr int Order = int(sizeof...(Paths));

    /** Dimension of each block. */
    static constexpr int Dimension = First::FixedValueDimension;

    static_assert(
        ((internal::PathTag<Paths>::ValueDimensionStep == 0
          && internal::PathTag<Paths>::FixedValueDimension == Dimension)
         && ...),
        "the blocks of a kinematic chain must have the same fixed size"
    );

    static_assert(
        (internal::hasEqualSizes<internal::PathTag<Paths>> && ...),
        "the blocks of a kinematic chain must have differences of the same size as their values"
    );

    /** the scalar type of the spectral density */
    using Scalar = Scalar_;

    /** The spectral density's type: \f$ d \times d \f$ over the last derivative's coordinates. */
    using SpectralDensityMatrix = Eigen::Matrix<Scalar_, Dimension, Dimension>;

private:

    /** The step function. */
    using Step = internal::KinematicStep<Dimension, internal::PathTag<Paths>...>;

    /** The noise function. */
    using Noise = internal::KinematicNoise<Dimension, Scalar_, internal::PathTag<Paths>...>;

    /** The model this is. */
    using Base = ProcessFunction<
        Step,
        internal::ReadsOf<Paths...>,
        internal::WritesOf<Paths...>,
        Affine<internal::PathTag<Paths>...>,
        internal::DiscreteNoise<Noise>>;

public:

    /** Spectral density \a spectralDensity on every axis, independently. */
    explicit Kinematic(Scalar_ spectralDensity)
        : Kinematic{SpectralDensityMatrix{spectralDensity * SpectralDensityMatrix::Identity()}}
    {}

    /** Spectral density matrix \a spectralDensity. */
    explicit Kinematic(SpectralDensityMatrix const & spectralDensity)
        : Base{
              Step{},
              internal::ReadsOf<Paths...>{},
              internal::WritesOf<Paths...>{},
              Affine<internal::PathTag<Paths>...>{},
              internal::DiscreteNoise<Noise>{Noise{spectralDensity}}
          }
    {}

    /** \returns the spectral density \f$ Q_c \f$ of the white noise on the last derivative */
    [[nodiscard]] SpectralDensityMatrix const &
    spectralDensity() const
    {
        return this->template namedArgument<internal::NamedArgumentKind::discreteNoise>().function.spectralDensity;
    }
};

/** \ingroup Models
 * Constant velocity (white-noise acceleration): position moves by velocity times \f$ \Delta t \f$.
 */
template <typename Position, typename Velocity, RealScalar Scalar = double>
using ConstantVelocity = Kinematic<Scalar, Position, Velocity>;

/** \ingroup Models
 * Constant acceleration (white-noise jerk).
 */
template <typename Position, typename Velocity, typename Acceleration, RealScalar Scalar = double>
using ConstantAcceleration = Kinematic<Scalar, Position, Velocity, Acceleration>;

/** \ingroup Models
 * \brief The time constant \f$ \tau \f$ of an OuProcess model, named so that it cannot
 * be given in the place of its variance.
 */
template <RealScalar Scalar = double>
struct TimeConstant
{
    Scalar value;  ///< \f$ \tau \f$, positive, in the unit of the time steps
};

/** \ingroup Models
 * \brief The stationary variance \f$ \sigma^2 \f$ of an OuProcess or DampedOscillator model, named so that
 * it cannot be given in the place of its other parameters.
 */
template <RealScalar Scalar = double>
struct StationaryVariance
{
    Scalar value;  ///< \f$ \sigma^2 \f$, nonnegative
};

/** \ingroup Models
 * \brief The natural frequency \f$ \omega_0 \f$ of a DampedOscillator model, named so that it cannot be given in the
 * place of its damping ratio or its variance.
 */
template <RealScalar Scalar = double>
struct NaturalFrequency
{
    Scalar value;  ///< \f$ \omega_0 \f$, positive, in radians per unit of the time steps
};

/** \ingroup Models
 * \brief The damping ratio \f$ \zeta \f$ of a DampedOscillator model, named so that it cannot be given in the place of
 * its natural frequency or its variance.
 */
template <RealScalar Scalar = double>
struct DampingRatio
{
    Scalar value;  ///< \f$ \zeta \f$, positive: below 1 underdamped, 1 critically damped, above 1 overdamped
};

/// \cond DEDUCTION_GUIDES
template <typename Value>
    requires std::is_arithmetic_v<Value>
TimeConstant(Value) -> TimeConstant<internal::DeducedScalar<Value>>;

template <typename Value>
    requires std::is_arithmetic_v<Value>
StationaryVariance(Value) -> StationaryVariance<internal::DeducedScalar<Value>>;

template <typename Value>
    requires std::is_arithmetic_v<Value>
NaturalFrequency(Value) -> NaturalFrequency<internal::DeducedScalar<Value>>;

template <typename Value>
    requires std::is_arithmetic_v<Value>
DampingRatio(Value) -> DampingRatio<internal::DeducedScalar<Value>>;

/// \endcond

/** \ingroup Models
 * \brief An Ornstein-Uhlenbeck (first-order Gauss-Markov) process on each coordinate of the block
 * named by \a Path, such as a slowly varying sensor bias, about zero.
 *
 * With time constant \f$ \tau \f$ and stationary variance \f$ \sigma^2 \f$, a step
 * \f$ \Delta t \f$ gives \f$ x' = \phi x \f$ with \f$ \phi = e^{-\Delta t / \tau} \f$ and noise
 * \f$ \sigma^2 (1 - \phi^2) \f$ on each coordinate, the exact discretization of the
 * [Ornstein-Uhlenbeck process](https://en.wikipedia.org/wiki/Ornstein%E2%80%93Uhlenbeck_process),
 * the first-order Gauss-Markov process of \ref Gelb1974 "Gelb (1974)", that models slowly
 * varying sensor errors. The model is affine in its block and returns its Jacobian.
 *
 * \a Scalar_ is the type of \f$ \tau \f$ and \f$ \sigma^2 \f$. The step computes in the scalar of
 * the step it is given, as Kinematic's does. The two are given by name,
 * <tt>OuProcess<Bias>{TimeConstant{60.0}, StationaryVariance{0.25}}</tt>, since as two
 * numbers of one type they would swap silently. Each coordinate of the block takes the same
 * \f$ \tau \f$ and \f$ \sigma^2 \f$; coordinates that differ are blocks of their own (decisions.md
 * [continuous-time-noise]).
 *
 * A block that reverts to a mean, such as a bias that wanders about an unknown offset, is an
 * ouCascade() of this model and the mean, which may itself revert to another block. Written with no path,
 * <tt>OuProcess<>{...}</tt>, it is a piece of a ColoredNoise (decisions.md [colored-noise]).
 */
template <typename Path = internal::UnplacedBlock<0>, RealScalar Scalar_ = double>
class OuProcess
    : public ProcessFunction<
          internal::OuStep<Scalar_>,
          internal::ReadsOne<Path>,
          internal::WritesOf<Path>,
          Affine<internal::PathTag<Path>>,
          internal::DiscreteNoise<internal::OuNoise<Scalar_>>>
{
    /** The model this is. */
    using Base = ProcessFunction<
        internal::OuStep<Scalar_>,
        internal::ReadsOne<Path>,
        internal::WritesOf<Path>,
        Affine<internal::PathTag<Path>>,
        internal::DiscreteNoise<internal::OuNoise<Scalar_>>>;

public:

    /** the scalar type of the parameters */
    using Scalar = Scalar_;

    /** Time constant \a timeConstant and stationary variance \a variance. */
    OuProcess(TimeConstant<Scalar_> timeConstant, StationaryVariance<Scalar_> variance)
        : Base{
              internal::OuStep<Scalar_>{timeConstant.value},
              internal::ReadsOne<Path>{},
              internal::WritesOf<Path>{},
              Affine<internal::PathTag<Path>>{},
              internal::DiscreteNoise<internal::OuNoise<Scalar_>>{
                  internal::OuNoise<Scalar_>{timeConstant.value, variance.value}
              }
          }
    {
        EMRYS_FILTER_ASSERT(timeConstant.value > 0 && "the time constant must be positive");
        EMRYS_FILTER_ASSERT(variance.value >= 0 && "the variance must be nonnegative");
    }

    /** \returns the time constant \f$ \tau \f$ */
    [[nodiscard]] Scalar_
    timeConstant() const
    {
        return this->function().timeConstant;
    }

    /** \returns the stationary variance \f$ \sigma^2 \f$ */
    [[nodiscard]] Scalar_
    variance() const
    {
        return this->template namedArgument<internal::NamedArgumentKind::discreteNoise>().function.variance;
    }
};

/** \ingroup Models
 * \brief The block named by \a Path does not change, and has no process noise, such as a
 * fixed calibration parameter. The model is affine in its block and returns its Jacobian, the
 * identity. Written with no path, <tt>Constant<>{}</tt>, it is the bottom of an ouCascade() that is a piece of a
 * ColoredNoise (decisions.md [colored-noise]).
 */
template <typename Path = internal::UnplacedBlock<0>>
class Constant
    : public ProcessFunction<
          internal::IdentityStep,
          internal::ReadsOne<Path>,
          internal::WritesOf<Path>,
          Affine<internal::PathTag<Path>>>
{
    /** The model this is. */
    using Base = ProcessFunction<
        internal::IdentityStep,
        internal::ReadsOne<Path>,
        internal::WritesOf<Path>,
        Affine<internal::PathTag<Path>>>;

public:

    /** The model. */
    Constant()
        : Base{
              internal::IdentityStep{},
              internal::ReadsOne<Path>{},
              internal::WritesOf<Path>{},
              Affine<internal::PathTag<Path>>{}
          }
    {}
};

/** \ingroup Models
 * \brief The block named by \a Path is reset at every step to zero mean and variance
 * \f$ \sigma^2 \f$ on each coordinate, independent of the rest of the state: the block of a
 * switching model's mode in which the quantity is zero, such as the acceleration of a
 * constant-velocity mode beside a constant-acceleration one (decisions.md [unused-blocks]).
 *
 * A step gives \f$ x' = 0 \f$ with noise \f$ \sigma^2 I \f$, whatever \f$ \Delta t \f$: the limit
 * of OuProcess as \f$ \tau \to 0 \f$, for any positive step, where an
 * OuProcess model with a short \f$ \tau \f$ keeps \f$ e^{-\Delta t / \tau} \f$ of its
 * block and nearly holds it over a short step. The step also resets the block when
 * \f$ \Delta t = 0 \f$. The model reads its block, which it ignores, and is affine in it, with the
 * zero matrix as its Jacobian, so it cuts the block's covariance with the rest of the state.
 *
 * In a mode whose other models and measurements don't read the block, \f$ \sigma^2 \f$ changes
 * only what the mode hands to the others when the IMM mixes, and the variance of the block in the
 * merged estimate: a small one says that the quantity is zero in the mode, and a larger one, on
 * the scale of the quantity in the modes that use it, lets those modes take it up faster after a
 * switch. Every coordinate takes the same \f$ \sigma^2 \f$; coordinates that differ are blocks of
 * their own. The block's differences must have the size of its values, as a Linear block's do,
 * so that zero is a value of it. \a Scalar_ is the type of \f$ \sigma^2 \f$.
 *
 * \sa Constant, OuProcess
 */
template <typename Path, RealScalar Scalar_ = double>
class Zero
    : public ProcessFunction<
          internal::ZeroStep,
          internal::ReadsOne<Path>,
          internal::WritesOf<Path>,
          Affine<internal::PathTag<Path>>,
          internal::DiscreteNoise<internal::ZeroNoise<Scalar_>>>
{
    static_assert(
        internal::hasEqualSizes<internal::PathTag<Path>>,
        "the block of a Zero model must have differences of the same size as its values"
    );

    /** The model this is. */
    using Base = ProcessFunction<
        internal::ZeroStep,
        internal::ReadsOne<Path>,
        internal::WritesOf<Path>,
        Affine<internal::PathTag<Path>>,
        internal::DiscreteNoise<internal::ZeroNoise<Scalar_>>>;

public:

    /** the scalar type of the variance */
    using Scalar = Scalar_;

    /** Variance \a variance on each coordinate after every step. */
    explicit Zero(Scalar_ variance)
        : Base{
              internal::ZeroStep{},
              internal::ReadsOne<Path>{},
              internal::WritesOf<Path>{},
              Affine<internal::PathTag<Path>>{},
              internal::DiscreteNoise<internal::ZeroNoise<Scalar_>>{internal::ZeroNoise<Scalar_>{variance}}
          }
    {
        EMRYS_FILTER_ASSERT(variance >= 0 && "the variance must be nonnegative");
    }

    /** \returns the variance \f$ \sigma^2 \f$ */
    [[nodiscard]] Scalar_
    variance() const
    {
        return this->template namedArgument<internal::NamedArgumentKind::discreteNoise>().function.variance;
    }
};

namespace internal
{

/** The bottom of an OuCascade whose last layer reverts to zero. */
struct RevertsToZero
{};

/** The spectral density of the bottom of an OuCascade whose bottom has no noise. */
struct NoSpectralDensity
{};

/** Whether \a T is an OuProcess model, a layer of an ouCascade(). */
template <typename T>
inline constexpr bool isOuProcess = false;

/** An OuProcess model is one. */
template <typename P, typename S>
inline constexpr bool isOuProcess<OuProcess<P, S>> = true;

/** Whether \a T is a RandomWalk model. */
template <typename T>
inline constexpr bool isRandomWalk = false;

/** A RandomWalk model is one. */
template <typename P, typename S>
inline constexpr bool isRandomWalk<RandomWalk<P, S>> = true;

/** Whether \a T is a Constant model. */
template <typename T>
inline constexpr bool isConstant = false;

/** A Constant model is one. */
template <typename P>
inline constexpr bool isConstant<Constant<P>> = true;

/** The path of the block that the OuProcess or RandomWalk model \a T writes. */
template <typename T>
struct ModelPathOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename P, typename S>
struct ModelPathOf<OuProcess<P, S>>
{
    using type = P;
};

template <typename P, typename S>
struct ModelPathOf<RandomWalk<P, S>>
{
    using type = P;
};

/// \endcond

/** The path of the block that the model \a T writes (ModelPathOf). */
template <typename T>
using ModelPath = typename ModelPathOf<T>::type;

/** Whether the item \a T of an ouCascade() names no block: an OuProcess, RandomWalk, or Constant model written with
 * no path, the item of a cascade that is a piece of a ColoredNoise (decisions.md [colored-noise]).
 */
template <typename T>
inline constexpr bool isUnplacedItem = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename S>
inline constexpr bool isUnplacedItem<OuProcess<UnplacedBlock<0>, S>> = true;

template <typename S>
inline constexpr bool isUnplacedItem<RandomWalk<UnplacedBlock<0>, S>> = true;

template <>
inline constexpr bool isUnplacedItem<Constant<UnplacedBlock<0>>> = true;

/// \endcond

/** The bottom \a T of an ouCascade() whose items name no block, written on the block UnplacedBlock<K>, \a K the number
 * of layers, so that it ends in a tag of its own; any other bottom as it is.
 */
template <typename T, int K>
struct UnplacedBottomOf
{
    using type = T;  ///< the bottom as it is
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename S, int K>
struct UnplacedBottomOf<RandomWalk<UnplacedBlock<0>, S>, K>
{
    using type = RandomWalk<UnplacedBlock<K>, S>;
};

template <int K>
struct UnplacedBottomOf<Constant<UnplacedBlock<0>>, K>
{
    using type = Constant<UnplacedBlock<K>>;
};

/// \endcond

/** The path of layer \a I of an ouCascade() whose layer is the item \a Item: the UnplacedBlock of index \a I where the
 * items name no block, \a Unplaced, so that each layer ends in a tag of its own, and the item's own path otherwise.
 */
template <bool Unplaced, typename Item, std::size_t I>
using CascadeLayerPath = std::conditional_t<Unplaced, UnplacedBlock<int(I)>, ModelPath<Item>>;

/** \returns whether no two of \a Tags are the same type */
template <typename First, typename... Rest>
[[nodiscard]] consteval bool
distinctTags()
{
    if constexpr (sizeof...(Rest) == 0)
    {
        return true;
    }
    else
    {
        return (!std::is_same_v<First, Rest> && ...) && distinctTags<Rest...>();
    }
}

/** \returns the generator \f$ A \f$ of each coordinate of an OuCascade over \a Blocks blocks, of which
 * the first \a Layers are its layers with time constants \a timeConstants: \f$ A_{kk} = -1/\tau_k \f$ and
 * \f$ A_{k,k+1} = 1/\tau_k \f$ for each layer \f$ k \f$, and a last row of zeros for a bottom block, which holds still
 * but for its noise
 */
template <int Layers, int Blocks, typename TimeScalar, typename Scalar>
[[nodiscard]] Eigen::Matrix<TimeScalar, Blocks, Blocks>
ouGenerator(std::array<Scalar, std::size_t(Layers)> const & timeConstants)
{
    using Matrix = Eigen::Matrix<TimeScalar, Blocks, Blocks>;
    Matrix generator = Matrix::Zero();
    for (int k = 0; k < Layers; ++k)
    {
        TimeScalar const rate = TimeScalar(1) / TimeScalar(timeConstants[std::size_t(k)]);
        generator(k, k) = -rate;
        if (k + 1 < Blocks)
        {
            generator(k, k + 1) = rate;
        }
    }
    return generator;
}

/** The function of an OuCascade over the blocks read under \a Tags, its \a Layers layers and then its
 * bottom block where it has one, of which it writes the first \a Written: each block written moves by the transition
 * \f$ \Phi = e^{A \Delta t} \f$ of the cascade's generator (ouGenerator()),
 * \f$ y_i = \sum_{j \ge i} \Phi_{ij} x_j \f$, with \f$ \Phi_{ij} I \f$ in its columns of block \f$ j \f$ as its
 * Jacobian. One layer above a bottom block takes the closed form, \f$ \Phi_{00} = \phi = e^{-\Delta t / \tau} \f$ and
 * \f$ \Phi_{01} = 1 - \phi \f$.
 */
template <typename Scalar, int Layers, int Written, typename... Tags>
struct OuCascadeStep
{
    static constexpr int Blocks = int(sizeof...(Tags));  ///< the blocks read: the layers, then the bottom's

    std::array<Scalar, std::size_t(Layers)> timeConstants;  ///< \f$ \tau_k \f$ of each layer

    /** \returns the transition \f$ \Phi = e^{A \Delta t} \f$ of each coordinate over \a dt, in the scalar of \a dt */
    template <typename TimeScalar>
    [[nodiscard]] Eigen::Matrix<TimeScalar, Blocks, Blocks>
    transition(TimeScalar dt) const
    {
        using Matrix = Eigen::Matrix<TimeScalar, Blocks, Blocks>;
        if constexpr (Layers == 1 && Blocks == 2)
        {
            TimeScalar const phi = Eigen::numext::exp(TimeScalar(-dt / TimeScalar(timeConstants[0])));
            Matrix result = Matrix::Zero();
            result(0, 0) = phi;
            result(0, 1) = 1 - phi;
            result(1, 1) = 1;
            return result;
        }
        else
        {
            Matrix const scaled = dt * ouGenerator<Layers, Blocks, TimeScalar>(timeConstants);
            Matrix result = scaled.exp();
            return result;
        }
    }

    /** \returns the blocks written moved over \a dt, with their Jacobian over the input's differences */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    operator()(In const & inSpace, Out const & outSpace, X const & x, TimeScalar dt) const
    {
        using T = ScalarOf<X>;
        using JacobianMatrix = CrossMatrixOf<Out, In, TimeScalar>;
        using First = std::tuple_element_t<0, std::tuple<Tags...>>;
        constexpr int Values = rowsAtCompileTime<false, First>;
        constexpr int Differences = rowsAtCompileTime<true, First>;
        auto const phi = transition(dt);
        auto const in = std::array<BlockRows, std::size_t(Blocks)>{blockRows<Tags>(inSpace)...};
        auto const inDifferences = std::array<BlockRows, std::size_t(Blocks)>{differenceBlockRows<Tags>(inSpace)...};
        auto const [out, outDifferences] = [&]<std::size_t... I>(std::index_sequence<I...>) {
            return std::pair{
                std::array<BlockRows, std::size_t(Written)>{
                    blockRows<std::tuple_element_t<I, std::tuple<Tags...>>>(outSpace)...
                },
                std::array<BlockRows, std::size_t(Written)>{
                    differenceBlockRows<std::tuple_element_t<I, std::tuple<Tags...>>>(outSpace)...
                }
            };
        }(std::make_index_sequence<std::size_t(Written)>{});
        for (std::size_t j = 1; j < std::size_t(Blocks); ++j)
        {
            EMRYS_FILTER_ASSERT(
                in[j].size == in[0].size && "the blocks of an Ornstein-Uhlenbeck cascade have one size"
            );
        }
        typename Moments<Out, T>::VectorType y = zeros<T>(outSpace);
        JacobianMatrix jacobian = JacobianMatrix::Zero(differenceDimension(outSpace), differenceDimension(inSpace));
        for (std::size_t i = 0; i < std::size_t(Written); ++i)
        {
            for (std::size_t j = i; j < std::size_t(Blocks); ++j)
            {
                TimeScalar const coefficient = phi(Eigen::Index(i), Eigen::Index(j));
                middleRowsOf<Values>(y, out[i].start, out[i].size) +=
                    T(coefficient) * middleRowsOf<Values>(x, in[j].start, in[j].size);
                blockOf<Differences, Differences>(
                    jacobian,
                    outDifferences[i].start,
                    inDifferences[j].start,
                    outDifferences[i].size,
                    inDifferences[j].size
                )
                    .diagonal()
                    .setConstant(coefficient);
            }
        }
        return withJacobian(std::move(y), std::move(jacobian));
    }
};

/** The noise of an OuCascade over a step, over the blocks written under \a WrittenTags, of the
 * \a Blocks blocks of its generator: \f$ Q = G \otimes I + G_b \otimes Q_c \f$ by block, with \f$ G \f$ and
 * \f$ G_b \f$ the Gramians \f$ \int_0^{\Delta t} e^{A s} D e^{A^T s}\,ds \f$ of the generator \f$ A \f$
 * (ouGenerator()) for the layers' diffusion \f$ D = \operatorname{diag}(2 \sigma_k^2 / \tau_k) \f$ and
 * for a unit diffusion on a bottom that walks, with spectral density \f$ Q_c \f$, a matrix of \a SpectralDensity, or
 * NoSpectralDensity where the bottom has no noise.
 */
template <typename Scalar, int Layers, int Blocks, typename SpectralDensity, typename... WrittenTags>
struct OuCascadeNoise
{
    static constexpr int Written = int(sizeof...(WrittenTags));                         ///< the blocks written
    static constexpr bool Walks = !std::is_same_v<SpectralDensity, NoSpectralDensity>;  ///< the bottom has noise

    /// how many times a step is halved at most, past which the cascade has long forgotten where it started
    static constexpr int MaxHalvings = 128;

    std::array<Scalar, std::size_t(Layers)> timeConstants;           ///< \f$ \tau_k \f$ of each layer
    std::array<Scalar, std::size_t(Layers)> variances;               ///< \f$ \sigma_k^2 \f$ of each layer
    EMRYS_FILTER_NO_UNIQUE_ADDRESS SpectralDensity spectralDensity;  ///< \f$ Q_c \f$ of a bottom that walks

    /** \returns the Gramians \f$ G \f$ and \f$ G_b \f$ over \a dt, in the scalar of \a dt: one layer above a bottom
     * with no noise in the closed form \f$ G_{00} = \sigma^2 (1 - \phi^2) \f$; otherwise from Van Loan's exponential
     * over a step \f$ h = \Delta t / 2^j \f$ short beside the shortest time constant, doubled back \f$ j \f$ times
     */
    template <typename TimeScalar>
    [[nodiscard]] auto
    gramians(TimeScalar dt) const
    {
        using Small = Eigen::Matrix<TimeScalar, Blocks, Blocks>;
        Small layers = Small::Zero();
        Small bottom = Small::Zero();
        if constexpr (Layers == 1 && !Walks)
        {
            TimeScalar const phi = Eigen::numext::exp(TimeScalar(-dt / TimeScalar(timeConstants[0])));
            layers(0, 0) = TimeScalar(variances[0]) * (1 - phi * phi);
        }
        else
        {
            constexpr int Parts = Walks ? 3 : 2;
            using Large = Eigen::Matrix<TimeScalar, Parts * Blocks, Parts * Blocks>;
            Small const generator = ouGenerator<Layers, Blocks, TimeScalar>(timeConstants);
            Small diffusion = Small::Zero();
            TimeScalar rate = 0;
            TimeScalar largest = 0;
            for (std::size_t k = 0; k < std::size_t(Layers); ++k)
            {
                TimeScalar const layerRate = TimeScalar(1) / TimeScalar(timeConstants[k]);
                diffusion(Eigen::Index(k), Eigen::Index(k)) = 2 * TimeScalar(variances[k]) * layerRate;
                rate = Eigen::numext::maxi(rate, layerRate);
                largest = Eigen::numext::maxi(largest, diffusion(Eigen::Index(k), Eigen::Index(k)));
            }
            // The Gramian is linear in the diffusion, so each diffusion enters Van Loan's matrix scaled to the rate of
            // the fastest layer, as large as the generator, and its Gramian is scaled back after.
            TimeScalar const layerScale = largest > 0 ? largest / rate : TimeScalar(1);
            // Over a step short beside the fastest layer, e^{-A h} in Van Loan's matrix stays near the identity, where
            // over a long step it would grow as e^{dt / tau} and leave the noise in its rounding.
            TimeScalar h = dt;
            int halvings = 0;
            while (rate * h > TimeScalar(0.5) && halvings < MaxHalvings)
            {
                h /= 2;
                ++halvings;
            }
            Large c = Large::Zero();
            c.template block<Blocks, Blocks>(0, 0) = -h * generator;
            c.template block<Blocks, Blocks>(0, Blocks) = (h / layerScale) * diffusion;
            c.template block<Blocks, Blocks>(Blocks, Blocks) = h * generator.transpose();
            if constexpr (Walks)
            {
                c(Blocks - 1, 3 * Blocks - 1) = h * rate;
                c.template block<Blocks, Blocks>(2 * Blocks, 2 * Blocks) = h * generator.transpose();
            }
            Large const e = c.exp();
            Small phi = e.template block<Blocks, Blocks>(Blocks, Blocks).transpose();
            layers = layerScale * (phi * e.template block<Blocks, Blocks>(0, Blocks));
            if constexpr (Walks)
            {
                bottom = (phi * e.template block<Blocks, Blocks>(0, 2 * Blocks)) / rate;
            }
            // Two steps of h compose into one of 2h: Q(2h) = Q(h) + Phi(h) Q(h) Phi(h)^T, a sum of positive
            // semidefinite terms.
            for (int i = 0; i < halvings; ++i)
            {
                layers += phi * layers * phi.transpose();
                if constexpr (Walks)
                {
                    bottom += phi * bottom * phi.transpose();
                }
                phi = phi * phi;
            }
            Small const symmetricLayers = (layers + layers.transpose()) / TimeScalar(2);
            layers = symmetricLayers;
            if constexpr (Walks)
            {
                Small const symmetricBottom = (bottom + bottom.transpose()) / TimeScalar(2);
                bottom = symmetricBottom;
            }
        }
        return std::pair{layers, bottom};
    }

    /** \returns \f$ Q \f$ over \a dt, over the differences of \a outSpace */
    template <typename Out, typename TimeScalar>
    [[nodiscard]] typename Moments<Out, TimeScalar>::MatrixType
    operator()(Out const & outSpace, TimeScalar dt) const
    {
        using Matrix = typename Moments<Out, TimeScalar>::MatrixType;
        using First = std::tuple_element_t<0, std::tuple<WrittenTags...>>;
        constexpr int Differences = rowsAtCompileTime<true, First>;
        [[maybe_unused]] auto const [layers, bottom] = gramians(dt);
        auto const rows = std::array<BlockRows, std::size_t(Written)>{differenceBlockRows<WrittenTags>(outSpace)...};
        Eigen::Index const n = differenceDimension(outSpace);
        Matrix q = Matrix::Zero(n, n);
        for (std::size_t i = 0; i < std::size_t(Written); ++i)
        {
            for (std::size_t j = 0; j < std::size_t(Written); ++j)
            {
                blockOf<Differences, Differences>(q, rows[i].start, rows[j].start, rows[i].size, rows[j].size)
                    .diagonal()
                    .setConstant(layers(Eigen::Index(i), Eigen::Index(j)));
                if constexpr (Walks)
                {
                    blockOf<Differences, Differences>(q, rows[i].start, rows[j].start, rows[i].size, rows[j].size) +=
                        bottom(Eigen::Index(i), Eigen::Index(j)) * spectralDensity.template cast<TimeScalar>();
                }
            }
        }
        return q;
    }
};

/** What the bottom \a Bottom of an OuCascade adds to its layers' paths: the paths read and written, each
 * a template of the layers' paths, and the spectral density of its noise.
 */
template <typename Bottom>
struct OuBottom;

/// \cond INTERNAL_SPECIALIZATIONS
template <>
struct OuBottom<RevertsToZero>
{
    template <typename... Paths>
    using Read = std::tuple<Paths...>;

    template <typename... Paths>
    using Written = std::tuple<Paths...>;

    using SpectralDensity = NoSpectralDensity;
};

template <typename... Tags>
struct OuBottom<TagPath<Tags...>>
{
    template <typename... Paths>
    using Read = std::tuple<Paths..., TagPath<Tags...>>;

    template <typename... Paths>
    using Written = std::tuple<Paths...>;

    using SpectralDensity = NoSpectralDensity;
};

template <typename P>
struct OuBottom<Constant<P>>
{
    template <typename... Paths>
    using Read = std::tuple<Paths..., P>;

    template <typename... Paths>
    using Written = std::tuple<Paths..., P>;

    using SpectralDensity = NoSpectralDensity;
};

template <typename P, typename S>
struct OuBottom<RandomWalk<P, S>>
{
    template <typename... Paths>
    using Read = std::tuple<Paths..., P>;

    template <typename... Paths>
    using Written = std::tuple<Paths..., P>;

    using SpectralDensity = typename RandomWalk<P, S>::SpectralDensityMatrix;
};

/// \endcond

/** The step, noise, reads(), writes(), and affine() of an OuCascade of \a Layers layers in \a Scalar,
 * reading the paths of the tuple \a Read and writing those of \a Written, with a bottom whose noise has the spectral
 * density \a SpectralDensity.
 */
template <typename Scalar, typename SpectralDensity, int Layers, typename Read, typename Written>
struct OuCascadeParts;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Scalar, typename SpectralDensity, int Layers, typename... Read, typename... Written>
struct OuCascadeParts<Scalar, SpectralDensity, Layers, std::tuple<Read...>, std::tuple<Written...>>
{
    using First = PathTag<std::tuple_element_t<0, std::tuple<Read...>>>;

    static_assert(
        (isLinear<PathTag<Read>> && ...),
        "the blocks of an Ornstein-Uhlenbeck cascade are linear spaces, whose values add, since the cascade moves each "
        "by "
        "a sum of the blocks below it"
    );
    static_assert(
        ((valueDimensionAtCompileTime<PathTag<Read>> == valueDimensionAtCompileTime<First>
          && maxValueDimensionAtCompileTime<PathTag<Read>> == maxValueDimensionAtCompileTime<First>)
         && ...),
        "the blocks of an Ornstein-Uhlenbeck cascade have one size"
    );
    static_assert(
        distinctTags<PathTag<Read>...>(),
        "the blocks of an Ornstein-Uhlenbeck cascade end in different tags, since the cascade reads each under its "
        "last tag"
    );

    using Step = OuCascadeStep<Scalar, Layers, int(sizeof...(Written)), PathTag<Read>...>;
    using Noise = OuCascadeNoise<Scalar, Layers, int(sizeof...(Read)), SpectralDensity, PathTag<Written>...>;
    using ReadsType = ReadsOf<Read...>;
    using WritesType = WritesOf<Written...>;
    using AffineArgument = Affine<PathTag<Read>...>;
};

/// \endcond

/** The parts of the OuCascade in \a Scalar with the bottom \a Bottom and the layers \a Paths. */
template <typename Scalar, typename Bottom, typename... Paths>
using OuCascadeForm = OuCascadeParts<
    Scalar,
    typename OuBottom<Bottom>::SpectralDensity,
    int(sizeof...(Paths)),
    typename OuBottom<Bottom>::template Read<Paths...>,
    typename OuBottom<Bottom>::template Written<Paths...>>;

}  // namespace internal

/** \ingroup Models
 * \brief A cascade of Ornstein-Uhlenbeck blocks, each reverting to the next, discretized exactly as one process: what
 * ouCascade() returns, whose type a user never spells.
 *
 * Layer \f$ k \f$, the block named by the \f$ k \f$-th of \a Paths, with time constant \f$ \tau_k \f$ and variance
 * \f$ \sigma_k^2 \f$, moves on each coordinate by
 * \f[ dx_k = \tfrac{1}{\tau_k} (x_{k+1} - x_k)\,dt + \sqrt{2 \sigma_k^2 / \tau_k}\,dW_k, \f]
 * so that \f$ \sigma_k^2 \f$ is its stationary variance about the next block held fixed, as an OuProcess
 * model's is about zero. The block after the last layer is its \a Bottom: zero (internal::RevertsToZero); a block that
 * the cascade reads and does not write, named by a TagPath, from the state where the state has it and otherwise an
 * input of the call; or a block that the cascade writes, as the RandomWalk or Constant model \a Bottom does, with
 * \f$ dx_b = dW_b \f$ of spectral density \f$ Q_c \f$ or \f$ dx_b = 0 \f$.
 *
 * Together the blocks' coordinates are a multivariate
 * [Ornstein-Uhlenbeck process](https://en.wikipedia.org/wiki/Ornstein%E2%80%93Uhlenbeck_process),
 * \f$ dX = A X\,dt + B\,dW \f$, with \f$ A \f$ upper bidiagonal, \f$ A_{kk} = -1/\tau_k \f$ and
 * \f$ A_{k,k+1} = 1/\tau_k \f$. Over a step \f$ \Delta t \f$ the transition is \f$ \Phi = e^{A \Delta t} \f$ and the
 * noise \f$ \int_0^{\Delta t} e^{A s} B B^T e^{A^T s}\,ds \f$, from one exponential of the block matrix of
 * \ref VanLoan1978 "Van Loan (1978)", both exact, so the noise of each block includes what the blocks below it add over
 * the step, and the blocks' noises are correlated. Van Loan's matrix holds \f$ e^{-A \Delta t} \f$, which grows as
 * \f$ e^{\Delta t / \tau} \f$ and over a step long beside a time constant leaves the noise in its rounding, so the
 * exponential is taken over \f$ h = \Delta t / 2^j \le \tau_{\min} / 2 \f$ and doubled back \f$ j \f$ times, as two
 * steps of the process compose into one: \f$ Q(2h) = Q(h) + \Phi(h) Q(h) \Phi(h)^T \f$. One layer above a block that
 * it reads or that holds still takes the closed forms, \f$ x' = \phi x + (1 - \phi) m \f$ with
 * \f$ \phi = e^{-\Delta t / \tau} \f$ and noise \f$ \sigma^2 (1 - \phi^2) \f$.
 *
 * The model is affine in every block it reads, with \f$ \Phi_{ij} I \f$ as its Jacobian. The blocks are linear spaces
 * of one size, each ending in its own tag, and \a Scalar_ is the type of the parameters, the layers' and the random
 * walk's. The step computes in the scalar of the step it is given, as OuProcess's does.
 *
 * \sa ouCascade(), OuProcess
 */
template <RealScalar Scalar_, typename Bottom, typename... Paths>
class OuCascade
    : public ProcessFunction<
          typename internal::OuCascadeForm<Scalar_, Bottom, Paths...>::Step,
          typename internal::OuCascadeForm<Scalar_, Bottom, Paths...>::ReadsType,
          typename internal::OuCascadeForm<Scalar_, Bottom, Paths...>::WritesType,
          typename internal::OuCascadeForm<Scalar_, Bottom, Paths...>::AffineArgument,
          internal::DiscreteNoise<typename internal::OuCascadeForm<Scalar_, Bottom, Paths...>::Noise>>
{
    /** The step, noise, reads(), writes(), and affine() of the cascade. */
    using Form = internal::OuCascadeForm<Scalar_, Bottom, Paths...>;

    /** The model this is. */
    using Base = ProcessFunction<
        typename Form::Step,
        typename Form::ReadsType,
        typename Form::WritesType,
        typename Form::AffineArgument,
        internal::DiscreteNoise<typename Form::Noise>>;

public:

    /** the scalar type of the parameters */
    using Scalar = Scalar_;

    /** Number of layers. */
    static constexpr int Layers = int(sizeof...(Paths));

    /** The spectral density's type: that of the RandomWalk at the bottom, or internal::NoSpectralDensity. */
    using SpectralDensityMatrix = typename internal::OuBottom<Bottom>::SpectralDensity;

    /** Time constants \a timeConstants and variances \a variances of the layers in order, over a bottom with no
     * noise.
     */
    OuCascade(
        std::array<Scalar_, std::size_t(Layers)> const & timeConstants,
        std::array<Scalar_, std::size_t(Layers)> const & variances
    )
        requires(!internal::isRandomWalk<Bottom>)
        : OuCascade{timeConstants, variances, SpectralDensityMatrix{}, std::in_place}
    {}

    /** Time constants \a timeConstants and variances \a variances of the layers in order, over a RandomWalk at the
     * bottom of spectral density \a spectralDensity.
     */
    OuCascade(
        std::array<Scalar_, std::size_t(Layers)> const & timeConstants,
        std::array<Scalar_, std::size_t(Layers)> const & variances,
        SpectralDensityMatrix const & spectralDensity
    )
        requires(internal::isRandomWalk<Bottom>)
        : OuCascade{timeConstants, variances, spectralDensity, std::in_place}
    {}

private:

    /** The constructor of every parameter, which the public constructors delegate to. */
    OuCascade(
        std::array<Scalar_, std::size_t(Layers)> const & timeConstants,
        std::array<Scalar_, std::size_t(Layers)> const & variances,
        SpectralDensityMatrix const & spectralDensity,
        std::in_place_t
    )
        : Base{
              typename Form::Step{timeConstants},
              typename Form::ReadsType{},
              typename Form::WritesType{},
              typename Form::AffineArgument{},
              internal::DiscreteNoise<typename Form::Noise>{
                  typename Form::Noise{timeConstants, variances, spectralDensity}
              }
          }
    {
        for (std::size_t k = 0; k < std::size_t(Layers); ++k)
        {
            EMRYS_FILTER_ASSERT(timeConstants[k] > 0 && "the time constant must be positive");
            EMRYS_FILTER_ASSERT(variances[k] >= 0 && "the variance must be nonnegative");
        }
    }

public:

    /** \returns the time constants \f$ \tau_k \f$ of the layers, in order */
    [[nodiscard]] std::array<Scalar_, std::size_t(Layers)> const &
    timeConstants() const
    {
        return this->function().timeConstants;
    }

    /** \returns the variances \f$ \sigma_k^2 \f$ of the layers about the next block, in order */
    [[nodiscard]] std::array<Scalar_, std::size_t(Layers)> const &
    variances() const
    {
        return this->template namedArgument<internal::NamedArgumentKind::discreteNoise>().function.variances;
    }

    /** \returns the spectral density \f$ Q_c \f$ of the RandomWalk at the bottom */
    [[nodiscard]] SpectralDensityMatrix const &
    spectralDensity() const
        requires(internal::isRandomWalk<Bottom>)
    {
        return this->template namedArgument<internal::NamedArgumentKind::discreteNoise>().function.spectralDensity;
    }
};

/** \ingroup Combinators
 * \returns the OuCascade of \a items: each OuProcess model a layer that reverts to the block of
 * the item after it, all discretized exactly as one process (decisions.md [continuous-time-noise]).
 *
 * The last item says what the last layer reverts to: zero, where it is an OuProcess model too; the block that
 * a path names, <tt>path<Offset></tt>, read from the state where the state has it and otherwise an input of the call,
 * <tt>sure<Offset>(m)</tt> or a %Gaussian over it; or the block of a RandomWalk or a Constant model, which the cascade
 * then writes as that model would.
 *
 * \code
 * auto const bias = ouCascade(
 *     OuProcess<Bias>{TimeConstant{60.0}, StationaryVariance{0.25}},
 *     OuProcess<Drift>{TimeConstant{600.0}, StationaryVariance{0.04}},
 *     RandomWalk<Offset>{1e-6});
 * \endcode
 *
 * A path holds its block fixed over the step, which is exact where the block is an input of the call or a block that
 * Constant writes. Where another model moves it, such as a RandomWalk beside the cascade in a blockwise(), the step is
 * right only to first order in \f$ \Delta t / \tau \f$, and the model that moves the block belongs in the cascade.
 *
 * Items written with no path, <tt>ouCascade(OuProcess<>{...}, OuProcess<>{...}, RandomWalk<>{q})</tt>, make a cascade
 * that is a piece of a ColoredNoise, whose type is OuCascadeOf: its last item is an OuProcess, RandomWalk, or Constant
 * model with no path too, and the items either all name their blocks or none does (decisions.md [colored-noise]).
 */
template <typename... Items>
[[nodiscard]] auto
ouCascade(Items const &... items)
{
    using List = std::tuple<Items...>;
    constexpr std::size_t Count = sizeof...(Items);
    if constexpr (Count < 2)
    {
        static_assert(
            internal::alwaysFalse<List>,
            "an Ornstein-Uhlenbeck cascade takes two items at least, a layer and what it reverts to; one "
            "OuProcess "
            "model alone reverts to zero"
        );
        return internal::RevertsToZero{};
    }
    else
    {
        using Last = std::tuple_element_t<Count - 1, List>;
        constexpr bool ToZero = internal::isOuProcess<Last>;
        constexpr std::size_t Layers = ToZero ? Count : Count - 1;
        constexpr bool layersAreModels = []<std::size_t... I>(std::index_sequence<I...>) {
            return (internal::isOuProcess<std::tuple_element_t<I, List>> && ...);
        }(std::make_index_sequence<Count - 1>{});
        if constexpr (!layersAreModels)
        {
            static_assert(
                internal::alwaysFalse<List>,
                "each item of an Ornstein-Uhlenbeck cascade but the last is an OuProcess model, a layer that "
                "reverts to the block of the next item"
            );
            return internal::RevertsToZero{};
        }
        else if constexpr (!ToZero && !internal::isTagPath<Last> && !internal::isRandomWalk<Last>
                           && !internal::isConstant<Last>)
        {
            static_assert(
                internal::alwaysFalse<List>,
                "the last item of an Ornstein-Uhlenbeck cascade is an OuProcess model, which reverts to zero, a "
                "path<Mean> to a block read, or a RandomWalk or Constant model, which the cascade writes"
            );
            return internal::RevertsToZero{};
        }
        else
        {
            using Scalar = typename std::tuple_element_t<0, List>::Scalar;
            constexpr bool layersShareScalar = []<std::size_t... I>(std::index_sequence<I...>) {
                return (std::is_same_v<typename std::tuple_element_t<I, List>::Scalar, Scalar> && ...);
            }(std::make_index_sequence<Layers>{});
            constexpr bool bottomSharesScalar = [] {
                if constexpr (internal::isRandomWalk<Last>)
                {
                    return std::is_same_v<typename Last::Scalar, Scalar>;
                }
                else
                {
                    return true;
                }
            }();
            constexpr bool Unplaced = (internal::isUnplacedItem<Items> && ...);
            constexpr bool Placed = ((!internal::isUnplacedItem<Items>) && ...);
            if constexpr (!layersShareScalar || !bottomSharesScalar)
            {
                static_assert(
                    internal::alwaysFalse<List>,
                    "the models of an Ornstein-Uhlenbeck cascade take one scalar"
                );
                return internal::RevertsToZero{};
            }
            else if constexpr (!Unplaced && !Placed)
            {
                static_assert(
                    internal::alwaysFalse<List>,
                    "the items of an Ornstein-Uhlenbeck cascade all name their blocks, or none does, as in a cascade "
                    "that is a piece of a ColoredNoise"
                );
                return internal::RevertsToZero{};
            }
            else
            {
                using Bottom = std::conditional_t<
                    ToZero,
                    internal::RevertsToZero,
                    typename internal::UnplacedBottomOf<Last, int(Layers)>::type>;
                auto const all = std::forward_as_tuple(items...);
                return [&]<std::size_t... I>(std::index_sequence<I...>) {
                    using Cascade = OuCascade<
                        Scalar,
                        Bottom,
                        internal::CascadeLayerPath<Unplaced, std::tuple_element_t<I, List>, I>...>;
                    auto const timeConstants = std::array<Scalar, Layers>{std::get<I>(all).timeConstant()...};
                    auto const variances = std::array<Scalar, Layers>{std::get<I>(all).variance()...};
                    if constexpr (internal::isRandomWalk<Last>)
                    {
                        return Cascade{timeConstants, variances, std::get<Count - 1>(all).spectralDensity()};
                    }
                    else
                    {
                        return Cascade{timeConstants, variances};
                    }
                }(std::make_index_sequence<Layers>{});
            }
        }
    }
}

/** \ingroup Models
 * \brief The type of the ouCascade() of items of the types \a Items: the kind that the states of a ColoredNoise list
 * for a cascade of items written with no path, <tt>OuCascadeOf<OuProcess<>, OuProcess<>, RandomWalk<>></tt>, since an
 * OuCascade's own template arguments are not its items (decisions.md [colored-noise]).
 */
template <typename... Items>
using OuCascadeOf = decltype(ouCascade(std::declval<Items const &>()...));

namespace internal
{

/** \returns the transition \f$ \Phi = e^{F \Delta t} \f$ over \a dt, in the scalar of \a dt, of each coordinate of a
 * DampedOscillator with natural frequency \a naturalFrequency \f$ \omega_0 \f$ and damping ratio \a dampingRatio
 * \f$ \zeta \f$:
 * \f[ \Phi = e^{-a \Delta t} \begin{bmatrix} c + a s & s \\ -\omega_0^2 s & c - a s \end{bmatrix}, \f]
 * with \f$ a = \zeta \omega_0 \f$, \f$ c = \cos \omega_d \Delta t \f$, and \f$ s = \sin(\omega_d \Delta t) / \omega_d
 * \f$ for \f$ \omega_d^2 = \omega_0^2 (1 - \zeta^2) \f$; with \f$ \omega_d^2 < 0 \f$, \f$ \cosh \f$ and \f$ \sinh \f$
 * of
 * \f$ \sqrt{-\omega_d^2}\,\Delta t \f$, and near \f$ \omega_d^2 \Delta t^2 = 0 \f$, from either side, their series in
 * \f$ \omega_d^2 \Delta t^2 \f$, in which \f$ c \f$ and \f$ s \f$ are analytic
 */
template <typename TimeScalar, typename Scalar>
[[nodiscard]] Eigen::Matrix<TimeScalar, 2, 2>
oscillatorTransition(Scalar naturalFrequency, Scalar dampingRatio, TimeScalar dt)
{
    TimeScalar const w0 = TimeScalar(naturalFrequency);
    TimeScalar const zeta = TimeScalar(dampingRatio);
    TimeScalar const a = zeta * w0;
    // 1 - zeta^2 as (1 - zeta)(1 + zeta), which keeps its digits near critical damping
    TimeScalar const u = w0 * w0 * (1 - zeta) * (1 + zeta) * dt * dt;
    TimeScalar cosine;  // e^{-a dt} c
    TimeScalar sine;    // e^{-a dt} s
    if (Eigen::numext::abs(u) <= TimeScalar(0.25))
    {
        // c = sum_k (-u)^k / (2k)! and s / dt = sum_k (-u)^k / (2k + 1)!, by Horner's rule through k = 7; with
        // |u| <= 1/4 the first term left out is below 10^-18 of the sum.
        TimeScalar c = 1;
        TimeScalar s = 1;
        for (int k = 7; k >= 1; --k)
        {
            c = 1 - u * c / TimeScalar((2 * k - 1) * (2 * k));
            s = 1 - u * s / TimeScalar((2 * k) * (2 * k + 1));
        }
        TimeScalar const decay = Eigen::numext::exp(TimeScalar(-a * dt));
        cosine = decay * c;
        sine = decay * s * dt;
    }
    else if (u > 0)
    {
        TimeScalar const wd = w0 * Eigen::numext::sqrt(TimeScalar((1 - zeta) * (1 + zeta)));
        TimeScalar const decay = Eigen::numext::exp(TimeScalar(-a * dt));
        cosine = decay * Eigen::numext::cos(TimeScalar(wd * dt));
        sine = decay * Eigen::numext::sin(TimeScalar(wd * dt)) / wd;
    }
    else
    {
        // e^{-a dt} cosh(r dt) and e^{-a dt} sinh(r dt) / r as sums of the two poles' exponentials, which neither
        // overflow over a long step; the slow pole r - a = -w0 / (zeta + sqrt(zeta^2 - 1)), without the difference of
        // two nearly equal numbers.
        TimeScalar const root = Eigen::numext::sqrt(TimeScalar((zeta - 1) * (zeta + 1)));
        TimeScalar const r = w0 * root;
        TimeScalar const slow = Eigen::numext::exp(TimeScalar(-w0 * dt / (zeta + root)));
        TimeScalar const fast = Eigen::numext::exp(TimeScalar(-(a + r) * dt));
        cosine = (slow + fast) / 2;
        sine = (slow - fast) / (2 * r);
    }
    Eigen::Matrix<TimeScalar, 2, 2> result;
    result << cosine + a * sine, sine, -w0 * w0 * sine, cosine - a * sine;
    return result;
}

/** \returns the noise over \a dt, in the scalar of \a dt, of each coordinate of a DampedOscillator with natural
 * frequency \a naturalFrequency, damping ratio \a dampingRatio, and stationary variance \a variance:
 * \f$ Q = P_\infty - \Phi P_\infty \Phi^T \f$, (6.71) of \ref Sarkka2019 "Särkkä and Solin (2019)", for the
 * stationary covariance \f$ P_\infty = \operatorname{diag}(\sigma^2, \omega_0^2 \sigma^2) \f$, symmetrized. Over a step
 * short beside \f$ 1 / \omega_0 \f$, the value's entry, of the order of \f$ \zeta (\omega_0 \Delta t)^3 \sigma^2 \f$,
 * keeps only the absolute accuracy of the rounding of \f$ \sigma^2 \f$ (#163).
 */
template <typename TimeScalar, typename Scalar>
[[nodiscard]] Eigen::Matrix<TimeScalar, 2, 2>
oscillatorNoise(Scalar naturalFrequency, Scalar dampingRatio, Scalar variance, TimeScalar dt)
{
    using Matrix = Eigen::Matrix<TimeScalar, 2, 2>;
    TimeScalar const w0 = TimeScalar(naturalFrequency);
    Matrix stationary = Matrix::Zero();
    stationary(0, 0) = TimeScalar(variance);
    stationary(1, 1) = w0 * w0 * TimeScalar(variance);
    Matrix const phi = oscillatorTransition(naturalFrequency, dampingRatio, dt);
    Matrix const noise = stationary - phi * stationary * phi.transpose();
    return (noise + noise.transpose()) / TimeScalar(2);
}

/** The function of a DampedOscillator over its value and rate blocks under \a ValueTag and \a RateTag: each coordinate
 * moves by oscillatorTransition(), with \f$ \Phi_{ij} I \f$ in its block \f$ (i, j) \f$ as its Jacobian.
 */
template <typename Scalar, typename ValueTag, typename RateTag>
struct DampedOscillatorStep
{
    Scalar naturalFrequency;  ///< \f$ \omega_0 \f$
    Scalar dampingRatio;      ///< \f$ \zeta \f$

    /** \returns the value and rate moved over \a dt, with their Jacobian over the input's differences */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    operator()(In const & inSpace, Out const & outSpace, X const & x, TimeScalar dt) const
    {
        using T = ScalarOf<X>;
        using JacobianMatrix = CrossMatrixOf<Out, In, TimeScalar>;
        constexpr int Values = rowsAtCompileTime<false, ValueTag>;
        constexpr int Differences = rowsAtCompileTime<true, ValueTag>;
        auto const phi = oscillatorTransition(naturalFrequency, dampingRatio, dt);
        auto const in = std::array<BlockRows, 2>{blockRows<ValueTag>(inSpace), blockRows<RateTag>(inSpace)};
        auto const inDifferences =
            std::array<BlockRows, 2>{differenceBlockRows<ValueTag>(inSpace), differenceBlockRows<RateTag>(inSpace)};
        auto const out = std::array<BlockRows, 2>{blockRows<ValueTag>(outSpace), blockRows<RateTag>(outSpace)};
        auto const outDifferences =
            std::array<BlockRows, 2>{differenceBlockRows<ValueTag>(outSpace), differenceBlockRows<RateTag>(outSpace)};
        EMRYS_FILTER_ASSERT(in[1].size == in[0].size && "the value and the rate of a damped oscillator have one size");
        typename Moments<Out, T>::VectorType y = zeros<T>(outSpace);
        JacobianMatrix jacobian = JacobianMatrix::Zero(differenceDimension(outSpace), differenceDimension(inSpace));
        for (std::size_t i = 0; i < 2; ++i)
        {
            for (std::size_t j = 0; j < 2; ++j)
            {
                TimeScalar const coefficient = phi(Eigen::Index(i), Eigen::Index(j));
                middleRowsOf<Values>(y, out[i].start, out[i].size) +=
                    T(coefficient) * middleRowsOf<Values>(x, in[j].start, in[j].size);
                blockOf<Differences, Differences>(
                    jacobian,
                    outDifferences[i].start,
                    inDifferences[j].start,
                    outDifferences[i].size,
                    inDifferences[j].size
                )
                    .diagonal()
                    .setConstant(coefficient);
            }
        }
        return withJacobian(std::move(y), std::move(jacobian));
    }
};

/** The noise of a DampedOscillator over a step: oscillatorNoise() on each coordinate, \f$ Q_{ij} I \f$ in its block
 * \f$ (i, j) \f$ of the value and rate blocks under \a ValueTag and \a RateTag.
 */
template <typename Scalar, typename ValueTag, typename RateTag>
struct DampedOscillatorNoise
{
    Scalar naturalFrequency;  ///< \f$ \omega_0 \f$
    Scalar dampingRatio;      ///< \f$ \zeta \f$
    Scalar variance;          ///< \f$ \sigma^2 \f$

    /** \returns \f$ Q \f$ over \a dt, over the differences of \a outSpace */
    template <typename Out, typename TimeScalar>
    [[nodiscard]] typename Moments<Out, TimeScalar>::MatrixType
    operator()(Out const & outSpace, TimeScalar dt) const
    {
        using Matrix = typename Moments<Out, TimeScalar>::MatrixType;
        constexpr int Differences = rowsAtCompileTime<true, ValueTag>;
        auto const noise = oscillatorNoise(naturalFrequency, dampingRatio, variance, dt);
        auto const rows =
            std::array<BlockRows, 2>{differenceBlockRows<ValueTag>(outSpace), differenceBlockRows<RateTag>(outSpace)};
        Eigen::Index const n = differenceDimension(outSpace);
        Matrix q = Matrix::Zero(n, n);
        for (std::size_t i = 0; i < 2; ++i)
        {
            for (std::size_t j = 0; j < 2; ++j)
            {
                blockOf<Differences, Differences>(q, rows[i].start, rows[j].start, rows[i].size, rows[j].size)
                    .diagonal()
                    .setConstant(noise(Eigen::Index(i), Eigen::Index(j)));
            }
        }
        return q;
    }
};

/** The step, noise, and checks of a DampedOscillator in \a Scalar over the value \a Value and the rate \a Rate. */
template <typename Scalar, typename Value, typename Rate>
struct DampedOscillatorParts
{
    static_assert(
        isLinear<PathTag<Value>> && isLinear<PathTag<Rate>>,
        "the value and the rate of a damped oscillator are linear spaces, whose values add, since the oscillator moves "
        "each by a sum of both"
    );
    static_assert(
        valueDimensionAtCompileTime<PathTag<Value>> == valueDimensionAtCompileTime<PathTag<Rate>>
            && maxValueDimensionAtCompileTime<PathTag<Value>> == maxValueDimensionAtCompileTime<PathTag<Rate>>,
        "the value and the rate of a damped oscillator have one size"
    );
    static_assert(
        distinctTags<PathTag<Value>, PathTag<Rate>>(),
        "the value and the rate of a damped oscillator end in different tags, since the model reads each under its "
        "last tag"
    );

    /// the transition of one step
    using Step = DampedOscillatorStep<Scalar, PathTag<Value>, PathTag<Rate>>;
    /// the noise of one step
    using Noise = DampedOscillatorNoise<Scalar, PathTag<Value>, PathTag<Rate>>;
};

}  // namespace internal

/** \ingroup Models
 * \brief A stochastic damped harmonic oscillator on each coordinate of the block named by \a Value, whose rate is the
 * block named by \a Rate: a quantity whose correlation has negative lobes or whose spectrum has a peak, such as
 * structural vibration or a sensor error with a periodic part.
 *
 * Each coordinate follows \f$ x'' + 2 \zeta \omega_0 x' + \omega_0^2 x = w(t) \f$, with natural frequency
 * \f$ \omega_0 > 0 \f$, damping ratio \f$ \zeta > 0 \f$, and \f$ w \f$ white noise of spectral density
 * \f$ q = 4 \zeta \omega_0^3 \sigma^2 \f$, so that \f$ \sigma^2 \f$ is the stationary variance of \f$ x \f$; the
 * stationary variance of \f$ x' \f$ is \f$ \omega_0^2 \sigma^2 \f$, and the two are uncorrelated. Underdamped,
 * \f$ \zeta < 1 \f$, its autocorrelation is
 * \f[ R(\tau) = \sigma^2 e^{-\zeta \omega_0 |\tau|}
 *     \left( \cos \omega_d \tau + \frac{\zeta \omega_0}{\omega_d} \sin \omega_d |\tau| \right), \qquad
 *     \omega_d = \omega_0 \sqrt{1 - \zeta^2}, \f]
 * smooth at \f$ \tau = 0 \f$, with a peak in its spectrum near \f$ \omega_d \f$ that sharpens as \f$ \zeta \f$ falls.
 * From \f$ \zeta = 1 \f$ up its poles are real, and it takes the smooth shapes of two first-order stages in a row.
 * The model is the spring model of \ref Sarkka2019 "Särkkä and Solin (2019)", Example 3.10, with
 * \f$ \gamma = 2 \zeta \omega_0 \f$ and \f$ \nu = \omega_0 \f$.
 *
 * Over a step \f$ \Delta t \f$ the transition and noise are the exact discretization of §6.2, (6.24) and (6.25):
 * \f[ \Phi = e^{-a \Delta t} \begin{bmatrix} c + a s & s \\ -\omega_0^2 s & c - a s \end{bmatrix}, \f]
 * with \f$ a = \zeta \omega_0 \f$, \f$ c = \cos \omega_d \Delta t \f$, and \f$ s = \sin(\omega_d \Delta t) / \omega_d
 * \f$, which become \f$ \cosh \f$ and \f$ \sinh \f$ above critical damping and are taken from their series in
 * \f$ \omega_d^2 \Delta t^2 \f$ near it, so that one formula holds for every \f$ \zeta \f$. The noise is the
 * \f$ Q = P_\infty - \Phi P_\infty \Phi^T \f$ of §6.5, (6.71), for the stationary covariance
 * \f$ P_\infty = \operatorname{diag}(\sigma^2, \omega_0^2 \sigma^2) \f$. Over a step short beside \f$ 1 / \omega_0 \f$
 * its value entry, of the order of \f$ \zeta (\omega_0 \Delta t)^3 \sigma^2 \f$, keeps only the absolute accuracy of
 * the rounding of \f$ \sigma^2 \f$: in double it has lost half its digits by \f$ \omega_0 \Delta t = 10^{-3} \f$, and
 * in float it is then zero or negative (#163).
 *
 * The model is affine in both blocks, with \f$ \Phi_{ij} I \f$ as its Jacobian. The blocks are linear spaces of one
 * size, each ending in its own tag, and each coordinate takes the same parameters; coordinates that differ are blocks
 * of their own (decisions.md [continuous-time-noise]). \a Scalar_ is the type of the parameters, given by name,
 * <tt>DampedOscillator<Bias, BiasRate>{NaturalFrequency{0.6}, DampingRatio{0.1}, StationaryVariance{0.25}}</tt>,
 * since as three numbers of one type they would swap silently. The step computes in the scalar of the step it is
 * given, as OuProcess's does. Written with no paths, <tt>DampedOscillator<>{...}</tt>, it is a piece of a ColoredNoise
 * (decisions.md [colored-noise]).
 *
 * \sa OuProcess, ouCascade(), ColoredNoise
 */
template <
    typename Value = internal::UnplacedBlock<0>,
    typename Rate = internal::UnplacedBlock<1>,
    RealScalar Scalar_ = double>
class DampedOscillator
    : public ProcessFunction<
          typename internal::DampedOscillatorParts<Scalar_, Value, Rate>::Step,
          internal::ReadsOf<Value, Rate>,
          internal::WritesOf<Value, Rate>,
          Affine<internal::PathTag<Value>, internal::PathTag<Rate>>,
          internal::DiscreteNoise<typename internal::DampedOscillatorParts<Scalar_, Value, Rate>::Noise>>
{
    /** The step and noise of the oscillator. */
    using Parts = internal::DampedOscillatorParts<Scalar_, Value, Rate>;

    /** The model this is. */
    using Base = ProcessFunction<
        typename Parts::Step,
        internal::ReadsOf<Value, Rate>,
        internal::WritesOf<Value, Rate>,
        Affine<internal::PathTag<Value>, internal::PathTag<Rate>>,
        internal::DiscreteNoise<typename Parts::Noise>>;

public:

    /** the scalar type of the parameters */
    using Scalar = Scalar_;

    /** Natural frequency \a naturalFrequency, damping ratio \a dampingRatio, and stationary variance \a variance of the
     * value.
     */
    DampedOscillator(
        NaturalFrequency<Scalar_> naturalFrequency,
        DampingRatio<Scalar_> dampingRatio,
        StationaryVariance<Scalar_> variance
    )
        : Base{
              typename Parts::Step{naturalFrequency.value, dampingRatio.value},
              internal::ReadsOf<Value, Rate>{},
              internal::WritesOf<Value, Rate>{},
              Affine<internal::PathTag<Value>, internal::PathTag<Rate>>{},
              internal::DiscreteNoise<typename Parts::Noise>{
                  typename Parts::Noise{naturalFrequency.value, dampingRatio.value, variance.value}
              }
          }
    {
        EMRYS_FILTER_ASSERT(naturalFrequency.value > 0 && "the natural frequency must be positive");
        EMRYS_FILTER_ASSERT(dampingRatio.value > 0 && "the damping ratio must be positive");
        EMRYS_FILTER_ASSERT(variance.value >= 0 && "the variance must be nonnegative");
    }

    /** \returns the natural frequency \f$ \omega_0 \f$ */
    [[nodiscard]] Scalar_
    naturalFrequency() const
    {
        return this->function().naturalFrequency;
    }

    /** \returns the damping ratio \f$ \zeta \f$ */
    [[nodiscard]] Scalar_
    dampingRatio() const
    {
        return this->function().dampingRatio;
    }

    /** \returns the stationary variance \f$ \sigma^2 \f$ of the value */
    [[nodiscard]] Scalar_
    variance() const
    {
        return this->template namedArgument<internal::NamedArgumentKind::discreteNoise>().function.variance;
    }
};

namespace internal
{

/** The items of the reads() named argument \a R as a tuple type. */
template <typename R>
struct ItemsOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Items>
struct ItemsOf<Reads<Items...>>
{
    using type = std::tuple<Items...>;
};

/// \endcond

/** The union of read items: \a Acc, a Reads of the items kept so far, with each of \a Items appended
 * unless one of its name is already there, which must then read the same path, and repetitions of it
 * selected in the same way: none, one, or several. Whether two selections name the same repetitions
 * is known only when they meet a state (partsSelectionsAgree()).
 */
template <typename Acc, typename... Items>
struct ReadUnion
{
    using type = Acc;  ///< the union
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Kept, typename First, typename... Rest>
struct ReadUnion<Reads<Kept...>, First, Rest...>
{
    static constexpr bool present = (std::is_same_v<typename Kept::NameType, typename First::NameType> || ...);

    static_assert(
        ((!std::is_same_v<typename Kept::NameType, typename First::NameType>
          || std::is_same_v<typename Kept::PathType, typename First::PathType>)
         && ...),
        "two parts of a blockwise model read different blocks under one name; read one under another name with "
        "on<Name>(path) in its reads()"
    );
    static_assert(
        ((!std::is_same_v<typename Kept::NameType, typename First::NameType>
          || (Kept::Selected == First::Selected
              && RepetitionIndex<typename Kept::SelectionType> == RepetitionIndex<typename First::SelectionType>))
         && ...),
        "two parts of a blockwise model read a block and repetitions selected of it, or one repetition and several, "
        "under one name; read one under another name with on<Name>(path) in its reads()"
    );

    using type = typename ReadUnion<std::conditional_t<present, Reads<Kept...>, Reads<Kept..., First>>, Rest...>::type;
};

/// \endcond

/** The union of the items in the tuple type \a Tuple, in order of first appearance. */
template <typename Tuple>
struct ReadUnionOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Items>
struct ReadUnionOf<std::tuple<Items...>>
{
    using type = typename ReadUnion<Reads<>, Items...>::type;
};

/// \endcond

/** The writes of a blockwise model: the paths in the tuple type \a Paths under the names in the tuple
 * type \a Names, the parts' own, as a WritesAs.
 */
template <typename Paths, typename Names>
struct WritesOfTuple;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Paths, typename... Names>
struct WritesOfTuple<std::tuple<Paths...>, std::tuple<Names...>>
{
    static_assert(distinctTypes<Paths...>(), "two parts of a blockwise model write the same block");
    static_assert(
        distinctTypes<Names...>(),
        "two parts of a blockwise model write blocks under one name, their paths' last tag; place each model on its "
        "block with on<Path>(model)"
    );
    using type = WritesAs<TagPaths<Paths...>, Composite<Names...>>;
};

/// \endcond

/** The writes of a blockwise model whose parts' writes are the items in the tuple type \a Items, the
 * paths in \a Paths, and the names in \a Names: a WritesAs where no item selects repetitions, and
 * otherwise a WritesItems of the items, which holds their selections. Two items may then name one
 * repeated block, each of its own repetitions, which the partition check asserts are distinct.
 */
template <bool Selected, typename Paths, typename Names, typename Items>
struct CompositionWritesOf
{
    using type = typename WritesOfTuple<Paths, Names>::type;  ///< the parts' whole blocks
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Paths, typename Names, typename... Items>
struct CompositionWritesOf<true, Paths, Names, std::tuple<Items...>>
{
    static_assert(wholeBlocksDistinct<Items...>(), "two parts of a blockwise model write the same block");
    static_assert(
        distinctTypes<typename Items::NameType...>(),
        "two parts of a blockwise model write blocks under one name, their paths' last tag; place each model on its "
        "block with on<Path>(model)"
    );
    using type = WritesItems<Items...>;
};

/// \endcond

/** \returns the selections that the writes() of \a model holds, one per item in order, as a tuple */
template <typename Model>
[[nodiscard]] auto
writeSelectionsOf(Model const & model)
{
    auto const & writes = model.template namedArgument<NamedArgumentKind::writes>();
    return [&]<std::size_t... K>(std::index_sequence<K...>) {
        return std::tuple{writeSelection<K>(writes)...};
    }(std::make_index_sequence<writeCount<Model>>{});
}

/** \returns the writes() named argument \a W of a blockwise model of \a parts: one that holds nothing, or the
 * WritesItems of the parts' items with their selections in order
 */
template <typename W, typename... Parts>
[[nodiscard]] W
compositionWrites([[maybe_unused]] Parts const &... parts)
{
    if constexpr (requires { requires W::Selected; })
    {
        return std::apply(
            [](auto const &... selections) {
                return W{std::in_place, selections...};
            },
            std::tuple_cat(writeSelectionsOf(parts)...)
        );
    }
    else
    {
        return W{};
    }
}

/** Whether one of the items in the tuple type \a Items reads under the name \a Name. */
template <typename Items, typename Name>
inline constexpr bool itemsName = false;

/// \cond INTERNAL_SPECIALIZATIONS
// A partial specialization rather than a lambda invoked in the initializer, which MSVC 19.50
// fails on with an internal compiler error.
template <typename... Items, typename Name>
inline constexpr bool itemsName<std::tuple<Items...>, Name> = (std::is_same_v<typename Items::NameType, Name> || ...);

/// \endcond

/** Whether the model \a Model reads the name \a Name. */
template <typename Model, typename Name>
inline constexpr bool modelReads =
    itemsName<typename ItemsOf<typename Model::template NamedArgumentType<NamedArgumentKind::reads>>::type, Name>;

/** Whether the model \a Model names \a Name in its affine(), or does not read it. */
template <typename Model, typename Name>
inline constexpr bool modelAffineIn =
    !modelReads<Model, Name>
    || affineNames<typename Model::template NamedArgumentType<NamedArgumentKind::affine>, Name>;

/** The names among \a Names that every one of \a Models reading them declares affine, as an
 * Affine: the affine set of a blockwise model (decisions.md [affine-coordinates]).
 */
template <typename Acc, typename Models, typename... Names>
struct AffineUnion
{
    using type = Acc;  ///< the affine names
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Kept, typename... Models, typename First, typename... Rest>
struct AffineUnion<Affine<Kept...>, std::tuple<Models...>, First, Rest...>
{
    static constexpr bool affineInEvery = (modelAffineIn<Models, First> && ...);

    using type = typename AffineUnion<
        std::conditional_t<affineInEvery, Affine<Kept..., First>, Affine<Kept...>>,
        std::tuple<Models...>,
        Rest...>::type;
};

/// \endcond

/** Whether \a Model shares the Jacobian of the block it reads under \a Name, or doesn't read it. */
template <typename Model, typename Name>
inline constexpr bool modelShares =
    !modelReads<Model, Name>
    || sharedNames<typename Model::template NamedArgumentType<NamedArgumentKind::sharedJacobians>, Name>;

/** The names among \a Names whose Jacobian every one of \a Models reading them shares, as a
 * SharedJacobians: the shared set of a blockwise model (decisions.md [affine-coordinates]).
 */
template <typename Acc, typename Models, typename... Names>
struct SharedUnion
{
    using type = Acc;  ///< the shared names
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Kept, typename... Models, typename First, typename... Rest>
struct SharedUnion<SharedJacobians<Kept...>, std::tuple<Models...>, First, Rest...>
{
    static constexpr bool shared = (modelShares<Models, First> && ...) && (modelReads<Models, First> || ...);

    using type = typename SharedUnion<
        std::conditional_t<shared, SharedJacobians<Kept..., First>, SharedJacobians<Kept...>>,
        std::tuple<Models...>,
        Rest...>::type;
};

/// \endcond

/** The shared set of \a Models over the union reads \a Union, a Reads. */
template <typename Union, typename Models>
struct SharedOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Items, typename Models>
struct SharedOf<Reads<Items...>, Models>
{
    using type = typename SharedUnion<SharedJacobians<>, Models, typename Items::NameType...>::type;
};

/// \endcond

/** The affine set of \a Models over the union reads \a Union, a Reads. */
template <typename Union, typename Models>
struct AffineOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Items, typename Models>
struct AffineOf<Reads<Items...>, Models>
{
    using type = typename AffineUnion<Affine<>, Models, typename Items::NameType...>::type;
};

/// \endcond

/** Whether the model \a Model's function returns its Jacobian when called with a vector of plain
 * scalars \a Scalar and \a Extra after it, the step for a process model and nothing for a
 * measurement model.
 */
template <typename Model, typename Scalar, typename... Extra>
inline constexpr bool returnsJacobianWith = isWithJacobian<std::remove_cvref_t<decltype(callForm(
    std::declval<typename Model::FunctionType const &>(),
    std::declval<typename Model::template NamedArgumentType<NamedArgumentKind::reads>::InputSpace const &>(),
    std::declval<OutputSpaceOf<Model> const &>(),
    std::declval<typename Moments<
        typename Model::template NamedArgumentType<NamedArgumentKind::reads>::InputSpace,
        Scalar>::VectorType const &>(),
    std::declval<Extra>()...
))>>;

/** Whether the process model \a Model's function returns its Jacobian when called with plain
 * scalars \a Scalar.
 */
template <typename Model, typename Scalar>
inline constexpr bool returnsStepJacobian = returnsJacobianWith<Model, Scalar, Scalar>;

/** Whether the process model \a Model's function returns its Jacobian when called with plain
 * scalars \a Scalar in the state space \a Space, which a whole-state model reads and writes.
 */
template <typename Model, typename Space, typename Scalar>
inline constexpr bool returnsStepJacobianIn = [] {
    if constexpr (readsWholeState<Model>)
    {
        return isWithJacobian<std::remove_cvref_t<decltype(callForm(
            std::declval<typename Model::FunctionType const &>(),
            std::declval<Space const &>(),
            std::declval<Space const &>(),
            std::declval<typename Moments<Space, Scalar>::VectorType const &>(),
            std::declval<Scalar>()
        ))>>;
    }
    else
    {
        return returnsStepJacobian<Model, Scalar>;
    }
}();

/** The items of the model \a Model's reads(), as a tuple type. */
template <typename Model>
using ReadItemsOf = typename ItemsOf<typename Model::template NamedArgumentType<NamedArgumentKind::reads>>::type;

/** \returns the position among the items in the tuple type \a Items of the one read under the name
 * \a Name, or their count if none is
 */
template <typename Items, typename Name>
[[nodiscard]] consteval std::size_t
itemNamed()
{
    return []<typename... Each>(std::tuple<Each...> *) {
        constexpr std::array<bool, sizeof...(Each)> same{std::is_same_v<typename Each::NameType, Name>...};
        return std::size_t(std::ranges::find(same, true) - same.begin());
    }(static_cast<Items *>(nullptr));
}

/** \returns the reads() named argument \a Target whose items are those of \a reads one for one, under other
 * paths and names as a placement gives them, holding each item's selection of \a reads
 */
template <typename Target, typename... Items>
[[nodiscard]] Target
readsWithSelectionsOf(Reads<Items...> const & reads)
{
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        return Target{std::in_place, reads.template selection<I>()...};
    }(std::index_sequence_for<Items...>{});
}

/** \returns the selection that the first of the models \a first and \a rest to read under the name
 * \a Name holds for it, or NoSelection where that part reads a whole block
 */
template <typename Name, typename First, typename... Rest>
[[nodiscard]] decltype(auto)
selectionReadAs(First const & first, [[maybe_unused]] Rest const &... rest)
{
    constexpr std::size_t item = itemNamed<ReadItemsOf<First>, Name>();
    if constexpr (item < std::tuple_size_v<ReadItemsOf<First>>)
    {
        return (first.template namedArgument<NamedArgumentKind::reads>().template selection<item>());
    }
    else
    {
        static_assert(sizeof...(Rest) > 0);
        return selectionReadAs<Name>(rest...);
    }
}

/** \returns the reads() named argument \a Union of a blockwise model of \a parts, the union of theirs
 * (ReadUnion): each item holds the selection of the first part that reads its name
 */
template <typename Union, typename... Parts>
[[nodiscard]] Union
unionReads([[maybe_unused]] Parts const &... parts)
{
    if constexpr (!Union::Selected)
    {
        return Union{};
    }
    else
    {
        return [&]<typename... Items>(std::type_identity<Reads<Items...>>) {
            return Union{std::in_place, selectionReadAs<typename Items::NameType>(parts...)...};
        }(std::type_identity<Union>{});
    }
}

/** \returns whether the models \a a and \a b, parts of a blockwise model, hold the same repetitions of
 * the block of \a space that \a a reads at position \a I of its reads(), where that item selects
 * repetitions and \a b reads under its name
 */
template <std::size_t I, typename Space, typename A, typename B>
[[nodiscard]] bool
itemSelectionAgrees([[maybe_unused]] Space const & space, [[maybe_unused]] A const & a, [[maybe_unused]] B const & b)
{
    using Item = std::tuple_element_t<I, ReadItemsOf<A>>;
    if constexpr (Item::Selected)
    {
        constexpr std::size_t other = itemNamed<ReadItemsOf<B>, typename Item::NameType>();
        if constexpr (other < std::tuple_size_v<ReadItemsOf<B>>)
        {
            return sameRepetitions<typename Item::PathType>(
                space,
                a.template namedArgument<NamedArgumentKind::reads>().template selection<I>(),
                b.template namedArgument<NamedArgumentKind::reads>().template selection<other>()
            );
        }
        else
        {
            return true;
        }
    }
    else
    {
        return true;
    }
}

/** \returns whether part \a P of \a parts and part \a Q after it select the same repetitions of the
 * blocks of \a space that both read under one name; true for any other pair of positions, so that
 * each pair is compared once
 */
template <std::size_t P, std::size_t Q, typename Space, typename... Parts>
[[nodiscard]] bool
pairSelectionsAgree([[maybe_unused]] Space const & space, [[maybe_unused]] std::tuple<Parts...> const & parts)
{
    if constexpr (P < Q)
    {
        using A = std::remove_cvref_t<std::tuple_element_t<P, std::tuple<Parts...>>>;
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return (itemSelectionAgrees<I>(space, std::get<P>(parts), std::get<Q>(parts)) && ... && true);
        }(std::make_index_sequence<std::tuple_size_v<ReadItemsOf<A>>>{});
    }
    else
    {
        return true;
    }
}

/** \returns whether part \a P of \a parts selects the same repetitions as each part after it, of
 * the blocks of \a space that both read under one name, and whether its own parts agree, where it
 * is a blockwise model or places one (selectionsAgree())
 */
template <std::size_t P, typename Space, typename... Parts>
[[nodiscard]] bool
partSelectionsAgree(Space const & space, std::tuple<Parts...> const & parts)
{
    return selectionsAgree(std::get<P>(parts), space) && [&]<std::size_t... Q>(std::index_sequence<Q...>) {
        return (pairSelectionsAgree<P, Q>(space, parts) && ...);
    }(std::index_sequence_for<Parts...>{});
}

/** \returns whether the models \a parts of a blockwise model that read repetitions of a block of
 * \a space under one name select the same ones, and whether each part's own parts do: the
 * blockwise model's reads() holds the first part's selection for each name, and every part's function
 * reads the block gathered with it
 */
template <typename Space, typename... Parts>
[[nodiscard]] bool
partsSelectionsAgree(Space const & space, std::tuple<Parts...> const & parts)
{
    return [&]<std::size_t... P>(std::index_sequence<P...>) {
        return (partSelectionsAgree<P>(space, parts) && ...);
    }(std::index_sequence_for<Parts...>{});
}

/** \returns the input space instance of \a Part, a part of a blockwise model: its names' blocks of the
 * whole's input \a inSpace
 */
template <typename Part, typename In>
[[nodiscard]] auto
partIn(In const & inSpace)
{
    using PartIn = typename Part::template NamedArgumentType<NamedArgumentKind::reads>::InputSpace;
    return [&]<typename... Items>(std::tuple<Items...> *) {
        return PartIn{pathBlock<typename Items::NameType>(inSpace)...};
    }(static_cast<ReadItemsOf<Part> *>(nullptr));
}

/** \returns the input vector of \a Part, over its input \a pin: its names' blocks of \a x, a
 * vector in the whole's input \a inSpace
 */
template <typename Part, typename In, typename PartIn, typename X>
[[nodiscard]] auto
partVector(In const & inSpace, PartIn const & pin, X const & x)
{
    auto px = zeros<typename X::Scalar>(pin);
    [&]<typename... Items>(std::tuple<Items...> *) {
        ((block<typename Items::NameType>(pin, px) = block<typename Items::NameType>(inSpace, x)), ...);
    }(static_cast<ReadItemsOf<Part> *>(nullptr));
    return px;
}

/** \returns the output space instance of \a Part, a part of a blockwise model: its names' blocks of
 * the whole's output \a outSpace
 */
template <typename Part, typename Out>
[[nodiscard]] OutputSpaceOf<Part>
partOut(Out const & outSpace)
{
    return [&]<typename... Names>(std::tuple<Names...> *) {
        return OutputSpaceOf<Part>{pathBlock<Names>(outSpace)...};
    }(static_cast<CompositeBlocks<OutputSpaceOf<Part>> *>(nullptr));
}

/** Writes the row block \a Row of a part's Jacobian \a partJacobian, over its output \a pout and
 * input \a pin, into the whole's \a jacobian over \a outSpace and \a inSpace, one column block per item the
 * part reads.
 */
template <
    typename Row,
    typename Out,
    typename In,
    typename J,
    typename POut,
    typename PIn,
    typename PJ,
    typename... Items>
void
partJacobianRow(
    Out const & outSpace,
    In const & inSpace,
    J & jacobian,
    POut const & pout,
    PIn const & pin,
    PJ const & partJacobian,
    std::tuple<Items...> *
)
{
    ((diffBlock<Row, typename Items::NameType>(outSpace, inSpace, jacobian) =
          diffBlock<Row, typename Items::NameType>(pout, pin, partJacobian)),
     ...);
}

/** What stepPart() writes in place of a Jacobian when the step is asked for its value alone. */
struct ValuesOnly
{};

/** Steps part \a I of \a parts: gathers its input from \a x by name, calls its function with
 * \a extra after the input, writes its result into \a y by block, and its Jacobian into
 * \a jacobian where the whole assembles one, a function given writesJacobians() asked for the
 * blocks \a wanted says alone, one flag per block of the whole's input, or every block's.
 */
template <
    std::size_t I,
    typename Parts,
    typename In,
    typename Out,
    typename X,
    typename Y,
    typename J,
    typename Wanted,
    typename... Extra>
void
stepPart(
    Parts const & parts,
    In const & inSpace,
    Out const & outSpace,
    X const & x,
    Y & y,
    [[maybe_unused]] J & jacobian,
    [[maybe_unused]] Wanted const & wanted,
    Extra const &... extra
)
{
    using Part = std::remove_cvref_t<std::tuple_element_t<I, Parts>>;
    auto const pin = partIn<Part>(inSpace);
    auto const pout = partOut<Part>(outSpace);
    auto const px = partVector<Part>(inSpace, pin, x);
    auto result = [&] {
        auto const & function = std::get<I>(parts).function();
        if constexpr (std::is_same_v<J, ValuesOnly>)
        {
            return vectorReturned(callValueForm(function, pin, pout, px, extra...));
        }
        else if constexpr (std::is_same_v<Wanted, EveryBlock>)
        {
            return vectorReturned(callForm(function, pin, pout, px, extra...));
        }
        else
        {
            using PIn = std::remove_cvref_t<decltype(pin)>;
            return vectorReturned(callWantedForm(function, partWanted<PIn, In>(wanted), pin, pout, px, extra...));
        }
    }();
    auto const & value = valueOf(result);
    using Names = CompositeBlocks<OutputSpaceOf<Part>>;
    [&]<typename... Rows>(std::tuple<Rows...> *) {
        ((block<Rows>(outSpace, y) = block<Rows>(pout, value)), ...);
        if constexpr (!std::is_same_v<J, NoNamedArgument> && !std::is_same_v<J, ValuesOnly>)
        {
            (partJacobianRow<Rows>(
                 outSpace,
                 inSpace,
                 jacobian,
                 pout,
                 pin,
                 result.jacobian,
                 static_cast<ReadItemsOf<Part> *>(nullptr)
             ),
             ...);
        }
    }(static_cast<Names *>(nullptr));
}

/** \returns the models \a parts side by side at \a x, as stepParts() gives them, the value alone: each
 * part's function asked for its value alone (callValueForm()), so a function marked
 * writesJacobians() computes no Jacobian
 */
template <typename... Models, typename In, typename Out, typename X, typename... Extra>
[[nodiscard]] auto
stepPartsValues(
    std::tuple<Models...> const & parts,
    In const & inSpace,
    Out const & outSpace,
    X const & x,
    Extra const &... extra
)
{
    auto y = zeros<typename X::Scalar>(outSpace);
    auto valuesOnly = ValuesOnly{};
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (stepPart<I>(parts, inSpace, outSpace, x, y, valuesOnly, EveryBlock{}, extra...), ...);
    }(std::index_sequence_for<Models...>{});
    return y;
}

/** \returns stepParts() with each part's function given writesJacobians() asked for the blocks
 * \a wanted says alone, one flag per block of the whole's input \a inSpace, or every block's for
 * EveryBlock: the Jacobian zero in the other blocks' columns
 */
template <
    typename JacobianScalar,
    typename... Models,
    typename Wanted,
    typename In,
    typename Out,
    typename X,
    typename... Extra>
[[nodiscard]] auto
stepPartsWanted(
    std::tuple<Models...> const & parts,
    Wanted const & wanted,
    In const & inSpace,
    Out const & outSpace,
    X const & x,
    Extra const &... extra
)
{
    constexpr bool AllJacobians = (returnsJacobianWith<std::remove_cvref_t<Models>, JacobianScalar, Extra...> && ...);
    auto y = zeros<typename X::Scalar>(outSpace);
    auto jacobian = [&] {
        if constexpr (AllJacobians)
        {
            using JacobianMatrix = MatrixOf<
                JacobianScalar,
                valueDimensionAtCompileTime<DifferenceSpace<Out>>,
                valueDimensionAtCompileTime<DifferenceSpace<In>>,
                maxValueDimensionAtCompileTime<DifferenceSpace<Out>>,
                maxValueDimensionAtCompileTime<DifferenceSpace<In>>>;
            return JacobianMatrix{JacobianMatrix::Zero(differenceDimension(outSpace), differenceDimension(inSpace))};
        }
        else
        {
            return NoNamedArgument{};
        }
    }();
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (stepPart<I>(parts, inSpace, outSpace, x, y, jacobian, wanted, extra...), ...);
    }(std::index_sequence_for<Models...>{});
    if constexpr (AllJacobians)
    {
        return withJacobian(std::move(y), std::move(jacobian));
    }
    else
    {
        return y;
    }
}

/** \returns the models \a parts side by side at \a x, a vector in the whole's input space \a inSpace,
 * into the whole's output space \a outSpace, each called with \a extra after its input: each part's
 * function on its own input, its result written by block, and with the Jacobian, in
 * \a JacobianScalar, assembled from the parts' when every part returns one
 */
template <typename JacobianScalar, typename... Models, typename In, typename Out, typename X, typename... Extra>
[[nodiscard]] auto
stepParts(
    std::tuple<Models...> const & parts,
    In const & inSpace,
    Out const & outSpace,
    X const & x,
    Extra const &... extra
)
{
    return stepPartsWanted<JacobianScalar>(parts, EveryBlock{}, inSpace, outSpace, x, extra...);
}

/** Whether the function of any of the models \a Models takes batches (decisions.md
 * [batched-functions]), so that the models side by side do.
 */
template <typename... Models>
inline constexpr bool anyTakesBatches =
    (takesBatches<std::remove_cvref_t<decltype(std::declval<Models const &>().function())>> || ...);

/** Whether the part \a Model gives its Jacobian in a batch, called with \a Extra after its input: a
 * batched function marked to write it, or a function at a point that returns it, which a blockwise model
 * then forwards (decisions.md [batched-functions]).
 */
template <typename Model, typename... Extra>
inline constexpr bool givesBatchJacobians = [] {
    using F = typename Model::FunctionType;
    if constexpr (takesBatches<F>)
    {
        return !std::is_same_v<BatchMark<F>, NoJacobians>;
    }
    else
    {
        return returnsJacobianWith<Model, double, Extra...>;
    }
}();

/** The mark of the Jacobians a blockwise model of \a Models writes in a batch, called with \a Extra after
 * each input: PerColumn when every part gives its own, forwarded, and NoJacobians otherwise.
 */
template <typename Extra, typename... Models>
using PartsMark = std::conditional_t<(givesBatchJacobians<Models, Extra> && ...), PerColumn, NoJacobians>;

/** The same for parts called with nothing after their input, as a measurement model's are. */
template <typename... Models>
using MeasurementPartsMark = std::conditional_t<(givesBatchJacobians<Models> && ...), PerColumn, NoJacobians>;

/** The mark of the BatchedOutput \a Y, as \c type: NoJacobians for anything else. */
template <typename Y>
struct YMark
{
    using type = NoJacobians;  ///< none
};

/// \cond INTERNAL_SPECIALIZATIONS
/** A BatchedOutput's. */
template <typename In, typename Out, typename Scalar, typename Mark>
struct YMark<BatchedOutput<In, Out, Scalar, Mark>>
{
    using type = Mark;  ///< its mark
};

/// \endcond

/** Zeroes the Jacobian of each block of \a Blocks, the blocks of its input as a tuple type, that the
 * BatchedOutput \a y of \a count columns wants: once for a block it shares, and at each column
 * otherwise, so that the rows no part or repetition writes are zero.
 */
template <typename Blocks, typename Y>
void
zeroWantedJacobians(Y & y, Eigen::Index count)
{
    [&]<typename... Names>(std::tuple<Names...> *) {
        (
            [&] {
                if (Emrys::wantsJacobian<Names>(y))
                {
                    if (BatchedOutputAccess::sharedBlock<Names>(y))
                    {
                        Emrys::jacobian<Names>(y).setZero();
                    }
                    else
                    {
                        for (Eigen::Index j = 0; j < count; ++j)
                        {
                            Emrys::jacobian<Names>(y, j).setZero();
                        }
                    }
                }
            }(),
            ...
        );
    }(static_cast<Blocks *>(nullptr));
}

/** Steps the part \a Part of a blockwise model at the batch \a px, a column per point in its input space
 * \a pin, into its values \a py over its output \a pout, and writes its Jacobian in the blocks the
 * whole's output \a y wants into \a y's rows of the part's output: a batched part asked for those
 * blocks in one call (callBatchedWithJacobians()), and any other at each column (decisions.md
 * [batched-functions]). A block the whole shares is written once, from the first column.
 */
template <
    typename Part,
    typename F,
    typename In,
    typename Out,
    typename PIn,
    typename POut,
    typename PX,
    typename PY,
    typename Y,
    typename... Extra>
void
stepPartJacobians(
    F const & function,
    [[maybe_unused]] In const & inSpace,
    Out const & outSpace,
    PIn const & pin,
    POut const & pout,
    PX const & px,
    PY & py,
    Y & y,
    Extra const &... extra
)
{
    using T = typename PX::Scalar;
    using PBlocks = InputBlocks<PIn>;
    constexpr std::size_t PK = std::tuple_size_v<PBlocks>;
    Eigen::Index const count = px.cols();
    Eigen::Index const pm = differenceDimension(pout);
    auto wanted = std::array<bool, PK>{};
    auto shared = std::array<bool, PK>{};
    std::array<Eigen::Index, PK> offsets{};
    Eigen::Index pw = 0;
    [&]<std::size_t... B>(std::index_sequence<B...>) {
        using SharedArgument = typename Part::template NamedArgumentType<NamedArgumentKind::sharedJacobians>;
        ((wanted[B] = Emrys::wantsJacobian<std::tuple_element_t<B, PBlocks>>(y),
          shared[B] = sharedNames<SharedArgument, std::tuple_element_t<B, PBlocks>>,
          offsets[B] = pw,
          pw += wanted[B] ? inputBlockRows<std::tuple_element_t<B, PBlocks>>(pin).size : 0),
         ...);
    }(std::make_index_sequence<PK>{});
    using PJ = MatrixOf<
        T,
        valueDimensionAtCompileTime<DifferenceSpace<POut>>,
        Eigen::Dynamic,
        maxValueDimensionAtCompileTime<DifferenceSpace<POut>>,
        Eigen::Dynamic>;
    auto pj = internal::uninitialized<PJ>();
    pj.resize(pm, pw * count);
    if constexpr (takesBatches<F>)
    {
        callBatchedWithJacobians(function, pin, pout, px, wanted, shared, py, pj, extra...);
    }
    else
    {
        for (Eigen::Index j = 0; j < count; ++j)
        {
            typename Moments<PIn, T>::VectorType const column = px.col(j);
            auto returned = vectorReturned(callForm(function, pin, pout, column, extra...));
            py.col(j) = valueOf(returned);
            [&]<std::size_t... B>(std::index_sequence<B...>) {
                (
                    [&] {
                        if (wanted[B])
                        {
                            BlockRows const columns = inputBlockRows<std::tuple_element_t<B, PBlocks>>(pin);
                            pj.middleCols(j * pw + offsets[B], columns.size) =
                                returned.jacobian.middleCols(columns.start, columns.size).template cast<T>();
                        }
                    }(),
                    ...
                );
            }(std::make_index_sequence<PK>{});
        }
    }
    // The part's rows of the whole's Jacobian, by block of the part's output.
    [&]<std::size_t... B>(std::index_sequence<B...>) {
        (
            [&] {
                using Name = std::tuple_element_t<B, PBlocks>;
                if (!wanted[B])
                {
                    return;
                }
                Eigen::Index const size = inputBlockRows<Name>(pin).size;
                // Read before the fold over Rows below, which would otherwise expand B along with Rows.
                Eigen::Index const offset = offsets[B];
                bool const once = BatchedOutputAccess::sharedBlock<Name>(y);
                for (Eigen::Index j = 0; j < (once ? 1 : count); ++j)
                {
                    auto target = [&] {
                        if (once)
                        {
                            return Emrys::jacobian<Name>(y);
                        }
                        return Emrys::jacobian<Name>(y, j);
                    }();
                    [&]<typename... Rows>(std::tuple<Rows...> *) {
                        ((target.middleRows(
                              differenceBlockRows<Rows>(outSpace).start,
                              differenceBlockRows<Rows>(outSpace).size
                          ) =
                              pj.block(
                                  differenceBlockRows<Rows>(pout).start,
                                  j * pw + offset,
                                  differenceBlockRows<Rows>(pout).size,
                                  size
                              )),
                         ...);
                    }(static_cast<CompositeBlocks<POut> *>(nullptr));
                }
            }(),
            ...
        );
    }(std::make_index_sequence<PK>{});
}

/** Writes into \a y, the BatchedOutput of the whole, the models \a parts side by side at a batch
 * \a x, a column per point in the whole's input space \a inSpace, into the whole's output space \a outSpace,
 * each called with \a extra after its input (decisions.md [batched-functions]): each part's input
 * gathered column by column, a part whose function takes batches called once over its columns and
 * any other at each column, and its values written by block.
 */
template <typename... Models, typename In, typename Out, typename X, typename Y, typename... Extra>
void
stepPartsBatch(
    std::tuple<Models...> const & parts,
    In const & inSpace,
    Out const & outSpace,
    X const & x,
    Y & y,
    Extra const &... extra
)
{
    using T = typename X::Scalar;
    // Used in the parts' types only, which MSVC 19.51 takes for unused (C4189).
    [[maybe_unused]] constexpr int Cols = X::ColsAtCompileTime;
    [[maybe_unused]] constexpr int MaxCols = X::MaxColsAtCompileTime;
    Eigen::Index const count = x.cols();
    auto & values = Emrys::values(y);
    values.setZero();
    using WholeBlocks = InputBlocks<In>;
    constexpr bool Forwards = !std::is_same_v<typename YMark<Y>::type, NoJacobians>;
    if constexpr (Forwards)
    {
        zeroWantedJacobians<WholeBlocks>(y, count);
    }
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (
            [&] {
                using Part = std::remove_cvref_t<std::tuple_element_t<I, std::tuple<Models...>>>;
                auto const pin = partIn<Part>(inSpace);
                auto const pout = partOut<Part>(outSpace);
                using PIn = std::remove_cvref_t<decltype(pin)>;
                using POut = OutputSpaceOf<Part>;
                using PX =
                    MatrixOf<T, valueDimensionAtCompileTime<PIn>, Cols, maxValueDimensionAtCompileTime<PIn>, MaxCols>;
                using PY =
                    MatrixOf<T, valueDimensionAtCompileTime<POut>, Cols, maxValueDimensionAtCompileTime<POut>, MaxCols>;
                auto px = internal::uninitialized<PX>();
                px.resize(valueDimension(pin), count);
                for (Eigen::Index j = 0; j < count; ++j)
                {
                    px.col(j) = partVector<Part>(inSpace, pin, x.col(j));
                }
                auto py = internal::uninitialized<PY>();
                py.resize(valueDimension(pout), count);
                auto const & function = std::get<I>(parts).function();
                if constexpr (Forwards)
                {
                    stepPartJacobians<Part>(function, inSpace, outSpace, pin, pout, px, py, y, extra...);
                }
                else if constexpr (takesBatches<std::remove_cvref_t<decltype(function)>>)
                {
                    callBatched(function, pin, pout, px, py, extra...);
                }
                else
                {
                    for (Eigen::Index j = 0; j < count; ++j)
                    {
                        typename Moments<PIn, T>::VectorType const column = px.col(j);
                        py.col(j) = valueOf(vectorReturned(callForm(function, pin, pout, column, extra...)));
                    }
                }
                [&]<typename... Rows>(std::tuple<Rows...> *) {
                    ((block<Rows>(outSpace, values) = block<Rows>(pout, py)), ...);
                }(static_cast<CompositeBlocks<POut> *>(nullptr));
            }(),
            ...
        );
    }(std::index_sequence_for<Models...>{});
}

}  // namespace internal

template <bool Borrows, typename... Models>
class BlockwiseOf;

/** \ingroup Models
 * \brief Process models side by side, each held: what blockwise() returns (see BlockwiseOf).
 */
template <typename... Models>
using Blockwise = BlockwiseOf<false, Models...>;

namespace internal
{

/** Whether \a Model is a Blockwise. */
template <typename Model>
inline constexpr bool isBlockwise = false;

/// \cond INTERNAL_SPECIALIZATIONS
/** A Blockwise is one, holding its parts or borrowing them. */
template <bool Borrows, typename... Models>
inline constexpr bool isBlockwise<BlockwiseOf<Borrows, Models...>> = true;

/// \endcond

/** The scalars a process model's parameters state, as a \c std::tuple: none for a model without a
 * \c Scalar, such as Constant or one of processModel()'s.
 */
template <typename Model>
struct DeclaredScalars
{
    using type = std::tuple<>;  ///< no scalar
};

/// \cond INTERNAL_SPECIALIZATIONS
/** A model with a \c Scalar, other than a blockwise model, states that one. */
template <typename Model>
    requires(!isBlockwise<Model> && requires { typename Model::Scalar; })
struct DeclaredScalars<Model>
{
    using type = std::tuple<typename Model::Scalar>;  ///< the model's scalar
};

/** A blockwise model states its parts' scalars, not the \c double it takes when they state none. */
template <bool Borrows, typename... Models>
struct DeclaredScalars<BlockwiseOf<Borrows, Models...>>
{
    using type = decltype(std::tuple_cat(std::declval<typename DeclaredScalars<Models>::type>()...));  ///< theirs
};

/// \endcond

/** The scalars the process models \a Models state, together. */
template <typename... Models>
using DeclaredScalarsOf = decltype(std::tuple_cat(std::declval<typename DeclaredScalars<Models>::type>()...));

/** \returns whether the process models \a Models state one scalar at most among them */
template <typename... Models>
[[nodiscard]] consteval bool
oneDeclaredScalar()
{
    return []<typename... Scalars>(std::tuple<Scalars...> *) {
        if constexpr (sizeof...(Scalars) == 0)
        {
            return true;
        }
        else
        {
            using First = std::tuple_element_t<0, std::tuple<Scalars...>>;
            return (std::is_same_v<First, Scalars> && ...);
        }
    }(static_cast<DeclaredScalarsOf<Models...> *>(nullptr));
}

/** The first of the scalars \a Scalars, a \c std::tuple, or \c double where it is empty. */
template <typename Scalars>
struct FirstScalarOr
{
    using type = double;  ///< the library's default scalar
};

/// \cond INTERNAL_SPECIALIZATIONS
/** A tuple with a first scalar gives it. */
template <typename First, typename... Rest>
struct FirstScalarOr<std::tuple<First, Rest...>>
{
    using type = First;  ///< the first scalar
};

/// \endcond

/** Whether \a Model is a Constant, whose block holds its value as well over an integration as over a step. */
template <typename Model>
inline constexpr bool isConstantModel = false;

/// \cond INTERNAL_SPECIALIZATIONS
/** A Constant is one. */
template <typename Path>
inline constexpr bool isConstantModel<Constant<Path>> = true;

/// \endcond

/** Checks at compile time that a blockwise model takes the parts \a Models: steps, or one continuous-time model
 * beside Constant parts, whose blocks it reads as held over its integration (decisions.md [time-derivative-models]).
 * \returns true, for a static_assert.
 */
template <typename... Models>
consteval bool
composesBlockwise()
{
    constexpr std::size_t continuous = (std::size_t{isContinuousTime<Models>} + ...);
    if constexpr (continuous == 0)
    {
        return true;
    }
    else
    {
        static_assert(
            continuous == 1 && ((isContinuousTime<Models> || isConstantModel<Models>) && ...),
            "a blockwise model takes a model given returnsTimeDerivative() beside Constant parts alone, whose blocks "
            "its integration holds: give the model as discretized(model) to compose it with other steps"
        );
        return true;
    }
}

}  // namespace internal

/** \ingroup Models
 * \brief Process models side by side, as blockwise() puts them (decisions.md [model-arguments],
 * [model-placement]): one model whose reads are the union of the parts', gathered once, whose writes
 * are the parts' together, which must write every block of the state once, whose noise is
 * block-diagonal, and whose affine set is the names every part reading them declares affine.
 *
 * Each part's function is called on its own input, gathered from the whole's by name, and its result
 * is written into the whole's output by block. When every part returns its Jacobian the blockwise model
 * does too, assembled from theirs; otherwise the whole is differentiated. Where parts select
 * repetitions of a repeated block, the whole reads each name with the selection of the first part
 * that reads it, and the parts that read it must select the same ones (decisions.md
 * [composed-selections]). The parts that state a scalar, as the built-in models do, state the same
 * one, which is the composition's; a composition of parts that state none, such as Constant, has
 * \c double.
 *
 * Blockwise, which blockwise() returns, holds its parts. With \a Borrows it holds references to them instead, which
 * must outlive it: what a step() that carries an input makes over the filter's own model for the step alone, so that
 * no model is copied (internal::borrowedBlockwise(), decisions.md [carried-inputs]).
 *
 * \tparam Borrows  whether the parts are held by reference
 * \tparam Models   the parts, each a ProcessModel
 *
 * \sa blockwise(), processModel()
 */
template <bool Borrows, typename... Models>
class BlockwiseOf
{
    static_assert(sizeof...(Models) > 0, "a blockwise model needs a process model");
    static_assert(internal::composesBlockwise<Models...>());

public:

    /// whether a part holds one step, so that the whole does (internal::holdsOneStep)
    static constexpr bool HoldsOneStep = (internal::holdsOneStep<Models> || ...);

private:

    static_assert(
        internal::oneDeclaredScalar<Models...>(),
        "the parts of a blockwise model must have one scalar: give every built-in model the same Scalar"
    );

    /** The parts' reads(), concatenated. */
    using AllItems = decltype(std::tuple_cat(
        std::declval<typename internal::ItemsOf<
            typename Models::template NamedArgumentType<internal::NamedArgumentKind::reads>>::type>()...
    ));

    /** The parts' writes(), concatenated. */
    using AllPaths =
        decltype(std::tuple_cat(std::declval<typename internal::PathsOf<typename Models::WritePaths>::type>()...));

    /** The parts as held: by value, or by reference where the whole borrows them. */
    using PartsType = std::conditional_t<Borrows, std::tuple<Models const &...>, std::tuple<Models...>>;

    /** The names of the parts' written blocks, concatenated. */
    using AllNames =
        decltype(std::tuple_cat(std::declval<internal::CompositeBlocks<typename Models::OutputSpace>>()...));

public:

    /// the scalar type: the one its parts state, or \c double where none states one
    using Scalar = typename internal::FirstScalarOr<internal::DeclaredScalarsOf<Models...>>::type;

    using FunctionType = BlockwiseOf;  ///< the function: the composition itself

    static constexpr bool IsModel = true;      ///< a model, for internal::isModel
    static constexpr bool HasFunction = true;  ///< a process model always has a function

    /** The reads() of the whole: the union of the parts', in order of first appearance. */
    using ReadsArgument = typename internal::ReadUnionOf<AllItems>::type;

    /** The writes() of the whole: the parts', in order. */
    using WritesArgument = typename internal::CompositionWritesOf<
        (internal::writesSelected<Models> || ...),
        AllPaths,
        AllNames,
        decltype(std::tuple_cat(
            std::declval<typename internal::WriteItemsOf<
                typename Models::template NamedArgumentType<internal::NamedArgumentKind::writes>>::type>()...
        ))>::type;

    /** The affine() of the whole. */
    using AffineArgument = typename internal::AffineOf<ReadsArgument, std::tuple<Models...>>::type;

    /** The names whose Jacobian the whole shares: those every part reading them shares. */
    using SharedArgument = typename internal::SharedOf<ReadsArgument, std::tuple<Models...>>::type;

    /** Whether the named argument of kind \a K is one the whole has: reads(), writes(), affine(), and the
     * names shared where any are.
     */
    template <internal::NamedArgumentKind K>
    static constexpr bool has = K == internal::NamedArgumentKind::reads || K == internal::NamedArgumentKind::writes
                             || K == internal::NamedArgumentKind::affine
                             || (K == internal::NamedArgumentKind::sharedJacobians && SharedArgument::Count > 0);

    /** The named argument of kind \a K, or internal::NoNamedArgument. */
    template <internal::NamedArgumentKind K>
    using NamedArgumentType = std::conditional_t<
        K == internal::NamedArgumentKind::reads,
        ReadsArgument,
        std::conditional_t<
            K == internal::NamedArgumentKind::writes,
            WritesArgument,
            std::conditional_t<
                K == internal::NamedArgumentKind::affine,
                AffineArgument,
                std::conditional_t<
                    K == internal::NamedArgumentKind::sharedJacobians && SharedArgument::Count != 0,
                    SharedArgument,
                    internal::NoNamedArgument>>>>;

    /** The paths of the blocks written, a TagPaths. */
    using WritePaths = typename WritesArgument::PathList;

    /** The output space: the Composite of the blocks written, in order. */
    using OutputSpace = typename WritesArgument::OutputSpace;

    /** The blockwise model of \a models, each moved in or copied once [moved-models]. */
    template <typename... Parts>
        requires(!Borrows && internal::constructsEach<std::tuple<Models...>, Parts...>)
    explicit BlockwiseOf(Parts &&... models)
        : m_parts{std::forward<Parts>(models)...}
        , m_reads{std::apply(
              [](Models const &... parts) {
                  return internal::unionReads<ReadsArgument>(parts...);
              },
              m_parts
          )}
        , m_writes{std::apply(
              [](Models const &... parts) {
                  return internal::compositionWrites<WritesArgument>(parts...);
              },
              m_parts
          )}
    {}

    /** The blockwise model of \a models, borrowed: each must outlive it. */
    explicit BlockwiseOf(Models const &... models)
        requires Borrows
        : m_parts{models...}
        , m_reads{std::apply(
              [](Models const &... parts) {
                  return internal::unionReads<ReadsArgument>(parts...);
              },
              m_parts
          )}
        , m_writes{std::apply(
              [](Models const &... parts) {
                  return internal::compositionWrites<WritesArgument>(parts...);
              },
              m_parts
          )}
    {}

    /** \returns the function: the blockwise model itself */
    [[nodiscard]] BlockwiseOf const &
    function() const
    {
        return *this;
    }

    /** \returns the named argument of kind \a K, which the whole must have: its reads(), which holds the
     * selection of each item that reads repetitions of a repeated block, the first part's that
     * reads its name, or the writes() or affine(), which hold nothing
     */
    template <internal::NamedArgumentKind K>
    [[nodiscard]] NamedArgumentType<K> const &
    namedArgument() const
    {
        static_assert(has<K>, "the blockwise model was not given this named argument");
        if constexpr (K == internal::NamedArgumentKind::reads)
        {
            return m_reads;
        }
        else if constexpr (K == internal::NamedArgumentKind::writes)
        {
            return m_writes;
        }
        else
        {
            static constexpr NamedArgumentType<K> value{};
            return value;
        }
    }

    /** \returns whether the parts that read repetitions of a block of \a space under one name select
     * the same ones (internal::partsSelectionsAgree()), which the whole asserts when it meets a state
     */
    template <typename Space>
    [[nodiscard]] bool
    selectionsAgree(Space const & space) const
    {
        return internal::partsSelectionsAgree(space, m_parts);
    }

    /** \returns the parts, in order */
    [[nodiscard]] PartsType const &
    parts() const
    {
        return m_parts;
    }

    /** \returns the whole's step of \a x, a vector in the input space \a inSpace, into the output space
     * \a outSpace over \a dt: each part's function on its own input, its result written by block, and the
     * Jacobian assembled from the parts' when every part returns one
     */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    operator()(In const & inSpace, Out const & outSpace, X const & x, TimeScalar dt) const
        requires MatrixExpression<X>
    {
        return internal::stepParts<TimeScalar>(m_parts, inSpace, outSpace, x, dt);
    }

    /** \returns the whole's step of \a x, the value alone, each part asked for its value alone */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    valueAt(In const & inSpace, Out const & outSpace, X const & x, TimeScalar dt) const
        requires MatrixExpression<X>
    {
        return internal::stepPartsValues(m_parts, inSpace, outSpace, x, dt);
    }

    /** \returns the whole's step of \a x with the Jacobian of the blocks \a wanted says, one flag per
     * block of the input \a inSpace, each part asked for those of its own blocks alone, zero in the columns
     * of the others: what a method that reads some blocks' columns alone asks for
     */
    template <typename Wanted, typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    withWanted(Wanted const & wanted, In const & inSpace, Out const & outSpace, X const & x, TimeScalar dt) const
        requires MatrixExpression<X>
    {
        return internal::stepPartsWanted<TimeScalar>(m_parts, wanted, inSpace, outSpace, x, dt);
    }

    /// whether the whole takes a batch: a part's function does (decisions.md [batched-functions])
    static constexpr bool TakesBatches = internal::anyTakesBatches<Models...>;

    /** \returns whether the whole's Jacobian columns of the input's block \a Name are the identity onto the output's
     * block of that name (internal::identityColumnsOf()): one part alone reads the block, so the other parts' rows
     * are zero in its columns, and that part's function says so of its own input
     */
    template <typename Name, typename In>
    [[nodiscard]] static consteval bool
    identityColumns()
    {
        constexpr std::size_t readers = (std::size_t{readsName<Models, Name>()} + ...);
        if constexpr (readers != 1)
        {
            return false;
        }
        else
        {
            return (identityPart<Models, Name>() || ...);
        }
    }

    /** The Jacobians the whole writes in a batch: the parts', forwarded, where every part gives its
     * own, and otherwise none, so that a method differentiates it (decisions.md [batched-functions]).
     */
    using MarkType = internal::PartsMark<double, Models...>;

    /** \returns the most points it is given in one call, the smallest of its batched parts' (batchSizeOf()) */
    [[nodiscard]] Eigen::Index
    batchSize() const
    {
        return internal::smallestBatchSizeOf(m_parts);
    }

    /** Writes into \a y the whole's step of a batch \a x, a column per point in the input space
     * \a inSpace, into the output space \a outSpace over \a dt: each batched part called once over its
     * columns, and each other part at each column (internal::stepPartsBatch())
     */
    template <typename In, typename Out, typename X, typename TimeScalar, typename Y>
    void
    operator()(In const & inSpace, Out const & outSpace, X const & x, TimeScalar dt, Y & y) const
        requires TakesBatches
    {
        internal::stepPartsBatch(m_parts, inSpace, outSpace, x, y, dt);
    }

    /** \returns the process noise \f$ Q \f$ over \a dt, over the differences of the output space
     * instance \a outSpace: block-diagonal, each part's over its own blocks, and a diagonal,
     * internal::NoiseDiagonal, where every part's is (decisions.md [diagonal-noise])
     */
    template <typename Scalar, typename Out>
    [[nodiscard]] auto
    noiseOver(Out const & outSpace, Scalar dt) const
    {
        using Matrix = typename Moments<Out, Scalar>::MatrixType;
        Eigen::Index const n = differenceDimension(outSpace);
        constexpr bool Diagonal = []<std::size_t... I>(std::index_sequence<I...>) consteval {
            return (DiagonalExpression<PartNoise<I, Scalar, Out>> && ...);
        }(std::index_sequence_for<Models...>{});
        if constexpr (Diagonal)
        {
            auto q = internal::NoiseDiagonal<Out, Scalar>{};
            q.diagonal().setZero(n);
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                (diagonalNoisePart<I, Scalar>(outSpace, dt, q), ...);
            }(std::index_sequence_for<Models...>{});
            return q;
        }
        else
        {
            Matrix q = Matrix::Zero(n, n);
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                (noisePart<I, Scalar>(outSpace, dt, q), ...);
            }(std::index_sequence_for<Models...>{});
            return q;
        }
    }

    /// whether a part's process noise depends on the state its step starts from (internal::hasStateNoise)
    static constexpr bool HasStateNoise = (internal::hasStateNoise<Models> || ...);

    /// whether the whole is a continuous-time model: one part given returnsTimeDerivative(), beside Constant parts
    /// (internal::composesBlockwise()), whose time derivative is the part's and zero on the Constant blocks
    static constexpr bool ContinuousTime = (internal::isContinuousTime<Models> || ...);

    /** \returns how many equal steps of its integrator the continuous-time part takes over \a dt */
    template <typename TimeScalar>
        requires ContinuousTime
    [[nodiscard]] Eigen::Index
    stepsOver(TimeScalar dt) const
    {
        return std::get<continuousIndex()>(m_parts).stepsOver(dt);
    }

    /** \returns the time derivative at \a x, a vector in the input space instance \a inSpace, with the noise at zero:
     * the continuous-time part's on its blocks of the output space instance \a outSpace, from its own input, and zero
     * on the Constant blocks, a vector in the differences of \a outSpace
     */
    template <typename In, typename Out, typename X>
        requires ContinuousTime
    [[nodiscard]] auto
    timeDerivativeAt(In const & inSpace, Out const & outSpace, X const & x) const
    {
        constexpr std::size_t I = continuousIndex();
        using T = ScalarOf<X>;
        auto const pin = internal::partIn<Part<I>>(inSpace);
        auto const pout = internal::partOut<Part<I>>(outSpace);
        auto const px = internal::partVector<Part<I>>(inSpace, pin, x);
        auto const partial = std::get<I>(m_parts).timeDerivativeAt(pin, pout, px);
        DifferenceVector<Out, T> result = DifferenceVector<Out, T>::Zero(differenceDimension(outSpace));
        using Names = internal::CompositeBlocks<typename Part<I>::OutputSpace>;
        [&]<typename... Rows>(std::tuple<Rows...> *) {
            ((diffBlock<Rows>(outSpace, result) = diffBlock<Rows>(pout, partial)), ...);
        }(static_cast<Names *>(nullptr));
        return result;
    }

    /** \returns \f$ L(x) Q_c L(x)^T + Q_w \f$ at \a x, a vector in the input space instance \a inSpace, over the
     * differences of the output space instance \a outSpace, a matrix in \a Scalar: the continuous-time part's on its
     * blocks, from its own input, and zero on the Constant blocks
     */
    template <typename Scalar, typename In, typename Out, typename X>
        requires ContinuousTime
    [[nodiscard]] auto
    diffusionAt(In const & inSpace, Out const & outSpace, X const & x) const
    {
        constexpr std::size_t I = continuousIndex();
        using Matrix = typename Moments<Out, Scalar>::MatrixType;
        Eigen::Index const n = differenceDimension(outSpace);
        Matrix q = Matrix::Zero(n, n);
        auto const pin = internal::partIn<Part<I>>(inSpace);
        auto const pout = internal::partOut<Part<I>>(outSpace);
        auto const px = internal::partVector<Part<I>>(inSpace, pin, x);
        auto const partDiffusion = internal::denseOf(std::get<I>(m_parts).template diffusionAt<Scalar>(pin, pout, px));
        using Names = internal::CompositeBlocks<typename Part<I>::OutputSpace>;
        [&]<typename... Rows>(std::tuple<Rows...> *) {
            (noiseRow<Rows>(outSpace, q, pout, partDiffusion, static_cast<Names *>(nullptr)), ...);
        }(static_cast<Names *>(nullptr));
        return q;
    }

    /** \returns the process noise \f$ Q \f$ of the step \a dt from \a x, a vector in the input space instance
     * \a inSpace, over the differences of the output space instance \a outSpace: block-diagonal, each part's
     * over its own blocks, from the part's input where its noise depends on it
     */
    template <typename Scalar, typename In, typename Out, typename X>
        requires HasStateNoise
    [[nodiscard]] auto
    noiseFrom(In const & inSpace, Out const & outSpace, X const & x, Scalar dt) const
    {
        using Matrix = typename Moments<Out, Scalar>::MatrixType;
        Eigen::Index const n = differenceDimension(outSpace);
        Matrix q = Matrix::Zero(n, n);
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (
                [&] {
                    auto const pout = internal::partOut<Part<I>>(outSpace);
                    auto const partNoise = [&] {
                        if constexpr (internal::hasStateNoise<Part<I>>)
                        {
                            auto const pin = internal::partIn<Part<I>>(inSpace);
                            auto const px = internal::partVector<Part<I>>(inSpace, pin, x);
                            return internal::denseOf(
                                std::get<I>(m_parts).template noiseFrom<Scalar>(pin, pout, px, dt)
                            );
                        }
                        else
                        {
                            return internal::denseOf(std::get<I>(m_parts).template noiseOver<Scalar>(pout, dt));
                        }
                    }();
                    using Names = internal::CompositeBlocks<typename Part<I>::OutputSpace>;
                    [&]<typename... Rows>(std::tuple<Rows...> *) {
                        (noiseRow<Rows>(outSpace, q, pout, partNoise, static_cast<Names *>(nullptr)), ...);
                    }(static_cast<Names *>(nullptr));
                }(),
                ...
            );
        }(std::index_sequence_for<Models...>{});
        return q;
    }

    /** \returns what the types say about whether the whole writes every coordinate of \a Space
     * exactly once (internal::StaticPartition)
     */
    template <typename Space>
    [[nodiscard]] static consteval internal::StaticPartition
    staticPartition()
    {
        return internal::staticPartitionOfModel<BlockwiseOf, Space>();
    }

    /** \returns whether the whole writes every coordinate of \a space exactly once */
    template <typename Space>
    [[nodiscard]] bool
    partitions(Space const & space) const
    {
        return internal::writesPartition(*this, space);
    }

private:

    /** Part \a I's type. */
    template <std::size_t I>
    using Part = std::tuple_element_t<I, std::tuple<Models...>>;

    /** \returns the index of the part given returnsTimeDerivative(), of a continuous-time whole */
    [[nodiscard]] static consteval std::size_t
    continuousIndex()
    {
        std::size_t index = 0;
        std::size_t k = 0;
        ((internal::isContinuousTime<Models> ? (index = k, ++k) : ++k), ...);
        return index;
    }

    /** The type of part \a I's noise over the output space instance \a Out, in \a Scalar. */
    template <std::size_t I, typename Scalar, typename Out>
    using PartNoise = std::remove_cvref_t<decltype(std::declval<Part<I> const &>().template noiseOver<Scalar>(
        internal::partOut<Part<I>>(std::declval<Out const &>()),
        std::declval<Scalar>()
    ))>;

    /** Writes part \a I's diagonal noise over \a dt into \a q, a diagonal, on its blocks of \a outSpace. */
    template <std::size_t I, typename Scalar, typename Out, typename Q>
    void
    diagonalNoisePart(Out const & outSpace, Scalar dt, Q & q) const
    {
        auto const pout = internal::partOut<Part<I>>(outSpace);
        auto const partNoise = std::get<I>(m_parts).template noiseOver<Scalar>(pout, dt);
        using Names = internal::CompositeBlocks<typename Part<I>::OutputSpace>;
        [&]<typename... Rows>(std::tuple<Rows...> *) {
            ((diffBlock<Rows>(outSpace, q.diagonal()) = diffBlock<Rows>(pout, partNoise.diagonal())), ...);
        }(static_cast<Names *>(nullptr));
    }

    /** Adds part \a I's noise over \a dt to \a q, on its blocks of \a outSpace. */
    template <std::size_t I, typename Scalar, typename Out, typename Q>
    void
    noisePart(Out const & outSpace, Scalar dt, Q & q) const
    {
        auto const pout = internal::partOut<Part<I>>(outSpace);
        auto const partNoise = internal::denseOf(std::get<I>(m_parts).template noiseOver<Scalar>(pout, dt));
        using Names = internal::CompositeBlocks<typename Part<I>::OutputSpace>;
        [&]<typename... Rows>(std::tuple<Rows...> *) {
            (noiseRow<Rows>(outSpace, q, pout, partNoise, static_cast<Names *>(nullptr)), ...);
        }(static_cast<Names *>(nullptr));
    }

    /** Writes the row block \a Row of a part's noise \a partNoise over its output \a pout into the
     * whole's \a q over \a outSpace, one column block per block the part writes.
     */
    template <typename Row, typename Out, typename Q, typename POut, typename PQ, typename... Columns>
    static void
    noiseRow(Out const & outSpace, Q & q, POut const & pout, PQ const & partNoise, std::tuple<Columns...> *)
    {
        ((diffBlock<Row, Columns>(outSpace, outSpace, q) = diffBlock<Row, Columns>(pout, pout, partNoise)), ...);
    }

    /** \returns whether the part \a Part reads the block \a Name */
    template <typename Part, typename Name>
    [[nodiscard]] static consteval bool
    readsName()
    {
        using Items = internal::ReadItemsOf<Part>;
        return internal::itemNamed<Items, Name>() < std::tuple_size_v<Items>;
    }

    /** \returns whether the part \a Part reads the block \a Name and its function returns the identity in its
     * columns
     */
    template <typename Part, typename Name>
    [[nodiscard]] static consteval bool
    identityPart()
    {
        if constexpr (!readsName<Part, Name>())
        {
            return false;
        }
        else
        {
            using PartIn = typename Part::template NamedArgumentType<internal::NamedArgumentKind::reads>::InputSpace;
            return internal::identityColumnsOf<typename Part::FunctionType, Name, PartIn>();
        }
    }

    PartsType m_parts;                                       ///< the parts, in order, held or borrowed
    EMRYS_FILTER_NO_UNIQUE_ADDRESS ReadsArgument m_reads;    ///< the reads() of the whole, with its selections
    EMRYS_FILTER_NO_UNIQUE_ADDRESS WritesArgument m_writes;  ///< the writes() of the whole, with its selections
};

namespace internal
{

/** Declared, never defined: true for a pointer to a Blockwise. */
template <bool Borrows, typename... Models>
std::true_type
compositionBase(BlockwiseOf<Borrows, Models...> const *);

/** The fallback for anything else. */
std::false_type
compositionBase(void const *);

}  // namespace internal

/** \ingroup Models
 * \brief A process model: what processModel() returns, a built-in model, or a blockwise model of
 * process models (decisions.md [model-arguments]). A filter owns one, and propagate() moves a
 * %Gaussian through one.
 */
template <typename M>
concept ProcessModel = decltype(internal::processFunctionBase(std::declval<std::remove_cvref_t<M> const *>()))::value
                    || decltype(internal::compositionBase(std::declval<std::remove_cvref_t<M> const *>()))::value;

/** \ingroup Models
 * \brief The process model of a state with nothing to move: what a PointMassFilter given a grid alone, which
 * covers the whole state, holds in place of one. It writes nothing, so it partitions only an empty
 * space.
 */
struct NoProcessModel
{
    /** \returns whether the empty writes partition \a Space: only an empty fixed-size space */
    template <typename Space>
    [[nodiscard]] static consteval internal::StaticPartition
    staticPartition()
    {
        if constexpr (Space::ValueDimensionStep == 0)
        {
            return Space::FixedValueDimension == 0 ? internal::StaticPartition::holds
                                                   : internal::StaticPartition::fails;
        }
        else
        {
            return internal::StaticPartition::unknown;
        }
    }

    /** \returns whether \a space is empty, the only space a model that writes nothing partitions */
    template <typename Space>
    [[nodiscard]] bool
    partitions(Space const & space) const
    {
        return valueDimension(space) == 0;
    }
};

/** \ingroup Combinators
 * \returns the process model of \a models side by side (see Blockwise): its reads are the union
 * of theirs, its writes theirs together, and its noise block-diagonal.
 *
 * \code
 * auto const vehicle = blockwise(kinematics, RandomWalk<AccelBias>{qb}, RandomWalk<Heading>{qh});
 * \endcode
 */
template <ProcessModel... Models>
[[nodiscard]] Blockwise<std::remove_cvref_t<Models>...>
blockwise(Models &&... models)
{
    static_assert((internal::wholeStateRefused<std::remove_cvref_t<Models>> && ...));
    return Blockwise<std::remove_cvref_t<Models>...>{std::forward<Models>(models)...};
}

namespace internal
{

/** \returns the blockwise model of \a models, borrowed: each must outlive it (BlockwiseOf) */
template <ProcessModel... Models>
[[nodiscard]] BlockwiseOf<true, Models...>
borrowedBlockwise(Models const &... models)
{
    static_assert((wholeStateRefused<Models> && ...));
    return BlockwiseOf<true, Models...>{models...};
}

}  // namespace internal

namespace internal
{

/** \returns whether every item of \a Model's reads() names a block of the state space \a Space, so
 * that the model needs no input of the call
 */
template <typename Model, typename Space>
[[nodiscard]] consteval bool
readsOnlyState()
{
    if constexpr (readsWholeState<Model>)
    {
        return true;
    }
    else
    {
        return []<typename... Items>(std::tuple<Items...> *) {
            return (
                []<typename First, typename... Rest>(TagPath<First, Rest...> *) {
                    return countTag<First, Space>() > 0;
                }(static_cast<typename Items::PathType *>(nullptr))
                && ... && true
            );
        }(static_cast<typename ItemsOf<typename Model::template NamedArgumentType<NamedArgumentKind::reads>>::type *>(
                   nullptr
               ));
    }
}

/** \returns whether \a Model reads from the state space \a Space, or writes, a block that is a part of an
 * PoseGroup and not the pose whole. Such a block's differences are steps in the pose's frame, so the Jacobian of
 * the model's step over the state's differences depends on the pose's rotation even where the function is affine
 * ([pose-parts]).
 */
template <typename Model, typename Space>
[[nodiscard]] consteval bool
touchesPoseParts()
{
    if constexpr (!containsPose<Space>() || readsWholeState<Model>)
    {
        return false;
    }
    else
    {
        constexpr bool reads =
            []<typename... Items>(std::tuple<Items...> *) {
                return ((itemPosePart<Space, Items>() != PosePart::none) || ... || false);
            }(static_cast<
                typename ItemsOf<typename Model::template NamedArgumentType<NamedArgumentKind::reads>>::type *>(
                nullptr
            ));
        constexpr bool writes = []<typename... Paths>(std::tuple<Paths...> *) {
            return ((posePartOf<Space, Paths> != PosePart::none) || ... || false);
        }(static_cast<typename PathsOf<typename Model::WritePaths>::type *>(nullptr));
        return reads || writes;
    }
}

/** \returns whether the Jacobian of \a Model over the blocks it reads from the state space \a Space is the same
 * at every state, with the call's inputs held: the model names each of those blocks in its affine(), or for a
 * whole-state model its function says it is affine, and it touches no part of a pose. Where \a TurnsPoses, the
 * composition the model is a part of turns the columns of a pose with the state (turnsParentPoses()), so a
 * model that reads one has no such Jacobian.
 */
template <typename Model, typename Space, bool TurnsPoses>
[[nodiscard]] consteval bool
constantInState()
{
    if constexpr (readsWholeState<Model>)
    {
        return !TurnsPoses && affineInEverything<Model>();
    }
    else
    {
        using AffineArgument = typename Model::template NamedArgumentType<NamedArgumentKind::affine>;
        constexpr bool affine =
            []<typename... Items>(std::tuple<Items...> *) {
                constexpr auto constantIn = []<typename Item, typename First, typename... Rest>(
                                                std::type_identity<Item>,
                                                TagPath<First, Rest...> *
                                            ) {
                    return countTag<First, Space>() == 0
                        || (affineNames<AffineArgument, typename Item::NameType>
                            && !(TurnsPoses && containsPose<typename Item::NameType>()));
                };
                return (
                    constantIn(std::type_identity<Items>{}, static_cast<typename Items::PathType *>(nullptr)) && ...
                    && true
                );
            }(static_cast<
                typename ItemsOf<typename Model::template NamedArgumentType<NamedArgumentKind::reads>>::type *>(
                nullptr
            ));
        return affine && !touchesPoseParts<Model, Space>();
    }
}

/** \returns for each block that \a Model writes, in order, whether its rows of the step's Jacobian over the
 * blocks read from the state space \a Space are the same at every state (constantInState())
 */
template <typename Space, bool TurnsPoses, typename Model>
[[nodiscard]] consteval std::array<bool, writeCount<Model>>
constantJacobianWrites(std::type_identity<Model>)
{
    std::array<bool, writeCount<Model>> constant{};
    constant.fill(constantInState<Model, Space, TurnsPoses>());
    return constant;
}

/** constantJacobianWrites() of a blockwise model: its parts' in order, since each part's rows depend on what
 * that part reads alone, where the affine() of the whole holds only what every part is affine in.
 */
template <typename Space, bool TurnsPoses, bool Borrows, typename... Models>
[[nodiscard]] consteval std::array<bool, (writeCount<Models> + ... + 0)>
constantJacobianWrites(std::type_identity<BlockwiseOf<Borrows, Models...>>)
{
    std::array<bool, (writeCount<Models> + ... + 0)> constant{};
    auto next = constant.begin();
    auto const append = [&](auto const & part) {
        next = std::ranges::copy(part, next).out;
    };
    (append(constantJacobianWrites<Space, TurnsPoses>(std::type_identity<Models>{})), ...);
    return constant;
}

/** \returns whether the step of \a Model over the state space \a Space turns a PoseGroup in its parent frame whole
 * (ResolvedProcess::turnParentPoses()): when the space holds such a pose and the model reads or writes a part of any
 * pose. A model that reads and writes its poses whole has its Jacobian over their differences already.
 */
template <typename Model, typename Space>
[[nodiscard]] consteval bool
turnsParentPoses()
{
    if constexpr (!containsParentPose<Space>())
    {
        return false;
    }
    else
    {
        constexpr bool reads = [] {
            if constexpr (readsWholeState<Model>)
            {
                return false;
            }
            else
            {
                return
                    []<typename... Items>(std::tuple<Items...> *) {
                        return ((itemPosePart<Space, Items>() != PosePart::none) || ... || false);
                    }(static_cast<
                        typename ItemsOf<typename Model::template NamedArgumentType<NamedArgumentKind::reads>>::type *>(
                        nullptr
                    ));
            }
        }();
        constexpr bool writes = [] {
            if constexpr (writesWholeState<Model>)
            {
                return false;
            }
            else
            {
                return []<typename... Paths>(std::tuple<Paths...> *) {
                    return ((posePartOf<Space, Paths> != PosePart::none) || ... || false);
                }(static_cast<typename PathsOf<typename Model::WritePaths>::type *>(nullptr));
            }
        }();
        return reads || writes;
    }
}

/** The difference coordinates of a state in \a Space that a model writes, in the order of its
 * output's differences, for a model whose writes() selects a list of repetitions (writesRuns).
 */
template <typename Space>
using WrittenIndices = IndexVector<Eigen::Dynamic, maxValueDimensionAtCompileTime<DifferenceSpace<Space>>>;

/** processNoise() of a model that writes blocks: its noise over its output, placed on them, or on
 * the coordinates of the repetitions its writes() selects; a diagonal, NoiseDiagonal, where the
 * model's own is one (decisions.md [diagonal-noise]).
 */
template <typename Scalar, ProcessModel Model, Space S>
[[nodiscard]] auto
processNoiseOfBlocks(Model const & model, S const & space, Scalar dt)
{
    using Matrix = typename Moments<S, Scalar>::MatrixType;
    auto const outSpace = outputOf(model, space);
    auto const partial = model.template noiseOver<Scalar>(outSpace, dt);
    constexpr bool Diagonal = DiagonalExpression<std::remove_cvref_t<decltype(partial)>>;
    using Result = std::conditional_t<Diagonal, NoiseDiagonal<S, Scalar>, Matrix>;
    auto const & writes = model.template namedArgument<NamedArgumentKind::writes>();
    Eigen::Index const n = differenceDimension(space);
    auto q = Result{};
    if constexpr (Diagonal)
    {
        q.diagonal().setZero(n);
    }
    else
    {
        q.setZero(n, n);
    }
    [&]<std::size_t... K>(std::index_sequence<K...>) {
        std::array<BlockRows, sizeof...(K)> const outRows{differenceBlockRows<WriteNameAt<Model, K>>(outSpace)...};
        if constexpr (writesRuns<Model>)
        {
            std::array<BlockRows, sizeof...(K)> const rows{
                itemRun<WriteItemAt<Model, K>, true>(space, writeSelection<K>(writes))...
            };
            for (std::size_t k = 0; k < sizeof...(K); ++k)
            {
                if constexpr (Diagonal)
                {
                    q.diagonal().segment(rows[k].start, rows[k].size) =
                        partial.diagonal().segment(outRows[k].start, outRows[k].size);
                }
                else
                {
                    for (std::size_t l = 0; l < sizeof...(K); ++l)
                    {
                        q.block(rows[k].start, rows[l].start, rows[k].size, rows[l].size) =
                            partial.block(outRows[k].start, outRows[l].start, outRows[k].size, outRows[l].size);
                    }
                }
            }
        }
        else
        {
            auto written = internal::uninitialized<WrittenIndices<S>>();
            written.resize(differenceDimension(outSpace));
            ((std::ignore = writeItemRows<WriteItemAt<Model, K>, true>(
                  space,
                  writeSelection<K>(writes),
                  written,
                  outRows[K].start
              )),
             ...);
            for (Eigen::Index r = 0; r < written.size(); ++r)
            {
                if constexpr (Diagonal)
                {
                    q.diagonal()(written(r)) = partial.diagonal()(r);
                }
                else
                {
                    for (Eigen::Index c = 0; c < written.size(); ++c)
                    {
                        q(written(r), written(c)) = partial(r, c);
                    }
                }
            }
        }
    }(std::make_index_sequence<writeCount<Model>>{});
    return q;
}

/** Writes through \a out \f$ \mathrm{Ad}_a M \mathrm{Ad}_a^T \f$ for the PoseGroup \a pose at its value \a a, \a m a
 * symmetric square over the pose's differences that is zero off the blocks of the rotation and of each vector, as a
 * noise placed on those blocks is, by blocks: with \f$ S = \mathrm{Ad}_R M_R \mathrm{Ad}_R^T \f$, the rotation's
 * block is \f$ S \f$, its block with the vector \f$ v_i \f$ \f$ -S G_i^T \f$, and the vectors' blocks
 * \f$ G_i S G_j^T \f$, plus \f$ R M_i R^T \f$ on the diagonal, where \f$ G_i \f$ is the rotation's actionJacobian() at
 * \f$ v_i \f$ and \f$ R \f$ its rotation matrix, as PoseGroup::adjoint() has them. Noise equal on every axis is
 * given as a scalar and turned by IsotropicRotationNoise instead. \returns false, writing nothing, where \a m has a
 * block off those or the pose has children.
 */
template <typename Pose, typename A, typename M, typename Out>
[[nodiscard]] bool
poseCongruenceInto(Pose const & pose, Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<M> const & m, Out & out)
{
    using T = typename M::Scalar;
    constexpr int D = M::RowsAtCompileTime;
    constexpr int Rd = Pose::RotationDifferenceDimension;
    constexpr int Rv = Pose::RotationValueDimension;
    constexpr int N = Pose::VectorDimension;
    if constexpr (D == Eigen::Dynamic || (D - Rd) % N != 0)
    {
        return false;
    }
    else
    {
        constexpr int K = (D - Rd) / N;
        if (pose.vectorCount() != K)
        {
            return false;
        }
        for (int i = 0; i < K; ++i)
        {
            if (!m.template block<N, Rd>(Rd + i * N, 0).isZero(0))
            {
                return false;
            }
            for (int j = 0; j < i; ++j)
            {
                if (!m.template block<N, N>(Rd + i * N, Rd + j * N).isZero(0))
                {
                    return false;
                }
            }
        }
        Eigen::Matrix<T, Rv, 1> const q = a.template head<Rv>();
        Eigen::Matrix<T, Rd, Rd> const mr = m.template topLeftCorner<Rd, Rd>();
        Eigen::Matrix<T, Rd, Rd> own;
        adjointInto(pose.rotation(), q, own);
        Eigen::Matrix<T, Rd, Rd> const sr = own * mr * own.transpose();
        out.template topLeftCorner<Rd, Rd>() = sr;
        std::array<Eigen::Matrix<T, N, Rd>, std::size_t(K)> gs;
        for (int i = 0; i < K; ++i)
        {
            Eigen::Matrix<T, N, 1> const v = a.template segment<N>(Rv + i * N);
            Eigen::Matrix<T, N, Rd> g;
            actionJacobianInto(pose.rotation(), v, g);
            gs[std::size_t(i)] = g * sr;
            out.template block<N, Rd>(Rd + i * N, 0) = -gs[std::size_t(i)];
            out.template block<Rd, N>(0, Rd + i * N) = -gs[std::size_t(i)].transpose();
            for (int j = 0; j <= i; ++j)
            {
                Eigen::Matrix<T, N, Rd> gj;
                actionJacobianInto(pose.rotation(), a.template segment<N>(Rv + j * N).eval(), gj);
                Eigen::Matrix<T, N, N> const cross = gs[std::size_t(i)] * gj.transpose();
                out.template block<N, N>(Rd + i * N, Rd + j * N) = cross;
                out.template block<N, N>(Rd + j * N, Rd + i * N) = cross.transpose();
            }
        }
        Eigen::Matrix<T, N, N> r;
        rotationMatrixInto(pose.rotation(), q, r);
        for (int i = 0; i < K; ++i)
        {
            Eigen::Matrix<T, N, N> const mi = m.template block<N, N>(Rd + i * N, Rd + i * N);
            out.template block<N, N>(Rd + i * N, Rd + i * N) += r * mi * r.transpose();
        }
        return true;
    }
}

/** \returns whether \a Unit is a PoseGroup with no children, whose noise equal on every axis turns by
 * IsotropicRotationNoise
 */
template <typename Unit>
[[nodiscard]] consteval bool
isPoseWithoutChildren()
{
    if constexpr (IsPoseGroup<Unit>)
    {
        return !Unit::hasChildren();
    }
    else
    {
        return false;
    }
}

/** Noise equal on every axis, \f$ a I \f$, placed by a mark as a scalar on the rotation of a PoseGroup with no
 * children, or on the whole pose, in the other frame than the pose's: the turn \f$ \mathrm{Ad} \, Q \, \mathrm{Ad}^T
 * \f$ leaves the rotation's block and each vector's as placed, \f$ R (a I) R^T = a I \f$, and adds only how the
 * rotation's noise moves the vectors, \f$ -a G_i \f$ between the vector \f$ v_i \f$ and the rotation and
 * \f$ a G_i G_j^T \f$ between the vectors, where \f$ G_i \f$ is the rotation's actionJacobian() at \f$ v_i \f$ in
 * the pose's value, or in its inverse when \a Inverse, as poseCongruenceInto() has them
 * ([lie-groups]). It needs no rotation matrix, and costs what a filter written for this noise does.
 */
template <typename Pose, typename Scalar, bool Inverse>
struct IsotropicRotationNoise
{
    Pose pose;                 ///< the pose
    Eigen::Index values;       ///< the pose's first value coordinate in the state
    Eigen::Index differences;  ///< the pose's first difference coordinate in the state
    Scalar density;            ///< \f$ a \f$, the noise on each axis of the rotation, scaled by the step

    /// turned alone, not with the pose's other parts (turnAll())
    static constexpr bool Fixed = false;

    /** Adds to \a m, a covariance over the state's differences in which the noise was added as placed, what the
     * turn at \a next, the state's values, adds to it.
     */
    template <typename M, typename Next>
    void
    turn(M & m, Next const & next) const
    {
        constexpr int Rv = Pose::RotationValueDimension;
        constexpr int Rd = Pose::RotationDifferenceDimension;
        constexpr int N = Pose::VectorDimension;
        ValueVector<Pose, Scalar> at = next.segment(values, valueDimension(pose)).template cast<Scalar>();
        if constexpr (Inverse)
        {
            at = Emrys::inverse(pose, at);
        }
        auto const jacobianAt = [&](Eigen::Index i) {
            Eigen::Matrix<Scalar, N, 1> const v = at.template segment<N>(Rv + i * N);
            Eigen::Matrix<Scalar, N, Rd> g;
            actionJacobianInto(pose.rotation(), v, g);
            return g;
        };
        Eigen::Index const k = pose.vectorCount();
        for (Eigen::Index i = 0; i < k; ++i)
        {
            Eigen::Matrix<Scalar, N, Rd> const g = jacobianAt(i);
            Eigen::Matrix<Scalar, N, Rd> const ag = density * g;
            Eigen::Index const row = differences + Rd + i * N;
            m.template block<N, Rd>(row, differences) -= ag;
            m.template block<Rd, N>(differences, row) -= ag.transpose();
            m.template block<N, N>(row, row).noalias() += ag * g.transpose();
            for (Eigen::Index j = 0; j < i; ++j)
            {
                Eigen::Matrix<Scalar, N, N> const cross = ag * jacobianAt(j).transpose();
                Eigen::Index const column = differences + Rd + j * N;
                m.template block<N, N>(row, column) += cross;
                m.template block<N, N>(column, row) += cross.transpose();
            }
        }
    }
};

/** A part of a process noise placed by a mark in the other frame than its group's, localFrame() on a group whose
 * differences are in its parent frame or parentFrame() on one in its local frame: the group \a Unit, the pose the
 * part is of or the group it is placed on, where it sits in the state, and the part's block of \f$ Q \f$ as placed,
 * which turn() takes into the group's differences at the step's mean ([lie-groups]).
 * \a Inverse when the mark names the parent frame, so that the turn is by \f$ \mathrm{Ad}^{-1} \f$.
 */
template <typename Unit, typename Scalar, bool Inverse>
struct FramedNoisePart
{
    Unit unit;                 ///< the group
    Eigen::Index values;       ///< the group's first value coordinate in the state
    Eigen::Index differences;  ///< the group's first difference coordinate in the state
    Eigen::Index start;        ///< the part's first difference coordinate within the group
    /// the part's block of \f$ Q \f$, as placed, held within the group's difference dimension
    Eigen::Matrix<
        Scalar,
        Eigen::Dynamic,
        Eigen::Dynamic,
        Eigen::ColMajor,
        maxValueDimensionAtCompileTime<DifferenceSpace<Unit>>,
        maxValueDimensionAtCompileTime<DifferenceSpace<Unit>>>
        q;

    /// the group's difference dimension, where it is fixed
    static constexpr int Dimension = valueDimensionAtCompileTime<DifferenceSpace<Unit>>;

    /// whether the group's difference dimension is fixed, so that parts of one group are turned together (turnAll())
    static constexpr bool Fixed = Dimension != Eigen::Dynamic;

    /// a square over the group's differences, where they are fixed
    using Square = Eigen::Matrix<Scalar, Dimension, Dimension>;

    /** Adds the part's block, as placed, into \a placed. */
    void
    place(Square & placed) const
    {
        Eigen::Index const n = q.rows();
        placed.block(start, start, n, n) += q;
    }

    /** Takes \a placed, the blocks of one or more parts of the group as placed, which were added so to \a m, a
     * covariance over the state's differences, into the group's differences at \a next, the state's values:
     * \f$ m \mathrel{+}= \mathrm{Ad} \, Q_p \, \mathrm{Ad}^T - Q_p \f$ over the group's differences, with
     * \f$ \mathrm{Ad} \f$ that of \f$ X \f$, or of \f$ X^{-1} \f$ when \a Inverse, in the group's fixed size, so the
     * products unroll; for a PoseGroup whose parts are placed on its own blocks, by those blocks
     * (poseCongruenceInto()).
     */
    template <typename M, typename Next>
    void
    turnPlaced(M & m, Next const & next, Square const & placed) const
    {
        if constexpr (IsPoseGroup<Unit>)
        {
            Square turned;
            if (poseCongruenceInto(unit, valueAt(next), placed, turned))
            {
                m.template block<Dimension, Dimension>(differences, differences) += turned - placed;
                return;
            }
        }
        auto const adjoint = adjointAt(next);
        Square aq;
        aq.noalias() = adjoint * placed;
        m.template block<Dimension, Dimension>(differences, differences).noalias() += aq * adjoint.transpose();
        m.template block<Dimension, Dimension>(differences, differences) -= placed;
    }

    /** Takes the part's block in \a m, a covariance over the state's differences in which it was added as placed,
     * into the group's differences at \a next, the state's values: \f$ m \mathrel{+}= A q A^T \f$ over the group's
     * differences, with \f$ A \f$ the part's columns of \f$ \mathrm{Ad}_X \f$, or of \f$ \mathrm{Ad}_X^{-1} \f$ when
     * \a Inverse, and \f$ m \mathrel{-}= q \f$ over the part's own.
     */
    template <typename M, typename Next>
    void
    turn(M & m, Next const & next) const
    {
        if constexpr (Fixed)
        {
            Square placed = Square::Zero();
            place(placed);
            turnPlaced(m, next, placed);
        }
        else
        {
            auto const adjoint = adjointAt(next);
            Eigen::Index const n = q.rows();
            Eigen::Index const d = differenceDimension(unit);
            auto const a = adjoint.middleCols(start, n);
            Eigen::Matrix<
                Scalar,
                Eigen::Dynamic,
                Eigen::Dynamic,
                Eigen::ColMajor,
                maxValueDimensionAtCompileTime<DifferenceSpace<Unit>>,
                maxValueDimensionAtCompileTime<DifferenceSpace<Unit>>>
                aq(d, n);
            aq.noalias() = a * q;
            m.block(differences, differences, d, d).noalias() += aq * a.transpose();
            m.block(differences + start, differences + start, n, n) -= q;
        }
    }

private:

    /** \returns the group's value in \a next, or its inverse when \a Inverse: where the noise is turned */
    template <typename Next>
    [[nodiscard]] ValueVector<Unit, Scalar>
    valueAt(Next const & next) const
    {
        ValueVector<Unit, Scalar> at = next.segment(values, valueDimension(unit)).template cast<Scalar>();
        if constexpr (Inverse)
        {
            at = Emrys::inverse(unit, at);
        }
        return at;
    }

    /** \returns the adjoint at valueAt() */
    template <typename Next>
    [[nodiscard]] auto
    adjointAt(Next const & next) const
    {
        return Emrys::adjoint(unit, valueAt(next));
    }
};

/** Turns the parts \a parts, FramedNoisePart, in \a m at \a next, as FramedNoisePart::turn() does, each run of parts of
 * one group in a fixed size placed in one square and turned once, by one adjoint.
 */
template <typename M, typename Next>
void
turnAll(M &, Next const &)
{}

/** turnAll() with \a head's group's square \a placed open: the parts \a rest that follow of the same group are placed
 * in it, and it is turned before the rest.
 */
template <typename M, typename Next, typename Part>
void
turnRun(M & m, Next const & next, Part const & head, typename Part::Square & placed)
{
    head.turnPlaced(m, next, placed);
}

/// \overload
template <typename M, typename Next, typename Part, typename First, typename... Rest>
void
turnRun(
    M & m,
    Next const & next,
    Part const & head,
    typename Part::Square & placed,
    First const & first,
    Rest const &... rest
)
{
    if constexpr (std::is_same_v<First, Part>)
    {
        if (first.values == head.values)
        {
            first.place(placed);
            turnRun(m, next, head, placed, rest...);
            return;
        }
    }
    head.turnPlaced(m, next, placed);
    turnAll(m, next, first, rest...);
}

/// \overload
template <typename M, typename Next, typename Part, typename... Rest>
void
turnAll(M & m, Next const & next, Part const & part, Rest const &... rest)
{
    if constexpr (Part::Fixed)
    {
        typename Part::Square placed = Part::Square::Zero();
        part.place(placed);
        turnRun(m, next, part, placed, rest...);
    }
    else
    {
        part.turn(m, next);
        turnAll(m, next, rest...);
    }
}

/** A process noise \f$ Q \f$ with parts placed in the other frame than their group's: \a raw, every part placed as
 * given, and \a parts, a tuple of FramedNoisePart, which noiseAt() turns at the step's mean. \a Raw and \a Parts may
 * be references, for a model that holds them. With \a Root, it stands for the factor of the turned \f$ Q \f$ that
 * noiseRootAt() gives.
 */
template <typename Raw, typename Parts, bool Root = false>
struct FramedNoise
{
    Raw raw;      ///< \f$ Q \f$ with every part placed as given
    Parts parts;  ///< the parts placed in the other frame
};

/** The dense matrix type of a process noise held as \a Raw, a dense matrix or a diagonal, as \c type. */
template <typename Raw>
struct DenseNoiseOf
{
    using type = typename Raw::PlainObject;  ///< a dense matrix's own
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Raw>
    requires DiagonalExpression<Raw>
struct DenseNoiseOf<Raw>
{
    using type = typename Raw::DenseMatrixType;  ///< a diagonal's dense form
};

/// \endcond

/** Whether \a T is a FramedNoise. */
template <typename T>
inline constexpr bool isFramedNoise = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Raw, typename Parts, bool Root>
inline constexpr bool isFramedNoise<FramedNoise<Raw, Parts, Root>> = true;

/// \endcond

/** \returns the process noise \a noise at the step's mean \a next, the state's values after the step: a FramedNoise
 * as a dense matrix with its parts turned into their groups' differences, and any other noise itself.
 */
template <typename Noise, typename Next>
[[nodiscard]] decltype(auto)
noiseAt(Noise const & noise, [[maybe_unused]] Next const & next)
{
    if constexpr (isFramedNoise<Noise>)
    {
        using Raw = std::remove_cvref_t<decltype(noise.raw)>;
        using Matrix = typename DenseNoiseOf<Raw>::type;
        Matrix m = denseCovariance<Matrix>(noise.raw);
        std::apply(
            [&](auto const &... part) {
                turnAll(m, next, part...);
            },
            noise.parts
        );
        return m;
    }
    else
    {
        return (noise);
    }
}

/** \returns the process noise \a noise of a filter of particles, which draws each particle's noise from one factor:
 * \a noise itself, which must not be a FramedNoise, whose noise in the other frame than its group's turns with each
 * particle's state.
 */
template <typename Noise>
[[nodiscard]] decltype(auto)
particleNoise(Noise const & noise)
{
    static_assert(
        !isFramedNoise<Noise>,
        "a filter of particles takes process noise in its group's frame: noise placed in the other frame by "
        "localFrame(Q) or parentFrame(Q) turns with each particle's state, which it does not yet draw (#17)"
    );
    return (noise);
}

/** \returns the factor \a root of a process noise at the step's mean \a next: for a FramedNoise the default root
 * (defaultRoot()) of its noise turned there (noiseAt()), and any other factor itself.
 */
template <typename Root, typename Next>
[[nodiscard]] decltype(auto)
noiseRootAt(Root const & root, [[maybe_unused]] Next const & next)
{
    if constexpr (isFramedNoise<Root>)
    {
        return defaultRoot(noiseAt(root, next));
    }
    else
    {
        return (root);
    }
}

/** The value a part \a Part of a process noise places and the path it places it on: those of an on<Path>() part, and
 * the part itself on the whole space for one given unplaced.
 */
template <typename Part>
struct NoisePartPlacement
{
    using Value = Part;           ///< the value placed
    using PathType = WholeSpace;  ///< the whole space

    /** \returns \a part, the value placed */
    [[nodiscard]] static Part const &
    value(Part const & part)
    {
        // NOLINTNEXTLINE(bugprone-return-const-ref-from-parameter): the identity; callers hold the part
        return part;
    }
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Part>
    requires requires { typename OnPathParts<Part>::Value; }
struct NoisePartPlacement<Part>
{
    using Value = typename OnPathParts<Part>::Value;
    using PathType = typename OnPathParts<Part>::PathType;

    [[nodiscard]] static auto const &
    value(Part const & part)
    {
        return part.value;
    }
};

/// \endcond

/** \returns the part \a part of a process noise, placed in \a space and scaled by \a scale, the step for a spectral
 * density and 1 for a covariance, as a tuple of one FramedNoisePart where a mark places it in the other frame than its
 * group's, and an empty tuple otherwise.
 */
template <typename Scalar, typename Space, typename Part>
[[nodiscard]] auto
framedNoisePart([[maybe_unused]] Space const & space, [[maybe_unused]] Part const & part, [[maybe_unused]] Scalar scale)
{
    using X = std::remove_cvref_t<typename NoisePartPlacement<Part>::Value>;
    if constexpr (!isFrameMark<X>)
    {
        return std::tuple<>{};
    }
    else
    {
        // checkNoiseFrame() refused a mark placed on a selection of repetitions or by onEach().
        using Path = typename NoisePartPlacement<Part>::PathType;
        using Location = typename PoseLocationOf<Space, Path>::type;
        constexpr bool InPose = !std::is_same_v<Path, WholeSpace> && Location::part != PosePart::none;
        using UnitPath = std::conditional_t<InPose, typename Location::UnitPath, Path>;
        auto const & unit = [&]() -> auto const & {
            if constexpr (std::is_same_v<UnitPath, WholeSpace>)
            {
                return space;
            }
            else
            {
                return pathBlock<UnitPath>(space);
            }
        }();
        using Unit = std::remove_cvref_t<decltype(unit)>;
        using Frame = typename MarkFrame<X>::type;
        constexpr bool Isotropic = isScalarMark<X>;
        auto const rowsOf = [&]<typename P, bool Differences>() {
            if constexpr (std::is_same_v<P, WholeSpace>)
            {
                return BlockRows{0, Differences ? differenceDimension(space) : valueDimension(space)};
            }
            else if constexpr (Differences)
            {
                return differenceBlockRows<P>(space);
            }
            else
            {
                return blockRows<P>(space);
            }
        };
        if constexpr (std::is_same_v<Frame, typename FrameOf<Unit>::type>
                      || (Isotropic && InPose && Location::part == PosePart::vectors))
        {
            // Noise equal on every axis of a pose's vector is the same in either frame.
            return std::tuple<>{};
        }
        else if constexpr (Isotropic && isPoseWithoutChildren<Unit>()
                           && (!InPose || Location::part == PosePart::rotation))
        {
            BlockRows const values = rowsOf.template operator()<UnitPath, false>();
            BlockRows const differences = rowsOf.template operator()<UnitPath, true>();
            return std::tuple{IsotropicRotationNoise<Unit, Scalar, std::is_same_v<Frame, frames::Parent>>{
                unit,
                values.start,
                differences.start,
                scale * Scalar(NoisePartPlacement<Part>::value(part).value)
            }};
        }
        else
        {
            BlockRows const values = rowsOf.template operator()<UnitPath, false>();
            BlockRows const differences = rowsOf.template operator()<UnitPath, true>();
            BlockRows const rows = rowsOf.template operator()<Path, true>();
            using Dense = decltype(FramedNoisePart<Unit, Scalar, false>::q);
            Dense q = Dense::Zero(rows.size, rows.size);
            addSpectralDensity(q, BlockRows{0, rows.size}, NoisePartPlacement<Part>::value(part), scale);
            return std::tuple{FramedNoisePart<Unit, Scalar, std::is_same_v<Frame, frames::Parent>>{
                unit,
                values.start,
                differences.start,
                rows.start - differences.start,
                std::move(q)
            }};
        }
    }
}

/** \returns the parts of the noise of the process model \a model over the step \a dt in \a space that a mark places in
 * the other frame than their group's, a tuple of FramedNoisePart: those of continuousNoise() and of additiveNoise()
 * placed on blocks, and of each part of a Blockwise. A model placed by place<>() or onEach() holds no mark of a frame
 * where its turn would be needed, which is not built.
 */
template <typename Scalar, typename Model, typename Space>
[[nodiscard]] auto
framedNoiseParts([[maybe_unused]] Model const & model, [[maybe_unused]] Space const & space, [[maybe_unused]] Scalar dt)
{
    if constexpr (isBlockwise<Model>)
    {
        return std::apply(
            [&](auto const &... part) {
                return std::tuple_cat(framedNoiseParts<Scalar>(part, space, dt)...);
            },
            model.parts()
        );
    }
    else if constexpr (requires { model.template namedArgument<NamedArgumentKind::reads>(); })
    {
        auto const continuous = [&] {
            if constexpr (Model::template has<NamedArgumentKind::continuousNoise>)
            {
                return std::apply(
                    [&](auto const &... part) {
                        return std::tuple_cat(framedNoisePart<Scalar>(space, part, dt)...);
                    },
                    model.template namedArgument<NamedArgumentKind::continuousNoise>().parts()
                );
            }
            else
            {
                return std::tuple<>{};
            }
        }();
        auto const additive = [&] {
            if constexpr (Model::template has<NamedArgumentKind::additiveNoise>)
            {
                using Noise = typename Model::template NamedArgumentType<NamedArgumentKind::additiveNoise>;
                if constexpr (Noise::Placed)
                {
                    return std::apply(
                        [&](auto const &... part) {
                            return std::tuple_cat(framedNoisePart<Scalar>(space, part, Scalar(1))...);
                        },
                        model.template namedArgument<NamedArgumentKind::additiveNoise>().parts()
                    );
                }
                else
                {
                    return std::tuple<>{};
                }
            }
            else
            {
                return std::tuple<>{};
            }
        }();
        return std::tuple_cat(continuous, additive);
    }
    else
    {
        return std::tuple<>{};
    }
}

/** The tuple of FramedNoisePart of the process model \a Model in the state space \a Space (framedNoiseParts()). */
template <typename Model, typename Space, typename Scalar>
using FramedNoiseParts = decltype(framedNoiseParts<Scalar>(
    std::declval<Model const &>(),
    std::declval<Space const &>(),
    std::declval<Scalar>()
));

/** Whether a part of the noise of the process model \a Model in \a Space is placed in the other frame than its
 * group's, so that its \f$ Q \f$ is turned at each step's mean (FramedNoise).
 */
template <typename Model, typename Space>
inline constexpr bool turnsNoise = std::tuple_size_v<FramedNoiseParts<Model, Space, double>> != 0;

/** \returns the process noise \f$ Q \f$ of \a model over \a dt in \a space, a matrix in \a Scalar
 * over the space's differences: the model's noise over its output, placed on the blocks it writes,
 * or the whole of it for a whole-state model; a diagonal, NoiseDiagonal, where the model's own is one
 * (decisions.md [diagonal-noise])
 */
template <typename Scalar, ProcessModel Model, Space S>
[[nodiscard]] auto
processNoise(Model const & model, S const & space, Scalar dt)
{
    using Matrix = typename Moments<S, Scalar>::MatrixType;
    if constexpr (writesWholeState<Model>)
    {
        auto const q = model.template noiseOver<Scalar>(space, dt);
        if constexpr (DiagonalExpression<std::remove_cvref_t<decltype(q)>>)
        {
            return NoiseDiagonal<S, Scalar>{q.diagonal()};
        }
        else
        {
            return Matrix{q};
        }
    }
    else
    {
        return processNoiseOfBlocks<Scalar>(model, space, dt);
    }
}

/** A call of a process model \a Call (an Observed of the model and the call's arguments, with no
 * method or observation) resolved against the state space \a Space (decisions.md [model-arguments]):
 * its reads() resolved against the state and the arguments (ResolvedReads), its output space
 * built from the state's blocks, and its function called on the whole state, with its input
 * gathered once per evaluation and its result written into the next state by block, a returned
 * Jacobian expanded to the whole state's differences and split by uncertain input. A propagation
 * resolves its model once, at its start, and reads this. Valid while the call and the space are.
 */
template <typename Call, typename Space>
class ResolvedProcess : public ResolvedReads<typename Call::ModelType, typename Call::ArgumentsType, Space>
{
    /** The reads() resolved, which this builds on. */
    using Base = ResolvedReads<typename Call::ModelType, typename Call::ArgumentsType, Space>;

public:

    using CallType = Call;                          ///< the call
    using Model = typename Call::ModelType;         ///< the model
    using Function = typename Model::FunctionType;  ///< its function

    static_assert(
        tagsOutsideState<typename NoiseNamesOfFunction<Function>::type, Space>,
        "the white noise a model given returnsTimeDerivative() reads by tag is in no state: where the state has a "
        "block of the tag's name, place continuousNoise() on that block, or give the noise a tag of its own"
    );

    using Base::InputCount;
    using Base::ItemCount;
    using Base::StateCount;
    using typename Base::In;
    using typename Base::Reads;

    /** Argument \a J of the call. */
    template <std::size_t J>
    using Argument = typename Base::template Argument<J>;

    /** A vector in the input space, in \a T. */
    template <typename T>
    using InVector = typename Base::template InVector<T>;

    /** The paths of the blocks written, a TagPaths. */
    using WritePaths = typename Model::WritePaths;

    static constexpr std::size_t WriteCount = std::tuple_size_v<typename PathsOf<WritePaths>::type>;  ///< how many

    /** \returns whether the step's Jacobian over the state's differences, \f$ F \f$, is the identity whatever the
     * state, so that a propagation skips \f$ F P F^T \f$: a model that reads blocks of the state by name, none of them
     * selected or a part of a pose, writes each block of the state it reads and reads each it writes, and whose
     * function returns the identity in each one's columns (identityColumnsOf()). A localVelocity() in the parent
     * frame with a velocity that is an input of the call is one, and a RandomWalk.
     */
    [[nodiscard]] static consteval bool
    identityTransition()
    {
        if constexpr (Whole)
        {
            return false;
        }
        else
        {
            using Paths = typename PathsOf<WritePaths>::type;
            constexpr bool everyWrittenRead = []<std::size_t... K>(std::index_sequence<K...>) {
                return (writtenIsRead<std::tuple_element_t<K, Paths>>() && ...);
            }(std::make_index_sequence<WriteCount>{});
            constexpr bool everyItemIdentity = []<std::size_t... I>(std::index_sequence<I...>) {
                return (identityItem<I, Paths>() && ...);
            }(std::make_index_sequence<ItemCount>{});
            return everyWrittenRead && everyItemIdentity;
        }
    }

private:

    /** \returns whether the block written at \a Path is read from the state, as identityTransition() needs */
    template <typename Path>
    [[nodiscard]] static consteval bool
    writtenIsRead()
    {
        return []<std::size_t... I>(std::index_sequence<I...>) {
            return (
                (Base::template itemInState<I>() && std::is_same_v<typename Base::template Item<I>::PathType, Path>)
                || ...
            );
        }(std::make_index_sequence<ItemCount>{});
    }

    /** \returns whether item \a I keeps identityTransition(): an input of the call, or a block of the state, not
     * selected or a part of a pose, that is among the blocks written, \a Paths, and in whose columns the function
     * returns the identity
     */
    template <std::size_t I, typename Paths>
    [[nodiscard]] static consteval bool
    identityItem()
    {
        using Item = typename Base::template Item<I>;
        if constexpr (!Base::template itemInState<I>())
        {
            return true;
        }
        else if constexpr (Item::Selected || Base::template itemPart<I>() != PosePart::none)
        {
            return false;
        }
        else
        {
            constexpr bool written = []<std::size_t... K>(std::index_sequence<K...>) {
                return (std::is_same_v<typename Item::PathType, std::tuple_element_t<K, Paths>> || ...);
            }(std::make_index_sequence<std::tuple_size_v<Paths>>{});
            return written && identityColumnsOf<Function, typename Item::NameType, In>();
        }
    }

public:

    /// whether the model reads and writes the whole state (decisions.md [whole-state-models])
    static constexpr bool Whole = writesWholeState<Model>;

    /** The output space: the Composite of the blocks written, or the state's space for a whole-state
     * model.
     */
    using Out = OutputSpaceIn<Model, Space>;

    /// whether the function is affine in its whole input and touches no part of a pose, so its Jacobian over
    /// the state's differences is the same at every point
    static constexpr bool Affine = affineInEverything<Model>() && !touchesPoseParts<Model, Space>();

    /** \returns whether a row of the step's Jacobian over the state's differences is known from the types to be
     * the same at every state (constantJacobianRows())
     */
    [[nodiscard]] static consteval bool
    hasConstantJacobianRows()
    {
        return std::ranges::any_of(constantWrites(), std::identity{});
    }

    /** \returns a vector over the state's differences in \a Scalar, one in each coordinate whose row of the
     * step's Jacobian over the state is the same at every state, by constantJacobianWrites(), and zero in the
     * others
     */
    template <typename Scalar>
    [[nodiscard]] DifferenceVector<Space, Scalar>
    constantJacobianRows() const
    {
        constexpr std::array<bool, WriteCount> constant = constantWrites();
        DifferenceVector<Space, Scalar> rows = DifferenceVector<Space, Scalar>::Zero(m_stateDifferenceSize);
        for (std::size_t k = 0; k < WriteCount; ++k)
        {
            if (!constant[k])
            {
                continue;
            }
            if constexpr (Runs)
            {
                rows.segment(m_writeDifferenceRows[k].start, m_writeDifferenceRows[k].size).setOnes();
            }
            else
            {
                for (Eigen::Index r = 0; r < m_outDifferenceRows[k].size; ++r)
                {
                    rows(m_writeDifferenceIndices(m_outDifferenceRows[k].start + r)) = Scalar(1);
                }
            }
        }
        return rows;
    }

    /// whether the function returns its Jacobian with its value
    static constexpr bool ReturnsJacobian = returnsStepJacobianIn<Model, Space, double>;

    /// whether the step turns each PoseGroup in its parent frame whole (turnParentPoses())
    static constexpr bool TurnsParentPoses = turnsParentPoses<Model, Space>();

    /// whether the rows of the state each item of writes() names are one run (writesRuns), so that
    /// they are written by block; a model that writes a list of repetitions writes through indices
    static constexpr bool Runs = [] {
        if constexpr (Whole)
        {
            return true;
        }
        else
        {
            return writesRuns<Model>;
        }
    }();

private:

    using Base::argumentOf;
    using Base::inputItems;
    using Base::m_differenceRows;
    using Base::m_in;
    using Base::m_reads;
    using Base::m_stateDifferenceSize;
    using Base::stateIndexOf;
    using Base::stateItems;

    /** \returns for each block written, whether its rows of the step's Jacobian over the state are the same at
     * every state: constantJacobianWrites(), or for a whole-state model whether it is affine
     */
    [[nodiscard]] static consteval std::array<bool, WriteCount>
    constantWrites()
    {
        if constexpr (Whole)
        {
            std::array<bool, WriteCount> constant{};
            constant.fill(Affine);
            return constant;
        }
        else
        {
            return constantJacobianWrites<Space, turnsParentPoses<Model, Space>()>(std::type_identity<Model>{});
        }
    }

public:

    /** Resolves \a call against \a space, which both outlive this. */
    ResolvedProcess(Call const & call, Space const & space)
        : Base{call.arguments(), space, call.model()}
        , m_call{call}
        , m_out{outputOf(call.model(), space)}
        , m_stateSize{valueDimension(space)}
    {
        if constexpr (Whole)
        {
            m_writeRows[0] = m_outRows[0] = BlockRows{0, m_stateSize};
            m_writeDifferenceRows[0] = m_outDifferenceRows[0] = BlockRows{0, differenceDimension(space)};
        }
        else
        {
            auto const & writes = call.model().template namedArgument<NamedArgumentKind::writes>();
            [&]<std::size_t... K>(std::index_sequence<K...>) {
                ((m_outRows[K] = blockRows<WriteNameAt<Model, K>>(m_out),
                  m_outDifferenceRows[K] = differenceBlockRows<WriteNameAt<Model, K>>(m_out)),
                 ...);
                if constexpr (Runs)
                {
                    ((m_writeRows[K] = itemRun<WriteItemAt<Model, K>, false>(space, writeSelection<K>(writes)),
                      m_writeDifferenceRows[K] =
                          itemRun<WriteItemAt<Model, K>, true>(space, writeSelection<K>(writes))),
                     ...);
                }
                else
                {
                    m_writeIndices.resize(valueDimension(m_out));
                    m_writeDifferenceIndices.resize(differenceDimension(m_out));
                    ((m_writeRows[K] = writeItemRows<WriteItemAt<Model, K>, false>(
                          space,
                          writeSelection<K>(writes),
                          m_writeIndices,
                          m_outRows[K].start
                      ),
                      m_writeDifferenceRows[K] = writeItemRows<WriteItemAt<Model, K>, true>(
                          space,
                          writeSelection<K>(writes),
                          m_writeDifferenceIndices,
                          m_outDifferenceRows[K].start
                      )),
                     ...);
                }
            }(std::make_index_sequence<WriteCount>{});
        }
    }

    /** \returns the model */
    [[nodiscard]] Model const &
    model() const
    {
        return m_call.model();
    }

    /** \returns the output space instance, the written blocks' from the state */
    [[nodiscard]] Out const &
    out() const
    {
        return m_out;
    }

    /** \returns the process noise \f$ Q \f$ over \a dt, in \a Scalar over the state's differences: what
     * every propagation over a step it is given takes, and so where a model that holds one step is
     * refused (internal::holdsOneStep); FixedStepModel computes its \f$ Q \f$ by processNoise(). Where a
     * part of the noise is placed in the other frame than its group's (turnsNoise), a FramedNoise, which
     * the propagation turns at the step's mean (noiseAt()).
     */
    template <typename Scalar>
    [[nodiscard]] auto
    noise(Scalar dt) const
    {
        if constexpr (holdsArgumentOfKind<ArgumentKind::processNoise, typename Call::ArgumentsType>)
        {
            // The call's processNoise() in place of the model's (decisions.md [adaptive-noise]).
            using Matrix = typename Moments<Space, Scalar>::MatrixType;
            Matrix result = std::apply(
                [](auto const &... args) {
                    return processNoiseOr<Matrix>(std::monostate{}, args...);
                },
                m_call.arguments()
            );
            EMRYS_FILTER_ASSERT(
                result.rows() == m_stateDifferenceSize && result.cols() == m_stateDifferenceSize
                && "processNoise() is over the whole state's differences"
            );
            return result;
        }
        else
        {
            return modelNoise(dt);
        }
    }

    /** noise() of the model's own noise, which a call's processNoise() replaces. */
    template <typename Scalar>
    [[nodiscard]] auto
    modelNoise(Scalar dt) const
    {
        static_assert(
            !hasStateNoise<Model>,
            "the process noise of a model given returnsTimeDerivative() and continuousNoise() is integrated from "
            "the state the step starts from, so this propagation, which takes one Q for every state, does not "
            "take it (issue #49)"
        );
        if constexpr (turnsNoise<Model, Space>)
        {
            return FramedNoise<typename Moments<Space, Scalar>::MatrixType, FramedNoiseParts<Model, Space, Scalar>>{
                rawNoise(dt),
                framedNoiseParts<Scalar>(model(), *this->m_stateSpace, dt)
            };
        }
        else
        {
            return rawNoise(dt);
        }
    }

    /** \returns the process noise \f$ Q \f$ of the step \a dt from \a mean, a vector in the state space, in
     * \a Scalar over the state's differences: for a model whose noise depends on the state the step starts from
     * (hasStateNoise), the covariance equation the function integrates from \a mean, with any uncertain input
     * at its mean (decisions.md [time-derivative-models]); for any other, noise(), which \a mean does not change
     */
    template <typename Scalar, typename Mean>
    [[nodiscard]] auto
    noise(Scalar dt, Mean const & mean) const
    {
        if constexpr (hasStateNoise<Model>
                      && !holdsArgumentOfKind<ArgumentKind::processNoise, typename Call::ArgumentsType>)
        {
            static_assert(
                !turnsNoise<Model, Space>,
                "a part of continuousNoise() placed in the other frame than its group's is not built for a model "
                "given returnsTimeDerivative() (issue #49)"
            );
            EMRYS_FILTER_ASSERT(mean.size() == m_stateSize && "the state does not fit the space");
            auto const x = this->template gatherFromRows<Scalar>(mean, Eigen::Index{0}, std::tuple<>{});
            return scatteredNoise<Scalar>(model().template noiseFrom<Scalar>(m_in, m_out, x, dt));
        }
        else
        {
            return noise<Scalar>(dt);
        }
    }

    /** \returns noise() with each part placed as it is given, in whatever frame its mark names. */
    template <typename Scalar>
    [[nodiscard]] typename Moments<Space, Scalar>::MatrixType
    rawNoise(Scalar dt) const
    {
        static_assert(
            !holdsOneStep<std::remove_cvref_t<decltype(model())>>,
            "a process model with additiveNoise(), the Q of one step, or a constant item in affine(), whose "
            "coefficient follows no step, holds one step, so only fixedStep(model, dt) propagates it; give "
            "continuousNoise() and a function of the step for a step that varies"
        );
        return scatteredNoise<Scalar>(denseOf(model().template noiseOver<Scalar>(m_out, dt)));
    }

    /** \returns \a partial, a noise over the differences of the output space, placed on the rows and columns of
     * the blocks written, zero elsewhere, a matrix in \a Scalar over the state's differences
     */
    template <typename Scalar, typename Partial>
    [[nodiscard]] typename Moments<Space, Scalar>::MatrixType
    scatteredNoise(Partial const & partial) const
    {
        using Matrix = typename Moments<Space, Scalar>::MatrixType;
        Matrix q = Matrix::Zero(m_stateDifferenceSize, m_stateDifferenceSize);
        if constexpr (!Runs)
        {
            for (Eigen::Index r = 0; r < m_writeDifferenceIndices.size(); ++r)
            {
                for (Eigen::Index c = 0; c < m_writeDifferenceIndices.size(); ++c)
                {
                    q(m_writeDifferenceIndices(r), m_writeDifferenceIndices(c)) = partial(r, c);
                }
            }
        }
        else
        {
            for (std::size_t k = 0; k < WriteCount; ++k)
            {
                for (std::size_t l = 0; l < WriteCount; ++l)
                {
                    q.block(
                        m_writeDifferenceRows[k].start,
                        m_writeDifferenceRows[l].start,
                        m_writeDifferenceRows[k].size,
                        m_writeDifferenceRows[l].size
                    ) =
                        partial.block(
                            m_outDifferenceRows[k].start,
                            m_outDifferenceRows[l].start,
                            m_outDifferenceRows[k].size,
                            m_outDifferenceRows[l].size
                        );
                }
            }
        }
        return q;
    }

    /// whether the model is a continuous-time one, given returnsTimeDerivative() and not discretized()
    static constexpr bool ContinuousTime = isContinuousTime<Model>;

    /** \returns how many equal steps of its integrator a continuous-time model takes over \a dt */
    template <typename TimeScalar>
        requires ContinuousTime
    [[nodiscard]] Eigen::Index
    stepsOver(TimeScalar dt) const
    {
        return model().stepsOver(dt);
    }

    /** \returns the time derivative of a continuous-time model at \a state, a vector in the state space, with its
     * noise at zero and any uncertain input at its mean: a vector over the state's differences, zero in the rows
     * of the blocks it does not write
     */
    template <typename State>
        requires ContinuousTime
    [[nodiscard]] DifferenceVector<Space, ScalarOf<State>>
    timeDerivativeOf(State const & state) const
    {
        using T = ScalarOf<State>;
        EMRYS_FILTER_ASSERT(state.size() == m_stateSize && "the state does not fit the space");
        auto const x = this->template gatherFromRows<T>(state, Eigen::Index{0}, std::tuple<>{});
        auto const partial = model().timeDerivativeAt(m_in, m_out, x);
        DifferenceVector<Space, T> result = DifferenceVector<Space, T>::Zero(m_stateDifferenceSize);
        if constexpr (!Runs)
        {
            for (Eigen::Index r = 0; r < m_writeDifferenceIndices.size(); ++r)
            {
                result(m_writeDifferenceIndices(r)) = partial(r);
            }
        }
        else
        {
            for (std::size_t k = 0; k < WriteCount; ++k)
            {
                result.segment(m_writeDifferenceRows[k].start, m_writeDifferenceRows[k].size) =
                    partial.segment(m_outDifferenceRows[k].start, m_outDifferenceRows[k].size);
            }
        }
        return result;
    }

    /** Whether a draw of the step depends on the state beyond the step's value: a continuous-time model, drawn by
     * the Euler-Maruyama method, or a discretized() one, whose noise is integrated from the state
     * (sampleWithNormals())
     */
    static constexpr bool DrawsFromState = ContinuousTime || hasStateNoise<Model>;

    /** \returns how many standard normals sampleWithNormals() takes over \a dt: the state's differences once per
     * step of a continuous-time model's integrator, and once for any other
     */
    template <typename TimeScalar>
    [[nodiscard]] Eigen::Index
    drawRows(TimeScalar dt) const
    {
        if constexpr (ContinuousTime)
        {
            return stepsOver(dt) * m_stateDifferenceSize;
        }
        else
        {
            return m_stateDifferenceSize;
        }
    }

    /** \returns a draw of the state \a dt after \a state, a vector in the state space, from \a z, drawRows() standard
     * normals (decisions.md [time-derivative-models]). A continuous-time model is drawn by the Euler-Maruyama
     * method over the steps of its integrator: each step \f$ h \f$ moves the state by plus() by
     * \f$ h f(x) + \sqrt{h} \, S z_j \f$, with \f$ S S^T = L(x) Q_c L(x)^T + Q_w \f$ at the step's start and
     * \f$ z_j \f$ the step's normals. Any other is its step from \a state moved by \f$ S z \f$, with
     * \f$ S S^T \f$ its process noise from \a state.
     */
    template <typename State, typename Scalar, typename Z>
    [[nodiscard]] typename Moments<Space, Scalar>::VectorType
    sampleWithNormals(State const & state, Scalar dt, Z const & z) const
    {
        static_assert(
            !ContinuousTime || InputCount == 0,
            "a draw of a model given returnsTimeDerivative() takes no uncertain input of the call: give the model as "
            "discretized(model), or the input as sure<Tag>(value)"
        );
        using Vector = typename Moments<Space, Scalar>::VectorType;
        using Difference = DifferenceVector<Space, Scalar>;
        Space const & space = *this->m_stateSpace;
        EMRYS_FILTER_ASSERT(z.size() == drawRows(dt) && "a draw takes drawRows() standard normals");
        Eigen::Index const n = m_stateDifferenceSize;
        if constexpr (ContinuousTime)
        {
            Vector x = state;
            Eigen::Index const count = stepsOver(dt);
            Scalar const h = dt / static_cast<Scalar>(count);
            using std::abs;
            using std::sqrt;
            Scalar const root = sqrt(abs(h));
            for (Eigen::Index step = 0; step < count; ++step)
            {
                Difference const drift = timeDerivativeOf(x);
                auto const factor = defaultRoot(diffusionOf<Scalar>(x));
                Difference const normals = z.segment(step * n, n);
                Difference const move = h * drift + root * multiply(factor, normals);
                x = Emrys::plus(space, x, move);
            }
            normalizeValues(space, x);
            return x;
        }
        else
        {
            Vector const moved{propagateValue(state, dt)};
            auto const factor =
                defaultRoot(denseCovariance<typename Moments<Space, Scalar>::MatrixType>(noise<Scalar>(dt, state)));
            Difference const normals = z;
            Vector x = Emrys::plus(space, moved, Difference{multiply(factor, normals)});
            normalizeValues(space, x);
            return x;
        }
    }

    /** \returns a draw of the state \a dt after \a state under a continuous-time model, by the Euler-Maruyama method
     * with standard normals drawn from \a rng (sampleWithNormals())
     */
    template <typename State, typename Scalar, typename G>
        requires ContinuousTime
    [[nodiscard]] typename Moments<Space, Scalar>::VectorType
    sampleByEulerMaruyama(State const & state, Scalar dt, G & rng) const
    {
        Eigen::Matrix<Scalar, Eigen::Dynamic, 1> z(drawRows(dt));
        fillStandardNormal(z, rng);
        return sampleWithNormals(state, dt, z);
    }

    /** \returns \f$ L(x) Q_c L(x)^T + Q_w \f$ of a continuous-time model at \a state, a vector in the state space,
     * a matrix in \a Scalar over the state's differences: the covariance its noise adds per unit of time, zero
     * outside the blocks it writes
     */
    template <typename Scalar, typename State>
        requires ContinuousTime
    [[nodiscard]] typename Moments<Space, Scalar>::MatrixType
    diffusionOf(State const & state) const
    {
        EMRYS_FILTER_ASSERT(state.size() == m_stateSize && "the state does not fit the space");
        auto const x = this->template gatherFromRows<Scalar>(state, Eigen::Index{0}, std::tuple<>{});
        return scatteredNoise<Scalar>(model().template diffusionAt<Scalar>(m_in, m_out, x));
    }

    /** \returns the state \a state moved forward by \a dt: the function at the blocks read and at the
     * uncertain inputs \a inputs, one vector each in the order of inputs(), or at their means when
     * none is given, written into a copy of the state by block. Not normalized. Where the function
     * returns its Jacobian, a WithJacobian whose Jacobian is one matrix over the whole state's
     * differences, or with uncertain inputs a tuple of that and one block per input, as the
     * transform takes them (decisions.md [returned-jacobians]).
     */
    template <typename State, typename TimeScalar, typename... Inputs>
    [[nodiscard]] auto
    propagate(State const & state, TimeScalar dt, Inputs const &... inputs) const
    {
        auto result = returnedAt(state, dt, inputs...);
        using Result = std::remove_cvref_t<decltype(result)>;
        auto y = scattered(state, valueOf(result));
        if constexpr (isWithJacobian<Result>)
        {
            return withJacobian(std::move(y), expand(result.jacobian, state, y));
        }
        else
        {
            return y;
        }
    }

    /** \returns propagate() with a function given writesJacobians() asked for the Jacobian of the
     * blocks the factored transform reads alone (factoredBlocks()), zero in the others' columns
     */
    template <bool Shared = true, typename State, typename TimeScalar, typename... Inputs>
    [[nodiscard]] auto
    propagateFactored(State const & state, TimeScalar dt, Inputs const &... inputs) const
    {
        static_assert(
            sizeof...(Inputs) == InputCount || sizeof...(Inputs) == 0,
            "the step takes one vector per uncertain input, or none to read each at its mean"
        );
        EMRYS_FILTER_ASSERT(state.size() == m_stateSize && "the state does not fit the space");
        auto const x = this->template gatherFromRows<ScalarOf<State>>(
            state,
            Eigen::Index{0},
            std::tuple<Inputs const &...>{inputs...}
        );
        constexpr auto wanted = Base::template factoredBlocks<std::tuple_size_v<InputBlocks<In>>, Shared>();
        auto result = vectorReturned(callWantedForm(model().function(), wanted, m_in, m_out, x, dt));
        using Result = std::remove_cvref_t<decltype(result)>;
        auto y = scattered(state, valueOf(result));
        if constexpr (isWithJacobian<Result>)
        {
            return withJacobian(std::move(y), expand(result.jacobian, state, y));
        }
        else
        {
            return y;
        }
    }

    /** \returns the value of propagate() alone: the state \a state moved forward by \a dt at the
     * uncertain inputs \a inputs, not normalized. A Jacobian that the function returns is not
     * expanded to the whole state, which costs more than the step of a small state: what a caller
     * that would discard it calls, such as a particle's step, a sigma point's, and the mean's under a
     * cached transition.
     */
    template <typename State, typename TimeScalar, typename... Inputs>
    [[nodiscard]] typename Moments<Space, ScalarOf<State>>::VectorType
    propagateValue(State const & state, TimeScalar dt, Inputs const &... inputs) const
    {
        static_assert(
            sizeof...(Inputs) == InputCount || sizeof...(Inputs) == 0,
            "the step takes one vector per uncertain input, or none to read each at its mean"
        );
        EMRYS_FILTER_ASSERT(state.size() == m_stateSize && "the state does not fit the space");
        auto const x = this->template gatherFromRows<ScalarOf<State>>(
            state,
            Eigen::Index{0},
            std::tuple<Inputs const &...>{inputs...}
        );
        // A function that writes its Jacobians is asked for none (decisions.md [returned-jacobians]).
        return scattered(state, vectorReturned(callValueForm(model().function(), m_in, m_out, x, dt)));
    }

    /// whether the function is given writesHessians(), so that propagateHessians() asks for them
    static constexpr bool WritesHessians = writesPointHessians<Function>;

    /** \returns the state \a state moved forward by \a dt at the uncertain inputs \a inputs, with the
     * function, given writesHessians(), asked for its Hessians: a WithHessians whose value is propagate()'s,
     * whose Jacobian is over the joint differences of the whole state and then each input's, and whose
     * Hessians are one per difference coordinate of the state, the function's in the rows it writes and zero
     * in the rows it leaves, which the step copies (decisions.md [second-order-methods])
     */
    template <typename State, typename TimeScalar, typename... Inputs>
    [[nodiscard]] auto
    propagateHessians(State const & state, TimeScalar dt, Inputs const &... inputs) const
        requires WritesHessians
    {
        static_assert(sizeof...(Inputs) == InputCount, "the step takes one vector per uncertain input");
        EMRYS_FILTER_ASSERT(state.size() == m_stateSize && "the state does not fit the space");
        using T = ScalarOf<State>;
        auto const x =
            this->template gatherFromRows<T>(state, Eigen::Index{0}, std::tuple<Inputs const &...>{inputs...});
        auto joint = this->template jointHessians<true>(model().function().withHessians(m_in, m_out, x, dt));
        constexpr int S = valueDimensionAtCompileTime<DifferenceSpace<Space>>;
        constexpr int SMax = maxValueDimensionAtCompileTime<DifferenceSpace<Space>>;
        constexpr int N = Base::template JointDifferenceSize<true, false>;
        constexpr int NMax = Base::template JointDifferenceSize<true, true>;
        using Jacobian = MatrixOf<T, S, N, SMax, NMax>;
        using Hessians = MatrixOf<T, sizeProduct<S, N>, N, sizeProduct<SMax, NMax>, NMax>;
        Eigen::Index const n = joint.jacobian.cols();
        Eigen::Index const s = m_stateDifferenceSize;
        // A row the step leaves is the state's own: the identity in the state's columns, and no curvature.
        Jacobian jacobian = Jacobian::Zero(s, n);
        jacobian.leftCols(s).setIdentity();
        Hessians hessians = Hessians::Zero(s * n, n);
        auto const copyRows = [&](Eigen::Index out, Eigen::Index row, Eigen::Index count) {
            jacobian.middleRows(row, count) = joint.jacobian.middleRows(out, count);
            hessians.middleRows(row * n, count * n) = joint.hessians.middleRows(out * n, count * n);
        };
        if constexpr (Runs)
        {
            for (std::size_t k = 0; k < WriteCount; ++k)
            {
                copyRows(m_outDifferenceRows[k].start, m_writeDifferenceRows[k].start, m_writeDifferenceRows[k].size);
            }
        }
        else
        {
            for (Eigen::Index r = 0; r < m_writeDifferenceIndices.size(); ++r)
            {
                copyRows(r, m_writeDifferenceIndices(r), 1);
            }
        }
        auto y = scattered(state, joint.value);
        return WithHessians<decltype(y), Jacobian, Hessians>{std::move(y), std::move(jacobian), std::move(hessians)};
    }

    /// whether the function is batched, given batched() (decisions.md [batched-functions])
    static constexpr bool BatchedFunction = takesBatches<Function>;

    /** A matrix whose columns are vectors in the space \a S, in \a T: a batch's input or output. */
    template <typename S, typename T>
    using Columns =
        MatrixOf<T, valueDimensionAtCompileTime<S>, Eigen::Dynamic, maxValueDimensionAtCompileTime<S>, Eigen::Dynamic>;

    /** Writes into \a column the input of the point \a state, a vector in the state space, at the
     * uncertain inputs \a inputs, one vector each in the order of inputs(), or with none each at its
     * mean: a column of a batch.
     */
    template <typename T, typename Column, typename State, typename... Inputs>
    void
    gatherColumn(Column && column, State const & state, Inputs const &... inputs) const
    {
        static_assert(
            sizeof...(Inputs) == InputCount || sizeof...(Inputs) == 0,
            "the step takes one vector per uncertain input, or none to read each at its mean"
        );
        column = this->template gatherFromRows<T>(state, Eigen::Index{0}, std::tuple<Inputs const &...>{inputs...});
    }

    /** \returns the most points the batched function is given in one call, batchSize() */
    [[nodiscard]] Eigen::Index
    batchSize() const
        requires BatchedFunction
    {
        return batchSizeOf(model().function());
    }

    /** Calls the batched function once over \a x, the inputs of a batch, a column per point, over
     * \a dt, writing into \a y a column per point in the output space, with no Jacobian wanted
     * (decisions.md [batched-functions]).
     */
    template <typename X, typename TimeScalar, typename Y>
    void
    stepBatch(X const & x, TimeScalar dt, Y && y) const
        requires BatchedFunction
    {
        callBatched(model().function(), m_in, m_out, x, y, dt);
    }

    /** Writes into \a y the states \a states, a column each in the state space, moved forward by
     * \a dt by one call of the batched function, column \a j at column \a j of each of \a inputs,
     * the uncertain inputs in the order of inputs(): propagate() at each column, not normalized
     * (decisions.md [batched-functions]).
     */
    template <typename Y, typename States, typename TimeScalar, typename... Inputs>
    void
    propagateColumns(Y & y, States const & states, TimeScalar dt, Inputs const &... inputs) const
        requires BatchedFunction
    {
        auto const x = gatherStates<Y>(states, inputs...);
        auto values = internal::uninitialized<ValuesOf<Y, typename States::Scalar>>();
        values.resize(valueDimension(m_out), states.cols());
        stepBatch(x, dt, values);
        scatterColumns(y, states, values);
    }

    /** propagateColumns() with the step's Jacobian over the items the model's affine() factors out
     * written into \a jacobians, a block of columns per point in the order of reads(), the coordinates
     * affineCoordinates() gives, its rows the whole state's differences: the identity on a state block
     * factored out and not written, which the step carries, and the function's rows on the blocks
     * written (internal::callBatchedWithJacobians())
     */
    template <typename Y, typename J, typename States, typename TimeScalar, typename... Inputs>
    void
    propagateColumnsWithAffineJacobians(
        Y & y,
        J & jacobians,
        States const & states,
        TimeScalar dt,
        Inputs const &... inputs
    ) const
        requires BatchedFunction
    {
        using T = typename States::Scalar;
        auto const x = gatherStates<Y>(states, inputs...);
        Eigen::Index const count = states.cols();
        auto values = internal::uninitialized<ValuesOf<Y, T>>();
        values.resize(valueDimension(m_out), count);
        Eigen::Index const l = jacobians.cols() / std::max<Eigen::Index>(count, 1);
        using OutJacobians = MatrixOf<
            T,
            valueDimensionAtCompileTime<DifferenceSpace<Out>>,
            J::ColsAtCompileTime,
            maxValueDimensionAtCompileTime<DifferenceSpace<Out>>,
            J::MaxColsAtCompileTime>;
        auto outJacobians = internal::uninitialized<OutJacobians>();
        outJacobians.resize(differenceDimension(m_out), l * count);
        stepBatchWithAffineJacobians(x, dt, values, outJacobians);
        scatterColumns(y, states, values);
        scatterAffineJacobians(jacobians, outJacobians, count);
    }

    /// whether the batched function's Jacobian is taken in dual numbers, its mark giving none
    static constexpr bool DifferentiatesBatches =
        BatchedFunction && std::is_same_v<BatchMarkOrNone<Function>, NoJacobians>;

    /** Calls the batched function once over \a x, the inputs of a batch, a column per point, over \a dt,
     * writing into \a values a column per point in the output space and into \a outJacobians its Jacobian
     * over the items the model's affine() factors out, a block of columns per point with a row per
     * output difference, any dual numbers it is differentiated in made in \a room, or in storage of their
     * own where it is null (internal::callBatchedWithJacobiansIn()): propagateColumnsWithAffineJacobians()
     * before its scatters.
     */
    template <typename X, typename TimeScalar, typename Values, typename OutJacobians>
    void
    stepBatchWithAffineJacobians(
        X const & x,
        TimeScalar dt,
        Values & values,
        OutJacobians & outJacobians,
        BatchDual<In, typename X::Scalar> * room = nullptr
    ) const
        requires BatchedFunction
    {
        auto wanted = std::array<bool, std::tuple_size_v<InputBlocks<In>>>{};
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ((wanted[I] = Base::template itemFactored<I>()), ...);
        }(std::make_index_sequence<ItemCount>{});
        callBatchedWithJacobiansIn(
            room,
            model().function(),
            m_in,
            m_out,
            x,
            wanted,
            Base::template sharedBlocks<std::tuple_size_v<InputBlocks<In>>>(),
            values,
            outJacobians,
            dt
        );
    }

    /** Writes into \a jacobians the step's Jacobian over the items affine() factors out at each of
     * \a count points, a block of columns per point with a row per state difference, from
     * \a outJacobians, the function's, as stepBatchWithAffineJacobians() writes them: the identity on a
     * state block factored out and not written, which the step carries, and the function's rows on the
     * blocks written.
     */
    template <typename J, typename OutJacobians>
    void
    scatterAffineJacobians(J && jacobians, OutJacobians const & outJacobians, Eigen::Index count) const
    {
        using T = typename std::remove_cvref_t<J>::Scalar;
        if constexpr (Whole)
        {
            jacobians = outJacobians;
        }
        else
        {
            Eigen::Index const l = jacobians.cols() / std::max<Eigen::Index>(count, 1);
            jacobians.setZero();
            Eigen::Index offset = 0;
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                (
                    [&] {
                        if constexpr (Base::template itemFactored<I>())
                        {
                            if constexpr (Base::inState(I))
                            {
                                // A block's rows of the state are the read indices from its start in the joint.
                                Eigen::Index const first = this->m_reads.jointDifferenceStart(Base::stateIndexOf(I));
                                Eigen::Index const size = this->m_reads.differenceRows(Base::stateIndexOf(I)).size;
                                for (Eigen::Index j = 0; j < count; ++j)
                                {
                                    for (Eigen::Index r = 0; r < size; ++r)
                                    {
                                        jacobians(this->m_reads.differenceIndices()[first + r], j * l + offset + r) =
                                            T(1);
                                    }
                                }
                            }
                            offset += this->m_differenceRows[I].size;
                        }
                    }(),
                    ...
                );
            }(std::make_index_sequence<ItemCount>{});
            if constexpr (Runs)
            {
                for (std::size_t k = 0; k < WriteCount; ++k)
                {
                    BlockRows const & written = m_writeDifferenceRows[k];
                    BlockRows const & rows = m_outDifferenceRows[k];
                    jacobians.middleRows(written.start, written.size) = outJacobians.middleRows(rows.start, rows.size);
                }
            }
            else
            {
                for (Eigen::Index r = 0; r < m_writeDifferenceIndices.size(); ++r)
                {
                    jacobians.row(m_writeDifferenceIndices(r)) = outJacobians.row(r);
                }
            }
        }
    }

    /// whether the function is batched and writes its Jacobians, writesJacobians() (decisions.md
    /// [returned-jacobians])
    static constexpr bool BatchedWithJacobians = [] {
        if constexpr (BatchedFunction)
        {
            return !std::is_same_v<BatchMark<Function>, NoJacobians>;
        }
        else
        {
            return false;
        }
    }();

    /** \returns the columns of the function's Jacobian at one point with every block of its input
     * wanted, as propagate() asks for it: the input's difference coordinates
     */
    [[nodiscard]] Eigen::Index
    jacobianColumns() const
    {
        return differenceDimension(m_in);
    }

    /** Calls the batched function once over \a x, the inputs of a batch, a column per point (gatherColumn()),
     * over \a dt, writing into \a values a column per point in the output space and into \a jacobians
     * its Jacobian at each, jacobianColumns() columns per point side by side, every block wanted: for
     * each column what the function returns to propagate() at that point (decisions.md [batched-functions]).
     * \a values and \a jacobians are plain matrices sized for the batch, zeroed first as the call at
     * one point zeroes its own.
     */
    template <typename X, typename TimeScalar, typename Values, typename Jacobians>
    void
    stepBatchWithJacobians(X const & x, TimeScalar dt, Values && values, Jacobians && jacobians) const
        requires BatchedWithJacobians
    {
        values.setZero();
        jacobians.setZero();
        auto wanted = std::array<bool, std::tuple_size_v<InputBlocks<In>>>{};
        wanted.fill(true);
        callBatchedWithJacobians(
            model().function(),
            m_in,
            m_out,
            x,
            wanted,
            Base::template sharedBlocks<std::tuple_size_v<InputBlocks<In>>>(),
            values,
            jacobians,
            dt
        );
    }

    /** \returns propagate(state, dt) from the function's \a value and \a jacobian at \a state, a column of a
     * stepBatchWithJacobians() and its block of jacobianColumns() columns: the next state, not
     * normalized, with its Jacobian over the whole state's differences
     */
    template <typename State, typename Value, typename J>
    [[nodiscard]] auto
    stepFrom(State const & state, Value const & value, J const & jacobian) const
    {
        auto next = scattered(state, value);
        auto expanded = expand(jacobian, state, next);
        return withJacobian(std::move(next), std::move(expanded));
    }

    /** \returns the inputs of a batch, a column per point in the input space, as many as \a Y has:
     * column \a j gathered from column \a j of \a states, a column each in the state space, and of each
     * of \a inputs, the uncertain inputs in the order of inputs()
     */
    template <typename Y, typename States, typename... Inputs>
    [[nodiscard]] auto
    gatherStates(States const & states, Inputs const &... inputs) const
    {
        static_assert(sizeof...(Inputs) == InputCount);
        using T = typename States::Scalar;
        using X = MatrixOf<
            T,
            valueDimensionAtCompileTime<In>,
            Y::ColsAtCompileTime,
            maxValueDimensionAtCompileTime<In>,
            Y::MaxColsAtCompileTime>;
        EMRYS_FILTER_ASSERT(states.rows() == m_stateSize && "the states do not fit the space");
        auto x = internal::uninitialized<X>();
        x.resize(valueDimension(m_in), states.cols());
        for (Eigen::Index j = 0; j < states.cols(); ++j)
        {
            gatherColumn<T>(x.col(j), states.col(j), inputs.col(j)...);
        }
        return x;
    }

    /** The function's values for a batch, a column per point in the output space, in \a T, as many
     * columns as \a Y has.
     */
    template <typename Y, typename T>
    using ValuesOf = MatrixOf<
        T,
        valueDimensionAtCompileTime<Out>,
        Y::ColsAtCompileTime,
        maxValueDimensionAtCompileTime<Out>,
        Y::MaxColsAtCompileTime>;

    /** Writes into \a y the states \a states with the blocks written replaced by the columns of
     * \a values, a column each in the output space: the next states, as propagate() gives them
     */
    template <typename Y, typename States, typename Values>
    void
    scatterColumns(Y & y, States const & states, Values const & values) const
    {
        y = states;
        scatterEach(y, values);
    }

    /** Replaces in each column of \a y, a state, the blocks written by the column of \a values, a
     * column each in the output space: scatterColumns() with the states already in \a y
     */
    template <typename Y, typename Values>
    void
    scatterEach(Y && y, Values const & values) const
    {
        for (Eigen::Index j = 0; j < values.cols(); ++j)
        {
            auto column = y.col(j);
            scatter(column, values.col(j));
        }
    }

    /** \returns \a state, a vector in the state space, with the blocks written replaced by \a value,
     * a vector in the output space: the next state, not normalized, as propagate() gives it
     */
    template <typename State, typename Value>
    [[nodiscard]] auto
    scattered(State const & state, Value const & value) const
    {
        using Vector = typename Moments<Space, ScalarOf<State>>::VectorType;
        Vector y{state};
        scatter(y, value);
        return y;
    }

    /** \returns the Jacobian \f$ F \f$ of the step over \a dt in the state's differences, the same
     * at every state since the function is affine in everything it reads and returns its Jacobian,
     * taken at the zero vector
     */
    template <typename Scalar>
    [[nodiscard]] typename Moments<Space, Scalar>::MatrixType
    transition(Scalar dt) const
        requires(Affine && ReturnsJacobian && InputCount == 0)
    {
        using Vector = typename Moments<Space, Scalar>::VectorType;
        auto const zero = Vector{Vector::Zero(m_stateSize)};
        return propagate(zero, dt).jacobian;
    }

private:

    /** \returns what the function returns over \a dt at the blocks of \a state read and at the
     * uncertain inputs \a inputs, one vector each in the order of inputs(), or at their means when
     * none is given: a vector in the output space, or a WithJacobian of one.
     */
    template <typename State, typename TimeScalar, typename... Inputs>
    [[nodiscard]] auto
    returnedAt(State const & state, TimeScalar dt, Inputs const &... inputs) const
    {
        static_assert(
            sizeof...(Inputs) == InputCount || sizeof...(Inputs) == 0,
            "the step takes one vector per uncertain input, or none to read each at its mean"
        );
        EMRYS_FILTER_ASSERT(state.size() == m_stateSize && "the state does not fit the space");
        auto const x = this->template gatherFromRows<ScalarOf<State>>(
            state,
            Eigen::Index{0},
            std::tuple<Inputs const &...>{inputs...}
        );
        // A function that takes the blocks wanted is not asked for a sure input's columns, which no step reads.
        constexpr std::size_t Blocks = std::tuple_size_v<InputBlocks<In>>;
        if constexpr (Base::template everyBlockSpread<Blocks>())
        {
            return vectorReturned(callForm(model().function(), m_in, m_out, x, dt));
        }
        else
        {
            constexpr auto wanted = Base::template spreadBlocks<Blocks>();
            return vectorReturned(callWantedForm(model().function(), wanted, m_in, m_out, x, dt));
        }
    }

    /** Writes the function's result \a value, a vector in the output space, into the written blocks
     * of the state \a y.
     */
    template <typename Y, typename Value>
    void
    scatter(Y & y, Value const & value) const
    {
        EMRYS_FILTER_ASSERT(
            value.size() == valueDimension(m_out) && "a process model's function returns a vector in its output space"
        );
        if constexpr (Whole)
        {
            y = value;
        }
        else if constexpr (Runs)
        {
            scatterBlocks(y, value);
        }
        else
        {
            for (Eigen::Index r = 0; r < m_writeIndices.size(); ++r)
            {
                y(m_writeIndices(r)) = value(r);
            }
        }
    }

    /** scatter() of a model that writes blocks: each from its rows of \a value into its rows of \a y. */
    template <typename Y, typename Value>
    void
    scatterBlocks(Y & y, Value const & value) const
    {
        [&]<std::size_t... K>(std::index_sequence<K...>) {
            ((middleRowsOf<valueDimensionAtCompileTime<WriteNameAt<Model, K>>>(
                  y,
                  m_writeRows[K].start,
                  m_writeRows[K].size
              ) =
                  middleRowsOf<valueDimensionAtCompileTime<WriteNameAt<Model, K>>>(
                      value,
                      m_outRows[K].start,
                      m_outRows[K].size
                  )),
             ...);
        }(std::make_index_sequence<WriteCount>{});
    }

    /** Turns the columns of \a jacobian that are block \a I's of the state read, when the block is among the vectors
     * of a PoseGroup whose differences are in its local frame, from the block's own differences to its differences in
     * the pose, by the pose's rotation at \a state; nothing for any other block. A pose in its parent frame is turned
     * whole, by turnParentPoses(). A member function, as turnWrittenRows() is, since GCC 14 does not find the class's
     * members from a lambda that a pack expansion repeats.
     */
    template <std::size_t I, typename State, typename Jacobian>
    void
    turnReadColumns([[maybe_unused]] State const & state, [[maybe_unused]] Jacobian & jacobian) const
    {
        if constexpr (Reads::template Part<I> == PosePart::vectors)
        {
            m_reads.template withPoseOf<I>([&](auto const & pose) {
                using PoseSpace = std::remove_cvref_t<decltype(pose)>;
                if constexpr (!isParentFrame<PoseSpace>)
                {
                    BlockRows const & columns = this->m_differenceRows[Base::stateItems(I)];
                    turnColumns(
                        pose,
                        state.template middleRows<PoseSpace::RotationValueDimension>(this->m_reads.rotationStart(I)),
                        state.middleRows(this->m_reads.rows(I).start, columns.size),
                        jacobian.middleCols(columns.start, 0),
                        jacobian.middleCols(columns.start, columns.size)
                    );
                }
            });
        }
    }

    /** Takes \a m, a matrix with a row per difference of the state space \a space, and with \a Columns a column per
     * one too, from the coordinates of each PoseGroup in it whose differences are in its parent frame to its
     * differences: its columns by \f$ C \f$ at \a state and its rows by \f$ C^{-1} \f$ at \a next (turnColumns(),
     * turnRows()). A step of such a pose's rotation turns every vector of it, so its columns and rows are turned whole
     * rather than block by block.
     */
    template <bool Columns, typename State, typename Next, typename M>
    static void
    turnParentPoses(
        [[maybe_unused]] Space const & space,
        [[maybe_unused]] State const & state,
        [[maybe_unused]] Next const & next,
        [[maybe_unused]] M & m
    )
    {
        if constexpr (TurnsParentPoses)
        {
            forEachPose(space, [&](auto const & pose, Eigen::Index values, Eigen::Index differences) {
                using PoseSpace = std::remove_cvref_t<decltype(pose)>;
                if constexpr (isParentFrame<PoseSpace>)
                {
                    constexpr int Rv = PoseSpace::RotationValueDimension;
                    constexpr int Rd = PoseSpace::RotationDifferenceDimension;
                    Eigen::Index const size = pose.vectorCount() * PoseSpace::VectorDimension;
                    if constexpr (Columns)
                    {
                        turnColumns(
                            pose,
                            state.template middleRows<Rv>(values),
                            state.middleRows(values + Rv, size),
                            m.template middleCols<Rd>(differences),
                            m.middleCols(differences + Rd, size)
                        );
                    }
                    turnRows<true>(
                        pose,
                        next.template middleRows<Rv>(values),
                        next.middleRows(values + Rv, size),
                        m.template middleRows<Rd>(differences),
                        m.middleRows(differences + Rd, size)
                    );
                }
            });
        }
    }

    /** Takes the columns of \a jacobian over a block read whole, and its rows over a block written whole, from the
     * differences of each PoseGroup in its parent frame within the block to the coordinates of the pose's blocks
     * (turnColumns() and turnRows() with \f$ C^{-1} \f$ and \f$ C \f$), at \a state and at \a next, so that
     * turnParentPoses() takes the whole Jacobian back. Only when TurnsParentPoses: a model that touches no part of a
     * pose leaves its Jacobian over the differences.
     */
    template <typename State, typename Next, typename Jacobian>
    void
    ownParentPoses(
        [[maybe_unused]] Space const & space,
        [[maybe_unused]] State const & state,
        [[maybe_unused]] Next const & next,
        [[maybe_unused]] Jacobian & jacobian
    ) const
    {
        if constexpr (TurnsParentPoses)
        {
            auto const columnsOf = [&](auto const & block, Eigen::Index valueStart, Eigen::Index columnStart) {
                forEachPose(block, [&](auto const & pose, Eigen::Index values, Eigen::Index differences) {
                    using PoseSpace = std::remove_cvref_t<decltype(pose)>;
                    if constexpr (isParentFrame<PoseSpace>)
                    {
                        constexpr int Rv = PoseSpace::RotationValueDimension;
                        constexpr int Rd = PoseSpace::RotationDifferenceDimension;
                        Eigen::Index const size = pose.vectorCount() * PoseSpace::VectorDimension;
                        turnColumns<true>(
                            pose,
                            state.template middleRows<Rv>(valueStart + values),
                            state.middleRows(valueStart + values + Rv, size),
                            jacobian.template middleCols<Rd>(columnStart + differences),
                            jacobian.middleCols(columnStart + differences + Rd, size)
                        );
                    }
                });
            };
            if constexpr (readsWholeState<Model>)
            {
                columnsOf(space, 0, 0);
            }
            else
            {
                [&]<std::size_t... I>(std::index_sequence<I...>) {
                    (
                        [&] {
                            if constexpr (Reads::template Part<I> == PosePart::none)
                            {
                                columnsOf(
                                    m_reads.template blockSpace<I>(),
                                    m_reads.rows(I).start,
                                    m_differenceRows[stateItems(I)].start
                                );
                            }
                        }(),
                        ...
                    );
                }(std::make_index_sequence<StateCount>{});
            }
            auto const rowsOf = [&](auto const & block, Eigen::Index valueStart, Eigen::Index rowStart) {
                forEachPose(block, [&](auto const & pose, Eigen::Index values, Eigen::Index differences) {
                    using PoseSpace = std::remove_cvref_t<decltype(pose)>;
                    if constexpr (isParentFrame<PoseSpace>)
                    {
                        constexpr int Rv = PoseSpace::RotationValueDimension;
                        constexpr int Rd = PoseSpace::RotationDifferenceDimension;
                        Eigen::Index const size = pose.vectorCount() * PoseSpace::VectorDimension;
                        turnRows(
                            pose,
                            next.template middleRows<Rv>(valueStart + values),
                            next.middleRows(valueStart + values + Rv, size),
                            jacobian.template middleRows<Rd>(rowStart + differences),
                            jacobian.middleRows(rowStart + differences + Rd, size)
                        );
                    }
                });
            };
            if constexpr (Whole)
            {
                rowsOf(space, 0, 0);
            }
            else
            {
                [&]<std::size_t... K>(std::index_sequence<K...>) {
                    (
                        [&] {
                            using WritePath = std::tuple_element_t<K, typename PathsOf<WritePaths>::type>;
                            if constexpr (posePartOf<Space, WritePath> == PosePart::none)
                            {
                                rowsOf(pathBlock<WritePath>(space), m_writeRows[K].start, m_outDifferenceRows[K].start);
                            }
                        }(),
                        ...
                    );
                }(std::make_index_sequence<WriteCount>{});
            }
        }
    }

    /** Turns the rows of \a jacobian that are written block \a K's, when the block is among the vectors of a
     * PoseGroup of the state space \a space whose differences are in its local frame, from the block's own differences
     * to its differences in the pose, by the pose's rotation at the next state \a next; nothing for any other block,
     * and a pose in its parent frame is turned whole, by turnParentPoses().
     */
    template <std::size_t K, typename Next, typename Jacobian>
    void
    turnWrittenRows(
        [[maybe_unused]] Space const & space,
        [[maybe_unused]] Next const & next,
        [[maybe_unused]] Jacobian & jacobian
    ) const
    {
        using Location =
            typename PoseLocationOf<Space, std::tuple_element_t<K, typename PathsOf<WritePaths>::type>>::type;
        if constexpr (Location::part == PosePart::vectors)
        {
            BlockRows const unit = [&] {
                if constexpr (std::is_same_v<typename Location::UnitPath, WholeSpace>)
                {
                    return BlockRows{0, m_stateSize};
                }
                else
                {
                    return blockRows<typename Location::UnitPath>(space);
                }
            }();
            auto const & pose = [&]() -> auto const & {
                if constexpr (std::is_same_v<typename Location::UnitPath, WholeSpace>)
                {
                    return space;
                }
                else
                {
                    return pathBlock<typename Location::UnitPath>(space);
                }
            }();
            using PoseSpace = std::remove_cvref_t<decltype(pose)>;
            if constexpr (!isParentFrame<PoseSpace>)
            {
                auto rows = jacobian.middleRows(m_outDifferenceRows[K].start, m_outDifferenceRows[K].size);
                turnRows<true>(
                    pose,
                    next.template middleRows<PoseSpace::RotationValueDimension>(unit.start),
                    next.middleRows(m_writeRows[K].start, m_outDifferenceRows[K].size),
                    rows.topRows(0),
                    rows
                );
            }
        }
    }

    /** \returns the Jacobian \a jacobian of the function, rows in the output's differences and
     * columns in the input's, expanded to the whole state: the identity on the blocks not written,
     * the function's rows on the blocks written, in the columns of the blocks read; and with
     * uncertain inputs a tuple of that and one block per input. Where the state has a PoseGroup, a block
     * among its vectors that the function reads or writes has its columns or rows turned from the block's own
     * differences to its differences in the pose, by the pose's rotation at \a state for a block read and at \a next,
     * the next state, for a block written; and a vector the step does not write, which stays where it was in the
     * world, gets the turn from its differences at the old rotation to those at the new in place of the identity
     * ([pose-parts]).
     */
    template <typename Returned, typename State, typename Next>
    [[nodiscard]] auto
    expand(Returned const & returned, [[maybe_unused]] State const & state, [[maybe_unused]] Next const & next) const
    {
        EMRYS_FILTER_ASSERT(
            returned.rows() == differenceDimension(m_out) && returned.cols() == differenceDimension(m_in)
            && "a returned Jacobian has a row per difference coordinate of the output and a column per one of the input"
        );
        using Scalar = typename Returned::Scalar;
        using TransitionMatrix = typename Moments<Space, Scalar>::MatrixType;
        using J = std::conditional_t<
            containsPose<Space>(),
            MatrixOf<
                Scalar,
                Returned::RowsAtCompileTime,
                Returned::ColsAtCompileTime,
                Returned::MaxRowsAtCompileTime,
                Returned::MaxColsAtCompileTime>,
            Returned const &>;
        J jacobian = returned;
        TransitionMatrix f = TransitionMatrix::Identity(m_stateDifferenceSize, m_stateDifferenceSize);
        if constexpr (Runs)
        {
            // A part of a pose is never a selection, so its turns are only here.
            if constexpr (containsPose<Space>())
            {
                Space const & space = *this->m_stateSpace;
                ownParentPoses(space, state, next, jacobian);
                // A vector the step leaves where it was in the world: its difference at the new rotation is the
                // old one turned by R'^T R. Rows the function writes are overwritten below.
                forEachPose(space, [&](auto const & pose, Eigen::Index values, Eigen::Index differences) {
                    using PoseSpace = std::remove_cvref_t<decltype(pose)>;
                    if constexpr (!isParentFrame<PoseSpace>)
                    {
                        constexpr int N = PoseSpace::VectorDimension;
                        constexpr int Rv = PoseSpace::RotationValueDimension;
                        Eigen::Matrix<Scalar, N, N> before;
                        Eigen::Matrix<Scalar, N, N> after;
                        pose.turn(state.template middleRows<Rv>(values), before);
                        pose.turn(next.template middleRows<Rv>(values), after);
                        Eigen::Matrix<Scalar, N, N> const turned = after.transpose() * before;
                        Eigen::Index const first = differences + PoseSpace::RotationDifferenceDimension;
                        for (Eigen::Index i = 0; i < pose.vectorCount(); ++i)
                        {
                            f.template block<N, N>(first + i * N, first + i * N) = turned;
                        }
                    }
                });
                // The function's own columns and rows, for the blocks among a pose's vectors.
                [&]<std::size_t... I>(std::index_sequence<I...>) {
                    (turnReadColumns<I>(state, jacobian), ...);
                }(std::make_index_sequence<StateCount>{});
                [&]<std::size_t... K>(std::index_sequence<K...>) {
                    (turnWrittenRows<K>(space, next, jacobian), ...);
                }(std::make_index_sequence<WriteCount>{});
            }
            [&]<std::size_t... K>(std::index_sequence<K...>) {
                (expandRows<K>(f, jacobian), ...);
            }(std::make_index_sequence<WriteCount>{});
            turnParentPoses<true>(*this->m_stateSpace, state, next, f);
        }
        else
        {
            // A written list of repetitions: each row of the output's differences to its row of the
            // state's, in the columns of each block read through the read indices. The loops are plain
            // ones over the items of reads() behind the blocks read: MSVC 19.5x fails with an internal
            // error on a lambda per block in a pack expansion here.
            constexpr std::array<std::size_t, StateCount> items =
                []<std::size_t... I>(std::index_sequence<I...>) consteval {
                    return std::array<std::size_t, StateCount>{stateItems(I)...};
                }(std::make_index_sequence<StateCount>{});
            for (Eigen::Index r = 0; r < m_writeDifferenceIndices.size(); ++r)
            {
                f.row(m_writeDifferenceIndices(r)).setZero();
            }
            for (std::size_t i = 0; i < StateCount; ++i)
            {
                Eigen::Index const first = m_reads.jointDifferenceStart(i);
                BlockRows const & columns = m_differenceRows[items[i]];
                for (Eigen::Index c = 0; c < columns.size; ++c)
                {
                    for (Eigen::Index r = 0; r < m_writeDifferenceIndices.size(); ++r)
                    {
                        f(m_writeDifferenceIndices(r), m_reads.differenceIndices()[first + c]) =
                            jacobian(r, columns.start + c);
                    }
                }
            }
        }
        if constexpr (InputCount == 0)
        {
            return f;
        }
        else
        {
            return [&]<std::size_t... P>(std::index_sequence<P...>) {
                auto blocks = std::tuple{inputBlock<P>(jacobian)...};
                if constexpr (Runs && TurnsParentPoses)
                {
                    (turnParentPoses<false>(*this->m_stateSpace, state, next, std::get<P>(blocks)), ...);
                }
                return std::tuple{std::move(f), std::move(std::get<P>(blocks))...};
            }(std::make_index_sequence<InputCount>{});
        }
    }

    /** \returns the difference dimension of written block \a K at compile time, or `Eigen::Dynamic` */
    template <std::size_t K>
    [[nodiscard]] static consteval int
    writtenDifferenceRows()
    {
        if constexpr (Whole)
        {
            return rowsAtCompileTime<true, Space>;
        }
        else
        {
            return rowsAtCompileTime<true, WriteNameAt<Model, K>>;
        }
    }

    /** Writes into \a f, the expanded Jacobian, the rows of written block \a K: zero, and then the
     * function's Jacobian \a jacobian in the columns of each block read (expandBlock()).
     */
    template <std::size_t K, typename F, typename J>
    void
    expandRows(F & f, J const & jacobian) const
    {
        constexpr int Rows = writtenDifferenceRows<K>();
        BlockRows const & written = m_writeDifferenceRows[K];
        middleRowsOf<Rows>(f, written.start, written.size).setZero();
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (expandBlock<K, I>(f, jacobian), ...);
        }(std::make_index_sequence<StateCount>{});
    }

    /** Writes into \a f, the expanded Jacobian, the function's Jacobian \a jacobian in the rows of
     * written block \a K and the columns of block read \a I. A block whose rows in the state are one
     * run (ResolvedReads::OneRun) is copied whole, with its space's fixed size where it has one, so
     * that Eigen unrolls the copies of a small state; any other, a list of repetitions, column by
     * column through the read indices.
     */
    template <std::size_t K, std::size_t I, typename F, typename J>
    void
    expandBlock(F & f, J const & jacobian) const
    {
        constexpr int Rows = writtenDifferenceRows<K>();
        BlockRows const & written = m_writeDifferenceRows[K];
        BlockRows const & returned = m_outDifferenceRows[K];
        BlockRows const & columns = m_differenceRows[stateItems(I)];
        if constexpr (Reads::template OneRun<I>)
        {
            constexpr int Cols = rowsAtCompileTime<true, typename Base::template Item<stateItems(I)>::NameType>;
            blockOf<Rows, Cols>(f, written.start, m_reads.differenceRows(I).start, written.size, columns.size) =
                blockOf<Rows, Cols>(jacobian, returned.start, columns.start, returned.size, columns.size);
        }
        else
        {
            Eigen::Index const first = m_reads.jointDifferenceStart(I);
            for (Eigen::Index c = 0; c < columns.size; ++c)
            {
                blockOf<Rows, 1>(f, written.start, m_reads.differenceIndices()[first + c], written.size, 1) =
                    blockOf<Rows, 1>(jacobian, returned.start, columns.start + c, returned.size, 1);
            }
        }
    }

    /** \returns the Jacobian's columns for uncertain input \a P, expanded to the whole state's rows */
    template <std::size_t P, typename J>
    [[nodiscard]] auto
    inputBlock(J const & jacobian) const
    {
        using Input =
            std::remove_cvref_t<decltype(inputOf(std::declval<Argument<argumentOf(inputItems(P))> const &>()))>;
        using Block = MatrixOf<
            typename J::Scalar,
            valueDimensionAtCompileTime<DifferenceSpace<Space>>,
            Input::DifferenceDimensionAtCompileTime,
            maxValueDimensionAtCompileTime<DifferenceSpace<Space>>,
            Input::MaxDifferenceDimensionAtCompileTime>;
        BlockRows const & columns = m_differenceRows[inputItems(P)];
        Block block = Block::Zero(m_stateDifferenceSize, columns.size);
        if constexpr (Runs)
        {
            for (std::size_t k = 0; k < WriteCount; ++k)
            {
                block.middleRows(m_writeDifferenceRows[k].start, m_writeDifferenceRows[k].size) =
                    jacobian
                        .block(m_outDifferenceRows[k].start, columns.start, m_outDifferenceRows[k].size, columns.size);
            }
        }
        else
        {
            for (Eigen::Index r = 0; r < m_writeDifferenceIndices.size(); ++r)
            {
                block.row(m_writeDifferenceIndices(r)) = jacobian.block(r, columns.start, 1, columns.size);
            }
        }
        return block;
    }

    Call const & m_call;                                        ///< the call
    Out m_out;                                                  ///< the output space instance
    Eigen::Index m_stateSize;                                   ///< the state's value dimension
    std::array<BlockRows, WriteCount> m_writeRows{};            ///< each written block's rows in the state's values
    std::array<BlockRows, WriteCount> m_writeDifferenceRows{};  ///< and in its differences
    std::array<BlockRows, WriteCount> m_outRows{};              ///< each written block's rows in the output's values
    std::array<BlockRows, WriteCount> m_outDifferenceRows{};    ///< and in its differences

    /** The state's coordinates written, in the order of the output's, where a written list of
     * repetitions is not one run (Runs); nothing otherwise.
     */
    using WriteIndices =
        std::conditional_t<Runs, NoSelection, IndexVector<Eigen::Dynamic, maxValueDimensionAtCompileTime<Space>>>;

    /** The same in differences. */
    using WriteDifferenceIndices = std::conditional_t<Runs, NoSelection, WrittenIndices<Space>>;

    EMRYS_FILTER_NO_UNIQUE_ADDRESS WriteIndices m_writeIndices{};                      ///< values written
    EMRYS_FILTER_NO_UNIQUE_ADDRESS WriteDifferenceIndices m_writeDifferenceIndices{};  ///< differences written
};

template <typename R, typename TimeScalar>
class ProcessStepValues;

/** Whether \a T is a ProcessStepValues: a step that evaluates batches where its model's function is
 * batched. A trait rather than a test for its members, which MSVC 19.52 looks up in the enclosing class
 * for a lambda defined in a member function.
 */
template <typename T>
inline constexpr bool isProcessStepValues = false;

/// \cond
template <typename R, typename TimeScalar>
inline constexpr bool isProcessStepValues<ProcessStepValues<R, TimeScalar>> = true;

/// \endcond

/** The step of the resolved process model \a R over a fixed time step as the transforms call it:
 * at a state and a vector per uncertain input (ResolvedProcess::propagate()), and for a batched
 * function also at a batch of points in one call (decisions.md [batched-functions]). Valid while the
 * resolved model is.
 */
template <typename R, typename TimeScalar>
class ProcessStep
{
public:

    /// whether the transforms evaluate a batch of points in one call, evaluateBatch()
    static constexpr bool EvaluatesBatches = R::BatchedFunction;

    /** The step of \a resolved over \a dt; \a resolved outlives this. */
    ProcessStep(R const & resolved, TimeScalar dt)
        : m_resolved{resolved}
        , m_dt{dt}
    {}

    /** \returns the resolved model */
    [[nodiscard]] R const &
    resolved() const
    {
        return m_resolved;
    }

    /** \returns the time step */
    [[nodiscard]] TimeScalar
    timeStep() const
    {
        return m_dt;
    }

    /** \returns the most points the batched function is given in one call (decisions.md [batched-functions]) */
    [[nodiscard]] Eigen::Index
    batchSize() const
        requires EvaluatesBatches
    {
        return m_resolved.batchSize();
    }

    /** \returns the state \a x moved forward, at the uncertain inputs \a inputs (see
     * ResolvedProcess::propagate())
     */
    template <typename X, typename... Inputs>
    [[nodiscard]] auto
    operator()(X const & x, Inputs const &... inputs) const
    {
        return m_resolved.propagate(x, m_dt, inputs...);
    }

    /** The step for one call that gives the next state with the Jacobian of the blocks the factored
     * transform reads alone.
     */
    template <bool Shared>
    struct Factored
    {
        R const & resolved;  ///< the resolved model
        TimeScalar dt;       ///< the time step

        /** \returns the state \a x moved forward, with those blocks' Jacobian */
        template <typename X, typename... Inputs>
        [[nodiscard]] auto
        operator()(X const & x, Inputs const &... inputs) const
        {
            return resolved.template propagateFactored<Shared>(x, dt, inputs...);
        }
    };

    /** \returns the step whose call asks a function given writesJacobians() for the Jacobian of the
     * blocks the factored transform reads alone, and without \a Shared not the shared ones either
     */
    template <bool Shared = true>
    [[nodiscard]] Factored<Shared>
    factored() const
    {
        return {m_resolved, m_dt};
    }

    /// whether the model's function is given writesHessians(), so that hessiansPart() asks for them
    static constexpr bool WritesHessians = R::WritesHessians;

    /** The step for one call that asks the model's function for its Hessians, ResolvedProcess::propagateHessians(). */
    struct HessiansPart
    {
        R const & resolved;  ///< the resolved model
        TimeScalar dt;       ///< the time step

        /** \returns the state \a x moved forward, with the Jacobian and Hessians over the joint input */
        template <typename X, typename... Inputs>
        [[nodiscard]] auto
        operator()(X const & x, Inputs const &... inputs) const
        {
            return resolved.propagateHessians(x, dt, inputs...);
        }
    };

    /** \returns the step that asks the model's function for its Hessians, for methods::secondOrder() */
    [[nodiscard]] HessiansPart
    hessiansPart() const
        requires WritesHessians
    {
        return {m_resolved, m_dt};
    }

    /** Writes into \a y the states that are the columns of \a states moved forward, at the columns of
     * each of \a inputs, by one call of the batched function
     */
    template <typename Y, typename States, typename... Inputs>
    void
    evaluateBatch(Y & y, States const & states, Inputs const &... inputs) const
        requires EvaluatesBatches
    {
        m_resolved.propagateColumns(y, states, m_dt, inputs...);
    }

    /** evaluateBatch() with the step's Jacobian over the coordinates the factored transform takes as
     * affine written into \a jacobians, a block of columns per point
     */
    template <typename Y, typename J, typename States, typename... Inputs>
    void
    evaluateBatchWithAffineJacobians(Y & y, J & jacobians, States const & states, Inputs const &... inputs) const
        requires EvaluatesBatches
    {
        m_resolved.propagateColumnsWithAffineJacobians(y, jacobians, states, m_dt, inputs...);
    }

    /// whether values() gives the step for the value alone, which a transform reads
    static constexpr bool EvaluatesValues = true;

    /** \returns the step whose call gives the next state's value alone, which a transform evaluates
     * at each of its points (Transform::evaluate()), so that a Jacobian the function returns is not
     * expanded at every one (see ResolvedProcess::propagateValue())
     */
    [[nodiscard]] ProcessStepValues<R, TimeScalar>
    values() const
    {
        return {m_resolved, m_dt};
    }

protected:

    R const & m_resolved;  ///< the resolved model
    TimeScalar m_dt;       ///< the time step
};

/** A ProcessStep whose call at one state gives the next state's value alone, without a Jacobian the
 * function returns (ResolvedProcess::propagateValue()): the step a filter applies to a whole state
 * assembled from parts, whose Jacobian is not over the transform's input, and the step a transform
 * evaluates at its points.
 */
template <typename R, typename TimeScalar>
class ProcessStepValues : public ProcessStep<R, TimeScalar>
{
public:

    using ProcessStep<R, TimeScalar>::ProcessStep;

    /** \returns the state \a x moved forward, at the uncertain inputs \a inputs: its value alone */
    template <typename X, typename... Inputs>
    [[nodiscard]] auto
    operator()(X const & x, Inputs const &... inputs) const
    {
        return this->m_resolved.propagateValue(x, this->m_dt, inputs...);
    }
};

/** \returns the process model call \a call resolved against the state space \a space (see
 * ResolvedProcess), for every reader but a particle filter's propagate(), which refuses a sampled input
 */
template <typename Space, typename Call>
[[nodiscard]] ResolvedProcess<Call, Space>
resolveProcess(Call const & call, Space const & space)
{
    static_assert(
        !hasSampled<typename Call::ArgumentsType>,
        "an input that is not Gaussian, such as a mixture's density, is drawn once per particle by a particle "
        "filter's propagate(); a step that carries a Gaussian, such as a Kalman filter's or a Rao-Blackwellized "
        "filter's propagation or a particle filter's step(), and a simulation and the Cramer-Rao bound, take a "
        "Gaussian or a sure input (decisions.md [sampled-inputs])"
    );
    return ResolvedProcess<Call, Space>{call, space};
}

/** \returns the process model call \a call resolved against the state space \a space, for a
 * particle filter's propagation, which draws each sampled input once per particle as it draws an
 * uncertain one (decisions.md [sampled-inputs])
 */
template <typename Space, typename Call>
[[nodiscard]] ResolvedProcess<Call, Space>
resolveDrawnProcess(Call const & call, Space const & space)
{
    return ResolvedProcess<Call, Space>{call, space};
}

/** The position of the linearizedAbout() reference among \a Args, or their count if there is none. */
template <typename... Args>
inline constexpr std::size_t referenceIndex = [] {
    constexpr std::array<bool, sizeof...(Args)> isReference{isLinearizedAbout<Args>...};
    return std::size_t(std::ranges::find(isReference, true) - isReference.begin());
}();

/** \returns \a f called with the linearizedAbout() reference among \a args, wherever it is, and the
 * rest in their order, or with NoReference and all of \a args: the reference is a named argument
 * (decisions.md [argument-wrappers], [linearization-reference])
 */
template <typename F, typename... Args>
[[nodiscard]] decltype(auto)
withReference(F && f, Args const &... args)
{
    static_assert(
        (std::size_t{isLinearizedAbout<Args>} + ... + 0) <= 1,
        "give a propagation's linearizedAbout() reference once"
    );
    constexpr std::size_t K = referenceIndex<Args...>;
    if constexpr (K == sizeof...(Args))
    {
        return std::forward<F>(f)(NoReference{}, args...);
    }
    else
    {
        auto const all = std::tuple<Args const &...>{args...};
        return [&]<std::size_t... I>(std::index_sequence<I...>) -> decltype(auto) {
            return std::forward<F>(f)(std::get<K>(all), std::get<(I < K ? I : I + 1)>(all)...);
        }(std::make_index_sequence<sizeof...(Args) - 1>{});
    }
}

}  // namespace internal

/** \ingroup Models
 * \returns the state \a x in \a space moved forward by \a dt through the process model \a model with
 * the call's \a args, each a sure input or an uncertain one read at its mean, before process noise:
 * the function at the blocks read, written into the state by block. Not normalized. What a
 * simulation or a test reads of a model's step.
 */
template <Space Space_, typename Derived, ProcessModel Model, typename... Args>
[[nodiscard]] typename Moments<Space_, typename Derived::Scalar>::VectorType
propagate(
    Space_ const & space,
    Eigen::MatrixBase<Derived> const & x,
    Model const & model,
    TimeStep<typename Derived::Scalar> auto const & dt,
    Args const &... args
)
{
    using Scalar = typename Derived::Scalar;
    EMRYS_FILTER_ASSERT(x.size() == valueDimension(space) && "the state does not fit the space");
    auto const call = internal::modelWith(std::cref(model), args...);
    auto const resolved = internal::resolveProcess(call, space);
    return resolved.propagateValue(x.derived(), internal::toScalarTime<Scalar>(dt));
}

/** \ingroup Models
 * The matrices a FixedStepModel computes once, for the forms that read them: the noise \f$ Q \f$ and
 * the transition \f$ F \f$, which every Kalman form reads; a factor of the noise, which the
 * square-root forms and the particle filter add the noise through; and the inverse of the
 * transition, which the square-root information form propagates through. A filter keeps the ones its
 * form reads (decisions.md [fixed-step-models]). A model built by hand holds none unless told otherwise, by
 * <tt>stepCaches<...></tt> among its constructor's arguments; a filter given it adds the ones its form
 * reads, and a free propagate() the ones it reads, computing them where the model lacks them. The values
 * combine with \c |, and a factor of \f$ Q \f$ or the inverse of \f$ F \f$ brings the matrix it is
 * made from.
 */
enum class StepCaches : unsigned char
{
    None = 0,               ///< nothing: the model, its method, and its step alone
    NoiseRoot = 1,          ///< \f$ G \f$ with \f$ G G^T = Q \f$
    TransitionInverse = 2,  ///< \f$ F^{-1} \f$, where the model's transition is fixed
    Noise = 4,              ///< \f$ Q \f$
    Transition = 8          ///< \f$ F \f$, where the model's transition is fixed
};

/** \ingroup Models
 * \returns the caches of \a a and of \a b together
 */
[[nodiscard]] consteval StepCaches
operator|(StepCaches a, StepCaches b)
{
    return StepCaches(static_cast<unsigned char>(a) | static_cast<unsigned char>(b));
}

namespace internal
{

/** \returns whether the set \a caches has \a cache */
[[nodiscard]] consteval bool
holds(StepCaches caches, StepCaches cache)
{
    return (static_cast<unsigned char>(caches) & static_cast<unsigned char>(cache)) != 0;
}

/** The caches every Kalman form's propagation reads: \f$ Q \f$ and \f$ F \f$. */
inline constexpr StepCaches propagationStepCaches = StepCaches::Noise | StepCaches::Transition;

}  // namespace internal

/** \ingroup Models
 * The type of stepCaches: the caches \a Caches_ as a constructor argument of a FixedStepModel, which its
 * deduction guides read.
 */
template <StepCaches Caches_>
struct StepCachesTag
{
    static constexpr StepCaches Caches = Caches_;  ///< the caches named
};

/** \ingroup Models
 * The caches \a Caches_ for a FixedStepModel built by hand, as its last constructor argument:
 * <tt>FixedStepModel{model, space, dt, stepCaches<StepCaches::Noise | StepCaches::Transition>}</tt> holds
 * \f$ Q \f$ and \f$ F \f$, which noise() and transition() then read. Without it the model holds none
 * (StepCaches::None).
 */
template <StepCaches Caches_>
inline constexpr StepCachesTag<Caches_> stepCaches{};

template <
    Space Space_,
    typename Model_,
    typename Method_ = methods::Linearized,
    RealScalar Scalar_ = double,
    StepCaches Caches_ = StepCaches::None>
class FixedStepModel;

/** \ingroup Models
 * Whether \a Model is a FixedStepModel, whose propagations take no time step.
 */
template <typename Model>
inline constexpr bool isFixedStep = false;

/** \ingroup Models
 * A FixedStepModel is one.
 */
template <typename Space_, typename Model_, typename Method_, typename Scalar_, StepCaches Caches_>
inline constexpr bool isFixedStep<FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>>{true};

template <ProcessModel Model_, typename Method_, typename Time_>
class UnboundFixedStep;

/** \ingroup Models
 * Whether \a Model is a fixed step not yet bound to a state space: an UnboundFixedStep, which
 * fixedStep() returns and a filter binds to its state's space.
 */
template <typename Model>
inline constexpr bool isUnboundStep = false;

/** \ingroup Models
 * An UnboundFixedStep is one.
 */
template <typename Model_, typename Method_, typename Time_>
inline constexpr bool isUnboundStep<UnboundFixedStep<Model_, Method_, Time_>>{true};

namespace internal
{

/** \returns whether the block of the fixed-size \a Space that \a Path names lies within the one that \a Block names */
template <typename Space, typename Path, typename Block>
consteval bool
pathWithin()
{
    constexpr ResolvedIndex rows = ResolvePath<Space, Path>::value;
    constexpr ResolvedIndex block = ResolvePath<Space, Block>::value;
    return rows.offset >= block.offset && rows.offset + rows.size <= block.offset + block.size;
}

/** \returns whether the block of the fixed-size \a Space that \a Path names has no coordinate in the one that \a Block
 * names
 */
template <typename Space, typename Path, typename Block>
consteval bool
pathOutside()
{
    constexpr ResolvedIndex rows = ResolvePath<Space, Path>::value;
    constexpr ResolvedIndex block = ResolvePath<Space, Block>::value;
    return rows.offset + rows.size <= block.offset || rows.offset >= block.offset + block.size;
}

/** Whether \a Model, a part of a blockwise model or a model by itself, keeps the block of the fixed-size \a Space that
 * \a Block names apart from the rest: it writes only outside the block, or it writes only within it and reads no block
 * of the state outside it.
 */
template <typename Model, typename Space, typename Block>
struct KeepsBlockApart
{
    /** \returns whether it does, as its types say: false for a whole-state model and for writes() that select
     * repetitions
     */
    static consteval bool
    value()
    {
        if constexpr (!requires { Model::template has<NamedArgumentKind::writes>; })
        {
            return false;
        }
        else if constexpr (writesWholeState<Model> || writesSelected<Model> || readsWholeState<Model>)
        {
            return false;
        }
        else
        {
            constexpr bool outside = []<typename... Paths>(TagPaths<Paths...> *) {
                return (pathOutside<Space, Paths, Block>() && ... && true);
            }(static_cast<WritePathsOf<Model> *>(nullptr));
            constexpr bool within = []<typename... Paths>(TagPaths<Paths...> *) {
                return (pathWithin<Space, Paths, Block>() && ... && true);
            }(static_cast<WritePathsOf<Model> *>(nullptr));
            return outside || (within && readsWithin());
        }
    }

private:

    /** \returns whether every block of the state that the model reads lies within the block; a name the state doesn't
     * have is an input's
     */
    static consteval bool
    readsWithin()
    {
        return []<typename... Items>(std::tuple<Items...> *) {
            return (
                []<typename First, typename... Rest>(TagPath<First, Rest...> *) {
                    if constexpr (countTag<First, Space>() > 0)
                    {
                        return pathWithin<Space, TagPath<First, Rest...>, Block>();
                    }
                    else
                    {
                        return true;
                    }
                }(static_cast<typename Items::PathType *>(nullptr))
                && ... && true
            );
        }(static_cast<typename ItemsOf<typename Model::template NamedArgumentType<NamedArgumentKind::reads>>::type *>(
                   nullptr
               ));
    }
};

/// \cond INTERNAL_SPECIALIZATIONS
/** A blockwise model does where every part does, since its noise is block-diagonal over the parts. */
template <typename Space, typename Block, bool Borrows, typename... Models>
struct KeepsBlockApart<BlockwiseOf<Borrows, Models...>, Space, Block>
{
    static consteval bool
    value()
    {
        return (KeepsBlockApart<Models, Space, Block>::value() && ...);
    }
};

/// \endcond

/** \returns whether the types of the process model \a Model, or of the one a fixed-step model takes over its step, say
 * that a step from a known value of the block of \a Space that \a Path names leaves the block independent of the rest
 * of the state: the block's next value depends on nothing else in the state, and no noise is common to the two
 * (KeepsBlockApart). The rest may depend on the block. The block's covariance after the step is then the noise's own.
 * False where the types don't decide it, as for a resizable space, and where a frame couples the blocks: a part of a
 * pose, or noise turned at the step's mean.
 */
template <typename Model, typename Space, typename Path>
consteval bool
stepsBlockAlone()
{
    if constexpr (isFixedStep<Model>)
    {
        return stepsBlockAlone<typename Model::ModelType, Space, Path>();
    }
    else if constexpr (Space::ValueDimensionStep != 0)
    {
        return false;
    }
    else if constexpr (!KeepsBlockApart<Model, Space, Path>::value())
    {
        return false;
    }
    else
    {
        return !touchesPoseParts<Model, Space>() && !turnsNoise<Model, Space>;
    }
}

}  // namespace internal

/** \ingroup Models
 * \brief One propagation step as a joint: the %Gaussian the step started from, the %Gaussian it
 * propagated, and the cross-covariance between them.
 *
 * propagateJoint() returns it, and a filter's propagateJoint() moves its state as propagate() does and
 * returns it too. With \f$ x_k \f$ the state before the step and \f$ x_{k+1} \f$ after it, given
 * the measurements \f$ z_{1:k} \f$ so far, it holds \f$ p(x_k \mid z_{1:k}) \f$,
 * \f$ p(x_{k+1} \mid z_{1:k}) \f$, and \f$ C_k = \mathrm{Cov}(x_k, x_{k+1} \mid z_{1:k}) \f$ in
 * the two tangent spaces, which is everything a Rauch-Tung-Striebel backward step needs from the
 * forward pass (see smoothStep() and GaussianHistory, decisions.md [smoothing]). For an affine step
 * \f$ x_{k+1} = F x_k + w \f$, \f$ C_k = P_{k \mid k} F^T \f$.
 *
 * \tparam Space_   the state space
 * \tparam Scalar_  scalar type, \c double by default
 */
template <Space Space_, RealScalar Scalar_ = double>
struct PropagatedJoint
{
    using Scalar = Scalar_;                                ///< the scalar type
    using SpaceType = Space_;                              ///< the state space
    using GaussianType = GaussianParams<Space_, Scalar_>;  ///< the type of either %Gaussian
    using MatrixType = typename GaussianType::MatrixType;  ///< the cross-covariance's type, over differences

    GaussianType filtered;    ///< \f$ p(x_k \mid z_{1:k}) \f$, the state the step started from
    GaussianType propagated;  ///< \f$ p(x_{k+1} \mid z_{1:k}) \f$, process noise included

    /** \f$ C_k \f$: a row per difference coordinate of \f$ x_k \f$, a column per one of
     * \f$ x_{k+1} \f$
     */
    MatrixType cross;
};

namespace internal
{

/** Whether propagate() by \a Method through the resolved model \a R moves a state by the Jacobian of
 * the model's step at the mean, which the model's function returns: the Linearized method, no
 * uncertain inputs, and a function that returns its Jacobian [returned-jacobians].
 */
template <typename Method, typename R>
inline constexpr bool propagatesByJacobian =
    std::is_same_v<Method, methods::Linearized> && R::InputCount == 0 && R::ReturnsJacobian;

/** Whether propagate() and propagateJoint() by \a Method through the resolved model \a R integrate the moment
 * equations of a continuous-time model (propagateByMoments()): a model given returnsTimeDerivative() and not
 * discretized(), and a method other than linearization, whose continuous-discrete form is the step's own
 * linearization through the integrator (decisions.md [time-derivative-models]).
 */
template <typename Method, typename R>
inline constexpr bool propagatesByMoments = R::ContinuousTime && !std::is_same_v<Method, methods::Linearized>;

/** Checks at compile time that \a Method transforms the step of the resolved model \a R as a step of the state,
 * which a continuous-time model is only to linearization: \returns true, for a static_assert.
 */
template <typename Method, typename R>
consteval bool
stepTransformTakes()
{
    static_assert(
        !propagatesByMoments<Method, R>,
        "the moment equations of a model given returnsTimeDerivative() are integrated by propagate() and "
        "propagateJoint() of a Gaussian's covariance form, without linearizedAbout(): give the model as "
        "discretized(model) to propagate its step otherwise, or propagate it by methods::linearized()"
    );
    return true;
}

/** \returns \a prior, an UncertainInput or one marked by withCross(), moved forward by \a dt
 * through the resolved model \a resolved by \a method in \a space, before process noise, with the
 * call's uncertain inputs after it: a %Gaussian, or for a marked prior an OutputWithCross.
 */
template <typename Method, typename SpaceType, typename Prior, typename R, typename TimeScalar>
[[nodiscard]] auto
transformStep(Method const & method, SpaceType const & space, Prior const & prior, R const & resolved, TimeScalar dt)
{
    static_assert(internal::stepTransformTakes<Method, std::remove_cvref_t<decltype(resolved)>>());
    auto const f = ProcessStep{resolved, dt};
    return std::apply(
        [&](auto const &... inputs) {
            if constexpr (isSigmaPointMethod<Method> && R::factorsAffine())
            {
                auto const factored = FactoredAt<R::affineSize(), R::affineMaxSize(), Method>{
                    method,
                    resolved.template affineCoordinates<true>(),
                    resolved.affineShared()
                };
                return transformBy(factored, f, space, prior, inputs...);
            }
            else
            {
                return transformBy(method, f, space, prior, inputs...);
            }
        },
        resolved.inputs()
    );
}

/** \returns \a prior, with no uncertain input of the call, moved forward by \a dt through the resolved
 * continuous-time model \a resolved by \a method (propagatesByMoments): the moment equations of the
 * continuous-discrete filter,
 * \f[ \dot m = \mathrm{E}[f(x)], \quad \dot P = C + C^T + \mathrm{E}[L(x) Q_c L(x)^T] + Q_w, \f]
 * with \f$ C = \mathrm{Cov}(x, f(x)) \f$ and the expectations over \f$ \mathcal{N}(m, P) \f$ taken by \a method's
 * transform at each stage of the model's RK4 steps, \f$ m \f$ moved by plus() and \f$ P \f$ held in the
 * differences of the stage's mean. For \a Cross true, a PropagatedJoint whose cross-covariance
 * \f$ D = \mathrm{Cov}(x_0, x) \f$ is integrated with them by \f$ \dot D = D P^{-1} C \f$; otherwise the %Gaussian
 * after the step. The unscented rule gives the continuous-discrete unscented Kalman filter of
 * \ref Sarkka2007 "Särkkä (2007)" (decisions.md [time-derivative-models]).
 */
template <bool Cross, typename Method, UncertainInput Prior, typename R>
[[nodiscard]] auto
propagateByMoments(Method const & method, Prior const & prior, R const & resolved, typename Prior::Scalar dt)
{
    static_assert(
        R::InputCount == 0,
        "the moment equations of a model given returnsTimeDerivative() take no uncertain input of the call: give "
        "the model as discretized(model), or read the input as sure<Tag>(value)"
    );
    static_assert(!isIterated<Method>, "an iterated method updates by a measurement, and propagates no model");
    using Space = typename Prior::SpaceType;
    using Scalar = typename Prior::Scalar;
    using Gaussian = GaussianParams<Space, Scalar>;
    using Vector = typename Gaussian::VectorType;
    using Matrix = typename Gaussian::MatrixType;
    using Difference = DifferenceVector<Space, Scalar>;
    // A noise read by tag enters through L(x), so its covariance is an expectation over the stage's Gaussian.
    constexpr bool StateDiffusion = std::tuple_size_v<typename NoiseNamesOfFunction<typename R::Function>::type> != 0;
    auto const & space = prior.space();
    Eigen::Index const n = differenceDimension(space);
    Vector mean = prior.mean();
    Matrix covariance = symmetricFromLower<Matrix>(covarianceLowerOf(prior));
    Matrix cross = covariance;
    Matrix const constantDiffusion = [&] {
        if constexpr (StateDiffusion)
        {
            return Matrix{};
        }
        else
        {
            return Matrix{resolved.template diffusionOf<Scalar>(mean)};
        }
    }();

    struct Slope
    {
        Difference mean;
        Matrix covariance;
        Matrix cross;
    };

    auto const slope = [&](Vector const & m, Matrix const & p, [[maybe_unused]] Matrix const & d) {
        Gaussian const stage{space, m, p};
        auto const moments = Emrys::transform(
            method,
            [&](auto const & x) {
                return resolved.timeDerivativeOf(x);
            },
            withCross(stage)
        );
        Slope result;
        result.mean = moments.output().mean();
        Matrix const c = moments.crossCovariance();
        result.covariance = c + c.transpose();
        if constexpr (StateDiffusion)
        {
            auto const expected = Emrys::transform(
                method,
                [&](auto const & x) {
                    using T = ScalarOf<std::remove_cvref_t<decltype(x)>>;
                    auto const q = resolved.template diffusionOf<T>(x);
                    return Eigen::Vector<T, Eigen::Dynamic>{q.reshaped()};
                },
                stage
            );
            result.covariance += expected.mean().reshaped(n, n);
        }
        else
        {
            result.covariance += constantDiffusion;
        }
        if constexpr (Cross)
        {
            Matrix const gain = p.completeOrthogonalDecomposition().solve(c);
            result.cross.noalias() = d * gain;
        }
        return result;
    };
    // A stage's cross-covariance, read only where the joint is wanted; without it the slopes carry none.
    auto const crossAt = [&]([[maybe_unused]] Slope const & s, [[maybe_unused]] Scalar k) -> decltype(auto) {
        if constexpr (Cross)
        {
            return Matrix{cross + k * s.cross};
        }
        else
        {
            return std::as_const(cross);
        }
    };
    Eigen::Index const count = resolved.stepsOver(dt);
    Scalar const h = dt / static_cast<Scalar>(count);
    Scalar const half = h / Scalar(2);
    for (Eigen::Index step = 0; step < count; ++step)
    {
        Slope const s1 = slope(mean, covariance, cross);
        Slope const s2 = slope(
            Emrys::plus(space, mean, Difference{half * s1.mean}),
            Matrix{covariance + half * s1.covariance},
            crossAt(s1, half)
        );
        Slope const s3 = slope(
            Emrys::plus(space, mean, Difference{half * s2.mean}),
            Matrix{covariance + half * s2.covariance},
            crossAt(s2, half)
        );
        Slope const s4 = slope(
            Emrys::plus(space, mean, Difference{h * s3.mean}),
            Matrix{covariance + h * s3.covariance},
            crossAt(s3, h)
        );
        Scalar const sixth = h / Scalar(6);
        mean = Emrys::plus(
            space,
            mean,
            Difference{sixth * (s1.mean + Scalar(2) * s2.mean + Scalar(2) * s3.mean + s4.mean)}
        );
        covariance += sixth * (s1.covariance + Scalar(2) * s2.covariance + Scalar(2) * s3.covariance + s4.covariance);
        if constexpr (Cross)
        {
            cross += sixth * (s1.cross + Scalar(2) * s2.cross + Scalar(2) * s3.cross + s4.cross);
        }
    }
    normalizeValues(space, mean);
    internal::symmetrize(covariance);
    Gaussian propagated{space, std::move(mean), std::move(covariance)};
    if constexpr (Cross)
    {
        Gaussian filtered{space, Vector{prior.mean()}, Matrix{covarianceLowerOf(prior)}};
        return PropagatedJoint<Space, Scalar>{std::move(filtered), std::move(propagated), std::move(cross)};
    }
    else
    {
        return propagated;
    }
}

/** \returns \a prior copied into a %Gaussian, as PropagatedJoint::filtered holds it */
template <UncertainInput Prior>
[[nodiscard]] GaussianParams<typename Prior::SpaceType, typename Prior::Scalar>
gaussianOf(Prior const & prior)
{
    using Result = GaussianParams<typename Prior::SpaceType, typename Prior::Scalar>;
    if constexpr (std::is_same_v<Prior, Result>)
    {
        return prior;
    }
    else
    {
        return {
            prior.space(),
            typename Result::VectorType{prior.mean()},
            typename Result::MatrixType{covarianceLowerOf(prior)}
        };
    }
}

/** \returns the PropagatedJoint of \a prior and \a step, the step's output with \a noise added to its
 * covariance, and its cross-covariance
 */
template <UncertainInput Prior, typename Form, bool HoldsInputs, bool HoldsUnexplained, typename Noise>
[[nodiscard]] PropagatedJoint<typename Prior::SpaceType, typename Prior::Scalar>
jointOf(
    Prior const & prior,
    OutputWithCross<
        typename Prior::SpaceType,
        typename Prior::SpaceType,
        Form,
        typename Prior::Scalar,
        HoldsInputs,
        HoldsUnexplained> step,
    Noise const & noise
)
{
    using Matrix = typename PropagatedJoint<typename Prior::SpaceType, typename Prior::Scalar>::MatrixType;
    Matrix cross = step.crossCovariance();
    auto propagated = std::move(step).output();
    propagated.setCovariance(plusCovariance(propagated.covarianceLower(), noiseAt(noise, propagated.mean())));
    return {gaussianOf(prior), std::move(propagated), std::move(cross)};
}

/** \returns the PropagatedJoint of \a prior and \a step, whose output already holds the process noise */
template <UncertainInput Prior, typename Form, bool HoldsInputs, bool HoldsUnexplained>
[[nodiscard]] PropagatedJoint<typename Prior::SpaceType, typename Prior::Scalar>
jointOf(
    Prior const & prior,
    OutputWithCross<
        typename Prior::SpaceType,
        typename Prior::SpaceType,
        Form,
        typename Prior::Scalar,
        HoldsInputs,
        HoldsUnexplained> step
)
{
    using Matrix = typename PropagatedJoint<typename Prior::SpaceType, typename Prior::Scalar>::MatrixType;
    Matrix cross = step.crossCovariance();
    return {gaussianOf(prior), std::move(step).output(), std::move(cross)};
}

/** \returns whether the step of the resolved model \a R is the identity in the state's differences whatever the
 * state (ResolvedProcess::identityTransition()), and false for one that does not say
 */
template <typename R>
[[nodiscard]] consteval bool
identityTransitionOf()
{
    if constexpr (requires { R::identityTransition(); })
    {
        return R::identityTransition();
    }
    else
    {
        return false;
    }
}

/** \returns the step of the resolved model \a resolved over \a dt at \a x with its Jacobian at
 * \a x over the state's differences, as a WithJacobian, where propagatesByJacobian says the function
 * gives it
 */
template <typename R, typename Derived, typename TimeScalar>
[[nodiscard]] auto
stepWithJacobian(R const & resolved, Eigen::MatrixBase<Derived> const & x, TimeScalar dt)
{
    return resolved.propagate(x.derived(), dt);
}

/** Moves \a state forward by \a dt through the resolved model \a resolved by the Jacobian \f$ F \f$ of
 * its step at the mean, which the function gives (see propagatesByJacobian): \f$ x' = f(x) \f$,
 * \f$ P' = F P F^T + Q \f$, with the covariance's lower triangle mirrored first (decisions.md
 * [borrowed-intermediates]), and \f$ Q \f$ added by \a addNoise, called with \f$ F P F^T \f$: the
 * model's own over \a dt for a step given at each call, the cached one for a fixed step.
 */
template <typename Space, typename Scalar, typename R, typename AddNoise>
void
propagateInPlaceByJacobianWithNoise(
    GaussianParams<Space, Scalar> & state,
    R const & resolved,
    Scalar dt,
    AddNoise const & addNoise
)
{
    applyStepByJacobian<identityTransitionOf<R>()>(state, stepWithJacobian(resolved, state.mean(), dt), addNoise);
}

/** Moves \a state by \a step, the step at its mean with its Jacobian \f$ F \f$ over the state's
 * differences, a WithJacobian: \f$ x' \f$ the step's value, normalized, and \f$ P' = F P F^T + Q \f$,
 * with the covariance's lower triangle mirrored first and \f$ Q \f$ added by \a addNoise, called with
 * \f$ F P F^T \f$. With \a Identity, which the model's identityTransition() gives, \f$ F \f$ is the identity, and
 * \f$ P \f$ is left as it is, its lower triangle, before \f$ Q \f$ is added. The end of
 * propagateInPlaceByJacobianWithNoise(), and of a batch's propagation by the Jacobians the function writes
 * (propagateEachByJacobian()).
 */
template <bool Identity = false, typename Space, typename Scalar, typename Step, typename AddNoise>
void
applyStepByJacobian(GaussianParams<Space, Scalar> & state, Step step, AddNoise const & addNoise)
{
    using Matrix = typename GaussianParams<Space, Scalar>::MatrixType;
    auto const & space = state.space();
    auto & moments = GaussianAccess::moments(state);
    Matrix & cov = moments.covarianceLower();
    if constexpr (!Identity)
    {
        cov.template triangularView<Eigen::StrictlyUpper>() = cov.transpose();
        auto propagated = internal::uninitialized<Matrix>();
        propagated.noalias() = multiply(step.jacobian, cov);
        cov.noalias() = multiply(propagated, step.jacobian.transpose());
    }
    addNoise(cov, step.value);
    moments.mean() = std::move(step.value);
    normalizeValues(space, moments.mean());
}

/** propagateInPlaceByJacobianWithNoise() of \a state over \a dt through \a resolved, with the model's
 * own process noise over \a dt
 */
template <typename Space, typename Scalar, typename R>
void
propagateInPlaceByJacobian(GaussianParams<Space, Scalar> & state, R const & resolved, Scalar dt)
{
    // The noise of the step from the prior mean, before the propagation moves it.
    auto const noise = resolved.template noise<Scalar>(dt, state.mean());
    auto const addNoise = [&](typename GaussianParams<Space, Scalar>::MatrixType & cov, auto const & next) {
        cov += noiseAt(noise, next);
    };
    propagateInPlaceByJacobianWithNoise(state, resolved, dt, addNoise);
}

/** The first stages of a step of \a count states over \a dt through the resolved model \a resolved, whose
 * batched function writes its Jacobians (decisions.md [batched-functions]): the function's input at each
 * state, \a stateAt(i), a vector in the state space, gathered into a column, and the function called once
 * per batch of its batchSize() columns under \a policy, writing each column's value and Jacobian into
 * \a scratch, a buffer of \a Scalar from the filter's allocator, after its first \a kept, which are the caller's
 * and kept. \returns where they are; each state's step takes its own, as ResolvedProcess::stepFrom() reads them.
 */
template <typename Scalar, typename P, typename R, typename StateAt, typename Scratch>
[[nodiscard]] StagedEvaluations<Scalar>
evaluateEachForStep(
    P && policy,
    R const & resolved,
    Scalar dt,
    Eigen::Index count,
    StateAt const & stateAt,
    Scratch & scratch,
    Eigen::Index kept = 0
)
{
    using X = typename R::template Columns<typename R::In, Scalar>;
    using Y = typename R::template Columns<typename R::Out, Scalar>;
    using J = MatrixOf<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::Dynamic, Eigen::Dynamic>;
    Eigen::Index const inRows = valueDimension(resolved.in());
    Eigen::Index const outRows = valueDimension(resolved.out());
    Eigen::Index const m = differenceDimension(resolved.out());
    Eigen::Index const n = resolved.jacobianColumns();
    Eigen::Index const size = resolved.batchSize();
    Eigen::Index const columns = batchColumns<P>(count, size);
    // Every state's value, then every one's Jacobian, then one batch's input per slot.
    Eigen::Index const jacobiansAt = outRows * count;
    Eigen::Index const inputsAt = jacobiansAt + m * n * count;
    scratch.resize(std::size_t(kept + inputsAt + inRows * columns));
    Scalar * const data = scratch.data() + kept;
    forEachBatch(std::forward<P>(policy), count, size, [&](Eigen::Index begin, Eigen::Index length, Eigen::Index slot) {
        auto x = Eigen::Map<X>{data + inputsAt + inRows * slot, inRows, length};
        for (Eigen::Index j = 0; j < length; ++j)
        {
            resolved.template gatherColumn<Scalar>(x.col(j), stateAt(begin + j));
        }
        resolved.stepBatchWithJacobians(
            Eigen::Map<X const>{x.data(), inRows, length},
            dt,
            Eigen::Map<Y>{data + outRows * begin, outRows, length},
            Eigen::Map<J>{data + jacobiansAt + m * n * begin, m, n * length}
        );
    });
    return StagedEvaluations<Scalar>{data, count, outRows, m, n};
}

/** Moves \a count %Gaussians in place over \a dt through the resolved model \a resolved, whose batched
 * function writes its Jacobians, as propagateInPlaceByJacobianWithNoise() moves each, in stages
 * (decisions.md [batched-functions]): the function is called once per batch of the states' means,
 * \a meanAt(i), by evaluateEachForStep() into \a scratch, and each state, reached by
 * \a forEachState(policy, f), which calls <tt>f(i, state)</tt> for each under \a policy, takes its step
 * (applyStepByJacobian()), \f$ Q \f$ added by \a addNoise. Each state's result is the one
 * propagateInPlaceByJacobianWithNoise() gives it, to within rounding, since a column depends only on its own input. The
 * first \a kept scalars of \a scratch are the caller's, kept.
 */
template <
    typename P,
    typename R,
    typename Scalar,
    typename MeanAt,
    typename ForEachState,
    typename Scratch,
    typename AddNoise>
void
propagateEachByJacobian(
    P && policy,
    R const & resolved,
    Scalar dt,
    Eigen::Index count,
    MeanAt const & meanAt,
    ForEachState const & forEachState,
    Scratch & scratch,
    AddNoise const & addNoise,
    Eigen::Index kept = 0
)
{
    auto const evaluations = evaluateEachForStep<Scalar>(policy, resolved, dt, count, meanAt, scratch, kept);
    forEachState(std::forward<P>(policy), [&](Eigen::Index i, auto & state) {
        auto const given = evaluations.given(i);
        applyStepByJacobian<identityTransitionOf<R>()>(
            state,
            resolved.stepFrom(state.mean(), given.value, given.jacobian),
            addNoise
        );
    });
}

/** The ResolvedProcess of \a Model in \a Space called with \a Inputs. */
template <typename Space, typename Model, typename... Inputs>
using ResolvedProcessOf = decltype(resolveProcess(
    modelWith(std::cref(std::declval<Model const &>()), std::declval<Inputs const &>()...),
    std::declval<Space const &>()
));

/** Whether the transform of a step by the sigma-point \a Method through the resolved model \a R can be
 * staged as propagateEachBySigmaPoints() stages it: a method whose transform runs in stages
 * (stagesPoints) and a batched function, with any coordinates that affine() names factored out as
 * transformStep() factors them (decisions.md [batched-functions]).
 */
template <typename Method, typename Space, typename R>
inline constexpr bool stagesSigmaPoints = [] {
    if constexpr (stagesPoints<Method>)
    {
        return R::BatchedFunction;
    }
    else
    {
        return false;
    }
}();

/** Whether propagateInPlace(method, state, model, dt, inputs...) of several %Gaussians in \a Space,
 * by \a Method through \a Model, can be staged, one call of the model's function per batch: as
 * propagateEachByJacobian() stages it under Linearized with a batched function that writes its
 * Jacobians, or as propagateEachBySigmaPoints() stages it where stagesSigmaPoints says so; with no
 * reference to linearize about either way (decisions.md [batched-functions]).
 */
template <typename Method, typename Space, typename Model, typename... Inputs>
inline constexpr bool stagesPropagation = [] {
    if constexpr ((isLinearizedAbout<Inputs> || ...))
    {
        return false;
    }
    else
    {
        using R = ResolvedProcessOf<Space, Model, Inputs...>;
        if constexpr (std::is_same_v<Method, methods::Linearized>)
        {
            return propagatesByJacobian<Method, R> && R::BatchedWithJacobians;
        }
        else
        {
            return stagesSigmaPoints<Method, Space, R>;
        }
    }
}();

/** How evaluatePointsForEach() lays out the points of steps through the resolved model \a R over a
 * time step, and calls its batched function over them: at a point of %Gaussian \a i, the whole state
 * <tt>stateOf(i, first)</tt> gives from the point's first argument is the transform's output, but for
 * the blocks the step writes, and the model's input gathered from it and the point's other arguments,
 * the uncertain inputs, its column, as ResolvedProcess::propagateColumns() lays out the transform's own
 * batch, so that each output is the one that batch gives it.
 */
template <typename R, typename TimeScalar, typename StateOf>
struct ProcessColumns
{
    R const & resolved;       ///< the resolved model
    TimeScalar dt;            ///< the time step
    StateOf const & stateOf;  ///< the whole state at a point of a %Gaussian

    /** \returns the rows of the model's input */
    [[nodiscard]] Eigen::Index
    rows() const
    {
        return valueDimension(resolved.in());
    }

    /** \returns the rows of a call's work per column: the model's output, and with \a l affine
     * coordinates its Jacobian in them, a row per output difference
     */
    [[nodiscard]] Eigen::Index
    workRows(Eigen::Index l) const
    {
        return valueDimension(resolved.out()) + differenceDimension(resolved.out()) * l;
    }

    /** \returns the bytes of the dual numbers that \a columns columns of a batch are differentiated in, none
     * where the function writes its Jacobians
     */
    template <typename T>
    [[nodiscard]] std::size_t
    dualBytes(Eigen::Index columns) const
    {
        if constexpr (R::DifferentiatesBatches)
        {
            return batchDualBytes<T>(resolved.in(), resolved.out(), columns);
        }
        else
        {
            return 0;
        }
    }

    /** \returns the most columns one call takes */
    [[nodiscard]] Eigen::Index
    batchSize() const
    {
        return resolved.batchSize();
    }

    /** Writes the whole state at \a point of %Gaussian \a i, a point of \a problem's joint input, into
     * \a output and the model's input there into \a column
     */
    template <typename Problem, typename Point, typename Column, typename Output>
    void
    put(Problem const & problem, Eigen::Index i, Point const & point, Column && column, Output && output) const
    {
        using T = typename std::remove_cvref_t<Output>::Scalar;
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            output = stateOf(i, problem.template argumentColumns<0>(point));
            resolved.template gatherColumn<T>(column, output, problem.template argumentColumns<I + 1>(point)...);
        }(std::make_index_sequence<Problem::ArgInfo::count - 1>{});
    }

    /** Calls the batched function over \a x and writes its values into the blocks it writes of
     * \a outputs, the states put() wrote, through \a work
     */
    template <typename Outputs, typename X, typename Work>
    void
    evaluate(Outputs & outputs, X const & x, Work & work) const
    {
        resolved.stepBatch(x, dt, work);
        resolved.scatterEach(outputs, work);
    }

    /** evaluate() with the step's Jacobian in the affine coordinates written into \a jacobians, a block
     * of columns per point, as ResolvedProcess::propagateColumnsWithAffineJacobians() writes it, the
     * function's value and Jacobian in \a work, and any dual numbers in \a room's \a bytes at \a slot
     */
    template <typename Outputs, typename Jacobians, typename X, typename Work, typename T>
    void
    evaluateFactored(
        Outputs & outputs,
        Jacobians & jacobians,
        X const & x,
        Work & work,
        T * room,
        std::size_t bytes,
        Eigen::Index slot
    ) const
    {
        using Matrix = MatrixOf<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::Dynamic, Eigen::Dynamic>;
        Eigen::Index const length = x.cols();
        Eigen::Index const l = jacobians.cols() / std::max<Eigen::Index>(length, 1);
        Eigen::Index const valueRows = valueDimension(resolved.out());
        auto values = Eigen::Map<Matrix>{work.data(), valueRows, length};
        auto functionJacobians =
            Eigen::Map<Matrix>{work.data() + valueRows * length, differenceDimension(resolved.out()), l * length};
        BatchDual<typename R::In, T> * duals = nullptr;
        if constexpr (R::DifferentiatesBatches)
        {
            duals =
                alignedBatchDuals<T, typename R::In>(room, bytes) + (valueDimension(resolved.in()) + valueRows) * slot;
        }
        else
        {
            static_cast<void>(room);
            static_cast<void>(bytes);
            static_cast<void>(slot);
        }
        resolved.stepBatchWithAffineJacobians(x, dt, values, functionJacobians, duals);
        resolved.scatterEach(outputs, values);
        resolved.scatterAffineJacobians(jacobians, functionJacobians, length);
    }
};

/** Moves \a count %Gaussians in \a space in place over \a dt through the resolved model \a resolved by the
 * sigma-point \a method, as propagate() moves each, in stages (decisions.md [batched-functions]): each
 * state, \a stateAt(i), spreads its points and the function is called once per batch of every state's
 * points (evaluatePointsForEach()), into \a scratch; each state, reached by \a forEachState(policy, f),
 * which calls <tt>f(i, state)</tt> for each under \a policy, then takes its moments from its own outputs
 * (transformGivenPoints()), with the process noise \a noise added. Each state's result is the one
 * propagate() gives it, to within rounding, since a column depends only on its own point. The first \a kept scalars of
 * \a scratch are the caller's, kept.
 */
template <
    typename P,
    typename Method,
    typename Space,
    typename R,
    typename Scalar,
    typename StateAt,
    typename ForEachState,
    typename Scratch,
    typename Noise>
void
propagateEachBySigmaPoints(
    P && policy,
    Method const & method,
    Space const & space,
    R const & resolved,
    Scalar dt,
    Eigen::Index count,
    StateAt const & stateAt,
    ForEachState const & forEachState,
    Scratch & scratch,
    Noise const & noise,
    Eigen::Index kept = 0
)
{
    static_assert(internal::stepTransformTakes<Method, std::remove_cvref_t<decltype(resolved)>>());
    auto const f = ProcessStep{resolved, dt};
    auto const identityState = [](Eigen::Index, auto const & point) -> auto const & {
        return point;
    };
    using Gaussian = std::remove_cvref_t<decltype(stateAt(Eigen::Index{0}))>;
    // The method with the coordinates affine() names factored out, and the call's uncertain inputs after
    // the state, as transformStep() takes them.
    auto const pointsMethod = factoringAffine<true>(method, resolved);
    std::apply(
        [&](auto const &... inputs) {
            using Problem = Transform<
                std::remove_const_t<decltype(f)> const,
                Space,
                Gaussian,
                std::remove_cvref_t<decltype(inputs)>...>;
            auto const staged = evaluatePointsForEach<Scalar>(
                policy,
                pointsMethod,
                count,
                [&](Eigen::Index i, auto const & use) {
                    use(Problem{SizedOutput{}, f, space, stateAt(i), inputs...});
                },
                scratch,
                ProcessColumns<R, Scalar, decltype(identityState)>{resolved, dt, identityState},
                kept
            );
            forEachState(std::forward<P>(policy), [&](Eigen::Index i, auto & state) {
                auto propagated = transformGivenPoints(pointsMethod, staged.given(i), f, space, state, inputs...);
                propagated.setCovariance(
                    plusCovariance(propagated.covarianceLower(), noiseAt(noise, propagated.mean()))
                );
                state = std::move(propagated);
            });
        },
        resolved.inputs()
    );
}

/** Moves \a count %Gaussians in place through the resolved model \a resolved over \a dt by \a method,
 * staged as stagesPropagation says (propagateEachByJacobian(), propagateEachBySigmaPoints()), with the
 * process noise \a noise: \a stateAt, \a forEachState, \a policy, and \a scratch as they take them.
 */
template <
    typename P,
    typename Method,
    typename Space,
    typename R,
    typename Scalar,
    typename StateAt,
    typename ForEachState,
    typename Scratch,
    typename Noise>
void
propagateEachStaged(
    P && policy,
    Method const & method,
    Space const & space,
    R const & resolved,
    Scalar dt,
    Eigen::Index count,
    StateAt const & stateAt,
    ForEachState const & forEachState,
    Scratch & scratch,
    Noise const & noise
)
{
    if constexpr (std::is_same_v<Method, methods::Linearized>)
    {
        using Matrix = typename Moments<Space, Scalar>::MatrixType;
        propagateEachByJacobian(
            std::forward<P>(policy),
            resolved,
            dt,
            count,
            [&](Eigen::Index i) -> auto const & {
                return stateAt(i).mean();
            },
            forEachState,
            scratch,
            [&](Matrix & cov, auto const & next) {
                cov += noiseAt(noise, next);
            }
        );
    }
    else
    {
        propagateEachBySigmaPoints(
            std::forward<P>(policy),
            method,
            space,
            resolved,
            dt,
            count,
            stateAt,
            forEachState,
            scratch,
            noise
        );
    }
}

/** propagateInPlace(method, state, model, dt, inputs...) of \a count %Gaussians in \a space, staged
 * where stagesPropagation says so (propagateEachStaged()): \a stateAt(i) gives state \a i, and
 * \a forEachState, \a policy, and \a scratch are as it takes them.
 */
template <
    typename P,
    typename Method,
    typename Space,
    typename Scalar,
    ProcessModel Model,
    typename StateAt,
    typename ForEachState,
    typename Scratch,
    typename... Inputs>
    requires stagesPropagation<Method, Space, Model, Inputs...>
void
propagateEachInPlace(
    P && policy,
    Method const & method,
    Space const & space,
    Model const & model,
    Scalar dt,
    Eigen::Index count,
    StateAt const & stateAt,
    ForEachState const & forEachState,
    Scratch & scratch,
    Inputs const &... inputs
)
{
    assertPartitions(model, space);
    auto const call = modelWith(std::cref(model), inputs...);
    auto const resolved = resolveProcess(call, space);
    // Every state's step adds the same Q, computed once.
    auto const q = resolved.template noise<Scalar>(dt);
    propagateEachStaged(std::forward<P>(policy), method, space, resolved, dt, count, stateAt, forEachState, scratch, q);
}

/** \returns the LinearizationAbout of the resolved model \a resolved's step over \a dt in \a space
 * by \a method, about \a about in the chart of \a base (decisions.md [linearization-reference]):
 * where propagatesByJacobian says the function gives the Jacobian of its step, that Jacobian and the
 * step at the reference's point, which leave nothing unexplained; otherwise linearizeAbout() of the
 * step, with the call's uncertain inputs after the state.
 */
template <typename Method, typename R, typename Space, typename Base, typename Reference>
[[nodiscard]] LinearizationAbout<Space, Space, typename Base::Scalar>
linearizeStepAbout(
    Method const & method,
    R const & resolved,
    Space const & space,
    typename Base::Scalar dt,
    Eigen::MatrixBase<Base> const & base,
    LinearizedAbout<Reference> const & about
)
{
    using Scalar = typename Base::Scalar;
    using Result = LinearizationAbout<Space, Space, Scalar>;
    if constexpr (propagatesByJacobian<Method, R>)
    {
        typename Moments<Space, Scalar>::VectorType const point = about.mean();
        auto step = stepWithJacobian(resolved, point, dt);
        Eigen::Index const n = differenceDimension(space);
        auto result = Result{
            space,
            typename Result::OutputVector{std::move(step.value)},
            typename Result::JacobianMatrix{std::move(step.jacobian)},
            Result::ErrorMatrix::Zero(n, n),
            Result::ErrorMatrix::Zero(n, n)
        };
        normalizeValues(space, result.value);
        toChartOf(space, base, point, result);
        return result;
    }
    else
    {
        static_assert(internal::stepTransformTakes<Method, std::remove_cvref_t<decltype(resolved)>>());
        auto const f = ProcessStep{resolved, dt};
        return std::apply(
            [&](auto const &... inputs) {
                if constexpr (isSigmaPointMethod<Method> && R::factorsAffine())
                {
                    auto const factored = FactoredAt<R::affineSize(), R::affineMaxSize(), Method>{
                        method,
                        resolved.template affineCoordinates<true>(),
                        resolved.affineShared()
                    };
                    return linearizeAbout(factored, f, space, space, base, about, inputs...);
                }
                else
                {
                    return linearizeAbout(method, f, space, space, base, about, inputs...);
                }
            },
            resolved.inputs()
        );
    }
}

/** \returns \a prior moved forward by \a dt through the resolved model \a resolved by \a method
 * linearized about \a about (see linearizedAbout()), with the process noise \a noise added, and the
 * prior's cross-covariance with the propagation (decisions.md [linearization-reference]): from the
 * LinearizationAbout \f$ (v, F, \Omega) \f$ of the step in the prior's chart
 * (linearizeStepAbout()), the mean \f$ v \f$, the covariance \f$ F P F^T + N + \Omega \f$, with
 * \f$ Q \f$ in \f$ N \f$, and \f$ C = P F^T \f$, in the Jacobian form.
 */
template <typename Method, UncertainInput Prior, typename R, typename Derived, typename Reference>
[[nodiscard]] OutputWithCross<
    typename Prior::SpaceType,
    typename Prior::SpaceType,
    JacobianForm,
    typename Prior::Scalar>
propagateAbout(
    Method const & method,
    Prior const & prior,
    R const & resolved,
    typename Prior::Scalar dt,
    Derived const & noise,
    LinearizedAbout<Reference> const & about
)
{
    using Space = typename Prior::SpaceType;
    using Scalar = typename Prior::Scalar;
    using Result = OutputWithCross<Space, Space, JacobianForm, Scalar>;
    using Matrix = typename GaussianParams<Space, Scalar>::MatrixType;
    auto const & space = prior.space();
    auto linearization = linearizeStepAbout(method, resolved, space, dt, prior.mean(), about);
    Matrix const cov = symmetricFromLower<Matrix>(covarianceLowerOf(prior));
    typename Result::CrossMatrix cross = multiply(cov, linearization.jacobian.transpose());
    Matrix explained = multiply(linearization.jacobian, cross);
    internal::symmetrize(explained);
    // The process noise is one more input the step does not explain.
    Matrix others = linearization.inputs + denseCovariance<Matrix>(noiseAt(noise, linearization.value));
    return Result{
        space,
        std::move(linearization.value),
        std::move(linearization.jacobian),
        std::move(cross),
        std::move(explained),
        std::move(others),
        std::move(linearization.unexplained)
    };
}

/** \returns \a prior moved forward by \a dt through the resolved model \a resolved by \a method, with
 * the process noise \a noise added: the body of both forms of propagate(). With a reference other
 * than NoReference, the step is linearized about it (propagateAbout()).
 */
template <typename Method, UncertainInput Prior, typename R, typename Derived, typename Reference = NoReference>
[[nodiscard]] GaussianParams<typename Prior::SpaceType, typename Prior::Scalar>
propagateWithNoise(
    Method const & method,
    Prior const & prior,
    R const & resolved,
    typename Prior::Scalar dt,
    Derived const & noise,
    Reference const & reference = {}
)
{
    if constexpr (isLinearizedAbout<Reference>)
    {
        return propagateAbout(method, prior, resolved, dt, noise, reference).output();
    }
    else
    {
        auto propagated = transformStep(method, prior.space(), prior, resolved, dt);
        propagated.setCovariance(plusCovariance(propagated.covarianceLower(), noiseAt(noise, propagated.mean())));
        return propagated;
    }
}

/** \returns propagateWithNoise() as a PropagatedJoint: the body of both forms of propagateJoint() */
template <typename Method, UncertainInput Prior, typename R, typename Derived, typename Reference = NoReference>
[[nodiscard]] PropagatedJoint<typename Prior::SpaceType, typename Prior::Scalar>
propagateJointWithNoise(
    Method const & method,
    Prior const & prior,
    R const & resolved,
    typename Prior::Scalar dt,
    Derived const & noise,
    Reference const & reference = {}
)
{
    if constexpr (isLinearizedAbout<Reference>)
    {
        return jointOf(prior, propagateAbout(method, prior, resolved, dt, noise, reference));
    }
    else
    {
        return jointOf(prior, transformStep(method, prior.space(), withCross(prior), resolved, dt), noise);
    }
}

/** \returns \a prior moved forward by \a dt through the resolved model \a resolved by \a method with
 * the process noise \a noise added: by the function's Jacobian at the mean where propagatesByJacobian
 * says it gives one and no reference is given, and otherwise through the transform
 */
template <typename Method, UncertainInput Prior, typename R, typename Derived, typename Reference>
[[nodiscard]] GaussianParams<typename Prior::SpaceType, typename Prior::Scalar>
propagateResolved(
    Method const & method,
    Prior const & prior,
    R const & resolved,
    typename Prior::Scalar dt,
    Derived const & noise,
    Reference const & reference
)
{
    using Result = GaussianParams<typename Prior::SpaceType, typename Prior::Scalar>;
    if constexpr (!isLinearizedAbout<Reference> && propagatesByJacobian<Method, R>)
    {
        // The function gives its Jacobian at the mean, so the Linearized propagation needs no
        // differentiation: x' = f(x), P' = F P F^T + Q.
        auto result = Result{
            prior.space(),
            typename Result::VectorType{prior.mean()},
            typename Result::MatrixType{covarianceLowerOf(prior)}
        };
        propagateInPlaceByJacobianWithNoise(
            result,
            resolved,
            dt,
            [&](typename Result::MatrixType & cov, auto const & next) {
                cov += noiseAt(noise, next);
            }
        );
        return result;
    }
    else
    {
        return propagateWithNoise(method, prior, resolved, dt, noise, reference);
    }
}

/** Whether a filter with process model \a Model may propagate by \a Method: any method, unless the
 * model is a FixedStepModel, which carries its own.
 */
template <typename Model, typename Method>
inline constexpr bool propagatesBy = true;

/** A FixedStepModel propagates by its own method only. */
template <typename Space_, typename Model_, typename ModelMethod, typename Scalar_, StepCaches Caches_, typename Method>
inline constexpr bool propagatesBy<FixedStepModel<Space_, Model_, ModelMethod, Scalar_, Caches_>, Method>{
    std::is_same_v<ModelMethod, Method>
};

/** Refuses an Iterated propagation method at compile time, where a filter or a fixed-step model
 * names it rather than at its first propagation: a propagation has no posterior to relinearize at
 * (decisions.md [iterated-update]). Each class that takes a propagation method calls it inside a
 * static_assert, so that the class's type is enough to refuse it.
 *
 * \returns true, when it compiles
 */
template <typename Method>
[[nodiscard]] consteval bool
checkPropagationMethod()
{
    static_assert(
        !isIterated<Method>,
        "Iterated is a measurement update's method: a propagation has no posterior to relinearize at, so give the "
        "filter or the fixed-step model its inner method"
    );
    return true;
}

/** The propagation method of a filter with process model \a Model, unless it is given one:
 * Linearized.
 */
template <typename Model>
struct DefaultMethodOf
{
    using type = methods::Linearized;  ///< the method
};

/** A FixedStepModel's own method. */
template <typename Space_, typename Model_, typename Method_, typename Scalar_, StepCaches Caches_>
struct DefaultMethodOf<FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>>
{
    using type = Method_;  ///< the method
};

}  // namespace internal

/** \ingroup Models
 * The propagation method of a filter with process model \a Model, unless it is given one:
 * Linearized, a FixedStepModel's own, or, for a SwitchingModel of fixed-step models, which each carry
 * their own, ModelsMethod. The filters default their method parameter to it, so their deduction guides need no form of
 * their own for a fixed-step model, and a filter's type is spelled with it (<tt>KalmanFilter<Gaussian<State>, Model,
 * DefaultMethodFor<Model>></tt>).
 */
template <typename Model>
using DefaultMethodFor = typename internal::DefaultMethodOf<Model>::type;

/** \ingroup Models
 * What a filter with a fixed-step model takes in place of a propagation method: nothing, since
 * the model carries its own.
 */
struct ModelsMethod
{};

/** \ingroup Models
 * The type of a filter constructor's method argument: \a Method, or ModelsMethod for a
 * fixed-step \a Model, so that a fixed-step filter can't be given a method. One constructor serves
 * both kinds of model, so the deduction guides, through the abbreviation aliases too, have one
 * implicit candidate to rank against.
 */
template <typename Model, typename Method>
using MethodFor = std::conditional_t<isFixedStep<Model>, ModelsMethod, Method>;

namespace internal
{

/** \returns the method \a method a filter with a process model other than a fixed-step one was
 * given
 */
template <typename Model, typename Method>
    requires(!std::is_same_v<Method, ModelsMethod>)
[[nodiscard]] Method
propagationMethod(Model const &, Method method)
{
    return method;
}

/** \returns a FixedStepModel's own method */
template <typename Space_, typename Model_, typename Method_, typename Scalar_, StepCaches Caches_>
[[nodiscard]] Method_
propagationMethod(FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_> const & model, ModelsMethod)
{
    return model.method();
}

/** Whether \a Model caches its transition: a FixedStepModel whose CachesTransition is true. */
template <typename Model>
inline constexpr bool cachesTransition = false;

/** A FixedStepModel caches it as its CachesTransition says. */
template <typename Space_, typename Model_, typename Method_, typename Scalar_, StepCaches Caches_>
inline constexpr bool cachesTransition<FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>> =
    FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>::CachesTransition;

/** What a FixedStepModel holds in place of a transition it doesn't cache. */
struct NoTransition
{};

/** What a FixedStepModel holds in place of a factor of its noise that its caches don't name. */
struct NoCache
{};

/** The tag of a FixedStepModel constructor that takes its process noise and its factor given, rather than computing
 * them: what a step() that carries an input makes from a filter's fixed-step model (decisions.md [carried-inputs]).
 */
struct GivenNoise
{};

/** The source of the space a FixedStepModel converted without one computes a missing cache over: the
 * space's one instance.
 */
struct OneInstance
{};

}  // namespace internal

/** \ingroup Models
 * \returns \a prior moved forward by \a dt through \a model, computed by \a method
 * (Linearized, SecondOrder, or a sigma-point method; Linearized is exact for the built-in models),
 * with the process noise added: \f$ P' = F P F^T + \sum_i G_i \Sigma_i G_i^T + Q \f$ in the linear case,
 * with \f$ G_i \f$ the Jacobian in uncertain input \f$ i \f$.
 *
 * \a args are the call's inputs, in any order, each matched to an item of the model's reads() that
 * the state lacks by its tag (decisions.md [propagation-inputs], [model-arguments]): an uncertain
 * input (see UncertainInput) over a tagged space, such as an inertial measurement with its noise,
 * whose uncertainty is carried through the dynamics; or <tt>sure<Tag>(value)</tt> for one known
 * exactly, such as a control. An item the state lacks must be given, and an argument the model does
 * not read is refused, both at compile time. A sigma-point method spreads its points over the
 * coordinates the model's affine() does not name, and carries the ones it names, of linear blocks
 * and uncertain inputs, exactly by their %Gaussian given the rest (decisions.md [affine-coordinates]).
 *
 * \a dt is any TimeStep, converted once to the prior's scalar, which is what the model's function
 * receives (see \ref Time).
 *
 * Under the Linearized method with no uncertain inputs, a model whose function returns its Jacobian
 * [returned-jacobians], as the built-in models do, moves the covariance by that Jacobian at the
 * mean, \f$ F P F^T + Q \f$, with no differentiation.
 *
 * A linearizedAbout() reference first among \a args linearizes the step about it rather than at
 * the prior (decisions.md [linearization-reference]): the step's Jacobian \f$ F \f$ and value at
 * the reference's point, or its statistical linearization over the reference's distribution, are
 * carried to the prior's chart, and the propagation is \f$ v \f$, the affine model's value at the
 * prior mean, with covariance \f$ F P F^T + \Omega + Q \f$. A model that gives its Jacobian gives
 * it at the reference.
 *
 * The propagation step of \ref Kalman1960 "Kalman (1960)", with the transform standing in for
 * the transition matrix where the dynamics are not affine (\ref Sarkka2013 "Särkkä (2013)",
 * §4.3, §5.2, and §5.5 for the three methods).
 *
 * \sa \ref Models, transform(), FixedStepModel, linearizedAbout()
 */
template <typename Method, UncertainInput Prior, ProcessModel Model, typename... Args>
[[nodiscard]] GaussianParams<typename Prior::SpaceType, typename Prior::Scalar>
propagate(
    Method const & method,
    Prior const & prior,
    Model const & model,
    TimeStep<typename Prior::Scalar> auto const & time,
    Args const &... args
)
{
    if constexpr (!requires { prior.covarianceLower(); })
    {
        return propagate(method, internal::withCovariance(prior), model, time, args...);
    }
    else
    {
        using Scalar = typename Prior::Scalar;
        auto const & space = prior.space();
        Scalar const dt = internal::toScalarTime<Scalar>(time);
        internal::assertPartitions(model, space);
        return internal::withReference(
            [&](auto const & reference, auto const &... inputs) {
                auto const call = internal::modelWith(std::cref(model), inputs...);
                auto const resolved = internal::resolveProcess(call, space);
                using R = std::remove_cvref_t<decltype(resolved)>;
                if constexpr (internal::propagatesByMoments<Method, R>
                              && !internal::isLinearizedAbout<std::remove_cvref_t<decltype(reference)>>)
                {
                    // A continuous-time model's moments, integrated with no process noise of a step.
                    return internal::propagateByMoments<false>(method, prior, resolved, dt);
                }
                else
                {
                    return internal::propagateResolved(
                        method,
                        prior,
                        resolved,
                        dt,
                        resolved.template noise<Scalar>(dt, prior.mean()),
                        reference
                    );
                }
            },
            args...
        );
    }
}

/** \ingroup Models
 * \returns propagate(method, prior, model, dt, args...) as a PropagatedJoint: \a prior, the
 * propagation, and their cross-covariance \f$ C_k \f$, which transform() gives with \a prior marked
 * by withCross(), for every method. The process noise and any uncertain inputs are independent of
 * \a prior, so they add to the propagation's covariance and not to \f$ C_k \f$.
 *
 * The forward half of the %Gaussian smoother of \ref Sarkka2013 "Särkkä (2013)", chapter 10, which
 * writes the Rauch-Tung-Striebel gain in terms of this cross-covariance so that it needs no
 * Jacobian (see smoothStep()).
 *
 * \sa PropagatedJoint, \ref Models
 */
template <typename Method, UncertainInput Prior, ProcessModel Model, typename... Args>
[[nodiscard]] PropagatedJoint<typename Prior::SpaceType, typename Prior::Scalar>
propagateJoint(
    Method const & method,
    Prior const & prior,
    Model const & model,
    TimeStep<typename Prior::Scalar> auto const & time,
    Args const &... args
)
{
    if constexpr (!requires { prior.covarianceLower(); })
    {
        return propagateJoint(method, internal::withCovariance(prior), model, time, args...);
    }
    else
    {
        using Scalar = typename Prior::Scalar;
        auto const & space = prior.space();
        Scalar const dt = internal::toScalarTime<Scalar>(time);
        internal::assertPartitions(model, space);
        return internal::withReference(
            [&](auto const & reference, auto const &... inputs) {
                auto const call = internal::modelWith(std::cref(model), inputs...);
                auto const resolved = internal::resolveProcess(call, space);
                using R = std::remove_cvref_t<decltype(resolved)>;
                if constexpr (internal::propagatesByMoments<Method, R>
                              && !internal::isLinearizedAbout<std::remove_cvref_t<decltype(reference)>>)
                {
                    // A continuous-time model's moments, integrated with no process noise of a step.
                    return internal::propagateByMoments<true>(method, prior, resolved, dt);
                }
                else
                {
                    return internal::propagateJointWithNoise(
                        method,
                        prior,
                        resolved,
                        dt,
                        resolved.template noise<Scalar>(dt, prior.mean()),
                        reference
                    );
                }
            },
            args...
        );
    }
}

/** \ingroup Models
 * \brief A process model taken over one fixed time step, not yet bound to a state space: what
 * fixedStep() returns.
 *
 * A filter given one binds it to its state's space and scalar, as the FixedStepModel over them,
 * which does the work that depends only on the step once, when the filter is built; so the space
 * is named once, by the filter's state. simulate() and PosteriorCramerRaoBound take one too, over
 * the space they are given, as the model and its step.
 *
 * \tparam Model_   the process model
 * \tparam Method_  the propagation method
 * \tparam Time_    the time step's type, any TimeStep (see \ref Time)
 *
 * \sa fixedStep(), FixedStepModel, \ref Models
 */
template <ProcessModel Model_, typename Method_, typename Time_>
class UnboundFixedStep
{
    static_assert(internal::fixedStepTakes<Model_>());

public:

    using ModelType = Model_;    ///< the process model taken over the step
    using MethodType = Method_;  ///< the propagation method
    using TimeType = Time_;      ///< the time step's type

    /** \a model taken over the step \a dt, propagating by \a method, each moved in or copied once
     * (decisions.md [moved-models])
     */
    template <typename M, typename T, typename N>
        requires(internal::constructsEach<std::tuple<Model_, Time_, Method_>, M, T, N>)
    UnboundFixedStep(M && model, T && dt, N && method)
        : m_model{std::forward<M>(model)}
        , m_method{std::forward<N>(method)}
        , m_timeStep{std::forward<T>(dt)}
    {}

    /** \returns the process model taken over the step */
    [[nodiscard]] Model_ const &
    model() const &
    {
        return m_model;
    }

    /** \returns the process model taken over the step, to move from a step that is a temporary */
    [[nodiscard]] Model_ &&
    model() &&
    {
        return std::move(m_model);
    }

    /** \returns the propagation method */
    [[nodiscard]] Method_ const &
    method() const
    {
        return m_method;
    }

    /** \returns the time step \f$ \Delta t \f$, as it was given */
    [[nodiscard]] Time_ const &
    timeStep() const
    {
        return m_timeStep;
    }

    /** \returns whether the process model writes every coordinate of \a space once */
    template <typename Space>
    [[nodiscard]] bool
    partitions(Space const & space) const
    {
        return m_model.partitions(space);
    }

    /** \returns what the process model's types say about whether it writes every coordinate of
     * \a Space once, as its staticPartition()
     */
    template <typename Space>
    [[nodiscard]] static consteval internal::StaticPartition
    staticPartition()
    {
        return internal::staticPartition<Model_, Space>();
    }

private:

    Model_ m_model;                                   ///< the process model taken over the step
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Method_ m_method;  ///< the propagation method
    Time_ m_timeStep;                                 ///< \f$ \Delta t \f$, as it was given
};

namespace internal
{

/** \returns the one instance of the fixed-size space \a Space_, to which a filter binds an
 * UnboundFixedStep
 */
template <typename Space_>
[[nodiscard]] Space_
boundSpace()
{
    static_assert(
        FixedSizeSpace<Space_> && std::default_initializable<Space_>,
        "fixedStep(model, dt) binds to a fixed-size state space; over a space sized at run time, give "
        "FixedStepModel{model, space, dt} the space"
    );
    return Space_{};
}

}  // namespace internal

/** \ingroup Models
 * \brief A process model over one fixed time step, with the work that depends only on the step
 * done once.
 *
 * \a Model_, a ProcessModel, is taken over the step \a dt, by \a Method_, in \a Space_. The process
 * noise \f$ Q \f$ is computed at construction where \a Caches_ names it. Under the Linearized method the
 * step fixes the transition \f$ F \f$ too, when the model is affine in everything it reads, returns its
 * Jacobian, and reads no input of the call, as the built-in models are (FixesTransition), and the model
 * computes it where \a Caches_ names it (CachesTransition). Otherwise, and under the other methods, which
 * depend on the state, there is no \f$ F \f$ to cache.
 *
 * Its propagations take no time step: propagate(prior, model, args...), and a filter that owns one
 * has <tt>propagate(args...)</tt> in place of <tt>propagate(dt, args...)</tt>. The model carries
 * the propagation method, so a filter that owns one takes its method from it. The model doesn't
 * change after construction; to change its step or its parameters, assign a new one.
 *
 * A filter given fixedStep(model, dt) makes the one over its state's space, so the space is named
 * by the state alone:
 *
 * \code
 * auto filter = KalmanFilter{fixedStep(ConstantVelocity<Position, Velocity>{0.1}, 0.01), initial};
 * filter.propagate();
 * \endcode
 *
 * Built directly, <tt>FixedStepModel{model, space, dt, stepCaches<StepCaches::Noise | StepCaches::Transition>}</tt>
 * gives the matrices it caches to read.
 *
 * Each matrix is computed only where \a Caches_ names it (StepCaches), none by default; a model built by
 * hand names them by <tt>stepCaches<...></tt>. A filter keeps the model with the ones its form reads,
 * converted from the one it is given, so a filter in covariance form holds neither factorization and
 * links neither. A filter whose model type is named by hand, so that nothing converts it, names the caches
 * its form reads, and its fixed-step propagation fails to compile without them. A free propagate() or propagateJoint()
 * given a model without \f$ Q \f$ or \f$ F \f$ computes them for that call. Over a space sized at run time a conversion
 * has no space to compute a missing matrix over, so a model given to a filter there names the caches the filter reads;
 * and noise() or transition() of a model that does not hold it fails to compile.
 *
 * With \f$ F \f$ and \f$ Q \f$ fixed, an affine model's propagation is the time-invariant case of
 * \ref Kalman1960 "Kalman (1960)": \f$ \mu' = F \mu \f$ and \f$ P' = F P F^T + Q \f$.
 *
 * \tparam Space_   the state space (see \ref Spaces)
 * \tparam Model_   the process model, which writes every block of the space
 * \tparam Method_  the propagation method, Linearized by default
 * \tparam Scalar_  scalar type of the cached matrices, \c double by default
 * \tparam Caches_  the matrices computed once, none by default
 *
 * \sa fixedStep(), UnboundFixedStep, processModel(), isFixedStep, StepCaches, \ref Models
 */
template <Space Space_, typename Model_, typename Method_, RealScalar Scalar_, StepCaches Caches_>
class FixedStepModel
{
    static_assert(ProcessModel<Model_>, "a fixed-step model is a process model taken over one step");
    static_assert(internal::checkPropagationMethod<Method_>());
    static_assert(internal::fixedStepTakes<Model_>());

public:

    using Scalar = Scalar_;                                            ///< the scalar type
    using SpaceType = Space_;                                          ///< the state space
    using ModelType = Model_;                                          ///< the process model taken over the step
    using MethodType = Method_;                                        ///< the propagation method
    using MatrixType = typename Moments<Space_, Scalar_>::MatrixType;  ///< \f$ F \f$ and \f$ Q \f$, over differences

    /// \f$ Q \f$ and its factor: MatrixType, or internal::NoiseDiagonal where the model's noise is given by its
    /// variances (decisions.md [diagonal-noise])
    using NoiseMatrix = decltype(internal::processNoise<Scalar_>(
        std::declval<Model_ const &>(),
        std::declval<Space_ const &>(),
        std::declval<Scalar_>()
    ));

    /// the parts of the noise placed in the other frame than their group's (internal::framedNoiseParts()), where the
    /// model turns its noise and holds it, and internal::NoCache otherwise
    using FramedParts = std::conditional_t<
        internal::turnsNoise<Model_, Space_>
            && (internal::holds(Caches_, StepCaches::Noise) || internal::holds(Caches_, StepCaches::NoiseRoot)),
        internal::FramedNoiseParts<Model_, Space_, Scalar_>,
        internal::NoCache>;

    /// whether the model reads blocks of the state alone, so a step needs no input of the call
    static constexpr bool ReadsOnlyState = internal::readsOnlyState<Model_, Space_>();

    /** Whether the model's transition is fixed: under Linearized, for a model that is affine in
     * everything it reads, returns its Jacobian, and reads no input of the call, so that the
     * Jacobian of its step is the same at every state.
     */
    static constexpr bool FixesTransition = std::is_same_v<Method_, methods::Linearized> && ReadsOnlyState
                                         && internal::returnsStepJacobianIn<Model_, Space_, Scalar_>
                                         && internal::affineInEverything<Model_>()
                                         && !internal::touchesPoseParts<Model_, Space_>();

    /// the matrices computed once
    static constexpr StepCaches Caches = Caches_;

    /// whether the model holds a factor of \f$ Q \f$
    static constexpr bool HoldsNoiseRoot = internal::holds(Caches_, StepCaches::NoiseRoot);

    /// whether the model holds \f$ Q \f$: where the caches name it or its factor
    static constexpr bool HoldsNoise = internal::holds(Caches_, StepCaches::Noise) || HoldsNoiseRoot;

    /// whether a part of the model's noise is placed in the other frame than its group's, so that noise() and
    /// noiseRoot() give an internal::FramedNoise that each propagation turns at its step's mean
    static constexpr bool TurnsNoise = internal::turnsNoise<Model_, Space_>;

    /// whether the model holds the inverse of \f$ F \f$, or nothing where \f$ F \f$ is singular: where its
    /// transition is fixed and the caches name the inverse
    static constexpr bool HoldsTransitionInverse =
        FixesTransition && internal::holds(Caches_, StepCaches::TransitionInverse);

    /// whether the model caches the transition: where it is fixed and the caches name it or its inverse
    static constexpr bool CachesTransition =
        FixesTransition && (internal::holds(Caches_, StepCaches::Transition) || HoldsTransitionInverse);

    /** \a model taken over the step \a dt in \a space, propagating by \a method. The step is any
     * TimeStep, converted once to \a Scalar_ (see \ref Time).
     */
    FixedStepModel(Model_ model, Space_ const & space, TimeStep<Scalar_> auto const & dt, Method_ method = {})
        : FixedStepModel{std::in_place, std::move(model), space, internal::toScalarTime<Scalar_>(dt), std::move(method)}
    {}

    /** \a model taken over the step \a dt in \a space, holding the caches \a Caches_ that \a caches,
     * stepCaches, names: <tt>FixedStepModel{model, space, dt, stepCaches<StepCaches::Noise>}</tt>.
     */
    FixedStepModel(
        Model_ model,
        Space_ const & space,
        TimeStep<Scalar_> auto const & dt,
        [[maybe_unused]] StepCachesTag<Caches_> caches
    )
        : FixedStepModel{std::move(model), space, dt, Method_{}}
    {}

    /** \a model taken over the step \a dt in \a space, propagating by \a method, holding the caches
     * \a Caches_ that \a caches, stepCaches, names.
     */
    FixedStepModel(
        Model_ model,
        Space_ const & space,
        TimeStep<Scalar_> auto const & dt,
        Method_ method,
        [[maybe_unused]] StepCachesTag<Caches_> caches
    )
        : FixedStepModel{std::move(model), space, dt, std::move(method)}
    {}

    /** \a other with the caches \a Caches_ in place of its own: its model, step, and the caches both
     * hold are copied, and a cache it doesn't hold is computed. Implicit, so that a filter keeps the
     * caches its form reads from the model it is given, and a model assigned to a filter's
     * converts. A \f$ Q \f$ or an \f$ F \f$ that \a other doesn't hold is computed over the space's one
     * instance, so over a space sized at run time \a other must hold them.
     */
    template <StepCaches Other>
        requires(Other != Caches_)
    FixedStepModel(FixedStepModel<Space_, Model_, Method_, Scalar_, Other> const & other)
        : m_model{other.model()}
        , m_method{other.method()}
        , m_timeStep{other.timeStep()}
        , m_noise{noiseFrom(other, m_model, internal::OneInstance{})}
        , m_noiseRoot{rootFrom(other, m_noise)}
        , m_framed{framedOf(m_model, internal::OneInstance{}, m_timeStep)}
        , m_transition{transitionFrom(other, m_model, internal::OneInstance{})}
        , m_transitionInverse{inverseFrom(other, m_transition)}
    {}

    /** \a other with the caches \a Caches_ in place of its own, a cache it doesn't hold computed over
     * \a space: how a free propagate() adds the caches it reads.
     */
    template <StepCaches Other>
        requires(Other != Caches_)
    FixedStepModel(FixedStepModel<Space_, Model_, Method_, Scalar_, Other> const & other, Space_ const & space)
        : m_model{other.model()}
        , m_method{other.method()}
        , m_timeStep{other.timeStep()}
        , m_noise{noiseFrom(other, m_model, space)}
        , m_noiseRoot{rootFrom(other, m_noise)}
        , m_framed{framedOf(m_model, space, m_timeStep)}
        , m_transition{transitionFrom(other, m_model, space)}
        , m_transitionInverse{inverseFrom(other, m_transition)}
    {}

    /** \a other with the caches \a Caches_ in place of its own, as from a copy, but with its model,
     * its method, and its \f$ Q \f$ where both hold it moved (decisions.md [moved-models]).
     */
    template <StepCaches Other>
        requires(Other != Caches_)
    FixedStepModel(FixedStepModel<Space_, Model_, Method_, Scalar_, Other> && other)
        : m_model{std::move(other.m_model)}
        , m_method{std::move(other.m_method)}
        , m_timeStep{other.m_timeStep}
        , m_noise{noiseMovedFrom(other, m_model, internal::OneInstance{})}
        , m_noiseRoot{rootFrom(other, m_noise)}
        , m_framed{framedOf(m_model, internal::OneInstance{}, m_timeStep)}
        , m_transition{transitionFrom(other, m_model, internal::OneInstance{})}
        , m_transitionInverse{inverseFrom(other, m_transition)}
    {}

    /** \a step bound to the space \a Space_, which is fixed-size and so has one instance: how a filter
     * given fixedStep(model, dt) makes its model. Implicit, so that a filter's constructor takes
     * the step where its deduction guide names this type.
     */
    template <TimeStep<Scalar_> Time>
    FixedStepModel(UnboundFixedStep<Model_, Method_, Time> const & step)
        : FixedStepModel{
              std::in_place,
              step.model(),
              internal::boundSpace<Space_>(),
              internal::toScalarTime<Scalar_>(step.timeStep()),
              step.method()
          }
    {}

    /** \a step bound as from a copy, but with its model moved (decisions.md [moved-models]). */
    template <TimeStep<Scalar_> Time>
    FixedStepModel(UnboundFixedStep<Model_, Method_, Time> && step)
        // NOLINTBEGIN(bugprone-use-after-move): only the model is moved out of step; its step and method stay
        : FixedStepModel{
              std::in_place,
              std::move(step).model(),
              internal::boundSpace<Space_>(),
              internal::toScalarTime<Scalar_>(step.timeStep()),
              step.method()
          }
    // NOLINTEND(bugprone-use-after-move)
    {}

    /** \returns what the process model's types say about whether it writes every coordinate of
     * \a Space once, as its staticPartition()
     */
    template <typename Space>
    [[nodiscard]] static consteval internal::StaticPartition
    staticPartition()
    {
        return internal::staticPartition<Model_, Space>();
    }

    /** \returns the process model taken over the step */
    [[nodiscard]] Model_ const &
    model() const
    {
        return m_model;
    }

    /** \returns the propagation method */
    [[nodiscard]] Method_ const &
    method() const
    {
        return m_method;
    }

    /** \returns the time step \f$ \Delta t \f$, in the filter's scalar (see \ref Time) */
    [[nodiscard]] Scalar_
    timeStep() const
    {
        return m_timeStep;
    }

    /** \returns the process noise \f$ Q \f$ over the step, over the space's differences: a dense matrix, or a
     * diagonal where the model's noise is given by its variances (NoiseMatrix). Held where the caches name it or
     * its factor (StepCaches::Noise).
     */
    [[nodiscard]] decltype(auto)
    noise() const
        requires HoldsNoise
    {
        if constexpr (TurnsNoise)
        {
            return internal::FramedNoise<NoiseMatrix const &, FramedParts const &>{m_noise, m_framed};
        }
        else
        {
            return (m_noise);
        }
    }

    /** \returns noise() with each part placed as it is given, in whatever frame its mark names. */
    [[nodiscard]] NoiseMatrix const &
    rawNoise() const
        requires HoldsNoise
    {
        return m_noise;
    }

    /** The noise of a model that does not hold it, which is refused. */
    void
    noise() const
        requires(!HoldsNoise)
    {
        static_assert(
            internal::alwaysFalse<Model_>,
            "the model holds no process noise to read: name it, FixedStepModel{model, space, dt, "
            "stepCaches<StepCaches::Noise>}"
        );
    }

    /** \returns the transition \f$ F \f$ over the step, over the space's differences. Held where the
     * transition is fixed and the caches name it or its inverse (StepCaches::Transition).
     */
    [[nodiscard]] MatrixType const &
    transition() const
        requires CachesTransition
    {
        return m_transition;
    }

    /** The transition of a model that does not hold it, which is refused. */
    void
    transition() const
        requires(!CachesTransition)
    {
        static_assert(
            internal::alwaysFalse<Model_>,
            "the model holds no transition to read: name it, FixedStepModel{model, space, dt, "
            "stepCaches<StepCaches::Transition>}, for a model whose transition is fixed (FixesTransition)"
        );
    }

    /** \returns a factor \f$ G \f$ of the noise, \f$ G G^T = Q \f$, computed once (see
     * internal::defaultRoot()): what the square-root forms and the particle filter add the noise
     * through, so a fixed step factorizes it once rather than on every propagation. Held where the
     * caches name it (StepCaches::NoiseRoot). A diagonal \f$ Q \f$'s is the diagonal of its standard deviations.
     */
    [[nodiscard]] decltype(auto)
    noiseRoot() const
        requires HoldsNoiseRoot
    {
        if constexpr (TurnsNoise)
        {
            // A factor of the noise turned at each step's mean is taken there (internal::noiseRootAt()).
            return internal::FramedNoise<NoiseMatrix const &, FramedParts const &, true>{m_noise, m_framed};
        }
        else
        {
            return (m_noiseRoot);
        }
    }

    /** \returns the factor held of the noise with each part placed as it is given. */
    [[nodiscard]] NoiseMatrix const &
    rawNoiseRoot() const
        requires HoldsNoiseRoot
    {
        return m_noiseRoot;
    }

    /** \returns the inverse of the transition, computed once, or nothing if the transition is
     * singular: what the square-root information form propagates through. Held where the model caches
     * the transition and the caches name it (StepCaches::TransitionInverse).
     */
    [[nodiscard]] std::optional<MatrixType> const &
    transitionInverse() const
        requires HoldsTransitionInverse
    {
        return m_transitionInverse;
    }

    /** \returns the state \a x in \a space moved forward by the step, for a model that reads blocks
     * of the state alone. Not normalized. With inputs of the call, Emrys::propagate() over model()
     * and timeStep().
     */
    template <typename Derived>
    [[nodiscard]] typename Moments<Space_, typename Derived::Scalar>::VectorType
    propagate(Space_ const & space, Eigen::MatrixBase<Derived> const & x) const
        requires ReadsOnlyState
    {
        return Emrys::propagate(space, x, m_model, m_timeStep);
    }

    /** \returns whether the model writes every coordinate of \a space once and its matrices fit it */
    [[nodiscard]] bool
    partitions(Space_ const & space) const
    {
        if constexpr (HoldsNoise)
        {
            return m_model.partitions(space) && m_noise.rows() == differenceDimension(space);
        }
        else
        {
            return m_model.partitions(space);
        }
    }

private:

    template <Space, typename, typename, RealScalar, StepCaches>
    friend class FixedStepModel;

    /** \a model taken over the step \a dt in \a space, propagating by \a method: what the other
     * constructors make, with the model and the method moved in or copied once (decisions.md
     * [moved-models])
     */
    template <typename M, typename N>
    FixedStepModel(std::in_place_t, M && model, Space_ const & space, Scalar_ dt, N && method)
        : m_model{std::forward<M>(model)}
        , m_method{std::forward<N>(method)}
        , m_timeStep{dt}
        , m_noise{noiseOf(m_model, space, m_timeStep)}
        , m_noiseRoot{rootOf(m_noise)}
        , m_framed{framedOf(m_model, space, m_timeStep)}
        , m_transition{transitionOf(m_model, space, m_timeStep)}
        , m_transitionInverse{inverseOf(m_transition)}
    {
        internal::assertPartitions(m_model, space);
    }

public:

    /** \a model taken over the step \a dt in \a space, propagating by \a method, with \a noise as its \f$ Q \f$ and
     * \a noiseRoot as its factor where its caches name them, given rather than computed; its other caches are
     * computed. A step() that carries an input makes one over the state with the input appended from a filter's
     * fixed-step model, its \f$ Q \f$ padded with zeros on the input (decisions.md [carried-inputs]). Where the
     * caches name no factor, \a noiseRoot is not read.
     */
    template <typename M, typename N>
    FixedStepModel(
        internal::GivenNoise,
        M && model,
        Space_ const & space,
        Scalar_ dt,
        N && method,
        NoiseMatrix noise,
        NoiseMatrix noiseRoot
    )
        : m_model{std::forward<M>(model)}
        , m_method{std::forward<N>(method)}
        , m_timeStep{dt}
        , m_noise{givenOr<HoldsNoise>(std::move(noise))}
        , m_noiseRoot{givenOr<HoldsNoiseRoot>(std::move(noiseRoot))}
        , m_framed{framedOf(m_model, space, m_timeStep)}
        , m_transition{transitionOf(m_model, space, m_timeStep)}
        , m_transitionInverse{inverseOf(m_transition)}
    {
        internal::assertPartitions(m_model, space);
    }

private:

    /** \returns \a given where the model holds the matrix, \a Holds, or nothing */
    template <bool Holds>
    [[nodiscard]] static auto
    givenOr([[maybe_unused]] NoiseMatrix && given)
    {
        if constexpr (Holds)
        {
            return std::move(given);
        }
        else
        {
            return internal::NoCache{};
        }
    }

    /** \returns the noise of \a model over the step \a dt in \a space, or nothing where the model
     * doesn't hold it
     */
    [[nodiscard]] static auto
    noiseOf([[maybe_unused]] Model_ const & model, [[maybe_unused]] Space_ const & space, [[maybe_unused]] Scalar_ dt)
    {
        if constexpr (HoldsNoise)
        {
            return NoiseMatrix{internal::processNoise<Scalar_>(model, space, dt)};
        }
        else
        {
            return internal::NoCache{};
        }
    }

    /** \returns \a other's noise, or the noise of \a model, the one taken from \a other, computed over
     * \a source's space where \a other holds none, or nothing where this model doesn't hold it
     */
    template <StepCaches Other, typename Source>
    [[nodiscard]] static auto
    noiseFrom(
        [[maybe_unused]] FixedStepModel<Space_, Model_, Method_, Scalar_, Other> const & other,
        [[maybe_unused]] Model_ const & model,
        [[maybe_unused]] Source const & source
    )
    {
        if constexpr (!HoldsNoise)
        {
            return internal::NoCache{};
        }
        else if constexpr (FixedStepModel<Space_, Model_, Method_, Scalar_, Other>::HoldsNoise)
        {
            return NoiseMatrix{other.rawNoise()};
        }
        else
        {
            return noiseOf(model, spaceOf(source), other.timeStep());
        }
    }

    /** \returns \a other's noise, moved out of it, where both hold it, and otherwise as from a copy of
     * \a other; the rest of \a other is left as it was
     */
    template <StepCaches Other, typename Source>
    [[nodiscard]] static auto
    noiseMovedFrom(
        FixedStepModel<Space_, Model_, Method_, Scalar_, Other> & other,
        Model_ const & model,
        Source const & source
    )
    {
        if constexpr (HoldsNoise && FixedStepModel<Space_, Model_, Method_, Scalar_, Other>::HoldsNoise)
        {
            return NoiseMatrix{std::move(other.m_noise)};
        }
        else
        {
            return noiseFrom(std::as_const(other), model, source);
        }
    }

    /** \returns the model's transition matrix over the step \a dt in \a space, or nothing where the
     * model doesn't cache one
     */
    [[nodiscard]] static auto
    transitionOf(
        [[maybe_unused]] Model_ const & model,
        [[maybe_unused]] Space_ const & space,
        [[maybe_unused]] Scalar_ dt
    )
    {
        if constexpr (CachesTransition)
        {
            auto const call = internal::modelWith(std::cref(model));
            auto const resolved = internal::resolveProcess(call, space);
            return MatrixType{resolved.template transition<Scalar_>(dt)};
        }
        else
        {
            return internal::NoTransition{};
        }
    }

    /** \returns a factor of \a noise, or nothing where the model doesn't hold one */
    [[nodiscard]] static auto
    rootOf([[maybe_unused]] auto const & noise)
    {
        if constexpr (HoldsNoiseRoot)
        {
            return NoiseMatrix{internal::defaultRoot(noise)};
        }
        else
        {
            return internal::NoCache{};
        }
    }

    /** \returns the parts of the noise of \a model over the step \a dt that are placed in the other frame than their
     * group's, over \a source's space (internal::framedNoiseParts()), or nothing where the model turns no noise or
     * holds none
     */
    template <typename Source>
    [[nodiscard]] static auto
    framedOf([[maybe_unused]] Model_ const & model, [[maybe_unused]] Source const & source, [[maybe_unused]] Scalar_ dt)
    {
        if constexpr (TurnsNoise && HoldsNoise)
        {
            return internal::framedNoiseParts<Scalar_>(model, spaceOf(source), dt);
        }
        else
        {
            return internal::NoCache{};
        }
    }

    /** \returns \a other's factor of the noise, or one of \a noise where it holds none, or nothing
     * where this model doesn't hold one
     */
    template <StepCaches Other>
    [[nodiscard]] static auto
    rootFrom([[maybe_unused]] FixedStepModel<Space_, Model_, Method_, Scalar_, Other> const & other, auto const & noise)
    {
        if constexpr (HoldsNoiseRoot && FixedStepModel<Space_, Model_, Method_, Scalar_, Other>::HoldsNoiseRoot)
        {
            return NoiseMatrix{other.rawNoiseRoot()};
        }
        else
        {
            return rootOf(noise);
        }
    }

    /** \returns \a other's transition, or the transition of \a model, the one taken from \a other,
     * computed over \a source's space where \a other caches none, or nothing where this model doesn't
     * cache one
     */
    template <StepCaches Other, typename Source>
    [[nodiscard]] static auto
    transitionFrom(
        [[maybe_unused]] FixedStepModel<Space_, Model_, Method_, Scalar_, Other> const & other,
        [[maybe_unused]] Model_ const & model,
        [[maybe_unused]] Source const & source
    )
    {
        if constexpr (!CachesTransition)
        {
            return internal::NoTransition{};
        }
        else if constexpr (FixedStepModel<Space_, Model_, Method_, Scalar_, Other>::CachesTransition)
        {
            return MatrixType{other.transition()};
        }
        else
        {
            return transitionOf(model, spaceOf(source), other.timeStep());
        }
    }

    /** \returns \a other's inverse of the transition, or the inverse of \a transition where it holds
     * none, or nothing where this model doesn't hold one
     */
    template <StepCaches Other>
    [[nodiscard]] static auto
    inverseFrom(
        [[maybe_unused]] FixedStepModel<Space_, Model_, Method_, Scalar_, Other> const & other,
        auto const & transition
    )
    {
        if constexpr (HoldsTransitionInverse
                      && FixedStepModel<Space_, Model_, Method_, Scalar_, Other>::HoldsTransitionInverse)
        {
            return std::optional<MatrixType>{other.transitionInverse()};
        }
        else
        {
            return inverseOf(transition);
        }
    }

    /** \returns \a space, the space a missing cache is computed over */
    [[nodiscard]] static Space_ const &
    spaceOf(Space_ const & space)
    {
        // NOLINTNEXTLINE(bugprone-return-const-ref-from-parameter): the identity; callers hold the space
        return space;
    }

    /** \returns the space's one instance, which a conversion with no space computes a missing cache over */
    template <typename Source>
        requires std::is_same_v<Source, internal::OneInstance>
    [[nodiscard]] static Space_
    spaceOf(Source)
    {
        static_assert(
            FixedSizeSpace<Space_> && std::default_initializable<Space_>,
            "a FixedStepModel over a space sized at run time has no space to compute a cache it lacks over: "
            "name the caches the filter reads, FixedStepModel{model, space, dt, stepCaches<...>}"
        );
        return Space_{};
    }

    /** \returns the inverse of \a transition, or nothing where it is singular or not held */
    [[nodiscard]] static auto
    inverseOf([[maybe_unused]] auto const & transition)
    {
        if constexpr (HoldsTransitionInverse)
        {
            auto const lu = Eigen::FullPivLU<MatrixType>{transition};
            return lu.isInvertible() ? std::optional<MatrixType>{internal::inverseFrom<MatrixType>(lu)} : std::nullopt;
        }
        else
        {
            return internal::NoTransition{};
        }
    }

    Model_ m_model;                                   ///< the process model taken over the step
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Method_ m_method;  ///< the propagation method
    Scalar_ m_timeStep;                               ///< \f$ \Delta t \f$, as a scalar

    /** \f$ Q \f$, where the caches name it or its factor */
    EMRYS_FILTER_NO_UNIQUE_ADDRESS std::conditional_t<HoldsNoise, NoiseMatrix, internal::NoCache> m_noise;

    /** \f$ G \f$ with \f$ G G^T = Q \f$, where the caches name it */
    EMRYS_FILTER_NO_UNIQUE_ADDRESS std::conditional_t<HoldsNoiseRoot, NoiseMatrix, internal::NoCache> m_noiseRoot;

    /** The parts of \f$ Q \f$ placed in the other frame than their group's, where the model turns its noise */
    EMRYS_FILTER_NO_UNIQUE_ADDRESS FramedParts m_framed;

    /** \f$ F \f$, where the model caches it */
    EMRYS_FILTER_NO_UNIQUE_ADDRESS std::conditional_t<CachesTransition, MatrixType, internal::NoTransition>
        m_transition;

    /** \f$ F^{-1} \f$, or nothing where \f$ F \f$ is singular, where the model caches the transition and
     * the caches name its inverse
     */
    EMRYS_FILTER_NO_UNIQUE_ADDRESS
    std::conditional_t<HoldsTransitionInverse, std::optional<MatrixType>, internal::NoTransition>
        m_transitionInverse;
};

/// \cond DEDUCTION_GUIDES
template <typename Model, typename Space, typename Time>
FixedStepModel(Model, Space, Time) -> FixedStepModel<Space, Model, methods::Linearized, double>;

template <typename Model, typename Space, typename Time, typename Method>
FixedStepModel(Model, Space, Time, Method) -> FixedStepModel<Space, Model, Method, double>;

template <typename Model, typename Space, typename Time, StepCaches Caches_>
FixedStepModel(Model, Space, Time, StepCachesTag<Caches_>)
    -> FixedStepModel<Space, Model, methods::Linearized, double, Caches_>;

template <typename Model, typename Space, typename Time, typename Method, StepCaches Caches_>
FixedStepModel(Model, Space, Time, Method, StepCachesTag<Caches_>)
    -> FixedStepModel<Space, Model, Method, double, Caches_>;

/// \endcond

/** \ingroup Combinators
 * \returns \a model taken over the step \a dt, propagating by \a method: the UnboundFixedStep
 * that a filter binds to its state's space, <tt>KalmanFilter{fixedStep(model, dt), initial}</tt>,
 * as the FixedStepModel over that space and the state's scalar.
 */
template <ProcessModel Model, typename Time, typename Method = methods::Linearized>
    requires TimeStep<Time, double>
[[nodiscard]] UnboundFixedStep<Model, Method, Time>
fixedStep(Model model, Time dt, Method method = {})
{
    return UnboundFixedStep<Model, Method, Time>{std::move(model), std::move(dt), std::move(method)};
}

namespace internal
{

/** The caches of a FixedStepModel that the fixed-step propagations of the state \a Params read
 * (decisions.md [fixed-step-models]): \f$ Q \f$ and \f$ F \f$, as the covariance and information forms
 * read. FormSteps.h names the square-root forms', beside the propagations that read them, and a filter
 * whose own steps read others, as the particle filter's do, names them itself.
 */
template <typename Params>
inline constexpr StepCaches stepCachesRead = propagationStepCaches;

/** \returns the caches of a FixedStepModel that a filter over the state \a Params reads: those its
 * components' propagations read (stepCachesRead), for a hybrid or a mixture, whose components are
 * each propagated, and otherwise those of \a Params itself
 */
template <typename Params>
[[nodiscard]] consteval StepCaches
stepCachesFor()
{
    if constexpr (requires { typename Params::ComponentType; })
    {
        return stepCachesRead<typename Params::ComponentType>;
    }
    else
    {
        return stepCachesRead<Params>;
    }
}

/** The process model a filter over \a Space and \a Scalar, whose form reads the caches \a Needs,
 * keeps of \a Model: \a Model itself.
 */
template <typename Model, typename Space, typename Scalar, StepCaches Needs = propagationStepCaches>
struct BoundStepOf
{
    using type = Model;  ///< the model
};

/** An UnboundFixedStep's is the FixedStepModel over \a Space and \a Scalar with the caches \a Needs. */
template <typename Model_, typename Method_, typename Time_, typename Space, typename Scalar, StepCaches Needs>
struct BoundStepOf<UnboundFixedStep<Model_, Method_, Time_>, Space, Scalar, Needs>
{
    using type = FixedStepModel<Space, Model_, Method_, Scalar, Needs>;  ///< the model
};

/** A FixedStepModel's is itself with the caches \a Needs added to its own, which it converts to. */
template <
    typename Space_,
    typename Model_,
    typename Method_,
    typename Scalar_,
    StepCaches Caches_,
    typename Space,
    typename Scalar,
    StepCaches Needs>
struct BoundStepOf<FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>, Space, Scalar, Needs>
{
    using type = FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_ | Needs>;  ///< the model
};

/** The process model a filter over \a Space and \a Scalar, whose form reads the caches \a Needs,
 * keeps of \a Model, which its deduction guides name: a FixedStepModel with those caches for
 * fixedStep()'s result or for a FixedStepModel, and otherwise \a Model.
 */
template <typename Model, typename Space, typename Scalar, StepCaches Needs = propagationStepCaches>
using BoundStep = typename BoundStepOf<Model, Space, Scalar, Needs>::type;

/** An UnboundFixedStep's method is its own. */
template <typename Model_, typename Method_, typename Time_>
struct DefaultMethodOf<UnboundFixedStep<Model_, Method_, Time_>>
{
    using type = Method_;  ///< the method
};

}  // namespace internal

namespace internal
{

/** \returns \a prior moved forward by \a model's cached transition \f$ F \f$, with its noise
 * \f$ Q \f$ added, and the cross-covariance \f$ P F^T \f$: the body of propagateJoint() for a
 * FixedStepModel that caches its transition, given no inputs. propagate(), which keeps no
 * cross-covariance, is propagateInPlaceByTransition().
 */
template <
    UncertainInput Prior,
    typename Space_,
    typename Model_,
    typename Method_,
    typename Scalar_,
    StepCaches Caches_>
    requires FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>::CachesTransition
[[nodiscard]] OutputWithCross<Space_, Space_, JacobianForm, Scalar_>
propagateByTransition(Prior const & prior, FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_> const & model)
{
    using MatrixType = typename FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>::MatrixType;
    auto const & space = prior.space();
    auto const & f = model.transition();
    typename Moments<Space_, Scalar_>::VectorType mean{model.propagate(space, prior.mean())};
    normalizeValues(space, mean);
    // Only the stored lower triangle is guaranteed, so it is mirrored before the product.
    MatrixType cross = multiply(symmetricFromLower<MatrixType>(covarianceLowerOf(prior)), f.transpose());
    MatrixType explained = multiply(f, cross);
    internal::symmetrize(explained);
    Eigen::Index const n = explained.rows();
    // The process noise is one more input the transition does not explain, at the step's mean.
    MatrixType noise{noiseAt(model.noise(), mean)};
    return OutputWithCross<Space_, Space_, JacobianForm, Scalar_>{
        space,
        std::move(mean),
        MatrixType{f},
        std::move(cross),
        std::move(explained),
        std::move(noise),
        MatrixType::Zero(n, n)
    };
}

/** Moves \a state forward by \a model's cached transition \f$ F \f$ where it is: the propagated
 * mean, and \f$ P' = F P F^T + Q \f$ formed as propagateInPlaceByJacobianWithNoise() forms it, with
 * the covariance's lower triangle mirrored first (decisions.md [borrowed-intermediates]). It keeps
 * no cross-covariance and copies neither the transition nor the noise, so it differs from
 * propagateByTransition()'s output by rounding. The body of propagate() for a FixedStepModel that
 * caches its transition, given no inputs.
 */
template <typename Space_, typename Model_, typename Method_, typename Scalar_, StepCaches Caches_>
    requires FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>::CachesTransition
void
propagateInPlaceByTransition(
    GaussianParams<Space_, Scalar_> & state,
    FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_> const & model
)
{
    using MatrixType = typename FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>::MatrixType;
    auto const & space = state.space();
    auto const & f = model.transition();
    auto & moments = GaussianAccess::moments(state);
    moments.mean() = model.propagate(space, moments.mean());
    normalizeValues(space, moments.mean());
    // Only the stored lower triangle is guaranteed, so it is mirrored before the product.
    MatrixType & cov = moments.covarianceLower();
    cov.template triangularView<Eigen::StrictlyUpper>() = cov.transpose();
    auto propagated = internal::uninitialized<MatrixType>();
    propagated.noalias() = multiply(f, cov);
    cov.noalias() = multiply(propagated, f.transpose());
    cov += noiseAt(model.noise(), moments.mean());
}

}  // namespace internal

/** \ingroup Models
 * \returns \a prior moved forward by \a model's step, by its method, with its process noise
 * added, as propagate(method, prior, model, dt, args...) would.
 *
 * Under a cached transition (FixedStepModel::CachesTransition) and with no arguments, the mean is
 * the propagated mean and the covariance \f$ F P F^T + Q \f$, with no transform, returned
 * symmetric (internal::propagateInPlaceByTransition(), then its lower triangle mirrored). Otherwise it goes
 * as propagate() goes, with the cached \f$ Q \f$: by the function's Jacobian at the mean where it
 * returns one and no input is uncertain, and through the transform where an uncertain input needs
 * its own Jacobian.
 *
 * \sa FixedStepModel, \ref Models
 */
template <
    UncertainInput Prior,
    typename Space_,
    typename Model_,
    typename Method_,
    typename Scalar_,
    StepCaches Caches_,
    typename... Args>
[[nodiscard]] GaussianParams<typename Prior::SpaceType, typename Prior::Scalar>
propagate(
    Prior const & prior,
    FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_> const & model,
    Args const &... args
)
{
    static_assert(std::is_same_v<typename Prior::SpaceType, Space_>, "the model must be over the prior's space");
    static_assert(std::is_same_v<typename Prior::Scalar, Scalar_>, "the model's scalar must be the prior's");
    constexpr StepCaches read = Caches_ | internal::propagationStepCaches;
    if constexpr (read != Caches_)
    {
        // The model lacks Q or F, which this propagation reads: they are computed for this call.
        return Emrys::propagate(
            prior,
            FixedStepModel<Space_, Model_, Method_, Scalar_, read>{model, prior.space()},
            args...
        );
    }
    else
    {
        using Model = FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>;
        [[maybe_unused]] auto const & space = prior.space();
        internal::assertPartitions(model, space);
        if constexpr (Model::CachesTransition && sizeof...(Args) == 0)
        {
            auto result = internal::gaussianOf(prior);
            internal::propagateInPlaceByTransition(result, model);
            // What is returned is symmetric: the upper triangle is the lower's, which a filter that
            // propagates in place leaves for its next step to mirror.
            auto & cov = internal::GaussianAccess::moments(result).covarianceLower();
            cov.template triangularView<Eigen::StrictlyUpper>() = cov.transpose();
            return result;
        }
        else
        {
            return internal::withReference(
                [&](auto const & reference, auto const &... inputs) {
                    auto const call = internal::modelWith(std::cref(model.model()), inputs...);
                    auto const resolved = internal::resolveProcess(call, space);
                    return internal::propagateResolved(
                        model.method(),
                        prior,
                        resolved,
                        model.timeStep(),
                        internal::processNoiseOr<typename Moments<Space_, Scalar_>::MatrixType>(
                            model.noise(),
                            inputs...
                        ),
                        reference
                    );
                },
                args...
            );
        }
    }
}

/** \ingroup Models
 * \returns propagate(prior, model, args...) as a PropagatedJoint, as
 * propagateJoint(method, prior, model, dt, args...) gives one. Under a cached transition and with
 * no arguments, \f$ C_k = P F^T \f$, which the propagation computes on the way to \f$ F P F^T \f$.
 *
 * \sa FixedStepModel, PropagatedJoint, \ref Models
 */
template <
    UncertainInput Prior,
    typename Space_,
    typename Model_,
    typename Method_,
    typename Scalar_,
    StepCaches Caches_,
    typename... Args>
[[nodiscard]] PropagatedJoint<typename Prior::SpaceType, typename Prior::Scalar>
propagateJoint(
    Prior const & prior,
    FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_> const & model,
    Args const &... args
)
{
    static_assert(std::is_same_v<typename Prior::SpaceType, Space_>, "the model must be over the prior's space");
    static_assert(std::is_same_v<typename Prior::Scalar, Scalar_>, "the model's scalar must be the prior's");
    constexpr StepCaches read = Caches_ | internal::propagationStepCaches;
    if constexpr (read != Caches_)
    {
        // The model lacks Q or F, which this propagation reads: they are computed for this call.
        return Emrys::propagateJoint(
            prior,
            FixedStepModel<Space_, Model_, Method_, Scalar_, read>{model, prior.space()},
            args...
        );
    }
    else
    {
        using Model = FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>;
        [[maybe_unused]] auto const & space = prior.space();
        internal::assertPartitions(model, space);
        if constexpr (Model::CachesTransition && sizeof...(Args) == 0)
        {
            return internal::jointOf(prior, internal::propagateByTransition(prior, model));
        }
        else
        {
            return internal::withReference(
                [&](auto const & reference, auto const &... inputs) {
                    auto const call = internal::modelWith(std::cref(model.model()), inputs...);
                    auto const resolved = internal::resolveProcess(call, space);
                    return internal::propagateJointWithNoise(
                        model.method(),
                        prior,
                        resolved,
                        model.timeStep(),
                        internal::processNoiseOr<typename Moments<Space_, Scalar_>::MatrixType>(
                            model.noise(),
                            inputs...
                        ),
                        reference
                    );
                },
                args...
            );
        }
    }
}

namespace internal
{

/** \returns \a step bound to \a prior's space and scalar: the FixedStepModel over them, holding the
 * caches a propagation reads
 */
template <typename Prior, typename Model_, typename Method_, typename Time_>
[[nodiscard]] FixedStepModel<typename Prior::SpaceType, Model_, Method_, typename Prior::Scalar, propagationStepCaches>
boundToPrior(Prior const & prior, UnboundFixedStep<Model_, Method_, Time_> const & step)
{
    return FixedStepModel<typename Prior::SpaceType, Model_, Method_, typename Prior::Scalar, propagationStepCaches>{
        step.model(),
        prior.space(),
        step.timeStep(),
        step.method()
    };
}

}  // namespace internal

/** \ingroup Models
 * \returns propagate(prior, model, args...) over the FixedStepModel that \a step, fixedStep()'s
 * result, makes over \a prior's space and scalar, as a filter given it binds it:
 * <tt>propagate(prior, fixedStep(model, dt))</tt>. The model is made on every call, so its
 * \f$ Q \f$ is computed each time; to propagate over the step again and again, keep a FixedStepModel
 * or give the step to a filter.
 *
 * \sa fixedStep(), FixedStepModel, \ref Models
 */
template <UncertainInput Prior, typename Model_, typename Method_, typename Time_, typename... Args>
[[nodiscard]] GaussianParams<typename Prior::SpaceType, typename Prior::Scalar>
propagate(Prior const & prior, UnboundFixedStep<Model_, Method_, Time_> const & step, Args const &... args)
{
    return Emrys::propagate(prior, internal::boundToPrior(prior, step), args...);
}

/** \ingroup Models
 * \returns propagateJoint(prior, model, args...) over the FixedStepModel that \a step, fixedStep()'s
 * result, makes over \a prior's space and scalar, as propagate(prior, step, args...) binds it.
 *
 * \sa fixedStep(), FixedStepModel, PropagatedJoint, \ref Models
 */
template <UncertainInput Prior, typename Model_, typename Method_, typename Time_, typename... Args>
[[nodiscard]] PropagatedJoint<typename Prior::SpaceType, typename Prior::Scalar>
propagateJoint(Prior const & prior, UnboundFixedStep<Model_, Method_, Time_> const & step, Args const &... args)
{
    return Emrys::propagateJoint(prior, internal::boundToPrior(prior, step), args...);
}

namespace internal
{

/** propagate() of \a state into itself: where it is when the model's function gives the Jacobian of
 * its step (see propagateInPlaceByJacobian()), and otherwise by assignment.
 */
template <typename Method, typename Space, typename Scalar, ProcessModel Model, typename... Args>
void
propagateInPlace(
    Method const & method,
    GaussianParams<Space, Scalar> & state,
    Model const & model,
    Scalar dt,
    Args const &... args
)
{
    withReference(
        [&](auto const & reference, auto const &... inputs) {
            auto const call = modelWith(std::cref(model), inputs...);
            auto const resolved = resolveProcess(call, state.space());
            using R = std::remove_cvref_t<decltype(resolved)>;
            if constexpr (!isLinearizedAbout<std::remove_cvref_t<decltype(reference)>>
                          && propagatesByJacobian<Method, R>)
            {
                assertPartitions(model, state.space());
                propagateInPlaceByJacobian(state, resolved, dt);
            }
            else
            {
                state = Emrys::propagate(method, state, model, dt, args...);
            }
        },
        args...
    );
}

/** propagate() of \a state into itself over \a model's fixed step: where it is when the transition is
 * cached (propagateInPlaceByTransition()) or the model's function gives the Jacobian of its step, and
 * otherwise through the copy propagate() returns
 */
template <
    typename Space,
    typename Scalar,
    typename Space_,
    typename Model_,
    typename Method_,
    typename Scalar_,
    StepCaches Caches_,
    typename... Args>
void
propagateInPlace(
    GaussianParams<Space, Scalar> & state,
    FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_> const & model,
    Args const &... args
)
{
    using Model = FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>;
    static_assert(std::is_same_v<Space, Space_>);
    static_assert(std::is_same_v<Scalar, Scalar_>);
    if constexpr (Model::FixesTransition && sizeof...(Args) == 0)
    {
        static_assert(
            Model::CachesTransition,
            "a filter's fixed-step model keeps its transition, which its step fixes: give the filter "
            "fixedStep(model, dt), or name its model with StepCaches::Noise | StepCaches::Transition"
        );
        if constexpr (Model::CachesTransition)
        {
            assertPartitions(model, state.space());
            propagateInPlaceByTransition(state, model);
        }
    }
    else
    {
        withReference(
            [&](auto const & reference, auto const &... inputs) {
                auto const call = modelWith(std::cref(model.model()), inputs...);
                auto const resolved = resolveProcess(call, state.space());
                using R = std::remove_cvref_t<decltype(resolved)>;
                if constexpr (!isLinearizedAbout<std::remove_cvref_t<decltype(reference)>>
                              && propagatesByJacobian<Method_, R>)
                {
                    assertPartitions(model, state.space());
                    propagateInPlaceByJacobianWithNoise(
                        state,
                        resolved,
                        model.timeStep(),
                        [&](auto & cov, auto const & next) {
                            cov += internal::noiseAt(
                                internal::processNoiseOr<typename Moments<Space_, Scalar_>::MatrixType>(
                                    model.noise(),
                                    inputs...
                                ),
                                next
                            );
                        }
                    );
                }
                else
                {
                    state = Emrys::propagate(state, model, args...);
                }
            },
            args...
        );
    }
}

/** Whether propagateInPlace(state, model, inputs...) of several %Gaussians in \a Space over the fixed
 * step of \a Model, a FixedStepModel, can be staged as propagateEachByJacobian() stages it: its
 * transition not fixed with no inputs, which calls no function, and its method and inner model as
 * stagesPropagation says (decisions.md [batched-functions]).
 */
template <typename Space, typename Model, typename... Inputs>
inline constexpr bool stagesFixedStepPropagation = [] {
    if constexpr (Model::FixesTransition && sizeof...(Inputs) == 0)
    {
        return false;
    }
    else
    {
        return stagesPropagation<typename Model::MethodType, Space, typename Model::ModelType, Inputs...>;
    }
}();

/** propagateInPlace(state, model, inputs...) of \a count %Gaussians in \a space over the fixed step of
 * \a model, staged where stagesFixedStepPropagation says so (propagateEachStaged()), with the model's
 * cached \f$ Q \f$: \a stateAt, \a forEachState, \a policy, and \a scratch as it takes them.
 */
template <
    typename P,
    typename Space,
    typename Space_,
    typename Model_,
    typename Method_,
    typename Scalar_,
    StepCaches Caches_,
    typename StateAt,
    typename ForEachState,
    typename Scratch,
    typename... Inputs>
    requires stagesFixedStepPropagation<Space, FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>, Inputs...>
void
propagateEachInPlace(
    P && policy,
    Space const & space,
    FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_> const & model,
    Eigen::Index count,
    StateAt const & stateAt,
    ForEachState const & forEachState,
    Scratch & scratch,
    Inputs const &... inputs
)
{
    assertPartitions(model, space);
    auto const call = modelWith(std::cref(model.model()), inputs...);
    auto const resolved = resolveProcess(call, space);
    propagateEachStaged(
        std::forward<P>(policy),
        model.method(),
        space,
        resolved,
        model.timeStep(),
        count,
        stateAt,
        forEachState,
        scratch,
        model.noise()
    );
}

}  // namespace internal

}  // namespace Emrys
