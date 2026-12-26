#pragma once

/** \file
 * Tag paths and the index utilities (decisions.md [tag-addressing], [index-names]): TagPath and TagPaths, and path,
 * a path as a value, whose subscript selects repetitions of a repeated block (SelectedPath); on() and onEach(), which
 * place a factor or a matrix by path in a space not yet known [product-factors], or name a path differently; idx()
 * and diffIdx(), which turn a path into Eigen indices from a space's run-time sizes or as compile-time constants;
 * block() and diffBlock(), the block an Eigen vector or matrix has for a path; and zeros(), the vector a function
 * fills block by block. The internal namespace finds a tag in a space and resolves a path through composites and
 * repeated blocks. Selection.h gives idx() and block() a sequence or a list of repetitions. Read Subspace.h next.
 */

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/ScaledIdentity.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

namespace internal
{

/** A library space type itself rather than a tag derived from one, which a path can't name. */
template <typename T>
inline constexpr bool IsUntagged = false;
/// \cond INTERNAL_SPECIALIZATIONS
template <int Dimension, int MaxDimension>
inline constexpr bool IsUntagged<Linear<Dimension, MaxDimension>>{true};

template <PeriodicInterval Interval, int Dimension, int MaxDimension>
inline constexpr bool IsUntagged<Periodic<Interval, Dimension, MaxDimension>>{true};

template <typename... Blocks>
inline constexpr bool IsUntagged<Composite<Blocks...>>{true};

template <typename Block, int MaxCount>
inline constexpr bool IsUntagged<Repeated<Block, MaxCount>>{true};
/// \endcond

/** Number of times \a Tag appears in \a Space, not looking inside repeated blocks. */
template <typename Tag, typename Space>
consteval int
countTag();

/** countTag() summed over \a Blocks, the blocks of a Composite. */
template <typename Tag, typename... Blocks>
consteval int
countTagIn(std::tuple<Blocks...> *)
{
    return (countTag<Tag, Blocks>() + ... + 0);
}

template <typename Tag, typename Space>
consteval int
countTag()
{
    if constexpr (std::is_same_v<Tag, Space>)
    {
        return 1;
    }
    else if constexpr (IsComposite<Space>)
    {
        return countTagIn<Tag>(static_cast<CompositeBlocks<Space> *>(nullptr));
    }
    else
    {
        return 0;
    }
}

/** Where a tag sits in a space, as far as is known at compile time. */
struct TagLocation
{
    int offset = -1;            ///< offset, counting fixed sizes only
    bool staticOffset = false;  ///< no resizable block precedes the tag, so \c offset is exact
    bool tail = false;          ///< the tag's block ends the space
};

/** \a S, or its difference space if \a Difference: the space whose sizes an operand of values or
 * of differences takes.
 */
template <bool Difference, typename S>
struct SizedAsOf
{
    /** The space itself, for an operand of values. */
    using type = S;
};

/** The difference space of \a S, for an operand of differences. */
template <typename S>
struct SizedAsOf<true, S>
{
    /** The difference space. */
    using type = typename DifferenceSpaceOf<S>::type;
};

/** SizedAsOf, as a type. */
template <bool Difference, typename S>
using SizedAs = typename SizedAsOf<Difference, S>::type;

template <bool Difference, typename Tag, typename Space>
consteval TagLocation
locateTag();

/** locateTag() over \a Blocks, the blocks of a Composite, adding up the sizes before the match. */
template <bool Difference, typename Tag, typename... Blocks>
consteval TagLocation
locateTagIn(std::tuple<Blocks...> *)
{
    constexpr std::size_t count = sizeof...(Blocks);
    constexpr auto counts = std::array<int, count>{countTag<Tag, Blocks>()...};
    constexpr auto inner = std::array<TagLocation, count>{locateTag<Difference, Tag, Blocks>()...};
    constexpr auto sizes = std::array<int, count>{SizedAs<Difference, Blocks>::FixedValueDimension...};
    constexpr auto fixed = std::array<bool, count>{(Blocks::ValueDimensionStep == 0)...};
    int offset = 0;
    bool staticOffset = true;
    for (std::size_t i = 0; i < count; ++i)
    {
        if (counts[i] > 0)
        {
            return {offset + inner[i].offset, staticOffset && inner[i].staticOffset, inner[i].tail && i + 1 == count};
        }
        offset += sizes[i];
        staticOffset = staticOffset && fixed[i];
    }
    return {};
}

/** Location of the first \a Tag within \a Space, counting value coordinates, or difference
 * coordinates if \a Difference; only consulted when countTag() finds it.
 */
template <bool Difference, typename Tag, typename Space>
consteval TagLocation
locateTag()
{
    if constexpr (std::is_same_v<Tag, Space>)
    {
        return {0, true, true};
    }
    else if constexpr (IsComposite<Space>)
    {
        return locateTagIn<Difference, Tag>(static_cast<CompositeBlocks<Space> *>(nullptr));
    }
    else
    {
        return {};
    }
}

/** Where a path of tags resolves to, as far as is known at compile time. */
struct ResolvedIndex
{
    int offset = 0;            ///< first coordinate, if \c staticOffset
    int size = 0;              ///< fixed size of the resolved block (0 if resizable)
    bool resizable = false;    ///< the resolved block is resizable
    int stride = 0;            ///< nonzero: one coordinate of every repetition of a repeated block
    bool staticOffset = true;  ///< no resizable block precedes it
    bool tail = true;          ///< it ends the space
};

/** resolveTags() counting value coordinates, or difference coordinates if \a Difference. */
template <bool Difference, typename Space, typename Tag, typename... Rest>
consteval ResolvedIndex
resolveTagsIn()
{
    static_assert(!IsUntagged<Tag>, "a path names blocks by tag; derive one, such as struct Heading : RadiansPi<> {}");
    static_assert(countTag<Tag, Space>() > 0, "the space does not contain this tag");
    static_assert(countTag<Tag, Space>() < 2, "the tag appears more than once; qualify it with an enclosing tag");
    using Sized = SizedAs<Difference, Tag>;
    constexpr TagLocation location = locateTag<Difference, Tag, Space>();
    if constexpr (sizeof...(Rest) == 0)
    {
        return {
            location.offset,
            Sized::FixedValueDimension,
            Tag::ValueDimensionStep != 0,
            0,
            location.staticOffset,
            location.tail
        };
    }
    else if constexpr (IsRepeated<Tag>)
    {
        constexpr ResolvedIndex inner = resolveTagsIn<Difference, RepeatedBlock<Tag>, Rest...>();
        static_assert(inner.size == 1, "a path through a repeated block must end at a single coordinate");
        return {
            location.offset + inner.offset,
            1,
            false,
            Sized::ValueDimensionStep,
            location.staticOffset,
            location.tail
        };
    }
    else
    {
        constexpr ResolvedIndex inner = resolveTagsIn<Difference, Tag, Rest...>();
        return {
            location.offset + inner.offset,
            inner.size,
            inner.resizable,
            inner.stride,
            location.staticOffset && inner.staticOffset,
            location.tail && inner.tail
        };
    }
}

/** Where the path \a Tag, \a Rest resolves to within \a Space, counting value coordinates. */
template <typename Space, typename Tag, typename... Rest>
consteval ResolvedIndex
resolveTags()
{
    return resolveTagsIn<false, Space, Tag, Rest...>();
}

/** \returns the Eigen index that the compile-time resolution \a R denotes: a single index, a
 * fixed \c seqN, or a \c seq to \c last for a resizable or repeated tail block; see idx().
 */
template <ResolvedIndex R>
constexpr auto
makeIndex()
{
    static_assert(R.staticOffset, "this path's offset depends on the size of a resizable block; use idx(space)");
    if constexpr (R.stride != 0)
    {
        static_assert(R.tail, "this repeated block is not at the end of the space; use idx(space)");
        return Eigen::seq(Eigen::fix<R.offset>, Eigen::placeholders::last, Eigen::fix<R.stride>);
    }
    else if constexpr (R.resizable)
    {
        static_assert(R.tail, "this resizable block is not at the end of the space; use idx(space)");
        return Eigen::seq(Eigen::fix<R.offset>, Eigen::placeholders::last);
    }
    else if constexpr (R.size == 1)
    {
        return Eigen::Index{R.offset};
    }
    else
    {
        return Eigen::seqN(Eigen::fix<R.offset>, Eigen::fix<R.size>);
    }
}

/** \returns the offset of the unique block of type \a Tag within \a space, counting value
 * coordinates, or difference coordinates if \a Difference, and a pointer to that block (const
 * if \a Space is).
 */
template <typename Tag, bool Difference = false, typename Space>
[[nodiscard]] auto
locate(Space & space)
{
    using Plain = std::remove_const_t<Space>;
    using TagPointer = std::conditional_t<std::is_const_v<Space>, Tag const *, Tag *>;
    if constexpr (std::is_same_v<Tag, Plain>)
    {
        return std::pair<Eigen::Index, TagPointer>{0, &space};
    }
    else
    {
        static_assert(
            !IsUntagged<Tag>,
            "a path names blocks by tag; derive one, such as struct Heading : RadiansPi<> {}"
        );
        static_assert(countTag<Tag, Plain>() > 0, "the space does not contain this tag");
        static_assert(countTag<Tag, Plain>() < 2, "the tag appears more than once; qualify it with an enclosing tag");
        auto found = std::pair<Eigen::Index, TagPointer>{0, nullptr};
        Eigen::Index offset = 0;
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (
                [&] {
                    using Block = std::tuple_element_t<I, CompositeBlocks<Plain>>;
                    auto & block = space.template block<I>();
                    if constexpr (countTag<Tag, Block>() > 0)
                    {
                        auto const inner = locate<Tag, Difference>(block);
                        found = {offset + inner.first, inner.second};
                    }
                    offset += rowsOf<Difference>(block);
                }(),
                ...
            );
        }(std::make_index_sequence<std::tuple_size_v<CompositeBlocks<Plain>>>{});
        return found;
    }
}

/** locate() along a path of tags, none of them inside a repeated block. */
template <bool Difference, typename Tag, typename... Rest, typename Space>
[[nodiscard]] auto
locatePathIn(Space & space)
{
    auto const [offset, tag] = locate<Tag, Difference>(space);
    if constexpr (sizeof...(Rest) == 0)
    {
        return std::pair{offset, tag};
    }
    else
    {
        static_assert(!IsRepeated<Tag>, "this path continues inside a repeated block");
        auto const [innerOffset, inner] = locatePathIn<Difference, Rest...>(*tag);
        return std::pair{offset + innerOffset, inner};
    }
}

/** locatePathIn() counting value coordinates. */
template <typename Tag, typename... Rest, typename Space>
[[nodiscard]] auto
locatePath(Space & space)
{
    return locatePathIn<false, Tag, Rest...>(space);
}

/** \returns \a index shifted by \a offset, keeping any compile-time size and increment. */
template <typename Index>
[[nodiscard]] auto
shiftIndex(Index const & index, Eigen::Index offset)
{
    if constexpr (std::is_integral_v<Index>)
    {
        return Eigen::Index{index + offset};
    }
    else
    {
        return Eigen::seqN(index.first() + offset, index.sizeObject(), index.incrObject());
    }
}

/** A column of resolved indices with compile-time size \a Size and bound \a MaxSize. */
template <int Size, int MaxSize>
using IndexVector = Eigen::Matrix<Eigen::Index, Size, 1, Eigen::ColMajor, MaxSize, 1>;

/** The index of one repetition of a repeated block: an integer other than \c bool. */
template <typename T>
concept RepetitionIndex = std::integral<std::remove_cvref_t<T>> && !std::same_as<std::remove_cvref_t<T>, bool>;

/** An Eigen vector, array, or vector expression of repetition indices. */
template <typename T>
concept EigenRepetitionList =
    std::derived_from<T, Eigen::DenseBase<T>> && bool(T::IsVectorAtCompileTime) && RepetitionIndex<typename T::Scalar>;

/** A list of repetition indices: an Eigen vector of them, or a range of them such as a
 * <tt>std::vector</tt>, a <tt>std::array</tt>, or a <tt>std::span</tt>.
 */
template <typename T>
concept RepetitionList =
    EigenRepetitionList<T>
    || (std::ranges::forward_range<T const &> && RepetitionIndex<std::ranges::range_value_t<T const &>>);

/** \returns the number of indices a list of type \a List holds, or Eigen::Dynamic where its type does not fix it */
template <typename List>
consteval int
repetitionListSize()
{
    if constexpr (EigenRepetitionList<List>)
    {
        return List::SizeAtCompileTime;
    }
    else if constexpr (requires { std::tuple_size<List>::value; })
    {
        return int(std::tuple_size<List>::value);
    }
    else
    {
        return Eigen::Dynamic;
    }
}

/** \returns a bound on the number of indices a list of type \a List holds, or Eigen::Dynamic */
template <typename List>
consteval int
repetitionListMaxSize()
{
    if constexpr (EigenRepetitionList<List>)
    {
        return List::MaxSizeAtCompileTime;
    }
    else
    {
        return repetitionListSize<List>();
    }
}

/** The column of indices that a list of type \a List is copied into, of fixed size where the list's type fixes it. */
template <typename List>
using RepetitionListCopy = IndexVector<repetitionListSize<List>(), repetitionListMaxSize<List>()>;

/** \returns the number of indices \a list holds */
template <RepetitionList List>
[[nodiscard]] Eigen::Index
repetitionListLength(List const & list)
{
    if constexpr (EigenRepetitionList<List>)
    {
        return list.size();
    }
    else
    {
        return Eigen::Index(std::ranges::distance(list));
    }
}

/** Copies the indices of \a list, in order, into \a result, a column that has a row for each. */
template <RepetitionList List, typename Result>
void
copyRepetitionListInto(List const & list, Result & result)
{
    if constexpr (EigenRepetitionList<List>)
    {
        auto const & indices = list.eval();
        for (Eigen::Index i = 0; i < indices.size(); ++i)
        {
            result[i] = Eigen::Index(indices.coeff(i));
        }
    }
    else
    {
        Eigen::Index i = 0;
        for (auto const index : list)
        {
            result[i++] = Eigen::Index(index);
        }
    }
}

/** \returns the indices of \a list, in order, in a column of their own, so that what holds them outlives the list */
template <RepetitionList List>
[[nodiscard]] RepetitionListCopy<List>
copyRepetitionList(List const & list)
{
    auto result = internal::uninitialized<RepetitionListCopy<List>>();
    result.resize(repetitionListLength(list));
    copyRepetitionListInto(list, result);
    return result;
}

/** Checks that the path of \a Tags runs through a repeated block, which a selection of repetitions needs. */
template <typename... Tags>
consteval void
checkSelectedPath()
{
    static_assert((IsRepeated<Tags> || ...), "repetitions are selected from a path that runs through a repeated block");
}

}  // namespace internal

/** \ingroup Spaces
 * \brief A path with a selection of the repetitions of the repeated block it runs through, made by
 * subscripting a path value (decisions.md [repetition-selections]).
 *
 * <tt>path<Landmarks>[k]</tt> is repetition \a k, whose space is the block that is repeated;
 * <tt>path<Landmarks>[Eigen::seqN(first, n)]</tt> is \a n repetitions from \a first, and
 * <tt>path<Landmarks>[seen]</tt> or <tt>path<Landmarks>[{2, 5, 9}]</tt> the repetitions listed, in
 * that order, each a repeated block of that many repetitions, even of one. The path may go on
 * inside the repeated block: <tt>path<Fleet, Heading>[k]</tt> is vehicle \a k's heading. A sequence
 * may count from the block's end, as <tt>Eigen::placeholders::lastN(3)</tt> does, and is resolved
 * against the count of the space it meets.
 *
 * \tparam Path       the path, a TagPath
 * \tparam Selection  an <tt>Eigen::Index</tt>, an <tt>Eigen::ArithmeticSequence</tt>, or a column of indices
 */
template <typename Path, typename Selection>
struct SelectedPath
{
    Selection selection;  ///< the repetitions selected
};

/** \ingroup Spaces
 * A path of tags, each naming a block inside the one before: <tt>TagPath<Ownship, Position></tt>
 * is the Position block of Ownship. A bare tag is a path of one tag. Every template that takes
 * a path takes it as one argument, and one that takes several reads its arguments as a list
 * of paths, so a path of more than one tag is always spelled as a TagPath.
 *
 * Each tag must appear once where it is looked up, and lookup does not enter a Repeated block:
 * a tag inside one is reached only through the repeated block's tag, as in
 * <tt>TagPath<Fleet, Position></tt>, and is not counted against the same tag outside it. So in
 * a space of an Ownship and a Fleet of vehicles, each with a Position, the bare Position is the
 * ownship's.
 *
 * A path that runs through a repeated block takes a subscript, which selects repetitions of that
 * block (SelectedPath).
 */
template <typename... Tags>
struct TagPath
{
    static_assert(sizeof...(Tags) > 0, "a tag path needs at least one tag");

    /** \returns this path with repetition \a repetition of the repeated block it runs through selected */
    template <internal::RepetitionIndex Index>
    [[nodiscard]] constexpr SelectedPath<TagPath, Eigen::Index>
    operator[](Index repetition) const
    {
        internal::checkSelectedPath<Tags...>();
        return {Eigen::Index(repetition)};
    }

    /** \returns this path with the repetitions of the sequence \a repetitions selected, such as
     * <tt>Eigen::seqN(first, n)</tt> or <tt>Eigen::placeholders::lastN(n)</tt>
     */
    template <typename First, typename Size, typename Increment>
    [[nodiscard]] constexpr SelectedPath<TagPath, Eigen::ArithmeticSequence<First, Size, Increment>>
    operator[](Eigen::ArithmeticSequence<First, Size, Increment> const & repetitions) const
    {
        internal::checkSelectedPath<Tags...>();
        return {repetitions};
    }

    /** \returns this path with the repetitions listed in \a repetitions selected, in that order; the
     * list is copied, at fixed size where its type fixes its size
     */
    template <internal::RepetitionList List>
    [[nodiscard]] SelectedPath<TagPath, internal::RepetitionListCopy<List>>
    operator[](List const & repetitions) const
    {
        internal::checkSelectedPath<Tags...>();
        return {internal::copyRepetitionList(repetitions)};
    }

    /** \returns this path with the repetitions of a braced list selected: <tt>path<Landmarks>[{2, 5, 9}]</tt> */
    template <internal::RepetitionIndex Index, std::size_t N>
    [[nodiscard]] SelectedPath<TagPath, internal::IndexVector<int(N), int(N)>>
    operator[](Index const (&repetitions)[N]) const
    {
        internal::checkSelectedPath<Tags...>();
        auto list = internal::uninitialized<internal::IndexVector<int(N), int(N)>>();
        for (std::size_t i = 0; i < N; ++i)
        {
            list[Eigen::Index(i)] = Eigen::Index(repetitions[i]);
        }
        return {std::move(list)};
    }
};

/** \ingroup Spaces
 * A list of tag paths, each a tag or a TagPath, such as the blocks a measurement reads
 * (<tt>TagPaths<Position, TagPath<Sensor, Bias>></tt>).
 */
template <typename... Paths>
struct TagPaths
{};

/** \ingroup Spaces
 * The path <tt>TagPath<Tags...></tt> as a value, for a call that takes its paths as arguments rather
 * than as template arguments: <tt>reads(path<Position>, path<Ownship, Velocity>)</tt>. A bare tag's
 * own value, <tt>Position{}</tt>, is a path of one tag wherever a path value is taken (PathValue),
 * since a tag is an empty type.
 */
template <typename... Tags>
inline constexpr TagPath<Tags...> path{};

namespace internal
{

/** The path of onEach<>() given none: the whole space, which is repeated. */
struct WholeSpace
{};

/** What a path that names a whole block has in place of a selection of repetitions, in an item of
 * reads() or writes() and in a value placed by on() or onEach().
 */
struct NoSelection
{};

/** What on() and onEach() hold of \a X: a matrix expression evaluated to its plain matrix, so that
 * nothing it refers to need outlive it, and anything else as it is.
 */
template <typename X>
struct HeldOf
{
    /** \a X itself. */
    using type = X;
};

/** A matrix expression, evaluated. */
template <MatrixExpression X>
struct HeldOf<X>
{
    /** The plain matrix. */
    using type = typename CrtpDerived<X>::PlainObject;
};

/** A diagonal, such as a covariance given by its variances, held as a diagonal matrix of its
 * entries, so that what reads it knows from the type that the rest is zero (decisions.md
 * [diagonal-noise]). A reference to one, as <tt>std::cref()</tt> gives, is held as a copy, as a
 * dense matrix's is.
 */
template <DiagonalExpression X>
struct HeldOf<X>
{
    /** The plain diagonal matrix. */
    using type = typename std::remove_cvref_t<X>::PlainObject;
};

/** A scaled identity given as a matrix expression, <tt>s * Matrix::Identity()</tt>, held as the ScaledIdentity it is,
 * so that what reads it knows from the type that it is diagonal with equal entries (decisions.md [diagonal-noise]).
 */
template <typename X>
    requires MatrixExpression<X> && SquareScaledIdentity<X>
struct HeldOf<X>
{
    /** The scaled identity. */
    using type = ScaledIdentity<
        typename std::remove_cvref_t<X>::Scalar,
        std::remove_cvref_t<X>::RowsAtCompileTime,
        std::remove_cvref_t<X>::RowsAtCompileTime>;
};

/** A ScaledIdentity, itself. */
template <typename X>
    requires DiagonalExpression<X> && isScaledIdentity<std::remove_cvref_t<X>>
struct HeldOf<X>
{
    /** The scaled identity. */
    using type = std::remove_cvref_t<X>;
};

/** \a value placed on the repetitions that \a Selection selects of the repeated block the path
 * \a Path runs through, in a space not yet known (see on()): one repetition, or a sequence or a list
 * of them, placed as one block.
 */
template <typename X, typename Path, typename Selection = NoSelection>
struct OnPath
{
    X value;                ///< the factor or matrix placed
    Selection selection{};  ///< the repetitions it is placed on
};

/** \a value placed on the block that the path \a Path names, in a space not yet known (see on()). */
template <typename X, typename Path>
struct OnPath<X, Path, NoSelection>
{
    X value;  ///< the factor or matrix placed
};

/** \a value placed on each repetition that \a Selection, a sequence or a list, selects of the
 * repeated block the path \a Path names, in a space not yet known (see onEach()).
 */
template <typename X, typename Path, typename Selection = NoSelection>
struct OnEach
{
    X value;                ///< the factor or matrix of one repetition
    Selection selection{};  ///< the repetitions it is placed on
};

/** \a value placed on every repetition of the repeated block that the path \a Path names, or of
 * the whole space if \a Path is WholeSpace, in a space not yet known (see onEach()).
 */
template <typename X, typename Path>
struct OnEach<X, Path, NoSelection>
{
    X value;  ///< the factor or matrix of one repetition
};

/** The arguments \a Args of a factor that on() or onEach() of several arguments builds where it is placed, held by
 * value, each as HeldOf holds a value: a GaussianParams over the block's space, built from the block's space and
 * them (decisions.md [zero-mean-gaussians]).
 */
template <typename... Args>
struct ConstructorArguments
{
    std::tuple<Args...> values;  ///< the arguments, after the block's space
};

/** Whether \a T is a ConstructorArguments. */
template <typename T>
inline constexpr bool isConstructorArguments = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Args>
inline constexpr bool isConstructorArguments<ConstructorArguments<Args...>>{true};

/// \endcond

/** \returns \a args, each held as HeldOf holds a value, as the ConstructorArguments of a factor built where it is
 * placed
 */
template <typename... Args>
[[nodiscard]] ConstructorArguments<typename HeldOf<Args>::type...>
heldArguments(Args... args)
{
    return {{typename HeldOf<Args>::type(std::move(args))...}};
}

/** Whether \a X is a model, which declares <tt>static constexpr bool IsModel = true</tt>: on() and
 * onEach() of a model place the model, in Models/Placement.h, not a value.
 */
template <typename X>
concept PlacesModel = requires { requires std::remove_cvref_t<X>::IsModel; };

/** Whether \a T places a value by tag path, as on() and onEach() do. */
template <typename T>
inline constexpr bool isPlacedByPath = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename X, typename Path, typename Selection>
inline constexpr bool isPlacedByPath<OnPath<X, Path, Selection>>{true};

template <typename X, typename Path, typename Selection>
inline constexpr bool isPlacedByPath<OnEach<X, Path, Selection>>{true};
/// \endcond

/** Whether \a T places the arguments of a factor built where it is placed: on() or onEach() of several arguments. */
template <typename T>
inline constexpr bool isPlacedArguments = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename X, typename Path, typename Selection>
inline constexpr bool isPlacedArguments<OnPath<X, Path, Selection>> = isConstructorArguments<X>;

template <typename X, typename Path, typename Selection>
inline constexpr bool isPlacedArguments<OnEach<X, Path, Selection>> = isConstructorArguments<X>;
/// \endcond

}  // namespace internal

namespace internal
{

/** A matrix of noise, dense or diagonal, over the differences of a group in the frame \a Frame, frames::Local or
 * frames::Parent: \a M itself, marked by its type, which localFrame() and parentFrame() give and on() holds as it
 * is.
 */
template <GroupFrame Frame, typename M>
struct InFrame : M
{
    /** \a m, marked. */
    explicit InFrame(M m)
        : M{std::move(m)}
    {}
};

/** A scalar of noise marked by localFrame() or parentFrame(): noise equal on every axis, \a S times the identity,
 * held as the scalar so that what turns it knows from the type that a rotation leaves it as it is,
 * \f$ R (s I) R^T = s I \f$.
 */
template <GroupFrame Frame, typename S>
    requires std::is_arithmetic_v<S>
struct InFrame<Frame, S>
{
    S value;  ///< the noise on every axis

    /** \a s, marked. */
    explicit InFrame(S s)
        : value{s}
    {}
};

/** Whether \a T is a scalar marked by localFrame() or parentFrame(). */
template <typename T>
inline constexpr bool isScalarMark = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Frame, typename S>
    requires std::is_arithmetic_v<S>
inline constexpr bool isScalarMark<InFrame<Frame, S>>{true};

/// \endcond

/** \returns \a x, a scalar of noise, or the scalar a mark of a frame holds */
template <typename X>
[[nodiscard]] auto
noiseScalar(X const & x)
{
    if constexpr (isScalarMark<X>)
    {
        return x.value;
    }
    else
    {
        return x;
    }
}

/** Whether \a T is a matrix or a scalar marked by localFrame() or parentFrame(). */
template <typename T>
inline constexpr bool isFrameMark = false;

/** The frame a mark names, void for anything not marked. */
template <typename T>
struct MarkFrame
{
    /** No frame. */
    using type = void;
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Frame, typename M>
inline constexpr bool isFrameMark<InFrame<Frame, M>>{true};

template <typename Frame, typename M>
struct MarkFrame<InFrame<Frame, M>>
{
    /** The frame named. */
    using type = Frame;
};

/** A marked matrix, held as it is. */
template <typename Frame, typename M>
struct HeldOf<InFrame<Frame, M>>
{
    /** The marked matrix. */
    using type = InFrame<Frame, M>;
};

/// \endcond

}  // namespace internal

/** \ingroup Marks
 * \returns \a q, a matrix of noise, dense or diagonal, or a scalar, noise equal on every axis, marked as in the
 * local frame of a group that does not commute: placed as <tt>on<Velocity>(localFrame(Q))</tt> in additiveNoise() or
 * continuousNoise() on a vector of a PoseGroup, its rotation, or the group whole, it is noise in the body's frame, the
 * frame of the group's value. On a group whose differences are in its local frame (frames::Local) it is placed as it
 * is; on one in its parent frame it is turned into the group's differences by the adjoint at the step's mean, \f$
 * \mathrm{Ad} Q \mathrm{Ad}^T \f$ over the group's differences, so noise on the rotation moves its vectors as well. A
 * plain matrix on a vector of a pose is a compile error, since the vector's frame is not said, as is a mark on any
 * block that is no such group or part: on a Composite a vector has no frame but its coordinates, and a matrix placed on
 * it is plain. A scalar is placed on any block as it is, in the frame of the block's differences, and marked it says
 * its frame where that matters: on a pose's rotation, \f$ R (s I) R^T = s I \f$ keeps its own block, and the turn adds
 * only how the rotation's noise moves the vectors, with no rotation matrix; on a vector it means the same in either
 * frame ([pose-parts], [lie-groups]).
 */
template <typename X>
    requires CovarianceExpression<X> || std::is_arithmetic_v<X>
[[nodiscard]] internal::InFrame<frames::Local, typename internal::HeldOf<X>::type>
localFrame(X q)
{
    return internal::InFrame<frames::Local, typename internal::HeldOf<X>::type>{
        typename internal::HeldOf<X>::type{std::move(q)}
    };
}

/** \ingroup Marks
 * \returns \a q, a matrix of noise, dense or diagonal, or a scalar, marked as in the parent frame of a group that does
 * not commute, the frame the group's value is expressed in, as localFrame() marks one in its local frame: placed as it
 * is on a group whose differences are in its parent frame (frames::Parent), and turned by the inverse adjoint at the
 * step's mean on one in its local frame.
 */
template <typename X>
    requires CovarianceExpression<X> || std::is_arithmetic_v<X>
[[nodiscard]] internal::InFrame<frames::Parent, typename internal::HeldOf<X>::type>
parentFrame(X q)
{
    return internal::InFrame<frames::Parent, typename internal::HeldOf<X>::type>{
        typename internal::HeldOf<X>::type{std::move(q)}
    };
}

/** \ingroup Marks
 * \returns \a x placed on the block that the path \a Path (a tag or a TagPath) names, in a space
 * that is given later: a factor of a Product or of Factors, such as <tt>on<Heading>(uniform)</tt>,
 * or a sensor's matrix columns for the block's coordinates, in Columns (decisions.md
 * [product-factors]). A matrix expression is evaluated here. Where a Product or additiveNoise() places
 * \a x that is no density or parameters, such as a covariance, a Variance, or a StandardDeviation, it
 * builds the zero-mean GaussianParams of \a x in the block's space, as on() of several arguments does
 * (decisions.md [zero-mean-gaussians]). Given a path value, it names that path
 * by the tag \a Path where a list of paths takes each under a name:
 * <tt>on<SensorPosition>(path<Ownship, Position>)</tt> is the ownship's position under the name
 * SensorPosition (decisions.md [tag-addressing]).
 */
template <typename Path, typename X>
    requires(!internal::PlacesModel<X>)
[[nodiscard]] internal::OnPath<typename internal::HeldOf<X>::type, Path>
on(X x)
{
    return {std::move(x)};
}

/** \ingroup Marks
 * \returns the arguments \a first, \a second, \a rest..., held by value, of the GaussianParams that a Product or
 * additiveNoise() builds on the block that the path \a Path names, in a space that is given later, from the block's
 * space and them: <tt>on<Attitude>(q0, P)</tt> is <tt>GaussianParams<Block>{block, q0, P}</tt>, so the call never
 * names the block's space (decisions.md [zero-mean-gaussians]). The other calls that take on() take one value.
 */
template <typename Path, typename First, typename Second, typename... Rest>
    requires(!internal::PlacesModel<First>)
[[nodiscard]] internal::OnPath<
    internal::ConstructorArguments<
        typename internal::HeldOf<First>::type,
        typename internal::HeldOf<Second>::type,
        typename internal::HeldOf<Rest>::type...>,
    Path>
on(First first, Second second, Rest... rest)
{
    return {internal::heldArguments(std::move(first), std::move(second), std::move(rest)...)};
}

/** \ingroup Marks
 * \returns \a x, given for one repetition, placed on every repetition of the repeated block that
 * the path \a Path names, as many as the space given later has: a factor of Factors, such as
 * <tt>onEach<Landmarks>(GaussianParams<Landmark>{zero, P})</tt>, which is \f$ I \otimes P \f$, or
 * a sensor's matrix in Columns, which reads each repetition into a repetition of the measurement.
 * Without a path, <tt>onEach<>(x)</tt>, it is placed on every repetition of the whole space, which
 * is then repeated, such as a measurement space inferred by a sensor (decisions.md
 * [product-factors]).
 */
template <typename Path = internal::WholeSpace, typename X>
    requires(!internal::PlacesModel<X>)
[[nodiscard]] internal::OnEach<typename internal::HeldOf<X>::type, Path>
onEach(X x)
{
    return {std::move(x)};
}

/** \ingroup Marks
 * \returns the arguments \a first, \a second, \a rest..., held by value, of the GaussianParams of one repetition
 * that a Product or additiveNoise() builds on every repetition of the repeated block that the path \a Path names, from
 * the space of one repetition and them, as on() of several arguments does on one block (decisions.md
 * [zero-mean-gaussians]).
 */
template <typename Path = internal::WholeSpace, typename First, typename Second, typename... Rest>
    requires(!internal::PlacesModel<First>)
[[nodiscard]] internal::OnEach<
    internal::ConstructorArguments<
        typename internal::HeldOf<First>::type,
        typename internal::HeldOf<Second>::type,
        typename internal::HeldOf<Rest>::type...>,
    Path>
onEach(First first, Second second, Rest... rest)
{
    return {internal::heldArguments(std::move(first), std::move(second), std::move(rest)...)};
}

namespace internal
{

/** Whether the TagPath \a Path ends at a repeated block: its last tag is one. */
template <typename Path>
inline constexpr bool endsAtRepeated = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Tags>
inline constexpr bool endsAtRepeated<TagPath<Tags...>> =
    IsRepeated<std::tuple_element_t<sizeof...(Tags) - 1, std::tuple<Tags...>>>;

/// \endcond

/** \returns true, and refuses at compile time a selection \a Selection of the path \a Path that onEach() cannot place
 * a value on: one repetition, which on() places a value on, or a path that does not end at a repeated block
 */
template <typename Path, typename Selection>
consteval bool
checkEachSelection()
{
    static_assert(
        !RepetitionIndex<Selection>,
        "onEach(path<Block>[repetitions], x) places x on each of several repetitions, a sequence or a list; "
        "on(path<Block>[k], x) places it on one"
    );
    static_assert(
        endsAtRepeated<Path>,
        "onEach(path<Block>[repetitions], x) places x on repetitions of the repeated block the path names, so the "
        "path ends at it"
    );
    return true;
}

}  // namespace internal

/** \ingroup Marks
 * \returns \a x placed on the repetitions that \a where selects, in a space that is given later
 * (decisions.md [placed-repetitions]): on one repetition, <tt>on(path<Landmarks>[k], factor)</tt>,
 * whose space is the block that is repeated, or on several as one block, a repeated block of their
 * count. A factor of Factors, or a sensor's matrix columns in Columns. A matrix expression is
 * evaluated here.
 */
template <typename Path, typename Selection, typename X>
    requires(!internal::PlacesModel<X>)
[[nodiscard]] internal::OnPath<typename internal::HeldOf<X>::type, Path, Selection>
on(SelectedPath<Path, Selection> const & where, X x)
{
    return {std::move(x), where.selection};
}

/** \ingroup Marks
 * \returns the arguments \a first, \a second, \a rest... of the GaussianParams that a Product or additiveNoise()
 * builds on the repetitions that \a where selects, as on() of several arguments does on one block, in the space of
 * the repetitions selected (decisions.md [zero-mean-gaussians]).
 */
template <typename Path, typename Selection, typename First, typename Second, typename... Rest>
    requires(!internal::PlacesModel<First>)
[[nodiscard]] internal::OnPath<
    internal::ConstructorArguments<
        typename internal::HeldOf<First>::type,
        typename internal::HeldOf<Second>::type,
        typename internal::HeldOf<Rest>::type...>,
    Path,
    Selection>
on(SelectedPath<Path, Selection> const & where, First first, Second second, Rest... rest)
{
    return {internal::heldArguments(std::move(first), std::move(second), std::move(rest)...), where.selection};
}

/** \ingroup Marks
 * \returns \a x, given for one repetition, placed on each repetition that \a where selects of a
 * repeated block, a sequence or a list, <tt>onEach(path<Landmarks>[seen], factor)</tt>, in a space
 * that is given later (decisions.md [placed-repetitions]): a factor of Factors on each repetition
 * listed, or a sensor's matrix in Columns, which reads each repetition listed into a repetition of
 * the measurement, in the list's order.
 */
template <typename Path, typename Selection, typename X>
    requires(!internal::PlacesModel<X>)
[[nodiscard]] internal::OnEach<typename internal::HeldOf<X>::type, Path, Selection>
onEach(SelectedPath<Path, Selection> const & where, X x)
{
    static_assert(internal::checkEachSelection<Path, Selection>());
    return {std::move(x), where.selection};
}

/** \ingroup Marks
 * \returns the arguments \a first, \a second, \a rest... of the GaussianParams of one repetition that a Product or
 * additiveNoise() builds on each repetition that \a where selects of a repeated block, as onEach() of several
 * arguments does on every repetition (decisions.md [zero-mean-gaussians]).
 */
template <typename Path, typename Selection, typename First, typename Second, typename... Rest>
    requires(!internal::PlacesModel<First>)
[[nodiscard]] internal::OnEach<
    internal::ConstructorArguments<
        typename internal::HeldOf<First>::type,
        typename internal::HeldOf<Second>::type,
        typename internal::HeldOf<Rest>::type...>,
    Path,
    Selection>
onEach(SelectedPath<Path, Selection> const & where, First first, Second second, Rest... rest)
{
    static_assert(internal::checkEachSelection<Path, Selection>());
    return {internal::heldArguments(std::move(first), std::move(second), std::move(rest)...), where.selection};
}

namespace internal
{

/** The path \a P as a TagPath: a bare tag becomes a path of one tag. */
template <typename P>
struct AsTagPathImpl
{
    /** The path. */
    using type = TagPath<P>;
};

/** A TagPath is already one. */
template <typename... Tags>
struct AsTagPathImpl<TagPath<Tags...>>
{
    /** The path. */
    using type = TagPath<Tags...>;
};

/** The path \a P as a TagPath: a bare tag becomes a path of one tag. */
template <typename P>
using AsTagPath = typename AsTagPathImpl<P>::type;

/** Whether \a T is a TagPath. */
template <typename T>
inline constexpr bool isTagPath = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Tags>
inline constexpr bool isTagPath<TagPath<Tags...>>{true};
/// \endcond

}  // namespace internal

/** \ingroup Spaces
 * A path given as a value: a TagPath, such as <tt>path<Ownship, Position></tt>, or a tag's own
 * value, such as <tt>Position{}</tt>, which is a path of one tag. A library space type, such as
 * <tt>Linear<2></tt>, is not one, since a path names blocks by tag (decisions.md [tag-addressing]).
 */
template <typename T>
concept PathValue = internal::isTagPath<std::remove_cvref_t<T>>
                 || (Space<std::remove_cvref_t<T>> && !internal::IsUntagged<std::remove_cvref_t<T>>);

namespace internal
{

/** The TagPath that a path value of type \a T denotes. */
template <PathValue T>
using PathOf = AsTagPath<std::remove_cvref_t<T>>;

/** \returns whether the block that the tags \a R, \a Rs... name lies in the one that \a W, \a Ws...
 * name, both looked up in one space: it is that block or inside it. A tag is unique where it is
 * looked up, so a tag found inside another is the one a lookup reaches.
 */
template <typename R, typename... Rs, typename W, typename... Ws>
consteval bool
tagsLieIn(TagPath<R, Rs...> *, TagPath<W, Ws...> *)
{
    if constexpr (countTag<R, W>() > 0)
    {
        // R is W, or inside it.
        if constexpr (sizeof...(Ws) == 0)
        {
            return true;
        }
        else if constexpr (!std::is_same_v<R, W>)
        {
            return tagsLieIn(static_cast<TagPath<R, Rs...> *>(nullptr), static_cast<TagPath<Ws...> *>(nullptr));
        }
        else if constexpr (sizeof...(Rs) == 0)
        {
            return false;
        }
        else
        {
            return tagsLieIn(static_cast<TagPath<Rs...> *>(nullptr), static_cast<TagPath<Ws...> *>(nullptr));
        }
    }
    else if constexpr (countTag<W, R>() > 0 && sizeof...(Rs) > 0)
    {
        // W is inside R, and the read path goes on inside R.
        return tagsLieIn(static_cast<TagPath<Rs...> *>(nullptr), static_cast<TagPath<W, Ws...> *>(nullptr));
    }
    else
    {
        return false;
    }
}

/** Whether the block named by the path \a Read lies in the block named by the path \a Within, each
 * a tag or a TagPath looked up in one space: it is that block or inside it.
 */
template <typename Read, typename Within>
inline constexpr bool pathLiesIn =
    tagsLieIn(static_cast<AsTagPath<Read> *>(nullptr), static_cast<AsTagPath<Within> *>(nullptr));

/** \returns \a f.template operator()<Tags...>() for the tags of the path \a P (a tag or a TagPath). */
template <typename P, typename F>
[[nodiscard]] constexpr decltype(auto)
withPathTags(F && f)
{
    return [&]<typename... Tags>(TagPath<Tags...> *) -> decltype(auto) {
        return f.template operator()<Tags...>();
    }(static_cast<AsTagPath<P> *>(nullptr));
}

/** \returns the position among \a Tags of the first tag that is a repeated block, or their number if
 * none is. A repeated block holds no other, so a path runs through at most one.
 */
template <typename... Tags>
consteval std::size_t
repeatedTagPosition()
{
    constexpr bool repeated[] = {IsRepeated<Tags>...};
    return std::size_t(std::ranges::find(repeated, true) - std::begin(repeated));
}

/** withRepeatedSplit() for the tags \a Tuple, a tuple, whose tag at \a Position is the repeated block:
 * \a O are the positions up to it and \a I count the tags after it.
 */
template <std::size_t Position, typename Tuple, typename F, std::size_t... O, std::size_t... I>
[[nodiscard]] constexpr decltype(auto)
callWithRepeatedSplit(F && f, std::index_sequence<O...>, std::index_sequence<I...>)
{
    return f.template operator()<
        TagPath<std::tuple_element_t<O, Tuple>...>,
        std::tuple_element_t<Position, Tuple>,
        std::tuple_element_t<Position + 1 + I, Tuple>...>();
}

/** \returns \a f.template operator()<Outer, RepeatedTag, Inner...>() for the path \a P (a tag or a
 * TagPath) split at the repeated block it runs through: \a Outer is the TagPath to that block,
 * \a RepeatedTag the block's tag, and \a Inner the tags that go on inside one repetition.
 */
template <typename P, typename F>
[[nodiscard]] constexpr decltype(auto)
withRepeatedSplit(F && f)
{
    return withPathTags<P>([&]<typename... Tags>() -> decltype(auto) {
        checkSelectedPath<Tags...>();
        // Past the check's failure, read the first tag as the repeated one, so that the check's error is the first.
        constexpr std::size_t position = repeatedTagPosition<Tags...>() % sizeof...(Tags);
        return callWithRepeatedSplit<position, std::tuple<Tags...>>(
            f,
            std::make_index_sequence<position + 1>{},
            std::make_index_sequence<sizeof...(Tags) - position - 1>{}
        );
    });
}

/** \returns the offset of the repeated block that the path \a Outer ends at within \a space, counting
 * value coordinates, or difference coordinates if \a Difference, and a pointer to the block
 */
template <bool Difference, typename Outer, typename S>
[[nodiscard]] auto
locateRepeated(S const & space)
{
    return withPathTags<Outer>([&]<typename... Tags>() {
        return locatePathIn<Difference, Tags...>(space);
    });
}

/** resolveTagsIn() for the path \a P, a tag or a TagPath. */
template <typename Space, typename P, bool Difference = false>
struct ResolvePath
{
    static constexpr ResolvedIndex value = resolveTagsIn<Difference, Space, P>();  ///< the resolution
};

/** resolveTagsIn() for the tags of a TagPath, in order. */
template <typename Space, typename... Tags, bool Difference>
struct ResolvePath<Space, TagPath<Tags...>, Difference>
{
    static constexpr ResolvedIndex value = resolveTagsIn<Difference, Space, Tags...>();  ///< the resolution
};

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

/** idx() along the tags of a path, counting value coordinates, or difference coordinates if
 * \a Difference.
 */
template <bool Difference, typename Tag, typename... Rest, typename S>
[[nodiscard]] auto
pathIdx(S const & space)
{
    using Sized = SizedAs<Difference, Tag>;
    auto const [offset, tag] = locate<Tag, Difference>(space);
    if constexpr (sizeof...(Rest) == 0)
    {
        if constexpr (Tag::ValueDimensionStep != 0)
        {
            return Eigen::seqN(offset, rowsOf<Difference>(*tag));
        }
        else if constexpr (Sized::FixedValueDimension == 1)
        {
            return Eigen::Index{offset};
        }
        else
        {
            return Eigen::seqN(offset, Eigen::fix<Sized::FixedValueDimension>);
        }
    }
    else if constexpr (IsRepeated<Tag>)
    {
        constexpr ResolvedIndex inner = resolveTagsIn<Difference, RepeatedBlock<Tag>, Rest...>();
        static_assert(inner.size == 1, "a path through a repeated block must end at a single coordinate");
        return Eigen::seqN(offset + inner.offset, tag->count(), Eigen::fix<Sized::ValueDimensionStep>);
    }
    else
    {
        return shiftIndex(pathIdx<Difference, Rest...>(*tag), offset);
    }
}

}  // namespace internal

/** \ingroup Spaces
 * \returns the index of the subspace named by the path \a Path (a tag or a TagPath) within the
 * space type \a S, from the type alone, for direct use in Eigen indexing:
 *  - a single fixed coordinate: an \c Eigen::Index, as a constant expression
 *    (<tt>static_assert(idx<State, Heading>() == 3)</tt>);
 *  - a fixed block: \c seqN(fix<offset>, fix<size>);
 *  - a resizable block at the end of the space: \c seq(fix<offset>, last);
 *  - a path through a repeated block at the end of the space to one of its coordinates,
 *    such as <tt>idx<World, TagPath<Vehicles, Altitude>>()</tt>: that coordinate of every
 *    repetition, \c seq(fix<offset>, last, fix<stride>).
 *
 * Only available when no resizable block precedes the path's block, and a resizable or
 * repeated block ends the space; otherwise idx<Path>(space), which works for every path. A tag
 * that appears more than once must be qualified by an enclosing tag; one inside a repeated block
 * is reached only through it, and is not counted against the same tag outside (see TagPath).
 *
 * The overloads of idx() are told apart by their arguments: idx<S, Path>() from the type,
 * idx<Path>(space) from a space's sizes, and idx<Path>(space, element) and
 * idx<S, Path>(element) for one repetition. Each indexes values, such as a mean; diffIdx(),
 * with the same overloads, indexes differences, such as the rows of a covariance.
 */
template <Space S, typename Path>
[[nodiscard]] constexpr auto
idx()
{
    return internal::makeIndex<internal::ResolvePath<S, Path>::value>();
}

/** \ingroup Spaces
 * idx<S, Path>() of the differences of the subspace named by \a Path: its rows of a covariance.
 * It differs from idx() where a block's differences have other sizes than its values.
 */
template <Space S, typename Path>
[[nodiscard]] constexpr auto
diffIdx()
{
    return internal::makeIndex<internal::ResolvePath<S, Path, true>::value>();
}

/** \ingroup Spaces
 * \returns the index of the subspace named by the path \a Path (a tag or a TagPath) within
 * \a space, from its runtime sizes: an \c Eigen::Index for a single fixed coordinate;
 * \c seqN(offset, fix<size>) for a fixed block; \c seqN(offset, size) for a resizable one; and
 * for a path through a repeated block to one of its coordinates, \c seqN(offset, count, fix<stride>).
 * It works for every path, where idx<S, Path>() needs every offset fixed by the type.
 */
template <typename Path>
[[nodiscard]] auto
idx(Space auto const & space)
{
    return internal::withPathTags<Path>([&]<typename... Tags>() {
        return internal::pathIdx<false, Tags...>(space);
    });
}

/** \ingroup Spaces
 * idx<Path>(space) of the differences of the subspace named by \a Path: its rows of a covariance.
 */
template <typename Path>
[[nodiscard]] auto
diffIdx(Space auto const & space)
{
    return internal::withPathTags<Path>([&]<typename... Tags>() {
        return internal::pathIdx<true, Tags...>(space);
    });
}

namespace internal
{

/** Index within one repetition of \a RepeatedTag of the coordinates \a Inner (all of it if none),
 * counting value coordinates, or difference coordinates if \a Difference.
 */
template <bool Difference, typename RepeatedTag, typename... Inner>
consteval ResolvedIndex
repetitionIndex()
{
    if constexpr (!IsRepeated<RepeatedTag>)
    {
        // checkSelectedPath() has refused the path; this keeps its error the only one.
        return ResolvedIndex{0, 1, false, 0};
    }
    else if constexpr (sizeof...(Inner) == 0)
    {
        return ResolvedIndex{0, SizedAs<Difference, RepeatedTag>::ValueDimensionStep, false, 0};
    }
    else
    {
        return resolveTagsIn<Difference, RepeatedBlock<RepeatedTag>, Inner...>();
    }
}

/** \returns the index of the coordinates \a Inner of one repetition that starts at \a start: a
 * single index, or a fixed \c seqN
 */
template <ResolvedIndex Inner>
[[nodiscard]] auto
repetitionIndexAt(Eigen::Index start)
{
    if constexpr (Inner.size == 1)
    {
        return start;
    }
    else
    {
        return Eigen::seqN(start, Eigen::fix<Inner.size>);
    }
}

/** idx(space, element), counting value coordinates, or difference coordinates if \a Difference. */
template <bool Difference, typename Path, typename S>
[[nodiscard]] auto
elementIdx(S const & space, Eigen::Index element)
{
    return withRepeatedSplit<Path>([&]<typename Outer, typename RepeatedTag, typename... Inner>() {
        auto const [offset, tag] = locateRepeated<Difference, Outer>(space);
        EMRYS_FILTER_ASSERT(element >= 0 && element < tag->count() && "repetition out of range");
        constexpr ResolvedIndex inner = repetitionIndex<Difference, RepeatedTag, Inner...>();
        return repetitionIndexAt<inner>(
            offset + element * SizedAs<Difference, RepeatedTag>::ValueDimensionStep + inner.offset
        );
    });
}

/** idx<S, Path>(element), counting value coordinates, or difference coordinates if \a Difference. */
template <bool Difference, typename S, typename Path>
[[nodiscard]] auto
staticElementIdx(Eigen::Index element)
{
    return withRepeatedSplit<Path>([&]<typename Outer, typename RepeatedTag, typename... Inner>() {
        constexpr ResolvedIndex outer = ResolvePath<S, Outer, Difference>::value;
        static_assert(
            outer.staticOffset,
            "this block's offset depends on the size of a resizable block; use idx(space, element)"
        );
        constexpr ResolvedIndex inner = repetitionIndex<Difference, RepeatedTag, Inner...>();
        return repetitionIndexAt<inner>(
            outer.offset + element * SizedAs<Difference, RepeatedTag>::ValueDimensionStep + inner.offset
        );
    });
}

}  // namespace internal

/** \ingroup Spaces
 * \returns the index of repetition \a element of a repeated block within \a space, from the
 * space's runtime sizes. \a Path runs through the repeated block: <tt>idx<Fleet>(space, k)</tt>
 * is vehicle \a k, <tt>idx<TagPath<Fleet, Heading>>(space, k)</tt> its heading, and
 * <tt>idx<TagPath<Theater, Fleet>>(space, k)</tt> vehicle \a k of the fleet inside Theater. The
 * result is an \c Eigen::Index for one coordinate, otherwise \c seqN(start, fix<size>).
 * \a element must be one of its repetitions. Selection.h takes a sequence or a list of
 * repetitions in its place.
 */
template <typename Path>
[[nodiscard]] auto
idx(Space auto const & space, Eigen::Index element)
{
    return internal::elementIdx<false, Path>(space, element);
}

/** \ingroup Spaces
 * idx<Path>(space, element) of the differences of one repetition: its rows of a covariance.
 */
template <typename Path>
[[nodiscard]] auto
diffIdx(Space auto const & space, Eigen::Index element)
{
    return internal::elementIdx<true, Path>(space, element);
}

/** \ingroup Spaces
 * idx<Path>(space, element) for the space type \a S, without a space object. Only available
 * when no resizable block precedes the repeated block, and \a element is not range-checked, since
 * the repetition count is unknown; otherwise use idx<Path>(space, element).
 */
template <Space S, typename Path>
[[nodiscard]] auto
idx(Eigen::Index element)
{
    return internal::staticElementIdx<false, S, Path>(element);
}

/** \ingroup Spaces
 * idx<S, Path>(element) of the differences of one repetition.
 */
template <Space S, typename Path>
[[nodiscard]] auto
diffIdx(Eigen::Index element)
{
    return internal::staticElementIdx<true, S, Path>(element);
}

/** \ingroup Spaces
 * Rows of a contiguous block of a space.
 */
struct BlockRows
{
    Eigen::Index start;  ///< first row
    Eigen::Index size;   ///< number of rows
};

namespace internal
{

/** \returns the rows of the block named by the path \a P (a tag or a TagPath) in \a space, from
 * its runtime sizes, in an operand of values such as a mean. The path must not continue inside
 * a repeated block, so the rows are contiguous.
 *
 * \sa differenceBlockRows()
 */
template <typename P, typename Space>
[[nodiscard]] BlockRows
blockRows(Space const & space)
{
    return withPathTags<P>([&]<typename... Tags>() {
        auto const [offset, tag] = locatePathIn<false, Tags...>(space);
        return BlockRows{offset, valueDimension(*tag)};
    });
}

/** blockRows() in an operand of differences, such as the rows of a covariance.
 */
template <typename P, typename Space>
[[nodiscard]] BlockRows
differenceBlockRows(Space const & space)
{
    return withPathTags<P>([&]<typename... Tags>() {
        auto const [offset, tag] = locatePathIn<true, Tags...>(space);
        return BlockRows{offset, differenceDimension(*tag)};
    });
}

/** The rows a path names in a state, in its values or, if \a Difference, in its differences, where they are one
 * block of a fixed size at a fixed place when the code is compiled: \a size rows from \a start, or, with \a start
 * negative, not known.
 */
struct StaticRows
{
    int start = -1;  ///< the first row, or negative where it is not known
    int size = 0;    ///< the number of rows

    /** \returns whether the rows are known */
    [[nodiscard]] consteval bool
    known() const
    {
        return start >= 0;
    }
};

/** Whether the TagPath \a Path continues inside a repeated block, past its tag: its rows are not known when the code
 * is compiled, and the path is left to be located, or refused, where the step reads it.
 */
template <typename Path>
inline constexpr bool continuesInsideRepeated = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Tags>
inline constexpr bool continuesInsideRepeated<TagPath<Tags...>> = repeatedTagPosition<Tags...>() + 1 < sizeof...(Tags);

/// \endcond

/** \returns the rows that the path \a Path, WholeSpace for the state itself, names in a state in \a Space, in its
 * values or, if \a Difference, in its differences, where they are known when the code is compiled (StaticRows)
 */
template <bool Difference, typename Space, typename Path>
[[nodiscard]] consteval StaticRows
staticRows()
{
    constexpr int StateSize =
        Difference ? valueDimensionAtCompileTime<DifferenceSpace<Space>> : valueDimensionAtCompileTime<Space>;
    if constexpr (std::is_same_v<Path, WholeSpace>)
    {
        return StateSize == Eigen::Dynamic ? StaticRows{} : StaticRows{0, StateSize};
    }
    else if constexpr (continuesInsideRepeated<Path>)
    {
        return {};
    }
    else
    {
        constexpr ResolvedIndex at = ResolvePath<Space, Path, Difference>::value;
        if constexpr (!at.staticOffset || at.resizable || at.stride != 0 || at.size <= 0)
        {
            return {};
        }
        else
        {
            return {at.offset, at.size};
        }
    }
}

/** \returns the rows in \a space of repetition \a element of the repeated block that the path \a P
 * runs through, or of the block the rest of the path names within it, in an operand of values, or
 * of differences if \a Difference
 */
template <bool Difference, typename P, typename Space>
[[nodiscard]] BlockRows
repetitionBlockRows(Space const & space, Eigen::Index element)
{
    return withRepeatedSplit<P>([&]<typename Outer, typename RepeatedTag, typename... Inner>() {
        auto const [offset, tag] = locateRepeated<Difference, Outer>(space);
        EMRYS_FILTER_ASSERT(element >= 0 && element < tag->count() && "repetition out of range");
        constexpr ResolvedIndex inner = repetitionIndex<Difference, RepeatedTag, Inner...>();
        return BlockRows{
            offset + element * SizedAs<Difference, RepeatedTag>::ValueDimensionStep + inner.offset,
            inner.size
        };
    });
}

/** Checks at compile time that \a X, an Eigen expression whose rows are the coordinates of a space
 * with \a Rows rows at compile time, has that many rows where both are fixed, and that it is not a
 * temporary plain matrix, whose block would dangle.
 */
template <int Rows, typename X>
consteval void
checkBlockRows()
{
    using Derived = CrtpDerived<X>;
    static_assert(
        Derived::RowsAtCompileTime == Eigen::Dynamic || Rows == Eigen::Dynamic || Derived::RowsAtCompileTime == Rows,
        "the rows do not match the space's dimension at compile time"
    );
    static_assert(
        std::is_lvalue_reference_v<X> || !std::derived_from<std::remove_cvref_t<X>, Eigen::PlainObjectBase<Derived>>,
        "a block of a temporary matrix would dangle; store it first"
    );
}

/** checkBlockRows() for the columns of \a M, a matrix whose columns are the coordinates of a space
 * with \a Columns columns at compile time.
 */
template <int Columns, typename M>
consteval void
checkBlockColumns()
{
    using Derived = CrtpDerived<M>;
    static_assert(
        Derived::ColsAtCompileTime == Eigen::Dynamic || Columns == Eigen::Dynamic
            || Derived::ColsAtCompileTime == Columns,
        "the columns do not match the space's dimension at compile time"
    );
}

/** \returns the rows of \a x for the block named by the path \a Path in \a space, where the rows of
 * \a x are the coordinates of \a space in values, or in differences if \a Difference: a block of as
 * many rows at compile time as the block's type fixes. See block().
 */
template <bool Difference, typename Path, typename S, typename X>
[[nodiscard]] auto
rowsByPath(S const & space, X && x)
{
    checkBlockRows<rowsAtCompileTime<Difference, S>, X>();
    EMRYS_FILTER_ASSERT(x.rows() == rowsOf<Difference>(space) && "the rows do not match the space");
    return withPathTags<Path>([&]<typename... Tags>() {
        auto const [offset, tag] = locatePathIn<Difference, Tags...>(space);
        using Block = std::remove_cvref_t<decltype(*tag)>;
        return middleRowsOf<rowsAtCompileTime<Difference, Block>>(x, offset, rowsOf<Difference>(*tag));
    });
}

/** rowsByPath() for repetition \a element of the repeated block that \a Path runs through, or of the
 * block the rest of the path names within it. See block(space, x, element).
 */
template <bool Difference, typename Path, typename S, typename X>
[[nodiscard]] auto
repetitionRowsByPath(S const & space, X && x, Eigen::Index element)
{
    checkBlockRows<rowsAtCompileTime<Difference, S>, X>();
    EMRYS_FILTER_ASSERT(x.rows() == rowsOf<Difference>(space) && "the rows do not match the space");
    return withRepeatedSplit<Path>([&]<typename Outer, typename RepeatedTag, typename... Inner>() {
        auto const [offset, tag] = locateRepeated<Difference, Outer>(space);
        Eigen::Index const count = tag->count();
        EMRYS_FILTER_ASSERT(element >= 0 && element < count && "repetition out of range");
        [[assume(element >= 0 && element < count)]];
        constexpr ResolvedIndex inner = repetitionIndex<Difference, RepeatedTag, Inner...>();
        return middleRowsOf<inner.size>(
            x,
            offset + element * SizedAs<Difference, RepeatedTag>::ValueDimensionStep + inner.offset,
            inner.size
        );
    });
}

/** \returns the block of \a m at the rows of the path \a Row in \a rowSpace and the columns of the
 * path \a Column in \a columnSpace, both in differences: a block of as many rows and columns at
 * compile time as the blocks' types fix. See diffBlock().
 */
template <typename Row, typename Column, typename RowSpace, typename ColumnSpace, typename M>
[[nodiscard]] auto
differenceBlockByPaths(RowSpace const & rowSpace, ColumnSpace const & columnSpace, M && m)
{
    checkBlockRows<rowsAtCompileTime<true, RowSpace>, M>();
    checkBlockColumns<rowsAtCompileTime<true, ColumnSpace>, M>();
    EMRYS_FILTER_ASSERT(
        m.rows() == rowsOf<true>(rowSpace) && m.cols() == rowsOf<true>(columnSpace)
        && "the matrix's rows and columns do not match the spaces"
    );
    auto const [rowOffset, rowTag] = withPathTags<Row>([&]<typename... Tags>() {
        return locatePathIn<true, Tags...>(rowSpace);
    });
    auto const [columnOffset, columnTag] = withPathTags<Column>([&]<typename... Tags>() {
        return locatePathIn<true, Tags...>(columnSpace);
    });
    using RowBlock = std::remove_cvref_t<decltype(*rowTag)>;
    using ColumnBlock = std::remove_cvref_t<decltype(*columnTag)>;
    return blockOf<rowsAtCompileTime<true, RowBlock>, rowsAtCompileTime<true, ColumnBlock>>(
        m,
        rowOffset,
        columnOffset,
        rowsOf<true>(*rowTag),
        rowsOf<true>(*columnTag)
    );
}

}  // namespace internal

/** \ingroup Spaces
 * \returns the block named by the path \a Path (a tag or a TagPath) of \a x, an Eigen vector of
 * values in \a space, or a matrix whose columns are such values: Eigen's block of its rows, with as
 * many rows at compile time as the block's type fixes, so that it indexes as a hand-written segment
 * does, and writable where \a x is (<tt>block<Position>(outSpace, y) = ...</tt>). The rows of \a x are
 * checked against \a space, at compile time where both are fixed: which space a vector is in is
 * never inferred from its size (decisions.md [tag-addressing]). The path must not continue inside a
 * Repeated block, whose repetitions block(space, x, element) reaches one at a time; a temporary
 * plain matrix is refused, since its block would dangle. For an operand of differences, such as a
 * covariance's rows, see diffBlock(); for a fixed-size space named by type, block<S, Path>(x).
 */
template <typename Path, MatrixExpression X>
[[nodiscard]] auto
block(Space auto const & space, X && x)
{
    return internal::rowsByPath<false, Path>(space, std::forward<X>(x));
}

/** \ingroup Spaces
 * \returns block<Path>(space, x) for repetition \a element of the Repeated block that \a Path runs
 * through, or of the block the rest of the path names within it: <tt>block<Fleet>(space, x, k)</tt>
 * is vehicle \a k, and <tt>block<TagPath<Fleet, Heading>>(space, x, k)</tt> its heading. \a element
 * must be one of its repetitions. Selection.h takes a sequence or a list of repetitions in its
 * place.
 */
template <typename Path, MatrixExpression X>
[[nodiscard]] auto
block(Space auto const & space, X && x, Eigen::Index element)
{
    return internal::repetitionRowsByPath<false, Path>(space, std::forward<X>(x), element);
}

/** \ingroup Spaces
 * \returns block<Path>(space, x) in the fixed-size space \a S, named as a template argument:
 * <tt>block<State, Position>(x)</tt> (decisions.md [space-storage]).
 */
template <FixedSizeSpace S, typename Path, MatrixExpression X>
    requires Space<S>
[[nodiscard]] auto
block(X && x)
{
    return internal::rowsByPath<false, Path>(S{}, std::forward<X>(x));
}

/** \ingroup Spaces
 * \returns the block named by the path \a Path of \a d, an Eigen vector of differences in \a space,
 * or a matrix whose columns are such differences, as block() does for values: its rows are the
 * block's rows of a covariance, which differ from its value rows where the block's differences have
 * another size than its values, as a unit quaternion's do.
 */
template <typename Path, MatrixExpression D>
[[nodiscard]] auto
diffBlock(Space auto const & space, D && d)
{
    return internal::rowsByPath<true, Path>(space, std::forward<D>(d));
}

/** \ingroup Spaces
 * \returns diffBlock<Path>(space, d) for repetition \a element of the Repeated block that \a Path
 * runs through, as block(space, x, element) does for values.
 */
template <typename Path, MatrixExpression D>
[[nodiscard]] auto
diffBlock(Space auto const & space, D && d, Eigen::Index element)
{
    return internal::repetitionRowsByPath<true, Path>(space, std::forward<D>(d), element);
}

/** \ingroup Spaces
 * \returns diffBlock<Path>(space, d) in the fixed-size space \a S, named as a template argument:
 * <tt>diffBlock<State, Attitude>(d)</tt>.
 */
template <FixedSizeSpace S, typename Path, MatrixExpression D>
    requires Space<S>
[[nodiscard]] auto
diffBlock(D && d)
{
    return internal::rowsByPath<true, Path>(S{}, std::forward<D>(d));
}

/** \ingroup Spaces
 * \returns the block of \a m, a matrix over differences with its rows in \a rowSpace and its columns
 * in \a columnSpace, such as a Jacobian or a cross-covariance, at the rows of the path \a Row and
 * the columns of the path \a Column: Eigen's block with as many rows and columns at compile time as
 * the two blocks' types fix, writable where \a m is. Both sizes of \a m are checked against the
 * spaces, at compile time where they are fixed.
 */
template <typename Row, typename Column, MatrixExpression M>
[[nodiscard]] auto
diffBlock(Space auto const & rowSpace, Space auto const & columnSpace, M && m)
{
    return internal::differenceBlockByPaths<Row, Column>(rowSpace, columnSpace, std::forward<M>(m));
}

/** \ingroup Spaces
 * \returns diffBlock<Row, Column>(space, space, m): the block of a matrix over the differences of
 * one space on both axes, such as a covariance.
 */
template <typename Row, typename Column, MatrixExpression M>
[[nodiscard]] auto
diffBlock(Space auto const & space, M && m)
{
    return internal::differenceBlockByPaths<Row, Column>(space, space, std::forward<M>(m));
}

/** \ingroup Spaces
 * \returns diffBlock<Row, Column>(space, m) in the fixed-size space \a S, named as a template
 * argument: <tt>diffBlock<State, Position, Velocity>(cov)</tt>.
 */
template <FixedSizeSpace S, typename Row, typename Column, MatrixExpression M>
    requires Space<S>
[[nodiscard]] auto
diffBlock(M && m)
{
    return internal::differenceBlockByPaths<Row, Column>(S{}, S{}, std::forward<M>(m));
}

/** \ingroup Spaces
 * \returns a zero Eigen vector of \a Scalar with the value dimension of \a space: the vector a
 * function fills block by block, <tt>auto y = zeros<T>(outSpace); block<Position>(outSpace, y) = ...;</tt>,
 * with \c T the scalar the function is called in (decisions.md [function-scalars]), so that a
 * function differentiated automatically builds its result in dual numbers. It is zero rather than
 * uninitialized, so that a coordinate the function leaves unwritten reads as zero and no compiler
 * warns of a read before a write. In a fixed-size space it is <tt>ValueVector<S, T>::Zero()</tt>.
 */
template <typename Scalar, Space S>
[[nodiscard]] ValueVector<S, Scalar>
zeros(S const & space)
{
    return ValueVector<S, Scalar>::Zero(valueDimension(space));
}

/** \ingroup Spaces
 * \returns a zero Eigen vector of \a Scalar with the difference dimension of \a space: the increment a
 * function given returnsIncrement() fills block by block, <tt>auto d = zeroDifferences<T>(outSpace);
 * diffBlock<Attitude>(outSpace, d) = ...;</tt> (decisions.md [increment-models]), as zeros() is the value it
 * fills otherwise. In a fixed-size space it is <tt>DifferenceVector<S, T>::Zero()</tt>.
 */
template <typename Scalar, Space S>
[[nodiscard]] DifferenceVector<S, Scalar>
zeroDifferences(S const & space)
{
    return DifferenceVector<S, Scalar>::Zero(differenceDimension(space));
}

}  // namespace Emrys
