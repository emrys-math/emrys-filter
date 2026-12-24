#pragma once

/** \file
 * The named arguments a model is built from, and the marks on a step's arguments (decisions.md [model-arguments],
 * [tag-addressing]): reads(), writes(), affine(), additiveNoise(), continuousNoise(), logLikelihood(), and
 * outputSpace(), each a call returning an object of its own type, which processModel() and measurementModel() take
 * after the function in any order; the internal NamedArgumentSet, which finds each in an argument pack; the placing of
 * additive noise in an output space; and sure(), which marks a known input of propagate() or observe() by the tag of
 * its space. Read MeasurementModel.h next.
 */

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/ScaledIdentity.h>
#include <EmrysFilter/Core/Variance.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/Product.h>
#include <EmrysFilter/Distributions/StudentT.h>
#include <EmrysFilter/Distributions/ZeroMean.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/ByMode.h>
#include <EmrysFilter/Models/Increments.h>
#include <EmrysFilter/Models/PointOutput.h>
#include <EmrysFilter/Models/TimeDerivatives.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Indexing.h>
#include <EmrysFilter/Spaces/Selection.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/Subspace.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

/** One item of reads(): the block that the path \a Path (a TagPath) names, or the repetitions
 * \a Selection selects of the repeated block it runs through (decisions.md [repetition-selections]),
 * read under the name \a Name, a tag, which is the path's last tag unless on<Name>() gave another.
 */
template <typename Path, typename Name, typename Selection = NoSelection>
struct ReadItem
{
    using PathType = Path;            ///< the path read, a TagPath
    using NameType = Name;            ///< the name it is read under, a tag
    using SelectionType = Selection;  ///< the repetitions selected, as a SelectedPath holds them, or NoSelection

    /// whether the item reads selected repetitions of a repeated block, not a whole block
    static constexpr bool Selected = !std::is_same_v<Selection, NoSelection>;

    /// whether the path has one tag and no selection, the only form that can name an input of the call
    static constexpr bool SingleTag = !Selected && std::is_same_v<Path, TagPath<Name>>;
};

/** What a selected path has no tag to be read under, so that it needs on<Name>(). */
struct NoName
{};

/** The tag that the selection \a Selection of the path \a Path is read under where on<Name>() gives
 * none, as \c type: the tag of one repetition, or the path's last tag inside it, for an integer;
 * the repeated block's own tag for several repetitions of it; and NoName where that space has no
 * tag, as a repetition declared as a library space, or a block inside each of several repetitions.
 */
template <typename Path, typename Selection, typename Last = PathTag<Path>>
struct SelectedNameOf
{
    /** The path's last tag, for one repetition's block inside it; none for that block of several. */
    using type = std::conditional_t<RepetitionIndex<Selection>, Last, NoName>;
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Path, typename Selection, IsRepeated Last>
struct SelectedNameOf<Path, Selection, Last>
{
    using type = std::conditional_t<
        !RepetitionIndex<Selection>,
        Last,
        std::conditional_t<IsUntagged<RepeatedBlock<Last>>, NoName, RepeatedBlock<Last>>>;
};

/// \endcond

/** What an argument of reads() of type \a T denotes: nothing, for anything but a path value, a
 * selected path, or an on<Name>() of one.
 */
template <typename T>
struct ReadItemOf
{
    static constexpr bool valid = false;  ///< not an item
};

/** A path value: the path, read under its last tag. */
template <PathValue T>
struct ReadItemOf<T>
{
    static constexpr bool valid = true;                    ///< an item
    using type = ReadItem<PathOf<T>, PathTag<PathOf<T>>>;  ///< the item
};

/** on<Name>(path): the path, read under \a Name. */
template <PathValue X, typename Name>
struct ReadItemOf<OnPath<X, Name>>
{
    static constexpr bool valid = true;      ///< an item
    using type = ReadItem<PathOf<X>, Name>;  ///< the item
};

/** A selected path, <tt>path<Landmarks>[k]</tt>: the repetitions it selects, read under the tag of
 * their space (SelectedNameOf).
 */
template <typename Path, typename Selection>
struct ReadItemOf<SelectedPath<Path, Selection>>
{
    static constexpr bool valid = true;                                                      ///< an item
    using type = ReadItem<Path, typename SelectedNameOf<Path, Selection>::type, Selection>;  ///< the item
};

/** on<Name>() of a selected path: the repetitions it selects, read under \a Name. */
template <typename Path, typename Selection, typename Name>
struct ReadItemOf<OnPath<SelectedPath<Path, Selection>, Name>>
{
    static constexpr bool valid = true;            ///< an item
    using type = ReadItem<Path, Name, Selection>;  ///< the item
};

/** \returns the selection that \a item, an argument of reads(), brings: a selected path's, or none */
template <typename T>
[[nodiscard]] constexpr NoSelection
readSelection(T const &)
{
    return {};
}

/** A selected path's selection. */
template <typename Path, typename Selection>
[[nodiscard]] Selection const &
readSelection(SelectedPath<Path, Selection> const & item)
{
    return item.selection;
}

/** The selection of a selected path given a name. */
template <typename Path, typename Selection, typename Name>
[[nodiscard]] Selection const &
readSelection(OnPath<SelectedPath<Path, Selection>, Name> const & item)
{
    return item.value.selection;
}

/** The selection of the item at position \a I of a reads(), held in a base of its own, so that an
 * item without one adds nothing to the named argument's size.
 */
template <std::size_t I, typename Selection>
struct ItemSelection
{
    /** Holds \a selection. */
    explicit ItemSelection(Selection selection)
        : value{std::move(selection)}
    {}

    Selection value;  ///< the repetitions selected
};

/** An item that reads its whole block holds nothing. */
template <std::size_t I>
struct ItemSelection<I, NoSelection>
{
    constexpr ItemSelection() = default;

    /** Holds nothing. */
    constexpr explicit ItemSelection(NoSelection) {}

    static constexpr NoSelection value{};  ///< no selection
};

/** The selections of the items \a Items of a reads(), each in a base at its position, \a I. */
template <typename Positions, typename... Items>
struct ReadSelections;

/// \cond INTERNAL_SPECIALIZATIONS
template <std::size_t... I, typename... Items>
struct ReadSelections<std::index_sequence<I...>, Items...> : ItemSelection<I, typename Items::SelectionType>...
{
    constexpr ReadSelections() = default;

    /** Holds each item's selection. */
    explicit ReadSelections(std::in_place_t, typename Items::SelectionType const &... selections)
        : ItemSelection<I, typename Items::SelectionType>{selections}...
    {}
};

/// \endcond

/** Whether the types \a Ts are pairwise distinct. */
template <typename... Ts>
consteval bool
distinctTypes()
{
    if constexpr (sizeof...(Ts) < 2)
    {
        return true;
    }
    else
    {
        return []<typename First, typename... Rest>(std::type_identity<First>, std::type_identity<Rest>...) {
            return (!std::is_same_v<First, Rest> && ...) && distinctTypes<Rest...>();
        }(std::type_identity<Ts>{}...);
    }
}

/** The library space that the tag \a T derives from, reconstructed from what it exposes: a Linear or
 * Periodic of its sizes, a Composite of its blocks, a Repeated of its block, UnitQuaternion for a tag
 * derived from it, and the type itself for a space written from scratch. Two tags with one library
 * space beneath them retract the same way, so one may stand for the other in a model's input.
 */
template <typename T>
struct LibraryBaseOf
{
    /** The type itself. */
    using type = T;
};

/// \cond INTERNAL_SPECIALIZATIONS
template <IsComposite T>
struct LibraryBaseOf<T>
{
    template <typename... Blocks>
    static Composite<Blocks...> *
    of(std::tuple<Blocks...> *);

    using type = std::remove_pointer_t<decltype(of(static_cast<CompositeBlocks<T> *>(nullptr)))>;
};

template <IsRepeated T>
struct LibraryBaseOf<T>
{
    using type = Repeated<RepeatedBlock<T>, T::MaxCount>;
};

template <IsUniformLeaf T>
    requires(!IsPeriodic<T>)
struct LibraryBaseOf<T>
{
    using type = Linear<T::ValueDimensionStep == 0 ? T::FixedValueDimension : Eigen::Dynamic, T::MaxValueDimension>;
};

template <IsPeriodic T>
struct LibraryBaseOf<T>
{
    template <PeriodicInterval Interval, int Dimension, int MaxDimension>
    static Periodic<Interval, Dimension, MaxDimension> *
    of(Periodic<Interval, Dimension, MaxDimension> const *);

    using type = std::remove_pointer_t<decltype(of(static_cast<T const *>(nullptr)))>;
};

/// \endcond

/** The library space beneath the tag \a T (LibraryBaseOf). */
template <typename T>
using LibraryBase = typename LibraryBaseOf<T>::type;

/** Whether the tags \a Name and \a Block have the same leaf beneath them, so that \a Name can stand
 * for \a Block in a model's input: one derives from the other, or both derive from one library space.
 * Two tags over a space written from scratch, which exposes nothing to rebuild it from, match only
 * where one derives from the other.
 */
template <typename Name, typename Block>
inline constexpr bool sameLeaf = std::derived_from<Name, Block> || std::derived_from<Block, Name>
                              || std::is_same_v<LibraryBase<Name>, LibraryBase<Block>>;

}  // namespace internal

/** \ingroup Models
 * \brief What a model reads, as reads() declares it: the items, each a path into the state or the tag
 * of an input of the call, under a name (decisions.md [model-arguments]).
 *
 * The model's input space is the Composite of the items' names, in the order given, and the
 * function reads its input vector with <tt>block<Name>(inSpace, x)</tt>. An item is a path value,
 * <tt>path<Ownship, Position></tt> or a bare tag's value, read under its last tag, or
 * <tt>on<Name>(path<...>)</tt>, read under \a Name, so that two items whose paths end in one tag
 * can be told apart. A path of one tag that the state lacks names an input of the call, given as an
 * uncertain input over that tag's space or as sure<Tag>(). A path into the state may select
 * repetitions of the repeated block it runs through, <tt>path<Landmarks>[k]</tt> (SelectedPath):
 * one repetition is read under the repetition's tag, as the block that is repeated, and a sequence
 * or a list of them under the repeated block's own tag, as that block with their count (decisions.md
 * [selected-reads]). The named argument holds each selection by value.
 *
 * \tparam Items  the items, as internal::ReadItem
 *
 * \sa reads(), writes()
 */
template <typename... Items>
struct Reads : internal::ReadSelections<std::index_sequence_for<Items...>, Items...>
{
    static constexpr std::size_t Count = sizeof...(Items);  ///< the number of items

    /// whether an item reads selected repetitions of a repeated block
    static constexpr bool Selected = (Items::Selected || ... || false);

    /** The input space: the Composite of the names, in order. */
    using InputSpace = Composite<typename Items::NameType...>;

    /** The item at position \a I. */
    template <std::size_t I>
    using Item = std::tuple_element_t<I, std::tuple<Items...>>;

    /** The named argument of items that read whole blocks; one with a selection is made from its selections. */
    constexpr Reads()
        requires(!Selected)
    = default;

    /** The named argument whose items hold \a selections, one for each in order, internal::NoSelection for
     * an item that reads its whole block.
     */
    explicit Reads(std::in_place_t, typename Items::SelectionType const &... selections)
        : internal::ReadSelections<std::index_sequence_for<Items...>, Items...>{std::in_place, selections...}
    {}

    /** \returns the selection of the item at position \a I, or internal::NoSelection */
    template <std::size_t I>
    [[nodiscard]] auto const &
    selection() const
    {
        return static_cast<internal::ItemSelection<I, typename Item<I>::SelectionType> const &>(*this).value;
    }
};

/** \ingroup NamedArguments
 * \returns the reads() named argument of \a items: each a path value, <tt>path<Tags...></tt> or a tag's
 * value, read under its last tag, a selected path, <tt>path<Landmarks>[k]</tt>, read under the tag
 * of the repetitions' space, or <tt>on<Name>(path)</tt> of either, read under \a Name. Two items
 * that would share a name are refused, with a message that points at on<Name>(), and so is a
 * selection whose space has no tag.
 *
 * \code
 * reads(path<Position>, path<Velocity>, path<SpecificForce>)
 * reads(on<SensorPosition>(path<Ownship, Position>), path<Target, Position>, path<ScaleNoise>)
 * reads(path<Position>, path<Heading>, path<Landmarks>[k])
 * reads(path<Pose>, on<Sighted>(path<Landmarks>[seen]))
 * \endcode
 */
template <typename... Items>
[[nodiscard]] auto
reads(Items const &... items)
{
    static_assert(
        (internal::ReadItemOf<std::remove_cvref_t<Items>>::valid && ...),
        "reads() takes paths, path<Tags...> or a tag's value, and on<Name>(path) for a path read under another "
        "name"
    );
    using Result = Reads<typename internal::ReadItemOf<std::remove_cvref_t<Items>>::type...>;
    static_assert(
        (!std::is_same_v<typename internal::ReadItemOf<std::remove_cvref_t<Items>>::type::NameType, internal::NoName>
         && ...),
        "the repetitions this item of reads() selects have a space without a tag, so name it: "
        "on<Name>(path<...>[...])"
    );
    static_assert(
        internal::distinctTypes<typename internal::ReadItemOf<std::remove_cvref_t<Items>>::type::NameType...>(),
        "two items of reads() share a name, their paths' last tag; read one under another name with on<Name>(path)"
    );
    return Result{std::in_place, internal::readSelection(items)...};
}

/** \ingroup Models
 * \brief What a model writes, as writes() declares it: the blocks its function's result fills
 * (decisions.md [model-arguments]). For a process model they are paths into the state, for a
 * measurement model blocks of the measurement space, and the output space is their Composite, in
 * the order given.
 *
 * \tparam Paths  the paths, each a TagPath
 *
 * \sa writes(), reads(), WritesItems
 */
template <typename... Paths>
struct Writes
{
    static constexpr std::size_t Count = sizeof...(Paths);  ///< the number of blocks written

    /** The output space: the Composite of the blocks, in order. */
    using OutputSpace = Composite<internal::PathTag<Paths>...>;

    /** The paths, as a TagPaths. */
    using PathList = TagPaths<Paths...>;

    /** The path at position \a I. */
    template <std::size_t I>
    using Path = std::tuple_element_t<I, std::tuple<Paths...>>;
};

namespace internal
{

/** What a blockwise model or a placed model writes: the paths \a Paths_, a TagPaths, into the state,
 * under the names of the output space \a Out_, a Composite with a block per path in order. A block's
 * name is its path's last tag, as in writes(), except where a placement gives it one of its own,
 * so that two placements of one model write blocks the output tells apart.
 *
 * \tparam Paths_  the paths, a TagPaths
 * \tparam Out_    the output space
 */
template <typename Paths_, typename Out_>
struct WritesAs
{
    using PathList = Paths_;   ///< the paths, as a TagPaths
    using OutputSpace = Out_;  ///< the output space: the Composite of the blocks' names, in order
};

}  // namespace internal

/** \ingroup Models
 * \brief What a process model writes where an item of its writes() selects repetitions of a repeated
 * block, or is written under a name of its own (decisions.md [selected-writes]): the items, each a
 * path into the state under a name, with the selections held by value as Reads holds those of what
 * a model reads.
 *
 * The output space is the Composite of the items' names, in the order given, and the function
 * fills its result with <tt>block<Name>(outSpace, y)</tt>. One repetition, <tt>path<Fleet>[k]</tt>, is
 * written under the repetition's tag, as the block that is repeated, and a sequence or a list of
 * them under the repeated block's own tag, as that block with their count. writes() of whole blocks
 * under their own tags is a Writes, which holds nothing.
 *
 * \tparam Items  the items, as internal::ReadItem
 *
 * \sa writes(), Writes
 */
template <typename... Items>
struct WritesItems : internal::ReadSelections<std::index_sequence_for<Items...>, Items...>
{
    static constexpr std::size_t Count = sizeof...(Items);  ///< the number of blocks written

    /// whether an item writes selected repetitions of a repeated block
    static constexpr bool Selected = (Items::Selected || ... || false);

    /** The output space: the Composite of the names, in order. */
    using OutputSpace = Composite<typename Items::NameType...>;

    /** The paths, as a TagPaths; a path that an item selects repetitions of names more than is written. */
    using PathList = TagPaths<typename Items::PathType...>;

    /** The item at position \a I. */
    template <std::size_t I>
    using Item = std::tuple_element_t<I, std::tuple<Items...>>;

    /** The named argument whose items hold \a selections, one for each in order, internal::NoSelection for
     * an item that writes its whole block.
     */
    explicit WritesItems(std::in_place_t, typename Items::SelectionType const &... selections)
        : internal::ReadSelections<std::index_sequence_for<Items...>, Items...>{std::in_place, selections...}
    {}

    /** \returns the selection of the item at position \a I, or internal::NoSelection */
    template <std::size_t I>
    [[nodiscard]] auto const &
    selection() const
    {
        return static_cast<internal::ItemSelection<I, typename Item<I>::SelectionType> const &>(*this).value;
    }
};

namespace internal
{

/** \returns the position of the first of the types \a Ts that is \a T, or their count if none is */
template <typename T, typename... Ts>
[[nodiscard]] consteval std::size_t
typePosition()
{
    constexpr std::array<bool, sizeof...(Ts) + 1> same{std::is_same_v<Ts, T>..., true};
    std::size_t i = 0;
    while (!same[i])
    {
        ++i;
    }
    return i;
}

/** \returns whether no two of the items \a Items that name whole blocks name one path. Two items
 * that select repetitions of one block may select different ones, which is known only where the
 * model meets a state.
 */
template <typename... Items>
[[nodiscard]] consteval bool
wholeBlocksDistinct()
{
    constexpr std::size_t count = sizeof...(Items);
    constexpr std::array<bool, count + 1> selected{Items::Selected..., false};
    // For each item, the position of the first item with its path.
    constexpr std::array<std::size_t, count + 1> first{
        typePosition<typename Items::PathType, typename Items::PathType...>()...,
        0
    };
    for (std::size_t i = 0; i < count; ++i)
    {
        for (std::size_t j = 0; j < i; ++j)
        {
            if (!selected[i] && !selected[j] && first[i] == first[j])
            {
                return false;
            }
        }
    }
    return true;
}

}  // namespace internal

/** \ingroup NamedArguments
 * \returns the writes() named argument of \a items, the blocks of the state that a process model's function
 * fills, or the blocks of its measurement space for a measurement model: each a path value,
 * <tt>path<Tags...></tt> or a tag's value, written under its last tag. For a process model an item
 * may also be a selected path, <tt>path<Fleet>[k]</tt>, written under the tag of the repetitions'
 * space, or <tt>on<Name>(path)</tt> of either, written under \a Name (decisions.md
 * [selected-writes]). A block named twice is refused, and so are two items that would share a name
 * and a selection whose space has no tag.
 *
 * \code
 * writes(path<Position>, path<Velocity>)
 * writes(path<Fleet>[k])
 * writes(on<Lead>(path<Fleet>[0]), on<Wing>(path<Fleet>[1]))
 * \endcode
 */
template <typename... Items>
[[nodiscard]] auto
writes(Items const &... items)
{
    static_assert(sizeof...(Items) > 0, "writes() names at least one block");
    static_assert(
        (internal::ReadItemOf<std::remove_cvref_t<Items>>::valid && ...),
        "writes() takes paths, path<Tags...> or a tag's value, and on<Name>(path) for a path written under another "
        "name"
    );
    if constexpr ((PathValue<Items> && ...))
    {
        static_assert(internal::distinctTypes<internal::PathOf<Items>...>(), "writes() names each block once");
        return Writes<internal::PathOf<Items>...>{};
    }
    else
    {
        using Result = WritesItems<typename internal::ReadItemOf<std::remove_cvref_t<Items>>::type...>;
        static_assert(
            internal::wholeBlocksDistinct<typename internal::ReadItemOf<std::remove_cvref_t<Items>>::type...>(),
            "writes() names each block once"
        );
        static_assert(
            (!std::
                 is_same_v<typename internal::ReadItemOf<std::remove_cvref_t<Items>>::type::NameType, internal::NoName>
             && ...),
            "the repetitions this item of writes() selects have a space without a tag, so name it: "
            "on<Name>(path<...>[...])"
        );
        static_assert(
            internal::distinctTypes<typename internal::ReadItemOf<std::remove_cvref_t<Items>>::type::NameType...>(),
            "two items of writes() share a name, their paths' last tag; write one under another name with "
            "on<Name>(path)"
        );
        return Result{std::in_place, internal::readSelection(items)...};
    }
}

/** \ingroup Models
 * \brief The input names a model's function is affine in, given the rest, as affine() declares
 * them (decisions.md [model-arguments], [affine-coordinates]): a sigma-point method factors those
 * coordinates out and spreads its points over the others alone.
 *
 * \tparam Names  the names, each a tag of the model's reads()
 */
template <typename... Names>
struct Affine
{
    static constexpr std::size_t Count = sizeof...(Names);  ///< the number of names
};

/** \ingroup NamedArguments
 * \returns the affine() named argument of \a names, each the one tag an item of reads() is read under, as
 * a path value of one tag. On a PoseGroup, or another Lie group block, it says the function is affine in it by
 * \f$ \boxplus \f$: \f$ f(x \boxplus \delta) \boxminus f(x) = F \delta \f$ at every \f$ x \f$, which group-affine
 * dynamics in the sense of \ref Barrau2017 "Barrau and Bonnabel (2017)" are, and which a linear block's affine map
 * is. A FixedStepModel under Linearized then caches \f$ F \f$; a sigma-point method spreads its points over such a
 * block as over any block that is not linear. Dynamics that read a bias are not group-affine, as
 * van der Laan et al. (2020) note (decisions.md [affine-coordinates]).
 */
template <PathValue... Names>
[[nodiscard]] auto
affine(Names const &...)
{
    static_assert(
        (std::is_same_v<internal::PathOf<Names>, TagPath<internal::PathTag<internal::PathOf<Names>>>> && ...),
        "affine() names an input of the model by the one tag it is read under in reads(), never by a path into the "
        "state"
    );
    static_assert(
        internal::distinctTypes<internal::PathTag<internal::PathOf<Names>>...>(),
        "affine() names each input once"
    );
    return Affine<internal::PathTag<internal::PathOf<Names>>...>{};
}

/** \ingroup Models
 * \brief The constant term \f$ c \f$ of a whole output, given to offset() as a vector: a difference
 * of the output, added to its function's value, or a point of it where the model has no function.
 */
template <typename Value>
struct WholeOffset
{
    Value value;  ///< \f$ c \f$
};

/** \ingroup Models
 * \brief The constant term \f$ c \f$ of a model's output that affine() takes, offset(), by block
 * of the output, each <tt>on<Block>(c)</tt>, or for the whole output, a WholeOffset; an output
 * block without a part has none (decisions.md [affine-coordinates]).
 *
 * \tparam Parts  the parts, each an OnPath of a vector on one block of the output, or one WholeOffset
 */
template <typename... Parts>
struct AffineOffset
{
    std::tuple<Parts...> parts;  ///< the parts
};

namespace internal
{

template <typename F, typename InnerIn, typename Offset, typename... Constants>
class ConstantAffineFunction;

/** The value and the path of \a T, a value placed on one block by on() or on each repetition by
 * onEach().
 */
template <typename T>
struct OnPathParts
{};

/** An OnPath. */
template <typename X, typename Path, typename Selection>
struct OnPathParts<OnPath<X, Path, Selection>>
{
    using Value = X;        ///< the value placed
    using PathType = Path;  ///< the path it is placed on, a tag or a TagPath
    /// whether it is <tt>on<Name>(H)</tt> of one tag and no selection, which a model with a function takes
    static constexpr bool Plain =
        std::is_same_v<Selection, NoSelection> && std::is_same_v<AsTagPath<Path>, TagPath<PathTag<Path>>>;
    /// whether it selects nothing, as an offset() part does, by a tag or, which offset() refuses, a path
    static constexpr bool Unselected = std::is_same_v<Selection, NoSelection>;
};

/** An OnEach. */
template <typename X, typename Path, typename Selection>
struct OnPathParts<OnEach<X, Path, Selection>>
{
    using Value = X;                           ///< the value placed
    using PathType = Path;                     ///< the path of the repeated block, a tag or a TagPath
    static constexpr bool Plain = false;       ///< only a model without a function takes it
    static constexpr bool Unselected = false;  ///< never an offset() part
};

/** \returns true, and refuses at compile time a part \a T, one of \a Parts, placed by on() or onEach() of several
 * arguments, which build a %Gaussian that only a Product and additiveNoise() place (decisions.md [zero-mean-gaussians])
 */
template <typename... Parts>
consteval bool
refusesPlacedArguments()
{
    static_assert(
        (!isPlacedArguments<std::remove_cvref_t<Parts>> && ...),
        "on<Path>() and onEach<Path>() of several arguments build a Gaussian, which a Product and additiveNoise() "
        "place; this call takes one value placed by path ([zero-mean-gaussians])"
    );
    return true;
}

/** Whether \a T is a constant item of affine(), <tt>on<Name>(H)</tt> or <tt>onEach<Block>(H)</tt>,
 * or either of a selection: a matrix placed on an input, dense or diagonal.
 */
template <typename T>
inline constexpr bool isConstantItem = false;

/** An OnPath of a matrix is one. */
template <typename X, typename Path, typename Selection>
inline constexpr bool isConstantItem<OnPath<X, Path, Selection>> = MatrixExpression<X> || DiagonalExpression<X>;

/** An OnEach of a matrix is one. */
template <typename X, typename Path, typename Selection>
inline constexpr bool isConstantItem<OnEach<X, Path, Selection>> = MatrixExpression<X> || DiagonalExpression<X>;

/** Whether \a T is an offset() part of a block, <tt>on<Block>(c)</tt>. */
template <typename T>
inline constexpr bool isOffsetPart = [] {
    if constexpr (isConstantItem<T>)
    {
        return OnPathParts<T>::Unselected && MatrixExpression<typename OnPathParts<T>::Value>;
    }
    else
    {
        return false;
    }
}();

/** Whether \a T is an AffineOffset. */
template <typename T>
inline constexpr bool isAffineOffset = false;

/** An AffineOffset is one. */
template <typename... Parts>
inline constexpr bool isAffineOffset<AffineOffset<Parts...>> = true;

/** \returns \a item as the tuple of the names it gives affine() at each point: its tag for a
 * path value, and nothing for a constant item or an offset
 */
template <typename Item>
[[nodiscard]] consteval auto
pointNameOf(Item const *)
{
    if constexpr (PathValue<Item>)
    {
        return std::tuple<PathTag<PathOf<Item>>>{};
    }
    else
    {
        return std::tuple<>{};
    }
}

/** \returns the constant item \a item of affine() with a diagonal matrix made the dense matrix it
 * is, since the columns of \f$ H \f$ are read as a dense block, and \a item itself otherwise
 */
template <template <typename, typename, typename> typename Placed, typename X, typename Path, typename Selection>
[[nodiscard]] auto
denseConstant(Placed<X, Path, Selection> const & item)
{
    if constexpr (!DiagonalExpression<X>)
    {
        return item;
    }
    else if constexpr (std::is_same_v<Selection, NoSelection>)
    {
        return Placed<typename X::DenseMatrixType, Path, Selection>{item.value.toDenseMatrix()};
    }
    else
    {
        return Placed<typename X::DenseMatrixType, Path, Selection>{item.value.toDenseMatrix(), item.selection};
    }
}

/** \returns \a item as the tuple of the constant items it gives affine() */
template <typename Item>
[[nodiscard]] auto
constantOf(Item const & item)
{
    if constexpr (isConstantItem<Item>)
    {
        return std::tuple{denseConstant(item)};
    }
    else
    {
        return std::tuple<>{};
    }
}

/** \returns \a item as the tuple of the offsets it gives affine() */
template <typename Item>
[[nodiscard]] auto
offsetOf(Item const & item)
{
    if constexpr (isAffineOffset<Item>)
    {
        return std::tuple<Item>{item};
    }
    else
    {
        return std::tuple<>{};
    }
}

/** Whether the item \a Item of affine() names its input by one tag: a path value of one tag, or a
 * constant item or an offset part placed on one tag.
 */
template <typename Item>
[[nodiscard]] consteval bool
namedByOneTag()
{
    if constexpr (PathValue<Item>)
    {
        return std::is_same_v<PathOf<Item>, TagPath<PathTag<PathOf<Item>>>>;
    }
    else
    {
        return true;
    }
}

/** The Affine of the names in the tuple \a Names. */
template <typename Names>
struct AffineOfNames;

/** Of a tuple of names. */
template <typename... Names>
struct AffineOfNames<std::tuple<Names...>>
{
    using type = Affine<Names...>;  ///< the named argument
};

}  // namespace internal

/** \ingroup Models
 * \brief affine() with constant items (decisions.md [affine-coordinates]): the names \a Points,
 * whose coefficient the function gives at each point, and the constant items \a Constants, each
 * <tt>on<Name>(H)</tt>, a matrix over every row of the output for the input \a Name, which the
 * function does not read, with the offset \a Offset. measurementModel() and processModel() read
 * each constant item's input as an affine one and add \f$ \sum_k H_k x_k + c \f$ to the function's
 * value (internal::ConstantAffineFunction).
 */
template <typename Points, typename Offset, typename... Constants>
struct AffineConstants;

/** Of the names \a Points. */
template <typename... Points, typename Offset, typename... Constants>
struct AffineConstants<Affine<Points...>, Offset, Constants...>
{
    /// the constant items' names, as a tuple
    using ConstantNames = std::tuple<internal::PathTag<typename internal::OnPathParts<Constants>::PathType>...>;

    /// the affine() of the model the factories make: every name, the constant ones last
    using AllNames = Affine<Points..., internal::PathTag<typename internal::OnPathParts<Constants>::PathType>...>;

    /// whether every constant item is <tt>on<Name>(H)</tt> of one input, which a model with a function takes
    static constexpr bool PlainConstants = (internal::OnPathParts<Constants>::Plain && ... && true);

    /// whether no item is a path value, so that a model without a function takes it
    static constexpr bool NoPoints = sizeof...(Points) == 0;

    /// whether the offset has no part
    static constexpr bool NoOffset = std::is_same_v<Offset, AffineOffset<>>;

    /// the function the factories make of \a F, which reads \a InnerIn
    template <typename F, typename InnerIn>
    using FunctionOf = internal::ConstantAffineFunction<F, InnerIn, Offset, Constants...>;

    std::tuple<Constants...> constants;  ///< the constant items
    Offset offset;                       ///< the offset
};

/** \ingroup Models
 * \brief The names of a model's affine() whose Jacobian is the same at every point of one call
 * (decisions.md [affine-coordinates]): a coefficient \f$ H \f$ known only at the call, which depends on
 * a sure input or on a process model's step, so the function is asked for it once per call and the
 * method reads it for every point. affine() makes it of its shared() items.
 *
 * \tparam Names  the names, each one of affine()'s
 */
template <typename... Names>
struct SharedJacobians
{
    static constexpr std::size_t Count = sizeof...(Names);  ///< the number of names
};

/** \ingroup Models
 * \brief An item of affine(), <tt>shared(path<Name>)</tt>: the input \a Name, in which the
 * function is affine with a Jacobian that is the same at every point of one call (SharedJacobians).
 *
 * \tparam Name  the name, a tag of the model's reads()
 */
template <typename Name>
struct SharedItem
{};

/** \ingroup Marks
 * \returns the item of affine() that says the function is affine in the input named by \a path, a
 * path value of one tag, with a Jacobian that is the same at every point of one call:
 * <tt>affine(path<Velocity>, shared(path<Scale>))</tt>
 */
template <PathValue P>
[[nodiscard]] SharedItem<internal::PathTag<internal::PathOf<P>>>
shared(P const &)
{
    static_assert(
        std::is_same_v<internal::PathOf<P>, TagPath<internal::PathTag<internal::PathOf<P>>>>,
        "shared(path<Name>) names an input of the model by the one tag it is read under in reads()"
    );
    return {};
}

namespace internal
{

/** Whether \a T is a shared() item of affine(). */
template <typename T>
inline constexpr bool isSharedItem = false;

/** A SharedItem is one. */
template <typename Name>
inline constexpr bool isSharedItem<SharedItem<Name>> = true;

/** \returns \a item as the tuple of the shared names it gives affine() */
template <typename Item>
[[nodiscard]] consteval auto
sharedNameOf(Item const *)
{
    if constexpr (isSharedItem<Item>)
    {
        return []<typename Name>(SharedItem<Name> const *) consteval {
            return std::tuple<Name>{};
        }(static_cast<Item const *>(nullptr));
    }
    else
    {
        return std::tuple<>{};
    }
}

/** The SharedJacobians of the names in the tuple \a Names. */
template <typename Names>
struct SharedJacobiansOf;

/** Of a tuple of names. */
template <typename... Names>
struct SharedJacobiansOf<std::tuple<Names...>>
{
    using type = SharedJacobians<Names...>;  ///< the named argument
};

/** affine() with shared() items: the affine() of every name, \a AffineArgument, and the names shared,
 * \a Shared, which measurementModel() and processModel() give the model as two named arguments.
 */
template <typename AffineArgument, typename Shared>
struct AffineWithShared
{
    AffineArgument affine;  ///< the affine(), shared names among its own
    Shared shared;          ///< the names shared, a SharedJacobians
};

/** Whether \a T is an AffineWithShared. */
template <typename T>
inline constexpr bool isAffineWithShared = false;

/** An AffineWithShared is one. */
template <typename AffineArgument, typename Shared>
inline constexpr bool isAffineWithShared<AffineWithShared<AffineArgument, Shared>> = true;

/** Whether the names \a Shared, a SharedJacobians, include \a Name; none do of NoNamedArgument. */
template <typename Shared, typename Name>
inline constexpr bool sharedNames = false;

/** Of a SharedJacobians. */
template <typename... Names, typename Name>
inline constexpr bool sharedNames<SharedJacobians<Names...>, Name> = (std::is_same_v<Names, Name> || ... || false);

/** Whether the columns of the function \a F's Jacobian in the input named \a Name are a constant
 * item's of affine() (internal::ConstantAffineFunction), the same at every point of every call.
 */
template <typename F, typename Name>
inline constexpr bool constantColumns = requires { requires F::template ConstantColumns<Name>; };

}  // namespace internal

/** \ingroup Models
 * \brief affine() of one matrix, \f$ F \f$ or \f$ H \f$ over the whole state, which a model
 * without a function and without tags takes as its whole map (decisions.md [whole-state-models]).
 *
 * \tparam Matrix  the matrix, a plain Eigen matrix
 */
template <typename Matrix>
struct AffineMatrix
{
    Matrix matrix;  ///< the matrix
};

/** \ingroup NamedArguments
 * \returns the affine() of the matrix \a matrix over the whole state, for a model without a
 * function: <tt>processModel(affine(F), additiveNoise(Q))</tt> or
 * <tt>measurementModel(affine(H), additiveNoise(R))</tt>
 */
template <MatrixExpression Matrix>
[[nodiscard]] AffineMatrix<typename Matrix::PlainObject>
affine(Matrix const & matrix)
{
    return {matrix};
}

/** \ingroup NamedArguments
 * \returns the offset() of affine(): the constant term \f$ c \f$ by block of the output, each part
 * <tt>on<Block>(c)</tt> a vector over the block's differences
 */
template <typename... Parts>
    requires(sizeof...(Parts) > 0 && ((internal::isOffsetPart<Parts> || internal::isPlacedArguments<Parts>) && ...))
[[nodiscard]] AffineOffset<Parts...>
offset(Parts const &... parts)
{
    static_assert(internal::refusesPlacedArguments<Parts...>());
    static_assert(
        (internal::OnPathParts<Parts>::Plain && ...),
        "offset() places each part on a block of the output by its one tag, on<Block>(c)"
    );
    static_assert(
        internal::distinctTypes<internal::PathTag<typename internal::OnPathParts<Parts>::PathType>...>(),
        "offset() gives each block of the output one part"
    );
    return {{parts...}};
}

/** \ingroup NamedArguments
 * \returns the offset() of affine() for the whole output: the vector \a c over its differences
 */
template <MatrixExpression C>
[[nodiscard]] AffineOffset<WholeOffset<typename C::PlainObject>>
offset(C const & c)
{
    return {{WholeOffset<typename C::PlainObject>{c}}};
}

/** \ingroup NamedArguments
 * \returns the affine() named argument of \a items with constant items among them (decisions.md
 * [affine-coordinates]): each path value <tt>path<Name></tt> an input whose coefficient the function
 * gives at each point, each <tt>on<Name>(H)</tt> an input the function does not read, whose columns
 * are the matrix \f$ H \f$ over every row of the output, and at most one offset(), the constant term.
 *
 * \code
 * affine(path<Velocity>, on<Bias>(Hb), offset(on<Range>(cr), on<Bearing>(cb)))
 * \endcode
 */
template <typename... Items>
    requires(
        !(PathValue<Items> && ...)
        && ((PathValue<Items> || internal::isConstantItem<Items> || internal::isAffineOffset<Items>
             || internal::isSharedItem<Items> || internal::isPlacedArguments<Items>)
            && ...)
    )
[[nodiscard]] auto
affine(Items const &... items)
{
    static_assert(internal::refusesPlacedArguments<Items...>());
    using SharedNames = decltype(std::tuple_cat(internal::sharedNameOf(static_cast<Items const *>(nullptr))...));
    using PointNames = decltype(std::tuple_cat(
        internal::pointNameOf(static_cast<Items const *>(nullptr))...,
        internal::sharedNameOf(static_cast<Items const *>(nullptr))...
    ));
    auto constants = std::tuple_cat(internal::constantOf(items)...);
    auto offsets = std::tuple_cat(internal::offsetOf(items)...);
    static_assert(std::tuple_size_v<decltype(offsets)> <= 1, "affine() takes one offset()");
    static_assert(
        (internal::namedByOneTag<Items>() && ...),
        "affine() names an input of the model by the one tag it is read under in reads(), never by a path into the "
        "state"
    );
    static_assert(
        []<typename... Points, typename... Constants>(std::tuple<Points...> *, std::tuple<Constants...> *) {
            return internal::
                distinctTypes<Points..., internal::PathTag<typename internal::OnPathParts<Constants>::PathType>...>();
        }(static_cast<PointNames *>(nullptr), static_cast<decltype(constants) *>(nullptr)),
        "affine() gives each input one item, path<Name> or on<Name>(H)"
    );
    using Points = typename internal::AffineOfNames<PointNames>::type;
    auto offset = [&] {
        if constexpr (std::tuple_size_v<decltype(offsets)> == 0)
        {
            return AffineOffset<>{};
        }
        else
        {
            return std::get<0>(offsets);
        }
    }();
    auto const base = [&] {
        if constexpr (std::tuple_size_v<decltype(constants)> == 0 && std::tuple_size_v<decltype(offsets)> == 0)
        {
            return Points{};
        }
        else
        {
            return std::apply(
                [&](auto &... c) {
                    return AffineConstants<Points, decltype(offset), std::remove_cvref_t<decltype(c)>...>{
                        {std::move(c)...},
                        std::move(offset)
                    };
                },
                constants
            );
        }
    }();
    if constexpr (std::tuple_size_v<SharedNames> == 0)
    {
        return base;
    }
    else
    {
        using Shared = typename internal::SharedJacobiansOf<SharedNames>::type;
        return internal::AffineWithShared<std::remove_cvref_t<decltype(base)>, Shared>{base, Shared{}};
    }
}

namespace internal
{

/** Whether \a T is a GaussianMixtureParams, so additive noise has several components. */
template <typename T>
inline constexpr bool isGaussianMixture = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Scalar, typename Space, typename Allocator>
inline constexpr bool isGaussianMixture<GaussianMixtureParams<Space, Scalar, Allocator>>{true};
/// \endcond

/** Whether \a T, a part of additiveNoise() as held, is a covariance alone: zero-mean %Gaussian
 * noise over the differences of what it covers, whose space the model's output gives. A Variance or a
 * StandardDeviation is one, a diagonal sized by what it covers (decisions.md [zero-mean-gaussians]).
 */
template <typename T>
inline constexpr bool isNoiseCovariance = CovarianceExpression<T> || VarianceArgument<T>;

/** Whether \a T places a covariance alone by tag path, <tt>on<Path>(R)</tt> or <tt>onEach<Path>(R)</tt>. */
template <typename T>
inline constexpr bool placesCovariance = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename X, typename Path, typename Selection>
inline constexpr bool placesCovariance<OnPath<X, Path, Selection>> = isNoiseCovariance<X>;

template <typename X, typename Path, typename Selection>
inline constexpr bool placesCovariance<OnEach<X, Path, Selection>> = isNoiseCovariance<X>;
/// \endcond

/** Whether \a T, a part of additiveNoise(), is placed by tag path with on() or onEach(): a
 * distribution or a covariance.
 */
template <typename T>
inline constexpr bool isPlacedNoise =
    isPlacedFactor<std::remove_cvref_t<T>> || placesCovariance<std::remove_cvref_t<T>>;

/** \returns true, and refuses at compile time the part \a T of additiveNoise(), or the value it places, where it is
 * a bare scalar or vector (checkZeroMeanArgument())
 */
template <typename T>
consteval bool
checkNoiseValue()
{
    using Part = std::remove_cvref_t<T>;
    if constexpr (requires { typename OnPathParts<Part>::PathType; })
    {
        return checkZeroMeanArgument<std::remove_cvref_t<typename OnPathParts<Part>::Value>>();
    }
    else
    {
        return checkZeroMeanArgument<Part>();
    }
}

/** Whether the part \a T of additiveNoise() places a mixture, which a product of factors cannot
 * hold.
 */
template <typename T>
inline constexpr bool placesMixture = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename X, typename Path, typename Selection>
inline constexpr bool placesMixture<OnPath<X, Path, Selection>> = isGaussianMixture<std::remove_cvref_t<X>>;

template <typename X, typename Path, typename Selection>
inline constexpr bool placesMixture<OnEach<X, Path, Selection>> = isGaussianMixture<std::remove_cvref_t<X>>;
/// \endcond

}  // namespace internal

/** \ingroup Models
 * \brief Noise added to a model's output, \f$ z = h(x) \boxplus v \f$, as additiveNoise() declares
 * it (decisions.md [additive-noise], [model-arguments]): the function is transformed once, and the
 * noise only widens and shifts the result.
 *
 * One unplaced part covers the whole output space: a covariance matrix \f$ R \f$ over the output's
 * differences, or a Variance or a StandardDeviation, zero-mean %Gaussian noise, as additive noise nearly always is
 * (decisions.md [zero-mean-gaussians]); a GaussianParams or a
 * GaussianMixtureParams over them, such as a biased sensor's or a narrow inlier and a wide outlier
 * component; or a const reference to one that outlives the model. A bare scalar or vector is refused at compile
 * time. Parts placed by tag path, <tt>on<Range>(r)</tt> and <tt>onEach<Offsets>(r)</tt>, each a covariance, a
 * Variance, a StandardDeviation, a GaussianParams, or the arguments of one, <tt>on<Range>(bias, r)</tt>, are
 * independent Gaussians on blocks of the output, placed in its space instance when the model meets
 * a state, as the factors of a Product are (decisions.md [product-factors]); a placed mixture is
 * refused. A covariance has no space of its own, so a model whose output space would come from its
 * noise measures in a Linear sized by its function's result instead.
 *
 * \tparam Parts  the parts, as given
 *
 * \sa additiveNoise(), ContinuousNoise
 */
template <typename... Parts>
class AdditiveNoise
{
    static_assert(sizeof...(Parts) > 0, "additiveNoise() takes a distribution, or parts placed by tag path");
    static_assert((internal::checkNoiseValue<Parts>() && ...));
    static_assert(
        (internal::isPlacedNoise<Parts> && ...) || (sizeof...(Parts) == 1 && !(internal::isPlacedNoise<Parts> || ...)),
        "additiveNoise() with no placement covers the whole output space, so it takes one distribution alone; place "
        "each part with on<Path>() or onEach<Path>() to give several"
    );
    static_assert(
        (!internal::placesMixture<std::remove_cvref_t<Parts>> && ...),
        "a mixture is additive noise over the whole output space, unplaced; a placed part is one Gaussian"
    );

public:

    /// whether the parts are placed by tag path, and so become one Gaussian in the output space
    static constexpr bool Placed = (internal::isPlacedNoise<Parts> || ...);

    /** The one unplaced distribution's type, unqualified, or the covariance's. */
    using Distribution = std::remove_cvref_t<std::tuple_element_t<0, std::tuple<Parts...>>>;

    /// whether the one unplaced part is a covariance alone, zero-mean noise with no space of its own
    static constexpr bool ZeroMean = !Placed && internal::isNoiseCovariance<Distribution>;

    /// whether the one unplaced part is a distribution, whose space a model's output may take
    static constexpr bool HasOwnSpace = !Placed && !ZeroMean;

    /** The noise of \a parts. */
    explicit AdditiveNoise(Parts... parts)
        : m_parts{std::forward<Parts>(parts)...}
    {}

    /** \returns the parts, as given */
    [[nodiscard]] std::tuple<Parts...> const &
    parts() const
    {
        return m_parts;
    }

    /** \returns the one unplaced distribution, or covariance, over the whole output space */
    [[nodiscard]] Distribution const &
    distribution() const &
        requires(!Placed)
    {
        return std::get<0>(m_parts);
    }

    /** \returns the one unplaced distribution of a temporary noise: moved out where it is held by
     * copy, the reference where it is held by one, so that a reference bound to
     * <tt>model.noise().distribution()</tt> lives as long as the result and never dangles
     */
    [[nodiscard]] std::tuple_element_t<0, std::tuple<Parts...>>
    distribution() &&
        requires(!Placed)
    {
        return std::get<0>(std::move(m_parts));
    }

private:

    std::tuple<Parts...> m_parts;  ///< the parts
};

/** \ingroup Models
 * \brief Additive noise that depends on a mode axis, one %Gaussian per value of it, as
 * <tt>additiveNoise(byMode<Axis>(when<Value>(gaussian), ...))</tt> declares it (decisions.md
 * [by-mode], [imm]): the Markov outlier model, in which a sensor's outlier state is a mode of the
 * target that persists as the mode chain says.
 *
 * A filter whose state has the mode axis \a Axis, such as an ImmFilter whose mode space has it,
 * updates each mode with the %Gaussian its value in \a Axis names, components(), and reweights the
 * mode by that %Gaussian's likelihood; the chain gives the probabilities. A filter whose state has no
 * mode space, such as a KalmanFilter or a GaussianMixtureFilter, reads it as the mixture of the
 * %Gaussians with the weights given to the alternatives, an outlier rate independent from one
 * measurement to the next: the memoryless outlier model. Given no weights, such a filter refuses it
 * at compile time. A filter whose state has a mode space without \a Axis refuses it at compile time.
 * So one measurement serves a filter with mixture noise and the IMM. The weights should match the
 * chain's stationary probabilities on \a Axis, for the two readings to describe one sensor.
 *
 * \tparam Axis      the path to the mode axis, a tag or a TagPath
 * \tparam Part      the %Gaussians as a mixture, in the order of the axis's values
 * \tparam Weighted  whether the alternatives were given weights
 *
 * \sa byMode(), additiveNoise(), ImmFilter
 */
template <typename Axis, typename Part, bool Weighted>
class ModeNoise : public AdditiveNoise<Part>
{
public:

    using ModeAxisType = Axis;  ///< the path to the mode axis whose values the components are

    /** \a components, one %Gaussian per value of the mode axis, in order, as a mixture. */
    explicit ModeNoise(Part components)
        : AdditiveNoise<Part>{std::move(components)}
    {}

    /** \returns the %Gaussians, one per value of the mode axis, in order, as a mixture whose weights are
     * the alternatives' (equal, if they were given none)
     */
    [[nodiscard]] Part const &
    components() const
    {
        return AdditiveNoise<Part>::distribution();
    }

    /// whether the alternatives were given weights, which a filter without the mode axis reads them by
    static constexpr bool HasWeights = Weighted;
};

namespace internal
{

/** Whether \a T is a GaussianParams, which noise by mode axis takes per value. */
template <typename T>
inline constexpr bool isModeNoiseGaussian = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Space_, typename Scalar_>
inline constexpr bool isModeNoiseGaussian<GaussianParams<Space_, Scalar_>> = true;

/// \endcond

/** Whether \a T, however qualified, is a value of the axis's noise that additiveNoise(byMode<Axis>(...)) takes: a
 * GaussianParams, a zero-mean covariance, dense or diagonal, or a Variance or a StandardDeviation [by-mode].
 */
template <typename T>
concept ModeNoisePart =
    isModeNoiseGaussian<std::remove_cvref_t<T>> || CovarianceExpression<std::remove_cvref_t<T>> || VarianceArgument<T>;

/** \returns the difference coordinates at compile time of \a T, a ModeNoisePart: a GaussianParams's, a covariance's
 * rows, or the entries of a Variance or a StandardDeviation of a vector, Eigen::Dynamic where only a run time knows,
 * and 0 for one of a scalar, which sizes nothing
 */
template <typename T>
[[nodiscard]] consteval int
modeNoisePartRows()
{
    using Part = std::remove_cvref_t<T>;
    if constexpr (isModeNoiseGaussian<Part>)
    {
        return valueDimensionAtCompileTime<DifferenceSpace<typename Part::SpaceType>>;
    }
    else if constexpr (VarianceArgument<Part>)
    {
        if constexpr (holdsScalar<Part>)
        {
            return 0;
        }
        else
        {
            return std::remove_cvref_t<decltype(std::declval<Part const &>().value)>::RowsAtCompileTime;
        }
    }
    else
    {
        return Part::RowsAtCompileTime;
    }
}

/** \returns the difference coordinates of \a part, a ModeNoisePart that sizes the noise (modeNoisePartRows() is not
 * 0)
 */
template <typename T>
[[nodiscard]] Eigen::Index
modeNoisePartSize(T const & part)
{
    if constexpr (isModeNoiseGaussian<T>)
    {
        return Emrys::differenceDimension(part.space());
    }
    else if constexpr (VarianceArgument<T>)
    {
        return Eigen::Index(part.value.size());
    }
    else
    {
        return Eigen::Index(part.rows());
    }
}

/** The scalar of \a T, a ModeNoisePart. */
template <typename T>
struct ModeNoisePartScalarOf
{
    /// A %Gaussian's or a covariance's scalar.
    using type = typename std::remove_cvref_t<T>::Scalar;
};

/// \cond INTERNAL_SPECIALIZATIONS
template <VarianceArgument T>
struct ModeNoisePartScalarOf<T>
{
    using type = VarianceScalar<T>;  ///< the scalar the Variance or the StandardDeviation holds
};

/// \endcond

/** \returns the alternatives of \a noise, one %Gaussian per value of its axis, as a mixture of \a NoiseGaussian over
 * \a space in the axis's order, with their weights, or equal ones. An alternative that is not a NoiseGaussian is the
 * zero-mean one over \a space of its covariance or its spread, whose size it must have, which is asserted.
 */
template <typename NoiseGaussian, typename P, typename... Alternatives>
[[nodiscard]] auto
modeNoiseMixture(ByMode<P, Alternatives...> const & noise, typename NoiseGaussian::SpaceType const & space)
{
    using Scalar = typename NoiseGaussian::Scalar;
    auto mixture = GaussianMixtureParams<typename NoiseGaussian::SpaceType, Scalar>{space};
    Eigen::Index const values = noise.values();
    mixture.reserve(values);
    for (Eigen::Index v = 0; v < values; ++v)
    {
        Scalar logWeight = -std::log(Scalar(values));
        if constexpr (ByMode<P, Alternatives...>::Weighted)
        {
            logWeight = std::log(Scalar(noise.weightFor(v)));
        }
        noise.visit(v, [&]<typename Part>(Part const & part) {
            if constexpr (isModeNoiseGaussian<Part>)
            {
                static_assert(
                    std::is_same_v<Part, NoiseGaussian>,
                    "additiveNoise(byMode<Axis>(...)) takes one GaussianParams type for every value of the axis"
                );
                mixture.add(logWeight, part);
            }
            else
            {
                if constexpr (modeNoisePartRows<Part>() != 0)
                {
                    EMRYS_FILTER_ASSERT(
                        modeNoisePartSize(part) == Emrys::differenceDimension(space)
                        && "each value's noise of additiveNoise(byMode<Axis>(...)) has as many rows as the others"
                    );
                }
                mixture.add(logWeight, part);
            }
        });
    }
    return mixture;
}

/** What modeNoiseRows() returns where the values' noise fixes different rows. */
inline constexpr int modeNoiseRowsDisagree = -2;

/** \returns the rows at compile time of noise by mode axis whose values' noise has \a rows each
 * (modeNoisePartRows()): those any value fixes, Eigen::Dynamic if none fixes them, 0 if none sizes the noise, and
 * modeNoiseRowsDisagree if two fix different rows
 */
template <std::size_t N>
[[nodiscard]] consteval int
modeNoiseRows(std::array<int, N> const & rows)
{
    int common = 0;
    for (int const r : rows)
    {
        if (r == 0 || r == Eigen::Dynamic)
        {
            common = common == 0 ? r : common;
        }
        else if (common == 0 || common == Eigen::Dynamic)
        {
            common = r;
        }
        else if (common != r)
        {
            return modeNoiseRowsDisagree;
        }
    }
    return common;
}

/** \returns the noise of the first value of \a alternatives, the alternatives of a ByMode, that is a GaussianParams */
template <std::size_t I = 0, typename Alternatives>
[[nodiscard]] auto const &
firstModeNoiseGaussian(Alternatives const & alternatives)
{
    if constexpr (isModeNoiseGaussian<std::remove_cvref_t<decltype(std::get<I>(alternatives).part())>>)
    {
        return std::get<I>(alternatives).part();
    }
    else
    {
        return firstModeNoiseGaussian<I + 1>(alternatives);
    }
}

/** \brief additiveNoise(byMode<Axis>(...)) with a value's noise that is not a GaussianParams, held as given until the
 * measurement model that takes it is made, which builds its ModeNoise (sizedModeNoise()) [by-mode].
 *
 * \tparam Noise  the ByMode given
 */
template <typename Noise>
struct UnsizedModeNoise
{
    Noise noise;  ///< the noise by mode axis, as given
};

/** Whether \a T is an UnsizedModeNoise. */
template <typename T>
inline constexpr bool isUnsizedModeNoise = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Noise>
inline constexpr bool isUnsizedModeNoise<UnsizedModeNoise<Noise>> = true;

/// \endcond

/** \returns the ModeNoise of \a given, noise by mode axis whose values' noise is not all GaussianParams, for a
 * measurement model whose output space before it meets a state is \a Known, or \c void where it is not known
 * (knownOutputType()). The noise is a mixture of one GaussianParams type:
 *
 * - a GaussianParams among the values', over its space;
 * - else over Linear coordinates, as many as the values' covariances or vector spreads have, which must agree, fixed at
 *   compile time where one of them fixes them;
 * - else as many as \a Known has difference coordinates, where they are fixed at compile time.
 *
 * A Variance or a StandardDeviation of a scalar sizes nothing, so noise that is only such spreads is refused at
 * compile time where \a Known does not fix its size.
 */
template <typename Known, typename P, typename... Alternatives>
[[nodiscard]] auto
sizedModeNoise(UnsizedModeNoise<ByMode<P, Alternatives...>> const & given)
{
    using Noise = ByMode<P, Alternatives...>;
    constexpr bool AnyGaussian = (isModeNoiseGaussian<std::remove_cvref_t<typename Alternatives::PartType>> || ...);
    // The rows fixed at compile time by any value's noise, Eigen::Dynamic if none fixes them, and 0 if none sizes it.
    constexpr int PartRows = modeNoiseRows(std::array{modeNoisePartRows<typename Alternatives::PartType>()...});
    static_assert(
        PartRows != modeNoiseRowsDisagree,
        "each value's noise of additiveNoise(byMode<Axis>(...)) has as many rows as the others"
    );
    if constexpr (AnyGaussian)
    {
        auto const & first = firstModeNoiseGaussian(given.noise.alternatives());
        using NoiseGaussian = std::remove_cvref_t<decltype(first)>;
        return ModeNoise<
            P,
            GaussianMixtureParams<typename NoiseGaussian::SpaceType, typename NoiseGaussian::Scalar>,
            Noise::Weighted>{modeNoiseMixture<NoiseGaussian>(given.noise, first.space())};
    }
    else
    {
        constexpr int KnownRows = [] {
            if constexpr (std::is_void_v<Known>)
            {
                return Eigen::Dynamic;
            }
            else
            {
                return valueDimensionAtCompileTime<DifferenceSpace<Known>>;
            }
        }();
        static_assert(
            KnownRows != Eigen::Dynamic || PartRows != 0,
            "a Variance or a StandardDeviation of a scalar sizes no noise, and this measurement model's output space "
            "is "
            "not fixed at compile time: give one value's noise as a vector, StandardDeviation{v}, or as "
            "GaussianParams<Linear<N>>{StandardDeviation{s}} ([by-mode])"
        );
        using Scalar = std::common_type_t<typename ModeNoisePartScalarOf<typename Alternatives::PartType>::type...>;
        // The rows a value's noise fixes, which the model checks against its output space (noiseFits()), else the
        // output space's, else sized at run time; rows that disagree, refused above, are sized at run time too.
        constexpr int Size = PartRows > 0 ? PartRows : KnownRows;
        using NoiseGaussian = GaussianParams<Linear<Size>, Scalar>;
        auto space = Linear<Size>{};
        if constexpr (Size == Eigen::Dynamic)
        {
            Eigen::Index n = 0;
            for (Eigen::Index v = 0; v < Noise::values(); ++v)
            {
                given.noise.visit(v, [&]<typename Part>(Part const & part) {
                    if constexpr (modeNoisePartRows<Part>() != 0)
                    {
                        n = modeNoisePartSize(part);
                    }
                });
            }
            fitValueDimension(space, n);
        }
        return ModeNoise<P, GaussianMixtureParams<Linear<Size>, Scalar>, Noise::Weighted>{
            modeNoiseMixture<NoiseGaussian>(given.noise, space)
        };
    }
}

}  // namespace internal

/** \ingroup NamedArguments
 * \returns the additive noise by mode axis of \a noise, one %Gaussian per value of the axis (see ModeNoise):
 * <tt>additiveNoise(byMode<Sensor>(when<Inlier>(inlier).weight(0.9), when<Outlier>(outlier).weight(0.1)))</tt>
 * [by-mode]. A value's noise is a GaussianParams, or a zero-mean covariance, dense or diagonal, or a Variance or a
 * StandardDeviation: <tt>when<Outlier>(StandardDeviation{10.0})</tt>. Noise given only as GaussianParams is built
 * here; any other is built by the measurement model that takes it, over the model's output space where that is fixed
 * at compile time, and else sized by a value's covariance or vector spread. A spread of a scalar alone sizes nothing,
 * so a model whose output space is not fixed at compile time refuses it at compile time.
 */
template <typename P, typename... Alternatives>
[[nodiscard]] auto
additiveNoise(ByMode<P, Alternatives...> const & noise)
{
    static_assert(
        (internal::ModeNoisePart<typename Alternatives::PartType> && ...),
        "additiveNoise(byMode<Axis>(...)) takes for each value of the axis a GaussianParams, a covariance, or a "
        "Variance or a StandardDeviation, the noise in its modes"
    );
    using Noise = ByMode<P, Alternatives...>;
    if constexpr ((internal::isModeNoiseGaussian<std::remove_cvref_t<typename Alternatives::PartType>> && ...))
    {
        using NoiseGaussian = std::remove_cvref_t<typename Noise::template PartType<0>>;
        auto const & space = std::get<0>(noise.alternatives()).part().space();
        using NoiseMixture = GaussianMixtureParams<typename NoiseGaussian::SpaceType, typename NoiseGaussian::Scalar>;
        return ModeNoise<P, NoiseMixture, Noise::Weighted>{internal::modeNoiseMixture<NoiseGaussian>(noise, space)};
    }
    else
    {
        return internal::UnsizedModeNoise<Noise>{noise};
    }
}

/** \ingroup NamedArguments
 * \returns the additiveNoise() named argument of \a parts (see AdditiveNoise): one covariance, zero-mean
 * noise, or one distribution, either held by copy, or for <tt>std::cref(noise)</tt> by reference to
 * one that must outlive the model, or parts placed by tag path with on<Path>() and onEach<Path>()
 *
 * \code
 * additiveNoise(R)  // zero-mean, R over the output's differences
 * additiveNoise(StandardDeviation{0.5})  // zero-mean, 0.25 times the identity
 * additiveNoise(on<Range>(r), on<Bearing>(b))
 * additiveNoise(on<Range>(bias, r), on<Bearing>(Variance{b}))
 * additiveNoise(onEach<Offsets>(r))
 * additiveNoise(GaussianParams<Linear<2>>{bias, R})
 * additiveNoise(std::cref(mixture))
 * \endcode
 */
template <typename... Parts>
    requires(!internal::isByModePart<Parts> && ...)
[[nodiscard]] AdditiveNoise<typename internal::HeldOf<std::unwrap_ref_decay_t<Parts>>::type...>
additiveNoise(Parts &&... parts)
{
    return AdditiveNoise<typename internal::HeldOf<std::unwrap_ref_decay_t<Parts>>::type...>{
        std::forward<Parts>(parts)...
    };
}

namespace internal
{

/** Whether \a T, a part of continuousNoise(), is a Variance or a StandardDeviation, or places one. */
template <typename T>
inline constexpr bool holdsVarianceArgument = [] {
    using Part = std::remove_cvref_t<T>;
    if constexpr (requires { typename OnPathParts<Part>::PathType; })
    {
        return VarianceArgument<typename OnPathParts<Part>::Value>;
    }
    else
    {
        return VarianceArgument<Part>;
    }
}();

}  // namespace internal

/** \ingroup Models
 * \brief A process model's white-noise spectral density, as continuousNoise() declares it, placed
 * by tag path on blocks of the output and discretized over the step by the model (decisions.md
 * [continuous-time-noise], [model-arguments]): \f$ Q_c \, \Delta t \f$ on each block's differences.
 *
 * Each part is <tt>on<Velocity>(q)</tt> or <tt>onEach<Fleet>(q)</tt>, with \f$ Q_c \f$ a scalar,
 * the density of every axis, or a matrix over the block's differences; one unplaced \f$ Q_c \f$
 * covers the whole output space.
 *
 * \tparam Parts  the parts, as given
 *
 * \sa continuousNoise(), AdditiveNoise
 */
template <typename... Parts>
class ContinuousNoise
{
    static_assert(sizeof...(Parts) > 0, "continuousNoise() takes a spectral density, or parts placed by tag path");
    static_assert(internal::refusesPlacedArguments<Parts...>());
    static_assert(
        (!internal::holdsVarianceArgument<Parts> && ...),
        "continuousNoise() takes spectral densities, a scalar or a matrix of a rate; a Variance or a StandardDeviation "
        "is the spread of a zero-mean Gaussian, which additiveNoise() takes ([zero-mean-gaussians])"
    );
    static_assert(
        (internal::isPlacedByPath<std::remove_cvref_t<Parts>> && ...)
            || (sizeof...(Parts) == 1 && !(internal::isPlacedByPath<std::remove_cvref_t<Parts>> || ...)),
        "continuousNoise() with no placement covers the whole output space, so it takes one spectral density alone; "
        "place each part with on<Path>() or onEach<Path>() to give several"
    );

public:

    /// whether the parts are placed by tag path
    static constexpr bool Placed = (internal::isPlacedByPath<std::remove_cvref_t<Parts>> || ...);

    /** The noise of \a parts. */
    explicit ContinuousNoise(Parts... parts)
        : m_parts{std::move(parts)...}
    {}

    /** \returns the parts, as given */
    [[nodiscard]] std::tuple<Parts...> const &
    parts() const
    {
        return m_parts;
    }

private:

    std::tuple<Parts...> m_parts;  ///< the parts
};

/** \ingroup NamedArguments
 * \returns the continuousNoise() named argument of \a parts (see ContinuousNoise): spectral densities placed
 * by tag path, <tt>continuousNoise(on<Velocity>(q))</tt>, or one for the whole output
 */
template <typename... Parts>
[[nodiscard]] ContinuousNoise<std::remove_cvref_t<Parts>...>
continuousNoise(Parts &&... parts)
{
    return ContinuousNoise<std::remove_cvref_t<Parts>...>{std::forward<Parts>(parts)...};
}

namespace internal
{

/** A built-in process model's noise over a step, as its own closed form gives it: a function
 * <tt>g(outSpace, dt)</tt> of the output space instance and the step, returning \f$ Q \f$ over the
 * output's differences, where continuousNoise() would give only \f$ Q_c \, \Delta t \f$. Internal:
 * the built-in models carry one, and processModel() builds none.
 *
 * \tparam G  the function
 */
template <typename G>
struct DiscreteNoise
{
    G function;  ///< \f$ Q \f$ over the step, as <tt>g(outSpace, dt)</tt>
};

/** Whether \a T is a model, a measurement or a process model: what observe(), propagate(), and the
 * calls that read a model with arguments take. A model type declares <tt>static constexpr bool
 * IsModel = true</tt>.
 */
template <typename T>
inline constexpr bool isModel = requires { requires std::remove_cvref_t<T>::IsModel; };

}  // namespace internal

/** \ingroup Models
 * \brief A measurement model's own \f$ \log p(z \mid x) \f$ at a state point, as logLikelihood()
 * declares it, for the filters that weight points (decisions.md [likelihood-measurements],
 * [model-arguments]): a function <tt>g(inSpace, x, z)</tt> of the model's input space instance, its
 * input vector, and the observation.
 *
 * \tparam G  the function
 *
 * \sa logLikelihood(G)
 */
template <typename G>
struct LogLikelihood
{
    G function;  ///< \f$ \log p(z \mid x) \f$ as <tt>g(inSpace, x, z)</tt>
};

/** \ingroup NamedArguments
 * \returns the logLikelihood() named argument of \a function, <tt>g(inSpace, x, z)</tt> (see LogLikelihood):
 * what a particle or grid filter weights by when the model's noise is not additive, or is not
 * %Gaussian
 */
template <typename G>
    requires(!MatrixExpression<G> && !Space<std::remove_cvref_t<G>>)
[[nodiscard]] LogLikelihood<std::remove_cvref_t<G>>
logLikelihood(G && function)
{
    return {std::forward<G>(function)};
}

/** \ingroup NamedArguments
 * \returns the logLikelihood() named argument of \a function given batched(), which takes every point at
 * once, <tt>g(inSpace, X, z, Y)</tt>, and writes one log-likelihood per column of \c X into \c Y
 * (decisions.md [batched-functions])
 */
template <typename G>
    requires(!MatrixExpression<G> && !Space<std::remove_cvref_t<G>>)
[[nodiscard]] LogLikelihood<internal::BatchedFunction<std::remove_cvref_t<G>>>
logLikelihood(G && function, Batched batched)
{
    return {internal::batchedFunction(std::forward<G>(function), batched)};
}

/** \ingroup Models
 * \brief A draw of the observation that a measurement model known by its likelihood alone makes of
 * a state, as sample() declares it, for simulate() (decisions.md [likelihood-measurements],
 * [model-arguments]): a function <tt>g(inSpace, x, rng)</tt> of the model's input space instance, its
 * input vector, and the caller's generator, returning the observation.
 *
 * \tparam G  the function
 *
 * \sa sample(G)
 */
template <typename G>
struct Sample
{
    G function;  ///< a draw of \f$ z \sim p(z \mid x) \f$ as <tt>g(inSpace, x, rng)</tt>
};

/** \ingroup NamedArguments
 * \returns the sample() named argument of \a function, <tt>g(inSpace, x, rng)</tt> (see Sample): what simulate()
 * draws an observation by for a model known by its likelihood alone, whose logLikelihood() it must
 * agree with
 */
template <typename G>
    requires(!MatrixExpression<G> && !Space<std::remove_cvref_t<G>>)
[[nodiscard]] Sample<std::remove_cvref_t<G>>
sample(G && function)
{
    return {std::forward<G>(function)};
}

/** \ingroup Models
 * \brief A model's output space given by its instance, or computed from the state's space, as
 * outputSpace() declares it (decisions.md [measurement-space-functions], [model-arguments]): for an
 * output with a resizable block, whose size the type does not fix.
 *
 * \tparam X  a Space instance, or a function from the state's space instance to the output's
 *
 * \sa outputSpace(), CountFrom
 */
template <typename X>
struct OutputSpace
{
    /// whether the output space is a function of the state's space
    static constexpr bool Computed = !Space<X>;

    X value;  ///< the instance, or the function

    /** \returns the output space in the state's space \a stateSpace: the instance, or the function's
     * result there
     */
    template <typename StateSpace>
    [[nodiscard]] auto
    in([[maybe_unused]] StateSpace const & stateSpace) const
    {
        if constexpr (Computed)
        {
            static_assert(
                std::invocable<X const &, StateSpace const &>,
                "a model's outputSpace() function takes the state's space instance"
            );
            using Result = std::remove_cvref_t<std::invoke_result_t<X const &, StateSpace const &>>;
            static_assert(Space<Result>, "a model's outputSpace() function returns the output space instance");
            return value(stateSpace);
        }
        else
        {
            return value;
        }
    }
};

/** \ingroup NamedArguments
 * \returns the outputSpace() named argument of \a x (see OutputSpace): the output space instance, or a
 * function of the state's space instance that computes it, such as CountFrom
 */
template <typename X>
    requires(!MatrixExpression<X>)
[[nodiscard]] OutputSpace<std::remove_cvref_t<X>>
outputSpace(X && x)
{
    return {std::forward<X>(x)};
}

/** \ingroup Models
 * \brief The named argument that a process model's function returns the increment of the blocks it writes,
 * made by returnsIncrement() (decisions.md [increment-models], [argument-wrappers]).
 */
struct ReturnsIncrement
{};

/** \ingroup NamedArguments
 * \returns the named argument that the function of the process model it is given to returns the increment
 * \f$ \delta \f$ of the blocks it writes rather than their new values, so that the next state is each written
 * block moved by plus(), \f$ x \boxplus \delta \f$ (decisions.md [increment-models]). The increment is a vector
 * in the differences of the output space, which the function fills from <tt>zeroDifferences<T>(outSpace)</tt>
 * with <tt>diffBlock<Name>(outSpace, d)</tt>; a model that writes one block may return that block's difference
 * vector. The model reads each block it writes, by the same path under the same name, since the increment
 * moves the value read. A Jacobian the function writes, given writesJacobians() beside it, is the
 * increment's, which the library carries through plus(); given writesHessians(), the function writes only
 * blocks whose values and differences are plain (isLinear). Given batched(), the function writes into
 * <tt>values(y)</tt> each point's increment, a column per point in the differences of the output space, and
 * with writesJacobians() the increments' Jacobians. Its affine() is for linear blocks alone, and so then is a
 * Jacobian that affine() names shared().
 *
 * \code
 * auto const attitude = processModel(
 *     []<typename T>(auto const & inSpace, auto const &, auto const & x, double dt) {
 *       DifferenceVector<Attitude, T> const turn = less<Gyro>(block<Gyro>(inSpace, x), block<Bias>(inSpace, x)) * dt;
 *       return turn;
 *     },
 *     returnsIncrement(),
 *     reads(path<Attitude>, path<Bias>, path<Gyro>),
 *     writes(path<Attitude>),
 *     continuousNoise(on<Attitude>(noiseDensity)));
 * \endcode
 */
[[nodiscard]] constexpr ReturnsIncrement
returnsIncrement()
{
    return {};
}

namespace internal
{

/** The kinds of named argument a model takes. */
enum class NamedArgumentKind
{
    reads,
    writes,
    affine,
    sharedJacobians,  ///< internal: the names of affine() whose Jacobian is the same at every point of a call
    additiveNoise,
    continuousNoise,
    logLikelihood,
    sample,
    outputSpace,
    batched,
    writesJacobians,
    returnsIncrement,
    returnsTimeDerivative,
    discreteNoise  ///< internal: a built-in process model's closed-form noise over the step
};

/** Whether the Jacobian of the model \a Model in its input named \a Name is the same at every point
 * of one call: a name its affine() shares (sharedNames), or a constant item's (constantColumns).
 */
template <typename Model, typename Name>
inline constexpr bool sameJacobianAtEachPoint =
    sharedNames<typename Model::template NamedArgumentType<NamedArgumentKind::sharedJacobians>, Name> || [] {
        if constexpr (requires { typename Model::FunctionType; })
        {
            return constantColumns<typename Model::FunctionType, Name>;
        }
        else
        {
            return false;
        }
    }();

/** The kind of the named argument type \a T, or nothing for a type that is no named argument. */
template <typename T>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind = std::nullopt;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Items>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<Reads<Items...>>{NamedArgumentKind::reads};

template <typename... Paths>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<Writes<Paths...>>{NamedArgumentKind::writes};

template <typename Paths, typename Out>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<WritesAs<Paths, Out>>{NamedArgumentKind::writes};

template <typename... Items>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<WritesItems<Items...>>{NamedArgumentKind::writes};
/// \endcond

/** Whether \a T is a WritesItems, the writes() of a process model with a selection or a name of its own. */
template <typename T>
inline constexpr bool isWritesItems = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Items>
inline constexpr bool isWritesItems<WritesItems<Items...>> = true;

template <typename... Names>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<Affine<Names...>>{NamedArgumentKind::affine};

template <typename Points, typename Offset, typename... Constants>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<AffineConstants<Points, Offset, Constants...>>{
    NamedArgumentKind::affine
};

template <typename Matrix>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<AffineMatrix<Matrix>>{NamedArgumentKind::affine};

template <typename AffineArgument, typename Shared>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<AffineWithShared<AffineArgument, Shared>>{
    NamedArgumentKind::affine
};

template <typename... Names>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<SharedJacobians<Names...>>{
    NamedArgumentKind::sharedJacobians
};

template <typename... Parts>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<AdditiveNoise<Parts...>>{
    NamedArgumentKind::additiveNoise
};

template <typename Axis, typename Part, bool Weighted>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<ModeNoise<Axis, Part, Weighted>>{
    NamedArgumentKind::additiveNoise
};

template <typename Noise>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<UnsizedModeNoise<Noise>>{
    NamedArgumentKind::additiveNoise
};

template <typename... Parts>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<ContinuousNoise<Parts...>>{
    NamedArgumentKind::continuousNoise
};

template <typename G>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<LogLikelihood<G>>{NamedArgumentKind::logLikelihood};

template <typename G>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<Sample<G>>{NamedArgumentKind::sample};

template <typename X>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<OutputSpace<X>>{NamedArgumentKind::outputSpace};

template <typename G>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<DiscreteNoise<G>>{NamedArgumentKind::discreteNoise};

template <>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<Batched>{NamedArgumentKind::batched};

template <>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<WritesJacobians>{
    NamedArgumentKind::writesJacobians
};

template <>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<ReturnsIncrement>{
    NamedArgumentKind::returnsIncrement
};

template <typename Step>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<ReturnsTimeDerivative<Step>>{
    NamedArgumentKind::returnsTimeDerivative
};

// writesHessians() is writesJacobians() with the Hessians too, so it takes its place.
template <>
inline constexpr std::optional<NamedArgumentKind> namedArgumentKind<WritesHessians>{NamedArgumentKind::writesJacobians};
/// \endcond

/** Whether \a T is a named argument a model takes. */
template <typename T>
concept NamedArgument = namedArgumentKind<std::remove_cvref_t<T>>.has_value();

/** Whether \a T is an AdditiveNoise. */
template <typename T>
inline constexpr bool isAdditiveNoise = namedArgumentKind<std::remove_cvref_t<T>> == NamedArgumentKind::additiveNoise;

/** The path to the mode axis whose values the components of the additive noise \a Noise are, as
 * \c type: a ModeNoise's axis, or \c void for other noise.
 */
template <typename Noise>
struct NoiseModeAxisOf
{
    /** no mode axis */
    using type = void;
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Axis, typename Part, bool Weighted>
struct NoiseModeAxisOf<ModeNoise<Axis, Part, Weighted>>
{
    using type = Axis;  ///< the noise's mode axis
};

/// \endcond

/** Whether the additive noise \a Noise is by mode axis with alternatives given no weights, which only a
 * filter that tracks the axis can read.
 */
template <typename Noise>
inline constexpr bool isUnweightedModeNoise = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Axis, typename Part>
inline constexpr bool isUnweightedModeNoise<ModeNoise<Axis, Part, false>> = true;

/// \endcond

/** The path to the mode axis whose values the components of the additive noise \a Noise are, or
 * \c void (see NoiseModeAxisOf).
 */
template <typename Noise>
using NoiseModeAxis = typename NoiseModeAxisOf<Noise>::type;

/** What holds a named argument's place in a NamedArgumentSet that lacks it. */
struct NoNamedArgument
{};

/** The named arguments \a NamedArguments given to a model, each at most once, found by kind. */
template <typename... NamedArguments>
struct NamedArgumentSet
{
    static_assert(
        (NamedArgument<NamedArguments> && ...),
        "a model takes its function and then its named arguments, in any order: reads(), writes(), affine(), "
        "additiveNoise(), continuousNoise(), logLikelihood(), sample(), outputSpace(), batched(), "
        "writesJacobians() or writesHessians(), returnsIncrement(), and returnsTimeDerivative()"
    );

    /** The kinds given, in order. */
    static constexpr std::array<NamedArgumentKind, sizeof...(NamedArguments)> kinds{
        *namedArgumentKind<std::remove_cvref_t<NamedArguments>>...
    };

    /** \returns the position of the named argument of kind \a kind, or the number of named arguments if none is */
    [[nodiscard]] static consteval std::size_t
    position(NamedArgumentKind kind)
    {
        for (std::size_t i = 0; i < kinds.size(); ++i)
        {
            if (kinds[i] == kind)
            {
                return i;
            }
        }
        return kinds.size();
    }

    /** \returns whether every kind is given at most once */
    [[nodiscard]] static consteval bool
    distinct()
    {
        for (std::size_t i = 0; i < kinds.size(); ++i)
        {
            for (std::size_t j = i + 1; j < kinds.size(); ++j)
            {
                if (kinds[i] == kinds[j])
                {
                    return false;
                }
            }
        }
        return true;
    }

    static_assert(distinct(), "a model takes each named argument at most once");

    /** Whether batched(), writesJacobians(), returnsIncrement(), or returnsTimeDerivative() is given, which say how
     * the model's function is called.
     */
    static constexpr bool callsFunction =
        position(NamedArgumentKind::batched) < sizeof...(NamedArguments)
        || position(NamedArgumentKind::writesJacobians) < sizeof...(NamedArguments)
        || position(NamedArgumentKind::returnsIncrement) < sizeof...(NamedArguments)
        || position(NamedArgumentKind::returnsTimeDerivative) < sizeof...(NamedArguments);

    /** Whether the named argument of kind \a K is given. */
    template <NamedArgumentKind K>
    static constexpr bool has = position(K) < sizeof...(NamedArguments);

    /** The named argument of kind \a K, or NoNamedArgument. */
    template <NamedArgumentKind K>
    using Type = std::conditional_t<
        has<K>,
        std::tuple_element_t<has<K> ? position(K) : 0, std::tuple<NamedArguments..., NoNamedArgument>>,
        NoNamedArgument>;

    /** \returns the named argument of kind \a K in \a namedArguments, a tuple of the pack, which must hold it */
    template <NamedArgumentKind K, typename Tuple>
    [[nodiscard]] static auto const &
    get(Tuple const & namedArguments)
    {
        static_assert(has<K>, "the model was not given this named argument");
        return std::get<has<K> ? position(K) : 0>(namedArguments);
    }
};

/** Whether \a T is a ReturnsIncrement, returnsIncrement(). */
template <typename T>
inline constexpr bool isReturnsIncrement = std::is_same_v<std::remove_cvref_t<T>, ReturnsIncrement>;

/** Whether the reads() \a R reads, under the name \a Name, the path \a Path with the selection \a Selection:
 * what a model given returnsIncrement() does for each block it writes.
 */
template <typename R, typename Name, typename Path, typename Selection>
inline constexpr bool readsAsWritten = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Items, typename Name, typename Path, typename Selection>
inline constexpr bool readsAsWritten<Reads<Items...>, Name, Path, Selection> =
    ((std::is_same_v<typename Items::NameType, Name> && std::is_same_v<typename Items::PathType, Path>
      && std::is_same_v<typename Items::SelectionType, Selection>)
     || ...);

/// \endcond

/** Whether the writes() \a W names only blocks that the reads() \a R reads by the same path under the same name,
 * with the same selection of repetitions: Writes, whose blocks are whole and named by their last tag, or
 * WritesItems.
 */
template <typename R, typename W>
inline constexpr bool readsEachWritten = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename R, typename... Paths>
inline constexpr bool readsEachWritten<R, Writes<Paths...>> =
    (readsAsWritten<R, PathTag<Paths>, Paths, NoSelection> && ...);

template <typename R, typename... Items>
inline constexpr bool readsEachWritten<R, WritesItems<Items...>> =
    (readsAsWritten<R, typename Items::NameType, typename Items::PathType, typename Items::SelectionType> && ...);

/// \endcond

/** Whether \a Named is batched(), writesJacobians(), returnsIncrement(), or returnsTimeDerivative(), which say how
 * a model's function is called.
 */
template <typename Named>
inline constexpr bool isFunctionCall =
    namedArgumentKind<std::remove_cvref_t<Named>> == NamedArgumentKind::batched
    || namedArgumentKind<std::remove_cvref_t<Named>> == NamedArgumentKind::writesJacobians
    || namedArgumentKind<std::remove_cvref_t<Named>> == NamedArgumentKind::returnsIncrement
    || namedArgumentKind<std::remove_cvref_t<Named>> == NamedArgumentKind::returnsTimeDerivative;

/** Whether \a Name is among the names of the tuple \a Names. */
template <typename Name, typename Names>
inline constexpr bool namesHave = blockPosition<Name, Names> < std::tuple_size_v<Names>;

/** The tag of the noise that the part \a Part of continuousNoise() names, where the function of a model given
 * returnsTimeDerivative() reads it as an input and \a Written, the model's output space, holds no block of its name
 * at any depth: a tuple of the tag for <tt>on<Tag>(qc)</tt> of one tag with no selection, and otherwise an empty
 * one (decisions.md [time-derivative-models]).
 */
template <typename Part, typename Written>
struct NoiseTagOf
{
    using type = std::tuple<>;  ///< no tag of the noise
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename X, typename Path, typename Written>
    requires(std::is_same_v<AsTagPath<Path>, TagPath<PathTag<Path>>> && countTag<PathTag<Path>, Written>() == 0)
struct NoiseTagOf<OnPath<X, Path, NoSelection>, Written>
{
    using type = std::tuple<PathTag<Path>>;  ///< the tag of the noise
};

/// \endcond

/** The tags of the noise of the continuousNoise() \a Noise that a model given returnsTimeDerivative(), writing the
 * output space \a Written, reads as inputs, a tuple, as \c type: none for NoNamedArgument.
 */
template <typename Noise, typename Written>
struct NoiseTagsOf
{
    using type = std::tuple<>;  ///< none
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Parts, typename Written>
struct NoiseTagsOf<ContinuousNoise<Parts...>, Written>
{
    /// the tags, in the order of the parts
    using type =
        decltype(std::tuple_cat(std::declval<typename NoiseTagOf<std::remove_cvref_t<Parts>, Written>::type>()...));
};
/// \endcond

/** The reads() of the items in the tuple \a Items, as \c type. */
template <typename Items>
struct ReadsOfItems;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Items>
struct ReadsOfItems<std::tuple<Items...>>
{
    using type = Reads<Items...>;  ///< the reads()
};
/// \endcond

/** The reads() \a R without the items read under a name in the tuple \a Names, as \c type. */
template <typename R, typename Names>
struct ReadsWithout;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Items, typename Names>
struct ReadsWithout<Reads<Items...>, Names>
{
    /** The items kept, a tuple. */
    using Kept = decltype(std::tuple_cat(
        std::declval<
            std::conditional_t<namesHave<typename Items::NameType, Names>, std::tuple<>, std::tuple<Items>>>()...
    ));

    /** The reads() of the items kept. */
    using type = typename ReadsOfItems<Kept>::type;
};

/// \endcond

/** The names of the items of the reads() \a R, a tuple, as \c type: none for NoNamedArgument. */
template <typename R>
struct ReadNamesOf
{
    using type = std::tuple<>;  ///< none
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Items>
struct ReadNamesOf<Reads<Items...>>
{
    using type = std::tuple<typename Items::NameType...>;  ///< the names, in order
};

/// \endcond

/** The input space of the reads() \a R, as \c type: void for NoNamedArgument. */
template <typename R>
struct ReadsInputSpace
{
    using type = void;  ///< none
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Items>
struct ReadsInputSpace<Reads<Items...>>
{
    using type = typename Reads<Items...>::InputSpace;  ///< the Composite of the names
};

/// \endcond

/** The tags of the noise that a process model with the named arguments \a Set reads by tag where \a Derivative,
 * given returnsTimeDerivative(), and none otherwise, a tuple, as \c type.
 */
template <bool Derivative, typename Set>
struct DroppedTagsOf
{
    using type = std::tuple<>;  ///< none
};

/** Whether the affine() \a A names exactly the tags in the tuple \a Names, in any order. */
template <typename A, typename Names>
inline constexpr bool affineNamesExactly = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Affine_, typename Names>
inline constexpr bool affineNamesExactly<Affine<Affine_...>, Names> =
    sizeof...(Affine_) == std::tuple_size_v<Names> && (namesHave<Affine_, Names> && ...);

/// \endcond

/** The tags of the noise that a process model with the named arguments \a Set, given returnsTimeDerivative(),
 * reads by tag, a tuple, as \c type: those of its continuousNoise() that its writes() lack, and none for a
 * whole-state model, \a Writes false, whose continuousNoise() names the state's own blocks.
 */
template <bool Writes, typename Set>
struct NoiseTagsOfSet
{
    using type = std::tuple<>;  ///< none
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Set>
struct NoiseTagsOfSet<true, Set>
{
    /// the tags of the noise
    using type = typename NoiseTagsOf<
        typename Set::template Type<NamedArgumentKind::continuousNoise>,
        typename Set::template Type<NamedArgumentKind::writes>::OutputSpace>::type;
};

template <typename Set>
struct DroppedTagsOf<true, Set>
{
    /// the tags of the noise
    using type = typename NoiseTagsOfSet<Set::template has<NamedArgumentKind::writes>, Set>::type;
};

/// \endcond

/** \returns \a make called with \a function as batched(), writesJacobians(), returnsIncrement(), and
 * returnsTimeDerivative() among \a namedArguments say it is called, and the other named arguments: how a model given
 * its function takes them (decisions.md [argument-wrappers], [batched-functions], [increment-models],
 * [time-derivative-models]). The facts combine here alone, in one object: a BatchedFunction, which also carries
 * writesJacobians() and returnsIncrement(); for a function at one point that returns an increment, an
 * IncrementFunction, or beside writesJacobians() or writesHessians() an IncrementJacobiansFunction; for one that
 * returns a time derivative, a TimeDerivativeFunction, or beside writesJacobians() a
 * TimeDerivativeJacobiansFunction; and otherwise a WritesJacobiansFunction. Checks that a model given
 * returnsIncrement() or returnsTimeDerivative() reads each block it writes, as its increment or derivative moves
 * the value read, and that the facts given go together.
 */
template <typename Make, typename F, typename... NamedArguments>
[[nodiscard]] auto
withFunctionCall(Make const & make, F && function, NamedArguments &&... namedArguments)
{
    using Set = NamedArgumentSet<std::remove_cvref_t<NamedArguments>...>;
    constexpr bool Increment = Set::template has<NamedArgumentKind::returnsIncrement>;
    constexpr bool Derivative = Set::template has<NamedArgumentKind::returnsTimeDerivative>;
    if constexpr (Derivative)
    {
        static_assert(
            !Increment,
            "a model's function returns an increment, returnsIncrement(), or a time derivative, "
            "returnsTimeDerivative(), not both"
        );
        static_assert(
            !Set::template has<NamedArgumentKind::batched>,
            "a function given returnsTimeDerivative() is called at one point at each stage of its integrator; "
            "batched() is not built for it yet (issue #49)"
        );
        static_assert(
            !std::is_same_v<typename Set::template Type<NamedArgumentKind::writesJacobians>, WritesHessians>,
            "a function given returnsTimeDerivative() writes its Jacobians with writesJacobians(); the Hessians of "
            "its integrated step are not built"
        );
        using NoiseTags = typename NoiseTagsOfSet<Set::template has<NamedArgumentKind::writes>, Set>::type;
        if constexpr (std::tuple_size_v<NoiseTags> == 0)
        {
            static_assert(
                !Set::template has<NamedArgumentKind::affine>,
                "affine() of a model given returnsTimeDerivative() names the tags of the noise its function reads, "
                "those of continuousNoise(on<Tag>(qc)) that it does not write"
            );
        }
        else
        {
            static_assert(
                [] {
                    if constexpr (Set::template has<NamedArgumentKind::reads>)
                    {
                        return !Set::template Type<NamedArgumentKind::reads>::Selected;
                    }
                    else
                    {
                        return true;
                    }
                }(),
                "a model given returnsTimeDerivative() that reads white noise by tag reads whole blocks"
            );
            static_assert(
                affineNamesExactly<typename Set::template Type<NamedArgumentKind::affine>, NoiseTags>,
                "a model given returnsTimeDerivative() whose function reads white noise by tag, "
                "continuousNoise(on<Tag>(qc)) of a tag it does not write, is affine in the noise: give "
                "affine(path<Tag>...) of exactly those tags"
            );
            static_assert(
                []<typename... Tags>(std::tuple<Tags...> *) {
                    return (
                        namesHave<
                            Tags,
                            typename ReadNamesOf<typename Set::template Type<NamedArgumentKind::reads>>::type>
                        && ...
                    );
                }(static_cast<NoiseTags *>(nullptr)),
                "a model given returnsTimeDerivative() reads the white noise of continuousNoise(on<Tag>(qc)) by its "
                "tag: name it in reads()"
            );
            static_assert(
                []<typename... Tags>(std::tuple<Tags...> *) {
                    return ((isLinear<Tags> && valueDimensionAtCompileTime<Tags> != Eigen::Dynamic) && ...);
                }(static_cast<NoiseTags *>(nullptr)),
                "the white noise a model given returnsTimeDerivative() reads by tag is a fixed-size Linear block"
            );
        }
        if constexpr (Set::template has<NamedArgumentKind::writes>)
        {
            static_assert(
                readsEachWritten<
                    typename Set::template Type<NamedArgumentKind::reads>,
                    typename Set::template Type<NamedArgumentKind::writes>>,
                "a model given returnsTimeDerivative() reads each block it writes, by the same path under the same "
                "name, since its derivative depends on where the block is: name it in reads() as in writes()"
            );
        }
    }
    if constexpr (Increment && Set::template has<NamedArgumentKind::writes>)
    {
        static_assert(
            readsEachWritten<
                typename Set::template Type<NamedArgumentKind::reads>,
                typename Set::template Type<NamedArgumentKind::writes>>,
            "a model given returnsIncrement() reads each block it writes, by the same path under the same name, "
            "since its increment moves the value read: name it in reads() as in writes()"
        );
        static_assert(
            !Set::template has<NamedArgumentKind::affine>
                || isLinear<typename Set::template Type<NamedArgumentKind::writes>::OutputSpace>,
            "affine() of a model given returnsIncrement() is for blocks whose values and differences are plain "
            "vectors (isLinear), where x + d is affine wherever d is; on another block plus() is not affine"
        );
    }
    auto batched = Batched{};
    (
        [&] {
            if constexpr (std::is_same_v<std::remove_cvref_t<NamedArguments>, Batched>)
            {
                batched = namedArguments;
            }
        }(),
        ...
    );
    constexpr bool Hessians =
        std::is_same_v<typename Set::template Type<NamedArgumentKind::writesJacobians>, WritesHessians>;
    auto made = [&] {
        if constexpr (Derivative)
        {
            auto const & derivative =
                Set::template get<NamedArgumentKind::returnsTimeDerivative>(std::tie(namedArguments...));
            using Step = std::remove_cvref_t<decltype(derivative.step)>;
            using NoiseTags = typename NoiseTagsOfSet<Set::template has<NamedArgumentKind::writes>, Set>::type;
            using Full = std::conditional_t<
                std::tuple_size_v<NoiseTags> == 0,
                void,
                typename ReadsInputSpace<typename Set::template Type<NamedArgumentKind::reads>>::type>;
            if constexpr (Set::template has<NamedArgumentKind::writesJacobians>)
            {
                return TimeDerivativeJacobiansFunction<std::remove_cvref_t<F>, Step, Full, NoiseTags>{
                    std::forward<F>(function),
                    derivative.step
                };
            }
            else
            {
                return TimeDerivativeFunction<std::remove_cvref_t<F>, Step, Full, NoiseTags>{
                    std::forward<F>(function),
                    derivative.step
                };
            }
        }
        else if constexpr (Set::template has<NamedArgumentKind::batched>)
        {
            static_assert(
                !Hessians,
                "writesHessians() is for a function at a point, which hessians() and methods::secondOrder() ask at "
                "the means; a batched "
                "function writes its Jacobians, given writesJacobians()"
            );
            using Mark =
                std::conditional_t<Set::template has<NamedArgumentKind::writesJacobians>, PerColumn, NoJacobians>;
            return batchedFunction<Mark, Increment>(std::forward<F>(function), batched);
        }
        else if constexpr (Increment && Set::template has<NamedArgumentKind::writesJacobians>)
        {
            return IncrementJacobiansFunction<std::remove_cvref_t<F>, Hessians>{std::forward<F>(function)};
        }
        else if constexpr (Increment)
        {
            return IncrementFunction<std::remove_cvref_t<F>>{std::forward<F>(function)};
        }
        else
        {
            return WritesJacobiansFunction<std::remove_cvref_t<F>, Hessians>{std::forward<F>(function)};
        }
    }();
    // A model given returnsTimeDerivative() whose function reads white noise by tag: the library resolves its input
    // without the noise's tags, which the function's wrapper sets to zero, and so without affine(), which names them.
    using DroppedTags = typename DroppedTagsOf<Derivative, Set>::type;
    constexpr bool Drops = std::tuple_size_v<DroppedTags> != 0;
    auto others = std::tuple_cat([&] {
        using Named = std::remove_cvref_t<NamedArguments>;
        if constexpr (isFunctionCall<NamedArguments>)
        {
            return std::tuple<>{};
        }
        else if constexpr (Drops && namedArgumentKind<Named> == NamedArgumentKind::affine)
        {
            return std::tuple<>{};
        }
        else if constexpr (Drops && namedArgumentKind<Named> == NamedArgumentKind::reads)
        {
            return std::tuple<typename ReadsWithout<Named, DroppedTags>::type>{};
        }
        else
        {
            return std::tuple<Named>{std::forward<NamedArguments>(namedArguments)};
        }
    }()...);
    return std::apply(
        [&](auto &&... other) {
            return make(std::move(made), std::forward<decltype(other)>(other)...);
        },
        std::move(others)
    );
}

/** \returns the placed part \a part of additive noise as a factor of a Product over \a space:
 * itself, a distribution placed by tag path
 */
template <typename Space, typename Part>
[[nodiscard]] Part const &
noiseFactor(Space const &, Part const & part)
{
    // NOLINTNEXTLINE(bugprone-return-const-ref-from-parameter): the identity case of the overloads
    return part;
}

/** \returns the covariance, a Variance, or a StandardDeviation \a value of additive noise as a %Gaussian in \a block,
 * the space of the block it is placed on, with the zero difference as its mean: noise moves a value by a difference, so
 * its mean is no value of the block, such as a group's identity ([zero-mean-gaussians])
 */
template <typename Block, typename X>
[[nodiscard]] auto
zeroMeanNoiseIn(Block block, X const & value)
{
    using Scalar = typename BuiltScalarOf<X>::type;
    using Noise = GaussianParams<Block, Scalar>;
    Eigen::Index const n = differenceDimension(block);
    return Noise{
        std::move(block),
        Noise::VectorType::Zero(n),
        zeroMeanCovariance<Scalar, Noise::DifferenceDimensionAtCompileTime, Noise::MaxDifferenceDimensionAtCompileTime>(
            value,
            n
        )
    };
}

/** \returns the covariance, Variance, or StandardDeviation \a part placed on a block as a zero-mean %Gaussian in the
 * block's space
 */
template <typename Space, typename X, typename Path>
    requires isNoiseCovariance<X>
[[nodiscard]] auto
noiseFactor(Space const & space, OnPath<X, Path> const & part)
{
    auto noise = zeroMeanNoiseIn(pathSubspace<Path>(space), part.value);
    return OnPath<decltype(noise), Path>{std::move(noise)};
}

/** \returns the covariance, Variance, or StandardDeviation \a part placed on the repetitions it selects as a
 * zero-mean %Gaussian in their space: the block that is repeated for one, or a repeated block of their count for
 * several
 */
template <typename Space, typename X, typename Path, typename Selection>
    requires isNoiseCovariance<X>
[[nodiscard]] auto
noiseFactor(Space const & space, OnPath<X, Path, Selection> const & part)
{
    auto noise = zeroMeanNoiseIn(pathChoiceSubspace<Path>(space, part.selection), part.value);
    return OnPath<decltype(noise), Path, Selection>{std::move(noise), part.selection};
}

/** \returns the covariance, Variance, or StandardDeviation \a part placed on each repetition it selects as a
 * zero-mean %Gaussian in one repetition's space
 */
template <typename Space, typename X, typename Path, typename Selection>
    requires isNoiseCovariance<X>
[[nodiscard]] auto
noiseFactor(Space const & space, OnEach<X, Path, Selection> const & part)
{
    auto noise = zeroMeanNoiseIn(pathSubspace<Path>(space).block(), part.value);
    return OnEach<decltype(noise), Path, Selection>{std::move(noise), part.selection};
}

/** \returns the covariance, Variance, or StandardDeviation \a part placed on each repetition of a block as a
 * zero-mean %Gaussian in one repetition's space
 */
template <typename Space, typename X, typename Path>
    requires isNoiseCovariance<X>
[[nodiscard]] auto
noiseFactor(Space const & space, OnEach<X, Path> const & part)
{
    using Block = typename EachBlockOf<Space, Path>::type;
    if constexpr (requires { typename Block::BlockType; })
    {
        auto noise = zeroMeanNoiseIn(EachBlockOf<Space, Path>::in(space).block(), part.value);
        return OnEach<decltype(noise), Path>{std::move(noise)};
    }
    else
    {
        static_assert(
            std::is_void_v<X>,
            "onEach<Path>(R) in additiveNoise() places R on each repetition of a repeated block"
        );
    }
}

/** Whether \a T, a part of additiveNoise(), places a diagonal covariance by tag path: a diagonal matrix, or a Variance
 * or a StandardDeviation.
 */
template <typename T>
inline constexpr bool placesDiagonal = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename X, typename Path, typename Selection>
inline constexpr bool placesDiagonal<OnPath<X, Path, Selection>> = DiagonalExpression<X> || VarianceArgument<X>;

template <typename X, typename Path, typename Selection>
inline constexpr bool placesDiagonal<OnEach<X, Path, Selection>> = DiagonalExpression<X> || VarianceArgument<X>;

/// \endcond

/** The scalar of the covariance that \a Part, an on() or onEach() of a covariance, places. */
template <typename Part>
struct PlacedScalarOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename X, typename Path, typename Selection>
struct PlacedScalarOf<OnPath<X, Path, Selection>>
{
    using type = typename BuiltScalarOf<X>::type;
};

template <typename X, typename Path, typename Selection>
struct PlacedScalarOf<OnEach<X, Path, Selection>>
{
    using type = typename BuiltScalarOf<X>::type;
};

/// \endcond

/** Writes the covariance \a part places on a block of \a space into that block's rows and columns of \a cov, a
 * matrix over the differences of \a space.
 */
template <typename Space, typename X, typename Path, typename Cov>
void
placeCovariance(Space const & space, OnPath<X, Path> const & part, Cov & cov)
{
    BlockRows const rows = differenceBlockRows<Path>(space);
    if constexpr (!VarianceArgument<X>)
    {
        EMRYS_FILTER_ASSERT(
            part.value.rows() == rows.size && part.value.cols() == rows.size
            && "a covariance placed on a block is square over the block's differences"
        );
    }
    if constexpr (VarianceArgument<X>)
    {
        cov.block(rows.start, rows.start, rows.size, rows.size).diagonal() =
            diagonalFrom<DiagonalOf::variances, typename Cov::Scalar, Eigen::Dynamic, Eigen::Dynamic>(
                part.value,
                rows.size
            )
                .diagonal();
    }
    else if constexpr (DiagonalExpression<X>)
    {
        cov.block(rows.start, rows.start, rows.size, rows.size).diagonal() =
            part.value.diagonal().template cast<typename Cov::Scalar>();
    }
    else
    {
        cov.block(rows.start, rows.start, rows.size, rows.size) = part.value.template cast<typename Cov::Scalar>();
    }
}

/** Writes the covariance \a part places on each repetition of a repeated block of \a space into each repetition's
 * rows and columns of \a cov, a matrix over the differences of \a space.
 */
template <typename Space, typename X, typename Path, typename Cov>
void
placeCovariance(Space const & space, OnEach<X, Path> const & part, Cov & cov)
{
    BlockRows const rows = [&] {
        if constexpr (std::is_same_v<Path, WholeSpace>)
        {
            return BlockRows{0, differenceDimension(space)};
        }
        else
        {
            return differenceBlockRows<Path>(space);
        }
    }();
    Eigen::Index const each = [&] {
        if constexpr (VarianceArgument<X>)
        {
            return differenceDimension(EachBlockOf<Space, Path>::in(space).block());
        }
        else
        {
            return part.value.rows();
        }
    }();
    if constexpr (!VarianceArgument<X>)
    {
        EMRYS_FILTER_ASSERT(
            each > 0 && part.value.cols() == each && rows.size % each == 0
            && "a covariance placed on each repetition is square over one repetition's differences"
        );
    }
    for (Eigen::Index start = rows.start; start < rows.start + rows.size; start += each)
    {
        if constexpr (VarianceArgument<X>)
        {
            cov.block(start, start, each, each).diagonal() =
                diagonalFrom<DiagonalOf::variances, typename Cov::Scalar, Eigen::Dynamic, Eigen::Dynamic>(
                    part.value,
                    each
                )
                    .diagonal();
        }
        else if constexpr (DiagonalExpression<X>)
        {
            cov.block(start, start, each, each).diagonal() =
                part.value.diagonal().template cast<typename Cov::Scalar>();
        }
        else
        {
            cov.block(start, start, each, each) = part.value.template cast<typename Cov::Scalar>();
        }
    }
}

/** Whether the path \a Path names in \a Out a block that a mark of a frame may be placed on: a part of a PoseGroup, or
 * a Lie group whose product does not commute (localFrame(), parentFrame()).
 */
template <typename Out, typename Path>
[[nodiscard]] consteval bool
takesFrameMark()
{
    using Block = std::conditional_t<std::is_same_v<Path, WholeSpace>, Out, PathTag<Path>>;
    if constexpr (!std::is_same_v<Path, WholeSpace> && posePartOf<Out, Path> != PosePart::none)
    {
        return true;
    }
    else if constexpr (HasGroupMembers<Block>)
    {
        return !isAbelianGroup<Block>();
    }
    else
    {
        return false;
    }
}

/** Refuses at compile time the noise \a Part, a part of additiveNoise() or continuousNoise(), in the output space
 * \a Out where its frame is not said or has no meaning: a matrix on a vector of a PoseGroup names its frame,
 * localFrame(Q) or parentFrame(Q), and a mark of a frame goes on a part of a pose or on a Lie group whose product does
 * not commute, and on no other block ([pose-parts], [lie-groups]).
 */
template <typename Out, typename Part>
constexpr void
checkNoiseFrame()
{
    if constexpr (requires { typename OnPathParts<Part>::PathType; })
    {
        using X = std::remove_cvref_t<typename OnPathParts<Part>::Value>;
        using Path = typename OnPathParts<Part>::PathType;
        constexpr bool onVector = !std::is_same_v<Path, WholeSpace> && posePartOf<Out, Path> == PosePart::vectors;
        if constexpr (isFrameMark<X>)
        {
            static_assert(
                OnPathParts<Part>::Unselected,
                "localFrame(Q) and parentFrame(Q) are placed by on<Path>() on one block, with no selection of "
                "repetitions"
            );
            static_assert(
                takesFrameMark<Out, Path>(),
                "localFrame(Q) and parentFrame(Q) place noise in a frame of a Lie group whose product does not "
                "commute, on such a group or on a part of a PoseGroup; on a Composite a vector has no frame but its "
                "coordinates, and Q is placed plain, on<Path>(Q) ([pose-parts], [lie-groups])"
            );
        }
        else if constexpr (CovarianceExpression<X> || (VarianceArgument<X> && !holdsScalar<X>))
        {
            static_assert(
                !onVector,
                "a matrix of noise on a vector of a PoseGroup names its frame: place it as on<Path>(localFrame(Q)) "
                "for noise in the body's frame, or on<Path>(parentFrame(Q)) for noise in the frame the pose is "
                "expressed in ([pose-parts], [lie-groups])"
            );
        }
    }
}

/** \returns the additive noise \a noise placed in \a space, the output space instance, as one
 * AdditiveNoise over the whole space (decisions.md [diagonal-noise]): the unplaced distribution
 * itself, by reference; a diagonal covariance alone itself, by reference; a Variance or a StandardDeviation alone as
 * the diagonal of its variances over the space's differences, a ScaledIdentity for one of a scalar; a dense covariance
 * alone as a zero-mean %Gaussian over the space's differences in a Linear space; parts that are all
 * diagonal covariances as the diagonal covariance they place together; or the Product of other
 * placed parts, each a distribution or a zero-mean %Gaussian of a covariance in its block's space,
 * as one %Gaussian over the space's differences in a Linear space
 */
template <typename Space, typename... Parts>
[[nodiscard]] auto
placeNoise(Space const & space, AdditiveNoise<Parts...> const & noise)
{
    (checkNoiseFrame<Space, Parts>(), ...);
    if constexpr (AdditiveNoise<Parts...>::ZeroMean && VarianceArgument<typename AdditiveNoise<Parts...>::Distribution>)
    {
        using Given = typename AdditiveNoise<Parts...>::Distribution;
        using Differences = DifferenceSpace<Space>;
        constexpr int Rows = valueDimensionAtCompileTime<Differences>;
        constexpr int MaxRows = maxValueDimensionAtCompileTime<Differences>;
        using Scalar = VarianceScalar<Given>;
        if constexpr (holdsScalar<Given>)
        {
            using Noise = ScaledIdentity<Scalar, Rows, MaxRows>;
            Scalar const spread = noise.distribution().value;
            return AdditiveNoise<Noise>{
                Noise{isStandardDeviation<Given> ? Scalar(spread * spread) : spread, differenceDimension(space)}
            };
        }
        else
        {
            using Noise = Eigen::DiagonalMatrix<Scalar, Rows, MaxRows>;
            return AdditiveNoise<Noise>{diagonalFrom<DiagonalOf::variances, Scalar, Rows, MaxRows>(
                noise.distribution(),
                differenceDimension(space)
            )};
        }
    }
    else if constexpr (AdditiveNoise<Parts...>::ZeroMean)
    {
        auto const & cov = noise.distribution();
        using Cov = typename AdditiveNoise<Parts...>::Distribution;
        using Differences = DifferenceSpace<Space>;
        constexpr int Rows = valueDimensionAtCompileTime<Differences>;
        static_assert(
            Rows == Eigen::Dynamic || Cov::RowsAtCompileTime == Eigen::Dynamic || Cov::RowsAtCompileTime == Rows,
            "additiveNoise(R) is over the output's differences, so R has a row for each"
        );
        EMRYS_FILTER_ASSERT(
            cov.rows() == differenceDimension(space) && cov.cols() == cov.rows()
            && "additiveNoise(R) is over the output's differences, so R is square with a row for each"
        );
        if constexpr (DiagonalExpression<Cov>)
        {
            return AdditiveNoise<Cov const &>{cov};
        }
        else
        {
            using Noise =
                GaussianParams<Linear<Rows, maxValueDimensionAtCompileTime<Differences>>, typename Cov::Scalar>;
            return AdditiveNoise<Noise>{Noise{Noise::VectorType::Zero(cov.rows()), cov}};
        }
    }
    else if constexpr (AdditiveNoise<Parts...>::Placed && !hasEqualSizes<Space>)
    {
        // A Product places its factors by value coordinate, which a space whose differences have other sizes than
        // its values, such as one with a quaternion, does not offer: the covariances go to their blocks' rows.
        static_assert(
            (placesCovariance<Parts> && ...),
            "additive noise placed on an output whose differences have other sizes than its values, such as one with "
            "a UnitQuaternion, is given by covariances: on<Path>(R)"
        );
        using Scalar = std::common_type_t<typename PlacedScalarOf<Parts>::type...>;
        using Differences = DifferenceSpace<Space>;
        using Noise = GaussianParams<
            Linear<valueDimensionAtCompileTime<Differences>, maxValueDimensionAtCompileTime<Differences>>,
            Scalar>;
        Eigen::Index const n = differenceDimension(space);
        typename Noise::MatrixType cov = Noise::MatrixType::Zero(n, n);
        std::apply(
            [&](auto const &... parts) {
                (placeCovariance(space, parts, cov), ...);
            },
            noise.parts()
        );
        return AdditiveNoise<Noise>{Noise{Noise::VectorType::Zero(n), std::move(cov)}};
    }
    else if constexpr (AdditiveNoise<Parts...>::Placed)
    {
        auto const product = std::apply(
            [&](auto const &... parts) {
                return Product{space, noiseFactor(space, parts)...};
            },
            noise.parts()
        );
        using Scalar = typename decltype(product)::Scalar;
        auto const moments = product.moments();
        auto const & placed = [&]() -> auto const & {
            if constexpr (isExpected<std::remove_cvref_t<decltype(moments)>>)
            {
                EMRYS_FILTER_ASSERT(moments && "the noise's parts must have moments");
                return *moments;
            }
            else
            {
                return moments;
            }
        }();
        if constexpr ((placesDiagonal<Parts> && ...))
        {
            using Differences = DifferenceSpace<Space>;
            using Noise = Eigen::DiagonalMatrix<
                Scalar,
                valueDimensionAtCompileTime<Differences>,
                maxValueDimensionAtCompileTime<Differences>>;
            return AdditiveNoise<Noise>{Noise{placed.covarianceLower().diagonal()}};
        }
        else
        {
            using Noise = GaussianParams<
                Linear<valueDimensionAtCompileTime<Space>, maxValueDimensionAtCompileTime<Space>>,
                Scalar>;
            return AdditiveNoise<Noise>{Noise{placed.mean(), placed.covarianceLower()}};
        }
    }
    else
    {
        return AdditiveNoise<typename AdditiveNoise<Parts...>::Distribution const &>{noise.distribution()};
    }
}

/** \returns \a predicted, a predicted measurement in \a space, moved by the mean of \a noise, the
 * distribution of a placed additive noise: as it is where the noise is a covariance alone, which is
 * zero-mean (decisions.md [diagonal-noise])
 */
template <typename Space, typename Vector, typename Noise>
[[nodiscard]] typename Vector::PlainObject
plusNoiseMean(Space const & space, Eigen::MatrixBase<Vector> const & predicted, Noise const & noise)
{
    using Plain = typename Vector::PlainObject;
    if constexpr (isNoiseCovariance<Noise>)
    {
        return Plain{predicted};
    }
    else
    {
        return Plain{Emrys::plus(space, predicted, noise.mean().template cast<typename Vector::Scalar>())};
    }
}

/** \returns the covariance of \a noise, the distribution of a placed additive noise, as it is held:
 * the diagonal matrix of a diagonal noise, whose other entries are known to be zero, and the stored
 * lower triangle of a %Gaussian's (decisions.md [diagonal-noise])
 */
template <typename Noise>
[[nodiscard]] decltype(auto)
noiseCovarianceOf(Noise const & noise)
{
    if constexpr (isNoiseCovariance<Noise>)
    {
        return (noise);
    }
    else
    {
        return noise.covarianceLower();
    }
}

/** Adds the covariance of \a noise, the distribution of a placed additive noise, to \a matrix, a
 * symmetric matrix over the same differences: on the diagonal alone for a diagonal noise, and the
 * whole symmetric matrix of a %Gaussian's lower triangle otherwise (decisions.md [diagonal-noise]).
 */
template <typename Matrix, typename Noise>
void
addNoiseCovariance(Matrix & matrix, Noise const & noise)
{
    using Scalar = typename Matrix::Scalar;
    if constexpr (DiagonalExpression<Noise>)
    {
        matrix.diagonal() += noise.diagonal().template cast<Scalar>();
    }
    else
    {
        using Plain = typename Matrix::PlainObject;
        matrix += symmetricFromLower<Plain>(noise.covarianceLower().template cast<Scalar>());
    }
}

/** \returns \a matrix plus \a q, a covariance held as a dense matrix or as a diagonal, such as a fixed step's
 * \f$ Q \f$: added on the diagonal alone for a diagonal (decisions.md [diagonal-noise]).
 */
template <typename Derived, CovarianceExpression Q>
[[nodiscard]] typename Derived::PlainObject
plusCovariance(Eigen::MatrixBase<Derived> const & matrix, Q const & q)
{
    typename Derived::PlainObject result = matrix;
    result += q;
    return result;
}

/** \returns \a q, a covariance held as a dense matrix of which the lower triangle is read or as a diagonal, as the
 * dense symmetric \a Matrix it is: for a reader that has no use for the diagonal (decisions.md [diagonal-noise]).
 */
template <typename Matrix, CovarianceExpression Q>
[[nodiscard]] Matrix
denseCovariance(Q const & q)
{
    if constexpr (DiagonalExpression<Q>)
    {
        return Matrix{q.toDenseMatrix()};
    }
    else
    {
        return symmetricFromLower<Matrix>(q);
    }
}

/** \returns \a q, a covariance held as a dense matrix or as a diagonal: itself where it is dense, and the dense
 * matrix of a diagonal otherwise, for a reader that indexes its entries (decisions.md [diagonal-noise]).
 */
template <CovarianceExpression Q>
[[nodiscard]] decltype(auto)
denseOf(Q const & q)
{
    if constexpr (DiagonalExpression<Q>)
    {
        return typename Q::DenseMatrixType{q.toDenseMatrix()};
    }
    else
    {
        return (q);
    }
}

/** The log-density of zero-mean noise whose covariance is diagonal, factored once to be evaluated at
 * many residuals: the reciprocals of the variances and the log of the normalizer, as
 * Gaussian::logDensity() gives them for a diagonal covariance, without a Cholesky factorization or a
 * triangular solve (decisions.md [diagonal-noise]).
 *
 * \tparam Vector  the variances' vector type
 */
template <typename Vector>
struct DiagonalNoiseDensity
{
    using Scalar = typename Vector::Scalar;  ///< the scalar type

    Vector reciprocals;    ///< \f$ 1 / \sigma_i^2 \f$
    Scalar logNormalizer;  ///< \f$ -\tfrac12 \left( m \log 2\pi + \sum_i \log \sigma_i^2 \right) \f$

    /** \returns the log-density at the residual \a residual */
    template <typename Derived>
    [[nodiscard]] Scalar
    logDensity(Eigen::MatrixBase<Derived> const & residual) const
    {
        return logNormalizer - Scalar(0.5) * residual.cwiseAbs2().dot(reciprocals);
    }
};

/** The log-density of zero-mean noise that is equal on every axis, \f$ s I \f$, as DiagonalNoiseDensity gives a
 * diagonal's, from one reciprocal and one logarithm whatever the size (decisions.md [diagonal-noise]).
 */
template <typename Scalar_>
struct EqualNoiseDensity
{
    using Scalar = Scalar_;  ///< the scalar type

    Scalar reciprocal;     ///< \f$ 1 / s \f$
    Scalar logNormalizer;  ///< \f$ -\tfrac{m}{2} \left( \log 2\pi + \log s \right) \f$

    /** \returns the log-density at the residual \a residual */
    template <typename Derived>
    [[nodiscard]] Scalar
    logDensity(Eigen::MatrixBase<Derived> const & residual) const
    {
        return logNormalizer - Scalar(0.5) * reciprocal * residual.squaredNorm();
    }
};

/** Whether \a T is a StudentT, additive noise that a %Gaussian filter conditions on by
 * methods::VariationalBayes and a filter that weights points by its density (decisions.md [adaptive-noise]).
 */
template <typename T>
inline constexpr bool isStudentT = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename S, typename Scalar>
inline constexpr bool isStudentT<StudentT<S, Scalar>> = true;

/// \endcond

/** The density of StudentT additive noise at a residual, as noiseDensity() gives it: the residual
 * is the noise's value, its location included. Valid while the noise is.
 */
template <typename Noise>
struct StudentTNoiseDensity
{
    Noise const & noise;  ///< the noise

    /** \returns the log of the noise's density at \a residual */
    template <typename Derived>
    [[nodiscard]] typename Noise::Scalar
    logDensity(Eigen::MatrixBase<Derived> const & residual) const
    {
        return noise.logDensity(residual);
    }
};

/** \returns the density of \a noise, the distribution of a placed additive noise, factored once to
 * be evaluated at many residuals, as an object that converts to \c bool and reads through
 * <tt>-></tt>: for a diagonal covariance, the DiagonalNoiseDensity of its variances, or the
 * EqualNoiseDensity of a ScaledIdentity's one, or nothing where one of them is not positive and finite; for a StudentT,
 * its own density, factored when it was created; for a %Gaussian, its toDensity()
 */
template <typename Noise>
[[nodiscard]] auto
noiseDensity(Noise const & noise)
{
    if constexpr (isStudentT<Noise>)
    {
        return std::optional<StudentTNoiseDensity<Noise>>{StudentTNoiseDensity<Noise>{noise}};
    }
    else if constexpr (isScaledIdentity<Noise>)
    {
        using Scalar = typename Noise::Scalar;
        Scalar const variance = noise.scale();
        auto result = std::optional<EqualNoiseDensity<Scalar>>{};
        if (variance > Scalar(0) && isFinite(variance))
        {
            result.emplace(
                Scalar(1) / variance,
                Scalar(-0.5) * Scalar(noise.rows()) * (log2Pi<Scalar>() + Eigen::numext::log(variance))
            );
        }
        return result;
    }
    else if constexpr (DiagonalExpression<Noise>)
    {
        using Vector = typename Noise::PlainObject::DiagonalVectorType;
        using Scalar = typename Vector::Scalar;
        auto const & variances = noise.diagonal();
        Eigen::Index const m = variances.size();
        auto result = std::optional<DiagonalNoiseDensity<Vector>>{};
        Scalar logDeterminant = 0;
        for (Eigen::Index i = 0; i < m; ++i)
        {
            if (!(variances(i) > Scalar(0)) || !isFinite(Scalar(variances(i))))
            {
                return result;
            }
            logDeterminant += Eigen::numext::log(Scalar(variances(i)));
        }
        result.emplace(
            Vector{variances.cwiseInverse()},
            Scalar(-0.5) * (Scalar(m) * log2Pi<Scalar>() + logDeterminant)
        );
        return result;
    }
    else
    {
        return noise.toDensity();
    }
}

/** The space of what the item \a Item of a reads() reads from a state in \a Space, as \c type: the
 * block its path names; for one selected repetition, the block that is repeated, or the block the
 * path names inside it; and for several, a repeated block of their count (decisions.md
 * [repetition-selections]).
 */
template <typename Space, typename Item>
struct ReadSpaceOf
{
    /** The tag of the block the path names. */
    using type = PathTag<typename Item::PathType>;
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Space, typename Item>
    requires(Item::Selected && RepetitionIndex<typename Item::SelectionType>)
struct ReadSpaceOf<Space, Item>
{
    using type = decltype(pathElementSubspace<typename Item::PathType>(std::declval<Space const &>()));
};

template <typename Space, typename Item>
    requires(Item::Selected && !RepetitionIndex<typename Item::SelectionType>)
struct ReadSpaceOf<Space, Item>
{
    using type =
        decltype(pathRepetitionsSubspace<typename Item::PathType>(std::declval<Space const &>(), Eigen::Index{}));
};

/// \endcond

/** ReadSpaceOf, as a type. */
template <typename Space, typename Item>
using ReadSpace = typename ReadSpaceOf<Space, Item>::type;

/** Whether the tag \a Name can stand in a model's input for what an item reads, whose space is
 * \a Block: the two have the same leaf (sameLeaf), or, for several repetitions, both are repeated
 * blocks whose repetitions have, so that a name may bound their count more tightly than the state's
 * block does.
 */
template <typename Name, typename Block, bool Several>
inline constexpr bool nameFits = [] {
    if constexpr (sameLeaf<Name, Block>)
    {
        return true;
    }
    else if constexpr (Several && IsRepeated<Name> && IsRepeated<Block>)
    {
        return sameLeaf<RepeatedBlock<Name>, RepeatedBlock<Block>>;
    }
    else
    {
        return false;
    }
}();

/** Checks that each item of \a R, a Reads, that names a block of the state space \a Space is read
 * under a name with the same leaf as the block (sameLeaf), so that the model's input retracts as the
 * state does there. An item the state lacks names an input of the call, whose own space is its name's.
 *
 * \returns true, when it compiles
 */
template <typename R, typename Space>
[[nodiscard]] consteval bool
checkReadNames()
{
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        auto const check = []<typename Item>(std::type_identity<Item>) {
            using Path = typename Item::PathType;
            using Name = typename Item::NameType;
            constexpr bool inState = [] {
                return []<typename First, typename... Rest>(TagPath<First, Rest...> *) {
                    return countTag<First, Space>() > 0;
                }(static_cast<Path *>(nullptr));
            }();
            if constexpr (inState)
            {
                static_assert(
                    nameFits < Name,
                    ReadSpace<Space, Item>,
                    Item::Selected && !RepetitionIndex < typename Item::SelectionType >>,
                    "a name given by on<Name>() in reads() must have the same leaf space beneath it as the block it "
                    "names, such as Linear<2> for a Position : Linear<2>"
                );
            }
            return true;
        };
        return (check(std::type_identity<typename R::template Item<I>>{}) && ...);
    }(std::make_index_sequence<R::Count>{});
}

}  // namespace internal

/** \ingroup Models
 * \brief A sure input of propagate() or observe(): a known value in the tagged space \a S, as sure()
 * marks it (decisions.md [propagation-inputs], [tag-addressing]). It names the item of the model's
 * reads() that the state lacks and has the tag of \a S, and reaches the function as a point, with no
 * spread.
 *
 * \tparam S       the input's space, a tag
 * \tparam Vector  the value's plain vector type
 */
template <Space S, typename Vector>
struct Sure
{
    /** the input's space, a tag */
    using SpaceType = S;
    /** the value's type */
    using VectorType = Vector;

    EMRYS_FILTER_NO_UNIQUE_ADDRESS S space;  ///< the space, with its sizes
    Vector value;                            ///< the value, a point of the space
};

/** \ingroup Marks
 * \returns \a value, a vector, as the sure input in the fixed-size tagged space \a S:
 * <tt>sure<Gravity>(g)</tt>. Its size is checked against the space, at compile time where the
 * vector's is fixed.
 */
template <FixedSizeSpace S, MatrixExpression V>
    requires Space<S>
[[nodiscard]] auto
sure(V && value)
{
    using Plain = typename internal::CrtpDerived<V>::PlainObject;
    static_assert(!internal::IsUntagged<S>, "a sure input is named by a tag, a type derived from a space");
    static_assert(Plain::ColsAtCompileTime == 1, "a sure input is a column vector");
    static_assert(
        Plain::RowsAtCompileTime == Eigen::Dynamic || Plain::RowsAtCompileTime == valueDimensionAtCompileTime<S>,
        "a sure input's rows do not match its space's dimension at compile time"
    );
    EMRYS_FILTER_ASSERT(value.rows() == valueDimension(S{}) && "a sure input must be a value in its space");
    return Sure<S, Plain>{S{}, Plain{std::forward<V>(value)}};
}

/** \ingroup Marks
 * \returns \a value as the sure input in \a space, a tagged space instance, for a resizable space,
 * whose size is checked against the instance
 */
template <Space S, MatrixExpression V>
[[nodiscard]] auto
sure(S space, V && value)
{
    using Plain = typename internal::CrtpDerived<V>::PlainObject;
    static_assert(!internal::IsUntagged<S>, "a sure input is named by a tag, a type derived from a space");
    static_assert(Plain::ColsAtCompileTime == 1, "a sure input is a column vector");
    EMRYS_FILTER_ASSERT(value.rows() == valueDimension(space) && "a sure input must be a value in its space");
    return Sure<S, Plain>{std::move(space), Plain{std::forward<V>(value)}};
}

namespace internal
{

/** Whether \a T is a Sure. */
template <typename T>
inline constexpr bool isSure = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename S, typename Vector>
inline constexpr bool isSure<Sure<S, Vector>>{true};
/// \endcond

}  // namespace internal

/** \ingroup Models
 * \brief The blocks of the state that a Kalman update considers rather than estimates, as consider()
 * names them (decisions.md [consider-states]): the Schmidt-Kalman update of
 * \ref Schmidt1966 "Schmidt (1966)". The update keeps their mean and covariance block as the prior's,
 * and conditions the rest of the state, and its covariance with them, as the full update would.
 * <tt>Consider<></tt>, naming no block, is the full update, what an observation without a consider()
 * argument does.
 *
 * \tparam Paths  the blocks considered, each a TagPath looked up in the state's space
 */
template <typename... Paths>
struct Consider
{
    static constexpr std::size_t Count = sizeof...(Paths);  ///< the number of blocks considered
};

/** \ingroup NamedArguments
 * \returns the blocks named by \a paths, each a path value such as <tt>path<GyroBias></tt>, as the
 * argument of observe() that considers them rather than estimating them:
 * <tt>observe(methods::linearized(), model, z, consider(path<GyroBias>))</tt> (decisions.md
 * [consider-states]). Each path names a block of the state, which need not be one the model reads,
 * and no block lies in another.
 */
template <PathValue... Paths>
[[nodiscard]] constexpr Consider<internal::PathOf<Paths>...>
consider(Paths const &...)
{
    static_assert(sizeof...(Paths) > 0, "consider() names at least one block of the state");
    static_assert(internal::distinctTypes<internal::PathOf<Paths>...>(), "consider() names each block once");
    return {};
}

/** \ingroup Models
 * \brief The blocks of the state that a Kalman update considers, as consider() names them when one
 * of them selects repetitions of a repeated block (decisions.md [consider-states],
 * [repetition-selections]): each item a block, or the repetitions it selects, held by value.
 *
 * \tparam Items  the items, as internal::ReadItem
 */
template <typename... Items>
struct ConsiderItems : internal::ReadSelections<std::index_sequence_for<Items...>, Items...>
{
    static constexpr std::size_t Count = sizeof...(Items);  ///< the number of items

    /** The item at position \a I. */
    template <std::size_t I>
    using Item = std::tuple_element_t<I, std::tuple<Items...>>;

    /** The items holding \a selections, one for each in order. */
    explicit ConsiderItems(std::in_place_t, typename Items::SelectionType const &... selections)
        : internal::ReadSelections<std::index_sequence_for<Items...>, Items...>{std::in_place, selections...}
    {}

    /** \returns the selection of the item at position \a I, or internal::NoSelection */
    template <std::size_t I>
    [[nodiscard]] auto const &
    selection() const
    {
        return static_cast<internal::ItemSelection<I, typename Item<I>::SelectionType> const &>(*this).value;
    }
};

/** \ingroup NamedArguments
 * \returns the blocks named by \a items, each a path value or a selected path such as
 * <tt>path<Landmarks>[k]</tt>, as the argument of observe() that considers them: one repetition,
 * or each of a sequence or a list (decisions.md [consider-states], [placed-selected-values]). The
 * selections are held by value, and no coordinate is considered twice, which is asserted where the
 * update meets the state.
 */
template <typename... Items>
    requires(
        sizeof...(Items) > 0 && !(PathValue<Items> && ...)
        && (internal::ReadItemOf<std::remove_cvref_t<Items>>::valid && ...)
    )
[[nodiscard]] ConsiderItems<typename internal::ReadItemOf<std::remove_cvref_t<Items>>::type...>
consider(Items const &... items)
{
    return ConsiderItems<typename internal::ReadItemOf<std::remove_cvref_t<Items>>::type...>{
        std::in_place,
        internal::readSelection(items)...
    };
}

namespace internal
{

/** Whether \a T is a Consider. */
template <typename T>
inline constexpr bool isConsider = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Paths>
inline constexpr bool isConsider<Consider<Paths...>>{true};

template <typename... Items>
inline constexpr bool isConsider<ConsiderItems<Items...>>{true};
/// \endcond

}  // namespace internal

}  // namespace Emrys
