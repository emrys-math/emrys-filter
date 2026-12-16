#pragma once

/** \file
 * How a model's reads() meet a state and a call, all internal (decisions.md [model-arguments], [tag-addressing]):
 * ReadBlocks, the blocks of the state a model reads; and ResolvedReads, a model's reads() resolved against a state
 * space and the call's arguments, which sorts the items into blocks of the state and inputs of the call, builds the
 * model's input space from both, and gathers the function's input vector once per evaluation. MeasurementReads.h and
 * ProcessModel.h build their resolvers on it. Read MeasurementReads.h next.
 */

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include <unsupported/Eigen/AutoDiff>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/NamedArguments.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Indexing.h>
#include <EmrysFilter/Spaces/Selection.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/Subspace.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

/** The blocks a model reads from a state in \a Space: those of \a Items, a tuple of the items of its
 * reads() that name blocks of the state (ReadItem).
 */
template <typename Space, typename Items>
class ReadBlocks;

/** Whether the rows of a state that the item \a Item reads are one run whatever its selection's
 * values: a block, one repetition, or whole repetitions of a sequence whose increment is one. The
 * rows of any other selection are read through the blocks' indices.
 */
template <typename Item>
inline constexpr bool readsOneRun = !Item::Selected || RepetitionIndex<typename Item::SelectionType>
                                 || selectsOneRun<typename Item::PathType, typename Item::SelectionType>;

/** \returns the space of what the item \a Item, of a reads() or a writes(), names in \a space with
 * \a selection: the block its path names, the block that is repeated for one repetition, or a
 * repeated block of the count selected
 */
template <typename Item, typename Space>
[[nodiscard]] ReadSpace<Space, Item>
itemSpace(Space const & space, [[maybe_unused]] typename Item::SelectionType const & selection)
{
    using Path = typename Item::PathType;
    if constexpr (!Item::Selected)
    {
        return pathBlock<Path>(space);
    }
    else if constexpr (RepetitionIndex<typename Item::SelectionType>)
    {
        return pathElementSubspace<Path>(space);
    }
    else
    {
        return pathRepetitionsSubspace<Path>(space, selectedCount<Path>(space, selection));
    }
}

/** \returns the rows of \a space that the item \a Item names with \a selection where they are one
 * run (readsOneRun), in values, or in differences if \a Difference
 */
template <typename Item, bool Difference, typename Space>
[[nodiscard]] BlockRows
itemRun(Space const & space, [[maybe_unused]] typename Item::SelectionType const & selection)
{
    static_assert(readsOneRun<Item>);
    using Path = typename Item::PathType;
    if constexpr (!Item::Selected)
    {
        if constexpr (Difference)
        {
            return differenceBlockRows<Path>(space);
        }
        else
        {
            return blockRows<Path>(space);
        }
    }
    else if constexpr (RepetitionIndex<typename Item::SelectionType>)
    {
        return repetitionBlockRows<Difference, Path>(space, selection);
    }
    else
    {
        auto const coordinates = selectionCoordinates<Difference, Path>(space, selection);
        return BlockRows{coordinates.size() > 0 ? coordinates(0) : Eigen::Index{0}, coordinates.size()};
    }
}

/** Writes the rows of \a space that the item \a Item names with \a selection into \a rows from row
 * \a at on, in values, or in differences if \a Difference.
 *
 * \returns their number, after their first, which is where they start when they are one run
 */
template <typename Item, bool Difference, typename Space, typename Rows>
[[nodiscard]] BlockRows
writeItemRows(
    Space const & space,
    [[maybe_unused]] typename Item::SelectionType const & selection,
    Rows & rows,
    Eigen::Index at
)
{
    if constexpr (Item::Selected && !RepetitionIndex<typename Item::SelectionType>)
    {
        auto const coordinates = selectionCoordinates<Difference, typename Item::PathType>(space, selection);
        rows.segment(at, coordinates.size()) = coordinates;
        return BlockRows{coordinates.size() > 0 ? coordinates(0) : Eigen::Index{0}, coordinates.size()};
    }
    else
    {
        BlockRows const block = itemRun<Item, Difference>(space, selection);
        for (Eigen::Index j = 0; j < block.size; ++j)
        {
            rows(at + j) = block.start + j;
        }
        return block;
    }
}

/** What a model's read of an item takes from the state: the item \a Taken itself, or when \a Pose the smaller
 * pose of the rotation and the vectors read, at the paths \a VectorPaths, of the PoseGroup at the path \a Taken
 * (WholeSpace for the state itself). A vector of a pose has no difference of its own, since a step of it is a step on
 * the pose's right side, so the read takes the rotation with it. It takes no other vector: dropping them is a
 * homomorphism of the group, so the smaller pose is exact (docs/guide/groups.md, §4 and Q1).
 */
template <typename Taken, bool Pose, typename VectorPaths = std::tuple<>>
struct ReadUnit
{
    using TakenType = Taken;              ///< the item read, or the path of the pose taken
    using VectorPathsType = VectorPaths;  ///< the paths of the pose's vectors read, in the order the items read them
    static constexpr bool IsPose = Pose;  ///< whether it is a pose that the item's block is a part of
};

/** \returns in a std::type_identity the tuple of the path of the item \a Item, if it is a vector of the pose at
 * \a UnitPath in \a Space, or the empty tuple
 */
template <typename Space, typename UnitPath, typename Item>
[[nodiscard]] consteval auto
poseVectorRead()
{
    if constexpr (Item::Selected)
    {
        return std::type_identity<std::tuple<>>{};
    }
    else
    {
        using Location = typename PoseLocationOf<Space, typename Item::PathType>::type;
        if constexpr (Location::part == PosePart::vectors && std::is_same_v<typename Location::UnitPath, UnitPath>)
        {
            return std::type_identity<std::tuple<typename Item::PathType>>{};
        }
        else
        {
            return std::type_identity<std::tuple<>>{};
        }
    }
}

/** The paths of the vectors of the pose at \a UnitPath in \a Space that the items \a Items read, in their order. */
template <typename Space, typename UnitPath, typename... Items>
using PoseVectorsRead =
    decltype(std::tuple_cat(std::declval<typename decltype(poseVectorRead<Space, UnitPath, Items>())::type>()...));

/** \returns the ReadUnit of the item \a Item in \a Space, among the items \a Items a model reads, in a
 * std::type_identity. A selected item is never a part of a pose, since a selection runs through a repeated block,
 * and no part of a pose is one. A rotation read with none of its pose's vectors is its own unit: its differences in the
 * pose are its own.
 */
template <typename Space, typename Item, typename... Items>
[[nodiscard]] consteval auto
readUnitOf()
{
    if constexpr (Item::Selected)
    {
        return std::type_identity<ReadUnit<Item, false>>{};
    }
    else
    {
        using UnitPath = typename PoseLocationOf<Space, typename Item::PathType>::type::UnitPath;
        if constexpr (std::is_void_v<UnitPath>)
        {
            return std::type_identity<ReadUnit<Item, false>>{};
        }
        else
        {
            using Vectors = PoseVectorsRead<Space, UnitPath, Items...>;
            if constexpr (std::tuple_size_v<Vectors> == 0)
            {
                return std::type_identity<ReadUnit<Item, false>>{};
            }
            else
            {
                return std::type_identity<ReadUnit<UnitPath, true, Vectors>>{};
            }
        }
    }
}

/** The ReadUnit of the item \a Item in \a Space, among the items in the tuple type \a Items. */
template <typename Space, typename Item, typename Items>
struct ReadUnitOfItem;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Space, typename Item, typename... Items>
struct ReadUnitOfItem<Space, Item, std::tuple<Items...>>
{
    using type = typename decltype(readUnitOf<Space, Item, Items...>())::type;
};

/// \endcond

/** The ReadUnit of the item \a Item in \a Space, among the items in the tuple type \a Items. */
template <typename Space, typename Item, typename Items>
using ReadUnitOf = typename ReadUnitOfItem<Space, Item, Items>::type;

/** The PoseGroup at the path \a UnitPath in \a Space, as \c type: the space itself for WholeSpace. */
template <typename Space, typename UnitPath>
struct PoseAtPath
{
    using type = PathTag<UnitPath>;  ///< the pose's tag
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Space>
struct PoseAtPath<Space, WholeSpace>
{
    using type = Space;
};

/// \endcond

/** The smaller pose of the rotation of the PoseGroup \a Pose and the vectors at the paths \a VectorPaths, as
 * \c type.
 */
template <typename Pose, typename VectorPaths>
struct SmallerPoseOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Pose, typename... VectorPaths>
struct SmallerPoseOf<Pose, std::tuple<VectorPaths...>>
{
    using type = PoseGroupIn<
        typename FrameOf<Pose>::type,
        std::tuple_element_t<0, CompositeBlocks<Pose>>,
        PathTag<VectorPaths>...>;
};

/// \endcond

/** \returns which part of a PoseGroup the block that the item \a Item reads in \a Space is, if any */
template <typename Space, typename Item>
[[nodiscard]] consteval PosePart
itemPosePart()
{
    if constexpr (Item::Selected)
    {
        return PosePart::none;
    }
    else
    {
        return posePartOf<Space, typename Item::PathType>;
    }
}

/** The units \a Kept so far and those of \a Rest after them, a pose taken once however many of its parts are read. */
template <typename Kept, typename... Rest>
struct ReadUnitsOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Kept>
struct ReadUnitsOf<std::tuple<Kept...>>
{
    using type = std::tuple<Kept...>;
};

template <typename... Kept, typename First, typename... Rest>
struct ReadUnitsOf<std::tuple<Kept...>, First, Rest...>
    : ReadUnitsOf<
          std::conditional_t<
              First::IsPose && (std::is_same_v<Kept, First> || ... || false),
              std::tuple<Kept...>,
              std::tuple<Kept..., First>>,
          Rest...>
{};

/// \endcond

/** The space of what the ReadUnit \a Unit takes from a state in \a Space, as \c type: the item's (ReadSpace), or
 * the smaller pose of the rotation and the vectors read.
 */
template <typename Space, typename Unit>
struct ReadUnitBlockOf
{
    /** the space the item takes */
    using type = ReadSpace<Space, typename Unit::TakenType>;
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Space, typename Path, typename VectorPaths>
struct ReadUnitBlockOf<Space, ReadUnit<Path, true, VectorPaths>>
{
    using type = typename SmallerPoseOf<typename PoseAtPath<Space, Path>::type, VectorPaths>::type;
};

/// \endcond

/** The space of what the ReadUnit \a Unit takes from a state in \a Space. */
template <typename Space, typename Unit>
using ReadUnitBlock = typename ReadUnitBlockOf<Space, Unit>::type;

/** The rows a path names in a state, in its values or, if \a Difference, in its differences, where they are one
 * block of a fixed size at a fixed place when the code is compiled: \a size rows from \a start, or, with \a start
 * negative, not known.
 */
struct StaticRows
{
    int start = -1;  ///< the first row, or negative where it is not known
    int size = 0;    ///< the number of rows

    /** \returns whether the rows are known */
    [[nodiscard]] constexpr bool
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

/** The \a Size coordinates a model reads, in the order ReadBlocks lays them out, where every one is known when the
 * code is compiled (\a known): a state's layout of fixed sizes, and no selection of repetitions (#132).
 */
template <int Size>
struct StaticLayout
{
    std::array<Eigen::Index, Size == Eigen::Dynamic ? 0 : std::size_t(Size)> indices{};  ///< the coordinates
    std::size_t count = 0;                                                               ///< how many are taken
    bool known = Size != Eigen::Dynamic;  ///< whether every coordinate is known

    /** Takes \a rows after the coordinates taken, or marks the layout not known if they are not known */
    constexpr void
    take(StaticRows rows)
    {
        if (!known || !rows.known() || count + std::size_t(rows.size) > indices.size())
        {
            known = false;
            return;
        }
        for (int j = 0; j < rows.size; ++j)
        {
            indices[count++] = rows.start + j;
        }
    }
};

/** How the items \a Items read a state in \a Space, as far as it is known when the code is compiled: compute()
 * lays out their coordinates as ReadBlocks does, unit by unit in the order the units first appear, a pose's
 * rotation and then its vectors in the order of the items. A class apart from ReadBlocks, so that its functions are
 * defined where ReadBlocks reads their results (staticReadLayout).
 */
template <typename Space, typename Items>
struct StaticReadLayout;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Space, typename... Items>
struct StaticReadLayout<Space, std::tuple<Items...>>
{
    template <std::size_t K>
    using Item = std::tuple_element_t<K, std::tuple<Items...>>;

    template <std::size_t K>
    using UnitOfItem = ReadUnitOf<Space, Item<K>, std::tuple<Items...>>;

    template <std::size_t J, std::size_t K>
    static constexpr bool SameUnit = std::is_same_v<UnitOfItem<J>, UnitOfItem<K>>;

    /** \returns whether no item before \a K has its unit */
    template <std::size_t K>
    [[nodiscard]] static consteval bool
    firstOfUnit()
    {
        return [&]<std::size_t... J>(std::index_sequence<J...>) {
            return !(SameUnit<J, K> || ... || false);
        }(std::make_index_sequence<K>{});
    }

    /** Takes into \a layout the rows of item \a Item, a block named by its path. */
    template <bool Difference, typename It, int N>
    static constexpr void
    takeBlock(StaticLayout<N> & layout)
    {
        if constexpr (It::Selected)
        {
            layout.known = false;
        }
        else
        {
            constexpr StaticRows rows = staticRows<Difference, Space, typename It::PathType>();
            layout.take(rows);
        }
    }

    /** Takes into \a layout the rows of item \a J, if it is a vector of the pose that is item \a K's unit. */
    template <bool Difference, std::size_t K, std::size_t J, int N>
    static constexpr void
    takeVector(StaticLayout<N> & layout)
    {
        if constexpr (SameUnit<J, K> && itemPosePart<Space, Item<J>>() == PosePart::vectors)
        {
            takeBlock<Difference, Item<J>>(layout);
        }
    }

    /** Takes into \a layout the rows of item \a K's unit, where \a K is the first item of it. */
    template <bool Difference, std::size_t K, int N>
    static constexpr void
    takeUnit(StaticLayout<N> & layout)
    {
        using Unit = UnitOfItem<K>;
        if constexpr (!Unit::IsPose)
        {
            takeBlock<Difference, Item<K>>(layout);
        }
        else if constexpr (firstOfUnit<K>())
        {
            using Smaller = ReadUnitBlock<Space, Unit>;
            constexpr StaticRows pose = staticRows<Difference, Space, typename Unit::TakenType>();
            constexpr int rotation =
                Difference ? Smaller::RotationDifferenceDimension : Smaller::RotationValueDimension;
            layout.take(pose.known() ? StaticRows{pose.start, rotation} : StaticRows{});
            [&]<std::size_t... J>(std::index_sequence<J...>) {
                (takeVector<Difference, K, J>(layout), ...);
            }(std::make_index_sequence<sizeof...(Items)>{});
        }
    }

    /** \returns the layout of the \a N coordinates read, in values or, if \a Difference, in differences */
    template <bool Difference, int N>
    [[nodiscard]] static constexpr StaticLayout<N>
    compute()
    {
        StaticLayout<N> layout;
        if constexpr (N != Eigen::Dynamic)
        {
            [&]<std::size_t... K>(std::index_sequence<K...>) {
                (takeUnit<Difference, K>(layout), ...);
            }(std::make_index_sequence<sizeof...(Items)>{});
            layout.known = layout.known && layout.count == layout.indices.size();
        }
        return layout;
    }
};

/// \endcond

/** The StaticLayout of the \a N coordinates that the items \a Items, a tuple, read from a state in \a Space, in
 * values or, if \a Difference, in differences.
 */
template <bool Difference, int N, typename Space, typename Items>
inline constexpr StaticLayout<N> staticReadLayout = StaticReadLayout<Space, Items>::template compute<Difference, N>();

/** The index set of the coordinates whose StaticLayout is \a Layout, where they are known when the code is compiled
 * (StaticIndexSet), and otherwise \a Runtime, the vector ReadBlocks builds when it is constructed.
 */
template <auto Layout, typename Runtime>
using ReadIndexSet = std::conditional_t<Layout.known, StaticIndexSet<Layout.indices>, Runtime>;

/** What ReadBlocks stores of the coordinates read: nothing where they are known when the code is compiled. */
struct NoStoredIndices
{};

/** \returns whether \a built, the coordinates ReadBlocks built, are \a known, those known when compiled */
template <typename Built, typename Known>
[[nodiscard]] bool
sameReadIndices(Built const & built, Known const & known)
{
    if (built.size() != known.size())
    {
        return false;
    }
    for (Eigen::Index i = 0; i < built.size(); ++i)
    {
        if (built[i] != known[i])
        {
            return false;
        }
    }
    return true;
}

/** The joint space of the units in the tuple type \a Units: the one unit's block, or the Composite of them. */
template <typename Space, typename Units>
struct JointSpaceOfUnits;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Space, typename Unit>
struct JointSpaceOfUnits<Space, std::tuple<Unit>>
{
    using type = ReadUnitBlock<Space, Unit>;
};

template <typename Space, typename First, typename Second, typename... Rest>
struct JointSpaceOfUnits<Space, std::tuple<First, Second, Rest...>>
{
    using type = Composite<ReadUnitBlock<Space, First>, ReadUnitBlock<Space, Second>, ReadUnitBlock<Space, Rest>...>;
};

/// \endcond

/** The blocks that the items \a Items read, resolved in \a Space: their rows in the state, in values
 * and in differences, and the joint space they form, in the order given. The vectors of a PoseGroup that
 * are read bring the smaller pose of its rotation and those vectors into the joint space, once, and are found
 * within it (ReadUnit).
 */
template <typename Space, typename... Items>
class ReadBlocks<Space, std::tuple<Items...>>
{
    static_assert(sizeof...(Items) > 0, "a model reads at least one block of the state");

    /** The ReadUnit of the item \a I. */
    template <typename I>
    using UnitOf = ReadUnitOf<Space, I, std::tuple<Items...>>;

    /** The units the items take, in the order they first appear. */
    using Units = typename ReadUnitsOf<std::tuple<>, UnitOf<Items>...>::type;

    /** Item \a K. */
    template <std::size_t K>
    using Item = std::tuple_element_t<K, std::tuple<Items...>>;

    /** Unit \a U. */
    template <std::size_t U>
    using Unit = std::tuple_element_t<U, Units>;

    /** \returns for each item, whether its unit is \a U */
    template <typename U>
    [[nodiscard]] static consteval std::array<bool, sizeof...(Items)>
    sameUnit()
    {
        return {std::is_same_v<U, UnitOf<Items>>...};
    }

    /** \returns the position among the units of the unit of item \a k */
    [[nodiscard]] static consteval std::size_t
    unitIndex(std::size_t k)
    {
        constexpr std::size_t count = sizeof...(Items);
        constexpr auto pose = std::array<bool, count>{UnitOf<Items>::IsPose...};
        constexpr auto same = std::array<std::array<bool, count>, count>{sameUnit<UnitOf<Items>>()...};
        std::array<std::size_t, count> index{};
        std::size_t next = 0;
        for (std::size_t i = 0; i < count; ++i)
        {
            bool found = false;
            if (pose[i])
            {
                for (std::size_t j = 0; j < i && !found; ++j)
                {
                    if (same[i][j])
                    {
                        index[i] = index[j];
                        found = true;
                    }
                }
            }
            if (!found)
            {
                index[i] = next++;
            }
        }
        return index[k];
    }

    /** \returns the first item whose unit is unit \a u */
    [[nodiscard]] static consteval std::size_t
    unitItem(std::size_t u)
    {
        for (std::size_t k = 0; k < sizeof...(Items); ++k)
        {
            if (unitIndex(k) == u)
            {
                return k;
            }
        }
        return sizeof...(Items);
    }

public:

    static constexpr std::size_t Count = sizeof...(Items);              ///< the number of blocks read
    static constexpr std::size_t UnitCount = std::tuple_size_v<Units>;  ///< the number of units they take

    /** The space of what is read: the one unit's block, or the Composite of them. Without a pose, the one block
     * read or the Composite of the blocks read.
     */
    using JointSpace = typename JointSpaceOfUnits<Space, Units>::type;

    /** Which part of a PoseGroup block \a K is, if any. */
    template <std::size_t K>
    static constexpr PosePart Part = itemPosePart<Space, Item<K>>();

    /** \returns which part of a PoseGroup block \a k is, if any */
    [[nodiscard]] static consteval PosePart
    part(std::size_t k)
    {
        constexpr auto parts = std::array<PosePart, sizeof...(Items)>{itemPosePart<Space, Items>()...};
        return parts[k];
    }

    static constexpr int Size = valueDimensionAtCompileTime<JointSpace>;        ///< the joint value dimension
    static constexpr int MaxSize = maxValueDimensionAtCompileTime<JointSpace>;  ///< a bound on it
    static constexpr int DifferenceSize =
        valueDimensionAtCompileTime<DifferenceSpace<JointSpace>>;  ///< the joint difference dimension
    static constexpr int DifferenceMaxSize =
        maxValueDimensionAtCompileTime<DifferenceSpace<JointSpace>>;  ///< a bound on it

private:

    /** The value coordinates read, as far as they are known when the code is compiled. */
    static constexpr StaticLayout<Size> ValueLayout = staticReadLayout<false, Size, Space, std::tuple<Items...>>;

    /** The difference coordinates read, as far as they are known when the code is compiled. */
    static constexpr StaticLayout<DifferenceSize> DifferenceLayout =
        staticReadLayout<true, DifferenceSize, Space, std::tuple<Items...>>;

    using BuiltIndices = IndexVector<Size, MaxSize>;                                ///< the value coordinates built
    using BuiltDifferenceIndices = IndexVector<DifferenceSize, DifferenceMaxSize>;  ///< the difference ones

public:

    /** The value coordinates read: where they are known when the code is compiled, an IndexRun or StaticIndices,
     * which hold nothing and which an expression reads as constants, and otherwise an IndexVector (#132).
     */
    using Indices = ReadIndexSet<ValueLayout, BuiltIndices>;

    /** The difference coordinates read, as Indices are the value coordinates. */
    using DifferenceIndices = ReadIndexSet<DifferenceLayout, BuiltDifferenceIndices>;

    using Selection = Coordinates<Indices, DifferenceIndices>;  ///< both, for a GaussianMarginal

    /** Whether the value coordinates read are known when the code is compiled. */
    static constexpr bool StaticValues = ValueLayout.known;

    /** Whether the difference coordinates read are known when the code is compiled. */
    static constexpr bool StaticDifferences = DifferenceLayout.known;

    /** Whether block \a K's rows in a state are one run (readsOneRun), so that rows() and
     * differenceRows() give them.
     */
    template <std::size_t K>
    static constexpr bool OneRun = readsOneRun<Item<K>>;

    /** Resolves the blocks' rows in \a space and the joint space they form, each item's with its
     * selection of \a selections, which is NoSelection for an item that reads its whole block.
     */
    explicit ReadBlocks(Space const & space, typename Items::SelectionType const &... selections)
        : m_space{makeSpace(space, std::forward_as_tuple(selections...))}
    {
        auto const chosen = std::forward_as_tuple(selections...);
        auto built = internal::uninitialized<BuiltIndices>();
        auto builtDifferences = internal::uninitialized<BuiltDifferenceIndices>();
        built.resize(valueDimension(m_space));
        builtDifferences.resize(differenceDimension(m_space));
        std::array<BlockRows, UnitCount> unitRows{};
        std::array<BlockRows, UnitCount> unitDifferenceRows{};
        std::array<Eigen::Index, UnitCount> unitStarts{};
        std::array<Eigen::Index, UnitCount> unitDifferenceStarts{};
        Eigen::Index offset = 0;
        Eigen::Index differenceOffset = 0;
        [&]<std::size_t... U>(std::index_sequence<U...>) {
            (
                [&] {
                    unitStarts[U] = offset;
                    unitDifferenceStarts[U] = differenceOffset;
                    if constexpr (Unit<U>::IsPose)
                    {
                        // The pose's rotation, then the vectors read (writePoseVectors()).
                        using Smaller = ReadUnitBlock<Space, Unit<U>>;
                        using Taken = typename Unit<U>::TakenType;
                        unitRows[U] = BlockRows{poseRows<false, Taken>(space).start, Smaller::RotationValueDimension};
                        unitDifferenceRows[U] =
                            BlockRows{poseRows<true, Taken>(space).start, Smaller::RotationDifferenceDimension};
                        for (Eigen::Index j = 0; j < unitRows[U].size; ++j)
                        {
                            built(offset + j) = unitRows[U].start + j;
                        }
                        for (Eigen::Index j = 0; j < unitDifferenceRows[U].size; ++j)
                        {
                            builtDifferences(differenceOffset + j) = unitDifferenceRows[U].start + j;
                        }
                        offset += unitRows[U].size;
                        differenceOffset += unitDifferenceRows[U].size;
                        writePoseVectors<U>(space, built, builtDifferences, offset, differenceOffset);
                    }
                    else
                    {
                        constexpr std::size_t k = unitItem(U);
                        unitRows[U] = writeItemRows<Item<k>, false>(space, std::get<k>(chosen), built, offset);
                        unitDifferenceRows[U] = writeItemRows<Item<k>, true>(
                            space,
                            std::get<k>(chosen),
                            builtDifferences,
                            differenceOffset
                        );
                        offset += unitRows[U].size;
                        differenceOffset += unitDifferenceRows[U].size;
                    }
                }(),
                ...
            );
        }(std::make_index_sequence<UnitCount>{});
        EMRYS_FILTER_ASSERT(offset == built.size() && differenceOffset == builtDifferences.size());
        // A block that is its unit, or a pose's rotation, starts in the joint vector where its unit does; a pose's
        // vector was placed by writePoseVectors().
        [&]<std::size_t... K>(std::index_sequence<K...>) {
            (
                [&] {
                    constexpr std::size_t u = unitIndex(K);
                    if constexpr (!Unit<u>::IsPose || Part<K> == PosePart::rotation)
                    {
                        m_rows[K] = unitRows[u];
                        m_differenceRows[K] = unitDifferenceRows[u];
                        m_jointStarts[K] = unitStarts[u];
                        m_jointDifferenceStarts[K] = unitDifferenceStarts[u];
                    }
                    m_rotationStarts[K] = unitRows[u].start;
                    m_jointRotationStarts[K] = unitStarts[u];
                    m_rotationDifferenceStarts[K] = unitDifferenceRows[u].start;
                    m_jointRotationDifferenceStarts[K] = unitDifferenceStarts[u];
                }(),
                ...
            );
        }(std::make_index_sequence<Count>{});
        EMRYS_FILTER_ASSERT(distinctIndices(built) && "a model must not read a coordinate twice");
        // Coordinates known when the code is compiled are the ones built, which are then not kept.
        if constexpr (StaticValues)
        {
            EMRYS_FILTER_ASSERT(sameReadIndices(built, StaticValueIndices));
        }
        else
        {
            m_indices = built;
        }
        if constexpr (StaticDifferences)
        {
            EMRYS_FILTER_ASSERT(sameReadIndices(builtDifferences, StaticDifferenceIndices));
        }
        else
        {
            m_differenceIndices = builtDifferences;
        }
    }

    /** \returns the first row in a state's values of the rotation of the pose that block \a k is a vector of */
    [[nodiscard]] Eigen::Index
    rotationStart(std::size_t k) const
    {
        return m_rotationStarts[k];
    }

    /** \returns the first row in the joint vector of values of the rotation of the pose that block \a k is a vector
     * of
     */
    [[nodiscard]] Eigen::Index
    jointRotationStart(std::size_t k) const
    {
        return m_jointRotationStarts[k];
    }

    /** \returns the first row in a state's differences of the rotation of the pose that block \a k is a vector of */
    [[nodiscard]] Eigen::Index
    rotationDifferenceStart(std::size_t k) const
    {
        return m_rotationDifferenceStarts[k];
    }

    /** \returns the first row in the joint vector of differences of the rotation of the pose that block \a k is a
     * vector of
     */
    [[nodiscard]] Eigen::Index
    jointRotationDifferenceStart(std::size_t k) const
    {
        return m_jointRotationDifferenceStarts[k];
    }

    /** \returns \a f(pose), with \a pose the smaller pose in the joint space that block \a K, a vector of an
     * PoseGroup, is read in
     */
    template <std::size_t K, typename F>
    decltype(auto)
    withPoseOf(F && f) const
    {
        static_assert(Part<K> == PosePart::vectors, "the block is a vector of no pose");
        if constexpr (UnitCount == 1)
        {
            return f(m_space);
        }
        else
        {
            return f(m_space.template block<unitIndex(K)>());
        }
    }

    /** \returns the joint space of the blocks read, with their parameters */
    [[nodiscard]] JointSpace const &
    space() const
    {
        return m_space;
    }

    /** \returns the space of block \a K, with its parameters. A part of a pose has none of its own in the joint
     * space, which holds the pose: ResolvedReads takes such a part's space from the state.
     */
    template <std::size_t K>
    [[nodiscard]] auto const &
    blockSpace() const
    {
        static_assert(Part<K> == PosePart::none, "a part of a pose has no block of its own in the joint space");
        if constexpr (UnitCount == 1)
        {
            return m_space;
        }
        else
        {
            return m_space.template block<unitIndex(K)>();
        }
    }

    /** \returns the state's value coordinates read, block after block, known when the code is compiled where the
     * state's layout is (Indices)
     */
    [[nodiscard]] Indices const &
    indices() const
    {
        if constexpr (StaticValues)
        {
            return StaticValueIndices;
        }
        else
        {
            return m_indices;
        }
    }

    /** \returns the state's difference coordinates read, block after block: rows of its covariance, known when the
     * code is compiled where the state's layout is (DifferenceIndices)
     */
    [[nodiscard]] DifferenceIndices const &
    differenceIndices() const
    {
        if constexpr (StaticDifferences)
        {
            return StaticDifferenceIndices;
        }
        else
        {
            return m_differenceIndices;
        }
    }

    /** \returns the coordinates read, for a GaussianMarginal */
    [[nodiscard]] Selection
    selection() const
    {
        return {indices(), differenceIndices()};
    }

    /** \returns block \a k's rows in a state's values, where they are one run (OneRun); of any other
     * block, only their number, its rows being indices() from jointStart()
     */
    [[nodiscard]] BlockRows const &
    rows(std::size_t k) const
    {
        return m_rows[k];
    }

    /** \returns block \a k's rows in a state's differences, as rows() gives those of its values */
    [[nodiscard]] BlockRows const &
    differenceRows(std::size_t k) const
    {
        return m_differenceRows[k];
    }

    /** \returns block \a k's first row in the joint vector of values */
    [[nodiscard]] Eigen::Index
    jointStart(std::size_t k) const
    {
        return m_jointStarts[k];
    }

    /** \returns block \a k's first row in the joint vector of differences */
    [[nodiscard]] Eigen::Index
    jointDifferenceStart(std::size_t k) const
    {
        return m_jointDifferenceStarts[k];
    }

private:

    /** \returns the rows of the pose at the path \a Path (WholeSpace for the state itself) in a state in \a space,
     * in values, or in differences if \a Difference
     */
    template <bool Difference, typename Path>
    [[nodiscard]] static BlockRows
    poseRows(Space const & space)
    {
        if constexpr (std::is_same_v<Path, WholeSpace>)
        {
            return BlockRows{0, rowsOf<Difference>(space)};
        }
        else if constexpr (Difference)
        {
            return differenceBlockRows<Path>(space);
        }
        else
        {
            return blockRows<Path>(space);
        }
    }

    /** Writes the rows of the vectors that unit \a U, a pose, reads, in the order the items read them, into the
     * coordinates read from \a offset and \a differenceOffset on, which it advances past them, and each one's rows
     * and first rows in the joint vectors
     */
    template <std::size_t U>
    void
    writePoseVectors(
        Space const & space,
        BuiltIndices & built,
        BuiltDifferenceIndices & builtDifferences,
        Eigen::Index & offset,
        Eigen::Index & differenceOffset
    )
    {
        [&]<std::size_t... K>(std::index_sequence<K...>) {
            (writePoseVector<U, K>(space, built, builtDifferences, offset, differenceOffset), ...);
        }(std::make_index_sequence<Count>{});
    }

    /** Writes block \a K's rows as writePoseVectors() does, if the block is a vector of unit \a U, a pose. A member
     * function, since GCC 14 does not find the class's members from a lambda that a pack expansion repeats.
     */
    template <std::size_t U, std::size_t K>
    void
    writePoseVector(
        [[maybe_unused]] Space const & space,
        [[maybe_unused]] BuiltIndices & built,
        [[maybe_unused]] BuiltDifferenceIndices & builtDifferences,
        [[maybe_unused]] Eigen::Index & offset,
        [[maybe_unused]] Eigen::Index & differenceOffset
    )
    {
        if constexpr (unitIndex(K) == U && Part<K> == PosePart::vectors)
        {
            using Path = typename Item<K>::PathType;
            m_rows[K] = blockRows<Path>(space);
            m_differenceRows[K] = differenceBlockRows<Path>(space);
            m_jointStarts[K] = offset;
            m_jointDifferenceStarts[K] = differenceOffset;
            for (Eigen::Index j = 0; j < m_rows[K].size; ++j)
            {
                built(offset + j) = m_rows[K].start + j;
            }
            for (Eigen::Index j = 0; j < m_differenceRows[K].size; ++j)
            {
                builtDifferences(differenceOffset + j) = m_differenceRows[K].start + j;
            }
            offset += m_rows[K].size;
            differenceOffset += m_differenceRows[K].size;
        }
    }

    /** \returns the smaller pose \a Smaller of the rotation of \a pose and the blocks of \a space at the paths
     * \a VectorPaths
     */
    template <typename Smaller, typename Pose, typename... VectorPaths>
    [[nodiscard]] static Smaller
    smallerPose(Pose const & pose, Space const & space, std::type_identity<std::tuple<VectorPaths...>>)
    {
        return Smaller{pose.rotation(), pathBlock<VectorPaths>(space)...};
    }

    /** \returns the space of what unit \a U takes from \a space, the selections being \a chosen */
    template <std::size_t U, typename Chosen>
    [[nodiscard]] static ReadUnitBlock<Space, Unit<U>>
    unitSpace(Space const & space, [[maybe_unused]] Chosen const & chosen)
    {
        using Taken = typename Unit<U>::TakenType;
        using Vectors = std::type_identity<typename Unit<U>::VectorPathsType>;
        if constexpr (!Unit<U>::IsPose)
        {
            constexpr std::size_t k = unitItem(U);
            return itemSpace<Item<k>>(space, std::get<k>(chosen));
        }
        else if constexpr (std::is_same_v<Taken, WholeSpace>)
        {
            return smallerPose<ReadUnitBlock<Space, Unit<U>>>(space, space, Vectors{});
        }
        else
        {
            return smallerPose<ReadUnitBlock<Space, Unit<U>>>(pathBlock<Taken>(space), space, Vectors{});
        }
    }

    /** \returns the units' spaces from \a space, as one block or their Composite, the selections being
     * \a chosen
     */
    template <typename Chosen>
    [[nodiscard]] static JointSpace
    makeSpace(Space const & space, Chosen const & chosen)
    {
        return [&]<std::size_t... U>(std::index_sequence<U...>) -> JointSpace {
            if constexpr (UnitCount == 1)
            {
                return unitSpace<0>(space, chosen);
            }
            else
            {
                return JointSpace{unitSpace<U>(space, chosen)...};
            }
        }(std::make_index_sequence<UnitCount>{});
    }

    JointSpace m_space;                                            ///< the joint space
    std::array<BlockRows, Count> m_rows{};                         ///< each block's rows in a state's values
    std::array<BlockRows, Count> m_differenceRows{};               ///< each block's rows in a state's differences
    std::array<Eigen::Index, Count> m_rotationStarts{};            ///< each pose vector's rotation's first value row
    std::array<Eigen::Index, Count> m_jointRotationStarts{};       ///< and its first row in the joint values
    std::array<Eigen::Index, Count> m_rotationDifferenceStarts{};  ///< its first difference row
    std::array<Eigen::Index, Count> m_jointRotationDifferenceStarts{};  ///< and its first in the joint differences
    std::array<Eigen::Index, Count> m_jointStarts{};                    ///< each block's first row in the joint values
    std::array<Eigen::Index, Count> m_jointDifferenceStarts{};  ///< each block's first row in the joint differences

    /** The value coordinates read, where they are known when the code is compiled. */
    static constexpr std::conditional_t<StaticValues, Indices, NoStoredIndices> StaticValueIndices{};

    /** The difference coordinates read, where they are known when the code is compiled. */
    static constexpr std::conditional_t<StaticDifferences, DifferenceIndices, NoStoredIndices>
        StaticDifferenceIndices{};

    /** The value coordinates read, where they are not known when the code is compiled. */
    EMRYS_FILTER_NO_UNIQUE_ADDRESS std::conditional_t<StaticValues, NoStoredIndices, Indices> m_indices;

    /** The difference coordinates read, where they are not known when the code is compiled. */
    EMRYS_FILTER_NO_UNIQUE_ADDRESS std::conditional_t<StaticDifferences, NoStoredIndices, DifferenceIndices>
        m_differenceIndices;
};

/** The blocks a whole-state model reads (decisions.md [whole-state-models]): the whole state in
 * \a Space as one block, its rows every row, with the same interface as the blocks named by paths.
 */
template <typename Space>
class ReadBlocks<Space, std::tuple<ReadItem<WholeSpace, Space>>>
{
public:

    static constexpr std::size_t Count = 1;  ///< one block, the whole state

    /** The whole state is one run of rows. */
    template <std::size_t K>
    static constexpr bool OneRun = true;

    /** The space of the block read: the state's. */
    using JointSpace = Space;

    /** The whole state is a part of no pose. */
    template <std::size_t K>
    static constexpr PosePart Part = PosePart::none;

    /** \returns PosePart::none: the whole state is a part of no pose */
    [[nodiscard]] static consteval PosePart
    part(std::size_t)
    {
        return PosePart::none;
    }

    static constexpr int Size = valueDimensionAtCompileTime<Space>;        ///< the value dimension
    static constexpr int MaxSize = maxValueDimensionAtCompileTime<Space>;  ///< a bound on it
    static constexpr int DifferenceSize =
        valueDimensionAtCompileTime<DifferenceSpace<Space>>;  ///< the difference dimension
    static constexpr int DifferenceMaxSize = maxValueDimensionAtCompileTime<DifferenceSpace<Space>>;  ///< a bound on it
    /** Whether the value coordinates, every one, are known when the code is compiled: where the state's size is. */
    static constexpr bool StaticValues = Size != Eigen::Dynamic;

    /** Whether the difference coordinates are known when the code is compiled, as StaticValues. */
    static constexpr bool StaticDifferences = DifferenceSize != Eigen::Dynamic;

    /** Every value coordinate: an IndexRun where the state's size is fixed, and an IndexVector otherwise (#132). */
    using Indices = std::conditional_t<StaticValues, IndexRun<0, StaticValues ? Size : 0>, IndexVector<Size, MaxSize>>;

    /** Every difference coordinate, as Indices every value coordinate. */
    using DifferenceIndices = std::conditional_t<
        StaticDifferences,
        IndexRun<0, StaticDifferences ? DifferenceSize : 0>,
        IndexVector<DifferenceSize, DifferenceMaxSize>>;

    using Selection = Coordinates<Indices, DifferenceIndices>;  ///< both, for a GaussianMarginal

    /** The whole of \a space. */
    explicit ReadBlocks(Space const & space)
        : m_rows{0, valueDimension(space)}
        , m_differenceRows{0, differenceDimension(space)}
        , m_space{space}
    {
        if constexpr (!StaticValues)
        {
            m_indices = Indices::LinSpaced(m_rows.size, 0, m_rows.size - 1);
        }
        if constexpr (!StaticDifferences)
        {
            m_differenceIndices = DifferenceIndices::LinSpaced(m_differenceRows.size, 0, m_differenceRows.size - 1);
        }
    }

    /** \returns the state's space */
    [[nodiscard]] JointSpace const &
    space() const
    {
        return m_space;
    }

    /** \returns the state's space, the one block's */
    template <std::size_t K>
    [[nodiscard]] JointSpace const &
    blockSpace() const
    {
        return m_space;
    }

    /** \returns every value coordinate */
    [[nodiscard]] Indices const &
    indices() const
    {
        if constexpr (StaticValues)
        {
            return StaticValueIndices;
        }
        else
        {
            return m_indices;
        }
    }

    /** \returns every difference coordinate */
    [[nodiscard]] DifferenceIndices const &
    differenceIndices() const
    {
        if constexpr (StaticDifferences)
        {
            return StaticDifferenceIndices;
        }
        else
        {
            return m_differenceIndices;
        }
    }

    /** \returns the coordinates read, for a GaussianMarginal */
    [[nodiscard]] Selection
    selection() const
    {
        return {indices(), differenceIndices()};
    }

    /** \returns the rows of the state's values */
    [[nodiscard]] BlockRows const &
    rows(std::size_t) const
    {
        return m_rows;
    }

    /** \returns the rows of the state's differences */
    [[nodiscard]] BlockRows const &
    differenceRows(std::size_t) const
    {
        return m_differenceRows;
    }

    /** \returns 0, the block's first row in the joint vector of values */
    [[nodiscard]] Eigen::Index
    jointStart(std::size_t) const
    {
        return 0;
    }

    /** \returns 0, the block's first row in the joint vector of differences */
    [[nodiscard]] Eigen::Index
    jointDifferenceStart(std::size_t) const
    {
        return 0;
    }

    /** \returns 0. Never called, since the whole state is a vector of no pose; here, as withPoseOf() is, so that
     * the code that turns a vector's columns compiles for every ReadBlocks.
     */
    [[nodiscard]] static Eigen::Index
    rotationStart(std::size_t)
    {
        return 0;
    }

    /** \returns 0, as rotationStart() does */
    [[nodiscard]] static Eigen::Index
    jointRotationStart(std::size_t)
    {
        return 0;
    }

    /** \returns 0, as rotationStart() does */
    [[nodiscard]] static Eigen::Index
    rotationDifferenceStart(std::size_t)
    {
        return 0;
    }

    /** \returns 0, as rotationStart() does */
    [[nodiscard]] static Eigen::Index
    jointRotationDifferenceStart(std::size_t)
    {
        return 0;
    }

    /** Never called, since the whole state is a vector of no pose; here so that the code that turns a vector's
     * columns compiles for every ReadBlocks.
     */
    template <std::size_t K, typename F>
    decltype(auto)
    withPoseOf(F && f) const
    {
        return f(m_space);
    }

private:

    /** Every value coordinate, where the state's size is fixed. */
    static constexpr std::conditional_t<StaticValues, Indices, NoStoredIndices> StaticValueIndices{};

    /** Every difference coordinate, where the state's size is fixed. */
    static constexpr std::conditional_t<StaticDifferences, DifferenceIndices, NoStoredIndices>
        StaticDifferenceIndices{};

    BlockRows m_rows;            ///< every row of a state's values
    BlockRows m_differenceRows;  ///< every row of a state's differences

    /** Every value coordinate, where the state's size is not fixed. */
    EMRYS_FILTER_NO_UNIQUE_ADDRESS std::conditional_t<StaticValues, NoStoredIndices, Indices> m_indices;

    /** Every difference coordinate, where the state's size is not fixed. */
    EMRYS_FILTER_NO_UNIQUE_ADDRESS std::conditional_t<StaticDifferences, NoStoredIndices, DifferenceIndices>
        m_differenceIndices;

    Space m_space;  ///< the state's space
};

/** What a whole-state model reads in place of reads() (decisions.md [whole-state-models]): the
 * whole state in \a Space as one item, read under the state's own space, which is then the model's
 * input space.
 */
template <typename Space>
struct ReadsWhole
{
    static constexpr std::size_t Count = 1;  ///< one item

    /** The input space: the state's. */
    using InputSpace = Space;

    /** The one item: the whole state. */
    template <std::size_t I>
    using Item = ReadItem<WholeSpace, Space>;
};

/** Whether \a Model reads the whole state: it was given no reads() (decisions.md [whole-state-models]). */
template <typename Model>
inline constexpr bool readsWholeState = !Model::template has<NamedArgumentKind::reads>;

/** Refuses the whole-state model \a Model where models are placed or put side by side, by on(), onEach(),
 * and blockwise(), which work through the paths of reads() and writes() (decisions.md
 * [whole-state-models]). The assertion is a class's, which fires where wholeStateRefused is read,
 * before the caller's own assertions: a consteval function's waits for its body, and MSVC 19.51
 * reported blockwise()'s first.
 */
template <typename Model>
struct WholeStateRefusal
{
    static_assert(
        !readsWholeState<Model>,
        "a model without reads() and writes() reads and writes the whole state, so it is not placed by on() or "
        "onEach() or put side by side by blockwise(): give it reads() and writes() to name its blocks"
    );

    static constexpr bool value = true;  ///< read to make the assertion
};

/** True once WholeStateRefusal has refused a whole-state \a Model: assert it where models are placed
 * or put side by side.
 */
template <typename Model>
inline constexpr bool wholeStateRefused = WholeStateRefusal<Model>::value;

/** \returns whether the parts of \a model that read repetitions of a block of \a space under one name
 * select the same ones (decisions.md [composed-selections]): a blockwise model holds the selection of the
 * first part that reads a name, and every part's function reads its input by that name. A
 * blockwise model's function and a placed model's answer for their parts, with \c selectionsAgree(space);
 * any other model has no parts, and one whose reads() selects nothing has nothing to compare.
 */
template <typename Model, typename Space>
[[nodiscard]] bool
selectionsAgree([[maybe_unused]] Model const & model, [[maybe_unused]] Space const & space)
{
    if constexpr (readsWholeState<Model>)
    {
        return true;
    }
    else if constexpr (!Model::template NamedArgumentType<NamedArgumentKind::reads>::Selected)
    {
        return true;
    }
    else if constexpr (requires { model.function().selectionsAgree(space); })
    {
        return model.function().selectionsAgree(space);
    }
    else
    {
        return true;
    }
}

/** What \a Model reads in the state space \a Space: its reads(), or ReadsWhole for a whole-state model. */
template <typename Model, typename Space>
using ReadsIn = std::conditional_t<
    readsWholeState<Model>,
    ReadsWhole<Space>,
    typename Model::template NamedArgumentType<NamedArgumentKind::reads>>;

/** A TagPaths of the paths in the tuple type \a Tuple. */
template <typename Tuple>
struct TagPathsOfTuple;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Paths>
struct TagPathsOfTuple<std::tuple<Paths...>>
{
    using type = TagPaths<Paths...>;
};

/// \endcond

/** Whether the affine() named argument \a Named names \a Name; false for NoNamedArgument. */
template <typename Named, typename Name>
inline constexpr bool affineNames = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Names, typename Name>
inline constexpr bool affineNames<Affine<Names...>, Name> = (std::is_same_v<Names, Name> || ...);

/// \endcond

/** \returns \a Name's instance for the block \a block it stands for in a model's input: the block
 * itself where \a Name is its type, the empty instance where \a Name is a fixed-size space, and
 * otherwise a default instance fitted to the block's value dimension
 */
template <typename Name, typename Block>
[[nodiscard]] Name
nameOf(Block const & block)
{
    if constexpr (std::is_same_v<Name, Block>)
    {
        return block;
    }
    else if constexpr (FixedSizeSpace<Name>)
    {
        return Name{};
    }
    else
    {
        auto name = Name{};
        fitValueDimension(name, valueDimension(block));
        return name;
    }
}

/** \returns whether every item of \a Model's reads() is named in its affine(), or for a whole-state
 * model whether its function says it is affine, as a matrix model's does: the function is then
 * affine in its whole input, so its Jacobian is the same at every point
 */
template <typename Model>
[[nodiscard]] consteval bool
affineInEverything()
{
    if constexpr (readsWholeState<Model>)
    {
        return requires { requires Model::FunctionType::IsAffine; };
    }
    else
    {
        using AffineArgument = typename Model::template NamedArgumentType<NamedArgumentKind::affine>;
        return []<typename... Items>(Reads<Items...> const *) {
            return (affineNames<AffineArgument, typename Items::NameType> && ... && true);
        }(static_cast<typename Model::template NamedArgumentType<NamedArgumentKind::reads> const *>(nullptr));
    }
}

/** A model \a Model's reads() resolved against the state space \a Space and a call's arguments
 * \a Arguments, a tuple of the arguments as the call holds them (decisions.md [model-arguments]): which
 * items name blocks of the state and which the call's arguments, the model's input space built from
 * both, the layout of the function's input vector, and the gathering of that vector once per
 * evaluation from a joint vector of the blocks read or from the whole state, and from the arguments.
 * The measurement and process resolvers build on it. Valid while the arguments and the space are.
 */
template <typename Model, typename Arguments, typename Space>
class ResolvedReads
{
public:

    using ModelType = Model;  ///< the model
    using SpaceType = Space;  ///< the state's space

    /// whether the model reads the whole state, with no reads() (decisions.md [whole-state-models])
    static constexpr bool Whole = readsWholeState<Model>;

    /** The reads() named argument, or ReadsWhole for a whole-state model. */
    using ReadsArgument = ReadsIn<Model, Space>;

    static constexpr std::size_t ItemCount = ReadsArgument::Count;  ///< the items of reads()

    /** Item \a I of reads(). */
    template <std::size_t I>
    using Item = typename ReadsArgument::template Item<I>;

    /** The input space: the Composite of the items' names, in order. */
    using In = typename ReadsArgument::InputSpace;

    /** The call's arguments, as the call holds them. */
    using ArgumentsType = Arguments;

    static constexpr std::size_t ArgumentCount = std::tuple_size_v<Arguments>;  ///< how many

    /** Argument \a J. */
    template <std::size_t J>
    using Argument = std::tuple_element_t<J, Arguments>;

protected:

    /** \returns whether item \a I names a block of the state: its first tag is in the space */
    template <std::size_t I>
    [[nodiscard]] static consteval bool
    itemInState()
    {
        if constexpr (Whole)
        {
            return true;
        }
        else
        {
            return []<typename First, typename... Rest>(TagPath<First, Rest...> *) {
                return countTag<First, Space>() > 0;
            }(static_cast<typename Item<I>::PathType *>(nullptr));
        }
    }

    /** \returns the argument that item \a I, which the state lacks, names by its tag, or
     * ArgumentCount if none does, after checking the item is one tag
     */
    template <std::size_t I>
    [[nodiscard]] static consteval std::size_t
    argumentOfItem()
    {
        if constexpr (itemInState<I>())
        {
            return ArgumentCount;
        }
        else
        {
            static_assert(
                Item<I>::SingleTag,
                "an item of reads() that names no block of the state names an input of the call by one tag, so a "
                "path of several tags must be in the state"
            );
            static_assert(
                !Item<I>::Selected,
                "a selected item of reads() names a block of the state, since an item the state lacks is an input "
                "of the call, which has no repetitions to select"
            );
            using Tag = PathTag<typename Item<I>::PathType>;
            constexpr auto matches = []<std::size_t... J>(std::index_sequence<J...>) {
                return std::array<bool, ArgumentCount + 1>{std::is_same_v<InputTag<Argument<J>>, Tag>..., false};
            }(std::make_index_sequence<ArgumentCount>{});
            for (std::size_t j = 0; j < ArgumentCount; ++j)
            {
                if (matches[j])
                {
                    return j;
                }
            }
            return ArgumentCount;
        }
    }

    // These are consteval functions of an index rather than static constexpr arrays: MSVC reads a
    // class template's constexpr array members in a class-scope static_assert before it has
    // initialized them ("read of an uninitialized symbol"), and a function has nothing to read.

    /** \returns whether item \a i names a block of the state */
    [[nodiscard]] static consteval bool
    inState(std::size_t i)
    {
        return []<std::size_t... I>(std::size_t item, std::index_sequence<I...>) {
            return ((I == item && itemInState<I>()) || ... || false);
        }(i, std::make_index_sequence<ItemCount>{});
    }

    /** \returns the argument item \a i names, or ArgumentCount */
    [[nodiscard]] static consteval std::size_t
    argumentOf(std::size_t i)
    {
        return []<std::size_t... I>(std::size_t item, std::index_sequence<I...>) {
            std::size_t found = ArgumentCount;
            ((I == item ? (found = argumentOfItem<I>(), 0) : 0), ...);
            return found;
        }(i, std::make_index_sequence<ItemCount>{});
    }

    static_assert(
        []<std::size_t... I>(std::index_sequence<I...>) {
            return ((itemInState<I>() || argumentOfItem<I>() < ArgumentCount) && ...);
        }(std::make_index_sequence<ItemCount>{}),
        "the model reads an input that the state lacks, which the call must give as an uncertain input over the "
        "tag's space or as sure<Tag>(value)"
    );

    /** \returns whether argument \a J, if it is an input, is read by some item */
    template <std::size_t J>
    [[nodiscard]] static consteval bool
    argumentRead()
    {
        if constexpr (std::is_void_v<InputTag<Argument<J>>>)
        {
            return true;
        }
        else
        {
            return []<std::size_t... I>(std::index_sequence<I...>) {
                return ((argumentOfItem<I>() == J) || ... || false);
            }(std::make_index_sequence<ItemCount>{});
        }
    }

    static_assert(
        []<std::size_t... J>(std::index_sequence<J...>) {
            return (argumentRead<J>() && ... && true);
        }(std::make_index_sequence<ArgumentCount>{}),
        "the call was given an input the model does not read"
    );

    /** \returns whether argument \a j is an uncertain input; false for ArgumentCount, no argument */
    [[nodiscard]] static consteval bool
    uncertainArgument(std::size_t j)
    {
        return []<std::size_t... J>(std::size_t argument, std::index_sequence<J...>) {
            return ((J == argument && argumentKind<Argument<J>> == ArgumentKind::uncertain) || ... || false);
        }(j, std::make_index_sequence<ArgumentCount>{});
    }

    /** \returns whether item \a i names an uncertain input */
    [[nodiscard]] static consteval bool
    argumentIsUncertain(std::size_t i)
    {
        return !inState(i) && uncertainArgument(argumentOf(i));
    }

    /** \returns the number of items that name blocks of the state (\a state), or uncertain inputs */
    [[nodiscard]] static consteval std::size_t
    countItems(bool state)
    {
        std::size_t count = 0;
        for (std::size_t i = 0; i < ItemCount; ++i)
        {
            if (state ? inState(i) : argumentIsUncertain(i))
            {
                ++count;
            }
        }
        return count;
    }

public:

    static constexpr std::size_t StateCount = countItems(true);   ///< the items that name blocks of the state
    static constexpr std::size_t InputCount = countItems(false);  ///< the items that name uncertain inputs

protected:

    /** \returns the \a n th item (from 0) that names a block of the state (\a state), or an uncertain
     * input, or ItemCount when there are fewer
     */
    [[nodiscard]] static consteval std::size_t
    itemWhere(bool state, std::size_t n)
    {
        std::size_t seen = 0;
        for (std::size_t i = 0; i < ItemCount; ++i)
        {
            if (state ? inState(i) : argumentIsUncertain(i))
            {
                if (seen == n)
                {
                    return i;
                }
                ++seen;
            }
        }
        return ItemCount;
    }

    /** \returns the \a k th item that names a block of the state */
    [[nodiscard]] static consteval std::size_t
    stateItems(std::size_t k)
    {
        return itemWhere(true, k);
    }

    /** \returns the \a p th item that names an uncertain input */
    [[nodiscard]] static consteval std::size_t
    inputItems(std::size_t p)
    {
        return itemWhere(false, p);
    }

    /** \returns the position of item \a i among the state items */
    [[nodiscard]] static consteval std::size_t
    stateIndexOf(std::size_t i)
    {
        for (std::size_t k = 0; k < StateCount; ++k)
        {
            if (stateItems(k) == i)
            {
                return k;
            }
        }
        return StateCount;
    }

    /** \returns the position of item \a i among the uncertain input items */
    [[nodiscard]] static consteval std::size_t
    inputIndexOf(std::size_t i)
    {
        for (std::size_t p = 0; p < InputCount; ++p)
        {
            if (inputItems(p) == i)
            {
                return p;
            }
        }
        return InputCount;
    }

public:

    /** The paths of the blocks of the state read, as a TagPaths, in the order of reads(). */
    using StatePaths = typename TagPathsOfTuple<decltype([]<std::size_t... K>(std::index_sequence<K...>) {
        return std::tuple<typename Item<stateItems(K)>::PathType...>{};
    }(std::make_index_sequence<StateCount>{}))>::type;

    /** The items that name blocks of the state, as a tuple, in the order of reads(). */
    using StateItems = decltype([]<std::size_t... K>(std::index_sequence<K...>) {
        return std::tuple<Item<stateItems(K)>...>{};
    }(std::make_index_sequence<StateCount>{}));

    /** The blocks of the state the model reads, resolved. */
    using Reads = ReadBlocks<Space, StateItems>;

    /** A vector in the input space, in \a T. */
    template <typename T>
    using InVector = typename Moments<In, T>::VectorType;

    /** Resolves the reads() of \a model, which holds each item's selection, against \a space and the
     * call's \a arguments, which both outlive this.
     */
    ResolvedReads(Arguments const & arguments, Space const & space, Model const & model)
        : m_arguments{arguments}
        , m_stateSpace{&space}
        , m_reads{makeReads(space, model)}
        , m_in{makeIn(arguments)}
        , m_stateDifferenceSize{differenceDimension(space)}
    {
        if constexpr (Whole)
        {
            m_valueRows[0] = BlockRows{0, valueDimension(m_in)};
            m_differenceRows[0] = BlockRows{0, differenceDimension(m_in)};
        }
        else
        {
            static_assert(checkReadNames<ReadsArgument, Space>());
            EMRYS_FILTER_ASSERT(
                selectionsAgree(model, space)
                && "parts of a blockwise model that read repetitions of a block under one name select the same ones"
            );
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                ((m_valueRows[I] = blockRows<typename Item<I>::NameType>(m_in),
                  m_differenceRows[I] = differenceBlockRows<typename Item<I>::NameType>(m_in)),
                 ...);
            }(std::make_index_sequence<ItemCount>{});
        }
    }

    /** \returns the call's arguments */
    [[nodiscard]] Arguments const &
    arguments() const
    {
        return m_arguments;
    }

    /** \returns the blocks of the state read, resolved */
    [[nodiscard]] Reads const &
    reads() const
    {
        return m_reads;
    }

    /** \returns the model's input space instance */
    [[nodiscard]] In const &
    in() const
    {
        return m_in;
    }

    /** \returns the state's difference dimension */
    [[nodiscard]] Eigen::Index
    stateDifferenceSize() const
    {
        return m_stateDifferenceSize;
    }

    /** \returns item \a i's rows in the input's values */
    [[nodiscard]] BlockRows const &
    valueRows(std::size_t i) const
    {
        return m_valueRows[i];
    }

    /** \returns item \a i's rows in the input's differences */
    [[nodiscard]] BlockRows const &
    differenceRows(std::size_t i) const
    {
        return m_differenceRows[i];
    }

    /** \returns the uncertain inputs of the call, in the order the model reads them */
    [[nodiscard]] auto
    inputs() const
    {
        return [&]<std::size_t... P>(std::index_sequence<P...>) {
            return std::tuple<Argument<argumentOf(inputItems(P))> const &...>{
                std::get<argumentOf(inputItems(P))>(m_arguments)...
            };
        }(std::make_index_sequence<InputCount>{});
    }

    /** \returns whether every uncertain input is named in the model's affine() */
    [[nodiscard]] static consteval bool
    inputsAffine()
    {
        using AffineArgument = typename Model::template NamedArgumentType<NamedArgumentKind::affine>;
        return []<std::size_t... P>(std::index_sequence<P...>) {
            return (affineNames<AffineArgument, typename Item<inputItems(P)>::NameType> && ... && true);
        }(std::make_index_sequence<InputCount>{});
    }

    /** \returns which part of a PoseGroup item \a I of the state is, if any: from the item's own path and not
     * from Reads, since GCC 14 does not take StatePaths, an alias of a lambda's return type, inside a function that
     * a member declaration of this class evaluates
     */
    template <std::size_t I>
    [[nodiscard]] static consteval PosePart
    itemPart()
    {
        if constexpr (std::is_same_v<typename Item<I>::PathType, WholeSpace>)
        {
            return PosePart::none;
        }
        else
        {
            return itemPosePart<Space, Item<I>>();
        }
    }

    /** \returns whether item \a I is one the method factors out: named in the model's affine(), and a block of the
     * state or an uncertain input, since a sure input has no spread, in a linear space or one that is not, such as a
     * group (decisions.md [affine-coordinates]). A part of
     * a PoseGroup is not factored out: its differences are steps on the pose's right side, in which a function
     * affine in the part is affine only given the rotation (docs/guide/groups.md).
     */
    template <std::size_t I>
    [[nodiscard]] static consteval bool
    itemFactored()
    {
        using AffineArgument = typename Model::template NamedArgumentType<NamedArgumentKind::affine>;
        using Name = typename Item<I>::NameType;
        if constexpr (inState(I))
        {
            return affineNames<AffineArgument, Name> && itemPart<I>() == PosePart::none;
        }
        else
        {
            return affineNames<AffineArgument, Name> && argumentIsUncertain(I);
        }
    }

    /** \returns which blocks of the function's input the factored transform reads the Jacobian of,
     * one flag per block in order: the items factored out (itemFactored()); every block of a
     * whole-state model's input, which is its one block
     */
    template <std::size_t Blocks, bool Shared = true>
    [[nodiscard]] static constexpr std::array<bool, Blocks>
    factoredBlocks()
    {
        std::array<bool, Blocks> wanted{};
        if constexpr (Blocks == ItemCount)
        {
            using SharedArgument = typename Model::template NamedArgumentType<NamedArgumentKind::sharedJacobians>;
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                ((wanted[I] =
                      itemFactored<I>() && (Shared || !sharedNames<SharedArgument, typename Item<I>::NameType>)),
                 ...);
            }(std::make_index_sequence<ItemCount>{});
        }
        else
        {
            wanted.fill(true);
        }
        return wanted;
    }

    /** \returns which blocks of the function's input have a spread, so that a step needs their Jacobian, one flag
     * per block in order: the blocks of the state and the uncertain inputs, and not a sure input; every block of a
     * whole-state model's input, which is its one block
     */
    template <std::size_t Blocks>
    [[nodiscard]] static constexpr std::array<bool, Blocks>
    spreadBlocks()
    {
        std::array<bool, Blocks> wanted{};
        if constexpr (Blocks == ItemCount)
        {
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                ((wanted[I] = inState(I) || argumentIsUncertain(I)), ...);
            }(std::make_index_sequence<ItemCount>{});
        }
        else
        {
            wanted.fill(true);
        }
        return wanted;
    }

    /** \returns whether every block of the function's input has a spread (spreadBlocks()) */
    template <std::size_t Blocks>
    [[nodiscard]] static consteval bool
    everyBlockSpread()
    {
        for (bool const spread : spreadBlocks<Blocks>())
        {
            if (!spread)
            {
                return false;
            }
        }
        return true;
    }

    /** \returns which blocks of the function's input the model shares the Jacobian of, the same at
     * every point of one call, one flag per block in order: the items its affine() names
     * shared(path<Name>); none of a whole-state model's input
     */
    template <std::size_t Blocks>
    [[nodiscard]] static constexpr std::array<bool, Blocks>
    sharedBlocks()
    {
        std::array<bool, Blocks> shared{};
        if constexpr (Blocks == ItemCount)
        {
            using Shared = typename Model::template NamedArgumentType<NamedArgumentKind::sharedJacobians>;
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                ((shared[I] = sharedNames<Shared, typename Item<I>::NameType>), ...);
            }(std::make_index_sequence<ItemCount>{});
        }
        return shared;
    }

    /** \returns which blocks of the function's input an update given a block reads the Jacobian of,
     * one flag per block in order: an item of the state with a difference coordinate that \a given, a
     * predicate on the whole state's difference coordinates, says is not of the given block, or any
     * item of the state where \a GivenUncertain; each uncertain input; and every block of a
     * whole-state model's input, which is its one block
     */
    template <std::size_t Blocks, bool GivenUncertain, typename Given>
    [[nodiscard]] std::array<bool, Blocks>
    blocksBeyond([[maybe_unused]] Given const & given) const
    {
        std::array<bool, Blocks> wanted{};
        if constexpr (Blocks == ItemCount)
        {
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                ((wanted[I] =
                      [&] {
                          if constexpr (inState(I))
                          {
                              if constexpr (GivenUncertain)
                              {
                                  return true;
                              }
                              else
                              {
                                  Eigen::Index const start = m_reads.jointDifferenceStart(stateIndexOf(I));
                                  for (Eigen::Index r = 0; r < m_differenceRows[I].size; ++r)
                                  {
                                      if (!given(m_reads.differenceIndices()[start + r]))
                                      {
                                          return true;
                                      }
                                  }
                                  return false;
                              }
                          }
                          else
                          {
                              return argumentIsUncertain(I);
                          }
                      }()),
                 ...);
            }(std::make_index_sequence<ItemCount>{});
        }
        else
        {
            wanted.fill(true);
        }
        return wanted;
    }

    /** \returns the difference dimension of the items factored out, or Eigen::Dynamic: a function rather
     * than a constant, since MSVC reads a class template's own constexpr member in its member
     * declarations before it has initialized it
     */
    [[nodiscard]] static consteval int
    affineSize()
    {
        return []<std::size_t... I>(std::index_sequence<I...>) {
            return sizeSum<
                (itemFactored<I>() ? valueDimensionAtCompileTime<DifferenceSpace<typename Item<I>::NameType>> : 0)...>;
        }(std::make_index_sequence<ItemCount>{});
    }

    /** \returns a bound on affineSize(), or Eigen::Dynamic */
    [[nodiscard]] static consteval int
    affineMaxSize()
    {
        return []<std::size_t... I>(std::index_sequence<I...>) {
            return sizeSum<(
                itemFactored<I>() ? maxValueDimensionAtCompileTime<DifferenceSpace<typename Item<I>::NameType>> : 0
            )...>;
        }(std::make_index_sequence<ItemCount>{});
    }

    /** \returns whether any item is factored out, so that a sigma-point method spreads over fewer
     * coordinates
     */
    [[nodiscard]] static consteval bool
    factorsAffine()
    {
        return []<std::size_t... I>(std::index_sequence<I...>) {
            return (itemFactored<I>() || ... || false);
        }(std::make_index_sequence<ItemCount>{});
    }

    /** \returns the coordinates of the joint input's differences that the method factors out
     * (itemFactored()), in the order of reads(): the joint is the whole state's differences when
     * \a WholeState, and otherwise the joint of the blocks read, followed by each uncertain input's in
     * the order of inputs()
     */
    template <bool WholeState>
    [[nodiscard]] IndexVector<affineSize(), affineMaxSize()>
    affineCoordinates() const
    {
        std::array<Eigen::Index, InputCount + 1> inputStarts{};
        inputStarts[0] = WholeState ? m_stateDifferenceSize : m_reads.differenceIndices().size();
        std::apply(
            [&](auto const &... input) {
                std::size_t p = 0;
                ((inputStarts[p + 1] = inputStarts[p] + inputOf(input).differenceDimension(), ++p), ...);
            },
            inputs()
        );
        Eigen::Index count = 0;
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ((count += itemFactored<I>() ? m_differenceRows[I].size : 0), ...);
        }(std::make_index_sequence<ItemCount>{});
        auto result = internal::uninitialized<IndexVector<affineSize(), affineMaxSize()>>();
        result.resize(count);
        Eigen::Index next = 0;
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (
                [&] {
                    if constexpr (itemFactored<I>())
                    {
                        if constexpr (inState(I))
                        {
                            // A block's rows of the state are the read indices from its start in the joint.
                            Eigen::Index const start = m_reads.jointDifferenceStart(stateIndexOf(I));
                            for (Eigen::Index r = 0; r < m_differenceRows[I].size; ++r)
                            {
                                result(next++) = WholeState ? m_reads.differenceIndices()[start + r] : start + r;
                            }
                        }
                        else
                        {
                            Eigen::Index const start = inputStarts[inputIndexOf(I)];
                            for (Eigen::Index r = 0; r < m_differenceRows[I].size; ++r)
                            {
                                result(next++) = start + r;
                            }
                        }
                    }
                }(),
                ...
            );
        }(std::make_index_sequence<ItemCount>{});
        return result;
    }

    /// the difference dimension of the uncertain input \a P, or a bound on it with \a Max: a function, since
    /// MSVC expands no pack through a lambda in a template argument
    template <std::size_t P, bool Max>
    [[nodiscard]] static constexpr int
    inputDifferenceSize()
    {
        using Input =
            std::remove_cvref_t<decltype(inputOf(std::declval<Argument<argumentOf(inputItems(P))> const &>()))>;
        return Max ? Input::MaxDifferenceDimensionAtCompileTime : Input::DifferenceDimensionAtCompileTime;
    }

    /** The difference dimension of a transform's joint input, or a bound on it with \a Max: the whole state's
     * when \a WholeState, and otherwise the blocks read, followed by each uncertain input's; Eigen::Dynamic
     * where one is.
     */
    template <bool WholeState, bool Max>
    static constexpr int JointDifferenceSize = [] {
        constexpr int state = WholeState ? (Max ? maxValueDimensionAtCompileTime<DifferenceSpace<Space>>
                                                : valueDimensionAtCompileTime<DifferenceSpace<Space>>)
                                         : (Max ? Reads::DifferenceMaxSize : Reads::DifferenceSize);
        return [&]<std::size_t... P>(std::index_sequence<P...>) {
            return sizeSum<state, inputDifferenceSize<P, Max>()...>;
        }(std::make_index_sequence<InputCount>{});
    }();

    /** \returns \a written, what a function given writesHessians() wrote over its whole input, a WithHessians,
     * with its Jacobian and Hessians carried to a transform's joint input, as affineCoordinates() lays it out:
     * the whole state's differences when \a WholeState, and otherwise the joint of the blocks read, followed
     * by each uncertain input's in the order of inputs(). An item's rows and columns go to its own, and those
     * of an item that is neither a block of the state nor an uncertain input are dropped (decisions.md
     * [splitting-hooks], [second-order-methods]).
     */
    template <bool WholeState, typename Written>
    [[nodiscard]] auto
    jointHessians(Written && written) const
    {
        using WrittenJacobian = std::remove_cvref_t<decltype(written.jacobian)>;
        using Scalar = typename WrittenJacobian::Scalar;
        constexpr int Rows = WrittenJacobian::RowsAtCompileTime;
        constexpr int MaxRows = WrittenJacobian::MaxRowsAtCompileTime;
        constexpr int N = JointDifferenceSize<WholeState, false>;
        constexpr int NMax = JointDifferenceSize<WholeState, true>;
        using Jacobian = MatrixOf<Scalar, Rows, N, MaxRows, NMax>;
        using Hessians = MatrixOf<Scalar, sizeProduct<Rows, N>, N, sizeProduct<MaxRows, NMax>, NMax>;
        std::array<Eigen::Index, InputCount + 1> inputStarts{};
        inputStarts[0] = WholeState ? m_stateDifferenceSize : m_reads.differenceIndices().size();
        std::apply(
            [&](auto const &... input) {
                std::size_t p = 0;
                ((inputStarts[p + 1] = inputStarts[p] + inputOf(input).differenceDimension(), ++p), ...);
            },
            inputs()
        );
        Eigen::Index const n = inputStarts[InputCount];
        Eigen::Index const m = written.jacobian.rows();
        Eigen::Index const whole = written.jacobian.cols();
        EMRYS_FILTER_ASSERT(
            whole == differenceDimension(m_in) && written.hessians.rows() == m * whole
            && written.hessians.cols() == whole
            && "a function given writesHessians() writes a Jacobian and a Hessian per output difference coordinate "
               "over its whole input"
        );
        // Each coordinate of the function's input differences to its joint coordinate, or -1 for one of an item
        // in neither part. A block read is mapped coordinate by coordinate, since in the whole state a list of
        // repetitions is not one run (readsOneRun).
        using JointOf = IndexVector<
            valueDimensionAtCompileTime<DifferenceSpace<In>>,
            maxValueDimensionAtCompileTime<DifferenceSpace<In>>>;
        JointOf jointOf = JointOf::Constant(whole, Eigen::Index{-1});
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (
                [&] {
                    BlockRows const & rows = m_differenceRows[I];
                    if constexpr (inState(I))
                    {
                        Eigen::Index const first = m_reads.jointDifferenceStart(stateIndexOf(I));
                        for (Eigen::Index r = 0; r < rows.size; ++r)
                        {
                            jointOf(rows.start + r) = WholeState ? m_reads.differenceIndices()[first + r] : first + r;
                        }
                    }
                    else if constexpr (argumentIsUncertain(I))
                    {
                        for (Eigen::Index r = 0; r < rows.size; ++r)
                        {
                            jointOf(rows.start + r) = inputStarts[inputIndexOf(I)] + r;
                        }
                    }
                }(),
                ...
            );
        }(std::make_index_sequence<ItemCount>{});
        // A block read twice adds its two parts, as the chain rule does.
        Jacobian jacobian = Jacobian::Zero(m, n);
        Hessians hessians = Hessians::Zero(m * n, n);
        for (Eigen::Index a = 0; a < whole; ++a)
        {
            if (jointOf(a) < 0)
            {
                continue;
            }
            jacobian.col(jointOf(a)) += written.jacobian.col(a);
            for (Eigen::Index b = 0; b < whole; ++b)
            {
                if (jointOf(b) < 0)
                {
                    continue;
                }
                for (Eigen::Index k = 0; k < m; ++k)
                {
                    hessians(k * n + jointOf(a), jointOf(b)) += written.hessians(k * whole + a, b);
                }
            }
        }
        return WithHessians<std::remove_cvref_t<decltype(written.value)>, Jacobian, Hessians>{
            std::forward<Written>(written).value,
            std::move(jacobian),
            std::move(hessians)
        };
    }

    /** \returns for each coordinate affineCoordinates() gives, 1 where it is of an item whose
     * Jacobian is the same at every point of a call, one the model shares (sharedBlocks()) or a
     * constant item's, and 0 otherwise; all 0, or empty, where none is
     */
    [[nodiscard]] IndexVector<affineSize(), affineMaxSize()>
    affineShared() const
    {
        auto result = noSharedCoordinates<affineSize(), affineMaxSize()>();
        constexpr bool Any = []<std::size_t... I>(std::index_sequence<I...>) {
            return ((itemFactored<I>() && sameJacobianAtEachPoint<Model, typename Item<I>::NameType>) || ... || false);
        }(std::make_index_sequence<ItemCount>{});
        if constexpr (Any)
        {
            Eigen::Index count = 0;
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                ((count += itemFactored<I>() ? m_differenceRows[I].size : 0), ...);
            }(std::make_index_sequence<ItemCount>{});
            result.resize(count);
            Eigen::Index next = 0;
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                (
                    [&] {
                        if constexpr (itemFactored<I>())
                        {
                            constexpr bool shared = sameJacobianAtEachPoint<Model, typename Item<I>::NameType>;
                            for (Eigen::Index r = 0; r < m_differenceRows[I].size; ++r)
                            {
                                result(next++) = shared ? 1 : 0;
                            }
                        }
                    }(),
                    ...
                );
            }(std::make_index_sequence<ItemCount>{});
        }
        return result;
    }

    /** \returns the input vector in \a T gathered from \a joint, a vector over the joint space of the
     * blocks read (reads()), the uncertain inputs \a inputs, a tuple of one vector each in the order
     * of inputs() or empty to read each at its mean, and the sure inputs
     */
    template <typename T, typename Joint, typename Inputs>
    [[nodiscard]] InVector<T>
    gather(Joint const & joint, Inputs const & inputs) const
    {
        auto x = internal::uninitialized<InVector<T>>();
        x.resize(valueDimension(m_in));
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (gatherItem<I, T>(x, joint, inputs), ...);
        }(std::make_index_sequence<ItemCount>{});
        return x;
    }

    /** \returns the input vector in \a T gathered from \a rows, the rows of a state from row \a start
     * on, which hold every block read, and the call's arguments, with the uncertain inputs at the
     * vectors \a inputs, or at their means when the tuple is empty
     */
    template <typename T, typename Rows, typename Inputs>
    [[nodiscard]] InVector<T>
    gatherFromRows(Rows const & rows, Eigen::Index start, Inputs const & inputs) const
    {
        auto x = internal::uninitialized<InVector<T>>();
        x.resize(valueDimension(m_in));
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (gatherItemFromRows<I, T>(x, rows, start, inputs), ...);
        }(std::make_index_sequence<ItemCount>{});
        return x;
    }

    /** Writes the input vectors of a batch into the columns of \a x, a matrix with a row per value
     * coordinate of the input space (decisions.md [batched-functions]): column \a j gathered from
     * <tt>rowsOf(j)</tt>, the rows of a state from row \a start on, which hold every block read, and
     * from the call's arguments, each uncertain input at its mean.
     */
    template <typename T, typename X, typename RowsOf>
    void
    gatherColumnsFromRows(X & x, RowsOf const & rowsOf, Eigen::Index start) const
    {
        EMRYS_FILTER_ASSERT(
            x.rows() == valueDimension(m_in) && "the batch has a row per value coordinate of the input"
        );
        for (Eigen::Index j = 0; j < x.cols(); ++j)
        {
            auto column = x.col(j);
            auto const & rows = rowsOf(j);
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                (gatherItemFromRows<I, T>(column, rows, start, std::tuple<>{}), ...);
            }(std::make_index_sequence<ItemCount>{});
        }
    }

protected:

    /** \returns the blocks of \a space that \a model reads, resolved with its items' selections */
    [[nodiscard]] static Reads
    makeReads(Space const & space, [[maybe_unused]] Model const & model)
    {
        if constexpr (Whole)
        {
            return Reads{space};
        }
        else
        {
            auto const & reads = model.template namedArgument<NamedArgumentKind::reads>();
            return [&]<std::size_t... K>(std::index_sequence<K...>) {
                return Reads{space, reads.template selection<stateItems(K)>()...};
            }(std::make_index_sequence<StateCount>{});
        }
    }

    /** \returns the model's input space instance: each item's name over the block it reads, in the
     * state or in the call's argument, or the state's space for a whole-state model
     */
    [[nodiscard]] In
    makeIn([[maybe_unused]] Arguments const & arguments) const
    {
        if constexpr (Whole)
        {
            return m_reads.space();
        }
        else
        {
            return [&]<std::size_t... I>(std::index_sequence<I...>) {
                return In{nameOf<typename Item<I>::NameType>(blockOf<I>(arguments))...};
            }(std::make_index_sequence<ItemCount>{});
        }
    }

    /** \returns the space of the block item \a I reads: the state's block, or the argument's space. A part of
     * a PoseGroup has no block of its own in the joint space, which holds the pose, so its space is the state's
     * block.
     */
    template <std::size_t I>
    [[nodiscard]] auto
    blockOf([[maybe_unused]] Arguments const & arguments) const
    {
        if constexpr (inState(I) && itemPart<I>() != PosePart::none)
        {
            return pathBlock<typename Item<I>::PathType>(*m_stateSpace);
        }
        else if constexpr (inState(I))
        {
            return m_reads.template blockSpace<stateIndexOf(I)>();
        }
        else
        {
            auto const & argument = std::get<argumentOf(I)>(arguments);
            if constexpr (isSure<std::remove_cvref_t<decltype(argument)>>)
            {
                return argument.space;
            }
            else
            {
                return inputOf(argument).space();
            }
        }
    }

    /** Writes item \a I's block of the input into \a x: from \a joint for a block of the state, and
     * from the call's arguments otherwise (gatherArgument()).
     */
    template <std::size_t I, typename T, typename Joint, typename Inputs>
    void
    gatherItem(InVector<T> & x, Joint const & joint, Inputs const & inputs) const
    {
        constexpr int Rows = valueDimensionAtCompileTime<typename Item<I>::NameType>;
        auto target = middleRowsOf<Rows>(x, m_valueRows[I].start, m_valueRows[I].size);
        if constexpr (inState(I))
        {
            target = middleRowsOf<Rows>(joint, m_reads.jointStart(stateIndexOf(I)), m_valueRows[I].size);
        }
        else
        {
            gatherArgument<I, T>(target, inputs);
        }
    }

    /** Writes item \a I's block of the input into \a x from the state rows \a rows, which start at
     * row \a start of the state, or from the call's arguments (gatherArgument()).
     */
    template <std::size_t I, typename T, typename X, typename Rows, typename Inputs>
    void
    gatherItemFromRows(X & x, Rows const & rows, Eigen::Index start, Inputs const & inputs) const
    {
        constexpr int Size = valueDimensionAtCompileTime<typename Item<I>::NameType>;
        auto target = middleRowsOf<Size>(x, m_valueRows[I].start, m_valueRows[I].size);
        if constexpr (inState(I))
        {
            // Asked only of an item in the state: no other has a position among the blocks read.
            if constexpr (Reads::template OneRun<stateIndexOf(I)>)
            {
                BlockRows const & block = m_reads.rows(stateIndexOf(I));
                EMRYS_FILTER_ASSERT(
                    block.start >= start && block.start + block.size <= start + rows.size()
                    && "the rows must hold every block read"
                );
                target = middleRowsOf<Size>(rows, block.start - start, block.size).template cast<T>();
            }
            else
            {
                // The rows of a list of repetitions are not one run: read each by its index.
                Eigen::Index const first = m_reads.jointStart(stateIndexOf(I));
                for (Eigen::Index j = 0; j < m_valueRows[I].size; ++j)
                {
                    Eigen::Index const row = m_reads.indices()[first + j] - start;
                    EMRYS_FILTER_ASSERT(row >= 0 && row < rows.size() && "the rows must hold every block read");
                    target(j) = T(rows(row));
                }
            }
        }
        else
        {
            gatherArgument<I, T>(target, inputs);
        }
    }

    /** Writes the value of the argument item \a I names into \a target: a sure input's value, an
     * uncertain input's vector in \a inputs, or its mean when \a inputs is empty.
     */
    template <std::size_t I, typename T, typename Target, typename Inputs>
    void
    gatherArgument(Target & target, [[maybe_unused]] Inputs const & inputs) const
    {
        auto const & argument = std::get<argumentOf(I)>(m_arguments);
        if constexpr (!argumentIsUncertain(I))
        {
            target = argument.value.template cast<T>();
        }
        else if constexpr (std::tuple_size_v<Inputs> > 0)
        {
            target = std::get<inputIndexOf(I)>(inputs);
        }
        else
        {
            target = inputOf(argument).mean().template cast<T>();
        }
    }

    Arguments const & m_arguments;                        ///< the call's arguments
    Space const * m_stateSpace;                           ///< the state's space
    Reads m_reads;                                        ///< the blocks of the state read
    In m_in;                                              ///< the input space instance
    Eigen::Index m_stateDifferenceSize;                   ///< the state's difference dimension
    std::array<BlockRows, ItemCount> m_valueRows{};       ///< each item's rows in the input's values
    std::array<BlockRows, ItemCount> m_differenceRows{};  ///< each item's rows in the input's differences
};

}  // namespace internal

}  // namespace Emrys
