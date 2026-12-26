#pragma once

/** \file
 * Grids of points and the state over them (decisions.md [rb-point-mass], [rao-blackwellized-core]): GridAxis and
 * GridCells for a regular grid, PointCells for given points, PointGrid with regularGrid() and pointGrid() for fixed
 * points of one block with optional cell covariances, and GridGaussianParams, the live cells with their probabilities
 * and a %Gaussian or a hybrid of Gaussians over the rest each, which prunes, the point-mass filters'
 * state, with its density GridGaussian, which gives the collapse. Read ParticleGaussian.h next.
 */

#include <algorithm>
#include <array>
#include <concepts>
#include <expected>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <EmrysFilter/Core/Allocation.h>
#include <EmrysFilter/Core/Execution.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Print.h>
#include <EmrysFilter/Core/Stamp.h>
#include <EmrysFilter/Core/Weights.h>
#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/Conditionals.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Kernels.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/Params.h>
#include <EmrysFilter/Distributions/SampleSet.h>
#include <EmrysFilter/Distributions/Statistics.h>
#include <EmrysFilter/Distributions/ZeroMean.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Discrete.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/Subspace.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

template <
    typename Grid_,
    typename Model_,
    typename Covariance_,
    typename Method_,
    typename Upkeep_,
    typename Component_>
class RbPointMassFilter;

namespace internal
{
struct ConstraintAccess;
}  // namespace internal

template <
    typename Grid_,
    typename Covariance_ = SharedCovariance,
    typename Component_ = Gaussian<typename Grid_::RestSpace, typename Grid_::Scalar>>
class GridGaussian;

/** \ingroup Distributions
 * \brief The axis of a regular grid of points (see regularGrid()) along coordinate \a I of the
 * block \a Block: a run-time number of cells.
 *
 * \a Block is the innermost tagged block that holds the coordinate. A grid over <tt>Motion :
 * Composite<Heading, Speed></tt> has the axes <tt>GridAxis<Heading></tt> and <tt>GridAxis<Speed></tt>,
 * and one over <tt>Position : Linear<2></tt> the axes <tt>GridAxis<Position, 0></tt> and
 * <tt>GridAxis<Position, 1></tt>, so the probability of the heading is
 * <tt>marginal<GridAxis<Heading>>()</tt>.
 */
template <typename Block, int I = 0>
struct GridAxis : Finite<Eigen::Dynamic>
{
    /** A GridAxis is made like a Finite, with its number of cells. */
    using Finite::Finite;
};

namespace internal
{

/** Declared, never defined: the axes of the leaf block \a Block, one per coordinate. */
template <typename Block, std::size_t... I>
std::tuple<GridAxis<Block, int(I)>...> leafGridAxes(std::index_sequence<I...>);

/** The axes of a grid over \a Block, as a tuple type: a leaf block's coordinates in order. */
template <typename Block>
struct GridAxesOf
{
    /** The axes. */
    using type = decltype(leafGridAxes<Block>(std::make_index_sequence<std::size_t(Block::FixedValueDimension)>{}));
};

/** A Composite's axes are those of its blocks, in order. */
template <typename Block>
    requires IsComposite<Block>
struct GridAxesOf<Block>
{
    /** Declared, never defined: the axes of \a Blocks, joined. */
    template <typename... Blocks>
    static auto
    of(std::tuple<Blocks...> *) -> decltype(std::tuple_cat(std::declval<typename GridAxesOf<Blocks>::type>()...));

    /** The axes. */
    using type = decltype(of(static_cast<CompositeBlocks<Block> *>(nullptr)));
};

/** Declared, never defined: the DiscreteProduct of \a Axes. */
template <typename... Axes>
DiscreteProduct<Axes...>
gridProduct(std::tuple<Axes...> *);

/** How many of \a Axes are \a Axis. */
template <typename Axis, typename... Axes>
inline constexpr int axisOccurrences = (0 + ... + int(std::is_same_v<Axis, Axes>));

/** \returns whether \a Axes are distinct types */
template <typename... Axes>
consteval bool
distinctAxes(std::tuple<Axes...> *)
{
    return ((axisOccurrences<Axes, Axes...> == 1) && ...);
}

/** The axes of a grid over the block named by the path \a Path, as a tuple type. */
template <typename Path>
using GridAxes = typename GridAxesOf<PathTag<Path>>::type;

}  // namespace internal

/** \ingroup Distributions
 * \brief The cells of a regular grid over the block named by the path \a Path: the
 * DiscreteProduct of its GridAxis axes, the last varying fastest, under a tag of its own.
 *
 * The tag names the grid's cells in a path wherever they go: <tt>at<GridCells<Position>>(3, 7)</tt>
 * is a cell in valueOf(), and <tt>TagPath<GridCells<Position>, GridAxis<Position, 0>></tt> an axis
 * when two grids share a discrete space.
 */
template <typename Path>
struct GridCells : decltype(internal::gridProduct(static_cast<internal::GridAxes<Path> *>(nullptr)))
{
    static_assert(
        internal::distinctAxes(static_cast<internal::GridAxes<Path> *>(nullptr)),
        "two coordinates of the block lie in blocks with the same tag, so their grid axes would share a name"
    );

    /** The DiscreteProduct of the axes. */
    using Product = decltype(internal::gridProduct(static_cast<internal::GridAxes<Path> *>(nullptr)));

    using Product::Product;
};

/** \ingroup Distributions
 * \brief The cells of a grid of given points (see pointGrid()) for the block named by the path
 * \a Path: one value per point, under a tag of its own.
 */
template <typename Path>
struct PointCells : Finite<Eigen::Dynamic>
{
    /** PointCells are made like a Finite, with their number of points. */
    using Finite::Finite;
};

namespace internal
{

/** Whether \a Cells is a GridCells, so its grid is regular. */
template <typename Cells>
struct IsGridCells : std::false_type
{};

/** The cells of a regular grid. */
template <typename Path>
struct IsGridCells<GridCells<Path>> : std::true_type
{};

/** \returns \a given, a CellCovarianceArgument that gives a covariance, as the \a Matrix over \a n difference
 * coordinates of the block: a covariance as a dense matrix, and a Variance or a StandardDeviation as the dense diagonal
 * of its variances
 */
template <typename Matrix, typename T>
[[nodiscard]] Matrix
cellCovarianceOf(T const & given, [[maybe_unused]] Eigen::Index n)
{
    if constexpr (VarianceArgument<T>)
    {
        return zeroMeanMatrix<DiagonalOf::variances, Matrix>(given, n);
    }
    else
    {
        return Matrix(given);
    }
}

/** The kernels of a grid given \a Cell, a CellCovarianceArgument: NoKernel for \c std::nullopt, else SharedKernel. */
template <typename Cell>
using CellKernels = std::conditional_t<std::is_same_v<Cell, std::nullopt_t>, NoKernel, SharedKernel>;

}  // namespace internal

/** \ingroup Distributions
 * \brief Fixed points for the block named by the path \a Path_ of a state in \a Space_, one per
 * value of the discrete space \a Cells_, such as the cells of a grid of positions.
 *
 * The grid of the point-mass filter of \ref Bucy1971 "Bucy and Senne (1971)", here for one block
 * of the state only, with the rest %Gaussian [rb-point-mass].
 *
 * Each point is the center of its cell. With \a Cells_ GridCells, the grid is regular: the
 * centers are computed from the first one and the spacing. Otherwise the centers are given and stored.
 *
 * The points are values at which the block is sampled, not random draws. A cell may also have a covariance about its
 * center, its kernel: with \a Kernels_ NoKernel, the default, none, making each cell a point mass. With SharedKernel
 * every cell has the same one, such as \f$ \mathrm{diag}(s^2 / 12) \f$ for a grid with spacing \f$ s \f$, the
 * covariance of a uniform distribution over the cell, given as a
 * covariance, dense or diagonal, or by a Variance or a StandardDeviation, as
 * <tt>Variance{spacing.array().square() / 12}</tt>. With KernelPerCell, each cell has its own, as cells of different
 * sizes do (an irregular set of points, or a latitude-longitude grid). See RbPointMassFilter for what a cell's
 * covariance does and doesn't account for.
 *
 * \tparam Space_           the whole state space
 * \tparam Path_            the block the points fix, as a tag or a TagPath
 * \tparam Cells_           the discrete space of cells (see \ref Discrete)
 * \tparam Kernels_         NoKernel, SharedKernel, or KernelPerCell, for the cells' covariances about their centers
 * \tparam Scalar_          scalar type, \c double by default
 * \tparam Allocator_       allocator for the stored centers and covariances, and for the
 *                          GridGaussian over the grid (see \ref Allocation)
 *
 * \sa regularGrid(), pointGrid(), GridGaussian, RbPointMassFilter
 */
template <
    Space Space_,
    typename Path_,
    DiscreteSpace Cells_,
    typename Kernels_ = NoKernel,
    RealScalar Scalar_ = double,
    typename Allocator_ = DefaultAllocator>
class PointGrid
{
    static_assert(internal::GridKernelForm<Kernels_>, "a grid's kernels are NoKernel, SharedKernel, or KernelPerCell");

    static constexpr bool PerCell = std::is_same_v<Kernels_, KernelPerCell>;  ///< whether each cell has its own kernel

public:

    /** The scalar type. */
    using Scalar = Scalar_;

    /** The whole state space. */
    using SpaceType = Space_;

    /** The discrete space of cells. */
    using CellsType = Cells_;

    /** The path naming the sampled block. */
    using PathType = Path_;

    /** NoKernel, SharedKernel, or KernelPerCell. */
    using KernelsType = Kernels_;

    /** Whether the cells have covariances about their centers, rather than being point masses. */
    static constexpr bool HasKernels = !std::is_same_v<Kernels_, NoKernel>;

    /** The allocator, re-bound per buffer. */
    using allocator_type = Allocator_;

    /** The space of the sampled block. */
    using SampledSpace = typename internal::BlockSplit<Space_, Path_>::SampledSpace;

    /** The space of the rest of the state, in order. */
    using RestSpace = typename internal::BlockSplit<Space_, Path_>::RestSpace;

    /** A plain matrix of centers, one per column, laid out as centers() is. */
    using CentersType = SampleSet<SampledSpace, Scalar_>;

    /** A value of the block, such as a center. */
    using SampledVector = typename Moments<SampledSpace, Scalar_>::VectorType;

    /** A covariance over the block. */
    using SampledMatrix = typename Moments<SampledSpace, Scalar_>::MatrixType;

    /** Whether the grid is regular: its cells are GridCells, and its centers are computed. */
    static constexpr bool Regular = internal::IsGridCells<Cells_>::value;

    static_assert(
        !Regular || std::is_same_v<Cells_, GridCells<Path_>>,
        "a regular grid's cells are the GridCells of its own block"
    );

    /** Points in \a space with \a centers, one column per value of \a cells in flat-index order, and
     * \a cellCovariance, every cell's covariance about its center: a covariance, dense or diagonal, or a Variance or
     * a StandardDeviation, for a grid with SharedKernel; or none, or \c std::nullopt, for one with NoKernel. The
     * centers are copied into the grid's storage, so a map over a buffer of one's own passes them without
     * allocating.
     */
    template <typename CentersDerived, internal::CellCovarianceArgument Cell = std::nullopt_t>
    PointGrid(
        Space_ space,
        Cells_ cells,
        Eigen::MatrixBase<CentersDerived> const & centers,
        Cell const & cellCovariance = std::nullopt,
        Allocator_ const & allocator = {}
    )
        requires(!Regular && std::is_same_v<internal::CellKernels<Cell>, Kernels_>)
        : PointGrid{Parts{}, std::move(space), std::move(cells), cellCovariance, allocator}
    {
        setCenters(centers);
    }

    /** Points in \a space with \a centers, one column per value of \a cells in flat-index order, and
     * \a cellCovariances, each cell's covariance about its center, in the same order, from any
     * contiguous storage.
     */
    template <typename CentersDerived>
    PointGrid(
        Space_ space,
        Cells_ cells,
        Eigen::MatrixBase<CentersDerived> const & centers,
        std::span<SampledMatrix const> cellCovariances,
        Allocator_ const & allocator = {}
    )
        requires(PerCell && !Regular)
        : PointGrid{Parts{}, std::move(space), std::move(cells), cellCovariances, allocator}
    {
        setCenters(centers);
    }

    /** A regular grid in \a space over \a cells, whose cell with coordinates \f$ c \f$ (see
     * DiscreteProduct::coordinates()) has its center at \f$ \mathit{first} + c \, \mathit{spacing} \f$,
     * each coordinate scaling its axis's spacing, and \a cellCovariance, every cell's covariance
     * about its center (none by default), as PointGrid(space, cells, centers, cellCovariance) takes it.
     */
    template <internal::CellCovarianceArgument Cell = std::nullopt_t>
    PointGrid(
        Space_ space,
        Cells_ cells,
        SampledVector first,
        SampledVector spacing,
        Cell const & cellCovariance = std::nullopt,
        Allocator_ const & allocator = {}
    )
        requires(Regular && std::is_same_v<internal::CellKernels<Cell>, Kernels_>)
        : PointGrid{Parts{}, std::move(space), std::move(cells), cellCovariance, allocator}
    {
        setGeometry(std::move(first), std::move(spacing));
    }

    /** A regular grid as above, with \a cellCovariances, each cell's covariance about its center in
     * flat-index order.
     */
    PointGrid(
        Space_ space,
        Cells_ cells,
        SampledVector first,
        SampledVector spacing,
        std::span<SampledMatrix const> cellCovariances,
        Allocator_ const & allocator = {}
    )
        requires(PerCell && Regular)
        : PointGrid{Parts{}, std::move(space), std::move(cells), cellCovariances, allocator}
    {
        setGeometry(std::move(first), std::move(spacing));
    }

    /** \returns the allocator the stored centers and covariances come from */
    [[nodiscard]] allocator_type
    get_allocator() const
    {
        return allocator_type(m_cellCovariances.get_allocator());
    }

    /** \returns the whole state space */
    [[nodiscard]] Space_ const &
    space() const
    {
        return m_space;
    }

    /** \returns the discrete space of cells, with its cardinalities */
    [[nodiscard]] Cells_ const &
    cells() const
    {
        return m_cells;
    }

    /** \returns the sampled block's space, with its parameters */
    [[nodiscard]] SampledSpace const &
    sampledSpace() const
    {
        return m_split.sampledSpace();
    }

    /** \returns the space of the rest of the state, in order */
    [[nodiscard]] RestSpace const &
    restSpace() const
    {
        return m_split.restSpace();
    }

    /** \returns the number of cells */
    [[nodiscard]] Eigen::Index
    size() const
    {
        return m_cells.cardinality();
    }

    /** \returns the center of the cell with flat index \a cell */
    [[nodiscard]] SampledVector
    center(Eigen::Index cell) const
    {
        EMRYS_FILTER_ASSERT(cell >= 0 && cell < size() && "the cell is out of range");
        if constexpr (Regular)
        {
            auto const coordinates = m_cells.coordinates(cell);
            SampledVector result = m_first;
            for (std::size_t i = 0; i < coordinates.size(); ++i)
            {
                Eigen::Index const row = Eigen::Index(i);
                result(row) += Scalar(coordinates[i]) * m_spacing(row);
            }
            normalizeValues(sampledSpace(), result);
            return result;
        }
        else
        {
            Eigen::Index const count = size();
            [[assume(cell >= 0 && cell < count)]];
            return SampledVector{centers().col(cell)};
        }
    }

    /** \returns every cell's center, one per column */
    [[nodiscard]] ConstSampleSetMap<SampledSpace, Scalar_>
    centers() const
        requires(!Regular)
    {
        return {m_centers.data(), sampledRows().size, size()};
    }

    /** \returns the center of the first cell of a regular grid */
    [[nodiscard]] SampledVector const &
    first() const
        requires Regular
    {
        return m_first;
    }

    /** \returns the spacing of a regular grid along each axis */
    [[nodiscard]] SampledVector const &
    spacing() const
        requires Regular
    {
        return m_spacing;
    }

    /** \returns the covariance about its center of the cell with flat index \a cell */
    [[nodiscard]] SampledMatrix const &
    cellCovariance(Eigen::Index cell) const
        requires HasKernels
    {
        EMRYS_FILTER_ASSERT(cell >= 0 && cell < size() && "the cell is out of range");
        if constexpr (PerCell)
        {
            Eigen::Index const count = size();
            [[assume(cell >= 0 && cell < count)]];
        }
        return m_cellCovariances[PerCell ? std::size_t(cell) : 0];
    }

    /** \returns the rows of the sampled block in the whole state */
    [[nodiscard]] BlockRows
    sampledRows() const
    {
        return m_split.sampledRows();
    }

    /** \returns the rows of the rest of the state in the whole state, in order */
    [[nodiscard]] auto const &
    restIndices() const
    {
        return m_split.restIndices();
    }

    /** \returns the rows of the sampled block in the whole state's differences */
    [[nodiscard]] BlockRows
    sampledDifferenceRows() const
    {
        return m_split.sampledDifferenceRows();
    }

    /** \returns the rows of the rest of the state in the whole state's differences, in order */
    [[nodiscard]] auto const &
    restDifferenceIndices() const
    {
        return m_split.restDifferenceIndices();
    }

private:

    friend struct internal::ConstraintAccess;  ///< constrain() projects a point grid's centers

    /** Tags the constructor that takes the covariances as a list, whatever the form. */
    struct Parts
    {};

    /** Stores \a space and \a cells, and \a cellCovariance, a CellCovarianceArgument, over the block's differences as
     * the one covariance of every cell, unless the grid has NoKernel, through \a allocator; the centers or geometry
     * follow.
     */
    template <typename Cell>
    PointGrid(
        Parts,
        Space_ space,
        Cells_ cells,
        [[maybe_unused]] Cell const & cellCovariance,
        Allocator_ const & allocator
    )
        : PointGrid{Parts{}, std::move(space), std::move(cells), std::span<SampledMatrix const>{}, allocator}
    {
        if constexpr (HasKernels)
        {
            m_cellCovariances.push_back(
                internal::cellCovarianceOf<SampledMatrix>(cellCovariance, sampledDifferenceRows().size)
            );
            checkCovariance(m_cellCovariances.back());
        }
    }

    /** Stores \a space, \a cells, and \a cellCovariances, none, one, or one per cell, through
     * \a allocator; the centers or geometry follow.
     */
    PointGrid(
        Parts,
        Space_ space,
        Cells_ cells,
        std::span<SampledMatrix const> cellCovariances,
        Allocator_ const & allocator
    )
        : m_space{std::move(space)}
        , m_cells{std::move(cells)}
        , m_split{m_space}
        , m_cellCovariances(cellCovariances.begin(), cellCovariances.end(), MatrixAllocator(allocator))
        , m_centers(ScalarAllocator(allocator))
    {
        EMRYS_FILTER_ASSERT(
            (!PerCell || Eigen::Index(m_cellCovariances.size()) == size()) && "give one covariance per cell"
        );
        for (SampledMatrix const & covariance : m_cellCovariances)
        {
            checkCovariance(covariance);
        }
    }

    /** Stores \a centers, one per cell, normalized by the block's space. */
    template <typename CentersDerived>
    void
    setCenters(Eigen::MatrixBase<CentersDerived> const & centers)
    {
        EMRYS_FILTER_ASSERT(centers.cols() == m_cells.cardinality() && "give one center per cell");
        EMRYS_FILTER_ASSERT(centers.rows() == sampledRows().size && "the centers do not fit the block");
        m_centers.resize(std::size_t(centers.size()));
        auto stored = SampleSetMap<SampledSpace, Scalar_>{m_centers.data(), centers.rows(), centers.cols()};
        stored = centers;
        normalizeValues(sampledSpace(), stored);
    }

    /** Stores a regular grid's \a first center and \a spacing, one entry per axis. */
    void
    setGeometry(SampledVector first, SampledVector spacing)
    {
        EMRYS_FILTER_ASSERT(
            first.size() == sampledRows().size && spacing.size() == sampledRows().size
            && sampledRows().size == Eigen::Index(Cells_::AxisCount)
            && "give the first point and spacing per axis, one axis per coordinate of the block"
        );
        assertWithinPeriods(spacing);
        m_first = std::move(first);
        m_spacing = std::move(spacing);
    }

    /** A programmer error if the cells of a regular grid with \a spacing cover more than one period of a Periodic
     * axis, which would give two cells the same values. They may cover less, for a block known to lie on an arc.
     */
    void
    assertWithinPeriods([[maybe_unused]] SampledVector const & spacing) const
    {
        // The last cell's coordinates are each axis's number of cells less one.
        [[maybe_unused]] auto const last = m_cells.coordinates(size() - 1);
        internal::forEachLeaf(sampledSpace(), [&](Eigen::Index offset, [[maybe_unused]] auto const & leaf) {
            constexpr auto support = internal::leafSupport<std::remove_cvref_t<decltype(leaf)>>();
            if constexpr (support && support->periodic)
            {
                // The slack takes the rounding of a spacing computed as the period over the number of cells.
                [[maybe_unused]] Scalar const longest =
                    Scalar(support->upper - support->lower) * (Scalar(1) + 16 * Eigen::NumTraits<Scalar>::epsilon());
                for (Eigen::Index i = offset; i < offset + leaf.valueDimension(); ++i)
                {
                    EMRYS_FILTER_ASSERT(
                        Scalar(last[std::size_t(i)] + 1) * Eigen::numext::abs(spacing(i)) <= longest
                        && "a regular grid's cells cover more than one period of a Periodic axis"
                    );
                }
            }
        });
    }

    /** A programmer error unless \a covariance is square over the block's differences. */
    void
    checkCovariance([[maybe_unused]] SampledMatrix const & covariance) const
    {
        EMRYS_FILTER_ASSERT(
            covariance.rows() == sampledDifferenceRows().size && covariance.cols() == sampledDifferenceRows().size
            && "a cell covariance does not fit the block"
        );
    }

    /** Allocates the cell covariances. */
    using MatrixAllocator = internal::ReBound<Allocator_, SampledMatrix>;

    /** Allocates the stored centers. */
    using ScalarAllocator = internal::ReBound<Allocator_, Scalar_>;

    Space_ m_space;                                                 ///< the whole state space
    Cells_ m_cells;                                                 ///< the discrete space of cells
    internal::BlockSplit<Space_, Path_> m_split;                    ///< the state divided into block and rest
    internal::Buffer<SampledMatrix, Allocator_> m_cellCovariances;  ///< none, one shared, or one per cell
    internal::Buffer<Scalar_, Allocator_> m_centers;                ///< not regular: one per cell, column-major
    SampledVector m_first;                                          ///< regular: the first cell's center
    SampledVector m_spacing;                                        ///< regular: the spacing along each axis
};

/** \ingroup Distributions
 * \returns points for the block named by the path \a P of a state in \a space at \a centers,
 * one per column, with cells (<tt>PointCells\<P\></tt>) numbered in column order, and each cell's covariance about its
 * center \a cellCovariance (none by default), stored through \a allocator
 */
template <typename P, Space S, typename Derived, typename Cell = std::nullopt_t, typename Allocator = DefaultAllocator>
    requires internal::CellCovarianceArgument<Cell>
[[nodiscard]] auto
pointGrid(
    S space,
    Eigen::MatrixBase<Derived> const & centers,
    Cell const & cellCovariance = std::nullopt,
    Allocator const & allocator = {}
)
{
    using Grid = PointGrid<S, P, PointCells<P>, internal::CellKernels<Cell>, typename Derived::Scalar, Allocator>;
    return Grid{std::move(space), PointCells<P>{centers.cols()}, centers, cellCovariance, allocator};
}

/** \ingroup Distributions
 * \returns points for the block named by the path \a P of a state in \a space at \a centers,
 * one per column, with cells (<tt>PointCells\<P\></tt>) numbered in column order, and \a cellCovariances, each cell's
 * covariance about its center, in the same order.
 */
template <typename P, Space S, typename Derived, typename Allocator = DefaultAllocator>
[[nodiscard]] auto
pointGrid(
    S space,
    Eigen::MatrixBase<Derived> const & centers,
    std::span<typename Moments<internal::PathTag<P>, typename Derived::Scalar>::MatrixType const> cellCovariances,
    Allocator const & allocator = {}
)
{
    using Grid = PointGrid<S, P, PointCells<P>, KernelPerCell, typename Derived::Scalar, Allocator>;
    return Grid{std::move(space), PointCells<P>{centers.cols()}, centers, cellCovariances, allocator};
}

/** \ingroup Distributions
 * pointGrid(space, centers, ...) in the FixedSizeSpace \a S, named as the first template argument:
 * <tt>pointGrid<State, Position>(centers)</tt> (decisions.md [space-storage]).
 */
template <
    FixedSizeSpace S,
    typename P,
    typename Derived,
    typename Cell = std::nullopt_t,
    typename Allocator = DefaultAllocator>
    requires internal::CellCovarianceArgument<Cell>
[[nodiscard]] auto
pointGrid(
    Eigen::MatrixBase<Derived> const & centers,
    Cell const & cellCovariance = std::nullopt,
    Allocator const & allocator = {}
)
{
    return pointGrid<P>(S{}, centers, cellCovariance, allocator);
}

/** \ingroup Distributions
 * pointGrid(space, centers, cellCovariances, ...) in the FixedSizeSpace \a S, named as the first
 * template argument.
 */
template <FixedSizeSpace S, typename P, typename Derived, typename Allocator = DefaultAllocator>
[[nodiscard]] auto
pointGrid(
    Eigen::MatrixBase<Derived> const & centers,
    std::span<typename Moments<internal::PathTag<P>, typename Derived::Scalar>::MatrixType const> cellCovariances,
    Allocator const & allocator = {}
)
{
    return pointGrid<P>(S{}, centers, cellCovariances, allocator);
}

namespace internal
{

/** The cells of a regular grid with \a counts[i] cells along axis \a i. */
template <typename Cells, std::size_t D>
[[nodiscard]] Cells
regularCells(std::array<Eigen::Index, D> const & counts)
{
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        return Cells{std::tuple_element_t<I, DiscreteProductAxes<Cells>>{counts[I]}...};
    }(std::make_index_sequence<D>{});
}

}  // namespace internal

/** \ingroup Distributions
 * \returns points on a regular grid for the block named by the path \a P of a state in \a space:
 * \a counts[i] points along axis \a i, the first at \a first and the rest \a spacing apart, with
 * each cell's covariance about its center \a cellCovariance (none by default). The cells are
 * <tt>GridCells\<P\></tt>, so the probability of each axis is a marginal
 * (<tt>marginal<GridAxis<Position, 0>>()</tt>). A GridGaussian over the grid allocates through
 * \a allocator.
 */
template <
    typename P,
    Space S,
    typename FirstDerived,
    typename SpacingDerived,
    typename Cell = std::nullopt_t,
    typename Allocator = DefaultAllocator>
    requires internal::CellCovarianceArgument<Cell>
[[nodiscard]] auto
regularGrid(
    S space,
    Eigen::MatrixBase<FirstDerived> const & first,
    Eigen::MatrixBase<SpacingDerived> const & spacing,
    std::array<Eigen::Index, std::size_t(internal::PathTag<P>::FixedValueDimension)> const & counts,
    Cell const & cellCovariance = std::nullopt,
    Allocator const & allocator = {}
)
{
    static_assert(internal::PathTag<P>::ValueDimensionStep == 0, "a regular grid needs a fixed-size block");
    using Grid = PointGrid<S, P, GridCells<P>, internal::CellKernels<Cell>, typename FirstDerived::Scalar, Allocator>;
    return Grid{
        std::move(space),
        internal::regularCells<typename Grid::CellsType>(counts),
        typename Grid::SampledVector{first},
        typename Grid::SampledVector{spacing},
        cellCovariance,
        allocator
    };
}

/** \ingroup Distributions
 * regularGrid() with \a cellCovariances, each cell's covariance about its center in flat-index
 * order, as on a latitude-longitude grid whose cells narrow toward the poles.
 */
template <typename P, Space S, typename FirstDerived, typename SpacingDerived, typename Allocator = DefaultAllocator>
[[nodiscard]] auto
regularGrid(
    S space,
    Eigen::MatrixBase<FirstDerived> const & first,
    Eigen::MatrixBase<SpacingDerived> const & spacing,
    std::array<Eigen::Index, std::size_t(internal::PathTag<P>::FixedValueDimension)> const & counts,
    std::span<typename Moments<internal::PathTag<P>, typename FirstDerived::Scalar>::MatrixType const> cellCovariances,
    Allocator const & allocator = {}
)
{
    static_assert(internal::PathTag<P>::ValueDimensionStep == 0, "a regular grid needs a fixed-size block");
    using Grid = PointGrid<S, P, GridCells<P>, KernelPerCell, typename FirstDerived::Scalar, Allocator>;
    return Grid{
        std::move(space),
        internal::regularCells<typename Grid::CellsType>(counts),
        typename Grid::SampledVector{first},
        typename Grid::SampledVector{spacing},
        cellCovariances,
        allocator
    };
}

/** \ingroup Distributions
 * regularGrid(space, first, spacing, counts, ...) in the FixedSizeSpace \a S, named as the first
 * template argument: <tt>regularGrid<State, Position>(first, spacing, {200, 200})</tt>
 * (decisions.md [space-storage]).
 */
template <
    FixedSizeSpace S,
    typename P,
    typename FirstDerived,
    typename SpacingDerived,
    typename Cell = std::nullopt_t,
    typename Allocator = DefaultAllocator>
    requires internal::CellCovarianceArgument<Cell>
[[nodiscard]] auto
regularGrid(
    Eigen::MatrixBase<FirstDerived> const & first,
    Eigen::MatrixBase<SpacingDerived> const & spacing,
    std::array<Eigen::Index, std::size_t(internal::PathTag<P>::FixedValueDimension)> const & counts,
    Cell const & cellCovariance = std::nullopt,
    Allocator const & allocator = {}
)
{
    return regularGrid<P>(S{}, first, spacing, counts, cellCovariance, allocator);
}

/** \ingroup Distributions
 * regularGrid(space, first, spacing, counts, cellCovariances, ...) in the FixedSizeSpace \a S,
 * named as the first template argument.
 */
template <
    FixedSizeSpace S,
    typename P,
    typename FirstDerived,
    typename SpacingDerived,
    typename Allocator = DefaultAllocator>
[[nodiscard]] auto
regularGrid(
    Eigen::MatrixBase<FirstDerived> const & first,
    Eigen::MatrixBase<SpacingDerived> const & spacing,
    std::array<Eigen::Index, std::size_t(internal::PathTag<P>::FixedValueDimension)> const & counts,
    std::span<typename Moments<internal::PathTag<P>, typename FirstDerived::Scalar>::MatrixType const> cellCovariances,
    Allocator const & allocator = {}
)
{
    return regularGrid<P>(S{}, first, spacing, counts, cellCovariances, allocator);
}

namespace internal
{

/** The live cells of a GridGaussian, as the points of a Rao-Blackwellized state (see withPoint()). */
template <typename Grid>
class GridPoints
{
public:

    /** The scalar type. */
    using Scalar = typename Grid::Scalar;

    /** The whole state space. */
    using SpaceType = typename Grid::SpaceType;

    /** The path naming the sampled block. */
    using PathType = typename Grid::PathType;

    /** The sampled block's space. */
    using SampledSpace = typename Grid::SampledSpace;

    /** The rest's space. */
    using RestSpace = typename Grid::RestSpace;

    /** Whether the cells have covariances about their centers, which addKernel() adds. */
    static constexpr bool HasKernels = Grid::HasKernels;

    /** Refers to the live \a cells, by flat index, of \a grid, which both outlive this. */
    GridPoints(Grid const & grid, std::span<Eigen::Index const> cells)
        : m_grid{grid}
        , m_cells{cells}
    {}

    /** \returns the whole state space */
    [[nodiscard]] SpaceType const &
    space() const
    {
        return m_grid.space();
    }

    /** \returns the space of the sampled block */
    [[nodiscard]] SampledSpace const &
    sampledSpace() const
    {
        return m_grid.sampledSpace();
    }

    /** \returns the space of the rest of the state, in order */
    [[nodiscard]] RestSpace const &
    restSpace() const
    {
        return m_grid.restSpace();
    }

    /** \returns the sampled block's rows in a whole state's values */
    [[nodiscard]] BlockRows
    sampledRows() const
    {
        return m_grid.sampledRows();
    }

    /** \returns the rest's rows in a whole state's values, in order */
    [[nodiscard]] auto const &
    restIndices() const
    {
        return m_grid.restIndices();
    }

    /** \returns the sampled block's rows in a whole state's differences */
    [[nodiscard]] BlockRows
    sampledDifferenceRows() const
    {
        return m_grid.sampledDifferenceRows();
    }

    /** \returns the rest's rows in a whole state's differences, in order */
    [[nodiscard]] auto const &
    restDifferenceIndices() const
    {
        return m_grid.restDifferenceIndices();
    }

    /** \returns the number of live cells */
    [[nodiscard]] Eigen::Index
    size() const
    {
        return Eigen::Index(m_cells.size());
    }

    /** \returns the center of the live cell at position \a i */
    [[nodiscard]] auto
    center(Eigen::Index i) const
    {
        return m_grid.center(m_cells[std::size_t(i)]);
    }

    /** Adds \a weight times the covariance about its center of the live cell at position \a i to \a block. */
    template <typename Block>
    void
    addKernel(Eigen::Index i, Scalar weight, Block & block) const
        requires HasKernels
    {
        block += weight * m_grid.cellCovariance(m_cells[std::size_t(i)]);
    }

private:

    Grid const & m_grid;                    ///< the grid
    std::span<Eigen::Index const> m_cells;  ///< the live cells' flat indices
};

}  // namespace internal

/** \ingroup Distributions
 * \brief The parameters of a Rao-Blackwellized point-mass filter's state: the cells of a grid still alive,
 * their probabilities, and for each a %Gaussian, or a hybrid of Gaussians, over the rest of the
 * state.
 *
 * The density is \f$ p(x) = \sum_c P(c) \, \delta(x_p - p_c) \, \mathcal{N}(x_r; \mu_c, \Sigma_c) \f$
 * over the live cells \f$ c \f$, where \f$ p_c \f$ is the cell's center (widened by its
 * covariance about the center, if the grid has one). With \a Component_ a HybridGaussian over the
 * rest, each cell holds an IMM's state instead,
 * \f$ p(x) = \sum_c P(c) \, \delta(x_p - p_c) \sum_m P(m \mid c) \, \mathcal{N}(x_r; \mu_{cm}, \Sigma_{cm}) \f$,
 * whose modes() sums the cells' mode probabilities. Only cells of nonzero probability are
 * stored, in increasing order of their flat index, so a cell is addressed two ways: by its
 * position \a i among the live cells (conditional(i), center(i), logWeight(i)), and by its flat
 * index in the grid's cells (cell(i), find()). A cell whose probability becomes zero, by a
 * gate, by pruning, or by setWeights(), is removed. Where a filter's process model leaves the block as it is,
 * nothing moves probability between cells, so the cell is removed for good; where it moves the block, a
 * propagation makes a cell that probability reaches live again (see RbPointMassFilter).
 *
 * With \a Covariance_ SharedCovariance, every cell has the same covariance; with
 * PerPointCovariance, each has its own (see RbPointMassFilter). A cell that holds a hybrid has
 * PerPointCovariance, since mixing its modes gives each cell covariances of its own.
 *
 * Upkeep (see \ref Upkeep) keeps the number of live cells in bounds: pruneBelow(), pruneTail(),
 * and pruneToSize() remove the improbable cells. The centers don't move, and the cells don't split; a particle set with
 * a kernel per particle, resampled by a split of its kernels, refines where a grid can't (decisions.md
 * [resampler-shape]).
 *
 * The live cells, their probabilities, and their Gaussians come from the grid's allocator (see
 * \ref Allocation), and removing cells reuses that storage.
 *
 * \code
 * filter.state().size();                           // live cells
 * filter.state().marginal<GridAxis<Position, 0>>(); // CategoricalParams over the first axis
 * filter.state().marginal<ClockBias>().copy();     // a block of the rest, one component per live cell
 * filter.state().toDensity()->collapsed();         // the whole state as one GaussianParams
 * upkeep::pruneBelow(1e-9)(filter.state());
 * \endcode
 *
 * \tparam Grid_        the grid (see PointGrid)
 * \tparam Covariance_  SharedCovariance or PerPointCovariance
 * \tparam Component_   each cell's distribution over the grid's RestSpace: a Gaussian, by default,
 *                     a SqrtGaussian, a UdGaussian, or a Hybrid of one of them
 */
template <
    typename Grid_,
    typename Covariance_ = SharedCovariance,
    typename Component_ = Gaussian<typename Grid_::RestSpace, typename Grid_::Scalar>>
class GridGaussianParams
{
    static_assert(internal::CovarianceForm<Covariance_>, "the covariance is SharedCovariance or PerPointCovariance");
    static constexpr bool Shared = std::is_same_v<Covariance_, SharedCovariance>;  ///< one covariance for all cells

    /** Whether each cell holds a hybrid of Gaussians rather than one %Gaussian. */
    static constexpr bool IsHybrid = internal::isGaussianHybrid<Params<Component_>>;

    static_assert(
        internal::PointGaussian<Params<Component_>> || IsHybrid,
        "a cell holds a Gaussian or a hybrid of Gaussians, in the covariance, square-root, or U-D form; an information "
        "form with no information gives no likelihood to weight a cell by and has no collapse (decisions.md "
        "[rao-blackwellized-core])"
    );
    static_assert(
        std::is_same_v<typename Params<Component_>::SpaceType, typename Grid_::RestSpace>
            && std::is_same_v<typename Params<Component_>::Scalar, typename Grid_::Scalar>,
        "a cell's distribution is over the grid's RestSpace, in the grid's scalar"
    );
    static_assert(
        !(IsHybrid && Shared),
        "mixing a cell's modes gives each cell covariances of its own, so a hybrid per cell needs PerPointCovariance"
    );

public:

    /** The grid. */
    using GridType = Grid_;

    /** The scalar type. */
    using Scalar = typename Grid_::Scalar;

    /** The whole state space. */
    using SpaceType = typename Grid_::SpaceType;

    /** The discrete space of cells. */
    using CellsType = typename Grid_::CellsType;

    /** The rest's space, in order. */
    using RestSpace = typename Grid_::RestSpace;

    /** The sampled block's space. */
    using SampledSpace = typename Grid_::SampledSpace;

    /** SharedCovariance or PerPointCovariance. */
    using CovarianceType = Covariance_;

    /** A cell's distribution over the rest: a %Gaussian, or a hybrid of Gaussians. */
    using ConditionalType = Params<Component_>;

    /** One entry per live cell. */
    using WeightArrayType = Eigen::Array<Scalar, Eigen::Dynamic, 1>;

    /** The live cells' log-probabilities. */
    using LogWeightsType = Eigen::Map<WeightArrayType const>;

    /** The grid's allocator. */
    using allocator_type = typename Grid_::allocator_type;

    /** The view toDensity() returns. */
    using DensityType = GridGaussian<Grid_, Covariance_, Component_>;

    static constexpr bool IsParams = true;  ///< parameters, which views check

    /** Every cell of \a grid alive and equally probable, each with \a conditional as its %Gaussian
     * over the rest of the state.
     */
    GridGaussianParams(Grid_ grid, ConditionalType const & conditional, Covariance_ = {})
        : m_grid{std::move(grid)}
        , m_cells(IndexAllocator(m_grid.get_allocator()))
        , m_logWeights(ScalarAllocator(m_grid.get_allocator()))
        , m_conditionals{conditional, m_grid.size(), m_grid.get_allocator()}
        , m_kept(IndexAllocator(m_grid.get_allocator()))
        , m_weightScratch(ScalarAllocator(m_grid.get_allocator()))
    {
        EMRYS_FILTER_ASSERT(
            conditional.space() == m_grid.restSpace() && "the Gaussian must be over the rest of the state"
        );
        m_cells.resize(std::size_t(m_grid.size()));
        for (std::size_t c = 0; c < m_cells.size(); ++c)
        {
            m_cells[c] = Eigen::Index(c);
        }
        m_logWeights.assign(std::size_t(m_grid.size()), -Eigen::numext::log(Scalar(m_grid.size())));
        m_kept.reserve(m_cells.size());
        m_weightScratch.reserve(m_cells.size());
    }

    /** \returns the allocator the live cells come from: the grid's */
    [[nodiscard]] allocator_type
    get_allocator() const
    {
        return m_grid.get_allocator();
    }

    /** \returns the grid, with its cells and centers */
    [[nodiscard]] Grid_ const &
    grid() const
    {
        return m_grid;
    }

    /** \returns the space of the rest of the state, in order */
    [[nodiscard]] RestSpace const &
    restSpace() const
    {
        return m_grid.restSpace();
    }

    /** \returns the number of live cells */
    [[nodiscard]] Eigen::Index
    size() const
    {
        return Eigen::Index(m_cells.size());
    }

    /** \returns the flat index in the grid's cells of the live cell at position \a i */
    [[nodiscard]] Eigen::Index
    cell(Eigen::Index i) const
    {
        assertPosition(i);
        return m_cells[std::size_t(i)];
    }

    /** \returns the flat index of every live cell, in increasing order: a view of the state's storage, not to be read
     * after a step or an upkeep action
     */
    [[nodiscard]] std::span<Eigen::Index const>
    cells() const
    {
        return {m_cells.data(), m_cells.size()};
    }

    /** \returns the position among the live cells of the cell with flat index \a cell, or nothing if it is dead */
    [[nodiscard]] std::optional<Eigen::Index>
    find(Eigen::Index cell) const
    {
        auto const found = std::lower_bound(m_cells.begin(), m_cells.end(), cell);
        if (found == m_cells.end() || *found != cell)
        {
            return std::nullopt;
        }
        return Eigen::Index(found - m_cells.begin());
    }

    /** \returns the center of the live cell at position \a i */
    [[nodiscard]] auto
    center(Eigen::Index i) const
    {
        return m_grid.center(cell(i));
    }

    /** \returns each live cell's log-probability, normalized: a view of the state's storage, not to be read after a
     * step or an upkeep action
     */
    [[nodiscard]] LogWeightsType
    logWeights() const
    {
        return {m_logWeights.data(), size()};
    }

    /** \returns the log-probability of the live cell at position \a i */
    [[nodiscard]] Scalar
    logWeight(Eigen::Index i) const
    {
        assertPosition(i);
        return m_logWeights[std::size_t(i)];
    }

    /** \returns the position of the most probable live cell; ties go to the lowest */
    [[nodiscard]] Eigen::Index
    mostProbable() const
    {
        Eigen::Index best = 0;
        static_cast<void>(internal::maxCoeffAndIndex(logWeights(), best));
        return best;
    }

    /** \returns the distribution of the axis of the cells named by the path \a P (a tag or a
     * TagPath), such as an axis of a regular grid (<tt>marginal<GridAxis<Position, 0>>()</tt>), summed over
     * the live cells
     */
    template <typename P>
        requires DiscreteSpace<internal::PathTag<P>>
    [[nodiscard]] auto
    marginal() const
    {
        auto const [stride, axis] = internal::locateAxisByPath<P>(m_grid.cells());
        using Axis = std::remove_cvref_t<decltype(*axis)>;
        using ArrayType = typename CategoricalParams<Axis, Scalar>::ArrayType;
        Eigen::Index const count = axis->cardinality();
        // One pass over the cells per value, so the totals take only the axis's own storage.
        auto logP = internal::uninitialized<ArrayType>();
        logP.resize(count);
        for (Eigen::Index v = 0; v < count; ++v)
        {
            auto total = LogSumExp<Scalar>{};
            for (Eigen::Index i = 0; i < size(); ++i)
            {
                if ((m_cells[std::size_t(i)] / stride) % count == v)
                {
                    total.add(logWeight(i));
                }
            }
            logP(v) = total.value();
        }
        return CategoricalParams<Axis, Scalar>{*axis, logP};
    }

    /** \returns a read-only view of the blocks of the rest of the state that the tag path \a Path names in restSpace():
     * a range over the live cells that gives each one's log-weight and the marginal of its %Gaussian, or of its hybrid,
     * in turn, copying nothing (decisions.md [element-marginals]). The marginal of the rest is the mixture of them,
     * which copy() gives as a MixtureParams, and which may have several peaks where the collapse has one mean. It
     * checks this object's shape.
     *
     * \sa class MixtureMarginal
     */
    template <typename Path, typename... Paths>
    [[nodiscard]] auto
    marginal() const &
        requires(!DiscreteSpace<internal::PathTag<Path>>)
    {
        return internal::tagMarginal<MixtureMarginal, Path, Paths...>(internal::RestElements{*this});
    }

    /** A marginal of a temporary would outlive it. */
    template <typename Path, typename... Paths>
        requires(!DiscreteSpace<internal::PathTag<Path>>)
    void
    marginal() const && = delete;

    /** marginal() of one repetition of a repeated block of the rest; see GaussianParams::marginal(element). */
    template <typename Path, internal::RepetitionChoice Choice>
    [[nodiscard]] auto
    marginal(Choice const & element) const &
    {
        return internal::elementMarginal<MixtureMarginal, Path>(internal::RestElements{*this}, element);
    }

    /** A marginal of a temporary would outlive it. */
    template <typename Path, internal::RepetitionChoice Choice>
    void
    marginal(Choice const & element) const && = delete;

    /** Replaces the live cells' weights with those of \a weights, normalized over the live cells,
     * as for a prior that isn't uniform. Cells it gives weight zero are removed; dead cells stay
     * dead.
     *
     * \returns nothing, or the WeightError of weights that give every live cell weight zero, or one
     *          a weight that is NaN or \f$ +\infty \f$, with the weights as they were, as a filter's
     *          state must always define a distribution (decisions.md [update-outcomes])
     */
    [[nodiscard]] std::expected<void, WeightError>
    setWeights(CategoricalParams<CellsType, Scalar> const & weights)
    {
        EMRYS_FILTER_ASSERT(weights.space() == m_grid.cells() && "the weights are over different cells");
        m_stamp.touchShape();
        m_weightScratch.resize(m_logWeights.size());
        for (Eigen::Index i = 0; i < size(); ++i)
        {
            m_weightScratch[std::size_t(i)] = weights.logWeight(m_cells[std::size_t(i)]);
        }
        auto const total =
            internal::logTotalWeight<Scalar>(std::span<Scalar const>{m_weightScratch.data(), m_weightScratch.size()});
        if (!total)
        {
            return std::unexpected{total.error()};
        }
        m_logWeights.swap(m_weightScratch);
        normalizeAndRemoveDead();
        return {};
    }

    /** \returns the distribution over the rest of the state given the live cell at position \a i:
     * its %Gaussian, or its hybrid
     */
    [[nodiscard]] decltype(auto)
    conditional(Eigen::Index i) const
    {
        assertPosition(i);
        return m_conditionals.conditional(i);
    }

    /** \returns the probability of each mode, summed over the live cells,
     * \f$ P(m) = \sum_c P(c) \, P(m \mid c) \f$, normalized
     */
    [[nodiscard]] auto
    modes() const
        requires IsHybrid
    {
        return internal::summedModes(m_conditionals, logWeights());
    }

    /** \returns the covariance every cell shares: the one stored, or, from a square-root or U-D form, the one its
     * factors form, computed here
     */
    [[nodiscard]] decltype(auto)
    sharedCovariance() const
        requires Shared
    {
        return m_conditionals.sharedCovariance();
    }

    /** Factorizes each live cell's %Gaussian, the one they share once, or checks each cell's hybrid,
     * so that the density's collapse reads a distribution; the cells' weights always define one. It is
     * \c const because it writes only the cached factorizations (see \ref Distributions).
     *
     * \returns nothing, or the NumericError of the first cell that fails
     */
    [[nodiscard]] std::expected<void, NumericError>
    factorize() const
    {
        return m_conditionals.factorize();
    }

    /** Checks the cells (factorize()) and views the state.
     *
     * \returns a GridGaussian that checks this object, or the NumericError from factorize()
     */
    [[nodiscard]] std::expected<DensityType, NumericError>
    toDensity() const &
    {
        if (auto result = factorize(); !result)
        {
            return std::unexpected{result.error()};
        }
        return DensityType{*this};
    }

    /** A density of a temporary would outlive it. */
    void
    toDensity() const && = delete;

    /** Removes every live cell whose log-probability is below \a logThreshold, and renormalizes;
     * the most probable cell is always kept, the first of them if several are. The threshold is
     * absolute. upkeep::pruneBelow() calls it.
     *
     * \returns the log of the probability removed, -inf if nothing was
     *
     * \sa pruneTail(), pruneToSize()
     */
    [[nodiscard]] Scalar
    pruneBelow(Scalar logThreshold)
    {
        return pruneWith(internal::PruneBelowRule<Scalar>{logThreshold});
    }

    /** Removes the least probable live cells, as many as can be while their combined probability
     * stays below \f$ e^{\mathrm{logFraction}} \f$, and renormalizes. The fraction is below one, so
     * a cell is always kept. Of cells equally probable, those later in order go first. It bounds
     * the probability removed however many cells there are. upkeep::pruneTail() calls it.
     *
     * \returns the log of the probability removed, -inf if nothing was
     *
     * \sa pruneBelow(), pruneToSize()
     */
    [[nodiscard]] Scalar
    pruneTail(Scalar logFraction)
    {
        return pruneWith(internal::PruneTailRule<Scalar>{logFraction});
    }

    /** Removes the least probable live cells until at most \a maxSize, at least one, remain, and
     * renormalizes. Of cells equally probable, those later in order go first.
     * upkeep::pruneToSize() calls it.
     *
     * \returns the log of the probability removed, -inf if nothing was
     *
     * \sa pruneBelow(), pruneTail()
     */
    [[nodiscard]] Scalar
    pruneToSize(Eigen::Index maxSize)
    {
        return pruneWith(internal::PruneToSizeRule{maxSize});
    }

private:

    /** The filter reweights and replaces the Gaussians. */
    template <typename, typename, typename, typename, typename, typename>
    friend class RbPointMassFilter;

    friend DensityType;  ///< the density reads the collapse

    /** A density checks the stamp. */
    template <typename>
    friend class internal::ValuesCheck;

    /** A marginal over blocks of the rest checks the stamp. */
    template <typename>
    friend class internal::ShapeCheck;

    friend struct internal::ConditionalsAccess;  ///< a marginal over blocks of the rest reads the conditionals

    friend struct internal::ConstraintAccess;  ///< constrain() weights the cells and conditions their Gaussians

    /** The cells' distributions' store. */
    using ConditionalsType = internal::Conditionals<RestSpace, Covariance_, Scalar, allocator_type, ConditionalType>;

    /** Allocates the cell indices. */
    using IndexAllocator = internal::ReBound<allocator_type, Eigen::Index>;

    /** Allocates the probabilities. */
    using ScalarAllocator = internal::ReBound<allocator_type, Scalar>;

    /** \returns the live cells as the points of a Rao-Blackwellized state, for collapseGivenPoints() */
    [[nodiscard]] internal::GridPoints<Grid_>
    points() const
    {
        return {m_grid, cells()};
    }

    /** \returns the whole state as one %Gaussian, moment-matched over the live cells: the centers'
     * spread and each cell's covariance about its center for the sampled block, and the cells'
     * Gaussians, each hybrid collapsed over its modes first, for the rest. The cells must have been
     * checked, as a density's check makes sure.
     */
    [[nodiscard]] GaussianParams<SpaceType, Scalar>
    collapseCells() const
    {
        if constexpr (IsHybrid)
        {
            return internal::collapseGivenHybrids(points(), m_conditionals, logWeights(), get_allocator());
        }
        else
        {
            return internal::collapseGivenPoints(points(), m_conditionals, logWeights());
        }
    }

    /** A programmer error unless \a i is a position among the live cells. */
    void
    assertPosition([[maybe_unused]] Eigen::Index i) const
    {
        Eigen::Index const count = size();
        EMRYS_FILTER_ASSERT(i >= 0 && i < count && "the position is out of range");
        [[assume(i >= 0 && i < count)]];
    }

    /** Multiplies the probabilities by \a logLikelihoods, one per live cell, and swaps \a posterior
     * in as the cells' Gaussians, then removes the cells left with probability zero. If every cell
     * has likelihood zero, or the evidence is NaN or \f$ +\infty \f$, nothing changes. The
     * evidence is a reduction under \a policy; the removal is sequential. Under Sequential it
     * allocates nothing once the cells have been as many.
     *
     * \returns the log-evidence, \f$ \log \sum_c P(c) \, p(z \mid c) \f$, and whether anything
     * changed: false with \f$ -\infty \f$ for an observation no cell gives a density to, false with
     * NaN or \f$ +\infty \f$ for one whose likelihood could not be computed, which the filter
     * reports as WeightError::NonFinite
     */
    template <ExecutionPolicy P, typename Derived>
    [[nodiscard]] std::pair<Scalar, bool>
    reweight(P && policy, Eigen::ArrayBase<Derived> const & logLikelihoods, ConditionalsType & posterior)
    {
        return reweightThen(std::forward<P>(policy), logLikelihoods, [&] {
            m_conditionals.swap(posterior);
        });
    }

    /** Multiplies the probabilities by \a logLikelihoods, as reweight(policy, logLikelihoods,
     * posterior) does, and keeps the cells' Gaussians where they are: for an update that changed
     * none, or wrote them in place (decisions.md [update-outcomes]).
     *
     * \returns the log-evidence and whether anything changed
     */
    template <ExecutionPolicy P, typename Derived>
    [[nodiscard]] std::pair<Scalar, bool>
    reweight(P && policy, Eigen::ArrayBase<Derived> const & logLikelihoods)
    {
        return reweightThen(std::forward<P>(policy), logLikelihoods, [] {});
    }

    /** The body of both forms of reweight(): \a place puts the posterior Gaussians in, once the
     * evidence is known to be finite and before the cells of probability zero are removed.
     */
    template <ExecutionPolicy P, typename Derived, typename Place>
    [[nodiscard]] std::pair<Scalar, bool>
    reweightThen(P && policy, Eigen::ArrayBase<Derived> const & logLikelihoods, Place const & place)
    {
        EMRYS_FILTER_ASSERT(logLikelihoods.size() == size() && "give one log-likelihood per live cell");
        m_weightScratch.resize(m_logWeights.size());
        internal::forEachIndex(policy, size(), [&](Eigen::Index i) {
            m_weightScratch[std::size_t(i)] = m_logWeights[std::size_t(i)] + logLikelihoods(i);
        });
        auto const evidence = internal::logTotalWeight<Scalar>(
            policy,
            std::span<Scalar const>{m_weightScratch.data(), m_weightScratch.size()}
        );
        if (!evidence)
        {
            return {
                logSumExp<Scalar>(
                    std::forward<P>(policy),
                    size(),
                    [&](Eigen::Index i) {
                        return m_weightScratch[std::size_t(i)];
                    }
                ),
                false
            };
        }
        m_stamp.touchShape();
        m_logWeights.swap(m_weightScratch);
        place();
        normalizeAndRemoveDead();
        return {*evidence, true};
    }

    /** Replaces the live cells with those of the grid to which \a logWeights, one per cell in flat-index order,
     * gives a nonzero weight, their weights normalized by \a logTotal, the log of their finite sum. Every live
     * cell's %Gaussian is left for the caller to write.
     */
    void
    setCells(std::span<Scalar const> logWeights, Scalar logTotal)
    {
        EMRYS_FILTER_ASSERT(Eigen::Index(logWeights.size()) == m_grid.size() && "give one log-weight per cell");
        m_stamp.touchShape();
        m_cells.clear();
        m_logWeights.clear();
        for (std::size_t c = 0; c < logWeights.size(); ++c)
        {
            if (logWeights[c] > -Eigen::NumTraits<Scalar>::infinity())
            {
                m_cells.push_back(Eigen::Index(c));
                m_logWeights.push_back(logWeights[c] - logTotal);
            }
        }
        m_conditionals.resize(size());
    }

    /** The body of pruneBelow(), pruneTail(), and pruneToSize(): gives the cells that \a rule's cut
     * removes probability zero, ordering the probabilities in the scratch where it needs to, and
     * removes them. The probabilities are normalized, so their log total is zero.
     *
     * \returns the log of the probability removed
     */
    template <typename Rule>
    [[nodiscard]] Scalar
    pruneWith(Rule const & rule)
    {
        m_stamp.touchShape();
        auto cut = rule(
            size(),
            [&](Eigen::Index i) {
                return m_logWeights[std::size_t(i)];
            },
            Scalar(0),
            m_weightScratch
        );
        auto removed = LogSumExp<Scalar>{};
        for (Scalar & logWeight : m_logWeights)
        {
            if (cut.removes(logWeight))
            {
                removed.add(logWeight);
                logWeight = -Eigen::NumTraits<Scalar>::infinity();
            }
        }
        normalizeAndRemoveDead();
        return removed.value();
    }

    /** Normalizes the probabilities and removes the cells of probability zero, in place. Some live
     * cell must keep a nonzero weight, as every caller ensures: setWeights() by checking first,
     * the prunes by keeping a cell, and reweight() by a finite evidence.
     */
    void
    normalizeAndRemoveDead()
    {
        auto const total = internal::logTotalWeight<Scalar>(m_logWeights);
        EMRYS_FILTER_ASSERT(total && "some live cell must keep a nonzero weight");
        for (Scalar & logWeight : m_logWeights)
        {
            logWeight -= *total;
        }
        m_kept.clear();
        for (Eigen::Index i = 0; i < size(); ++i)
        {
            if (m_logWeights[std::size_t(i)] > -Eigen::NumTraits<Scalar>::infinity())
            {
                m_kept.push_back(i);
            }
        }
        if (m_kept.size() == m_cells.size())
        {
            return;
        }
        for (std::size_t k = 0; k < m_kept.size(); ++k)
        {
            m_cells[k] = m_cells[std::size_t(m_kept[k])];
            m_logWeights[k] = m_logWeights[std::size_t(m_kept[k])];
        }
        m_conditionals.keep(m_kept);
        m_cells.resize(m_kept.size());
        m_logWeights.resize(m_kept.size());
    }

    Grid_ m_grid;                                            ///< the grid
    internal::Buffer<Eigen::Index, allocator_type> m_cells;  ///< flat indices of the live cells, increasing
    internal::Buffer<Scalar, allocator_type> m_logWeights;   ///< one per live cell, normalized
    ConditionalsType m_conditionals;                         ///< one %Gaussian per live cell

    // Scratch, reused: the cells kept, and the reweighted log-probabilities.
    internal::Buffer<Eigen::Index, allocator_type> m_kept;  ///< positions of the cells kept by the last pass

    internal::Buffer<Scalar, allocator_type> m_weightScratch;  ///< log-probabilities being rebuilt

    internal::Stamp m_stamp;  ///< counts changes, for the density's check [view-stamp]
};

/** \ingroup Distributions
 * \brief The density of a Rao-Blackwellized point-mass filter's state, a checked view of its
 * GridGaussianParams (decisions.md [params-and-density], [view-stamp]):
 * \f$ p(x) = \sum_c P(c) \, \delta(x_p - p_c) \, \mathcal{N}(x_r; \mu_c, \Sigma_c) \f$ over the live
 * cells, or the hybrid of Gaussians in each cell.
 *
 * GridGaussianParams::toDensity() makes one after factorizing each cell's %Gaussian, or checking
 * each cell's hybrid, so the moments and the collapse below read a distribution. It has no logDensity(), since a
 * cell without a covariance about its center is a point mass in the sampled block; the state's marginal() gives the
 * distribution of an axis of the grid or of blocks of the rest.
 *
 * \code
 * auto const density = filter.state().toDensity();
 * density->collapsed();   // the whole state as one GaussianParams
 * density->moments();     // its mean and covariance
 * \endcode
 *
 * \sa class GridGaussianParams, RbPointMassFilter
 */
template <typename Grid_, typename Covariance_, typename Component_>
class GridGaussian
{
public:

    using ParamsType = GridGaussianParams<Grid_, Covariance_, Component_>;  ///< the parameters it reads
    using GridType = Grid_;                                                 ///< the grid
    using Scalar = typename Grid_::Scalar;                                  ///< the scalar type
    using SpaceType = typename Grid_::SpaceType;                            ///< the whole state space
    using ConditionalType = typename ParamsType::ConditionalType;           ///< a cell's distribution over the rest
    using MomentsType = Moments<SpaceType, Scalar>;              ///< a mean and covariance of the whole state
    using allocator_type = typename ParamsType::allocator_type;  ///< the parameters' allocator

    static constexpr bool IsParams = false;  ///< a view: it checks its parameters

    /** \returns the grid, with its cells and centers */
    [[nodiscard]] Grid_ const &
    grid() const
    {
        return source().grid();
    }

    /** \returns the number of live cells */
    [[nodiscard]] Eigen::Index
    size() const
    {
        return source().size();
    }

    /** \returns the distribution over the rest of the state given the live cell at position \a i */
    [[nodiscard]] decltype(auto)
    conditional(Eigen::Index i) const
    {
        return source().conditional(i);
    }

    /** \returns the whole state as one %Gaussian, moment-matched over the live cells: the centers'
     * spread and each cell's covariance about its center for the sampled block, and the cells'
     * Gaussians, or each cell's hybrid collapsed over its modes, for the rest
     */
    [[nodiscard]] GaussianParams<SpaceType, Scalar>
    collapsed() const
    {
        return source().collapseCells();
    }

    /** \returns the mean and covariance of the whole state, those of collapsed() */
    [[nodiscard]] MomentsType
    moments() const
    {
        return collapsed().moments();
    }

private:

    friend ParamsType;  ///< the parameters construct views

    /** Views \a source, whose cells are checked, and records its stamp; only
     * GridGaussianParams::toDensity() calls this.
     */
    explicit GridGaussian(ParamsType const & source)
        : m_check{source}
    {}

    /** \returns the source; a programmer error if it has changed since toDensity() */
    [[nodiscard]] ParamsType const &
    source() const
    {
        return m_check.get();
    }

    internal::ValuesCheck<ParamsType> m_check;  ///< the check of the viewed parameters
};

/// \cond DEDUCTION_GUIDES
// A conditional names the component by its density: a Gaussian in any form a cell may hold.
template <typename Grid_, internal::PointGaussian Conditional_, typename Covariance_ = SharedCovariance>
GridGaussianParams(Grid_, Conditional_, Covariance_ = {})
    -> GridGaussianParams<Grid_, Covariance_, Density<Conditional_>>;

// A hybrid conditional names the component, and its cells have covariances of their own.
template <typename Grid_, typename Component_, typename ModeSpace_, typename Allocator_>
GridGaussianParams(Grid_, HybridParams<Component_, ModeSpace_, Allocator_>, PerPointCovariance = {})
    -> GridGaussianParams<Grid_, PerPointCovariance, Hybrid<Component_, ModeSpace_, Allocator_>>;
/// \endcond

}  // namespace Emrys

#ifndef EMRYS_FILTER_NO_IO

namespace Emrys
{

namespace internal
{

/** Describes \a state, a Rao-Blackwellized point-mass filter's: its cell count, and the dimension,
 * mean, and covariance of its collapse; or the error of a cell that fails to factorize in their place.
 */
template <typename Grid_, typename Covariance_, typename Component_>
void
describe(std::ostream & stream, GridGaussianParams<Grid_, Covariance_, Component_> const & state, Indent indent)
{
    stream << indent << "Rao-Blackwellized grid of ";
    printCount(stream, state.size(), "cell");
    // Every step leaves the cells' weights normalized, so only a cell's distribution can fail.
    auto const density = state.toDensity();
    if (!density)
    {
        stream << '\n';
        describe(stream, density.error(), indent.deeper());
        return;
    }
    auto const collapsed = density->collapsed();
    printDimension(stream, collapsed.valueDimension(), collapsed.differenceDimension());
    printMoments(stream, indent.deeper(), collapsed.moments());
}

}  // namespace internal

}  // namespace Emrys

#endif  // EMRYS_FILTER_NO_IO
