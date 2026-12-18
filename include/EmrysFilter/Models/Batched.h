#pragma once

/** \file
 * Batched functions (decisions.md [batched-functions]): batched(), the named argument of a model that its
 * function takes every point at once, as the columns of a matrix, and writes one output, with the most
 * points it is given in one call; internal::BatchedFunction, the function so called, which also carries
 * writesJacobians() and returnsIncrement(); and BatchedOutput, the output the library provides, sized once for
 * the batch and for the blocks whose Jacobians it uses. Read NamedArguments.h next.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

#include <unsupported/Eigen/AutoDiff>

#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Models/IncrementBlocks.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

/** The most points a batched function is given in one call where batched() is given no size:
 * enough that a call's fixed cost is paid a few times over a million particles, few enough that a
 * batch's input and output, tens of bytes a point, stay in cache.
 */
inline constexpr Eigen::Index defaultBatchSize = 65536;

}  // namespace internal

/** \ingroup Models
 * \brief The named argument that a model's function takes every point at once, made by batched()
 * (decisions.md [batched-functions], [argument-wrappers]).
 */
struct Batched
{
    Eigen::Index size = internal::defaultBatchSize;  ///< the most points of a call, at least one
};

/** \ingroup NamedArguments
 * \returns the named argument that the function of the model, log-likelihood, or transform it is
 * given to takes every point at once, at most 65536 in one call: a measurement model's
 * <tt>h(inSpace, outSpace, X, Y)</tt>, a process model's <tt>f(inSpace, outSpace, X, dt, Y)</tt>, or a
 * log-likelihood's <tt>g(inSpace, X, z, Y)</tt>, which writes one log-likelihood per column. Column
 * \f$ j \f$ of what it writes depends only on column \f$ j \f$ of \c X, which is the user's
 * contract: the columns of one call may come from several sigma-point sets, mixture components,
 * particles, or repetitions of onEach(), and their number is any from one to the most allowed. A
 * method that needs a Jacobian differentiates the function in the autodiff scalar, or,
 * with writesJacobians() beside it, reads the Jacobians the function writes.
 *
 * \code
 * auto const range = Emrys::logLikelihood(
 *     [](auto const & inSpace, auto const & X, auto const & z, auto & Y) {
 *       values(Y) = -0.5 * (block<Position>(inSpace, X).colwise().norm().array() - z(0)).square().matrix()
 *                   / variance;
 *     },
 *     Emrys::batched());
 * \endcode
 */
[[nodiscard]] constexpr Batched
batched()
{
    return {};
}

/** \ingroup NamedArguments
 * \returns batched() with at most \a size points in one call: a run-time value, to be tuned to the
 * function, larger where a call has a fixed cost such as a lock or a device's dispatch and smaller
 * where a point's input and output are large
 */
[[nodiscard]] constexpr Batched
batched(Eigen::Index size)
{
    EMRYS_FILTER_ASSERT(size > 0 && "a batch holds at least one point");
    return Batched{size};
}

namespace internal
{

/** The mark of a batched function that writes no Jacobian: batched() alone. */
struct NoJacobians
{};

/** The mark of a batched function that writes one Jacobian per column, by block of its input,
 * <tt>jacobian<Name>(y, j)</tt>: batched() with writesJacobians().
 */
struct PerColumn
{};

/** Whether \a T is a mark of the Jacobians a batched function writes, NoJacobians among them. */
template <typename T>
inline constexpr bool isBatchedMark = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <>
inline constexpr bool isBatchedMark<NoJacobians>{true};

template <>
inline constexpr bool isBatchedMark<PerColumn>{true};

/// \endcond

/** A function that takes every point at once, as batched() says (decisions.md
 * [batched-functions]): it receives the points as the columns of a matrix \c X and writes into
 * one output \c Y, a BatchedOutput the library provides, last.
 *
 * \tparam F          the function
 * \tparam Mark       the Jacobians it writes: NoJacobians or PerColumn
 * \tparam Increment  whether it is given returnsIncrement(), so that it writes each point's increment of the
 *                    blocks the model writes in place of their values, which batchBody() moves by plus()
 *                    (decisions.md [increment-models])
 */
template <typename F, typename Mark = NoJacobians, bool Increment = false>
struct BatchedFunction
{
    static_assert(isBatchedMark<Mark>);

    /** the function */
    using FunctionType = F;
    /** the Jacobians it writes */
    using MarkType = Mark;

    /// whether the function writes Jacobians
    static constexpr bool GivesJacobians = !std::is_same_v<Mark, NoJacobians>;

    /// whether the function writes the increment of the blocks the model writes, returnsIncrement()
    static constexpr bool ReturnsIncrement = Increment;

    F function;  ///< the function

    Eigen::Index batchSize = defaultBatchSize;  ///< the most points it is given in one call

    /** \returns the function at one point, \a x, a vector in its input space \a inSpace, as a batch of one
     * column, with \a rest, the step of a process model or nothing, before its output: the value, a
     * vector in the output space \a outSpace, and with a mark that gives Jacobians a WithJacobian of it and
     * the Jacobian over the input's differences, every block wanted. This is how Linearized and the
     * iterated updates call a batched function, and how a function differentiated in the autodiff
     * scalar is called (decisions.md [batched-functions]).
     */
    template <typename In, typename Out, MatrixExpression X, typename... Rest>
    [[nodiscard]] auto
    operator()(In const & inSpace, Out const & outSpace, X const & x, Rest const &... rest) const;
};

/** Whether \a T is a BatchedFunction. */
template <typename T>
inline constexpr bool isBatched = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename F, typename Mark, bool Increment>
inline constexpr bool isBatched<BatchedFunction<F, Mark, Increment>>{true};

/// \endcond

/** Whether the function \a F takes a batch of points in one call (decisions.md [batched-functions]):
 * a BatchedFunction, or the library's function of models placed or put in blockwise() (Placement.h, Blockwise),
 * which says so with \c TakesBatches where a model it holds is batched, and takes the batch as a
 * Batched's function does, its output last.
 */
template <typename F>
inline constexpr bool takesBatches = isBatched<F> || requires { requires F::TakesBatches; };

/** The mark of the Jacobians the function \a F that takes batches writes: a Batched's own, or the
 * \c MarkType of a function of placed or blockwise models.
 */
template <typename F>
struct BatchMarkOf
{
    using type = typename F::MarkType;  ///< the function's mark
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename F, typename Mark, bool Increment>
struct BatchMarkOf<BatchedFunction<F, Mark, Increment>>
{
    using type = Mark;  ///< the mark batched() was given
};

/// \endcond

/** The mark of the Jacobians the function \a F that takes batches writes (BatchMarkOf). */
template <typename F>
using BatchMark = typename BatchMarkOf<F>::type;

/** The mark of the Jacobians \a F writes in a batch where it takes batches, and NoJacobians
 * otherwise: the mark of a function that places or composes \a F.
 */
template <typename F, bool = takesBatches<F>>
struct BatchMarkOrNoneOf
{
    using type = NoJacobians;  ///< none
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename F>
struct BatchMarkOrNoneOf<F, true>
{
    using type = BatchMark<F>;  ///< its mark
};

/// \endcond

/** The mark of the Jacobians \a F writes in a batch, or NoJacobians (BatchMarkOrNoneOf). */
template <typename F>
using BatchMarkOrNone = typename BatchMarkOrNoneOf<F>::type;

template <typename F>
struct IncrementBatchBody;

/** \returns what is called with a batch of the function \a f that takes batches: a Batched's function, or one
 * given returnsIncrement() held in an IncrementBatchBody, which moves each point's increment by plus(), or \a f
 * itself
 */
template <typename F>
[[nodiscard]] decltype(auto)
batchBody(F const & f)
{
    if constexpr (isBatched<F>)
    {
        if constexpr (F::ReturnsIncrement)
        {
            return IncrementBatchBody<typename F::FunctionType>{f.function};
        }
        else
        {
            return (f.function);
        }
    }
    else
    {
        return (f);
    }
}

/** The type batchBody() gives for \a F. */
template <typename F>
using BatchBody = std::remove_cvref_t<decltype(batchBody(std::declval<F const &>()))>;

/** \returns the most points \a f, a function that takes batches, is given in one call: a Batched's
 * batchSize, or what a function of placed or blockwise models says by its batchSize(), the
 * smallest of its batched parts'
 */
template <typename F>
[[nodiscard]] Eigen::Index
batchSizeOf(F const & f)
{
    if constexpr (isBatched<F>)
    {
        return f.batchSize;
    }
    else if constexpr (requires { f.batchSize(); })
    {
        return f.batchSize();
    }
    else
    {
        return defaultBatchSize;
    }
}

/** \returns the smallest batchSizeOf() among the functions of \a models that take batches, models
 * side by side, or the largest Index where none does
 */
template <typename... Models>
[[nodiscard]] Eigen::Index
smallestBatchSizeOf(std::tuple<Models...> const & models)
{
    return std::apply(
        [](auto const &... model) {
            auto size = std::numeric_limits<Eigen::Index>::max();
            (
                [&](auto const & function) {
                    if constexpr (takesBatches<std::remove_cvref_t<decltype(function)>>)
                    {
                        size = std::min(size, batchSizeOf(function));
                    }
                }(model.function()),
                ...
            );
            return size;
        },
        models
    );
}

/** \returns \a function to be called with every point at once, at most \a batched's size in one
 * call, writing the Jacobians \a Mark says, and where \a Increment says each point's increment: what a model
 * given batched() calls
 */
template <typename Mark = NoJacobians, bool Increment = false, typename F>
[[nodiscard]] BatchedFunction<std::remove_cvref_t<F>, Mark, Increment>
batchedFunction(F && function, Batched batched)
{
    return {std::forward<F>(function), batched.size};
}

/** The blocks of a batched function's input space \a In, as a tuple type in \c type: the space
 * itself as one block, as a whole-state model's input is, or a Composite's blocks (InputBlocks). A
 * class rather than a lambda in an alias, on which MSVC 19.52 fails inside a class template.
 */
template <typename In, bool = IsComposite<In>>
struct InputBlocksOf
{
    using type = std::tuple<In>;  ///< the space as one block
};

/** InputBlocksOf a Composite: its blocks. */
template <typename In>
struct InputBlocksOf<In, true>
{
    using type = CompositeBlocks<In>;  ///< the Composite's blocks
};

/** The blocks of a batched function's input space \a In, as a tuple type: a Composite's blocks, or
 * the space itself as one block, as a whole-state model's input is (decisions.md [whole-state-models]).
 */
template <typename In>
using InputBlocks = typename InputBlocksOf<In>::type;

/** What a function that passes on the blocks wanted to the functions it calls is given in place of
 * them when every block's Jacobian is wanted.
 */
struct EveryBlock
{};

/** \returns the blocks of the input \a PIn of a function that reads some of the blocks of the input
 * \a In, by name, whose Jacobian \a wanted, one flag per block of \a In, says: a part of a
 * blockwise model's, or the function a model with constant items wraps
 */
template <typename PIn, typename In, typename Wanted>
[[nodiscard]] auto
partWanted(Wanted const & wanted)
{
    using PBlocks = InputBlocks<PIn>;
    auto result = std::array<bool, std::tuple_size_v<PBlocks>>{};
    [&]<std::size_t... B>(std::index_sequence<B...>) {
        ((result[B] = wanted[blockPosition<std::tuple_element_t<B, PBlocks>, InputBlocks<In>>]), ...);
    }(std::make_index_sequence<std::tuple_size_v<PBlocks>>{});
    return result;
}

/** \returns the difference rows of the block \a Name of \a inSpace, a batched function's input space:
 * its rows in a Composite, or every row of a space that is its own one block
 */
template <typename Name, typename In>
[[nodiscard]] BlockRows
inputBlockRows(In const & inSpace)
{
    if constexpr (IsComposite<In>)
    {
        return differenceBlockRows<Name>(inSpace);
    }
    else
    {
        return BlockRows{0, differenceDimension(inSpace)};
    }
}

struct BatchedOutputAccess;

}  // namespace internal

/** \ingroup Models
 * \brief The output of a batched function (decisions.md [batched-functions]): its values, a column per
 * point, and the Jacobians the library uses, by block of the function's input, in storage the library
 * provides and sizes once before the call.
 *
 * The function writes <tt>values(y)</tt> whole. Where its mark gives Jacobians, it writes
 * <tt>jacobian<Name>(y, j)</tt> for each column, or <tt>jacobian<Name>(y)</tt> once for a block the
 * model's affine() names shared(path<Name>), for each block \c Name of its input for which
 * <tt>wantsJacobian<Name>(y)</tt> is true on this call: the columns of the Jacobian for the block that reads() names \c
 * Name. The storage holds only those blocks, so a block not wanted is not written. A function of a model without tags
 * writes <tt>jacobian(y, j)</tt> or <tt>jacobian(y)</tt>, the Jacobian over its whole input, when
 * <tt>wantsJacobians(y)</tt> says every block is wanted (decisions.md [whole-state-models]). The functions are free
 * ones, as block() is, so a generic function calls them without <tt>.template</tt>.
 *
 * \tparam In       the function's input space, a Composite of the names reads() gives, or the
 *                  state's space for a whole-state model, which is its own one block
 * \tparam Out      its output space: the values have a row per value coordinate of it, and the
 *                  Jacobians a row per difference coordinate
 * \tparam Scalar_  the scalar the function writes
 * \tparam Mark     the Jacobians the function writes
 */
template <typename In, typename Out, typename Scalar_, typename Mark>
class BatchedOutput
{
    friend struct internal::BatchedOutputAccess;

    /** The blocks of the input, as a tuple type. */
    using Blocks = internal::InputBlocks<In>;

    static constexpr std::size_t BlockCount = std::tuple_size_v<Blocks>;  ///< how many

public:

    /** the scalar type */
    using Scalar = Scalar_;

    /** The values, a column per point. */
    using ValuesType = Eigen::Map<internal::MatrixOf<
        Scalar_,
        valueDimensionAtCompileTime<Out>,
        Eigen::Dynamic,
        maxValueDimensionAtCompileTime<Out>,
        Eigen::Dynamic>>;

    /** The Jacobians' storage: the blocks wanted side by side, for each column or once. */
    using JacobiansType = Eigen::Map<internal::MatrixOf<
        Scalar_,
        valueDimensionAtCompileTime<DifferenceSpace<Out>>,
        Eigen::Dynamic,
        maxValueDimensionAtCompileTime<DifferenceSpace<Out>>,
        Eigen::Dynamic>>;

    /** The output over the values \a values and the Jacobians' storage \a jacobians, of the
     * function's input \a inSpace, with the Jacobian of block \a k wanted where \a wanted says. The
     * storage holds the wanted blocks' columns side by side, once per column of the values. \a inSpace
     * outlives this.
     */
    BatchedOutput(
        ValuesType values,
        JacobiansType jacobians,
        In const & inSpace,
        std::array<bool, BlockCount> const & wanted
    )
        : BatchedOutput{values, jacobians, JacobiansType{nullptr, jacobians.rows(), 0}, inSpace, wanted, {}}
    {}

    /** The output as above, with the blocks that \a shared marks written once, into \a sharedJacobians,
     * which holds the wanted blocks' columns side by side for one column: a block whose Jacobian is the
     * same at every column, which the model's affine() names shared(path<Name>) (decisions.md
     * [affine-coordinates]).
     */
    BatchedOutput(
        ValuesType values,
        JacobiansType jacobians,
        JacobiansType sharedJacobians,
        In const & inSpace,
        std::array<bool, BlockCount> const & wanted,
        std::array<bool, BlockCount> const & shared
    )
        : m_values{values}
        , m_jacobians{jacobians}
        , m_shared{sharedJacobians}
        , m_in{inSpace}
        , m_sharedFlags{shared}
    {
        Eigen::Index offset = 0;
        [&]<std::size_t... K>(std::index_sequence<K...>) {
            ((m_offsets[K] = wanted[K] ? offset : -1,
              offset += wanted[K] ? internal::inputBlockRows<std::tuple_element_t<K, Blocks>>(inSpace).size : 0),
             ...);
        }(std::make_index_sequence<BlockCount>{});
        m_wantedColumns = offset;
        EMRYS_FILTER_ASSERT(
            (std::is_same_v<Mark, internal::NoJacobians> || m_jacobians.cols() == values.cols() * m_wantedColumns)
            && "the Jacobians' storage holds the wanted blocks' columns for each column"
        );
    }

    /** \returns this output over the same storage for a function whose input space \a inSpace and output
     * space \a Out2 name the same blocks in the same order and sizes, under names of their own: what
     * a placed model's function gives the model it places, which reads and writes the blocks by its
     * own names (decisions.md [model-placement]). \a inSpace outlives the result.
     */
    template <typename Out2, typename In2>
    [[nodiscard]] BatchedOutput<In2, Out2, Scalar_, Mark>
    renamed(In2 const & inSpace);

private:

    /** \returns this output for a function given returnsIncrement(), which writes each point's increment in the
     * place of its values: over the differences of the output space, \a rows of them, in the first of the values'
     * storage, with the same Jacobians (decisions.md [increment-models])
     */
    [[nodiscard]] BatchedOutput<In, DifferenceSpace<Out>, Scalar_, Mark>
    differences(Eigen::Index rows)
    {
        using Increments = BatchedOutput<In, DifferenceSpace<Out>, Scalar_, Mark>;
        auto wanted = std::array<bool, BlockCount>{};
        for (std::size_t k = 0; k < BlockCount; ++k)
        {
            wanted[k] = m_offsets[k] >= 0;
        }
        return Increments{
            typename Increments::ValuesType{m_values.data(), rows, m_values.cols()},
            typename Increments::JacobiansType{m_jacobians.data(), m_jacobians.rows(), m_jacobians.cols()},
            typename Increments::JacobiansType{m_shared.data(), m_shared.rows(), m_shared.cols()},
            m_in,
            wanted,
            m_sharedFlags
        };
    }

    /** \returns the Jacobians of column \a j, writable: the wanted blocks' columns side by side */
    [[nodiscard]] auto
    columnJacobians(Eigen::Index j)
    {
        return m_jacobians.middleCols(j * m_wantedColumns, m_wantedColumns);
    }

    /** \returns the Jacobians written once, the same at every column, writable: the wanted blocks' columns side by
     * side, where they are shared
     */
    [[nodiscard]] auto &
    sharedJacobians()
    {
        return m_shared;
    }

    /** \returns the column at which the block \a Name of the input starts among the wanted blocks' columns, or -1
     * where it is not wanted
     */
    template <typename Name>
    [[nodiscard]] Eigen::Index
    wantedOffset() const
    {
        return m_offsets[internal::blockPosition<Name, Blocks>];
    }

    /** \returns the values, a column per point, for the function to write */
    [[nodiscard]] ValuesType &
    values()
    {
        return m_values;
    }

    /** \returns the values, a column per point */
    [[nodiscard]] ValuesType const &
    values() const
    {
        return m_values;
    }

    /** \returns whether the library uses the Jacobian of the block named \a Name on this call, which
     * the function then writes; always false for a function marked without Jacobians
     */
    template <typename Name>
    [[nodiscard]] bool
    wantsJacobian() const
    {
        checkName<Name>();
        return m_offsets[internal::blockPosition<Name, Blocks>] >= 0;
    }

    /** \returns whether the library uses the Jacobian of every block of the input on this call, the
     * whole of it, which a function of a model without tags writes with jacobian(j) or jacobian()
     */
    [[nodiscard]] bool
    wantsJacobians() const
    {
        return !std::is_same_v<Mark, internal::NoJacobians> && m_wantedColumns == differenceDimension(m_in);
    }

    /** \returns the Jacobian of column \a j over the whole input, writable, under writesJacobians(),
     * when wantsJacobians() says every block is wanted: what a function of a model without tags writes
     */
    [[nodiscard]] auto
    jacobian(Eigen::Index j)
    {
        checkWhole();
        Eigen::Index const count = m_values.cols();
        EMRYS_FILTER_ASSERT(j >= 0 && j < count && "the column must be one of the batch");
        [[assume(j >= 0 && j < count)]];
        return wholeColumns(j * m_wantedColumns);
    }

    /** \returns the Jacobian of column \a j in the block named \a Name, writable: its rows are the
     * output's differences and its columns the block's, under writesJacobians(), for a block
     * wantsJacobian() says is wanted
     */
    template <typename Name>
    [[nodiscard]] auto
    jacobian(Eigen::Index j)
    {
        checkJacobian<Name>();
        // Over one column a shared block's Jacobian is that column's, so either form writes it.
        [[maybe_unused]] bool const shared =
            m_sharedFlags[internal::blockPosition<Name, Blocks>] && m_values.cols() != 1;
        EMRYS_FILTER_ASSERT(
            !shared && "a block whose Jacobian is shared() is written once, jacobian<Name>(y), not per column"
        );
        Eigen::Index const count = m_values.cols();
        EMRYS_FILTER_ASSERT(j >= 0 && j < count && "the column must be one of the batch");
        [[assume(j >= 0 && j < count)]];
        return internal::middleColsOf<valueDimensionAtCompileTime<DifferenceSpace<Name>>>(
            m_jacobians,
            j * m_wantedColumns + offsetOf<Name>(),
            internal::inputBlockRows<Name>(m_in).size
        );
    }

    /** \returns the Jacobian of every column in the block named \a Name, writable, for a block that
     * the model's affine() names shared(path<Name>), the same at every column, and that
     * wantsJacobian() says is wanted
     */
    template <typename Name>
    [[nodiscard]] auto
    jacobian()
    {
        checkJacobian<Name>();
        [[maybe_unused]] bool const shared = m_sharedFlags[internal::blockPosition<Name, Blocks>];
        EMRYS_FILTER_ASSERT(
            shared
            && "a batched function writes a block's Jacobian once, jacobian<Name>(y), only where affine() names it "
               "shared(path<Name>)"
        );
        return internal::middleColsOf<valueDimensionAtCompileTime<DifferenceSpace<Name>>>(
            m_shared,
            offsetOf<Name>(),
            internal::inputBlockRows<Name>(m_in).size
        );
    }

    /** renamed() of the output */
    template <typename Out2, typename In2>
    [[nodiscard]] BatchedOutput<In2, Out2, Scalar_, Mark>
    renamedImpl(In2 const & inSpace)
    {
        using Renamed = BatchedOutput<In2, Out2, Scalar_, Mark>;
        static_assert(std::tuple_size_v<internal::InputBlocks<In2>> == BlockCount);
        auto wanted = std::array<bool, BlockCount>{};
        for (std::size_t k = 0; k < BlockCount; ++k)
        {
            wanted[k] = m_offsets[k] >= 0;
        }
        return Renamed{
            typename Renamed::ValuesType{m_values.data(), m_values.rows(), m_values.cols()},
            typename Renamed::JacobiansType{m_jacobians.data(), m_jacobians.rows(), m_jacobians.cols()},
            typename Renamed::JacobiansType{m_shared.data(), m_shared.rows(), m_shared.cols()},
            inSpace,
            wanted,
            m_sharedFlags
        };
    }

private:

    /** A compile-time error unless \a Name names a block of the function's input. */
    template <typename Name>
    static consteval void
    checkName()
    {
        static_assert(
            internal::blockPosition<Name, Blocks> < BlockCount,
            "a batched function writes a Jacobian only for a block of its input, by the name reads() gives it"
        );
    }

    /** A compile-time error unless the function's mark gives Jacobians and \a Name names a block of
     * its input.
     */
    template <typename Name>
    static consteval void
    checkJacobian()
    {
        static_assert(
            !std::is_same_v<Mark, internal::NoJacobians>,
            "a batched function writes Jacobians only where its model is given writesJacobians() beside batched()"
        );
        checkName<Name>();
    }

    /** \returns the first column of the block named \a Name among the wanted blocks' */
    template <typename Name>
    [[nodiscard]] Eigen::Index
    offsetOf() const
    {
        Eigen::Index const offset = m_offsets[internal::blockPosition<Name, Blocks>];
        EMRYS_FILTER_ASSERT(offset >= 0 && "write only the Jacobians wantsJacobian() says are wanted");
        return offset;
    }

    /** A compile-time error unless the function's mark gives Jacobians. */
    static consteval void
    checkWhole()
    {
        static_assert(
            !std::is_same_v<Mark, internal::NoJacobians>,
            "a batched function has a whole Jacobian to write only where its model is given writesJacobians() "
            "beside batched()"
        );
    }

    /** \returns the columns of the whole input in the Jacobians' storage, from column \a start on */
    [[nodiscard]] auto
    wholeColumns(Eigen::Index start)
    {
        EMRYS_FILTER_ASSERT(
            m_wantedColumns == differenceDimension(m_in)
            && "write the whole Jacobian only when wantsJacobians() says every block is wanted"
        );
        constexpr int Cols = valueDimensionAtCompileTime<DifferenceSpace<In>>;
        return internal::middleColsOf<Cols>(m_jacobians, start, m_wantedColumns);
    }

    ValuesType m_values;                               ///< the values
    JacobiansType m_jacobians;                         ///< the wanted blocks' Jacobians, per column
    JacobiansType m_shared;                            ///< the shared blocks' Jacobians, once
    In const & m_in;                                   ///< the function's input space
    std::array<bool, BlockCount> m_sharedFlags{};      ///< whether each block's Jacobian is shared
    std::array<Eigen::Index, BlockCount> m_offsets{};  ///< each block's first column among the wanted, or -1
    Eigen::Index m_wantedColumns = 0;                  ///< the columns of the wanted blocks, side by side
};

template <typename In, typename Out, typename Scalar_, typename Mark>
template <typename Out2, typename In2>
BatchedOutput<In2, Out2, Scalar_, Mark>
BatchedOutput<In, Out, Scalar_, Mark>::renamed(In2 const & inSpace)
{
    return renamedImpl<Out2>(inSpace);
}

namespace internal
{

/** The members of a BatchedOutput that the free functions on it reach. */
struct BatchedOutputAccess
{
    /** \returns the values of \a y */
    template <typename Y>
    [[nodiscard]] static decltype(auto)
    values(Y & y)
    {
        return y.values();
    }

    /** \returns whether \a y wants the Jacobian of the block \a Name */
    template <typename Name, typename Y>
    [[nodiscard]] static bool
    wantsJacobian(Y const & y)
    {
        return y.template wantsJacobian<Name>();
    }

    /** \returns whether \a y wants the whole Jacobian */
    template <typename Y>
    [[nodiscard]] static bool
    wantsJacobians(Y const & y)
    {
        return y.wantsJacobians();
    }

    /** \returns \a y over the differences of its output space, \a rows of them, for a function given
     * returnsIncrement() (BatchedOutput::differences())
     */
    template <typename Y>
    [[nodiscard]] static auto
    differences(Y & y, Eigen::Index rows)
    {
        return y.differences(rows);
    }

    /** \returns the Jacobians of column \a j of \a y, the wanted blocks' columns side by side */
    template <typename Y>
    [[nodiscard]] static auto
    columnJacobians(Y & y, Eigen::Index j)
    {
        return y.columnJacobians(j);
    }

    /** \returns the Jacobians of \a y written once, the wanted blocks' columns side by side */
    template <typename Y>
    [[nodiscard]] static auto &
    sharedJacobians(Y & y)
    {
        return y.sharedJacobians();
    }

    /** \returns where the block \a Name starts among the wanted blocks' columns of \a y, or -1 */
    template <typename Name, typename Y>
    [[nodiscard]] static Eigen::Index
    wantedOffset(Y const & y)
    {
        return y.template wantedOffset<Name>();
    }

    /** \returns whether \a y holds the Jacobian of the block \a Name once, the same at every column */
    template <typename Name, typename Y>
    [[nodiscard]] static bool
    sharedBlock(Y const & y)
    {
        return y.m_sharedFlags[blockPosition<Name, typename Y::Blocks>];
    }

    /** \returns the Jacobian of \a y in the block \a Name, or the whole one where \a Name is void,
     * of column \a j where it is given
     */
    template <typename Name, typename Y, typename... Column>
    [[nodiscard]] static auto
    jacobian(Y & y, Column... j)
    {
        if constexpr (std::is_void_v<Name>)
        {
            return y.jacobian(j...);
        }
        else
        {
            return y.template jacobian<Name>(j...);
        }
    }
};

}  // namespace internal

/** \ingroup Models
 * \returns the values of the batched function's output \a y, a column per point, for the function
 * to write whole (decisions.md [batched-functions])
 */
template <typename In, typename Out, typename Scalar_, typename Mark>
[[nodiscard]] typename BatchedOutput<In, Out, Scalar_, Mark>::ValuesType &
values(BatchedOutput<In, Out, Scalar_, Mark> & y)
{
    return internal::BatchedOutputAccess::values(y);
}

/** \ingroup Models
 * \returns the values of the batched function's output \a y, a column per point
 */
template <typename In, typename Out, typename Scalar_, typename Mark>
[[nodiscard]] typename BatchedOutput<In, Out, Scalar_, Mark>::ValuesType const &
values(BatchedOutput<In, Out, Scalar_, Mark> const & y)
{
    return internal::BatchedOutputAccess::values(y);
}

/** \ingroup Models
 * \returns whether the library uses the Jacobian of the block named \a Name of the function's
 * input on this call, which the function then writes into \a y; always false for a function marked
 * without Jacobians
 */
template <typename Name, typename In, typename Out, typename Scalar_, typename Mark>
[[nodiscard]] bool
wantsJacobian(BatchedOutput<In, Out, Scalar_, Mark> const & y)
{
    return internal::BatchedOutputAccess::wantsJacobian<Name>(y);
}

/** \ingroup Models
 * \returns whether the library uses the Jacobian of every block of the input on this call, the
 * whole of it, which a function of a model without tags writes with jacobian(y, j) or jacobian(y)
 */
template <typename In, typename Out, typename Scalar_, typename Mark>
[[nodiscard]] bool
wantsJacobians(BatchedOutput<In, Out, Scalar_, Mark> const & y)
{
    return internal::BatchedOutputAccess::wantsJacobians(y);
}

/** \ingroup Models
 * \returns the Jacobian of column \a j of \a y in the block named \a Name, writable, under
 * writesJacobians(), for a block wantsJacobian<Name>(y) says is wanted: its rows are the
 * output's differences and its columns the block's. Without \a Name, the Jacobian of column \a j
 * over the whole input, which a function of a model without tags writes when wantsJacobians(y).
 */
template <typename Name = void, typename In, typename Out, typename Scalar_, typename Mark>
[[nodiscard]] auto
jacobian(BatchedOutput<In, Out, Scalar_, Mark> & y, Eigen::Index j)
{
    return internal::BatchedOutputAccess::jacobian<Name>(y, j);
}

/** \ingroup Models
 * \returns the Jacobian of every column of \a y in the block named \a Name, writable, for a block the
 * model's affine() names shared(path<Name>), the same at every column, and wantsJacobian<Name>(y) says
 * is wanted
 */
template <typename Name = void, typename In, typename Out, typename Scalar_, typename Mark>
[[nodiscard]] auto
jacobian(BatchedOutput<In, Out, Scalar_, Mark> & y)
{
    static_assert(
        !std::is_void_v<Name>,
        "a batched function writes its whole Jacobian per column, jacobian(y, j); a block's Jacobian that is the "
        "same at every column is named shared(path<Name>) in affine() and written jacobian<Name>(y)"
    );
    return internal::BatchedOutputAccess::jacobian<Name>(y);
}

namespace internal
{

/** The output that a batched function given returnsIncrement() writes in place of the BatchedOutput \a Y, as
 * \c type: the same output over the differences of its output space (BatchedOutputAccess::differences()); none
 * for another \a Y.
 */
template <typename Y>
struct IncrementOutputOf
{};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename In, typename Out, typename Scalar, typename Mark>
struct IncrementOutputOf<BatchedOutput<In, Out, Scalar, Mark>>
{
    using type = BatchedOutput<In, DifferenceSpace<Out>, Scalar, Mark>;         ///< over the differences
    static constexpr bool GivesJacobians = !std::is_same_v<Mark, NoJacobians>;  ///< whether it holds Jacobians
};

/// \endcond

/** The types \a Args but the last, as a tuple type \c Front, and the last, \c Back. */
template <typename... Args>
struct SplitLast;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Last>
struct SplitLast<Last>
{
    using Front = std::tuple<>;  ///< none
    using Back = Last;           ///< the last
};

template <typename First, typename... Args>
struct SplitLast<First, Args...>
{
    /** all but the last */
    using Front =
        decltype(std::tuple_cat(std::declval<std::tuple<First>>(), std::declval<typename SplitLast<Args...>::Front>()));
    using Back = typename SplitLast<Args...>::Back;  ///< the last
};

/// \endcond

/** The form (functionForm) in which the batched function \a F given returnsIncrement() takes the input space
 * \a In, the output space \a Out, the inputs \a X, the arguments \a Front, and the output over the differences
 * in place of \a Output, the BatchedOutput it is given, as \c value; 0 where it takes none of them.
 */
template <typename F, typename In, typename Out, typename X, typename Front, typename Output>
struct IncrementBatchForm
{
    static constexpr int value = 0;  ///< none
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename F, typename In, typename Out, typename X, typename... Front, typename Output>
    requires requires { typename IncrementOutputOf<std::remove_cvref_t<Output>>::type; }
struct IncrementBatchForm<F, In, Out, X, std::tuple<Front...>, Output>
{
    /** the form */
    static constexpr int value =
        functionForm<F, In, Out, X, Front..., typename IncrementOutputOf<std::remove_cvref_t<Output>>::type &>;
};

/// \endcond

/** Moves each column of the values of \a y, which hold the increments of the blocks written in their first rows,
 * a column of the differences of the output space \a outSpace per point, by plus() from the blocks' values in
 * the same column of \a x, the inputs in the input space \a inSpace; and where \a y holds Jacobians, carries the
 * increment's through plus() (chainIncrement()). The columns go from the last to the first, so that a column's
 * values, which hold more rows than its increment, cover only increments already moved; each is copied out
 * before its column is written. A Jacobian written once for every column, of a block that affine() names
 * shared(), takes no \f$ A \f$ or \f$ B \f$, which change from column to column: a model given returnsIncrement()
 * takes affine() only on linear blocks (withFunctionCall()), whose plus() is addition. Over one column a shared
 * block's Jacobian is that column's, in the same storage, as BatchedOutput::jacobian() takes it.
 */
template <typename In, typename Out, typename X, typename Y>
void
moveByIncrements(In const & inSpace, Out const & outSpace, X const & x, Y & y)
{
    using T = typename Y::Scalar;
    constexpr bool Jacobians = IncrementOutputOf<Y>::GivesJacobians;
    auto & values = BatchedOutputAccess::values(y);
    Eigen::Index const k = differenceDimension(outSpace);
    // Whether a block marked shared is written once apart from the columns' Jacobians.
    bool const apart = values.cols() != 1;
    if constexpr (Jacobians)
    {
        forEachWrittenBlock(
            inSpace,
            outSpace,
            [&](auto const * name, BlockRows const &, BlockRows const & rows, BlockRows const & columns) {
                using Name = std::remove_cvref_t<decltype(*name)>;
                Eigen::Index const at = BatchedOutputAccess::wantedOffset<Name>(y);
                if (at >= 0 && apart && BatchedOutputAccess::sharedBlock<Name>(y))
                {
                    EMRYS_FILTER_ASSERT(
                        isLinear<Out>
                        && "a Jacobian written once for every column is of a model whose blocks are linear"
                    );
                    BatchedOutputAccess::sharedJacobians(y)
                        .block(rows.start, at, rows.size, columns.size)
                        .diagonal()
                        .array() += T(1);
                }
            }
        );
    }
    auto increment = internal::uninitialized<DifferenceVector<Out, T>>();
    increment.resize(k);
    for (Eigen::Index j = values.cols() - 1; j >= 0; --j)
    {
        increment = Eigen::Map<DifferenceVector<Out, T> const>(values.data() + j * k, k);
        auto const current = writtenValues(inSpace, outSpace, x.col(j));
        ValueVector<Out, T> const moved = Emrys::plus(outSpace, current, increment);
        if constexpr (Jacobians)
        {
            auto jacobians = BatchedOutputAccess::columnJacobians(y, j);
            if (jacobians.cols() != 0)
            {
                chainIncrement(
                    inSpace,
                    outSpace,
                    current,
                    increment,
                    moved,
                    jacobians,
                    [&](auto const * name, BlockRows const &) -> Eigen::Index {
                        using Name = std::remove_cvref_t<decltype(*name)>;
                        return apart && BatchedOutputAccess::sharedBlock<Name>(y)
                                 ? -1
                                 : BatchedOutputAccess::wantedOffset<Name>(y);
                    }
                );
            }
        }
        values.col(j) = moved;
    }
}

/** A batched function given returnsIncrement() (decisions.md [increment-models], [batched-functions]), as
 * batchBody() gives it to be called: the function \a F, given the output over the differences of the output
 * space in place of the BatchedOutput the library provides, writes there each point's increment of the blocks
 * the model writes, and where it writes Jacobians, the increment's; this then moves each column by plus()
 * (moveByIncrements()). The increments are written in the first rows of the values' own storage, so the batch
 * takes no other: a space has no more difference coordinates than value coordinates. Its call takes no explicit
 * template argument (\c NoScalar is empty), as IncrementFunction's.
 *
 * \tparam F  the function
 */
template <typename F>
struct IncrementBatchBody
{
    F const & function;  ///< the function

    /** Calls the function over the inputs \a x, a column per point in the input space \a inSpace, with \a rest,
     * a process model's step and the BatchedOutput last, and moves each column of the output's values by the
     * increment written there.
     */
    template <typename... NoScalar, typename In, typename Out, typename X, typename... Rest>
        requires(
            sizeof...(NoScalar) == 0 && MatrixExpression<X> && sizeof...(Rest) != 0
            && IncrementBatchForm<
                   F,
                   In,
                   Out,
                   X,
                   typename SplitLast<Rest...>::Front,
                   typename SplitLast<Rest...>::Back>::value
                   != 0
        )
    void
    operator()(In const & inSpace, Out const & outSpace, X const & x, Rest &&... rest) const
    {
        auto const arguments = std::forward_as_tuple(rest...);
        constexpr std::size_t N = sizeof...(Rest);
        auto & y = std::get<N - 1>(arguments);
        Eigen::Index const k = differenceDimension(outSpace);
        EMRYS_FILTER_ASSERT(
            k <= valueDimension(outSpace)
            && "a batched function given returnsIncrement() writes its increments in the place of its values, whose "
               "space has no more difference coordinates than value coordinates"
        );
        auto increments = BatchedOutputAccess::differences(y, k);
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            callForm(function, inSpace, outSpace, x, std::get<I>(arguments)..., increments);
        }(std::make_index_sequence<N - 1>{});
        moveByIncrements(inSpace, outSpace, x, y);
    }
};

}  // namespace internal

template <typename F, typename Mark, bool Increment>
template <typename In, typename Out, MatrixExpression X, typename... Rest>
auto
internal::BatchedFunction<F, Mark, Increment>::operator()(
    In const & inSpace,
    Out const & outSpace,
    X const & x,
    Rest const &... rest
) const
{
    static_assert(
        Space<Out>,
        "a batched function returns nothing to size its output by, so its model names the output with writes() or "
        "outputSpace()"
    );
    using T = typename X::Scalar;
    using Output = BatchedOutput<In, Out, T, Mark>;
    using Value = internal::MatrixOf<T, valueDimensionAtCompileTime<Out>, 1, maxValueDimensionAtCompileTime<Out>, 1>;
    using Jacobian = internal::MatrixOf<
        T,
        valueDimensionAtCompileTime<DifferenceSpace<Out>>,
        valueDimensionAtCompileTime<DifferenceSpace<In>>,
        maxValueDimensionAtCompileTime<DifferenceSpace<Out>>,
        maxValueDimensionAtCompileTime<DifferenceSpace<In>>>;
    EMRYS_FILTER_ASSERT(
        x.rows() == valueDimension(inSpace) && x.cols() == 1 && "the point is a vector in the input space"
    );
    auto value = Value{Value::Zero(valueDimension(outSpace))};
    auto jacobian = internal::uninitialized<Jacobian>();
    auto wanted = std::array<bool, std::tuple_size_v<internal::InputBlocks<In>>>{};
    if constexpr (GivesJacobians)
    {
        jacobian.setZero(differenceDimension(outSpace), differenceDimension(inSpace));
        wanted.fill(true);
    }
    // At one point, a block whose Jacobian the model shares is written once into the same storage as
    // the point's, so the function writes it either way.
    auto shared = std::array<bool, std::tuple_size_v<internal::InputBlocks<In>>>{};
    shared.fill(true);
    auto y = Output{
        typename Output::ValuesType{value.data(), value.rows(), 1},
        typename Output::JacobiansType{
            jacobian.data(),
            differenceDimension(outSpace),
            GivesJacobians ? jacobian.cols() : 0
        },
        typename Output::JacobiansType{
            jacobian.data(),
            differenceDimension(outSpace),
            GivesJacobians ? jacobian.cols() : 0
        },
        inSpace,
        wanted,
        shared
    };
    internal::callForm(internal::batchBody(*this), inSpace, outSpace, x, rest..., y);
    if constexpr (GivesJacobians)
    {
        return internal::withJacobian(std::move(value), std::move(jacobian));
    }
    else
    {
        return value;
    }
}

namespace internal
{

/** Calls the batched function \a batched once over \a x, the inputs of a batch, a column per point
 * in the input space \a inSpace, with \a rest, the step of a process model or nothing, before its output,
 * writing into \a y a column per point in the output space \a outSpace, with no Jacobian wanted
 * (decisions.md [batched-functions]). \a y is a plain matrix, whose columns are contiguous.
 */
template <typename F, typename In, typename Out, typename X, typename Y, typename... Rest>
void
callBatched(F const & batched, In const & inSpace, Out const & outSpace, X const & x, Y & y, Rest const &... rest)
{
    static_assert(takesBatches<F>);
    using T = typename X::Scalar;
    using Output = BatchedOutput<In, Out, T, BatchMark<F>>;
    EMRYS_FILTER_ASSERT(
        x.rows() == valueDimension(inSpace) && y.rows() == valueDimension(outSpace) && y.cols() == x.cols()
        && "the batch writes a column in the output space per column in the input space"
    );
    auto output = Output{
        typename Output::ValuesType{y.data(), y.rows(), y.cols()},
        typename Output::JacobiansType{nullptr, differenceDimension(outSpace), 0},
        inSpace,
        {}
    };
    callForm(batchBody(batched), inSpace, outSpace, x, rest..., output);
}

/** \returns the value rows of the block \a Name of \a inSpace, a batched function's input space, as
 * inputBlockRows() gives its difference rows
 */
template <typename Name, typename In>
[[nodiscard]] BlockRows
inputValueBlockRows(In const & inSpace)
{
    if constexpr (IsComposite<In>)
    {
        return blockRows<Name>(inSpace);
    }
    else
    {
        return BlockRows{0, valueDimension(inSpace)};
    }
}

/** Whether the batched function \a F, without a mark of Jacobians, can be called in the dual
 * numbers \a Dual over the input space \a In into the output space \a Out, with \a Rest before its
 * output, as automatic differentiation of a batch calls it: it takes its input as <tt>auto const &</tt>.
 */
template <typename F, typename In, typename Out, typename Dual, typename... Rest>
inline constexpr bool batchTakesDuals = functionForm<
                                            F,
                                            In,
                                            Out,
                                            MatrixOf<
                                                Dual,
                                                valueDimensionAtCompileTime<In>,
                                                Eigen::Dynamic,
                                                maxValueDimensionAtCompileTime<In>,
                                                Eigen::Dynamic>,
                                            Rest const &...,
                                            BatchedOutput<In, Out, Dual, NoJacobians> &>
                                     != 0;

/** The dual numbers in \a T that a batched function without a mark of Jacobians is differentiated
 * in over the input space \a In: their derivatives have at most a coordinate per difference
 * coordinate of the input, so that they need no heap where the input's dimension is fixed or bounded.
 */
template <typename In, typename T>
using BatchDual = Eigen::AutoDiffScalar<
    Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, maxValueDimensionAtCompileTime<DifferenceSpace<In>>, 1>>;

/** \returns the bytes of room that callBatchedWithJacobiansIn() takes for the dual numbers of a batch
 * of \a count points over \a inSpace into \a outSpace, in \a T, a column of input and one of output per point,
 * with the slack that aligning the room needs (alignedBatchDuals())
 */
template <typename T, typename In, typename Out>
[[nodiscard]] std::size_t
batchDualBytes(In const & inSpace, Out const & outSpace, Eigen::Index count)
{
    using Dual = BatchDual<In, T>;
    return sizeof(Dual) * std::size_t((valueDimension(inSpace) + valueDimension(outSpace)) * count) + alignof(Dual);
}

/** \returns the first address in the \a bytes bytes at \a room that is aligned for BatchDual<In, T>,
 * from which callBatchedWithJacobiansIn() lays out a batch's dual numbers, \a bytes being at least
 * batchDualBytes()
 */
template <typename T, typename In>
[[nodiscard]] BatchDual<In, T> *
alignedBatchDuals(void * room, std::size_t bytes)
{
    using Dual = BatchDual<In, T>;
    void * aligned = room;
    std::size_t space = bytes;
    void * const result = std::align(alignof(Dual), sizeof(Dual), aligned, space);
    EMRYS_FILTER_ASSERT(result != nullptr && "the room holds at least one aligned dual number");
    return static_cast<Dual *>(result);
}

/** Destroys the dual numbers a makeDualsInRoom() made, leaving their room to its owner. */
template <typename Dual>
struct DestroyDuals
{
    std::size_t count;  ///< how many there are

    /** Destroys the \a count numbers at \a first. */
    void
    operator()(Dual * first) const
    {
        std::destroy_n(first, count);
    }
};

/** Makes \a count dual numbers at \a room, which is aligned for them, destroyed with the pointer. */
template <typename Dual>
[[nodiscard]] std::unique_ptr<Dual, DestroyDuals<Dual>>
makeDualsInRoom(Dual * room, Eigen::Index count)
{
    std::uninitialized_default_construct_n(room, std::size_t(count));
    return std::unique_ptr<Dual, DestroyDuals<Dual>>{room, DestroyDuals<Dual>{std::size_t(count)}};
}

template <typename F, typename In, typename Out, typename X, std::size_t K, typename Y, typename J, typename... Rest>
void
callBatchedWithJacobiansIn(
    BatchDual<In, typename X::Scalar> * room,
    F const & batched,
    In const & inSpace,
    Out const & outSpace,
    X const & x,
    std::array<bool, K> const & wanted,
    std::array<bool, K> const & shared,
    Y & y,
    J & jacobians,
    Rest const &... rest
);

template <
    typename F,
    typename In,
    typename Out,
    typename X,
    std::size_t K,
    typename XD,
    typename YD,
    typename Y,
    typename J,
    typename... Rest>
void
differentiateBatch(
    F const & batched,
    In const & inSpace,
    Out const & outSpace,
    X const & x,
    std::array<bool, K> const & wanted,
    Eigen::Index w,
    XD & xd,
    YD & yd,
    Y & y,
    J & jacobians,
    Rest const &... rest
);

/** Calls the batched function \a batched once over \a x, the inputs of a batch, a column per point
 * in the input space \a inSpace, with \a rest, the step of a process model or nothing, before its output,
 * writing into \a y its values, a column per point in the output space \a outSpace, and into
 * \a jacobians its Jacobian over the blocks of its input that \a wanted marks, in their order
 * (decisions.md [batched-functions]): for column \f$ j \f$, columns \f$ j w \f$ to
 * \f$ j w + w - 1 \f$, with \f$ w \f$ the wanted blocks' difference columns side by side, and a row
 * per difference coordinate of the output. \a y and \a jacobians are plain matrices, whose columns
 * are contiguous.
 *
 * A function given writesJacobians() writes them in place, and a block that the model shares,
 * shared(path<Name>) in affine(), once, copied to every column (\a shared). A function without a mark is
 * differentiated: it is called once in dual numbers whose derivatives are seeded on the wanted blocks, which must be
 * linear, and its Jacobian is that of its output's difference from its value, as Linearized takes it.
 */
template <typename F, typename In, typename Out, typename X, std::size_t K, typename Y, typename J, typename... Rest>
void
callBatchedWithJacobians(
    F const & batched,
    In const & inSpace,
    Out const & outSpace,
    X const & x,
    std::array<bool, K> const & wanted,
    std::array<bool, K> const & shared,
    Y & y,
    J & jacobians,
    Rest const &... rest
)
{
    callBatchedWithJacobiansIn(
        static_cast<BatchDual<In, typename X::Scalar> *>(nullptr),
        batched,
        inSpace,
        outSpace,
        x,
        wanted,
        shared,
        y,
        jacobians,
        rest...
    );
}

/** callBatchedWithJacobians() with the dual numbers of a function without a mark made in \a room,
 * aligned and with room for a column of input and one of output per point (batchDualBytes()), in
 * place of storage of their own, which comes from the heap where the batch's columns are a run-time
 * count; with \a room null, in storage of their own. A caller that runs batches at once gives each
 * its own room.
 */
template <typename F, typename In, typename Out, typename X, std::size_t K, typename Y, typename J, typename... Rest>
void
callBatchedWithJacobiansIn(
    BatchDual<In, typename X::Scalar> * room,
    F const & batched,
    In const & inSpace,
    Out const & outSpace,
    X const & x,
    std::array<bool, K> const & wanted,
    std::array<bool, K> const & shared,
    Y & y,
    J & jacobians,
    Rest const &... rest
)
{
    static_assert(takesBatches<F>);
    using Mark = BatchMark<F>;
    using T = typename X::Scalar;
    using Blocks = InputBlocks<In>;
    static_assert(K == std::tuple_size_v<Blocks>);
    Eigen::Index const count = x.cols();
    Eigen::Index const m = differenceDimension(outSpace);
    Eigen::Index w = 0;
    [&]<std::size_t... B>(std::index_sequence<B...>) {
        ((w += wanted[B] ? inputBlockRows<std::tuple_element_t<B, Blocks>>(inSpace).size : 0), ...);
    }(std::make_index_sequence<K>{});
    EMRYS_FILTER_ASSERT(
        x.rows() == valueDimension(inSpace) && y.rows() == valueDimension(outSpace) && y.cols() == count
        && jacobians.rows() == m && jacobians.cols() == w * count
        && "the batch writes a value and a Jacobian over the wanted blocks per column of its input"
    );
    if constexpr (!std::is_same_v<Mark, NoJacobians>)
    {
        using Output = BatchedOutput<In, Out, T, Mark>;
        // A shared block's Jacobian is written once, for one column, and then copied to every column;
        // over one column it is that column's, written in place.
        using Once = MatrixOf<
            T,
            valueDimensionAtCompileTime<DifferenceSpace<Out>>,
            Eigen::Dynamic,
            maxValueDimensionAtCompileTime<DifferenceSpace<Out>>,
            maxValueDimensionAtCompileTime<DifferenceSpace<In>>>;
        bool anyShared = false;
        for (std::size_t b = 0; b < K; ++b)
        {
            anyShared = anyShared || (wanted[b] && shared[b] && count != 1);
        }
        auto once = Once{};
        once.resize(m, anyShared ? w : 0);
        auto output = Output{
            typename Output::ValuesType{y.data(), y.rows(), count},
            typename Output::JacobiansType{jacobians.data(), m, w * count},
            count == 1 ? typename Output::JacobiansType{jacobians.data(), m, w}
                       : typename Output::JacobiansType{once.data(), m, once.cols()},
            inSpace,
            wanted,
            shared
        };
        callForm(batchBody(batched), inSpace, outSpace, x, rest..., output);
        if (anyShared)
        {
            Eigen::Index offset = 0;
            [&]<std::size_t... B>(std::index_sequence<B...>) {
                (
                    [&] {
                        Eigen::Index const size = inputBlockRows<std::tuple_element_t<B, Blocks>>(inSpace).size;
                        if (wanted[B] && shared[B])
                        {
                            for (Eigen::Index j = 0; j < count; ++j)
                            {
                                jacobians.middleCols(j * w + offset, size) = once.middleCols(offset, size);
                            }
                        }
                        offset += wanted[B] ? size : 0;
                    }(),
                    ...
                );
            }(std::make_index_sequence<K>{});
        }
    }
    else
    {
        using Dual = BatchDual<In, T>;
        static_assert(
            batchTakesDuals<BatchBody<F>, In, Out, Dual, Rest...>,
            "a batched function whose Jacobian a method uses is differentiated in dual numbers, so it takes X as "
            "auto const & and writes Y in X's scalar; or it writes its Jacobians, given writesJacobians() beside "
            "batched()"
        );
        using DualX = MatrixOf<
            Dual,
            valueDimensionAtCompileTime<In>,
            X::ColsAtCompileTime,
            maxValueDimensionAtCompileTime<In>,
            X::MaxColsAtCompileTime>;
        using DualY = MatrixOf<
            Dual,
            valueDimensionAtCompileTime<Out>,
            Y::ColsAtCompileTime,
            maxValueDimensionAtCompileTime<Out>,
            Y::MaxColsAtCompileTime>;
        if (room == nullptr)
        {
            auto xd = internal::uninitialized<DualX>();
            xd.resize(x.rows(), count);
            auto yd = internal::uninitialized<DualY>();
            yd.resize(y.rows(), count);
            differentiateBatch(batched, inSpace, outSpace, x, wanted, w, xd, yd, y, jacobians, rest...);
        }
        else
        {
            auto const duals = makeDualsInRoom(room, (x.rows() + y.rows()) * count);
            auto xd = Eigen::Map<DualX>{room, x.rows(), count};
            auto yd = Eigen::Map<DualY>{room + x.rows() * count, y.rows(), count};
            differentiateBatch(batched, inSpace, outSpace, x, wanted, w, xd, yd, y, jacobians, rest...);
        }
    }
}

/** The differentiation of callBatchedWithJacobiansIn() for a function without a mark, over the
 * batch \a x with the \a w difference columns of its \a wanted blocks, its dual numbers in \a xd and
 * \a yd, of \a x's and \a y's shapes
 */
template <
    typename F,
    typename In,
    typename Out,
    typename X,
    std::size_t K,
    typename XD,
    typename YD,
    typename Y,
    typename J,
    typename... Rest>
void
differentiateBatch(
    F const & batched,
    In const & inSpace,
    Out const & outSpace,
    X const & x,
    std::array<bool, K> const & wanted,
    Eigen::Index w,
    XD & xd,
    YD & yd,
    Y & y,
    J & jacobians,
    Rest const &... rest
)
{
    using T = typename X::Scalar;
    using Blocks = InputBlocks<In>;
    using Dual = BatchDual<In, T>;
    using Derivatives = typename Dual::DerType;
    Eigen::Index const count = x.cols();
    Eigen::Index const m = differenceDimension(outSpace);
    for (Eigen::Index j = 0; j < count; ++j)
    {
        for (Eigen::Index r = 0; r < x.rows(); ++r)
        {
            xd(r, j) = Dual{x(r, j), Derivatives::Zero(w)};
        }
    }
    Eigen::Index offset = 0;
    [&]<std::size_t... B>(std::index_sequence<B...>) {
        (
            [&] {
                using Name = std::tuple_element_t<B, Blocks>;
                if (wanted[B])
                {
                    BlockRows const values = inputValueBlockRows<Name>(inSpace);
                    BlockRows const differences = inputBlockRows<Name>(inSpace);
                    if constexpr (isLinear<Name>)
                    {
                        EMRYS_FILTER_ASSERT(
                            values.size == differences.size
                            && "a linear block differentiated in a batch has its values for its differences"
                        );
                        for (Eigen::Index r = 0; r < values.size; ++r)
                        {
                            for (Eigen::Index j = 0; j < count; ++j)
                            {
                                xd(values.start + r, j).derivatives()(offset + r) = T(1);
                            }
                        }
                    }
                    else
                    {
                        // A block that is not linear is differentiated in its own chart, as a function of one
                        // point is (decisions.md [affine-coordinates]): its values are x [+] d at d = 0.
                        auto const & block = *locate<Name>(inSpace).second;
                        using Block = std::remove_cvref_t<decltype(block)>;
                        using Step = MatrixOf<
                            Dual,
                            valueDimensionAtCompileTime<DifferenceSpace<Block>>,
                            1,
                            maxValueDimensionAtCompileTime<DifferenceSpace<Block>>,
                            1>;
                        using Value = MatrixOf<
                            Dual,
                            valueDimensionAtCompileTime<Block>,
                            1,
                            maxValueDimensionAtCompileTime<Block>,
                            1>;
                        auto step = internal::uninitialized<Step>();
                        step.resize(differences.size);
                        for (Eigen::Index r = 0; r < differences.size; ++r)
                        {
                            step(r) = Dual{T(0), Derivatives::Zero(w)};
                            step(r).derivatives()(offset + r) = T(1);
                        }
                        for (Eigen::Index j = 0; j < count; ++j)
                        {
                            Value const start = x.col(j).segment(values.start, values.size).template cast<Dual>();
                            Value moved = Value::Zero(values.size);
                            plusInto(block, start, step, moved);
                            xd.col(j).segment(values.start, values.size) = moved;
                        }
                    }
                    offset += differences.size;
                }
            }(),
            ...
        );
    }(std::make_index_sequence<K>{});
    callBatched(batched, inSpace, outSpace, xd, yd, rest...);
    using Deviation = MatrixOf<
        Dual,
        valueDimensionAtCompileTime<DifferenceSpace<Out>>,
        1,
        maxValueDimensionAtCompileTime<DifferenceSpace<Out>>,
        1>;
    for (Eigen::Index j = 0; j < count; ++j)
    {
        for (Eigen::Index r = 0; r < y.rows(); ++r)
        {
            y(r, j) = yd(r, j).value();
        }
        Deviation const deviation = [&] {
            if constexpr (HasMinus<Out>)
            {
                return Deviation{Emrys::minus(outSpace, yd.col(j), y.col(j).template cast<Dual>())};
            }
            else
            {
                return Deviation{yd.col(j)};
            }
        }();
        for (Eigen::Index r = 0; r < m; ++r)
        {
            // An output that does not depend on the wanted blocks may carry no derivatives.
            if (deviation(r).derivatives().size() > 0)
            {
                jacobians.block(r, j * w, 1, w) = deviation(r).derivatives().transpose();
            }
            else
            {
                jacobians.block(r, j * w, 1, w).setZero();
            }
        }
    }
}

}  // namespace internal

}  // namespace Emrys
