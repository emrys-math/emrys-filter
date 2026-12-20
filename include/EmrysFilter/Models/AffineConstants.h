#pragma once

/** \file
 * The constant affine part of a model's function (decisions.md [affine-coordinates]): the items
 * <tt>on<Name>(H)</tt> and <tt>offset(...)</tt> of affine(), which measurementModel() and
 * processModel() turn into a function that adds \f$ \sum_k H_k x_k + c \f$ to the function's value
 * and the columns \f$ H_k \f$ to its Jacobian, with each \f$ x_k \f$ read and factored as any affine
 * input is.
 */

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Models/PointOutput.h>
#include <EmrysFilter/Models/NamedArguments.h>
#include <EmrysFilter/Models/TransformArgs.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/Subspace.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

/** The name a constant item <tt>on<Name>(H)</tt> gives its input. */
template <typename Constant>
using ConstantName = PathTag<typename OnPathParts<Constant>::PathType>;

/** The block of the output an offset part <tt>on<Block>(c)</tt> is on. */
template <typename Part>
using OffsetBlock = PathTag<typename OnPathParts<Part>::PathType>;

/** Whether the output space \a Out has the block \a Block among its blocks. */
template <typename Out, typename Block>
inline constexpr bool outputHasBlock = [] {
    if constexpr (IsComposite<Out>)
    {
        return []<typename... Blocks>(std::tuple<Blocks...> *) {
            return (std::is_same_v<Blocks, Block> || ... || false);
        }(static_cast<CompositeBlocks<Out> *>(nullptr));
    }
    else
    {
        return false;
    }
}();

/** Adds the part \a part of an offset() to \a delta, a difference of the output \a outSpace */
template <typename T, typename Out, typename Delta, typename Part>
void
addOffsetPart(Out const & outSpace, Delta & delta, Part const & part)
{
    if constexpr (isConstantItem<Part>)
    {
        using Block = OffsetBlock<Part>;
        static_assert(
            outputHasBlock<Out, Block>,
            "offset(on<Block>(c)) places its part on a block of the model's output, so the output names Block"
        );
        BlockRows const rows = differenceBlockRows<Block>(outSpace);
        EMRYS_FILTER_ASSERT(
            part.value.size() == rows.size && "a part of offset() has a coordinate per difference of its block"
        );
        delta.middleRows(rows.start, rows.size) += part.value.template cast<T>();
    }
    else
    {
        EMRYS_FILTER_ASSERT(
            part.value.size() == delta.size() && "offset(c) has a coordinate per difference of the output"
        );
        delta += part.value.template cast<T>();
    }
}

/** Adds the offset() \a offset to \a delta, a difference of the output \a outSpace */
template <typename T, typename Out, typename Delta, typename... Parts>
void
addOffset(Out const & outSpace, Delta & delta, AffineOffset<Parts...> const & offset)
{
    std::apply(
        [&](auto const &... parts) {
            (addOffsetPart<T>(outSpace, delta, parts), ...);
        },
        offset.parts
    );
}

/** The output type's \a OutputSpaceType, where the function \a F names one, so that the function
 * that adds a constant part keeps the output its function's model has.
 */
template <typename F>
struct OutputSpaceOfFunction
{};

/** A function that names its output space. */
template <typename F>
    requires requires { typename F::OutputSpaceType; }
struct OutputSpaceOfFunction<F>
{
    using OutputSpaceType = typename F::OutputSpaceType;  ///< the function's output space
};

/** Whether \a T is a BatchedOutput. */
template <typename T>
inline constexpr bool isBatchedOutput = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename In, typename Out, typename Scalar, typename Mark>
inline constexpr bool isBatchedOutput<BatchedOutput<In, Out, Scalar, Mark>> = true;
/// \endcond

/** Whether the last of \a Rest, the arguments of a call after its input, is a BatchedOutput, as a
 * batched function's call ends.
 */
template <typename... Rest>
inline constexpr bool endsWithBatchedOutput = [] {
    if constexpr (sizeof...(Rest) == 0)
    {
        return false;
    }
    else
    {
        return isBatchedOutput<std::remove_cvref_t<std::tuple_element_t<sizeof...(Rest) - 1, std::tuple<Rest...>>>>;
    }
}();

/** What a model without a function has in its place: its map is affine() alone, \f$ y = c \boxplus
 * \sum_k H_k x_k \f$ with \f$ c \f$ a point of the output, zero where offset() gives none.
 */
struct NoAffineFunction
{};

/** The function of a model with constant items in affine(): the function \a F called on the
 * input \a InnerIn, the items of reads() it was given, and \f$ \sum_k H_k x_k + c \f$ added to its
 * value by plus() on the output, where \f$ x_k \f$ is the input named by the constant item
 * <tt>on<Name_k>(H_k)</tt> and \f$ c \f$ the offset \a Offset (decisions.md [affine-coordinates]).
 * Where \a F returns its Jacobian, the function returns it with the columns \f$ H_k \f$ in its
 * inputs' places; otherwise a method differentiates it, and those columns are \f$ H_k \f$ exactly.
 * The model holds one step where it is a process model's (internal::holdsOneStep), since its
 * constant part follows none.
 *
 * \tparam F          the function given, which reads \a InnerIn
 * \tparam InnerIn    the input the function reads, the Composite of reads()' names
 * \tparam Offset     the offset, an AffineOffset
 * \tparam Constants  the constant items, each an OnPath of a matrix on one tag
 */
template <typename F, typename InnerIn, typename Offset, typename... Constants>
class ConstantAffineFunction : public OutputSpaceOfFunction<F>
{
public:

    /// a process model with a constant part holds one step, so that only fixedStep() takes it
    static constexpr bool HoldsOneStep = true;

    /// whether the function takes a batch, as the function given does (decisions.md [batched-functions])
    static constexpr bool TakesBatches = takesBatches<F>;

    /** The Jacobians the function writes in a batch: the function given's, with the constant
     * columns added, or none, so that a method differentiates it (decisions.md [batched-functions]).
     */
    using MarkType = BatchMarkOrNone<F>;

    /** \returns the most points it is given in one call, the function given's (batchSizeOf()) */
    [[nodiscard]] Eigen::Index
    batchSize() const
    {
        return batchSizeOf(m_function);
    }

    /// whether \a Name names a constant item's input, whose columns are the same at every point
    template <typename Name>
    static constexpr bool ConstantColumns = (std::is_same_v<ConstantName<Constants>, Name> || ... || false);

    /** \a function with the constant items \a constants and the offset \a offset, each moved in or
     * copied once (decisions.md [moved-models]).
     */
    template <typename G, typename C, typename O>
        requires(internal::constructsEach<std::tuple<F, std::tuple<Constants...>, Offset>, G, C, O>)
    ConstantAffineFunction(G && function, C && constants, O && offset)
        : m_function{std::forward<G>(function)}
        , m_constants{std::forward<C>(constants)}
        , m_offset{std::forward<O>(offset)}
    {}

    /** \returns the function given, which reads its own items alone */
    [[nodiscard]] F const &
    function() const
    {
        return m_function;
    }

    /** \returns the function's value at \a x, a vector in the input space \a inSpace, with the constant
     * part added in the output space \a outSpace, and its Jacobian with the constant columns where the
     * function returns one; \a rest is a process model's step
     */
    template <typename In, typename Out, typename X, typename... Rest>
    [[nodiscard]] auto
    operator()(In const & inSpace, Out const & outSpace, X const & x, Rest &&... rest) const
        requires(MatrixExpression<X> && !endsWithBatchedOutput<Rest...>)
    {
        return withWanted(EveryBlock{}, inSpace, outSpace, x, std::forward<Rest>(rest)...);
    }

    /** Writes into the BatchedOutput last among \a rest, \a y, the function at a batch \a x, a column
     * per point in the input space \a inSpace, into the output space \a outSpace, with the rest of \a rest, a
     * process model's step, before it: the function given called once over its own blocks of the
     * columns, asked for the Jacobians of those of its blocks \a y wants where it writes them, the
     * constant part added to each column, and the constant columns written where \a y wants them
     * (decisions.md [batched-functions]).
     */
    template <typename In, typename Out, typename X, typename... Rest>
    void
    operator()(In const & inSpace, Out const & outSpace, X const & x, Rest &&... rest) const
        requires(TakesBatches && endsWithBatchedOutput<Rest...>)
    {
        checkOutput<Out>();
        auto const arguments = std::forward_as_tuple(rest...);
        auto & y = std::get<sizeof...(Rest) - 1>(arguments);
        [&]<std::size_t... S>(std::index_sequence<S...>) {
            batch(inSpace, outSpace, x, y, std::get<S>(arguments)...);
        }(std::make_index_sequence<sizeof...(Rest) - 1>{});
    }

    /** \returns operator()() with the function given, under writesJacobians(), asked for the Jacobian
     * of the blocks \a wanted says alone, one flag per block of the input \a inSpace, by name, or every
     * block's for EveryBlock; the constant columns are written whatever \a wanted says, since they
     * cost nothing to compute
     */
    template <typename Wanted, typename In, typename Out, typename X, typename... Rest>
    [[nodiscard]] auto
    withWanted(Wanted const & wanted, In const & inSpace, Out const & outSpace, X const & x, Rest &&... rest) const
        requires MatrixExpression<X>
    {
        checkOutput<Out>();
        using T = typename X::Scalar;
        using Value = typename Moments<Out, T>::VectorType;
        if constexpr (std::is_same_v<F, NoAffineFunction>)
        {
            // The map is the constant part alone, its value the offset moved by H x, its Jacobian the
            // matrices, so nothing is differentiated.
            using Scalar = std::conditional_t<std::is_floating_point_v<T>, T, double>;
            Value const zero = Value::Zero(valueDimension(outSpace));
            Value value = plus(outSpace, zero, constantPart<T>(inSpace, outSpace, x));
            return withJacobian(std::move(value), constantJacobian<Scalar>(inSpace, outSpace));
        }
        else
        {
            InnerIn const inner = innerOf(inSpace, static_cast<CompositeBlocks<InnerIn> *>(nullptr));
            auto const innerX = gatherInner<T>(inSpace, inner, x, static_cast<CompositeBlocks<InnerIn> *>(nullptr));
            auto const returned = [&] {
                if constexpr (std::is_same_v<Wanted, EveryBlock>)
                {
                    return callForm(m_function, inner, outSpace, innerX, std::forward<Rest>(rest)...);
                }
                else
                {
                    return callWantedForm(
                        m_function,
                        partWanted<InnerIn, In>(wanted),
                        inner,
                        outSpace,
                        innerX,
                        std::forward<Rest>(rest)...
                    );
                }
            }();
            return withFunction<T, Value>(inSpace, inner, outSpace, x, returned);
        }
    }

    /** \returns the value alone of operator()(): the function given asked for its value alone
     * (callValueForm()), so a function given writesJacobians() computes no Jacobian
     */
    template <typename In, typename Out, typename X, typename... Rest>
    [[nodiscard]] auto
    valueAt(In const & inSpace, Out const & outSpace, X const & x, Rest &&... rest) const
        requires MatrixExpression<X>
    {
        checkOutput<Out>();
        using T = typename X::Scalar;
        using Value = typename Moments<Out, T>::VectorType;
        if constexpr (std::is_same_v<F, NoAffineFunction>)
        {
            Value const zero = Value::Zero(valueDimension(outSpace));
            Value value = plus(outSpace, zero, constantPart<T>(inSpace, outSpace, x));
            return value;
        }
        else
        {
            InnerIn const inner = innerOf(inSpace, static_cast<CompositeBlocks<InnerIn> *>(nullptr));
            auto const innerX = gatherInner<T>(inSpace, inner, x, static_cast<CompositeBlocks<InnerIn> *>(nullptr));
            Value value = plus(
                outSpace,
                vectorReturned(callValueForm(m_function, inner, outSpace, innerX, std::forward<Rest>(rest)...)),
                constantPart<T>(inSpace, outSpace, x)
            );
            return value;
        }
    }

private:

    /** The batched operator()(): writes into \a y the function at the batch \a x with \a step, a
     * process model's step or nothing, before its output
     */
    template <typename In, typename Out, typename X, typename Y, typename... Step>
    void
    batch(In const & inSpace, Out const & outSpace, X const & x, Y & y, Step const &... step) const
    {
        using T = typename X::Scalar;
        using InnerX = MatrixOf<
            T,
            valueDimensionAtCompileTime<InnerIn>,
            X::ColsAtCompileTime,
            maxValueDimensionAtCompileTime<InnerIn>,
            X::MaxColsAtCompileTime>;
        using Value = typename Moments<Out, T>::VectorType;
        InnerIn const inner = innerOf(inSpace, static_cast<CompositeBlocks<InnerIn> *>(nullptr));
        Eigen::Index const count = x.cols();
        auto innerX = internal::uninitialized<InnerX>();
        innerX.resize(valueDimension(inner), count);
        for (Eigen::Index j = 0; j < count; ++j)
        {
            innerX.col(j) = gatherInner<T>(inSpace, inner, x.col(j), static_cast<CompositeBlocks<InnerIn> *>(nullptr));
        }
        auto & values = Emrys::values(y);
        if constexpr (std::is_same_v<MarkType, NoJacobians>)
        {
            callBatched(m_function, inner, outSpace, innerX, values, step...);
        }
        else
        {
            forwardJacobians(inner, outSpace, innerX, y, step...);
        }
        for (Eigen::Index j = 0; j < count; ++j)
        {
            values.col(j) = plus(outSpace, Value{values.col(j)}, constantPart<T>(inSpace, outSpace, x.col(j)));
        }
    }

    /** Calls the function given once over \a innerX, its own blocks of a batch, asking for the
     * Jacobians of those of its blocks the whole's output \a y wants, writes its values into \a y and
     * those Jacobians into \a y's columns of the blocks, and the constant columns into the constant
     * items' blocks \a y wants: once for a block \a y shares, and at each column otherwise
     */
    template <typename Out, typename InnerX, typename Y, typename... Step>
    void
    forwardJacobians(
        InnerIn const & inner,
        Out const & outSpace,
        InnerX const & innerX,
        Y & y,
        Step const &... step
    ) const
    {
        using T = typename InnerX::Scalar;
        using InnerBlocks = InputBlocks<InnerIn>;
        constexpr std::size_t IK = std::tuple_size_v<InnerBlocks>;
        Eigen::Index const count = innerX.cols();
        auto wanted = std::array<bool, IK>{};
        auto shared = std::array<bool, IK>{};
        std::array<Eigen::Index, IK> offsets{};
        Eigen::Index w = 0;
        [&]<std::size_t... B>(std::index_sequence<B...>) {
            ((wanted[B] = Emrys::wantsJacobian<std::tuple_element_t<B, InnerBlocks>>(y),
              shared[B] = BatchedOutputAccess::sharedBlock<std::tuple_element_t<B, InnerBlocks>>(y),
              offsets[B] = w,
              w += wanted[B] ? inputBlockRows<std::tuple_element_t<B, InnerBlocks>>(inner).size : 0),
             ...);
        }(std::make_index_sequence<IK>{});
        using PJ = MatrixOf<
            T,
            valueDimensionAtCompileTime<DifferenceSpace<Out>>,
            Eigen::Dynamic,
            maxValueDimensionAtCompileTime<DifferenceSpace<Out>>,
            Eigen::Dynamic>;
        auto pj = internal::uninitialized<PJ>();
        pj.resize(differenceDimension(outSpace), w * count);
        auto & values = Emrys::values(y);
        callBatchedWithJacobians(m_function, inner, outSpace, innerX, wanted, shared, values, pj, step...);
        [&]<std::size_t... B>(std::index_sequence<B...>) {
            (
                [&] {
                    using Name = std::tuple_element_t<B, InnerBlocks>;
                    if (!wanted[B])
                    {
                        return;
                    }
                    Eigen::Index const size = inputBlockRows<Name>(inner).size;
                    Eigen::Index const offset = offsets[B];
                    if (shared[B])
                    {
                        Emrys::jacobian<Name>(y) = pj.middleCols(offset, size);
                        return;
                    }
                    for (Eigen::Index j = 0; j < count; ++j)
                    {
                        Emrys::jacobian<Name>(y, j) = pj.middleCols(j * w + offset, size);
                    }
                }(),
                ...
            );
        }(std::make_index_sequence<IK>{});
        std::apply(
            [&](auto const &... constants) {
                (writeConstantColumns(y, count, constants), ...);
            },
            m_constants
        );
    }

    /** Writes the matrix of the constant item \a constant into the columns of its block in the
     * batched output \a y of \a count columns, where \a y wants them: once for a block \a y shares,
     * and at each column otherwise
     */
    template <typename Y, typename Constant>
    static void
    writeConstantColumns(Y & y, Eigen::Index count, Constant const & constant)
    {
        using Name = ConstantName<Constant>;
        using T = typename Y::Scalar;
        if (!Emrys::wantsJacobian<Name>(y))
        {
            return;
        }
        if (BatchedOutputAccess::sharedBlock<Name>(y))
        {
            Emrys::jacobian<Name>(y) = constant.value.template cast<T>();
            return;
        }
        for (Eigen::Index j = 0; j < count; ++j)
        {
            Emrys::jacobian<Name>(y, j) = constant.value.template cast<T>();
        }
    }

    /** A compile-time error unless the output \a Out adds a difference by the plain sum. */
    template <typename Out>
    static consteval void
    checkOutput()
    {
        static_assert(
            !HasPlus<Out>,
            "a model with constant items in affine() adds their term to its function's value as a difference, so "
            "its output's plus() is the plain one, as a Linear or a Periodic output's is"
        );
    }

    /** \returns the value and Jacobian of a model with a function, from what the function given
     * returned, \a returned, at \a x: the constant part added to its value, and the constant columns to
     * its Jacobian where it returns one
     */
    template <typename T, typename Value, typename In, typename Out, typename X, typename Returned>
    [[nodiscard]] auto
    withFunction(
        In const & inSpace,
        InnerIn const & inner,
        Out const & outSpace,
        X const & x,
        Returned const & returned
    ) const
    {
        auto const delta = constantPart<T>(inSpace, outSpace, x);
        if constexpr (isWithJacobian<std::remove_cvref_t<decltype(returned)>>)
        {
            Value value = plus(outSpace, returned.value, delta);
            return withJacobian(std::move(value), jacobianOf(inSpace, inner, outSpace, returned.jacobian));
        }
        else
        {
            Value value = plus(outSpace, returned, delta);
            return value;
        }
    }

    /** \returns the instance of \a InnerIn whose blocks are those of \a inSpace with the same names */
    template <typename... Names, typename In>
    [[nodiscard]] static InnerIn
    innerOf(In const & inSpace, std::tuple<Names...> *)
    {
        return InnerIn{pathBlock<Names>(inSpace)...};
    }

    /** \returns the function's own input: the blocks of \a x, in \a inSpace, that \a inner names */
    template <typename T, typename... Names, typename In, typename X>
    [[nodiscard]] static typename Moments<InnerIn, T>::VectorType
    gatherInner(In const & inSpace, InnerIn const & inner, X const & x, std::tuple<Names...> *)
    {
        typename Moments<InnerIn, T>::VectorType result(valueDimension(inner));
        (copyBlock<false, false, Names>(result, inner, x, inSpace), ...);
        return result;
    }

    /** Copies the rows of the block \a Name, or its columns if \a Columns, from \a source, laid out as
     * \a sourceSpace, to \a target, laid out as \a targetSpace, in values or, if \a Difference, in
     * differences: as blocks of a fixed size at fixed places where both layouts fix them when the code
     * is compiled (staticRows()). A block sized at run time takes Eigen's vectorized loop, whose packet
     * branches GCC at -O2 reads past a small matrix's end (#133).
     */
    template <
        bool Difference,
        bool Columns,
        typename Name,
        typename Target,
        typename TargetSpace,
        typename Source,
        typename SourceSpace>
    static void
    copyBlock(Target & target, TargetSpace const & targetSpace, Source const & source, SourceSpace const & sourceSpace)
    {
        constexpr StaticRows To = staticRows<Difference, TargetSpace, Name>();
        constexpr StaticRows From = staticRows<Difference, SourceSpace, Name>();
        if constexpr (To.known() && From.known())
        {
            static_assert(To.size == From.size);
            if constexpr (Columns)
            {
                target.template middleCols<To.size>(To.start) = source.template middleCols<From.size>(From.start);
            }
            else
            {
                target.template middleRows<To.size>(To.start) = source.template middleRows<From.size>(From.start);
            }
        }
        else
        {
            BlockRows const to = Difference ? differenceBlockRows<Name>(targetSpace) : blockRows<Name>(targetSpace);
            BlockRows const from = Difference ? differenceBlockRows<Name>(sourceSpace) : blockRows<Name>(sourceSpace);
            if constexpr (Columns)
            {
                target.middleCols(to.start, to.size) = source.middleCols(from.start, from.size);
            }
            else
            {
                target.middleRows(to.start, to.size) = source.middleRows(from.start, from.size);
            }
        }
    }

    /** \returns \f$ \sum_k H_k x_k + c \f$, a difference of the output \a outSpace, in \a T */
    template <typename T, typename In, typename Out, typename X>
    [[nodiscard]] auto
    constantPart(In const & inSpace, Out const & outSpace, X const & x) const
    {
        using Difference = typename Moments<DifferenceSpace<Out>, T>::VectorType;
        Eigen::Index const n = differenceDimension(outSpace);
        Difference delta = Difference::Zero(n);
        std::apply(
            [&](auto const &... constants) {
                (addConstant<T>(inSpace, outSpace, x, delta, constants), ...);
            },
            m_constants
        );
        addOffset<T>(outSpace, delta, m_offset);
        return delta;
    }

    /** Adds \f$ H x \f$ of the constant item \a constant to \a delta, a difference of the output \a outSpace */
    template <typename T, typename In, typename Out, typename X, typename Delta, typename Constant>
    static void
    addConstant(In const & inSpace, Out const & outSpace, X const & x, Delta & delta, Constant const & constant)
    {
        using Name = ConstantName<Constant>;
        using H = typename OnPathParts<Constant>::Value;
        constexpr int Rows = valueDimensionAtCompileTime<DifferenceSpace<Out>>;
        constexpr int Cols = valueDimensionAtCompileTime<DifferenceSpace<Name>>;
        static_assert(
            (int(H::RowsAtCompileTime) == Eigen::Dynamic || Rows == Eigen::Dynamic || int(H::RowsAtCompileTime) == Rows)
                && (int(H::ColsAtCompileTime) == Eigen::Dynamic || Cols == Eigen::Dynamic
                    || int(H::ColsAtCompileTime) == Cols),
            "the matrix of on<Name>(H) in affine() has a row per difference of the output and a column per "
            "difference of the input it names"
        );
        [[maybe_unused]] Eigen::Index const n = differenceDimension(outSpace);
        BlockRows const rows = blockRows<Name>(inSpace);
        EMRYS_FILTER_ASSERT(
            constant.value.rows() == n && constant.value.cols() == rows.size
            && "the matrix of on<Name>(H) has a row per difference of the output and a column per one of its input"
        );
        delta.noalias() += constant.value.template cast<T>() * x.middleRows(rows.start, rows.size);
    }

    /** \returns the Jacobian over the input \a inSpace: the function's \a jacobian, over \a inner, in its
     * blocks' columns, and each constant item's matrix in its input's
     */
    template <typename In, typename Out, typename J>
    [[nodiscard]] auto
    jacobianOf(In const & inSpace, InnerIn const & inner, Out const & outSpace, J const & jacobian) const
    {
        using Scalar = typename J::Scalar;
        using Matrix = MatrixOf<
            Scalar,
            valueDimensionAtCompileTime<DifferenceSpace<Out>>,
            valueDimensionAtCompileTime<DifferenceSpace<In>>,
            maxValueDimensionAtCompileTime<DifferenceSpace<Out>>,
            maxValueDimensionAtCompileTime<DifferenceSpace<In>>>;
        Matrix result = constantJacobian<Scalar>(inSpace, outSpace);
        [&]<typename... Names>(std::tuple<Names...> *) {
            (copyBlock<true, true, Names>(result, inSpace, jacobian, inner), ...);
        }(static_cast<CompositeBlocks<InnerIn> *>(nullptr));
        return result;
    }

    /** \returns the Jacobian over the input \a inSpace of the constant part alone, in \a Scalar: each
     * constant item's matrix in its input's columns, zero elsewhere
     */
    template <typename Scalar, typename In, typename Out>
    [[nodiscard]] auto
    constantJacobian(In const & inSpace, Out const & outSpace) const
    {
        using Matrix = MatrixOf<
            Scalar,
            valueDimensionAtCompileTime<DifferenceSpace<Out>>,
            valueDimensionAtCompileTime<DifferenceSpace<In>>,
            maxValueDimensionAtCompileTime<DifferenceSpace<Out>>,
            maxValueDimensionAtCompileTime<DifferenceSpace<In>>>;
        Matrix result = Matrix::Zero(differenceDimension(outSpace), differenceDimension(inSpace));
        std::apply(
            [&](auto const &... constants) {
                ((result.middleCols(
                      differenceBlockRows<ConstantName<std::remove_cvref_t<decltype(constants)>>>(inSpace).start,
                      differenceBlockRows<ConstantName<std::remove_cvref_t<decltype(constants)>>>(inSpace).size
                  ) = constants.value.template cast<Scalar>()),
                 ...);
            },
            m_constants
        );
        return result;
    }

    F m_function;                          ///< the function given
    std::tuple<Constants...> m_constants;  ///< the constant items
    Offset m_offset;                       ///< the offset
};

/** Whether the named argument \a T is an AffineConstants. */
template <typename T>
inline constexpr bool isAffineConstants = false;

/** An AffineConstants is one. */
template <typename Points, typename Offset, typename... Constants>
inline constexpr bool isAffineConstants<AffineConstants<Points, Offset, Constants...>> = true;

/** Whether one of \a NamedArguments is affine() with constant items. */
template <typename... NamedArguments>
inline constexpr bool hasAffineConstants = (isAffineConstants<std::remove_cvref_t<NamedArguments>> || ... || false);

/** Whether \a T is a reads() named argument. */
template <typename T>
inline constexpr bool isReadsArgument = false;

/** A Reads is one. */
template <typename... Items>
inline constexpr bool isReadsArgument<Reads<Items...>> = true;

/** Whether \a Name is the name of one of the read items \a Items. */
template <typename Name, typename... Items>
inline constexpr bool isReadName = (std::is_same_v<Name, typename Items::NameType> || ... || false);

/** \returns the reads() named argument \a reads with an item for each constant name \a Names, each read by
 * its one tag
 */
template <typename... Names, typename... Items>
[[nodiscard]] auto
readsWithConstants(Reads<Items...> const & reads)
{
    static_assert(
        (!isReadName<Names, Items...> && ...),
        "a constant item on<Name>(H) of affine() names an input that the function does not read, so reads() "
        "does not name it too"
    );
    using Result = Reads<Items..., ReadItem<TagPath<Names>, Names>...>;
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        return Result{
            std::in_place,
            reads.template selection<I>()...,
            (static_cast<void>(sizeof(Names)), NoSelection{})...
        };
    }(std::index_sequence_for<Items...>{});
}

/** \returns the named argument \a named as the model with constant items takes it: reads() with the
 * constant names added, affine() with them as names, any other as it is
 */
template <typename AffineArgument, typename Named>
[[nodiscard]] auto
rewrittenArgument(Named const & named)
{
    using Names = typename AffineArgument::ConstantNames;
    if constexpr (isReadsArgument<Named>)
    {
        return [&]<typename... N>(std::tuple<N...> *) {
            return readsWithConstants<N...>(named);
        }(static_cast<Names *>(nullptr));
    }
    else if constexpr (isAffineConstants<Named>)
    {
        return typename Named::AllNames{};
    }
    else
    {
        return named;
    }
}

/** \returns the position of the reads() named argument among \a NamedArguments */
template <typename... NamedArguments>
[[nodiscard]] consteval std::size_t
readsArgumentPosition()
{
    constexpr bool found[] = {isReadsArgument<NamedArguments>...};
    std::size_t i = 0;
    while (!found[i])
    {
        ++i;
    }
    return i;
}

/** The type of the reads() named argument among \a NamedArguments. */
template <typename... NamedArguments>
using ReadsArgumentAmong =
    std::tuple_element_t<readsArgumentPosition<NamedArguments...>(), std::tuple<NamedArguments...>>;

/** \returns the affine() named argument with constant items among \a namedArguments */
template <typename... NamedArguments>
[[nodiscard]] auto const &
affineConstantsAmong(NamedArguments const &... namedArguments)
{
    auto const all = std::tie(namedArguments...);
    constexpr std::size_t I = [] {
        constexpr bool found[] = {isAffineConstants<NamedArguments>...};
        std::size_t i = 0;
        while (!found[i])
        {
            ++i;
        }
        return i;
    }();
    return std::get<I>(all);
}

/** \returns \a make called with the function of \a function and \a namedArguments as a model with
 * constant items in affine() takes them: the ConstantAffineFunction of \a function, and the
 * named arguments with the constant names in reads() and affine()
 */
template <typename Make, typename F, typename... NamedArguments>
[[nodiscard]] auto
withAffineConstants(Make const & make, F && function, NamedArguments const &... namedArguments)
{
    static_assert(
        (isReadsArgument<NamedArguments> || ...),
        "a model with constant items in affine() names what its function reads with reads()"
    );
    auto const & affineArgument = affineConstantsAmong(namedArguments...);
    using AffineArgument = std::remove_cvref_t<decltype(affineArgument)>;
    static_assert(
        AffineArgument::PlainConstants,
        "a model with a function takes on<Name>(H) of one input in affine(); onEach() and a selection of "
        "repetitions are a model's without one"
    );
    using InnerIn = typename ReadsArgumentAmong<NamedArguments...>::InputSpace;
    using Function = typename AffineArgument::template FunctionOf<std::decay_t<F>, InnerIn>;
    return make(
        Function{std::forward<F>(function), affineArgument.constants, affineArgument.offset},
        rewrittenArgument<AffineArgument>(namedArguments)...
    );
}

/** Whether \a T is an AffineMatrix. */
template <typename T>
inline constexpr bool isAffineMatrix = false;

/** An AffineMatrix is one. */
template <typename Matrix>
inline constexpr bool isAffineMatrix<AffineMatrix<Matrix>> = true;

/** Whether one of \a NamedArguments is an affine() that a model without a function takes as its map: of
 * constant items, or of a matrix.
 */
template <typename... NamedArguments>
inline constexpr bool hasAffineMap =
    hasAffineConstants<NamedArguments...> || (isAffineMatrix<std::remove_cvref_t<NamedArguments>> || ... || false);

/** \returns the named arguments among \a namedArguments other than affine(), as a tuple of copies */
template <typename... NamedArguments>
[[nodiscard]] auto
othersThanAffine(NamedArguments const &... namedArguments)
{
    return std::tuple_cat([&]() {
        if constexpr (isAffineConstants<NamedArguments> || isAffineMatrix<NamedArguments>)
        {
            return std::tuple<>{};
        }
        else
        {
            return std::tuple<NamedArguments>{namedArguments};
        }
    }()...);
}

/** \returns the affine() that is a model's map among \a namedArguments */
template <typename... NamedArguments>
[[nodiscard]] auto const &
affineMapAmong(NamedArguments const &... namedArguments)
{
    auto const all = std::tie(namedArguments...);
    constexpr std::size_t I = [] {
        constexpr bool found[] = {(isAffineConstants<NamedArguments> || isAffineMatrix<NamedArguments>)...};
        std::size_t i = 0;
        while (!found[i])
        {
            ++i;
        }
        return i;
    }();
    return std::get<I>(all);
}

/** \returns \a make called with the function and the named arguments of the model without a function whose
 * map is the affine() \a affine, the constant items on one input each and an offset: the
 * ConstantAffineFunction of no function, reads() of the constant names, and affine() of them, with
 * \a others, the model's other named arguments, after them
 */
template <typename Make, typename AffineArgument, typename... Others>
[[nodiscard]] auto
modelOfAffineMap(Make const & make, AffineArgument const & affineArgument, std::tuple<Others...> const & others)
{
    static_assert(
        AffineArgument::NoPoints,
        "a model without a function has no coefficient to give at each point, so its affine() takes on<Name>(H), "
        "not path<Name>"
    );
    static_assert(
        AffineArgument::PlainConstants,
        "a model without a function whose affine() has an offset() takes on<Name>(H) of one input each; onEach() "
        "and a selection of repetitions take no offset() yet"
    );
    using Function = typename AffineArgument::template FunctionOf<NoAffineFunction, NoAffineFunction>;
    return [&]<typename... Names>(std::tuple<Names...> *) {
        return std::apply(
            [&](auto const &... other) {
                return make(
                    Function{NoAffineFunction{}, affineArgument.constants, affineArgument.offset},
                    Reads<ReadItem<TagPath<Names>, Names>...>{},
                    typename AffineArgument::AllNames{},
                    other...
                );
            },
            others
        );
    }(static_cast<typename AffineArgument::ConstantNames *>(nullptr));
}

/** Whether one of \a NamedArguments is affine() with shared() items. */
template <typename... NamedArguments>
inline constexpr bool hasAffineShared = (isAffineWithShared<std::remove_cvref_t<NamedArguments>> || ... || false);

/** \returns \a named as the tuple of the named arguments a model takes of it: an affine() with shared()
 * items as its affine() and its SharedJacobians, any other as it is
 */
template <typename Named>
[[nodiscard]] auto
splitShared(Named const & named)
{
    if constexpr (isAffineWithShared<Named>)
    {
        return std::tuple{named.affine, named.shared};
    }
    else
    {
        return std::tuple<Named>{named};
    }
}

/** \returns \a make called with \a function and \a namedArguments, an affine() with shared() items given
 * as its affine() and its SharedJacobians
 */
template <typename Make, typename F, typename... NamedArguments>
[[nodiscard]] auto
withSharedSplit(Make const & make, F && function, NamedArguments const &... namedArguments)
{
    return std::apply(
        [&](auto const &... split) {
            return make(std::forward<F>(function), split...);
        },
        std::tuple_cat(splitShared(namedArguments)...)
    );
}

}  // namespace internal

}  // namespace Emrys
