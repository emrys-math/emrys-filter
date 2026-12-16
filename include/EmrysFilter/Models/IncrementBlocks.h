#pragma once

/** \file
 * The blocks a process model's function given returnsIncrement() writes (decisions.md [increment-models]), and
 * plus()'s Jacobians in them: what moves each written block by its increment and carries the increment's
 * Jacobian through plus(), for a function at one point (Increments.h) and a batched one (Batched.h). Read
 * Increments.h next.
 */

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include <unsupported/Eigen/AutoDiff>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

/** The position of \a Name among the blocks of the tuple type \a Blocks, or its size if it is not one. */
template <typename Name, typename Blocks>
inline constexpr std::size_t blockPosition = 0;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Name, typename... Blocks>
inline constexpr std::size_t blockPosition<Name, std::tuple<Blocks...>> = [] {
    constexpr std::array<bool, sizeof...(Blocks) + 1> same{std::is_same_v<Name, Blocks>..., true};
    std::size_t k = 0;
    while (!same[k])
    {
        ++k;
    }
    return k;
}();

/// \endcond

/** Writes through \a a the Jacobian of \f$ x \boxplus d \f$ in \a x and through \a b its Jacobian in \a d, for
 * \a block, a space that is not linear, at the value \a x and the increment \a d, with \a moved its
 * \f$ x \boxplus d \f$, both over the block's differences: \f[ A = \frac{\partial}{\partial \epsilon} \Big[
 * \big((x \boxplus \epsilon) \boxplus d\big) \boxminus (x \boxplus d) \Big]_{\epsilon = 0}, \qquad B =
 * \frac{\partial}{\partial \eta} \Big[ \big(x \boxplus (d + \eta)\big) \boxminus (x \boxplus d) \Big]_{\eta = 0}.
 * \f] \f$ B \f$ is the reset Jacobian (blockResetJacobian(), decisions.md [covariance-reset]), in closed form
 * where the block gives one, and \f$ A \f$ is taken by forward-mode automatic differentiation of the block's
 * plus() and minus(). For a unit quaternion, \f$ A \f$ is the rotation matrix of \f$ \mathrm{Exp}(d)^{-1} \f$, and
 * \f$ B \f$ the right Jacobian \f$ J_r(d) \f$ that resetJacobian() gives in closed form.
 */
template <typename Block, typename X, typename D, typename Moved, typename A, typename B>
void
blockIncrementJacobians(
    Block const & block,
    Eigen::MatrixBase<X> const & x,
    Eigen::MatrixBase<D> const & d,
    Eigen::MatrixBase<Moved> const & moved,
    Eigen::MatrixBase<A> const & a,
    Eigen::MatrixBase<B> const & b
)
{
    blockResetJacobian(block, x, d, moved, b);
    using Scalar = typename A::Scalar;
    constexpr int K = valueDimensionAtCompileTime<DifferenceSpace<Block>>;
    constexpr int KMax = maxValueDimensionAtCompileTime<DifferenceSpace<Block>>;
    constexpr int V = valueDimensionAtCompileTime<Block>;
    constexpr int VMax = maxValueDimensionAtCompileTime<Block>;
    using Dual = Eigen::AutoDiffScalar<Eigen::Matrix<Scalar, K, 1, Eigen::ColMajor, KMax, 1>>;
    using DualValue = Eigen::Matrix<Dual, V, 1, Eigen::ColMajor, VMax, 1>;
    using DualDifference = Eigen::Matrix<Dual, K, 1, Eigen::ColMajor, KMax, 1>;
    Eigen::Index const k = differenceDimension(block);
    auto error = internal::uninitialized<DualDifference>();
    error.resize(k);
    for (Eigen::Index i = 0; i < k; ++i)
    {
        error(i) = Dual{Scalar(0), int(k), int(i)};
    }
    DualValue const start = x.template cast<Dual>();
    DualValue perturbed = DualValue::Zero(start.size());
    plusInto(block, start, error, perturbed);
    DualDifference const increment = d.template cast<Dual>();
    DualValue stepped = DualValue::Zero(start.size());
    plusInto(block, perturbed, increment, stepped);
    DualValue const end = moved.template cast<Dual>();
    minusInto(block, stepped, end, error);
    auto & o = writable(a);
    for (Eigen::Index r = 0; r < k; ++r)
    {
        // As in blockResetJacobian(): a coordinate that did not depend on the error would have empty derivatives.
        EMRYS_FILTER_ASSERT(
            error(r).derivatives().size() == k && "each coordinate of the difference must depend on the value"
        );
        o.row(r) = error(r).derivatives().transpose();
    }
}

/** Calls \a f(block, valueOffset, differenceOffset) for each block of \a space that is not linear, in order, with
 * the offsets of its first value and difference coordinates: each such block of a Composite, each repetition of
 * a Repeated block, and a space that is neither as a whole. A linear block, whose plus() is addition, is passed
 * over at compile time.
 */
template <typename S, typename F>
void
forEachNonlinearBlock(S const & space, F && f, Eigen::Index valueOffset = 0, Eigen::Index differenceOffset = 0)
{
    if constexpr (isLinear<S>)
    {}
    else if constexpr (IsComposite<S>)
    {
        // A Composite's plus() is its blocks' (Composite.h), so its blocks are visited one by one.
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ((forEachNonlinearBlock(space.template block<I>(), f, valueOffset, differenceOffset),
              valueOffset += valueDimension(space.template block<I>()),
              differenceOffset += differenceDimension(space.template block<I>())),
             ...);
        }(std::make_index_sequence<std::tuple_size_v<CompositeBlocks<S>>>{});
    }
    else if constexpr (IsRepeated<S>)
    {
        auto const & block = space.block();
        Eigen::Index const values = valueDimension(block);
        Eigen::Index const differences = differenceDimension(block);
        for (Eigen::Index k = 0; k < space.count(); ++k)
        {
            forEachNonlinearBlock(block, f, valueOffset + k * values, differenceOffset + k * differences);
        }
    }
    else
    {
        f(space, valueOffset, differenceOffset);
    }
}

/** Calls \a f(name, values, rows, columns) for each block a function given returnsIncrement() writes, with
 * \a values and \a rows its value and difference rows in the output space \a outSpace and \a columns its
 * difference columns in the input space \a inSpace, where the function reads the same block under the same name:
 * \a name a null pointer to the name's type. A whole-state model's input and output are one space, \a In the same
 * as \a Out, which is one block where it is not a Composite; a Composite's blocks are each one, as a batched
 * function's output holds their Jacobians (BatchedOutput), also where reads() and writes() name the same blocks.
 */
template <typename In, typename Out, typename F>
void
forEachWrittenBlock(In const & inSpace, Out const & outSpace, F && f)
{
    if constexpr (std::is_same_v<In, Out> && !IsComposite<Out>)
    {
        f(static_cast<Out const *>(nullptr),
          BlockRows{0, valueDimension(outSpace)},
          BlockRows{0, differenceDimension(outSpace)},
          BlockRows{0, differenceDimension(inSpace)});
    }
    else
    {
        static_assert(IsComposite<Out> && IsComposite<In>);
        using Blocks = CompositeBlocks<Out>;
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (
                [&] {
                    using Name = std::tuple_element_t<I, Blocks>;
                    // processModel() checked that each block written is read (internal::withFunctionCall()).
                    static_assert(blockPosition<Name, CompositeBlocks<In>> < std::tuple_size_v<CompositeBlocks<In>>);
                    f(static_cast<Name const *>(nullptr),
                      blockRows<Name>(outSpace),
                      differenceBlockRows<Name>(outSpace),
                      differenceBlockRows<Name>(inSpace));
                }(),
                ...
            );
        }(std::make_index_sequence<std::tuple_size_v<Blocks>>{});
    }
}

/** \returns the values of the blocks a function given returnsIncrement() writes, a vector in its output space
 * \a outSpace in the scalar of \a x, read from \a x, a vector in its input space \a inSpace, under the same names
 */
template <typename In, typename Out, typename X>
[[nodiscard]] ValueVector<Out, typename X::Scalar>
writtenValues(In const & inSpace, Out const & outSpace, X const & x)
{
    if constexpr (std::is_same_v<In, Out>)
    {
        return x;
    }
    else
    {
        auto current = zeros<typename X::Scalar>(outSpace);
        using Blocks = CompositeBlocks<Out>;
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (
                [&] {
                    using Name = std::tuple_element_t<I, Blocks>;
                    EMRYS_FILTER_ASSERT(
                        blockRows<Name>(inSpace).size == blockRows<Name>(outSpace).size
                        && "a model given returnsIncrement() reads each block it writes, the same repetitions of it"
                    );
                    block<Name>(outSpace, current) = block<Name>(inSpace, x);
                }(),
                ...
            );
        }(std::make_index_sequence<std::tuple_size_v<Blocks>>{});
        return current;
    }
}

/** Checks at compile time where both are fixed, and otherwise when it runs, that \a increment, what a function
 * given returnsIncrement() returns, has a row per difference coordinate of its output space \a outSpace.
 */
template <typename Out, typename Increment>
void
checkIncrement([[maybe_unused]] Out const & outSpace, [[maybe_unused]] Increment const & increment)
{
    constexpr bool Fits = [] {
        if constexpr (MatrixExpression<Increment>)
        {
            constexpr int Rows = valueDimensionAtCompileTime<DifferenceSpace<Out>>;
            return (Increment::RowsAtCompileTime == Eigen::Dynamic || Rows == Eigen::Dynamic
                    || Increment::RowsAtCompileTime == Rows)
                && Increment::ColsAtCompileTime == 1;
        }
        else
        {
            return false;
        }
    }();
    static_assert(
        Fits,
        "a function given returnsIncrement() returns a vector in the differences of its output space, one row per "
        "difference coordinate of the blocks it writes; fill it from zeroDifferences<T>(outSpace)"
    );
    if constexpr (Fits)
    {
        EMRYS_FILTER_ASSERT(
            increment.rows() == differenceDimension(outSpace)
            && "a function given returnsIncrement() returns a vector in the differences of its output space"
        );
    }
}

/** Turns \a jacobian, the increment's Jacobian, into that of the values of the blocks written, \a moved, the
 * values \a current moved by \a increment, all in \a outSpace: \f$ A E + B J_\delta \f$, each block's rows
 * multiplied by its \f$ B \f$ and its own columns added its \f$ A \f$, the identity on a linear block
 * (blockIncrementJacobians()). The columns of \a jacobian are the differences of the input space \a inSpace, or
 * some of its blocks' side by side, as a batched function's output holds them: \a columnOf(name, columns) gives
 * the column of \a jacobian at which the block read under the name \a name starts, with \a columns the block's
 * difference columns in \a inSpace and \a name a null pointer to the name's type, or -1 where \a jacobian holds
 * none of the block's columns, which then take no \f$ A \f$.
 */
template <
    typename In,
    typename Out,
    typename Current,
    typename Increment,
    typename Moved,
    typename J,
    typename ColumnOf>
void
chainIncrement(
    In const & inSpace,
    Out const & outSpace,
    Current const & current,
    Increment const & increment,
    Moved const & moved,
    J && jacobian,
    ColumnOf const & columnOf
)
{
    using T = typename std::remove_cvref_t<J>::Scalar;
    forEachWrittenBlock(
        inSpace,
        outSpace,
        [&](auto const * name, BlockRows const & values, BlockRows const & rows, BlockRows const & columns) {
            using Name = std::remove_cvref_t<decltype(*name)>;
            Eigen::Index const column = columnOf(name, columns);
            // The block of the output space whose increment this is: the whole space, or the block Name.
            auto const & space = [&]() -> auto const & {
                if constexpr (std::is_same_v<Name, Out>)
                {
                    return outSpace;
                }
                else
                {
                    return outSpace.template block<blockPosition<Name, CompositeBlocks<Out>>>();
                }
            }();
            if (column >= 0)
            {
                jacobian.block(rows.start, column, rows.size, columns.size).diagonal().array() += T(1);
            }
            forEachNonlinearBlock(
                space,
                [&](auto const & block, Eigen::Index valueOffset, Eigen::Index differenceOffset) {
                    using Block = std::remove_cvref_t<decltype(block)>;
                    constexpr int K = valueDimensionAtCompileTime<DifferenceSpace<Block>>;
                    constexpr int KMax = maxValueDimensionAtCompileTime<DifferenceSpace<Block>>;
                    constexpr int V = valueDimensionAtCompileTime<Block>;
                    Eigen::Index const v = valueDimension(block);
                    Eigen::Index const k = differenceDimension(block);
                    Eigen::Index const row = rows.start + differenceOffset;
                    Eigen::Index const value = values.start + valueOffset;
                    auto a = internal::uninitialized<MatrixOf<T, K, K, KMax, KMax>>();
                    auto b = internal::uninitialized<MatrixOf<T, K, K, KMax, KMax>>();
                    a.resize(k, k);
                    b.resize(k, k);
                    blockIncrementJacobians(
                        block,
                        middleRowsOf<V>(current, value, v),
                        middleRowsOf<K>(increment, row, k),
                        middleRowsOf<V>(moved, value, v),
                        a,
                        b
                    );
                    // The rows of this block: B times the increment's, then A in its own columns. The identity
                    // added above is taken off first, so that B does not multiply it.
                    if (column >= 0)
                    {
                        jacobian.block(row, column + differenceOffset, k, k).diagonal().array() -= T(1);
                    }
                    auto strip = jacobian.middleRows(row, k);
                    strip = (b * strip).eval();
                    if (column >= 0)
                    {
                        jacobian.block(row, column + differenceOffset, k, k) += a;
                    }
                }
            );
        }
    );
}

}  // namespace internal

}  // namespace Emrys
