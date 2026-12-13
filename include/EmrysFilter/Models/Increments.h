#pragma once

/** \file
 * Process models whose function returns the increment of the blocks it writes (decisions.md
 * [increment-models]): returnsIncrement(), given to processModel(), wraps the function in
 * internal::IncrementFunction, or beside writesJacobians() or writesHessians() in
 * internal::IncrementJacobiansFunction, which moves each block written by plus() and carries a Jacobian the
 * function writes through it, so that every method reads the wrapped function as it reads one that returns the
 * new values. Read ProcessModel.h next.
 */

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include <unsupported/Eigen/AutoDiff>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Models/NamedArguments.h>
#include <EmrysFilter/Models/PointOutput.h>
#include <EmrysFilter/Models/TransformArgs.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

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
    auto error = DualDifference{};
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
 * as \a Out, which is then one block.
 */
template <typename In, typename Out, typename F>
void
forEachWrittenBlock(In const & inSpace, Out const & outSpace, F && f)
{
    if constexpr (std::is_same_v<In, Out>)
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
                    // processModel() checked that each block written is read (internal::withIncrement()).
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

/** A process model's function given returnsIncrement() (decisions.md [increment-models]): \a F returns the
 * increment \f$ \delta \f$ of the blocks it writes, a vector in the differences of its output space, and this
 * returns their new values, each block read moved by plus(), \f$ x \boxplus \delta \f$. It is generic in the
 * scalar as \a F is, so that a method that differentiates it differentiates plus() too. Its calls take no
 * explicit template argument (\c NoScalar is empty), so that WithScalar, which gives a function x's scalar
 * where it takes one, calls it as it is.
 *
 * \tparam F  the function
 */
template <typename F>
class IncrementFunction
{
public:

    /// a function that returns the increment of the blocks it writes
    static constexpr bool ReturnsIncrement = true;

    /** \a function wrapped, moved in or copied once (decisions.md [moved-models]). */
    template <typename G>
        requires(!std::is_same_v<std::remove_cvref_t<G>, IncrementFunction> && std::constructible_from<F, G>)
    explicit IncrementFunction(G && function)
        : m_function{std::forward<G>(function)}
    {}

    /** \returns the function wrapped */
    [[nodiscard]] F const &
    function() const
    {
        return m_function;
    }

    /** \returns the values of the blocks written at \a x, a vector in the input space \a inSpace, each moved by
     * the increment the function returns over \a rest, the step: a vector in the output space \a outSpace
     */
    template <typename... NoScalar, typename In, typename Out, typename X, typename... Rest>
        requires(sizeof...(NoScalar) == 0 && MatrixExpression<X> && functionForm<F, In, Out, X, Rest && ...> != 0)
    [[nodiscard]] auto
    operator()(In const & inSpace, Out const & outSpace, X const & x, Rest &&... rest) const
    {
        auto const increment = vectorReturned(callForm(m_function, inSpace, outSpace, x, std::forward<Rest>(rest)...));
        checkIncrement(outSpace, increment);
        auto const current = writtenValues(inSpace, outSpace, x);
        return Emrys::plus(outSpace, current, increment);
    }

private:

    F m_function;  ///< the function wrapped
};

/** A process model's function given returnsIncrement() and writesJacobians(), or writesHessians() (decisions.md
 * [increment-models], [returned-jacobians]): \a F takes its output last, a PointOutput over the differences of
 * its output space, and writes into it the increment \f$ \delta \f$ of the blocks it writes and, where the
 * method wants them, the increment's Jacobians; this returns the blocks' new values, \f$ x \boxplus \delta \f$,
 * and the Jacobian of those values, \f$ A E + B J_\delta \f$, with \f$ E \f$ the columns of the blocks read
 * and written, and \f$ A \f$ and \f$ B \f$ each block's Jacobians of plus() (blockIncrementJacobians()), the
 * identity for a linear block, so that a model of linear blocks pays nothing for them.
 *
 * \tparam F         the function
 * \tparam Hessians  whether it is given writesHessians(), which it may only on linear blocks
 */
template <typename F, bool Hessians = false>
class IncrementJacobiansFunction
{
    static_assert(!takesBatches<F>);

public:

    /// a function that returns the increment of the blocks it writes
    static constexpr bool ReturnsIncrement = true;

    /// a function marked to write its Jacobians
    static constexpr bool WritesPointJacobians = true;

    /// a function marked to write its Hessians too, writesHessians()
    static constexpr bool WritesPointHessians = Hessians;

    /** \a function wrapped, moved in or copied once (decisions.md [moved-models]). */
    template <typename G>
        requires(!std::is_same_v<std::remove_cvref_t<G>, IncrementJacobiansFunction> && std::constructible_from<F, G>)
    explicit IncrementJacobiansFunction(G && function)
        : m_function{std::forward<G>(function)}
    {}

    /** \returns the function wrapped */
    [[nodiscard]] F const &
    function() const
    {
        return m_function;
    }

    /** \returns the values of the blocks written at \a x, a vector in the input space \a inSpace, in the output
     * space \a outSpace, with their Jacobian over the input's differences; \a rest is the step
     */
    template <typename... NoScalar, typename In, typename Out, typename X, typename... Rest>
        requires(sizeof...(NoScalar) == 0 && MatrixExpression<X>)
    [[nodiscard]] auto
    operator()(In const & inSpace, Out const & outSpace, X const & x, Rest &&... rest) const
    {
        auto every = std::array<bool, std::tuple_size_v<InputBlocks<In>>>{};
        every.fill(true);
        return withWanted(every, inSpace, outSpace, x, std::forward<Rest>(rest)...);
    }

    /** \returns the values of the blocks written at \a x with the Jacobian of the blocks \a wanted says, zero in
     * the columns of the others: what a method that reads some blocks' columns alone asks for
     */
    template <typename Wanted, typename In, typename Out, typename X, typename... Rest>
    [[nodiscard]] auto
    withWanted(Wanted const & wanted, In const & inSpace, Out const & outSpace, X const & x, Rest &&... rest) const
    {
        using T = typename X::Scalar;
        using Output = PointOutput<In, DifferenceSpace<Out>, T, Hessians>;
        typename Output::Result written;
        auto output = Output{inSpace, differenceSpace(outSpace), wanted, written};
        callForm(m_function, inSpace, outSpace, x, std::forward<Rest>(rest)..., output);
        checkIncrement(outSpace, written.value);
        auto const current = writtenValues(inSpace, outSpace, x);
        using Result = typename PointOutput<In, Out, T, Hessians>::Result;
        auto result = Result{Emrys::plus(outSpace, current, written.value), {}};
        bool any = false;
        for (bool const w : wanted)
        {
            any = any || w;
        }
        if (any)
        {
            result.jacobian = std::move(written.jacobian);
            chain(inSpace, outSpace, current, written.value, result.value, result.jacobian);
        }
        return result;
    }

    /** \returns the values of the blocks written at \a x alone, with no Jacobian wanted */
    template <typename In, typename Out, typename X, typename... Rest>
    [[nodiscard]] auto
    valueAt(In const & inSpace, Out const & outSpace, X const & x, Rest &&... rest) const
    {
        using T = typename X::Scalar;
        using Output = PointOutput<In, DifferenceSpace<Out>, T, Hessians>;
        typename Output::Result written;
        auto output = Output{inSpace, differenceSpace(outSpace), Output::every(false), written};
        callForm(m_function, inSpace, outSpace, x, std::forward<Rest>(rest)..., output);
        checkIncrement(outSpace, written.value);
        auto const current = writtenValues(inSpace, outSpace, x);
        typename Moments<Out, T>::VectorType value = Emrys::plus(outSpace, current, written.value);
        return value;
    }

    /** \returns the values of the blocks written at \a x with their Jacobian over the whole input and their
     * Hessians, as hessians() and methods::secondOrder() ask a function given writesHessians() for them: the
     * increment's, since on linear blocks \f$ x + \delta \f$ adds no curvature; \a rest is the step
     */
    template <typename In, typename Out, typename X, typename... Rest>
    [[nodiscard]] auto
    withHessians(In const & inSpace, Out const & outSpace, X const & x, Rest &&... rest) const
        requires Hessians
    {
        static_assert(
            isLinear<Out>,
            "a function given returnsIncrement() and writesHessians() writes only blocks whose values and "
            "differences are plain vectors (isLinear), where x + d adds no curvature; give writesJacobians() for "
            "another block, and its Hessians are then taken by differences"
        );
        using T = typename X::Scalar;
        using Output = PointOutput<In, DifferenceSpace<Out>, T, true>;
        typename Output::Result written;
        auto hessians = typename Output::HessiansType{};
        auto output = Output{inSpace, differenceSpace(outSpace), written, hessians};
        callForm(m_function, inSpace, outSpace, x, std::forward<Rest>(rest)..., output);
        checkIncrement(outSpace, written.value);
        auto const current = writtenValues(inSpace, outSpace, x);
        using Point = PointOutput<In, Out, T, true>;
        auto result =
            WithHessians<typename Point::ValueType, typename Point::JacobianType, typename Point::HessiansType>{};
        result.value = Emrys::plus(outSpace, current, written.value);
        result.jacobian = std::move(written.jacobian);
        chain(inSpace, outSpace, current, written.value, result.value, result.jacobian);
        result.hessians = std::move(hessians);
        return result;
    }

private:

    /** Turns \a jacobian, the increment's Jacobian over the differences of \a inSpace, into that of the values
     * of the blocks written, \a moved, the values \a current moved by \a increment, all in \a outSpace:
     * \f$ A E + B J_\delta \f$, each block's rows multiplied by its \f$ B \f$ and its own columns added its
     * \f$ A \f$, the identity on a linear block.
     */
    template <typename In, typename Out, typename Current, typename Increment, typename Moved, typename J>
    static void
    chain(
        In const & inSpace,
        Out const & outSpace,
        Current const & current,
        Increment const & increment,
        Moved const & moved,
        J & jacobian
    )
    {
        using T = typename J::Scalar;
        forEachWrittenBlock(
            inSpace,
            outSpace,
            [&](auto const * name, BlockRows const & values, BlockRows const & rows, BlockRows const & columns) {
                using Name = std::remove_cvref_t<decltype(*name)>;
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
                jacobian.block(rows.start, columns.start, rows.size, columns.size).diagonal().array() += T(1);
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
                        auto a = MatrixOf<T, K, K, KMax, KMax>{};
                        auto b = MatrixOf<T, K, K, KMax, KMax>{};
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
                        // The rows of this block: B times the increment's, then A in its own columns. The
                        // identity added above is taken off first, so that B does not multiply it.
                        auto own = jacobian.block(row, columns.start + differenceOffset, k, k);
                        own.diagonal().array() -= T(1);
                        auto strip = jacobian.middleRows(row, k);
                        strip = (b * strip).eval();
                        own += a;
                    }
                );
            }
        );
    }

    F m_function;  ///< the function wrapped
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

/** \returns \a make called with \a function wrapped as returnsIncrement() among \a namedArguments says, an
 * IncrementFunction, or beside writesJacobians() or writesHessians() an IncrementJacobiansFunction, and the
 * other named arguments, these left out (decisions.md [increment-models], [argument-wrappers]). Checks that the
 * model reads each block it writes, as its increment moves the value read, and that it is not batched().
 */
template <typename Make, typename F, typename... NamedArguments>
[[nodiscard]] auto
withIncrement(Make const & make, F && function, NamedArguments &&... namedArguments)
{
    using Set = NamedArgumentSet<std::remove_cvref_t<NamedArguments>...>;
    static_assert(
        !Set::template has<NamedArgumentKind::batched>,
        "a function given returnsIncrement() takes no batched(), which is not built for an increment yet; give "
        "batched() to a function that returns the new values"
    );
    if constexpr (Set::template has<NamedArgumentKind::writes>)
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
    using Jacobians = typename Set::template Type<NamedArgumentKind::writesJacobians>;
    auto made = [&] {
        if constexpr (std::is_same_v<Jacobians, WritesHessians>)
        {
            return IncrementJacobiansFunction<std::remove_cvref_t<F>, true>{std::forward<F>(function)};
        }
        else if constexpr (std::is_same_v<Jacobians, WritesJacobians>)
        {
            return IncrementJacobiansFunction<std::remove_cvref_t<F>, false>{std::forward<F>(function)};
        }
        else
        {
            return IncrementFunction<std::remove_cvref_t<F>>{std::forward<F>(function)};
        }
    }();
    auto others = std::tuple_cat([&] {
        if constexpr (isReturnsIncrement<NamedArguments>
                      || namedArgumentKind<std::remove_cvref_t<NamedArguments>> == NamedArgumentKind::writesJacobians)
        {
            return std::tuple<>{};
        }
        else
        {
            return std::tuple<std::remove_cvref_t<NamedArguments>>{std::forward<NamedArguments>(namedArguments)};
        }
    }()...);
    return std::apply(
        [&](auto &&... other) {
            return make(std::move(made), std::forward<decltype(other)>(other)...);
        },
        std::move(others)
    );
}

}  // namespace internal

}  // namespace Emrys
