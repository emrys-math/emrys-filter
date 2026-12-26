#pragma once

/** \file
 * Process models whose function returns the increment of the blocks it writes (decisions.md
 * [increment-models]): for returnsIncrement() given to processModel(), withFunctionCall() holds the function in
 * internal::IncrementFunction, or beside writesJacobians() or writesHessians() in
 * internal::IncrementJacobiansFunction, which moves each block written by plus() and carries a Jacobian the
 * function writes through it, so that every method reads the function as it reads one that returns the new
 * values; beside batched(), in an internal::BatchedFunction that does the same for each column (Batched.h).
 * Read ProcessModel.h next.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <tuple>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/IncrementBlocks.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Models/PointOutput.h>
#include <EmrysFilter/Models/TransformArgs.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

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
        bool const any = std::ranges::any_of(wanted, std::identity{});
        if (any)
        {
            result.jacobian = std::move(written.jacobian);
            chainIncrement(inSpace, outSpace, current, written.value, result.value, result.jacobian, everyColumn);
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
        auto hessians = internal::uninitialized<typename Output::HessiansType>();
        auto output = Output{inSpace, differenceSpace(outSpace), written, hessians};
        callForm(m_function, inSpace, outSpace, x, std::forward<Rest>(rest)..., output);
        checkIncrement(outSpace, written.value);
        auto const current = writtenValues(inSpace, outSpace, x);
        using Point = PointOutput<In, Out, T, true>;
        auto result =
            WithHessians<typename Point::ValueType, typename Point::JacobianType, typename Point::HessiansType>{};
        result.value = Emrys::plus(outSpace, current, written.value);
        result.jacobian = std::move(written.jacobian);
        chainIncrement(inSpace, outSpace, current, written.value, result.value, result.jacobian, everyColumn);
        result.hessians = std::move(hessians);
        return result;
    }

private:

    /** Where a Jacobian over the whole input holds the columns of a block read: at its own. */
    static constexpr auto everyColumn = [](auto const *, BlockRows const & columns) {
        return columns.start;
    };

    F m_function;  ///< the function wrapped
};

}  // namespace internal

}  // namespace Emrys
