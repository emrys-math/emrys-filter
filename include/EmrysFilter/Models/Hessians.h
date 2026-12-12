#pragma once

/** \file
 * The second-order expansion of a function at its inputs' means (decisions.md [splitting-hooks]):
 * hessians(), over the inputs transform() takes, with its value, its Jacobian, and its Hessians in the
 * joint input's differences, from the Hessians the function writes (writesHessians()), from
 * forward-over-forward automatic differentiation, or, when asked for by name, from differences of its
 * values: central finite differences (finiteDifferences()) or differences at the sigma points
 * (sigmaPointDifferences()). The expansion itself, which a split by nonlinearity (NonlinearSplit.h) and
 * methods::secondOrder() read too, is in Expansion.h.
 */

#include <cstddef>
#include <tuple>
#include <utility>
#include <variant>

#include <EmrysFilter/Models/Expansion.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Models/NamedArguments.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Models/TransformArgs.h>

namespace Emrys
{

namespace internal
{

/** \returns hessians() of the measurement model \a model at \a inputs, from \a source: the
 * FiniteDifferences or SigmaPointDifferences given, or, given std::monostate, the Hessians the
 * model's function writes, else automatic differentiation forward over forward
 */
template <typename Source, typename Model, typename... Inputs>
[[nodiscard]] auto
hessiansOfModel(Source const & source, Model const & model, Inputs const &... inputs)
{
    static_assert(
        Model::HasFunction,
        "a model known by its likelihood alone has no function for hessians() to differentiate"
    );
    static_assert(
        !((isCrossMarked<Inputs> || isLinearizedInput<Inputs> || isLinearizedAbout<Inputs>) || ...),
        "hessians() takes its inputs unmarked: it expands the function at their means, with no cross-covariance, "
        "second differences, or reference to keep"
    );
    using G = ModelTransform<Model, Inputs...>;
    if constexpr (!Model::HasFunction
                  || ((isCrossMarked<Inputs> || isLinearizedInput<Inputs> || isLinearizedAbout<Inputs>) || ...))
    {
        return;
    }
    else if constexpr (inputsMatch<G>())
    {
        auto const g = G{model, inputs...};
        using Problem = Transform<G const, typename G::Out, Inputs...>;
        auto const problem = Problem{g, g.out(), inputs...};
        static_assert(
            expandsBy<Source, Problem>,
            "hessians() differentiates f twice automatically, so f must take its uncertain inputs as const auto& "
            "and build its result with their scalar, []<typename T>(auto const & x); or write its Hessians, "
            "given writesHessians(); or be differenced, hessians(sigmaPointDifferences(), f, ...) or "
            "hessians(finiteDifferences(), f, ...)"
        );
        if constexpr (expandsBy<Source, Problem>)
        {
            return expandAt(source, problem);
        }
    }
}

/** \returns hessiansOfModel() of \a f with \a args, its named arguments then its inputs, as transform()
 * takes them, from \a source
 */
template <typename Source, typename F, typename... Args>
[[nodiscard]] auto
hessiansOfFunction(Source const & source, F const & f, Args const &... args)
{
    static_assert(
        !namedArgumentAfterInput<Args...>,
        "hessians() takes its named arguments before its inputs: hessians(f, reads(...), inputs...)"
    );
    if constexpr (!namedArgumentAfterInput<Args...>)
    {
        constexpr std::size_t NamedArguments = leadingNamedArguments<Args...>;
        auto const all = std::tuple<Args const &...>{args...};
        return [&]<std::size_t... P, std::size_t... I>(std::index_sequence<P...>, std::index_sequence<I...>) {
            auto const model = measurementModel(f, std::get<P>(all)...);
            return hessiansOfModel(source, model, std::get<NamedArguments + I>(all)...);
        }(std::make_index_sequence<NamedArguments>{}, std::make_index_sequence<sizeof...(Args) - NamedArguments>{});
    }
}

}  // namespace internal

/** \ingroup Transforms
 * \returns the SecondOrderExpansion of \a f at the means of its inputs, with \a args its named
 * arguments followed by its inputs as transform() takes them: the value, the Jacobian, and a Hessian
 * per output difference coordinate, each in the joint differences of the uncertain inputs in the
 * order given (decisions.md [splitting-hooks]).
 *
 * The Hessians come from \a f itself where its model is given writesHessians(), and otherwise from
 * automatic differentiation forward over forward, with Eigen's \c AutoDiffScalar nested, for which
 * \a f must be generic in its scalar, as methods::linearized() needs. A function that is neither is
 * refused at compile time, with a message naming the third source, hessians(finiteDifferences(), f, ...),
 * which is never chosen in their place. A sure input is held fixed, and the model's additive noise,
 * which adds no curvature, is not part of the expansion. The inputs take no mark.
 *
 * \code
 * auto const expansion = Emrys::hessians(rangeBearing, Emrys::outputSpace(RangeBearing{}), state);
 * // expansion.hessian(0): the range's Hessian over the state's differences
 * \endcode
 *
 * \sa transform(), finiteDifferences(), writesHessians()
 */
template <typename F, typename... Args>
    requires(
        !MeasurementModel<F> && !internal::isModel<F> && !internal::NamedArgument<F> && !internal::isDifferenceSource<F>
    )
[[nodiscard]] auto
hessians(F const & f, Args const &... args)
{
    return internal::hessiansOfFunction(std::monostate{}, f, args...);
}

/** \ingroup Transforms
 * \returns the SecondOrderExpansion of the measurement model \a model's function at the means of
 * \a inputs (see hessians(f, args...)), without its additive noise
 */
template <typename Model, typename... Inputs>
    requires(MeasurementModel<Model> || internal::isModel<Model>)
[[nodiscard]] auto
hessians(Model const & model, Inputs const &... inputs)
{
    static_assert(
        MeasurementModel<Model>,
        "hessians() expands a measurement model or a function; a process model's step is propagate()'s"
    );
    static_assert(
        internal::leadingNamedArguments<Inputs...> == 0,
        "hessians() of a model takes the model's own named arguments, so give the inputs alone after it"
    );
    if constexpr (MeasurementModel<Model> && internal::leadingNamedArguments<Inputs...> == 0)
    {
        return internal::hessiansOfModel(std::monostate{}, model, inputs...);
    }
}

/** \ingroup Transforms
 * \returns hessians(f, args...) with the Jacobian and Hessians from differences of \a f's values, which
 * takes any \a f: central finite differences along each coordinate, \a source being finiteDifferences(),
 * or differences along the root of the inputs' covariance, \a source being sigmaPointDifferences()
 */
template <typename Source, typename F, typename... Args>
    requires(
        internal::isDifferenceSource<Source> && !MeasurementModel<F> && !internal::isModel<F>
        && !internal::NamedArgument<F>
    )
[[nodiscard]] auto
hessians(Source const & source, F const & f, Args const &... args)
{
    return internal::hessiansOfFunction(source, f, args...);
}

/** \ingroup Transforms
 * \returns hessians(model, inputs...) from differences of the function's values, \a source being
 * finiteDifferences() or sigmaPointDifferences()
 */
template <typename Source, typename Model, typename... Inputs>
    requires(internal::isDifferenceSource<Source> && (MeasurementModel<Model> || internal::isModel<Model>))
[[nodiscard]] auto
hessians(Source const & source, Model const & model, Inputs const &... inputs)
{
    static_assert(
        MeasurementModel<Model>,
        "hessians() expands a measurement model or a function; a process model's step is propagate()'s"
    );
    if constexpr (MeasurementModel<Model>)
    {
        return internal::hessiansOfModel(source, model, inputs...);
    }
}

}  // namespace Emrys
