#pragma once

/** \file
 * The second-order expansion of a function at its inputs' means (decisions.md [splitting-hooks]):
 * hessians(), over the inputs transform() takes, with its value, its Jacobian, and its Hessians in the
 * joint input's differences, from the Hessians the function writes (writesHessians()), from
 * forward-over-forward automatic differentiation, or, when asked for by name, from central finite
 * differences (finiteDifferences()). A hook for a split by nonlinearity, and what a second-order
 * filter reads.
 */

#include <cmath>
#include <cstddef>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include <unsupported/Eigen/AutoDiff>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Models/NamedArguments.h>
#include <EmrysFilter/Models/PointOutput.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Models/TransformArgs.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

/** \ingroup Transforms
 * \brief The second-order expansion of a function at its inputs' means, which hessians() returns
 * (decisions.md [splitting-hooks]): \f$ f(\mu \boxplus \delta) \boxminus f(\mu) \approx J \delta +
 * \tfrac12 [\delta^T H_k \delta]_k \f$, with \f$ \delta \f$ the joint input's differences, the
 * uncertain inputs' in the order given.
 *
 * \tparam OutputSpace  the output's space
 * \tparam Scalar_      the scalar type
 * \tparam N            the joint input's difference dimension, or Eigen::Dynamic
 * \tparam MaxN         a bound on it, or Eigen::Dynamic
 */
template <typename OutputSpace, typename Scalar_, int N, int MaxN>
class SecondOrderExpansion
{
public:

    using Scalar = Scalar_;  ///< the scalar type

    /// the output's difference dimension, or Eigen::Dynamic
    static constexpr int OutputDifferenceSize = valueDimensionAtCompileTime<DifferenceSpace<OutputSpace>>;

    /// a bound on OutputDifferenceSize, or Eigen::Dynamic
    static constexpr int OutputDifferenceMaxSize = maxValueDimensionAtCompileTime<DifferenceSpace<OutputSpace>>;

    /** An output value. */
    using OutputVector = typename GaussianParams<OutputSpace, Scalar_>::VectorType;

    /** \f$ J \f$: a row per output difference coordinate, a column per joint input difference coordinate. */
    using JacobianMatrix = internal::MatrixOf<Scalar_, OutputDifferenceSize, N, OutputDifferenceMaxSize, MaxN>;

    /** One Hessian \f$ H_k \f$, square over the joint input's differences. */
    using HessianMatrix = internal::MatrixOf<Scalar_, N, N, MaxN, MaxN>;

    /** The Hessians, a square block of rows per output difference coordinate, stacked in its order. */
    using HessiansMatrix = internal::MatrixOf<
        Scalar_,
        internal::sizeProduct<OutputDifferenceSize, N>,
        N,
        internal::sizeProduct<OutputDifferenceMaxSize, MaxN>,
        MaxN>;

    /** The expansion of value \a value in \a space, normalized there, with Jacobian \a jacobian and
     * the Hessians \a hessians, stacked; the Hessians are symmetrized.
     */
    SecondOrderExpansion(OutputSpace space, OutputVector value, JacobianMatrix jacobian, HessiansMatrix hessians)
        : m_space{std::move(space)}
        , m_value{std::move(value)}
        , m_jacobian{std::move(jacobian)}
        , m_hessians{std::move(hessians)}
    {
        Eigen::Index const n = m_jacobian.cols();
        EMRYS_FILTER_ASSERT(
            m_value.size() == valueDimension(m_space) && m_jacobian.rows() == differenceDimension(m_space)
            && m_hessians.rows() == m_jacobian.rows() * n && m_hessians.cols() == n
            && "the Hessians have a square block per output difference coordinate"
        );
        normalizeValues(m_space, m_value);
        for (Eigen::Index k = 0; k < m_jacobian.rows(); ++k)
        {
            auto block = m_hessians.middleRows(k * n, n);
            HessianMatrix const symmetric = (block + block.transpose()) / Scalar_(2);
            block = symmetric;
        }
    }

    /** \returns the output's space */
    [[nodiscard]] OutputSpace const &
    space() const
    {
        return m_space;
    }

    /** \returns \f$ f(\mu) \f$, the function at the inputs' means, normalized */
    [[nodiscard]] OutputVector const &
    value() const
    {
        return m_value;
    }

    /** \returns \f$ J \f$, the Jacobian in the joint input's differences */
    [[nodiscard]] JacobianMatrix const &
    jacobian() const
    {
        return m_jacobian;
    }

    /** \returns \f$ H_k \f$, the Hessian of output difference coordinate \a k, symmetric */
    [[nodiscard]] auto
    hessian(Eigen::Index k) const
    {
        Eigen::Index const n = m_jacobian.cols();
        EMRYS_FILTER_ASSERT(k >= 0 && k < m_jacobian.rows() && "k is an output difference coordinate");
        return m_hessians.middleRows(k * n, n);
    }

    /** \returns every \f$ H_k \f$, stacked in the order of \f$ k \f$ */
    [[nodiscard]] HessiansMatrix const &
    hessians() const
    {
        return m_hessians;
    }

private:

    EMRYS_FILTER_NO_UNIQUE_ADDRESS OutputSpace m_space;  ///< the output's space, sized
    OutputVector m_value;                                ///< \f$ f(\mu) \f$
    JacobianMatrix m_jacobian;                           ///< \f$ J \f$
    HessiansMatrix m_hessians;                           ///< the \f$ H_k \f$, stacked
};

/** \ingroup Transforms
 * \brief The source of hessians() that takes central finite differences of the function's values,
 * made by finiteDifferences() (decisions.md [splitting-hooks]).
 */
struct FiniteDifferences
{
    /// the step along each joint input difference coordinate in its standard deviations; 0 for
    /// \f$ \epsilon^{1/4} \f$ of the scalar's machine epsilon
    double relativeStep = 0;
};

/** \ingroup Transforms
 * \returns the source of hessians() that takes central finite differences of the function's values,
 * with the step along each joint input difference coordinate \a relativeStep times its standard
 * deviation, or, where \a relativeStep is 0, \f$ \epsilon^{1/4} \f$ times it, with \f$ \epsilon \f$ the
 * scalar's machine epsilon (decisions.md [splitting-hooks]). The second difference's truncation error
 * grows as the square of the step and its rounding error as \f$ \epsilon \f$ over that square, so
 * their sum is least for a step near \f$ \epsilon^{1/4} \f$ of the coordinate's scale, here its
 * standard deviation, which each uncertain input must have positive along every coordinate. It
 * costs \f$ 2 L^2 + 1 \f$ calls over \f$ L \f$ joint difference coordinates, and is used only when
 * named, never in place of a function that cannot be differentiated.
 */
[[nodiscard]] constexpr FiniteDifferences
finiteDifferences(double relativeStep = 0)
{
    return {relativeStep};
}

namespace internal
{

/** Whether \a T is the FiniteDifferences source. */
template <typename T>
inline constexpr bool isFiniteDifferences = std::is_same_v<std::remove_cvref_t<T>, FiniteDifferences>;

/** The SecondOrderExpansion hessians() returns for \a Problem. */
template <typename Problem>
using SecondOrderExpansionOf = SecondOrderExpansion<
    typename Problem::OutputSpaceType,
    typename Problem::Scalar,
    Problem::InputDifferenceSize,
    Problem::InputDifferenceMaxSize>;

/** The dual number hessians() differentiates the function of \a Problem with, forward over forward:
 * a dual whose derivatives are themselves DualOf, so that each is bounded as the input is.
 */
template <typename Problem>
using SecondDualOf = Eigen::AutoDiffScalar<
    Eigen::
        Matrix<DualOf<Problem>, Problem::InputDifferenceSize, 1, Eigen::ColMajor, Problem::InputDifferenceMaxSize, 1>>;

/** \returns the output difference \f$ y \boxminus \bar y \f$ at \a y, in the output space of \a problem,
 * or \f$ y - \bar y \f$ in a space without its own minus()
 */
template <typename Problem, typename Y, typename Mean>
[[nodiscard]] auto
outputDifference(Problem const & problem, Y const & y, Mean const & mean)
{
    using T = typename Y::Scalar;
    using Difference = typename Problem::template OutputDifferenceVector<T>;
    if constexpr (HasMinus<typename Problem::OutputSpaceType>)
    {
        return Difference{Emrys::minus(problem.outputSpace(), y, mean)};
    }
    else
    {
        return Difference{y - mean};
    }
}

/** hessians() from the Hessians the model's function writes, given writesHessians(), at the means. */
template <typename Problem, typename G>
[[nodiscard]] SecondOrderExpansionOf<Problem>
hessiansWritten(Problem const & problem, G const & g)
{
    using Result = SecondOrderExpansionOf<Problem>;
    using Scalar = typename Problem::Scalar;
    auto part = g.hessiansPart();
    auto written = problem.template call<Scalar>(part, problem.mean());
    return Result{
        problem.outputSpace(),
        typename Result::OutputVector{std::move(written.value)},
        typename Result::JacobianMatrix{std::move(written.jacobian)},
        typename Result::HessiansMatrix{std::move(written.hessians)}
    };
}

/** hessians() by forward-over-forward automatic differentiation of \a problem's function at the
 * means, in the joint difference \f$ \delta \f$ at \f$ \mu \boxplus \delta \f$, of its output as the
 * difference from its value at the means
 */
template <typename Problem>
[[nodiscard]] SecondOrderExpansionOf<Problem>
hessiansByAutoDiff(Problem const & problem)
{
    using Result = SecondOrderExpansionOf<Problem>;
    using Scalar = typename Problem::Scalar;
    using Inner = DualOf<Problem>;
    using Outer = SecondDualOf<Problem>;
    using InnerDerivatives = typename Inner::DerType;
    Eigen::Index const n = problem.inputDifferenceSize();
    Eigen::Index const m = problem.outputDifferenceSize();
    typename Problem::template InputVector<Scalar> const mu{problem.mean()};
    typename Problem::template InputDifferenceVector<Outer> delta;
    delta.resize(n);
    for (Eigen::Index i = 0; i < n; ++i)
    {
        delta(i).value() = Inner{Scalar(0), int(n), int(i)};
        delta(i).derivatives().resize(n);
        for (Eigen::Index j = 0; j < n; ++j)
        {
            delta(i).derivatives()(j) = Inner{Scalar(i == j ? 1 : 0), InnerDerivatives::Zero(n)};
        }
    }
    typename Problem::template InputVector<Outer> x;
    x.resize(mu.size());
    for (Eigen::Index i = 0; i < mu.size(); ++i)
    {
        x(i).value() = Inner{mu(i), InnerDerivatives::Zero(n)};
        x(i).derivatives() = Outer::DerType::Constant(n, Inner{Scalar(0), InnerDerivatives::Zero(n)});
    }
    x = problem.stepInputs(x, delta);
    typename Problem::template OutputVector<Outer> const y{problem.template evaluate<Outer>(x)};

    auto value = typename Result::OutputVector{};
    value.resize(y.size());
    for (Eigen::Index r = 0; r < y.size(); ++r)
    {
        value(r) = y(r).value().value();
    }
    typename Problem::template OutputVector<Outer> mean;
    mean.resize(y.size());
    for (Eigen::Index r = 0; r < y.size(); ++r)
    {
        mean(r).value() = Inner{value(r), InnerDerivatives::Zero(n)};
        mean(r).derivatives() = Outer::DerType::Constant(n, Inner{Scalar(0), InnerDerivatives::Zero(n)});
    }
    auto const deviation = outputDifference(problem, y, mean);
    EMRYS_FILTER_ASSERT(deviation.size() == m);
    typename Result::JacobianMatrix jacobian = Result::JacobianMatrix::Zero(m, n);
    typename Result::HessiansMatrix hessians = Result::HessiansMatrix::Zero(m * n, n);
    for (Eigen::Index k = 0; k < m; ++k)
    {
        // An output that does not depend on the inputs may carry no derivatives at all.
        if (deviation(k).value().derivatives().size() > 0)
        {
            jacobian.row(k) = deviation(k).value().derivatives().transpose();
        }
        auto const & outer = deviation(k).derivatives();
        for (Eigen::Index j = 0; j < outer.size(); ++j)
        {
            if (outer(j).derivatives().size() > 0)
            {
                hessians.row(k * n + j) = outer(j).derivatives().transpose();
            }
        }
    }
    return Result{problem.outputSpace(), std::move(value), std::move(jacobian), std::move(hessians)};
}

/** hessians() by central finite differences of \a problem's function's values at the means, with the
 * step along each joint difference coordinate \a source's relative step times its standard deviation
 * (finiteDifferences())
 */
template <typename Problem>
[[nodiscard]] SecondOrderExpansionOf<Problem>
hessiansByDifferences(Problem const & problem, FiniteDifferences const & source)
{
    using Result = SecondOrderExpansionOf<Problem>;
    using Scalar = typename Problem::Scalar;
    using Difference = typename Problem::template InputDifferenceVector<Scalar>;
    using OutputDifference = typename Problem::template OutputDifferenceVector<Scalar>;
    using std::pow;
    using std::sqrt;
    Eigen::Index const n = problem.inputDifferenceSize();
    Eigen::Index const m = problem.outputDifferenceSize();
    typename Problem::template InputVector<Scalar> const mu{problem.mean()};
    typename Problem::template OutputVector<Scalar> center{problem.template evaluate<Scalar>(mu)};
    normalizeValues(problem.outputSpace(), center);
    Scalar const relative = source.relativeStep > 0 ? Scalar(source.relativeStep)
                                                    : pow(std::numeric_limits<Scalar>::epsilon(), Scalar(0.25));
    typename Problem::InputMatrix const covariance = problem.covarianceLower();
    Difference step;
    step.resize(n);
    for (Eigen::Index i = 0; i < n; ++i)
    {
        EMRYS_FILTER_ASSERT(
            covariance(i, i) > Scalar(0)
            && "finiteDifferences() steps by the standard deviation, which must be positive along every coordinate"
        );
        step(i) = relative * sqrt(covariance(i, i));
    }
    auto const at = [&](Eigen::Index i, Scalar si, Eigen::Index j, Scalar sj) {
        Difference d = Difference::Zero(n);
        d(i) += si * step(i);
        if (j >= 0)
        {
            d(j) += sj * step(j);
        }
        typename Problem::template InputVector<Scalar> const x{problem.stepInputs(mu, d)};
        typename Problem::template OutputVector<Scalar> const y{problem.template evaluate<Scalar>(x)};
        return OutputDifference{outputDifference(problem, y, center)};
    };
    typename Result::JacobianMatrix jacobian = Result::JacobianMatrix::Zero(m, n);
    typename Result::HessiansMatrix hessians = Result::HessiansMatrix::Zero(m * n, n);
    for (Eigen::Index i = 0; i < n; ++i)
    {
        OutputDifference const plus = at(i, Scalar(1), -1, Scalar(0));
        OutputDifference const minus = at(i, Scalar(-1), -1, Scalar(0));
        jacobian.col(i) = (plus - minus) / (Scalar(2) * step(i));
        for (Eigen::Index k = 0; k < m; ++k)
        {
            hessians(k * n + i, i) = (plus(k) + minus(k)) / (step(i) * step(i));
        }
        for (Eigen::Index j = 0; j < i; ++j)
        {
            OutputDifference const mixed = (at(i, Scalar(1), j, Scalar(1)) - at(i, Scalar(1), j, Scalar(-1))
                                            - at(i, Scalar(-1), j, Scalar(1)) + at(i, Scalar(-1), j, Scalar(-1)))
                                         / (Scalar(4) * step(i) * step(j));
            for (Eigen::Index k = 0; k < m; ++k)
            {
                hessians(k * n + i, j) = mixed(k);
                hessians(k * n + j, i) = mixed(k);
            }
        }
    }
    return Result{problem.outputSpace(), std::move(center), std::move(jacobian), std::move(hessians)};
}

/** \returns hessians() of the measurement model \a model at \a inputs, from \a source: the
 * FiniteDifferences given, or, given std::monostate, the Hessians the model's function writes, else
 * automatic differentiation forward over forward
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
        if constexpr (isFiniteDifferences<Source>)
        {
            return hessiansByDifferences(problem, source);
        }
        else if constexpr (writesPointHessians<typename Model::FunctionType>)
        {
            return hessiansWritten(problem, g);
        }
        else
        {
            static_assert(
                returnsDuals<Problem, SecondDualOf<Problem>>,
                "hessians() differentiates f twice automatically, so f must take its uncertain inputs as const auto& "
                "and build its result with their scalar, []<typename T>(auto const & x); or write its Hessians, "
                "given writesHessians(); or be differenced, hessians(finiteDifferences(), f, ...)"
            );
            if constexpr (returnsDuals<Problem, SecondDualOf<Problem>>)
            {
                return hessiansByAutoDiff(problem);
            }
            else
            {
                std::unreachable();
            }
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
        !MeasurementModel<F> && !internal::isModel<F> && !internal::NamedArgument<F>
        && !internal::isFiniteDifferences<F>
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
 * \returns hessians(f, args...) with the Jacobian and Hessians by central finite differences of
 * \a f's values (finiteDifferences()), which takes any \a f
 */
template <typename F, typename... Args>
    requires(!MeasurementModel<F> && !internal::isModel<F> && !internal::NamedArgument<F>)
[[nodiscard]] auto
hessians(FiniteDifferences const & source, F const & f, Args const &... args)
{
    return internal::hessiansOfFunction(source, f, args...);
}

/** \ingroup Transforms
 * \returns hessians(model, inputs...) by central finite differences (finiteDifferences())
 */
template <typename Model, typename... Inputs>
    requires(MeasurementModel<Model> || internal::isModel<Model>)
[[nodiscard]] auto
hessians(FiniteDifferences const & source, Model const & model, Inputs const &... inputs)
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
