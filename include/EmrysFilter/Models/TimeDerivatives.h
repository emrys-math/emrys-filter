#pragma once

/** \file
 * Process models whose function returns the time derivative of the blocks it writes (decisions.md
 * [time-derivative-models]): returnsTimeDerivative() and IntegrationStep, and for them
 * internal::TimeDerivativeFunction, or beside writesJacobians() internal::TimeDerivativeJacobiansFunction, which
 * integrate the derivative over the step by the classical fourth-order Runge-Kutta method, each stage moved by
 * plus(), so that every method reads the model as it reads one that returns the new values. Read ProcessModel.h
 * next.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <tuple>
#include <type_traits>
#include <utility>

#include <unsupported/Eigen/AutoDiff>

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
#include <EmrysFilter/Spaces/Subspace.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

/** \ingroup Models
 * \brief The longest step the integrator of a model given returnsTimeDerivative() takes: a propagation over
 * \f$ \Delta t \f$ takes \f$ \lceil |\Delta t| / h \rceil \f$ equal steps, at least one (decisions.md
 * [time-derivative-models]). \a h is in the unit of the models' continuous-time parameters, as the step is.
 *
 * \tparam Scalar  the scalar of \a h
 */
template <typename Scalar = double>
struct IntegrationStep
{
    Scalar value;  ///< the longest step, positive
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Scalar>
IntegrationStep(Scalar) -> IntegrationStep<Scalar>;

/// \endcond

namespace internal
{

/** What a model given returnsTimeDerivative() without an IntegrationStep holds in its place: one step of the
 * integrator over each propagation.
 */
struct OneIntegrationStep
{};

}  // namespace internal

/** \ingroup Models
 * \brief The named argument that a process model's function returns the time derivative of the blocks it
 * writes, with the longest step of its integrator where one is given, made by returnsTimeDerivative()
 * (decisions.md [time-derivative-models], [argument-wrappers]).
 *
 * \tparam Step  an IntegrationStep, or internal::OneIntegrationStep
 */
template <typename Step = internal::OneIntegrationStep>
struct ReturnsTimeDerivative
{
    Step step;  ///< the longest step of the integrator
};

/** \ingroup NamedArguments
 * \returns the named argument that the function of the process model it is given to returns the time derivative
 * \f$ \dot x = f(x) \f$ of the blocks it writes, a vector in the differences of its output space, rather than
 * their new values (decisions.md [time-derivative-models]). The library integrates it over each step by the
 * classical fourth-order Runge-Kutta method (RK4), each stage's blocks moved by plus(), in one step of the
 * integrator over each propagation, or in as many equal ones as \a step allows where it is given. The function
 * fills its result from <tt>zeroDifferences<T>(outSpace)</tt> with <tt>diffBlock<Name>(outSpace, d)</tt>, and
 * takes no step, <tt>f(inSpace, outSpace, x)</tt>, <tt>f(inSpace, x)</tt>, or <tt>f(x)</tt>: the derivative is
 * the same at every time of the step for the same input. The model reads each block it writes, by the same
 * path under the same name, since the derivative depends on where the block is; every other block it reads, a
 * block of the state or an input of the call, holds its value over the step. A Jacobian the function writes,
 * given writesJacobians() beside it, is the derivative's, \f$ \partial f / \partial x \f$, which the library
 * carries through the integrator's stages to the step's.
 *
 * \code
 * auto const pendulum = processModel(
 *     []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
 *       auto d = zeroDifferences<T>(outSpace);
 *       diffBlock<Angle>(outSpace, d) = block<Rate>(inSpace, x);
 *       diffBlock<Rate>(outSpace, d)(0) = -k * Eigen::numext::sin(block<Angle>(inSpace, x)(0));
 *       return d;
 *     },
 *     returnsTimeDerivative(IntegrationStep{0.01}),
 *     reads(path<Angle>, path<Rate>),
 *     writes(path<Angle>, path<Rate>),
 *     continuousNoise(on<Rate>(q)));
 * \endcode
 */
[[nodiscard]] constexpr ReturnsTimeDerivative<>
returnsTimeDerivative()
{
    return {};
}

/** \ingroup NamedArguments
 * \returns returnsTimeDerivative() whose integrator takes steps no longer than \a step
 */
template <typename Scalar>
[[nodiscard]] ReturnsTimeDerivative<IntegrationStep<Scalar>>
returnsTimeDerivative(IntegrationStep<Scalar> step)
{
    EMRYS_FILTER_ASSERT(step.value > Scalar(0) && "the longest step of the integrator is positive");
    return {step};
}

namespace internal
{

/** Whether \a T is a ReturnsTimeDerivative, returnsTimeDerivative(). */
template <typename T>
inline constexpr bool isReturnsTimeDerivative = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Step>
inline constexpr bool isReturnsTimeDerivative<ReturnsTimeDerivative<Step>> = true;

/// \endcond

/** \returns how many equal steps the integrator takes over \a dt with \a step, the longest it takes: one for
 * OneIntegrationStep, and otherwise \f$ \lceil |\Delta t| / h \rceil \f$, at least one
 */
template <typename Step, typename TimeScalar>
[[nodiscard]] Eigen::Index
integrationSteps(Step const & step, TimeScalar dt)
{
    if constexpr (std::is_same_v<Step, OneIntegrationStep>)
    {
        return 1;
    }
    else
    {
        using std::abs;
        using std::ceil;
        auto const count = static_cast<Eigen::Index>(ceil(abs(dt) / static_cast<TimeScalar>(step.value)));
        return count > 0 ? count : 1;
    }
}

/** Checks at compile time where both are fixed, and otherwise when it runs, that \a derivative, what a function
 * given returnsTimeDerivative() returns, has a row per difference coordinate of its output space \a outSpace.
 */
template <typename Out, typename Derivative>
void
checkTimeDerivative([[maybe_unused]] Out const & outSpace, [[maybe_unused]] Derivative const & derivative)
{
    constexpr bool Fits = [] {
        if constexpr (MatrixExpression<Derivative>)
        {
            constexpr int Rows = valueDimensionAtCompileTime<DifferenceSpace<Out>>;
            return (Derivative::RowsAtCompileTime == Eigen::Dynamic || Rows == Eigen::Dynamic
                    || Derivative::RowsAtCompileTime == Rows)
                && Derivative::ColsAtCompileTime == 1;
        }
        else
        {
            return false;
        }
    }();
    static_assert(
        Fits,
        "a function given returnsTimeDerivative() returns a vector in the differences of its output space, one row "
        "per difference coordinate of the blocks it writes; fill it from zeroDifferences<T>(outSpace)"
    );
    if constexpr (Fits)
    {
        EMRYS_FILTER_ASSERT(
            derivative.rows() == differenceDimension(outSpace)
            && "a function given returnsTimeDerivative() returns a vector in the differences of its output space"
        );
    }
}

/** Writes \a values, the blocks a function given returnsTimeDerivative() writes, a vector in its output space
 * \a outSpace, into \a x, a vector in its input space \a inSpace, under the same names: the inverse of
 * writtenValues().
 */
template <typename In, typename Out, typename X, typename Values>
void
writeWrittenValues(In const & inSpace, Out const & outSpace, X & x, Values const & values)
{
    if constexpr (std::is_same_v<In, Out>)
    {
        x = values;
    }
    else
    {
        using Blocks = CompositeBlocks<Out>;
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ((block<std::tuple_element_t<I, Blocks>>(inSpace, x) =
                  block<std::tuple_element_t<I, Blocks>>(outSpace, values)),
             ...);
        }(std::make_index_sequence<std::tuple_size_v<Blocks>>{});
    }
}

/** The Composite of the names in the tuple \a Names, as \c type. */
template <typename Names>
struct CompositeOfNames;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Names>
struct CompositeOfNames<std::tuple<Names...>>
{
    using type = Composite<Names...>;  ///< the Composite
};

/// \endcond

/** The input space of the user's function of a model given returnsTimeDerivative(): \a Full, the Composite of
 * every name its reads() gives, the noise's tags among them, or \a In, the input the library resolves, where
 * \a Full is void, for a model with no noise read by tag.
 */
template <typename Full, typename In>
using FullInputSpace = std::conditional_t<std::is_void_v<Full>, In, Full>;

/** \returns the block named \a Name of \a inSpace, the input the library resolves, or for a tag of the noise,
 * which the library does not resolve, the tag's own space, a fixed-size one
 */
template <typename Name, typename In>
[[nodiscard]] auto
blockOrNoise(In const & inSpace)
{
    if constexpr (blockPosition<Name, CompositeBlocks<In>> < std::tuple_size_v<CompositeBlocks<In>>)
    {
        return pathBlock<Name>(inSpace);
    }
    else
    {
        return Name{};
    }
}

/** \returns the input space of the user's function, \a Full, from \a inSpace, the input the library resolves:
 * its blocks by name, and each tag of the noise's own space
 */
template <typename Full, typename In>
[[nodiscard]] FullInputSpace<Full, In>
fullInputSpace(In const & inSpace)
{
    if constexpr (std::is_void_v<Full>)
    {
        return inSpace;
    }
    else
    {
        return [&]<typename... Names>(std::tuple<Names...> *) {
            return Full{blockOrNoise<Names>(inSpace)...};
        }(static_cast<CompositeBlocks<Full> *>(nullptr));
    }
}

/** The classical fourth-order Runge-Kutta integration of a process model's time derivative, which the two
 * functions given returnsTimeDerivative() share (decisions.md [time-derivative-models]): over a step \f$ h \f$
 * from \f$ x \f$, with \f$ \oplus \f$ moving the blocks written by plus() and leaving the others,
 * \f[ k_1 = f(x), \; k_2 = f(x \oplus \tfrac{h}{2} k_1), \; k_3 = f(x \oplus \tfrac{h}{2} k_2), \;
 *     k_4 = f(x \oplus h k_3), \quad x' = x \oplus \tfrac{h}{6} (k_1 + 2 k_2 + 2 k_3 + k_4), \f]
 * and the process noise of the step, the covariance equation
 * \f$ \dot Q = A Q + Q A^T + L Q_c L^T + Q_w \f$ from \f$ Q = 0 \f$ integrated through the same stages, with
 * \f$ A \f$ the derivative's Jacobian in the blocks written and \f$ L \f$ in the noise's tags at each stage.
 *
 * The user's function reads the input \a Full, every name of its reads(), where the library resolves the input
 * without the noise's tags, \a NoiseNames; it is called with the noise at zero, its mean, so its value is the drift
 * \f$ f(x) \f$ and its Jacobian's columns of the noise are \f$ L(x) \f$.
 *
 * \tparam F           the function
 * \tparam Step        an IntegrationStep, or OneIntegrationStep
 * \tparam Full        the Composite of every name of the function's reads(), or void where it reads no noise
 * \tparam NoiseNames  the tags of the noise it reads, a tuple
 * \tparam Jacobians   whether it is given writesJacobians(), and so writes its value and Jacobian into an output
 * \tparam Discretized whether the model is discretized(), a step of the integrator to every method, rather than a
 *                     continuous-time model whose moments a method other than linearization integrates
 */
template <typename F, typename Step, typename Full, typename NoiseNames, bool Jacobians, bool Discretized>
class TimeDerivativeIntegrator
{
public:

    /// a function given returnsTimeDerivative(), which integrates the process noise of its step (noiseFrom())
    static constexpr bool IntegratesNoise = true;

    /** Whether the model is a continuous-time one, whose moments a method other than linearization integrates
     * through the stages (decisions.md [time-derivative-models]), rather than discretized()
     */
    static constexpr bool ContinuousTime = !Discretized;

    /// the tags of the noise the function reads, a tuple
    using NoiseNamesType = NoiseNames;

    /** \a function wrapped with \a step, each moved in or copied once (decisions.md [moved-models]). */
    template <typename G>
        requires(!std::is_same_v<std::remove_cvref_t<G>, TimeDerivativeIntegrator> && std::constructible_from<F, G>)
    TimeDerivativeIntegrator(G && function, Step step)
        : m_function{std::forward<G>(function)}
        , m_step{std::move(step)}
    {}

    /** \returns the function wrapped */
    [[nodiscard]] F const &
    function() const
    {
        return m_function;
    }

    /** \returns the longest step of the integrator */
    [[nodiscard]] Step const &
    step() const
    {
        return m_step;
    }

    /** \returns how many equal steps of the integrator cover \a dt (integrationSteps()) */
    template <typename TimeScalar>
    [[nodiscard]] Eigen::Index
    stepsOver(TimeScalar dt) const
    {
        return integrationSteps(m_step, dt);
    }

    /** \returns the time derivative \f$ f(x) \f$ of the blocks written at \a x, a vector in the input space
     * \a inSpace, with the noise at zero: a vector in the differences of the output space \a outSpace
     */
    template <typename In, typename Out, typename X>
    [[nodiscard]] auto
    timeDerivative(In const & inSpace, Out const & outSpace, X const & x) const
    {
        return derivativeAt(inSpace, outSpace, x);
    }

    /** \returns \f$ L(x) Q_c L(x)^T + Q_w \f$ at \a x, a vector in the input space \a inSpace, over the differences
     * of the output space \a outSpace, with \a written \f$ Q_w \f$ and \a noise \f$ Q_c \f$ as noiseFrom() takes them:
     * the covariance the noise adds to the blocks written per unit of time
     */
    template <typename Scalar, typename In, typename Out, typename X, typename Written, typename Noise>
    [[nodiscard]] DifferenceMatrix<Out, Out, Scalar>
    diffusion(
        In const & inSpace,
        Out const & outSpace,
        X const & x,
        Written const & written,
        [[maybe_unused]] Noise const & noise
    ) const
    {
        DifferenceMatrix<Out, Out, Scalar> result = written;
        if constexpr (std::tuple_size_v<NoiseNames> != 0)
        {
            auto const full = fullInputSpace<Full>(inSpace);
            auto const derivative = derivativeWithJacobian(inSpace, full, outSpace, x);
            addNoiseInput(full, derivative.second, noise, result);
        }
        return result;
    }

    /** \returns the process noise of the step \a dt from \a x, a vector in the input space \a inSpace, over the
     * differences of the output space \a outSpace: the covariance equation integrated through the stages, with
     * \a written the spectral densities placed on the blocks written, over \a outSpace's differences, and
     * \a noise those of the noise's tags, over the differences of their Composite in order
     */
    template <typename Scalar, typename In, typename Out, typename X, typename Written, typename Noise>
    [[nodiscard]] DifferenceMatrix<Out, Out, Scalar>
    noiseFrom(
        In const & inSpace,
        Out const & outSpace,
        X const & x,
        Scalar dt,
        Written const & written,
        Noise const & noise
    ) const
    {
        using Matrix = DifferenceMatrix<Out, Out, Scalar>;
        auto const full = fullInputSpace<Full>(inSpace);
        Eigen::Index const n = differenceDimension(outSpace);
        ValueVector<In, Scalar> input = x;
        Eigen::Index const count = integrationSteps(m_step, dt);
        Scalar const h = dt / static_cast<Scalar>(count);
        Scalar const half = h / Scalar(2);
        Matrix q = Matrix::Zero(n, n);
        // The covariance equation's derivative at a stage whose input is s and whose covariance is p.
        auto const slope = [&](auto const & s, Matrix const & p, auto & k) {
            auto [value, jacobian] = derivativeWithJacobian(inSpace, full, outSpace, s);
            auto const a = writtenColumns(inSpace, full, outSpace, jacobian);
            Matrix result = written;
            addNoiseInput(full, jacobian, noise, result);
            Matrix ap;
            ap.noalias() = a * p;
            result += ap + ap.transpose();
            k = std::move(value);
            return result;
        };
        DifferenceVector<Out, Scalar> k1, k2, k3, k4;
        for (Eigen::Index step = 0; step < count; ++step)
        {
            auto const current = writtenValues(inSpace, outSpace, input);
            Matrix const s1 = slope(input, q, k1);
            Matrix const s2 = slope(moved(inSpace, outSpace, input, current, half * k1), Matrix(q + half * s1), k2);
            Matrix const s3 = slope(moved(inSpace, outSpace, input, current, half * k2), Matrix(q + half * s2), k3);
            Matrix const s4 = slope(moved(inSpace, outSpace, input, current, h * k3), Matrix(q + h * s3), k4);
            Scalar const sixth = h / Scalar(6);
            input = moved(inSpace, outSpace, input, current, sixth * (k1 + Scalar(2) * k2 + Scalar(2) * k3 + k4));
            q += sixth * (s1 + Scalar(2) * s2 + Scalar(2) * s3 + s4);
        }
        // The lower triangle is read; the whole is kept symmetric against rounding.
        Matrix symmetric = (q + q.transpose()) / Scalar(2);
        return symmetric;
    }

protected:

    /** \returns the derivative at \a input, a vector in the input the library resolves, \a inSpace: the
     * function's value at the full input, with the noise at zero
     */
    template <typename In, typename Out, typename Input>
    [[nodiscard]] DifferenceVector<Out, typename Input::Scalar>
    derivativeAt(In const & inSpace, Out const & outSpace, Input const & input) const
    {
        using T = typename Input::Scalar;
        auto const full = fullInputSpace<Full>(inSpace);
        auto const fullX = fullVector(inSpace, full, input);
        if constexpr (Jacobians)
        {
            using Output = PointOutput<std::remove_cvref_t<decltype(full)>, DifferenceSpace<Out>, T>;
            typename Output::Result written;
            auto output = Output{full, differenceSpace(outSpace), Output::every(false), written};
            callForm(m_function, full, outSpace, fullX, output);
            checkTimeDerivative(outSpace, written.value);
            return written.value;
        }
        else
        {
            auto derivative = vectorReturned(callForm(m_function, full, outSpace, fullX));
            checkTimeDerivative(outSpace, derivative);
            return derivative;
        }
    }

    /** \returns the derivative at \a input, a vector in \a inSpace, with its Jacobian over the differences of
     * \a full, the user's input space: the one the function writes, or for a function that writes none, by
     * forward-mode automatic differentiation in those differences
     */
    template <typename In, typename FullSpace, typename Out, typename Input>
    [[nodiscard]] auto
    derivativeWithJacobian(In const & inSpace, FullSpace const & full, Out const & outSpace, Input const & input) const
    {
        using T = typename Input::Scalar;
        auto const fullX = fullVector(inSpace, full, input);
        using Output = PointOutput<FullSpace, DifferenceSpace<Out>, T>;
        typename Output::Result written;
        if constexpr (Jacobians)
        {
            auto output = Output{full, differenceSpace(outSpace), Output::every(true), written};
            callForm(m_function, full, outSpace, fullX, output);
            checkTimeDerivative(outSpace, written.value);
        }
        else
        {
            constexpr int M = valueDimensionAtCompileTime<DifferenceSpace<FullSpace>>;
            constexpr int MMax = maxValueDimensionAtCompileTime<DifferenceSpace<FullSpace>>;
            using Dual = Eigen::AutoDiffScalar<Eigen::Matrix<T, M, 1, Eigen::ColMajor, MMax, 1>>;
            Eigen::Index const m = differenceDimension(full);
            auto delta = DifferenceVector<FullSpace, Dual>{};
            delta.resize(m);
            for (Eigen::Index i = 0; i < m; ++i)
            {
                delta(i) = Dual{T(0), int(m), int(i)};
            }
            ValueVector<FullSpace, Dual> const dualX = Emrys::plus(full, fullX.template cast<Dual>(), delta);
            auto const derivative = vectorReturned(callForm(m_function, full, outSpace, dualX));
            checkTimeDerivative(outSpace, derivative);
            Eigen::Index const n = differenceDimension(outSpace);
            written.value.resize(n);
            written.jacobian.setZero(n, m);
            for (Eigen::Index r = 0; r < n; ++r)
            {
                written.value(r) = derivative(r).value();
                if (derivative(r).derivatives().size() == m)
                {
                    written.jacobian.row(r) = derivative(r).derivatives().transpose();
                }
            }
        }
        return std::pair{std::move(written.value), std::move(written.jacobian)};
    }

    /** \returns \a jacobian, over the differences of \a full, in the columns of \a inSpace, the input the library
     * resolves, which leaves out the noise's tags
     */
    template <typename In, typename FullSpace, typename Out, typename J>
    [[nodiscard]] static DifferenceMatrix<Out, In, typename J::Scalar>
    resolvedColumns(In const & inSpace, FullSpace const & full, Out const & outSpace, J const & jacobian)
    {
        if constexpr (std::is_void_v<Full>)
        {
            return jacobian;
        }
        else
        {
            DifferenceMatrix<Out, In, typename J::Scalar> result(
                differenceDimension(outSpace),
                differenceDimension(inSpace)
            );
            [&]<typename... Names>(std::tuple<Names...> *) {
                ((result.middleCols(inputBlockRows<Names>(inSpace).start, inputBlockRows<Names>(inSpace).size) =
                      jacobian.middleCols(inputBlockRows<Names>(full).start, inputBlockRows<Names>(full).size)),
                 ...);
            }(static_cast<CompositeBlocks<In> *>(nullptr));
            return result;
        }
    }

    /** \returns \a jacobian, over the differences of \a full, in the columns of the blocks written, over the
     * differences of \a outSpace: \f$ A \f$
     */
    template <typename In, typename FullSpace, typename Out, typename J>
    [[nodiscard]] static DifferenceMatrix<Out, Out, typename J::Scalar>
    writtenColumns(In const & inSpace, FullSpace const & full, Out const & outSpace, J const & jacobian)
    {
        auto const resolved = resolvedColumns(inSpace, full, outSpace, jacobian);
        Eigen::Index const n = differenceDimension(outSpace);
        DifferenceMatrix<Out, Out, typename J::Scalar> a(n, n);
        forEachWrittenBlock(
            inSpace,
            outSpace,
            [&](auto const *, BlockRows const &, BlockRows const & rows, BlockRows const & columns) {
                a.middleCols(rows.start, rows.size) = resolved.middleCols(columns.start, columns.size);
            }
        );
        return a;
    }

    /** Adds \f$ L Q_c L^T \f$ to \a result, with \f$ L \f$ the columns of \a jacobian, over the differences of
     * \a full, of the noise's tags, and \f$ Q_c \f$ \a noise, over the differences of their Composite.
     */
    template <typename FullSpace, typename J, typename Noise, typename Result>
    static void
    addNoiseInput(
        [[maybe_unused]] FullSpace const & full,
        [[maybe_unused]] J const & jacobian,
        [[maybe_unused]] Noise const & noise,
        [[maybe_unused]] Result & result
    )
    {
        if constexpr (std::tuple_size_v<NoiseNames> != 0)
        {
            using Space = typename CompositeOfNames<NoiseNames>::type;
            auto const space = Space{};
            Eigen::Matrix<
                typename J::Scalar,
                J::RowsAtCompileTime,
                Eigen::Dynamic,
                Eigen::ColMajor,
                J::MaxRowsAtCompileTime,
                Eigen::Dynamic>
                l(jacobian.rows(), differenceDimension(space));
            [&]<typename... Names>(std::tuple<Names...> *) {
                ((l.middleCols(inputBlockRows<Names>(space).start, inputBlockRows<Names>(space).size) =
                      jacobian.middleCols(inputBlockRows<Names>(full).start, inputBlockRows<Names>(full).size)),
                 ...);
            }(static_cast<NoiseNames *>(nullptr));
            result.noalias() += l * noise * l.transpose();
        }
    }

    /** \returns \a input, a vector in \a inSpace, in \a full, the user's input space, with the noise at zero */
    template <typename In, typename FullSpace, typename Input>
    [[nodiscard]] static auto
    fullVector(In const & inSpace, FullSpace const & full, Input const & input)
    {
        if constexpr (std::is_void_v<Full>)
        {
            ValueVector<In, typename Input::Scalar> result = input;
            return result;
        }
        else
        {
            auto result = zeros<typename Input::Scalar>(full);
            [&]<typename... Names>(std::tuple<Names...> *) {
                ((block<Names>(full, result) = block<Names>(inSpace, input)), ...);
            }(static_cast<CompositeBlocks<In> *>(nullptr));
            return result;
        }
    }

    /** \returns \a input with the blocks written, whose values in it are \a current, moved by \a d */
    template <typename In, typename Out, typename Input, typename Current, typename D>
    [[nodiscard]] static Input
    moved(In const & inSpace, Out const & outSpace, Input const & input, Current const & current, D const & d)
    {
        Input result = input;
        writeWrittenValues(inSpace, outSpace, result, Emrys::plus(outSpace, current, d));
        return result;
    }

    /** \returns \a input, a vector in \a inSpace, after one step \a h of the integrator, the derivative's value
     * alone asked for at each stage
     */
    template <typename In, typename Out, typename Input, typename T>
    [[nodiscard]] Input
    valueStepFrom(In const & inSpace, Out const & outSpace, Input const & input, T const & h) const
    {
        T const half = h / T(2);
        auto const current = writtenValues(inSpace, outSpace, input);
        auto const k1 = derivativeAt(inSpace, outSpace, input);
        auto const k2 = derivativeAt(inSpace, outSpace, moved(inSpace, outSpace, input, current, half * k1));
        auto const k3 = derivativeAt(inSpace, outSpace, moved(inSpace, outSpace, input, current, half * k2));
        auto const k4 = derivativeAt(inSpace, outSpace, moved(inSpace, outSpace, input, current, h * k3));
        return moved(inSpace, outSpace, input, current, (h / T(6)) * (k1 + T(2) * k2 + T(2) * k3 + k4));
    }

    /** \returns the values of the blocks written after the step \a dt from \a x, the derivative's value alone
     * asked for at each stage
     */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    valueAfter(In const & inSpace, Out const & outSpace, X const & x, TimeScalar dt) const
    {
        using T = typename X::Scalar;
        ValueVector<In, T> input = x;
        Eigen::Index const count = integrationSteps(m_step, dt);
        T const h = T(dt / static_cast<TimeScalar>(count));
        for (Eigen::Index n = 0; n < count; ++n)
        {
            input = valueStepFrom(inSpace, outSpace, input, h);
        }
        return writtenValues(inSpace, outSpace, input);
    }

    F m_function;  ///< the function wrapped
    Step m_step;   ///< the longest step of the integrator
};

/** A process model's function given returnsTimeDerivative() (decisions.md [time-derivative-models]): \a F
 * returns the time derivative \f$ f(x) \f$ of the blocks it writes, a vector in the differences of its output
 * space, and this returns their values after the step, integrated by TimeDerivativeIntegrator. It is generic in
 * the scalar as \a F is, so that a method that differentiates it differentiates the integrator too. Its calls
 * take no explicit template argument (\c NoScalar is empty), so that WithScalar, which gives a function x's scalar
 * where it takes one, calls it as it is.
 *
 * \tparam F           the function
 * \tparam Step        an IntegrationStep, or OneIntegrationStep
 * \tparam Full        the Composite of every name of the function's reads(), or void where it reads no noise
 * \tparam NoiseNames  the tags of the noise it reads, a tuple
 * \tparam Discretized whether the model is discretized() (TimeDerivativeIntegrator)
 */
template <typename F, typename Step, typename Full = void, typename NoiseNames = std::tuple<>, bool Discretized = false>
class TimeDerivativeFunction : public TimeDerivativeIntegrator<F, Step, Full, NoiseNames, false, Discretized>
{
    /** The integrator this function's call and noise come from. */
    using Base = TimeDerivativeIntegrator<F, Step, Full, NoiseNames, false, Discretized>;

public:

    using Base::Base;

    /// the function of the model discretized()
    using DiscretizedType = TimeDerivativeFunction<F, Step, Full, NoiseNames, true>;

    /** \returns the function of the model discretized(), a copy of this one */
    [[nodiscard]] DiscretizedType
    discretizedFunction() const
    {
        return DiscretizedType{this->function(), this->step()};
    }

    /** \returns the values of the blocks written after the step \a dt from \a x, a vector in the input space
     * \a inSpace: a vector in the output space \a outSpace
     */
    template <typename... NoScalar, typename In, typename Out, typename X, typename TimeScalar>
        requires(sizeof...(NoScalar) == 0 && MatrixExpression<X>)
    [[nodiscard]] auto
    operator()(In const & inSpace, Out const & outSpace, X const & x, TimeScalar dt) const
    {
        return this->valueAfter(inSpace, outSpace, x, dt);
    }
};

/** A process model's function given returnsTimeDerivative() and writesJacobians() (decisions.md
 * [time-derivative-models], [returned-jacobians]): \a F takes its output last, a PointOutput over the differences
 * of its output space, and writes into it the time derivative \f$ f(x) \f$ of the blocks it writes and, where
 * the library wants it, the derivative's Jacobian \f$ \partial f / \partial x \f$ over its input's differences.
 * This integrates it by TimeDerivativeIntegrator, and carries the Jacobian through each stage: a stage's input
 * \f$ s \f$ has the Jacobian \f$ S \f$ in the step's start, its derivative \f$ G S \f$ with \f$ G \f$ what the
 * function writes at \f$ s \f$ in the columns the library resolves, and a move by plus() of the blocks written the
 * Jacobian \f$ A E + B J \f$ of chainIncrement(), with \f$ J \f$ the move's. Over several steps of the integrator
 * the steps' Jacobians are multiplied. The function is asked for every block's Jacobian at each stage, since each
 * stage reads the blocks written through the earlier ones; the columns of the blocks the caller does not want are
 * zeroed.
 *
 * \tparam F           the function
 * \tparam Step        an IntegrationStep, or OneIntegrationStep
 * \tparam Full        the Composite of every name of the function's reads(), or void where it reads no noise
 * \tparam NoiseNames  the tags of the noise it reads, a tuple
 * \tparam Discretized whether the model is discretized() (TimeDerivativeIntegrator)
 */
template <typename F, typename Step, typename Full = void, typename NoiseNames = std::tuple<>, bool Discretized = false>
class TimeDerivativeJacobiansFunction : public TimeDerivativeIntegrator<F, Step, Full, NoiseNames, true, Discretized>
{
    static_assert(!takesBatches<F>);

    /** The integrator this function's call and noise come from. */
    using Base = TimeDerivativeIntegrator<F, Step, Full, NoiseNames, true, Discretized>;

public:

    using Base::Base;

    /// the function of the model discretized()
    using DiscretizedType = TimeDerivativeJacobiansFunction<F, Step, Full, NoiseNames, true>;

    /** \returns the function of the model discretized(), a copy of this one */
    [[nodiscard]] DiscretizedType
    discretizedFunction() const
    {
        return DiscretizedType{this->function(), this->step()};
    }

    /// a function marked to write its Jacobians
    static constexpr bool WritesPointJacobians = true;

    /// a function that writes no Hessians
    static constexpr bool WritesPointHessians = false;

    /** \returns the values of the blocks written after the step \a dt from \a x, a vector in the input space
     * \a inSpace, in the output space \a outSpace, with their Jacobian over the input's differences
     */
    template <typename... NoScalar, typename In, typename Out, typename X, typename TimeScalar>
        requires(sizeof...(NoScalar) == 0 && MatrixExpression<X>)
    [[nodiscard]] auto
    operator()(In const & inSpace, Out const & outSpace, X const & x, TimeScalar dt) const
    {
        auto every = std::array<bool, std::tuple_size_v<InputBlocks<In>>>{};
        every.fill(true);
        return withWanted(every, inSpace, outSpace, x, dt);
    }

    /** \returns the values of the blocks written after the step \a dt from \a x with the Jacobian of the blocks
     * \a wanted says, zero in the columns of the others
     */
    template <typename Wanted, typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    withWanted(Wanted const & wanted, In const & inSpace, Out const & outSpace, X const & x, TimeScalar dt) const
    {
        using T = typename X::Scalar;
        using Result = typename PointOutput<In, Out, T>::Result;
        using InputJacobian = DifferenceMatrix<In, In, T>;
        bool const any = std::ranges::any_of(wanted, std::identity{});
        auto result = Result{};
        if (!any)
        {
            result.value = this->valueAfter(inSpace, outSpace, x, dt);
            return result;
        }
        ValueVector<In, T> input = x;
        Eigen::Index const count = integrationSteps(this->m_step, dt);
        T const h = T(dt / static_cast<TimeScalar>(count));
        Eigen::Index const m = differenceDimension(inSpace);
        // The Jacobian of the input after each step of the integrator in the input at the start.
        InputJacobian total = InputJacobian::Identity(m, m);
        for (Eigen::Index n = 0; n < count; ++n)
        {
            auto [next, step] = stepFrom(inSpace, outSpace, input, h);
            input = std::move(next);
            if (n == 0)
            {
                total = std::move(step);
            }
            else
            {
                InputJacobian product = multiply(step, total);
                total = std::move(product);
            }
        }
        result.value = writtenValues(inSpace, outSpace, input);
        result.jacobian.resize(differenceDimension(outSpace), m);
        forEachWrittenBlock(
            inSpace,
            outSpace,
            [&](auto const *, BlockRows const &, BlockRows const & rows, BlockRows const & columns) {
                result.jacobian.middleRows(rows.start, rows.size) = total.middleRows(columns.start, columns.size);
            }
        );
        zeroUnwanted(wanted, inSpace, result.jacobian);
        return result;
    }

    /** \returns the values of the blocks written after the step \a dt from \a x alone, with no Jacobian wanted */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    valueAt(In const & inSpace, Out const & outSpace, X const & x, TimeScalar dt) const
    {
        return this->valueAfter(inSpace, outSpace, x, dt);
    }

private:

    /** \returns \a input, a vector in \a inSpace, after one step \a h of the integrator, with the step's Jacobian
     * over the input's differences: the identity in the rows of the blocks not written
     */
    template <typename In, typename Out, typename Input, typename T>
    [[nodiscard]] auto
    stepFrom(In const & inSpace, Out const & outSpace, Input const & input, T const & h) const
    {
        using InputJacobian = DifferenceMatrix<In, In, T>;
        using OutputJacobian = DifferenceMatrix<Out, In, T>;
        Eigen::Index const m = differenceDimension(inSpace);
        auto const full = fullInputSpace<Full>(inSpace);
        auto const current = writtenValues(inSpace, outSpace, input);

        // A stage at the input s with the Jacobian S: the derivative k and its Jacobian G S in the start.
        auto const stage = [&](Input const & s, InputJacobian const * sJacobian) {
            auto [value, written] = this->derivativeWithJacobian(inSpace, full, outSpace, s);
            OutputJacobian g = this->resolvedColumns(inSpace, full, outSpace, written);
            OutputJacobian kJacobian;
            if (sJacobian == nullptr)
            {
                kJacobian = std::move(g);
            }
            else
            {
                kJacobian.noalias() = multiply(g, *sJacobian);
            }
            return std::pair{std::move(value), std::move(kJacobian)};
        };
        // The input moved by d, whose Jacobian in the start is dJacobian, with its Jacobian.
        auto const movedWithJacobian = [&](DifferenceVector<Out, T> const & d, OutputJacobian dJacobian) {
            auto values = Emrys::plus(outSpace, current, d);
            chainIncrement(inSpace, outSpace, current, d, values, dJacobian, everyColumn);
            Input s = input;
            writeWrittenValues(inSpace, outSpace, s, values);
            InputJacobian sJacobian = InputJacobian::Identity(m, m);
            forEachWrittenBlock(
                inSpace,
                outSpace,
                [&](auto const *, BlockRows const &, BlockRows const & rows, BlockRows const & columns) {
                    sJacobian.middleRows(columns.start, columns.size) = dJacobian.middleRows(rows.start, rows.size);
                }
            );
            return std::pair{std::move(s), std::move(sJacobian)};
        };

        T const half = h / T(2);
        T const sixth = h / T(6);
        auto const [k1, j1] = stage(input, nullptr);
        auto const [s2, s2Jacobian] = movedWithJacobian(half * k1, OutputJacobian(half * j1));
        auto const [k2, j2] = stage(s2, &s2Jacobian);
        auto const [s3, s3Jacobian] = movedWithJacobian(half * k2, OutputJacobian(half * j2));
        auto const [k3, j3] = stage(s3, &s3Jacobian);
        auto const [s4, s4Jacobian] = movedWithJacobian(h * k3, OutputJacobian(h * j3));
        auto const [k4, j4] = stage(s4, &s4Jacobian);
        return movedWithJacobian(
            sixth * (k1 + T(2) * k2 + T(2) * k3 + k4),
            OutputJacobian(sixth * (j1 + T(2) * j2 + T(2) * j3 + j4))
        );
    }

    /** Zeroes the columns of \a jacobian, over the differences of \a inSpace, of the blocks \a wanted does not
     * want.
     */
    template <typename Wanted, typename In, typename J>
    static void
    zeroUnwanted(Wanted const & wanted, In const & inSpace, J & jacobian)
    {
        using Blocks = InputBlocks<In>;
        [&]<std::size_t... B>(std::index_sequence<B...>) {
            (
                [&] {
                    if (!wanted[B])
                    {
                        BlockRows const columns = inputBlockRows<std::tuple_element_t<B, Blocks>>(inSpace);
                        jacobian.middleCols(columns.start, columns.size).setZero();
                    }
                }(),
                ...
            );
        }(std::make_index_sequence<std::tuple_size_v<Blocks>>{});
    }

    /** Where a Jacobian over the whole input holds the columns of a block read: at its own. */
    static constexpr auto everyColumn = [](auto const *, BlockRows const & columns) {
        return columns.start;
    };
};


}  // namespace internal

}  // namespace Emrys
