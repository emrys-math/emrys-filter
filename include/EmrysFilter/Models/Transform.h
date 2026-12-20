#pragma once

/** \file
 * Propagating a distribution through a function (decisions.md [method-per-measurement], [propagation-inputs],
 * [affine-coordinates], [returned-jacobians], [iterated-update], [sigma-point-sets],
 * [linearization-reference], [transform-arguments]): transform(), which takes a measurement model's
 * named arguments or a measurement model itself, the withCross() mark on its arguments, and
 * linearizedAbout() for a step linearized about a point or a distribution the caller gives. The internal
 * namespace holds each method's computation of the output's moments and linearization. It includes what
 * it builds on: Linearization.h (what a transform returns), Condition.h (the Kalman update of a marked
 * input), Methods.h (the methods as policies), TransformArgs.h (the arguments and the joint input), and
 * Expansion.h (the second-order expansion methods::secondOrder() takes its moments from).
 * Read ProcessModel.h and Measurement.h next.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <unsupported/Eigen/AutoDiff>

#include <EmrysFilter/Core/Execution.h>
#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/SampleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Condition.h>
#include <EmrysFilter/Models/Expansion.h>
#include <EmrysFilter/Models/Linearization.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Models/ResolvedReads.h>
#include <EmrysFilter/Models/TransformArgs.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Indexing.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/Subspace.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

/** \defgroup Transforms Transforms
 * \ingroup Models
 *
 * transform() pushes independent uncertain inputs through a function \f$ y = f(x) \boxplus v \f$
 * and returns the distribution of \f$ y \f$ as a %Gaussian (decisions.md [transform-arguments]). A
 * process model maps a state to a later state; a measurement model maps a state to a measurement
 * in its measurement space, whose minus() forms the residual of an observation. The function and
 * its named arguments are a measurement model's: \a f takes <tt>f(x)</tt>, <tt>f(inSpace, x)</tt>, or
 * <tt>f(inSpace, outSpace, x)</tt>, and the named arguments, each a call before the inputs, are reads(), writes()
 * or outputSpace(), affine(), and additiveNoise(), one %Gaussian \f$ v \f$. A measurement model is
 * a transform with its inputs left unbound, and <tt>transform(method, model, inputs...)</tt> takes
 * one in place of the function and its named arguments.
 *
 * docs/transforms.md gives the inputs, the output space, the methods with what each costs and what it is exact
 * for, what a function that Linearized differentiates must be, and the sources. The decisions behind those are
 * [affine-coordinates], [iterated-update], [policy-factories], and [sigma-point-axes].
 */

namespace internal
{

/** What a linear method makes of a function: its output at the input means, normalized, and its
 * Jacobian in the joint input differences.
 */
template <typename Problem>
struct LinearizationAt
{
    typename Problem::template OutputVector<typename Problem::Scalar> mean;  ///< the output at the means
    typename Problem::JacobianMatrix jacobian;  ///< output differences by joint input differences
};

/** The linear core's last step: normalizes the output mean of \a result where it is, in the
 * LinearizationAt a linear method returns (decisions.md [borrowed-intermediates]). Its mean and its Jacobian over the
 * joint input then give \f$ \Sigma_{yy} = J \Sigma J^T \f$ and \f$ \Sigma_{xy} = \Sigma J^T \f$.
 */
template <typename Problem>
void
normalizeLinearization(Problem const & problem, LinearizationAt<Problem> & result)
{
    normalizeValues(problem.outputSpace(), result.mean);
}

/** Whether the function of \a Problem returns its Jacobian with its value (see WithJacobian). */
template <typename Problem>
inline constexpr bool returnsJacobian = isWithJacobian<
    std::remove_cvref_t<decltype(std::declval<Problem const &>().template returned<typename Problem::Scalar>(
        std::declval<typename Problem::template InputVector<typename Problem::Scalar> const &>()
    ))>>;

template <typename Problem, typename Returned>
[[nodiscard]] LinearizationAt<Problem>
linearizeReturnedFrom(Problem const & problem, Returned returned);

/** A linear method for a function that returns its Jacobian: one call at the means, its value
 * the mean and its blocks, one per uncertain input (or per argument, from an internal wrapper),
 * placed in the joint Jacobian, which they cover (decisions.md [returned-jacobians]).
 */
template <typename Problem>
[[nodiscard]] LinearizationAt<Problem>
linearizeReturned(Problem const & problem)
{
    using Scalar = typename Problem::Scalar;
    return linearizeReturnedFrom(problem, problem.template returned<Scalar>(problem.mean()));
}

/** linearizeReturned() of \a problem from \a returned, what its function returns at the means: given
 * where a batch of points evaluated the function before (decisions.md [batched-functions]).
 */
template <typename Problem, typename Returned>
[[nodiscard]] LinearizationAt<Problem>
linearizeReturnedFrom(Problem const & problem, Returned returned)
{
    using JacobianMatrix = typename Problem::JacobianMatrix;
    using Blocks = decltype(returned.jacobian);
    auto result = LinearizationAt<Problem>{
        std::move(returned.value),
        JacobianMatrix(problem.outputDifferenceSize(), problem.inputDifferenceSize())
    };
    EMRYS_FILTER_ASSERT(
        result.mean.size() == valueDimension(problem.outputSpace()) && "the output does not fit the output space"
    );
    problem.forEachUncertain([&]<std::size_t I>(auto const & input) {
        auto const & block = [&]() -> auto const & {
            if constexpr (isArgumentJacobians<Blocks>)
            {
                return std::get<I>(returned.jacobian.blocks);
            }
            else
            {
                return jacobianBlock<Problem::ArgInfo::ordinal[I]>(returned.jacobian);
            }
        }();
        EMRYS_FILTER_ASSERT(block.rows() == problem.outputDifferenceSize() && block.cols() == input.differenceDimension() &&
                        "a Jacobian block must have a row per output difference coordinate and a column per input "
                        "difference coordinate");
        result.jacobian.middleCols(problem.differenceOffset(I), input.differenceDimension()) = block;
    });
    normalizeLinearization(problem, result);
    return result;
}

/** Differentiates \a f at the means with respect to the joint difference \f$ \delta \f$, at
 * \f$ \mu \boxplus \delta \f$ (see Transform::stepInputs()), and its output as the difference
 * from its value at the means in a space with its own minus().
 */
template <typename Problem>
[[nodiscard]] LinearizationAt<Problem>
linearizeByAutoDiff(Problem const & problem)
{
    using Scalar = typename Problem::Scalar;
    using Dual = DualOf<Problem>;
    using OutputSpace = typename Problem::OutputSpaceType;
    Eigen::Index const n = problem.inputDifferenceSize();
    typename Problem::template InputVector<Scalar> const mu{problem.mean()};
    typename Problem::template InputDifferenceVector<Dual> delta;
    delta.resize(n);
    for (Eigen::Index i = 0; i < n; ++i)
    {
        delta(i) = Dual{Scalar(0), int(n), int(i)};
    }
    typename Problem::template InputVector<Dual> const x{problem.stepInputs(mu.template cast<Dual>(), delta)};
    typename Problem::template OutputVector<Dual> const y{problem.template evaluate<Dual>(x)};

    auto result = LinearizationAt<Problem>{
        Problem::template OutputVector<Scalar>::Zero(y.size()),
        Problem::JacobianMatrix::Zero(problem.outputDifferenceSize(), n)
    };
    for (Eigen::Index r = 0; r < y.size(); ++r)
    {
        result.mean(r) = y(r).value();
    }
    auto const readDerivatives = [&](auto const & deviation) {
        EMRYS_FILTER_ASSERT(deviation.size() == result.jacobian.rows());
        for (Eigen::Index r = 0; r < deviation.size(); ++r)
        {
            // An output that does not depend on the inputs may carry no derivatives at all.
            if (deviation(r).derivatives().size() > 0)
            {
                result.jacobian.row(r) = deviation(r).derivatives().transpose();
            }
        }
    };
    // Read from y itself where the output space has no minus(), rather than from a copy of it.
    if constexpr (HasMinus<OutputSpace>)
    {
        readDerivatives(
            typename Problem::template OutputDifferenceVector<Dual>{
                Emrys::minus(problem.outputSpace(), y, result.mean.template cast<Dual>())
            }
        );
    }
    else
    {
        readDerivatives(y);
    }
    normalizeLinearization(problem, result);
    return result;
}

/** The Linearized method: the Jacobian \a f returns, or by automatic differentiation. */
template <typename Problem>
[[nodiscard]] LinearizationAt<Problem>
linearizeAt(methods::Linearized const &, Problem const & problem)
{
    if constexpr (returnsJacobian<Problem>)
    {
        return linearizeReturned(problem);
    }
    else
    {
        static_assert(
            returnsDuals<Problem>,
            "methods::linearized() differentiates f automatically, so f must take its uncertain inputs as const auto& "
            "and build its result with their scalar, which it may take as its template parameter, "
            "[]<typename T>(auto const & x), or write its Jacobian, writesJacobians()"
        );
        if constexpr (returnsDuals<Problem>)
        {
            return linearizeByAutoDiff(problem);
        }
        else
        {
            std::unreachable();
        }
    }
}

/** A linear method's result, the Jacobian form (decisions.md [linearization-forms]): its mean and its Jacobian
 * over the joint input, from linearizeAt(), which Transform::assemble() splits by input.
 */
template <typename Method, typename Problem>
    requires isLinearMethod<Method>
[[nodiscard]] LinearizationAt<Problem>
transformResult(Method const & method, Problem const & problem)
{
    return linearizeAt(method, problem);
}

/** What SecondOrder makes of a function, the Jacobian form with what a linear method leaves out
 * (decisions.md [second-order-methods]): the output mean moved by the quadratic terms' mean,
 * \f$ \tfrac12 \operatorname{tr}(H_k \Sigma) \f$ along each output difference coordinate \f$ k \f$, the Jacobian, and
 * \f$ \Omega \f$, the quadratic terms' covariance, which no input explains.
 */
template <typename Problem>
struct SecondOrderAt : LinearizationAt<Problem>
{
    typename Problem::OutputMatrix unexplained;  ///< \f$ \Omega \f$, symmetric
};

/** \returns the SecondOrderAt of \a problem from \a expansion, its function's SecondOrderExpansion at the
 * means: with \f$ B_k = H_k \Sigma \f$ for the joint covariance \f$ \Sigma \f$, the mean
 * \f$ f(\mu) \boxplus \tfrac12 [\operatorname{tr} B_k]_k \f$ and \f$ \Omega_{kl} = \tfrac12 \operatorname{tr}(B_k B_l)
 * \f$, the sum of the products of \f$ B_k \f$ with the transpose of \f$ B_l \f$, element by element, so that a singular
 * \f$ \Sigma \f$, as a sure coordinate gives, needs no factor (\ref Sarkka2013 "Särkkä (2013)", Algorithm 5.3).
 */
template <typename Problem, typename Expansion>
[[nodiscard]] SecondOrderAt<Problem>
secondOrderMoments(Problem const & problem, Expansion const & expansion)
{
    using Scalar = typename Problem::Scalar;
    using InputMatrix = typename Problem::InputMatrix;
    using OutputMatrix = typename Problem::OutputMatrix;
    using Shift = typename Problem::template OutputDifferenceVector<Scalar>;
    using Products = typename Expansion::HessiansMatrix;
    Eigen::Index const n = problem.inputDifferenceSize();
    Eigen::Index const m = problem.outputDifferenceSize();
    InputMatrix const covariance = problem.covarianceLower();
    // B_k = H_k Sigma, a square block per output difference coordinate, stacked as the Hessians are.
    Products products(m * n, n);
    Shift shift(m);
    for (Eigen::Index k = 0; k < m; ++k)
    {
        products.middleRows(k * n, n).noalias() = multiply(expansion.hessian(k), covariance);
        shift(k) = products.middleRows(k * n, n).trace() / Scalar(2);
    }
    OutputMatrix unexplained(m, m);
    for (Eigen::Index k = 0; k < m; ++k)
    {
        for (Eigen::Index l = 0; l <= k; ++l)
        {
            Scalar const product =
                products.middleRows(k * n, n).cwiseProduct(products.middleRows(l * n, n).transpose()).sum() / Scalar(2);
            unexplained(k, l) = product;
            unexplained(l, k) = product;
        }
    }
    auto result = SecondOrderAt<Problem>{
        {typename Problem::template OutputVector<Scalar>{Emrys::plus(problem.outputSpace(), expansion.value(), shift)},
         typename Problem::JacobianMatrix{expansion.jacobian()}},
        std::move(unexplained)
    };
    normalizeLinearization(problem, result);
    return result;
}

/** The SecondOrder method's result (decisions.md [second-order-methods]): its function's expansion at the
 * means from the method's source (expandAt()), and the moments of the quadratic terms under the inputs'
 * %Gaussian (secondOrderMoments()), which Transform::assemble() takes in the Jacobian form with
 * \f$ \Omega \f$ unexplained.
 */
template <typename Source, typename Problem>
[[nodiscard]] SecondOrderAt<Problem>
transformResult(methods::SecondOrder<Source> const & method, Problem const & problem)
{
    static_assert(
        expandsBy<Source, Problem>,
        "methods::secondOrder() differentiates f twice automatically, so f must take its uncertain inputs as const "
        "auto& and build its result with their scalar, []<typename T>(auto const & x); or write its Hessians, given "
        "writesHessians(); or be differenced, secondOrder(sigmaPointDifferences()) or secondOrder(finiteDifferences())"
    );
    if constexpr (expandsBy<Source, Problem>)
    {
        return secondOrderMoments(problem, expandAt(method.source, problem));
    }
    else
    {
        return {};
    }
}

/** The number of unordered pairs \f$ i \le j \f$ of \a n coordinates, \f$ n (n + 1) / 2 \f$, or Eigen::Dynamic. */
template <int N>
inline constexpr int pairCount = N == Eigen::Dynamic ? Eigen::Dynamic : N * (N + 1) / 2;

/** SecondOrder's moments in the root form (decisions.md [second-order-methods]), which a square-root or U-D
 * form stacks with its noise's root and triangularizes: the mean of SecondOrderAt, \f$ J L \f$ for a root
 * \f$ L \f$ of the joint covariance, and a factor \f$ M \f$ of \f$ \Omega = M M^T \f$ with a column per pair
 * \f$ i \le j \f$ of \f$ L \f$'s columns, so that the output covariance \f$ J L L^T J^T + M M^T \f$ is never
 * formed. With \f$ A_k = L^T H_k L \f$, \f$ \Omega_{kl} = \tfrac12 \operatorname{tr}(A_k A_l) =
 * \tfrac12 \sum_{i, j} A_k(i, j) A_l(i, j) \f$, so row \f$ k \f$ of \f$ M \f$ is \f$ A_k(i, i) / \sqrt 2 \f$
 * in the column of pair \f$ (i, i) \f$ and \f$ A_k(i, j) \f$ in that of \f$ (i, j) \f$, \f$ i < j \f$.
 */
template <typename Problem>
struct SecondOrderRootAt
{
    typename Problem::template OutputVector<typename Problem::Scalar> mean;  ///< the output mean, normalized

    /// \f$ J L \f$: a row per output difference coordinate, a column per column of \f$ L \f$
    typename Problem::template OutputDeviations<> explained;

    /// \f$ M \f$, with \f$ \Omega = M M^T \f$
    typename Problem::
        template OutputDeviations<pairCount<Problem::InputDifferenceSize>, pairCount<Problem::InputDifferenceMaxSize>>
            unexplained;
};

/** \returns the SecondOrderRootAt of \a problem by \a method, from a root \a root of its joint covariance:
 * the method's expansion of the function at the means (expandAt()) and its moments in that root.
 */
template <typename Source, typename Problem, typename Root>
[[nodiscard]] SecondOrderRootAt<Problem>
secondOrderRoot(methods::SecondOrder<Source> const & method, Problem const & problem, Root const & root)
{
    static_assert(
        expandsBy<Source, Problem>,
        "methods::secondOrder() differentiates f twice automatically, so f must take its uncertain inputs as const "
        "auto& and build its result with their scalar, []<typename T>(auto const & x); or write its Hessians, given "
        "writesHessians(); or be differenced, secondOrder(sigmaPointDifferences()) or secondOrder(finiteDifferences())"
    );
    using Scalar = typename Problem::Scalar;
    using Result = SecondOrderRootAt<Problem>;
    using InputMatrix = typename Problem::InputMatrix;
    using Shift = typename Problem::template OutputDifferenceVector<Scalar>;
    Eigen::Index const n = problem.inputDifferenceSize();
    Eigen::Index const m = problem.outputDifferenceSize();
    EMRYS_FILTER_ASSERT(root.rows() == n && root.cols() == n && "a root of the joint covariance is square over it");
    if constexpr (expandsBy<Source, Problem>)
    {
        auto const expansion = expandAt(method.source, problem);
        auto result = Result{};
        result.explained.noalias() = multiply(expansion.jacobian(), root);
        result.unexplained.resize(m, n * (n + 1) / 2);
        Shift shift(m);
        Scalar const halfRoot = Scalar(1) / std::sqrt(Scalar(2));
        for (Eigen::Index k = 0; k < m; ++k)
        {
            InputMatrix const halfway = multiply(expansion.hessian(k), root);
            InputMatrix const a = multiply(root.transpose(), halfway);
            shift(k) = a.trace() / Scalar(2);
            Eigen::Index column = 0;
            for (Eigen::Index j = 0; j < n; ++j)
            {
                result.unexplained(k, column++) = halfRoot * a(j, j);
                for (Eigen::Index i = j + 1; i < n; ++i)
                {
                    result.unexplained(k, column++) = (a(i, j) + a(j, i)) / Scalar(2);
                }
            }
        }
        result.mean = Emrys::plus(problem.outputSpace(), expansion.value(), shift);
        normalizeValues(problem.outputSpace(), result.mean);
        return result;
    }
    else
    {
        return {};
    }
}

/** An Iterated method in a transform, refused at compile time: a transform has no posterior to
 * relinearize at (decisions.md [iterated-update]).
 */
template <typename Method, typename Scalar, typename Problem>
[[nodiscard]] typename Problem::RootResult
transformResult(methods::Iterated<Method, Scalar> const & /*method*/, Problem const & /*problem*/)
{
    static_assert(
        sizeof(Method) == 0,
        "Iterated is a measurement update's method: a transform or a propagation has no posterior to relinearize at, "
        "and an update given a block does not support it yet; use its inner method there"
    );
    return {};
}

/** Weights of the \f$ 2n + 1 \f$ sigma points of an unscented transform over \a n coordinates. */
template <typename Scalar>
struct SigmaWeights
{
    Scalar scale;      ///< \f$ \sqrt{n + \lambda} \f$: the points' distance from the center, in roots
    Scalar center;     ///< mean weight of the center point
    Scalar centerCov;  ///< covariance weight of the center point
    Scalar point;      ///< weight of every other point
};

/** The sigma-point weights of the UnscentedRule \a Rule over \a N coordinates, from its parameters
 * there, computed by the compiler in \c double as sigmaWeights() computes them at run time, and
 * held as \a Scalar constants (takesDoubleConstants).
 */
template <typename Scalar, UnscentedRule Rule, int N>
[[nodiscard]] consteval SigmaWeights<Scalar>
unscentedWeights()
{
    if constexpr (N == 0)
    {
        return SigmaWeights<Scalar>{Scalar(0), Scalar(1), Scalar(1), Scalar(0)};
    }
    else
    {
        constexpr double n = N;
        constexpr UnscentedParams<double> params = Rule::template params<double>(N);
        constexpr double alphaSquared = params.alpha * params.alpha;
        constexpr double lambda = alphaSquared * (n + params.kappa) - n;
        static_assert(n + lambda > 0, "the sigma-point spread must be positive");
        constexpr double center = lambda / (n + lambda);
        return SigmaWeights<Scalar>{
            Scalar(compileTimeSqrt(n + lambda)),
            Scalar(center),
            Scalar(center + 1 - alphaSquared + params.beta),
            Scalar(1 / (2 * (n + lambda)))
        };
    }
}

/** \returns the sigma-point weights of \a method over \a n coordinates; over none, the center
 * alone. The weights are those of \ref Julier2004 "Julier and Uhlmann (2004)", as given in
 * \ref Sarkka2013 "Särkkä (2013)", §5.5, equations (5.74) to (5.77):
 * \f$ W_0^m = \lambda / (n + \lambda) \f$, \f$ W_0^c = W_0^m + 1 - \alpha^2 + \beta \f$, and
 * \f$ W_i = 1 / (2 (n + \lambda)) \f$ otherwise, with the parameters the rule gives over \a n. Over
 * a number of coordinates \a N fixed at compile time they are the constants unscentedWeights() for
 * a scalar that takes them; otherwise the rule's parameters and the weights are computed at run
 * time in \a Scalar.
 */
template <typename Scalar, int N, UnscentedRule Rule>
[[nodiscard]] SigmaWeights<Scalar>
sigmaWeights(Rule const & /*method*/, Eigen::Index n)
{
    if constexpr (N != Eigen::Dynamic && takesDoubleConstants<Scalar>)
    {
        EMRYS_FILTER_ASSERT(n == N);
        return unscentedWeights<Scalar, Rule, N>();
    }
    else
    {
        if (n == 0)
        {
            return {Scalar(0), Scalar(1), Scalar(1), Scalar(0)};
        }
        UnscentedParams<Scalar> const params = Rule::template params<Scalar>(n);
        Scalar const alphaSquared = params.alpha * params.alpha;
        Scalar const lambda = alphaSquared * (Scalar(n) + params.kappa) - Scalar(n);
        EMRYS_FILTER_ASSERT(Scalar(n) + lambda > Scalar(0) && "the sigma-point spread must be positive");
        Scalar const center = lambda / (Scalar(n) + lambda);
        return {
            Eigen::numext::sqrt(Scalar(n) + lambda),
            center,
            center + Scalar(1) - alphaSquared + params.beta,
            Scalar(1) / (Scalar(2) * (Scalar(n) + lambda))
        };
    }
}

/** The whitened cross-covariance \f$ \Psi \f$ of a set of unit points with the output: a row per
 * coordinate of the points, \a Rows of them, at most \a MaxRows, and a column per output difference.
 */
template <typename Problem, int Rows, int MaxRows>
using WhitenedOf =
    MatrixOf<typename Problem::Scalar, Rows, Problem::OutputDifferenceSize, MaxRows, Problem::OutputDifferenceMaxSize>;

/** Output moments of the sigma points as the parts of OutputWithCross, and the deviations about the
 * mean that give them: the square-root forms triangularize the deviations in place of the covariance
 * (decisions.md [gaussian-forms]).
 */
template <typename Problem, typename Deviations>
struct SigmaMoments
{
    typename Problem::template OutputVector<typename Problem::Scalar> mean;  ///< the weighted tangent-space mean

    /// \f$ \Psi \f$, a row per axis of the root
    WhitenedOf<Problem, Deviations::ColsAtCompileTime, Deviations::MaxColsAtCompileTime> whitened;

    typename Problem::OutputMatrix unexplained;  ///< \f$ \Omega \f$, the covariance of the fit's residuals
    Deviations plus;                             ///< the plus points' deviations from the mean
    Deviations minus;                            ///< the minus points' deviations from the mean
    typename Problem::template OutputDifferenceVector<typename Problem::Scalar> center;  ///< the center point's
};

/** \returns the moments of the outputs at the center point, \a center, and at the points either
 * side of it, \a plus and \a minus: a tangent-space mean about the center point, then deviations
 * about that mean, and the parts of their covariance (decisions.md [linearization-forms]). The unit points are
 * \f$ \pm \sqrt{n + \lambda} \, e_j \f$ and the center, so \f$ \Psi \f$'s row \f$ j \f$ is
 * \f$ W \sqrt{n + \lambda} (\Delta_j^+ - \Delta_j^-)^T \f$, and the residual of each pair is its mean
 * deviation \f$ (\Delta_j^+ + \Delta_j^-) / 2 \f$ and of the center its deviation, each of the
 * curvature's size, so that \f$ \Omega \f$ is recovered by no subtraction. A root's zero column
 * moves neither point of its pair, so its row of \f$ \Psi \f$ is zero.
 */
template <typename Problem, typename Samples>
[[nodiscard]] auto
sigmaMoments(
    Problem const & problem,
    SigmaWeights<typename Problem::Scalar> const & weights,
    typename Problem::template OutputVector<typename Problem::Scalar> const & center,
    Samples const & plusPoints,
    Samples const & minusPoints
)
{
    using Scalar = typename Problem::Scalar;
    using OutputVector = typename Problem::template OutputVector<Scalar>;
    using OutputDeviations =
        typename Problem::template OutputDeviations<Samples::ColsAtCompileTime, Samples::MaxColsAtCompileTime>;
    auto const & space = problem.outputSpace();
    OutputDeviations plusDeviations = Emrys::minus(space, plusPoints, center);
    OutputDeviations minusDeviations = Emrys::minus(space, minusPoints, center);
    OutputVector mean =
        Emrys::plus(space, center, weights.point * (plusDeviations.rowwise().sum() + minusDeviations.rowwise().sum()));

    typename Problem::template OutputDifferenceVector<Scalar> const centerDeviation = Emrys::minus(space, center, mean);
    plusDeviations = Emrys::minus(space, plusPoints, mean);
    minusDeviations = Emrys::minus(space, minusPoints, mean);

    using Result = SigmaMoments<Problem, OutputDeviations>;
    OutputDeviations const residual = Scalar(0.5) * (plusDeviations + minusDeviations);
    auto whitened = internal::plainFrom<decltype(Result::whitened)>(
        (weights.point * weights.scale) * (plusDeviations - minusDeviations).transpose()
    );
    auto unexplained = internal::plainFrom<typename Problem::OutputMatrix>(
        weights.centerCov * centerDeviation * centerDeviation.transpose()
    );
    if constexpr (Samples::ColsAtCompileTime != 0)
    {
        // A product over no points has an inner size of zero, which MSVC's Eigen refuses to block.
        unexplained.noalias() += (Scalar(2) * weights.point) * multiply(residual, residual.transpose());
    }
    internal::symmetrize(unexplained);
    return Result{
        std::move(mean),
        std::move(whitened),
        std::move(unexplained),
        std::move(plusDeviations),
        std::move(minusDeviations),
        centerDeviation
    };
}

/** What a sigma-point method gives a square-root form (decisions.md [gaussian-forms]): the output mean, and
 * a rectangular root of the output covariance before any noise, the weighted deviations of the
 * \f$ 2L \f$ points either side of the mean and then the center point's, each scaled by the square
 * root of its weight. The center point's covariance weight may be negative, and then its column
 * is scaled by the root of its magnitude and must be subtracted rather than added. A point set's
 * root has a column per point, in the set's order, and no negative weight.
 */
template <
    typename Problem,
    int Points_ =
        Problem::InputDifferenceSize == Eigen::Dynamic ? Eigen::Dynamic : 2 * Problem::InputDifferenceSize + 1,
    int MaxPoints_ =
        Problem::InputDifferenceMaxSize == Eigen::Dynamic ? Eigen::Dynamic : 2 * Problem::InputDifferenceMaxSize + 1>
struct SigmaRoot
{
    /// the deviations' columns: for Unscented, the plus points, the minus points, then the center
    static constexpr int Points = Points_;

    /// a bound on them
    static constexpr int MaxPoints = MaxPoints_;

    /// the root's type
    using RootMatrix = typename Problem::template OutputDeviations<Points, MaxPoints>;

    typename Problem::template OutputVector<typename Problem::Scalar> mean;  ///< the weighted tangent-space mean
    RootMatrix root;  ///< the weighted deviations, \f$ R R^T \f$ the covariance when the center weight is not negative
    bool centerNegative = false;  ///< whether the center's column is to be subtracted
};

/** \a f's outputs at an unscented transform's sigma points: at the center, and at the points either
 * side of it along each column of the spread.
 */
template <typename Problem>
struct SigmaOutputs
{
    typename Problem::template OutputVector<typename Problem::Scalar> center;  ///< at the center
    typename Problem::template OutputSamples<> plus;   ///< at \f$ \mu \boxplus S_j \f$, one per column
    typename Problem::template OutputSamples<> minus;  ///< at \f$ \mu \boxplus (-S_j) \f$, one per column
};

/** \a f's outputs at an unscented transform's sigma points, a column per point in sigmaPointAt()'s
 * order: \f$ 2n + 1 \f$ of them over \f$ n \f$ coordinates.
 */
template <typename Problem>
using SigmaSamples = typename Problem::template OutputSamples<
    Problem::InputDifferenceSize == Eigen::Dynamic ? Eigen::Dynamic : 2 * Problem::InputDifferenceSize + 1,
    Problem::InputDifferenceMaxSize == Eigen::Dynamic ? Eigen::Dynamic : 2 * Problem::InputDifferenceMaxSize + 1>;

/** \returns sigma point \a k of the mean \a mu spread by \a spread, \f$ S \f$: the center for
 * \a k = 0, then \f$ \mu \boxplus S_j \f$ and \f$ \mu \boxplus (-S_j) \f$ for each column \a j in turn
 */
template <typename Problem, typename Spread>
[[nodiscard]] typename Problem::template InputVector<typename Problem::Scalar>
sigmaPointAt(
    Problem const & problem,
    typename Problem::template InputVector<typename Problem::Scalar> const & mu,
    Spread const & spread,
    Eigen::Index k
)
{
    if (k == 0)
    {
        return mu;
    }
    Eigen::Index const j = (k - 1) / 2;
    return k % 2 == 1 ? problem.plusInputs(mu, spread.col(j)) : problem.plusInputs(mu, -spread.col(j));
}

/** \returns \a outputs, the function's values at the sigma points in sigmaPointAt()'s order, split
 * into the center's and the plus and minus points' over \a n columns of the spread
 */
template <typename Problem>
[[nodiscard]] SigmaOutputs<Problem>
sigmaOutputsOf(SigmaSamples<Problem> const & outputs, Eigen::Index n)
{
    constexpr int N = Problem::InputDifferenceSize;
    auto result = SigmaOutputs<Problem>{};
    result.center = outputs.col(0);
    // Sized by resize(), since braces would set the coefficients of a fixed-size vector.
    result.plus.resize(outputs.rows(), n);
    result.minus.resize(outputs.rows(), n);
    // Over no coordinates there are no plus and minus points, at compile time.
    if constexpr (N != 0)
    {
        for (Eigen::Index j = 0; j < n; ++j)
        {
            result.plus.col(j) = outputs.col(1 + 2 * j);
            result.minus.col(j) = outputs.col(2 + 2 * j);
        }
    }
    return result;
}

/** \returns \a f's outputs at the mean \a mu and at \f$ \mu \boxplus \pm S_j \f$ for each column of
 * \a spread, \f$ S \f$, in one evaluation of the points (Transform::evaluateEach()): the center
 * first, then the two points of each column in turn, the order in which a function that is not
 * batched is called
 */
template <typename Problem, typename Spread>
[[nodiscard]] SigmaOutputs<Problem>
evaluateSigmaPoints(
    Problem const & problem,
    typename Problem::template InputVector<typename Problem::Scalar> const & mu,
    Spread const & spread
)
{
    Eigen::Index const n = spread.cols();
    auto outputs = internal::uninitialized<SigmaSamples<Problem>>();
    problem.evaluateEach(
        2 * n + 1,
        [&](Eigen::Index k) {
            return sigmaPointAt(problem, mu, spread, k);
        },
        outputs
    );
    return sigmaOutputsOf<Problem>(outputs, n);
}

/** \returns an UnscentedRule's result from the root \a root that spread its points and \a outputs, the
 * function's values there: sigmaMoments() in the root form, \f$ S \f$, \f$ \Psi \f$, and \f$ \Omega \f$
 */
template <typename Problem, typename Root>
[[nodiscard]] typename Problem::RootResult
sigmaResultFrom(
    Problem const & problem,
    SigmaWeights<typename Problem::Scalar> const & weights,
    Root && root,
    SigmaOutputs<Problem> const & outputs
)
{
    using Scalar = typename Problem::Scalar;
    auto moments = sigmaMoments(problem, weights, outputs.center, outputs.plus, outputs.minus);
    if constexpr (Problem::KeepsSecondDifferences)
    {
        // The deviations are about the mean, which the second differences don't depend on.
        typename Problem::JacobianMatrix second = Scalar(0.5) * (moments.plus + moments.minus);
        second.colwise() -= moments.center;
        return {
            std::move(moments.mean),
            typename Problem::InputMatrix(std::forward<Root>(root)),
            typename Problem::CrossMatrix{std::move(moments.whitened)},
            std::move(moments.unexplained),
            std::move(second)
        };
    }
    else
    {
        return {
            std::move(moments.mean),
            typename Problem::InputMatrix(std::forward<Root>(root)),
            typename Problem::CrossMatrix{std::move(moments.whitened)},
            std::move(moments.unexplained)
        };
    }
}

/** \returns transformRoot()'s result by an UnscentedRule with \a weights from \a outputs, the function's
 * values at its sigma points: the weighted mean and the weighted deviations
 */
template <typename Problem>
[[nodiscard]] SigmaRoot<Problem>
sigmaRootFrom(
    Problem const & problem,
    SigmaWeights<typename Problem::Scalar> const & weights,
    SigmaOutputs<Problem> const & outputs
)
{
    using Scalar = typename Problem::Scalar;
    using Result = SigmaRoot<Problem>;
    Eigen::Index const n = problem.inputDifferenceSize();
    auto moments = sigmaMoments(problem, weights, outputs.center, outputs.plus, outputs.minus);
    Eigen::Index const m = problem.outputDifferenceSize();
    Scalar const pointRoot = Eigen::numext::sqrt(weights.point);
    Scalar const centerRoot = Eigen::numext::sqrt(Eigen::numext::abs(weights.centerCov));
    typename Result::RootMatrix root(m, 2 * n + 1);
    root.leftCols(n) = pointRoot * moments.plus;
    root.middleCols(n, n) = pointRoot * moments.minus;
    root.col(2 * n) = centerRoot * moments.center;
    return Result{std::move(moments.mean), std::move(root), weights.centerCov < Scalar(0)};
}

/** An UnscentedRule's sigma points over a root of the joint covariance (Transform::root()),
 * kept as weighted deviations rather than summed into a covariance (see SigmaRoot). The points
 * and the mean are those of transformResult(); the square-root unscented filter of
 * \ref VanDerMerwe2001 "van der Merwe and Wan (2001)" triangularizes them.
 */
template <UnscentedRule Rule, typename Problem, typename A = OwnAxes>
[[nodiscard]] SigmaRoot<Problem>
transformRoot(Rule const & method, Problem const & problem, A const & axes = {})
{
    using Scalar = typename Problem::Scalar;
    Eigen::Index const n = problem.inputDifferenceSize();
    SigmaWeights<Scalar> const weights = sigmaWeights<Scalar, Problem::InputDifferenceSize>(method, n);

    typename Problem::template InputVector<Scalar> const mu{problem.mean()};
    typename Problem::InputMatrix const spread = weights.scale * problem.root(axes);
    return sigmaRootFrom(problem, weights, evaluateSigmaPoints(problem, mu, spread));
}

/** The last stage of transformRoot() by an UnscentedRule, where a staged step evaluated its points with
 * other transforms' (evaluatePointsForEach(), decisions.md [batched-functions]): its result from \a given,
 * the function's values at the points preparePoints() gave, a column per point in its order.
 * transformRoot()'s to within rounding, since it copies the outputs into the matrices that would have held them and
 * goes on as it does. The root that spread the points is not read.
 */
template <UnscentedRule Rule, typename Problem, typename Root, typename Given>
[[nodiscard]] SigmaRoot<Problem>
finishRoot(Rule const & method, Problem const & problem, Root const & /*root*/, Given const & given)
{
    using Scalar = typename Problem::Scalar;
    Eigen::Index const n = problem.inputDifferenceSize();
    SigmaWeights<Scalar> const weights = sigmaWeights<Scalar, Problem::InputDifferenceSize>(method, n);
    SigmaSamples<Problem> const outputs = given;
    return sigmaRootFrom(problem, weights, sigmaOutputsOf<Problem>(outputs, n));
}

/** An UnscentedRule's method, Unscented's: \a f at the mean and at \f$ \mu \boxplus \pm \sqrt{n + \lambda} \, S_j \f$
 * for each column of a root \f$ S \f$ of the joint covariance, then sigmaMoments(), in the root form:
 * \f$ S \f$, \f$ \Psi \f$, and \f$ \Omega \f$.
 */
template <UnscentedRule Rule, typename Problem, typename A = OwnAxes>
[[nodiscard]] typename Problem::RootResult
transformResult(Rule const & method, Problem const & problem, A const & axes = {})
{
    using Scalar = typename Problem::Scalar;
    Eigen::Index const n = problem.inputDifferenceSize();
    SigmaWeights<Scalar> const weights = sigmaWeights<Scalar, Problem::InputDifferenceSize>(method, n);

    typename Problem::template InputVector<Scalar> const mu{problem.mean()};
    typename Problem::InputMatrix root = problem.root(axes);
    typename Problem::InputMatrix const spread = weights.scale * root;
    return sigmaResultFrom(problem, weights, std::move(root), evaluateSigmaPoints(problem, mu, spread));
}

/** \returns the number of points an UnscentedRule spreads over \a problem's joint input: \f$ 2n + 1 \f$ */
template <UnscentedRule Rule, typename Problem>
[[nodiscard]] Eigen::Index
stagedPointCount(Rule const & /*method*/, Problem const & problem)
{
    return 2 * problem.inputDifferenceSize() + 1;
}

/** The number of columns of a divided-difference method's factor of the unexplained covariance over \a N
 * coordinates: \a N for DD2, a column of \f$ S^{(2)} \f$ per column of the root, and none for DD1.
 */
template <int Order, int N>
inline constexpr int secondDifferenceColumns = Order == 2 ? N : 0;

/** A DividedDifference method's moments in the root form (decisions.md [divided-difference-methods]), which
 * transformResult() returns as the sigma-point methods' result and a square-root or U-D form stacks with its
 * noise's root and triangularizes: the mean, \f$ S^{(1)} \f$ with \f$ \Sigma_y = S^{(1)} S^{(1)T} + S^{(2)}
 * S^{(2)T} \f$ and \f$ \Sigma_{xy} = L S^{(1)T} \f$ for the root \f$ L \f$ that spread the points, and
 * \f$ S^{(2)} \f$, which DD1 does not have (\ref Norgaard2000 "Nørgaard, Poulsen, and Ravn (2000)").
 */
template <typename Problem, int Order>
struct DividedDifferenceRootAt
{
    typename Problem::template OutputVector<typename Problem::Scalar> mean;  ///< the output mean, normalized

    /// \f$ S^{(1)} \f$: a row per output difference coordinate, a column per column of \f$ L \f$
    typename Problem::template OutputDeviations<> explained;

    /// \f$ S^{(2)} \f$: a column per column of \f$ L \f$ for DD2, none for DD1
    typename Problem::template OutputDeviations<
        secondDifferenceColumns<Order, Problem::InputDifferenceSize>,
        secondDifferenceColumns<Order, Problem::InputDifferenceMaxSize>>
        unexplained;

    /// \f$ \tfrac12 (d_{+j} + d_{-j}) \f$, a column per column \f$ j \f$ of \f$ L \f$
    typename Problem::JacobianMatrix second;
};

/** \returns the DividedDifferenceRootAt of \a problem by a DividedDifference method of order \a Order with
 * the squared interval \a IntervalSquared, \f$ h^2 \f$, from \a outputs, the function's values at the mean
 * and at \f$ \mu \boxplus \pm h L_j \f$ for each column \f$ j \f$ of a root \f$ L \f$ of its joint
 * covariance: with \f$ d_{\pm j} = f(\mu \boxplus \pm h L_j) \boxminus f(\mu) \f$ the output differences
 * there, \f$ S^{(1)}_j = (d_{+j} - d_{-j}) / (2h) \f$ and \f$ S^{(2)}_j = \sqrt{h^2 - 1} / (2h^2) \, (d_{+j} +
 * d_{-j}) \f$. DD1's mean is \f$ f(\mu) \f$ and DD2's \f$ f(\mu) \boxplus \sum_j (d_{+j} + d_{-j}) / (2h^2)
 * \f$ (\ref Norgaard2004 "Nørgaard, Poulsen, and Ravn (2004)", equations (25), (32), (93), and page 24),
 * the differences taken in the output space, as an unscented transform's deviations are.
 */
template <int Order, double IntervalSquared, typename Problem>
[[nodiscard]] DividedDifferenceRootAt<Problem, Order>
dividedDifferenceRootFrom(
    methods::DividedDifference<Order, IntervalSquared> const & /*method*/,
    Problem const & problem,
    SigmaOutputs<Problem> const & outputs
)
{
    using Scalar = typename Problem::Scalar;
    using Result = DividedDifferenceRootAt<Problem, Order>;
    using Shift = typename Problem::template OutputDifferenceVector<Scalar>;
    constexpr double interval = compileTimeSqrt(IntervalSquared);
    Eigen::Index const n = problem.inputDifferenceSize();
    Eigen::Index const m = problem.outputDifferenceSize();
    auto result = Result{};
    result.explained.resize(m, n);
    result.second.resize(m, n);
    for (Eigen::Index j = 0; j < n; ++j)
    {
        Shift const plus = outputDifference(problem, outputs.plus.col(j), outputs.center);
        Shift const minus = outputDifference(problem, outputs.minus.col(j), outputs.center);
        result.explained.col(j) = (plus - minus) / Scalar(2 * interval);
        result.second.col(j) = (plus + minus) / Scalar(2);
    }
    if constexpr (Order == 2)
    {
        result.unexplained = Scalar(compileTimeSqrt(IntervalSquared - 1) / IntervalSquared) * result.second;
        Shift const shift = result.second.rowwise().sum() / Scalar(IntervalSquared);
        result.mean = Emrys::plus(problem.outputSpace(), outputs.center, shift);
    }
    else
    {
        result.unexplained.resize(m, 0);
        result.mean = outputs.center;
    }
    normalizeValues(problem.outputSpace(), result.mean);
    return result;
}

/** \returns the DividedDifferenceRootAt of \a problem by a DividedDifference method from a root \a root,
 * \f$ L \f$, of its joint covariance: \f$ f \f$ evaluated at the mean and at \f$ \mu \boxplus \pm h L_j \f$,
 * sigmaPointAt()'s points of the spread \f$ h L \f$, and dividedDifferenceRootFrom() of its values there.
 */
template <int Order, double IntervalSquared, typename Problem, typename Root>
[[nodiscard]] DividedDifferenceRootAt<Problem, Order>
dividedDifferenceRoot(
    methods::DividedDifference<Order, IntervalSquared> const & method,
    Problem const & problem,
    Root const & root
)
{
    using Scalar = typename Problem::Scalar;
    [[maybe_unused]] Eigen::Index const n = problem.inputDifferenceSize();
    EMRYS_FILTER_ASSERT(root.rows() == n && root.cols() == n && "a root of the joint covariance is square over it");
    typename Problem::template InputVector<Scalar> const mu{problem.mean()};
    typename Problem::InputMatrix const spread = Scalar(compileTimeSqrt(IntervalSquared)) * root;
    return dividedDifferenceRootFrom(method, problem, evaluateSigmaPoints(problem, mu, spread));
}

/** \returns a DividedDifference method's result from \a root, the root \f$ L \f$ of the joint covariance that
 * spread its points, and \a moments, its DividedDifferenceRootAt there: the root form of the sigma-point methods,
 * with \f$ \Psi = S^{(1)T} \f$, so that \f$ \Sigma_{xy} = L \Psi \f$, and \f$ \Omega = S^{(2)} S^{(2)T} \f$,
 * zero for DD1.
 */
template <typename Problem, int Order, typename Root>
[[nodiscard]] typename Problem::RootResult
dividedDifferenceResultFrom(Problem const & problem, Root && root, DividedDifferenceRootAt<Problem, Order> && moments)
{
    Eigen::Index const m = problem.outputDifferenceSize();
    typename Problem::OutputMatrix unexplained(m, m);
    if constexpr (Order == 2)
    {
        unexplained.noalias() = multiply(moments.unexplained, moments.unexplained.transpose());
    }
    else
    {
        unexplained.setZero();
    }
    typename Problem::CrossMatrix whitened = moments.explained.transpose();
    if constexpr (Problem::KeepsSecondDifferences)
    {
        return {
            std::move(moments.mean),
            typename Problem::InputMatrix(std::forward<Root>(root)),
            std::move(whitened),
            std::move(unexplained),
            std::move(moments.second)
        };
    }
    else
    {
        return {
            std::move(moments.mean),
            typename Problem::InputMatrix(std::forward<Root>(root)),
            std::move(whitened),
            std::move(unexplained)
        };
    }
}

/** A DividedDifference method's result (decisions.md [divided-difference-methods]): dividedDifferenceRoot() over
 * the root \f$ L \f$ of the joint covariance, as dividedDifferenceResultFrom() gives it, which a square-root or U-D
 * form's propagation factors by dividedDifferenceRoot() instead.
 */
template <int Order, double IntervalSquared, typename Problem>
[[nodiscard]] typename Problem::RootResult
transformResult(methods::DividedDifference<Order, IntervalSquared> const & method, Problem const & problem)
{
    typename Problem::InputMatrix root = problem.root();
    auto moments = dividedDifferenceRoot(method, problem, root);
    return dividedDifferenceResultFrom(problem, std::move(root), std::move(moments));
}

/** \returns the number of points a DividedDifference method evaluates over \a problem's joint input: \f$ 2n + 1
 * \f$, as an unscented transform's
 */
template <int Order, double IntervalSquared, typename Problem>
[[nodiscard]] Eigen::Index
stagedPointCount(methods::DividedDifference<Order, IntervalSquared> const & /*method*/, Problem const & problem)
{
    return 2 * problem.inputDifferenceSize() + 1;
}

/** The first stage of transformResult() by a DividedDifference method, as preparePoints() by an UnscentedRule
 * (decisions.md [batched-functions]): gives the joint input at each point \a k, the mean and
 * \f$ \mu \boxplus \pm h L_j \f$ along the input's own root \f$ L \f$, to <tt>put(k, point)</tt>, in
 * sigmaPointAt()'s order. \returns \f$ L \f$, which finishPoints() and finishRootMoments() take with the outputs.
 */
template <int Order, double IntervalSquared, typename Problem, typename Put>
[[nodiscard]] typename Problem::InputMatrix
preparePoints(
    methods::DividedDifference<Order, IntervalSquared> const & /*method*/,
    Problem const & problem,
    Put const & put
)
{
    using Scalar = typename Problem::Scalar;
    Eigen::Index const n = problem.inputDifferenceSize();
    typename Problem::template InputVector<Scalar> const mu{problem.mean()};
    typename Problem::InputMatrix root = problem.root();
    typename Problem::InputMatrix const spread = Scalar(compileTimeSqrt(IntervalSquared)) * root;
    for (Eigen::Index k = 0; k < 2 * n + 1; ++k)
    {
        put(k, sigmaPointAt(problem, mu, spread, k));
    }
    return root;
}

/** The last stage of dividedDifferenceRoot() by a DividedDifference method, where a staged step evaluated its points
 * with other transforms' (evaluatePointsForEach(), decisions.md [batched-functions]): its DividedDifferenceRootAt from
 * \a given, the function's values at the points preparePoints() gave, a column per point in its order.
 * dividedDifferenceRoot()'s to within rounding, over the root that spread them, which is not read.
 */
template <int Order, double IntervalSquared, typename Problem, typename Root, typename Given>
[[nodiscard]] DividedDifferenceRootAt<Problem, Order>
finishRootMoments(
    methods::DividedDifference<Order, IntervalSquared> const & method,
    Problem const & problem,
    Root const & /*root*/,
    Given const & given
)
{
    SigmaSamples<Problem> const outputs = given;
    return dividedDifferenceRootFrom(method, problem, sigmaOutputsOf<Problem>(outputs, problem.inputDifferenceSize()));
}

/** The last stage of transformResult() by a DividedDifference method: its result from the root \a root that
 * preparePoints() returned and the function's values at the points, \a given, a column per point in its order.
 * transformResult()'s, to within rounding.
 */
template <int Order, double IntervalSquared, typename Problem, typename Root, typename Given>
[[nodiscard]] typename Problem::RootResult
finishPoints(
    methods::DividedDifference<Order, IntervalSquared> const & method,
    Problem const & problem,
    Root const & root,
    Given const & given
)
{
    return dividedDifferenceResultFrom(problem, root, finishRootMoments(method, problem, root, given));
}

/** Whether \a Method's moments have a root form of a mean, an explained factor with a column per column of the
 * joint root, and an unexplained factor, which a square-root or U-D form's propagation stacks with its noise's
 * root and triangularizes (rootMoments()): SecondOrder's and a DividedDifference method's.
 */
template <typename Method>
inline constexpr bool factorsMoments = isSecondOrderMethod<Method> || isDividedDifference<Method>;

/** \returns SecondOrder's moments in the root form, secondOrderRoot() (see factorsMoments) */
template <typename Source, typename Problem, typename Root>
[[nodiscard]] auto
rootMoments(methods::SecondOrder<Source> const & method, Problem const & problem, Root const & root)
{
    return secondOrderRoot(method, problem, root);
}

/** \returns a DividedDifference method's moments in the root form, dividedDifferenceRoot() (see factorsMoments) */
template <int Order, double IntervalSquared, typename Problem, typename Root>
[[nodiscard]] auto
rootMoments(
    methods::DividedDifference<Order, IntervalSquared> const & method,
    Problem const & problem,
    Root const & root
)
{
    return dividedDifferenceRoot(method, problem, root);
}

/** The first stage of transformResult() by an UnscentedRule, where a staged step evaluates several
 * transforms' points in one batch (evaluatePointsForEach()): gives the joint input at each sigma point
 * \a k to <tt>put(k, point)</tt>, in sigmaPointAt()'s order. \returns the root that spread them, which
 * finishPoints() takes with the outputs.
 */
template <UnscentedRule Rule, typename Problem, typename A, typename Put>
[[nodiscard]] typename Problem::InputMatrix
preparePoints(Rule const & method, Problem const & problem, A const & axes, Put const & put)
{
    using Scalar = typename Problem::Scalar;
    Eigen::Index const n = problem.inputDifferenceSize();
    SigmaWeights<Scalar> const weights = sigmaWeights<Scalar, Problem::InputDifferenceSize>(method, n);
    typename Problem::template InputVector<Scalar> const mu{problem.mean()};
    typename Problem::InputMatrix root = problem.root(axes);
    typename Problem::InputMatrix const spread = weights.scale * root;
    for (Eigen::Index k = 0; k < 2 * n + 1; ++k)
    {
        put(k, sigmaPointAt(problem, mu, spread, k));
    }
    return root;
}

/** The last stage of transformResult() by an UnscentedRule: its result from the root \a root that
 * preparePoints() returned and the function's values at the points, \a given, a column per point in
 * its order. transformResult()'s to within rounding, since it copies the outputs into the matrix that would have
 * held them and goes on as it does.
 */
template <UnscentedRule Rule, typename Problem, typename Root, typename Given>
[[nodiscard]] typename Problem::RootResult
finishPoints(Rule const & method, Problem const & problem, Root const & root, Given const & given)
{
    using Scalar = typename Problem::Scalar;
    Eigen::Index const n = problem.inputDifferenceSize();
    SigmaWeights<Scalar> const weights = sigmaWeights<Scalar, Problem::InputDifferenceSize>(method, n);
    SigmaSamples<Problem> const outputs = given;
    return sigmaResultFrom(problem, weights, root, sigmaOutputsOf<Problem>(outputs, n));
}

/** \returns the number of points of the point set \a Points over \a n coordinates, a compile-time
 * size: \c Eigen::Dynamic for a dynamic \a n, and the set's pointCount() otherwise, capped one
 * past MaxPointCount. Over no coordinates every set is the mean alone.
 */
template <PointSet Points>
[[nodiscard]] consteval int
pointCount(int n)
{
    if (n == Eigen::Dynamic)
    {
        return Eigen::Dynamic;
    }
    if (n == 0)
    {
        return 1;
    }
    return int(std::min<Eigen::Index>(Points::pointCount(n), MaxPointCount + 1));
}

/** \returns the number of points of the point set \a Points over \a n coordinates, at run time */
template <PointSet Points>
[[nodiscard]] Eigen::Index
pointCountAt(Eigen::Index n)
{
    return n == 0 ? Eigen::Index(1) : Points::pointCount(n);
}

/** The points of a point set over \a N coordinates, at most \a NMax, in the coordinates of a root
 * of the covariance, one per column, with their weights, which serve the mean and the covariance
 * alike and sum to one.
 */
template <typename Scalar, typename Points, int N, int NMax>
struct UnitPoints
{
    static constexpr int Count = pointCount<Points>(N);        ///< the points
    static constexpr int MaxCount = pointCount<Points>(NMax);  ///< a bound on them

    static_assert(
        NMax == Eigen::Dynamic || MaxCount <= std::max(2 * NMax + 2, MaxPointCount),
        "a point set over this many coordinates has more than MaxPointCount (4096) points; declare the "
        "coordinates the model is affine in by affine(), or use a set with fewer points, such as a Gauss-Hermite "
        "rule of a lower order"
    );

    MatrixOf<Scalar, N, Count, NMax, MaxCount> points;  ///< \f$ \xi_j \f$, one per column
    MatrixOf<Scalar, Count, 1, MaxCount, 1> weights;    ///< \f$ w_j \f$
    Eigen::Index reference;  ///< the point of greatest weight, the first of any tie, which the mean is taken about
};

/** \returns the points of the PointSet \a set over \a n coordinates, with their weights and the
 * point the mean is taken about, as its unitPoints() fills them into matrices sized for \a n; over
 * no coordinates the mean alone, one point of weight one
 */
template <typename Scalar, int N, int NMax, PointSet Points>
[[nodiscard]] UnitPoints<Scalar, Points, N, NMax>
unitPoints(Points const & /*set*/, Eigen::Index n)
{
    using Result = UnitPoints<Scalar, Points, N, NMax>;
    Eigen::Index const count = pointCountAt<Points>(n);
    auto result = Result{};
    result.points.resize(n, count);
    result.weights.resize(count);
    result.reference = 0;
    if (n == 0)
    {
        result.weights(0) = Scalar(1);
        return result;
    }
    result.reference = Points::unitPoints(n, result.points, result.weights);
    EMRYS_FILTER_ASSERT(
        result.reference >= 0 && result.reference < count
        && "the point the mean is taken about must be one of the points"
    );
    return result;
}

/** Output moments of a point set's outputs as the parts of OutputWithCross, and their deviations
 * from the mean.
 */
template <typename Problem, typename Deviations, typename Whitened>
struct PointMoments
{
    typename Problem::template OutputVector<typename Problem::Scalar> mean;  ///< the weighted tangent-space mean
    Whitened whitened;                           ///< \f$ \Psi \f$, a row per coordinate of the unit points
    typename Problem::OutputMatrix unexplained;  ///< \f$ \Omega \f$, the covariance of the fit's residuals
    Deviations deviations;                       ///< each point's output's deviation from the mean, one per column
};

/** \returns the moments of the outputs \a outputs of a point set's unit points \a points, with weights
 * \a weights, spread by the root \a root: a tangent-space mean about the output of point \a reference,
 * then the parts of the weighted covariance of the deviations about that mean (decisions.md [linearization-forms]), the
 * regression's \f$ \Psi = \sum_i w_i \xi_i \Delta y_i^T \f$, and the residuals'
 * \f$ \Omega = \sum_i w_i e_i e_i^T \f$ with \f$ e_i = \Delta y_i - \Psi^T \xi_i \f$, whose sum
 * \f$ \Psi^T \Psi + \Omega \f$ the PointSet contract's mean zero and identity covariance make the
 * covariance, with nothing recovered by subtraction.
 *
 * Where \a root has a zero column, as a semidefinite input's does, the points do not move the input
 * along it, so \f$ \Psi \f$'s row there is set to zero, which keeps \f$ \Psi^T \Psi \f$ the explained
 * part, and the residuals take what the outputs moved with that coordinate of the points: a symmetric
 * set's moved nothing, but a set such as the spherical simplex's can.
 */
template <typename Problem, typename Samples, typename Points, typename Weights, typename Root>
[[nodiscard]] auto
pointMoments(
    Problem const & problem,
    Points const & points,
    Weights const & weights,
    Eigen::Index reference,
    Samples const & outputs,
    Root const & root
)
{
    using Scalar = typename Problem::Scalar;
    using OutputVector = typename Problem::template OutputVector<Scalar>;
    using OutputDeviations =
        typename Problem::template OutputDeviations<Samples::ColsAtCompileTime, Samples::MaxColsAtCompileTime>;
    auto const & space = problem.outputSpace();
    OutputVector const center = outputs.col(reference);
    OutputDeviations deviations = Emrys::minus(space, outputs, center);
    typename Problem::template OutputDifferenceVector<Scalar> step;
    step.noalias() = multiply(deviations, weights);
    OutputVector mean = Emrys::plus(space, center, step);
    deviations = Emrys::minus(space, outputs, mean);
    using Whitened = WhitenedOf<Problem, Points::RowsAtCompileTime, Points::MaxRowsAtCompileTime>;
    Whitened whitened = multiply(points * weights.asDiagonal(), deviations.transpose());
    EMRYS_FILTER_ASSERT(root.cols() == whitened.rows() && "the root must have a column per coordinate of the points");
    for (Eigen::Index j = 0; j < root.cols(); ++j)
    {
        if ((root.col(j).array() == Scalar(0)).all())
        {
            whitened.row(j).setZero();
        }
    }
    OutputDeviations residuals = deviations;
    residuals.noalias() -= multiply(whitened.transpose(), points);
    typename Problem::OutputMatrix unexplained = multiply(residuals * weights.asDiagonal(), residuals.transpose());
    internal::symmetrize(unexplained);
    return PointMoments<Problem, OutputDeviations, Whitened>{
        std::move(mean),
        std::move(whitened),
        std::move(unexplained),
        std::move(deviations)
    };
}

/** \returns \a f's outputs at the points of \a unit spread by \a spread about the means:
 * \f$ \mu \boxplus S \xi_j \f$, one per column, in one evaluation of the points
 * (Transform::evaluateEach())
 */
template <typename Problem, typename Unit, typename Spread>
[[nodiscard]] auto
evaluatePoints(Problem const & problem, Unit const & unit, Spread const & spread)
{
    using Scalar = typename Problem::Scalar;
    using OutputSamples = typename Problem::template OutputSamples<Unit::Count, Unit::MaxCount>;
    typename Problem::template InputVector<Scalar> const mu{problem.mean()};
    auto outputs = internal::uninitialized<OutputSamples>();
    problem.evaluateEach(
        unit.weights.size(),
        [&](Eigen::Index j) {
            return problem.plusInputs(mu, spread.col(j));
        },
        outputs
    );
    return outputs;
}

/** \returns the point set \a Points's result from its points \a unit, the root \a root that spread them,
 * and \a outputs, the function's values there: pointMoments() in the root form, \f$ S \f$, \f$ \Psi \f$,
 * and \f$ \Omega \f$, and the second differences along each column of the root when an input is marked
 */
template <typename Points, typename Problem, typename Unit, typename Root, typename Outputs>
[[nodiscard]] typename Problem::RootResult
pointResultFrom(Problem const & problem, Unit const & unit, Root && root, Outputs const & outputs)
{
    using Scalar = typename Problem::Scalar;
    auto moments = pointMoments(problem, unit.points, unit.weights, unit.reference, outputs, root);
    if constexpr (Problem::KeepsSecondDifferences)
    {
        static_assert(
            AxisPairedPointSet<Points>,
            "withSecondDifferences() needs a rule with a center and a symmetric pair of points on each axis: "
            "unscented(), gaussHermite() of an odd order, or a point set that declares axisPairs(n, j); "
            "cubature() has no center and sphericalSimplex() no pairs"
        );
        Eigen::Index const n = problem.inputDifferenceSize();
        auto second = internal::uninitialized<typename Problem::JacobianMatrix>();
        second.resize(problem.outputDifferenceSize(), n);
        // Guarded, so that a refused rule's error is the message above alone.
        if constexpr (AxisPairedPointSet<Points>)
        {
            for (Eigen::Index j = 0; j < n; ++j)
            {
                AxisPoints const pair = Points::axisPairs(n, j);
                second.col(j) = Scalar(0.5) * (moments.deviations.col(pair.plus) + moments.deviations.col(pair.minus))
                              - moments.deviations.col(pair.center);
            }
        }
        return {
            std::move(moments.mean),
            typename Problem::InputMatrix(std::forward<Root>(root)),
            typename Problem::CrossMatrix{std::move(moments.whitened)},
            std::move(moments.unexplained),
            std::move(second)
        };
    }
    else
    {
        return {
            std::move(moments.mean),
            typename Problem::InputMatrix(std::forward<Root>(root)),
            typename Problem::CrossMatrix{std::move(moments.whitened)},
            std::move(moments.unexplained)
        };
    }
}

/** \returns transformRoot()'s \a Result by a point set from its \a unit points, the root \a inputRoot that spread
 * them, and \a outputs, the function's values there: the weighted mean and the weighted deviations
 */
template <typename Result, typename Problem, typename Unit, typename Root, typename Outputs>
[[nodiscard]] Result
pointRootFrom(Problem const & problem, Unit const & unit, Root const & inputRoot, Outputs const & outputs)
{
    auto moments = pointMoments(problem, unit.points, unit.weights, unit.reference, outputs, inputRoot);
    typename Result::RootMatrix root = moments.deviations * unit.weights.cwiseSqrt().asDiagonal();
    return Result{std::move(moments.mean), std::move(root), false};
}

/** A point set's points over a root of the joint covariance (Transform::root()), kept as weighted
 * deviations rather than summed into a covariance (see SigmaRoot), for the square-root forms:
 * the points and the mean are those of transformResult().
 */
template <typename Points, typename Problem, typename A = OwnAxes>
    requires isPointSet<Points>
[[nodiscard]] auto
transformRoot(Points const & set, Problem const & problem, A const & axes = {})
{
    using Scalar = typename Problem::Scalar;
    using Unit = UnitPoints<Scalar, Points, Problem::InputDifferenceSize, Problem::InputDifferenceMaxSize>;
    using Result = SigmaRoot<Problem, Unit::Count, Unit::MaxCount>;
    using Spread =
        MatrixOf<Scalar, Problem::InputDifferenceSize, Unit::Count, Problem::InputDifferenceMaxSize, Unit::MaxCount>;
    Unit const unit = unitPoints<Scalar, Problem::InputDifferenceSize, Problem::InputDifferenceMaxSize>(
        set,
        problem.inputDifferenceSize()
    );
    typename Problem::InputMatrix const inputRoot = problem.root(axes);
    auto spread = internal::uninitialized<Spread>();
    spread.resize(unit.points.rows(), unit.points.cols());
    spread.noalias() = multiply(inputRoot, unit.points);
    return pointRootFrom<Result>(problem, unit, inputRoot, evaluatePoints(problem, unit, spread));
}

/** The last stage of transformRoot() by a point set, as finishRoot() by an UnscentedRule:
 * transformRoot()'s, to within rounding, from the root \a root that spread the points and the outputs \a given, a
 * column per point.
 */
template <typename Points, typename Problem, typename Root, typename Given>
    requires isPointSet<Points>
[[nodiscard]] auto
finishRoot(Points const & set, Problem const & problem, Root const & root, Given const & given)
{
    using Scalar = typename Problem::Scalar;
    using Unit = UnitPoints<Scalar, Points, Problem::InputDifferenceSize, Problem::InputDifferenceMaxSize>;
    using Result = SigmaRoot<Problem, Unit::Count, Unit::MaxCount>;
    Unit const unit = unitPoints<Scalar, Problem::InputDifferenceSize, Problem::InputDifferenceMaxSize>(
        set,
        problem.inputDifferenceSize()
    );
    typename Problem::template OutputSamples<Unit::Count, Unit::MaxCount> const outputs = given;
    return pointRootFrom<Result>(problem, unit, root, outputs);
}

/** A point set (Cubature, SphericalSimplex, GaussHermite): \a f at \f$ \mu \boxplus S \xi_j \f$
 * for its points \f$ \xi_j \f$ and a root \f$ S \f$ of the joint covariance, then pointMoments(), in
 * the root form: \f$ S \f$, \f$ \Psi = \sum_j w_j \xi_j \, (y_j \boxminus \bar y)^T \f$, and
 * \f$ \Omega \f$.
 */
template <typename Points, typename Problem, typename A = OwnAxes>
    requires isPointSet<Points>
[[nodiscard]] typename Problem::RootResult
transformResult(Points const & set, Problem const & problem, A const & axes = {})
{
    using Scalar = typename Problem::Scalar;
    using Unit = UnitPoints<Scalar, Points, Problem::InputDifferenceSize, Problem::InputDifferenceMaxSize>;
    using Spread =
        MatrixOf<Scalar, Problem::InputDifferenceSize, Unit::Count, Problem::InputDifferenceMaxSize, Unit::MaxCount>;
    Unit const unit = unitPoints<Scalar, Problem::InputDifferenceSize, Problem::InputDifferenceMaxSize>(
        set,
        problem.inputDifferenceSize()
    );
    typename Problem::InputMatrix root = problem.root(axes);
    auto spread = internal::uninitialized<Spread>();
    spread.resize(unit.points.rows(), unit.points.cols());
    spread.noalias() = multiply(root, unit.points);
    return pointResultFrom<Points>(problem, unit, std::move(root), evaluatePoints(problem, unit, spread));
}

/** \returns the number of points a point set spreads over \a problem's joint input */
template <typename Points, typename Problem>
    requires isPointSet<Points>
[[nodiscard]] Eigen::Index
stagedPointCount(Points const & /*set*/, Problem const & problem)
{
    return pointCountAt<Points>(problem.inputDifferenceSize());
}

/** The first stage of transformResult() by a point set, as preparePoints() by an UnscentedRule: gives
 * the joint input at each point to <tt>put(k, point)</tt>, in the set's order, and \returns the root that
 * spread them.
 */
template <typename Points, typename Problem, typename A, typename Put>
    requires isPointSet<Points>
[[nodiscard]] typename Problem::InputMatrix
preparePoints(Points const & set, Problem const & problem, A const & axes, Put const & put)
{
    using Scalar = typename Problem::Scalar;
    using Unit = UnitPoints<Scalar, Points, Problem::InputDifferenceSize, Problem::InputDifferenceMaxSize>;
    using Spread =
        MatrixOf<Scalar, Problem::InputDifferenceSize, Unit::Count, Problem::InputDifferenceMaxSize, Unit::MaxCount>;
    Unit const unit = unitPoints<Scalar, Problem::InputDifferenceSize, Problem::InputDifferenceMaxSize>(
        set,
        problem.inputDifferenceSize()
    );
    typename Problem::InputMatrix root = problem.root(axes);
    auto spread = internal::uninitialized<Spread>();
    spread.resize(unit.points.rows(), unit.points.cols());
    spread.noalias() = multiply(root, unit.points);
    typename Problem::template InputVector<Scalar> const mu{problem.mean()};
    for (Eigen::Index j = 0; j < unit.weights.size(); ++j)
    {
        put(j, problem.plusInputs(mu, spread.col(j)));
    }
    return root;
}

/** The last stage of transformResult() by a point set, as finishPoints() by an UnscentedRule:
 * transformResult()'s, to within rounding, from the root \a root and the outputs \a given, a column per point.
 */
template <typename Points, typename Problem, typename Root, typename Given>
    requires isPointSet<Points>
[[nodiscard]] typename Problem::RootResult
finishPoints(Points const & set, Problem const & problem, Root const & root, Given const & given)
{
    using Scalar = typename Problem::Scalar;
    using Unit = UnitPoints<Scalar, Points, Problem::InputDifferenceSize, Problem::InputDifferenceMaxSize>;
    Unit const unit = unitPoints<Scalar, Problem::InputDifferenceSize, Problem::InputDifferenceMaxSize>(
        set,
        problem.inputDifferenceSize()
    );
    typename Problem::template OutputSamples<Unit::Count, Unit::MaxCount> const outputs = given;
    return pointResultFrom<Points>(problem, unit, root, outputs);
}

/** A rule spread by axes of its own: its rule's point count. */
template <typename Rule, typename A, typename Problem>
[[nodiscard]] Eigen::Index
stagedPointCount(methods::Spread<Rule, A> const & method, Problem const & problem)
{
    return stagedPointCount(method.rule, problem);
}

/** A rule spread by axes of its own: its rule's first stage over the root its axes take. */
template <typename Rule, typename A, typename Problem, typename Put>
[[nodiscard]] typename Problem::InputMatrix
preparePoints(methods::Spread<Rule, A> const & method, Problem const & problem, Put const & put)
{
    return preparePoints(method.rule, problem, method.axes, put);
}

/** A sigma-point rule that names no axes: preparePoints() over each input's own (OwnAxes). */
template <typename Rule, typename Problem, typename Put>
    requires(UnscentedRule<Rule> || isPointSet<Rule>)
[[nodiscard]] typename Problem::InputMatrix
preparePoints(Rule const & method, Problem const & problem, Put const & put)
{
    return preparePoints(method, problem, OwnAxes{}, put);
}

/** A rule spread by axes of its own: its rule's last stage. */
template <typename Rule, typename A, typename Problem, typename Root, typename Given>
[[nodiscard]] typename Problem::RootResult
finishPoints(methods::Spread<Rule, A> const & method, Problem const & problem, Root const & root, Given const & given)
{
    return finishPoints(method.rule, problem, root, given);
}

/** Whether transformResult() by \a Method runs in the stages preparePoints(), an evaluation of the
 * points, and finishPoints(), so that a staged step can evaluate several transforms' points in one
 * batch (evaluatePointsForEach(), decisions.md [batched-functions]): an UnscentedRule or a point set,
 * spread by the default axes or by axes of its own that cannot fail, or a DividedDifference method.
 */
template <typename Method>
inline constexpr bool stagesPoints = [] {
    if constexpr (isFactoredAt<Method>)
    {
        return stagesPoints<decltype(Method::points)>;
    }
    else if constexpr (isSpread<Method>)
    {
        return !AxesOf<Method>::canFail;
    }
    else
    {
        return isUnscented<Method> || isPointSet<Method> || isDividedDifference<Method>;
    }
}();

/** A rule spread by axes of its own (methods::Spread): its rule's points over the root its axes take. */
template <typename Rule, typename A, typename Problem>
[[nodiscard]] typename Problem::RootResult
transformResult(methods::Spread<Rule, A> const & method, Problem const & problem)
{
    return transformResult(method.rule, problem, method.axes);
}

/** A rule spread by axes of its own, kept as weighted deviations (see SigmaRoot). */
template <typename Rule, typename A, typename Problem>
[[nodiscard]] auto
transformRoot(methods::Spread<Rule, A> const & method, Problem const & problem)
{
    return transformRoot(method.rule, problem, method.axes);
}

/** A rule spread by axes of its own: its rule's finishRoot(). */
template <typename Rule, typename A, typename Problem, typename Root, typename Given>
[[nodiscard]] auto
finishRoot(methods::Spread<Rule, A> const & method, Problem const & problem, Root const & root, Given const & given)
{
    return finishRoot(method.rule, problem, root, given);
}

/** \returns \a f at \a x, a point of the joint input, with its Jacobian in the joint input's difference
 * coordinates \a affine written into \a columns, a column per coordinate, in one call: the columns
 * of the Jacobian \a f returns, or by automatic differentiation in those coordinates alone
 * (decisions.md [affine-coordinates])
 */
template <bool Shared = true, typename Problem, typename X, typename AffineCoordinates, typename Columns>
[[nodiscard]] typename Problem::template OutputVector<typename Problem::Scalar>
valueWithAffineJacobian(Problem const & problem, X const & x, AffineCoordinates const & affine, Columns && columns)
{
    using Scalar = typename Problem::Scalar;
    using OutputVector = typename Problem::template OutputVector<Scalar>;
    using Index = Eigen::Index;
    Index const l = affine.size();
    if constexpr (returnsJacobian<Problem>)
    {
        // The function is asked for the Jacobian of the blocks factored out alone (decisions.md
        // [returned-jacobians]).
        auto returned = problem.template returnedFactored<Scalar, Shared>(x);
        using Blocks = decltype(returned.jacobian);
        problem.forEachUncertain([&]<std::size_t I>(auto const & input) {
            auto const & block = [&]() -> auto const & {
                if constexpr (isArgumentJacobians<Blocks>)
                {
                    return std::get<I>(returned.jacobian.blocks);
                }
                else
                {
                    return jacobianBlock<Problem::ArgInfo::ordinal[I]>(returned.jacobian);
                }
            }();
            Index const start = problem.differenceOffset(I);
            Index const size = input.differenceDimension();
            for (Index j = 0; j < l; ++j)
            {
                if (affine(j) >= start && affine(j) < start + size)
                {
                    columns.col(j) = block.col(affine(j) - start);
                }
            }
        });
        OutputVector y = std::move(returned.value);
        EMRYS_FILTER_ASSERT(
            y.size() == valueDimension(problem.outputSpace()) && "the output does not fit the output space"
        );
        return y;
    }
    else
    {
        using Derivatives = Eigen::Matrix<
            Scalar,
            AffineCoordinates::SizeAtCompileTime,
            1,
            Eigen::ColMajor,
            AffineCoordinates::MaxSizeAtCompileTime,
            1>;
        using Dual = Eigen::AutoDiffScalar<Derivatives>;
        static_assert(
            returnsDuals<Problem, Dual>,
            "a function that a sigma-point method factors affine coordinates out of returns its Jacobian, or is "
            "generic "
            "in its scalar, to be differentiated in those coordinates"
        );
        using OutputSpace = typename Problem::OutputSpaceType;
        Index const total = problem.inputDifferenceSize();
        typename Problem::template InputDifferenceVector<Dual> delta;
        delta.resize(total);
        for (Index i = 0; i < total; ++i)
        {
            delta(i) = Dual{Scalar(0), Derivatives::Zero(l)};
        }
        for (Index j = 0; j < l; ++j)
        {
            delta(affine(j)) = Dual{Scalar(0), int(l), int(j)};
        }
        typename Problem::template InputVector<Dual> const dual{problem.stepInputs(x.template cast<Dual>(), delta)};
        typename Problem::template OutputVector<Dual> const y{problem.template evaluate<Dual>(dual)};
        OutputVector value = OutputVector::Zero(y.size());
        for (Index r = 0; r < y.size(); ++r)
        {
            value(r) = y(r).value();
        }
        auto const readDerivatives = [&](auto const & deviation) {
            for (Index r = 0; r < deviation.size(); ++r)
            {
                // An output that does not depend on the affine coordinates may carry no derivatives.
                if (deviation(r).derivatives().size() > 0)
                {
                    columns.row(r) = deviation(r).derivatives().transpose();
                }
                else
                {
                    columns.row(r).setZero();
                }
            }
        };
        // Read from y itself where the output space has no minus(), rather than from a copy of it.
        if constexpr (HasMinus<OutputSpace>)
        {
            readDerivatives(
                typename Problem::template OutputDifferenceVector<Dual>{
                    Emrys::minus(problem.outputSpace(), y, value.template cast<Dual>())
                }
            );
        }
        else
        {
            readDerivatives(y);
        }
        return value;
    }
}

/** Writes \a f's outputs at \a count points of the joint input into the columns of \a outputs, and
 * at point \a k its Jacobian in the joint input's difference coordinates \a affine into columns
 * <tt>k l</tt> to <tt>k l + l - 1</tt> of \a jacobians, with \f$ l \f$ the number of them: point \a k
 * is \f$ \mu \boxplus d_k \f$, the mean \a mu moved by <tt>shiftAt(k)</tt>, a joint difference
 * (decisions.md [affine-coordinates]). Where \a f evaluates batches, it is called once over every
 * point, and gives the Jacobians its function writes or that differentiating it in dual numbers gives
 * (decisions.md [batched-functions]); otherwise valueWithAffineJacobian() is called at each point in
 * turn.
 */
template <typename Problem, typename AffineCoordinates, typename ShiftAt, typename Outputs, typename Jacobians>
void
evaluateWithAffineJacobians(
    Problem const & problem,
    typename Problem::template InputVector<typename Problem::Scalar> const & mu,
    AffineCoordinates const & affine,
    Eigen::Index count,
    ShiftAt const & shiftAt,
    Outputs & outputs,
    Jacobians & jacobians,
    AffineCoordinates const & shared = AffineCoordinates{}
)
{
    using Index = Eigen::Index;
    Index const l = affine.size();
    if constexpr (Problem::EvaluatesBatches)
    {
        EMRYS_FILTER_ASSERT(jacobians.cols() == l * count && "a Jacobian over the affine coordinates per point");
        problem.evaluateEachWithAffineJacobians(
            count,
            [&](Index k) {
                return problem.plusInputs(mu, shiftAt(k));
            },
            outputs,
            jacobians
        );
    }
    else
    {
        // A block whose Jacobian is shared, the same at every point of the call, is asked for at the first
        // point alone, and its columns there are the ones the transform reads (decisions.md
        // [affine-coordinates]).
        bool const anyShared = shared.size() > 0 && shared.maxCoeff() > 0;
        for (Index k = 0; k < count; ++k)
        {
            auto const y = [&] {
                if (k == 0 || !anyShared)
                {
                    return valueWithAffineJacobian(
                        problem,
                        problem.plusInputs(mu, shiftAt(k)),
                        affine,
                        jacobians.middleCols(k * l, l)
                    );
                }
                return valueWithAffineJacobian<false>(
                    problem,
                    problem.plusInputs(mu, shiftAt(k)),
                    affine,
                    jacobians.middleCols(k * l, l)
                );
            }();
            if (k == 0)
            {
                outputs.resize(y.size(), count);
            }
            outputs.col(k) = y;
        }
    }
}

/** The factored transform (decisions.md [affine-coordinates]): \a method's points over the joint input's
 * coordinates other than its affine ones, \f$ x_n \f$, and at each point the affine ones, \f$ x_a \f$,
 * %Gaussian given \f$ x_n \f$ with mean \f$ \mu_a + P_{an} P_{nn}^{-1} (x_n - \mu_n) \f$ and covariance
 * \f$ P_{a|n} = P_{aa} - P_{an} P_{nn}^{-1} P_{na} \f$, through \a f exactly with its Jacobian \f$ H \f$ in
 * them (valueWithAffineJacobian()): the output adds \f$ H P_{a|n} H^T \f$ at each point. With
 * \ref Julier2004 "Julier and Uhlmann (2004)"'s points over \f$ x_n \f$ this is the marginalized transform of
 * \ref Schon2005 "Schön, Gustafsson, and Nordlund (2005)". On a block or an output that is not linear, the mean is
 * \f$ \mu_a \boxplus P_{an} P_{nn}^{-1} (x_n \boxminus \mu_n) \f$ and each point's \f$ H \f$ is carried, to first
 * order in \f$ P_{a|n} \f$, to the chart at \f$ \mu_a \f$ and the chart at the output's mean, by the reset
 * Jacobians of the input at the point's step and of the output at its mean; the transform is then not exact, and
 * what it leaves out is of fourth order in the spread.
 */
template <typename Problem, int AffineSize, int AffineMaxSize, typename Points, typename Use>
decltype(auto)
withFactoredPoints(
    FactoredAt<AffineSize, AffineMaxSize, Points> const & method,
    Problem const & problem,
    Use const & use
)
{
    using Scalar = typename Problem::Scalar;
    using Index = Eigen::Index;
    using InputVector = typename Problem::template InputVector<Scalar>;
    using InputDifferenceVector = typename Problem::template InputDifferenceVector<Scalar>;
    using OutputVector = typename Problem::template OutputVector<Scalar>;
    using OutputMatrix = typename Problem::OutputMatrix;
    constexpr int OutputSize = Problem::OutputDifferenceSize;
    constexpr int OutputMaxSize = Problem::OutputDifferenceMaxSize;
    // The rest of the joint input's differences: the coordinates that get sigma points.
    constexpr int RestSize = Problem::InputDifferenceSize == Eigen::Dynamic || AffineSize == Eigen::Dynamic
                               ? Eigen::Dynamic
                               : Problem::InputDifferenceSize - AffineSize;
    constexpr int RestMaxSize = RestSize == Eigen::Dynamic ? Problem::InputDifferenceMaxSize : RestSize;
    using RestIndices = IndexVector<RestSize, RestMaxSize>;
    using OutputSamples = typename Problem::template OutputSamples<RestSize, RestMaxSize>;
    using RestMatrix = MatrixOf<Scalar, RestSize, RestSize, RestMaxSize, RestMaxSize>;
    using RestAffine = MatrixOf<Scalar, RestSize, AffineSize, RestMaxSize, AffineMaxSize>;
    using RestCross = MatrixOf<Scalar, RestSize, OutputSize, RestMaxSize, OutputMaxSize>;
    using AffineMatrix = MatrixOf<Scalar, AffineSize, AffineSize, AffineMaxSize, AffineMaxSize>;
    using AffineRest = MatrixOf<Scalar, AffineSize, RestSize, AffineMaxSize, RestMaxSize>;
    using AffineCross = MatrixOf<Scalar, AffineSize, OutputSize, AffineMaxSize, OutputMaxSize>;
    using AffineJacobian = MatrixOf<Scalar, OutputSize, AffineSize, OutputMaxSize, AffineMaxSize>;
    // The second differences along the columns of x_n's root, when an input is marked for them, and
    // otherwise nothing (decisions.md [splitting-hooks]).
    using RestSecond = std::conditional_t<
        Problem::KeepsSecondDifferences,
        MatrixOf<Scalar, OutputSize, RestSize, OutputMaxSize, RestMaxSize>,
        std::monostate>;
    // The mixed block along the same columns, a row per column of x_n's root in a block per output
    // coordinate and a column per affine coordinate, likewise only when kept.
    using RestMixed = std::conditional_t<
        Problem::KeepsSecondDifferences,
        MatrixOf<
            Scalar,
            sizeProduct<OutputSize, RestSize>,
            AffineSize,
            sizeProduct<OutputMaxSize, RestMaxSize>,
            AffineMaxSize>,
        std::monostate>;

    auto const & affine = method.affine;
    Index const total = problem.inputDifferenceSize();
    Index const l = affine.size();
    Index const n = total - l;
    EMRYS_FILTER_ASSERT(
        distinctIndices(affine) && (l == 0 || (affine.minCoeff() >= 0 && affine.maxCoeff() < total))
        && "affine coordinates must be distinct coordinates of the joint input"
    );
    auto rest = internal::uninitialized<RestIndices>();
    rest.resize(n);
    for (Index i = 0, k = 0; i < total; ++i)
    {
        if ((affine.array() != i).all())
        {
            rest(k++) = i;
        }
    }

    // x_a given x_n: mean mu_a + gain (x_n - mu_n), covariance conditional; points from a root of P_nn.
    InputVector const mu = problem.mean();
    typename Problem::InputMatrix const cov = problem.covarianceLower();
    AffineMatrix conditional = lowerSymmetricBlock(cov, affine, affine);
    RestMatrix restRoot = RestMatrix::Zero(n, n);
    AffineRest gain = AffineRest::Zero(l, n);
    if constexpr (RestSize != 0)
    {
        if (n > 0)
        {
            auto const ldlt = Eigen::LDLT<RestMatrix>{lowerSymmetricBlock(cov, rest, rest)};
            RestAffine const restAffine = lowerSymmetricBlock(cov, rest, affine);
            gain = transposedSolve<AffineRest>(ldlt, restAffine);
            conditional.noalias() -= multiply(gain, restAffine);
            refuseFailingAxes<AxesOf<Points>>();
            auto const spreadAxes = Problem::spreadAxes(axesOf(method.points));
            restRoot = rootValue(spreadAxes.root(lowerSymmetricBlock(cov, rest, rest)));
        }
    }
    internal::symmetrize(conditional);
    // L_c, the root of P_a|n, which spreads x_a given x_n as the rest's root spreads x_n.
    AffineMatrix conditionalRoot = AffineMatrix::Zero(l, l);
    if constexpr (AffineSize != 0)
    {
        if (l > 0)
        {
            conditionalRoot = defaultRoot(conditional);
        }
    }

    // f at each point, and its Jacobian in x_a there kept as column block k of jacobians, in one
    // evaluation of the points (evaluateWithAffineJacobians()).
    Index const m = problem.outputDifferenceSize();
    // The affine coordinates' parts (decisions.md [linearization-forms]): with the mean Jacobian H_a = sum_i w_i h_i,
    // Psi_a = L_c^T H_a^T, and Omega_a = sum_i w_i (h_i - H_a) P_a|n (h_i - H_a)^T in a second pass
    // over the Jacobians kept, so that neither is recovered by subtraction. A column the same at every
    // point, of a shared block or a constant item, is read at the first point alone, in closed form:
    // it is its own mean and does not deviate, so it adds nothing to Omega_a.
    auto const & shared = method.shared;
    bool const anyShared = shared.size() > 0 && shared.maxCoeff() > 0;
    // Whether the shared columns are read at the first point alone: not once carryJacobians() has carried them,
    // since a column the same at every point in the points' own charts differs in the charts it is carried to.
    bool sharedAtFirst = anyShared;
    auto const affineParts = [&](auto const & jacobians, auto const & pointWeights) {
        Index const count = pointWeights.size();
        AffineJacobian meanJacobian = AffineJacobian::Zero(m, l);
        OutputMatrix omega = OutputMatrix::Zero(m, m);
        if (!sharedAtFirst)
        {
            for (Index k = 0; k < count; ++k)
            {
                meanJacobian += pointWeights(k) * jacobians.middleCols(k * l, l);
            }
            for (Index k = 0; k < count; ++k)
            {
                AffineJacobian const deviation = jacobians.middleCols(k * l, l) - meanJacobian;
                AffineCross const spread = multiply(conditional, deviation.transpose());
                omega.noalias() += pointWeights(k) * multiply(deviation, spread);
            }
        }
        else
        {
            // The columns that vary from point to point, and the others from the first point.
            auto varying = internal::uninitialized<IndexVector<Eigen::Dynamic, AffineMaxSize>>();
            varying.resize(l - (shared.array() != 0).count());
            for (Index j = 0, v = 0; j < l; ++j)
            {
                if (shared(j) != 0)
                {
                    meanJacobian.col(j) = jacobians.col(j);
                }
                else
                {
                    varying(v++) = j;
                }
            }
            using VaryingJacobian = MatrixOf<Scalar, OutputSize, Eigen::Dynamic, OutputMaxSize, AffineMaxSize>;
            using VaryingMatrix = MatrixOf<Scalar, Eigen::Dynamic, Eigen::Dynamic, AffineMaxSize, AffineMaxSize>;
            using VaryingCross = MatrixOf<Scalar, Eigen::Dynamic, OutputSize, AffineMaxSize, OutputMaxSize>;
            Index const v = varying.size();
            VaryingJacobian varyingMean = VaryingJacobian::Zero(m, v);
            for (Index k = 0; k < count; ++k)
            {
                varyingMean += pointWeights(k) * jacobians.middleCols(k * l, l)(Eigen::placeholders::all, varying);
            }
            meanJacobian(Eigen::placeholders::all, varying) = varyingMean;
            VaryingMatrix const varyingConditional = conditional(varying, varying);
// GCC 14 on aarch64 at -O2 takes Eigen's NEON loops over the varying columns, whose count is known only at run
// time, for reads past the blocks' fixed maximum, which they never make (#133).
#if defined(__GNUC__) && !defined(__clang__) && defined(__aarch64__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Warray-bounds"
#endif
            for (Index k = 0; k < count; ++k)
            {
                VaryingJacobian const deviation =
                    jacobians.middleCols(k * l, l)(Eigen::placeholders::all, varying) - varyingMean;
                VaryingCross const spread = multiply(varyingConditional, deviation.transpose());
                omega.noalias() += pointWeights(k) * multiply(deviation, spread);
            }
#if defined(__GNUC__) && !defined(__clang__) && defined(__aarch64__)
#    pragma GCC diagnostic pop
#endif
        }
        AffineCross whitened = multiply(conditionalRoot.transpose(), meanJacobian.transpose());
        return std::pair{std::move(whitened), std::move(omega)};
    };
    // Row j of each output coordinate's block of the mixed block: half the difference of the Jacobians
    // kept at the points plus and minus, zero in a shared column, which is the same at every point and
    // was read at the first alone (decisions.md [splitting-hooks]).
    auto const mixedRow = [&]([[maybe_unused]] RestMixed & mixed,
                              [[maybe_unused]] auto const & jacobians,
                              [[maybe_unused]] Index j,
                              [[maybe_unused]] Index plus,
                              [[maybe_unused]] Index minus) {
        if constexpr (Problem::KeepsSecondDifferences)
        {
            for (Index k = 0; k < m; ++k)
            {
                for (Index a = 0; a < l; ++a)
                {
                    mixed(k * n + j, a) = sharedAtFirst && shared(a) != 0
                                            ? Scalar(0)
                                            : Scalar(0.5) * (jacobians(k, plus * l + a) - jacobians(k, minus * l + a));
                }
            }
        }
    };

    // A point's Jacobian in x_a is taken in the point's own chart, at x_a = mu_a [+] G (x_n - mu_n), and lands in the
    // chart of its output y_k; but x_a given x_n is Gaussian in the chart at mu_a, and the output's moments are taken
    // in the chart at its mean. Where a block is not linear, the Jacobian h_k is carried to both, to first order in
    // P_a|n: h_k R_k, with R_k the joint input's reset Jacobian at the point's step, and then
    // R_y^-1 h_k R_k, with R_y the output's reset Jacobian at its mean and y_k [-] mean, since
    // (y_k [+] v) [-] mean = (y_k [-] mean) + R_y^-1 v to first order (decisions.md [affine-coordinates],
    // [covariance-reset]). On linear blocks and a linear output both are the identity, and the Jacobians are
    // used as they are.
    using OutputSpace = typename Problem::OutputSpaceType;
    constexpr bool CarriesJacobians = !Problem::InputsHaveIdentityReset || !hasIdentityReset<OutputSpace>;
    auto const carryJacobians = [&](auto const & jacobians,
                                    [[maybe_unused]] auto const & outputs,
                                    [[maybe_unused]] OutputVector const & mean,
                                    [[maybe_unused]] auto const & shiftAt,
                                    [[maybe_unused]] Index count) -> decltype(auto) {
        if constexpr (!CarriesJacobians)
        {
            return (jacobians);
        }
        else
        {
            auto carried = std::remove_cvref_t<decltype(jacobians)>{jacobians};
            if (l == 0)
            {
                return carried;
            }
            // A shared column was read at the first point alone (evaluateWithAffineJacobians()).
            if (anyShared)
            {
                for (Index k = 1; k < count; ++k)
                {
                    for (Index j = 0; j < l; ++j)
                    {
                        if (shared(j) != 0)
                        {
                            carried.col(k * l + j) = carried.col(j);
                        }
                    }
                }
            }
            AffineMatrix reset = AffineMatrix::Identity(l, l);
            for (Index k = 0; k < count; ++k)
            {
                if constexpr (!Problem::InputsHaveIdentityReset)
                {
                    if (problem.resetJacobianIn(mu, shiftAt(k), affine, reset))
                    {
                        AffineJacobian const atMean = multiply(carried.middleCols(k * l, l), reset);
                        carried.middleCols(k * l, l) = atMean;
                    }
                }
                if constexpr (!hasIdentityReset<OutputSpace>)
                {
                    auto const & space = problem.outputSpace();
                    auto const deviation = Emrys::minus(space, outputs.col(k), mean);
                    auto const outputReset = Emrys::resetJacobian(space, mean, deviation);
                    AffineJacobian const atOutputMean = outputReset.partialPivLu().solve(carried.middleCols(k * l, l));
                    carried.middleCols(k * l, l) = atOutputMean;
                }
            }
            sharedAtFirst = false;
            return carried;
        }
    };

    // The result from the output mean, the rows of x_n in Psi and the points' Omega, x_a's parts, and,
    // when an input is marked, the second differences and the mixed block along the columns of x_n's root.
    auto const assemble = [&](OutputVector mean,
                              [[maybe_unused]] RestCross const & restWhitened,
                              OutputMatrix const & pointOmega,
                              AffineCross const & affineWhitened,
                              OutputMatrix const & affineOmega,
                              [[maybe_unused]] RestSecond const & restSecond,
                              [[maybe_unused]] RestMixed const & restMixed) {
        // The joint root, with x_n = mu_n + R_n xi_n and x_a = mu_a + G R_n xi_n + L_c xi_a: block-diagonal
        // by input, since G and L_c are, and Psi's rows at x_n from the points and at x_a from L_c.
        typename Problem::InputMatrix root = Problem::InputMatrix::Zero(total, total);
        typename Problem::CrossMatrix whitened = Problem::CrossMatrix::Zero(total, m);
        if constexpr (RestSize != 0)
        {
            AffineRest const affineRoot = multiply(gain, restRoot);
            for (Index k = 0; k < n; ++k)
            {
                whitened.row(rest(k)) = restWhitened.row(k);
                for (Index j = 0; j < n; ++j)
                {
                    root(rest(k), rest(j)) = restRoot(k, j);
                }
                for (Index j = 0; j < l; ++j)
                {
                    root(affine(j), rest(k)) = affineRoot(j, k);
                }
            }
        }
        for (Index k = 0; k < l; ++k)
        {
            whitened.row(affine(k)) = affineWhitened.row(k);
            for (Index j = 0; j < l; ++j)
            {
                root(affine(k), affine(j)) = conditionalRoot(k, j);
            }
        }
        OutputMatrix unexplained = pointOmega + affineOmega;
        internal::symmetrize(unexplained);
        if constexpr (Problem::KeepsSecondDifferences)
        {
            // Along an affine coordinate's column the points do not move, and the function is affine there
            // by its declaration, so its second difference is zero (decisions.md [splitting-hooks]).
            // The mixed block is likewise zero in the rows of a column along an affine coordinate.
            using Result = typename Problem::template FactoredRootResult<AffineSize, AffineMaxSize>;
            typename Problem::JacobianMatrix second = Problem::JacobianMatrix::Zero(m, total);
            auto mixed = decltype(Result::mixed)::Zero(m * total, l).eval();
            if constexpr (RestSize != 0)
            {
                for (Index j = 0; j < n; ++j)
                {
                    second.col(rest(j)) = restSecond.col(j);
                    for (Index k = 0; k < m; ++k)
                    {
                        mixed.row(k * total + rest(j)) = restMixed.row(k * n + j);
                    }
                }
            }
            return Result{
                {std::move(mean), std::move(root), std::move(whitened), std::move(unexplained), std::move(second)},
                std::move(mixed)
            };
        }
        else
        {
            return typename Problem::RootResult{
                std::move(mean),
                std::move(root),
                std::move(whitened),
                std::move(unexplained)
            };
        }
    };

    // With every coordinate affine there is nothing to spread: the center alone, by any rule. \a use is
    // given the mean, the number of points, the shift of each, and the finish from their outputs and Jacobians.
    if constexpr (isUnscented<RuleOf<Points>> || RestSize == 0)
    {
        constexpr int Count = RestSize == Eigen::Dynamic ? Eigen::Dynamic : 2 * RestSize + 1;
        constexpr int MaxCount = RestMaxSize == Eigen::Dynamic ? Eigen::Dynamic : 2 * RestMaxSize + 1;
        using Jacobians = StackOrHeapMatrix<
            Scalar,
            OutputSize,
            sizeProduct<AffineSize, Count>,
            OutputMaxSize,
            sizeProduct<AffineMaxSize, MaxCount>>;
        using PointWeights = MatrixOf<Scalar, Count, 1, MaxCount, 1>;
        SigmaWeights<Scalar> const weights = [&] {
            if constexpr (RestSize == 0)
            {
                return SigmaWeights<Scalar>{Scalar(0), Scalar(1), Scalar(1), Scalar(0)};
            }
            else
            {
                return sigmaWeights<Scalar, RestSize>(ruleOf(method.points), n);
            }
        }();
        RestMatrix const spread = weights.scale * restRoot;
        AffineRest const affineSpread = [&] {
            if constexpr (RestSize != 0)
            {
                return AffineRest{multiply(gain, spread)};
            }
            else
            {
                return AffineRest{};
            }
        }();
        // The center, then the plus and minus points of each column of the spread in turn.
        auto const shiftAt = [&]([[maybe_unused]] Index k) {
            InputDifferenceVector shift = InputDifferenceVector::Zero(total);
            if constexpr (RestSize != 0)
            {
                if (k > 0)
                {
                    Index const j = (k - 1) / 2;
                    shift(rest) = spread.col(j);
                    shift(affine) = affineSpread.col(j);
                    if (k % 2 == 0)
                    {
                        shift = -shift;
                    }
                }
            }
            return shift;
        };
        using Outputs = typename Problem::template OutputSamples<Count, MaxCount>;
        auto const finish = [&](Outputs const & outputs, Jacobians const & jacobians) {
            auto pointWeights = internal::uninitialized<PointWeights>();
            pointWeights.resize(2 * n + 1);
            pointWeights(0) = weights.center;
            OutputVector const center = outputs.col(0);
            // Sized by resize(), since braces would set the coefficients of a fixed-size vector.
            auto plus = internal::uninitialized<OutputSamples>();
            auto minus = internal::uninitialized<OutputSamples>();
            plus.resize(center.size(), n);
            minus.resize(center.size(), n);
            // With every coordinate affine there are no plus and minus points, at compile time.
            if constexpr (RestSize != 0)
            {
                for (Index j = 0; j < n; ++j)
                {
                    plus.col(j) = outputs.col(1 + 2 * j);
                    minus.col(j) = outputs.col(2 + 2 * j);
                    pointWeights(1 + 2 * j) = weights.point;
                    pointWeights(2 + 2 * j) = weights.point;
                }
            }
            auto sigma = sigmaMoments(problem, weights, center, plus, minus);
            decltype(auto) carried = carryJacobians(jacobians, outputs, sigma.mean, shiftAt, 2 * n + 1);
            auto [whitened, omega] = affineParts(carried, pointWeights);
            auto second = internal::uninitialized<RestSecond>();
            auto mixed = internal::uninitialized<RestMixed>();
            if constexpr (Problem::KeepsSecondDifferences)
            {
                second = Scalar(0.5) * (sigma.plus + sigma.minus);
                second.colwise() -= sigma.center;
                mixed.resize(m * n, l);
                for (Index j = 0; j < n; ++j)
                {
                    mixedRow(mixed, carried, j, 1 + 2 * j, 2 + 2 * j);
                }
            }
            return assemble(
                std::move(sigma.mean),
                RestCross{std::move(sigma.whitened)},
                sigma.unexplained,
                whitened,
                omega,
                second,
                mixed
            );
        };
        return use(mu, 2 * n + 1, shiftAt, finish, std::type_identity<Outputs>{}, std::type_identity<Jacobians>{});
    }
    else
    {
        using Unit = UnitPoints<Scalar, RuleOf<Points>, RestSize, RestMaxSize>;
        using RestSpread = MatrixOf<Scalar, RestSize, Unit::Count, RestMaxSize, Unit::MaxCount>;
        using AffineSpread = MatrixOf<Scalar, AffineSize, Unit::Count, AffineMaxSize, Unit::MaxCount>;
        using Jacobians = StackOrHeapMatrix<
            Scalar,
            OutputSize,
            sizeProduct<AffineSize, Unit::Count>,
            OutputMaxSize,
            sizeProduct<AffineMaxSize, Unit::MaxCount>>;
        Unit const unit = unitPoints<Scalar, RestSize, RestMaxSize>(ruleOf(method.points), n);
        Index const count = unit.weights.size();
        auto spread = internal::uninitialized<RestSpread>();
        spread.resize(n, count);
        spread.noalias() = multiply(restRoot, unit.points);
        auto affineSpread = internal::uninitialized<AffineSpread>();
        affineSpread.resize(l, count);
        affineSpread.noalias() = multiply(gain, spread);
        using Outputs = typename Problem::template OutputSamples<Unit::Count, Unit::MaxCount>;
        auto const shiftAt = [&](Index j) {
            InputDifferenceVector shift = InputDifferenceVector::Zero(total);
            shift(rest) = spread.col(j);
            shift(affine) = affineSpread.col(j);
            return shift;
        };
        auto const finish = [&](Outputs const & outputs, Jacobians const & jacobians) {
            auto points = pointMoments(problem, unit.points, unit.weights, unit.reference, outputs, restRoot);
            decltype(auto) carried = carryJacobians(jacobians, outputs, points.mean, shiftAt, count);
            auto [whitened, omega] = affineParts(carried, unit.weights);
            auto second = internal::uninitialized<RestSecond>();
            auto mixed = internal::uninitialized<RestMixed>();
            if constexpr (Problem::KeepsSecondDifferences)
            {
                using Rule = RuleOf<Points>;
                static_assert(
                    AxisPairedPointSet<Rule>,
                    "withSecondDifferences() needs a rule with a center and a symmetric pair of points on each "
                    "axis: unscented(), gaussHermite() of an odd order, or a point set that declares "
                    "axisPairs(n, j); cubature() has no center and sphericalSimplex() no pairs"
                );
                second.resize(m, n);
                mixed.resize(m * n, l);
                if constexpr (AxisPairedPointSet<Rule>)
                {
                    for (Index j = 0; j < n; ++j)
                    {
                        AxisPoints const pair = Rule::axisPairs(n, j);
                        second.col(j) =
                            Scalar(0.5) * (points.deviations.col(pair.plus) + points.deviations.col(pair.minus))
                            - points.deviations.col(pair.center);
                        mixedRow(mixed, carried, j, pair.plus, pair.minus);
                    }
                }
            }
            return assemble(
                std::move(points.mean),
                RestCross{std::move(points.whitened)},
                points.unexplained,
                whitened,
                omega,
                second,
                mixed
            );
        };
        return use(mu, count, shiftAt, finish, std::type_identity<Outputs>{}, std::type_identity<Jacobians>{});
    }
}

/** The factored transform by \a method of \a problem (withFactoredPoints()): its points evaluated with
 * the Jacobians in the affine coordinates (evaluateWithAffineJacobians()), and their moments.
 */
template <typename Problem, int AffineSize, int AffineMaxSize, typename Points>
[[nodiscard]] auto
transformResult(FactoredAt<AffineSize, AffineMaxSize, Points> const & method, Problem const & problem)
{
    return withFactoredPoints(
        method,
        problem,
        [&]<typename Outputs, typename Jacobians>(
            auto const & mu,
            Eigen::Index count,
            auto const & shiftAt,
            auto const & finish,
            std::type_identity<Outputs>,
            std::type_identity<Jacobians>
        ) {
            auto jacobians = internal::uninitialized<Jacobians>();
            jacobians.resize(problem.outputDifferenceSize(), method.affine.size() * count);
            auto outputs = internal::uninitialized<Outputs>();
            evaluateWithAffineJacobians(problem, mu, method.affine, count, shiftAt, outputs, jacobians, method.shared);
            return finish(outputs, jacobians);
        }
    );
}

/** \returns the number of points the factored transform spreads over \a problem's joint input: its
 * rule's over the coordinates other than the affine ones, the center alone over none
 */
template <int AffineSize, int AffineMaxSize, typename Points, typename Problem>
[[nodiscard]] Eigen::Index
stagedPointCount(FactoredAt<AffineSize, AffineMaxSize, Points> const & method, Problem const & problem)
{
    Eigen::Index const n = problem.inputDifferenceSize() - method.affine.size();
    if constexpr (isUnscented<RuleOf<Points>>)
    {
        return 2 * n + 1;
    }
    else
    {
        return n == 0 ? 1 : pointCountAt<RuleOf<Points>>(n);
    }
}

/** The first stage of the factored transform, as preparePoints() by a rule: gives the joint input at each
 * point to <tt>put(k, point)</tt>, in withFactoredPoints()'s order. \returns NoStagedRoot: finishPoints()
 * spreads the points again, since the root, the conditional, and the gain they come from are its own.
 */
template <int AffineSize, int AffineMaxSize, typename Points, typename Problem, typename Put>
[[nodiscard]] NoStagedRoot
preparePoints(FactoredAt<AffineSize, AffineMaxSize, Points> const & method, Problem const & problem, Put const & put)
{
    withFactoredPoints(
        method,
        problem,
        [&](auto const & mu, Eigen::Index count, auto const & shiftAt, auto const &, auto, auto) {
            for (Eigen::Index k = 0; k < count; ++k)
            {
                put(k, problem.plusInputs(mu, shiftAt(k)));
            }
        }
    );
    return {};
}

/** The last stage of the factored transform, from \a given's outputs and Jacobians in the affine
 * coordinates, a block of columns per point, copied into the matrices transformResult() evaluates them into,
 * so that the result is, to within rounding, the one it gives.
 */
template <int AffineSize, int AffineMaxSize, typename Points, typename Problem, typename Root, typename Given>
[[nodiscard]] auto
finishPoints(
    FactoredAt<AffineSize, AffineMaxSize, Points> const & method,
    Problem const & problem,
    Root const & /*root*/,
    Given const & given
)
{
    return withFactoredPoints(
        method,
        problem,
        [&]<typename Outputs, typename Jacobians>(
            auto const &,
            Eigen::Index count,
            auto const &,
            auto const & finish,
            std::type_identity<Outputs>,
            std::type_identity<Jacobians>
        ) {
            EMRYS_FILTER_ASSERT(given.outputs.cols() == count && "the outputs of every point");
            auto jacobians = internal::uninitialized<Jacobians>();
            jacobians.resize(problem.outputDifferenceSize(), method.affine.size() * count);
            jacobians = given.jacobians;
            auto outputs = internal::uninitialized<Outputs>();
            outputs.resize(given.outputs.rows(), count);
            outputs = given.outputs;
            return finish(outputs, jacobians);
        }
    );
}

/** A point of \a Space_ as an UncertainInput with no spread: what the Linearized method takes a
 * Jacobian at, which is all a step needs of an information form that may hold no covariance
 * (decisions.md [gaussian-forms]), or of a point given to linearizedAbout() [linearization-reference].
 * Its covariance reads as zero, which only a method that spreads points would use.
 */
template <Space Space_, RealScalar Scalar_>
class PointInput
{
public:

    using Scalar = Scalar_;                               ///< the scalar type
    using SpaceType = Space_;                             ///< the space the point lives in
    using MomentsType = Moments<Space_, Scalar_>;         ///< supplies the vector and matrix types
    using VectorType = typename MomentsType::VectorType;  ///< a value
    using MatrixType = typename MomentsType::MatrixType;  ///< a matrix over differences

    /// the length of a value, or Eigen::Dynamic
    static constexpr int ValueDimensionAtCompileTime = MomentsType::ValueDimensionAtCompileTime;

    /// a bound on the length of a value, or Eigen::Dynamic
    static constexpr int MaxValueDimensionAtCompileTime = MomentsType::MaxValueDimensionAtCompileTime;

    /// the length of a difference, or Eigen::Dynamic
    static constexpr int DifferenceDimensionAtCompileTime = MomentsType::DifferenceDimensionAtCompileTime;

    /// a bound on the length of a difference, or Eigen::Dynamic
    static constexpr int MaxDifferenceDimensionAtCompileTime = MomentsType::MaxDifferenceDimensionAtCompileTime;

    /** The point \a point in \a space. */
    PointInput(Space_ space, VectorType point)
        : m_space{std::move(space)}
        , m_point{std::move(point)}
    {}

    /** \returns the space */
    [[nodiscard]] Space_ const &
    space() const
    {
        return m_space;
    }

    /** \returns the point, as the mean */
    [[nodiscard]] VectorType const &
    mean() const
    {
        return m_point;
    }

    /** \returns a zero covariance: the point has no spread */
    [[nodiscard]] MatrixType
    covarianceLower() const
    {
        return MatrixType::Zero(differenceDimension(), differenceDimension());
    }

    /** \returns the number of coordinates of the point */
    [[nodiscard]] Eigen::Index
    valueDimension() const
    {
        return Emrys::valueDimension(m_space);
    }

    /** \returns the number of difference coordinates */
    [[nodiscard]] Eigen::Index
    differenceDimension() const
    {
        return Emrys::differenceDimension(m_space);
    }

private:

    EMRYS_FILTER_NO_UNIQUE_ADDRESS Space_ m_space;  ///< the space
    VectorType m_point;                             ///< the point
};

/** The affine model of a function in an input linearized about a reference, in the chart of the
 * input's base point \f$ b \f$ (decisions.md [linearization-reference]): with \f$ \delta \f$ the input's
 * difference from \f$ b \f$, \f$ y \approx v \boxplus A \delta \f$, with error covariance \f$ N + \Omega \f$,
 * the parts of OutputWithCross kept apart (decisions.md [linearization-forms]). linearizeAbout() makes it, and a
 * transform, a propagation, and a form's step each fold it in.
 *
 * \tparam InputSpace   the input's space
 * \tparam OutputSpace  the output's space
 */
template <typename InputSpace, typename OutputSpace, typename Scalar>
struct LinearizationAbout
{
    /// supplies the matrix types
    using Linearization = StatisticalLinearization<InputSpace, OutputSpace, Scalar>;

    using JacobianMatrix = typename Linearization::JacobianMatrix;                  ///< \f$ A \f$
    using ErrorMatrix = typename Linearization::ErrorMatrix;                        ///< \f$ N \f$ or \f$ \Omega \f$
    using OutputVector = typename GaussianParams<OutputSpace, Scalar>::VectorType;  ///< an output value

    OutputSpace space;        ///< the output's space, sized
    OutputVector value;       ///< \f$ v \f$, the affine model at the base, normalized
    JacobianMatrix jacobian;  ///< \f$ A \f$: output differences by the input's differences at the base
    ErrorMatrix inputs;       ///< \f$ N \f$: what the function's other uncertain inputs explain; symmetric

    /** \f$ \Omega \f$: what no input explains, for a sigma-point method the function's curvature over the
     * reference's spread; symmetric
     */
    ErrorMatrix unexplained;

    /** \returns \f$ N + \Omega \f$, everything \f$ A \f$ leaves unexplained */
    [[nodiscard]] ErrorMatrix
    error() const
    {
        return inputs + unexplained;
    }
};

/** Carries \a linearization, taken about the point \a point of \a space in its own chart, to the
 * chart of \a base (decisions.md [linearization-reference]): the Jacobian times the reset Jacobian of \a base
 * and \f$ \delta_r = \mathrm{point} \boxminus \mathrm{base} \f$ [covariance-reset], as an Iterated
 * update carries an iterate's, and the value moved back along it to \f$ \delta = 0 \f$,
 * \f$ v \boxplus (-A \delta_r) \f$.
 */
template <typename InputSpace, typename Point, typename Base, typename OutputSpace, typename Scalar>
void
toChartOf(
    InputSpace const & space,
    Eigen::MatrixBase<Base> const & base,
    Point const & point,
    LinearizationAbout<InputSpace, OutputSpace, Scalar> & linearization
)
{
    using Linearization = LinearizationAbout<InputSpace, OutputSpace, Scalar>;
    using Difference = typename Moments<InputSpace, Scalar>::DifferenceVectorType;
    using OutputDifference = typename GaussianParams<OutputSpace, Scalar>::DifferenceVectorType;
    Difference const step = Emrys::minus(space, point, base);
    if constexpr (!hasIdentityReset<InputSpace>)
    {
        auto carried = internal::uninitialized<typename Linearization::JacobianMatrix>();
        carried.resize(linearization.jacobian.rows(), linearization.jacobian.cols());
        carried.noalias() = multiply(linearization.jacobian, resetJacobian(space, base, step));
        linearization.jacobian = std::move(carried);
    }
    auto back = internal::uninitialized<OutputDifference>();
    back.resize(linearization.jacobian.rows());
    back.noalias() = -multiply(linearization.jacobian, step);
    linearization.value = Emrys::plus(linearization.space, linearization.value, back);
}

/** Refuses at compile time a reference \a About, a LinearizedAbout, that a step by \a Method over
 * an input in \a InputSpace cannot take (decisions.md [linearization-reference]): any reference given to an
 * Iterated method, which chooses its own points; a distribution in another space; and a point given
 * to a sigma-point method, which needs a spread. Every step that takes a reference calls it first,
 * inside a static_assert, so that the compiler instantiates it there rather than at the end of the
 * translation unit, where MSVC reports what follows from the step's body first.
 *
 * \returns true, when it compiles
 */
template <typename Method, typename About, typename InputSpace>
[[nodiscard]] consteval bool
checkReference()
{
    using Reference = typename About::ReferenceType;
    static_assert(
        !isIterated<Method>,
        "an Iterated update chooses its own points to linearize at, so give linearizedAbout() to a step by its "
        "inner method instead"
    );
    if constexpr (About::IsDistribution)
    {
        static_assert(
            std::is_same_v<typename std::remove_cvref_t<Reference>::SpaceType, InputSpace>,
            "linearizedAbout() takes a point or a distribution in the space of the input it is for"
        );
    }
    static_assert(
        isLinearMethod<Method> || About::IsDistribution,
        "a sigma-point method linearizes over a distribution, as a divided-difference method does, and a second-order "
        "method takes its moments over one, "
        "so give linearizedAbout() one, such as another filter's state, rather than a point"
    );
    return true;
}

/** \returns the LinearizationAbout of \a f by \a method in an uncertain input in \a space, the
 * first argument of \a f, linearized about \a about in the chart of the input's \a base, with
 * \a args after it as transform() takes them (decisions.md [linearization-reference]).
 *
 * A linear method (Linearized) takes the Jacobian at the reference's point, a PointInput, and
 * \f$ N = J \Sigma J^T \f$ over \a args, the only spread there is. Any other method transforms
 * the reference's distribution \f$ q \f$, marked as by withCross(), and takes the statistical
 * linearization of the result in it, \f$ A = \Psi^T S_q^{-1} = \Sigma_{qy}^T P_q^{-1} \f$, with
 * \f$ N \f$ over \a args and \f$ \Omega \f$, the curvature over \f$ q \f$, as the root form holds them
 * (decisions.md [linearization-forms]): the statistical linear regression with respect to a density of the caller's
 * choice of \ref GarciaFernandez2015 "García-Fernández, Svensson, Morelande, and Särkkä (2015)". Then
 * toChartOf().
 */
template <
    typename Method,
    typename F,
    typename OutputSpace,
    typename InputSpace,
    typename Base,
    typename Reference,
    typename... Args>
[[nodiscard]] auto
linearizeAbout(
    Method const & method,
    F & f,
    OutputSpace const & outputSpace,
    InputSpace const & space,
    Eigen::MatrixBase<Base> const & base,
    LinearizedAbout<Reference> const & about,
    Args const &... args
)
{
    using Scalar = typename Base::Scalar;
    using About = LinearizedAbout<Reference>;
    using Point = PointInput<InputSpace, Scalar>;
    using Result = LinearizationAbout<InputSpace, OutputSpace, Scalar>;
    static_assert(
        crossCount<Args...> == 0,
        "withCross() may mark only the input that linearizedAbout(reference, input) marks"
    );
    static_assert(checkReference<Method, About, InputSpace>());
    typename Point::VectorType const point = about.mean();
    EMRYS_FILTER_ASSERT(
        point.size() == valueDimension(space) && "a point to linearize about must have the input's value dimension"
    );
    Eigen::Index const n = differenceDimension(space);
    auto result = [&] {
        if constexpr (isLinearMethod<Method>)
        {
            auto const input = Point{space, point};
            using Problem = Transform<F, OutputSpace, Point, Args...>;
            auto const problem = Problem{f, outputSpace, input, args...};
            auto const linearized = linearizeAt(method, problem);
            // The other inputs' share, J Sigma J^T over the joint input, whose block at the point is zero.
            typename Problem::CrossMatrix const cross =
                multiply(problem.covarianceLower(), linearized.jacobian.transpose());
            typename Result::ErrorMatrix inputs = multiply(linearized.jacobian, cross);
            internal::symmetrize(inputs);
            Eigen::Index const m = inputs.rows();
            return Result{
                problem.outputSpace(),
                typename Result::OutputVector{linearized.mean},
                typename Result::JacobianMatrix{linearized.jacobian.middleCols(problem.differenceOffset(0), n)},
                std::move(inputs),
                Result::ErrorMatrix::Zero(m, m)
            };
        }
        else if constexpr (About::IsDistribution)
        {
            using Distribution = std::remove_cvref_t<Reference>;
            using Marked = CrossMarked<Distribution>;
            using Problem = Transform<F, OutputSpace, Marked, Args...>;
            auto const marked = Marked{about.reference};
            auto const problem = Problem{f, outputSpace, marked, args...};
            auto const predicted = problem.assemble(transformResult(method, problem));
            return Result{
                problem.outputSpace(),
                typename Result::OutputVector{predicted.output().mean()},
                predicted.jacobian(),
                predicted.inputsCovariance(),
                predicted.unexplainedCovariance()
            };
        }
    }();
    toChartOf(space, base, point, result);
    return result;
}

/** transform() of \a x, an uncertain input or one marked by withCross(), linearized about
 * \a about, with \a args after it (see linearizedAbout()): from the LinearizationAbout
 * \f$ (v, A, N, \Omega) \f$ in \a x's chart, the output's mean \f$ v \f$ and covariance
 * \f$ A P A^T + N + \Omega \f$, and, for a marked \a x, the Jacobian form with \f$ H = A \f$ and the
 * cross-covariance \f$ P A^T \f$.
 */
template <typename Method, typename F, typename OutputSpace, typename Reference, typename X, typename... Args>
[[nodiscard]] auto
transformAbout(
    Method const & method,
    F & f,
    OutputSpace const & outputSpace,
    LinearizedAbout<Reference> const & about,
    X const & x,
    Args const &... args
)
{
    static_assert(ArgTraits<X>::isUncertain);  // linearizedAbout(reference, input) has checked it
    using Input = typename ArgTraits<X>::Input;
    using InputSpace = typename Input::SpaceType;
    using Scalar = typename Input::Scalar;
    using Output = GaussianParams<OutputSpace, Scalar>;
    using Covariance = typename Moments<InputSpace, Scalar>::MatrixType;
    using Cross = CrossMatrixOf<InputSpace, OutputSpace, Scalar>;
    auto const & input = argInput(x);
    auto linearization = linearizeAbout(method, f, outputSpace, input.space(), input.mean(), about, args...);
    Covariance const cov = symmetricFromLower<Covariance>(covarianceLowerOf(input));
    Cross cross = multiply(cov, linearization.jacobian.transpose());
    typename Output::MatrixType explained = multiply(linearization.jacobian, cross);
    internal::symmetrize(explained);
    if constexpr (ArgTraits<X>::hasCross)
    {
        return OutputWithCross<InputSpace, OutputSpace, JacobianForm, Scalar>{
            std::move(linearization.space),
            std::move(linearization.value),
            std::move(linearization.jacobian),
            std::move(cross),
            std::move(explained),
            std::move(linearization.inputs),
            std::move(linearization.unexplained)
        };
    }
    else
    {
        typename Output::MatrixType outputCov = explained + linearization.inputs + linearization.unexplained;
        return Output{linearization.space, linearization.value, std::move(outputCov)};
    }
}

}  // namespace internal

/** \ingroup Marks
 * Marks the uncertain \a input, usually the state, whose cross-covariance with the output
 * transform() also returns (see OutputWithCross). At most one input may be marked.
 */
template <UncertainInput Input>
[[nodiscard]] CrossMarked<Input>
withCross(Input const & input)
{
    return {input};
}

/** \ingroup Transforms
 * withCross() of a temporary is deleted: the mark refers to its input, which would be gone at
 * the end of the full expression, so a mark kept in a variable would dangle.
 */
template <UncertainInput Input>
void
withCross(Input const && input) = delete;

/** \ingroup Marks
 * Marks the uncertain \a input as withCross() does, and also keeps the second differences of the
 * output along the axes of its root, which transform() returns in an OutputWithSecondDifferences
 * (decisions.md [splitting-hooks]). They come from the points the method evaluates anyway, so the
 * method must have a center and a symmetric pair of points on each axis: methods::unscented(), a
 * user's UnscentedRule, methods::gaussHermite() of an odd order, or a user's AxisPairedPointSet,
 * each of them spread by axes of its own or not. methods::cubature(), methods::sphericalSimplex(), and
 * methods::linearized() are refused at compile time.
 *
 * \code
 * // The nonlinearity of a range-bearing sensor along a direction d across the state's spread.
 * auto const method = Emrys::methods::spread(Emrys::methods::unscented(),
 *                                            Emrys::roots::along(d, Emrys::roots::pivoted()));
 * auto const predicted = Emrys::transform(method, rangeBearing, withSecondDifferences(state));
 * auto const alongD = predicted.secondDifferences().col(0);
 * \endcode
 */
template <UncertainInput Input>
[[nodiscard]] CrossMarked<Input, true>
withSecondDifferences(Input const & input)
{
    return {input};
}

/** \ingroup Transforms
 * withSecondDifferences() of a temporary is deleted, as withCross() of one is: the mark would
 * dangle.
 */
template <UncertainInput Input>
void
withSecondDifferences(Input const && input) = delete;

/** \ingroup Marks
 * withCross() of an input that linearizedAbout(reference, input) marks: the same as
 * linearizedAbout(reference, withCross(input)), since two marks on one input are taken in either order
 * (decisions.md [argument-wrappers]).
 */
template <typename Reference, typename Input>
[[nodiscard]] auto
withCross(LinearizedInput<Reference, Input> const & marked)
{
    static_assert(!internal::isCrossMarked<Input>, "withCross() marks an input once");
    using Plain = std::remove_cvref_t<Input>;
    return LinearizedInput<Reference, CrossMarked<Plain>>{marked.about, CrossMarked<Plain>{marked.input}};
}

/** \ingroup NamedArguments
 * \returns the distribution \a distribution as the reference a step linearizes about, in place of
 * its input's own mean and spread (decisions.md [linearization-reference]): every method linearizes over it,
 * Linearized at its mean and a sigma-point method over its spread, and the result is carried to the
 * input's chart and applied to the input's own moments.
 *
 * A propagation and an update take it as a named argument, anywhere among their arguments, for the
 * state; transform() takes linearizedAbout(reference, input), a mark on the input it is for
 * (decisions.md [argument-wrappers]):
 *
 * \code
 * // A shadow filter linearized about the main filter's state, as a tracker's shadow does.
 * auto const about = Emrys::linearizedAbout(main.state());
 * shadow.propagate(dt, about);
 * auto const report = shadow.update(measurement, about);
 * \endcode
 *
 * Linearized about another estimate is the linearized Kalman filter of \ref Gelb1974 "Gelb (1974)",
 * about a nominal trajectory, here supplied at each step; about the step's own posterior it is
 * one iteration of the iterated update (see Iterated), and a sigma-point method's is the statistical
 * linear regression with respect to \a distribution of
 * \ref GarciaFernandez2015 "García-Fernández, Svensson, Morelande, and Särkkä (2015)".
 * The mark refers to \a distribution, so it is used as it is made or while
 * \a distribution lives.
 */
template <UncertainInput Distribution>
[[nodiscard]] LinearizedAbout<Distribution const &>
linearizedAbout(Distribution const & distribution)
{
    return {distribution};
}

/** \ingroup Transforms
 * linearizedAbout() of a temporary distribution is deleted, as withCross()'s is: the mark refers to
 * it, and it would be gone at the end of the full expression.
 */
template <UncertainInput Distribution>
void
linearizedAbout(Distribution const && distribution) = delete;

/** \ingroup NamedArguments
 * \returns the point \a point, a column vector, copied, as the reference a step linearizes at
 * (decisions.md [linearization-reference]). Only a linear method (Linearized) linearizes at a point; a
 * sigma-point method needs a distribution to spread over and refuses one at compile time.
 */
template <typename Derived>
[[nodiscard]] LinearizedAbout<typename Derived::PlainObject>
linearizedAbout(Eigen::MatrixBase<Derived> const & point)
{
    static_assert(Derived::ColsAtCompileTime == 1, "a point to linearize at is a column vector");
    return {typename Derived::PlainObject{point}};
}

/** \ingroup Marks
 * \returns \a input, an uncertain input of transform() or one marked by withCross(), marked to be
 * linearized about \a reference, a point or a distribution as linearizedAbout(reference) takes it
 * (decisions.md [linearization-reference], [argument-wrappers]). withCross() may mark the same input,
 * inside this mark or around it, and no other:
 *
 * \code
 * auto const y = transform(methods::linearized(), f, linearizedAbout(nominal, withCross(state)));
 * \endcode
 *
 * The mark refers to \a input, and to \a reference if it is a distribution, so it is used as it is made.
 */
template <typename Reference, typename Input>
[[nodiscard]] auto
linearizedAbout(Reference const & reference, Input const & input)
{
    static_assert(
        UncertainInput<Input> || internal::isCrossMarked<Input>,
        "linearizedAbout(reference, input) marks an uncertain input of transform(), or one marked by withCross()"
    );
    static_assert(
        !internal::ArgTraits<Input>::keepsSecondDifferences,
        "linearizedAbout() takes no input marked by withSecondDifferences(): the second differences are taken "
        "across the input's own spread, which a reference replaces"
    );
    using About = decltype(linearizedAbout(reference));
    using Held = std::conditional_t<UncertainInput<Input>, Input const &, Input>;
    return LinearizedInput<typename About::ReferenceType, Held>{linearizedAbout(reference), input};
}

/** \ingroup Transforms
 * linearizedAbout(reference, input) of a temporary input is deleted: the mark refers to it, and it would
 * be gone at the end of the full expression.
 */
template <typename R, UncertainInput In>
void
linearizedAbout(R const & reference, In const && input) = delete;

/** \ingroup Transforms
 * linearizedAbout(reference, input) of a temporary distribution as the reference is deleted, as
 * linearizedAbout(distribution)'s is.
 */
template <UncertainInput D, typename In>
void
linearizedAbout(D const && reference, In const & input) = delete;

namespace internal
{

/** \returns the distribution of \f$ y = f(\ldots) \f$ in \a outputSpace, with \a args passed to
 * \a f in order, computed by \a method (Linearized, or a sigma-point method): a %Gaussian in
 * \a outputSpace, or with an input marked by withCross(), an OutputWithCross. The positional
 * transform that every model's propagation is computed by; transform() builds on it.
 *
 * With a linearizedAbout() reference first among \a args, the input after it, the only one
 * withCross() may then mark, is linearized about the reference rather than over itself
 * (decisions.md [linearization-reference]): the affine model \f$ y \approx v \boxplus A \delta \f$ with
 * error covariance \f$ \Omega \f$ is taken at the reference's point, or over its distribution, in
 * the input's chart, and the result is its mean \f$ v \f$ and covariance
 * \f$ A P A^T + \Omega \f$, with cross-covariance \f$ P A^T \f$. About the input itself this is
 * the transform without a reference, to rounding.
 */
template <typename Method, typename F, typename OutputSpace, typename... Args>
    requires(IsSpace<OutputSpace> && crossCount<Args...> <= 1)
[[nodiscard]] auto
transformBy(Method const & method, F && f, OutputSpace const & outputSpace, Args const &... args)
{
    if constexpr (leadsWithReference<Args...>)
    {
        return transformAbout(method, f, outputSpace, args...);
    }
    else
    {
        using Problem = Transform<std::remove_reference_t<F>, OutputSpace, Args...>;
        Problem const problem{f, outputSpace, args...};
        return problem.assemble(transformResult(method, problem));
    }
}

/** transformBy() by Linearized of \a f over \a args from \a given, a GivenEvaluation of the function
 * at the means made before, in a batch of points (decisions.md [batched-functions]): \a f's
 * <tt>returnedFrom(value, jacobian)</tt> gives what its call there returns, and the result is, to within rounding,
 * transformBy() of the same call.
 */
template <typename Given, typename F, typename OutputSpace, typename... Args>
    requires(IsSpace<OutputSpace> && !leadsWithReference<Args...>)
[[nodiscard]] auto
transformGiven(Given const & given, F const & f, OutputSpace const & outputSpace, Args const &... args)
{
    using Problem = Transform<F const, OutputSpace, Args...>;
    Problem const problem{f, outputSpace, args...};
    return problem.assemble(linearizeReturnedFrom(problem, f.returnedFrom(given.value, given.jacobian)));
}

/** \returns the sigma-point \a method with the coordinates that the resolved model \a resolved names in
 * affine() factored out, a FactoredAt, where it names any, and \a method itself otherwise: the method
 * a staged transform spreads by, as transformStep() and transformMeasurementBy() spread theirs
 * (decisions.md [affine-coordinates], [batched-functions]). \a WholeState is the joint input's, as
 * affineCoordinates() takes it.
 */
template <bool WholeState, typename Method, typename R>
[[nodiscard]] auto
factoringAffine(Method const & method, R const & resolved)
{
    if constexpr (isSigmaPointMethod<Method> && R::factorsAffine())
    {
        return FactoredAt<R::affineSize(), R::affineMaxSize(), Method>{
            method,
            resolved.template affineCoordinates<WholeState>(),
            resolved.affineShared()
        };
    }
    else
    {
        return method;
    }
}

/** transformBy() by the sigma-point \a method of \a f over \a args from \a given, a GivenPoints: the
 * root that spread the points and the function's values at them, evaluated before in a batch of
 * several transforms' points (evaluatePointsForEach(), decisions.md [batched-functions]). The result
 * is, to within rounding, transformBy() of the same call. \a f is not called: an output space of a size not fixed
 * at compile time takes the outputs' rows.
 */
template <typename Method, typename Given, typename F, typename OutputSpace, typename... Args>
    requires(IsSpace<OutputSpace> && !leadsWithReference<Args...> && stagesPoints<Method>)
[[nodiscard]] auto
transformGivenPoints(
    Method const & method,
    Given const & given,
    F const & f,
    OutputSpace const & outputSpace,
    Args const &... args
)
{
    using Problem = Transform<F const, OutputSpace, Args...>;
    // A factored transform finishes from the Jacobians in the affine coordinates beside the outputs.
    auto const finish = [&](Problem const & problem) {
        if constexpr (isFactoredAt<Method>)
        {
            return problem.assemble(finishPoints(method, problem, given.root, given));
        }
        else
        {
            return problem.assemble(finishPoints(method, problem, given.root, given.outputs));
        }
    };
    if constexpr (Problem::OutputSize == Eigen::Dynamic
                  && requires(OutputSpace space, Eigen::Index n) { space.resize(n); })
    {
        OutputSpace sized = outputSpace;
        if (valueDimension(sized) != given.outputs.rows())
        {
            sized.resize(given.outputs.rows());
        }
        return finish(Problem{SizedOutput{}, f, sized, args...});
    }
    else
    {
        return finish(Problem{SizedOutput{}, f, outputSpace, args...});
    }
}

/** The first stages of the transforms of \a count %Gaussians by the sigma-point \a method, staged
 * (decisions.md [batched-functions]): <tt>withProblem(i, use)</tt> calls \a use with the Transform of
 * %Gaussian \a i, all of one function; each writes its root and, under \a policy, its points
 * (preparePoints()) into \a scratch, a buffer of \a Scalar from the filter's allocator, where
 * \a columns lays each point out, and the resolved model's batched function is then called once per
 * batch of its batchSize() of every %Gaussian's points, which it may take from several. \returns where
 * each %Gaussian's root and outputs are, which its transformGivenPoints() takes. Each output is the one
 * the %Gaussian's own call gives, since a column depends only on its own point.
 *
 * \a columns says, with \c rows(), \c workRows(), and \c batchSize(), the rows of the model's input, of
 * the work its call needs beside its output, and the most columns a call takes; with
 * <tt>put(problem, i, point, column, output)</tt>, the model's input at a point of %Gaussian \a i, whose
 * transform is \a problem, and anything of the transform's output there that the call leaves alone; and
 * with <tt>evaluate(outputs, x, work)</tt>, the call over a batch. It calls the resolved model itself, not
 * the transform's function, whose batch of a run-time number of columns would take storage of its own
 * [allocation]. Every %Gaussian's transform has the first's number of points and joint input's size,
 * and each is made with SizedOutput, so that none calls the function to size its output. Under a factored
 * transform (FactoredAt) the call writes the Jacobians in the affine coordinates too, with
 * <tt>evaluateFactored(outputs, jacobians, x, work, room, bytes, slot)</tt>, \c workRows(l) its work's rows
 * with \a l of them, any dual numbers it is differentiated in made in its \c dualBytes(columns) of
 * \a room's \a bytes at the batch's \a slot. The first \a kept scalars of \a scratch are the caller's, kept as they
 * were, and the rest follow them; \a withProblem may read them, through \a scratch, whose storage may move.
 */
template <typename Scalar, typename P, typename Method, typename WithProblem, typename Scratch, typename Columns>
    requires stagesPoints<Method>
[[nodiscard]] StagedPoints<Scalar>
evaluatePointsForEach(
    P && policy,
    Method const & method,
    Eigen::Index count,
    WithProblem const & withProblem,
    Scratch & scratch,
    Columns const & columns,
    Eigen::Index kept = 0
)
{
    using Matrix = MatrixOf<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::Dynamic, Eigen::Dynamic>;
    // A factored transform keeps no root, and its points' Jacobians in the affine coordinates.
    constexpr bool Factored = isFactoredAt<Method>;
    if (count == 0)
    {
        return StagedPoints<Scalar>{scratch.data() + kept, 0, 0, 0, 0};
    }
    auto sizes = std::array<Eigen::Index, 4>{};
    withProblem(Eigen::Index{0}, [&](auto const & problem) {
        sizes = {
            valueDimension(problem.outputSpace()),
            stagedPointCount(method, problem),
            problem.inputDifferenceSize(),
            Factored ? problem.outputDifferenceSize() : Eigen::Index{0}
        };
    });
    auto const [outRows, points, n, m] = sizes;
    Eigen::Index const d = Factored ? 0 : n;
    Eigen::Index const l = [&] {
        if constexpr (Factored)
        {
            return method.affine.size();
        }
        else
        {
            return Eigen::Index{0};
        }
    }();
    Eigen::Index const inRows = columns.rows();
    Eigen::Index const workRows = columns.workRows(l);
    Eigen::Index const size = columns.batchSize();
    Eigen::Index const total = points * count;
    Eigen::Index const slots = batchColumns<P>(total, size);
    // Every Gaussian's outputs, then its root, then its Jacobians, then its points' inputs, then the work of
    // a batch per slot, then the room of any dual numbers, aligned within whole scalars.
    Eigen::Index const rootsAt = outRows * total;
    Eigen::Index const jacobiansAt = rootsAt + d * d * count;
    Eigen::Index const inputsAt = jacobiansAt + m * l * total;
    Eigen::Index const workAt = inputsAt + inRows * total;
    Eigen::Index const roomAt = workAt + workRows * slots;
    std::size_t const bytes = Factored ? columns.template dualBytes<Scalar>(slots) : 0;
    scratch.resize(std::size_t(kept + roomAt) + (bytes + sizeof(Scalar) - 1) / sizeof(Scalar));
    Scalar * const data = scratch.data() + kept;
    forEachIndex(policy, count, [&](Eigen::Index i) {
        withProblem(i, [&](auto const & problem) {
            EMRYS_FILTER_ASSERT(
                stagedPointCount(method, problem) == points && problem.inputDifferenceSize() == n
                && "every transform of a staged step has the same points"
            );
            auto x = Eigen::Map<Matrix>{data + inputsAt + inRows * points * i, inRows, points};
            auto outputs = Eigen::Map<Matrix>{data + outRows * points * i, outRows, points};
            auto const put = [&](Eigen::Index k, auto const & point) {
                columns.put(problem, i, point, x.col(k), outputs.col(k));
            };
            if constexpr (Factored)
            {
                static_cast<void>(preparePoints(method, problem, put));
            }
            else
            {
                Eigen::Map<Matrix>{data + rootsAt + d * d * i, d, d} = preparePoints(method, problem, put);
            }
        });
    });
    forEachBatch(std::forward<P>(policy), total, size, [&](Eigen::Index begin, Eigen::Index length, Eigen::Index slot) {
        auto outputs = Eigen::Map<Matrix>{data + outRows * begin, outRows, length};
        auto work = Eigen::Map<Matrix>{data + workAt + workRows * slot, workRows, length};
        auto const x = Eigen::Map<Matrix const>{data + inputsAt + inRows * begin, inRows, length};
        if constexpr (Factored)
        {
            auto jacobians = Eigen::Map<Matrix>{data + jacobiansAt + m * l * begin, m, l * length};
            columns.evaluateFactored(outputs, jacobians, x, work, data + roomAt, bytes, slot);
        }
        else
        {
            columns.evaluate(outputs, x, work);
        }
    });
    return StagedPoints<Scalar>{data, count, outRows, points, d, m, l};
}

/** The tag of an input \a T of transform(): an uncertain input's space, a withCross() one's input's,
 * a Sure's space, and void for anything else.
 */
template <typename T>
struct TransformInputTagOf
{
    using type = void;  ///< not an input
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename T>
    requires(ArgTraits<T>::isUncertain)
struct TransformInputTagOf<T>
{
    using type = typename ArgTraits<T>::Input::SpaceType;
};

template <typename S, typename Vector>
struct TransformInputTagOf<Sure<S, Vector>>
{
    using type = S;
};

/// \endcond

/** The tag of an input \a T of transform() (TransformInputTagOf). */
template <typename T>
using TransformInputTag = typename TransformInputTagOf<T>::type;

/** The number of leading arguments of \a Args that are a model's named arguments: transform()'s named arguments,
 * before its inputs.
 */
template <typename... Args>
inline constexpr std::size_t leadingNamedArguments = [] {
    constexpr std::array<bool, sizeof...(Args) + 1> namedArguments{NamedArgument<Args>..., false};
    std::size_t n = 0;
    while (namedArguments[n])
    {
        ++n;
    }
    return n;
}();

/** Whether a named argument of \a Args follows an input. */
template <typename... Args>
inline constexpr bool namedArgumentAfterInput = [] {
    constexpr std::array<bool, sizeof...(Args) + 1> namedArguments{NamedArgument<Args>..., false};
    for (std::size_t i = leadingNamedArguments<Args...>; i < sizeof...(Args); ++i)
    {
        if (namedArguments[i])
        {
            return true;
        }
    }
    return false;
}();

/** The first of \a Ts that is not void, or void. */
template <typename... Ts>
struct FirstTypeOf
{
    using type = void;  ///< none
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename First, typename... Rest>
struct FirstTypeOf<First, Rest...>
{
    using type = std::conditional_t<std::is_void_v<First>, typename FirstTypeOf<Rest...>::type, First>;
};

/// \endcond

/** The scalar of the vector \a A that the positional transform passes for an uncertain input, or
 * void for a sure one.
 */
template <bool Uncertain, typename A>
struct UncertainScalarOf
{
    using type = void;  ///< a sure input
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename A>
struct UncertainScalarOf<true, A>
{
    using type = typename A::Scalar;
};

/// \endcond

/** \returns, as a std::type_identity, the reads() named argument of the measurement model \a Model applied
 * to \a Inputs by transform(), or ReadsWhole of the one input's space for a model without reads():
 * ModelTransform's ReadsArgument, computed outside the class so that no lambda sits in its body.
 */
template <typename Model, typename... Inputs>
[[nodiscard]] consteval auto
transformReadsArgument()
{
    if constexpr (readsWholeState<Model>)
    {
        static_assert(
            sizeof...(Inputs) == 1 && (ArgTraits<Inputs>::isUncertain && ...),
            "transform() of a function without reads() takes one uncertain input, the vector the function reads; "
            "name several inputs with reads(), each over a tagged space"
        );
        return std::type_identity<ReadsWhole<TransformInputTag<std::tuple_element_t<0, std::tuple<Inputs...>>>>>{};
    }
    else
    {
        return std::type_identity<typename Model::template NamedArgumentType<NamedArgumentKind::reads>>{};
    }
}

/** \returns whether the measurement model \a Model's output space is the space of its one unplaced
 * additive noise: ModelTransform's OutputFromNoise, computed outside the class so that no lambda sits
 * in its body.
 */
template <typename Model>
[[nodiscard]] consteval bool
transformOutputFromNoise()
{
    if constexpr (Model::template has<NamedArgumentKind::outputSpace> || Model::template has<NamedArgumentKind::writes>)
    {
        return false;
    }
    else if constexpr (Model::template has<NamedArgumentKind::additiveNoise>)
    {
        return Model::template NamedArgumentType<NamedArgumentKind::additiveNoise>::HasOwnSpace;
    }
    else
    {
        return false;
    }
}

/** \returns, as a std::type_identity, the output space of the measurement model \a Model over the
 * input space \a In: outputSpace()'s, the Composite of writes(), the noise's space where
 * \a OutputFromNoise, one the function names, or a Linear sized by what the function returns
 * (decisions.md [sensors]). ModelTransform's Out, computed outside the class so that no lambda sits
 * in its body.
 */
template <typename Model, typename In, bool OutputFromNoise>
[[nodiscard]] consteval auto
transformOutputSpace()
{
    using Function = typename Model::FunctionType;
    if constexpr (Model::template has<NamedArgumentKind::outputSpace>)
    {
        using Named = typename Model::template NamedArgumentType<NamedArgumentKind::outputSpace>;
        return std::type_identity<decltype(std::declval<Named const &>().in(std::declval<In const &>()))>{};
    }
    else if constexpr (Model::template has<NamedArgumentKind::writes>)
    {
        return std::type_identity<typename Model::template NamedArgumentType<NamedArgumentKind::writes>::OutputSpace>{};
    }
    else if constexpr (OutputFromNoise)
    {
        return std::type_identity<
            typename Model::template NamedArgumentType<NamedArgumentKind::additiveNoise>::Distribution::SpaceType>{};
    }
    else if constexpr (requires { typename Function::OutputSpaceType; })
    {
        return std::type_identity<typename Function::OutputSpaceType>{};
    }
    else
    {
        using Returned = decltype(vectorReturned(callForm(
            std::declval<Function const &>(),
            std::declval<In const &>(),
            std::declval<NoOutputSpace const &>(),
            std::declval<typename Moments<In, double>::VectorType const &>()
        )));
        using Evaluated = std::remove_cvref_t<decltype(valueOf(std::declval<Returned>()).eval())>;
        static_assert(Evaluated::ColsAtCompileTime == 1, "a transformed function must return a column vector");
        return std::type_identity<Linear<Evaluated::RowsAtCompileTime, Evaluated::MaxRowsAtCompileTime>>{};
    }
}

/** A measurement model \a Model applied to the inputs \a Inputs of a transform() (decisions.md
 * [transform-arguments]): the model's input space built from the inputs it reads, matched to reads() by
 * tag, or from the one input of a model without reads(); its output space; and the function the
 * positional transform calls, which gathers the model's input vector from the arguments it is given,
 * calls the model's function in the form it takes, and splits a returned Jacobian by uncertain input.
 * Valid while the model and the inputs are.
 */
template <typename Model, typename... Inputs>
class ModelTransform
{
public:

    /// whether the model reads the whole of its one input, with no reads()
    static constexpr bool Whole = readsWholeState<Model>;

    static constexpr std::size_t InputCount = sizeof...(Inputs);  ///< the inputs given

    /** Input \a J's type. */
    template <std::size_t J>
    using InputAt = std::tuple_element_t<J, std::tuple<Inputs...>>;

    /** Input \a J's tag. */
    template <std::size_t J>
    using TagAt = TransformInputTag<InputAt<J>>;

private:

    /** \returns whether input \a j is uncertain */
    [[nodiscard]] static consteval bool
    uncertain(std::size_t j)
    {
        constexpr std::array<bool, InputCount + 1> flags{ArgTraits<Inputs>::isUncertain..., false};
        return flags[j];
    }

    static_assert(
        ((!std::is_void_v<TransformInputTag<Inputs>>) && ...),
        "an input of transform() is an uncertain input, one marked by withCross() or linearizedAbout(reference, "
        "input), or sure<Tag>(value); its output space is a named argument, outputSpace(space), before the inputs"
    );
    static_assert(
        distinctTypes<TransformInputTag<Inputs>...>(),
        "two inputs of transform() have one tag; an input's tag names it once"
    );

    /** The reads() named argument, or ReadsWhole of the one input's space. */
    using ReadsArgument = typename decltype(transformReadsArgument<Model, Inputs...>())::type;

public:

    static constexpr std::size_t ItemCount = ReadsArgument::Count;  ///< the items read

    /** Item \a I of reads(). */
    template <std::size_t I>
    using Item = typename ReadsArgument::template Item<I>;

    /** The name item \a I is read under. */
    template <std::size_t I>
    using Name = typename Item<I>::NameType;

    /** The model's input space: the Composite of the names, or the one input's space. */
    using In = typename ReadsArgument::InputSpace;

    /** A vector in the input space, in \a T. */
    template <typename T>
    using InVector = typename Moments<In, T>::VectorType;

private:

    /** \returns the input item \a I reads, by the tag of its one-tag path, or InputCount */
    template <std::size_t I>
    [[nodiscard]] static consteval std::size_t
    inputOfItem()
    {
        if constexpr (Whole)
        {
            return 0;
        }
        else
        {
            using Path = typename Item<I>::PathType;
            static_assert(
                std::is_same_v<Path, TagPath<PathTag<Path>>>,
                "transform() matches each item of reads() to an input by its one tag, path<Tag> or "
                "on<Name>(path<Tag>); "
                "it has no state for a path of several tags to lie in"
            );
            constexpr std::array<bool, InputCount + 1> matches{
                std::is_same_v<TransformInputTag<Inputs>, PathTag<Path>>...,
                false
            };
            std::size_t j = 0;
            while (j < InputCount && !matches[j])
            {
                ++j;
            }
            return j;
        }
    }

    /** \returns the input item \a i reads */
    [[nodiscard]] static consteval std::size_t
    inputOf(std::size_t i)
    {
        return []<std::size_t... I>(std::size_t item, std::index_sequence<I...>) {
            std::size_t found = InputCount;
            ((I == item ? (found = inputOfItem<I>(), 0) : 0), ...);
            return found;
        }(i, std::make_index_sequence<ItemCount>{});
    }

    /** \returns whether every item \a I of reads() names an input given */
    template <std::size_t... I>
    [[nodiscard]] static consteval bool
    itemsGiven(std::index_sequence<I...>)
    {
        return ((inputOfItem<I>() < InputCount) && ...);
    }

public:

    /// whether every item of reads() names an input given, checked by inputsMatch()
    static constexpr bool ItemsGiven = itemsGiven(std::make_index_sequence<ItemCount>{});

private:

    /** \returns whether input \a j is read by an item */
    [[nodiscard]] static consteval bool
    inputRead(std::size_t j)
    {
        for (std::size_t i = 0; i < ItemCount; ++i)
        {
            if (inputOf(i) == j)
            {
                return true;
            }
        }
        return false;
    }

    /** \returns whether an item of reads() reads every input \a J */
    template <std::size_t... J>
    [[nodiscard]] static consteval bool
    inputsRead(std::index_sequence<J...>)
    {
        return (inputRead(J) && ...);
    }

public:

    /// whether an item of reads() reads every input given, checked by inputsMatch()
    static constexpr bool InputsRead = inputsRead(std::make_index_sequence<InputCount>{});

private:

    /** \returns the position of input \a j among the uncertain inputs, the order of the joint input */
    [[nodiscard]] static consteval std::size_t
    uncertainIndex(std::size_t j)
    {
        std::size_t k = 0;
        for (std::size_t i = 0; i < j; ++i)
        {
            if (uncertain(i))
            {
                ++k;
            }
        }
        return k;
    }

    /** The number of uncertain inputs. */
    static constexpr std::size_t UncertainCount = (std::size_t{ArgTraits<Inputs>::isUncertain} + ... + 0);

public:

    /** The model's function. */
    using Function = typename Model::FunctionType;

    /// whether the model's output space is the space of its one unplaced additive noise
    static constexpr bool OutputFromNoise = transformOutputFromNoise<Model>();

    /** The output space: outputSpace()'s, the Composite of writes(), the noise's space, one the
     * function names, or a Linear sized by what the function returns (decisions.md [sensors]).
     */
    using Out = typename decltype(transformOutputSpace<Model, In, OutputFromNoise>())::type;

    /** The model \a model applied to \a inputs, which both outlive this. */
    explicit ModelTransform(Model const & model, Inputs const &... inputs)
        : m_model{model}
        , m_inputs{inputs...}
        , m_in{makeIn()}
        , m_out{makeOut()}
    {
        if constexpr (Whole)
        {
            m_valueRows[0] = BlockRows{0, valueDimension(m_in)};
            m_differenceRows[0] = BlockRows{0, differenceDimension(m_in)};
        }
        else
        {
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                ((m_valueRows[I] = blockRows<Name<I>>(m_in), m_differenceRows[I] = differenceBlockRows<Name<I>>(m_in)),
                 ...);
            }(std::make_index_sequence<ItemCount>{});
        }
    }

    /** \returns the output space instance */
    [[nodiscard]] Out const &
    out() const
    {
        return m_out;
    }

    /** \returns the model's function at the inputs \a args, as the positional transform gives them:
     * a vector for each uncertain input and the input itself for a sure one. Its value, or a
     * WithJacobian with a block per uncertain input, in order.
     */
    template <typename... A>
    [[nodiscard]] auto
    operator()(A const &... args) const
    {
        return split(vectorReturned(callForm(m_model.function(), m_in, m_out, gathered(args...))));
    }

    /// whether values() gives the function for the value alone, which a transform evaluates
    static constexpr bool EvaluatesValues = true;

    /** The function for one call of the transform that gives a part of what operator()() gives. */
    template <bool Factored, bool Shared = true>
    struct Part
    {
        ModelTransform const & transform;  ///< the transform

        /** \returns the value alone, or with the Jacobian of the factored blocks alone */
        template <typename... A>
        [[nodiscard]] auto
        operator()(A const &... args) const
        {
            return transform.template evaluatePart<Factored, Shared>(args...);
        }
    };

    /** \returns the function that gives the value alone, which a transform evaluates at each of its
     * points, so that a function given writesJacobians() is asked for no Jacobian
     */
    [[nodiscard]] Part<false>
    values() const
    {
        return {*this};
    }

    /** \returns the function that gives the value with the Jacobian of the blocks the factored
     * transform reads alone, and without \a Shared not those whose Jacobian is shared either, as at
     * every point of a call after the first
     */
    template <bool Shared = true>
    [[nodiscard]] Part<true, Shared>
    factored() const
    {
        return {*this};
    }

    /** \returns operator()() of the value alone, or with \a Factored of the value with the Jacobian of
     * the blocks factoredBlocks() gives, zero in the other blocks' columns
     */
    template <bool Factored, bool Shared, typename... A>
    [[nodiscard]] auto
    evaluatePart(A const &... args) const
    {
        auto const x = gathered(args...);
        if constexpr (Factored)
        {
            constexpr auto wanted = factoredBlocks<std::tuple_size_v<InputBlocks<In>>, Shared>();
            return split(vectorReturned(callWantedForm(m_model.function(), wanted, m_in, m_out, x)));
        }
        else
        {
            return vectorReturned(callValueForm(m_model.function(), m_in, m_out, x));
        }
    }

    /// whether the model's function is given writesHessians(), so that hessiansPart() asks for them
    static constexpr bool WritesHessians = writesPointHessians<Function>;

    /** The function hessians() and methods::secondOrder() call at the inputs' means where the model's
     * function is given writesHessians(): hessiansAt().
     */
    struct HessiansPart
    {
        ModelTransform const & transform;  ///< the transform

        /** \returns hessiansAt() of \a args */
        template <typename... A>
        [[nodiscard]] auto
        operator()(A const &... args) const
        {
            return transform.hessiansAt(args...);
        }
    };

    /** \returns the function that asks the model's function for its Hessians (HessiansPart) */
    [[nodiscard]] HessiansPart
    hessiansPart() const
    {
        return {*this};
    }

    /** \returns the model's function, given writesHessians(), at the inputs \a args as the positional
     * transform gives them, with its Jacobian and Hessians over its own input carried to the joint
     * uncertain input: an item's columns go to its input's, and a sure input's are dropped
     * (decisions.md [splitting-hooks]). A WithHessians.
     */
    template <typename... A>
    [[nodiscard]] auto
    hessiansAt(A const &... args) const
    {
        static_assert(writesPointHessians<Function>);
        auto const x = gathered(args...);
        auto written = m_model.function().withHessians(m_in, m_out, x);
        using Info = TransformArgs<Inputs...>;
        using Written = decltype(written.jacobian);
        using Scalar = typename Written::Scalar;
        constexpr int Rows = Written::RowsAtCompileTime;
        constexpr int MaxRows = Written::MaxRowsAtCompileTime;
        using Jacobian = MatrixOf<Scalar, Rows, Info::differenceSize, MaxRows, Info::differenceMaxSize>;
        using Hessians = MatrixOf<
            Scalar,
            sizeProduct<Rows, Info::differenceSize>,
            Info::differenceSize,
            sizeProduct<MaxRows, Info::differenceMaxSize>,
            Info::differenceMaxSize>;
        std::array<Eigen::Index, InputCount + 1> const starts = jointStarts();
        Eigen::Index const n = starts[InputCount];
        Eigen::Index const m = written.jacobian.rows();
        Eigen::Index const whole = written.jacobian.cols();
        EMRYS_FILTER_ASSERT(
            written.hessians.rows() == m * whole && written.hessians.cols() == whole
            && "the Hessians have a square block per output difference coordinate"
        );
        Jacobian jacobian = Jacobian::Zero(m, n);
        Hessians hessians = Hessians::Zero(m * n, n);
        auto const forUncertainItems = [&](auto const & fn) {
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                (
                    [&] {
                        if constexpr (uncertain(inputOfItem<I>()))
                        {
                            fn(m_differenceRows[I], starts[inputOfItem<I>()]);
                        }
                    }(),
                    ...
                );
            }(std::make_index_sequence<ItemCount>{});
        };
        forUncertainItems([&](BlockRows const & a, Eigen::Index at) {
            jacobian.middleCols(at, a.size) += written.jacobian.middleCols(a.start, a.size);
            forUncertainItems([&](BlockRows const & b, Eigen::Index bt) {
                for (Eigen::Index k = 0; k < m; ++k)
                {
                    hessians.block(k * n + at, bt, a.size, b.size) +=
                        written.hessians.block(k * whole + a.start, b.start, a.size, b.size);
                }
            });
        });
        return WithHessians<std::remove_cvref_t<decltype(written.value)>, Jacobian, Hessians>{
            std::move(written.value),
            std::move(jacobian),
            std::move(hessians)
        };
    }

    /// whether the positional transform evaluates a batch of points in one call, evaluateBatch():
    /// the model's function is batched (decisions.md [batched-functions])
    static constexpr bool EvaluatesBatches = takesBatches<Function>;

    /** \returns the most points the model's batched function is given in one call (decisions.md [batched-functions]) */
    [[nodiscard]] Eigen::Index
    batchSize() const
        requires EvaluatesBatches
    {
        return batchSizeOf(m_model.function());
    }

    /** Writes into \a y the model's function at a batch of points, a column each in the output
     * space, by one call of the batched function: point \a j at column \a j of each uncertain input
     * among \a args, as the positional transform gives them, and at each sure input itself.
     */
    template <typename Y, typename... A>
    void
    evaluateBatch(Y & y, A const &... args) const
        requires EvaluatesBatches
    {
        callBatched(m_model.function(), m_in, m_out, gatherColumns<Y>(y.cols(), args...), y);
    }

    /** evaluateBatch() with the function's Jacobian over the items the method factors out written
     * into \a jacobians, a block of columns per point in the order of reads(), the coordinates
     * affineCoordinates() gives (internal::callBatchedWithJacobians())
     */
    template <typename Y, typename J, typename... A>
    void
    evaluateBatchWithAffineJacobians(Y & y, J & jacobians, A const &... args) const
        requires EvaluatesBatches
    {
        auto wanted = std::array<bool, std::tuple_size_v<InputBlocks<In>>>{};
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ((wanted[I] = itemFactored<I>()), ...);
        }(std::make_index_sequence<ItemCount>{});
        auto const x = gatherColumns<Y>(y.cols(), args...);
        callBatchedWithJacobians(
            m_model.function(),
            m_in,
            m_out,
            x,
            wanted,
            sharedBlocks<std::tuple_size_v<InputBlocks<In>>>(),
            y,
            jacobians
        );
    }

    /** \returns which blocks of the function's input the factored transform reads the Jacobian of,
     * one flag per block in order: the items factored out (itemFactored()), and without \a Shared not
     * those whose Jacobian the model shares; every block of a whole-input model's input, its one block
     */
    template <std::size_t Blocks, bool Shared = true>
    [[nodiscard]] static consteval std::array<bool, Blocks>
    factoredBlocks()
    {
        std::array<bool, Blocks> wanted{};
        if constexpr (!Whole && Blocks == ItemCount)
        {
            using SharedArgument = typename Model::template NamedArgumentType<NamedArgumentKind::sharedJacobians>;
            [&]<std::size_t... I>(std::index_sequence<I...>) consteval {
                ((wanted[I] = itemFactored<I>() && (Shared || !sharedNames<SharedArgument, Name<I>>)), ...);
            }(std::make_index_sequence<ItemCount>{});
        }
        else
        {
            wanted.fill(true);
        }
        return wanted;
    }

    /** \returns which blocks of the function's input the model shares the Jacobian of, the same at
     * every point of one call, one flag per block in order: the items its affine() names
     * shared(path<Name>); none of a whole-input model's input
     */
    template <std::size_t Blocks>
    [[nodiscard]] static constexpr std::array<bool, Blocks>
    sharedBlocks()
    {
        std::array<bool, Blocks> shared{};
        if constexpr (!Whole && Blocks == ItemCount)
        {
            using SharedArgument = typename Model::template NamedArgumentType<NamedArgumentKind::sharedJacobians>;
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                ((shared[I] = sharedNames<SharedArgument, Name<I>>), ...);
            }(std::make_index_sequence<ItemCount>{});
        }
        return shared;
    }

    /** \returns the inputs of a batch of \a count points, a column each in the input space, as many
     * columns as \a Y has at compile time: point \a j at column \a j of each uncertain input among
     * \a args, as the positional transform gives them, and at each sure input itself
     */
    template <typename Y, typename... A>
    [[nodiscard]] auto
    gatherColumns(Eigen::Index count, A const &... args) const
    {
        static_assert(sizeof...(A) == InputCount);
        using T = typename Y::Scalar;
        using X = MatrixOf<
            T,
            valueDimensionAtCompileTime<In>,
            Y::ColsAtCompileTime,
            maxValueDimensionAtCompileTime<In>,
            Y::MaxColsAtCompileTime>;
        auto const arguments = std::tuple<A const &...>{args...};
        auto x = internal::uninitialized<X>();
        x.resize(valueDimension(m_in), count);
        auto column = internal::uninitialized<InVector<T>>();
        column.resize(valueDimension(m_in));
        for (Eigen::Index j = 0; j < count; ++j)
        {
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                (gatherItem<I, T>(column, columnOf<inputOfItem<I>()>(std::get<inputOfItem<I>()>(arguments), j)), ...);
            }(std::make_index_sequence<ItemCount>{});
            x.col(j) = column;
        }
        return x;
    }

    /** \returns whether item \a I is one the method factors out: named in the model's affine() and an uncertain
     * input, in a linear space or one that is not (decisions.md [affine-coordinates])
     */
    template <std::size_t I>
    [[nodiscard]] static consteval bool
    itemFactored()
    {
        using AffineArgument = typename Model::template NamedArgumentType<NamedArgumentKind::affine>;
        return affineNames<AffineArgument, Name<I>> && uncertain(inputOfItem<I>());
    }

    /** \returns whether any item is factored out */
    [[nodiscard]] static consteval bool
    factorsAffine()
    {
        return []<std::size_t... I>(std::index_sequence<I...>) {
            return (itemFactored<I>() || ... || false);
        }(std::make_index_sequence<ItemCount>{});
    }

    /** \returns the difference dimension of the items factored out, or Eigen::Dynamic */
    [[nodiscard]] static consteval int
    affineSize()
    {
        return []<std::size_t... I>(std::index_sequence<I...>) {
            return sizeSum<(itemFactored<I>() ? valueDimensionAtCompileTime<DifferenceSpace<Name<I>>> : 0)...>;
        }(std::make_index_sequence<ItemCount>{});
    }

    /** \returns a bound on affineSize(), or Eigen::Dynamic */
    [[nodiscard]] static consteval int
    affineMaxSize()
    {
        return []<std::size_t... I>(std::index_sequence<I...>) {
            return sizeSum<(itemFactored<I>() ? maxValueDimensionAtCompileTime<DifferenceSpace<Name<I>>> : 0)...>;
        }(std::make_index_sequence<ItemCount>{});
    }

    /** \returns where each input's difference coordinates start in the joint uncertain input, and
     * last its size: a sure input takes none, so it starts where the next does
     */
    [[nodiscard]] std::array<Eigen::Index, InputCount + 1>
    jointStarts() const
    {
        std::array<Eigen::Index, InputCount + 1> starts{};
        [&]<std::size_t... J>(std::index_sequence<J...>) {
            (
                [&] {
                    starts[J + 1] = starts[J];
                    if constexpr (uncertain(J))
                    {
                        starts[J + 1] += argInput(std::get<J>(m_inputs)).differenceDimension();
                    }
                }(),
                ...
            );
        }(std::make_index_sequence<InputCount>{});
        return starts;
    }

    /** \returns the coordinates of the joint uncertain input that the method factors out, in the
     * order of reads(): each factored item's input's difference coordinates (decisions.md
     * [affine-coordinates])
     */
    [[nodiscard]] IndexVector<affineSize(), affineMaxSize()>
    affineCoordinates() const
    {
        std::array<Eigen::Index, InputCount + 1> const starts = jointStarts();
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
                        for (Eigen::Index r = 0; r < m_differenceRows[I].size; ++r)
                        {
                            result(next++) = starts[inputOfItem<I>()] + r;
                        }
                    }
                }(),
                ...
            );
        }(std::make_index_sequence<ItemCount>{});
        return result;
    }

    /** \returns for each coordinate affineCoordinates() gives, 1 where it is of an item whose
     * Jacobian is the same at every point of a call, one the model shares (sharedBlocks()) or a
     * constant item's, and 0 otherwise; all 0, or empty, where none is
     */
    [[nodiscard]] IndexVector<affineSize(), affineMaxSize()>
    affineShared() const
    {
        auto result = noSharedCoordinates<affineSize(), affineMaxSize()>();
        constexpr bool Any = []<std::size_t... I>(std::index_sequence<I...>) consteval {
            return ((itemFactored<I>() && sameJacobianAtEachPoint<Model, Name<I>>) || ... || false);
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
                            constexpr bool shared = sameJacobianAtEachPoint<Model, Name<I>>;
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

    /** \returns what \a transform, the positional transform, returns, with the model's additive noise
     * added: its covariance to the output's, as \f$ N \f$ of an OutputWithCross, and its mean moved
     * by the noise's mean. Without noise, \a transform's result is returned as it is built, not moved:
     * a move of a fixed-size matrix copies it.
     */
    template <typename Transform>
    [[nodiscard]] auto
    withNoise(Transform && transform) const
    {
        if constexpr (!Model::template has<NamedArgumentKind::additiveNoise>)
        {
            return std::forward<Transform>(transform)();
        }
        else
        {
            auto const placed = placeNoise(m_out, m_model.template namedArgument<NamedArgumentKind::additiveNoise>());
            auto const & noise = placed.distribution();
            static_assert(
                !isGaussianMixture<std::remove_cvref_t<decltype(noise)>>,
                "transform() adds one Gaussian noise; mixture noise gives a branch per component, which update() keeps"
            );
            return plusNoise(std::forward<Transform>(transform)(), noise);
        }
    }

private:

    /** \returns the input space instance: each item's name over its input's space, or the one input's */
    [[nodiscard]] In
    makeIn() const
    {
        if constexpr (Whole)
        {
            return argInput(std::get<0>(m_inputs)).space();
        }
        else
        {
            return [&]<std::size_t... I>(std::index_sequence<I...>) {
                return In{nameOf<Name<I>>(spaceOf<inputOfItem<I>()>())...};
            }(std::make_index_sequence<ItemCount>{});
        }
    }

    /** \returns input \a J's space */
    template <std::size_t J>
    [[nodiscard]] auto
    spaceOf() const
    {
        auto const & input = std::get<J>(m_inputs);
        if constexpr (isSure<std::remove_cvref_t<decltype(input)>>)
        {
            return input.space;
        }
        else
        {
            return argInput(input).space();
        }
    }

    /** \returns the output space instance: from outputSpace() at the input space, the noise's space,
     * a Linear sized by a function that knows its rows, or the empty instance, which the positional
     * transform sizes from the function's value where it is resizable
     */
    [[nodiscard]] Out
    makeOut() const
    {
        if constexpr (Model::template has<NamedArgumentKind::outputSpace>)
        {
            return m_model.template namedArgument<NamedArgumentKind::outputSpace>().in(m_in);
        }
        else if constexpr (OutputFromNoise)
        {
            return m_model.template namedArgument<NamedArgumentKind::additiveNoise>().distribution().space();
        }
        else if constexpr (!FixedSizeSpace<Out> && requires(Function const & f) { f.outputRows(); })
        {
            return Out{m_model.function().outputRows()};
        }
        else
        {
            return Out{};
        }
    }

    /** \returns the model's input vector at the inputs \a args, as the positional transform gives
     * them: a vector for each uncertain input and the input itself for a sure one
     */
    template <typename... A>
    [[nodiscard]] auto
    gathered(A const &... args) const
    {
        static_assert(sizeof...(A) == InputCount);
        using T = typename FirstTypeOf<typename UncertainScalarOf<ArgTraits<Inputs>::isUncertain, A>::type...>::type;
        auto const arguments = std::tuple<A const &...>{args...};
        auto x = internal::uninitialized<InVector<T>>();
        x.resize(valueDimension(m_in));
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (gatherItem<I, T>(x, std::get<inputOfItem<I>()>(arguments)), ...);
        }(std::make_index_sequence<ItemCount>{});
        return x;
    }

    /** Writes item \a I's block of the input vector \a x from \a argument, its input as the positional
     * transform gives it: a vector for an uncertain input, and a sure one's value.
     */
    template <std::size_t I, typename T, typename Argument>
    void
    gatherItem(InVector<T> & x, Argument const & argument) const
    {
        constexpr int Rows = valueDimensionAtCompileTime<Name<I>>;
        auto target = middleRowsOf<Rows>(x, m_valueRows[I].start, m_valueRows[I].size);
        if constexpr (uncertain(inputOfItem<I>()))
        {
            target = argument;
        }
        else
        {
            target = argument.value.template cast<T>();
        }
    }

    /** \returns input \a J at point \a j of a batch, \a argument as evaluateBatch() is given it: its
     * column \a j if the input is uncertain, and itself otherwise
     */
    template <std::size_t J, typename Argument>
    [[nodiscard]] static decltype(auto)
    columnOf(Argument const & argument, Eigen::Index j)
    {
        if constexpr (uncertain(J))
        {
            return argument.col(j);
        }
        else
        {
            return (argument);
        }
    }

    /** \returns what the function returned, \a returned, with a Jacobian over the whole input split
     * into a block per uncertain input, the columns of the items that read it summed
     */
    template <typename R>
    [[nodiscard]] auto
    split(R && returned) const
    {
        using Plain = std::remove_cvref_t<R>;
        if constexpr (!isWithJacobian<Plain> || Whole)
        {
            return std::forward<R>(returned);
        }
        else
        {
            auto const & jacobian = returned.jacobian;
            EMRYS_FILTER_ASSERT(
                jacobian.cols() == differenceDimension(m_in)
                && "a returned Jacobian has a column per difference coordinate of the function's input"
            );
            auto blocks = [&]<std::size_t... J_>(std::index_sequence<J_...>) {
                return std::tuple_cat(inputBlock<J_>(jacobian)...);
            }(std::make_index_sequence<InputCount>{});
            if constexpr (UncertainCount == 1)
            {
                return withJacobian(std::move(returned.value), std::move(std::get<0>(blocks)));
            }
            else
            {
                return withJacobian(std::move(returned.value), std::move(blocks));
            }
        }
    }

    /** \returns a tuple of the columns of \a jacobian for input \a J, the sum of the items that read
     * it, if it is uncertain, and an empty tuple otherwise
     */
    template <std::size_t J, typename Jacobian>
    [[nodiscard]] auto
    inputBlock(Jacobian const & jacobian) const
    {
        if constexpr (!uncertain(J))
        {
            return std::tuple<>{};
        }
        else
        {
            using Traits = ArgTraits<InputAt<J>>;
            using Block = MatrixOf<
                typename Jacobian::Scalar,
                Jacobian::RowsAtCompileTime,
                Traits::differenceSize,
                Jacobian::MaxRowsAtCompileTime,
                Traits::differenceMaxSize>;
            Block block = Block::Zero(jacobian.rows(), argInput(std::get<J>(m_inputs)).differenceDimension());
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                (
                    [&] {
                        if constexpr (inputOfItem<I>() == J)
                        {
                            block += jacobian.middleCols(m_differenceRows[I].start, m_differenceRows[I].size);
                        }
                    }(),
                    ...
                );
            }(std::make_index_sequence<ItemCount>{});
            return std::tuple{std::move(block)};
        }
    }

    Model const & m_model;                                ///< the model
    std::tuple<Inputs const &...> m_inputs;               ///< the inputs
    In m_in;                                              ///< the input space instance
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Out m_out;             ///< the output space instance
    std::array<BlockRows, ItemCount> m_valueRows{};       ///< each item's rows in the input's values
    std::array<BlockRows, ItemCount> m_differenceRows{};  ///< each item's rows in the input's differences
};

/** \returns the %Gaussian \a result with the noise \a noise added: its covariance, and its mean moved
 * by the noise's mean in the output space
 */
template <typename Space, typename Scalar, typename Noise>
[[nodiscard]] GaussianParams<Space, Scalar>
plusNoise(GaussianParams<Space, Scalar> const & result, Noise const & noise)
{
    using Matrix = typename GaussianParams<Space, Scalar>::MatrixType;
    Matrix cov = symmetricFromLower<Matrix>(result.covarianceLower());
    addNoiseCovariance(cov, noise);
    return GaussianParams<Space, Scalar>{
        result.space(),
        plusNoiseMean(result.space(), result.mean(), noise),
        std::move(cov)
    };
}

/** \returns \a result with \a inputs as \f$ N \f$, which it then holds, and \a mean as its output's mean, the
 * other parts kept
 */
template <
    typename InputSpace,
    typename Space,
    typename Form,
    typename Scalar,
    bool HoldsInputs,
    bool HoldsUnexplained,
    typename Matrix,
    typename Vector>
[[nodiscard]] OutputWithCross<InputSpace, Space, Form, Scalar, true, HoldsUnexplained>
withInputs(
    OutputWithCross<InputSpace, Space, Form, Scalar, HoldsInputs, HoldsUnexplained> const & result,
    Matrix && inputs,
    Vector && mean
)
{
    using Result = OutputWithCross<InputSpace, Space, Form, Scalar, true, HoldsUnexplained>;
    using OutputMatrix = typename Result::OutputMatrix;
    auto unexplained = [&] {
        if constexpr (HoldsUnexplained)
        {
            return OutputMatrix{result.unexplainedCovariance()};
        }
        else
        {
            return std::monostate{};
        }
    };
    auto const & space = result.output().space();
    if constexpr (std::is_same_v<Form, RootForm>)
    {
        return Result{
            space,
            std::forward<Vector>(mean),
            typename Result::RootMatrix{result.root()},
            typename Result::CrossMatrix{result.whitenedCross()},
            OutputMatrix{result.explainedCovariance()},
            std::forward<Matrix>(inputs),
            unexplained()
        };
    }
    else
    {
        return Result{
            space,
            std::forward<Vector>(mean),
            typename Result::JacobianMatrix{result.jacobian()},
            typename Result::CrossMatrix{result.crossCovariance()},
            OutputMatrix{result.explainedCovariance()},
            std::forward<Matrix>(inputs),
            unexplained()
        };
    }
}

/** \returns \a result as the type that holds \f$ N \f$, the part of the output covariance the other inputs
 * explain: \a result itself if it holds it, else a copy with \f$ N \f$ zero. For a caller whose transforms
 * may have other uncertain inputs or not, as a Rao-Blackwellized update's points with and without kernels.
 */
template <typename InputSpace, typename Space, typename Form, typename Scalar, bool HoldsInputs, bool HoldsUnexplained>
[[nodiscard]] OutputWithCross<InputSpace, Space, Form, Scalar, true, HoldsUnexplained>
holdingInputs(OutputWithCross<InputSpace, Space, Form, Scalar, HoldsInputs, HoldsUnexplained> const & result)
{
    if constexpr (HoldsInputs)
    {
        return result;
    }
    else
    {
        using Result = OutputWithCross<InputSpace, Space, Form, Scalar, true, HoldsUnexplained>;
        Eigen::Index const m = result.output().differenceDimension();
        return withInputs(
            result,
            typename Result::OutputMatrix{Result::OutputMatrix::Zero(m, m)},
            typename Result::OutputVector{result.output().mean()}
        );
    }
}

/** \returns the OutputWithCross \a result with the noise \a noise added to \f$ N \f$, the part of the
 * output covariance the other inputs explain, which it then holds, and its mean moved by the noise's mean
 */
template <
    typename InputSpace,
    typename Space,
    typename Form,
    typename Scalar,
    bool HoldsInputs,
    bool HoldsUnexplained,
    typename Noise>
[[nodiscard]] OutputWithCross<InputSpace, Space, Form, Scalar, true, HoldsUnexplained>
plusNoise(
    OutputWithCross<InputSpace, Space, Form, Scalar, HoldsInputs, HoldsUnexplained> const & result,
    Noise const & noise
)
{
    using Result = OutputWithCross<InputSpace, Space, Form, Scalar, true, HoldsUnexplained>;
    typename Result::OutputMatrix inputs = result.inputsCovariance();
    addNoiseCovariance(inputs, noise);
    return withInputs(
        result,
        std::move(inputs),
        typename Result::OutputVector{plusNoiseMean(result.output().space(), result.output().mean(), noise)}
    );
}

/** \returns the OutputWithSecondDifferences \a result with the noise \a noise added as to its root
 * form, and its second differences kept: an additive noise moves every point's output alike, so it
 * leaves them unchanged
 */
template <typename InputSpace, typename Space, typename Scalar, typename Noise>
[[nodiscard]] OutputWithSecondDifferences<InputSpace, Space, Scalar>
plusNoise(OutputWithSecondDifferences<InputSpace, Space, Scalar> const & result, Noise const & noise)
{
    using Base = OutputWithCross<InputSpace, Space, RootForm, Scalar>;
    return {
        plusNoise(static_cast<Base const &>(result), noise),
        typename OutputWithSecondDifferences<InputSpace, Space, Scalar>::SecondDifferencesMatrix{
            result.secondDifferences()
        }
    };
}

/** \returns the OutputWithMixedSecondDifferences \a result with the noise \a noise added as to its root
 * form, its second differences and mixed block kept: an additive noise moves every point's output alike
 * and adds nothing to a Jacobian
 */
template <typename InputSpace, typename Space, typename Scalar, int AffineSize, int AffineMaxSize, typename Noise>
[[nodiscard]] OutputWithMixedSecondDifferences<InputSpace, Space, Scalar, AffineSize, AffineMaxSize>
plusNoise(
    OutputWithMixedSecondDifferences<InputSpace, Space, Scalar, AffineSize, AffineMaxSize> const & result,
    Noise const & noise
)
{
    using Result = OutputWithMixedSecondDifferences<InputSpace, Space, Scalar, AffineSize, AffineMaxSize>;
    using Base = OutputWithSecondDifferences<InputSpace, Space, Scalar>;
    return Result{
        plusNoise(static_cast<Base const &>(result), noise),
        typename Result::MixedMatrix{result.mixedSecondDifferences()}
    };
}

/** \returns whether the inputs of the ModelTransform \a G match the items of its reads() one to one,
 * refusing at compile time where they don't. A function's check rather than the class's, so that a
 * compiler stops here before pushing mismatched inputs through.
 */
template <typename G>
[[nodiscard]] consteval bool
inputsMatch()
{
    static_assert(
        G::ItemsGiven,
        "the function reads an input that transform() was not given: give each item of reads() as an uncertain "
        "input over its tag's space, or as sure<Tag>(value)"
    );
    static_assert(
        G::InputsRead,
        "transform() was given an input the function does not read: reads() names each input by the tag of its "
        "space, and an untagged input is read only by a function without reads()"
    );
    return G::ItemsGiven && G::InputsRead;
}

/** \returns \a model pushed through by \a method at \a x, linearized about \a about, and \a rest (see
 * transformModel()), with its additive noise added
 */
template <typename Method, typename Model, typename Reference, typename X, typename... Rest>
[[nodiscard]] auto
transformModelAbout(
    Method const & method,
    Model const & model,
    LinearizedAbout<Reference> const & about,
    X const & x,
    Rest const &... rest
)
{
    using G = ModelTransform<Model, X, Rest...>;
    if constexpr (inputsMatch<G>())
    {
        auto const g = G{model, x, rest...};
        return g.withNoise([&] {
            return transformBy(method, g, g.out(), about, x, rest...);
        });
    }
}

/** The position of the input marked by linearizedAbout(reference, input) among \a Inputs, or their count
 * if none is.
 */
template <typename... Inputs>
inline constexpr std::size_t linearizedInputIndex = [] {
    constexpr std::array<bool, sizeof...(Inputs) + 1> isMarked{isLinearizedInput<Inputs>..., true};
    std::size_t i = 0;
    while (!isMarked[i])
    {
        ++i;
    }
    return i;
}();

/** \returns \a model pushed through by \a method at \a inputs (see transform()): the positional
 * transform of the model's function over the inputs, with its affine coordinates factored out of a
 * sigma-point method, and its additive noise added. An input marked by linearizedAbout(reference,
 * input) is passed to the positional transform right after its reference, which is the form it takes;
 * the inputs are matched to reads() by tag, so their order is free.
 */
template <typename Method, typename Model, typename... Inputs>
[[nodiscard]] auto
transformModel(Method const & method, Model const & model, Inputs const &... inputs)
{
    static_assert(
        Model::HasFunction,
        "a model known by its likelihood alone has no function for transform() to push its inputs through"
    );
    static_assert(
        !(isLinearizedAbout<Inputs> || ...),
        "transform() takes linearizedAbout(reference, input), a mark on the input it is for, rather than a "
        "reference before it"
    );
    static_assert(
        (std::size_t{isLinearizedInput<Inputs>} + ... + 0) <= 1,
        "transform() linearizes one input about a reference: give linearizedAbout(reference, input) once"
    );
    constexpr std::size_t K = linearizedInputIndex<Inputs...>;
    if constexpr (K < sizeof...(Inputs))
    {
        auto const all = std::tuple<Inputs const &...>{inputs...};
        auto const & marked = std::get<K>(all);
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return transformModelAbout(
                method,
                model,
                marked.about,
                marked.input,
                std::get<(I < K ? I : I + 1)>(all)...
            );
        }(std::make_index_sequence<sizeof...(Inputs) - 1>{});
    }
    else if constexpr (!inputsMatch<ModelTransform<Model, Inputs...>>())
    {
        return;
    }
    else
    {
        using G = ModelTransform<Model, Inputs...>;
        auto const g = G{model, inputs...};
        if constexpr (isSigmaPointMethod<Method> && G::factorsAffine())
        {
            auto const factored = FactoredAt<G::affineSize(), G::affineMaxSize(), Method>{
                method,
                g.affineCoordinates(),
                g.affineShared()
            };
            return g.withNoise([&] {
                return transformBy(factored, g, g.out(), inputs...);
            });
        }
        else
        {
            return g.withNoise([&] {
                return transformBy(method, g, g.out(), inputs...);
            });
        }
    }
}

}  // namespace internal

/** \ingroup Transforms
 * \returns the distribution of \f$ y = f(x) \boxplus v \f$ computed by \a method (Linearized, or a
 * sigma-point method), with \a f a function and \a args its named arguments followed by its inputs
 * (decisions.md [transform-arguments]): a %Gaussian in the output space, or with an input marked by
 * withCross(), an OutputWithCross.
 *
 * The function takes <tt>f(x)</tt>, <tt>f(inSpace, x)</tt>, or <tt>f(inSpace, outSpace, x)</tt>, as a measurement
 * model's does, and the named arguments are a measurement model's, each a call before the inputs:
 * reads(), whose items each name an input by its tag; writes() or outputSpace() for the output space;
 * affine(), the inputs the function is affine in, which a sigma-point method factors out
 * (decisions.md [affine-coordinates]); and additiveNoise(), one %Gaussian \f$ v \f$ added to the
 * output. Without reads(), \a f reads the one uncertain input whole, as \f$ x \f$. With it, each
 * input is a distribution over a tagged space, sure<Tag>(value), or one of them marked by
 * withCross(), matched to the items of reads() by tag, and \f$ x \f$ is a vector in their Composite,
 * read with <tt>block<Tag>(inSpace, x)</tt>. The output space is outputSpace()'s, given an instance or a
 * function of the input space; else the Composite of writes(); else the noise's space; else a Linear
 * sized by what \a f returns.
 *
 * An input marked by linearizedAbout(reference, input), the only one withCross() may then mark, is
 * linearized about the reference rather than over itself
 * (decisions.md [linearization-reference]): the affine model \f$ y \approx v \boxplus A \delta \f$ with
 * error covariance \f$ \Omega \f$ is taken at the reference's point, or over its distribution, in
 * the input's chart, and the result is its mean \f$ v \f$ and covariance
 * \f$ A P A^T + \Omega \f$, with cross-covariance \f$ P A^T \f$. About the input itself this is
 * the transform without a reference, to rounding.
 *
 * \code
 * auto const y = transform(methods::unscented(), [](auto const & x) { return polar(x); }, state);
 * auto const range = transform(methods::cubature(), rangeOf, reads(path<Position>, path<ScaleNoise>),
 *                              affine(path<ScaleNoise>), withCross(position), scaleNoise);
 * \endcode
 *
 * \sa \ref Transforms, condition(), linearizedAbout()
 */
template <typename Method, typename F, typename... Args>
    requires(
        !MeasurementModel<F> && !internal::isModel<F> && !internal::NamedArgument<F>
        && internal::crossCount<Args...> <= 1
    )
[[nodiscard]] auto
transform(Method const & method, F const & f, Args const &... args)
{
    static_assert(
        !internal::namedArgumentAfterInput<Args...>,
        "transform() takes its named arguments before its inputs: transform(method, f, reads(...), additiveNoise(...), "
        "inputs...)"
    );
    constexpr std::size_t NamedArguments = internal::leadingNamedArguments<Args...>;
    auto const all = std::tuple<Args const &...>{args...};
    return [&]<std::size_t... P, std::size_t... I>(std::index_sequence<P...>, std::index_sequence<I...>) {
        auto const model = measurementModel(f, std::get<P>(all)...);
        return internal::transformModel(method, model, std::get<NamedArguments + I>(all)...);
    }(std::make_index_sequence<NamedArguments>{}, std::make_index_sequence<sizeof...(Args) - NamedArguments>{});
}

/** \ingroup Transforms
 * \returns transform(method, f, named arguments..., inputs...) of the map without a function that the
 * affine() among \a named and \a args gives (decisions.md [transform-arguments]):
 * <tt>transform(method, affine(on<Position>(H), offset(c)), position)</tt>, whose update is exact
 * under every method.
 */
template <typename Method, internal::NamedArgument Named, typename... Args>
    requires(internal::crossCount<Args...> <= 1)
[[nodiscard]] auto
transform(Method const & method, Named const & named, Args const &... args)
{
    static_assert(
        !internal::namedArgumentAfterInput<Args...>,
        "transform(method, affine(...), ...) takes the rest of its named arguments before its inputs: "
        "transform(method, affine(...), additiveNoise(...), inputs...)"
    );
    constexpr std::size_t NamedArguments = internal::leadingNamedArguments<Args...>;
    auto const all = std::tuple<Args const &...>{args...};
    return [&]<std::size_t... P, std::size_t... I>(std::index_sequence<P...>, std::index_sequence<I...>) {
        auto const model = measurementModel(named, std::get<P>(all)...);
        return internal::transformModel(method, model, std::get<NamedArguments + I>(all)...);
    }(std::make_index_sequence<NamedArguments>{}, std::make_index_sequence<sizeof...(Args) - NamedArguments>{});
}

/** \ingroup Transforms
 * \returns the distribution of the measurement model \a model's output at \a inputs, computed by
 * \a method, as transform(method, f, named arguments..., inputs...) computes it with the model's function
 * and named arguments: the model's predicted measurement, with its additive noise, where the inputs are
 * the blocks it reads (decisions.md [transform-arguments]). A process model is refused, since its
 * step is propagate()'s.
 */
template <typename Method, typename Model, typename... Inputs>
    requires((MeasurementModel<Model> || internal::isModel<Model>) && internal::crossCount<Inputs...> <= 1)
[[nodiscard]] auto
transform(Method const & method, Model const & model, Inputs const &... inputs)
{
    static_assert(
        MeasurementModel<Model>,
        "transform() pushes its inputs through a measurement model or a function; a process model's step is "
        "propagate()'s"
    );
    static_assert(
        internal::leadingNamedArguments<Inputs...> == 0,
        "transform() of a model takes the model's own named arguments, so give the inputs alone after it"
    );
    return internal::transformModel(method, model, inputs...);
}

}  // namespace Emrys
