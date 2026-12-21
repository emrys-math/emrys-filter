#pragma once

/** \file
 * The transform methods, as policies made by their factories (decisions.md [policy-factories],
 * [method-per-measurement], [affine-coordinates], [returned-jacobians], [iterated-update],
 * [sigma-point-sets], [user-extension-points], [second-order-methods]): methods::linearized(), secondOrder(),
 * dividedDifference(), unscented(), fourthMomentUnscented(), cubature(), sphericalSimplex(), gaussHermite(), spread(),
 * and iterated(); the sources of Hessians by differences, finiteDifferences() and sigmaPointDifferences(); the
 * UnscentedRule and PointSet concepts a rule or a point set of the user's own meets; the TransformMethod
 * concept observe() requires of its method; and the WithJacobian of a function that knows its Jacobian. What each
 * method computes is in Transform.h. Read TransformArgs.h next.
 */

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include <Eigen/Eigenvalues>

#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Distributions/Roots.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

/** What a function returns to the library when it knows its Jacobian: its value, and the Jacobian
 * of its output differences in its uncertain inputs' differences, at the same point (decisions.md
 * [returned-jacobians]). The built-in models return one, and a user's function marked
 * writesJacobians() is read as one. Made by withJacobian().
 *
 * \a Jacobian is one matrix when the function has one uncertain input, and otherwise a
 * \c std::tuple of blocks, one per uncertain input in order, each with a row per output
 * difference coordinate and a column per difference coordinate of its input. A model's function
 * returns one matrix over its whole input instead, rows in its output's differences and columns in
 * its input's (decisions.md [returned-jacobians]).
 */
template <typename Value, typename Jacobian>
struct WithJacobian
{
    Value value;        ///< the function's value
    Jacobian jacobian;  ///< its Jacobian, one matrix or a tuple of blocks
};

/** What a function given writesHessians() gives hessians() (decisions.md [splitting-hooks]): its
 * value, its Jacobian over its whole input, and its Hessians over that input's differences, a square
 * block of rows per output difference coordinate, stacked.
 */
template <typename Value, typename Jacobian, typename Hessians>
struct WithHessians
{
    Value value;        ///< the function's value
    Jacobian jacobian;  ///< its Jacobian
    Hessians hessians;  ///< its Hessians, stacked
};

/** The unqualified \a T as a function stores it beside its Jacobian: a matrix expression
 * evaluated to a plain matrix, a tuple of them a tuple of plain matrices.
 */
template <typename T>
struct PlainResultOf
{
    /** \a T itself. */
    using type = T;
};

/// \cond INTERNAL_SPECIALIZATIONS
template <MatrixExpression T>
struct PlainResultOf<T>
{
    using type = typename T::PlainObject;
};

template <typename... Blocks>
struct PlainResultOf<std::tuple<Blocks...>>
{
    using type = std::tuple<typename PlainResultOf<std::remove_cvref_t<Blocks>>::type...>;
};

/// \endcond

/** The unqualified \a T as a function stores it beside its Jacobian. */
template <typename T>
using PlainResult = typename PlainResultOf<T>::type;

/** \returns \a f called with \a args, with a returned Eigen expression evaluated into a plain
 * matrix while the arguments are alive: an expression such as <tt>H * s</tt> refers to its
 * arguments, which the library builds as temporaries for the call, so read after the call it would
 * read freed memory. A plain value, a WithJacobian, or anything else is returned
 * as it is.
 */
template <typename F, typename... Args>
[[nodiscard]] decltype(auto)
callEvaluated(F & f, Args &&... args)
{
    using Returned = std::remove_cvref_t<decltype(f(std::forward<Args>(args)...))>;
    if constexpr (MatrixExpression<Returned> && !std::same_as<PlainResult<Returned>, Returned>)
    {
        return PlainResult<Returned>{f(std::forward<Args>(args)...)};
    }
    else
    {
        return f(std::forward<Args>(args)...);
    }
}

/** Whether \a F, called with \a Args, takes \a Scalar as its first template argument, given
 * explicitly: a function written <tt>[]\<typename T\>(auto const & x)</tt>, whose \c T no argument
 * deduces (decisions.md [function-scalars]). A generic function without a template parameter list
 * doesn't: \a Scalar would name its first argument's type, which a space or a vector is not.
 */
template <typename F, typename Scalar, typename... Args>
concept TakesScalar = requires(F & f, Args &&... args) { f.template operator()<Scalar>(std::forward<Args>(args)...); };

/** The function \a F, by reference, called with \a Scalar as its explicit template argument where it
 * takes one (TakesScalar) and as it is otherwise (decisions.md [function-scalars]). It is invocable
 * exactly where one of the two calls is, so the form a function takes is still told by overload
 * resolution (functionForm).
 */
template <typename Scalar, typename F>
struct WithScalar
{
    F & f;  ///< the function

    /** \returns \a f called with \a args, and with \a Scalar where it takes it */
    template <typename... Args>
        requires(TakesScalar<F, Scalar, Args...> || std::invocable<F &, Args...>)
    [[nodiscard]] decltype(auto)
    operator()(Args &&... args) const
    {
        if constexpr (TakesScalar<F, Scalar, Args...>)
        {
            return f.template operator()<Scalar>(std::forward<Args>(args)...);
        }
        else
        {
            return f(std::forward<Args>(args)...);
        }
    }
};

/** \returns \a f called with \a args as WithScalar calls it: with \a Scalar as its explicit template
 * argument where it takes one, a returned expression evaluated as callEvaluated() does
 */
template <typename Scalar, typename F, typename... Args>
[[nodiscard]] decltype(auto)
callWithScalar(F & f, Args &&... args)
{
    auto const supplied = WithScalar<Scalar, F>{f};
    return callEvaluated(supplied, std::forward<Args>(args)...);
}

/** The form a model's function \a F takes (decisions.md [model-arguments]), told by the count of its
 * arguments: 3 for the full form <tt>f(inSpace, outSpace, x, rest...)</tt>, 2 for <tt>f(inSpace, x, rest...)</tt>,
 * 1 for <tt>f(x, rest...)</tt>, and 0 when it is invocable in none. \a In and \a Out are the input and
 * output spaces, \a X the input vector, and \a Rest what follows it: a process model's step, a
 * batched function's output, or nothing. Each form is tried with the scalar of \a X as the explicit
 * template argument too (WithScalar). A count that does not match fails overload resolution before a
 * generic function's body is instantiated, so only the matching form's body is.
 */
template <typename F, typename In, typename Out, typename X, typename... Rest>
inline constexpr int functionForm = [] {
    using G = WithScalar<typename X::Scalar, F const> const &;
    return std::invocable<G, In const &, Out const &, X const &, Rest...> ? 3
         : std::invocable<G, In const &, X const &, Rest...>              ? 2
         : std::invocable<G, X const &, Rest...>                          ? 1
                                                                          : 0;
}();

/** \returns \a f called in the form it takes (functionForm): with the input space \a inSpace, the output
 * space \a outSpace, the input vector \a x, and \a rest; with \a inSpace, \a x, and \a rest; or with \a x and
 * \a rest; and in each with the scalar of \a x as its explicit template argument where it takes one
 * (WithScalar), a returned expression evaluated as callEvaluated() does
 */
template <typename F, typename In, typename Out, typename X, typename... Rest>
[[nodiscard]] decltype(auto)
callForm(F const & f, In const & inSpace, [[maybe_unused]] Out const & outSpace, X const & x, Rest &&... rest)
{
    constexpr int Form = functionForm<F, In, Out, X, Rest &&...>;
    static_assert(
        Form != 0,
        "a model's function takes h(x), h(inSpace, x), or h(inSpace, outSpace, x), and a process model's "
        "f(x, dt), f(inSpace, x, dt), or f(inSpace, outSpace, x, dt), with inSpace the input space, outSpace the "
        "output space, and x a vector in the input space; a batched function takes its output Y last; and each "
        "may take x's scalar as its one template parameter, []<typename T>(auto const & x)"
    );
    using Scalar = typename X::Scalar;
    if constexpr (Form == 3)
    {
        return callWithScalar<Scalar>(f, inSpace, outSpace, x, std::forward<Rest>(rest)...);
    }
    else if constexpr (Form == 2)
    {
        return callWithScalar<Scalar>(f, inSpace, x, std::forward<Rest>(rest)...);
    }
    else
    {
        return callWithScalar<Scalar>(f, x, std::forward<Rest>(rest)...);
    }
}

}  // namespace internal

namespace internal
{

/** \returns \a value with \a jacobian beside it, as the library's functions return a Jacobian they
 * know (see WithJacobian). Expressions are evaluated, and plain matrices passed as rvalues are moved.
 */
template <typename Value, typename Jacobian>
[[nodiscard]] WithJacobian<PlainResult<std::remove_cvref_t<Value>>, PlainResult<std::remove_cvref_t<Jacobian>>>
withJacobian(Value && value, Jacobian && jacobian)
{
    return {std::forward<Value>(value), std::forward<Jacobian>(jacobian)};
}

}  // namespace internal

/** The most points a PointSet may have over a fixed number of coordinates, which bounds the
 * compile-time size of its matrices: a transform by a set of more is refused at compile time,
 * and a GaussHermite rule of more by an assertion over a dynamic number of coordinates too.
 */
inline constexpr int MaxPointCount = 4096;

namespace internal
{

/** Whether \a Scalar takes a method's weights as constants computed at compile time: \c float or
 * \c double, to which a \c double computed by the compiler converts without loss of what the
 * scalar can hold. A method's parameters are compile-time constants (decisions.md [sigma-point-sets]), so the
 * scalars its weights reduce to over a fixed number of coordinates (Unscented's weights and
 * spread, the cubature radius and weight) are too; a \c float filter then holds them as \c float
 * constants and computes none of them. Any other scalar, such as an autodiff or a multiprecision
 * one, computes them at run time in its own arithmetic, at its own precision. What is sized by a
 * count, the spherical simplex's steps and the Gauss-Hermite rule, is computed at run time on
 * every transform (roadmap, Launch).
 */
template <typename Scalar>
inline constexpr bool takesDoubleConstants = std::same_as<Scalar, float> || std::same_as<Scalar, double>;

/** \returns the weights and the one-dimensional points of the Gauss-Hermite rule of \a Order points
 * (GaussHermite): the roots of the probabilists' Hermite polynomial \f$ H_p \f$, as the
 * eigenvalues of its symmetric tridiagonal recursion matrix, and the weights
 * \f$ p! / (p^2 H_{p-1}(\xi_i)^2) \f$, \ref Sarkka2013 "Särkkä (2013)", (6.14) and (6.17).
 */
template <typename Scalar, int Order>
[[nodiscard]] std::pair<Eigen::Matrix<Scalar, Order, 1>, Eigen::Matrix<Scalar, Order, 1>>
hermiteRule()
{
    using Vector = Eigen::Matrix<Scalar, Order, 1>;
    using Matrix = Eigen::Matrix<Scalar, Order, Order>;
    Matrix recursion = Matrix::Zero();
    for (int k = 1; k < Order; ++k)
    {
        recursion(k - 1, k) = Eigen::numext::sqrt(Scalar(k));
        recursion(k, k - 1) = recursion(k - 1, k);
    }
    auto const solver = Eigen::SelfAdjointEigenSolver<Matrix>{recursion, Eigen::EigenvaluesOnly};
    Vector const nodes = solver.eigenvalues();
    Scalar factorial = 1;
    for (int k = 2; k <= Order; ++k)
    {
        factorial *= Scalar(k);
    }
    auto weights = internal::uninitialized<Vector>();
    for (int i = 0; i < Order; ++i)
    {
        // H_{p-1}(x) by H_{k+1} = x H_k - k H_{k-1}, from H_0 = 1 and H_1 = x.
        Scalar previous = 1;
        Scalar current = nodes(i);
        for (int k = 1; k < Order - 1; ++k)
        {
            Scalar const next = nodes(i) * current - Scalar(k) * previous;
            previous = current;
            current = next;
        }
        Scalar const value = Order == 1 ? Scalar(1) : current;
        weights(i) = factorial / (Scalar(Order) * Scalar(Order) * value * value);
    }
    return {nodes, weights};
}

}  // namespace internal

/** \ingroup Transforms
 * \brief The parameters of the scaled unscented transform over a number of coordinates, in
 * \a Scalar, as an UnscentedRule gives them: \f$ \lambda = \alpha^2 (L + \kappa) - L \f$.
 */
template <typename Scalar>
struct UnscentedParams
{
    Scalar alpha;  ///< the spread of the points about the mean
    Scalar beta;   ///< the center point's extra covariance weight
    Scalar kappa;  ///< the secondary scaling
};

/** \ingroup Transforms
 * \brief The points of a sigma-point rule on one axis, as the rule's optional
 * <tt>axisPairs(n, j)</tt> gives them, by their index among its unit points: the center, at the mean,
 * and a pair at \f$ \pm c \, e_j \f$ for some \f$ c > 0 \f$, whose outputs give the second difference
 * along that axis (decisions.md [splitting-hooks]).
 */
struct AxisPoints
{
    Eigen::Index center;  ///< the point at the mean
    Eigen::Index plus;    ///< the point at \f$ +c \, e_j \f$
    Eigen::Index minus;   ///< the point at \f$ -c \, e_j \f$
};

/** \ingroup Transforms
 * \brief The source of hessians() and of methods::secondOrder() that takes central finite
 * differences of the function's values, made by finiteDifferences() (decisions.md [splitting-hooks]).
 */
struct FiniteDifferences
{
    /// the step along each joint input difference coordinate in its standard deviations; 0 for
    /// \f$ \epsilon^{1/4} \f$ of the scalar's machine epsilon
    double relativeStep = 0;
};

/** \ingroup Transforms
 * \returns the source of hessians() and of methods::secondOrder() that takes central finite
 * differences of the function's values, with the step along each joint input difference coordinate
 * \a relativeStep times its standard deviation, or, where \a relativeStep is 0,
 * \f$ \epsilon^{1/4} \f$ times it, with \f$ \epsilon \f$ the scalar's machine epsilon (decisions.md
 * [splitting-hooks]). The second difference's truncation error grows as the square of the step and
 * its rounding error as \f$ \epsilon \f$ over that square, so their sum is least for a step near
 * \f$ \epsilon^{1/4} \f$ of the coordinate's scale, here its standard deviation, which each uncertain
 * input must have positive along every coordinate. It costs \f$ 2 L^2 + 1 \f$ calls over \f$ L \f$
 * joint difference coordinates, and is used only when named, never in place of a function that
 * cannot be differentiated.
 */
[[nodiscard]] constexpr FiniteDifferences
finiteDifferences(double relativeStep = 0)
{
    return {relativeStep};
}

/** \ingroup Transforms
 * \brief The source of hessians() and of methods::secondOrder() that differences the function's
 * values along the columns of a root of the inputs' covariance, made by sigmaPointDifferences()
 * (decisions.md [splitting-hooks]).
 */
struct SigmaPointDifferences
{
    /// \f$ \gamma \f$, the step along each column of the root, in the root's units
    double scale = 1;
};

/** \ingroup Transforms
 * \returns the source of hessians() and of methods::secondOrder() that differences the function's
 * values at the sigma points of the inputs' %Gaussian, \f$ x_{\pm i} = \mu \boxplus \pm \gamma l_i \f$
 * and \f$ x_{\pm ij} = \mu \boxplus \pm \gamma (l_i + l_j) \f$, with \f$ l_i \f$ the columns of the
 * Cholesky factor \f$ L \f$ of the joint covariance and \f$ \gamma \f$ \a scale (\ref Raitoharju2012
 * "Raitoharju and Ali-Löytty (2012)"; \ref Raitoharju2015 "Raitoharju, Ali-Löytty, and Piché (2015)",
 * eq. 47). The second differences
 * \f[ Q_{ii} = h(x_{+i}) + h(x_{-i}) - 2 h(\mu), \quad
 *     Q_{ij} = \tfrac12 [h(x_{+ij}) + h(x_{-ij}) - 2 h(\mu) - Q_{ii} - Q_{jj}] \f]
 * give \f$ L^T H L = Q / \gamma^2 \f$, and the first differences \f$ J L \f$; hessians() returns
 * \f$ H \f$ and \f$ J \f$ in the joint differences, as its other sources do. Both are exact for a
 * quadratic function whatever the step. For any other, they are the curvature and slope of the
 * quadratic through the points, which take in the function over \f$ \gamma \f$ standard deviations,
 * where a Hessian at the mean sees only the mean: a function that is piecewise linear has none,
 * and differences across its kinks do. The step of the unscented transform, \f$ \alpha \sqrt{n + \kappa} \f$,
 * puts the points on its own; one standard deviation is the default.
 *
 * It costs \f$ n^2 + n + 1 \f$ calls over \f$ n \f$ joint difference coordinates, needs no derivative
 * of the function, and needs the joint covariance positive definite.
 */
[[nodiscard]] constexpr SigmaPointDifferences
sigmaPointDifferences(double scale = 1)
{
    return {scale};
}

namespace internal
{

/** Whether \a T is the FiniteDifferences source. */
template <typename T>
inline constexpr bool isFiniteDifferences = std::is_same_v<std::remove_cvref_t<T>, FiniteDifferences>;

/** Whether \a T is the SigmaPointDifferences source. */
template <typename T>
inline constexpr bool isSigmaPointDifferences = std::is_same_v<std::remove_cvref_t<T>, SigmaPointDifferences>;

/** Whether \a T is a source of hessians() that differences the function's values, which hessians()
 * and methods::secondOrder() take before the function: FiniteDifferences or SigmaPointDifferences.
 */
template <typename T>
inline constexpr bool isDifferenceSource = isFiniteDifferences<T> || isSigmaPointDifferences<T>;

}  // namespace internal

/** \ingroup Transforms
 * \brief The transform methods and the sigma-point rules, each made by its factory (decisions.md
 * [policy-factories], [method-per-measurement]): linearized(), secondOrder(), unscented(), cubature(),
 * sphericalSimplex(), gaussHermite(), and iterated(). The types beside them name a
 * method where a type is needed, as a filter's template argument.
 */
namespace methods
{

/** \ingroup Transforms
 * Linearized method: \f$ \bar y = f(\mu) \f$ and \f$ \Sigma_{yy} = \sum_i J_i \Sigma_i J_i^T \f$,
 * with the Jacobians \f$ J_i \f$ of \a f at the input means. Exact for an affine \a f.
 *
 * An \a f that writes its Jacobian with its value (writesJacobians()) is called once, at the means,
 * and that Jacobian used. Any other \a f is differentiated by forward-mode
 * [automatic differentiation](https://en.wikipedia.org/wiki/Automatic_differentiation), with
 * Eigen's \c AutoDiffScalar, and must be generic in its scalar type; one that returns plain
 * scalars when given dual numbers fails with a static_assert that says so. There is no numerical
 * differentiation by fixed steps: no one step size suits every input, and the covariance, which
 * should set it, is what the unscented methods already spread their points by (decisions.md [returned-jacobians]).
 */
struct Linearized
{};

/** \ingroup Transforms
 * \returns the Linearized method
 */
[[nodiscard]] constexpr Linearized
linearized()
{
    return {};
}

/** \ingroup Transforms
 * Second-order method: the second-order expansion of \a f at the input means, with the moments of
 * its quadratic terms under the inputs' %Gaussian,
 * \f[ \bar y = f(\mu) \boxplus \tfrac12 \textstyle\sum_k e_k \operatorname{tr}(H_k \Sigma), \quad
 *     \Sigma_{yy} = J \Sigma J^T + \Omega, \quad
 *     \Omega = \tfrac12 \textstyle\sum_{k, l} e_k e_l^T \operatorname{tr}(H_k \Sigma H_l \Sigma), \quad
 *     \Sigma_{xy} = \Sigma J^T, \f]
 * with \f$ J \f$ the Jacobian and \f$ H_k \f$ the Hessian of output difference coordinate \f$ k \f$, both
 * in the joint differences of the uncertain inputs, and \f$ \Sigma \f$ their joint covariance. Exact for a
 * quadratic \a f, mean and covariance both, where Linearized's mean is wrong by the first sum and its
 * covariance short by \f$ \Omega \f$. The cross-covariance is Linearized's: a %Gaussian's third central
 * moments are zero, so the quadratic terms are uncorrelated with the input. \f$ \Omega \f$ is the part of
 * the output covariance that no input explains (OutputWithCross::unexplainedCovariance()), a sum of
 * squares and so positive semidefinite.
 *
 * The quadratic approximation of a transform, Algorithm 5.3 of \ref Sarkka2013 "Särkkä (2013)",
 * §5.1, equations (5.21) to (5.23), which as a filter's prediction and update is the second-order
 * extended Kalman filter of \ref Athans1968 "Athans, Wishner, and Bertolini (1968)", as given in
 * \ref Sarkka2013 "Särkkä (2013)", §5.2, Algorithm 5.6, equations (5.44) to (5.47), for additive noise. Over
 * an input that is not additive, such as noise passed to \a f, it is Algorithm 5.3 over the joint input,
 * whose Hessians then hold the mixed terms of the state and the noise; Särkkä names that case and leaves
 * it out. Only this, the %Gaussian form, is offered: the truncated second-order filter drops the fourth
 * moments that make \f$ \Omega \f$ a sum of squares, and its covariance can be indefinite.
 *
 * The Hessians come from \a Source as hessians() takes them (decisions.md [splitting-hooks]): by
 * default from \a f itself where its model is given writesHessians(), and otherwise by automatic
 * differentiation forward over forward, for which \a f must be generic in its scalar; and from
 * differences of \a f's values only when named, <tt>secondOrder(finiteDifferences())</tt> or
 * <tt>secondOrder(sigmaPointDifferences())</tt>. The method needs the inputs' covariance, so it is not
 * a linearization at a point: the information forms take it through their covariance, as they take a
 * sigma-point method, and an Iterated method refuses it.
 *
 * \tparam Source  std::monostate for the Hessians \a f writes or automatic differentiation, or a
 *                 difference source, FiniteDifferences or SigmaPointDifferences
 */
template <typename Source = std::monostate>
struct SecondOrder
{
    static_assert(
        std::same_as<Source, std::monostate> || internal::isDifferenceSource<Source>,
        "a second-order method's source of Hessians is finiteDifferences() or sigmaPointDifferences(), or none for "
        "the Hessians the function writes or automatic differentiation"
    );

    Source source{};  ///< where the Hessians come from
};

/** \ingroup Transforms
 * \returns the SecondOrder method, whose Hessians are those the function writes, given
 * writesHessians(), or else by automatic differentiation
 */
[[nodiscard]] constexpr SecondOrder<>
secondOrder()
{
    return {};
}

/** \ingroup Transforms
 * \returns the SecondOrder method with its Hessians from differences of the function's values, \a source
 * being finiteDifferences() or sigmaPointDifferences()
 */
template <typename Source>
    requires internal::isDifferenceSource<Source>
[[nodiscard]] constexpr SecondOrder<Source>
secondOrder(Source source)
{
    return {source};
}

/** \ingroup Transforms
 * Divided-difference method: the function's values at the mean and at \f$ \mu \boxplus \pm h S_j \f$ for each
 * column \f$ S_j \f$ of a root of the joint covariance, \f$ 2L + 1 \f$ calls over \f$ L \f$ coordinates, and the
 * moments of the interpolating polynomial of \a Order through them. With \f$ e_{\pm j} \f$ the output's
 * differences from its value \f$ y_0 \f$ at the mean, the columns
 * \f[ S^{(1)}_j = \frac{e_{+j} - e_{-j}}{2h}, \qquad S^{(2)}_j = \frac{\sqrt{h^2 - 1}}{2h^2} (e_{+j} + e_{-j}) \f]
 * give the cross-covariance \f$ \Sigma_{xy} = S \, S^{(1)T} \f$ and the output covariance
 * \f$ S^{(1)} S^{(1)T} \f$ for \a Order 1, the mean being \f$ y_0 \f$, and
 * \f$ S^{(1)} S^{(1)T} + S^{(2)} S^{(2)T} \f$ for \a Order 2, whose mean is
 * \f$ y_0 \boxplus \tfrac{1}{2h^2} \sum_j (e_{+j} + e_{-j}) \f$. \f$ S^{(1)} \f$ is the part of the covariance
 * the inputs explain, through the root form's \f$ \Psi = S^{(1)T} \f$, and \f$ S^{(2)} S^{(2)T} \f$ the part none
 * explains (OutputWithCross::unexplainedCovariance()), a sum of squares and so positive semidefinite.
 *
 * The first- and second-order approximations of \ref Norgaard2000 "Nørgaard, Poulsen, and Ravn (2000)", as given
 * in their technical report, \ref Norgaard2004 "Nørgaard, Poulsen, and Ravn (2004)", §3.1, equations (25),
 * (27), and (29), and §3.2, equations (32), (41), and (43), which as a filter's prediction and update are its
 * DD1 and DD2 filters, §4.2 and §4.3, equations (93) to (115), the noise taken as one more input of the joint, as
 * their equation (95) takes it. The report's filters update the covariance's root by its equation (115); the
 * library's forms update theirs by their own arithmetic from the same moments. Each form spreads the points by
 * its own root (decisions.md [sigma-point-axes]), as the report allows any Cholesky factor, equation (22).
 *
 * \a IntervalSquared is \f$ h^2 \f$, best the kurtosis of the input's distribution, 3 for a %Gaussian, and at
 * least 1, equation (42). It is a compile-time constant, as Unscented's parameters are, so a \c float filter holds
 * no \c double (decisions.md [policy-factories]). The method is accepted wherever a sigma-point method is, but
 * not by Iterated, and not by methods::spread(): its points lie along the input's own root (decisions.md
 * [divided-difference-methods]).
 *
 * \tparam Order            1 for DD1 or 2 for DD2
 * \tparam IntervalSquared  \f$ h^2 \f$, at least 1
 */
template <int Order, double IntervalSquared = 3.0>
struct DividedDifference
{
    static_assert(Order == 1 || Order == 2, "a divided-difference method is of order 1 (DD1) or 2 (DD2)");
    static_assert(
        IntervalSquared >= 1,
        "a divided-difference method's squared interval h^2 is the kurtosis of the input's distribution, at least 1"
    );

    static constexpr int order = Order;                         ///< \a Order
    static constexpr double intervalSquared = IntervalSquared;  ///< \a IntervalSquared, \f$ h^2 \f$
};

/** \ingroup Transforms
 * \returns the DividedDifference method of \a Order, 1 for DD1 or 2 for DD2, with \f$ h^2 \f$
 * \a IntervalSquared, 3 for a %Gaussian (<tt>dividedDifference<2>()</tt>)
 */
template <int Order, double IntervalSquared = 3.0>
[[nodiscard]] constexpr DividedDifference<Order, IntervalSquared>
dividedDifference()
{
    return {};
}

/** \ingroup Transforms
 * Unscented method: \f$ 2L + 1 \f$ sigma points over the joint input space of dimension
 * \f$ L \f$, spread by \f$ \lambda = \alpha^2 (L + \kappa) - L \f$.
 *
 * The defaults \f$ \alpha = 1, \beta = 2, \kappa = 0 \f$ give a zero center mean weight and
 * positive weights otherwise, so the covariance is positive semidefinite by construction;
 * \f$ \beta = 2 \f$ is optimal for %Gaussian inputs. The other points sit at \f$ \sqrt{L} \f$
 * standard deviations, 2 over four coordinates and 3.9 over fifteen, so over a large input \a f is
 * evaluated far into the tails. Sigma points are
 * normalized in their inputs' spaces before \a f sees them, and the output mean is a
 * tangent-space mean in the output space.
 *
 * The scaled unscented transform of \ref Julier2004 "Julier and Uhlmann (2004)", as given in
 * \ref Sarkka2013 "Särkkä (2013)", §5.5, equations (5.74) to (5.77), with
 * their \f$ \alpha \f$, \f$ \beta \f$, and \f$ \kappa \f$; the weights are in
 * internal::sigmaWeights().
 *
 * The parameters are compile-time constants, as a Periodic coordinate's interval is
 * (<tt>unscented<0.5>()</tt>), so the method is an empty tag and a \c float filter converts them to
 * \c float constants where it computes the weights, holding no \c double. They are the same over
 * every number of coordinates; FourthMomentUnscented, or an UnscentedRule of the user's own, chooses
 * them by it.
 *
 * \tparam Alpha  the spread of the points about the mean, in \f$ (0, 1] \f$
 * \tparam Beta   the center point's extra covariance weight; 2 for %Gaussian inputs
 * \tparam Kappa  the secondary scaling, usually 0
 */
template <double Alpha = 1.0, double Beta = 2.0, double Kappa = 0.0>
struct Unscented
{
    static_assert(Alpha > 0, "the unscented transform's alpha must be positive");

    static constexpr double alpha = Alpha;  ///< \a Alpha
    static constexpr double beta = Beta;    ///< \a Beta
    static constexpr double kappa = Kappa;  ///< \a Kappa

    /** \returns \a Alpha, \a Beta, and \a Kappa in \a Scalar, over any number of coordinates */
    template <typename Scalar>
    [[nodiscard]] static constexpr UnscentedParams<Scalar>
    params(Eigen::Index /*n*/)
    {
        return {Scalar(Alpha), Scalar(Beta), Scalar(Kappa)};
    }
};

/** \ingroup Transforms
 * \returns the Unscented method with the parameters \a Alpha, \a Beta, and \a Kappa
 * (<tt>unscented<0.5>()</tt>)
 */
template <double Alpha = 1.0, double Beta = 2.0, double Kappa = 0.0>
[[nodiscard]] constexpr Unscented<Alpha, Beta, Kappa>
unscented()
{
    return {};
}

/** \ingroup Transforms
 * Unscented method with \f$ \alpha = 1 \f$, \f$ \beta = 0 \f$, and \f$ \kappa = 3 - L \f$ over
 * \f$ L \f$ coordinates, so that \f$ L + \lambda = 3 \f$: the points sit at \f$ \sqrt 3 \f$
 * standard deviations along each column of the root whatever \f$ L \f$ is, and their fourth moment
 * along each column is a %Gaussian's, 3.
 *
 * The choice of \f$ \kappa \f$ for a %Gaussian input of \ref Julier2004 "Julier and Uhlmann (2004)",
 * whose Appendix II gives it as the center weight \f$ W^{(0)} = 1 - L / 3 \f$
 * (\ref Sarkka2013 "Särkkä (2013)", §6.5, at equation (6.45)).
 * The center point's weight is \f$ 1 - L / 3 \f$, negative over more than three coordinates, so the
 * covariance is a difference of positive terms there and can be indefinite; a square-root form
 * downdates by the center's column. \f$ \beta = 0 \f$ because the points already carry the fourth
 * moment that \f$ \beta = 2 \f$ makes up for. An UnscentedRule, as Unscented is, whose
 * parameters depend on the number of coordinates: over a fixed number, the compiler computes its
 * weights as it does Unscented's.
 */
struct FourthMomentUnscented
{
    /** \returns \f$ \alpha = 1 \f$, \f$ \beta = 0 \f$, and \f$ \kappa = 3 - n \f$ in \a Scalar */
    template <typename Scalar>
    [[nodiscard]] static constexpr UnscentedParams<Scalar>
    params(Eigen::Index n)
    {
        return {Scalar(1), Scalar(0), Scalar(3) - Scalar(n)};
    }
};

/** \ingroup Transforms
 * \returns the FourthMomentUnscented method
 */
[[nodiscard]] constexpr FourthMomentUnscented
fourthMomentUnscented()
{
    return {};
}

/** \ingroup Transforms
 * Cubature method: the \f$ 2L \f$ points \f$ \mu \boxplus \pm \sqrt{L} \, S_j \f$ over the joint
 * input space of dimension \f$ L \f$, for each column \f$ S_j \f$ of a root of the joint
 * covariance, equally weighted by \f$ 1 / (2L) \f$, with no center point and no parameter. Exact
 * for polynomials of degree three in a %Gaussian input. Over no coordinates it is the mean alone.
 *
 * The third-degree spherical-radial cubature rule of the cubature Kalman filter of Arasaratnam
 * and Haykin (2009), as \ref Arasaratnam2010 "Arasaratnam, Haykin, and Hurd (2010)", §IV-A, state
 * it. It is Unscented with \f$ \alpha = 1, \beta = 0, \kappa = 0 \f$, whose center point has
 * weight zero, without evaluating the function there. The output mean is a tangent-space mean
 * about the first point's output (decisions.md [sigma-point-sets]).
 */
struct Cubature
{
    /** \returns the points over \a n coordinates, \f$ 2n \f$ */
    [[nodiscard]] static constexpr Eigen::Index
    pointCount(Eigen::Index n)
    {
        return 2 * n;
    }

    /** Fills \a points, \f$ n \times 2n \f$, with \f$ \pm \sqrt{n} \, e_i \f$, the plus points first, and
     * \a weights with \f$ 1 / (2n) \f$ each, over \f$ n > 0 \f$ coordinates; over a fixed \a n in
     * \c float or \c double the constants are the compiler's (internal::takesDoubleConstants).
     *
     * \returns the point the output mean is taken about, the first
     */
    template <typename Points, typename Weights>
    static Eigen::Index
    unitPoints(Eigen::Index n, Points & points, Weights & weights)
    {
        using Scalar = typename Points::Scalar;
        constexpr int N = Points::RowsAtCompileTime;
        points.setZero();
        if constexpr (N != Eigen::Dynamic && N > 0 && internal::takesDoubleConstants<Scalar>)
        {
            constexpr Scalar radius = Scalar(internal::compileTimeSqrt(double(N)));
            points.diagonal().setConstant(radius);
            points.rightCols(N).diagonal().setConstant(-radius);
            weights.setConstant(Scalar(1.0 / (2.0 * N)));
        }
        else
        {
            Scalar const radius = Eigen::numext::sqrt(Scalar(n));
            for (Eigen::Index i = 0; i < n; ++i)
            {
                points(i, i) = radius;
                points(i, n + i) = -radius;
            }
            weights.setConstant(Scalar(1) / Scalar(2 * n));
        }
        return 0;
    }
};

/** \ingroup Transforms
 * \returns the Cubature method
 */
[[nodiscard]] constexpr Cubature
cubature()
{
    return {};
}

/** \ingroup Transforms
 * Spherical simplex method: \f$ L + 2 \f$ points over the joint input space of dimension \f$ L \f$,
 * the mean with weight \a centerWeight \f$ W_0 \f$ and \f$ L + 1 \f$ points of weight
 * \f$ (1 - W_0) / (L + 1) \f$ on a sphere of radius \f$ \sqrt{L / (1 - W_0)} \f$ about it, in
 * the coordinates of a root of the joint covariance. The fewest points that match a mean and a
 * covariance, plus the center, for a function too costly to evaluate \f$ 2L + 1 \f$ times. The
 * points are not symmetric about the mean, so odd moments of the input are not matched as the
 * symmetric sets match them.
 *
 * The spherical simplex set of \ref Julier2003 "Julier (2003)", by the construction of \ref Julier2004 "Julier and
 * Uhlmann (2004)", Appendix III, which places all but the center at one distance from it,
 * \f$ \sqrt{L / (1 - W_0)} \f$. No free source describes the construction. The output mean is a
 * tangent-space mean about the center's output (decisions.md [sigma-point-sets]). Its parameter is a
 * compile-time constant, as Unscented's are.
 *
 * \tparam CenterWeight  \f$ W_0 \f$, the center point's weight, in \f$ [0, 1) \f$
 */
template <double CenterWeight = 0.0>
struct SphericalSimplex
{
    static_assert(CenterWeight >= 0 && CenterWeight < 1, "a spherical simplex's center weight must be in [0, 1)");

    static constexpr double centerWeight = CenterWeight;  ///< \a CenterWeight

    /** \returns the points over \a n coordinates, \f$ n + 2 \f$ */
    [[nodiscard]] static constexpr Eigen::Index
    pointCount(Eigen::Index n)
    {
        return n + 2;
    }

    /** Fills \a points, \f$ n \times (n + 2) \f$, with the center, then the \f$ n + 1 \f$ points of the
     * recursion of \ref Julier2004 "Julier and Uhlmann (2004)", Appendix III, step 4, whose coordinate
     * \f$ j \f$ is \f$ -1 / \sqrt{j (j + 1) W_1} \f$ at points 1 to \f$ j \f$,
     * \f$ j / \sqrt{j (j + 1) W_1} \f$ at point \f$ j + 1 \f$, and zero after, and \a weights with
     * \f$ W_0 \f$ and \f$ W_1 = (1 - W_0) / (n + 1) \f$, over \f$ n > 0 \f$ coordinates.
     *
     * \returns the point the output mean is taken about, the center
     */
    template <typename Points, typename Weights>
    static Eigen::Index
    unitPoints(Eigen::Index n, Points & points, Weights & weights)
    {
        using Scalar = typename Points::Scalar;
        points.setZero();
        Scalar const center = Scalar(CenterWeight);
        Scalar const pointWeight = (Scalar(1) - center) / Scalar(n + 1);
        weights(0) = center;
        weights.tail(n + 1).setConstant(pointWeight);
        for (Eigen::Index j = 1; j <= n; ++j)
        {
            Scalar const step = Scalar(1) / Eigen::numext::sqrt(Scalar(j * (j + 1)) * pointWeight);
            points.row(j - 1).segment(1, j).setConstant(-step);
            points(j - 1, j + 1) = Scalar(j) * step;
        }
        return 0;
    }
};

/** \ingroup Transforms
 * \returns the SphericalSimplex method with the center weight \a CenterWeight
 * (<tt>sphericalSimplex<0.5>()</tt>)
 */
template <double CenterWeight = 0.0>
[[nodiscard]] constexpr SphericalSimplex<CenterWeight>
sphericalSimplex()
{
    return {};
}

/** \ingroup Transforms
 * Gauss-Hermite method: the product rule of \a Order points per coordinate over the joint input
 * space of dimension \f$ L \f$, \f$ \mathrm{Order}^L \f$ points in the coordinates of a root of
 * the joint covariance. Each coordinate takes the roots of the probabilists' Hermite polynomial
 * of degree \a Order, and a point's weight is the product of its coordinates' weights. Exact for
 * polynomials of degree up to \f$ 2 \, \mathrm{Order} - 1 \f$ in each coordinate of a %Gaussian
 * input. The count grows exponentially in \f$ L \f$, so the method is for small inputs, such as
 * the coordinates a model's affine() leaves nonlinear, and a joint input of more than MaxPointCount points
 * is refused: at compile time where its size is fixed, by an assertion otherwise.
 *
 * The Gauss-Hermite Kalman filter of \ref Ito2000 "Ito and Xiong (2000)" as \ref Sarkka2013 "Särkkä (2013)",
 * algorithms 6.5 and 6.6, give it: the one-dimensional points as the roots of \f$ H_p \f$, computed
 * as that book advises as the eigenvalues of the symmetric tridiagonal matrix of the recursion
 * (6.14), with \f$ \sqrt{k} \f$ beside the diagonal, and the weights by equation (6.17),
 * \f$ W_i = p! / (p^2 H_{p-1}(\xi_i)^2) \f$. The output mean is a tangent-space mean about the
 * output of the point of greatest weight, the center when \a Order is odd (decisions.md [sigma-point-sets]).
 *
 * \tparam Order  the points per coordinate, at least 1; 3 is exact for a quadratic function's
 *                mean and covariance
 */
template <int Order = 3>
struct GaussHermite
{
    static_assert(Order >= 1, "a Gauss-Hermite rule has at least one point per coordinate");
    static constexpr int PointsPerCoordinate = Order;  ///< \a Order

    /** \returns the points over \a n coordinates, \f$ \mathrm{Order}^n \f$, or one more than
     * MaxPointCount once past it, so that the count never overflows
     */
    [[nodiscard]] static constexpr Eigen::Index
    pointCount(Eigen::Index n)
    {
        Eigen::Index count = 1;
        for (Eigen::Index i = 0; i < n && count <= MaxPointCount; ++i)
        {
            count *= Order;
        }
        return std::min<Eigen::Index>(count, MaxPointCount + 1);
    }

    /** Fills \a points, \f$ n \times \mathrm{Order}^n \f$, with every combination of the one-dimensional
     * points of internal::hermiteRule(), the first coordinate varying fastest, and \a weights with the
     * product of each point's coordinates' weights, over \f$ n > 0 \f$ coordinates; asserts that the
     * points are within MaxPointCount.
     *
     * \returns the point the output mean is taken about: the one of greatest weight, the first of any tie
     */
    template <typename Points, typename Weights>
    static Eigen::Index
    unitPoints(Eigen::Index n, Points & points, Weights & weights)
    {
        using Scalar = typename Points::Scalar;
        Eigen::Index const count = weights.size();
        EMRYS_FILTER_ASSERT(
            count <= MaxPointCount && "a Gauss-Hermite rule over this many coordinates has too many points"
        );
        auto const [nodes, nodeWeights] = internal::hermiteRule<Scalar, Order>();
        for (Eigen::Index k = 0; k < count; ++k)
        {
            Eigen::Index digits = k;
            Scalar weight = 1;
            for (Eigen::Index i = 0; i < n; ++i)
            {
                Eigen::Index const digit = digits % Order;
                digits /= Order;
                points(i, k) = nodes(digit);
                weight *= nodeWeights(digit);
            }
            weights(k) = weight;
        }
        Eigen::Index reference = 0;
        static_cast<void>(internal::maxCoeffAndIndex(weights, reference));
        return reference;
    }

    /** \returns the center of the grid over \a n coordinates and the outermost pair of points on axis
     * \a j, the center's coordinates but \a j's, which takes the least and the greatest node: the
     * layout second differences read (decisions.md [splitting-hooks]). Only an odd \a Order has a
     * center, and one point per coordinate has no pair, so the rule declares it only for an odd
     * \a Order of 3 or more.
     */
    [[nodiscard]] static constexpr AxisPoints
    axisPairs(Eigen::Index n, Eigen::Index j)
        requires(Order % 2 == 1 && Order >= 3)
    {
        constexpr Eigen::Index middle = (Order - 1) / 2;
        Eigen::Index center = 0;
        Eigen::Index place = 1;
        Eigen::Index axisPlace = 1;
        for (Eigen::Index i = 0; i < n; ++i)
        {
            if (i == j)
            {
                axisPlace = place;
            }
            center += middle * place;
            place *= Order;
        }
        return {center, center + middle * axisPlace, center - middle * axisPlace};
    }
};

/** \ingroup Transforms
 * \returns the GaussHermite method of \a Order points per coordinate (<tt>gaussHermite<3>()</tt>)
 */
template <int Order = 3>
[[nodiscard]] constexpr GaussHermite<Order>
gaussHermite()
{
    return {};
}

}  // namespace methods

/** \ingroup Transforms
 * \brief A rule for the scaled unscented transform's parameters by the number of coordinates it
 * spreads its points over: a method that places Unscented's \f$ 2L + 1 \f$ points with Unscented's
 * weights, at the \f$ \alpha \f$, \f$ \beta \f$, and \f$ \kappa \f$ it gives for each \f$ L \f$.
 *
 * Unscented and FourthMomentUnscented are the library's. One of the user's own is any type with
 * the static member below, with nothing of the library's specialized, and is then a
 * TransformMethod: a measurement's method and a filter's propagation method, which spreads its
 * points over the coordinates a model's affine() does not name (decisions.md
 * [user-extension-points], [affine-coordinates]). docs/sigma-points.md
 * writes one.
 *
 * - <tt>template \<typename Scalar\> static constexpr UnscentedParams\<Scalar\> params(Eigen::Index n)</tt>:
 *   the parameters over \f$ n > 0 \f$ coordinates, computed in \a Scalar, so that a \c float filter
 *   computes no \c double [embedded-builds]. It is a constant expression for a constant \a n, so
 *   that the compiler computes the weights of a fixed-size input in \c float or \c double, and there
 *   it must give \f$ \alpha^2 (n + \kappa) > 0 \f$ or the transform fails to compile; elsewhere the
 *   transform asserts it.
 *
 * Over no coordinates the transform is the mean alone and calls nothing. A type meets this
 * concept or PointSet, not both.
 */
template <typename T>
concept UnscentedRule = requires(Eigen::Index n) {
    { T::template params<double>(n) } -> std::same_as<UnscentedParams<double>>;
};

/** \ingroup Transforms
 * \brief A set of sigma points other than Unscented's: a method that evaluates a function at
 * weighted points given in the coordinates of a root of the covariance, with one weight per point
 * for the mean and the covariance alike.
 *
 * Cubature, SphericalSimplex, and GaussHermite are the library's (decisions.md [sigma-point-sets]).
 * One of the user's own is any type with the two static members below, with nothing of the library's
 * specialized, and is then a TransformMethod: a measurement's method and a filter's propagation
 * method (decisions.md [user-extension-points]). docs/sigma-points.md
 * writes one.
 *
 * - <tt>static constexpr Eigen::Index pointCount(Eigen::Index n)</tt>: the number of points over
 *   \f$ n > 0 \f$ coordinates, a constant expression, so that the points of a fixed-size input are
 *   sized at compile time; at most MaxPointCount over a fixed-size input.
 * - <tt>template <typename Points, typename Weights> static Eigen::Index unitPoints(Eigen::Index n,
 *   Points & points, Weights & weights)</tt>: fills \a points, an \f$ n \times \mathrm{pointCount}(n) \f$
 *   matrix in the transform's scalar (its \c Scalar), with the points \f$ \xi_j \f$ as its columns,
 *   and \a weights, a vector of as many, with weights that sum to one and give the points mean zero
 *   and identity covariance, and returns the index of the point the output mean is taken about as a
 *   tangent-space mean, the center or the heaviest point. Both arrive sized, with fixed sizes where
 *   the input's are, so a set may compute its constants at compile time, as Cubature does.
 *
 * Over no coordinates every set is the mean alone, which the transform handles before calling either.
 */
template <typename T>
concept PointSet = requires(Eigen::Index n, Eigen::MatrixXd & points, Eigen::VectorXd & weights) {
    { T::pointCount(n) } -> std::convertible_to<Eigen::Index>;
    { T::unitPoints(n, points, weights) } -> std::same_as<Eigen::Index>;
};

/** \ingroup Transforms
 * \brief A PointSet that declares a center and a symmetric pair of points on each axis, whose
 * outputs give the second differences a transform keeps for an input marked by
 * withSecondDifferences() (decisions.md [splitting-hooks]).
 *
 * - <tt>static constexpr AxisPoints axisPairs(Eigen::Index n, Eigen::Index j)</tt>: over \f$ n > 0 \f$
 *   coordinates, the indices among the set's unit points of the point at the mean and of a pair at
 *   \f$ \pm c \, e_j \f$ on axis \f$ j \f$, with \f$ c > 0 \f$ and every other coordinate zero.
 *
 * GaussHermite of an odd order declares it. An UnscentedRule needs no declaration: Unscented's
 * points are the center and such a pair on each axis. Cubature has no center and SphericalSimplex
 * no pairs, so neither declares it.
 */
template <typename T>
concept AxisPairedPointSet = PointSet<T> && requires(Eigen::Index n, Eigen::Index j) {
    { T::axisPairs(n, j) } -> std::same_as<AxisPoints>;
};

namespace methods
{

/** \ingroup Transforms
 * A sigma-point rule spread by axes of its own (decisions.md [sigma-point-axes]): \a Rule's unit points and
 * weights, an UnscentedRule or a PointSet, carried into the input by the root \a A takes (Axes), in
 * place of the input's own, the axes its form states (roots::cholesky(roots::pivoted()) in the covariance
 * and square-root forms). The axes apply to the input marked by withCross(), or to the first uncertain
 * input when none is marked; the other inputs take their own, and an input that holds a root of its own,
 * as a form's blocks do, gives it to the axes as a factor. Wherever a rule is a method, a spread rule is: a
 * measurement's method, a filter's propagation method, and the method an Iterated relinearizes.
 *
 * A transform returns no \c std::expected, so axes that can fail are refused there at compile time,
 * with a message naming roots::pivoted() to append and roots::squareRoot() for a caller who wants the
 * \c std::expected. An update returns one, so it takes them, and reports their failure to take the
 * root of the blocks it reads as their error, GaussianError::NotPositiveDefinite for the library's
 * (decisions.md [sigma-point-axes]). A measurement whose affine() spreads the points over part of
 * the blocks read refuses them at compile time.
 *
 * \tparam Rule  the sigma-point rule
 * \tparam A     the axes
 *
 * \sa spread()
 */
template <typename Rule, typename A>
struct Spread
{
    static_assert(
        UnscentedRule<Rule> || PointSet<Rule>,
        "spread() takes a sigma-point rule, an UnscentedRule or a PointSet, not linearized(), secondOrder(), "
        "dividedDifference(), whose points lie along the input's own root, iterated(), or a rule spread already"
    );
    static_assert(Axes<A>, "spread() takes axes, such as roots::principal(), after its rule");

    Rule rule{};  ///< the unit points and weights
    A axes{};     ///< the axes they are spread along
};

/** \ingroup Transforms
 * \returns the sigma-point rule \a rule spread by the axes \a axes (Spread):
 * <tt>spread(cubature(), roots::principal())</tt>, or
 * <tt>spread(sphericalSimplex(), roots::along(d, roots::pivoted()))</tt>
 */
template <typename Rule, typename A>
[[nodiscard]] constexpr Spread<Rule, A>
spread(Rule rule, A axes)
{
    return {std::move(rule), std::move(axes)};
}

}  // namespace methods

namespace internal
{

/** Whether \a T is a PointSet, a set of sigma points other than Unscented's: the library's or a
 * user's, by its interface.
 */
template <typename T>
inline constexpr bool isPointSet = PointSet<T>;

/** Whether \a T places Unscented's points: an UnscentedRule, the library's or a user's, by its
 * interface.
 */
template <typename T>
inline constexpr bool isUnscented = UnscentedRule<T>;

/** Whether \a T is a rule spread by axes of its own (methods::Spread). */
template <typename T>
inline constexpr bool isSpread = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Rule, typename A>
inline constexpr bool isSpread<methods::Spread<Rule, A>>{true};

/// \endcond

/** Whether \a T is a sigma-point method, which an Iterated may hold and which factors a model's
 * affine coordinates out: an
 * UnscentedRule or a point set, spread by the default axes or by its own.
 */
template <typename T>
inline constexpr bool isSigmaPointMethod = isUnscented<T> || isPointSet<T> || isSpread<T>;

/** \returns the rule of the sigma-point method \a method: its rule if it is spread by axes of its
 * own, and itself otherwise.
 */
template <typename Method>
[[nodiscard]] constexpr decltype(auto)
ruleOf(Method const & method)
{
    if constexpr (isSpread<Method>)
    {
        return (method.rule);
    }
    else
    {
        return (method);
    }
}

/** The axes of a sigma-point method that names none: each input's own (decisions.md [sigma-point-axes]),
 * the axes its form states, or roots::DefaultAxes for an input that states none. Not Axes itself: a
 * transform takes each input's in its place (Transform::root()). Its axes never fail.
 */
struct OwnAxes
{
    static constexpr bool canFail = false;  ///< no input's own axes fail
};

/** Whether \a A is OwnAxes. */
template <typename A>
inline constexpr bool isOwnAxes = std::same_as<A, OwnAxes>;

/** \returns the axes the sigma-point method \a method spreads by: its own if it has them, and
 * OwnAxes, each input's, otherwise.
 */
template <typename Method>
[[nodiscard]] constexpr decltype(auto)
axesOf(Method const & method)
{
    if constexpr (isSpread<Method>)
    {
        return (method.axes);
    }
    else
    {
        return OwnAxes{};
    }
}

/** The rule of the sigma-point method \a Method (ruleOf()). */
template <typename Method>
using RuleOf = std::remove_cvref_t<decltype(ruleOf(std::declval<Method const &>()))>;

/** The axes of the sigma-point method \a Method (axesOf()). */
template <typename Method>
using AxesOf = std::remove_cvref_t<decltype(axesOf(std::declval<Method const &>()))>;

/** Refuses the axes \a A of a sigma-point spread in a transform when they can fail, since a transform
 * returns no \c std::expected (decisions.md [sigma-point-axes]).
 */
template <typename A>
consteval void
refuseFailingAxes()
{
    static_assert(
        !A::canFail,
        "a transform returns no std::expected, so its axes cannot fail: append roots::pivoted() to the list, or take "
        "the root with roots::squareRoot(), which returns one"
    );
}

/** Axes that give a root taken already, as an update gives a transform the root it took of the
 * blocks it reads by axes that can fail, having reported their failure itself (decisions.md
 * [sigma-point-axes]). They hold the root by pointer, valid while the root is, and never fail.
 */
template <typename Matrix>
struct GivenRoot
{
    static constexpr bool canFail = false;  ///< the root is taken already

    Matrix const * given = nullptr;  ///< the root

    /** \returns the root, which must have \a cov's size */
    template <typename Derived>
    [[nodiscard]] SquareMatrixOf<Derived>
    root([[maybe_unused]] Eigen::MatrixBase<Derived> const & cov) const
    {
        EMRYS_FILTER_ASSERT(given->rows() == cov.rows() && "a given root must have the covariance's size");
        return SquareMatrixOf<Derived>{*given};
    }

    /** \returns the root, which must have \a factor's rows */
    template <typename Derived>
    [[nodiscard]] SquareMatrixOf<Derived>
    rootFromFactor([[maybe_unused]] Eigen::MatrixBase<Derived> const & factor) const
    {
        EMRYS_FILTER_ASSERT(given->rows() == factor.rows() && "a given root must have the factor's rows");
        return SquareMatrixOf<Derived>{*given};
    }
};

/** \returns the root in \a result, which axes returned: the root itself, or the value of a
 * \c std::expected, which a transform's axes, refused when they can fail, always hold.
 */
template <typename Result>
[[nodiscard]] decltype(auto)
rootValue(Result && result)
{
    if constexpr (requires { result.has_value(); })
    {
        EMRYS_FILTER_ASSERT(result.has_value() && "a transform's axes cannot fail");
        return *std::forward<Result>(result);
    }
    else
    {
        return std::forward<Result>(result);
    }
}

/** Whether \a T is a method that linearizes once at the means, as Linearized does, so that the
 * output is affine in the inputs as far as the method sees: \f$ \Sigma_{xy} = \Sigma J^T \f$.
 */
template <typename T>
inline constexpr bool isLinearMethod = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <>
inline constexpr bool isLinearMethod<methods::Linearized> = true;

/// \endcond

/** Whether \a T is a SecondOrder method, which expands the function to second order at the means and so
 * needs the inputs' covariance, where a linear method needs only their means.
 */
template <typename T>
inline constexpr bool isSecondOrderMethod = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Source>
inline constexpr bool isSecondOrderMethod<methods::SecondOrder<Source>>{true};

/// \endcond

/** Whether \a T is a DividedDifference method, which interpolates the function along a root of the inputs'
 * covariance and so needs it, as a sigma-point method does.
 */
template <typename T>
inline constexpr bool isDividedDifference = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <int Order, double IntervalSquared>
inline constexpr bool isDividedDifference<methods::DividedDifference<Order, IntervalSquared>>{true};

/// \endcond

}  // namespace internal

/** \ingroup Transforms
 * \brief The run-time settings of an Iterated method, given to methods::iterated() as
 * <tt>iterated(method, {.tolerance = 1e-6})</tt>: what stops the iteration, in the scalar the
 * method holds (decisions.md [policy-factories]).
 *
 * \tparam Scalar  the scalar they are held in: methods::iterated()'s, \c double unless named
 */
template <RealScalar Scalar = double>
struct IteratedOptions
{
    Scalar tolerance = Scalar(1e-3);  ///< the largest step that stops the iteration, in prior standard deviations
    std::size_t maxIterations = 10;   ///< the most linearizations it makes, at least 1
};

namespace methods
{

/** \ingroup Transforms
 * \brief Iterated method, for a measurement update: the update of \a Method relinearized with
 * respect to its own posterior, with the prior held fixed, until the mean stops moving. With
 * Linearized it is the iterated extended Kalman filter's update, which is Gauss-Newton on the
 * update's least-squares problem and so finds the posterior's mode where one linearization at the
 * prior mean falls short, as with a precise measurement of a poorly known state. With a
 * sigma-point method (an UnscentedRule or a PointSet) it is the iterated
 * posterior linearization filter's update (decisions.md [iterated-update], [sigma-point-sets]).
 *
 * Each iteration linearizes the measurement about the iterate \f$ x_i = \mu \boxplus \delta_i \f$,
 * with \f$ \delta_0 = 0 \f$, and takes the Kalman update from the prior \f$ (\mu, P) \f$ under that
 * linearization. Linearized takes the Jacobian at \f$ x_i \f$; a sigma-point method takes the
 * statistical linearization \f$ (G_i, \Omega_i) \f$ of the measurement over the iterate's
 * posterior, its points spread about \f$ x_i \f$ by the posterior covariance of the blocks read,
 * \f$ P_i = P - K_{i-1} S_{i-1} K_{i-1}^T \f$, carried to \f$ x_i \f$'s chart by the reset Jacobian,
 * and its \f$ \Omega_i \f$ added to the noise. With \f$ h \f$ the measurement function and
 * \f$ G_i \f$ its Jacobian in \f$ \delta \f$ at \f$ \delta_i \f$, the predicted measurement is
 * \f$ h(x_i) \boxplus (-G_i \delta_i) \f$, the residual \f$ r_i \f$ is the observation's from it,
 * and the step is \f$ \delta_{i+1} = K_i r_i \f$. On a space with its own \f$ \boxplus \f$ the Jacobian in
 * \f$ \delta \f$ is the Jacobian at \f$ x_i \f$ times the reset Jacobian (resetJacobian()) of the
 * prior mean and \f$ \delta_i \f$, so the iteration is Gauss-Newton in the prior's own chart. The
 * iteration stops at the linearization after a step that moved no coordinate by
 * more than \a tolerance of its prior standard deviation, \f$ |\delta_i - \delta_{i-1}| \le
 * \mathrm{tolerance} \cdot \sqrt{P_{jj}} \f$, or at linearization number \a maxIterations, and
 * that linearization's update is the result, covariance and Innovation included. Each branch of
 * the update reports which (UpdateBranch::iterations and UpdateBranch::converged). One iteration is
 * \a Method's update exactly.
 *
 * A sensor takes it as its method [method-per-measurement]; a transform or a propagation has no posterior to
 * relinearize at and refuses it, as do the updates given a block of the Rao-Blackwellized filters.
 * With mixture noise each component's branch iterates on its own, since its posterior is its own.
 *
 * The update of \ref Bell1993 "Bell and Cathey (1993)", who show the iterated Kalman filter's
 * update to be the Gauss-Newton method for the maximum a posteriori estimate, on a vector state.
 * On a manifold, \ref Hertzberg2013 "Hertzberg et al. (2013)", §4.1 and table 1, take each
 * Gauss-Newton step in the chart at the iterate, \f$ x_{i+1} = x_i \boxplus \Delta \f$; here every
 * step is in the prior's chart instead, where the prior's own residual is \f$ \delta \f$ with
 * covariance \f$ P \f$ as it stands, and the reset Jacobian carries the measurement's Jacobian
 * there. Bell and Cathey leave the stopping rule open; this one is scaled by the prior so that one
 * tolerance serves coordinates in any unit.
 *
 * With a sigma-point method it is algorithm 1 of \ref GarciaFernandez2015 "García-Fernández,
 * Svensson, Morelande, and Särkkä (2015)", the iterated posterior linearization filter, whose
 * statistical linearization with respect to the current posterior approximation they show to
 * minimize the expected divergence of the linearized from the true measurement density, and
 * which they show to be the iterated extended Kalman filter when the moments are taken by
 * linearization at the mean. They stop when the Kullback-Leibler divergence between successive
 * posteriors falls below a threshold; this stops by the step in the mean, as above, so that one
 * rule and one tolerance serve every method. The first iteration is the sigma-point update itself.
 *
 * \code
 * auto const ranger = measurementModel(rangeBearing, reads(path<Position>), additiveNoise(noise));
 * auto const result = filter.update(observe(methods::iterated(methods::linearized(), {.tolerance = 1e-6}), ranger, z));
 * // result.branches[0].iterations, .converged
 * auto const plf = observe(methods::iterated(methods::cubature()), ranger, z);
 * \endcode
 *
 * The tolerance and the iteration cap are run-time values, given to iterated() as an
 * IteratedOptions, since they set how much work is done rather than which algorithm runs
 * (decisions.md [policy-factories]). They are held in \a Scalar, \c double unless iterated() names
 * it, so a \c float filter writes <tt>iterated<float>(method, {.tolerance = 1e-6f})</tt> and holds no
 * \c double [embedded-builds].
 *
 * \tparam Method  the method relinearized: Linearized, or a sigma-point method
 * \tparam Scalar  the scalar of the tolerance
 */
template <typename Method = Linearized, RealScalar Scalar = double>
struct Iterated
{
    static_assert(
        internal::isLinearMethod<Method> || internal::isSigmaPointMethod<Method>,
        "Iterated relinearizes Linearized or a sigma-point method (an UnscentedRule such as Unscented, or a PointSet "
        "such as Cubature, SphericalSimplex, GaussHermite, or the user's own), and no other; SecondOrder has no "
        "published iterated form, and DividedDifference none the library takes (decisions.md [iterated-update], "
        "[sigma-point-sets], [second-order-methods], [divided-difference-methods])"
    );

    Method method{};                  ///< the method relinearized at each iterate
    Scalar tolerance = Scalar(1e-3);  ///< the largest step that stops it, in prior standard deviations
    std::size_t maxIterations = 10;   ///< the most linearizations it makes, at least 1
};

/** \ingroup Transforms
 * \returns an Iterated method relinearizing \a method (Linearized by default) until a step is within
 * \a options.tolerance or \a options.maxIterations is reached, holding them in \a Scalar: \c double
 * unless named, since a braced argument deduces nothing, so <tt>iterated(method, {.tolerance =
 * 1e-6})</tt> holds a \c double and <tt>iterated<float>(method, {.tolerance = 1e-6f})</tt> a
 * \c float. Asserts that the tolerance is not negative and that at least one linearization is
 * made.
 */
template <RealScalar Scalar = double, typename Method = Linearized>
[[nodiscard]] Iterated<Method, Scalar>
iterated(Method method = {}, IteratedOptions<Scalar> options = {})
{
    EMRYS_FILTER_ASSERT(options.tolerance >= Scalar(0) && "an iteration's tolerance must not be negative");
    EMRYS_FILTER_ASSERT(options.maxIterations >= 1 && "an Iterated method makes at least one linearization");
    return {std::move(method), options.tolerance, options.maxIterations};
}

}  // namespace methods

namespace internal
{

/** Whether \a T is an Iterated method. */
template <typename T>
inline constexpr bool isIterated = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Method, typename Scalar>
inline constexpr bool isIterated<methods::Iterated<Method, Scalar>>{true};

/// \endcond

/** Called where losses::Huber::fromThreshold() is given a threshold that isn't positive in a constant
 * evaluation: it isn't constexpr, so the evaluation fails to compile whether or not assertions are on.
 */
inline void
huberThresholdMustBePositive()
{}

/** \returns the asymptotic efficiency at the standard normal of Huber's estimator of location with the
 * threshold \a k, relative to the mean: \f$ (2\Phi(k) - 1)^2 / (2\Phi(k) - 1 - 2k\varphi(k) + 2k^2(1 - \Phi(k))) \f$
 */
template <typename Scalar>
[[nodiscard]] Scalar
huberEfficiency(Scalar k)
{
    using std::exp;
    using std::sqrt;
    Scalar const cdf = Scalar(0.5) * (Scalar(1) + erfOf<Scalar>(k / sqrt(Scalar(2))));
    Scalar const pdf = exp(Scalar(-0.5) * k * k) / sqrt(Scalar(2) * pi<Scalar>());
    Scalar const inside = Scalar(2) * cdf - Scalar(1);
    return inside * inside / (inside - Scalar(2) * k * pdf + Scalar(2) * k * k * (Scalar(1) - cdf));
}

}  // namespace internal

/** \ingroup Transforms
 * \brief The run-time settings of a fixed-point update, given to methods::variationalBayes() and
 * methods::mEstimator() as <tt>variationalBayes(method, {.iterations = 10})</tt> (decisions.md
 * [policy-factories]).
 */
struct FixedPointOptions
{
    std::size_t iterations = 5;  ///< the inner updates it makes, at least 1
};

/** \ingroup Transforms
 * \brief The losses of a robust update, each made by its factory (decisions.md [policy-factories]) and given to
 * methods::mEstimator(): huber().
 */
namespace losses
{

/** \ingroup Transforms
 * \brief Huber's loss, quadratic within a threshold \f$ k \f$ of whitened residual and linear beyond
 * it, for methods::MEstimator: a residual component \f$ e \f$ beyond the threshold has its noise
 * variance divided by the weight \f$ w(e) = k / |e| \f$, and one within it keeps its own,
 * \f$ w(e) = 1 \f$.
 *
 * The threshold sets the estimator's efficiency at %Gaussian noise, its variance relative to least
 * squares' where nothing is an outlier, for estimating a location from independent residuals
 * (\ref Huber1964 "Huber 1964"): \f[ \mathrm{eff}(k) = \frac{(2\Phi(k) - 1)^2}{2\Phi(k) - 1 - 2k\varphi(k)
 * + 2k^2 (1 - \Phi(k))}, \f] which rises from \f$ 2/\pi \f$ at \f$ k \to 0 \f$ to 1 as \f$ k \to \infty \f$,
 * one threshold per efficiency. huber() gives 95%, \f$ k = 1.345 \f$; fromEfficiency() solves for another,
 * and fromThreshold() takes \f$ k \f$ as a paper gives it. In a filter the loss applies to each whitened
 * component of one update's residual, so the 95% is the usual convention, not a guarantee at each update.
 *
 * \code
 * auto const loss = losses::Huber::fromEfficiency(0.99);  // k = 2.010
 * constexpr auto paper = losses::Huber::fromThreshold(1.5);
 * \endcode
 */
class Huber
{
public:

    /** \returns the loss with threshold \a k, positive. Asserts it at run time; in a constant
     * evaluation, a threshold that isn't positive fails to compile with or without assertions.
     */
    [[nodiscard]] static constexpr Huber
    fromThreshold(double k)
    {
        if consteval
        {
            if (!(k > 0))
            {
                internal::huberThresholdMustBePositive();
            }
        }
        EMRYS_FILTER_ASSERT(k > 0 && "Huber's threshold must be positive");
        return Huber{k};
    }

    /** \returns the loss whose efficiency at %Gaussian noise is \a efficiency, in
     * \f$ (2/\pi, 1) \f$, which it asserts: the threshold solved by bisection at construction.
     */
    [[nodiscard]] static Huber
    fromEfficiency(double efficiency)
    {
        EMRYS_FILTER_ASSERT(
            efficiency > 2 / pi<double>() && efficiency < 1 && "Huber's efficiency lies strictly between 2/pi and 1"
        );
        double low = 0;
        double high = 1;
        while (internal::huberEfficiency(high) < efficiency && high < 1e6)
        {
            high *= 2;
        }
        for (int i = 0; i < 200 && high - low > 1e-15 * high; ++i)
        {
            double const middle = 0.5 * (low + high);
            (internal::huberEfficiency(middle) < efficiency ? low : high) = middle;
        }
        return Huber{0.5 * (low + high)};
    }

    /** \returns the threshold \f$ k \f$, in whitened residual */
    [[nodiscard]] constexpr double
    threshold() const
    {
        return m_threshold;
    }

    /** \returns the weight \f$ w(e) \f$ of the whitened residual component \a e: 1 within the
     * threshold, \f$ k / |e| \f$ beyond it
     */
    template <typename Scalar>
    [[nodiscard]] Scalar
    weight(Scalar e) const
    {
        using std::abs;
        Scalar const magnitude = abs(e);
        return magnitude <= Scalar(m_threshold) ? Scalar(1) : Scalar(m_threshold) / magnitude;
    }

private:

    /** The loss with threshold \a k. */
    constexpr explicit Huber(double k)
        : m_threshold{k}
    {}

    double m_threshold;  ///< the threshold \f$ k \f$
};

/** \ingroup Transforms
 * \returns Huber's loss at 95% efficiency at %Gaussian noise, the threshold 1.3449975 (see Huber)
 */
[[nodiscard]] constexpr Huber
huber()
{
    return Huber::fromThreshold(1.3449975085120447);
}

}  // namespace losses

namespace internal
{

/** Whether \a T is a loss of methods::MEstimator. */
template <typename T>
inline constexpr bool isLoss = std::is_same_v<T, losses::Huber>;

}  // namespace internal

/** \ingroup Transforms
 * \brief A loss methods::mEstimator() can take: losses::Huber.
 */
template <typename L>
concept LossFunction = internal::isLoss<std::remove_cvref_t<L>>;

namespace methods
{

/** \ingroup Transforms
 * \brief Mean-field variational Bayes, for a measurement update with noise of unknown spread: the
 * update of \a Method repeated with the noise's expected precision, which each repetition estimates
 * again from the posterior the last gave, for a fixed number of iterations.
 *
 * It takes the noise as a distribution of its spread, and gives a %Gaussian state and the noise's
 * posterior, \f$ q(x)\,q(\cdot) \f$:
 * - additive StudentT noise, its scale \f$ R \f$ divided by a Gamma-distributed precision \f$ \lambda \f$
 *   drawn afresh at each measurement, with \f$ \bar\lambda = (\nu + d) / (\nu + \bar\gamma) \f$ and
 *   \f$ \bar\gamma = \operatorname{tr}(E[(y - h)(y - h)^T] R^{-1}) \f$ (\ref Piche2012 "Piché, Särkkä, and
 *   Hartikainen 2012", eqs. 3 and 4 and algorithm 1). It is the update a %Gaussian filter gives StudentT
 *   noise by default, with the measurement's own method inside.
 * - measurementNoise() of an InverseGamma, each variance unknown (\ref Sarkka2009 "Särkkä and Nummenmaa
 *   2009", eqs. 7 and 8 and algorithm 1), whose noise is \f$ \operatorname{diag}(\beta_i / \alpha_i) \f$
 *   and whose posterior adds \f$ 1/2 \f$ to each shape and
 *   \f$ \frac12 E[(y - h)_i^2] \f$ to each scale.
 * - measurementNoise() of an InverseWishart, the whole covariance unknown (\ref Sarkka2013b "Särkkä and
 *   Hartikainen 2013", eqs. 11 to 17 and algorithms 1 and 2), whose noise is \f$ V / (\nu - p - 1) \f$
 *   and whose posterior adds 1 to \f$ \nu \f$ and \f$ E[(y - h)(y - h)^T] \f$ to \f$ V \f$. Given
 *   uncertainPrediction() as well, the predicted covariance is unknown too, with an InverseWishart prior
 *   about the filter's own (\ref Huang2018 "Huang et al. 2018", eqs. 9 to 15 and algorithm 1).
 *
 * The expectation \f$ E[(y - h)(y - h)^T] \f$ is over the posterior of the last iteration, by the
 * method inside: the residual at the predicted measurement there and the method's covariance of the
 * predicted measurement. The first iteration's noise is the prior's. Each source iterates a fixed number
 * of times: Särkkä and Nummenmaa found 2 or 3 enough, Piché et al. used 5, which is the default, and
 * Huang et al. 10.
 *
 * \code
 * auto noise = InverseWishart<Linear<2>>::fromMeanAndDegreesOfFreedom(R0, 10.0).value();
 * filter.update(observe(methods::variationalBayes(methods::cubature()), ranger, z, measurementNoise(noise,
 * forgetting(0.98))));
 * \endcode
 *
 * \tparam Method  the method inside: Linearized or a sigma-point method, alone or iterated
 */
template <typename Method = Linearized>
struct VariationalBayes
{
    static_assert(
        internal::isLinearMethod<Method> || internal::isSigmaPointMethod<Method> || internal::isIterated<Method>,
        "variationalBayes() repeats the update of Linearized or a sigma-point method, alone or iterated"
    );

    Method method{};             ///< the method inside
    std::size_t iterations = 5;  ///< the inner updates it makes, at least 1
};

/** \ingroup Transforms
 * \returns a VariationalBayes method repeating \a method's update, Linearized by default, \a
 * options.iterations times. Asserts that it makes at least one.
 */
template <typename Method = Linearized>
[[nodiscard]] VariationalBayes<Method>
variationalBayes(Method method = {}, FixedPointOptions options = {})
{
    EMRYS_FILTER_ASSERT(options.iterations >= 1 && "a fixed-point update makes at least one iteration");
    return {std::move(method), options.iterations};
}

/** \ingroup Transforms
 * \brief An M-estimator, for a measurement update robust to outliers: the update of \a Method repeated
 * with each whitened residual component's noise variance divided by its weight under \a Loss, the
 * residual taken at the posterior the last repetition gave, for a fixed number of iterations.
 *
 * With \f$ R = L L^T \f$ and \f$ e = L^{-1} (y - h) \f$ the whitened residual at the posterior mean,
 * the next noise is \f$ L \operatorname{diag}(1 / w(e_i)) L^T \f$ (\ref Watson2019 "Watson et al. 2019",
 * eq. 8 and table I), iteratively reweighted least squares; the first iteration's noise is the
 * model's, so a residual within the loss's threshold everywhere gives \a Method's update unchanged.
 *
 * \code
 * filter.update(observe(methods::mEstimator(losses::huber(), methods::linearized()), ranger, z));
 * \endcode
 *
 * \tparam Loss    the loss, losses::Huber
 * \tparam Method  the method inside: Linearized or a sigma-point method, alone or iterated
 */
template <typename Loss = losses::Huber, typename Method = Linearized>
struct MEstimator
{
    static_assert(LossFunction<Loss>, "mEstimator() takes a loss such as losses::huber()");
    static_assert(
        internal::isLinearMethod<Method> || internal::isSigmaPointMethod<Method> || internal::isIterated<Method>,
        "mEstimator() repeats the update of Linearized or a sigma-point method, alone or iterated"
    );

    Loss loss;                   ///< the loss
    Method method{};             ///< the method inside
    std::size_t iterations = 5;  ///< the inner updates it makes, at least 1
};

/** \ingroup Transforms
 * \returns an MEstimator with \a loss repeating \a method's update, Linearized by default, \a
 * options.iterations times. Asserts that it makes at least one.
 */
template <typename Loss, typename Method = Linearized>
[[nodiscard]] MEstimator<Loss, Method>
mEstimator(Loss loss, Method method = {}, FixedPointOptions options = {})
{
    EMRYS_FILTER_ASSERT(options.iterations >= 1 && "a fixed-point update makes at least one iteration");
    return {std::move(loss), std::move(method), options.iterations};
}

}  // namespace methods

namespace internal
{

/** Whether \a T is a VariationalBayes method. */
template <typename T>
inline constexpr bool isVariationalBayes = false;

/** Whether \a T is an MEstimator method. */
template <typename T>
inline constexpr bool isMEstimator = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Method>
inline constexpr bool isVariationalBayes<methods::VariationalBayes<Method>>{true};

template <typename Loss, typename Method>
inline constexpr bool isMEstimator<methods::MEstimator<Loss, Method>>{true};

/// \endcond

/** Whether \a T repeats an inner method's update with a new noise each time: VariationalBayes or
 * MEstimator.
 */
template <typename T>
inline constexpr bool isFixedPointMethod = isVariationalBayes<T> || isMEstimator<T>;

}  // namespace internal

/** \ingroup Transforms
 * \brief A method observe() can take: Linearized, SecondOrder, DividedDifference, an UnscentedRule (Unscented,
 * FourthMomentUnscented, or one of the user's own), a PointSet (Cubature, SphericalSimplex,
 * GaussHermite, or one of the user's own), or an Iterated Linearized or sigma-point method.
 *
 * observe() requires it of its method, so a measurement made with something else, such as the
 * method's template unspecialized or an unrelated type, fails where it is made rather than deep
 * inside an update.
 */
template <typename M>
concept TransformMethod =
    internal::isLinearMethod<std::remove_cvref_t<M>> || internal::isSecondOrderMethod<std::remove_cvref_t<M>>
    || internal::isDividedDifference<std::remove_cvref_t<M>> || internal::isSigmaPointMethod<std::remove_cvref_t<M>>
    || internal::isIterated<std::remove_cvref_t<M>> || internal::isFixedPointMethod<std::remove_cvref_t<M>>;

}  // namespace Emrys
