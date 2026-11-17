#pragma once

/** \file
 * What a transform returns and what a measurement update reads from it (decisions.md
 * [linearization-forms], [innovation-statistics], [innovation-cholesky]): the UncertainInput concept of a
 * transform's uncertain arguments, the SampledInput concept of a particle filter's inputs that are not
 * %Gaussian, the linearization forms JacobianForm and RootForm, OutputWithCross, the
 * output's %Gaussian with its linearization in the input marked by withCross(), and Innovation, an
 * observation's residual and its covariance, from which the NIS and the log-likelihood follow. Read
 * Condition.h next.
 */

#include <cmath>
#include <concepts>
#include <expected>
#include <limits>
#include <optional>
#include <random>
#include <type_traits>
#include <utility>
#include <variant>

#include <Eigen/Cholesky>

#include <EmrysFilter/Core/Cholesky.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

/** \ingroup Transforms
 * An argument of transform() that is uncertain: something with a mean, a space, and either a
 * covariance, whose lower triangle \c covarianceLower() gives, or a root \f$ S \f$ of it,
 * \f$ S S^T = \Sigma \f$, which \c root() gives, or a form of the %Gaussian other than
 * the information forms (GaussianForm), whose covarianceRoot() never fails. A GaussianParams, a Gaussian,
 * and a GaussianMarginal give the covariance; a SqrtGaussianParams and a SqrtGaussian give the
 * lower-triangular root, and a UdGaussianParams and a UdGaussian the upper-triangular root \f$ U D^{1/2} \f$; the
 * sigma-point methods' axes take a root from either as a factor (Transform::root()), and the covariance
 * is formed only where a method needs it. A sigma-point method that names no axes spreads an input from
 * the axes its <tt>Axes</tt> states, as a form does, which take its own root as it is, or from
 * roots::DefaultAxes where it states none (decisions.md [sigma-point-axes]). The information forms are not inputs,
 * since their mean fails where the precision is singular: convert one with toSqrt() or
 * toGaussian(), which report that failure.
 */
template <typename T>
concept UncertainInput = requires(T const & input) {
    typename T::Scalar;
    typename T::SpaceType;
    input.mean();
    input.space();
    input.valueDimension();
    input.differenceDimension();
} && (requires(T const & input) { input.covarianceLower(); } || requires(T const & input) { input.root(); } || (GaussianForm<T> && !isInfoForm<T>));

/** \ingroup Models
 * An input to a particle filter's propagation that is not %Gaussian: a distribution over a tagged
 * space, such as a Mixture of Gaussians, a KernelDensity, a StudentT, a Gamma, a Uniform, or a
 * Product of them, from which drawSample() draws a value of its space (decisions.md
 * [sampled-inputs]). The particle filter draws it once per particle, as it draws an
 * UncertainInput; the filters that carry a %Gaussian refuse it at compile time. A distribution that
 * is an UncertainInput is not a SampledInput, so a %Gaussian is always drawn as one.
 */
template <typename T>
concept SampledInput = !UncertainInput<T> && requires(T const & input, std::mt19937_64 & rng) {
    typename T::Scalar;
    typename T::SpaceType;
    input.space();
    {
        drawSample(input, rng)
    } -> std::convertible_to<typename Moments<typename T::SpaceType, typename T::Scalar>::VectorType>;
};

namespace internal
{

/** Whether the UncertainInput \a Input gives a root of its covariance, by \c root() or as a form's
 * covarianceRoot(), rather than the covariance itself.
 */
template <typename Input>
inline constexpr bool givesInputRoot = !requires(Input const & input) { input.covarianceLower(); };

/** The axes the UncertainInput \a Input is spread from by a sigma-point method that names none (decisions.md
 * [sigma-point-axes]): its own <tt>Axes</tt>, as a form states them, or its parameters' (a density's
 * <tt>ParamsType</tt>), and roots::DefaultAxes where it states none.
 */
template <typename Input>
struct InputAxesOf
{
    using type = roots::DefaultAxes;  ///< roots::DefaultAxes
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Input>
    requires(
        requires { typename Input::ParamsType::Axes; } && !requires { typename Input::Axes; }
    )
struct InputAxesOf<Input>
{
    using type = typename Input::ParamsType::Axes;
};

template <typename Input>
    requires requires { typename Input::Axes; }
struct InputAxesOf<Input>
{
    using type = typename Input::Axes;
};

/// \endcond

/** The axes of \a Input (InputAxesOf). */
template <typename Input>
using InputAxes = typename InputAxesOf<Input>::type;

/** The triangle of the axes \a A, where they are roots::Triangular, alone or first in a list: what a step that
 * keeps a root of a block of an input in a triangle keeps it in. Lower for any other axes.
 */
template <typename A>
inline constexpr Eigen::UpLoType axesTriangle = Eigen::Lower;

/// \cond INTERNAL_SPECIALIZATIONS
template <Eigen::UpLoType Triangle>
inline constexpr Eigen::UpLoType axesTriangle<roots::Triangular<Triangle>>{Triangle};

template <Eigen::UpLoType Triangle, typename... Fallbacks>
inline constexpr Eigen::UpLoType axesTriangle<roots::WithFallbacks<roots::Triangular<Triangle>, Fallbacks...>>{
    Triangle
};

/// \endcond

/** \returns a root \f$ S \f$ of the covariance of \a input, \f$ S S^T = \Sigma \f$, where it gives one
 * (givesInputRoot): its \c root(), or a form's covarianceRoot(), in the triangle the form states (rootTriangle)
 */
template <typename Input>
    requires givesInputRoot<Input>
[[nodiscard]] decltype(auto)
inputRootFactor(Input const & input)
{
    if constexpr (requires { input.root(); })
    {
        return input.root();
    }
    else
    {
        return typename Input::MatrixType{*input.covarianceRoot()};
    }
}

/** \returns the covariance of \a input, an UncertainInput, of which the lower triangle is read:
 * its \c covarianceLower(), \f$ S S^T \f$ from its \c root() \f$ S \f$ where it has no
 * covarianceLower(), or a form's covariance()
 */
template <UncertainInput Input>
[[nodiscard]] decltype(auto)
covarianceLowerOf(Input const & input)
{
    if constexpr (requires { input.covarianceLower(); })
    {
        return input.covarianceLower();
    }
    else if constexpr (requires { input.root(); })
    {
        using Matrix = std::remove_cvref_t<decltype(input.root())>;
        Matrix result = multiply(asTriangular<Eigen::Lower>(input.root()), input.root().transpose());
        return result;
    }
    else
    {
        return typename Input::MatrixType{*input.covariance()};
    }
}

/** \returns \a prior itself where it has a covariance, and otherwise a GaussianParams of its mean
 * and the covariance of its root: what propagate() and update() give a step that reads the
 * covariance's blocks, whose result is a GaussianParams in either case
 */
template <UncertainInput Prior>
[[nodiscard]] decltype(auto)
withCovariance(Prior const & prior)
{
    if constexpr (requires { prior.covarianceLower(); })
    {
        return (prior);
    }
    else
    {
        using Result = GaussianParams<typename Prior::SpaceType, typename Prior::Scalar>;
        return Result{
            prior.space(),
            typename Result::VectorType{prior.mean()},
            typename Result::MatrixType{covarianceLowerOf(prior)}
        };
    }
}

}  // namespace internal

/** \ingroup Transforms
 * The Jacobian form of a linearization (decisions.md [linearization-forms]), which methods::linearized() and a
 * Jacobian returned with the value compute (decisions.md [returned-jacobians]): the Jacobian
 * \f$ H \f$ of the output in the marked input at its mean, and the cross-covariance
 * \f$ \Sigma_{xy} = P H^T \f$. OutputWithCross names it. The method fixes the form and no caller
 * chooses it, so it is not a policy and has no factory (decisions.md [policy-factories]).
 */
struct JacobianForm
{};

/** \ingroup Transforms
 * The root form of a linearization (decisions.md [linearization-forms]), which every sigma-point method computes:
 * the root \f$ S \f$ of the marked input's covariance that spread the points, \f$ S S^T = P \f$,
 * and the whitened cross-covariance \f$ \Psi = S^{-1} \Sigma_{xy} = (H S)^T \f$, the weighted sum
 * \f$ \sum_i w_i \xi_i \Delta y_i^T \f$ over the unit points \f$ \xi_i \f$ and the output
 * deviations \f$ \Delta y_i \f$. OutputWithCross names it, and the method fixes it, as
 * JacobianForm's does.
 */
struct RootForm
{};

namespace internal
{

/** Whether \a T is one of the linearization forms, JacobianForm or RootForm. */
template <typename T>
inline constexpr bool isLinearizationForm = std::is_same_v<T, JacobianForm> || std::is_same_v<T, RootForm>;

/** Whether \a T can be given for a part of an OutputWithCross: a matrix where the part is \a Held, and
 * std::monostate where it is not.
 */
template <typename T, bool Held>
concept PartArgument = (Held && MatrixExpression<T>) || (!Held && std::same_as<T, std::monostate>);

/** The type of a cross-covariance of an input in \a InputSpace with an output in \a OutputSpace:
 * input differences by output differences.
 */
template <typename InputSpace, typename OutputSpace, typename Scalar>
using CrossMatrixOf = MatrixOf<
    Scalar,
    valueDimensionAtCompileTime<DifferenceSpace<InputSpace>>,
    valueDimensionAtCompileTime<DifferenceSpace<OutputSpace>>,
    maxValueDimensionAtCompileTime<DifferenceSpace<InputSpace>>,
    maxValueDimensionAtCompileTime<DifferenceSpace<OutputSpace>>>;

/** Whether the square \a root is triangular in \a Triangle with a positive diagonal, as a form's
 * Triangular axes give it, so that a solve with it is a triangular one.
 */
template <Eigen::UpLoType Triangle, typename Derived>
[[nodiscard]] bool
isInvertibleTriangular(Eigen::MatrixBase<Derived> const & root)
{
    using Scalar = typename Derived::Scalar;
    for (Eigen::Index j = 0; j < root.cols(); ++j)
    {
        if (!(root(j, j) > Scalar(0)))
        {
            return false;
        }
        // The other triangle: above the diagonal for a lower root, below it for an upper one.
        Eigen::Index const begin = Triangle == Eigen::Lower ? 0 : j + 1;
        Eigen::Index const end = Triangle == Eigen::Lower ? j : root.rows();
        for (Eigen::Index i = begin; i < end; ++i)
        {
            if (root(i, j) != Scalar(0))
            {
                return false;
            }
        }
    }
    return true;
}

/** \returns a solution \f$ X \f$ of \f$ S^T X = \Psi \f$ for the root \a root, \f$ S \f$, and
 * \a whitened, \f$ \Psi \f$, \f$ S^{-T} \Psi = P^{-1} \Sigma_{xy} \f$ where \f$ S \f$ is invertible, so
 * that \f$ X^T = \Psi^T S^{-1} \f$ is the Jacobian of the root form (decisions.md [linearization-forms]): by a
 * triangular solve when \f$ S \f$ is triangular with a positive diagonal, as a form's own axes give it, in
 * either triangle, by a division for a root of one coordinate, and otherwise by a pivoted LDLT of
 * \f$ P = S S^T \f$ applied to \f$ \Sigma_{xy} = S \Psi \f$, which allocates nothing on a bounded size.
 * Where a semidefinite input's root has a zero column, whose row of \f$ \Psi \f$ is zero, the LDLT
 * drops the directions \f$ P \f$ does not span, and any solution serves: they differ only in
 * \f$ P \f$'s null space, which \f$ P \f$ and its cross-covariances with the rest of a state map to
 * zero. A solve by the axes that took the root is rejected (decisions.md [linearization-forms]): the root form keeps
 * the root, not the axes, and only a root other than a Cholesky factor would gain.
 */
template <typename Result, typename Root, typename Whitened>
[[nodiscard]] Result
solveWithRoot(Eigen::MatrixBase<Root> const & root, Eigen::MatrixBase<Whitened> const & whitened)
{
    using RootMatrix = typename Root::PlainObject;
    Result result = whitened;
    // MSVC can't form an empty solve.
    if constexpr (Root::RowsAtCompileTime != 0)
    {
        if (isInvertibleTriangular<Eigen::Lower>(root))
        {
            solveInPlace(root.template triangularView<Eigen::Lower>().transpose(), result);
        }
        else if (isInvertibleTriangular<Eigen::Upper>(root))
        {
            solveInPlace(root.template triangularView<Eigen::Upper>().transpose(), result);
        }
        else if constexpr (Root::RowsAtCompileTime == 1)
        {
            // A root of one coordinate that is not positive: S^T X = Psi is a division, and a zero root
            // gives zero, as the LDLT's zero pivot does. GCC at -O2 reads the LDLT's one transposition
            // of a 1x1 as a swap past its end (#133).
            auto const s = root(0, 0);
            if (s != typename Root::Scalar(0))
            {
                result /= s;
            }
            else
            {
                result.setZero();
            }
        }
        else
        {
            auto const ldlt = Eigen::LDLT<RootMatrix>{RootMatrix{multiply(root, root.transpose())}};
            result.noalias() = multiply(root, whitened);
            solveInPlace(ldlt, result);
        }
    }
    return result;
}

}  // namespace internal

/** \ingroup Transforms
 * The result of transform() with an input marked by withCross(): the output's %Gaussian and its
 * linearization in that input, in the \a Form the method computes it, JacobianForm or RootForm
 * (decisions.md [linearization-forms]). condition() conditions the input on an observation of the output.
 *
 * The output covariance is the sum of three parts, each computed as a product of quantities of its
 * own size, so that none is recovered by subtraction: \f$ S_y = H P H^T + N + \Omega \f$, the part
 * the marked input explains (explainedCovariance()), the part the other uncertain inputs explain
 * (inputsCovariance()), such as noise passed to the function, and the part neither explains
 * (unexplainedCovariance()), the function's curvature over the input's spread as the method sees it,
 * which is zero under Linearized. Uncertain inputs are independent, so the joint root is
 * block-diagonal and the root form's \f$ \Psi \f$ splits by input: \f$ H P H^T = \Psi^T \Psi \f$
 * over the marked input's rows, and \f$ N \f$ the same sum over the other inputs' rows.
 *
 * Each form holds what its method computes and derives the rest, as the table below says: the
 * Jacobian form holds \f$ H \f$ and \f$ \Sigma_{xy} \f$, and the root form \f$ S \f$ and
 * \f$ \Psi \f$, from which \f$ \Sigma_{xy} = S \Psi \f$ is a product and \f$ H = \Psi^T S^{-1} \f$
 * a solve.
 *
 * | Asked for | Jacobian form | Root form |
 * |---|---|---|
 * | \f$ H P H^T \f$, \f$ N \f$, \f$ \Omega \f$, and their sum | held | held |
 * | \f$ \Sigma_{xy} \f$, for updates::Standard and updates::Symmetric | held | \f$ S \Psi \f$, a product |
 * | a full state's \f$ P_{xS} H_S^T \f$ from the blocks read | a product | \f$ P_{xS} S^{-T} \Psi \f$, a solve |
 * | \f$ H \f$: information forms, iterated updates, part-state Joseph | held | \f$ \Psi^T S^{-1} \f$, a solve |
 *
 * updates::Joseph over the whole input is \f$ (I - KH) P (I - KH)^T + K R K^T \f$ in the Jacobian
 * form and, since \f$ H S = \Psi^T \f$, \f$ (S - K \Psi^T)(S - K \Psi^T)^T + K R K^T \f$ in the root
 * form: one product of the input's size cubed and no solve, still a sum of two positive
 * semidefinite terms.
 *
 * A part that is zero whatever the inputs, as the transform knows when it is compiled, is not held:
 * \f$ N \f$ with no other uncertain input, and \f$ \Omega \f$ under a method that leaves none. Its accessor
 * returns a zero matrix, and with neither held \f$ H P H^T \f$ is the output covariance itself.
 *
 * \tparam InputSpace        space of the marked input
 * \tparam OutputSpace       space of the output
 * \tparam Form              JacobianForm or RootForm
 * \tparam HoldsInputs       whether \f$ N \f$ is held; without, it is zero
 * \tparam HoldsUnexplained  whether \f$ \Omega \f$ is held; without, it is zero
 */
template <
    typename InputSpace,
    typename OutputSpace,
    typename Form,
    typename Scalar = double,
    bool HoldsInputs = true,
    bool HoldsUnexplained = true>
class OutputWithCross
{
    static_assert(internal::isLinearizationForm<Form>);

    /** Whether the form is the root form. */
    static constexpr bool IsRoot = std::is_same_v<Form, RootForm>;

    /** Whether \f$ H P H^T \f$ is held apart from the output covariance, which it is unless it is the whole. */
    static constexpr bool HoldsExplained = HoldsInputs || HoldsUnexplained;

public:

    /** JacobianForm or RootForm. */
    using FormType = Form;

    /** The output's distribution. */
    using OutputType = GaussianParams<OutputSpace, Scalar>;

    /** An output value. */
    using OutputVector = typename OutputType::VectorType;

    /** A covariance over the output's differences. */
    using OutputMatrix = typename OutputType::MatrixType;

    /** The cross-covariance's type, and \f$ \Psi \f$'s: input differences by output differences. */
    using CrossMatrix = internal::CrossMatrixOf<InputSpace, OutputSpace, Scalar>;

    /** The Jacobian's type: output differences by input differences. */
    using JacobianMatrix = internal::MatrixOf<
        Scalar,
        valueDimensionAtCompileTime<DifferenceSpace<OutputSpace>>,
        valueDimensionAtCompileTime<DifferenceSpace<InputSpace>>,
        maxValueDimensionAtCompileTime<DifferenceSpace<OutputSpace>>,
        maxValueDimensionAtCompileTime<DifferenceSpace<InputSpace>>>;

    /** The root's type: over the input's differences. */
    using RootMatrix = internal::MatrixOf<
        Scalar,
        valueDimensionAtCompileTime<DifferenceSpace<InputSpace>>,
        valueDimensionAtCompileTime<DifferenceSpace<InputSpace>>,
        maxValueDimensionAtCompileTime<DifferenceSpace<InputSpace>>,
        maxValueDimensionAtCompileTime<DifferenceSpace<InputSpace>>>;

    /** What the form holds beside its cross-covariance: \f$ H \f$ in the Jacobian form, \f$ S \f$ in
     * the root form.
     */
    using FactorMatrix = std::conditional_t<IsRoot, RootMatrix, JacobianMatrix>;

    /** What inputsCovariance() returns: the matrix held, or a zero matrix. */
    using InputsCovarianceType = std::conditional_t<HoldsInputs, OutputMatrix const &, OutputMatrix>;

    /** What unexplainedCovariance() returns: the matrix held, or a zero matrix. */
    using UnexplainedCovarianceType = std::conditional_t<HoldsUnexplained, OutputMatrix const &, OutputMatrix>;

    /** The propagation in \a space with mean \a mean, normalized, and the parts of its linearization:
     * \a factor, \f$ H \f$ or \f$ S \f$ as the form says, \a cross, \f$ \Sigma_{xy} \f$ or
     * \f$ \Psi \f$, and the symmetric \a explained, \a inputs, and \a unexplained, whose sum is the
     * output covariance; a part not held is given as std::monostate. Each matrix passed as an rvalue of its
     * stored type is moved. For the library's transforms, which every propagation comes from.
     */
    template <
        MatrixExpression Mean,
        MatrixExpression Factor,
        MatrixExpression Cross,
        MatrixExpression Explained,
        typename Inputs,
        typename Unexplained>
        requires HoldsExplained && internal::PartArgument<Inputs, HoldsInputs>
                  && internal::PartArgument<Unexplained, HoldsUnexplained>
    OutputWithCross(
        OutputSpace space,
        Mean && mean,
        Factor && factor,
        Cross && cross,
        Explained && explained,
        Inputs && inputs,
        Unexplained && unexplained
    )
        : m_explained{std::forward<Explained>(explained)}
        , m_inputs{std::forward<Inputs>(inputs)}
        , m_unexplained{std::forward<Unexplained>(unexplained)}
        , m_output{std::move(space), std::forward<Mean>(mean), sumOfParts()}
        , m_factor{std::forward<Factor>(factor)}
        , m_cross{std::forward<Cross>(cross)}
    {
        expectShapes();
    }

    /** The propagation in \a space with mean \a mean, normalized, and the parts of its linearization:
     * \a factor and \a cross as above, and \a explained, \f$ H P H^T \f$, which with neither \f$ N \f$ nor
     * \f$ \Omega \f$ held is the output covariance.
     */
    template <MatrixExpression Mean, MatrixExpression Factor, MatrixExpression Cross, MatrixExpression Explained>
        requires(!HoldsExplained)
    OutputWithCross(OutputSpace space, Mean && mean, Factor && factor, Cross && cross, Explained && explained)
        : m_output{std::move(space), std::forward<Mean>(mean), std::forward<Explained>(explained)}
        , m_factor{std::forward<Factor>(factor)}
        , m_cross{std::forward<Cross>(cross)}
    {
        expectShapes();
    }

    /** \returns the distribution of the output, with covariance \f$ S_y = H P H^T + N + \Omega \f$ */
    [[nodiscard]] OutputType const &
    output() const &
    {
        return m_output;
    }

    /** \returns the distribution of the output, moved out */
    [[nodiscard]] OutputType
    output() &&
    {
        return std::move(m_output);
    }

    /** \returns \f$ H P H^T \f$, the part of the output covariance that the marked input explains */
    [[nodiscard]] OutputMatrix const &
    explainedCovariance() const
    {
        if constexpr (HoldsExplained)
        {
            return m_explained;
        }
        else
        {
            return m_output.covarianceLower();
        }
    }

    /** \returns \f$ N \f$, the part of the output covariance that the other uncertain inputs explain */
    [[nodiscard]] InputsCovarianceType
    inputsCovariance() const
    {
        if constexpr (HoldsInputs)
        {
            return m_inputs;
        }
        else
        {
            return zeroPart();
        }
    }

    /** \returns \f$ \Omega \f$, the part of the output covariance that no input explains: the
     * function's curvature over the inputs' spread as the method sees it, from the residuals of the
     * fit at the points, the moments of the quadratic terms under methods::secondOrder() (decisions.md
     * [second-order-methods]), and zero under Linearized. With a negative sigma-point weight it can
     * be indefinite.
     */
    [[nodiscard]] UnexplainedCovarianceType
    unexplainedCovariance() const
    {
        if constexpr (HoldsUnexplained)
        {
            return m_unexplained;
        }
        else
        {
            return zeroPart();
        }
    }

    /** \returns \f$ N + \Omega \f$, the part of the output covariance that the marked input does not explain,
     * from the parts held
     */
    [[nodiscard]] OutputMatrix
    inputsAndUnexplainedCovariance() const
    {
        if constexpr (HoldsInputs && HoldsUnexplained)
        {
            return m_inputs + m_unexplained;
        }
        else if constexpr (HoldsInputs)
        {
            return m_inputs;
        }
        else if constexpr (HoldsUnexplained)
        {
            return m_unexplained;
        }
        else
        {
            return zeroPart();
        }
    }

    /** \returns \f$ \Sigma_{xy} \f$: a row per difference coordinate of the input, a column per
     * difference coordinate of the output
     */
    [[nodiscard]] CrossMatrix const &
    crossCovariance() const
        requires(!IsRoot)
    {
        return m_cross;
    }

    /** \returns \f$ \Sigma_{xy} = S \Psi \f$, formed: a row per difference coordinate of the input, a
     * column per difference coordinate of the output
     */
    [[nodiscard]] CrossMatrix
    crossCovariance() const
        requires IsRoot
    {
        return internal::multiply(m_factor, m_cross);
    }

    /** \returns \f$ H \f$, the Jacobian at the input's mean */
    [[nodiscard]] JacobianMatrix const &
    jacobian() const
        requires(!IsRoot)
    {
        return m_factor;
    }

    /** \returns \f$ H = \Psi^T S^{-1} \f$, the statistical linearization's Jacobian, by a solve with
     * the root
     */
    [[nodiscard]] JacobianMatrix
    jacobian() const
        requires IsRoot
    {
        return internal::solveWithRoot<CrossMatrix>(m_factor, m_cross).transpose();
    }

    /** \returns \f$ S \f$, the root of the marked input's covariance that spread the points */
    [[nodiscard]] RootMatrix const &
    root() const
        requires IsRoot
    {
        return m_factor;
    }

    /** \returns \f$ \Psi = S^{-1} \Sigma_{xy} = (H S)^T \f$, the whitened cross-covariance */
    [[nodiscard]] CrossMatrix const &
    whitenedCross() const
        requires IsRoot
    {
        return m_cross;
    }

private:

    /// a matrix held where \a Held, and nothing otherwise
    template <bool Held>
    using Part = std::conditional_t<Held, OutputMatrix, std::monostate>;

    /// \returns the sum of the parts held, the output covariance
    [[nodiscard]] OutputMatrix
    sumOfParts() const
        requires HoldsExplained
    {
        if constexpr (HoldsInputs && HoldsUnexplained)
        {
            return internal::plainFrom<OutputMatrix>(m_explained + m_inputs + m_unexplained);
        }
        else if constexpr (HoldsInputs)
        {
            return internal::plainFrom<OutputMatrix>(m_explained + m_inputs);
        }
        else
        {
            return internal::plainFrom<OutputMatrix>(m_explained + m_unexplained);
        }
    }

    /// \returns a zero matrix over the output's differences, a part not held
    [[nodiscard]] OutputMatrix
    zeroPart() const
    {
        Eigen::Index const m = m_output.differenceDimension();
        return OutputMatrix::Zero(m, m);
    }

    /// checks that the factor and the cross-covariance fit the output
    void
    expectShapes() const
    {
        EMRYS_FILTER_ASSERT(
            m_cross.cols() == m_output.differenceDimension() && m_factor.cols() == m_cross.rows()
            && "the linearization must have a row per input coordinate and a column per output coordinate"
        );
    }

    EMRYS_FILTER_NO_UNIQUE_ADDRESS Part<HoldsExplained> m_explained;      ///< \f$ H P H^T \f$, where held apart
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Part<HoldsInputs> m_inputs;            ///< \f$ N \f$, where held
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Part<HoldsUnexplained> m_unexplained;  ///< \f$ \Omega \f$, where held
    OutputType m_output;                                                  ///< the output, its covariance the sum
    FactorMatrix m_factor;                                                ///< \f$ H \f$ or \f$ S \f$
    CrossMatrix m_cross;                                                  ///< \f$ \Sigma_{xy} \f$ or \f$ \Psi \f$
};

/** \ingroup Transforms
 * The result of transform() with an input marked by withSecondDifferences(): an OutputWithCross in
 * the root form, which condition() takes as it is, with the second differences of the output along
 * the columns of the root \f$ S \f$ (decisions.md [splitting-hooks]).
 *
 * Column \f$ j \f$ is \f$ \tfrac12 (e_{+j} + e_{-j}) - e_0 \f$, from the output deviations
 * \f$ e \f$ about the mean at the center and at the pair of points \f$ \mu \boxplus \pm c \, S_j \f$
 * the method evaluated anyway, so it costs no further evaluation. For a function quadratic over the
 * spread it is \f$ \tfrac{c^2}{2} S_j^T \nabla^2 f_k \, S_j \f$ in row \f$ k \f$, the curvature along
 * \f$ S_j \f$ that the best affine fit misses; with roots::along() the first column of \f$ S \f$ is
 * the given direction. The scale \f$ c \f$ is the method's: \f$ \sqrt{n + \lambda} \f$ for
 * Unscented's points, and the outermost node for GaussHermite's. Along a coordinate a model declares
 * affine (decisions.md [affine-coordinates]) the points do not move and the column is zero.
 *
 * \tparam InputSpace   space of the marked input
 * \tparam OutputSpace  space of the output
 */
template <typename InputSpace, typename OutputSpace, typename Scalar = double>
class OutputWithSecondDifferences : public OutputWithCross<InputSpace, OutputSpace, RootForm, Scalar>
{
    /** The root form this extends. */
    using Base = OutputWithCross<InputSpace, OutputSpace, RootForm, Scalar>;

public:

    /** The second differences' type: output differences by input differences, as a Jacobian's. */
    using SecondDifferencesMatrix = typename Base::JacobianMatrix;

    /** The root form \a withCross, and \a secondDifferences, a column per column of its root. */
    template <MatrixExpression Second>
    OutputWithSecondDifferences(Base withCross, Second && secondDifferences)
        : Base{std::move(withCross)}
        , m_secondDifferences{std::forward<Second>(secondDifferences)}
    {
        EMRYS_FILTER_ASSERT(
            m_secondDifferences.rows() == this->output().differenceDimension()
            && m_secondDifferences.cols() == this->root().cols()
            && "the second differences must have a row per output coordinate and a column per column of the root"
        );
    }

    /** \returns the second differences, \f$ \tfrac12 (e_{+j} + e_{-j}) - e_0 \f$ in column \f$ j \f$ */
    [[nodiscard]] SecondDifferencesMatrix const &
    secondDifferences() const
    {
        return m_secondDifferences;
    }

    /** Refused at compile time: the mixed block is the differenced Jacobians in a model's affine
     * coordinates, which only the factored transform evaluates (see OutputWithMixedSecondDifferences).
     */
    template <typename Unused = void>
    void
    mixedSecondDifferences(Eigen::Index /*k*/ = 0) const
    {
        static_assert(
            internal::alwaysFalse<Unused>,
            "mixedSecondDifferences() is kept by a transform whose model declares affine(), whose points carry its "
            "Jacobian in those coordinates; without affine() there is no mixed block"
        );
    }

private:

    SecondDifferencesMatrix m_secondDifferences;  ///< a column per column of the root
};

/** \ingroup Transforms
 * The result of transform() with an input marked by withSecondDifferences() where the model declares
 * affine() and a sigma-point method factors those coordinates out (decisions.md [affine-coordinates],
 * [splitting-hooks]): an OutputWithSecondDifferences with the mixed block too, from the Jacobians in the
 * affine coordinates that the factored transform evaluates at each point anyway.
 *
 * Block \f$ k \f$ of mixedSecondDifferences(), for output difference coordinate \f$ k \f$, has a row
 * per column \f$ S_j \f$ of the marked input's root and a column per affine coordinate \f$ a \f$ of the
 * joint input, in the order of reads(): \f$ \tfrac12 (h_{+j} - h_{-j}) \f$, with \f$ h \f$ the row of
 * the Jacobian in the affine coordinates at the pair of points \f$ \mu \boxplus \pm c \, S_j \f$. For a
 * function affine in \f$ x_a \f$ and at most quadratic over the spread, it is
 * \f$ c \, S_j^T \partial^2 f_k / \partial x \, \partial x_a \f$ exactly, the term of the Hessian that
 * couples the spread to the affine coordinates, which the second differences, zero along \f$ x_a \f$,
 * leave out. A row for a column along an affine coordinate is zero, since the points do not move along
 * it, and so is a column of an affine item whose Jacobian the model shares, which is the same at every
 * point.
 *
 * \tparam InputSpace     space of the marked input
 * \tparam OutputSpace    space of the output
 * \tparam AffineSize     the number of affine coordinates, or Eigen::Dynamic
 * \tparam AffineMaxSize  a bound on it, or Eigen::Dynamic
 */
template <
    typename InputSpace,
    typename OutputSpace,
    typename Scalar = double,
    int AffineSize = Eigen::Dynamic,
    int AffineMaxSize = Eigen::Dynamic>
class OutputWithMixedSecondDifferences : public OutputWithSecondDifferences<InputSpace, OutputSpace, Scalar>
{
    /** What this extends. */
    using Base = OutputWithSecondDifferences<InputSpace, OutputSpace, Scalar>;

    /// \a A times \a B, or Eigen::Dynamic if either is
    template <int A, int B>
    static constexpr int Product = A == Eigen::Dynamic || B == Eigen::Dynamic ? Eigen::Dynamic : A * B;

    static constexpr int Rows = valueDimensionAtCompileTime<DifferenceSpace<OutputSpace>>;  ///< output differences
    static constexpr int MaxRows = maxValueDimensionAtCompileTime<DifferenceSpace<OutputSpace>>;    ///< a bound
    static constexpr int Columns = valueDimensionAtCompileTime<DifferenceSpace<InputSpace>>;        ///< root columns
    static constexpr int MaxColumns = maxValueDimensionAtCompileTime<DifferenceSpace<InputSpace>>;  ///< a bound

public:

    /** The mixed block: a block of rows per output difference coordinate, stacked, each with a row per
     * column of the root and a column per affine coordinate.
     */
    using MixedMatrix =
        internal::MatrixOf<Scalar, Product<Rows, Columns>, AffineSize, Product<MaxRows, MaxColumns>, AffineMaxSize>;

    /** \a second, with the mixed block \a mixed. */
    template <MatrixExpression Mixed>
    OutputWithMixedSecondDifferences(Base second, Mixed && mixed)
        : Base{std::move(second)}
        , m_mixed{std::forward<Mixed>(mixed)}
    {
        EMRYS_FILTER_ASSERT(
            m_mixed.rows() == this->output().differenceDimension() * this->root().cols()
            && "the mixed block has a row per output coordinate and column of the root"
        );
    }

    /** \returns the mixed block, its blocks for the output difference coordinates stacked in order */
    [[nodiscard]] MixedMatrix const &
    mixedSecondDifferences() const
    {
        return m_mixed;
    }

    /** \returns block \a k of the mixed block: \f$ \tfrac12 (h_{+j} - h_{-j}) \f$ of output difference
     * coordinate \a k in row \f$ j \f$
     */
    [[nodiscard]] auto
    mixedSecondDifferences(Eigen::Index k) const
    {
        Eigen::Index const n = this->root().cols();
        Eigen::Index const count = this->output().differenceDimension();
        EMRYS_FILTER_ASSERT(k >= 0 && k < count && "k is an output coordinate");
        [[assume(k >= 0 && k < count)]];
        return m_mixed.middleRows(k * n, n);
    }

private:

    MixedMatrix m_mixed;  ///< a block of rows per output coordinate
};

namespace internal
{

/** What an innovation's residual \f$ r \f$ and covariance \f$ S \f$ give beside the gain. */
template <typename Scalar>
struct InnovationStatistics
{
    Scalar nis;             ///< the normalized innovation squared, \f$ r^T S^{-1} r \f$
    Scalar logDeterminant;  ///< \f$ \log |S| \f$
};

/** Cholesky-factorizes the innovation covariance \a cov, of which only the lower triangle is read,
 * repairing it by \a R, a Repair or NoRepair, when it is not positive definite: unless \a R is
 * NoRepair, the factorization is retried on the matrix a default-constructed \a R repairs it to,
 * which for roots::Ridge is \a cov with a ridge on its diagonal, and if that succeeds, \a cov is
 * replaced by the repaired matrix, so that the innovation kept with it is the one the gain was taken
 * from (decisions.md [innovation-cholesky]). It is not a root by axes, whose fallback list keeps no
 * repaired matrix, and whose axes that cannot fail would hide a covariance that is not positive
 * definite.
 *
 * The factorization is a CholeskyFactorization, which loads the upper triangle of \a cov too, so
 * that must be initialized, and counts a covariance with a NaN as not positive definite
 * (decisions.md [own-cholesky]).
 *
 * \returns the factorization, or GaussianError::NotPositiveDefinite if \a cov does not factorize
 *          and is not repaired, or the repair's error or GaussianError::NotPositiveDefinite, with
 *          \a cov unchanged, if the repair fails
 */
template <typename R, typename Matrix>
[[nodiscard]] std::expected<CholeskyFactorization<std::remove_const_t<Matrix>>, GaussianError>
innovationCholesky(Matrix & cov)
{
    using Factorization = CholeskyFactorization<std::remove_const_t<Matrix>>;
    if constexpr (std::is_same_v<R, NoRepair>)
    {
        // Factorized where it is returned, with one return, so that the factor is not copied.
        auto result = std::expected<Factorization, GaussianError>{std::in_place, cov};
        if (!result->isPositiveDefinite())
        {
            result = std::unexpected{GaussianError::NotPositiveDefinite};
        }
        return result;
    }
    else
    {
        auto cholesky = Factorization{cov};
        if (cholesky.isPositiveDefinite())
        {
            return cholesky;
        }
        static_assert(!std::is_const_v<Matrix>, "a repaired innovation covariance replaces the one given");
        auto repaired = R{}.repaired(cov);
        if (!repaired)
        {
            return std::unexpected{repaired.error()};
        }
        cholesky.compute(*repaired);
        if (!cholesky.isPositiveDefinite())
        {
            return std::unexpected{GaussianError::NotPositiveDefinite};
        }
        cov = std::move(*repaired);
        return cholesky;
    }
}

/** \returns the NIS and log-determinant of the residual \a residual under the covariance that
 * \a cholesky factorizes, \f$ S = L L^T \f$: \f$ r^T S^{-1} r = |L^{-1} r|^2 \f$, one forward
 * substitution where a solve takes two, and \f$ \log |S| = 2 \sum_i \log L_{ii} \f$.
 */
template <typename Matrix, typename Residual>
[[nodiscard]] InnovationStatistics<typename Matrix::Scalar>
innovationStatistics(CholeskyFactorization<Matrix> const & cholesky, Eigen::MatrixBase<Residual> const & residual)
{
    return {cholesky.inverseQuadraticForm(residual), cholesky.logDeterminant()};
}

/** Selects the Innovation constructor that makes the covariance where the innovation keeps it,
 * for an update that then conditions on it there (decisions.md [borrowed-intermediates]).
 */
struct InnovationInPlace
{};

/** What an update in place accepts before it writes the state: every innovation. An acceptor is
 * called as <tt>accept(nis, dimension)</tt> once the innovation covariance is factored, and the state
 * is written only if it returns true, so that a policy that rejects a measurement on its NIS, as a
 * Gate does, leaves the state as it was with nothing copied (decisions.md [update-outcomes]).
 */
struct AcceptEvery
{
    /** \returns true */
    template <typename Scalar>
    [[nodiscard]] constexpr bool
    operator()(Scalar /*nis*/, Eigen::Index /*dimension*/) const
    {
        return true;
    }
};

/** Whether \a Accept refuses some innovation, so that an update must compute the NIS to ask it. */
template <typename Accept>
inline constexpr bool acceptsByNis = !std::is_same_v<Accept, AcceptEvery>;

}  // namespace internal

/** \ingroup Transforms
 * \brief The innovation of an update: the residual \f$ r \f$ of the observation from the propagated
 * output, normalized in the output space, and its covariance \f$ S \f$, from which the update's
 * statistics follow (decisions.md [innovation-statistics]).
 *
 * nis() and logLikelihood() are computed from a Cholesky factorization of \f$ S \f$ the first time
 * either is asked for, and kept, unless the update that made the innovation had them already from
 * the factorization that gave its gain, as every update that weights branches by them, or whose
 * filter's policy reads them, does (decisions.md [innovation-statistics]). \f$ S \f$ must be
 * positive definite, as the covariance of every innovation an update returns is (decisions.md
 * [innovation-cholesky]). Only the lower triangle of \f$ S \f$ is read.
 *
 * Keeping the statistics writes through \c const, so the first call to either function is not safe
 * on one innovation from two threads at once. To share an innovation between threads, call nis()
 * or logLikelihood() on it once first; after that, both only read.
 *
 * \tparam Space  the output's space, whose differences the residual is in
 */
template <typename Space, typename Scalar = double>
class Innovation
{
public:

    /// the residual's type
    using VectorType = typename GaussianParams<Space, Scalar>::DifferenceVectorType;

    /// the covariance's type
    using MatrixType = typename GaussianParams<Space, Scalar>::MatrixType;

    /** The innovation with residual \a residual and covariance \a cov, moving either one passed as
     * an rvalue of the stored type, and the statistics \a statistics if the caller has them.
     */
    template <MatrixExpression Residual, MatrixExpression Cov>
    Innovation(
        Residual && residual,
        Cov && cov,
        std::optional<internal::InnovationStatistics<Scalar>> statistics = std::nullopt
    )
        : m_residual{std::forward<Residual>(residual)}
        , m_cov{std::forward<Cov>(cov)}
        , m_statistics{statistics}
    {
        EMRYS_FILTER_ASSERT(
            m_cov.rows() == m_residual.size() && m_cov.cols() == m_residual.size()
            && "the covariance must have a row per residual coordinate"
        );
    }

    /** The innovation with residual \a residual and the covariance \a makeCov returns, made where
     * the innovation keeps it, and the statistics \a condition returns when called with the two as
     * kept: an update conditions on the innovation it returns without copying \f$ S \f$
     * (decisions.md [borrowed-intermediates]), and may replace \f$ S \f$ there with the matrix it repaired it to
     * (decisions.md [innovation-cholesky]). For the library's updates; \a condition returns
     * <tt>std::optional<InnovationStatistics<Scalar>></tt>.
     */
    template <MatrixExpression Residual, typename MakeCov, typename Condition>
    Innovation(internal::InnovationInPlace, Residual && residual, MakeCov const & makeCov, Condition const & condition)
        : m_residual{std::forward<Residual>(residual)}
        , m_cov{makeCov()}
        , m_statistics{condition(std::as_const(m_residual), m_cov)}
    {
        EMRYS_FILTER_ASSERT(
            m_cov.rows() == m_residual.size() && m_cov.cols() == m_residual.size()
            && "the covariance must have a row per residual coordinate"
        );
    }

    /** \returns the residual \f$ r \f$ */
    [[nodiscard]] VectorType const &
    residual() const
    {
        return m_residual;
    }

    /** \returns the covariance \f$ S \f$; only its lower triangle is guaranteed to be read */
    [[nodiscard]] MatrixType const &
    covarianceLower() const
    {
        return m_cov;
    }

    /** \returns the number of coordinates of the residual, the degrees of freedom of the NIS */
    [[nodiscard]] Eigen::Index
    differenceDimension() const
    {
        return m_residual.size();
    }

    /** \returns the normalized innovation squared \f$ r^T S^{-1} r \f$, chi-squared with
     * differenceDimension() degrees of freedom for a consistent filter
     */
    [[nodiscard]] Scalar
    nis() const
    {
        return statistics().nis;
    }

    /** \returns the log-likelihood of the observation, \f$ \log \mathcal{N}(r; 0, S) \f$ */
    [[nodiscard]] Scalar
    logLikelihood() const
    {
        internal::InnovationStatistics<Scalar> const & known = statistics();
        return Scalar(-0.5) * (Scalar(differenceDimension()) * log2Pi<Scalar>() + known.logDeterminant + known.nis);
    }

private:

    /** \returns the statistics, computing them first if they are not known */
    [[nodiscard]] internal::InnovationStatistics<Scalar> const &
    statistics() const
    {
        if (!m_statistics)
        {
            auto const cholesky = CholeskyFactorization<MatrixType>{m_cov};
            EMRYS_FILTER_ASSERT(cholesky.isPositiveDefinite() && "the innovation covariance must be positive definite");
            m_statistics = internal::innovationStatistics(cholesky, m_residual);
        }
        return *m_statistics;
    }

    VectorType m_residual;  ///< the residual
    MatrixType m_cov;       ///< its covariance

    /// the NIS and log-determinant, once computed or given
    mutable std::optional<internal::InnovationStatistics<Scalar>> m_statistics;
};

}  // namespace Emrys
