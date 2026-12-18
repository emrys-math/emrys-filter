#pragma once

/** \file
 * The second-order expansion of a function at its inputs' means (decisions.md [splitting-hooks],
 * [second-order-methods]): SecondOrderExpansion, the value, the Jacobian, and the Hessians in the joint
 * input's differences, and the sources that compute it over a transform's joint input, from the
 * Hessians the function writes (writesHessians()), from forward-over-forward automatic differentiation,
 * or from differences of its values (finiteDifferences(), sigmaPointDifferences()). hessians()
 * (Hessians.h) returns it, and methods::secondOrder() (Transform.h) takes its moments. Read
 * Transform.h next.
 */

#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

#include <Eigen/Cholesky>
#include <unsupported/Eigen/AutoDiff>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/Methods.h>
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
        Eigen::Index const count = m_jacobian.rows();
        EMRYS_FILTER_ASSERT(k >= 0 && k < count && "k is an output difference coordinate");
        [[assume(k >= 0 && k < count)]];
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

namespace internal
{

/** The dual number Linearized differentiates the function of \a Problem with: one derivative per
 * joint input difference coordinate, bounded as the input is, so that a bounded input's
 * derivatives stay off the heap.
 */
template <typename Problem>
using DualOf = Eigen::AutoDiffScalar<Eigen::Matrix<
    typename Problem::Scalar,
    Problem::InputDifferenceSize,
    1,
    Eigen::ColMajor,
    Problem::InputDifferenceMaxSize,
    1>>;

/** Whether the function of \a Problem, given dual numbers, returns them, as Linearized needs to
 * differentiate it: false for an \a f that takes a plain vector, which converts its argument, or
 * that builds its result from one.
 */
template <typename Problem, typename Dual = DualOf<Problem>>
inline constexpr bool returnsDuals = requires {
    requires std::same_as<typename std::remove_cvref_t<typename Problem::template Returned<Dual>>::Scalar, Dual>;
};

/** The SecondOrderExpansion hessians() and methods::secondOrder() compute for \a Problem. */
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

/** The expansion from the Hessians \a problem's function writes, given writesHessians(), at the means
 * (Transform::writtenHessians()).
 */
template <typename Problem>
[[nodiscard]] SecondOrderExpansionOf<Problem>
hessiansWritten(Problem const & problem)
{
    using Result = SecondOrderExpansionOf<Problem>;
    using Scalar = typename Problem::Scalar;
    auto written = problem.template writtenHessians<Scalar>(problem.mean());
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

    auto value = internal::uninitialized<typename Result::OutputVector>();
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

/** hessians() by differences of \a problem's function's values along the columns of the Cholesky factor
 * of the joint covariance, \a source's scale times each (sigmaPointDifferences())
 */
template <typename Problem>
[[nodiscard]] SecondOrderExpansionOf<Problem>
hessiansBySigmaPoints(Problem const & problem, SigmaPointDifferences const & source)
{
    using Result = SecondOrderExpansionOf<Problem>;
    using Scalar = typename Problem::Scalar;
    using Difference = typename Problem::template InputDifferenceVector<Scalar>;
    using OutputDifference = typename Problem::template OutputDifferenceVector<Scalar>;
    using InputMatrix = typename Problem::InputMatrix;
    Eigen::Index const n = problem.inputDifferenceSize();
    Eigen::Index const m = problem.outputDifferenceSize();
    EMRYS_FILTER_ASSERT(source.scale > 0 && "sigmaPointDifferences() steps a positive multiple of each root column");
    Scalar const gamma = Scalar(source.scale);
    typename Problem::template InputVector<Scalar> const mu{problem.mean()};
    typename Problem::template OutputVector<Scalar> center{problem.template evaluate<Scalar>(mu)};
    normalizeValues(problem.outputSpace(), center);
    Eigen::LLT<InputMatrix> const cholesky{InputMatrix{problem.covarianceLower()}};
    EMRYS_FILTER_ASSERT(
        cholesky.info() == Eigen::Success
        && "sigmaPointDifferences() steps along the Cholesky factor of the inputs' covariance, which must be positive "
           "definite"
    );
    InputMatrix const root = cholesky.matrixL();
    auto const at = [&](Difference const & d) {
        typename Problem::template InputVector<Scalar> const x{problem.stepInputs(mu, d)};
        typename Problem::template OutputVector<Scalar> const y{problem.template evaluate<Scalar>(x)};
        return OutputDifference{outputDifference(problem, y, center)};
    };
    // J L and the stacked L^T H_k L, from the differences along the root's columns and their sums.
    typename Result::JacobianMatrix rootJacobian = Result::JacobianMatrix::Zero(m, n);
    typename Result::HessiansMatrix rootHessians = Result::HessiansMatrix::Zero(m * n, n);
    for (Eigen::Index i = 0; i < n; ++i)
    {
        Difference const step = gamma * root.col(i);
        OutputDifference const plus = at(step);
        OutputDifference const minus = at(Difference{-step});
        rootJacobian.col(i) = (plus - minus) / (Scalar(2) * gamma);
        for (Eigen::Index k = 0; k < m; ++k)
        {
            rootHessians(k * n + i, i) = plus(k) + minus(k);
        }
    }
    for (Eigen::Index i = 0; i < n; ++i)
    {
        for (Eigen::Index j = 0; j < i; ++j)
        {
            Difference const step = gamma * (root.col(i) + root.col(j));
            OutputDifference const sum = at(step) + at(Difference{-step});
            for (Eigen::Index k = 0; k < m; ++k)
            {
                Scalar const q = (sum(k) - rootHessians(k * n + i, i) - rootHessians(k * n + j, j)) / Scalar(2);
                rootHessians(k * n + i, j) = q;
                rootHessians(k * n + j, i) = q;
            }
        }
    }
    rootHessians /= gamma * gamma;
    // Back to the joint differences: J = (J L) L^{-1}, and H_k = L^{-T} (L^T H_k L) L^{-1}, which is
    // L^{-T} Y^T for Y = L^{-T} (L^T H_k L), the block being symmetric.
    auto const upper = root.transpose().template triangularView<Eigen::Upper>();
    typename Result::JacobianMatrix jacobian{upper.solve(rootJacobian.transpose()).transpose()};
    typename Result::HessiansMatrix hessians = Result::HessiansMatrix::Zero(m * n, n);
    for (Eigen::Index k = 0; k < m; ++k)
    {
        InputMatrix const halfway = upper.solve(rootHessians.middleRows(k * n, n));
        hessians.middleRows(k * n, n) = upper.solve(halfway.transpose());
    }
    return Result{problem.outputSpace(), std::move(center), std::move(jacobian), std::move(hessians)};
}

/** \returns \a written, what a function given writesHessians() wrote over a joint input, a WithHessians, with
 * its Jacobian's columns and its Hessians' rows and columns cut to those \a keep lists, in its order: the
 * joint of a transform that holds some of the coordinates fixed, as a Rao-Blackwellized filter holds a
 * particle's block (decisions.md [second-order-methods]). \a Cols is their number at compile time, or
 * Eigen::Dynamic, and \a MaxCols a bound on it.
 */
template <int Cols, int MaxCols, typename Written, typename Keep>
[[nodiscard]] auto
keptColumns(Written && written, Keep const & keep)
{
    using WrittenJacobian = std::remove_cvref_t<decltype(written.jacobian)>;
    using Scalar = typename WrittenJacobian::Scalar;
    constexpr int Rows = WrittenJacobian::RowsAtCompileTime;
    constexpr int MaxRows = WrittenJacobian::MaxRowsAtCompileTime;
    using Jacobian = MatrixOf<Scalar, Rows, Cols, MaxRows, MaxCols>;
    using Hessians = MatrixOf<Scalar, sizeProduct<Rows, Cols>, Cols, sizeProduct<MaxRows, MaxCols>, MaxCols>;
    Eigen::Index const m = written.jacobian.rows();
    Eigen::Index const whole = written.jacobian.cols();
    Eigen::Index const n = keep.size();
    Jacobian jacobian = written.jacobian(Eigen::placeholders::all, keep);
    Hessians hessians(m * n, n);
    for (Eigen::Index k = 0; k < m; ++k)
    {
        hessians.middleRows(k * n, n) = written.hessians.middleRows(k * whole, whole)(keep, keep);
    }
    return WithHessians<std::remove_cvref_t<decltype(written.value)>, Jacobian, Hessians>{
        std::forward<Written>(written).value,
        std::move(jacobian),
        std::move(hessians)
    };
}

/** Whether \a Problem's function can be expanded without differences of its values: it writes its
 * Hessians, or it returns nested dual numbers, which automatic differentiation forward over forward needs.
 */
template <typename Problem>
inline constexpr bool expandsWithoutDifferences = [] {
    // A function that writes its Hessians is never given dual numbers, which its body may not take.
    if constexpr (Problem::WritesHessians)
    {
        return true;
    }
    else
    {
        return returnsDuals<Problem, SecondDualOf<Problem>>;
    }
}();

/** Whether expandAt() can expand the function of \a Problem from \a Source: always from differences, which take
 * any function, and otherwise as expandsWithoutDifferences says. A function that is differenced is never given dual
 * numbers to test, since one that takes plain vectors may convert them without a check and fail inside Eigen.
 */
template <typename Source, typename Problem>
inline constexpr bool expandsBy = [] {
    if constexpr (isDifferenceSource<Source>)
    {
        return true;
    }
    else
    {
        return expandsWithoutDifferences<Problem>;
    }
}();

/** \returns the SecondOrderExpansion of \a problem's function at the means, from \a source: by
 * hessiansByDifferences() or hessiansBySigmaPoints() given that source, and given std::monostate from the
 * Hessians the function writes, else by automatic differentiation forward over forward, which the caller
 * has checked is possible (expandsWithoutDifferences), so as to refuse with a message of its own.
 */
template <typename Source, typename Problem>
[[nodiscard]] SecondOrderExpansionOf<Problem>
expandAt(Source const & source, Problem const & problem)
{
    if constexpr (isFiniteDifferences<Source>)
    {
        return hessiansByDifferences(problem, source);
    }
    else if constexpr (isSigmaPointDifferences<Source>)
    {
        return hessiansBySigmaPoints(problem, source);
    }
    else if constexpr (Problem::WritesHessians)
    {
        return hessiansWritten(problem);
    }
    else
    {
        static_assert(returnsDuals<Problem, SecondDualOf<Problem>>);
        return hessiansByAutoDiff(problem);
    }
}

}  // namespace internal

}  // namespace Emrys
