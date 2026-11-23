#pragma once

/** \file
 * steadyState(): the gain and covariances a Kalman filter converges to on a time-invariant linear model observed
 * once per step, as a SteadyState, whose gain() is the FixedGain a FixedGainFilter applies (roadmap step 17zm),
 * found by the structure-preserving doubling algorithm; and steadyStateAtCompileTime(), the same computed by the
 * compiler from the model's matrices. Read AlphaBeta.h next, whose alphaBeta() gives a ConstantVelocity block's
 * steady-state gain in closed form.
 */

#include <concepts>
#include <expected>
#include <functional>
#include <limits>
#include <type_traits>
#include <utility>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/LU>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Models/FixedGain.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/MeasurementReads.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

/** \ingroup Models
 * Reasons steadyState() and alphaBeta() can fail to give a steady state.
 */
enum class SteadyStateError
{
    NotConverged,         ///< the covariance had not settled within the doublings allowed, or grew without bound
    NotPositiveDefinite,  ///< the measurement noise, or an innovation covariance, was not positive definite
};

/** \ingroup Models
 * \brief When steadyState() stops doubling.
 *
 * \tparam Scalar_  the scalar of the steady state
 */
template <RealScalar Scalar_ = double>
struct SteadyStateOptions
{
    /** The largest change of an entry of the predicted covariance from one doubling to the next, relative to its
     * largest entry, at which the recursion has settled; and the largest change one cycle of the filter may make to
     * the result.
     */
    Scalar_ tolerance = Scalar_(1024) * std::numeric_limits<Scalar_>::epsilon();

    /** The doublings after which steadyState() gives up with SteadyStateError::NotConverged. Doubling \f$ k \f$
     * reaches cycle \f$ 2^k \f$ of the Kalman filter's recursion, so the default, 40, covers more than \f$ 10^{12} \f$
     * cycles.
     */
    Eigen::Index maxDoublings = 40;
};

/** \ingroup Models
 * \brief The steady state of a Kalman filter on a time-invariant linear model observed once per step: its gain and
 * the covariances that go with it, as steadyState() returns it.
 *
 * In the steady state every cycle is the same: the covariance before each update is predictedCovariance(), the
 * update's innovation has innovationCovariance(), the gain is gain(), and the covariance after the update is
 * updatedCovariance(), which the prediction carries back to predictedCovariance().
 *
 * \tparam StateSpace        the state's space
 * \tparam MeasurementSpace  the measurement space
 * \tparam Scalar_           the scalar type
 *
 * \sa steadyState(), FixedGain, FixedGainFilter
 */
template <Space StateSpace, Space MeasurementSpace, RealScalar Scalar_ = double>
class SteadyState
{
public:

    using Scalar = Scalar_;                         ///< the scalar type
    using SpaceType = StateSpace;                   ///< the state's space
    using MeasurementSpaceType = MeasurementSpace;  ///< the measurement space

    /// a covariance of the state, over its differences
    using MatrixType = DifferenceMatrix<StateSpace, StateSpace, Scalar_>;

    /// \f$ K \f$: state differences by measurement differences
    using GainMatrix = DifferenceMatrix<StateSpace, MeasurementSpace, Scalar_>;

    /// \f$ S \f$, over the measurement's differences
    using InnovationMatrix = DifferenceMatrix<MeasurementSpace, MeasurementSpace, Scalar_>;

    /// the gain with its innovation covariance, as observe() takes it
    using GainType = FixedGain<GainMatrix, InnovationMatrix>;

    /** The steady state with gain \a gain, innovation covariance \a innovation with its factorization, and
     * covariances \a predictedCovariance before and \a updatedCovariance after each update, reached in
     * \a doublings doublings.
     */
    constexpr SteadyState(
        GainMatrix gain,
        internal::FactorizedInnovation<InnovationMatrix> innovation,
        MatrixType predictedCovariance,
        MatrixType updatedCovariance,
        Eigen::Index doublings
    )
        : m_gain{std::move(gain), std::move(innovation)}
        , m_predicted{std::move(predictedCovariance)}
        , m_updated{std::move(updatedCovariance)}
        , m_doublings{doublings}
    {}

    /** \returns the gain \f$ K \f$ with the innovation covariance \f$ S \f$: what observe() takes in a method's
     * place, by copy or by <tt>std::cref()</tt>
     */
    [[nodiscard]] constexpr GainType const &
    gain() const
    {
        return m_gain;
    }

    /** \returns the innovation covariance \f$ S = H P^- H^T + R \f$, symmetric */
    [[nodiscard]] constexpr InnovationMatrix const &
    innovationCovariance() const
    {
        return m_gain.innovationCovarianceLower();
    }

    /** \returns the state's covariance before each update, \f$ P^- \f$, symmetric */
    [[nodiscard]] constexpr MatrixType const &
    predictedCovariance() const
    {
        return m_predicted;
    }

    /** \returns the state's covariance after each update, \f$ P^+ \f$, symmetric */
    [[nodiscard]] constexpr MatrixType const &
    updatedCovariance() const
    {
        return m_updated;
    }

    /** \returns the doublings the recursion took to settle: \f$ P^- \f$ is the Kalman filter's prediction at cycle
     * \f$ 2^k \f$ for \f$ k \f$ doublings
     */
    [[nodiscard]] constexpr Eigen::Index
    doublings() const
    {
        return m_doublings;
    }

private:

    GainType m_gain;           ///< \f$ K \f$ and \f$ S \f$
    MatrixType m_predicted;    ///< \f$ P^- \f$
    MatrixType m_updated;      ///< \f$ P^+ \f$
    Eigen::Index m_doublings;  ///< the doublings taken
};

namespace internal
{

/** \returns \a model, a FixedStepModel over \a Space_ in \a Scalar, as steadyState() reads it */
template <typename Scalar, typename Space_, typename Model_, typename Method_>
[[nodiscard]] FixedStepModel<Space_, Model_, Method_, Scalar> const &
steadyStateStep(Space_ const &, FixedStepModel<Space_, Model_, Method_, Scalar> const & model)
{
    // NOLINTNEXTLINE(bugprone-return-const-ref-from-parameter): the identity case of the overloads
    return model;
}

/** \returns \a step, made by fixedStep(), bound to \a space in \a Scalar, as a filter binds it */
template <typename Scalar, typename Space_, typename Model_, typename Method_, typename Time_>
[[nodiscard]] FixedStepModel<Space_, Model_, Method_, Scalar>
steadyStateStep(Space_ const & space, UnboundFixedStep<Model_, Method_, Time_> const & step)
{
    return FixedStepModel<Space_, Model_, Method_, Scalar>{step.model(), space, step.timeStep(), step.method()};
}

/** The operations of the steady-state recursion in Eigen's expressions, which steadyState() runs. Each returns
 * the plain matrix type \a Result its caller names.
 */
struct EigenSteadyStateOperations
{
    /** \returns a \a Result of \a rows by \a cols, zero */
    template <typename Result>
    [[nodiscard]] static Result
    zeros(Eigen::Index rows, Eigen::Index cols)
    {
        return Result::Zero(rows, cols);
    }

    /** \returns \f$ a b \f$ */
    template <typename Result, typename A, typename B>
    [[nodiscard]] static Result
    multiply(A const & a, B const & b)
    {
        return a * b;
    }

    /** \returns \f$ a^T \f$ */
    template <typename Result, typename A>
    [[nodiscard]] static Result
    transposed(A const & a)
    {
        return a.transpose();
    }

    /** \returns \f$ a + b \f$, of two matrices of one type */
    template <typename A>
    [[nodiscard]] static A
    add(A const & a, A const & b)
    {
        return a + b;
    }

    /** \returns \f$ (a + a^T) / 2 \f$ */
    template <typename A>
    [[nodiscard]] static A
    symmetrized(A const & a)
    {
        return typename A::Scalar(0.5) * (a + a.transpose());
    }

    /** \returns \f$ I - a \f$ */
    template <typename A>
    [[nodiscard]] static A
    identityMinus(A const & a)
    {
        return A::Identity(a.rows(), a.cols()) - a;
    }

    /** \returns \f$ I + a \f$ */
    template <typename A>
    [[nodiscard]] static A
    identityPlus(A const & a)
    {
        return A::Identity(a.rows(), a.cols()) + a;
    }

    /** \returns \f$ w^{-1} b \f$, by Eigen's LU factorization with partial pivoting */
    template <typename W, typename B>
    [[nodiscard]] static B
    solve(W const & w, B const & b)
    {
        return Eigen::PartialPivLU<W>{w}.solve(b);
    }

    /** \returns whether every entry of \a a is finite */
    template <typename A>
    [[nodiscard]] static bool
    finite(A const & a)
    {
        return Emrys::allFinite(a);
    }

    /** \returns the smallest entry of the diagonal of \a a, or zero for an empty one */
    template <typename A>
    [[nodiscard]] static typename A::Scalar
    smallestDiagonal(A const & a)
    {
        return a.size() == 0 ? typename A::Scalar(0) : a.diagonal().minCoeff();
    }

    /** \returns the largest magnitude of an entry of \a a, or zero for an empty one */
    template <typename A>
    [[nodiscard]] static typename A::Scalar
    largestEntry(A const & a)
    {
        return a.size() == 0 ? typename A::Scalar(0) : a.cwiseAbs().maxCoeff();
    }

    /** \returns the largest magnitude of an entry of \f$ a - b \f$, or zero for empty matrices */
    template <typename A>
    [[nodiscard]] static typename A::Scalar
    largestDifference(A const & a, A const & b)
    {
        return a.size() == 0 ? typename A::Scalar(0) : (a - b).cwiseAbs().maxCoeff();
    }

    /** \returns \a covariance with its Cholesky factorization, by Eigen */
    template <typename Matrix>
    [[nodiscard]] static FactorizedInnovation<Matrix>
    factorize(Matrix covariance)
    {
        return FactorizedInnovation<Matrix>{std::move(covariance)};
    }

    /** \returns \f$ b S^{-1} \f$ for the factorization \a factorization of \f$ S \f$, which must be positive
     * definite
     */
    template <typename B, typename Matrix>
    [[nodiscard]] static B
    divideByFactorized(B const & b, FactorizedInnovation<Matrix> const & factorization)
    {
        typename Eigen::Transpose<B const>::PlainObject solved = b.transpose();
        auto const lower = factorization.lower.template triangularView<Eigen::Lower>();
        lower.solveInPlace(solved);
        lower.transpose().solveInPlace(solved);
        return solved.transpose();
    }
};

/** The operations of the steady-state recursion as loops over the coefficients of fixed-size matrices, which the
 * compiler can evaluate, since Eigen's expressions are not \c constexpr: what steadyStateAtCompileTime() runs. They
 * take the same arguments and return the same types as EigenSteadyStateOperations, and the tests also run them at
 * run time against those.
 */
struct CoefficientSteadyStateOperations
{
    /** \returns a \a Result, zero, of the size its type fixes */
    template <typename Result>
    [[nodiscard]] static constexpr Result
    zeros(Eigen::Index, Eigen::Index)
    {
        static_assert(Result::SizeAtCompileTime != Eigen::Dynamic);
        auto result = Result{};
        for (Eigen::Index i = 0; i < Result::RowsAtCompileTime; ++i)
        {
            for (Eigen::Index j = 0; j < Result::ColsAtCompileTime; ++j)
            {
                result(i, j) = typename Result::Scalar(0);
            }
        }
        return result;
    }

    /** \returns \f$ a b \f$ */
    template <typename Result, typename A, typename B>
    [[nodiscard]] static constexpr Result
    multiply(A const & a, B const & b)
    {
        auto result = zeros<Result>(a.rows(), b.cols());
        for (Eigen::Index i = 0; i < Result::RowsAtCompileTime; ++i)
        {
            for (Eigen::Index j = 0; j < Result::ColsAtCompileTime; ++j)
            {
                for (Eigen::Index k = 0; k < A::ColsAtCompileTime; ++k)
                {
                    result(i, j) += a(i, k) * b(k, j);
                }
            }
        }
        return result;
    }

    /** \returns \f$ a^T \f$ */
    template <typename Result, typename A>
    [[nodiscard]] static constexpr Result
    transposed(A const & a)
    {
        auto result = zeros<Result>(a.cols(), a.rows());
        for (Eigen::Index i = 0; i < Result::RowsAtCompileTime; ++i)
        {
            for (Eigen::Index j = 0; j < Result::ColsAtCompileTime; ++j)
            {
                result(i, j) = a(j, i);
            }
        }
        return result;
    }

    /** \returns \f$ a + b \f$, of two matrices of one type */
    template <typename A>
    [[nodiscard]] static constexpr A
    add(A const & a, A const & b)
    {
        A result = a;
        for (Eigen::Index i = 0; i < A::RowsAtCompileTime; ++i)
        {
            for (Eigen::Index j = 0; j < A::ColsAtCompileTime; ++j)
            {
                result(i, j) += b(i, j);
            }
        }
        return result;
    }

    /** \returns \f$ (a + a^T) / 2 \f$ */
    template <typename A>
    [[nodiscard]] static constexpr A
    symmetrized(A const & a)
    {
        A result = a;
        for (Eigen::Index i = 0; i < A::RowsAtCompileTime; ++i)
        {
            for (Eigen::Index j = 0; j < A::ColsAtCompileTime; ++j)
            {
                result(i, j) = typename A::Scalar(0.5) * (a(i, j) + a(j, i));
            }
        }
        return result;
    }

    /** \returns \f$ I - a \f$ */
    template <typename A>
    [[nodiscard]] static constexpr A
    identityMinus(A const & a)
    {
        A result = a;
        for (Eigen::Index i = 0; i < A::RowsAtCompileTime; ++i)
        {
            for (Eigen::Index j = 0; j < A::ColsAtCompileTime; ++j)
            {
                result(i, j) = (i == j ? typename A::Scalar(1) : typename A::Scalar(0)) - a(i, j);
            }
        }
        return result;
    }

    /** \returns \f$ I + a \f$ */
    template <typename A>
    [[nodiscard]] static constexpr A
    identityPlus(A const & a)
    {
        A result = a;
        for (Eigen::Index i = 0; i < A::RowsAtCompileTime; ++i)
        {
            result(i, i) += typename A::Scalar(1);
        }
        return result;
    }

    /** \returns \f$ w^{-1} b \f$, by Gaussian elimination with partial pivoting, as Eigen's PartialPivLU pivots */
    template <typename W, typename B>
    [[nodiscard]] static constexpr B
    solve(W const & w, B const & b)
    {
        using Scalar = typename B::Scalar;
        constexpr Eigen::Index n = W::RowsAtCompileTime;
        constexpr Eigen::Index columns = B::ColsAtCompileTime;
        W reduced = w;
        B result = b;
        for (Eigen::Index k = 0; k < n; ++k)
        {
            Eigen::Index pivot = k;
            for (Eigen::Index i = k + 1; i < n; ++i)
            {
                pivot = magnitude(reduced(i, k)) > magnitude(reduced(pivot, k)) ? i : pivot;
            }
            for (Eigen::Index j = 0; j < n; ++j)
            {
                Scalar const held = reduced(k, j);
                reduced(k, j) = reduced(pivot, j);
                reduced(pivot, j) = held;
            }
            for (Eigen::Index j = 0; j < columns; ++j)
            {
                Scalar const held = result(k, j);
                result(k, j) = result(pivot, j);
                result(pivot, j) = held;
            }
            for (Eigen::Index i = k + 1; i < n; ++i)
            {
                Scalar const factor = reduced(i, k) / reduced(k, k);
                for (Eigen::Index j = k; j < n; ++j)
                {
                    reduced(i, j) -= factor * reduced(k, j);
                }
                for (Eigen::Index j = 0; j < columns; ++j)
                {
                    result(i, j) -= factor * result(k, j);
                }
            }
        }
        for (Eigen::Index i = n - 1; i >= 0; --i)
        {
            for (Eigen::Index j = 0; j < columns; ++j)
            {
                Scalar entry = result(i, j);
                for (Eigen::Index k = i + 1; k < n; ++k)
                {
                    entry -= reduced(i, k) * result(k, j);
                }
                result(i, j) = entry / reduced(i, i);
            }
        }
        return result;
    }

    /** \returns whether every entry of \a a is finite: equal to itself, which a NaN is not, and of a magnitude no
     * larger than the scalar's largest
     */
    template <typename A>
    [[nodiscard]] static constexpr bool
    finite(A const & a)
    {
        using Scalar = typename A::Scalar;
        for (Eigen::Index i = 0; i < A::RowsAtCompileTime; ++i)
        {
            for (Eigen::Index j = 0; j < A::ColsAtCompileTime; ++j)
            {
                // NOLINTNEXTLINE(misc-redundant-expression): false only for a NaN
                if (!(a(i, j) == a(i, j)) || magnitude(a(i, j)) > std::numeric_limits<Scalar>::max())
                {
                    return false;
                }
            }
        }
        return true;
    }

    /** \returns the smallest entry of the diagonal of \a a, or zero for an empty one */
    template <typename A>
    [[nodiscard]] static constexpr typename A::Scalar
    smallestDiagonal(A const & a)
    {
        auto smallest = A::RowsAtCompileTime > 0 ? a(0, 0) : typename A::Scalar(0);
        for (Eigen::Index i = 1; i < A::RowsAtCompileTime; ++i)
        {
            smallest = a(i, i) < smallest ? a(i, i) : smallest;
        }
        return smallest;
    }

    /** \returns the magnitude of \a x */
    template <typename Scalar>
    [[nodiscard]] static constexpr Scalar
    magnitude(Scalar x)
    {
        return x < Scalar(0) ? -x : x;
    }

    /** \returns the largest magnitude of an entry of \a a, or zero for an empty one */
    template <typename A>
    [[nodiscard]] static constexpr typename A::Scalar
    largestEntry(A const & a)
    {
        auto largest = typename A::Scalar(0);
        for (Eigen::Index i = 0; i < A::RowsAtCompileTime; ++i)
        {
            for (Eigen::Index j = 0; j < A::ColsAtCompileTime; ++j)
            {
                largest = magnitude(a(i, j)) > largest ? magnitude(a(i, j)) : largest;
            }
        }
        return largest;
    }

    /** \returns the largest magnitude of an entry of \f$ a - b \f$, or zero for empty matrices */
    template <typename A>
    [[nodiscard]] static constexpr typename A::Scalar
    largestDifference(A const & a, A const & b)
    {
        auto largest = typename A::Scalar(0);
        for (Eigen::Index i = 0; i < A::RowsAtCompileTime; ++i)
        {
            for (Eigen::Index j = 0; j < A::ColsAtCompileTime; ++j)
            {
                auto const difference = magnitude(a(i, j) - b(i, j));
                largest = difference > largest ? difference : largest;
            }
        }
        return largest;
    }

    /** \returns \a covariance, of which only the lower triangle is read, with its Cholesky factorization, column by
     * column as Eigen's LLT computes it, and the log-determinant from the factor's diagonal by seriesLog()
     */
    template <typename Matrix>
    [[nodiscard]] static constexpr FactorizedInnovation<Matrix>
    factorize(Matrix covariance)
    {
        using Scalar = typename Matrix::Scalar;
        auto lower = zeros<Matrix>(covariance.rows(), covariance.cols());
        auto logDeterminant = Scalar(0);
        for (Eigen::Index j = 0; j < Matrix::RowsAtCompileTime; ++j)
        {
            Scalar pivot = covariance(j, j);
            for (Eigen::Index k = 0; k < j; ++k)
            {
                pivot -= lower(j, k) * lower(j, k);
            }
            if (!(pivot > Scalar(0)))
            {
                return FactorizedInnovation<Matrix>{
                    std::move(covariance),
                    std::move(lower),
                    false,
                    std::numeric_limits<Scalar>::quiet_NaN()
                };
            }
            Scalar const root = newtonSqrt(pivot);
            lower(j, j) = root;
            logDeterminant += Scalar(2) * seriesLog(root);
            for (Eigen::Index i = j + 1; i < Matrix::RowsAtCompileTime; ++i)
            {
                Scalar entry = covariance(i, j);
                for (Eigen::Index k = 0; k < j; ++k)
                {
                    entry -= lower(i, k) * lower(j, k);
                }
                lower(i, j) = entry / root;
            }
        }
        return FactorizedInnovation<Matrix>{std::move(covariance), std::move(lower), true, logDeterminant};
    }

    /** \returns \f$ b S^{-1} \f$ for the factorization \a factorization of \f$ S \f$, which must be positive
     * definite: each row by a forward and a back substitution
     */
    template <typename B, typename Matrix>
    [[nodiscard]] static constexpr B
    divideByFactorized(B const & b, FactorizedInnovation<Matrix> const & factorization)
    {
        using Scalar = typename B::Scalar;
        Matrix const & lower = factorization.lower;
        constexpr Eigen::Index m = Matrix::RowsAtCompileTime;
        B result = b;
        for (Eigen::Index row = 0; row < B::RowsAtCompileTime; ++row)
        {
            for (Eigen::Index i = 0; i < m; ++i)
            {
                Scalar entry = result(row, i);
                for (Eigen::Index k = 0; k < i; ++k)
                {
                    entry -= lower(i, k) * result(row, k);
                }
                result(row, i) = entry / lower(i, i);
            }
            for (Eigen::Index i = m - 1; i >= 0; --i)
            {
                Scalar entry = result(row, i);
                for (Eigen::Index k = i + 1; k < m; ++k)
                {
                    entry -= lower(k, i) * result(row, k);
                }
                result(row, i) = entry / lower(i, i);
            }
        }
        return result;
    }
};

/** The steady-state recursion by doubling, by \a Operations, one of EigenSteadyStateOperations and
 * CoefficientSteadyStateOperations: \returns the \a Result, a SteadyState, of the Kalman filter with transition
 * \a f, process noise \a q, measurement matrix \a h, and measurement noise \a r, the noises given whole, found as
 * \a options says; or why there is none. steadyState() describes the recursion.
 */
template <typename Operations, typename Result, typename Jacobian>
[[nodiscard]] constexpr std::expected<Result, SteadyStateError>
steadyStateDoubling(
    typename Result::MatrixType const & f,
    typename Result::MatrixType const & q,
    Jacobian const & h,
    typename Result::InnovationMatrix const & r,
    SteadyStateOptions<typename Result::Scalar> const & options
)
{
    using Outcome = std::expected<Result, SteadyStateError>;
    using Matrix = typename Result::MatrixType;
    using Gain = typename Result::GainMatrix;
    using Innovation = typename Result::InnovationMatrix;

    auto const noiseFactorization = Operations::factorize(r);
    if (!noiseFactorization.positiveDefinite)
    {
        return Outcome{std::unexpected{SteadyStateError::NotPositiveDefinite}};
    }
    Gain const hTransposed = Operations::template transposed<Gain>(h);

    // The doubling of the Riccati equation P = A^T P (I + G P)^{-1} A + Q, with A = F^T and G = H^T R^{-1} H.
    Matrix a = Operations::template transposed<Matrix>(f);
    Matrix g = Operations::symmetrized(
        Operations::template multiply<Matrix>(Operations::divideByFactorized(hTransposed, noiseFactorization), h)
    );
    Matrix predicted = q;
    Eigen::Index doubling = 0;
    for (bool settled = false; !settled;)
    {
        if (doubling == options.maxDoublings)
        {
            return Outcome{std::unexpected{SteadyStateError::NotConverged}};
        }
        ++doubling;
        Matrix const w = Operations::identityPlus(Operations::template multiply<Matrix>(g, predicted));
        Matrix const solvedA = Operations::solve(w, a);
        Matrix const solvedG = Operations::solve(w, g);
        Matrix const aTransposed = Operations::template transposed<Matrix>(a);
        Matrix const next = Operations::symmetrized(
            Operations::add(
                predicted,
                Operations::template multiply<Matrix>(
                    Operations::template multiply<Matrix>(aTransposed, predicted),
                    solvedA
                )
            )
        );
        g = Operations::symmetrized(
            Operations::add(
                g,
                Operations::template multiply<Matrix>(Operations::template multiply<Matrix>(a, solvedG), aTransposed)
            )
        );
        a = Operations::template multiply<Matrix>(a, solvedA);
        if (!Operations::finite(next) || !Operations::finite(g) || !Operations::finite(a))
        {
            return Outcome{std::unexpected{SteadyStateError::NotConverged}};
        }
        settled = Operations::largestDifference(next, predicted) <= options.tolerance * Operations::largestEntry(next);
        predicted = next;
    }

    // The gain, the innovation covariance, and the update of the settled prediction, in the Joseph form.
    Gain const cross = Operations::template multiply<Gain>(predicted, hTransposed);
    Innovation const innovation =
        Operations::symmetrized(Operations::add(Operations::template multiply<Innovation>(h, cross), r));
    auto factorization = Operations::factorize(innovation);
    if (!factorization.positiveDefinite)
    {
        return Outcome{std::unexpected{SteadyStateError::NotPositiveDefinite}};
    }
    Gain const gain = Operations::divideByFactorized(cross, factorization);
    Matrix const kept = Operations::identityMinus(Operations::template multiply<Matrix>(gain, h));
    Matrix const keptPart = Operations::template multiply<Matrix>(
        Operations::template multiply<Matrix>(kept, predicted),
        Operations::template transposed<Matrix>(kept)
    );
    Matrix const noisePart = Operations::template multiply<Matrix>(
        Operations::template multiply<Gain>(gain, r),
        Operations::template transposed<Jacobian>(gain)
    );
    Matrix const updated = Operations::symmetrized(Operations::add(keptPart, noisePart));

    // Where the measurements leave the covariance unbounded, rounding can lose its growth after enough doublings,
    // so that the doubling stalls on a matrix that is no limit: one with a negative variance, or one that a cycle of
    // the filter moves.
    Matrix const cycled = Operations::symmetrized(
        Operations::add(
            Operations::template multiply<Matrix>(
                Operations::template multiply<Matrix>(f, updated),
                Operations::template transposed<Matrix>(f)
            ),
            q
        )
    );
    bool const limit =
        !(Operations::smallestDiagonal(predicted) < typename Result::Scalar(0))
        && Operations::largestDifference(cycled, predicted) <= options.tolerance * Operations::largestEntry(predicted);
    if (!limit)
    {
        return Outcome{std::unexpected{SteadyStateError::NotConverged}};
    }
    return Outcome{Result{gain, std::move(factorization), std::move(predicted), updated, doubling}};
}

/** Reached by steadyStateAtCompileTime() when the recursion has not settled within the doublings allowed. It is
 * declared and never defined, and is not \c constexpr, so the compiler stops the evaluation at the call with a
 * diagnostic that names it.
 */
void
steadyStateDidNotConverge();

/** Reached by steadyStateAtCompileTime() when the measurement noise, or an innovation covariance on the way, is not
 * positive definite, declared and never defined as steadyStateDidNotConverge() is.
 */
void
steadyStateNotPositiveDefinite();

/** The body of steadyState(): the steady state over \a space of \a step, a FixedStepModel in \a Scalar, observed
 * by \a sensor once per step, found as \a options says.
 */
template <typename Scalar, typename Space_, typename Step, typename Sensor>
[[nodiscard]] auto
steadyStateOf(
    Space_ const & space,
    Step const & step,
    Sensor const & sensor,
    SteadyStateOptions<Scalar> const & options
)
{
    static_assert(
        cachesTransition<Step>,
        "steadyState() takes a process model whose transition its step fixes: affine in everything it reads, "
        "returning its Jacobian, with no input of the call, predicted by Linearized"
    );
    static_assert(
        isLinearFunction<typename Sensor::FunctionType>,
        "steadyState() takes a linear measurement model, given its matrix as measurementModel(H, ...), whose "
        "Jacobian is the same at every state"
    );
    auto const observed = modelWith(std::cref(sensor));
    auto const resolved = resolveMeasurement(observed, space);
    using Resolved = std::remove_cvref_t<decltype(resolved)>;
    static_assert(
        Resolved::HasAdditiveNoise && !Resolved::MixtureNoise,
        "steadyState() takes additive Gaussian measurement noise of one component"
    );

    using Vector = typename Moments<Space_, Scalar>::VectorType;
    Vector const origin = Vector::Zero(valueDimension(space));
    auto const linearization = linearizeMeasurementAtPoint<Scalar>(space, origin, resolved, methods::linearized());
    using Linearization = std::remove_cvref_t<decltype(linearization)>;
    using MeasurementSpace = typename Linearization::MeasurementSpaceType;
    using Result = SteadyState<Space_, MeasurementSpace, Scalar>;
    using Matrix = typename Result::MatrixType;
    using Innovation = typename Result::InnovationMatrix;

    Matrix const f = step.transition();
    Matrix const q = step.noise().template selfadjointView<Eigen::Lower>();
    Innovation const r = linearization.noise;
    return steadyStateDoubling<EigenSteadyStateOperations, Result>(f, q, linearization.jacobian, r, options);
}

}  // namespace internal

/** \ingroup Models
 * \returns the steady state of the Kalman filter over \a space that predicts by \a model, a fixed-step process
 * model, and then updates by \a sensor, a linear measurement model, once per step: the limit of the filter's
 * covariance recursion, found by doubling that recursion until it settles as \a options says.
 *
 * With \f$ F \f$ and \f$ Q \f$ the model's transition and noise over its step, and \f$ H \f$ and \f$ R \f$ the
 * sensor's matrix and noise, each cycle of the Kalman filter is
 * \f[ S = H P^- H^T + R, \quad K = P^- H^T S^{-1}, \quad
 *     P^+ = (I - K H) P^- (I - K H)^T + K R K^T, \quad P^- \leftarrow F P^+ F^T + Q, \f]
 * which is the Riccati recursion \f$ P^- \leftarrow F P^- (I + C P^-)^{-1} F^T + Q \f$ with
 * \f$ C = H^T R^{-1} H \f$. Started from \f$ P^- = Q \f$, the prediction of a state known exactly, doubling
 * \f$ k \f$ computes the prediction at cycle \f$ 2^k \f$ directly: with \f$ A_0 = F^T \f$, \f$ G_0 = C \f$, and
 * \f$ P_0 = Q \f$,
 * \f[ W = I + G_k P_k, \quad A_{k+1} = A_k W^{-1} A_k, \quad G_{k+1} = G_k + A_k W^{-1} G_k A_k^T, \quad
 *     P_{k+1} = P_k + A_k^T P_k W^{-1} A_k, \f]
 * so a recursion that would take \f$ n \f$ cycles takes about \f$ \log_2 n \f$ doublings, and converges
 * quadratically. The recursion has settled when \f$ P^- \f$ changes by no more than the tolerance from one doubling
 * to the next; the gain and the innovation covariance are those of that \f$ P^- \f$, and the result's \f$ P^+ \f$ is
 * its update in the Joseph form. A limit satisfies the
 * [discrete algebraic Riccati equation](https://en.wikipedia.org/wiki/Algebraic_Riccati_equation), and the result
 * is checked to be one: its variances are not negative, and one cycle of the filter from it returns it within the
 * tolerance. Where the measurements leave the covariance unbounded, rounding can lose its growth after enough
 * doublings, so that the doubling stalls on a matrix that is not a limit; the check refuses it.
 *
 * The measurement noise must be positive definite, since \f$ C \f$ is formed from its inverse; a sensor with no
 * noise on some coordinate gives SteadyStateError::NotPositiveDefinite.
 *
 * The model must fix its transition: a fixed-step model, from fixedStep() or a FixedStepModel over \a space, that
 * is affine in everything it reads and returns its Jacobian, as the built-in models and a model given its matrix
 * are (see FixedStepModel::CachesTransition). The sensor must be a model given its matrix, with additive
 * %Gaussian noise of one component. Both are checked at compile time. Several sensors observed in the same cycle
 * are one model, by compose().
 *
 * The start decides two cases. A block that no process noise reaches, such as a Constant one, starts with no
 * variance and keeps none, so its rows of the gain are zero: the limit of a Kalman filter on it from any prior,
 * whose variance falls as one over the number of updates, and a filter that no longer corrects the block. And
 * where the measurements do not bound the covariance, as a velocity measurement leaves a position's growing
 * without limit, the recursion does not settle and the result is SteadyStateError::NotConverged, as it is where it
 * settles more slowly than the doublings allowed or grows past the scalar's range.
 *
 * Each cycle is the covariance recursion of \ref Kalman1960 "Kalman (1960)" with constant matrices. The doubling is
 * the structure-preserving doubling algorithm of \ref Chu2004 "Chu, Fan, Lin, and Wang (2004)", as given in
 * \ref Guo2020 "Guo, Chu, Liang, and Lin (2020)", §2, eq. (4), for the Riccati equation
 * \f$ X = A^T X (I + G X)^{-1} A + H \f$, here with \f$ A = F^T \f$, \f$ G = C \f$, and \f$ H = Q \f$. It needs no
 * inverse of \f$ F \f$, as the eigenvectors of the symplectic matrix of the same recursion would.
 *
 * \returns the steady state; SteadyStateError::NotConverged if the recursion has not settled in
 *          <tt>options.maxDoublings</tt> doublings or has grown past the scalar's range; or
 *          SteadyStateError::NotPositiveDefinite if the measurement noise, or an innovation covariance on the way,
 *          is not positive definite
 *
 * \sa SteadyState, FixedGainFilter, alphaBeta()
 */
template <Space Space_, RealScalar Scalar = double, typename Model, MeasurementModel Sensor>
[[nodiscard]] auto
steadyState(
    Space_ const & space,
    Model const & model,
    Sensor const & sensor,
    SteadyStateOptions<Scalar> const & options = {}
)
{
    static_assert(
        isFixedStep<Model> || isUnboundStep<Model>,
        "steadyState() takes a process model over one fixed step, fixedStep(model, dt): a steady state belongs to a "
        "step that never changes"
    );
    if constexpr (isFixedStep<Model> || isUnboundStep<Model>)
    {
        return internal::steadyStateOf<Scalar>(space, internal::steadyStateStep<Scalar>(space, model), sensor, options);
    }
}

/** \ingroup Models
 * \returns steadyState(space, model, sensor, options) over the fixed-size space \a Space_, named as a template
 * argument, with the scalar after it for one other than \c double:
 *
 * \code
 * auto const motion = fixedStep(ConstantVelocity<Position, Velocity>{q}, dt);
 * auto const radar = measurementModel(Eigen::Matrix2d::Identity(), reads(path<Position>), additiveNoise(R));
 * auto const steady = steadyState<State>(motion, radar);
 * if (steady)
 * {
 *     auto filter = FixedGainFilter{motion, State{}, mean};
 *     filter.predict();
 *     auto const updated = filter.update(observe(std::cref(steady->gain()), radar, z));
 * }
 * \endcode
 */
template <FixedSizeSpace Space_, RealScalar Scalar = double, typename Model, MeasurementModel Sensor>
    requires Space<Space_> && std::default_initializable<Space_>
[[nodiscard]] auto
steadyState(Model const & model, Sensor const & sensor, SteadyStateOptions<Scalar> const & options = {})
{
    return steadyState<Space_, Scalar>(Space_{}, model, sensor, options);
}

/** \ingroup Models
 * \returns the steady state that steadyState() finds, computed by the compiler: of the Kalman filter over the
 * fixed-size space \a StateSpace with transition \a transition and process noise \a processNoise over its step,
 * observed once per step in \a MeasurementSpace through the matrix \a measurementMatrix with noise
 * \a measurementNoise, the two noises symmetric and given whole, found as \a options says.
 *
 * A function the compiler evaluates at every call, so the gain is a constant and no code of the recursion is in
 * the program: what an embedded target wants of a gain that it never changes.
 *
 * \code
 * constexpr Eigen::Matrix4d F{{1.0, 0.0, dt, 0.0}, {0.0, 1.0, 0.0, dt}, {0.0, 0.0, 1.0, 0.0}, {0.0, 0.0, 0.0, 1.0}};
 * constexpr Eigen::Matrix<double, 2, 4> H{{1.0, 0.0, 0.0, 0.0}, {0.0, 1.0, 0.0, 0.0}};
 * // ... Q and R likewise
 * constexpr auto steady = steadyStateAtCompileTime<State, Linear<2>>(F, Q, H, R);
 * auto const updated = filter.update(observe(std::cref(steady.gain()), radar, z));
 * \endcode
 *
 * It takes the four matrices, not the models: Eigen's expressions are not \c constexpr, so neither are the
 * models' functions, and a matrix that is a constant is given by its coefficients, as above, not by an expression
 * such as <tt>Eigen::Matrix4d::Identity()</tt>. The two spaces are named, since the library does not infer a
 * space from a size; a measurement model given its matrix without outputSpace() measures in
 * <tt>Linear<m></tt>, and the result has the type steadyState() returns for it. The recursion is steadyState()'s,
 * run on the coefficients, with the square root and the logarithm of the factorization by newtonSqrt() and
 * seriesLog(), so the two agree to rounding.
 *
 * Where steadyState() returns an error, this fails to compile. A recursion that does not settle in
 * <tt>options.maxDoublings</tt> doublings stops at internal::steadyStateDidNotConverge(), and a measurement noise
 * or an innovation covariance that is not positive definite at internal::steadyStateNotPositiveDefinite(), and the
 * compiler's diagnostic names the function. A covariance that grows past the scalar's range stops the evaluation
 * where it overflows, which the compiler's diagnostic names instead. The compiler also limits the work of one
 * evaluation: the doubling on a state of two coordinates fits every compiler's default, and on a state of four it
 * takes about 1.5 million of Clang's steps, more than its default allows, so such a program compiles with
 * <tt>-fconstexpr-steps=10000000</tt> under Clang; MSVC's and GCC's defaults are enough.
 *
 * \tparam StateSpace        the state's space, of fixed size
 * \tparam MeasurementSpace  the measurement space, of fixed size
 * \tparam Scalar            the scalar type, a floating-point type
 *
 * \sa steadyState(), SteadyState, FixedGainFilter
 */
template <FixedSizeSpace StateSpace, FixedSizeSpace MeasurementSpace, std::floating_point Scalar = double>
    requires Space<StateSpace> && Space<MeasurementSpace>
[[nodiscard]] consteval SteadyState<StateSpace, MeasurementSpace, Scalar>
steadyStateAtCompileTime(
    DifferenceMatrix<StateSpace, StateSpace, Scalar> const & transition,
    DifferenceMatrix<StateSpace, StateSpace, Scalar> const & processNoise,
    DifferenceMatrix<MeasurementSpace, StateSpace, Scalar> const & measurementMatrix,
    DifferenceMatrix<MeasurementSpace, MeasurementSpace, Scalar> const & measurementNoise,
    SteadyStateOptions<Scalar> const & options = {}
)
{
    using Result = SteadyState<StateSpace, MeasurementSpace, Scalar>;
    auto const outcome = internal::steadyStateDoubling<internal::CoefficientSteadyStateOperations, Result>(
        transition,
        processNoise,
        measurementMatrix,
        measurementNoise,
        options
    );
    if (!outcome)
    {
        if (outcome.error() == SteadyStateError::NotConverged)
        {
            internal::steadyStateDidNotConverge();
        }
        else
        {
            internal::steadyStateNotPositiveDefinite();
        }
    }
    return *outcome;
}

}  // namespace Emrys
