#pragma once

/** \file
 * steadyState(): the gain and covariances a Kalman filter converges to on a time-invariant linear model observed
 * once per step, as a SteadyState, whose gain() and innovationCholesky() a FixedGainFilter's update applies (#18).
 * It is found in closed form for a RandomWalk or a ConstantVelocity block measured directly, and by the
 * structure-preserving doubling algorithm otherwise. Read AlphaBeta.h next, the gains of the alpha-beta filters.
 */

#include <concepts>
#include <expected>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include <EmrysFilter/Core/Cholesky.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Time.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/MeasurementReads.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/ResolvedReads.h>
#include <EmrysFilter/Spaces/Indexing.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

/** \ingroup Models
 * Reasons steadyState() can fail to give a steady state.
 */
enum class SteadyStateError
{
    NotConverged,         ///< the covariance had not settled within the doublings allowed, or grew without bound
    NotPositiveDefinite,  ///< the measurement noise, or an innovation covariance, was not positive definite
    Unstable,             ///< the filter with the gain found lets its error grow: some mode is not corrected
};

/** \ingroup Models
 * \brief When steadyState() stops doubling.
 *
 * \tparam Scalar_  the scalar of the steady state
 */
template <RealScalar Scalar_ = double>
struct SteadyStateOptions
{
    /** The largest change of an entry of the propagated covariance from one doubling to the next, relative to its
     * largest entry, at which the recursion has settled; the largest change one cycle of the filter may make to the
     * result; and the margin by which the error's modes may reach the unit circle and still count as stable.
     */
    Scalar_ tolerance = Scalar_(1024) * std::numeric_limits<Scalar_>::epsilon();

    /** The doublings after which steadyState() gives up with SteadyStateError::NotConverged. Doubling \f$ k \f$
     * reaches cycle \f$ 2^k \f$ of the Kalman filter's recursion, so the default, 40, covers more than \f$ 10^{12} \f$
     * cycles. The check of the result's stability squares as many times, covering as many cycles.
     */
    Eigen::Index maxDoublings = 40;
};

/** \ingroup Models
 * \brief The steady state of a Kalman filter on a time-invariant linear model observed once per step: its gain and
 * the covariances that go with it, as steadyState() returns it.
 *
 * In the steady state every cycle is the same: the covariance before each update is propagatedCovariance(), the
 * update's innovation has innovationCovariance(), the gain is gain(), and the covariance after the update is
 * updatedCovariance(), which the propagation carries back to propagatedCovariance(). A FixedGainFilter applies the
 * gain, with the factorization innovationCholesky() of the innovation covariance for its NIS:
 *
 * \code
 * filter.update(observe(std::cref(steady->gain()), std::cref(steady->innovationCholesky()), radar, z));
 * \endcode
 *
 * \tparam StateSpace        the state's space
 * \tparam MeasurementSpace  the measurement space
 * \tparam Scalar_           the scalar type
 *
 * \sa steadyState(), observe(), FixedGainFilter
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

    /// the factorization of \f$ S \f$, as observe() takes it
    using InnovationCholesky = CholeskyFactorization<InnovationMatrix>;

    /** The steady state with gain \a gain, innovation covariance \a innovation and its factorization \a cholesky,
     * which must be positive definite, and covariances \a propagatedCovariance before and \a updatedCovariance after
     * each update, reached in \a doublings doublings.
     */
    SteadyState(
        GainMatrix gain,
        InnovationMatrix innovation,
        InnovationCholesky cholesky,
        MatrixType propagatedCovariance,
        MatrixType updatedCovariance,
        Eigen::Index doublings
    )
        : m_gain{std::move(gain)}
        , m_innovation{std::move(innovation)}
        , m_cholesky{std::move(cholesky)}
        , m_propagated{std::move(propagatedCovariance)}
        , m_updated{std::move(updatedCovariance)}
        , m_doublings{doublings}
    {
        EMRYS_FILTER_ASSERT(
            m_cholesky.isPositiveDefinite() && "a steady state's innovation covariance is positive definite"
        );
    }

    /** \returns the gain \f$ K = P^- H^T S^{-1} \f$, which observe() takes by copy or by <tt>std::cref()</tt> */
    [[nodiscard]] GainMatrix const &
    gain() const
    {
        return m_gain;
    }

    /** \returns the innovation covariance \f$ S = H P^- H^T + R \f$, symmetric */
    [[nodiscard]] InnovationMatrix const &
    innovationCovariance() const
    {
        return m_innovation;
    }

    /** \returns the factorization of innovationCovariance(), positive definite, which observe() takes by copy or by
     * <tt>std::cref()</tt> for the update's NIS
     */
    [[nodiscard]] InnovationCholesky const &
    innovationCholesky() const
    {
        return m_cholesky;
    }

    /** \returns the state's covariance before each update, \f$ P^- \f$, symmetric */
    [[nodiscard]] MatrixType const &
    propagatedCovariance() const
    {
        return m_propagated;
    }

    /** \returns the state's covariance after each update, \f$ P^+ \f$, symmetric */
    [[nodiscard]] MatrixType const &
    updatedCovariance() const
    {
        return m_updated;
    }

    /** \returns the doublings the recursion took to settle: \f$ P^- \f$ is the Kalman filter's propagated
     * covariance at cycle \f$ 2^k \f$ for \f$ k \f$ doublings; 0 where a closed form gave the steady state
     */
    [[nodiscard]] Eigen::Index
    doublings() const
    {
        return m_doublings;
    }

private:

    GainMatrix m_gain;              ///< \f$ K \f$
    InnovationMatrix m_innovation;  ///< \f$ S \f$
    InnovationCholesky m_cholesky;  ///< the factorization of \f$ S \f$
    MatrixType m_propagated;        ///< \f$ P^- \f$
    MatrixType m_updated;           ///< \f$ P^+ \f$
    Eigen::Index m_doublings;       ///< the doublings taken
};

namespace internal
{

/** \returns the largest magnitude of an entry of \a a, 0 for an empty matrix */
template <typename Matrix>
[[nodiscard]] typename Matrix::Scalar
largestEntry(Matrix const & a)
{
    return a.size() == 0 ? typename Matrix::Scalar(0) : a.cwiseAbs().maxCoeff();
}

/** \returns \f$ b S^{-1} \f$ for the factorization \a cholesky of \f$ S \f$, which must be positive definite */
template <typename B, typename Matrix>
[[nodiscard]] B
divideByFactorized(B const & b, CholeskyFactorization<Matrix> const & cholesky)
{
    return cholesky.template transposedSolve<B>(b.transpose());
}

/** The steady-state recursion by doubling: \returns the \a Result, a SteadyState, of the Kalman filter with
 * transition \a f, process noise \a q, measurement matrix \a h, and measurement noise \a r, the noises given whole,
 * found as \a options says; or why there is none. steadyState() describes the recursion.
 */
template <typename Result, typename Jacobian>
[[nodiscard]] std::expected<Result, SteadyStateError>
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
    using Cholesky = typename Result::InnovationCholesky;

    Cholesky const noise{r};
    if (!noise.isPositiveDefinite())
    {
        return Outcome{std::unexpected{SteadyStateError::NotPositiveDefinite}};
    }
    Gain const hTransposed = h.transpose();

    // The doubling of the Riccati equation P = A^T P (I + G P)^{-1} A + Q, with A = F^T and G = H^T R^{-1} H.
    Matrix a = f.transpose();
    Matrix g = divideByFactorized(hTransposed, noise) * h;
    symmetrize(g);
    Matrix propagated = q;
    Eigen::Index doubling = 0;
    for (bool settled = false; !settled;)
    {
        if (doubling == options.maxDoublings)
        {
            return Outcome{std::unexpected{SteadyStateError::NotConverged}};
        }
        ++doubling;
        Matrix const w = Matrix::Identity(a.rows(), a.cols()) + g * propagated;
        Eigen::PartialPivLU<Matrix> const lu{w};
        Matrix const solvedA = lu.solve(a);
        Matrix const solvedG = lu.solve(g);
        Matrix next = propagated + a.transpose() * propagated * solvedA;
        symmetrize(next);
        g += a * solvedG * a.transpose();
        symmetrize(g);
        a = a * solvedA;
        if (!allFinite(next) || !allFinite(g) || !allFinite(a))
        {
            return Outcome{std::unexpected{SteadyStateError::NotConverged}};
        }
        settled = largestEntry(Matrix{next - propagated}) <= options.tolerance * largestEntry(next);
        propagated = next;
    }

    // The gain, the innovation covariance, and the update of the settled propagated covariance, in the Joseph form.
    Gain const cross = propagated * hTransposed;
    Innovation innovation = h * cross + r;
    symmetrize(innovation);
    Cholesky cholesky{innovation};
    if (!cholesky.isPositiveDefinite())
    {
        return Outcome{std::unexpected{SteadyStateError::NotPositiveDefinite}};
    }
    Gain const gain = divideByFactorized(cross, cholesky);
    Matrix const kept = Matrix::Identity(propagated.rows(), propagated.cols()) - gain * h;
    Matrix updated = kept * propagated * kept.transpose() + gain * r * gain.transpose();
    symmetrize(updated);

    // Where the measurements leave the covariance unbounded, rounding can lose its growth after enough doublings,
    // so that the doubling stalls on a matrix that is no limit: one with a negative variance, or one that a cycle of
    // the filter moves.
    Matrix cycled = f * updated * f.transpose() + q;
    symmetrize(cycled);
    bool const negative = propagated.size() != 0 && propagated.diagonal().minCoeff() < typename Result::Scalar(0);
    if (negative || largestEntry(Matrix{cycled - propagated}) > options.tolerance * largestEntry(propagated))
    {
        return Outcome{std::unexpected{SteadyStateError::NotConverged}};
    }
    return Outcome{
        Result{gain, std::move(innovation), std::move(cholesky), std::move(propagated), std::move(updated), doubling}
    };
}

/** \returns whether the error of the filter that propagates by \a f and corrects by \a gain through \a h stays
 * bounded: whether \f$ C = F (I - K H) / (1 + \epsilon) \f$, for the tolerance \f$ \epsilon \f$ of \a options,
 * decays under repeated squaring. Squaring \f$ k \f$ times gives \f$ C^{2^k} \f$, the error's propagation over
 * \f$ 2^k \f$ cycles; it is stable once its largest entry falls below \f$ 2^{-20} \f$ of \f$ C \f$'s, unstable once
 * it rises above \f$ 2^{20} \f$ times it or leaves the finite numbers, and stable if neither happens within
 * <tt>options.maxDoublings</tt> squarings. A mode within \f$ \epsilon \f$ of the unit circle, as a Constant block's
 * is, is stable; one that grows linearly, as a velocity no measurement corrects moves its position, is not. It
 * needs only products, so that a compile-time steady state can make the same check (issue #58).
 */
template <typename Matrix, typename Gain, typename Jacobian, typename Scalar>
[[nodiscard]] bool
stableUpdate(Matrix const & f, Gain const & gain, Jacobian const & h, SteadyStateOptions<Scalar> const & options)
{
    Matrix c = f * (Matrix::Identity(f.rows(), f.cols()) - gain * h) / (Scalar(1) + options.tolerance);
    Scalar const start = largestEntry(c);
    if (start == Scalar(0))
    {
        return true;
    }
    Scalar const bound = Scalar(1) / Scalar(1 << 20);
    for (Eigen::Index squaring = 0; squaring < options.maxDoublings; ++squaring)
    {
        c = Matrix{c * c};
        if (!allFinite(c))
        {
            return false;
        }
        Scalar const largest = largestEntry(c);
        if (largest <= bound * start)
        {
            return true;
        }
        if (largest * bound > start)
        {
            return false;
        }
    }
    return true;
}

/** \returns the generalized eigenvalues and eigenvectors \f$ X \f$ of \f$ Q x = \lambda R x \f$, scaled so that
 * \f$ X^T R X = I \f$ and \f$ X^T Q X = \mathrm{diag}(\lambda) \f$, with the eigenvalues within rounding of 0 set to
 * 0, so that a coordinate no process noise reaches gets no gain, as the doubling gives it none; or
 * SteadyStateError::NotPositiveDefinite where \a r is not positive definite or \a q has an eigenvalue below 0 beyond
 * rounding
 */
template <typename Matrix>
[[nodiscard]] auto
jointlyDiagonalized(Matrix const & q, Matrix const & r)
{
    using Scalar = typename Matrix::Scalar;
    using Vector = Eigen::Vector<Scalar, Matrix::RowsAtCompileTime>;

    struct Diagonalized
    {
        Vector values;   ///< \f$ \lambda \f$, none below 0
        Matrix vectors;  ///< \f$ X \f$
    };

    using Outcome = std::expected<Diagonalized, SteadyStateError>;
    if (!CholeskyFactorization<Matrix>{r}.isPositiveDefinite())
    {
        return Outcome{std::unexpected{SteadyStateError::NotPositiveDefinite}};
    }
    auto const decomposition = Eigen::GeneralizedSelfAdjointEigenSolver<Matrix>{q, r};
    if (decomposition.info() != Eigen::Success)
    {
        return Outcome{std::unexpected{SteadyStateError::NotPositiveDefinite}};
    }
    Vector values = decomposition.eigenvalues();
    Scalar const rounding = Scalar(1024) * std::numeric_limits<Scalar>::epsilon() * values.cwiseAbs().maxCoeff();
    if (values.minCoeff() < -rounding)
    {
        return Outcome{std::unexpected{SteadyStateError::NotPositiveDefinite}};
    }
    values = (values.array() > rounding).select(values, Scalar(0));
    return Outcome{Diagonalized{std::move(values), decomposition.eigenvectors()}};
}

/** \returns the coefficients of the steady-state Kalman filter of a position and a velocity, transition
 * \f$ F = \begin{pmatrix} 1 & T \\ 0 & 1 \end{pmatrix} \f$, observed in position with variance \f$ r \f$, for the
 * process noise \f$ Q \f$ given by \a index \f$ L = \sqrt{q_{22}} \, T / \sqrt{r} \f$ and \a shape
 * \f$ c = (q_{11} - q_{12} T) / (q_{22} T^2) \f$, which is at least \f$ -1/4 \f$ for a positive semidefinite
 * \f$ Q \f$: the pair \f$ (\alpha, \beta) \f$. alphaBetaCoefficients() describes the solution.
 */
template <typename Scalar>
[[nodiscard]] std::pair<Scalar, Scalar>
alphaBetaOfIndex(Scalar index, Scalar shape)
{
    Scalar const discriminant = (Scalar(1) + Scalar(4) * shape) * index * index + Scalar(16);
    Scalar const sum =
        (index + Eigen::numext::sqrt(Scalar(discriminant > Scalar(0) ? discriminant : Scalar(0)))) / Scalar(2);
    Scalar const spread = sum * sum - Scalar(4);
    // u is the root of u + 1 / u = sum below 1, written without the cancellation of (sum - sqrt(spread)) / 2.
    Scalar const u = Scalar(2) / (sum + Eigen::numext::sqrt(Scalar(spread > Scalar(0) ? spread : Scalar(0))));
    return {Scalar(1) - u * u, index * u};
}

/** Whether a size \a Size fixed at compile time, or Eigen::Dynamic, can be \a Wanted at run time. */
template <int Size, int Wanted>
inline constexpr bool fitsSize = Size == Eigen::Dynamic || Size == Wanted;

/** Whether the process model \a Model is a RandomWalk, which steadyState() solves in closed form. */
template <typename Model>
inline constexpr bool isRandomWalkModel = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Path, typename Scalar>
inline constexpr bool isRandomWalkModel<RandomWalk<Path, Scalar>> = true;

/// \endcond

/** Whether the process model \a Model is a ConstantVelocity, which steadyState() solves in closed form. */
template <typename Model>
inline constexpr bool isConstantVelocityModel = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Scalar, typename Position, typename Velocity>
inline constexpr bool isConstantVelocityModel<Kinematic<Scalar, Position, Velocity>> = true;

/// \endcond

/** \returns \f$ M \, \mathrm{diag}(d) \, N^T \f$ */
template <typename Matrix, typename Vector>
[[nodiscard]] Matrix
scaledProduct(Matrix const & m, Vector const & d, Matrix const & n)
{
    return m * d.asDiagonal() * n.transpose();
}

/** The closed form of a RandomWalk over the whole state, measured directly: \returns the \a Result for the
 * random walk \a walk over the step \a dt with the measurement matrix \a h and noise \a r, or no value where \a h is
 * not the identity, and the doubling is left to find it. steadyState() describes the solution.
 */
template <typename Result, typename Walk, typename Jacobian>
[[nodiscard]] std::optional<std::expected<Result, SteadyStateError>>
randomWalkSteadyState(
    Walk const & walk,
    typename Result::Scalar dt,
    Jacobian const & h,
    typename Result::InnovationMatrix const & r
)
{
    using Scalar = typename Result::Scalar;
    using Outcome = std::expected<Result, SteadyStateError>;
    constexpr int dimension = Walk::Dimension;
    using Block = Eigen::Matrix<Scalar, dimension, dimension>;
    using Vector = Eigen::Vector<Scalar, dimension>;
    if (h.rows() != dimension || h.cols() != dimension || !(Block{h} == Block::Identity()))
    {
        return std::nullopt;
    }
    Block const noise = r;
    auto const diagonalized = jointlyDiagonalized(Block{dt * walk.spectralDensity().template cast<Scalar>()}, noise);
    if (!diagonalized)
    {
        return Outcome{std::unexpected{diagonalized.error()}};
    }
    // Each decoupled coordinate has process variance lambda and measurement variance 1, whose propagated variance p
    // solves p^2 = lambda (p + 1).
    Vector const & lambda = diagonalized->values;
    Vector const propagated = (lambda + (lambda.cwiseProduct(lambda) + Scalar(4) * lambda).cwiseSqrt()) / Scalar(2);
    Vector const innovation = propagated.array() + Scalar(1);
    Vector const updated = propagated.cwiseQuotient(innovation);
    Block const & x = diagonalized->vectors;
    Block const back = noise * x;
    typename Result::InnovationMatrix innovationMatrix = scaledProduct(back, innovation, back);
    symmetrize(innovationMatrix);
    typename Result::InnovationCholesky cholesky{innovationMatrix};
    if (!cholesky.isPositiveDefinite())
    {
        return Outcome{std::unexpected{SteadyStateError::NotPositiveDefinite}};
    }
    typename Result::MatrixType propagatedMatrix = scaledProduct(back, propagated, back);
    typename Result::MatrixType updatedMatrix = scaledProduct(back, updated, back);
    symmetrize(propagatedMatrix);
    symmetrize(updatedMatrix);
    return Outcome{Result{
        typename Result::GainMatrix{scaledProduct(back, updated, x)},
        std::move(innovationMatrix),
        std::move(cholesky),
        std::move(propagatedMatrix),
        std::move(updatedMatrix),
        0
    }};
}

/** The closed form of a ConstantVelocity over the whole state with its position measured directly: \returns the
 * \a Result over \a space for the block \a block over the step \a dt with the measurement matrix \a h and noise
 * \a r, or no value where \a h is not the identity on the position and zero on the velocity, and the doubling is left
 * to find it. steadyState() describes the solution.
 */
template <
    typename Result,
    typename Space_,
    typename BlockScalar,
    typename Position,
    typename Velocity,
    typename Jacobian>
[[nodiscard]] std::optional<std::expected<Result, SteadyStateError>>
constantVelocitySteadyState(
    Space_ const & space,
    Kinematic<BlockScalar, Position, Velocity> const & block,
    typename Result::Scalar dt,
    Jacobian const & h,
    typename Result::InnovationMatrix const & r
)
{
    using Scalar = typename Result::Scalar;
    using Outcome = std::expected<Result, SteadyStateError>;
    constexpr int dimension = Kinematic<BlockScalar, Position, Velocity>::Dimension;
    using Block = Eigen::Matrix<Scalar, dimension, dimension>;
    using Vector = Eigen::Vector<Scalar, dimension>;
    using Gain = typename Result::GainMatrix;
    using Matrix = typename Result::MatrixType;
    if (differenceDimension(space) != 2 * dimension || h.rows() != dimension)
    {
        return std::nullopt;
    }
    using Transposed = Eigen::Matrix<Scalar, Jacobian::ColsAtCompileTime, Jacobian::RowsAtCompileTime>;
    Transposed const columns = h.transpose();
    if (!(Block{diffBlock<Position>(space, columns)} == Block::Identity())
        || !(Block{diffBlock<Velocity>(space, columns)} == Block::Zero()))
    {
        return std::nullopt;
    }
    Block const noise = r;
    auto const diagonalized = jointlyDiagonalized(Block{block.spectralDensity().template cast<Scalar>()}, noise);
    if (!diagonalized)
    {
        return Outcome{std::unexpected{diagonalized.error()}};
    }

    // Each decoupled coordinate is an alpha-beta filter with measurement variance 1 and the process noise
    // lambda (T^3/3, T^2/2; T^2/2, T). Its gain (alpha, beta / T) and innovation variance s = 1 / (1 - alpha) give
    // the propagated covariance's position row, (s - 1, s beta / T); the propagation's velocity entry follows from the
    // update's, P+_vv = (alpha (beta / T) s - q_pv) / T, which the propagation's position-velocity entry fixes.
    auto alpha = Vector{};
    auto velocityGain = Vector{};
    auto innovation = Vector{};
    auto propagatedPosition = Vector{};
    auto propagatedCross = Vector{};
    auto propagatedVelocity = Vector{};
    auto updatedCross = Vector{};
    auto updatedVelocity = Vector{};
    for (int i = 0; i < dimension; ++i)
    {
        Scalar const lambda = diagonalized->values(i);
        auto const [a, b] =
            alphaBetaOfIndex(Eigen::numext::sqrt(Scalar(lambda * dt * dt * dt)), Scalar(-1) / Scalar(6));
        Scalar const kv = b / dt;
        Scalar const s = Scalar(1) / (Scalar(1) - a);
        alpha(i) = a;
        velocityGain(i) = kv;
        innovation(i) = s;
        propagatedPosition(i) = s - Scalar(1);
        propagatedCross(i) = kv * s;
        updatedCross(i) = kv * s - a * kv * s;
        updatedVelocity(i) = (a * kv * s - lambda * dt * dt / Scalar(2)) / dt;
        propagatedVelocity(i) = updatedVelocity(i) + lambda * dt;
    }

    Block const & x = diagonalized->vectors;
    Block const back = noise * x;
    typename Result::InnovationMatrix innovationMatrix = scaledProduct(back, innovation, back);
    symmetrize(innovationMatrix);
    typename Result::InnovationCholesky cholesky{innovationMatrix};
    if (!cholesky.isPositiveDefinite())
    {
        return Outcome{std::unexpected{SteadyStateError::NotPositiveDefinite}};
    }
    Gain gain = Gain::Zero(2 * dimension, dimension);
    diffBlock<Position>(space, gain) = scaledProduct(back, alpha, x);
    diffBlock<Velocity>(space, gain) = scaledProduct(back, velocityGain, x);
    auto const covariance = [&](Vector const & position, Vector const & cross, Vector const & velocity) {
        Matrix result = Matrix::Zero(2 * dimension, 2 * dimension);
        diffBlock<Position, Position>(space, result) = scaledProduct(back, position, back);
        diffBlock<Velocity, Position>(space, result) = scaledProduct(back, cross, back);
        diffBlock<Position, Velocity>(space, result) = scaledProduct(back, cross, back);
        diffBlock<Velocity, Velocity>(space, result) = scaledProduct(back, velocity, back);
        symmetrize(result);
        return result;
    };
    return Outcome{Result{
        std::move(gain),
        std::move(innovationMatrix),
        std::move(cholesky),
        covariance(propagatedPosition, propagatedCross, propagatedVelocity),
        covariance(alpha, updatedCross, updatedVelocity),
        0
    }};
}

/** The body of steadyState(): the steady state over \a space of \a step, a fixed step, with the call's inputs
 * \a inputs, observed by \a sensor once per step, found as \a options says.
 */
template <typename Scalar, typename Space_, typename Step, typename Sensor, typename... Inputs>
[[nodiscard]] auto
steadyStateOf(
    SteadyStateOptions<Scalar> const & options,
    Space_ const & space,
    Step const & step,
    Sensor const & sensor,
    Inputs const &... inputs
)
{
    auto const & model = step.model();
    using Model = std::remove_cvref_t<decltype(model)>;
    static_assert(
        std::is_same_v<typename Step::MethodType, methods::Linearized> && affineInEverything<Model>(),
        "steadyState() takes a process model that is affine in everything it reads, propagated by Linearized, as the "
        "built-in models are"
    );
    static_assert(
        isLinearFunction<typename Sensor::FunctionType>,
        "steadyState() takes a linear measurement model, affine() alone, as measurementModel(affine(H), noise), "
        "whose Jacobian is the same at every state"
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
    using Outcome = std::expected<Result, SteadyStateError>;
    using Matrix = typename Result::MatrixType;
    using Innovation = typename Result::InnovationMatrix;
    auto const & h = linearization.jacobian;
    using Jacobian = std::remove_cvref_t<decltype(h)>;
    Innovation const r = linearization.noise;

    // F is the cross-covariance of a step from an identity covariance, and Q with the inputs' G Sigma G^T the
    // covariance of a step from none: both exact for a model affine in what it reads.
    Scalar const dt = toScalarTime<Scalar>(step.timeStep());
    Eigen::Index const n = differenceDimension(space);
    using Prior = GaussianParams<Space_, Scalar>;
    Matrix const f =
        Emrys::propagateJoint(Prior{space, origin, Matrix::Identity(n, n)}, step, inputs...).cross.transpose();
    auto const still = Emrys::propagate(Prior{space, origin, Matrix::Zero(n, n)}, step, inputs...);
    Matrix const q = still.covarianceLower().template selfadjointView<Eigen::Lower>();

    Outcome outcome = [&]() -> Outcome {
        if constexpr (sizeof...(Inputs) == 0 && isRandomWalkModel<Model>)
        {
            constexpr int d = Model::Dimension;
            if constexpr (fitsSize<Matrix::RowsAtCompileTime, d> && fitsSize<Innovation::RowsAtCompileTime, d>
                          && fitsSize<Jacobian::RowsAtCompileTime, d> && fitsSize<Jacobian::ColsAtCompileTime, d>)
            {
                if (differenceDimension(space) == d)
                {
                    if (auto closed = randomWalkSteadyState<Result>(model, dt, h, r))
                    {
                        return *std::move(closed);
                    }
                }
            }
        }
        else if constexpr (sizeof...(Inputs) == 0 && isConstantVelocityModel<Model>)
        {
            constexpr int d = Model::Dimension;
            if constexpr (fitsSize<Matrix::RowsAtCompileTime, 2 * d> && fitsSize<Innovation::RowsAtCompileTime, d>
                          && fitsSize<Jacobian::RowsAtCompileTime, d>)
            {
                if (auto closed = constantVelocitySteadyState<Result>(space, model, dt, h, r))
                {
                    return *std::move(closed);
                }
            }
        }
        return steadyStateDoubling<Result>(f, q, h, r, options);
    }();
    if (outcome && !stableUpdate(f, outcome->gain(), h, options))
    {
        return Outcome{std::unexpected{SteadyStateError::Unstable}};
    }
    return outcome;
}

/** Whether \a T is a SteadyStateOptions. */
template <typename T>
inline constexpr bool isSteadyStateOptions = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Scalar>
inline constexpr bool isSteadyStateOptions<SteadyStateOptions<Scalar>> = true;

/// \endcond

/** The check of steadyState()'s model, before any other error: a fixed step. */
template <typename Model>
consteval bool
checkSteadyStateModel()
{
    static_assert(
        isFixedStep<Model> || isUnboundStep<Model>,
        "steadyState() takes a process model over one fixed step, fixedStep(model, dt): a steady state belongs to a "
        "step that never changes"
    );
    return isFixedStep<Model> || isUnboundStep<Model>;
}

}  // namespace internal

/** \ingroup Models
 * \returns the steady state of the Kalman filter over \a space that propagates by \a model, a fixed-step process
 * model, with the call's inputs \a inputs, and then updates by \a sensor, a linear measurement model, once per step:
 * the limit of the filter's covariance recursion, found as \a options says.
 *
 * The result belongs to that schedule: one propagation over the model's step, then one update by \a sensor, every
 * cycle, without end. A FixedGainFilter that propagates without an update, takes another step, or updates by another
 * sensor between two of these is not the filter the gain was computed for, and its error covariance is not the
 * result's; neither is it in the first steps from a starting estimate, whose error is not the steady state's. Two
 * sensors observed in the same cycle are one sensor, made by blockwise().
 *
 * With \f$ F \f$ and \f$ Q \f$ the model's transition and noise over its step, and \f$ H \f$ and \f$ R \f$ the
 * sensor's matrix and noise, each cycle of the Kalman filter is
 * \f[ S = H P^- H^T + R, \quad K = P^- H^T S^{-1}, \quad
 *     P^+ = (I - K H) P^- (I - K H)^T + K R K^T, \quad P^- \leftarrow F P^+ F^T + Q, \f]
 * which is the Riccati recursion \f$ P^- \leftarrow F P^- (I + C P^-)^{-1} F^T + Q \f$ with
 * \f$ C = H^T R^{-1} H \f$. Started from \f$ P^- = Q \f$, the propagation of a state known exactly, doubling
 * \f$ k \f$ computes the propagated covariance at cycle \f$ 2^k \f$ directly: with \f$ A_0 = F^T \f$,
 * \f$ G_0 = C \f$, and \f$ P_0 = Q \f$,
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
 * Two models have a closed form, which steadyState() takes when the state is the model's blocks alone, the call
 * gives no inputs, and the sensor's \f$ H \f$ is exactly the identity on the position, zero on a velocity: a
 * RandomWalk, and a ConstantVelocity. The spectral density \f$ Q_c \f$ and the noise \f$ R \f$ are any symmetric
 * matrices over the block's coordinates, \f$ Q_c \f$ positive semidefinite and \f$ R \f$ positive definite. The
 * generalized eigenvectors \f$ X \f$ of \f$ Q_c x = \lambda R x \f$, scaled so that \f$ X^T R X = I \f$, make
 * \f$ X^T Q_c X = \Lambda \f$ diagonal too, and in the coordinates \f$ X^T x \f$ of each block the filter is one
 * scalar filter per coordinate with measurement variance 1. A random walk's coordinate has process variance
 * \f$ \lambda_i T \f$ and propagated variance \f$ p_i = (\lambda_i T + \sqrt{\lambda_i^2 T^2 + 4 \lambda_i T}) / 2 \f$.
 * A ConstantVelocity coordinate has the process noise
 * \f$ \lambda_i \begin{pmatrix} T^3/3 & T^2/2 \\ T^2/2 & T \end{pmatrix} \f$ and is an alpha-beta filter with the
 * coefficients of alphaBetaCoefficients() at \f$ L_i = \sqrt{\lambda_i T^3} \f$ and \f$ c = -1/6 \f$:
 * \f[ u_i + \frac{1}{u_i} = \frac{L_i + \sqrt{L_i^2 / 3 + 16}}{2}, \qquad \alpha_i = 1 - u_i^2, \qquad
 *     \beta_i = L_i u_i, \f]
 * with innovation variance \f$ s_i = 1 / u_i^2 \f$. Back in the state's coordinates, with \f$ X^{-T} = R X \f$, the
 * gain on a block is \f$ R X \, \mathrm{diag}(k_i) \, X^T \f$ and a covariance block is
 * \f$ R X \, \mathrm{diag}(p_i) \, X^T R \f$. The decoupling and the coefficients are derived from the Riccati
 * equation of \ref Kalman1960 "Kalman (1960)", an equivalent computation of the doubling's result (decisions.md
 * [published-compositions]), and the tests check them against it.
 *
 * Every steady state is then checked to be stable: the error of the filter with its gain is carried by
 * \f$ F (I - K H) \f$ from cycle to cycle, and a mode of it on or outside the unit circle, beyond the tolerance, is
 * SteadyStateError::Unstable. The check squares the matrix rather than finding its eigenvalues, so that a
 * compile-time steady state can make it too.
 *
 * The measurement noise must be positive definite, since \f$ C \f$ is formed from its inverse; a sensor with no
 * noise on some coordinate gives SteadyStateError::NotPositiveDefinite.
 *
 * The model must be a fixed step, from fixedStep() or a FixedStepModel over \a space, propagated by Linearized, of a
 * model affine in everything it reads, as the built-in models and a model of affine() alone are. \a inputs are its
 * inputs, in any order, matched to the items of its reads() by tag as propagate() matches them: an uncertain input's
 * \f$ G \Sigma G^T \f$ joins \f$ Q \f$, and a sure one moves no covariance. The sensor must be a model of affine()
 * alone, with additive %Gaussian noise of one component. All are checked at compile time.
 *
 * The start decides two cases. A block that no process noise reaches, such as a Constant one, starts with no
 * variance and keeps none, so its rows of the gain are zero: the limit of a Kalman filter on it from any prior,
 * whose variance falls as one over the number of updates, and a filter that no longer corrects the block, whose
 * error stays as it was. And where the measurements do not bound the covariance, as a velocity measurement leaves
 * a position's growing without limit, the recursion does not settle and the result is
 * SteadyStateError::NotConverged, as it is where it settles more slowly than the doublings allowed or grows past the
 * scalar's range.
 *
 * Each cycle is the covariance recursion of \ref Kalman1960 "Kalman (1960)" with constant matrices. The doubling is
 * the structure-preserving doubling algorithm of \ref Chu2004 "Chu, Fan, Lin, and Wang (2004)", as given in
 * \ref Guo2020 "Guo, Chu, Liang, and Lin (2020)", §2, eq. (4), for the Riccati equation
 * \f$ X = A^T X (I + G X)^{-1} A + H \f$, here with \f$ A = F^T \f$, \f$ G = C \f$, and \f$ H = Q \f$. It needs no
 * inverse of \f$ F \f$, as the eigenvectors of the symplectic matrix of the same recursion would.
 *
 * \returns the steady state; SteadyStateError::NotConverged if the recursion has not settled in
 *          <tt>options.maxDoublings</tt> doublings or has grown past the scalar's range;
 *          SteadyStateError::NotPositiveDefinite if the measurement noise, or an innovation covariance on the way,
 *          is not positive definite, or a closed form's spectral density has a negative eigenvalue beyond rounding;
 *          or SteadyStateError::Unstable if the filter with the gain found is not stable
 *
 * \sa SteadyState, FixedGainFilter, alphaBetaCoefficients()
 */
template <RealScalar Scalar = double, Space Space_, typename Model, MeasurementModel Sensor, typename... Inputs>
[[nodiscard]] auto
steadyState(
    SteadyStateOptions<Scalar> const & options,
    Space_ const & space,
    Model const & model,
    Sensor const & sensor,
    Inputs const &... inputs
)
{
    if constexpr (internal::checkSteadyStateModel<Model>())
    {
        return internal::steadyStateOf<Scalar>(options, space, model, sensor, inputs...);
    }
}

/** \ingroup Models
 * \returns steadyState(options, space, model, sensor, inputs...) with the default options, in \a Scalar.
 */
template <Space Space_, RealScalar Scalar = double, typename Model, MeasurementModel Sensor, typename... Inputs>
    requires(!internal::isSteadyStateOptions<Space_>)
[[nodiscard]] auto
steadyState(Space_ const & space, Model const & model, Sensor const & sensor, Inputs const &... inputs)
{
    return steadyState(SteadyStateOptions<Scalar>{}, space, model, sensor, inputs...);
}

/** \ingroup Models
 * \returns steadyState(options, Space_{}, model, sensor, inputs...) over the fixed-size space \a Space_, named as a
 * template argument, with the scalar after it for one other than \c double:
 *
 * \code
 * auto const motion = fixedStep(ConstantVelocity<Position, Velocity>{q}, dt);
 * auto const radar = measurementModel(affine(on<Position>(Eigen::Matrix2d::Identity())), additiveNoise(R));
 * auto const steady = steadyState<State>({.maxDoublings = 20}, motion, radar);
 * \endcode
 */
template <
    FixedSizeSpace Space_,
    RealScalar Scalar = double,
    typename Model,
    MeasurementModel Sensor,
    typename... Inputs>
    requires Space<Space_> && std::default_initializable<Space_>
[[nodiscard]] auto
steadyState(
    SteadyStateOptions<Scalar> const & options,
    Model const & model,
    Sensor const & sensor,
    Inputs const &... inputs
)
{
    return steadyState(options, Space_{}, model, sensor, inputs...);
}

/** \ingroup Models
 * \returns steadyState(Space_{}, model, sensor, inputs...) over the fixed-size space \a Space_, named as a template
 * argument, with the scalar after it for one other than \c double:
 *
 * \code
 * auto const motion = fixedStep(ConstantVelocity<Position, Velocity>{q}, dt);
 * auto const radar = measurementModel(affine(on<Position>(Eigen::Matrix2d::Identity())), additiveNoise(R));
 * auto const steady = steadyState<State>(motion, radar);
 * if (steady)
 * {
 *     auto filter = FixedGainFilter{State{}, motion, mean};
 *     filter.propagate();
 *     auto const updated =
 *         filter.update(observe(std::cref(steady->gain()), std::cref(steady->innovationCholesky()), radar, z));
 * }
 * \endcode
 */
template <
    FixedSizeSpace Space_,
    RealScalar Scalar = double,
    typename Model,
    MeasurementModel Sensor,
    typename... Inputs>
    requires Space<Space_> && std::default_initializable<Space_> && (!internal::isSteadyStateOptions<Model>)
[[nodiscard]] auto
steadyState(Model const & model, Sensor const & sensor, Inputs const &... inputs)
{
    return steadyState(SteadyStateOptions<Scalar>{}, Space_{}, model, sensor, inputs...);
}

}  // namespace Emrys
