#pragma once

/** \file
 * The Kalman conditioning of a marked input on an observation of a transform's output (decisions.md
 * [covariance-update-forms], [innovation-cholesky], [linearization-forms]): condition() with the
 * updates::Standard, updates::Symmetric, and updates::Joseph covariance forms, updates::Carlson, which changes the
 * square-root form alone, and the CovarianceUpdate concept, its result Conditioned, and
 * statisticalLinearization() of a result in its marked input. It reads only what Linearization.h defines, so an update
 * needs none of the transform's machinery. Read Methods.h next.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <expected>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Cholesky>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Models/Linearization.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

/** \ingroup Transforms
 * The result of condition(): the posterior, and the innovation, from which the log-likelihood of the
 * observation follows when asked for.
 *
 * \tparam Space        space of the input
 * \tparam OutputSpace  space of the output
 */
template <typename Space, typename OutputSpace, typename Scalar = double>
struct Conditioned
{
    GaussianParams<Space, Scalar> posterior;     ///< the input conditioned on the observation
    Innovation<OutputSpace, Scalar> innovation;  ///< the observation's residual and its covariance

    /** \returns the log-likelihood of the observation, \f$ \log \mathcal{N}(y; \bar y, \Sigma_{yy}) \f$ */
    [[nodiscard]] Scalar
    logLikelihood() const
    {
        return innovation.logLikelihood();
    }
};

/** \ingroup Transforms
 * \brief The covariance update forms, each made by its factory (decisions.md [policy-factories],
 * [covariance-update-forms]): standard(), symmetric(), and joseph(), and carlson() of a square-root form. The types
 * beside them name a form where a type is needed.
 */
namespace updates
{

/** \ingroup Transforms
 * The standard covariance update of condition(): \f$ P - K \Sigma_{xy}^T \f$, which is
 * \f$ (I - K H) P \f$ written without \f$ H \f$. The cheapest form, and the default. Rounding
 * leaves it slightly asymmetric, and with a measurement much more precise than the prior it can
 * lose positive definiteness.
 *
 * The form of \ref Kalman1960 "Kalman (1960)", written as the conditioning of the joint %Gaussian
 * of input and output (\ref Sarkka2013 "Särkkä (2013)", §6.1).
 *
 * \sa Symmetric, Joseph
 */
struct Standard
{};

/** \ingroup Transforms
 * \returns the Standard covariance update, the default
 */
[[nodiscard]] constexpr Standard
standard()
{
    return {};
}

/** \ingroup Transforms
 * The symmetric covariance update: \f$ P - K \Sigma_{yy} K^T \f$, equal to the standard form
 * when \f$ K \f$ is the optimal gain, and made exactly symmetric. Positive definiteness can
 * still be lost as it can in the standard form.
 *
 * \sa Standard, Joseph
 */
struct Symmetric
{};

/** \ingroup Transforms
 * \returns the Symmetric covariance update
 */
[[nodiscard]] constexpr Symmetric
symmetric()
{
    return {};
}

/** \ingroup Transforms
 * The Joseph covariance update:
 * \f$ (I - K H) P (I - K H)^T + K R K^T \f$, with \f$ H \f$ and \f$ R \f$ from the statistical
 * linearization of the output in the input (see statisticalLinearization()). It is correct for
 * any gain, an error in the gain changes it only at second order, and it is a sum of two
 * positive semidefinite terms, so it stays positive semidefinite whenever \f$ R \f$ is. It costs
 * a solve against the prior covariance and products of the state's size cubed.
 *
 * \f$ R \f$ is everything in \f$ \Sigma_{yy} \f$ that \f$ H \f$ does not explain: input noise,
 * and the error of the linearization. A measurement's additive noise is kept apart and added
 * to \f$ R \f$ rather than being subtracted back out of \f$ \Sigma_{yy} \f$, which would cancel
 * the digits that make a precise measurement hard. With a negative sigma-point weight the
 * linearization error can come out indefinite, and then so can the result.
 *
 * The Joseph stabilized form (\ref BarShalom2001 "Bar-Shalom, Li, and Kirubarajan (2001)"),
 * with the measurement matrix and noise replaced by the statistical linearization's, so that it
 * applies to every transform method.
 *
 * \sa Standard, Symmetric
 */
struct Joseph
{};

/** \ingroup Transforms
 * \returns the Joseph covariance update
 */
[[nodiscard]] constexpr Joseph
joseph()
{
    return {};
}

/** \ingroup Transforms
 * The update of a square-root form, a SqrtGaussianParams, one scalar at a time by carlsonUpdate(), in place of the
 * triangularization of an array that it updates by otherwise. The posterior is the same but for rounding, and it is
 * given to a SqrtKalmanFilter, or a filter whose components, cells, or particles hold a SqrtGaussian, for a
 * measurement far more precise than the prior in \c float.
 *
 * The array holds the prior's root beside the noise's, and a reflection rounds relative to its largest entries. So
 * where the prior's standard deviation is \f$ \sigma \f$ times the noise's in every direction that the measurements
 * determine, the posterior, of the noise's size, keeps a relative error of about \f$ \sigma \f$ times the scalar's
 * rounding: \f$ 10^{-3} \f$ in \c float at \f$ \sigma = 10^4 \f$. Carlson's update forms no such array, and usually
 * keeps the posterior to rounding there. An entry of its root can still cancel, which depends on the order of the
 * state's coordinates: on the example of \ref Thornton1976 "Thornton (1976)", Section 2.6, it loses the digits that
 * the array loses in the order the source gives, and keeps them with the two coordinates exchanged, where the U-D
 * form, whose factor is upper triangular, does the reverse (tests/Filters/sqrt_filter_carlson_rounding.cpp).
 *
 * It takes a square root for each coordinate of the state and each scalar of the measurement. A measurement noise
 * that is not diagonal is made so by its factors \f$ U D U^T \f$ first, as the U-D form's update makes it, so it must
 * be positive semidefinite, and a singular one must have its zero pivots exact.
 *
 * It changes the update of the square-root form alone. A %Gaussian in another form updates as it does when the
 * measurement chooses no form: the covariance form by updates::Standard, and the U-D and information forms by their
 * only update.
 *
 * The update of \ref Carlson1973 "Carlson (1973)", as given in \ref Thornton1976 "Thornton (1976)", Section 2.4.
 *
 * \sa Standard, SqrtKalmanFilter
 */
struct Carlson
{};

/** \ingroup Transforms
 * \returns the Carlson update of a square-root form
 */
[[nodiscard]] constexpr Carlson
carlson()
{
    return {};
}

}  // namespace updates

/** \ingroup Transforms
 * One of the covariance updates: updates::Standard, updates::Symmetric, updates::Joseph, or updates::Carlson.
 */
template <typename T>
concept CovarianceUpdate = std::is_same_v<T, updates::Standard> || std::is_same_v<T, updates::Symmetric>
                        || std::is_same_v<T, updates::Joseph> || std::is_same_v<T, updates::Carlson>;

/** \ingroup Transforms
 * The statistical linearization of an output in an input, from statisticalLinearization(): the
 * affine function of the input that best propagates the output in mean square,
 * \f$ y \approx \bar y \boxplus H (x \boxminus \mu) \f$, and the covariance \f$ \Omega \f$ of
 * what it leaves unexplained.
 *
 * \tparam InputSpace   space of the input
 * \tparam OutputSpace  space of the output
 */
template <typename InputSpace, typename OutputSpace, typename Scalar = double>
struct StatisticalLinearization
{
    /** The Jacobian's type: output differences by input differences. */
    using JacobianMatrix = internal::MatrixOf<
        Scalar,
        valueDimensionAtCompileTime<DifferenceSpace<OutputSpace>>,
        valueDimensionAtCompileTime<DifferenceSpace<InputSpace>>,
        maxValueDimensionAtCompileTime<DifferenceSpace<OutputSpace>>,
        maxValueDimensionAtCompileTime<DifferenceSpace<InputSpace>>>;

    /** The error covariance's type: over the output's differences. */
    using ErrorMatrix = internal::MatrixOf<
        Scalar,
        valueDimensionAtCompileTime<DifferenceSpace<OutputSpace>>,
        valueDimensionAtCompileTime<DifferenceSpace<OutputSpace>>,
        maxValueDimensionAtCompileTime<DifferenceSpace<OutputSpace>>,
        maxValueDimensionAtCompileTime<DifferenceSpace<OutputSpace>>>;

    /** \f$ H = \Sigma_{xy}^T P^{-1} \f$: a row per difference coordinate of the output, a column
     * per difference coordinate of the input
     */
    JacobianMatrix jacobian;

    /** \f$ \Omega = \Sigma_{yy} - H P H^T \f$: the covariance of the output given the input under
     * the affine fit, from the other uncertain inputs and from the function's curvature
     */
    ErrorMatrix errorCov;
};

namespace internal
{

/** The covariance update form by which the covariance form of a %Gaussian updates when a measurement chooses \a Form:
 * updates::Standard for updates::Carlson, which updates a root that the covariance form does not hold, and \a Form
 * otherwise (decisions.md [covariance-update-forms]).
 */
template <typename Form>
using CovarianceFormUpdate = std::conditional_t<std::is_same_v<Form, updates::Carlson>, updates::Standard, Form>;

/** What updates::Joseph needs beyond the gain: \f$ H \f$, and the \f$ R \f$ it adds back. */
template <typename Jacobian, typename Noise>
struct JosephTerms
{
    Jacobian jacobian;  ///< \f$ H \f$, output differences by input differences
    Noise noise;        ///< \f$ R \f$, over the output's differences
};

/** What updates::Joseph needs beyond the gain from a propagation in the root form (decisions.md [linearization-forms]):
 * the root \f$ S \f$ of the prior's covariance that spread the points, \f$ \Psi = (H S)^T \f$, and the
 * \f$ R \f$ it adds back, so that \f$ (I - K H) S = S - K \Psi^T \f$ is formed with no solve.
 */
template <typename Root, typename Whitened, typename Noise>
struct JosephRootTerms
{
    Root root;          ///< \f$ S \f$, over the input's differences
    Whitened whitened;  ///< \f$ \Psi \f$, input differences by output differences
    Noise noise;        ///< \f$ R \f$, over the output's differences
};

/** \returns the posterior covariance of the updates::Standard, \f$ P - K \Sigma_{xy}^T \f$, from the
 * symmetric prior covariance \a cov, the gain \a gain, and the cross-covariance \a cross.
 */
template <typename Matrix, typename Gain, typename Cross, typename OutputCov, typename Linearize>
[[nodiscard]] Matrix
posteriorCov(
    updates::Standard,
    Matrix const & cov,
    Gain const & gain,
    Cross const & cross,
    OutputCov const & /*outputCov*/,
    Linearize const & /*linearize*/
)
{
    return Matrix{cov - multiply(gain, cross.transpose())};
}

/** Subtracts \f$ K \Sigma_{yy} K^T \f$ from \a cov, with \a gain \f$ K \f$ and \a outputCov the
 * innovation covariance \f$ \Sigma_{yy} \f$, of which only the lower triangle is read: the term
 * that updates::Symmetric takes away.
 */
template <typename Matrix, typename Gain, typename OutputCov>
void
subtractSymmetricTerm(Matrix & cov, Gain const & gain, OutputCov const & outputCov)
{
    OutputCov const symmetric = outputCov.template selfadjointView<Eigen::Lower>();
    Gain const weighted = multiply(gain, symmetric);
    cov.noalias() -= multiply(weighted, gain.transpose());
}

/** \returns the posterior covariance of the updates::Symmetric, \f$ P - K \Sigma_{yy} K^T \f$, made
 * symmetric, with \a outputCov the innovation covariance \f$ \Sigma_{yy} \f$, of which only the
 * lower triangle is read.
 */
template <typename Matrix, typename Gain, typename Cross, typename OutputCov, typename Linearize>
[[nodiscard]] Matrix
posteriorCov(
    updates::Symmetric,
    Matrix const & cov,
    Gain const & gain,
    Cross const & /*cross*/,
    OutputCov const & outputCov,
    Linearize const & /*linearize*/
)
{
    Matrix result = cov;
    subtractSymmetricTerm(result, gain, outputCov);
    internal::symmetrize(result);
    return result;
}

/** \returns the posterior covariance of the updates::Joseph,
 * \f$ (I - K H) P (I - K H)^T + K R K^T \f$, made symmetric, with \f$ H \f$ and \f$ R \f$ from
 * \a linearize, a function returning JosephTerms that only this form calls. Given JosephRootTerms,
 * \f$ (S - K \Psi^T)(S - K \Psi^T)^T + K R K^T \f$, the same for \f$ S S^T = P \f$ and
 * \f$ \Psi^T = H S \f$, with one product of the input's size cubed where the other takes two, and
 * still a sum of two positive semidefinite terms (decisions.md [linearization-forms]).
 */
template <typename Matrix, typename Gain, typename Cross, typename OutputCov, typename Linearize>
[[nodiscard]] Matrix
posteriorCov(
    updates::Joseph,
    Matrix const & cov,
    Gain const & gain,
    Cross const & /*cross*/,
    OutputCov const & /*outputCov*/,
    Linearize const & linearize
)
{
    auto const terms = linearize();
    Matrix result = multiply(multiply(gain, terms.noise), gain.transpose());
    if constexpr (requires { terms.root; })
    {
        Matrix const factor = terms.root - multiply(gain, terms.whitened.transpose());
        result.noalias() += multiply(factor, factor.transpose());
    }
    else
    {
        Matrix const factor = Matrix::Identity(cov.rows(), cov.cols()) - multiply(gain, terms.jacobian);
        result.noalias() += multiply(multiply(factor, cov), factor.transpose());
    }
    internal::symmetrize(result);
    return result;
}

/** A capacity of ConsideredRows that nothing bounds, whose rows a std::vector holds. */
inline constexpr std::size_t unboundedRows = std::size_t(-1);

/** The rows of the state's differences that a Kalman update considers, resolved against the state's
 * space (decisions.md [consider-states]): one BlockRows per block that a consider() names, or per
 * repetition it selects, up to \a Capacity of them. NoConsidered, of no blocks, is the full update.
 */
template <std::size_t Capacity>
class ConsideredRows
{
public:

    constexpr ConsideredRows() = default;

    /** Adds the block \a rows. */
    constexpr void
    add(BlockRows rows)
    {
        EMRYS_FILTER_ASSERT(m_size < Capacity && "the blocks considered exceed their bound");
        m_rows[m_size++] = rows;
    }

    /** \returns the first block considered */
    [[nodiscard]] constexpr BlockRows const *
    begin() const
    {
        return m_rows.data();
    }

    /** \returns the end of the blocks considered */
    [[nodiscard]] constexpr BlockRows const *
    end() const
    {
        return m_rows.data() + m_size;
    }

private:

    std::array<BlockRows, Capacity> m_rows{};  ///< the blocks, the first m_size of them
    std::size_t m_size = 0;                    ///< how many there are
};

/** The rows considered where nothing bounds how many repetitions a selection names. */
template <>
class ConsideredRows<unboundedRows>
{
public:

    ConsideredRows() = default;

    /** Adds the block \a rows. */
    void
    add(BlockRows rows)
    {
        m_rows.push_back(rows);
    }

    /** \returns the first block considered */
    [[nodiscard]] auto
    begin() const
    {
        return m_rows.begin();
    }

    /** \returns the end of the blocks considered */
    [[nodiscard]] auto
    end() const
    {
        return m_rows.end();
    }

private:

    std::vector<BlockRows> m_rows;  ///< the blocks
};

/** The considered rows of a full update: none. */
using NoConsidered = ConsideredRows<0>;

/** Zeroes the rows \a considered of \a gain, so that the step leaves the considered blocks' mean
 * where it was: the gain \f$ [K_x; 0] \f$ of the Schmidt-Kalman update.
 */
template <typename Gain, std::size_t K>
void
zeroConsideredRows(Gain & gain, ConsideredRows<K> const & considered)
{
    for (BlockRows const rows : considered)
    {
        gain.middleRows(rows.start, rows.size).setZero();
    }
}

/** Writes \a prior's covariance of the blocks \a considered with each other into \a cov, both
 * whole matrices, so that the posterior keeps \f$ P_{cc} \f$ as it was.
 */
template <typename Matrix, std::size_t K>
void
keepConsideredCovariance(Matrix & cov, Matrix const & prior, ConsideredRows<K> const & considered)
{
    for (BlockRows const a : considered)
    {
        for (BlockRows const b : considered)
        {
            cov.block(a.start, b.start, a.size, b.size) = prior.block(a.start, b.start, a.size, b.size);
        }
    }
}

/** Writes into \a cov, a covariance of the state's difference rows \a rows, the entries of \a prior,
 * its prior over the same rows, where both rows lie in blocks \a considered, so that the covariance
 * of the considered blocks read stays the prior's (decisions.md [consider-states]).
 */
template <typename Matrix, typename Rows, std::size_t K>
void
keepConsideredReadCovariance(
    Matrix & cov,
    Matrix const & prior,
    Rows const & rows,
    ConsideredRows<K> const & considered
)
{
    auto const isConsidered = [&](Eigen::Index row) {
        return std::ranges::any_of(considered, [&](BlockRows const & block) {
            return row >= block.start && row < block.start + block.size;
        });
    };
    for (Eigen::Index i = 0; i < rows.size(); ++i)
    {
        if (!isConsidered(rows[i]))
        {
            continue;
        }
        for (Eigen::Index j = 0; j < rows.size(); ++j)
        {
            if (isConsidered(rows[j]))
            {
                cov(i, j) = prior(i, j);
            }
        }
    }
}

/** A Kalman update's posterior, and the statistics of its innovation when they were asked for. */
template <typename Space, typename Scalar>
struct KalmanConditioned
{
    GaussianParams<Space, Scalar> posterior;                 ///< the conditioned input
    std::optional<InnovationStatistics<Scalar>> statistics;  ///< the NIS and log-determinant, if computed
};

/** What kalmanConditionInPlace() did: the innovation's statistics, when computed, and whether the
 * acceptor let it write the state.
 */
template <typename Scalar>
struct ConditionedInPlace
{
    std::optional<InnovationStatistics<Scalar>> statistics;  ///< the NIS and log-determinant, if computed
    bool accepted = true;                                    ///< false when the state was left as it was
};

/** Conditions \a state in place on an observation whose residual from the predicted output is
 * \a residual, normalized in the output space, with output covariance \a outputCov, of which only
 * the lower triangle is read, and cross-covariance \a cross with \a state; its covariance by the
 * CovarianceFormUpdate of \a ChosenForm, with \a linearize giving updates::Joseph its JosephTerms (decisions.md
 * [borrowed-intermediates]). The updates::Standard mirrors the covariance's lower triangle and subtracts
 * \f$ K \Sigma_{xy}^T \f$ where it is; the other forms read the symmetric prior while forming
 * theirs. The covariance, formed in the tangent space at the prior mean, is then carried to the
 * one at the posterior mean by resetCovariance() [covariance-reset], which does nothing on a space with an
 * identity reset, or by the carry \a Carry where the measurement names another (Emrys::carries).
 * \a residual, \a outputCov, and \a cross must not refer to \a state.
 *
 * An \a outputCov that is not positive definite is repaired as \a Repair says and replaced by the
 * repaired matrix (see innovationCholesky()), \a Repair being a Repair or NoRepair, which then gives the gain, the
 * statistics, and the standard and symmetric forms' covariance. updates::Joseph's \f$ R \f$ stays the measurement's
 * own, since that form is right for any gain.
 *
 * The blocks at the rows \a considered keep their mean and their covariance with each other, and
 * the rest of the state and its covariance with them are conditioned as the full update conditions
 * them: the Schmidt-Kalman update (decisions.md [consider-states]). The gain's rows there are zeroed
 * before the step. updates::Standard and updates::Symmetric, right only for the optimal gain, form
 * the full update's covariance, whose blocks outside \f$ P_{cc} \f$ are the consider update's; and
 * updates::Joseph, right for any gain, takes the zeroed one, so the result stays a sum of positive
 * semidefinite terms. Every form then writes the prior's \f$ P_{cc} \f$ back, which Joseph's root
 * form would otherwise reproduce only to rounding. The reset sees no step in the considered blocks.
 *
 * \a accept, an acceptor (see AcceptEvery), is asked once \a outputCov is factored, before \a state
 * is written, and an innovation it refuses leaves \a state as it was (decisions.md [update-outcomes]).
 *
 * \returns the innovation's NIS and log-determinant, with \a Statistics or an acceptor that reads
 *          them, from the Cholesky factorization of \a outputCov that gives the gain, and whether
 *          the state was written; or the error of innovationCholesky(), with \a state unchanged, if
 *          \a outputCov does not factorize (decisions.md [innovation-cholesky])
 */
template <
    bool Statistics,
    typename Repair,
    typename Space,
    typename Scalar,
    typename Residual,
    typename OutputMatrix,
    typename Cross,
    typename ChosenForm,
    typename Linearize,
    std::size_t K,
    typename Accept = AcceptEvery,
    typename Carry = carries::Reset>
[[nodiscard]] std::expected<ConditionedInPlace<Scalar>, GaussianError>
kalmanConditionInPlace(
    GaussianParams<Space, Scalar> & state,
    Eigen::MatrixBase<Residual> const & residual,
    OutputMatrix & outputCov,
    Cross const & cross,
    ChosenForm const &,
    Linearize const & linearize,
    [[maybe_unused]] ConsideredRows<K> const & considered,
    Accept const & accept = {},
    Carry const & = {}
)
{
    using Form = CovarianceFormUpdate<ChosenForm>;
    [[maybe_unused]] constexpr auto form = Form{};
    using Matrix = typename GaussianParams<Space, Scalar>::MatrixType;
    [[maybe_unused]] Eigen::Index const nd = state.differenceDimension();
    [[maybe_unused]] Eigen::Index const md = outputCov.rows();
    EMRYS_FILTER_ASSERT(cross.rows() == nd && cross.cols() == md && "the propagation was not made from this prior");
    EMRYS_FILTER_ASSERT(residual.size() == md);

    auto const factored = innovationCholesky<Repair>(outputCov);
    if (!factored)
    {
        return std::unexpected{factored.error()};
    }
    auto const & cholesky = *factored;
    auto result = ConditionedInPlace<Scalar>{};
    if constexpr (Statistics || acceptsByNis<Accept>)
    {
        result.statistics = innovationStatistics(cholesky, residual);
    }
    if constexpr (acceptsByNis<Accept>)
    {
        if (!accept(result.statistics->nis, md))
        {
            result.accepted = false;
            return result;
        }
    }

    // With nothing to condition, only the likelihood remains; MSVC can't form an empty gain.
    if constexpr (valueDimensionAtCompileTime<DifferenceSpace<Space>> != 0)
    {
        auto gain = transposedSolve<typename Cross::PlainObject>(cholesky, cross.transpose());
        auto & moments = GaussianAccess::moments(state);
        Matrix & cov = moments.covarianceLower();
        if constexpr (K > 0)
        {
            auto const symmetric = symmetricFromLower<Matrix>(cov);
            if constexpr (std::is_same_v<Form, updates::Joseph>)
            {
                zeroConsideredRows(gain, considered);
                cov = posteriorCov(form, symmetric, gain, cross, outputCov, linearize);
            }
            else
            {
                cov = posteriorCov(form, symmetric, gain, cross, outputCov, linearize);
                zeroConsideredRows(gain, considered);
            }
            keepConsideredCovariance(cov, symmetric, considered);
        }
        else if constexpr (std::is_same_v<Form, updates::Standard>)
        {
            cov.template triangularView<Eigen::StrictlyUpper>() = cov.transpose();
            cov.noalias() -= multiply(gain, cross.transpose());
        }
        else if constexpr (std::is_same_v<Form, updates::Symmetric>)
        {
            // In place, as the standard form is: no copy of the prior and no second matrix.
            cov.template triangularView<Eigen::StrictlyUpper>() = cov.transpose();
            subtractSymmetricTerm(cov, gain, outputCov);
            internal::symmetrize(cov);
        }
        else if constexpr (requires { linearize().root; })
        {
            // The root form of updates::Joseph reads the root and Psi, never the prior covariance,
            // so it is passed as it is, without the symmetric copy the other form multiplies by.
            cov = posteriorCov(form, cov, gain, cross, outputCov, linearize);
        }
        else
        {
            auto const symmetric = symmetricFromLower<Matrix>(cov);
            cov = posteriorCov(form, symmetric, gain, cross, outputCov, linearize);
        }
        if constexpr (carriesNothing<Carry, Space>)
        {
            moments.mean() = Emrys::plus(state.space(), moments.mean(), multiply(gain, residual));
        }
        else
        {
            using Vector = typename GaussianParams<Space, Scalar>::VectorType;
            using Difference = typename GaussianParams<Space, Scalar>::DifferenceVectorType;
            Vector const start = moments.mean();
            auto step = internal::uninitialized<Difference>();
            step.resize(nd);
            step.noalias() = multiply(gain, residual);
            moments.mean() = Emrys::plus(state.space(), start, step);
            // carries::Parent reads the whole matrix, and the standard form leaves it so.
            carryCovarianceAt<Carry>(state.space(), start, step, moments.mean(), cov);
        }
    }
    return result;
}

/** The condition() of \a prior by an observation whose residual from the predicted output is
 * \a residual, normalized in the output space, with output covariance \a outputCov, of which only
 * the lower triangle is read, and cross-covariance \a cross; its covariance by \a form, with
 * \a linearize giving updates::Joseph its JosephTerms. With \a Statistics, the innovation's NIS and
 * log-determinant too, from the Cholesky factorization of \a outputCov that gives the gain, which
 * replaces \a outputCov when \a Repair repairs it, keeping the blocks at the rows \a considered as
 * they were. The posterior starts as a copy of \a prior and is conditioned in place (see
 * kalmanConditionInPlace(), whose error it returns).
 */
template <
    bool Statistics,
    typename Repair,
    typename Prior,
    typename Residual,
    typename OutputMatrix,
    typename Cross,
    typename Form,
    typename Linearize,
    std::size_t K,
    typename Carry = carries::Reset>
[[nodiscard]] std::expected<KalmanConditioned<typename Prior::SpaceType, typename Prior::Scalar>, GaussianError>
kalmanCondition(
    Prior const & prior,
    Eigen::MatrixBase<Residual> const & residual,
    OutputMatrix & outputCov,
    Cross const & cross,
    Form const & form,
    Linearize const & linearize,
    ConsideredRows<K> const & considered,
    Carry const & carry = {}
)
{
    using Posterior = GaussianParams<typename Prior::SpaceType, typename Prior::Scalar>;
    auto result = KalmanConditioned<typename Prior::SpaceType, typename Prior::Scalar>{
        Posterior{
            prior.space(),
            typename Posterior::VectorType{prior.mean()},
            typename Posterior::MatrixType{covarianceLowerOf(prior)}
        },
        std::nullopt
    };
    auto conditioned = kalmanConditionInPlace<Statistics, Repair>(
        result.posterior,
        residual,
        outputCov,
        cross,
        form,
        linearize,
        considered,
        AcceptEvery{},
        carry
    );
    if (!conditioned)
    {
        return std::unexpected{conditioned.error()};
    }
    result.statistics = conditioned->statistics;
    return result;
}

/** The condition() of \a prior by an observation \a observed of \a predicted's output, its
 * covariance by \a form, with \a linearize giving updates::Joseph its JosephTerms.
 */
template <
    typename Prior,
    typename OutputSpace,
    typename LinearizationForm,
    bool HoldsInputs,
    bool HoldsUnexplained,
    typename Derived,
    typename Form,
    typename Linearize>
[[nodiscard]] std::expected<Conditioned<typename Prior::SpaceType, OutputSpace, typename Prior::Scalar>, GaussianError>
kalmanUpdate(
    Prior const & prior,
    OutputWithCross<
        typename Prior::SpaceType,
        OutputSpace,
        LinearizationForm,
        typename Prior::Scalar,
        HoldsInputs,
        HoldsUnexplained> const & predicted,
    Eigen::MatrixBase<Derived> const & observed,
    Form const & form,
    Linearize const & linearize
)
{
    using Output = GaussianParams<OutputSpace, typename Prior::Scalar>;
    Output const & output = predicted.output();
    EMRYS_FILTER_ASSERT(observed.size() == output.valueDimension());
    typename Output::DifferenceVectorType residual = Emrys::minus(output.space(), observed, output.mean());
    auto const & cross = predicted.crossCovariance();
    auto conditioned = kalmanCondition<false, NoRepair>(
        prior,
        residual,
        output.covarianceLower(),
        cross,
        form,
        linearize,
        NoConsidered{}
    );
    if (!conditioned)
    {
        return std::unexpected{conditioned.error()};
    }
    return Conditioned<typename Prior::SpaceType, OutputSpace, typename Prior::Scalar>{
        std::move(conditioned->posterior),
        {std::move(residual), output.covarianceLower()}
    };
}

/** \returns the JosephTerms of \a predicted when \a Form is updates::Joseph, and an empty struct
 * otherwise, so that the other forms do no work: \f$ H \f$, and \f$ N + \Omega \f$ as \f$ R \f$, from
 * the propagation's own parts (see statisticalLinearization()), so that no noise is recovered by
 * subtraction (decisions.md [linearization-forms]). A propagation in the root form gives JosephRootTerms instead, its
 * root and \f$ \Psi \f$, so that \f$ H \f$ is never solved for.
 */
template <
    typename Form,
    typename InputSpace,
    typename OutputSpace,
    typename LinearizationForm,
    typename Scalar,
    bool HoldsInputs,
    bool HoldsUnexplained>
[[nodiscard]] auto
linearizeFor(
    OutputWithCross<InputSpace, OutputSpace, LinearizationForm, Scalar, HoldsInputs, HoldsUnexplained> const & predicted
)
{
    if constexpr (std::is_same_v<Form, updates::Joseph>)
    {
        using Linearization = StatisticalLinearization<InputSpace, OutputSpace, Scalar>;
        using Predicted =
            OutputWithCross<InputSpace, OutputSpace, LinearizationForm, Scalar, HoldsInputs, HoldsUnexplained>;
        typename Linearization::ErrorMatrix noise = predicted.inputsAndUnexplainedCovariance();
        if constexpr (std::is_same_v<LinearizationForm, RootForm>)
        {
            using Terms = JosephRootTerms<
                typename Predicted::RootMatrix const &,
                typename Predicted::CrossMatrix const &,
                typename Linearization::ErrorMatrix>;
            return Terms{predicted.root(), predicted.whitenedCross(), std::move(noise)};
        }
        else
        {
            return JosephTerms<typename Linearization::JacobianMatrix const &, typename Linearization::ErrorMatrix>{
                predicted.jacobian(),
                std::move(noise)
            };
        }
    }
    else
    {
        return std::tuple<>{};
    }
}

}  // namespace internal

/** \ingroup Transforms
 * \returns the statistical linearization of the output of \a predicted, which came from transform()
 * with an input marked by withCross(), in that input: \f$ H \f$, the Jacobian of the affine fit, and
 * \f$ N + \Omega \f$, the covariance of its error (see StatisticalLinearization), read from the
 * propagation's parts (see OutputWithCross), so that neither needs a factorization of the input's
 * covariance or a subtraction (decisions.md [linearization-forms]).
 *
 * The error covariance holds whatever \f$ H \f$ does not explain: the other uncertain inputs, such as
 * noise passed to the function, and the function's curvature over the input's spread. For the
 * Linearized method it is the other inputs' part alone, and \f$ H \f$ is the Jacobian at the mean.
 * For a sigma-point method \f$ H = \Psi^T S^{-1} \f$, and the curvature is the covariance of the
 * fit's residuals at the points, which can be indefinite when a sigma-point weight is negative. It
 * is returned as the method computed it, never projected onto the positive semidefinite cone: a
 * caller that needs it semidefinite makes it so. updates::Joseph takes its \f$ H \f$ and \f$ R \f$
 * from here.
 *
 * \code
 * auto const predicted = Emrys::transform<RangeBearing>(Emrys::methods::unscented(), rangeBearing, withCross(state));
 * auto const [jacobian, errorCov] = Emrys::statisticalLinearization(predicted);
 * \endcode
 *
 * The statistical linear regression through the transform's moments of
 * \ref Lefebvre2002 "Lefebvre, Bruyninckx, and De Schutter (2002)", who read the unscented
 * transform as one; the same formulas hold for every transform method here.
 */
template <
    typename InputSpace,
    typename OutputSpace,
    typename Form,
    typename Scalar,
    bool HoldsInputs,
    bool HoldsUnexplained>
[[nodiscard]] StatisticalLinearization<InputSpace, OutputSpace, Scalar>
statisticalLinearization(
    OutputWithCross<InputSpace, OutputSpace, Form, Scalar, HoldsInputs, HoldsUnexplained> const & predicted
)
{
    using Result = StatisticalLinearization<InputSpace, OutputSpace, Scalar>;
    typename Result::ErrorMatrix errorCov = predicted.inputsAndUnexplainedCovariance();
    return Result{typename Result::JacobianMatrix{predicted.jacobian()}, std::move(errorCov)};
}

/** \ingroup Transforms
 * \returns \a prior conditioned on an observation \a observed of the output of \a predicted,
 * which came from transform() with \a prior marked by withCross(), and the log-likelihood of
 * the observation, with the covariance updated by \a form (updates::Standard by default,
 * updates::Symmetric, or updates::Joseph).
 *
 * The covariance form's fold of one predicted measurement (decisions.md [linearization-forms]), which a measurement's
 * update, update(prior, measurement), ends in for each of its branches. It has a name of its own because it conditions
 * the very input the propagation was made from, with no noise of its own and one posterior, where update() corrects a
 * whole state through the blocks a measurement reads and branches on its noise.
 *
 * The Kalman update: with gain \f$ K = \Sigma_{xy} \Sigma_{yy}^{-1} \f$ and residual
 * \f$ r = y \boxminus \bar y \f$, normalized in the output space, the posterior mean is
 * \f$ \mu \boxplus K r \f$, normalized in the prior's space, and its covariance is
 * \f$ \Sigma - K \Sigma_{xy}^T \f$ in the standard form. Solves with the Cholesky factor of
 * \f$ \Sigma_{yy} \f$. updates::Joseph takes \f$ H \f$ and \f$ R = N + \Omega \f$ from the
 * propagation's parts (statisticalLinearization()), so noise passed to the transform as an uncertain
 * input is never recovered by subtraction.
 *
 * This is the update of \ref Kalman1960 "Kalman (1960)" written as the conditioning of the
 * joint %Gaussian of input and output, the form that holds for every transform method alike
 * (\ref Sarkka2013 "Särkkä (2013)", §6.1).
 *
 * \returns the Conditioned posterior and innovation, or GaussianError::NotPositiveDefinite if
 *          \f$ \Sigma_{yy} \f$ is not positive definite (decisions.md [innovation-cholesky])
 */
template <
    UncertainInput Prior,
    typename OutputSpace,
    typename LinearizationForm,
    bool HoldsInputs,
    bool HoldsUnexplained,
    typename Derived,
    CovarianceUpdate Form = updates::Standard>
[[nodiscard]] auto
condition(
    Prior const & prior,
    OutputWithCross<
        typename Prior::SpaceType,
        OutputSpace,
        LinearizationForm,
        typename Prior::Scalar,
        HoldsInputs,
        HoldsUnexplained> const & predicted,
    Eigen::MatrixBase<Derived> const & observed,
    Form const & form = {}
)
{
    return internal::kalmanUpdate(prior, predicted, observed, form, [&] {
        return internal::linearizeFor<Form>(predicted);
    });
}

}  // namespace Emrys
