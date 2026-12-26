#pragma once

/** \file
 * What a form of the %Gaussian gives the propagations of the Rao-Blackwellized filters (decisions.md
 * [rao-blackwellized-core], [gaussian-forms]): internal::RbForm for the covariance, square-root, and U-D forms, which
 * steps the whole state given a point, reads the propagated sampled block's density, updates the whole state for a
 * step() that proposes by its measurement, and joins and splits what a form stores for the record of a step and for a
 * carried input. Everything here is in `internal`. Read RbUpdate.h next.
 */

#include <cmath>
#include <expected>
#include <optional>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/NumericError.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Core/Triangularization.h>
#include <EmrysFilter/Core/UdFactorization.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/PointForms.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Models/UdSteps.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/Subspace.h>

namespace Emrys::internal
{

/** \returns whether \a outcome, a value or a \c std::expected of one, holds a value */
template <typename Outcome>
[[nodiscard]] constexpr bool
holdsValue([[maybe_unused]] Outcome const & outcome)
{
    if constexpr (isExpected<Outcome>)
    {
        return outcome.has_value();
    }
    else
    {
        return true;
    }
}

/** \returns the value \a outcome holds: \a outcome itself, or that of a \c std::expected, which must hold one */
template <typename Outcome>
[[nodiscard]] constexpr auto const &
heldValue(Outcome const & outcome)
{
    if constexpr (isExpected<Outcome>)
    {
        return *outcome;
    }
    else
    {
        return outcome;
    }
}

/** \returns the error of \a outcome, a \c std::expected that holds none; not called for a value, which has no error */
template <typename Outcome>
[[nodiscard]] constexpr NumericError
errorOf([[maybe_unused]] Outcome const & outcome)
{
    if constexpr (isExpected<Outcome>)
    {
        return outcome.error();
    }
    else
    {
        return NumericError::NotPositiveDefinite;
    }
}

/** The marginal of a whole state's %Gaussian on the sampled block, from the block's covariance: what a proposal draws
 * from and what weights a draw.
 */
template <typename Matrix>
struct SampledCovariance
{
    using Scalar = typename Matrix::Scalar;  ///< the scalar type

    Matrix covariance;  ///< the block's covariance, of which the lower triangle is read

    /** \returns the offset from the block's mean that the standard normal vector \a normal gives */
    template <typename Normal>
    [[nodiscard]] auto
    offsetOf(Normal const & normal) const
    {
        return multiply(defaultRoot(covariance), normal).eval();
    }

    /** \returns the log-density at \a offset from the mean, without the constant that every density over the same block
     * shares; or NotPositiveDefinite if the covariance is not positive definite
     */
    template <typename Offset>
    [[nodiscard]] std::expected<Scalar, NumericError>
    logDensity(Eigen::MatrixBase<Offset> const & offset) const
    {
        auto const cholesky = CholeskyFactorization<Matrix>{covariance};
        if (!cholesky.isPositiveDefinite())
        {
            return std::unexpected{NumericError::NotPositiveDefinite};
        }
        return Scalar(-0.5) * (cholesky.inverseQuadraticForm(offset.derived()) + cholesky.logDeterminant());
    }
};

/** SampledCovariance of a whole state held as factors: from the block's lower-triangular root, with no covariance
 * formed.
 */
template <typename Matrix>
struct SampledRoot
{
    using Scalar = typename Matrix::Scalar;  ///< the scalar type

    Matrix root;  ///< the block's lower-triangular root

    /** \returns the offset from the block's mean that the standard normal vector \a normal gives */
    template <typename Normal>
    [[nodiscard]] auto
    offsetOf(Normal const & normal) const
    {
        return multiply(asTriangular<Eigen::Lower>(root), normal).eval();
    }

    /** \returns the log-density at \a offset from the mean, or NotPositiveDefinite if the root is singular */
    template <typename Offset>
    [[nodiscard]] std::expected<Scalar, NumericError>
    logDensity(Eigen::MatrixBase<Offset> const & offset) const
    {
        return rootLogDensity<Eigen::Lower>(root, offset);
    }
};

/** The density of a propagated block at the centers of a grid's cells, from a triangular root of its covariance in
 * \a Triangle.
 */
template <typename Space_, typename Scalar_, Eigen::UpLoType Triangle>
class RootBlockDensity
{
    using MomentsType = Moments<Space_, Scalar_>;  ///< supplies the vector and matrix types

public:

    /** A density of nothing, to be assigned. */
    RootBlockDensity() = default;

    /** The density in \a space of mean \a mean and root \a factor, whose diagonal must have no zero. */
    RootBlockDensity(Space_ space, typename MomentsType::VectorType mean, typename MomentsType::MatrixType factor)
        : m_space{std::move(space)}
        , m_mean{std::move(mean)}
        , m_factor{std::move(factor)}
        , m_logPeak{
              Scalar_(-0.5) * scalarFromCount<Scalar_>(m_factor.rows()) * log2Pi<Scalar_>()
              - m_factor.diagonal().array().abs().log().sum()
          }
    {
        normalizeValues(m_space, m_mean);
    }

    /** \returns the mean */
    [[nodiscard]] typename MomentsType::VectorType const &
    mean() const
    {
        return m_mean;
    }

    /** \returns the squared Mahalanobis distance of \a value from the mean */
    [[nodiscard]] Scalar_
    squaredDistance(typename MomentsType::VectorType const & value) const
    {
        typename MomentsType::DifferenceVectorType whitened = Emrys::minus(m_space, value, m_mean);
        solveInPlace(m_factor.template triangularView<Triangle>(), whitened);
        return whitened.squaredNorm();
    }

    /** \returns the log-density at the mean */
    [[nodiscard]] Scalar_
    logPeak() const
    {
        return m_logPeak;
    }

private:

    Space_ m_space{};                             ///< the block's space
    typename MomentsType::VectorType m_mean{};    ///< the mean
    typename MomentsType::MatrixType m_factor{};  ///< the root
    Scalar_ m_logPeak = 0;                        ///< the log-density at the mean
};

/** RootBlockDensity of a block whose covariance is held as itself, from its Cholesky factor. */
template <typename Space_, typename Scalar_>
class CovarianceBlockDensity
{
    using Params = GaussianParams<Space_, Scalar_>;  ///< the block's %Gaussian

public:

    /** A density of nothing, to be assigned. */
    CovarianceBlockDensity() = default;

    /** The density of \a gaussian, which has been factorized. */
    explicit CovarianceBlockDensity(Params gaussian)
        : m_gaussian{std::move(gaussian)}
    {}

    /** \returns the mean */
    [[nodiscard]] typename Params::VectorType const &
    mean() const
    {
        return m_gaussian.mean();
    }

    /** \returns the squared Mahalanobis distance of \a value from the mean */
    [[nodiscard]] Scalar_
    squaredDistance(typename Params::VectorType const & value) const
    {
        return FactorizedGaussian::squaredMahalanobisDistance(m_gaussian, value);
    }

    /** \returns the log-density at the mean */
    [[nodiscard]] Scalar_
    logPeak() const
    {
        return FactorizedGaussian::logPeak(m_gaussian);
    }

private:

    Params m_gaussian;  ///< the block's %Gaussian, factorized
};

/** A whole state's propagation updated by the measurement a step() proposes by. */
template <typename Form>
struct ProposalUpdate
{
    Form posterior;                       ///< the whole state updated
    typename Form::Scalar logLikelihood;  ///< the measurement's log-likelihood under the propagation
};

/** The matrix over the whole state's differences by the rest's, \a Whole and \a Rest forms of the %Gaussian over
 * each: the transition's columns for the rest.
 */
template <typename Whole, typename Rest>
using RestColumnsOf = MatrixOf<
    typename Whole::Scalar,
    Whole::DifferenceDimensionAtCompileTime,
    Rest::DifferenceDimensionAtCompileTime,
    Whole::MaxDifferenceDimensionAtCompileTime,
    Rest::MaxDifferenceDimensionAtCompileTime>;

/** What a Rao-Blackwellized filter's propagation does in the form \a Form of the %Gaussian, over a whole state or, for
 * the functions that join and split, over any part of one. Declared for the forms with a PointForm.
 *
 * Each has \c Outcome, what a step of the whole state gives, \a Form where no step can fail and a \c std::expected of
 * it otherwise, \c OutcomeIn, what one gives whose factors are in the order PointForm::orderOf() gives, and \c Result,
 * what a propagation of the filter returns, \c void or a \c std::expected<void, NumericError> (decisions.md
 * [fallible-steps]); \c Noise, the process noise as the form adds it, made once for every point; and the functions that
 * the covariance form's specialization documents.
 */
template <typename Form>
struct RbForm;

/** The covariance form's steps, none of which can fail but its proposals'. */
template <Space Space_, RealScalar Scalar_>
struct RbForm<GaussianParams<Space_, Scalar_>>
{
    using Form = GaussianParams<Space_, Scalar_>;  ///< the form
    using MatrixType = typename Form::MatrixType;  ///< a matrix over its differences
    using Outcome = Form;                          ///< what a step of the whole state gives

    /// what a step of the whole state in the order \a Order gives
    template <typename Order>
    using OutcomeIn = Form;

    using Result = void;  ///< what a filter's propagation returns

    /// the density blockDensity() gives of the block that \a Split samples
    template <typename Split>
    using BlockDensity = CovarianceBlockDensity<typename Split::SampledSpace, Scalar_>;

    /** The process noise \c NoiseType, a covariance dense or diagonal, by reference. */
    template <typename NoiseType>
    struct Noise
    {
        NoiseType const & covariance;  ///< the noise

        /** \a noise, which outlives this */
        explicit Noise(NoiseType const & noise)
            : covariance{noise}
        {}
    };

    /** \returns the whole state in \a space propagated by \a method through \a f, its step as a function of the rest
     * given a point, over \a rest and the uncertain inputs \a inputs, with \a noise added. A form that holds factors
     * gives them in the order \a order, a StateOrder or PointForm::orderOf()'s, and a covariance is in the state's.
     */
    template <typename Method, typename F, typename Rest, typename NoiseType, typename Order, typename... Inputs>
    [[nodiscard]] static Outcome
    step(
        Method const & method,
        F const & f,
        Space_ const & space,
        GaussianParams<Rest, Scalar_> const & rest,
        Noise<NoiseType> const & noise,
        Order const & /*order*/,
        Inputs const &... inputs
    )
    {
        auto propagated = transformBy(method, f, space, rest, inputs...);
        propagated.setCovariance(plusCovariance(propagated.covarianceLower(), noise.covariance));
        return propagated;
    }

    /** \returns the whole state in \a space with mean \a mean propagated by an affine step whose transition's columns
     * for the rest are \a columns, over \a rest, with \a noise added: \f$ F_r P_r F_r^T + Q \f$, its factors in the
     * order \a order as step() gives them. Of the rest itself in place of a whole state, it is a step of the rest
     * alone.
     */
    template <typename Rest, typename NoiseType, typename Order>
    [[nodiscard]] static Outcome
    affineStep(
        Space_ const & space,
        typename Form::VectorType && mean,
        RestColumnsOf<Form, GaussianParams<Rest, Scalar_>> const & columns,
        GaussianParams<Rest, Scalar_> const & rest,
        Noise<NoiseType> const & noise,
        Order const & /*order*/
    )
    {
        using RestForm = GaussianParams<Rest, Scalar_>;
        using RestCross = MatrixOf<
            Scalar_,
            RestForm::DifferenceDimensionAtCompileTime,
            Form::DifferenceDimensionAtCompileTime,
            RestForm::MaxDifferenceDimensionAtCompileTime,
            Form::MaxDifferenceDimensionAtCompileTime>;
        // Only the stored lower triangle is guaranteed, so it is mirrored before the product.
        RestCross const cross =
            multiply(symmetricFromLower<typename RestForm::MatrixType>(rest.covarianceLower()), columns.transpose());
        MatrixType cov = multiply(columns, cross);
        internal::symmetrize(cov);
        cov += noise.covariance;
        return {space, std::move(mean), std::move(cov)};
    }

    /** \returns the marginal on the block that \a split samples of the whole state whose covariance is \a whole */
    template <typename Split>
    [[nodiscard]] static auto
    sampledMarginal(Split const & split, MatrixType const & whole)
    {
        using SampledMatrix = typename SplitMatrices<Split, Scalar_>::SampledMatrix;
        constexpr int P = SplitMatrices<Split, Scalar_>::P;
        BlockRows const rows = split.sampledDifferenceRows();
        return SampledCovariance<SampledMatrix>{
            SampledMatrix{blockOf<P, P>(whole, rows.start, rows.start, rows.size, rows.size)}
        };
    }

    /** \returns the log-density at \a offset from its mean of the block that \a split samples, under the whole state's
     * propagation \a propagated, whose conditioning is \a conditioning, as sampledMarginal()'s gives it
     */
    template <typename Split, typename Conditioning, typename Offset>
    [[nodiscard]] static std::expected<Scalar_, NumericError>
    sampledLogDensity(
        Split const & split,
        Form const & propagated,
        Conditioning const & /*conditioning*/,
        Eigen::MatrixBase<Offset> const & offset
    )
    {
        return sampledMarginal(split, propagated.covarianceLower()).logDensity(offset);
    }

    /** \returns the density of the block that \a split samples, whose mean is \a mean, under the whole state's
     * propagation \a propagated; or NotPositiveDefinite if the block's covariance is not positive definite
     */
    template <typename Split, typename Conditioning, typename Mean>
    [[nodiscard]] static auto
    blockDensity(Split const & split, Form const & propagated, Conditioning const & /*conditioning*/, Mean && mean)
        -> std::expected<BlockDensity<Split>, NumericError>
    {
        using Sampled = GaussianParams<typename Split::SampledSpace, Scalar_>;
        auto block = Sampled{
            split.sampledSpace(),
            typename Sampled::VectorType{std::forward<Mean>(mean)},
            sampledMarginal(split, propagated.covarianceLower()).covariance
        };
        if (auto const factorized = block.factorize(); !factorized)
        {
            return std::unexpected{factorized.error()};
        }
        return BlockDensity<Split>{std::move(block)};
    }

    /** \returns a copy of \a prior, a whole state's propagation, updated by \a measurement, or the update's error */
    template <typename M>
    [[nodiscard]] static std::expected<ProposalUpdate<Form>, NumericError>
    updated(Form const & prior, M const & measurement)
    {
        constexpr bool OneBranch = MeasuredUpdate<Form, M>::BranchCount == 1;
        static_assert(
            OneBranch,
            "a Rao-Blackwellized particle filter's step() proposes by a measurement with noise of one component"
        );
        if constexpr (OneBranch)
        {
            auto posterior = prior;
            auto const update = updateInPlace<true>(posterior, measurement);
            if (!update)
            {
                return std::unexpected{update.error()};
            }
            Scalar_ const logLikelihood = update->logLikelihood();
            return ProposalUpdate<Form>{std::move(posterior), logLikelihood};
        }
        else
        {
            return std::unexpected{NumericError::NotPositiveDefinite};
        }
    }

    /** Writes \a spread, a covariance, to \a matrix, square over its differences, for unpacked() to read. */
    template <typename Matrix>
    static void
    pack(Matrix && matrix, MatrixType const & spread)
    {
        matrix = spread;
    }

    /** \returns what pack() wrote to \a matrix */
    template <typename Matrix>
    [[nodiscard]] static MatrixType
    unpacked(Matrix const & matrix)
    {
        return MatrixType{matrix};
    }

    /** \returns the covariance of \a n differences known exactly, which place() fills by blocks */
    [[nodiscard]] static MatrixType
    zeroSpread(Eigen::Index n)
    {
        return MatrixType::Zero(n, n);
    }

    /** Writes \a part, the covariance of some of the differences, independent of the others, to its block of \a whole
     * from difference \a at
     */
    template <typename Part>
    static void
    place(MatrixType & whole, Eigen::Index at, Part const & part)
    {
        whole.block(at, at, part.rows(), part.cols()) = symmetricFromLower<Part>(part);
    }

    /** \returns the covariance \a covariance, of which the lower triangle is read, as the form holds one */
    template <typename Matrix>
    [[nodiscard]] static Matrix const &
    spreadOfCovariance(Matrix const & covariance)
    {
        // NOLINTNEXTLINE(bugprone-return-const-ref-from-parameter): the identity; callers hold the matrix
        return covariance;
    }

    /** \returns the covariance of this form's differences, the first of those of \a whole */
    template <typename Whole>
    [[nodiscard]] static MatrixType
    leading(Whole const & whole, Eigen::Index n)
    {
        return MatrixType{whole.topLeftCorner(n, n)};
    }
};

/** What the forms that hold factors share: a step that may fail, and a proposal updated in the form. */
template <typename Form_>
struct RootRbForm
{
    using Form = Form_;                                 ///< the form
    using Scalar = typename Form::Scalar;               ///< the scalar type
    using MatrixType = typename Form::MatrixType;       ///< a matrix over its differences
    using SpaceType = typename Form::SpaceType;         ///< its space
    using Outcome = std::expected<Form, NumericError>;  ///< what a step of the whole state gives

    /// what a step of the whole state whose factors are in the order \a Order gives
    template <typename Order>
    using OutcomeIn = std::
        conditional_t<std::is_same_v<Order, StateOrder>, Outcome, std::expected<SplitPropagation<Form>, NumericError>>;

    using Result = std::expected<void, NumericError>;  ///< what a filter's propagation returns

    /// the density blockDensity() gives of the block that \a Split samples
    template <typename Split>
    using BlockDensity = RootBlockDensity<typename Split::SampledSpace, Scalar, PointForm<Form>::FactorTriangle>;

    /** \returns the log-density at \a offset from its mean of the sampled block, by the triangular factor that
     * \a conditioning, the whole state's, holds
     */
    template <typename Split, typename Propagated, typename Conditioning, typename Offset>
    [[nodiscard]] static std::expected<Scalar, NumericError>
    sampledLogDensity(
        Split const & /*split*/,
        Propagated const & /*propagated*/,
        Conditioning const & conditioning,
        Eigen::MatrixBase<Offset> const & offset
    )
    {
        return rootLogDensity<PointForm<Form>::FactorTriangle>(conditioning.factor, offset);
    }

    /** \returns the density of the block that \a split samples, whose mean is \a mean, by the triangular factor that
     * \a conditioning holds; or NotPositiveDefinite if the factor is singular
     */
    template <typename Split, typename Propagated, typename Conditioning, typename Mean>
    [[nodiscard]] static auto
    blockDensity(
        Split const & split,
        Propagated const & /*propagated*/,
        Conditioning const & conditioning,
        Mean && mean
    ) -> std::expected<BlockDensity<Split>, NumericError>
    {
        if (!conditioning.factor.allFinite())
        {
            return std::unexpected{NumericError::NonFinite};
        }
        if ((conditioning.factor.diagonal().array() == Scalar(0)).any())
        {
            return std::unexpected{NumericError::NotPositiveDefinite};
        }
        return BlockDensity<Split>{
            split.sampledSpace(),
            typename Moments<typename Split::SampledSpace, Scalar>::VectorType{std::forward<Mean>(mean)},
            conditioning.factor
        };
    }

    /** \returns a copy of \a prior, a whole state's propagation, updated in its form by \a measurement, or the update's
     * error
     */
    template <typename M>
    [[nodiscard]] static std::expected<ProposalUpdate<Form>, NumericError>
    updated(Form const & prior, M const & measurement)
    {
        auto posterior = prior;
        auto const update = updateInPlace<true>(posterior, measurement);
        if (!update)
        {
            return std::unexpected{update.error()};
        }
        Scalar const logLikelihood = update->logLikelihood();
        return ProposalUpdate<Form>{std::move(posterior), logLikelihood};
    }

protected:

    /** \returns the moments of the step that step() takes by a method with no root form, through the covariance of
     * \a rest: a GaussianParams over \a space, the process noise \a noise added
     */
    template <typename Method, typename F, typename RestForm, typename Noise, typename... Inputs>
    [[nodiscard]] static GaussianParams<SpaceType, Scalar>
    throughMoments(
        Method const & method,
        F const & f,
        SpaceType const & space,
        RestForm const & rest,
        Noise const & noise,
        Inputs const &... inputs
    )
    {
        using RestSpace = typename RestForm::SpaceType;
        auto const prior = GaussianParams<RestSpace, Scalar>{
            rest.space(),
            rest.mean(),
            PointForm<RestForm>::covarianceOf(PointForm<RestForm>::spreadOf(rest))
        };
        auto propagated = transformBy(method, f, space, prior, inputs...);
        propagated.setCovariance(plusCovariance(propagated.covarianceLower(), noise));
        return propagated;
    }
};

/** The square-root form's steps: the propagated root triangularized from the rest's root and the noise's (decisions.md
 * [gaussian-forms]).
 */
template <Space Space_, RealScalar Scalar_>
struct RbForm<SqrtGaussianParams<Space_, Scalar_>> : RootRbForm<SqrtGaussianParams<Space_, Scalar_>>
{
    using Base = RootRbForm<SqrtGaussianParams<Space_, Scalar_>>;  ///< what the forms of factors share
    using typename Base::Form;
    using typename Base::MatrixType;
    using typename Base::Outcome;

    /** The process noise \c NoiseType, with its root. */
    template <typename NoiseType>
    struct Noise
    {
        NoiseType const & covariance;  ///< the noise
        MatrixType root;               ///< a root of it

        /** \a noise, which outlives this, factored here */
        explicit Noise(NoiseType const & noise)
            : covariance{noise}
            , root{defaultRoot(denseCovariance<MatrixType>(noise))}
        {}
    };

    /** \returns the whole state propagated as the covariance form's step() propagates it, with its root triangularized
     * (stepRootThrough()), or NotPositiveDefinite where a negative center weight leaves its covariance indefinite
     */
    template <typename Method, typename F, typename Rest, typename NoiseType, typename Order, typename... Inputs>
    [[nodiscard]] static typename Base::template OutcomeIn<Order>
    step(
        Method const & method,
        F const & f,
        Space_ const & space,
        SqrtGaussianParams<Rest, Scalar_> const & rest,
        Noise<NoiseType> const & noise,
        Order const & order,
        Inputs const &... inputs
    )
    {
        auto whole = Form{space};
        // Generic, so that only a branch that calls it instantiates the propagation through the moments.
        auto const throughMoments = [&](auto const &...) -> std::expected<void, GaussianError> {
            auto const moments = Base::throughMoments(method, f, space, rest, noise.covariance, inputs...);
            MatrixType covariance = symmetricFromLower<MatrixType>(moments.covarianceLower());
            order.orderSymmetric(covariance);
            whole.setMean(moments.mean());
            whole.setRoot(lowerTriangularRoot(defaultRoot(covariance)));
            return {};
        };
        auto const stepped = stepRootThrough(
            method,
            f,
            RootInput<Rest, Scalar_>{rest.space(), rest.mean(), rest.root()},
            noise.root,
            noise.covariance,
            whole,
            throughMoments,
            order,
            inputs...
        );
        if (!stepped)
        {
            return std::unexpected{stepped.error()};
        }
        return typename Base::template OutcomeIn<Order>{std::in_place, std::move(whole)};
    }

    /** \returns the whole state propagated as the covariance form's affineStep() propagates it, with the root
     * \f$ \mathrm{tri}([\,F_r S_r \;\; G\,]) \f$, \f$ G \f$ the noise's root
     */
    template <typename Rest, typename NoiseType, typename Order>
    [[nodiscard]] static typename Base::template OutcomeIn<Order>
    affineStep(
        Space_ const & space,
        typename Form::VectorType && mean,
        RestColumnsOf<Form, SqrtGaussianParams<Rest, Scalar_>> const & columns,
        SqrtGaussianParams<Rest, Scalar_> const & rest,
        Noise<NoiseType> const & noise,
        Order const & order
    )
    {
        using RestForm = SqrtGaussianParams<Rest, Scalar_>;
        constexpr int N = Form::DifferenceDimensionAtCompileTime;
        constexpr int NMax = Form::MaxDifferenceDimensionAtCompileTime;
        using Stacked = MatrixOf<
            Scalar_,
            N,
            sizeSum<RestForm::DifferenceDimensionAtCompileTime, N>,
            NMax,
            sizeSum<RestForm::MaxDifferenceDimensionAtCompileTime, NMax>>;
        Eigen::Index const n = columns.rows();
        Eigen::Index const r = columns.cols();
        Stacked stacked(n, r + n);
        stacked.leftCols(r).noalias() = multiply(columns, asTriangular<Eigen::Lower>(rest.root()));
        stacked.rightCols(n) = noise.root;
        order.orderRows(stacked);
        return typename Base::template OutcomeIn<Order>{
            std::in_place,
            Form{space, std::move(mean), lowerTriangularRoot(stacked)}
        };
    }

    /** \returns the marginal on the block that \a split samples of the whole state whose root is \a whole, its rows
     * triangularized unless they are the first
     */
    template <typename Split>
    [[nodiscard]] static auto
    sampledMarginal(Split const & split, MatrixType const & whole)
    {
        using Types = SplitMatrices<Split, Scalar_>;
        using SampledMatrix = typename Types::SampledMatrix;
        BlockRows const rows = split.sampledDifferenceRows();
        if (rows.start == 0)
        {
            return SampledRoot<SampledMatrix>{
                SampledMatrix{blockOf<Types::P, Types::P>(whole, 0, 0, rows.size, rows.size)}
            };
        }
        typename Types::SampledRows const sampled = whole.middleRows(rows.start, rows.size);
        return SampledRoot<SampledMatrix>{SampledMatrix{lowerTriangularRoot(sampled)}};
    }

    /** Writes the root \a spread to \a matrix, for unpacked() to read. */
    template <typename Matrix>
    static void
    pack(Matrix && matrix, MatrixType const & spread)
    {
        matrix = spread;
    }

    /** \returns what pack() wrote to \a matrix */
    template <typename Matrix>
    [[nodiscard]] static MatrixType
    unpacked(Matrix const & matrix)
    {
        return MatrixType{matrix};
    }

    /** \returns the root of \a n differences known exactly, which place() fills by blocks */
    [[nodiscard]] static MatrixType
    zeroSpread(Eigen::Index n)
    {
        return MatrixType::Zero(n, n);
    }

    /** Writes \a part, the root of some of the differences, independent of the others, to its block of \a whole from
     * difference \a at
     */
    template <typename Part>
    static void
    place(MatrixType & whole, Eigen::Index at, Part const & part)
    {
        whole.block(at, at, part.rows(), part.cols()) = part;
    }

    /** \returns the lower-triangular root of \a covariance, of which the lower triangle is read */
    template <typename Matrix>
    [[nodiscard]] static auto
    spreadOfCovariance(Matrix const & covariance)
    {
        return lowerRootOfCovariance(covariance);
    }

    /** \returns the root of this form's differences, the first of those of \a whole */
    template <typename Whole>
    [[nodiscard]] static MatrixType
    leading(Whole const & whole, Eigen::Index n)
    {
        return MatrixType{whole.topLeftCorner(n, n)};
    }
};

/** The U-D form's steps: the propagated factors by modifiedWeightedGramSchmidt() of the rest's and the noise's
 * (decisions.md [gaussian-forms]).
 */
template <Space Space_, RealScalar Scalar_>
struct RbForm<UdGaussianParams<Space_, Scalar_>> : RootRbForm<UdGaussianParams<Space_, Scalar_>>
{
    using Base = RootRbForm<UdGaussianParams<Space_, Scalar_>>;  ///< what the forms of factors share
    using typename Base::Form;
    using typename Base::MatrixType;
    using typename Base::Outcome;
    using Spread = typename Form::UdType;  ///< \f$ U \f$ and \f$ D \f$

    /** The process noise \c NoiseType, with its weighted columns. */
    template <typename NoiseType>
    struct Noise
    {
        NoiseType const & covariance;         ///< the noise
        WeightedColumns<MatrixType> columns;  ///< its columns and their weights

        /** \a noise, which outlives this, factored here */
        explicit Noise(NoiseType const & noise)
            : covariance{noise}
            , columns{weightedColumnsOfNoise<MatrixType>(noise)}
        {}
    };

    /** \returns the whole state propagated as the covariance form's step() propagates it, by stepUdThrough(), or
     * NotPositiveDefinite where a negative center weight leaves its covariance indefinite
     */
    template <typename Method, typename F, typename Rest, typename NoiseType, typename Order, typename... Inputs>
    [[nodiscard]] static typename Base::template OutcomeIn<Order>
    step(
        Method const & method,
        F const & f,
        Space_ const & space,
        UdGaussianParams<Rest, Scalar_> const & rest,
        Noise<NoiseType> const & noise,
        Order const & order,
        Inputs const &... inputs
    )
    {
        auto whole = Form{space};
        // Generic, so that only a branch that calls it instantiates the propagation through the moments.
        auto const throughMoments = [&](auto const &...) -> std::expected<void, GaussianError> {
            auto const moments = Base::throughMoments(method, f, space, rest, noise.covariance, inputs...);
            MatrixType covariance = symmetricFromLower<MatrixType>(moments.covarianceLower());
            order.orderSymmetric(covariance);
            whole.setMean(moments.mean());
            whole.setUd(udFactorsOf(covariance));
            return {};
        };
        auto const stepped =
            stepUdThrough(method, f, rest, noise.columns, noise.covariance, whole, throughMoments, order, inputs...);
        if (!stepped)
        {
            return std::unexpected{stepped.error()};
        }
        return typename Base::template OutcomeIn<Order>{std::in_place, std::move(whole)};
    }

    /** \returns the whole state propagated as the covariance form's affineStep() propagates it, with the factors of
     * \f$ F_r U_r D_r U_r^T F_r^T + Q \f$
     */
    template <typename Rest, typename NoiseType, typename Order>
    [[nodiscard]] static typename Base::template OutcomeIn<Order>
    affineStep(
        Space_ const & space,
        typename Form::VectorType && mean,
        RestColumnsOf<Form, UdGaussianParams<Rest, Scalar_>> const & columns,
        UdGaussianParams<Rest, Scalar_> const & rest,
        Noise<NoiseType> const & noise,
        Order const & order
    )
    {
        using RestForm = UdGaussianParams<Rest, Scalar_>;
        constexpr int N = Form::DifferenceDimensionAtCompileTime;
        constexpr int NMax = Form::MaxDifferenceDimensionAtCompileTime;
        constexpr int Cols = sizeSum<RestForm::DifferenceDimensionAtCompileTime, N>;
        constexpr int MaxCols = sizeSum<RestForm::MaxDifferenceDimensionAtCompileTime, NMax>;
        Eigen::Index const n = columns.rows();
        Eigen::Index const r = columns.cols();
        MatrixOf<Scalar_, N, Cols, NMax, MaxCols> stacked(n, r + n);
        stacked.leftCols(r).noalias() = multiply(columns, asTriangular<Eigen::Upper>(rest.unitUpper()));
        stacked.rightCols(n) = noise.columns.columns;
        MatrixOf<Scalar_, Cols, 1, MaxCols, 1> weights(r + n);
        weights.head(r) = rest.diagonal();
        weights.tail(n) = noise.columns.weights;
        order.orderRows(stacked);
        return typename Base::template OutcomeIn<Order>{
            std::in_place,
            Form{space, std::move(mean), modifiedWeightedGramSchmidt(stacked, weights)}
        };
    }

    /** \returns the marginal on the block that \a split samples of the whole state whose factors are \a whole: the
     * block's rows of \f$ U D^{1/2} \f$ triangularized
     */
    template <typename Split>
    [[nodiscard]] static auto
    sampledMarginal(Split const & split, Spread const & whole)
    {
        using Types = SplitMatrices<Split, Scalar_>;
        using SampledMatrix = typename Types::SampledMatrix;
        BlockRows const rows = split.sampledDifferenceRows();
        typename Types::SampledRows const sampled =
            whole.unitUpper.middleRows(rows.start, rows.size) * whole.diagonal.cwiseSqrt().asDiagonal();
        return SampledRoot<SampledMatrix>{SampledMatrix{lowerTriangularRoot(sampled)}};
    }

    /** Writes the factors \a spread to \a matrix, for unpacked() to read: \f$ U \f$, with \f$ D \f$ in place of the
     * ones on its diagonal.
     */
    template <typename Matrix>
    static void
    pack(Matrix && matrix, Spread const & spread)
    {
        matrix = spread.unitUpper;
        matrix.diagonal() = spread.diagonal;
    }

    /** \returns what pack() wrote to \a matrix */
    template <typename Matrix>
    [[nodiscard]] static Spread
    unpacked(Matrix const & matrix)
    {
        auto spread = Spread{MatrixType{matrix}, typename Spread::DiagonalType{matrix.diagonal()}};
        spread.unitUpper.diagonal().setOnes();
        return spread;
    }

    /** \returns the factors of \a n differences known exactly, which place() fills by blocks */
    [[nodiscard]] static Spread
    zeroSpread(Eigen::Index n)
    {
        return Spread{MatrixType::Identity(n, n), Spread::DiagonalType::Zero(n)};
    }

    /** Writes \a part, the factors of some of the differences, independent of the others, to its block of \a whole from
     * difference \a at
     */
    template <typename Part>
    static void
    place(Spread & whole, Eigen::Index at, Part const & part)
    {
        Eigen::Index const n = part.diagonal.size();
        whole.unitUpper.block(at, at, n, n) = part.unitUpper;
        whole.diagonal.segment(at, n) = part.diagonal;
    }

    /** \returns the factors of \a covariance, of which the lower triangle is read */
    template <typename Matrix>
    [[nodiscard]] static auto
    spreadOfCovariance(Matrix const & covariance)
    {
        return udFactorsOf(covariance);
    }

    /** \returns the factors of this form's differences, the first of those of \a whole: their rows of \f$ U \f$, with
     * the weights \f$ D \f$, factored again
     */
    template <typename Whole>
    [[nodiscard]] static Spread
    leading(Whole const & whole, Eigen::Index n)
    {
        using Matrix = std::remove_cvref_t<decltype(whole.unitUpper)>;
        MatrixOf<
            Scalar_,
            Form::DifferenceDimensionAtCompileTime,
            Matrix::ColsAtCompileTime,
            Form::MaxDifferenceDimensionAtCompileTime,
            Matrix::MaxColsAtCompileTime>
            rows = whole.unitUpper.topRows(n);
        auto factors = modifiedWeightedGramSchmidt(rows, whole.diagonal);
        return Spread{MatrixType{std::move(factors.unitUpper)}, std::move(factors.diagonal)};
    }
};

/** The process noise \a Noise as RbForm of the whole state's form \a Whole adds it. */
template <typename Whole, typename Noise>
using WholeNoise = typename RbForm<Whole>::template Noise<Noise>;

/** \returns the process noise \a noise, which outlives the result, as the whole state's form \a Whole adds it */
template <typename Whole, typename Noise>
[[nodiscard]] WholeNoise<Whole, Noise>
wholeNoise(Noise const & noise)
{
    return WholeNoise<Whole, Noise>{noise};
}

}  // namespace Emrys::internal
