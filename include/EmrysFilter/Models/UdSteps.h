#pragma once

/** \file
 * The steps of a filter over the U-D form of the %Gaussian, UdGaussianParams (decisions.md [gaussian-forms]), which
 * KalmanRecursion runs as it runs FormSteps.h's for the other forms: the update, which folds a measurement's
 * linearization in one scalar at a time by biermanUpdate(), and the propagation, which factorizes the propagated
 * covariance by modifiedWeightedGramSchmidt(), neither forming a covariance. Read Reduction.h next.
 */

#include <cstddef>
#include <expected>
#include <functional>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Core/UdFactorization.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/Roots.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/Linearization.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Spaces/Indexing.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

namespace internal
{

/** A covariance \f$ C \,\mathrm{diag}(w)\, C^T \f$ as the columns \f$ C \f$ and their weights \f$ w \f$, none
 * negative: what modifiedWeightedGramSchmidt() takes beside the columns of a prior.
 */
template <typename Matrix>
struct WeightedColumns
{
    Matrix columns;                                    ///< \f$ C \f$
    typename UdFactors<Matrix>::DiagonalType weights;  ///< \f$ w \f$
};

/** \returns the covariance \a covariance, of which only the lower triangle is read, as WeightedColumns: its factors
 * \f$ U \f$ and \f$ D \f$ by udFactorize(), with no square root taken, or, for a covariance that rounding has left
 * with a negative pivot, as that of a noise with a noiseless direction can be, its pivoted root (roots::Pivoted)
 * with unit weights. It never fails, as defaultRoot() never does.
 */
template <typename Matrix>
[[nodiscard]] WeightedColumns<Matrix>
weightedColumnsOf(Matrix const & covariance)
{
    using Weights = typename UdFactors<Matrix>::DiagonalType;
    if (auto factors = udFactorize(covariance))
    {
        return {std::move(factors->unitUpper), std::move(factors->diagonal)};
    }
    return {Matrix{roots::Pivoted{}.root(covariance)}, Weights::Ones(covariance.rows())};
}

/** \returns the process noise \a noise, a covariance held as a dense matrix of which the lower triangle is read or
 * as a diagonal, as WeightedColumns of the dense \a Matrix: a diagonal's are the identity weighted by its variances,
 * its own U-D factors, with nothing to factorize (decisions.md [diagonal-noise]), and a dense one's
 * weightedColumnsOf() gives.
 */
template <typename Matrix, typename Noise>
[[nodiscard]] WeightedColumns<Matrix>
weightedColumnsOfNoise(Noise const & noise)
{
    if constexpr (DiagonalExpression<Noise>)
    {
        Eigen::Index const n = noise.rows();
        return {Matrix::Identity(n, n), noise.diagonal()};
    }
    else
    {
        return weightedColumnsOf(symmetricFromLower<Matrix>(noise));
    }
}

/** \returns whether every entry of \a matrix below its diagonal is zero: whether a covariance of which only the lower
 * triangle is read is diagonal, and so its own U-D factors.
 */
template <typename Matrix>
[[nodiscard]] bool
hasZeroStrictLower(Matrix const & matrix)
{
    for (Eigen::Index j = 0; j < matrix.cols(); ++j)
    {
        for (Eigen::Index i = j + 1; i < matrix.rows(); ++i)
        {
            if (matrix(i, j) != typename Matrix::Scalar(0))
            {
                return false;
            }
        }
    }
    return true;
}

/** \returns the factors \f$ U \f$ and \f$ D \f$ of \a covariance, of which only the lower triangle is read: by
 * udFactorize(), or from the WeightedColumns of weightedColumnsOf() where that fails. It never fails.
 */
template <typename Matrix>
[[nodiscard]] UdFactors<Matrix>
udFactorsOf(Matrix const & covariance)
{
    using Weights = typename UdFactors<Matrix>::DiagonalType;
    if (auto factors = udFactorize(covariance))
    {
        return std::move(*factors);
    }
    Matrix root = roots::Pivoted{}.root(covariance);
    return modifiedWeightedGramSchmidt(root, Weights::Ones(covariance.rows()));
}

/** The U-D form \a state as the first input of a step that is linearized, an UncertainInput whose covariance the
 * linearization does not read: the Jacobian's block at it multiplies \f$ U \f$, and the covariance is formed only
 * if a method asks for it.
 */
template <Space Space_, RealScalar Scalar_>
class UdInput
{
public:

    using Scalar = Scalar_;                               ///< the scalar type
    using SpaceType = Space_;                             ///< the space the values live in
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

    /** The input that reads \a state, which must outlive it. */
    explicit UdInput(UdGaussianParams<Space_, Scalar_> const & state)
        : m_state{state}
    {}

    /** \returns the space */
    [[nodiscard]] Space_ const &
    space() const
    {
        return m_state.get().space();
    }

    /** \returns the mean */
    [[nodiscard]] VectorType const &
    mean() const
    {
        return m_state.get().mean();
    }

    /** \returns the covariance \f$ U D U^T \f$, formed on request */
    [[nodiscard]] MatrixType
    covarianceLower() const
    {
        return *(m_state.get().covariance());
    }

    /** \returns the number of coordinates of the mean */
    [[nodiscard]] Eigen::Index
    valueDimension() const
    {
        return m_state.get().valueDimension();
    }

    /** \returns the number of difference coordinates */
    [[nodiscard]] Eigen::Index
    differenceDimension() const
    {
        return m_state.get().differenceDimension();
    }

private:

    std::reference_wrapper<UdGaussianParams<Space_, Scalar_> const> m_state;  ///< the state read
};

/** Folds the linearization \a linearization of a measurement into the U-D form \a state (decisions.md
 * [gaussian-forms]), one scalar at a time. The noise \f$ S_0 = U_R D_R U_R^T \f$ is factorized by udFactorize(),
 * and the measurement \f$ r = H \delta + v \f$ multiplied by \f$ U_R^{-1} \f$, which leaves its components with the
 * independent variances \f$ D_R \f$ (\ref Ramos2022 "Ramos et al. (2022)", Appendix III.D); a diagonal noise is its
 * own factors, so neither is done for one, and a noise diagonal by type (decisions.md [diagonal-noise]) leaves
 * \f$ H \f$ and \f$ r \f$ to be read where they are, uncopied. Each row
 * \f$ h_i \f$ of \f$ U_R^{-1} H \f$ is then folded into the factors by biermanUpdate()
 * (\ref Bierman1977 "Bierman (1977)", as given in \ref Thornton1976 "Thornton (1976)", Section 2.5), which gives
 * the variance \f$ \alpha_i \f$ of the scalar's innovation and the gain \f$ \bar K_i / \alpha_i \f$, and the step
 * of the mean accumulates as \f$ \delta \leftarrow \delta + \bar K_i e_i / \alpha_i \f$ with
 * \f$ e_i = (U_R^{-1} r)_i - h_i \delta \f$, the scalar's innovation given those before it. No covariance is
 * formed, no square root is taken, and no entry of \f$ D \f$ becomes negative. The mean then moves by
 * \f$ \delta \f$ and the factors are carried to the new mean by the carry \a Carry's \f$ G \f$ (carryJacobian(),
 * Emrys::carries), by default the reset Jacobian [covariance-reset], as modifiedWeightedGramSchmidt() of
 * \f$ G U \f$ with the weights \f$ D \f$, which gives the covariance form's carried \f$ G P^+ G^T \f$. \f$ H \f$ and
 * \f$ S_0 \f$ are the statistical linearization of whatever method made them [covariance-update-forms]. With
 * \a kept, optional factors, the posterior's factors are those where it holds them, before the carry: the factors
 * of the linearization at the prior that an Iterated update under keepsPriorJacobian carries over the whole step
 * (foldedAtPrior()), while the mean moves by \f$ \delta \f$ of this linearization.
 *
 * The scalars' innovations are independent, so the update's NIS is \f$ \sum_i e_i^2 / \alpha_i \f$ and the
 * log-determinant of the innovation's covariance \f$ \sum_i \log \alpha_i \f$, \f$ U_R \f$ having determinant one.
 * The covariance reported with them, \f$ (H U) D (H U)^T + S_0 \f$, is formed for the report alone, and only its
 * lower triangle, the part an Innovation reads; its upper triangle holds \f$ S_0 \f$'s. The factors
 * are updated where \a state holds them, from one copy of the prior's that is put back if a scalar fails or
 * \a accept, an acceptor (see AcceptEvery), refuses the update on its NIS, so \a state is changed only by an
 * accepted update (decisions.md [update-outcomes]).
 *
 * With blocks \a considered, the consider update [consider-states]. Zeroing each scalar's gain at the considered
 * rows would not give it: the scalars after the first would see the prior's \f$ P_{cc} \f$ where the full update's
 * scalars see it reduced. So the scalars are folded as for the full update, for the statistics, and the gain of the
 * whole measurement in its decorrelated coordinates, \f$ K \f$ with \f$ \delta = K U_R^{-1} r \f$, accumulates
 * beside them as \f$ K \leftarrow (I - g_i h_i^T) K + g_i e_i^T \f$ with \f$ g_i = \bar K_i / \alpha_i \f$. Its
 * rows at the considered blocks are zeroed, giving \f$ \tilde K \f$; the mean moves by
 * \f$ \tilde K U_R^{-1} r \f$, and since \f$ \tilde K \f$ is not optimal, the posterior factors are the Joseph
 * form's, \f$ (I - \tilde K H') P (I - \tilde K H')^T + \tilde K D_R \tilde K^T \f$ with \f$ H' = U_R^{-1} H \f$,
 * by modifiedWeightedGramSchmidt() of \f$ [\,(I - \tilde K H') U \;\; \tilde K\,] \f$ with the weights
 * \f$ (D, D_R) \f$ from the prior's factors: positive semidefinite by construction, with \f$ U \f$'s rows and zeros
 * at the considered blocks, so \f$ P_{cc} \f$ stays the prior's to rounding.
 *
 * \returns the update with its one branch, not accepted, with \a state unchanged, if \a accept refused it; or,
 *          with \a state unchanged, GaussianError::NotPositiveDefinite if a scalar's innovation has no variance,
 *          which makes the innovation covariance singular (decisions.md [innovation-cholesky]), or the
 *          NumericError of udFactorize() if \f$ S_0 \f$ has no factorization: a noise must be positive
 *          semidefinite, and a singular one must have its zero pivots exact, as a noiseless scalar has
 */
template <
    typename Carry = carries::Reset,
    bool Statistics = true,
    typename Space,
    typename Scalar,
    typename MeasurementSpace,
    typename Noise,
    typename Accept = AcceptEvery,
    std::size_t K = 0,
    typename Kept = std::monostate>
[[nodiscard]] std::expected<FilterUpdate<MeasurementSpace, 1, Scalar>, GaussianError>
foldIntoUd(
    UdGaussianParams<Space, Scalar> & state,
    MeasurementLinearization<Space, MeasurementSpace, Scalar, Noise> const & linearization,
    Accept const & accept = {},
    ConsideredRows<K> const & considered = {},
    Kept const & kept = {}
)
{
    using Form = UdGaussianParams<Space, Scalar>;
    using Linearization = MeasurementLinearization<Space, MeasurementSpace, Scalar, Noise>;
    using InnovationGaussian = GaussianParams<MeasurementSpace, Scalar>;
    using Jacobian = typename Linearization::JacobianMatrix;
    using Difference = typename Form::DifferenceVectorType;
    constexpr bool Considers = K > 0;
    // The NIS and log-determinant, where the caller reads them or an acceptor asks for the NIS; otherwise the
    // Innovation computes them from S if they are asked for, as the covariance form's does.
    constexpr bool KeepsStatistics = Statistics || acceptsByNis<Accept>;
    constexpr int N = Form::DifferenceDimensionAtCompileTime;
    constexpr int NMax = Form::MaxDifferenceDimensionAtCompileTime;
    constexpr int M = Jacobian::RowsAtCompileTime;
    constexpr int MMax = Jacobian::MaxRowsAtCompileTime;
    // The gain of the whole measurement in its decorrelated coordinates, which the consider update zeroes rows of;
    // nothing for the full update.
    using WholeGain = std::conditional_t<Considers, MatrixOf<Scalar, N, M, NMax, MMax>, std::monostate>;
    auto const & space = state.space();
    Eigen::Index const n = state.differenceDimension();
    Eigen::Index const m = linearization.residual.size();

    // The rows and the residual folded in: U_R^{-1} H and U_R^{-1} r, copies to solve in, or H and r themselves where
    // the noise is diagonal by type, U_R = I [diagonal-noise].
    constexpr bool DiagonalNoise = DiagonalExpression<Noise>;
    using InnovationVector = typename Linearization::InnovationVector;
    using Rows = std::conditional_t<DiagonalNoise, Jacobian const &, Jacobian>;
    using Residual = std::conditional_t<DiagonalNoise, InnovationVector const &, InnovationVector>;
    Rows rows = linearization.jacobian;
    Residual residual = linearization.residual;
    InnovationVector noiseVariances = linearization.noise.diagonal();
    // A diagonal noise's variances, checked as udFactorize() checks its pivots: the error, or nothing.
    auto const varianceError = [&]() -> std::optional<GaussianError> {
        for (Eigen::Index j = m - 1; j >= 0; --j)
        {
            if (!isFinite(noiseVariances(j)))
            {
                return GaussianError::NonFinite;
            }
            if (noiseVariances(j) < Scalar(0))
            {
                return GaussianError::NotPositiveDefinite;
            }
        }
        return std::nullopt;
    };
    if constexpr (DiagonalNoise)
    {
        if (auto const error = varianceError())
        {
            return std::unexpected{*error};
        }
    }
    else if (internal::hasZeroStrictLower(linearization.noise))
    {
        // A dense noise that is diagonal, as independent readings have, is its own factors, U_R = I, which leaves H
        // and r as they are: the factorization and the solves are skipped for the same result.
        if (auto const error = varianceError())
        {
            return std::unexpected{*error};
        }
    }
    else
    {
        auto const noise = udFactorize(linearization.noise);
        if (!noise)
        {
            return std::unexpected{noise.error()};
        }
        auto const noiseUpper = noise->unitUpper.template triangularView<Eigen::UnitUpper>();
        internal::solveInPlace(noiseUpper, rows);
        internal::solveInPlace(noiseUpper, residual);
        noiseVariances = noise->diagonal;
    }

    // The prior's factors, which the report and the consider update read and a failure or refusal puts back; the
    // scalars are folded into the state's own.
    typename Form::UdType const prior = state.ud();
    auto & factors = UdAccess::factors(state);
    Difference step = Difference::Zero(n);
    Difference gain(n);
    Difference coefficients(n);
    auto statistics = InnovationStatistics<Scalar>{Scalar(0), Scalar(0)};
    auto wholeGain = internal::uninitialized<WholeGain>();
    if constexpr (Considers)
    {
        wholeGain = WholeGain::Zero(n, m);
    }
    for (Eigen::Index i = 0; i < m; ++i)
    {
        coefficients = rows.row(i).transpose();
        Scalar const innovation = residual(i) - coefficients.dot(step);
        Scalar const variance = biermanUpdate(factors, coefficients, noiseVariances(i), gain);
        if (!isFinite(variance))
        {
            factors = prior;
            return std::unexpected{GaussianError::NonFinite};
        }
        if (!(variance > Scalar(0)))
        {
            factors = prior;
            return std::unexpected{GaussianError::NotPositiveDefinite};
        }
        if constexpr (KeepsStatistics)
        {
            statistics.nis += innovation * innovation / variance;
            statistics.logDeterminant += Eigen::numext::log(variance);
        }
        step += gain * (innovation / variance);
        if constexpr (Considers)
        {
            // The step so far is wholeGain times the decorrelated residual: (I - g h^T) of what it was, plus g times
            // this scalar's residual.
            Difference const scalarGain = gain / variance;
            MatrixOf<Scalar, 1, M, 1, MMax> const projected = coefficients.transpose() * wholeGain;
            wholeGain.noalias() -= scalarGain * projected;
            wholeGain.col(i) += scalarGain;
        }
    }
    if constexpr (Considers)
    {
        // The consider update [consider-states]: the whole gain's rows at the considered blocks zeroed, and the
        // Joseph form's factors from the prior's, which replace the full update's.
        zeroConsideredRows(wholeGain, considered);
        step.noalias() = wholeGain * residual;
        using Stacked = MatrixOf<Scalar, N, sizeSum<N, M>, NMax, sizeSum<NMax, MMax>>;
        using StackedWeights = MatrixOf<Scalar, sizeSum<N, M>, 1, sizeSum<NMax, MMax>, 1>;
        Stacked stacked(n, n + m);
        stacked.leftCols(n) = prior.unitUpper;
        stacked.leftCols(n).noalias() -=
            multiply(wholeGain, multiply(rows, asTriangular<Eigen::Upper>(prior.unitUpper)));
        stacked.rightCols(m) = wholeGain;
        StackedWeights weights(n + m);
        weights.head(n) = prior.diagonal;
        weights.tail(m) = noiseVariances;
        factors = modifiedWeightedGramSchmidt(stacked, weights);
    }

    // The innovation's covariance from the prior's factors, for the report: S = R + (H U) D (H U)^T, of which only
    // the lower triangle is read (Innovation), so only it is formed, each entry a dot product of two columns of
    // (H U)^T.
    using Projected = typename Eigen::Transpose<Jacobian>::PlainObject;
    Projected const projected =
        multiply(linearization.jacobian, asTriangular<Eigen::Upper>(prior.unitUpper)).transpose();
    Projected const scaled = prior.diagonal.asDiagonal() * projected;
    typename InnovationGaussian::MatrixType innovationCov = linearization.noise;
    for (Eigen::Index j = 0; j < m; ++j)
    {
        for (Eigen::Index i = j; i < m; ++i)
        {
            innovationCov(i, j) += scaled.col(i).dot(projected.col(j));
        }
    }
    if constexpr (acceptsByNis<Accept>)
    {
        if (!accept(statistics.nis, m))
        {
            factors = prior;
            return oneBranch(
                Innovation<MeasurementSpace, Scalar>{linearization.residual, std::move(innovationCov), statistics},
                false
            );
        }
    }

    // setMean() records the change of the factors too, as UdAccess asks.
    typename Form::VectorType const start = state.mean();
    if constexpr (!std::is_same_v<Kept, std::monostate>)
    {
        if (kept)
        {
            factors = *kept;
        }
    }
    if constexpr (foldCarries<Carry, Space>)
    {
        auto const g = carryJacobian<Carry>(space, start, step);
        typename Form::MatrixType carried = multiply(g, asTriangular<Eigen::Upper>(factors.unitUpper));
        state.setUd(modifiedWeightedGramSchmidt(carried, factors.diagonal));
    }
    state.setMean(Emrys::plus(space, start, step));
    auto const reported = [&]() -> std::optional<InnovationStatistics<Scalar>> {
        if constexpr (KeepsStatistics)
        {
            return statistics;
        }
        else
        {
            return std::nullopt;
        }
    }();
    return oneBranch(Innovation<MeasurementSpace, Scalar>{linearization.residual, std::move(innovationCov), reported});
}

/** \a state, a U-D form, conditioned in place on \a measurement, whose noise has one component, by the
 * measurement's own method (decisions.md [gaussian-forms]): a linear method is linearized at the mean, and a
 * sigma-point method spreads its points from the form's own axes at the blocks read, the upper-triangular root of
 * their marginal from the rows of \f$ U D^{1/2} \f$ (UdGaussianParams::covarianceRoot()) there, or from the axes it
 * names (decisions.md [sigma-point-axes]), then foldIntoUd(). Given a linearizedAbout() \a
 * reference, the measurement is linearized about it instead, in the mean's chart (linearizeMeasurementAbout(),
 * [linearization-reference]). A measurement that considers blocks is folded by the Joseph form with the whole
 * gain's rows there zeroed, and an Iterated method's iterates keep them at the prior (foldIntoUd(), RootIteration,
 * decisions.md [consider-states]). An Iterated update under keepsPriorJacobian takes the factors of the
 * linearization at the prior, carried once over the whole step, as the covariance form does (foldedAtPrior(), #110).
 * \a accept, an acceptor (see AcceptEvery), is asked on the NIS before \a state is written (decisions.md
 * [update-outcomes]).
 *
 * \returns the update without its posterior (see FilterUpdate), accepted unless \a accept refused it, with
 *          \a state unchanged; or, with \a state unchanged, the GaussianError of foldIntoUd()
 */
template <
    bool Statistics,
    typename Space,
    typename Scalar,
    Measurement M,
    typename Reference = NoReference,
    typename Accept = AcceptEvery>
[[nodiscard]] auto
updateInPlace(
    UdGaussianParams<Space, Scalar> & state,
    M const & measurement,
    Reference const & reference = {},
    Accept const & accept = {}
)
{
    static_assert(
        !hasInnovationRepair<M>,
        "repairing the innovation covariance is the covariance form's (decisions.md [gaussian-forms])"
    );
    static_assert(internal::checkNoiseFixedForForm<M>());
    static_assert(
        M::HasMethod,
        "a Kalman update pushes the prior through the model by a method: observe(method, model, z)"
    );
    using Method = typename M::MethodType;
    using Carry = typename M::CarryType;
    using Matrix = typename UdGaussianParams<Space, Scalar>::MatrixType;
    auto const & space = state.space();
    auto const resolved = resolveMeasurement<Scalar>(measurement, space);
    // The blocks considered, which the fold keeps as the prior has them [consider-states].
    auto const considered = consideredRows(resolved, space);
    if constexpr (isLinearizedAbout<Reference>)
    {
        return withValue(
            linearizeMeasurementAbout<Scalar>(space, state.mean(), reference, resolved),
            [&](auto const & linearization) {
                return foldIntoUd<Carry, Statistics>(state, linearization, accept, considered);
            }
        );
    }
    else if constexpr (isIterated<Method>)
    {
        // The root only places the iterates; the fold of the last linearization is the factors' own.
        Matrix const upper = *state.covarianceRoot();
        auto const spread = std::optional<TriangularRoot<Matrix, Eigen::Upper>>{std::in_place, upper};
        auto const iterated = iterateMeasurementLinearization<Scalar>(space, state.mean(), spread, resolved);
        // Under keepsPriorJacobian the factors are the linearization's at the prior, carried over the whole step.
        auto const kept = [&] {
            if constexpr (keepsPriorJacobian<std::remove_cvref_t<decltype(resolved)>>)
            {
                return foldedAtPrior<Scalar>(
                    state,
                    resolved,
                    [&](auto & copy, auto const & linearization) {
                        return foldIntoUd<Uncarried, false>(copy, linearization, AcceptEvery{}, considered);
                    },
                    [](auto const & copy) {
                        return typename UdGaussianParams<Space, Scalar>::UdType{copy.ud()};
                    }
                );
            }
            else
            {
                return std::monostate{};
            }
        }();
        using Result =
            decltype(foldIntoUd<Carry, Statistics>(state, iterated->linearization, accept, considered, kept));
        if (!iterated)
        {
            return Result{std::unexpected{iterated.error()}};
        }
        return withIterations(
            foldIntoUd<Carry, Statistics>(state, iterated->linearization, accept, considered, kept),
            *iterated
        );
    }
    else if constexpr (isLinearMethod<Method>)
    {
        return foldIntoUd<Carry, Statistics>(
            state,
            linearizeMeasurementAtPoint<Scalar>(space, state.mean(), resolved),
            accept,
            considered
        );
    }
    else
    {
        auto const & reads = resolved.reads();
        Matrix const upper = *state.covarianceRoot();
        return withValue(
            linearizeMeasurementAtRoot<Scalar>(
                space,
                reads,
                readRootOf<Eigen::Upper>(reads, state.mean(), upper),
                resolved
            ),
            [&](auto const & linearization) {
                return foldIntoUd<Carry, Statistics>(state, linearization, accept, considered);
            }
        );
    }
}

/** \returns the U-D form \a rest as the UncertainInput a measurement given a block is linearized over by \a Method: by
 * a linear method one whose covariance is not read, and otherwise its upper-triangular root, which spreads the points
 */
template <typename Method, typename Space, typename Scalar>
[[nodiscard]] auto
givenBlockPrior(UdGaussianParams<Space, Scalar> const & rest)
{
    if constexpr (isLinearMethod<Method>)
    {
        return UdInput<Space, Scalar>{rest};
    }
    else
    {
        return RootInput<Space, Scalar, Eigen::Upper>{rest.space(), rest.mean(), *rest.covarianceRoot()};
    }
}

/** \a rest, a U-D form over a state outside a given block, conditioned in place on the measurement \a f, a
 * BlockGivenMeasurement, at the block's \a value, as the square-root form's updateInPlaceGiven() is, by foldIntoUd().
 *
 * \returns what foldIntoUd() returns
 */
template <
    bool Statistics,
    typename Rest,
    typename Scalar,
    typename StateScalar,
    typename Space,
    typename P,
    typename M,
    typename Selection,
    typename Value,
    typename Accept = AcceptEvery>
[[nodiscard]] auto
updateInPlaceGiven(
    UdGaussianParams<Rest, Scalar> & rest,
    BlockGivenMeasurement<StateScalar, Space, P, M, Selection> const & f,
    Value const & value,
    Accept const & accept = {}
)
{
    using R = std::remove_cvref_t<decltype(f.resolved())>;
    checkGivenUpdateOfForm<M, R, P>();
    auto const considered = consideredRows(f.resolved(), rest.space());
    return withValue(
        linearizeGivenBlock<Scalar>(givenBlockPrior<typename R::Method>(rest), f, value),
        [&](auto const & linearization) {
            return foldIntoUd<typename M::CarryType, Statistics>(rest, linearization, accept, considered);
        }
    );
}

/** \returns the SharedFormUpdate of the U-D form \a prior by \a linearization, with the blocks \a considered kept, as
 * foldIntoUd() updates one: each scalar of the decorrelated measurement \f$ U_R^{-1} r \f$ is folded into the factors
 * by biermanUpdate(), whose gain \f$ \bar K_i \f$ and variance \f$ \alpha_i \f$ do not depend on the residual, and the
 * scalars' innovations \f$ e_i = (U_R^{-1} r)_i - \sum_{j < i} h_i^T \bar K_j e_j / \alpha_j \f$ are linear in it. So
 * row
 * \f$ i \f$ of \f$ W \f$ gives \f$ e_i / \sqrt{\alpha_i} \f$ and column \f$ i \f$ of \f$ G \f$ is
 * \f$ \bar K_i / \sqrt{\alpha_i} \f$; or the GaussianError foldIntoUd() returns. The factors are carried to no point's
 * mean (decisions.md [covariance-reset]).
 */
template <typename Space, typename Scalar, typename MeasurementSpace, typename Noise, std::size_t K>
[[nodiscard]] std::expected<SharedFormUpdate<UdGaussianParams<Space, Scalar>, MeasurementSpace>, GaussianError>
sharedFormUpdate(
    UdGaussianParams<Space, Scalar> const & prior,
    MeasurementLinearization<Space, MeasurementSpace, Scalar, Noise> const & linearization,
    ConsideredRows<K> const & considered
)
{
    using Form = UdGaussianParams<Space, Scalar>;
    using Result = SharedFormUpdate<Form, MeasurementSpace>;
    using InnovationMatrix = typename Result::InnovationMatrix;
    using Difference = typename Form::DifferenceVectorType;
    Eigen::Index const n = prior.differenceDimension();
    Eigen::Index const m = linearization.jacobian.rows();
    auto const noise = udFactorize(denseCovariance<InnovationMatrix>(linearization.noise));
    if (!noise)
    {
        return std::unexpected{noise.error()};
    }
    auto const noiseUpper = noise->unitUpper.template triangularView<Eigen::UnitUpper>();
    auto rows = linearization.jacobian;
    internal::solveInPlace(noiseUpper, rows);
    InnovationMatrix whitener = InnovationMatrix::Identity(m, m);
    internal::solveInPlace(noiseUpper, whitener);
    typename Result::Gain gain(n, m);
    auto factors = prior.ud();
    Scalar logDeterminant = 0;
    Difference scalarGain(n);
    Difference coefficients(n);
    for (Eigen::Index i = 0; i < m; ++i)
    {
        coefficients = rows.row(i).transpose();
        Scalar const variance = biermanUpdate(factors, coefficients, noise->diagonal(i), scalarGain);
        if (!isFinite(variance))
        {
            return std::unexpected{GaussianError::NonFinite};
        }
        if (!(variance > Scalar(0)))
        {
            return std::unexpected{GaussianError::NotPositiveDefinite};
        }
        // The scalars before this one, whose rows of W and columns of G are scaled already, moved the mean.
        for (Eigen::Index j = 0; j < i; ++j)
        {
            whitener.row(i) -= coefficients.dot(gain.col(j)) * whitener.row(j);
        }
        Scalar const deviation = Eigen::numext::sqrt(variance);
        whitener.row(i) /= deviation;
        gain.col(i) = scalarGain / deviation;
        logDeterminant += Eigen::numext::log(variance);
    }
    if constexpr (K > 0)
    {
        // The Joseph form's factors with the gain K~ = G W, its rows at the considered blocks zeroed.
        constexpr int N = Form::DifferenceDimensionAtCompileTime;
        constexpr int NMax = Form::MaxDifferenceDimensionAtCompileTime;
        constexpr int M = InnovationMatrix::RowsAtCompileTime;
        constexpr int MMax = InnovationMatrix::MaxRowsAtCompileTime;
        zeroConsideredRows(gain, considered);
        typename Result::Gain const whole = multiply(gain, whitener);
        MatrixOf<Scalar, N, sizeSum<N, M>, NMax, sizeSum<NMax, MMax>> stacked(n, n + m);
        stacked.leftCols(n) = prior.unitUpper();
        stacked.leftCols(n).noalias() -=
            multiply(whole, multiply(linearization.jacobian, asTriangular<Eigen::Upper>(prior.unitUpper())));
        stacked.rightCols(m).noalias() = multiply(whole, noise->unitUpper);
        MatrixOf<Scalar, sizeSum<N, M>, 1, sizeSum<NMax, MMax>, 1> weights(n + m);
        weights.head(n) = prior.diagonal();
        weights.tail(m) = noise->diagonal;
        factors = modifiedWeightedGramSchmidt(stacked, weights);
    }
    return Result{std::move(whitener), std::move(gain), logDeterminant, std::move(factors)};
}

/** Moves the U-D form \a state forward by the affine step with transition \a transition, process noise
 * \f$ Q = C \,\mathrm{diag}(w)\, C^T \f$ given as its columns \a noiseColumns and their weights \a noiseWeights,
 * and propagated mean \a mean: the factors of \f$ F U D U^T F^T + Q \f$ by modifiedWeightedGramSchmidt() of
 * \f$ W = [\,F U \;\; C\,] \f$ with the weights \f$ (D, w) \f$, without forming it
 * (\ref Thornton1976 "Thornton (1976)", Section 3.3, Eqs. (3.18) and (3.19)).
 */
template <typename Space, typename Scalar, typename Transition, typename Columns, typename Weights, typename Mean>
void
propagateUd(
    UdGaussianParams<Space, Scalar> & state,
    Transition const & transition,
    Columns const & noiseColumns,
    Weights const & noiseWeights,
    Mean && mean
)
{
    using Form = UdGaussianParams<Space, Scalar>;
    constexpr int N = Form::DifferenceDimensionAtCompileTime;
    constexpr int NMax = Form::MaxDifferenceDimensionAtCompileTime;
    // Row-major, so that the Gram-Schmidt's operations on whole rows read contiguous coefficients (#123).
    using Stacked = Eigen::Matrix<Scalar, N, sizeSum<N, N>, Eigen::RowMajor, NMax, sizeSum<NMax, NMax>>;
    using StackedWeights = MatrixOf<Scalar, sizeSum<N, N>, 1, sizeSum<NMax, NMax>, 1>;
    Eigen::Index const n = state.differenceDimension();
    Stacked stacked(n, 2 * n);
    stacked.leftCols(n).noalias() = multiply(transition, asTriangular<Eigen::Upper>(state.unitUpper()));
    stacked.rightCols(n) = noiseColumns;
    StackedWeights weights(2 * n);
    weights.head(n) = state.diagonal();
    weights.tail(n) = noiseWeights;
    state.setMean(std::forward<Mean>(mean));
    state.setUd(modifiedWeightedGramSchmidt(stacked, weights));
}

/** Sets the U-D form \a state to the propagation of \a prior, a U-D form, through \a f by \a method, which has no
 * reference and calls no Jacobian of its own, with the uncertain inputs \a inputs and the process noise \a noise, whose
 * WeightedColumns are \a columns, added: what propagateUdWithNoise() does by each method. \a prior is over the state's
 * space and may be \a state, or is over a part of it where \a f holds the rest, as a point of a Rao-Blackwellized
 * state's does. A method with no stacked form calls \a throughMoments. The factors' rows are in the order \a order, as
 * stepRootThrough()'s are.
 *
 * \returns nothing, or, with \a state unchanged, GaussianError::NotPositiveDefinite when a negative center weight
 * leaves the propagated covariance indefinite, or the error of \a throughMoments
 */
template <
    typename Method,
    typename F,
    typename PriorSpace,
    typename Columns,
    typename Noise,
    typename Space,
    typename Scalar,
    typename ThroughMoments,
    typename Order,
    typename... Inputs>
[[nodiscard]] std::expected<void, GaussianError>
stepUdThrough(
    Method const & method,
    F const & f,
    UdGaussianParams<PriorSpace, Scalar> const & prior,
    Columns const & columns,
    [[maybe_unused]] Noise const & noise,
    UdGaussianParams<Space, Scalar> & state,
    [[maybe_unused]] ThroughMoments const & throughMoments,
    [[maybe_unused]] Order const & order,
    Inputs const &... inputs
)
{
    using Form = UdGaussianParams<Space, Scalar>;
    using MatrixType = typename Form::MatrixType;
    constexpr int N = Form::DifferenceDimensionAtCompileTime;
    constexpr int NMax = Form::MaxDifferenceDimensionAtCompileTime;
    auto const & space = state.space();
    Eigen::Index const n = state.differenceDimension();
    if constexpr (isLinearMethod<Method>)
    {
        using Input = UdInput<PriorSpace, Scalar>;
        using Problem = Transform<F const, Space, Input, Inputs...>;
        auto const input = Input{prior};
        auto const problem = Problem{f, space, input, inputs...};
        auto const linearized = linearizeAt(method, problem);
        using Stacked = MatrixOf<
            Scalar,
            N,
            sizeSum<Problem::InputDifferenceSize, N>,
            NMax,
            sizeSum<Problem::InputDifferenceMaxSize, NMax>>;
        using StackedWeights = MatrixOf<
            Scalar,
            sizeSum<Problem::InputDifferenceSize, N>,
            1,
            sizeSum<Problem::InputDifferenceMaxSize, NMax>,
            1>;
        Eigen::Index const width = problem.inputDifferenceSize();
        Stacked stacked(n, width + n);
        StackedWeights weights(width + n);
        problem.forEachUncertain([&]<std::size_t I>(auto const & in) {
            Eigen::Index const d = in.differenceDimension();
            Eigen::Index const offset = problem.differenceOffset(I);
            using In = std::remove_cvref_t<decltype(in)>;
            auto const block = middleColsOf<In::DifferenceDimensionAtCompileTime>(linearized.jacobian, offset, d);
            if constexpr (I == 0)
            {
                stacked.middleCols(offset, d).noalias() =
                    multiply(block, asTriangular<Eigen::Upper>(prior.unitUpper()));
                weights.segment(offset, d) = prior.diagonal();
            }
            else
            {
                using Cov = MatrixOf<
                    Scalar,
                    In::DifferenceDimensionAtCompileTime,
                    In::DifferenceDimensionAtCompileTime,
                    In::MaxDifferenceDimensionAtCompileTime,
                    In::MaxDifferenceDimensionAtCompileTime>;
                auto const inColumns = weightedColumnsOf(symmetricFromLower<Cov>(covarianceLowerOf(in)));
                stacked.middleCols(offset, d).noalias() = multiply(block, inColumns.columns);
                weights.segment(offset, d) = inColumns.weights;
            }
        });
        stacked.rightCols(n) = columns.columns;
        weights.tail(n) = columns.weights;
        order.orderRows(stacked);
        state.setMean(typename Form::VectorType{linearized.mean});
        state.setUd(modifiedWeightedGramSchmidt(stacked, weights));
        return {};
    }
    else if constexpr (factorsMoments<Method>)
    {
        // The explained and unexplained factors over the upper root L, each column of weight one, beside
        // the noise's weighted columns (decisions.md [second-order-methods],
        // [divided-difference-methods]).
        using Input = RootInput<PriorSpace, Scalar, Eigen::Upper>;
        using Problem = Transform<F const, Space, Input, Inputs...>;
        auto const input = Input{prior.space(), prior.mean(), *prior.covarianceRoot()};
        auto const problem = Problem{f, space, input, inputs...};
        auto const moments = rootMoments(method, problem, problem.root());
        using Unexplained = decltype(moments.unexplained);
        constexpr int Width = sizeSum<Problem::InputDifferenceSize, Unexplained::ColsAtCompileTime>;
        constexpr int MaxWidth = sizeSum<Problem::InputDifferenceMaxSize, Unexplained::MaxColsAtCompileTime>;
        using Stacked = MatrixOf<Scalar, N, sizeSum<Width, N>, NMax, sizeSum<MaxWidth, NMax>>;
        using StackedWeights = MatrixOf<Scalar, sizeSum<Width, N>, 1, sizeSum<MaxWidth, NMax>, 1>;
        Eigen::Index const explained = moments.explained.cols();
        Eigen::Index const pairs = moments.unexplained.cols();
        Stacked stacked(n, explained + pairs + n);
        stacked.leftCols(explained) = moments.explained;
        stacked.middleCols(explained, pairs) = moments.unexplained;
        stacked.rightCols(n) = columns.columns;
        StackedWeights weights(explained + pairs + n);
        weights.head(explained + pairs).setOnes();
        weights.tail(n) = columns.weights;
        order.orderRows(stacked);
        state.setMean(typename Form::VectorType{moments.mean});
        state.setUd(modifiedWeightedGramSchmidt(stacked, weights));
        return {};
    }
    else if constexpr (isSigmaPointMethod<Method>)
    {
        using Input = RootInput<PriorSpace, Scalar, Eigen::Upper>;
        using Problem = Transform<F const, Space, Input, Inputs...>;
        auto const input = Input{prior.space(), prior.mean(), *prior.covarianceRoot()};
        auto const problem = Problem{f, space, input, inputs...};
        auto deviations = transformRoot(method, problem);
        using Deviations = decltype(deviations);
        Eigen::Index const points = deviations.root.cols();
        if (!deviations.centerNegative)
        {
            using Stacked =
                MatrixOf<Scalar, N, sizeSum<Deviations::Points, N>, NMax, sizeSum<Deviations::MaxPoints, NMax>>;
            using StackedWeights =
                MatrixOf<Scalar, sizeSum<Deviations::Points, N>, 1, sizeSum<Deviations::MaxPoints, NMax>, 1>;
            Stacked stacked(n, points + n);
            stacked.leftCols(points) = deviations.root;
            stacked.rightCols(n) = columns.columns;
            StackedWeights weights(points + n);
            weights.head(points).setOnes();
            weights.tail(n) = columns.weights;
            order.orderRows(stacked);
            state.setMean(typename Form::VectorType{std::move(deviations.mean)});
            state.setUd(modifiedWeightedGramSchmidt(stacked, weights));
            return {};
        }
        auto const spread = deviations.root.leftCols(points - 1);
        auto const center = deviations.root.col(points - 1);
        MatrixType cov = denseCovariance<MatrixType>(noise);
        cov.noalias() += multiply(spread, spread.transpose());
        cov.noalias() -= multiply(center, center.transpose());
        internal::symmetrize(cov);
        order.orderSymmetric(cov);
        auto factors = udFactorize(cov);
        if (!factors)
        {
            return std::unexpected{factors.error()};
        }
        state.setMean(typename Form::VectorType{std::move(deviations.mean)});
        state.setUd(std::move(*factors));
        return {};
    }
    else
    {
        return throughMoments();
    }
}

/** Moves the U-D form \a state forward by \a dt through \a model by \a method with the process noise \a noise
 * added (decisions.md [gaussian-forms]): the body of both forms of propagateInPlace().
 *
 * A model that gives its Jacobian with no uncertain inputs, under Linearized, is propagated by propagateUd() with
 * it [returned-jacobians], the noise as weightedColumnsOf() gives it. Any other Linearized step is differentiated
 * at the means, and its Jacobian's block at the state times \f$ U \f$, weighted by \f$ D \f$, is stacked with its
 * blocks at the other inputs times their covariances' columns and with the noise's. A sigma-point method
 * (Unscented, Cubature, SphericalSimplex, GaussHermite) spreads its points from the form's own axes, the upper
 * \f$ U D^{1/2} \f$ (UdGaussianParams::covarianceRoot()) as it is, or from the axes it names (decisions.md
 * [sigma-point-axes]), and its weighted deviations are stacked with unit
 * weights beside the noise's columns, as the square-root form triangularizes them (\ref VanDerMerwe2001 "van der Merwe
 * and Wan (2001)"); a negative center weight, which only an Unscented with \f$ \alpha < 1 \f$ and a small \f$ \beta \f$
 * gives, has its term subtracted from the formed covariance, which is then factorized and may fail. Any other
 * method propagates through the covariance and factorizes the result, as does any step given a linearizedAbout()
 * reference first among the inputs [linearization-reference].
 *
 * \returns nothing, or GaussianError::NotPositiveDefinite when a negative center weight leaves the propagated
 *          covariance indefinite
 */
template <
    typename Method,
    typename Space,
    typename Scalar,
    typename R,
    typename Noise,
    typename Reference = NoReference>
[[nodiscard]] std::expected<void, GaussianError>
propagateUdWithNoise(
    Method const & method,
    UdGaussianParams<Space, Scalar> & state,
    R const & resolved,
    Scalar dt,
    Noise const & noise,
    Reference const & about = {}
)
{
    using Form = UdGaussianParams<Space, Scalar>;
    using MatrixType = typename Form::MatrixType;
    auto const & space = state.space();
    // Through the covariance, factorized after: for a reference, and for a method with no stacked form. Generic, so
    // that only a branch that calls it instantiates the propagation through the moments.
    auto const throughMoments = [&]() -> std::expected<void, GaussianError> {
        auto covariance = state.covariance();
        auto const prior = GaussianParams<Space, Scalar>{space, state.mean(), std::move(*covariance)};
        GaussianParams<Space, Scalar> const propagated = propagateWithNoise(method, prior, resolved, dt, noise, about);
        state.setMean(propagated.mean());
        state.setUd(udFactorsOf(symmetricFromLower<MatrixType>(propagated.covarianceLower())));
        return {};
    };
    if constexpr (isLinearizedAbout<Reference>)
    {
        return throughMoments();
    }
    else if constexpr (propagatesByJacobian<Method, R>)
    {
        auto step = stepWithJacobian(resolved, state.mean(), dt);
        auto const columns = weightedColumnsOfNoise<MatrixType>(noiseAt(noise, step.value));
        propagateUd(state, step.jacobian, columns.columns, columns.weights, std::move(step.value));
        return {};
    }
    else if constexpr (isFramedNoise<Noise>)
    {
        // Noise turned at the step's mean, which the transform gives only after the factors are stacked.
        return throughMoments();
    }
    else
    {
        return std::apply(
            [&](auto const &... inputs) -> std::expected<void, GaussianError> {
                static_assert(internal::stepTransformTakes<Method, std::remove_cvref_t<decltype(resolved)>>());
                auto const f = ProcessStep{resolved, dt};
                return stepUdThrough(
                    method,
                    f,
                    state,
                    weightedColumnsOfNoise<MatrixType>(noise),
                    noise,
                    state,
                    throughMoments,
                    StateOrder{},
                    inputs...
                );
            },
            resolved.inputs()
        );
    }
}

/** propagate() of the U-D form \a state into itself, by \a method through \a model over \a dt with the call's
 * \a args (see propagateUdWithNoise()).
 */
template <typename Method, typename Space, typename Scalar, ProcessModel Model, typename... Args>
[[nodiscard]] std::expected<void, GaussianError>
propagateInPlace(
    Method const & method,
    UdGaussianParams<Space, Scalar> & state,
    Model const & model,
    Scalar dt,
    Args const &... args
)
{
    static_assert(
        !givesProcessNoise<Args...>,
        "processNoise() is the covariance form's (decisions.md [adaptive-noise]); filter in a Gaussian"
    );
    internal::assertPartitions(model, state.space());
    return withReference(
        [&](auto const & about, auto const &... inputs) {
            auto const call = modelWith(std::cref(model), inputs...);
            auto const resolved = resolveProcess(call, state.space());
            auto const noise = resolved.template noise<Scalar>(dt, state.mean());
            return propagateUdWithNoise(method, state, resolved, dt, noise, about);
        },
        args...
    );
}

/** The U-D form's fixed-step propagation reads the model's root of the noise, whose columns it stacks with unit
 * weights, which a filter in that form keeps (decisions.md [fixed-step-models]). A cache of the noise's own U-D
 * factors would gain nothing: modifiedWeightedGramSchmidt() takes a root's columns with unit weights as it takes the
 * factors' columns with theirs.
 */
template <typename Space, typename Scalar>
inline constexpr StepCaches stepCachesRead<UdGaussianParams<Space, Scalar>> =
    propagationStepCaches | StepCaches::NoiseRoot;

/** propagate() of the U-D form \a state into itself over \a model's fixed step with \a inputs: by the cached
 * transition and the root of the noise where the model caches them and there are no inputs, and otherwise by the
 * model's method over its step (see propagateUdWithNoise()).
 */
template <
    typename Space,
    typename Scalar,
    typename Space_,
    typename Model_,
    typename Method_,
    typename Scalar_,
    StepCaches Caches_,
    typename... Args>
[[nodiscard]] std::expected<void, GaussianError>
propagateInPlace(
    UdGaussianParams<Space, Scalar> & state,
    FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_> const & model,
    Args const &... args
)
{
    static_assert(
        !givesProcessNoise<Args...>,
        "processNoise() is the covariance form's (decisions.md [adaptive-noise]); filter in a Gaussian"
    );
    using Model = FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>;
    using Weights = typename UdGaussianParams<Space, Scalar>::DifferenceVectorType;
    static_assert(std::is_same_v<Space, Space_>, "the model must be over the state's space");
    static_assert(std::is_same_v<Scalar, Scalar_>, "the model's scalar must be the state's");
    internal::assertPartitions(model, state.space());
    if constexpr (Model::FixesTransition && sizeof...(Args) == 0)
    {
        static_assert(
            Model::CachesTransition && Model::HoldsNoiseRoot,
            "a U-D filter's fixed-step model keeps the root of its noise: "
            "give the filter fixedStep(model, dt), or name its model with "
            "StepCaches::Noise | StepCaches::Transition | StepCaches::NoiseRoot"
        );
        if constexpr (Model::CachesTransition && Model::TurnsNoise)
        {
            // Noise placed in the other frame than its group's, turned at the step's mean and factored there.
            auto next = model.propagate(state.space(), state.mean());
            auto const columns = weightedColumnsOfNoise<typename UdGaussianParams<Space, Scalar>::MatrixType>(
                noiseAt(model.noise(), next)
            );
            propagateUd(state, model.transition(), columns.columns, columns.weights, std::move(next));
        }
        else if constexpr (Model::CachesTransition && DiagonalExpression<typename Model::NoiseMatrix>)
        {
            // A diagonal Q is its own U-D factors: the identity's columns weighted by its variances.
            Eigen::Index const n = state.differenceDimension();
            propagateUd(
                state,
                model.transition(),
                UdGaussianParams<Space, Scalar>::MatrixType::Identity(n, n),
                model.noise().diagonal(),
                model.propagate(state.space(), state.mean())
            );
        }
        else if constexpr (Model::CachesTransition && Model::HoldsNoiseRoot)
        {
            propagateUd(
                state,
                model.transition(),
                model.noiseRoot(),
                Weights::Ones(state.differenceDimension()),
                model.propagate(state.space(), state.mean())
            );
        }
        return {};
    }
    else
    {
        return withReference(
            [&](auto const & about, auto const &... inputs) {
                auto const call = modelWith(std::cref(model.model()), inputs...);
                auto const resolved = resolveProcess(call, state.space());
                return propagateUdWithNoise(model.method(), state, resolved, model.timeStep(), model.noise(), about);
            },
            args...
        );
    }
}

}  // namespace internal

}  // namespace Emrys
