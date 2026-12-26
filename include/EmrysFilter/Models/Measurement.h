#pragma once

/** \file
 * The update of a %Gaussian by a measurement (decisions.md [templated-measurements], [weighted-branches],
 * [covariance-update-forms], [innovation-statistics], [linearization-reference], [rb-point-mass]): update()
 * of a state by a measurement that reads part of it, with one UpdateBranch per noise component, and
 * update() given a block from outside the %Gaussian. It includes what it builds on: MeasurementModel.h
 * (the models and the observations observe() makes of them), MeasurementUpdate.h (what an update returns),
 * MeasurementReads.h and IteratedUpdate.h (how an update reads a measurement and iterates), and
 * Likelihood.h (the logLikelihoods() of sample-based filters). Read SwitchingModel.h, Reduction.h, and
 * Consistency.h next.
 */

#include <array>
#include <concepts>
#include <cstddef>
#include <expected>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <Eigen/Cholesky>

#include <EmrysFilter/Core/Allocation.h>
#include <EmrysFilter/Core/Execution.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Core/Weights.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/Product.h>
#include <EmrysFilter/Models/IteratedUpdate.h>
#include <EmrysFilter/Models/Likelihood.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/MeasurementReads.h>
#include <EmrysFilter/Models/MeasurementUpdate.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Indexing.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/Subspace.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

template <typename Result, typename Lower, typename Indices>
[[nodiscard]] Result
stateReadCovarianceAt(Eigen::MatrixBase<Lower> const & lower, Indices const & indices, Eigen::Index n);

/** \returns \f$ P_{xS} \f$, the covariance of the whole state with the coordinates \a reads reads, as a \a Result, from
 * \a lower, the lower triangle of the state's covariance: where the coordinates read are one run, its columns of the
 * symmetric matrix, copied by blocks, of fixed sizes at a fixed place where the run is known when the code is compiled
 * (IndexRun), and otherwise coefficient by coefficient through the indices.
 */
template <typename Result, typename Reads, typename Lower>
[[nodiscard]] Result
stateReadCovariance(Eigen::MatrixBase<Lower> const & lower, Reads const & reads)
{
    auto const & indices = reads.differenceIndices();
    using Indices = std::remove_cvref_t<decltype(indices)>;
    Eigen::Index const n = lower.rows();
    if constexpr (IndexRunOf<Indices>::value)
    {
        constexpr int Start = IndexRunOf<Indices>::start;
        constexpr int Size = IndexRunOf<Indices>::size;
        Result result(n, Size);
        if constexpr (Result::RowsAtCompileTime == Size)
        {
            // The whole state: the symmetric matrix itself.
            result.template triangularView<Eigen::Lower>() = lower;
            result.template triangularView<Eigen::StrictlyUpper>() = lower.transpose();
        }
        else
        {
            result.template topRows<Start>() = lower.template block<Size, Start>(Start, 0).transpose();
            auto own = result.template middleRows<Size>(Start);
            own.template triangularView<Eigen::Lower>() = lower.template block<Size, Size>(Start, Start);
            own.template triangularView<Eigen::StrictlyUpper>() =
                lower.template block<Size, Size>(Start, Start).transpose();
            if constexpr (Result::RowsAtCompileTime != Eigen::Dynamic)
            {
                // The rows after the run, as a block of fixed size: a block sized at run time takes Eigen's
                // vectorized loop, whose packet branches GCC at -O2 reads past a small matrix's end (#133).
                constexpr int After = Result::RowsAtCompileTime - Start - Size;
                result.template bottomRows<After>() =
                    lower.template middleCols<Size>(Start).template bottomRows<After>();
            }
            else
            {
                Eigen::Index const after = n - Start - Size;
                result.bottomRows(after) = lower.template middleCols<Size>(Start).bottomRows(after);
            }
        }
        return result;
    }
    else if constexpr (isStaticIndexSet<Indices>)
    {
        auto const all = consecutiveIndices<Result::RowsAtCompileTime, Result::MaxRowsAtCompileTime>(0, n);
        return Result{lowerSymmetricBlock(lower, all, indices)};
    }
    else
    {
        return stateReadCovarianceAt<Result>(lower, indices, n);
    }
}

/** stateReadCovariance() at \a indices, an IndexVector of the coordinates read, from \a lower, of a state of \a n
 * coordinates.
 */
template <typename Result, typename Lower, typename Indices>
[[nodiscard]] Result
stateReadCovarianceAt(Eigen::MatrixBase<Lower> const & lower, Indices const & indices, Eigen::Index n)
{
    Eigen::Index const size = indices.size();
    bool run = size > 0;
    for (Eigen::Index i = 1; run && i < size; ++i)
    {
        run = indices(i) == indices(0) + i;
    }
    if (!run)
    {
        auto const all = consecutiveIndices<Result::RowsAtCompileTime, Result::MaxRowsAtCompileTime>(0, n);
        return Result{lowerSymmetricBlock(lower, all, indices)};
    }
    Eigen::Index const start = indices(0);
    Eigen::Index const after = n - start - size;
    Result result(n, size);
    if constexpr (Result::RowsAtCompileTime != Eigen::Dynamic && Result::RowsAtCompileTime == Result::ColsAtCompileTime)
    {
        // The whole state: the symmetric matrix itself.
        result.template triangularView<Eigen::Lower>() = lower;
        result.template triangularView<Eigen::StrictlyUpper>() = lower.transpose();
    }
    else
    {
        result.topRows(start) = lower.block(start, 0, size, start).transpose();
        auto own = result.middleRows(start, size);
        own.template triangularView<Eigen::Lower>() = lower.block(start, start, size, size);
        own.template triangularView<Eigen::StrictlyUpper>() = lower.block(start, start, size, size).transpose();
        result.bottomRows(after) = lower.block(start + size, start, after, size);
    }
    return result;
}

/** \returns \a cov, a symmetric matrix of which only the lower triangle is read, whole */
template <typename Matrix, typename Lower>
[[nodiscard]] Matrix
wholeSymmetric(Lower const & cov)
{
    if constexpr (DiagonalExpression<Lower>)
    {
        return Matrix{cov.toDenseMatrix()};
    }
    else
    {
        return Matrix{cov.template selfadjointView<Eigen::Lower>()};
    }
}

/** \returns the covariance of \a noise, a component of a fixed-point update, whole */
template <typename Matrix, typename Noise>
[[nodiscard]] Matrix
componentCovariance(Noise const & noise)
{
    if constexpr (DiagonalExpression<Noise>)
    {
        return wholeSymmetric<Matrix>(noise);
    }
    else
    {
        return wholeSymmetric<Matrix>(noise.covarianceLower());
    }
}

/** The update of \a prior by \a resolved under a fixed-point method (decisions.md [adaptive-noise]):
 * VariationalBayes, which StudentT noise takes by default with the measurement's own method inside, or
 * MEstimator. Each iteration is an inner update by the inner method with a noise of one %Gaussian
 * component (WithMethodAndNoise) into new posteriors; the next iteration's noise comes from the
 * expectation \f$ E[(y - h)(y - h)^T] \f$ over the posterior, which an update of that posterior gives as its
 * innovation, \f$ r r^T + S - R \f$. The last iteration's update is made again into \a sink, so that the
 * result is what the caller asked for, and an adapted noise's posterior is written back to the caller's
 * prior, measurementNoise()'s, if the update succeeded and was accepted.
 */
template <bool Statistics, UncertainInput Prior, typename R, typename Sink>
[[nodiscard]] decltype(auto)
fixedPointUpdate(Prior const & prior, R const & resolved, Sink sink)
{
    using Scalar = typename Prior::Scalar;
    using Observed = typename R::ObservedType;
    using Args = typename Observed::ArgumentsType;
    using Method = typename R::Method;
    using Out = typename R::Out;
    using Differences = DifferenceSpace<Out>;
    constexpr int Rows = valueDimensionAtCompileTime<Differences>;
    constexpr int MaxRows = maxValueDimensionAtCompileTime<Differences>;
    using Matrix = MatrixOf<Scalar, Rows, Rows, MaxRows, MaxRows>;
    using Vector = MatrixOf<Scalar, Rows, 1, MaxRows, 1>;
    using ZeroMeanNoise = GaussianParams<Linear<Rows, MaxRows>, Scalar>;
    using Diagonal = Eigen::DiagonalMatrix<Scalar, Rows, MaxRows>;

    constexpr bool GivesNoise = holdsArgumentOfKind<ArgumentKind::noise, Args>;
    constexpr bool Huang = holdsArgumentOfKind<ArgumentKind::prediction, Args>;
    constexpr bool StudentTNoise = hasStudentTNoise<typename R::Model>;
    using Given = std::remove_cvref_t<
        decltype(argumentOfKind<ArgumentKind::noise>(std::declval<Args const &>(), std::monostate{}))>;
    constexpr bool AdaptivePrior = [] {
        if constexpr (GivesNoise)
        {
            return Given::Adaptive;
        }
        else
        {
            return false;
        }
    }();

    static_assert(
        isFixedPointMethod<Method> || StudentTNoise,
        "measurementNoise() of an InverseGamma or an InverseWishart, and uncertainPrediction(), are updated by "
        "methods::variationalBayes(); give it as the measurement's method"
    );
    static_assert(
        !(isMEstimator<Method> && (AdaptivePrior || Huang || StudentTNoise)),
        "mEstimator() reweights Gaussian noise; StudentT noise and an adapted noise's prior are variationalBayes()'s"
    );
    static_assert(
        !(StudentTNoise && (AdaptivePrior || Huang)),
        "StudentT noise is its own model of the noise's spread, so it takes no measurementNoise() prior or "
        "uncertainPrediction()"
    );
    static_assert(
        !isVariationalBayes<Method> || AdaptivePrior || StudentTNoise,
        "variationalBayes() needs a noise of unknown spread: StudentT noise, or measurementNoise() of an InverseGamma "
        "or "
        "an InverseWishart"
    );

    auto const & observed = resolved.observed();
    auto const & inner = [&]() -> auto const & {
        if constexpr (isFixedPointMethod<Method>)
        {
            return resolved.method().method;
        }
        else
        {
            return resolved.method();
        }
    }();
    using Inner = std::remove_cvref_t<decltype(inner)>;
    static_assert(
        isFixedPointMethod<Method> || isLinearMethod<Inner> || isSigmaPointMethod<Inner> || isIterated<Inner>,
        "StudentT noise is conditioned on by variationalBayes() around the measurement's method, which must be "
        "Linearized or a sigma-point method, alone or iterated"
    );
    std::size_t const iterations = [&] {
        if constexpr (isFixedPointMethod<Method>)
        {
            return resolved.method().iterations;
        }
        else
        {
            return FixedPointOptions{}.iterations;
        }
    }();
    Eigen::Index const m = differenceDimension(resolved.space());

    // The inner update of the state given by a noise component.
    auto const innerUpdate = [&](auto const & state, auto const & component) {
        using Component = std::remove_cvref_t<decltype(component)>;
        auto const step = WithMethodAndNoise<Observed, Inner, Component>{observed, inner, component};
        return updateInto<true>(state, step, NewPosteriors{});
    };
    // E[(y - h)(y - h)^T] over the state, by an update of it with the noise component: r r^T + S - R.
    auto const expectedOuter = [&](auto const & state, auto const & component) -> std::optional<Matrix> {
        auto const update = innerUpdate(state, component);
        if (!update)
        {
            return std::nullopt;
        }
        auto const & innovation = update->branches.front().innovation;
        Vector const r = innovation.residual().template cast<Scalar>();
        Matrix result = wholeSymmetric<Matrix>(innovation.covarianceLower());
        result -= componentCovariance<Matrix>(component);
        result.noalias() += r * r.transpose();
        return result;
    };
    // The update into the caller's sink, from the state with the noise component, the last iteration's.
    auto const finalUpdate = [&](auto const & state, auto const & component) -> decltype(auto) {
        using Component = std::remove_cvref_t<decltype(component)>;
        auto const step = WithMethodAndNoise<Observed, Inner, Component>{observed, inner, component};
        return updateInto<Statistics>(state, step, std::move(sink));
    };
    // Whether the final update succeeded and, where it was asked whether to accept, was accepted.
    auto const succeeded = [](auto const & result) {
        if constexpr (requires { result->accepted; })
        {
            return bool(result) && result->accepted;
        }
        else
        {
            return bool(result);
        }
    };

    if constexpr (isMEstimator<Method>)
    {
        // Iteratively reweighted least squares: the noise's variance along each whitened residual component
        // divided by its weight [Watson2019].
        auto const & base = [&]() -> auto const & {
            if constexpr (GivesNoise)
            {
                return argumentOfKind<ArgumentKind::noise>(observed.arguments(), std::monostate{});
            }
            else
            {
                return resolved.noise().distribution();
            }
        }();
        Matrix const baseCov = [&] {
            if constexpr (GivesNoise)
            {
                return componentCovariance<Matrix>(placeNoise(resolved.space(), base.additive()).distribution());
            }
            else
            {
                return componentCovariance<Matrix>(base);
            }
        }();
        Vector const baseMean = [&] {
            if constexpr (!GivesNoise && !isNoiseCovariance<std::remove_cvref_t<decltype(base)>>
                          && !DiagonalExpression<std::remove_cvref_t<decltype(base)>>)
            {
                return Vector{base.mean().template cast<Scalar>()};
            }
            else
            {
                return Vector{Vector::Zero(m)};
            }
        }();
        auto const lower = CholeskyFactorization<Matrix>{baseCov};
        EMRYS_FILTER_ASSERT(lower.isPositiveDefinite() && "mEstimator() needs a positive definite noise covariance");
        Matrix const root = lower.lower();
        auto noise = ZeroMeanNoise{baseMean, baseCov};
        for (std::size_t i = 1; i < iterations; ++i)
        {
            auto const update = innerUpdate(prior, noise);
            if (!update)
            {
                break;
            }
            auto const & posterior = update->branches.front().posterior;
            auto const at = innerUpdate(posterior, noise);
            if (!at)
            {
                break;
            }
            Vector const residual = at->branches.front().innovation.residual().template cast<Scalar>();
            Vector const whitened = root.template triangularView<Eigen::Lower>().solve(residual);
            Vector inverseWeights(m);
            for (Eigen::Index j = 0; j < m; ++j)
            {
                inverseWeights(j) = Scalar(1) / resolved.method().loss.weight(whitened(j));
            }
            Matrix const weighted = root * inverseWeights.asDiagonal() * root.transpose();
            noise = ZeroMeanNoise{baseMean, weighted};
        }
        return finalUpdate(prior, noise);
    }
    else if constexpr (StudentTNoise)
    {
        // Piche2012, algorithm 1: the scale R divided by the expected precision, lambda = (nu + d) / (nu + gamma),
        // gamma = tr(E[(y - h)(y - h)^T] R^-1), from lambda = 1.
        auto const & studentT = resolved.noise().distribution();
        using NoiseSpace = typename std::remove_cvref_t<decltype(studentT)>::SpaceType;
        using StudentNoise = GaussianParams<NoiseSpace, Scalar>;
        Matrix const scale = wholeSymmetric<Matrix>(studentT.scale().template cast<Scalar>());
        auto const scaleFactor = CholeskyFactorization<Matrix>{scale};
        Scalar const nu = Scalar(studentT.dof());
        auto const location = studentT.location().template cast<Scalar>().eval();
        Scalar lambda = 1;
        auto noise = StudentNoise{studentT.space(), location, Matrix{scale / lambda}};
        for (std::size_t i = 1; i < iterations; ++i)
        {
            auto const update = innerUpdate(prior, noise);
            if (!update)
            {
                break;
            }
            auto const outer = expectedOuter(update->branches.front().posterior, noise);
            if (!outer)
            {
                break;
            }
            Matrix const solved = scaleFactor.solve(*outer);
            Scalar const gamma = solved.trace();
            lambda = (nu + Scalar(m)) / (nu + gamma);
            noise = StudentNoise{studentT.space(), location, Matrix{scale / lambda}};
        }
        return finalUpdate(prior, noise);
    }
    else
    {
        std::monostate const none;
        auto const & given = argumentOfKind<ArgumentKind::noise>(observed.arguments(), none);
        auto & noisePrior = given.part();
        using NoisePrior = std::remove_cvref_t<decltype(noisePrior)>;
        using PriorScalar = typename NoisePrior::Scalar;
        Scalar const rho = Scalar(given.forgetting());
        EMRYS_FILTER_ASSERT(
            noisePrior.differenceDimension() == m && "an adapted noise's prior is over the measurement's differences"
        );
        if constexpr (isInverseGamma<NoisePrior>)
        {
            static_assert(!Huang, "uncertainPrediction() takes an InverseWishart prior of the noise, as Huang2018's");
            // Sarkka2009, eqs. 7 and 8, algorithm 1: alpha = 1/2 + rho alpha once, beta from rho beta.
            Vector const shape = (rho * noisePrior.shape().template cast<Scalar>().array() + Scalar(0.5)).matrix();
            Vector const predictedScale = (rho * noisePrior.scale().template cast<Scalar>()).eval();
            Vector scaleNow = predictedScale;
            auto noise = Diagonal{Vector{scaleNow.cwiseQuotient(shape)}};
            for (std::size_t i = 0; i < iterations; ++i)
            {
                auto const update = innerUpdate(prior, noise);
                if (!update)
                {
                    break;
                }
                auto const outer = expectedOuter(update->branches.front().posterior, noise);
                if (!outer)
                {
                    break;
                }
                scaleNow = predictedScale + Scalar(0.5) * outer->diagonal();
                if (i + 1 < iterations)
                {
                    noise = Diagonal{Vector{scaleNow.cwiseQuotient(shape)}};
                }
            }
            decltype(auto) result = finalUpdate(prior, noise);
            if (succeeded(result))
            {
                using PriorVector = typename NoisePrior::VectorType;
                noisePrior = NoisePrior::fromShapeAndScale(
                    noisePrior.space(),
                    PriorVector{shape.template cast<PriorScalar>()},
                    PriorVector{scaleNow.template cast<PriorScalar>()}
                );
            }
            return result;
        }
        else
        {
            // Sarkka2013b, eqs. 11 to 17, algorithms 1 and 2: nu = 1 + rho (nu - p - 1) + p + 1, V from rho V, and the
            // noise V / (nu - p - 1); with uncertainPrediction(), Huang2018's algorithm 1.
            Scalar const p = Scalar(m);
            Scalar const predictedDof = rho * (Scalar(noisePrior.degreesOfFreedom()) - p - Scalar(1)) + p + Scalar(1);
            Scalar const dof = predictedDof + Scalar(1);
            Matrix const predictedScale = rho * noisePrior.scaleMatrix().template cast<Scalar>();
            Matrix scaleNow = predictedScale;
            Vector const zero = Vector::Zero(m);
            auto noise = ZeroMeanNoise{zero, Matrix{scaleNow / (dof - p - Scalar(1))}};
            auto const write = [&](auto const & result) {
                if (succeeded(result))
                {
                    using PriorMatrix = typename NoisePrior::MatrixType;
                    auto posterior = NoisePrior::fromScaleAndDegreesOfFreedom(
                        noisePrior.space(),
                        PriorMatrix{scaleNow.template cast<PriorScalar>()},
                        PriorScalar(dof)
                    );
                    if (posterior)
                    {
                        noisePrior = std::move(*posterior);
                    }
                }
            };
            if constexpr (Huang)
            {
                static_assert(
                    isLinearMethod<Inner>
                        && (affineInEverything<typename R::Model>()
                            || isLinearFunction<typename R::Model::FunctionType>),
                    "uncertainPrediction() is Huang2018's filter, for a linear measurement: an affine() model by "
                    "Linearized inside variationalBayes()"
                );
                static_assert(
                    std::is_same_v<Prior, GaussianParams<typename Prior::SpaceType, Scalar>>,
                    "uncertainPrediction() conditions a Gaussian's covariance, the covariance form's"
                );
                // Huang2018, algorithm 1: q(P) and q(R) from the current q(x), the prior's first, then q(x).
                Scalar const tau =
                    Scalar(argumentOfKind<ArgumentKind::prediction>(observed.arguments(), std::monostate{}).tau);
                using StateMatrix = typename Prior::MatrixType;
                StateMatrix const nominal = wholeSymmetric<StateMatrix>(prior.covarianceLower());
                Prior current = prior;
                StateMatrix currentCov = nominal;
                auto predicted = prior;
                for (std::size_t i = 0; i < iterations; ++i)
                {
                    auto const outer = expectedOuter(current, noise);
                    if (!outer)
                    {
                        break;
                    }
                    auto const moved = Emrys::minus(prior.space(), current.mean(), prior.mean()).eval();
                    StateMatrix spread = currentCov;
                    spread.noalias() += moved * moved.transpose();
                    // E[P^-1]^-1 = T / (t - n - 1), T = A + tau P~, t - n - 1 = tau + 1.
                    StateMatrix const predictedCov = (spread + tau * nominal) / (tau + Scalar(1));
                    GaussianAccess::moments(predicted).covarianceLower() = predictedCov;
                    scaleNow = predictedScale + *outer;
                    noise = ZeroMeanNoise{zero, Matrix{scaleNow / (dof - p - Scalar(1))}};
                    auto const update = innerUpdate(predicted, noise);
                    if (!update)
                    {
                        break;
                    }
                    current = update->branches.front().posterior;
                    currentCov = wholeSymmetric<StateMatrix>(current.covarianceLower());
                }
                if constexpr (isIntoPrior<Sink>)
                {
                    // The update conditions a copy, with the inferred predicted covariance, which replaces the state
                    // if accepted.
                    auto into = predicted;
                    auto const step = WithMethodAndNoise<Observed, Inner, ZeroMeanNoise>{observed, inner, noise};
                    auto result = updateInto<Statistics>(
                        predicted,
                        step,
                        IntoPrior<Prior, decltype(sink.accept)>{into, sink.accept}
                    );
                    if (succeeded(result))
                    {
                        sink.state = into;
                    }
                    write(result);
                    return result;
                }
                else
                {
                    decltype(auto) result = finalUpdate(predicted, noise);
                    write(result);
                    return result;
                }
            }
            else
            {
                for (std::size_t i = 0; i < iterations; ++i)
                {
                    auto const update = innerUpdate(prior, noise);
                    if (!update)
                    {
                        break;
                    }
                    auto const outer = expectedOuter(update->branches.front().posterior, noise);
                    if (!outer)
                    {
                        break;
                    }
                    scaleNow = predictedScale + *outer;
                    if (i + 1 < iterations)
                    {
                        noise = ZeroMeanNoise{zero, Matrix{scaleNow / (dof - p - Scalar(1))}};
                    }
                }
                decltype(auto) result = finalUpdate(prior, noise);
                write(result);
                return result;
            }
        }
    }
}

/** The body of updateInto(): the update of \a prior by \a resolved, its measurement resolved against
 * the prior's space (ResolvedMeasurement), with the posteriors put where \a sink says, each branch's
 * NIS and log-likelihood computed with the gain when \a Statistics (decisions.md
 * [innovation-statistics]), linearized about \a reference, a linearizedAbout() reference, or at the
 * prior as usual where it is NoReference [linearization-reference].
 */
template <bool Statistics, UncertainInput Prior, typename R, typename Sink, typename Reference = NoReference>
[[nodiscard]] decltype(auto)
updateResolved(Prior const & prior, R const & resolved, Sink sink, Reference const & reference = {})
{
    using Scalar = typename Prior::Scalar;
    using Space = typename Prior::SpaceType;
    using Reads = typename R::Reads;
    constexpr int N = valueDimensionAtCompileTime<DifferenceSpace<Space>>;
    constexpr int NMax = maxValueDimensionAtCompileTime<DifferenceSpace<Space>>;

    static_assert(
        R::HasMethod,
        "a Kalman update pushes the prior through the model by a method: observe(method, model, z)"
    );
    static_assert(
        R::HasFunction,
        "a Kalman update needs the model's function; a model known by its likelihood alone serves the filters that "
        "weight points"
    );
    if constexpr (!R::OwnNoise && adaptsNoise<typename R::ObservedType>)
    {
        // The call's noise in place of the model's, or a fixed-point update (decisions.md [adaptive-noise]).
        using CallArgs = typename R::ObservedType::ArgumentsType;
        using Given = std::remove_cvref_t<
            decltype(argumentOfKind<ArgumentKind::noise>(std::declval<CallArgs const &>(), std::monostate{}))>;
        static_assert(
            std::is_same_v<Reference, NoReference>,
            "a linearizedAbout() reference is not taken with measurementNoise(), uncertainPrediction(), a fixed-point "
            "method, or StudentT noise"
        );
        constexpr bool FixedGiven = [] {
            if constexpr (holdsArgumentOfKind<ArgumentKind::noise, CallArgs>)
            {
                return !Given::Adaptive;
            }
            else
            {
                return false;
            }
        }();
        if constexpr (FixedGiven && !isFixedPointMethod<typename R::Method> && !hasStudentTNoise<typename R::Model>
                      && !holdsArgumentOfKind<ArgumentKind::prediction, CallArgs>)
        {
            std::monostate const none;
            auto const & given = argumentOfKind<ArgumentKind::noise>(resolved.observed().arguments(), none);
            auto const placed = placeNoise(resolved.space(), given.additive());
            using Placed = std::remove_cvref_t<decltype(placed.distribution())>;
            auto const one =
                WithNoiseComponent<typename R::ObservedType, Placed>{resolved.observed(), placed.distribution()};
            return updateInto<Statistics>(prior, one, std::move(sink));
        }
        else
        {
            return fixedPointUpdate<Statistics>(prior, resolved, std::move(sink));
        }
    }
    else
    {
        auto const & reads = resolved.reads();
        auto const read = GaussianMarginal<Prior, typename Reads::Selection, typename Reads::JointSpace>{
            prior,
            reads.selection(),
            reads.space()
        };
        auto const f = ResolvedFunction{resolved};
        auto const & method = resolved.method();
        using Method = std::remove_cvref_t<decltype(method)>;
        // The covariance of the whole state with the blocks read, P_xS.
        using StateReadMatrix = internal::MatrixOf<Scalar, N, Reads::DifferenceSize, NMax, Reads::DifferenceMaxSize>;
        StateReadMatrix const stateRead = stateReadCovariance<StateReadMatrix>(covarianceLowerOf(prior), reads);

        if constexpr (isLinearizedAbout<Reference>)
        {
            // One linearization about the reference serves every noise component, which
            // conditionOnPredictedMeasurement() then branches on as it does for one at the prior.
            static_assert(checkReference<Method, Reference, Space>());
            using Vector = typename GaussianParams<Space, Scalar>::VectorType;
            using Difference = typename GaussianParams<Space, Scalar>::DifferenceVectorType;
            using ReadVector = typename MovedInput<std::remove_cvref_t<decltype(read)>>::VectorType;
            using ReadDifference = typename GaussianParams<typename Reads::JointSpace, Scalar>::DifferenceVectorType;
            Vector const point = reference.mean();
            EMRYS_FILTER_ASSERT(
                point.size() == prior.valueDimension()
                && "a point to linearize about must have the prior's value dimension"
            );
            Difference const step = Emrys::minus(prior.space(), point, prior.mean());
            ReadVector const readMean = read.mean();
            ReadDifference const readStep = step(reads.differenceIndices());
            auto const condition =
                [&](auto const & y, auto const & cross, auto const & readJacobian) -> decltype(auto) {
                return conditionOnPredictedMeasurement<Statistics>(prior, resolved, y, cross, readJacobian, sink);
            };
            if constexpr (isLinearMethod<Method>)
            {
                return linearizeReadsAt<Space, Scalar>(
                    resolved,
                    method,
                    reads,
                    read,
                    f,
                    stateRead,
                    readMean,
                    true,
                    readStep,
                    std::monostate{},
                    condition
                );
            }
            else if constexpr (Reference::IsDistribution)
            {
                using ReadMatrix = internal::MatrixOf<
                    Scalar,
                    Reads::DifferenceSize,
                    Reads::DifferenceSize,
                    Reads::DifferenceMaxSize,
                    Reads::DifferenceMaxSize>;
                // The reference's spread over the blocks read, in its own chart, as an iterate's is in the iterate's.
                ReadMatrix const spreadCov = internal::lowerSymmetricBlock(
                    reference.reference.covarianceLower(),
                    reads.differenceIndices(),
                    reads.differenceIndices()
                );
                return linearizeReadsAt<Space, Scalar>(
                    resolved,
                    method,
                    reads,
                    read,
                    f,
                    stateRead,
                    readMean,
                    true,
                    readStep,
                    spreadCov,
                    condition
                );
            }
        }
        else if constexpr (isIterated<Method>)
        {
            if constexpr (R::MixtureNoise)
            {
                // Each component's branch is its own Iterated update, weighted as conditionOnPredictedMeasurement()
                // weights the branches of one linearization.
                static_assert(!isIntoPrior<Sink>, "conditioning in place takes noise of one component");
                auto const & noise = resolved.noise().distribution();
                using Component = std::remove_cvref_t<decltype(noise.begin()->component)>;
                using One = WithNoiseComponent<typename R::ObservedType, Component>;
                using Single = typename decltype(updateInto<true>(
                    prior,
                    std::declval<One const &>(),
                    NewPosteriors{}
                ))::value_type;
                using MeasurementSpace = typename Single::MeasurementSpaceType;
                auto const total = noise.logTotalWeight();
                decltype(auto) result = mixtureUpdateFor<Space, MeasurementSpace, Scalar>(sink);
                using Outcome = MixtureOutcome<Sink, std::remove_cvref_t<decltype(result)>>;
                if (!total)
                {
                    return Outcome{std::unexpected{total.error()}};
                }
                result.branches.reserve(std::size_t(noise.size()));
                auto evidence = LogSumExp<Scalar>{};
                Eigen::Index k = 0;
                for (auto const & entry : noise)
                {
                    auto const one = One{resolved.observed(), entry.component};
                    auto single = updateInto<true>(prior, one, NewPosteriors{});
                    if (!single)
                    {
                        return Outcome{std::unexpected{single.error()}};
                    }
                    auto & branch = single->branches.front();
                    branch.component = k++;
                    branch.logWeight = entry.logWeight - *total + branch.logLikelihood();
                    evidence.add(branch.logWeight);
                    result.branches.push_back(std::move(branch));
                }
                auto const logEvidence = evidence.value();
                MixtureEvidenceAccess::setMixtureLogLikelihood(result, logEvidence);
                for (auto & branch : result.branches)
                {
                    branch.logWeight -= logEvidence;
                }
                return mixtureOutcome<Sink>(result);
            }
            else
            {
                if constexpr (isGivenIterate<Reference>)
                {
                    // A staged update iterated already, in batches (decisions.md [batched-functions]).
                    return iteratedUpdate<Statistics>(prior, resolved, reads, read, f, stateRead, sink, reference);
                }
                else
                {
                    return iteratedUpdate<Statistics>(prior, resolved, reads, read, f, stateRead, sink);
                }
            }
        }
        else if constexpr (internal::isLinearMethod<Method> || isGivenEvaluation<Reference>)
        {
            // The method sees the measurement as affine in the blocks read, J_S (S - mu_S) plus terms
            // independent of the state, so its cross-covariance with the whole state is P_xS J_S^T,
            // with no solve against P_SS.
            auto const condition = [&](auto const & problem, auto const & linearized) -> decltype(auto) {
                using Problem = std::remove_cvref_t<decltype(problem)>;
                using Predicted = OutputWithCross<Space, typename Problem::OutputSpaceType, JacobianForm, Scalar>;
                auto const & jacobian = linearized.jacobian;
                Eigen::Index const readSize = reads.differenceIndices().size();
                auto const readJacobian = ReadLinearization{
                    jacobian.template middleCols<Reads::DifferenceSize>(problem.differenceOffset(0), readSize),
                    reads.differenceIndices(),
                    [&] {
                        using Error = typename Problem::OutputMatrix;
                        return internal::inputsCovariance<Error>(resolved, problem, jacobian);
                    }
                };
                auto cross = internal::uninitialized<typename Predicted::CrossMatrix>();
                cross.noalias() = internal::multiply(stateRead, readJacobian.jacobian.transpose());
                if constexpr (R::InputCount > 0)
                {
                    typename Problem::CrossMatrix const joint =
                        internal::multiply(problem.covarianceLower(), jacobian.transpose());
                    auto const y =
                        internal::PredictedMeasurementMoments{problem.outputSpace(), linearized.mean, jacobian, joint};
                    return internal::conditionOnPredictedMeasurement<Statistics>(
                        prior,
                        resolved,
                        y,
                        cross,
                        readJacobian,
                        sink
                    );
                }
                else
                {
                    // The blocks read are the only uncertain input, so P_SS J^T is the rows of
                    // P_xS J^T at them, borrowed rather than formed again (decisions.md [borrowed-intermediates]).
                    auto const joint = std::as_const(cross)(reads.differenceIndices(), Eigen::placeholders::all);
                    auto const y =
                        internal::PredictedMeasurementMoments{problem.outputSpace(), linearized.mean, jacobian, joint};
                    return internal::conditionOnPredictedMeasurement<Statistics>(
                        prior,
                        resolved,
                        y,
                        cross,
                        readJacobian,
                        sink
                    );
                }
            };
            if constexpr (isGivenEvaluation<Reference>)
            {
                // A staged update evaluated the function here already, in a batch (decisions.md
                // [batched-functions]).
                static_assert(std::is_same_v<Method, methods::Linearized>);
                return internal::linearizeMeasurement(
                    resolved,
                    internal::GivenLinearization<R, Reference>{resolved, reference},
                    f,
                    read,
                    condition
                );
            }
            else
            {
                return internal::linearizeMeasurement(resolved, method, f, read, condition);
            }
        }
        else if constexpr (isSecondOrderMethod<Method>)
        {
            // The second-order method's H is the Jacobian, so its cross-covariance with the whole state is P_xS H^T as
            // Linearized's is, and its innovation covariance adds Omega (decisions.md [second-order-methods]): the
            // moments over the blocks read with their own covariance, unmoved.
            using ReadMatrix = internal::MatrixOf<
                Scalar,
                Reads::DifferenceSize,
                Reads::DifferenceSize,
                Reads::DifferenceMaxSize,
                Reads::DifferenceMaxSize>;
            using ReadVector = typename MovedInput<std::remove_cvref_t<decltype(read)>>::VectorType;
            using ReadDifference = typename GaussianParams<typename Reads::JointSpace, Scalar>::DifferenceVectorType;
            ReadMatrix const readCov = internal::lowerSymmetricBlock(
                covarianceLowerOf(prior),
                reads.differenceIndices(),
                reads.differenceIndices()
            );
            ReadVector const readMean = read.mean();
            auto const condition =
                [&](auto const & y, auto const & cross, auto const & readJacobian) -> decltype(auto) {
                return conditionOnPredictedMeasurement<Statistics>(prior, resolved, y, cross, readJacobian, sink);
            };
            return linearizeReadsAt<Space, Scalar>(
                resolved,
                method,
                reads,
                read,
                f,
                stateRead,
                readMean,
                false,
                ReadDifference{},
                readCov,
                condition
            );
        }
        else
        {
            // Lift the cross-covariance from the blocks read to the full state: P_xS P_SS^-1 Sigma_Sy, which
            // is P_xS S^-T Psi with S the root that spread the points, so P_SS is not factorized again
            // (decisions.md [linearization-forms]).
            // A spread by axes that can fail gives the update its error when their root does (decisions.md
            // [sigma-point-axes]).
            // A staged update evaluated the function at the points already, in a batch (decisions.md
            // [batched-functions]).
            auto const transformed = [&] {
                if constexpr (isGivenPoints<Reference>)
                {
                    return std::apply(
                        [&](auto const &... inputs) {
                            return transformGivenPoints(
                                factoringAffine<false>(method, resolved),
                                reference,
                                f,
                                resolved.space(),
                                withCross(read),
                                inputs...
                            );
                        },
                        resolved.inputs()
                    );
                }
                else
                {
                    return internal::transformMeasurement(resolved, method, f, read);
                }
            };
            return internal::withValue(transformed(), [&](auto const & predicted) -> decltype(auto) {
                using Predicted = std::remove_cvref_t<decltype(predicted)>;
                using Solved = typename Predicted::CrossMatrix;
                Solved const solved = internal::solveWithRoot<Solved>(predicted.root(), predicted.whitenedCross());
                using MeasurementSpace = std::remove_cvref_t<decltype(predicted.output().space())>;
                typename OutputWithCross<Space, MeasurementSpace, JacobianForm, Scalar>::CrossMatrix const cross =
                    internal::multiply(stateRead, solved);
                // The measurement's Jacobian in the blocks read, Sigma_Sy^T P_SS^-1, and N + Omega, for
                // updates::Joseph.
                auto const readJacobian =
                    internal::ReadLinearization{solved.transpose(), reads.differenceIndices(), [&] {
                                                    using Error = typename Predicted::OutputMatrix;
                                                    return Error{predicted.inputsAndUnexplainedCovariance()};
                                                }};
                return internal::conditionOnPredictedMeasurement<Statistics>(
                    prior,
                    resolved,
                    predicted.output(),
                    cross,
                    readJacobian,
                    sink
                );
            });
        }
    }
}

/** update(prior, measurement) with the posteriors put where \a sink says, and each branch's NIS
 * and log-likelihood computed with the gain when \a Statistics, for a caller that will read them
 * (decisions.md [innovation-statistics]), linearized about \a reference, a linearizedAbout() reference, or
 * at the prior as usual where it is NoReference [linearization-reference]. The measurement is
 * resolved against the prior's space once, here (ResolvedMeasurement).
 */
template <bool Statistics, UncertainInput Prior, Measurement M, typename Sink, typename Reference = NoReference>
[[nodiscard]] decltype(auto)
updateInto(Prior const & prior, M const & measurement, Sink sink, Reference const & reference = {})
{
    auto const resolved = resolveMeasurement<typename Prior::Scalar>(measurement, prior.space());
    return updateResolved<Statistics>(prior, resolved, std::move(sink), reference);
}

/** update(prior, measurement), with each branch's NIS and log-likelihood computed with the gain
 * when \a Statistics, for a caller that will read them (decisions.md [innovation-statistics]), linearized
 * about \a reference where it is a linearizedAbout() reference [linearization-reference].
 */
template <bool Statistics, UncertainInput Prior, Measurement M, typename Reference = NoReference>
[[nodiscard]] auto
updateBranches(Prior const & prior, M const & measurement, Reference const & reference = {})
{
    return updateInto<Statistics>(prior, measurement, NewPosteriors{}, reference);
}

/** The MeasurementUpdate of \a Prior by \a M: what updateBranches() returns inside its
 * \c std::expected, and what a reduction policy is given (see ReductionPolicy).
 */
template <UncertainInput Prior, Measurement M>
using MeasuredUpdate =
    typename decltype(updateBranches<false>(std::declval<Prior const &>(), std::declval<M const &>()))::value_type;

/** updateBranches() filling \a into, a MeasurementUpdate of a run-time number of branches, where
 * it is: cleared and refilled within its storage, so that a caller who keeps it allocates nothing
 * once it has held as many branches (see \ref Allocation).
 *
 * \returns nothing, or GaussianError::NotPositiveDefinite if a branch's innovation covariance is
 *          not positive definite (decisions.md [innovation-cholesky]), with \a into partly filled
 */
template <
    bool Statistics,
    UncertainInput Prior,
    Measurement M,
    typename Space,
    typename MeasurementSpace,
    typename Scalar,
    typename Allocator,
    typename Reference = NoReference>
[[nodiscard]] std::expected<void, GaussianError>
updateBranchesInto(
    Prior const & prior,
    M const & measurement,
    MeasurementUpdate<Space, MeasurementSpace, std::dynamic_extent, Scalar, Allocator> & into,
    Reference const & reference = {}
)
{
    using Update = MeasurementUpdate<Space, MeasurementSpace, std::dynamic_extent, Scalar, Allocator>;
    return updateInto<Statistics>(prior, measurement, ReusedUpdate<Update>{&into}, reference);
}

/** Whether an update by \a M of several %Gaussians in \a Space can be staged as evaluateEachForUpdate()
 * stages it, one call of the model's function per batch of their means: Linearized, no uncertain input
 * of the call, and a batched function that writes its Jacobians (decisions.md [batched-functions]).
 */
template <typename Scalar, typename Space, typename M>
inline constexpr bool stagesUpdate = [] {
    using R = ResolvedMeasurement<Scalar, M, Space>;
    // A call that adapts or replaces its noise updates one state at a time (decisions.md [adaptive-noise]).
    if constexpr (R::HasMethod && R::HasFunction && !adaptsNoise<M>)
    {
        using Method = std::remove_cvref_t<decltype(std::declval<R const &>().method())>;
        return std::is_same_v<Method, methods::Linearized> && R::InputCount == 0 && R::BatchedWithJacobians;
    }
    else
    {
        return false;
    }
}();

/** Whether an Iterated update by \a M of several %Gaussians in \a Space can be staged as iterateEachForUpdate()
 * stages it, in rounds of one call of the model's function per batch of their iterates: noise of one component, and
 * an inner method that evaluateEachForUpdate() or evaluatePointsForUpdate() stages (decisions.md
 * [batched-functions], [iterated-update]).
 */
template <typename Scalar, typename Space, typename M>
inline constexpr bool stagesIteratedUpdate = [] {
    using R = ResolvedMeasurement<Scalar, M, Space>;
    // A call that adapts or replaces its noise updates one state at a time (decisions.md [adaptive-noise]).
    if constexpr (R::HasMethod && R::HasFunction && !adaptsNoise<M>)
    {
        using Method = std::remove_cvref_t<decltype(std::declval<R const &>().method())>;
        if constexpr (isIterated<Method> && !R::MixtureNoise)
        {
            using Inner = std::remove_cvref_t<decltype(std::declval<Method const &>().method)>;
            if constexpr (std::is_same_v<Inner, methods::Linearized>)
            {
                // One that keeps the prior's linearization needs it beside the last, which a stage does not keep.
                return R::InputCount == 0 && R::BatchedWithJacobians && !keepsPriorJacobian<R>;
            }
            else if constexpr (stagesPoints<Inner>)
            {
                return R::BatchedFunction;
            }
            else
            {
                return false;
            }
        }
        else
        {
            return false;
        }
    }
    else
    {
        return false;
    }
}();

/** evaluateEachForUpdate() with the model's input at state \a i written by <tt>put(i, column, resolved)</tt>, for
 * an update linearized at each state's mean, or at an Iterated update's iterate (iterateEachForUpdate()). \a put
 * may read the first \a kept scalars of \a scratch, through \a scratch, whose storage may move.
 */
template <typename Scalar, typename P, Measurement M, typename Space, typename Put, typename Scratch>
    requires(stagesUpdate<Scalar, Space, M> || stagesIteratedUpdate<Scalar, Space, M>)
[[nodiscard]] StagedEvaluations<Scalar>
evaluateEachForUpdateBy(
    P && policy,
    M const & measurement,
    Space const & space,
    Eigen::Index count,
    Put const & put,
    Scratch & scratch,
    Eigen::Index kept = 0
)
{
    auto const resolved = resolveMeasurement<Scalar>(measurement, space);
    using R = std::remove_cvref_t<decltype(resolved)>;
    using X = typename R::template InMatrix<Scalar>;
    using Y = typename R::template OutMatrix<Scalar>;
    using J = MatrixOf<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::Dynamic, Eigen::Dynamic>;
    Eigen::Index const inRows = valueDimension(resolved.in());
    Eigen::Index const outRows = valueDimension(resolved.space());
    Eigen::Index const m = differenceDimension(resolved.space());
    Eigen::Index const n = resolved.jacobianColumns();
    Eigen::Index const size = resolved.batchSize();
    Eigen::Index const columns = batchColumns<P>(count, size);
    // Every state's value, then every one's Jacobian, then one batch's input per slot.
    Eigen::Index const jacobiansAt = outRows * count;
    Eigen::Index const inputsAt = jacobiansAt + m * n * count;
    scratch.resize(std::size_t(kept + inputsAt + inRows * columns));
    Scalar * const data = scratch.data() + kept;
    forEachBatch(std::forward<P>(policy), count, size, [&](Eigen::Index begin, Eigen::Index length, Eigen::Index slot) {
        auto x = Eigen::Map<X>{data + inputsAt + inRows * slot, inRows, length};
        for (Eigen::Index j = 0; j < length; ++j)
        {
            put(begin + j, x.col(j), resolved);
        }
        resolved.evaluateBatchWithJacobians(
            Eigen::Map<X const>{x.data(), inRows, length},
            Eigen::Map<Y>{data + outRows * begin, outRows, length},
            Eigen::Map<J>{data + jacobiansAt + m * n * begin, m, n * length}
        );
    });
    return StagedEvaluations<Scalar>{data, count, outRows, m, n};
}

/** The first stages of an update by \a measurement of \a count %Gaussians in \a space, where stagesUpdate
 * says so (decisions.md [batched-functions]): the function's input at each state's mean, \a meanAt(i),
 * gathered into a column, and the function called once per batch of its batchSize() columns under
 * \a policy, writing each column's value and Jacobian into \a scratch, a buffer of \a Scalar from the
 * filter's allocator, after its first \a kept, which are the caller's and kept. Each state's update then takes
 * its StagedEvaluations::given() in place of a reference, and is, to within rounding, the one that evaluates the
 * function there itself.
 */
template <typename Scalar, typename P, Measurement M, typename Space, typename MeanAt, typename Scratch>
    requires stagesUpdate<Scalar, Space, M>
[[nodiscard]] StagedEvaluations<Scalar>
evaluateEachForUpdate(
    P && policy,
    M const & measurement,
    Space const & space,
    Eigen::Index count,
    MeanAt const & meanAt,
    Scratch & scratch,
    Eigen::Index kept = 0
)
{
    return evaluateEachForUpdateBy<Scalar>(
        std::forward<P>(policy),
        measurement,
        space,
        count,
        [&](Eigen::Index i, auto && column, auto const & resolved) {
            resolved.template gatherAtState<Scalar>(column, meanAt(i));
        },
        scratch,
        kept
    );
}

/** Whether an update by \a M of several %Gaussians in \a Space can be staged as evaluatePointsForUpdate()
 * stages it, one call of the model's function per batch of every %Gaussian's sigma points: a method
 * whose transform runs in stages (stagesPoints) and a batched function, with any coordinates that
 * affine() names factored out as transformMeasurement() factors them (decisions.md [batched-functions]).
 */
template <typename Scalar, typename Space, typename M>
inline constexpr bool stagesPointsUpdate = [] {
    using R = ResolvedMeasurement<Scalar, M, Space>;
    // A call that adapts or replaces its noise updates one state at a time (decisions.md [adaptive-noise]).
    if constexpr (R::HasMethod && R::HasFunction && !adaptsNoise<M>)
    {
        using Method = std::remove_cvref_t<decltype(std::declval<R const &>().method())>;
        if constexpr (stagesPoints<Method>)
        {
            return R::BatchedFunction;
        }
        else
        {
            return false;
        }
    }
    else
    {
        return false;
    }
}();

/** How evaluatePointsForEach() lays out the points of updates by the resolved measurement \a R and calls
 * its batched function over them: at a point, the model's input gathered from the point's arguments,
 * the blocks read and the call's uncertain inputs, as ResolvedFunction::evaluateBatch() lays out the
 * transform's own batch, or where \a Given is a BlockGivenMeasurement, from the whole state it assembles
 * from the first two, the rest and the given block, and the inputs after them, as
 * BlockGivenMeasurement::evaluateBatch() does; so that each output is the one that batch gives it.
 */
template <typename R, typename Given = void>
struct MeasurementColumns
{
    R const & resolved;   ///< the resolved measurement
    Given const * given;  ///< the model over the rest and a given block, or null where a point reads blocks

    /** \returns the rows of the model's input */
    [[nodiscard]] Eigen::Index
    rows() const
    {
        return valueDimension(resolved.in());
    }

    /** \returns no rows: the call writes into the outputs and the Jacobians alone */
    [[nodiscard]] Eigen::Index
    workRows(Eigen::Index /*l*/) const
    {
        return 0;
    }

    /** \returns the bytes of the dual numbers that \a columns columns of a batch are differentiated in, none
     * where the function writes its Jacobians
     */
    template <typename T>
    [[nodiscard]] std::size_t
    dualBytes(Eigen::Index columns) const
    {
        if constexpr (R::DifferentiatesBatches)
        {
            return batchDualBytes<T>(resolved.in(), resolved.space(), columns);
        }
        else
        {
            return 0;
        }
    }

    /** \returns the most columns one call takes */
    [[nodiscard]] Eigen::Index
    batchSize() const
    {
        return resolved.batchSize();
    }

    /** Writes the model's input at \a point, a point of \a problem's joint input, into \a column */
    template <typename Problem, typename Point, typename Column, typename Output>
    void
    put(Problem const & problem, Eigen::Index, Point const & point, Column && column, Output &&) const
    {
        using T = typename std::remove_cvref_t<Column>::Scalar;
        if constexpr (std::is_void_v<Given>)
        {
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                column = resolved.template gather<T>(
                    problem.template argumentColumns<0>(point),
                    std::tuple{problem.template argumentColumns<I + 1>(point)...}
                );
            }(std::make_index_sequence<Problem::ArgInfo::count - 1>{});
        }
        else
        {
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                resolved.template gatherAtState<T>(
                    column,
                    given->wholeState(
                        problem.template argumentColumns<0>(point),
                        problem.template argumentColumns<1>(point)
                    ),
                    problem.template argumentColumns<I + 2>(point)...
                );
            }(std::make_index_sequence<Problem::ArgInfo::count - 2>{});
        }
    }

    /** Calls the batched function over \a x, writing its values into \a outputs */
    template <typename Outputs, typename X, typename Work>
    void
    evaluate(Outputs & outputs, X const & x, Work &) const
    {
        resolved.evaluateBatch(x, outputs);
    }

    /** evaluate() with the function's Jacobian in the affine coordinates written into \a jacobians, a
     * block of columns per point, any dual numbers in \a room's \a bytes at \a slot
     */
    template <typename Outputs, typename Jacobians, typename X, typename Work, typename T>
    void
    evaluateFactored(
        Outputs & outputs,
        Jacobians & jacobians,
        X const & x,
        Work &,
        T * room,
        std::size_t bytes,
        Eigen::Index slot
    ) const
    {
        BatchDual<typename R::In, T> * duals = nullptr;
        if constexpr (R::DifferentiatesBatches)
        {
            duals = alignedBatchDuals<T, typename R::In>(room, bytes)
                  + (valueDimension(resolved.in()) + valueDimension(resolved.space())) * slot;
        }
        else
        {
            static_cast<void>(room);
            static_cast<void>(bytes);
            static_cast<void>(slot);
        }
        resolved.evaluateBatchWithAffineJacobians(x, outputs, jacobians, duals);
    }
};

/** \returns a copy of \a Problem's output space, sized as a transform over \a args sizes it, calling
 * the function once where its size is not fixed at compile time: the space a staged step's transforms
 * take with SizedOutput, so that none calls it again (evaluatePointsForEach(), decisions.md
 * [batched-functions])
 */
template <typename Problem, typename F, typename OutputSpace, typename... Args>
[[nodiscard]] OutputSpace
sizedOutputSpace(F const & f, OutputSpace const & outputSpace, Args const &... args)
{
    if constexpr (Problem::OutputSize == Eigen::Dynamic)
    {
        return Problem{f, outputSpace, args...}.outputSpace();
    }
    else
    {
        return outputSpace;
    }
}

/** \returns the sigma-point method a staged update by \a method spreads its points by: an Iterated method's
 * inner method, and \a method itself otherwise
 */
template <typename Method>
[[nodiscard]] auto const &
pointsMethodOf(Method const & method)
{
    if constexpr (isIterated<Method>)
    {
        return method.method;
    }
    else
    {
        return method;
    }
}

/// The Transform that evaluatePointsForUpdateOf() makes of each read \a Read, its inputs the types in \a Inputs.
template <typename F, typename OutputSpace, typename Read, typename Inputs>
struct PointsProblem;

/// \copydoc PointsProblem
template <typename F, typename OutputSpace, typename Read, typename... Inputs>
struct PointsProblem<F, OutputSpace, Read, std::tuple<Inputs...>>
{
    using type = Transform<F const, OutputSpace, CrossMarked<Read>, Inputs...>;  ///< the transform
};

/** The first stages of an update by \a measurement of \a count %Gaussians in \a space by a sigma-point
 * method, where stagesPointsUpdate says so, or by an Iterated one's (decisions.md [batched-functions]): each
 * state, through <tt>readAt(i, reads, use)</tt>, calls \a use with its blocks \a reads read as an
 * UncertainInput, and spreads its points over them, and the function is called once per batch of every state's
 * points under \a policy, into \a scratch, a buffer of \a Scalar from the filter's allocator, after its first
 * \a kept, which are the caller's and kept (evaluatePointsForEach()). Each state's update then takes its
 * StagedPoints::given() in place of a reference, and is, to within rounding, the one that evaluates the function at its
 * points itself, from the same read of its blocks: a GaussianMarginal for the covariance form, a RootInput of its
 * factor for the square-root form, and a RespreadInput at an Iterated update's iterate (iterateEachForUpdate()).
 */
template <typename Scalar, typename P, Measurement M, typename Space, typename ReadAt, typename Scratch>
    requires(stagesPointsUpdate<Scalar, Space, M> || stagesIteratedUpdate<Scalar, Space, M>)
[[nodiscard]] StagedPoints<Scalar>
evaluatePointsForUpdateOf(
    P && policy,
    M const & measurement,
    Space const & space,
    Eigen::Index count,
    ReadAt const & readAt,
    Scratch & scratch,
    Eigen::Index kept = 0
)
{
    auto const resolved = resolveMeasurement<Scalar>(measurement, space);
    using R = std::remove_cvref_t<decltype(resolved)>;
    auto const & reads = resolved.reads();
    // The function and the blocks read as the update makes them, so that each state's transform is its own, with
    // the call's uncertain inputs after the blocks read, as transformMeasurement() lays them out.
    auto const f = ResolvedFunction{resolved};
    using OutputSpace = std::remove_cvref_t<decltype(resolved.space())>;
    return std::apply(
        [&](auto const &... inputs) {
            // A type, not a lambda, names each read's transform: MSVC finds no local lambda named in a
            // decltype inside the lambdas below.
            using Inputs = std::tuple<std::remove_cvref_t<decltype(inputs)>...>;
            using F = std::remove_const_t<decltype(f)>;
            // The measurement space sized once, by the first state's transform.
            OutputSpace const outputSpace = [&] {
                auto sized = std::optional<OutputSpace>{};
                if (count > 0)
                {
                    readAt(Eigen::Index{0}, reads, [&](auto const & first) {
                        using Problem =
                            typename PointsProblem<F, OutputSpace, std::remove_cvref_t<decltype(first)>, Inputs>::type;
                        sized.emplace(sizedOutputSpace<Problem>(f, resolved.space(), withCross(first), inputs...));
                    });
                }
                return sized ? *sized : OutputSpace{resolved.space()};
            }();
            return evaluatePointsForEach<Scalar>(
                std::forward<P>(policy),
                factoringAffine<false>(pointsMethodOf(resolved.method()), resolved),
                count,
                [&](Eigen::Index i, auto const & use) {
                    readAt(i, reads, [&](auto const & read) {
                        using Problem =
                            typename PointsProblem<F, OutputSpace, std::remove_cvref_t<decltype(read)>, Inputs>::type;
                        use(Problem{SizedOutput{}, f, outputSpace, withCross(read), inputs...});
                    });
                },
                scratch,
                MeasurementColumns<R>{resolved, nullptr},
                kept
            );
        },
        resolved.inputs()
    );
}

/** evaluatePointsForUpdateOf() of %Gaussians in the covariance form, \a stateAt(i) state \a i, each read as
 * a GaussianMarginal of the blocks the model reads, as updateResolved() reads them.
 */
template <typename Scalar, typename P, Measurement M, typename Space, typename StateAt, typename Scratch>
    requires stagesPointsUpdate<Scalar, Space, M>
[[nodiscard]] StagedPoints<Scalar>
evaluatePointsForUpdate(
    P && policy,
    M const & measurement,
    Space const & space,
    Eigen::Index count,
    StateAt const & stateAt,
    Scratch & scratch
)
{
    using Prior = std::remove_cvref_t<decltype(stateAt(Eigen::Index{0}))>;
    return evaluatePointsForUpdateOf<Scalar>(
        std::forward<P>(policy),
        measurement,
        space,
        count,
        [&](Eigen::Index i, auto const & reads, auto const & use) {
            using Reads = std::remove_cvref_t<decltype(reads)>;
            using Read = GaussianMarginal<Prior, typename Reads::Selection, typename Reads::JointSpace>;
            use(Read{stateAt(i), reads.selection(), reads.space()});
        },
        scratch
    );
}

/** The first stages of an Iterated update by \a measurement of \a count %Gaussians in \a space, \a stateAt(i) state
 * \a i, where stagesIteratedUpdate says so (decisions.md [batched-functions], [iterated-update]): the iterations run
 * in lockstep, each round evaluating the function at the iterate of every state still iterating, in one call per
 * batch of their means under Linearized (evaluateEachForUpdateBy()) or of their sigma points under a sigma-point
 * method (evaluatePointsForUpdateOf()), and taking each one's step from its evaluation (iterateFrom()); a last round
 * evaluates every state at its last iterate. Each state's iteration is kept in \a scratch, a buffer of \a Scalar
 * from the filter's allocator, before the evaluations, under \a policy. \returns the staged iterates, whose given(i)
 * state \a i's update takes in place of a reference, and is, to within rounding, the update that iterates itself.
 */
template <typename Scalar, typename P, Measurement M, typename Space, typename StateAt, typename Scratch>
    requires stagesIteratedUpdate<Scalar, Space, M>
[[nodiscard]] auto
iterateEachForUpdate(
    P && policy,
    M const & measurement,
    Space const & space,
    Eigen::Index count,
    StateAt const & stateAt,
    Scratch & scratch
)
{
    auto const resolved = resolveMeasurement<Scalar>(measurement, space);
    using R = std::remove_cvref_t<decltype(resolved)>;
    using Reads = typename R::Reads;
    using Prior = std::remove_cvref_t<decltype(stateAt(Eigen::Index{0}))>;
    using Read = GaussianMarginal<Prior, typename Reads::Selection, typename Reads::JointSpace>;
    using ReadVector = typename MovedInput<Read>::VectorType;
    using ReadDifference = typename GaussianParams<typename Reads::JointSpace, Scalar>::DifferenceVectorType;
    using Difference = typename GaussianParams<Space, Scalar>::DifferenceVectorType;
    constexpr int N = valueDimensionAtCompileTime<DifferenceSpace<Space>>;
    constexpr int NMax = maxValueDimensionAtCompileTime<DifferenceSpace<Space>>;
    using StateReadMatrix = MatrixOf<Scalar, N, Reads::DifferenceSize, NMax, Reads::DifferenceMaxSize>;
    auto const & method = resolved.method();
    using Inner = std::remove_cvref_t<decltype(method.method)>;
    constexpr bool Spreads = !isLinearMethod<Inner>;
    using ReadMatrix = MatrixOf<
        Scalar,
        Reads::DifferenceSize,
        Reads::DifferenceSize,
        Reads::DifferenceMaxSize,
        Reads::DifferenceMaxSize>;
    using SpreadMatrix = std::conditional_t<Spreads, ReadMatrix, std::monostate>;
    auto const & reads = resolved.reads();
    auto const f = ResolvedFunction{resolved};
    Eigen::Index const n = count > 0 ? stateAt(Eigen::Index{0}).differenceDimension() : Eigen::Index{0};
    Eigen::Index const k = reads.differenceIndices().size();
    // Each state's iteration: the iterations taken, whether a step within the tolerance stopped them, the error of a
    // step that failed, the step's rows at the blocks read, and the covariance the points are spread by there
    // (StagedIterates), then the whole step delta; then the states of a round.
    Eigen::Index const spreadAt = 3 + k;
    Eigen::Index const deltaAt = spreadAt + (Spreads ? k * k : 0);
    Eigen::Index const stride = deltaAt + n;
    Eigen::Index const roundAt = stride * count;
    Eigen::Index const kept = roundAt + count;
    scratch.resize(std::size_t(kept));
    auto const record = [&](Eigen::Index i) {
        return scratch.data() + stride * i;
    };
    auto const readOf = [&](Eigen::Index i) {
        return Read{stateAt(i), reads.selection(), reads.space()};
    };
    for (Eigen::Index i = 0; i < count; ++i)
    {
        Scalar * const r = record(i);
        std::fill(r, r + stride, Scalar(0));
        if constexpr (Spreads)
        {
            auto priorReadCov = internal::uninitialized<SpreadMatrix>();
            priorReadCov = readOf(i).covarianceLower();
            Eigen::Map<ReadMatrix>{r + spreadAt, k, k} = priorReadCov;
        }
    }
    auto const stepOf = [&](Scalar const * r) {
        return ReadDifference{Eigen::Map<ReadDifference const>{r + 3, k}};
    };
    auto const spreadOf = [&]([[maybe_unused]] Scalar const * r) {
        auto spreadCov = internal::uninitialized<SpreadMatrix>();
        if constexpr (Spreads)
        {
            spreadCov = Eigen::Map<ReadMatrix const>{r + spreadAt, k, k};
        }
        return spreadCov;
    };

    // The function at the iterates of \a live states, state stateOf(j) the j-th, each as its update evaluates it
    // there (linearizeReadsAt()).
    auto const evaluateAt = [&](Eigen::Index live, auto const & stateOf) {
        if constexpr (Spreads)
        {
            return evaluatePointsForUpdateOf<Scalar>(
                policy,
                measurement,
                space,
                live,
                [&](Eigen::Index j, auto const &, auto const & use) {
                    Eigen::Index const i = stateOf(j);
                    Scalar const * const r = record(i);
                    auto const read = readOf(i);
                    ReadVector const readMean = read.mean();
                    ReadDifference const readStep = stepOf(r);
                    SpreadMatrix const spreadCov = spreadOf(r);
                    bool const moved = r[0] > Scalar(0);
                    use(RespreadInput<Read, SpreadMatrix>{
                        read,
                        moved ? ReadVector{Emrys::plus(reads.space(), readMean, readStep)} : readMean,
                        spreadCov
                    });
                },
                scratch,
                kept
            );
        }
        else
        {
            return evaluateEachForUpdateBy<Scalar>(
                policy,
                measurement,
                space,
                live,
                [&](Eigen::Index j, auto && column, auto const & at) {
                    Eigen::Index const i = stateOf(j);
                    Scalar const * const r = record(i);
                    auto const read = readOf(i);
                    ReadVector const readMean = read.mean();
                    ReadDifference const readStep = stepOf(r);
                    bool const moved = r[0] > Scalar(0);
                    ReadVector const point =
                        moved ? ReadVector{Emrys::plus(reads.space(), readMean, readStep)} : readMean;
                    column = at.template gather<Scalar>(point, std::tuple{});
                },
                scratch,
                kept
            );
        }
    };

    // State i's step from \a evaluation, the function's at its iterate, as iteratedUpdate() takes it.
    auto const advance = [&](Eigen::Index i, auto const & evaluation) {
        Prior const & prior = stateAt(i);
        Scalar * const r = record(i);
        auto const read = readOf(i);
        StateReadMatrix const stateRead = stateReadCovariance<StateReadMatrix>(covarianceLowerOf(prior), reads);
        ReadVector const readMean = read.mean();
        auto const scale = iterationScale(covarianceLowerOf(prior), Scalar(method.tolerance));
        auto const considered = consideredRows(resolved, prior.space());
        Difference delta = Eigen::Map<Difference const>{r + deltaAt, n};
        ReadDifference readStep = stepOf(r);
        auto priorReadCov = internal::uninitialized<SpreadMatrix>();
        if constexpr (Spreads)
        {
            priorReadCov = read.covarianceLower();
        }
        SpreadMatrix spreadCov = spreadOf(r);
        auto const iteration = std::size_t(r[0]);
        auto const next = linearizeReadsAt<Space, Scalar>(
            resolved,
            givenInner(resolved, method.method, evaluation),
            reads,
            read,
            f,
            stateRead,
            readMean,
            iteration > 0,
            readStep,
            spreadCov,
            [&](auto const & y, auto const & cross, auto const &) -> std::expected<Difference, GaussianError> {
                return iterateFrom<Space, Scalar>(
                    resolved,
                    reads,
                    considered,
                    priorReadCov,
                    spreadCov,
                    readMean,
                    n,
                    y,
                    cross
                );
            }
        );
        if (!next)
        {
            r[2] = Scalar(1 + static_cast<int>(next.error()));
            return;
        }
        r[1] = withinScale(*next, delta, scale) ? Scalar(1) : Scalar(0);
        delta = *next;
        readStep.noalias() = delta(reads.differenceIndices());
        r[0] = Scalar(iteration + 1);
        Eigen::Map<Difference>{r + deltaAt, n} = delta;
        Eigen::Map<ReadDifference>{r + 3, k} = readStep;
        if constexpr (Spreads)
        {
            Eigen::Map<ReadMatrix>{r + spreadAt, k, k} = spreadCov;
        }
    };

    // A round evaluates and steps the states still iterating, until none is.
    auto const roundState = [&](Eigen::Index j) {
        return Eigen::Index(scratch.data()[roundAt + j]);
    };
    for (;;)
    {
        Eigen::Index live = 0;
        for (Eigen::Index i = 0; i < count; ++i)
        {
            Scalar const * const r = record(i);
            if (std::size_t(r[0]) + 1 < method.maxIterations && r[1] == Scalar(0) && r[2] == Scalar(0))
            {
                scratch.data()[roundAt + live++] = Scalar(i);
            }
        }
        if (live == 0)
        {
            break;
        }
        auto const evaluations = evaluateAt(live, roundState);
        forEachIndex(policy, live, [&](Eigen::Index j) {
            advance(roundState(j), evaluations.given(j));
        });
    }
    auto evaluations = evaluateAt(count, [](Eigen::Index i) {
        return i;
    });
    using Evaluations = decltype(evaluations);
    return StagedIterates<Scalar, ReadDifference, SpreadMatrix, Evaluations>{
        std::move(evaluations),
        scratch.data(),
        stride,
        k,
        k
    };
}

/** Whether an update by \a M of several %Gaussians in \a Space is staged, by evaluateEachForUpdate(), by
 * evaluatePointsForUpdate(), or by iterateEachForUpdate() (decisions.md [batched-functions]).
 */
template <typename Scalar, typename Space, typename M>
inline constexpr bool stagesAnyUpdate =
    stagesUpdate<Scalar, Space, M> || stagesPointsUpdate<Scalar, Space, M> || stagesIteratedUpdate<Scalar, Space, M>;

/** The first stages of an update by \a measurement of \a count %Gaussians in \a space, \a stateAt(i) state
 * \a i: evaluateEachForUpdate() at their means where stagesUpdate says so, evaluatePointsForUpdate() where
 * stagesPointsUpdate does, and iterateEachForUpdate() for an Iterated update. \returns the staged evaluations, whose
 * given(i) each state's update takes in place of a reference.
 */
template <typename Scalar, typename P, Measurement M, typename Space, typename StateAt, typename Scratch>
    requires stagesAnyUpdate<Scalar, Space, M>
[[nodiscard]] auto
evaluateForUpdate(
    P && policy,
    M const & measurement,
    Space const & space,
    Eigen::Index count,
    StateAt const & stateAt,
    Scratch & scratch
)
{
    if constexpr (stagesUpdate<Scalar, Space, M>)
    {
        return evaluateEachForUpdate<Scalar>(
            std::forward<P>(policy),
            measurement,
            space,
            count,
            [&](Eigen::Index i) -> auto const & {
                return stateAt(i).mean();
            },
            scratch
        );
    }
    else if constexpr (stagesPointsUpdate<Scalar, Space, M>)
    {
        return evaluatePointsForUpdate<Scalar>(std::forward<P>(policy), measurement, space, count, stateAt, scratch);
    }
    else
    {
        return iterateEachForUpdate<Scalar>(std::forward<P>(policy), measurement, space, count, stateAt, scratch);
    }
}

/** \a state conditioned in place on \a measurement, whose noise has one component, as a filter
 * whose state is the update's one branch does it (decisions.md [borrowed-intermediates]).
 *
 * Linearized about \a reference where it is a linearizedAbout() reference [linearization-reference].
 * \a accept, an acceptor (see AcceptEvery), is asked on the NIS before \a state is written, as a
 * Gate on the one branch asks (decisions.md [update-outcomes]).
 *
 * \returns the update without its posterior (see FilterUpdate), accepted unless \a accept refused
 *          it, with \a state unchanged, and with the NIS and log-likelihood computed with the gain
 *          when \a Statistics or \a accept reads them; or GaussianError::NotPositiveDefinite, with
 *          \a state unchanged, if the innovation covariance is not positive definite (decisions.md
 *          [innovation-cholesky])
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
    GaussianParams<Space, Scalar> & state,
    M const & measurement,
    Reference const & reference = {},
    Accept const & accept = {}
)
{
    return updateInto<Statistics>(
        std::as_const(state),
        measurement,
        IntoPrior<GaussianParams<Space, Scalar>, Accept>{state, accept},
        reference
    );
}

}  // namespace internal

/** \ingroup Models
 * \returns \a prior conditioned on \a measurement, as weighted branches (see MeasurementUpdate).
 *
 * Only the blocks the measurement's model reads, \f$ S \f$, go through its transform. The full state
 * is then corrected through the cross-covariance
 * \f[ \Sigma_{xy} = P_{xS} \, P_{SS}^{-1} \, \Sigma_{Sy}, \f]
 * which is exact under a %Gaussian prior: \f$ E[x \mid S] \f$ is affine in \f$ S \f$, and the
 * remainder is independent of \f$ S \f$ and so of \f$ h(S) \f$. A linear method's
 * \f$ P_{SS}^{-1} \Sigma_{Sy} \f$ is its Jacobian, and a sigma-point method's
 * \f$ R^{-T} \Psi \f$, a solve with the root \f$ R \f$ that spread its points (decisions.md [linearization-forms]),
 * whose least-norm solution keeps a block known exactly fine.
 *
 * The innovation covariance must be positive definite, since each branch's gain and likelihood
 * come from its Cholesky factor (decisions.md [innovation-cholesky]). Measurement noise that is positive definite
 * makes it so; a measurement with no noise of a quantity the prior knows exactly does not, and
 * neither can rounding or an unscented transform with a negative center weight. Such an update
 * returns GaussianError::NotPositiveDefinite, whichever branch it was in. A constraint that a
 * measurement with no noise would impose is better kept by a space (see \ref Spaces) or a small
 * positive noise.
 *
 * The measurement \f$ \hat z \f$ is predicted in the measurement space, and the residual of the
 * observation from it, \f$ z \boxminus \hat z \f$, is formed there, so a bearing wraps and a
 * rotation's residual is its rotation vector. With additive noise, the measurement function is
 * transformed once, whatever the number of noise components. Component \f$ k \f$, with weight
 * \f$ w_k \f$, mean \f$ \mu_k \f$, and covariance \f$ R_k \f$, predicts the measurement
 * \f$ \hat z \boxplus \mu_k \f$ with covariance \f$ \Sigma_{zz} + R_k \f$, and its branch is the
 * Kalman update (see update()) by the observation. Its weight is
 * \f$ w_k \, p(z \mid k) / p(z) \f$. An uncertain input of the call goes through the function with
 * the blocks read, and widens \f$ \Sigma_{zz} \f$.
 *
 * The covariance is updated in the form the measurement was given (see observe()),
 * updates::Standard by default. updates::Joseph linearizes the measurement before
 * additive noise once (see statisticalLinearization()), and each component adds its own
 * \f$ R_k \f$ to the linearization error, so a precise measurement's noise is never recovered
 * by subtraction.
 *
 * The branches are the hypotheses of a %Gaussian-sum update
 * (\ref BarShalom2001 "Bar-Shalom, Li, and Kirubarajan (2001)"); with one inlier and
 * one outlier component and the Collapse policy, the result is the probabilistic data
 * association update of \ref BarShalom1975 "Bar-Shalom and Tse (1975)".
 *
 * \returns the branches, or GaussianError::NotPositiveDefinite
 *
 * \sa observe(), Measurement, \ref Models
 */
template <UncertainInput Prior, Measurement M>
[[nodiscard]] auto
update(Prior const & prior, M const & measurement)
{
    return internal::updateBranches<false>(internal::withCovariance(prior), measurement);
}

/** \ingroup Models
 * \returns \a prior conditioned on \a measurement, as update(prior, measurement) does, with the
 * measurement linearized about \a about rather than at the prior (decisions.md [linearization-reference]):
 * by Linearized at the reference's point, or by a sigma-point method over its distribution, with
 * the Jacobian carried to the prior's chart and the predicted measurement moved back along it to the
 * prior mean, and the Kalman update of the prior under that linearization. About the prior's own
 * mean, Linearized gives update(prior, measurement) to rounding; about the posterior of an update,
 * it is the next iteration of an Iterated one.
 *
 * Every noise component branches from the one linearization. An Iterated measurement, which chooses
 * its own points, refuses a reference at compile time, as does a sigma-point method given a point.
 *
 * \returns the branches, or GaussianError::NotPositiveDefinite
 *
 * \sa linearizedAbout(), \ref Models
 */
template <UncertainInput Prior, Measurement M, typename Reference>
[[nodiscard]] auto
update(Prior const & prior, M const & measurement, LinearizedAbout<Reference> const & about)
{
    return internal::updateBranches<false>(internal::withCovariance(prior), measurement, about);
}

namespace internal
{

/** The update of \a prior by \a resolved, a measurement resolved against the prior's space, once its
 * measurement is predicted: \a y, with cross-covariance \a cross between \a prior and \a y, and
 * \a readJacobian, a ReadLinearization, for updates::Joseph. One branch per noise component, as
 * update(prior, measurement) describes, with the posteriors put where \a sink says: a
 * MeasurementUpdate with NewPosteriors, and a FilterUpdate with IntoPrior, which takes noise of
 * one component.
 */
template <
    bool Statistics,
    typename Prior,
    typename R,
    typename Output,
    typename Cross,
    typename Jacobian,
    typename Sink>
[[nodiscard]] decltype(auto)
conditionOnPredictedMeasurement(
    Prior const & prior,
    R const & resolved,
    Output const & y,
    Cross const & cross,
    [[maybe_unused]] Jacobian const & readJacobian,
    Sink && sink
)
{
    using Scalar = typename Prior::Scalar;
    using Space = typename Prior::SpaceType;
    using MeasurementSpace = std::remove_cvref_t<decltype(y.space())>;
    using MeasurementVector = typename GaussianParams<MeasurementSpace, Scalar>::VectorType;
    using InnovationVector = typename GaussianParams<MeasurementSpace, Scalar>::DifferenceVectorType;
    using InnovationMatrix = typename GaussianParams<MeasurementSpace, Scalar>::MatrixType;
    MeasurementVector const observedVector = observedValue<Scalar>(resolved, y.space());

    // updates::Joseph's H and linearization error, once for every noise component: of the measurement
    // before additive noise, which each component then adds back as its own R. H is the measurement's
    // Jacobian in the columns its ReadLinearization names, and the error the N + Omega it gives, a
    // product of the propagation's, never Sigma_yy less H P H^T (decisions.md [linearization-forms]).
    auto const & form = resolved.covarianceUpdate();
    using Form = std::remove_cvref_t<decltype(form)>;
    auto const carry = resolved.covarianceCarry();
    auto const linearization = [&] {
        if constexpr (std::is_same_v<Form, updates::Joseph>)
        {
            using Result = StatisticalLinearization<Space, MeasurementSpace, Scalar>;
            typename Result::JacobianMatrix jacobian =
                Result::JacobianMatrix::Zero(y.differenceDimension(), prior.differenceDimension());
            jacobian(Eigen::placeholders::all, readJacobian.indices) = readJacobian.jacobian;
            typename Result::ErrorMatrix errorCov = readJacobian.error();
            return Result{std::move(jacobian), std::move(errorCov)};
        }
        else
        {
            return std::tuple<>{};
        }
    }();

    constexpr bool MixtureParams = R::MixtureNoise;
    static_assert(
        !(MixtureParams && isIntoPrior<std::remove_cvref_t<Sink>>),
        "conditioning in place takes noise of one component"
    );
    using Branch = UpdateBranch<Space, MeasurementSpace, Scalar>;
    constexpr bool InPlace = isIntoPrior<std::remove_cvref_t<Sink>>;
    constexpr bool BranchStatistics = Statistics || MixtureParams;
    using BranchRepair = typename R::InnovationRepair;
    // The blocks considered, which every branch keeps as the prior has them [consider-states].
    auto const considered = consideredRows(resolved, prior.space());

    // What the updates take to make updates::Joseph's terms for a noise component whose covariance is
    // noise, dense or diagonal: a callable that makes them when the form asks, and nothing for the
    // forms that never ask. noise must outlive the callable.
    auto const termsFor = [&]([[maybe_unused]] auto const & noise) {
        if constexpr (std::is_same_v<Form, updates::Joseph>)
        {
            return [&] {
                // The Jacobian is the same for every component, so the terms borrow it.
                using Linearization = StatisticalLinearization<Space, MeasurementSpace, Scalar>;
                InnovationMatrix unexplained = linearization.errorCov;
                unexplained += noise;
                return JosephTerms<typename Linearization::JacobianMatrix const &, InnovationMatrix>{
                    linearization.jacobian,
                    std::move(unexplained)
                };
            };
        }
        else
        {
            return std::tuple<>{};
        }
    };

    // The branch whose predicted measurement has mean mean and the covariance makeCov() returns,
    // conditioned on the residual z - mean, with its own posterior, or the error of a covariance
    // that is not positive definite (decisions.md [innovation-cholesky]). Its NIS and log-likelihood come from the
    // gain's factorization when they will be read, as weighting a mixture's branches reads them.
    auto const condition = [&](MeasurementVector const & mean,
                               auto const & makeCov,
                               auto const & noise,
                               Eigen::Index component) -> std::expected<Branch, GaussianError> {
        InnovationVector residual = Emrys::minus(y.space(), observedVector, mean);
        InnovationMatrix cov = makeCov();
        auto conditioned = kalmanCondition<BranchStatistics, BranchRepair>(
            prior,
            residual,
            cov,
            cross,
            form,
            termsFor(noise),
            considered,
            carry
        );
        if (!conditioned)
        {
            return std::unexpected{conditioned.error()};
        }
        return Branch{
            Scalar(0),
            std::move(conditioned->posterior),
            {std::move(residual), std::move(cov), conditioned->statistics},
            0,
            component
        };
    };

    if constexpr (MixtureParams)
    {
        auto const & noise = resolved.noise().distribution();
        auto const total = noise.logTotalWeight();
        decltype(auto) result = mixtureUpdateFor<Space, MeasurementSpace, Scalar>(sink);
        using Outcome = MixtureOutcome<std::remove_cvref_t<Sink>, std::remove_cvref_t<decltype(result)>>;
        if (!total)
        {
            return Outcome{std::unexpected{total.error()}};
        }
        result.branches.reserve(std::size_t(noise.size()));
        auto evidence = LogSumExp<Scalar>{};
        Eigen::Index k = 0;
        // A component whose covariance is not positive definite fails the whole update [innovation-cholesky].
        for (auto const & entry : noise)
        {
            auto branch = condition(
                Emrys::plus(y.space(), y.mean(), entry.component.mean()),
                [&] {
                    return innovationCovariancePlus<InnovationMatrix>(y, entry.component.covarianceLower());
                },
                entry.component.covarianceLower(),
                k++
            );
            if (!branch)
            {
                return Outcome{std::unexpected{branch.error()}};
            }
            branch->logWeight = entry.logWeight - *total + branch->logLikelihood();
            evidence.add(branch->logWeight);
            result.branches.push_back(std::move(*branch));
        }
        auto const logEvidence = evidence.value();
        MixtureEvidenceAccess::setMixtureLogLikelihood(result, logEvidence);
        for (auto & branch : result.branches)
        {
            branch.logWeight -= logEvidence;
        }
        return mixtureOutcome<std::remove_cvref_t<Sink>>(result);
    }
    else
    {
        // The one branch conditioned in place: S is made in the Innovation that keeps it, and the
        // state conditioned on it there; a failed conditioning, or one the sink's acceptor refuses
        // on its NIS, leaves the state as it was (decisions.md [update-outcomes]). The update is
        // built where it is returned, since each move of the branch would copy the innovation's
        // fixed-size residual and S: transform() initializes its value from the prvalue, and the
        // one return lets the compiler construct it in the caller's object, which Clang does in a
        // generic lambda only when its return type is written out. into is the sink, an IntoPrior.
        using InPlaceUpdate = FilterUpdate<MeasurementSpace, 1, Scalar>;
        auto const inPlace = [&](auto & into,
                                 MeasurementVector const & mean,
                                 auto const & makeCov,
                                 auto const & noise) -> std::expected<InPlaceUpdate, GaussianError> {
            auto failure = std::optional<GaussianError>{};
            bool accepted = true;
            auto const terms = termsFor(noise);
            auto result = std::expected<void, GaussianError>{}.transform([&] {
                return InPlaceUpdate{
                    {FilterBranch<MeasurementSpace, Scalar>{
                        Scalar(0),
                        Innovation<MeasurementSpace, Scalar>{
                            InnovationInPlace{},
                            InnovationVector{Emrys::minus(y.space(), observedVector, mean)},
                            makeCov,
                            [&](auto const & residual, auto & cov) {
                                auto conditioned = kalmanConditionInPlace<Statistics, BranchRepair>(
                                    into.state,
                                    residual,
                                    cov,
                                    cross,
                                    form,
                                    terms,
                                    considered,
                                    into.accept,
                                    carry
                                );
                                if (!conditioned)
                                {
                                    failure = conditioned.error();
                                    return std::optional<InnovationStatistics<Scalar>>{};
                                }
                                accepted = conditioned->accepted;
                                return conditioned->statistics;
                            }
                        },
                        0,
                        0
                    }},
                    Scalar(0),
                    true
                };
            });
            if (failure)
            {
                result = std::unexpected{*failure};
            }
            else
            {
                result->accepted = accepted;
            }
            return result;
        };

        // The one branch, or the error of its conditioning.
        auto const single = [&](MeasurementVector const & mean, auto const & makeCov, auto const & noise) {
            if constexpr (InPlace)
            {
                return inPlace(sink, mean, makeCov, noise);
            }
            else
            {
                using One = MeasurementUpdate<Space, MeasurementSpace, 1, Scalar>;
                auto branch = condition(mean, makeCov, noise, 0);
                if (!branch)
                {
                    return std::expected<One, GaussianError>{std::unexpected{branch.error()}};
                }
                return std::expected<One, GaussianError>{One{{std::move(*branch)}}};
            }
        };
        if constexpr (!R::HasAdditiveNoise)
        {
            return single(
                y.mean(),
                [&] {
                    return InnovationMatrix{y.covarianceLower()};
                },
                InnovationMatrix::Zero(y.differenceDimension(), y.differenceDimension())
            );
        }
        else
        {
            auto const & noise = resolved.noise().distribution();
            return single(
                plusNoiseMean(y.space(), y.mean(), noise),
                [&] {
                    return innovationCovariancePlus<InnovationMatrix>(y, noiseCovarianceOf(noise));
                },
                noiseCovarianceOf(noise)
            );
        }
    }
}

}  // namespace internal

/** \ingroup Models
 * The repetitions of a repeated block of a state given from outside the %Gaussian being updated, as
 * given(space, value, selection) makes it: those that \a Selection selects of the repeated block the
 * path \a P runs through, as one block, the block that is repeated for one, a repeated block of
 * their count for several.
 */
template <typename Space, typename P, typename Value, typename Selection = internal::NoSelection>
struct GivenBlock
{
    Space space;          ///< the whole state space
    Value const & value;  ///< the repetitions' value, known or an uncertain input
    Selection selection;  ///< the repetitions given
};

/** \ingroup Models
 * A block of a state given from outside the %Gaussian being updated, as given() makes it, for
 * update(prior, measurement, given): the block named by the path \a P of a state in \a Space,
 * given as \a Value. The space is a copy, since a space is empty or holds its sizes, so only the
 * value is borrowed.
 */
template <typename Space, typename P, typename Value>
struct GivenBlock<Space, P, Value, internal::NoSelection>
{
    Space space;          ///< the whole state space
    Value const & value;  ///< the block's value, known or an uncertain input
};

namespace internal
{

/** The space of what a block given by the path \a P with the selection \a Selection names in a state
 * in \a Space, as \c type: the block, the block that is repeated for one repetition, or a repeated
 * block of their count for several.
 */
template <typename Space, typename P, typename Selection>
struct GivenSpaceOf
{
    /// the space
    using type = decltype(pathChoiceSubspace<P>(std::declval<Space const &>(), std::declval<Selection const &>()));
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Space, typename P>
struct GivenSpaceOf<Space, P, NoSelection>
{
    using type = PathTag<P>;
};

/// \endcond

/** A measurement's model as a function of the rest of the state and the block named by the path
 * \a P, or the repetitions \a Selection selects of the repeated block it runs through, which together
 * make up a state in \a Space: <tt>(x, p, inputs...)</tt>, with the call's uncertain inputs after
 * them. Holds the measurement \a M resolved against \a Space, for a state in \a StateScalar.
 */
template <typename StateScalar, typename Space, typename P, typename M, typename Selection = NoSelection>
class BlockGivenMeasurement
{
public:

    /** The measurement, resolved against the whole state's space. */
    using ResolvedType = ResolvedMeasurement<StateScalar, M, Space>;

private:

    using Reads = typename ResolvedType::Reads;                         ///< the blocks the model reads
    static constexpr int N = valueDimensionAtCompileTime<Space>;        ///< the whole state's value dimension
    static constexpr int NMax = maxValueDimensionAtCompileTime<Space>;  ///< a bound on it
    static constexpr int D =
        valueDimensionAtCompileTime<DifferenceSpace<Space>>;  ///< the whole state's difference dimension
    static constexpr int DMax = maxValueDimensionAtCompileTime<DifferenceSpace<Space>>;  ///< a bound on it

    /** The given block's space. */
    using GivenSpace = typename GivenSpaceOf<Space, P, Selection>::type;

    /** Whether the given rows are one run: a block, one repetition, or whole repetitions of a
     * sequence whose increment is one. A list is given through its coordinates' indices.
     */
    static constexpr bool OneRun =
        std::is_same_v<Selection, NoSelection> || RepetitionIndex<Selection> || selectsOneRun<P, Selection>;

    /** The given block's difference dimension. */
    static constexpr int GivenD = valueDimensionAtCompileTime<DifferenceSpace<GivenSpace>>;

    /** A bound on it. */
    static constexpr int GivenDMax = maxValueDimensionAtCompileTime<DifferenceSpace<GivenSpace>>;

    /** The rest's difference dimension. */
    static constexpr int RestD = D == Eigen::Dynamic || GivenD == Eigen::Dynamic ? Eigen::Dynamic : D - GivenD;

    static constexpr int RestDMax = RestD == Eigen::Dynamic ? DMax : RestD;  ///< a bound on it

    /** The given block's value dimension. */
    static constexpr int GivenN = valueDimensionAtCompileTime<GivenSpace>;

    /** A bound on it. */
    static constexpr int GivenNMax = maxValueDimensionAtCompileTime<GivenSpace>;

    /** The indices of the given coordinates, in values and in differences, where they are not one
     * run, and of the rest's differences; nothing otherwise.
     */
    struct ListedRows
    {
        IndexVector<GivenN, GivenNMax> given;             ///< the given value coordinates
        IndexVector<GivenD, GivenDMax> givenDifferences;  ///< the given difference coordinates
        IndexVector<RestD, RestDMax> restDifferences;     ///< the difference coordinates outside them
    };

    /** \returns the given rows of \a space with \a selection where they are one run, in values, or in
     * differences if \a Difference
     */
    template <bool Difference>
    [[nodiscard]] static BlockRows
    givenRun(Space const & space, [[maybe_unused]] Selection const & selection)
    {
        if constexpr (std::is_same_v<Selection, NoSelection>)
        {
            if constexpr (Difference)
            {
                return differenceBlockRows<P>(space);
            }
            else
            {
                return blockRows<P>(space);
            }
        }
        else if constexpr (RepetitionIndex<Selection>)
        {
            return repetitionBlockRows<Difference, P>(space, selection);
        }
        else
        {
            auto const coordinates = selectionCoordinates<Difference, P>(space, selection);
            return BlockRows{coordinates.size() > 0 ? coordinates(0) : Eigen::Index{0}, coordinates.size()};
        }
    }

    /** The rest's value dimension. */
    static constexpr int RestN = N == Eigen::Dynamic || GivenN == Eigen::Dynamic ? Eigen::Dynamic : N - GivenN;

    static constexpr int RestNMax = RestN == Eigen::Dynamic ? NMax : RestN;  ///< a bound on it

public:

    /** Resolves \a measurement against \a space and the given block's rows and the rest's in it;
     * the measurement outlives this.
     */
    BlockGivenMeasurement(Space const & space, M const & measurement, Selection const & selection = {})
        : m_resolved{measurement, space}
        , m_size{valueDimension(space)}
        , m_differenceSize{differenceDimension(space)}
    {
        if constexpr (OneRun)
        {
            m_rows = givenRun<false>(space, selection);
            m_differenceRows = givenRun<true>(space, selection);
            m_rest.resize(m_size - m_rows.size);
            Eigen::Index k = 0;
            for (Eigen::Index i = 0; i < m_size; ++i)
            {
                if (i < m_rows.start || i >= m_rows.start + m_rows.size)
                {
                    m_rest(k++) = i;
                }
            }
        }
        else
        {
            m_listed.given = selectionCoordinates<false, P>(space, selection);
            m_listed.givenDifferences = selectionCoordinates<true, P>(space, selection);
            m_rows = BlockRows{0, m_listed.given.size()};
            m_differenceRows = BlockRows{0, m_listed.givenDifferences.size()};
            m_rest = complementOf<RestN, RestNMax>(m_listed.given, m_size);
            m_listed.restDifferences = complementOf<RestD, RestDMax>(m_listed.givenDifferences, m_differenceSize);
        }
    }

    /** \returns the measurement, resolved */
    [[nodiscard]] ResolvedType const &
    resolved() const
    {
        return m_resolved;
    }

    /** \returns the number of value coordinates outside the given block */
    [[nodiscard]] Eigen::Index
    restSize() const
    {
        return m_rest.size();
    }

    /** \returns the predicted measurement at the whole state assembled from the rest \a x and
     * the given block \a p, with the uncertain inputs \a inputs passed on. A Jacobian the model's
     * function returns comes back as one block per argument (see ArgumentJacobians): the rest's,
     * the given block's, and each input's (decisions.md [returned-jacobians]).
     */
    template <typename X, typename Given, typename... Inputs>
    [[nodiscard]] auto
    operator()(X const & x, Given const & p, Inputs const &... inputs) const
    {
        return splitReturned<sizeof...(Inputs)>(m_resolved.evaluateAtState(stateOf(x, p), inputs...));
    }

    /** \returns the whole state assembled from the rest \a x and the given block \a p, at which
     * operator()() evaluates the function
     */
    template <typename X, typename Given>
    [[nodiscard]] auto
    wholeState(X const & x, Given const & p) const
    {
        return stateOf(x, p);
    }

    /** \returns what operator()() returns without uncertain inputs from the function's \a value and
     * \a jacobian at the whole state, as a staged update evaluated them in a batch
     * (ResolvedMeasurement::evaluateBatchWithJacobians(), decisions.md [batched-functions]), the given block a point,
     * known exactly
     */
    template <typename Value, typename J>
    [[nodiscard]] auto
    returnedFrom(Value const & value, J const & jacobian) const
    {
        if constexpr (readsApart())
        {
            return withKnownBlock<0>(
                m_resolved.template returnedFromOutside<RestD, P>(m_differenceRows, value, jacobian)
            );
        }
        else
        {
            return splitReturned<0, false>(m_resolved.template returnedFrom<true>(value, jacobian));
        }
    }

    /** \returns the value alone of operator()(): a function given writesJacobians() asked for no
     * Jacobian, and any other's Jacobian dropped
     */
    template <typename X, typename Given, typename... Inputs>
    [[nodiscard]] auto
    valueAt(X const & x, Given const & p, Inputs const &... inputs) const
    {
        return m_resolved.evaluateValueAtState(stateOf(x, p), inputs...);
    }

    /// whether the model's function is given writesHessians(), so that hessiansPart() asks for them
    static constexpr bool WritesHessians = ResolvedType::WritesHessians;

    /** \returns operator()() of a function given writesHessians(), asked for its Hessians: a WithHessians
     * whose Jacobian and Hessians are in the joint differences of the rest \a x and then each of \a inputs,
     * the given block \a p being held fixed (decisions.md [second-order-methods])
     */
    template <typename X, typename Given, typename... Inputs>
    [[nodiscard]] auto
    hessiansAt(X const & x, Given const & p, Inputs const &... inputs) const
        requires WritesHessians
    {
        auto written = m_resolved.evaluateHessiansAtState(stateOf(x, p), inputs...);
        using Written = std::remove_cvref_t<decltype(written.jacobian)>;
        constexpr int Whole = Written::ColsAtCompileTime;
        constexpr int Cols = Whole == Eigen::Dynamic || GivenD == Eigen::Dynamic ? Eigen::Dynamic : Whole - GivenD;
        constexpr int MaxCols = Cols == Eigen::Dynamic ? Written::MaxColsAtCompileTime : Cols;
        Eigen::Index const rest = m_differenceSize - m_differenceRows.size;
        Eigen::Index const inputColumns = written.jacobian.cols() - m_differenceSize;
        auto keep = internal::uninitialized<IndexVector<Cols, MaxCols>>();
        keep.resize(rest + inputColumns);
        if constexpr (OneRun)
        {
            for (Eigen::Index j = 0; j < rest; ++j)
            {
                keep(j) = j < m_differenceRows.start ? j : j + m_differenceRows.size;
            }
        }
        else
        {
            keep.head(rest) = m_listed.restDifferences;
        }
        for (Eigen::Index j = 0; j < inputColumns; ++j)
        {
            keep(rest + j) = m_differenceSize + j;
        }
        return keptColumns<Cols, MaxCols>(std::move(written), keep);
    }

    /** The function that asks the model's function for its Hessians, hessiansAt(). */
    struct HessiansPart
    {
        BlockGivenMeasurement const & measurement;  ///< the measurement

        /** \returns hessiansAt() of \a x, \a p, and \a inputs */
        template <typename X, typename Given, typename... Inputs>
        [[nodiscard]] auto
        operator()(X const & x, Given const & p, Inputs const &... inputs) const
        {
            return measurement.hessiansAt(x, p, inputs...);
        }
    };

    /** \returns the function that asks the model's function for its Hessians, for methods::secondOrder() */
    [[nodiscard]] HessiansPart
    hessiansPart() const
        requires WritesHessians
    {
        return {*this};
    }

    /// whether values() gives the function for the value alone, which a transform evaluates
    static constexpr bool EvaluatesValues = true;

    /** The function for one call of a transform that gives a part of what operator()() gives: the
     * value alone, or without \a Values the value with the Jacobian of the blocks read outside the
     * given block, and of the given block too where \a GivenUncertain, with a KnownArgument in its place
     * otherwise.
     */
    template <bool Values, bool GivenUncertain = true>
    struct Part
    {
        BlockGivenMeasurement const & measurement;  ///< the measurement

        /** \returns the part of operator()() at \a x, \a p, and \a inputs */
        template <typename X, typename Given, typename... Inputs>
        [[nodiscard]] auto
        operator()(X const & x, Given const & p, Inputs const &... inputs) const
        {
            if constexpr (Values)
            {
                return measurement.valueAt(x, p, inputs...);
            }
            else
            {
                return measurement.template evaluateUncertain<GivenUncertain>(x, p, inputs...);
            }
        }
    };

    /** \returns the function that gives the value alone, which a transform evaluates at each of its
     * points, so that a function given writesJacobians() is asked for no Jacobian
     */
    [[nodiscard]] Part<true>
    values() const
    {
        return {*this};
    }

    /** \returns the function that gives the value with the Jacobians of the arguments that are
     * uncertain alone, \a Uncertain one flag per argument <tt>(x, p, inputs...)</tt> as a transform
     * gives them: a function given writesJacobians() is asked for no block wholly inside a given
     * block known exactly, as a point is (decisions.md [returned-jacobians])
     */
    template <bool RestUncertain, bool GivenUncertain, bool... InputsUncertain>
    [[nodiscard]] Part<false, GivenUncertain>
    uncertainJacobians() const
    {
        return {*this};
    }

    /** \returns operator()() with a function given writesJacobians() asked for the Jacobian of the
     * blocks read outside the given block alone, and of those inside it too where \a GivenUncertain
     */
    template <bool GivenUncertain, typename X, typename Given, typename... Inputs>
    [[nodiscard]] auto
    evaluateUncertain(X const & x, Given const & p, Inputs const &... inputs) const
    {
        if constexpr (!GivenUncertain && readsApart())
        {
            return withKnownBlock<sizeof...(Inputs)>(
                m_resolved.template evaluateAtStateOutside<RestD, P>(m_differenceRows, stateOf(x, p), inputs...)
            );
        }
        else
        {
            using Blocks = InputBlocks<typename ResolvedType::In>;
            auto const wanted =
                m_resolved.template blocksBeyond<std::tuple_size_v<Blocks>, GivenUncertain>([&](Eigen::Index d) {
                    if constexpr (OneRun)
                    {
                        return d >= m_differenceRows.start && d < m_differenceRows.start + m_differenceRows.size;
                    }
                    else
                    {
                        return (m_listed.givenDifferences.array() == d).any();
                    }
                });
            return splitReturned<sizeof...(Inputs), GivenUncertain>(
                m_resolved.evaluateAtStateWanted(wanted, stateOf(x, p), inputs...)
            );
        }
    }

    /// whether the transforms evaluate a batch of points in one call, evaluateBatch() (decisions.md
    /// [batched-functions])
    static constexpr bool EvaluatesBatches = ResolvedType::BatchedFunction;

    /** \returns the most points the batched function is given in one call (decisions.md [batched-functions]) */
    [[nodiscard]] Eigen::Index
    batchSize() const
        requires EvaluatesBatches
    {
        return m_resolved.batchSize();
    }

    /** Writes into \a y valueAt() at each of a batch of points by one call of the batched function,
     * point \a j at the rest <tt>restOf(j)</tt> and the given block <tt>givenOf(j)</tt>, its input
     * gathered into \a x, a column per point in the function's input space: the storage the caller
     * gives, so that nothing is allocated (decisions.md [batched-functions], [allocation]).
     */
    template <typename X, typename Y, typename RestOf, typename GivenOf>
    void
    valuesOfBatch(X & x, Y && y, RestOf const & restOf, GivenOf const & givenOf) const
        requires EvaluatesBatches
    {
        using T = typename std::remove_cvref_t<X>::Scalar;
        m_resolved.template gatherColumnsFromRows<T>(
            x,
            [&](Eigen::Index j) {
                return stateOf(restOf(j), givenOf(j));
            },
            Eigen::Index{0}
        );
        m_resolved.evaluateBatch(x, y);
    }

    /** Writes into \a y the predicted measurement at a batch of points by one call of the batched
     * function: point \a j at the whole state assembled from column \a j of \a xs, the rest, and of
     * \a p, the given block, or \a p itself where it has one column, as a block known exactly does,
     * with column \a j of each of \a inputs
     */
    template <typename Y, typename Xs, typename Given, typename... Inputs>
    void
    evaluateBatch(Y & y, Xs const & xs, Given const & p, Inputs const &... inputs) const
        requires EvaluatesBatches
    {
        using T = typename Xs::Scalar;
        using States = MatrixOf<T, N, Y::ColsAtCompileTime, NMax, Y::MaxColsAtCompileTime>;
        Eigen::Index const count = xs.cols();
        EMRYS_FILTER_ASSERT(
            xs.rows() == m_rest.size() && p.rows() == m_rows.size && (p.cols() == 1 || p.cols() == count)
            && "the blocks do not fit the space"
        );
        auto states = internal::uninitialized<States>();
        states.resize(m_size, count);
        for (Eigen::Index j = 0; j < count; ++j)
        {
            auto state = states.col(j);
            state(m_rest) = xs.col(j);
            if constexpr (OneRun)
            {
                middleRowsOf<GivenN>(state, m_rows.start, m_rows.size) =
                    p.col(p.cols() == 1 ? 0 : j).template cast<T>();
            }
            else
            {
                state(m_listed.given) = p.col(p.cols() == 1 ? 0 : j).template cast<T>();
            }
        }
        m_resolved.evaluateStateColumns(y, states, inputs...);
    }

private:

    /** \returns the whole state assembled from the rest \a x and the given block \a p */
    template <typename X, typename Given>
    [[nodiscard]] auto
    stateOf(X const & x, Given const & p) const
    {
        using T = ScalarOf<X>;
        EMRYS_FILTER_ASSERT(x.size() == m_rest.size() && p.size() == m_rows.size && "the blocks do not fit the space");
        auto state = internal::uninitialized<Eigen::Matrix<T, N, 1, Eigen::ColMajor, NMax, 1>>();
        state.resize(m_size);
        state(m_rest) = x;
        if constexpr (OneRun)
        {
            middleRowsOf<GivenN>(state, m_rows.start, m_rows.size) = p.template cast<T>();
        }
        else
        {
            state(m_listed.given) = p.template cast<T>();
        }
        return state;
    }

    /** \returns whether the Jacobian of the blocks read outside the given block is written over the rest's differences
     * at once, as the types say (ResolvedMeasurement::readsApartFrom()), rather than split from the whole state's
     */
    [[nodiscard]] static consteval bool
    readsApart()
    {
        if constexpr (std::is_same_v<Selection, NoSelection>)
        {
            return ResolvedType::template readsApartFrom<P>();
        }
        else
        {
            return false;
        }
    }

    /** \returns \a returned, what the resolved measurement returned with a Jacobian over the rest's differences, with
     * the Jacobian as operator()() returns it, given \a InputCount uncertain inputs, and a KnownArgument for the given
     * block
     */
    template <std::size_t InputCount, typename Returned>
    [[nodiscard]] static auto
    withKnownBlock(Returned && returned)
    {
        if constexpr (!isWithJacobian<std::remove_cvref_t<Returned>>)
        {
            return std::forward<Returned>(returned);
        }
        else
        {
            return withJacobian(std::move(returned.value), [&]<std::size_t... K>(std::index_sequence<K...>) {
                auto const & blocks = returned.jacobian;
                using Tuple = std::tuple<
                    std::remove_cvref_t<decltype(jacobianBlock<0>(blocks))>,
                    KnownArgument,
                    std::remove_cvref_t<decltype(jacobianBlock<1 + K>(blocks))>...>;
                return ArgumentJacobians<Tuple>{
                    Tuple{jacobianBlock<0>(blocks), KnownArgument{}, jacobianBlock<1 + K>(blocks)...}
                };
            }(std::make_index_sequence<InputCount>{}));
        }
    }

    /** \returns \a returned, what the resolved measurement returned at a whole state, with a
     * Jacobian split as operator()() returns it, given \a InputCount uncertain inputs, with a KnownArgument for the
     * given block unless \a GivenUncertain
     */
    template <std::size_t InputCount, bool GivenUncertain = true, typename Returned>
    [[nodiscard]] auto
    splitReturned(Returned && returned) const
    {
        if constexpr (!isWithJacobian<std::remove_cvref_t<Returned>>)
        {
            return std::forward<Returned>(returned);
        }
        else
        {
            return withJacobian(
                std::move(returned.value),
                splitJacobian<GivenUncertain>(returned.jacobian, std::make_index_sequence<InputCount>{})
            );
        }
    }

    /** \returns the Jacobian \a blocks the function returned, one over the whole state's differences
     * and then one per uncertain input, as ArgumentJacobians over <tt>(x, p, inputs...)</tt>: the
     * whole state's split into the rest's columns and the given block's, or a KnownArgument unless \a GivenUncertain
     */
    template <bool GivenUncertain, typename Blocks, std::size_t... K>
    [[nodiscard]] auto
    splitJacobian(Blocks const & blocks, std::index_sequence<K...>) const
    {
        auto const & whole = jacobianBlock<0>(blocks);
        using Whole = std::remove_cvref_t<decltype(whole)>;
        using Scalar = typename Whole::Scalar;
        constexpr int Rows = Whole::RowsAtCompileTime;
        constexpr int MaxRows = Whole::MaxRowsAtCompileTime;
        using RestJacobian = MatrixOf<Scalar, Rows, RestD, MaxRows, RestDMax>;
        auto rest = [&] {
            if constexpr (OneRun)
            {
                Eigen::Index const before = m_differenceRows.start;
                Eigen::Index const after = m_differenceSize - m_differenceRows.start - m_differenceRows.size;
                RestJacobian restColumns(whole.rows(), before + after);
                restColumns.leftCols(before) = whole.leftCols(before);
                restColumns.rightCols(after) = whole.rightCols(after);
                return restColumns;
            }
            else
            {
                return RestJacobian{whole(Eigen::placeholders::all, m_listed.restDifferences)};
            }
        }();
        auto given = [&] {
            using GivenJacobian = MatrixOf<Scalar, Rows, GivenD, MaxRows, GivenDMax>;
            if constexpr (!GivenUncertain)
            {
                return KnownArgument{};
            }
            else if constexpr (OneRun)
            {
                return GivenJacobian{middleColsOf<GivenD>(whole, m_differenceRows.start, m_differenceRows.size)};
            }
            else
            {
                return GivenJacobian{whole(Eigen::placeholders::all, m_listed.givenDifferences)};
            }
        }();
        using Tuple =
            std::tuple<RestJacobian, decltype(given), std::remove_cvref_t<decltype(jacobianBlock<1 + K>(blocks))>...>;
        return ArgumentJacobians<Tuple>{Tuple{std::move(rest), std::move(given), jacobianBlock<1 + K>(blocks)...}};
    }

    ResolvedType m_resolved;              ///< the measurement, resolved
    BlockRows m_rows;                     ///< the given block's rows
    BlockRows m_differenceRows;           ///< the given block's rows among the differences
    Eigen::Index m_size;                  ///< the whole state's value dimension
    Eigen::Index m_differenceSize;        ///< the whole state's difference dimension
    IndexVector<RestN, RestNMax> m_rest;  ///< the rows outside the given block
    EMRYS_FILTER_NO_UNIQUE_ADDRESS std::conditional_t<OneRun, NoSelection, ListedRows>
        m_listed{};  ///< a list's indices

    /** \returns the indices from 0 to \a size that are not among \a taken, in order */
    template <int Size, int MaxSize, typename Taken>
    [[nodiscard]] static IndexVector<Size, MaxSize>
    complementOf(Taken const & taken, Eigen::Index size)
    {
        auto result = internal::uninitialized<IndexVector<Size, MaxSize>>();
        result.resize(size - taken.size());
        Eigen::Index k = 0;
        for (Eigen::Index i = 0; i < size; ++i)
        {
            if ((taken.array() != i).all())
            {
                result(k++) = i;
            }
        }
        return result;
    }
};

}  // namespace internal

/** \ingroup Models
 * \returns the block named by the path \a P (a tag or a TagPath) of a state in \a space, given
 * as \a value from outside the %Gaussian being updated, for update(prior, measurement, given):
 * a vector when the block is known exactly, or an uncertain input such as a %Gaussian,
 * independent of the rest of the state. The mark copies the space and refers to \a value, so it
 * is valid while \a value is; a temporary value is rejected.
 */
template <typename P, typename Space, typename Value>
[[nodiscard]] GivenBlock<Space, P, Value>
given(Space const & space, Value const & value)
{
    return {space, value};
}

/** \ingroup Models
 * given() of a temporary value is deleted: the mark refers to the value, which would be gone at
 * the end of the full expression, so a mark kept in a variable would dangle. Store the value
 * first.
 */
template <typename P, typename Space, typename Value>
void
given(Space const & space, Value const && value) = delete;

/** \ingroup Models
 * \returns the repetitions that \a selection selects of the repeated block the path \a P runs
 * through, of a state in \a space, given as \a value from outside the %Gaussian being updated
 * (decisions.md [placed-selected-values]): one repetition, whose value is in the block that is
 * repeated, or a sequence or a list of them, whose value is of them in the order selected. The mark
 * copies the space and the selection and refers to \a value, as given(space, value) does.
 */
template <typename P, typename Space, typename Value, typename Selection>
    requires(internal::RepetitionIndex<Selection> || internal::RepetitionSelection<Selection>)
[[nodiscard]] auto
given(Space const & space, Value const & value, Selection const & selection)
{
    if constexpr (internal::RepetitionIndex<Selection>)
    {
        return GivenBlock<Space, internal::AsTagPath<P>, Value, Eigen::Index>{space, value, Eigen::Index(selection)};
    }
    else
    {
        return GivenBlock<Space, internal::AsTagPath<P>, Value, Selection>{space, value, selection};
    }
}

/** \ingroup Models
 * given() of a temporary value is deleted, as for a block.
 */
template <typename P, typename Space, typename Value, typename Selection>
void
given(Space const &, Value const &&, Selection const &) = delete;

namespace internal
{

/** update(prior, measurement, givenBlock) with the model over the rest and the given block already
 * resolved as \a f, so that a caller updating many Gaussians, each given its own value of the
 * block, as a Rao-Blackwellized filter does, resolves it once; \a value is the given block's value, and the
 * posteriors go where \a sink says, as conditionOnPredictedMeasurement() puts them.
 * Where \a given is a GivenEvaluation, a staged update's evaluation of the function at the whole
 * state (evaluateEachForUpdate()), the update linearizes from it rather than calling the function, and
 * where it is a GivenPoints, a staged update's outputs at the update's sigma points (givenProblemFor()),
 * it takes their moments from them.
 */
template <
    bool Statistics,
    UncertainInput Prior,
    typename StateScalar,
    typename Space,
    typename P,
    typename M,
    typename Selection,
    typename Value,
    typename Given,
    typename Sink>
[[nodiscard]] auto
updateGivenInto(
    Prior const & prior,
    BlockGivenMeasurement<StateScalar, Space, P, M, Selection> const & f,
    Value const & value,
    Given const & given,
    Sink && sink
)
{
    auto const & resolved = f.resolved();
    using R = std::remove_cvref_t<decltype(resolved)>;
    static_assert(
        R::HasMethod,
        "a Kalman update pushes the prior through the model by a method: observe(method, model, z)"
    );
    static_assert(!internal::isIterated<typename R::Method>, "an update given a block does not support Iterated yet");
    static_assert(
        !considersInto<typename R::ConsiderType, P>,
        "consider() names blocks of the rest, the Gaussian part; the given block is known at each point, and "
        "there is nothing of it to consider (decisions.md [consider-states])"
    );
    EMRYS_FILTER_ASSERT(
        prior.valueDimension() == f.restSize() && "the prior must cover the state outside the given block"
    );
    auto const & method = resolved.method();
    auto const predicted = [&] {
        if constexpr (isGivenEvaluation<Given>)
        {
            static_assert(std::is_same_v<std::remove_cvref_t<decltype(method)>, methods::Linearized>);
            static_assert(R::InputCount == 0);
            return internal::transformGiven(given, f, resolved.space(), withCross(prior), value);
        }
        else if constexpr (isGivenPoints<Given>)
        {
            return std::apply(
                [&](auto const &... inputs) {
                    return internal::transformGivenPoints(
                        method,
                        given,
                        f,
                        resolved.space(),
                        withCross(prior),
                        value,
                        inputs...
                    );
                },
                resolved.inputs()
            );
        }
        else
        {
            return std::apply(
                [&](auto const &... inputs) {
                    return internal::transformMeasurementOver(resolved, method, f, withCross(prior), value, inputs...);
                },
                resolved.inputs()
            );
        }
    }();
    // The measurement reads the whole prior, so its linearization is the predicted measurement's own, which only
    // updates::Joseph reads.
    constexpr int N = valueDimensionAtCompileTime<DifferenceSpace<typename Prior::SpaceType>>;
    constexpr int NMax = maxValueDimensionAtCompileTime<DifferenceSpace<typename Prior::SpaceType>>;
    [[maybe_unused]] auto const all = internal::consecutiveIndices<N, NMax>(0, prior.differenceDimension());
    auto const linearization = [&] {
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(resolved.covarianceUpdate())>, updates::Joseph>)
        {
            using Predicted = std::remove_cvref_t<decltype(predicted)>;
            return internal::ReadLinearization{typename Predicted::JacobianMatrix{predicted.jacobian()}, all, [&] {
                                                   using Error = typename Predicted::OutputMatrix;
                                                   return Error{predicted.inputsAndUnexplainedCovariance()};
                                               }};
        }
        else
        {
            return std::tuple<>{};
        }
    }();
    return internal::conditionOnPredictedMeasurement<Statistics>(
        prior,
        resolved,
        predicted.output(),
        predicted.crossCovariance(),
        linearization,
        std::forward<Sink>(sink)
    );
}

/** updateGivenInto() with a new posterior in each branch, one per noise component: what a policy that reduces
 * several branches, or one of the user's own, is given.
 */
template <
    bool Statistics,
    UncertainInput Prior,
    typename StateScalar,
    typename Space,
    typename P,
    typename M,
    typename Selection,
    typename Value,
    typename Given = NoReference>
[[nodiscard]] auto
updateBranchesWith(
    Prior const & prior,
    BlockGivenMeasurement<StateScalar, Space, P, M, Selection> const & f,
    Value const & value,
    Given const & given = {}
)
{
    return updateGivenInto<Statistics>(prior, f, value, given, NewPosteriors{});
}

/** \a rest, a %Gaussian over a state outside a given block, conditioned in place on the measurement \a f, whose noise
 * has one component, at the block's \a value: updateInPlace() with the block given (decisions.md
 * [borrowed-intermediates], [rao-blackwellized-core]). \a accept, an acceptor (see AcceptEvery), is asked on the NIS
 * before \a rest is written, and \a given is as updateGivenInto() takes it.
 *
 * \returns what updateInPlace() returns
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
    typename Accept = AcceptEvery,
    typename Given = NoReference>
[[nodiscard]] auto
updateInPlaceGiven(
    GaussianParams<Rest, Scalar> & rest,
    BlockGivenMeasurement<StateScalar, Space, P, M, Selection> const & f,
    Value const & value,
    Accept const & accept = {},
    Given const & given = {}
)
{
    return updateGivenInto<Statistics>(
        std::as_const(rest),
        f,
        value,
        given,
        IntoPrior<GaussianParams<Rest, Scalar>, Accept>{rest, accept}
    );
}

/** Calls \a use with the Transform that updateBranchesWith(prior, f, value) takes its sigma points over, of
 * \a f, the model over the rest and a given block, with \a prior marked for the cross-covariance and
 * the given block's value \a value: the first stage of a staged update (evaluatePointsForEach(),
 * decisions.md [batched-functions]).
 */
template <
    UncertainInput Prior,
    typename StateScalar,
    typename Space,
    typename P,
    typename M,
    typename Selection,
    typename Value,
    typename Use>
void
givenProblemFor(
    Prior const & prior,
    BlockGivenMeasurement<StateScalar, Space, P, M, Selection> const & f,
    Value const & value,
    std::remove_cvref_t<decltype(f.resolved().space())> const & outputSpace,
    Use const & use
)
{
    auto const marked = withCross(prior);
    using OutputSpace = std::remove_cvref_t<decltype(f.resolved().space())>;
    std::apply(
        [&](auto const &... inputs) {
            using Problem = Transform<
                BlockGivenMeasurement<StateScalar, Space, P, M, Selection> const,
                OutputSpace,
                std::remove_cvref_t<decltype(marked)>,
                Value,
                std::remove_cvref_t<decltype(inputs)>...>;
            use(Problem{SizedOutput{}, f, outputSpace, marked, value, inputs...});
        },
        f.resolved().inputs()
    );
}

/** \returns the measurement space that givenProblemFor(prior, f, value, outputSpace, use) takes,
 * sized as a transform over \a prior and \a value sizes it (sizedOutputSpace())
 */
template <
    UncertainInput Prior,
    typename StateScalar,
    typename Space,
    typename P,
    typename M,
    typename Selection,
    typename Value>
[[nodiscard]] std::remove_cvref_t<
    decltype(std::declval<BlockGivenMeasurement<StateScalar, Space, P, M, Selection> const &>().resolved().space())>
givenOutputSpace(
    Prior const & prior,
    BlockGivenMeasurement<StateScalar, Space, P, M, Selection> const & f,
    Value const & value
)
{
    auto const marked = withCross(prior);
    using OutputSpace = std::remove_cvref_t<decltype(f.resolved().space())>;
    return std::apply(
        [&](auto const &... inputs) {
            using Problem = Transform<
                BlockGivenMeasurement<StateScalar, Space, P, M, Selection> const,
                OutputSpace,
                std::remove_cvref_t<decltype(marked)>,
                Value,
                std::remove_cvref_t<decltype(inputs)>...>;
            return sizedOutputSpace<Problem>(f, f.resolved().space(), marked, value, inputs...);
        },
        f.resolved().inputs()
    );
}

/** Whether \a T is a GivenBlock, which an update taking a policy in its place refuses. */
template <typename T>
inline constexpr bool isGivenBlock = false;

/** A GivenBlock is one. */
template <typename Space, typename P, typename Value, typename Selection>
inline constexpr bool isGivenBlock<GivenBlock<Space, P, Value, Selection>> = true;

/** \returns the repetitions \a givenBlock gives, or NoSelection where it gives a whole block */
template <typename Space, typename P, typename Value, typename Selection>
[[nodiscard]] Selection
givenSelection(GivenBlock<Space, P, Value, Selection> const & givenBlock)
{
    if constexpr (std::is_same_v<Selection, NoSelection>)
    {
        return {};
    }
    else
    {
        return givenBlock.selection;
    }
}

/** A measurement with a block of the state given, as a step that updates several Gaussians, each
 * given the same value, passes it on (an IMM's modes, given a cell's center): \a F, a
 * BlockGivenMeasurement or a reference to one, and the block's value.
 */
template <typename F, typename Value>
struct GivenMeasurement
{
    F overRest;           ///< the measurement over the rest and the given block, resolved
    Value const & value;  ///< the given block's value, known or an uncertain input
};

/** A measurement with a block given, as GivenMeasurement holds one: its \c overRest, a
 * BlockGivenMeasurement, and its \c value.
 */
template <typename G>
concept GivenMeasurementLike = requires(G const & given) {
    given.overRest.resolved();
    given.value;
};

/** update(prior, measurement, givenBlock), with each branch's NIS and log-likelihood computed with
 * the gain when \a Statistics, for a caller that will read them (decisions.md [innovation-statistics]).
 */
template <
    bool Statistics,
    UncertainInput Prior,
    Measurement M,
    typename Space,
    typename P,
    typename Value,
    typename Selection>
[[nodiscard]] auto
updateBranches(Prior const & prior, M const & measurement, GivenBlock<Space, P, Value, Selection> const & givenBlock)
{
    auto const f = BlockGivenMeasurement<typename Prior::Scalar, Space, P, M, Selection>{
        givenBlock.space,
        measurement,
        givenSelection(givenBlock)
    };
    return updateBranchesWith<Statistics>(prior, f, givenBlock.value);
}

}  // namespace internal

/** \ingroup Models
 * \returns \a prior, a %Gaussian over the rest of a state, conditioned on \a measurement, with
 * the block that \a givenBlock names given separately: weighted branches over the rest, or the error,
 * as update(prior, measurement) returns them.
 *
 * The measurement's model reads blocks of the whole state by tag path as usual; the given block
 * comes from \a givenBlock, and the others from \a prior, whose space is the rest of the state in order.
 * A given value is known exactly, as a grid point or a particle is. A given %Gaussian is an
 * independent uncertain input: its uncertainty widens the predicted measurement, but it is not
 * conditioned on the measurement, so a later update treats it as independent again. This is
 * the update of a Rao-Blackwellized filter's conditional %Gaussian given its point.
 *
 * The transform covers the whole rest and not only the blocks the model reads, and a sigma-point method spreads
 * its points over all of it, so a model's affine() saves no evaluations here (decisions.md [affine-coordinates]).
 * methods::iterated() is refused.
 *
 * \code
 * // prior over Composite<Velocity, Bias>, given Position of Composite<Position, Velocity, Bias>
 * auto const updated = update(prior, observe(methods::unscented(), rangePlusBias, z), given<Position>(State{},
 * cellCenter));
 * \endcode
 *
 * \sa given(), RbPointMassFilter
 */
template <UncertainInput Prior, Measurement M, typename Space, typename P, typename Value, typename Selection>
[[nodiscard]] auto
update(Prior const & prior, M const & measurement, GivenBlock<Space, P, Value, Selection> const & givenBlock)
{
    return internal::updateBranches<false>(internal::withCovariance(prior), measurement, givenBlock);
}

}  // namespace Emrys
