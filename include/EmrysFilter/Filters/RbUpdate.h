#pragma once

/** \file
 * The update that the Rao-Blackwellized filters share (decisions.md [rb-point-mass], [rao-blackwellized-core],
 * [rb-particle-filter]): every point's %Gaussian conditioned on a measurement given the point, with one transform for
 * all points under a shared covariance or one Kalman update each, into the reused PointLikelihoods. Everything here is
 * in `internal`. Read RbPointMassFilter.h and RbParticleFilter.h next.
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <expected>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <EmrysFilter/Core/Allocation.h>
#include <EmrysFilter/Core/Execution.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Core/Weights.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Distributions/Conditionals.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/PointForms.h>
#include <EmrysFilter/Distributions/SampleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Distributions/Statistics.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/Likelihood.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Models/UdSteps.h>

namespace Emrys
{

namespace internal
{

/** Each point's log-likelihood and NIS from an update given each point, in storage reused across
 * updates. A point the policy rejected has log-likelihood \f$ -\infty \f$ and NIS NaN; a point
 * whose update failed also has its error (decisions.md [innovation-cholesky]).
 */
template <typename Scalar, typename Allocator = DefaultAllocator>
struct PointLikelihoods
{
    /** Empty storage that allocates through \a allocator. */
    explicit PointLikelihoods(Allocator const & allocator = {})
        : logLikelihoodData(ReBound<Allocator, Scalar>(allocator))
        , nisData(ReBound<Allocator, Scalar>(allocator))
        , errorData(ReBound<Allocator, std::optional<GaussianError>>(allocator))
        , batchData(ReBound<Allocator, Scalar>(allocator))
    {}

    /** Makes every one of \a count points rejected, for an innovation of \a size difference coordinates. */
    void
    reject(Eigen::Index count, Eigen::Index size)
    {
        logLikelihoodData.assign(std::size_t(count), -Eigen::NumTraits<Scalar>::infinity());
        nisData.assign(std::size_t(count), Eigen::NumTraits<Scalar>::quiet_NaN());
        errorData.assign(std::size_t(count), std::nullopt);
        innovationSize = size;
    }

    /** Reserves room for \a count points. */
    void
    reserve(Eigen::Index count)
    {
        logLikelihoodData.reserve(std::size_t(count));
        nisData.reserve(std::size_t(count));
        errorData.reserve(std::size_t(count));
    }

    /** \returns nothing, or the error of the first point whose update failed */
    [[nodiscard]] std::expected<void, GaussianError>
    firstError() const
    {
        for (auto const & error : errorData)
        {
            if (error)
            {
                return std::unexpected{*error};
            }
        }
        return {};
    }

    /** \returns the number of points */
    [[nodiscard]] Eigen::Index
    size() const
    {
        return Eigen::Index(logLikelihoodData.size());
    }

    /** \returns each point's log-likelihood, as a writable map */
    [[nodiscard]] auto
    logLikelihoods()
    {
        return Eigen::Map<Eigen::Array<Scalar, Eigen::Dynamic, 1>>{logLikelihoodData.data(), size()};
    }

    /** \returns each point's log-likelihood */
    [[nodiscard]] auto
    logLikelihoods() const
    {
        return Eigen::Map<Eigen::Array<Scalar, Eigen::Dynamic, 1> const>{logLikelihoodData.data(), size()};
    }

    /** \returns each point's NIS, as a writable map */
    [[nodiscard]] auto
    nis()
    {
        return Eigen::Map<Eigen::Array<Scalar, Eigen::Dynamic, 1>>{nisData.data(), size()};
    }

    /** \returns each point's NIS */
    [[nodiscard]] auto
    nis() const
    {
        return Eigen::Map<Eigen::Array<Scalar, Eigen::Dynamic, 1> const>{nisData.data(), size()};
    }

    Buffer<Scalar, Allocator> logLikelihoodData;                ///< each point's log-likelihood
    Buffer<Scalar, Allocator> nisData;                          ///< each point's NIS
    Buffer<std::optional<GaussianError>, Allocator> errorData;  ///< each point's error, if its update failed
    Buffer<Scalar, Allocator> batchData;                        ///< a batched likelihood's input, a column per point
    Eigen::Index innovationSize = 0;                            ///< the innovation's difference dimension
};

/** Reaches the PointLikelihoods a Rao-Blackwellized filter's update result keeps, for the filter
 * that fills it.
 */
struct PointLikelihoodsAccess
{
    /** \returns \a result's per-point storage */
    template <typename Result>
    [[nodiscard]] static auto &
    points(Result & result)
    {
        return result.m_points;
    }

    /** \returns the cells \a result records, for a point-mass filter's */
    template <typename Result>
    [[nodiscard]] static auto &
    cells(Result & result)
    {
        return result.m_cells;
    }
};

/** Calls \a use(i, value) with the value of the measurement \a f, a BlockGivenMeasurement, at each of \a points and
 * the mean of its %Gaussian in \a conditionals: the points a for-each under \a policy, or, where the function is
 * batched, in batches of its batchSize() under Sequential, its input and output in \a result's scratch (decisions.md
 * [batched-functions]).
 */
template <ExecutionPolicy P, typename Points, typename Store, typename Given, typename Likelihoods, typename Use>
void
forEachPointMeasurement(
    P && policy,
    Points const & points,
    Store const & conditionals,
    Given const & f,
    Likelihoods & result,
    Use const & use
)
{
    using Scalar = typename Store::Scalar;
    if constexpr (Given::EvaluatesBatches)
    {
        auto const & resolved = f.resolved();
        using R = std::remove_cvref_t<decltype(resolved)>;
        using InMatrix = typename R::template InMatrix<Scalar>;
        using OutMatrix = typename R::template OutMatrix<Scalar>;
        Eigen::Index const count = points.size();
        Eigen::Index const inRows = valueDimension(resolved.in());
        Eigen::Index const outRows = valueDimension(resolved.space());
        Eigen::Index const size = resolved.batchSize();
        Eigen::Index const columns = batchColumns<P>(count, size);
        result.batchData.resize(std::size_t((inRows + outRows) * columns));
        Scalar * const data = result.batchData.data();
        forEachBatch(
            std::forward<P>(policy),
            count,
            size,
            [&](Eigen::Index begin, Eigen::Index length, Eigen::Index slot) {
                auto x = Eigen::Map<InMatrix>{data + inRows * slot, inRows, length};
                auto values = Eigen::Map<OutMatrix>{data + inRows * columns + outRows * slot, outRows, length};
                f.valuesOfBatch(
                    x,
                    values,
                    [&](Eigen::Index j) {
                        return conditionals.mean(begin + j);
                    },
                    [&](Eigen::Index j) {
                        return points.center(begin + j);
                    }
                );
                for (Eigen::Index j = 0; j < length; ++j)
                {
                    use(begin + j, values.col(j));
                }
            }
        );
    }
    else
    {
        forEachIndex(std::forward<P>(policy), points.size(), [&](Eigen::Index i) {
            use(i, f.valueAt(conditionals.mean(i), points.center(i)));
        });
    }
}

/** updateGivenShared() of points whose shared covariance is held as factors, in the square-root or U-D form, with the
 * measurement resolved as \a f: one linearization at point \a reference and one update of the factors
 * (sharedFormUpdate()) serve every point, so no covariance is formed.
 *
 * \returns nothing, or, with \a posterior unspecified, the GaussianError of the update of the factors
 */
template <ExecutionPolicy P, typename Points, typename Store, typename Given, typename Likelihoods>
[[nodiscard]] std::expected<void, GaussianError>
updateFactorsGivenShared(
    P && policy,
    Points const & points,
    Store const & conditionals,
    Eigen::Index reference,
    Given const & f,
    Likelihoods & result,
    Store & posterior
)
{
    using Scalar = typename Store::Scalar;
    auto const & resolved = f.resolved();
    using R = std::remove_cvref_t<decltype(resolved)>;
    auto const prior = conditionals.conditional(reference);
    auto const considered = consideredRows(resolved, prior.space());
    // The measurement space, sized, with the update, both computed while the reference point's value lives.
    auto const outcome = withPoint(points, reference, [&](auto const & sampled) {
        return withValue(
            linearizeGivenBlock<Scalar>(givenBlockPrior<typename R::Method>(prior), f, sampled),
            [&](auto const & linearization) {
                auto updated = sharedFormUpdate(prior, linearization, considered, resolved.covarianceUpdate());
                using MeasurementSpace = typename std::remove_cvref_t<decltype(linearization)>::MeasurementSpaceType;
                using Update = typename decltype(updated)::value_type;
                using Outcome = std::expected<std::pair<MeasurementSpace, Update>, GaussianError>;
                if (!updated)
                {
                    return Outcome{std::unexpected{updated.error()}};
                }
                return Outcome{std::in_place, linearization.space, *std::move(updated)};
            }
        );
    });
    if (!outcome)
    {
        return std::unexpected{outcome.error()};
    }
    auto const & space = outcome->first;
    auto const & shared = outcome->second;
    using Update = std::remove_cvref_t<decltype(shared)>;
    using InnovationVector = typename Update::InnovationTypes::DifferenceVectorType;
    Eigen::Index const m = shared.whitener.rows();
    Scalar const logNormalizer = Scalar(-0.5) * (Scalar(m) * log2Pi<Scalar>() + shared.logDeterminant);
    auto const & noise = resolved.noise().distribution();

    result.reject(points.size(), m);
    posterior.resizeLike(conditionals);
    auto posteriorMeans = posterior.means();
    forEachPointMeasurement(
        std::forward<P>(policy),
        points,
        conditionals,
        f,
        result,
        [&](Eigen::Index i, auto const & value) {
            InnovationVector const residual =
                observedResidual<Scalar>(resolved, space, plusNoiseMean(space, value, noise));
            InnovationVector const whitened = multiply(shared.whitener, residual);
            Scalar const nis = whitened.squaredNorm();
            result.nisData[std::size_t(i)] = nis;
            result.logLikelihoodData[std::size_t(i)] = logNormalizer - Scalar(0.5) * nis;
            posteriorMeans.col(i) =
                Emrys::plus(conditionals.space(), conditionals.mean(i), multiply(shared.gain, whitened));
        }
    );
    posterior.sharedSpread() = shared.posterior;
    return {};
}

/** updateGivenShared() of points whose shared covariance is held as itself, with the measurement resolved as \a f: one
 * transform at point \a reference gives the innovation covariance and gain.
 *
 * \returns nothing, or, with \a posterior unspecified, the error of innovationCholesky()
 */
template <ExecutionPolicy P, typename Points, typename Store, typename Given, typename Likelihoods>
[[nodiscard]] std::expected<void, GaussianError>
updateCovarianceGivenShared(
    P && policy,
    Points const & points,
    Store const & conditionals,
    Eigen::Index reference,
    Given const & f,
    Likelihoods & result,
    Store & posterior
)
{
    using Scalar = typename Store::Scalar;
    auto const & resolved = f.resolved();
    using R = std::remove_cvref_t<decltype(resolved)>;
    auto const prior = conditionals.conditional(reference);
    // The reference point's value, its cell's center, given as known (decisions.md [rb-point-mass]).
    auto const predicted = withPoint(points, reference, [&](auto const & sampled) {
        return holdingInputs(transformMeasurementOver(resolved, resolved.method(), f, withCross(prior), sampled));
    });
    auto const & y = predicted.output();
    auto const & cross = predicted.crossCovariance();
    auto const & noise = resolved.noise().distribution();
    using InnovationMatrix = typename std::remove_cvref_t<decltype(y)>::MatrixType;
    using InnovationVector = typename std::remove_cvref_t<decltype(y)>::DifferenceVectorType;
    InnovationMatrix s = y.covarianceLower();
    s += noiseCovarianceOf(noise);
    auto const factored = innovationCholesky<typename R::InnovationRepair>(s);
    if (!factored)
    {
        return std::unexpected{factored.error()};
    }
    auto const & cholesky = *factored;
    // With nothing left Gaussian, only the likelihoods remain; MSVC can't form an empty gain.
    constexpr bool NothingLeft = std::remove_cvref_t<decltype(cross)>::RowsAtCompileTime == 0;
    auto const fullGain = [&] {
        if constexpr (NothingLeft)
        {
            return cross;
        }
        else
        {
            return transposedSolve<std::remove_cvref_t<decltype(predicted.crossCovariance())>>(
                cholesky,
                predicted.crossCovariance().transpose()
            );
        }
    }();
    // The blocks considered keep their prior mean and covariance: the means move by the gain with their
    // rows zeroed, and the covariance is restored over them (decisions.md [consider-states]).
    constexpr bool Considers = hasConsider<R> && !NothingLeft;
    auto const considered = consideredRows(resolved, prior.space());
    auto const & gain = [&]() -> decltype(auto) {
        if constexpr (Considers)
        {
            auto zeroed = fullGain;
            zeroConsideredRows(zeroed, considered);
            return zeroed;
        }
        else
        {
            return (fullGain);
        }
    }();
    Eigen::Index const m = y.differenceDimension();
    Scalar const logNormalizer = Scalar(-0.5) * (Scalar(m) * log2Pi<Scalar>() + cholesky.logDeterminant());

    result.reject(points.size(), m);
    // Each posterior mean is written once, from the prior's, rather than copied and then moved.
    posterior.resizeLike(conditionals);
    auto posteriorMeans = posterior.means();
    // Point i's update from its own predicted measurement, value.
    auto const updatePoint = [&](Eigen::Index i, auto const & value) {
        // The predicted measurement moved by the noise's mean, and the observation's residual from it.
        InnovationVector residual =
            observedResidual<Scalar>(resolved, y.space(), plusNoiseMean(y.space(), value, noise));
        // One forward substitution, |L^-1 r|^2, where a solve and a dot product take two and more.
        Scalar const nis = cholesky.inverseQuadraticForm(residual);
        result.nisData[std::size_t(i)] = nis;
        result.logLikelihoodData[std::size_t(i)] = logNormalizer - Scalar(0.5) * nis;
        if constexpr (!NothingLeft)
        {
            posteriorMeans.col(i) = Emrys::plus(conditionals.space(), conditionals.mean(i), multiply(gain, residual));
        }
    };
    forEachPointMeasurement(std::forward<P>(policy), points, conditionals, f, result, updatePoint);
    if constexpr (!NothingLeft)
    {
        // The covariance update in the measurement's form; updates::Joseph's R is the noise plus the
        // linearization error of the measurement before it, N + Omega from the predicted measurement's parts.
        using Form = std::remove_cvref_t<decltype(resolved.covarianceUpdate())>;
        static_assert(internal::checkNotCarlson<Form>());
        using CovMatrix = std::remove_cvref_t<decltype(posterior.sharedSpread())>;
        if constexpr (std::is_same_v<Form, updates::Standard> || std::is_same_v<Form, updates::Symmetric>)
        {
            // The forms that subtract from the prior do it where the posterior is kept.
            auto & shared = posterior.sharedSpread();
            shared = prior.covarianceLower();
            shared.template triangularView<Eigen::StrictlyUpper>() = shared.transpose();
            [[maybe_unused]] auto const symmetric = [&] {
                if constexpr (Considers)
                {
                    return CovMatrix{shared};
                }
                else
                {
                    return NoReference{};
                }
            }();
            // These forms subtract the whole gain's term, as Condition.h does, and restore the considered blocks.
            if constexpr (std::is_same_v<Form, updates::Standard>)
            {
                shared.noalias() -= multiply(fullGain, cross.transpose());
            }
            else
            {
                subtractSymmetricTerm(shared, fullGain, s);
                internal::symmetrize(shared);
            }
            if constexpr (Considers)
            {
                keepConsideredCovariance(shared, symmetric, considered);
            }
        }
        else
        {
            // updates::Joseph reads the symmetric prior while it forms the posterior.
            CovMatrix symmetric = prior.covarianceLower();
            symmetric.template triangularView<Eigen::StrictlyUpper>() = symmetric.transpose();
            posterior.sharedSpread() = posteriorCov(resolved.covarianceUpdate(), symmetric, gain, cross, s, [&] {
                auto linearization = statisticalLinearization(predicted);
                using Linearization = decltype(linearization);
                InnovationMatrix unexplained = linearization.errorCov;
                unexplained += noiseCovarianceOf(noise);
                return JosephTerms<typename Linearization::JacobianMatrix, InnovationMatrix>{
                    std::move(linearization.jacobian),
                    std::move(unexplained)
                };
            });
            if constexpr (Considers)
            {
                keepConsideredCovariance(posterior.sharedSpread(), symmetric, considered);
            }
        }
    }
    return {};
}

/** Conditions every point's %Gaussian on \a measurement given the point, with one covariance for
 * all of them: one transform at point \a reference gives the innovation covariance and gain,
 * and each point costs an evaluation of the model's function and a mean update.
 *
 * Writes each point's log-likelihood and NIS to \a result and the posterior Gaussians to
 * \a posterior, reusing their storage. The points are a for-each under \a policy.
 *
 * The measurement update of the marginalized particle filter in the case
 * \ref Schon2005 "Schön, Gustafsson, and Nordlund (2005)" call model 1, where the linear
 * substate's gain is the same for every particle, so the Kalman update's covariance is computed
 * once (their §IV.B). Each point's mean moves by its own step, so the shared covariance is not
 * reset to the tangent space at each (decisions.md [covariance-reset]): the reset is part of the shared
 * approximation, exact where the conditional space has an identity reset, and
 * PerPointCovariance applies it per point.
 *
 * Under a sigma-point method each point's predicted measurement is the model's function at the point's mean, without
 * the method's correction of the mean for the function's curvature, which PerPointCovariance includes. For a
 * measurement affine in the rest, the case this form is for, the correction is zero.
 *
 * Points whose shared covariance is held as factors are updated by updateFactorsGivenShared().
 *
 * \returns nothing, or, with \a posterior unspecified, the error of innovationCholesky() if the
 *          shared innovation covariance does not factorize after the measurement's repair
 *          (decisions.md [innovation-cholesky]), or for factors the error of their update
 */
template <ExecutionPolicy P, typename Points, typename Store, Measurement M, typename Likelihoods>
[[nodiscard]] std::expected<void, GaussianError>
updateGivenShared(
    P && policy,
    Points const & points,
    Store const & conditionals,
    Eigen::Index reference,
    M const & measurement,
    Likelihoods & result,
    Store & posterior
)
{
    using Scalar = typename Store::Scalar;
    static_assert(Store::Shared);
    auto const f = BlockGivenMeasurement<Scalar, typename Points::SpaceType, typename Points::PathType, M>{
        points.space(),
        measurement
    };
    auto const & resolved = f.resolved();
    using R = std::remove_cvref_t<decltype(resolved)>;
    static_assert(
        R::HasMethod,
        "a Kalman update pushes the prior through the model by a method: observe(method, model, z)"
    );
    static_assert(
        R::HasAdditiveNoise && !R::MixtureNoise && R::InputCount == 0,
        "a shared covariance needs additive Gaussian noise and no uncertain input; use PerPointCovariance for mixture "
        "noise or noise through the function"
    );
    static_assert(!isIterated<typename R::Method>, "an update given a block does not support Iterated yet");
    static_assert(
        !considersInto<typename R::ConsiderType, typename Points::PathType>,
        "consider() names blocks of the rest, the Gaussian part; the given block is known at each point, and "
        "there is nothing of it to consider (decisions.md [consider-states])"
    );
    EMRYS_FILTER_ASSERT(
        conditionals.size() == points.size() && conditionals.size() > 0
        && "give one Gaussian per point, and at least one point"
    );
    if constexpr (RootPointGaussian<typename Store::ConditionalType>)
    {
        checkGivenUpdateOfForm<M, R, typename Points::PathType>();
        return updateFactorsGivenShared(std::forward<P>(policy), points, conditionals, reference, f, result, posterior);
    }
    else
    {
        return updateCovarianceGivenShared(
            std::forward<P>(policy),
            points,
            conditionals,
            reference,
            f,
            result,
            posterior
        );
    }
}

/** Conditions each point's %Gaussian in the form it has, as its own Kalman filter whose update has one branch: copies
 * it to its place in \a posterior and conditions it there by <tt>updateOne(own, i, sampled)</tt>, \a i the point's
 * index and \a sampled its value, which returns a \c std::expected of a FilterUpdate; and writes the update's
 * log-likelihood and NIS to \a result, leaving a point whose update is not accepted rejected, its %Gaussian the prior's
 * (decisions.md [borrowed-intermediates]). The points are a for-each under \a executionPolicy.
 *
 * \returns nothing, or the error of the first point whose update failed, with \a posterior unspecified
 */
template <ExecutionPolicy P, typename Points, typename Store, typename Likelihoods, typename UpdateOne>
[[nodiscard]] std::expected<void, GaussianError>
updateEachInPlace(
    P && executionPolicy,
    Points const & points,
    Store const & conditionals,
    Likelihoods & result,
    Store & posterior,
    UpdateOne const & updateOne
)
{
    forEachIndex(std::forward<P>(executionPolicy), points.size(), [&](Eigen::Index i) {
        typename Store::ConditionalType & own = posterior.conditional(i);
        own = conditionals.conditional(i);
        // MSVC loses i in a nested generic lambda that captures it implicitly, so it's named.
        auto const updated = withPoint(points, i, [&, i](auto const & sampled) {
            return updateOne(own, i, sampled);
        });
        if (!updated)
        {
            result.errorData[std::size_t(i)] = updated.error();
            return;
        }
        if (i == 0)
        {
            result.innovationSize = updated->innovationSize();
        }
        if (!updated->accepted)
        {
            return;
        }
        result.nisData[std::size_t(i)] = updated->branches.front().nis();
        result.logLikelihoodData[std::size_t(i)] = updated->logLikelihood();
    });
    return result.firstError();
}

/** updateGivenEach() of points that each hold a covariance, with the measurement resolved as \a f, after \a posterior
 * and
 * \a result have been sized: the function called once per batch of points where that serves them.
 *
 * \returns nothing, or the error of the first point whose update failed, with \a posterior unspecified
 */
template <
    ExecutionPolicy P,
    typename Points,
    typename Store,
    typename Given,
    Measurement M,
    typename Policy,
    typename Likelihoods,
    typename Scratch>
[[nodiscard]] std::expected<void, GaussianError>
updateCovariancesGivenEach(
    P && executionPolicy,
    Points const & points,
    Store const & conditionals,
    Given const & f,
    M const & measurement,
    Policy const & policy,
    Likelihoods & result,
    Store & posterior,
    Scratch & scratch
)
{
    using ConditionalType = typename Store::ConditionalType;
    using Scalar = typename ConditionalType::Scalar;
    constexpr bool staged = stagesUpdate<Scalar, typename Points::SpaceType, M>;
    constexpr bool stagedPoints = !staged && stagesPointsUpdate<Scalar, typename Points::SpaceType, M>;
    auto const evaluations = [&] {
        if constexpr (stagedPoints)
        {
            auto const & resolved = f.resolved();
            // The measurement space sized once, by the first point's transform.
            auto const outputSpace = withPoint(points, 0, [&](auto const & sampled) {
                return givenOutputSpace(conditionals.conditional(0), f, sampled);
            });
            return evaluatePointsForEach<Scalar>(
                executionPolicy,
                resolved.method(),
                points.size(),
                [&](Eigen::Index i, auto const & use) {
                    withPoint(points, i, [&, i](auto const & sampled) {
                        givenProblemFor(conditionals.conditional(i), f, sampled, outputSpace, use);
                    });
                },
                scratch,
                MeasurementColumns<std::remove_cvref_t<decltype(resolved)>, std::remove_cvref_t<decltype(f)>>{
                    resolved,
                    &f
                }
            );
        }
        else if constexpr (staged)
        {
            auto const wholeStateAt = [&](Eigen::Index i) {
                return withPoint(points, i, [&, i](auto const & sampled) {
                    return f.wholeState(conditionals.conditional(i).mean(), sampled);
                });
            };
            return evaluateEachForUpdate<Scalar>(
                executionPolicy,
                measurement,
                points.space(),
                points.size(),
                wholeStateAt,
                scratch
            );
        }
        else
        {
            static_cast<void>(scratch);
            return NoReference{};
        }
    }();
    // Point i's evaluation, made in the batches above, or NoReference where its update calls the model.
    auto const givenAt = [&]([[maybe_unused]] Eigen::Index i) {
        if constexpr (staged || stagedPoints)
        {
            return evaluations.given(i);
        }
        else
        {
            return NoReference{};
        }
    };
    if constexpr (isOneBranchInPlacePolicy<Policy> && !std::remove_cvref_t<decltype(f.resolved())>::MixtureNoise)
    {
        auto const accept = oneBranchAcceptor(policy);
        return updateEachInPlace(
            std::forward<P>(executionPolicy),
            points,
            conditionals,
            result,
            posterior,
            [&](ConditionalType & own, Eigen::Index i, auto const & sampled) {
                return updateInPlaceGiven<true>(own, f, sampled, accept, givenAt(i));
            }
        );
    }
    else
    {
        forEachIndex(std::forward<P>(executionPolicy), points.size(), [&](Eigen::Index i) {
            // MSVC loses i in a nested generic lambda that captures it implicitly, so it's named.
            auto updated = withPoint(points, i, [&, i](auto const & sampled) {
                return updateBranchesWith<true>(conditionals.conditional(i), f, sampled, givenAt(i));
            });
            if (!updated)
            {
                result.errorData[std::size_t(i)] = updated.error();
                return;
            }
            auto & measured = *updated;
            if (i == 0)
            {
                result.innovationSize = measured.innovationSize();
            }
            static_assert(
                ReductionPolicy<Policy, std::remove_cvref_t<decltype(measured)>, ConditionalType>,
                "a Rao-Blackwellized filter keeps one Gaussian per point, so its policy must keep one: "
                "Collapse, Select, or a Gate over them"
            );
            // The policy writes what it keeps to the point's posterior.
            auto out = OneComponentOutput<ConditionalType, typename std::remove_cvref_t<decltype(measured)>::Scalar>{
                posterior.conditional(i)
            };
            reduceInto(policy, std::move(measured.branches), out);
            if (!out.added)
            {
                posterior.conditional(i) = conditionals.conditional(i);
                return;
            }
            auto const best = std::ranges::max_element(measured.branches, [](auto const & a, auto const & b) {
                return a.logWeight < b.logWeight;
            });
            result.nisData[std::size_t(i)] = (*best).nis();
            // The point is weighted by the likelihood of the branches what it kept stands for.
            result.logLikelihoodData[std::size_t(i)] = measured.logLikelihood() + out.logWeight;
        });
        return result.firstError();
    }
}

/** Conditions each point's %Gaussian on \a measurement given the point, each as its own Kalman
 * filter, and reduces its branches with \a policy, which must keep one %Gaussian. A point the
 * policy rejects keeps its %Gaussian and gets log-likelihood \f$ -\infty \f$.
 *
 * Writes each point's log-likelihood and NIS (its most probable branch's) to \a result and the
 * posterior Gaussians to \a posterior, reusing their storage. The points are a for-each under
 * \a executionPolicy, which then runs \a policy for several points at once. Where stagesUpdate says
 * so, the function is first called once per batch of whole states, each point's assembled from its
 * %Gaussian's mean and the point, its values and Jacobians held in \a scratch, a buffer of scalars
 * from the filter's allocator (evaluateEachForUpdate(), decisions.md [batched-functions]); each
 * point's update then linearizes from its own, and is, to within rounding, the one that calls the function.
 * Where stagesPointsUpdate says so, the function is called once per batch of every point's sigma points
 * instead (evaluatePointsForEach(), MeasurementColumns), over the rest, the point's value known, so that every
 * point's transform has as many points; each point's update then takes its moments from its own outputs.
 *
 * The general case of \ref Doucet2000 "Doucet et al. (2000)": one Kalman update per particle,
 * through update(prior, measurement, given).
 *
 * Where the update has one branch, as noise of one component gives, and \a policy is Collapse, Select, or a Gate over
 * them, each point's %Gaussian is conditioned where its posterior is kept, with no branch made to reduce
 * (updateEachInPlace()). A point that holds factors of its covariance, in the square-root or U-D form, is always
 * updated so, in its form, each calling the model itself.
 *
 * \returns nothing, or the error of the first point whose update failed, with \a posterior
 *          unspecified (decisions.md [innovation-cholesky])
 */
template <
    ExecutionPolicy P,
    typename Points,
    typename Store,
    Measurement M,
    typename Policy,
    typename Likelihoods,
    typename Scratch>
[[nodiscard]] std::expected<void, GaussianError>
updateGivenEach(
    P && executionPolicy,
    Points const & points,
    Store const & conditionals,
    M const & measurement,
    Policy const & policy,
    Likelihoods & result,
    Store & posterior,
    Scratch & scratch
)
{
    using ConditionalType = typename Store::ConditionalType;
    static_assert(!Store::Shared);
    EMRYS_FILTER_ASSERT(
        conditionals.size() == points.size() && conditionals.size() > 0
        && "give one Gaussian per point, and at least one point"
    );
    // Each posterior is written once: the policy's, or the prior's where it rejected the point.
    posterior.resizeLike(conditionals);
    // Every point starts rejected; the first point's update gives the innovation's size.
    result.reject(points.size(), 0);
    // The measurement over the rest and a point, resolved once for every point.
    using Scalar = typename ConditionalType::Scalar;
    auto const f = BlockGivenMeasurement<Scalar, typename Points::SpaceType, typename Points::PathType, M>{
        points.space(),
        measurement
    };
    if constexpr (RootPointGaussian<ConditionalType>)
    {
        static_assert(
            isOneBranchInPlacePolicy<Policy>,
            "a point in the square-root or U-D form has one branch and takes Collapse, Select, or a Gate over them; a "
            "policy of the user's own is the covariance form's (decisions.md [gaussian-forms])"
        );
        static_cast<void>(scratch);
        auto const accept = oneBranchAcceptor(policy);
        return updateEachInPlace(
            std::forward<P>(executionPolicy),
            points,
            conditionals,
            result,
            posterior,
            [&](ConditionalType & own, Eigen::Index, auto const & sampled) {
                return updateInPlaceGiven<true>(own, f, sampled, accept);
            }
        );
    }
    else
    {
        return updateCovariancesGivenEach(
            std::forward<P>(executionPolicy),
            points,
            conditionals,
            f,
            measurement,
            policy,
            result,
            posterior,
            scratch
        );
    }
}

/** A compile-time error unless the block named by the path \a Read lies in the sampled block named
 * by \a Sampled; the instantiation names both.
 */
template <typename Sampled, typename Read>
consteval void
assertReadsSampled()
{
    static_assert(
        pathLiesIn<Read, Sampled>,
        "logLikelihood() may read only the sampled block: with the rest conditioned on it, "
        "the rest would no longer be Gaussian"
    );
}

/** Weights every point by the model's own logLikelihood(g) at the point's center, every block it
 * reads lying in the sampled block, and leaves every point's %Gaussian as it was: a likelihood that
 * reads none of the rest tells it nothing.
 *
 * Writes each point's log-likelihood to \a result, with NIS NaN and an innovation of size 0, and
 * nothing else, so that the filter reweights the points and keeps their Gaussians where they are
 * (decisions.md [update-outcomes]). The points are a for-each under \a policy. The likelihood is evaluated
 * at each point's value, its cell's center (decisions.md [rb-point-mass]). A batched likelihood is called once over the
 * points under Sequential and once per chunk otherwise (decisions.md [batched-functions]).
 *
 * The update of the point-mass filter of \ref Bucy1971 "Bucy and Senne (1971)", each cell's
 * probability multiplied by the likelihood at its center, as \ref Bergman1999 "Bergman (1999)",
 * chapter 5, writes it for a terrain map; and the weighting of
 * \ref Arulampalam2002 "Arulampalam et al. (2002)", equation (48), for particles.
 */
template <ExecutionPolicy P, typename Points, typename Store, WeighsPoints M, typename Likelihoods>
void
updateGivenLikelihood(
    P && policy,
    Points const & points,
    [[maybe_unused]] Store const & conditionals,
    M const & measurement,
    Likelihoods & result
)
{
    using Scalar = typename Store::Scalar;
    using Sampled = typename Points::PathType;
    auto const resolved = resolveMeasurement<Scalar>(measurement, points.space());
    using R = std::remove_cvref_t<decltype(resolved)>;
    static_assert(R::HasLogLikelihood, "a measurement weighted by its likelihood alone has logLikelihood(g)");
    static_assert(
        !hasConsider<R>,
        "consider() is a Kalman update's; a filter that weights points moves no block it does not condition "
        "(decisions.md [consider-states])"
    );
    [&]<typename... Paths>(TagPaths<Paths...> *) {
        (assertReadsSampled<Sampled, Paths>(), ...);
    }(static_cast<typename R::StatePaths *>(nullptr));
    EMRYS_FILTER_ASSERT(
        conditionals.size() == points.size() && conditionals.size() > 0
        && "give one Gaussian per point, and at least one point"
    );
    Eigen::Index const start = points.sampledRows().start;
    result.reject(points.size(), 0);
    if constexpr (R::BatchedLikelihood)
    {
        fillBatchedLogLikelihoods(
            std::forward<P>(policy),
            resolved,
            points.size(),
            [&](Eigen::Index i) {
                return points.center(i);
            },
            start,
            result.logLikelihoodData.data(),
            result.batchData
        );
    }
    else
    {
        forEachIndex(std::forward<P>(policy), points.size(), [&](Eigen::Index i) {
            result.logLikelihoodData[std::size_t(i)] = Scalar(resolved.logLikelihoodAtRows(points.center(i), start));
        });
    }
}

/** The most hybrids that one batch of forEachHybridBatch() holds under a policy other than Sequential: enough that a
 * batch's own scratch costs little beside the steps, and few enough that some thousands of points share out over the
 * threads.
 */
inline constexpr Eigen::Index hybridBatchSize = 32;

/** Calls \a f(begin, length, scratch) on batches that cover <tt>[0, count)</tt> once each, with the scratch that the
 * steps of the batch's hybrids write, \a steps being the ImmRecursion that takes them: under Sequential one batch with
 * the recursion's own scratch, and otherwise batches of at most hybridBatchSize under \a policy, each with scratch
 * of its own from the recursion's allocator, which is then called from several threads.
 */
template <ExecutionPolicy P, typename Steps, typename F>
void
forEachHybridBatch(P && policy, Eigen::Index count, Steps & steps, F const & f)
{
    if constexpr (isSequential<P>)
    {
        f(Eigen::Index{0}, count, steps.scratch());
    }
    else
    {
        forEachBatch(
            std::forward<P>(policy),
            count,
            hybridBatchSize,
            [&](Eigen::Index begin, Eigen::Index length, Eigen::Index) {
                auto scratch = steps.makeScratch(steps.get_allocator());
                f(begin, length, scratch);
            }
        );
    }
}

/** The error of a loop over points that may run in parallel: the first set, under a sequential
 * loop, and one of those set under another.
 */
class FirstError
{
public:

    /** Keeps \a error unless an error is kept already. */
    void
    set(NumericError error)
    {
        int none = -1;
        m_code.compare_exchange_strong(none, static_cast<int>(error));
    }

    /** \returns whether an error is kept, so that the points left may be skipped */
    [[nodiscard]] bool
    failed() const
    {
        return m_code.load() >= 0;
    }

    /** \returns nothing, or the error kept */
    [[nodiscard]] std::expected<void, NumericError>
    result() const
    {
        int const code = m_code.load();
        if (code < 0)
        {
            return {};
        }
        return std::unexpected{static_cast<NumericError>(code)};
    }

private:

    std::atomic<int> m_code{-1};  ///< the error's value, or -1 for none
};

/** Updates each point's hybrid in the per-point store \a hybrids where it is, by
 * \a updateOne(hybrid, sampled, scratch, oneResult), with the point's value as \a sampled (see
 * withPoint()), the scratch of \a steps' or of the batch the point is in (forEachHybridBatch()), and \a oneResult, the
 * HybridFilterUpdate that \a emptyResult() makes for each batch, reused from point to point, and records in
 * \a likelihoods each point's log-likelihood, the IMM's evidence, and the NIS of its most probable
 * mode after the update, of that mode's most probable branch. A point no mode accepts keeps its
 * hybrid, which the recursion leaves as it was, and gets likelihood zero. Nothing is copied to undo a
 * failure (decisions.md [update-outcomes]): a point whose update fails keeps its hybrid, and the
 * points updated before it keep theirs updated.
 *
 * \returns nothing, or a failed point's error, the first's under Sequential
 */
template <
    ExecutionPolicy P,
    typename Steps,
    typename Points,
    typename Store,
    typename Likelihoods,
    typename EmptyResult,
    typename UpdateOne>
[[nodiscard]] std::expected<void, NumericError>
updateHybridsGiven(
    P && policy,
    Steps & steps,
    Points const & points,
    Store & hybrids,
    Likelihoods & likelihoods,
    EmptyResult const & emptyResult,
    UpdateOne const & updateOne
)
{
    likelihoods.reject(points.size(), 0);
    auto failure = FirstError{};
    auto const updateBatch = [&](Eigen::Index begin, Eigen::Index length, auto & scratch) {
        auto oneResult = emptyResult();
        for (Eigen::Index i = begin; i < begin + length; ++i)
        {
            if (failure.failed())
            {
                return;
            }
            auto & hybrid = hybrids.conditional(i);
            auto const updated = withPoint(points, i, [&](auto const & sampled) {
                return updateOne(hybrid, sampled, scratch, oneResult);
            });
            if (!updated)
            {
                failure.set(updated.error());
                return;
            }
            if (i == 0)
            {
                likelihoods.innovationSize = oneResult.modes.front().innovationSize();
            }
            if (!oneResult.accepted)
            {
                continue;
            }
            likelihoods.logLikelihoodData[std::size_t(i)] = oneResult.logLikelihood();
            // The NIS of the most probable mode after the update, and of its most probable branch.
            Eigen::Index mode = 0;
            static_cast<void>(internal::maxCoeffAndIndex(hybrid.modes().logWeights(), mode));
            auto const & branches = oneResult.modes[std::size_t(mode)].branches;
            auto const best = std::ranges::max_element(branches, [](auto const & a, auto const & b) {
                return a.logWeight < b.logWeight;
            });
            likelihoods.nisData[std::size_t(i)] = (*best).nis();
        }
    };
    forEachHybridBatch(std::forward<P>(policy), points.size(), steps, updateBatch);
    return failure.result();
}

/** \returns the caches of a FixedStepModel that a Rao-Blackwellized filter reads whose points each hold \a Component, a
 * density: those its %Gaussian's propagation reads (stepCachesFor())
 */
template <typename Component>
[[nodiscard]] consteval StepCaches
pointStepCaches()
{
    return stepCachesFor<Params<Component>>();
}

/** Whether \a Model is a SwitchingModel, under which each point of a Rao-Blackwellized filter holds
 * a hybrid.
 */
template <typename Model>
inline constexpr bool isSwitchingPointModel = requires { typename Model::ModeSpaceType; };

/** The covariance form a Rao-Blackwellized filter with \a Model takes by default: SharedCovariance,
 * or PerPointCovariance for a switching model, whose mixing gives each point its own.
 */
template <typename Model>
using PointCovarianceFor = std::conditional_t<isSwitchingPointModel<Model>, PerPointCovariance, SharedCovariance>;

/** The whole state's step \a Step given a particle's value or a cell's center \a Sampled, as a function of the rest of
 * the state, \a Split assembling the two (see ConditionalSplit): what a transform over a particle's
 * %Gaussian calls, at one rest or, where the step evaluates batches, at a batch of rests in one call
 * (decisions.md [batched-functions]). Where the model's function gives its Jacobian, the call returns
 * the step's Jacobian in the rest, its columns of the whole state's, which Linearized takes in place
 * of differentiating (decisions.md [returned-jacobians]); a sigma point's call gives the value alone
 * (values()). Valid while its parts are.
 */
template <typename Step, typename Split, typename Sampled>
class PointGivenStep
{
public:

    /// whether the transforms evaluate a batch of points in one call, evaluateBatch()
    static constexpr bool EvaluatesBatches = requires { requires Step::EvaluatesBatches; };

    /** The step \a step given the particle \a sampled, assembled by \a split; all three outlive this. */
    PointGivenStep(Step const & step, Split const & split, Sampled const & sampled)
        : m_step{step}
        , m_split{split}
        , m_sampled{sampled}
    {}

    /** \returns the most points the step's batched function is given in one call (decisions.md [batched-functions]) */
    [[nodiscard]] Eigen::Index
    batchSize() const
        requires EvaluatesBatches
    {
        return m_step.batchSize();
    }

    /** \returns the whole state assembled from \a rest and the particle, moved forward at the
     * uncertain inputs \a inputs, with, where the model's function gives one, the Jacobian in the
     * rest and in each input, as ArgumentJacobians
     */
    template <typename Rest, typename... Inputs>
    [[nodiscard]] auto
    operator()(Rest const & rest, Inputs const &... inputs) const
    {
        if constexpr (StepsResolved)
        {
            auto returned =
                m_step.resolved().propagate(m_split.assemble(rest, m_sampled), m_step.timeStep(), inputs...);
            if constexpr (isWithJacobian<decltype(returned)>)
            {
                return splitReturned<sizeof...(Inputs)>(std::move(returned.value), returned.jacobian);
            }
            else
            {
                return returned;
            }
        }
        else
        {
            return m_step(m_split.assemble(rest, m_sampled), inputs...);
        }
    }

    /** \returns what operator()() returns without uncertain inputs from the whole state's next value
     * \a value and its Jacobian \a jacobian over the whole state's differences, as a staged step
     * evaluated them in a batch (internal::evaluateEachForStep(), decisions.md [batched-functions])
     */
    template <typename Value, typename J>
    [[nodiscard]] auto
    returnedFrom(Value value, J const & jacobian) const
    {
        return splitReturned<0>(std::move(value), jacobian);
    }

    /// whether values() gives the step for the value alone, which a transform evaluates: where the step
    /// holds a resolved model and a time step, whose call gives a Jacobian too; otherwise the call is the
    /// step's own
    static constexpr bool EvaluatesValues = requires(Step const & step) {
        step.resolved();
        step.timeStep();
    };

    /** The step whose call gives the whole state's next value alone. */
    struct Values
    {
        PointGivenStep const & sampled;  ///< the step

        /** \returns the next value of the whole state assembled from \a rest and the particle */
        template <typename Rest, typename... Inputs>
        [[nodiscard]] auto
        operator()(Rest const & rest, Inputs const &... inputs) const
        {
            return valueOf(sampled.m_step(sampled.m_split.assemble(rest, sampled.m_sampled), inputs...));
        }
    };

    /** \returns the step whose call gives the value alone, which a transform evaluates at each of its
     * points, so that a function given writesJacobians() is asked for no Jacobian there
     */
    [[nodiscard]] Values
    values() const
    {
        return {*this};
    }

    /// whether the step's model is given writesHessians(), so that hessiansPart() asks for them
    static constexpr bool WritesHessians = EvaluatesValues && requires(Step const & step) {
        requires std::remove_cvref_t<decltype(step.resolved())>::WritesHessians;
    };

    /** \returns operator()() of a step whose model is given writesHessians(), asked for its Hessians: a
     * WithHessians whose Jacobian and Hessians are in the joint differences of the rest \a rest and then each
     * of \a inputs, the particle being held fixed (decisions.md [second-order-methods])
     */
    template <typename Rest, typename... Inputs>
    [[nodiscard]] auto
    hessiansAt(Rest const & rest, Inputs const &... inputs) const
        requires WritesHessians
    {
        auto written =
            m_step.resolved().propagateHessians(m_split.assemble(rest, m_sampled), m_step.timeStep(), inputs...);
        using Written = std::remove_cvref_t<decltype(written.jacobian)>;
        constexpr int MaxCols = Written::MaxColsAtCompileTime;
        auto const & restColumns = m_split.restDifferenceIndices();
        Eigen::Index const state = written.jacobian.rows();
        Eigen::Index const inputColumns = written.jacobian.cols() - state;
        auto keep = internal::uninitialized<IndexVector<Eigen::Dynamic, MaxCols>>();
        keep.resize(restColumns.size() + inputColumns);
        keep.head(restColumns.size()) = restColumns;
        for (Eigen::Index j = 0; j < inputColumns; ++j)
        {
            keep(restColumns.size() + j) = state + j;
        }
        return keptColumns<Eigen::Dynamic, MaxCols>(std::move(written), keep);
    }

    /** The step that asks the model's function for its Hessians, hessiansAt(). */
    struct HessiansPart
    {
        PointGivenStep const & sampled;  ///< the step

        /** \returns hessiansAt() of \a rest and \a inputs */
        template <typename Rest, typename... Inputs>
        [[nodiscard]] auto
        operator()(Rest const & rest, Inputs const &... inputs) const
        {
            return sampled.hessiansAt(rest, inputs...);
        }
    };

    /** \returns the step that asks the model's function for its Hessians, for methods::secondOrder() */
    [[nodiscard]] HessiansPart
    hessiansPart() const
        requires WritesHessians
    {
        return {*this};
    }

    /** Writes into \a y the whole states assembled from the columns of \a rests and the particle,
     * moved forward at the columns of each of \a inputs, by one call of the step's batch
     */
    template <typename Y, typename Rests, typename... Inputs>
    void
    evaluateBatch(Y & y, Rests const & rests, Inputs const &... inputs) const
        requires EvaluatesBatches
    {
        using T = typename Rests::Scalar;
        using States =
            MatrixOf<T, Y::RowsAtCompileTime, Y::ColsAtCompileTime, Y::MaxRowsAtCompileTime, Y::MaxColsAtCompileTime>;
        auto states = internal::uninitialized<States>();
        states.resize(y.rows(), rests.cols());
        for (Eigen::Index j = 0; j < rests.cols(); ++j)
        {
            states.col(j) = m_split.assemble(rests.col(j), m_sampled);
        }
        m_step.evaluateBatch(y, states, inputs...);
    }

private:

    /// whether the step holds a resolved model and a time step, whose propagate() gives the Jacobian
    static constexpr bool StepsResolved = EvaluatesValues;

    /** \returns \a value with the Jacobian \a blocks of the whole state's step, one over the whole
     * state's differences and then, given \a InputCount uncertain inputs, one per input, as
     * ArgumentJacobians over <tt>(rest, inputs...)</tt>: the whole state's columns of the rest
     */
    template <std::size_t InputCount, typename Value, typename Blocks>
    [[nodiscard]] auto
    splitReturned(Value value, Blocks const & blocks) const
    {
        auto const & whole = jacobianBlock<0>(blocks);
        using Whole = std::remove_cvref_t<decltype(whole)>;
        using RestJacobian = MatrixOf<
            typename Whole::Scalar,
            Whole::RowsAtCompileTime,
            Eigen::Dynamic,
            Whole::MaxRowsAtCompileTime,
            Whole::MaxColsAtCompileTime>;
        auto rest = RestJacobian{whole(Eigen::placeholders::all, m_split.restDifferenceIndices())};
        return [&]<std::size_t... K>(std::index_sequence<K...>) {
            using Tuple = std::tuple<RestJacobian, std::remove_cvref_t<decltype(jacobianBlock<1 + K>(blocks))>...>;
            return withJacobian(
                std::move(value),
                ArgumentJacobians<Tuple>{Tuple{std::move(rest), jacobianBlock<1 + K>(blocks)...}}
            );
        }(std::make_index_sequence<InputCount>{});
    }

    Step const & m_step;        ///< the whole state's step
    Split const & m_split;      ///< assembles a whole state
    Sampled const & m_sampled;  ///< the particle's value
};

/** \returns the step of the resolved process model \a resolved over \a step as a function of a whole state and
 * a vector per uncertain input, which gives the next state's value: a ProcessStepValues, which refers to
 * \a resolved, where the function is batched or writes its Hessians, and the call alone otherwise.
 */
template <typename R, typename TimeScalar>
[[nodiscard]] auto
wholeStep(R const & resolved, TimeScalar step)
{
    if constexpr (R::BatchedFunction || R::WritesHessians)
    {
        return ProcessStepValues<R, TimeScalar>{resolved, step};
    }
    else
    {
        return [&resolved, step](auto const & x, auto const &... inputs) {
            return resolved.propagateValue(x, step, inputs...);
        };
    }
}

/** A Kalman filter's steps for every point: the process model and the propagation method. */
template <typename Model_, typename Method_>
class PointSteps
{
public:

    /** No model, for a grid that covers the whole state. */
    PointSteps() = default;

    /** \a model, copied, and \a method; the allocator is the IMM's, which keeps scratch. */
    template <typename Allocator>
    PointSteps(Model_ const & model, MethodFor<Model_, Method_> method, Allocator const &)
        : m_model{model}
        , m_method{propagationMethod(m_model, std::move(method))}
    {}

    /** As PointSteps(model, method, allocator), with \a model moved in once (decisions.md [moved-models]). */
    template <typename Allocator>
    PointSteps(Model_ && model, MethodFor<Model_, Method_> method, Allocator const &)
        : m_model{std::move(model)}
        , m_method{propagationMethod(m_model, std::move(method))}
    {}

    /** \returns the process model */
    [[nodiscard]] Model_ const &
    model() const
    {
        return m_model;
    }

    /** \returns the process model, to change its parameters */
    [[nodiscard]] Model_ &
    model()
    {
        return m_model;
    }

    /** \returns the propagation method */
    [[nodiscard]] Method_ const &
    method() const
    {
        return m_method;
    }

private:

    Model_ m_model;                                   ///< the process model
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Method_ m_method;  ///< the propagation method
};

}  // namespace internal

}  // namespace Emrys
