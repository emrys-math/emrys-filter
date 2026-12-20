#pragma once

/** \file
 * The iterated measurement update, all internal (decisions.md [iterated-update], [sigma-point-sets]): the
 * read blocks moved to an iterate and respread as the prior spreads them, the iteration's scale and its
 * test, the step to the prior's chart, and iteratedUpdate(), which Measurement.h's update() calls for an
 * Iterated method. Read Measurement.h next.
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
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/MeasurementReads.h>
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

/** An UncertainInput with the space and covariance of \a Input at another mean: the blocks a
 * measurement reads, at an iterate of an Iterated update, spread as the prior spreads them
 * (decisions.md [iterated-update]). Valid while the input it moves is.
 */
template <typename Input>
class MovedInput
{
public:

    using Scalar = typename Input::Scalar;        ///< the scalar type
    using SpaceType = typename Input::SpaceType;  ///< the space the values live in

    /// the length of a value, or Eigen::Dynamic
    static constexpr int ValueDimensionAtCompileTime = Input::ValueDimensionAtCompileTime;

    /// a bound on the length of a value, or Eigen::Dynamic
    static constexpr int MaxValueDimensionAtCompileTime = Input::MaxValueDimensionAtCompileTime;

    /// the length of a difference, or Eigen::Dynamic
    static constexpr int DifferenceDimensionAtCompileTime = Input::DifferenceDimensionAtCompileTime;

    /// a bound on the length of a difference, or Eigen::Dynamic
    static constexpr int MaxDifferenceDimensionAtCompileTime = Input::MaxDifferenceDimensionAtCompileTime;

    /// a value
    using VectorType =
        Eigen::Matrix<Scalar, ValueDimensionAtCompileTime, 1, Eigen::ColMajor, MaxValueDimensionAtCompileTime, 1>;

    /** \a input moved to the mean \a mean. */
    MovedInput(Input const & input, VectorType mean)
        : m_input{input}
        , m_mean{std::move(mean)}
    {}

    /** \returns the space */
    [[nodiscard]] decltype(auto)
    space() const
    {
        return m_input.space();
    }

    /** \returns the moved mean */
    [[nodiscard]] VectorType const &
    mean() const
    {
        return m_mean;
    }

    /** \returns the input's covariance */
    [[nodiscard]] decltype(auto)
    covarianceLower() const
    {
        return m_input.covarianceLower();
    }

    /** \returns the number of coordinates of the mean */
    [[nodiscard]] Eigen::Index
    valueDimension() const
    {
        return m_input.valueDimension();
    }

    /** \returns the number of difference coordinates */
    [[nodiscard]] Eigen::Index
    differenceDimension() const
    {
        return m_input.differenceDimension();
    }

private:

    Input const & m_input;  ///< the input moved
    VectorType m_mean;      ///< its new mean
};

/** \a Input moved to another mean, as MovedInput, and spread by another covariance \a Cov: the
 * blocks read as an Iterated sigma-point update spreads its points at an iterate, by the
 * posterior covariance there (decisions.md [sigma-point-sets]). Valid while the input and the covariance are.
 */
template <typename Input, typename Cov>
class RespreadInput : public MovedInput<Input>
{
public:

    /** \a input moved to the mean \a mean, with the covariance \a cov. */
    RespreadInput(Input const & input, typename MovedInput<Input>::VectorType mean, Cov const & cov)
        : MovedInput<Input>{input, std::move(mean)}
        , m_cov{cov}
    {}

    /** \returns the covariance it is spread by */
    [[nodiscard]] Cov const &
    covarianceLower() const
    {
        return m_cov;
    }

private:

    Cov const & m_cov;  ///< the covariance
};

/** The observation \a M (an Observed) with its model's additive mixture noise replaced by the one
 * component \a Component, for an Iterated update, whose branches iterate one at a time, and for an
 * IMM filter, whose modes each take one component (decisions.md [iterated-update]). It reads as an
 * Observed, and ResolvedMeasurement reads its noise() in place of the model's policy (\c OwnNoise).
 * Valid while the observation and the component are.
 */
template <typename M, typename Component>
class WithNoiseComponent
{
public:

    using MethodType = typename M::MethodType;              ///< the method, as the observation's
    using ModelType = typename M::ModelType;                ///< the model, as the observation's
    using ArgumentsType = typename M::ArgumentsType;        ///< the call's arguments, as the observation's
    using FormType = typename M::FormType;                  ///< the covariance update form, as the observation's
    using InnovationRepair = typename M::InnovationRepair;  ///< the repair, as the observation's
    using ConsiderType = typename M::ConsiderType;          ///< the blocks considered, as the observation's
    using NoiseType = AdditiveNoise<Component const &>;     ///< the one component, as additive noise

    static constexpr bool HasMethod = M::HasMethod;            ///< as the observation's
    static constexpr bool HasObservation = M::HasObservation;  ///< as the observation's
    static constexpr bool OwnNoise = true;                     ///< the noise is this one's, not the model's

    /** \a measurement with the noise \a component. */
    WithNoiseComponent(M const & measurement, Component const & component)
        : m_measurement{measurement}
        , m_noise{component}
    {}

    /** \returns the method */
    [[nodiscard]] MethodType const &
    method() const
    {
        return m_measurement.method();
    }

    /** \returns the model */
    [[nodiscard]] ModelType const &
    model() const
    {
        return m_measurement.model();
    }

    /** \returns the one component, as additive noise */
    [[nodiscard]] NoiseType const &
    noise() const
    {
        return m_noise;
    }

    /** \returns the observed value */
    [[nodiscard]] decltype(auto)
    observation() const
    {
        return m_measurement.observation();
    }

    /** \returns the call's arguments */
    [[nodiscard]] ArgumentsType const &
    arguments() const
    {
        return m_measurement.arguments();
    }

    /** \returns the covariance update form */
    [[nodiscard]] decltype(auto)
    covarianceUpdate() const
    {
        return m_measurement.covarianceUpdate();
    }

    /** \returns what carries the covariance when the update moves the mean */
    [[nodiscard]] auto
    covarianceCarry() const
    {
        return m_measurement.covarianceCarry();
    }

private:

    M const & m_measurement;  ///< the observation
    NoiseType m_noise;        ///< the component, as its noise
};

/** The observation \a M (an Observed) with its method replaced by \a Method and its noise by the one
 * %Gaussian or covariance \a Component: one inner update of a fixed-point method, VariationalBayes or
 * MEstimator, which reads as WithNoiseComponent does (decisions.md [adaptive-noise]). Valid while the
 * observation, the method, and the component are.
 */
template <typename M, typename Method, typename Component>
class WithMethodAndNoise
{
public:

    using MethodType = Method;                              ///< the inner method
    using ModelType = typename M::ModelType;                ///< the model, as the observation's
    using ArgumentsType = typename M::ArgumentsType;        ///< the call's arguments, as the observation's
    using FormType = typename M::FormType;                  ///< the covariance update form, as the observation's
    using InnovationRepair = typename M::InnovationRepair;  ///< the repair, as the observation's
    using ConsiderType = typename M::ConsiderType;          ///< the blocks considered, as the observation's
    using NoiseType = AdditiveNoise<Component const &>;     ///< the component, as additive noise

    static constexpr bool HasMethod = true;                    ///< the inner method
    static constexpr bool HasObservation = M::HasObservation;  ///< as the observation's
    static constexpr bool OwnNoise = true;                     ///< the noise is this one's, not the model's

    /** \a measurement with the method \a method and the noise \a component. */
    WithMethodAndNoise(M const & measurement, Method const & method, Component const & component)
        : m_measurement{measurement}
        , m_method{method}
        , m_noise{component}
    {}

    /** \returns the inner method */
    [[nodiscard]] Method const &
    method() const
    {
        return m_method;
    }

    /** \returns the model */
    [[nodiscard]] ModelType const &
    model() const
    {
        return m_measurement.model();
    }

    /** \returns the component, as additive noise */
    [[nodiscard]] NoiseType const &
    noise() const
    {
        return m_noise;
    }

    /** \returns the observed value */
    [[nodiscard]] decltype(auto)
    observation() const
    {
        return m_measurement.observation();
    }

    /** \returns the call's arguments */
    [[nodiscard]] ArgumentsType const &
    arguments() const
    {
        return m_measurement.arguments();
    }

    /** \returns the covariance update form */
    [[nodiscard]] decltype(auto)
    covarianceUpdate() const
    {
        return m_measurement.covarianceUpdate();
    }

    /** \returns what carries the covariance when the update moves the mean */
    [[nodiscard]] auto
    covarianceCarry() const
    {
        return m_measurement.covarianceCarry();
    }

private:

    M const & m_measurement;  ///< the observation
    Method const & m_method;  ///< the inner method
    NoiseType m_noise;        ///< the component, as its noise
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename M, typename Component>
inline constexpr bool isObserved<WithNoiseComponent<M, Component>>{true};

template <typename M, typename Method, typename Component>
inline constexpr bool isObserved<WithMethodAndNoise<M, Method, Component>>{true};

/// \endcond

/** \returns, for each difference coordinate of a prior with covariance \a cov, the largest move
 * of an Iterated update's step that counts as stopped: \a tolerance prior standard deviations
 * (decisions.md [iterated-update]). Only the diagonal of \a cov is read.
 */
template <typename Cov>
[[nodiscard]] auto
iterationScale(Eigen::MatrixBase<Cov> const & cov, typename Cov::Scalar tolerance)
{
    using Scalar = typename Cov::Scalar;
    EMRYS_FILTER_ASSERT(tolerance >= Scalar(0) && "an iteration's tolerance must not be negative");
    using Result = Eigen::Matrix<Scalar, Cov::RowsAtCompileTime, 1, Eigen::ColMajor, Cov::MaxRowsAtCompileTime, 1>;
    Result result = cov.diagonal().cwiseSqrt() * tolerance;
    return result;
}

/** \returns whether the step from \a delta to \a next moved no coordinate by more than its entry
 * of \a scale, from iterationScale()
 */
template <typename Next, typename Delta, typename Scale>
[[nodiscard]] bool
withinScale(
    Eigen::MatrixBase<Next> const & next,
    Eigen::MatrixBase<Delta> const & delta,
    Eigen::MatrixBase<Scale> const & scale
)
{
    return ((next - delta).cwiseAbs().array() <= scale.array()).all();
}

/** Carries \a jacobian, the Jacobian of a measurement in the blocks read taken at the iterate
 * \f$ \mu_S \boxplus \delta_S \f$ in its tangent space, in place to the Jacobian in
 * \f$ \delta_S \f$ at the prior mean \a readMean of the blocks read \a reads, with \a readStep the
 * iterate's \f$ \delta_S \f$: times the reset Jacobian (resetJacobian()), and unchanged where the blocks
 * have an identity reset (decisions.md [covariance-reset], [iterated-update])
 */
template <typename Reads, typename Jacobian, typename ReadMean, typename ReadStep>
void
toPriorChart(
    Reads const & reads,
    Eigen::MatrixBase<Jacobian> const & jacobian,
    ReadMean const & readMean,
    ReadStep const & readStep
)
{
    if constexpr (!hasIdentityReset<typename Reads::JointSpace>)
    {
        using Scalar = typename Jacobian::Scalar;
        using Result = MatrixOf<
            Scalar,
            Jacobian::RowsAtCompileTime,
            Reads::DifferenceSize,
            Jacobian::MaxRowsAtCompileTime,
            Reads::DifferenceMaxSize>;
        Result result(jacobian.rows(), jacobian.cols());
        result.noalias() = multiply(jacobian, resetJacobian(reads.space(), readMean, readStep));
        jacobian.const_cast_derived() = result;
    }
}

/** A sigma-point \a method whose function's values at an iterate's points are \a given, a GivenPoints from a staged
 * Iterated update's batch (iterateEachForUpdate(), decisions.md [batched-functions]), which linearizeReadsAt() takes
 * in place of evaluating them.
 */
template <typename Method, typename Given>
struct GivenPointsOf
{
    Method const & method;  ///< the sigma-point method
    Given const & given;    ///< the root that spread the points and the function's values there
};

/** Whether \a T is a GivenPointsOf. */
template <typename T>
inline constexpr bool isGivenPointsOf = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Method, typename Given>
inline constexpr bool isGivenPointsOf<GivenPointsOf<Method, Given>>{true};

/// \endcond

/** Where a staged Iterated update left one %Gaussian's iteration (iterateEachForUpdate(), decisions.md
 * [batched-functions]): the last iterate, as its step in the blocks read \a readStep, the covariance
 * \a spreadCov a sigma-point method spreads its points there by, or \c std::monostate for a linear one, the
 * iterations before it, whether a step within the tolerance stopped them, the error of a step that failed, and
 * \a evaluation, the function's evaluation there, a GivenEvaluation or a GivenPoints, which the update's last
 * linearization takes in place of evaluating it (iteratedUpdate()).
 */
template <typename ReadStep, typename SpreadCov, typename Evaluation>
struct GivenIterate
{
    ReadStep readStep;                     ///< \f$ \delta_S \f$ of the last iterate, or its whole \f$ \delta \f$
    SpreadCov spreadCov;                   ///< the covariance or root the points are spread by, or std::monostate
    std::size_t iteration = 0;             ///< the iterations before the last iterate
    bool converged = false;                ///< whether a step within the tolerance stopped them
    std::optional<GaussianError> failure;  ///< the error of a step that failed, which ended them
    Evaluation evaluation;                 ///< the function's evaluation at the last iterate
};

/** Whether \a T is a GivenIterate. */
template <typename T>
inline constexpr bool isGivenIterate = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename ReadStep, typename SpreadCov, typename Evaluation>
inline constexpr bool isGivenIterate<GivenIterate<ReadStep, SpreadCov, Evaluation>>{true};

/// \endcond

/** The iterations a staged Iterated update ran for each of several %Gaussians, and the function's evaluations at
 * their last iterates, \a Evaluations, a StagedEvaluations or a StagedPoints, one state's given() to its update
 * (iterateEachForUpdate(), iterateRootsForUpdate(), decisions.md [batched-functions]). Each state's iteration is a
 * record of \a stride scalars in a filter's scratch, which begins with the iterations taken, 1 where a step within
 * the tolerance stopped them, 1 plus the error of a step that failed, the step \a ReadStep, of the blocks read in
 * the covariance form and of the whole state in the square-root form, and the matrix \a SpreadMatrix the points
 * are spread by, a covariance or a root, where a sigma-point method spreads them. Valid while the scratch is
 * unchanged.
 */
template <typename Scalar, typename ReadStep, typename SpreadMatrix, typename Evaluations>
class StagedIterates
{
public:

    static constexpr bool Spreads = !std::is_same_v<SpreadMatrix, std::monostate>;  ///< whether it keeps a spread

    /** The iterations at \a records, each \a stride scalars, with a step of \a steps coordinates and a spread
     * over \a k, and the evaluations at their last iterates.
     */
    StagedIterates(
        Evaluations evaluations,
        Scalar const * records,
        Eigen::Index stride,
        Eigen::Index steps,
        Eigen::Index k
    )
        : m_evaluations{std::move(evaluations)}
        , m_records{records}
        , m_stride{stride}
        , m_steps{steps}
        , m_k{k}
    {}

    /** \returns where state \a i's iteration ended, as its update takes it in place of a reference */
    [[nodiscard]] auto
    given(Eigen::Index i) const
    {
        Scalar const * const r = m_records + m_stride * i;
        ReadStep readStep = Eigen::Map<ReadStep const>{r + 3, m_steps};
        auto spreadCov = internal::uninitialized<SpreadMatrix>();
        if constexpr (Spreads)
        {
            spreadCov = Eigen::Map<SpreadMatrix const>{r + 3 + m_steps, m_k, m_k};
        }
        auto failure = std::optional<GaussianError>{};
        if (r[2] != Scalar(0))
        {
            failure = static_cast<GaussianError>(static_cast<int>(r[2]) - 1);
        }
        using Evaluation = decltype(m_evaluations.given(i));
        return GivenIterate<ReadStep, SpreadMatrix, Evaluation>{
            std::move(readStep),
            std::move(spreadCov),
            std::size_t(r[0]),
            r[1] != Scalar(0),
            failure,
            m_evaluations.given(i)
        };
    }

private:

    Evaluations m_evaluations;  ///< the evaluations at the last iterates
    Scalar const * m_records;   ///< the records, in the scratch
    Eigen::Index m_stride;      ///< a record's scalars
    Eigen::Index m_steps;       ///< a step's coordinates
    Eigen::Index m_k;           ///< the difference coordinates of the blocks read
};

/** \returns the method an iterate's linearization takes in place of the inner method \a inner of an Iterated
 * update by \a resolved, from \a evaluation, a staged update's evaluation of the function there: a
 * GivenLinearization of a GivenEvaluation, or a GivenPointsOf of a GivenPoints
 */
template <typename R, typename Inner, typename Evaluation>
[[nodiscard]] auto
givenInner(R const & resolved, Inner const & inner, Evaluation const & evaluation)
{
    if constexpr (isGivenEvaluation<Evaluation>)
    {
        static_cast<void>(inner);
        return GivenLinearization<R, Evaluation>{resolved, evaluation};
    }
    else
    {
        static_cast<void>(resolved);
        return GivenPointsOf<Inner, Evaluation>{inner, evaluation};
    }
}

/** Calls \a use(y, cross, readJacobian) with \a resolved, a measurement resolved against the
 * prior's space, linearized by \a method, a linear or a sigma-point method, over the blocks read
 * \a reads, given as \a read with prior mean \a readMean, and its moments about the prior: an
 * Iterated update's iterate (decisions.md [iterated-update]) or a linearizedAbout() reference
 * [linearization-reference]. When \a moved, the blocks are at \f$ \mu_S \boxplus \delta_S \f$ with
 * \a readStep the \f$ \delta_S \f$, and otherwise at the prior mean; a sigma-point method spreads its
 * points there by \a spreadCov, in that point's chart, and a linear method reads none. \a f is the
 * model's function over the blocks and the call's inputs and \a stateRead the prior's
 * \f$ P_{xS} \f$, from updateResolved().
 *
 * The moments about the prior are those of the affine model \f$ A_S \delta_S \f$ in the prior's chart:
 * the Jacobian (\f$ \Sigma_{Sy}^T W^{-1} \f$ for a sigma-point method spread by \f$ W \f$) carried
 * to the prior's chart, the mean moved back by it to \f$ \delta = 0 \f$, the innovation covariance
 * \f$ A P_{SS} A^T + \Omega \f$, and the cross-covariance with the whole state \f$ P_{xS} A^T \f$, as
 * updateResolved() forms them for Linearized. Unmoved, these are the method's own update's moments. \a method may be
 * a GivenLinearization or a GivenPointsOf, a staged update's evaluation at the iterate (givenInner()), which it
 * takes in place of calling the function, the same to within rounding.
 */
template <
    typename Space,
    typename Scalar,
    typename R,
    typename Method,
    typename Reads,
    typename Read,
    typename F,
    typename StateRead,
    typename ReadMean,
    typename ReadStep,
    typename SpreadCov,
    typename Use>
[[nodiscard]] decltype(auto)
linearizeReadsAt(
    R const & resolved,
    Method const & method,
    Reads const & reads,
    Read const & read,
    F const & f,
    StateRead const & stateRead,
    ReadMean const & readMean,
    bool moved,
    ReadStep const & readStep,
    SpreadCov const & spreadCov,
    Use const & use
)
{
    using ReadVector = typename MovedInput<Read>::VectorType;
    if constexpr (!isLinearMethod<Method> && !isGivenLinearization<Method>)
    {
        using ReadMatrix = SpreadCov;
        auto const input = RespreadInput<Read, ReadMatrix>{
            read,
            moved ? ReadVector{Emrys::plus(reads.space(), readMean, readStep)} : readMean,
            spreadCov
        };
        // The root form's H_S = Psi^T S^-1, a solve with the root that spread the points, and N + Omega,
        // its parts, so that spreadCov is neither factorized again nor subtracted from (decisions.md
        // [linearization-forms]).
        // A spread by axes that can fail gives the step its error when their root does (decisions.md
        // [sigma-point-axes]). A staged update gives the function's values at the points (decisions.md
        // [batched-functions]).
        auto const transformed = [&] {
            if constexpr (isGivenPointsOf<Method>)
            {
                return std::apply(
                    [&](auto const &... inputs) {
                        return transformGivenPoints(
                            factoringAffine<false>(method.method, resolved),
                            method.given,
                            f,
                            resolved.space(),
                            withCross(input),
                            inputs...
                        );
                    },
                    resolved.inputs()
                );
            }
            else
            {
                return transformMeasurement(resolved, method, f, input);
            }
        };
        return withValue(transformed(), [&](auto const & predicted) {
            using InnovationGaussian = std::remove_cvref_t<decltype(predicted.output())>;
            using InnovationMatrix = typename InnovationGaussian::MatrixType;
            using Predicted = OutputWithCross<Space, typename InnovationGaussian::SpaceType, JacobianForm, Scalar>;
            using ReadJacobianMatrix = MatrixOf<
                Scalar,
                InnovationGaussian::DifferenceDimensionAtCompileTime,
                Reads::DifferenceSize,
                InnovationGaussian::MaxDifferenceDimensionAtCompileTime,
                Reads::DifferenceMaxSize>;
            ReadJacobianMatrix jacobian = predicted.jacobian();
            InnovationMatrix cov = predicted.inputsAndUnexplainedCovariance();
            InnovationMatrix const error = cov;
            typename InnovationGaussian::VectorType mean = predicted.output().mean();
            if (moved)
            {
                toPriorChart(reads, jacobian, readMean, readStep);
                auto back = internal::uninitialized<typename InnovationGaussian::DifferenceVectorType>();
                back.noalias() = -multiply(jacobian, readStep);
                mean = Emrys::plus(predicted.output().space(), predicted.output().mean(), back);
            }
            auto cross = internal::uninitialized<typename Predicted::CrossMatrix>();
            cross.noalias() = multiply(stateRead, jacobian.transpose());
            cov.noalias() +=
                multiply(jacobian, std::as_const(cross)(reads.differenceIndices(), Eigen::placeholders::all));
            auto const y = InnovationGaussian{predicted.output().space(), std::move(mean), std::move(cov)};
            return use(y, cross, ReadLinearization{jacobian, reads.differenceIndices(), [&] {
                                                       return error;
                                                   }});
        });
    }
    else
    {
        auto const input =
            MovedInput<Read>{read, moved ? ReadVector{Emrys::plus(reads.space(), readMean, readStep)} : readMean};
        return linearizeMeasurement(
            resolved,
            method,
            f,
            input,
            [&](auto const & problem, auto const & linearized) -> decltype(auto) {
                using Problem = std::remove_cvref_t<decltype(problem)>;
                using Predicted = OutputWithCross<Space, typename Problem::OutputSpaceType, JacobianForm, Scalar>;
                Eigen::Index const readSize = reads.differenceIndices().size();
                Eigen::Index const offset = problem.differenceOffset(0);
                typename Problem::JacobianMatrix jacobian = linearized.jacobian;
                typename Problem::template OutputVector<Scalar> mean = linearized.mean;
                auto readJacobian = jacobian.template middleCols<Reads::DifferenceSize>(offset, readSize);
                if (moved)
                {
                    toPriorChart(reads, readJacobian, readMean, readStep);
                    auto back = internal::uninitialized<typename Problem::template OutputDifferenceVector<Scalar>>();
                    back.noalias() = -multiply(readJacobian, readStep);
                    mean = Emrys::plus(problem.outputSpace(), linearized.mean, back);
                }
                auto cross = internal::uninitialized<typename Predicted::CrossMatrix>();
                cross.noalias() = multiply(stateRead, readJacobian.transpose());
                auto const linearization =
                    ReadLinearization{readJacobian, reads.differenceIndices(), [&] {
                                          using Error = typename Problem::OutputMatrix;
                                          return inputsCovariance<Error>(resolved, problem, jacobian);
                                      }};
                if constexpr (R::InputCount > 0)
                {
                    typename Problem::CrossMatrix const joint =
                        multiply(problem.covarianceLower(), jacobian.transpose());
                    auto const y = PredictedMeasurementMoments{problem.outputSpace(), mean, jacobian, joint};
                    return use(y, cross, linearization);
                }
                else
                {
                    auto const joint = std::as_const(cross)(reads.differenceIndices(), Eigen::placeholders::all);
                    auto const y = PredictedMeasurementMoments{problem.outputSpace(), mean, jacobian, joint};
                    return use(y, cross, linearization);
                }
            }
        );
    }
}

/** The Kalman step of an Iterated update from the prior under one linearization, its predicted measurement \a y and
 * its cross-covariance with the whole state \a cross (decisions.md [iterated-update]): \f$ \delta = K r \f$, with
 * \f$ K \f$ and \f$ r \f$ as conditionOnPredictedMeasurement() forms them for noise of one component, over \a n
 * difference coordinates. For a sigma-point method it also sets \a spreadCov to the posterior covariance of the
 * blocks read \a reads under that linearization, \f$ P_{SS} - C_S S^{-1} C_S^T \f$ from their prior covariance
 * \a priorReadCov, with \f$ C_S \f$ the rows of the cross-covariance at them, moved to the next iterate's chart
 * from the prior mean of the blocks \a readMean by the reset, which keeps the distribution: the measurement's carry
 * applies once, to the last linearization's posterior, over the whole step (Emrys::carries); a linear method's
 * \a spreadCov is a \c std::monostate. The rows of
 * the blocks the measurement considers, \a considered, are not stepped, and keep their covariance with each other.
 * An \f$ S \f$ that is not positive definite is repaired as the measurement says, and one that stays so gives its
 * error (decisions.md [innovation-cholesky]).
 */
template <
    typename Space,
    typename Scalar,
    typename R,
    typename Reads,
    typename Considered,
    typename SpreadMatrix,
    typename ReadVector,
    typename Y,
    typename Cross>
[[nodiscard]] std::expected<typename GaussianParams<Space, Scalar>::DifferenceVectorType, GaussianError>
iterateFrom(
    R const & resolved,
    Reads const & reads,
    Considered const & considered,
    SpreadMatrix const & priorReadCov,
    SpreadMatrix & spreadCov,
    ReadVector const & readMean,
    Eigen::Index n,
    Y const & y,
    Cross const & cross
)
{
    using Difference = typename GaussianParams<Space, Scalar>::DifferenceVectorType;
    using ReadDifference = typename GaussianParams<typename Reads::JointSpace, Scalar>::DifferenceVectorType;
    constexpr bool Considers = R::ConsiderType::Count > 0;
    constexpr bool Spreads = !std::is_same_v<SpreadMatrix, std::monostate>;
    using MeasurementSpace = std::remove_cvref_t<decltype(y.space())>;
    using InnovationVector = typename GaussianParams<MeasurementSpace, Scalar>::DifferenceVectorType;
    using InnovationMatrix = typename GaussianParams<MeasurementSpace, Scalar>::MatrixType;
    auto [residual, cov] = [&] {
        if constexpr (!R::HasAdditiveNoise)
        {
            return std::pair{
                observedResidual<Scalar>(resolved, y.space(), y.mean()),
                InnovationMatrix{y.covarianceLower()}
            };
        }
        else
        {
            auto const & noise = resolved.noise().distribution();
            return std::pair{
                InnovationVector{
                    observedResidual<Scalar>(resolved, y.space(), plusNoiseMean(y.space(), y.mean(), noise))
                },
                innovationCovariancePlus<InnovationMatrix>(y, noiseCovarianceOf(noise))
            };
        }
    }();
    auto const factored = innovationCholesky<typename R::InnovationRepair>(cov);
    if (!factored)
    {
        return std::unexpected{factored.error()};
    }
    auto const & cholesky = *factored;
    auto next = internal::uninitialized<Difference>();
    next.resize(n);
    next.noalias() = multiply(cross, cholesky.solve(residual));
    if constexpr (Considers)
    {
        zeroConsideredRows(next, considered);
    }
    if constexpr (Spreads)
    {
        auto const readCross = std::as_const(cross)(reads.differenceIndices(), Eigen::placeholders::all);
        spreadCov = priorReadCov;
        using ReadCross = internal::MatrixOf<
            Scalar,
            Reads::DifferenceSize,
            InnovationMatrix::RowsAtCompileTime,
            Reads::DifferenceMaxSize,
            InnovationMatrix::MaxRowsAtCompileTime>;
        spreadCov.noalias() -=
            multiply(internal::transposedSolve<ReadCross>(cholesky, readCross.transpose()), readCross.transpose());
        internal::symmetrize(spreadCov);
        if constexpr (Considers)
        {
            // The considered blocks the model reads keep their covariance with each other.
            keepConsideredReadCovariance(spreadCov, priorReadCov, reads.differenceIndices(), considered);
        }
        // The iterate's spread is the distribution moved there, by the reset: the update's carry applies once, over
        // the whole step, to the last linearization's posterior.
        if constexpr (!hasIdentityReset<typename Reads::JointSpace>)
        {
            ReadDifference const nextReadStep = next(reads.differenceIndices());
            auto const moved = Emrys::plus(reads.space(), readMean, nextReadStep);
            resetCovarianceAt(reads.space(), readMean, nextReadStep, moved, spreadCov);
        }
    }
    return next;
}

/** Whether an Iterated update by the resolved measurement \a R takes its covariance from the linearization at the
 * prior, as the iterated invariant EKF of Goffin et al. (2024) does ([covariance-carries]): its inner
 * method is Linearized and its carry an invariant one, carries::local() or carries::parent(), that matches the form of
 * its model, whose Jacobian in that carry's error then does not depend on the estimate (observedInParent(),
 * observedInLocal()).
 */
template <typename R>
inline constexpr bool keepsPriorJacobian = [] {
    using Method = std::remove_cvref_t<decltype(std::declval<R const &>().method())>;
    if constexpr (isIterated<Method>)
    {
        using Inner = std::remove_cvref_t<decltype(std::declval<Method const &>().method)>;
        using Carry = std::remove_cvref_t<decltype(std::declval<R const &>().covarianceCarry())>;
        using Model = typename R::ObservedType::ModelType;
        return std::is_same_v<Inner, methods::Linearized> && !std::is_same_v<Carry, carries::Reset>
            && std::is_same_v<Carry, typename DefaultCarryOf<Model, methods::Linearized>::type>;
    }
    else
    {
        return false;
    }
}();

/** The update of \a prior by \a resolved, a measurement resolved against the prior's space whose
 * method is Iterated and whose noise has one component, with the posterior put where \a sink says
 * (decisions.md [iterated-update]): the inner method's update at each iterate, as Iterated describes,
 * with the blocks read \a reads, given as \a read, the model's function over them \a f, and
 * \a stateRead, the prior's \f$ P_{xS} \f$, from updateResolved(). The last linearization's update
 * is the result, each branch reporting the iterations and whether they stopped by the tolerance.
 * The blocks the measurement considers stay at the prior's mean at every iterate, and keep their
 * covariance block in the spread (decisions.md [consider-states]). \a given, a GivenIterate from a staged
 * update (iterateEachForUpdate()), gives where the iteration ended and the function's evaluation there, and the
 * update runs only the last linearization, from it, the same to within rounding.
 *
 * Where keepsPriorJacobian holds, the covariance is the one the linearization at the prior gives, \f$ (I - K_0 H_0) P
 * \f$, carried once over the whole step from the prior mean to the last iterate's: the iterated invariant EKF of
 * Goffin et al. (2024), which states that one iteration is the invariant EKF ([covariance-carries]).
 * Otherwise it is the last linearization's, as [iterated-update] says.
 */
template <
    bool Statistics,
    typename Prior,
    typename R,
    typename Reads,
    typename Read,
    typename F,
    typename StateRead,
    typename Sink,
    typename Given = std::monostate>
[[nodiscard]] decltype(auto)
iteratedUpdate(
    Prior const & prior,
    R const & resolved,
    Reads const & reads,
    Read const & read,
    F const & f,
    StateRead const & stateRead,
    Sink && sink,
    Given const & given = {}
)
{
    using Scalar = typename Prior::Scalar;
    using Space = typename Prior::SpaceType;
    using Difference = typename GaussianParams<Space, Scalar>::DifferenceVectorType;
    using ReadVector = typename MovedInput<Read>::VectorType;
    using ReadDifference = typename GaussianParams<typename Reads::JointSpace, Scalar>::DifferenceVectorType;
    auto const & method = resolved.method();
    auto const scale = iterationScale(covarianceLowerOf(prior), Scalar(method.tolerance));
    using Carry = std::remove_cvref_t<decltype(resolved.covarianceCarry())>;
    using CovMatrix = typename GaussianParams<Space, Scalar>::MatrixType;
    using StateVector = typename GaussianParams<Space, Scalar>::VectorType;
    constexpr bool KeepsPriorJacobian = keepsPriorJacobian<R>;
    static_assert(!(KeepsPriorJacobian && isGivenIterate<Given>));
    // An update in place conditions the prior where it is, so its mean is kept here.
    auto const priorMean = [&] {
        if constexpr (KeepsPriorJacobian)
        {
            return StateVector{prior.mean()};
        }
        else
        {
            return std::monostate{};
        }
    }();
    auto priorJacobianCov = std::optional<CovMatrix>{};
    ReadVector const readMean = read.mean();
    Difference delta = Difference::Zero(prior.differenceDimension());
    ReadDifference readStep = ReadDifference::Zero(reads.differenceIndices().size());
    std::size_t iteration = 0;
    bool converged = false;
    auto const considered = consideredRows(resolved, prior.space());

    // A sigma-point method spreads its points by the posterior covariance of the blocks read at the
    // iterate, in the iterate's chart, the prior's at first [sigma-point-sets], carried there by the carry. A linear
    // method reads no covariance, so it keeps none.
    using Inner = std::remove_cvref_t<decltype(method.method)>;
    constexpr bool Spreads = !isLinearMethod<Inner>;
    using ReadMatrix = MatrixOf<
        Scalar,
        Reads::DifferenceSize,
        Reads::DifferenceSize,
        Reads::DifferenceMaxSize,
        Reads::DifferenceMaxSize>;
    using SpreadMatrix = std::conditional_t<Spreads, ReadMatrix, std::monostate>;
    auto priorReadCov = internal::uninitialized<SpreadMatrix>();
    auto spreadCov = internal::uninitialized<SpreadMatrix>();
    if constexpr (Spreads)
    {
        priorReadCov = read.covarianceLower();
        spreadCov = priorReadCov;
    }

    // The linearization at the iterate mu + delta, the prior mean at first, with its moments about the
    // prior (linearizeReadsAt()): by the inner method, Linearized at the iterate or a sigma-point method
    // over its posterior, spread by spreadCov.
    auto const atIterateBy = [&](auto const & inner, auto const & use) -> decltype(auto) {
        return linearizeReadsAt<Space, Scalar>(
            resolved,
            inner,
            reads,
            read,
            f,
            stateRead,
            readMean,
            iteration > 0,
            readStep,
            spreadCov,
            use
        );
    };
    auto const & inner = method.method;
    auto const atIterate = [&](auto const & use) -> decltype(auto) {
        return atIterateBy(inner, use);
    };

    // The Kalman step from the prior under one linearization (iterateFrom()).
    auto const step =
        [&](auto const & y, auto const & cross, auto const &) -> std::expected<Difference, GaussianError> {
        return iterateFrom<Space, Scalar>(
            resolved,
            reads,
            considered,
            priorReadCov,
            spreadCov,
            readMean,
            delta.size(),
            y,
            cross
        );
    };

    // The update under the last linearization, reporting the iterations.
    // A step that failed gives its error instead. The error is passed through finish, whose type
    // MSVC can't name with decltype, since atIterate() holds a lambda.
    auto failure = std::optional<GaussianError>{};
    auto const finish = [&](auto const & y, auto const & cross, auto const & readJacobian) {
        using Result =
            decltype(conditionOnPredictedMeasurement<Statistics>(prior, resolved, y, cross, readJacobian, sink));
        if (failure)
        {
            return Result{std::unexpected{*failure}};
        }
        auto result = conditionOnPredictedMeasurement<Statistics>(prior, resolved, y, cross, readJacobian, sink);
        if (result)
        {
            for (auto & branch : result->branches)
            {
                branch.iterations = iteration + 1;
                branch.converged = converged;
            }
            if constexpr (KeepsPriorJacobian)
            {
                // The covariance of the linearization at the prior, carried over the whole step.
                auto const keep = [&](auto & posterior) {
                    CovMatrix cov = *priorJacobianCov;
                    if constexpr (!carriesNothing<Carry, Space>)
                    {
                        auto const moved = Emrys::minus(posterior.space(), posterior.mean(), priorMean).eval();
                        carryCovarianceAt<Carry>(posterior.space(), priorMean, moved, posterior.mean(), cov);
                    }
                    GaussianAccess::moments(posterior).covarianceLower() = cov;
                };
                if (priorJacobianCov)
                {
                    if constexpr (isIntoPrior<std::remove_cvref_t<Sink>>)
                    {
                        if (result->accepted)
                        {
                            keep(sink.state);
                        }
                    }
                    else
                    {
                        keep(result->branches.front().posterior);
                    }
                }
            }
        }
        return result;
    };

    // The posterior covariance of the linearization at the prior, before its carry: the first step's carry undone.
    auto const atPrior = [&](auto const & y, auto const & cross, auto const & readJacobian) {
        auto first = conditionOnPredictedMeasurement<false>(prior, resolved, y, cross, readJacobian, NewPosteriors{});
        if (first)
        {
            auto const & posterior = first->branches.front().posterior;
            CovMatrix cov = symmetricFromLower<CovMatrix>(posterior.covarianceLower());
            if constexpr (!carriesNothing<Carry, Space>)
            {
                auto const back = (-Emrys::minus(posterior.space(), posterior.mean(), priorMean)).eval();
                carryCovarianceAt<Carry>(posterior.space(), posterior.mean(), back, priorMean, cov);
            }
            priorJacobianCov = std::move(cov);
        }
        return 0;
    };

    // A staged update gives where its iteration ended and the function's evaluation there, which the last
    // linearization takes in place of evaluating it (decisions.md [batched-functions]).
    if constexpr (isGivenIterate<Given>)
    {
        readStep = given.readStep;
        spreadCov = given.spreadCov;
        iteration = given.iteration;
        converged = given.converged;
        failure = given.failure;
        return atIterateBy(givenInner(resolved, inner, given.evaluation), finish);
    }
    else
    {
        static_cast<void>(given);
        if constexpr (KeepsPriorJacobian)
        {
            static_cast<void>(atIterate(atPrior));
        }
        // A step that moved too little to count stops the iteration at the linearization after it.
        for (; iteration + 1 < method.maxIterations && !converged; ++iteration)
        {
            auto const next = atIterate(step);
            if (!next)
            {
                failure = next.error();
                break;
            }
            converged = withinScale(*next, delta, scale);
            delta = *next;
            // Through noalias(), since Eigen evaluates an indexed view assigned with = into a matrix
            // of no bound first (internal::Evaluated).
            readStep.noalias() = delta(reads.differenceIndices());
        }
        return atIterate(finish);
    }
}

}  // namespace internal

}  // namespace Emrys
