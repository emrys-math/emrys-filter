#pragma once

/** \file
 * steadyState(): the gain and covariances a Kalman filter converges to on a time-invariant linear model observed
 * once per step, as a SteadyState, whose gain() is the FixedGain a FixedGainFilter applies (roadmap step 17zm).
 * Read AlphaBeta.h next.
 */

#include <expected>
#include <functional>
#include <limits>
#include <type_traits>
#include <utility>

#include <Eigen/Cholesky>
#include <Eigen/Core>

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
 * Reasons steadyState() can fail to give a steady state.
 */
enum class SteadyStateError
{
    NotConverged,         ///< the covariance had not settled within the iterations allowed
    NotPositiveDefinite,  ///< an innovation covariance on the way was not positive definite
};

/** \ingroup Models
 * \brief When steadyState() stops iterating.
 *
 * \tparam Scalar_  the scalar of the steady state
 */
template <RealScalar Scalar_ = double>
struct SteadyStateOptions
{
    /** The largest change of an entry of the predicted covariance, and of the gain, from one cycle to the next,
     * relative to its matrix's largest entry, at which the recursion has settled.
     */
    Scalar_ tolerance = Scalar_(1024) * std::numeric_limits<Scalar_>::epsilon();

    /** The cycles after which steadyState() gives up with SteadyStateError::NotConverged. */
    Eigen::Index maxIterations = 100'000;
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

    /** The steady state with gain \a gain, innovation covariance \a innovationCovariance, and covariances
     * \a predictedCovariance before and \a updatedCovariance after each update, reached in \a iterations cycles.
     */
    SteadyState(
        GainMatrix gain,
        InnovationMatrix innovationCovariance,
        MatrixType predictedCovariance,
        MatrixType updatedCovariance,
        Eigen::Index iterations
    )
        : m_gain{std::move(gain), std::move(innovationCovariance)}
        , m_predicted{std::move(predictedCovariance)}
        , m_updated{std::move(updatedCovariance)}
        , m_iterations{iterations}
    {}

    /** \returns the gain \f$ K \f$ with the innovation covariance \f$ S \f$: what observe() takes in a method's
     * place, by copy or by <tt>std::cref()</tt>
     */
    [[nodiscard]] GainType const &
    gain() const
    {
        return m_gain;
    }

    /** \returns the innovation covariance \f$ S = H P^- H^T + R \f$, symmetric */
    [[nodiscard]] InnovationMatrix const &
    innovationCovariance() const
    {
        return m_gain.innovationCovarianceLower();
    }

    /** \returns the state's covariance before each update, \f$ P^- \f$, symmetric */
    [[nodiscard]] MatrixType const &
    predictedCovariance() const
    {
        return m_predicted;
    }

    /** \returns the state's covariance after each update, \f$ P^+ \f$, symmetric */
    [[nodiscard]] MatrixType const &
    updatedCovariance() const
    {
        return m_updated;
    }

    /** \returns the cycles the recursion took to settle */
    [[nodiscard]] Eigen::Index
    iterations() const
    {
        return m_iterations;
    }

private:

    GainType m_gain;            ///< \f$ K \f$ and \f$ S \f$
    MatrixType m_predicted;     ///< \f$ P^- \f$
    MatrixType m_updated;       ///< \f$ P^+ \f$
    Eigen::Index m_iterations;  ///< the cycles taken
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

/** \returns the largest magnitude of an entry of \a matrix, or zero for an empty one */
template <typename Derived>
[[nodiscard]] typename Derived::Scalar
largestEntry(Eigen::MatrixBase<Derived> const & matrix)
{
    return matrix.size() == 0 ? typename Derived::Scalar(0) : matrix.cwiseAbs().maxCoeff();
}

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
    using Outcome = std::expected<Result, SteadyStateError>;
    using Matrix = typename Result::MatrixType;
    using Gain = typename Result::GainMatrix;
    using Innovation = typename Result::InnovationMatrix;

    Eigen::Index const n = differenceDimension(space);
    Matrix const f = step.transition();
    Matrix const q = step.noise().template selfadjointView<Eigen::Lower>();
    auto const & h = linearization.jacobian;
    Innovation const r = linearization.noise;
    Matrix const identity = Matrix::Identity(n, n);

    Matrix predicted = q;
    Gain previousGain = Gain::Zero(n, h.rows());
    for (Eigen::Index iteration = 1; iteration <= options.maxIterations; ++iteration)
    {
        Gain const cross = predicted * h.transpose();
        Innovation innovation = h * cross + r;
        innovation = (Scalar(0.5) * (innovation + innovation.transpose())).eval();
        auto const llt = Eigen::LLT<Innovation>{innovation};
        if (llt.info() != Eigen::Success)
        {
            return Outcome{std::unexpected{SteadyStateError::NotPositiveDefinite}};
        }
        Gain const gain = llt.solve(cross.transpose()).transpose();
        Matrix const kept = identity - gain * h;
        Matrix updated = kept * predicted * kept.transpose() + gain * r * gain.transpose();
        updated = (Scalar(0.5) * (updated + updated.transpose())).eval();
        Matrix next = f * updated * f.transpose() + q;
        next = (Scalar(0.5) * (next + next.transpose())).eval();

        bool const settled = iteration > 1 && largestEntry(next - predicted) <= options.tolerance * largestEntry(next)
                          && largestEntry(gain - previousGain) <= options.tolerance * largestEntry(gain);
        if (settled)
        {
            return Outcome{Result{gain, std::move(innovation), std::move(predicted), std::move(updated), iteration}};
        }
        previousGain = gain;
        predicted = std::move(next);
    }
    return Outcome{std::unexpected{SteadyStateError::NotConverged}};
}

}  // namespace internal

/** \ingroup Models
 * \returns the steady state of the Kalman filter over \a space that predicts by \a model, a fixed-step process
 * model, and then updates by \a sensor, a linear measurement model, once per step: the limit of the filter's
 * covariance recursion, found by running that recursion until it settles as \a options says.
 *
 * With \f$ F \f$ and \f$ Q \f$ the model's transition and noise over its step, and \f$ H \f$ and \f$ R \f$ the
 * sensor's matrix and noise, each cycle is the Kalman filter's:
 * \f[ S = H P^- H^T + R, \quad K = P^- H^T S^{-1}, \quad
 *     P^+ = (I - K H) P^- (I - K H)^T + K R K^T, \quad P^- \leftarrow F P^+ F^T + Q, \f]
 * started from \f$ P^- = Q \f$, the prediction of a state known exactly, with the update in the Joseph form so that
 * rounding over many cycles keeps the covariance symmetric and positive semidefinite. The recursion has settled
 * when neither \f$ P^- \f$ nor \f$ K \f$ changes by more than the tolerance from one cycle to the next. A limit
 * satisfies the [discrete algebraic Riccati equation](https://en.wikipedia.org/wiki/Algebraic_Riccati_equation).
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
 * settles more slowly than the cycles allowed.
 *
 * Each cycle is the covariance recursion of \ref Kalman1960 "Kalman (1960)" with constant matrices.
 *
 * \returns the steady state; SteadyStateError::NotConverged if the recursion has not settled in
 *          <tt>options.maxIterations</tt> cycles; or SteadyStateError::NotPositiveDefinite if an innovation
 *          covariance on the way is not positive definite, as with no measurement noise on a quantity the state
 *          knows exactly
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
 *     auto filter = FixedGainFilter{motion, Point<State>{mean}};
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

}  // namespace Emrys
