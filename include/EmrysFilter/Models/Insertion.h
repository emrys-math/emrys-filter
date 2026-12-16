#pragma once

/** \file
 * Growing a state by what a model computes from it:
 * insert<Path>(state, element, method, model, inputs...), which inserts into a resizable block of a %Gaussian state,
 * in any of its forms, the output of a measurement model at the state, with the covariance and the cross-covariance
 * that the method gives it. A new landmark seen from a pose, or a foot placed through a leg's kinematics, is
 * correlated with the pose it was computed from, which an insert() given a mean and a covariance alone cannot say.
 */

#include <expected>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/NumericError.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/MeasurementReads.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Subspace.h>

namespace Emrys
{

namespace internal
{

/** \returns the MeasurementLinearization of the model \a resolved, resolved against the space of the covariance
 * form \a state, for insert() by a model: by the method, from the blocks read as a marginal of the covariance, with
 * the method's statistical linearization, or the Jacobian of a linear one, and the covariance it leaves unexplained
 * (linearizeMeasurementAtRoot()). A \c std::expected of it where the method's axes can fail.
 */
template <typename Scalar, typename Method, typename Space, typename R>
[[nodiscard]] auto
insertionLinearization(GaussianParams<Space, Scalar> const & state, R const & resolved)
{
    using Reads = typename R::Reads;
    auto const & reads = resolved.reads();
    auto const read =
        GaussianMarginal<GaussianParams<Space, Scalar>, typename Reads::Selection, typename Reads::JointSpace>{
            state,
            reads.selection(),
            reads.space()
        };
    return linearizeMeasurementAtRoot<Scalar>(state.space(), reads, read, resolved);
}

/** insertionLinearization() for the square-root form, as its update linearizes: a linear method at the mean,
 * and a sigma-point method from the root's rows at the blocks read (readRoot()).
 */
template <typename Scalar, typename Method, typename Space, typename R>
[[nodiscard]] auto
insertionLinearization(SqrtGaussianParams<Space, Scalar> const & state, R const & resolved)
{
    if constexpr (isLinearMethod<Method>)
    {
        return linearizeMeasurementAtPoint<Scalar>(state.space(), state.mean(), resolved);
    }
    else
    {
        auto const & reads = resolved.reads();
        return linearizeMeasurementAtRoot<Scalar>(state.space(), reads, readRoot(reads, state), resolved);
    }
}

/** insertionLinearization() for the U-D form, as its update linearizes: a linear method at the mean, and a
 * sigma-point method from the upper root's rows at the blocks read (readRootOf()).
 */
template <typename Scalar, typename Method, typename Space, typename R>
[[nodiscard]] auto
insertionLinearization(UdGaussianParams<Space, Scalar> const & state, R const & resolved)
{
    if constexpr (isLinearMethod<Method>)
    {
        return linearizeMeasurementAtPoint<Scalar>(state.space(), state.mean(), resolved);
    }
    else
    {
        auto const & reads = resolved.reads();
        auto const upper = *state.covarianceRoot();
        return linearizeMeasurementAtRoot<Scalar>(
            state.space(),
            reads,
            readRootOf<Eigen::Upper>(reads, state.mean(), upper),
            resolved
        );
    }
}

/** insertionLinearization() for an information form \a state, as its update linearizes: the reference moves to the
 * mean where the precision gives one, then a linear method is linearized at the reference, which needs no
 * covariance, and a sigma-point method spreads its points from the upper root of the covariance at the blocks read
 * (readRootOf()). Always a \c std::expected for a sigma-point method, with GaussianError::Singular or
 * GaussianError::NonFinite where the precision has no covariance.
 */
template <typename Scalar, typename Method, typename State, typename R>
    requires(isInfoForm<State>)
[[nodiscard]] auto
insertionLinearization(State & state, R const & resolved)
{
    auto const mean = state.mean();
    if (mean)
    {
        state.setReference(*mean);
    }
    if constexpr (isLinearMethod<Method>)
    {
        return linearizeMeasurementAtPoint<Scalar>(state.space(), state.reference(), resolved);
    }
    else
    {
        auto const & reads = resolved.reads();
        using Linearization = decltype(linearizeMeasurementAtRoot<Scalar>(
            state.space(),
            reads,
            readRootOf<Eigen::Upper>(reads, state.reference(), *state.covarianceRoot()),
            resolved
        ));
        using Result =
            std::conditional_t<isExpected<Linearization>, Linearization, std::expected<Linearization, GaussianError>>;
        if (!mean)
        {
            return Result{std::unexpected{mean.error()}};
        }
        auto const upper = state.covarianceRoot();
        if (!upper)
        {
            return Result{std::unexpected{upper.error()}};
        }
        return Result{linearizeMeasurementAtRoot<Scalar>(
            state.space(),
            reads,
            readRootOf<Eigen::Upper>(reads, state.reference(), *upper),
            resolved
        )};
    }
}

/** \returns the point \a state was linearized at for insert() by a model: the mean of a covariance form, and the
 * reference of an information form
 */
template <typename State>
[[nodiscard]] auto const &
insertionPoint(State const & state)
{
    if constexpr (isInfoForm<State>)
    {
        return state.reference();
    }
    else
    {
        return state.mean();
    }
}

/** Inserts into the block of \a state named by \a Path, before its element \a element, the new entries that
 * \a linearization, a MeasurementLinearization at insertionPoint(), gives: its predicted measurement, Jacobian,
 * and \f$ S_0 \f$, by the form's insert() of an affine function of the state. Among the vectors of a PoseGroup the
 * Jacobian and \f$ S_0 \f$ are first taken to the pose's differences at that point (turnRows()): turned by the rotation
 * in the pose's local frame, and in its parent frame the Jacobian less the rotation's actionJacobian() at the new
 * vector in the rotation's columns.
 */
template <typename Path, typename State, typename Linearization>
void
insertLinearized(State & state, Eigen::Index element, Linearization const & linearization)
{
    using Space_ = typename State::SpaceType;
    using Scalar = typename State::Scalar;
    using Dynamic = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    Dynamic jacobian = linearization.jacobian;
    Dynamic residual = linearization.noise;
    if constexpr (posePartOf<Space_, Path> == PosePart::vectors)
    {
        using Location = typename PoseLocationOf<Space_, Path>::type;
        auto const & space = state.space();
        Eigen::Index const start = [&] {
            if constexpr (std::is_same_v<typename Location::UnitPath, WholeSpace>)
            {
                return Eigen::Index{0};
            }
            else
            {
                return blockRows<typename Location::UnitPath>(space).start;
            }
        }();
        auto const & pose = [&]() -> auto const & {
            if constexpr (std::is_same_v<typename Location::UnitPath, WholeSpace>)
            {
                return space;
            }
            else
            {
                return pathBlock<typename Location::UnitPath>(space);
            }
        }();
        using PoseSpace = std::remove_cvref_t<decltype(pose)>;
        auto const rotation = insertionPoint(state).template middleRows<PoseSpace::RotationValueDimension>(start);
        auto const & predicted = linearization.predicted;
        if constexpr (isParentFrame<PoseSpace>)
        {
            // In the parent frame the new vector's difference is its coordinates' less the rotation's step turning
            // it, and its own noise is the same in either.
            Eigen::Index const rotationColumn = [&] {
                if constexpr (std::is_same_v<typename Location::UnitPath, WholeSpace>)
                {
                    return Eigen::Index{0};
                }
                else
                {
                    return differenceBlockRows<typename Location::UnitPath>(space).start;
                }
            }();
            Dynamic identity = Dynamic::Zero(PoseSpace::RotationDifferenceDimension, jacobian.cols());
            identity.middleCols(rotationColumn, PoseSpace::RotationDifferenceDimension).setIdentity();
            turnRows<true>(pose, rotation, predicted, identity, jacobian);
        }
        else
        {
            turnRows<true>(pose, rotation, predicted, jacobian.topRows(0), jacobian);
            turnRows<true>(pose, rotation, predicted, residual.topRows(0), residual);
            turnColumns(pose, rotation, predicted, residual.leftCols(0), residual);
        }
    }
    state.template insert<Path>(element, linearization.predicted, jacobian, residual);
}

}  // namespace internal

/** \ingroup Models
 * Inserts into the resizable block of \a state named by the tag path \a Path, before its element \a element, the
 * output of the measurement model \a model at the state: its mean, its covariance with the model's additive noise,
 * and its cross-covariance with the existing entries, each as \a method computes it, linearized or by sigma points.
 * The model's output is one or more whole elements of the block, in the block's own space, and \a inputs are the
 * inputs of the call that the model reads, as observe() takes them.
 *
 * \a state is any form of the %Gaussian's parameters: GaussianParams, SqrtGaussianParams, UdGaussianParams,
 * InfoGaussianParams, or SqrtInfoGaussianParams. The model is linearized as the form's update linearizes it (an
 * information form first moves its reference to its mean, where its precision gives one), which gives the new
 * entries as an affine function of the state, \f$ y = \hat y \boxplus (H (x \boxminus \bar x) + e) \f$ with
 * \f$ e \f$ independent of the state, and the form's own insert() of it adds them to what it stores, so that no
 * form passes through the covariance or the inverse of the existing state. A sigma-point method's \f$ H \f$ is its
 * statistical linearization, and its \f$ e \f$ holds the linearization's error.
 *
 * Where the block is among the vectors of a PoseGroup, the model computes the new vector in the world frame, as
 * it would a measurement, and its differences, in the world frame, are taken to the pose's differences at the state's
 * mean as every vector's in that pose are: turned by the rotation in the local frame, and less the rotation's step
 * turning the vector in the parent frame. Where the block is a Repeated of a
 * pose's children, the model computes the new child's pose in its parent's frame, and its differences are the method's,
 * by the child's own minus(), with no turn by the parent's rotation.
 *
 * \returns nothing where the linearization cannot fail; a \c std::expected<void, GaussianError> where it can,
 *          which is by a sigma-point method on an information form whose precision gives no covariance
 *          (GaussianError::Singular or GaussianError::NonFinite), or by axes whose root can fail (decisions.md
 *          [sigma-point-axes]), with \a state then unchanged but for an information form's reference
 *
 * \code
 * // a foot at the end of a leg whose kinematics give its place in the body frame, with their noise
 * auto const placed = measurementModel(
 *     [](auto const & in, auto const & x) {
 *         return (block<Position>(in, x)
 *                 + UnitQuaternion<>::map(block<Attitude>(in, x)) * block<Leg>(in, x)).eval();
 *     },
 *     reads(path<Attitude>, path<Position>, path<Leg>), outputSpace(Foot{}));
 * insert<path<Body, Feet>>(filter.state(), 0, methods::linearized(), placed, GaussianParams<Leg>{leg, noise});
 * \endcode
 */
template <typename Path, typename State, TransformMethod Method, MeasurementModel Model, typename... Inputs>
    requires(GaussianForm<State> && State::IsParams)
auto
insert(State & state, Eigen::Index element, Method const & method, Model const & model, Inputs const &... inputs)
{
    static_assert(
        !internal::isIterated<Method>,
        "an Iterated method iterates an update toward an observation; insert() by a model observes nothing, so it "
        "takes the inner method"
    );
    using Scalar = typename State::Scalar;
    using Call = Observed<Method, Model const &, internal::NoObservation, Inputs...>;
    auto const call = Call{method, model, internal::NoObservation{}, inputs...};
    auto const resolved = internal::resolveMeasurement<Scalar>(call, state.space());
    auto const linearization = internal::insertionLinearization<Scalar, Method>(state, resolved);
    if constexpr (internal::isExpected<std::remove_cvref_t<decltype(linearization)>>)
    {
        using Result = std::expected<void, GaussianError>;
        if (!linearization)
        {
            return Result{std::unexpected{linearization.error()}};
        }
        internal::insertLinearized<Path>(state, element, *linearization);
        return Result{};
    }
    else
    {
        internal::insertLinearized<Path>(state, element, linearization);
    }
}

}  // namespace Emrys
