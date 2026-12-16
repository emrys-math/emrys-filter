#pragma once

/** \file
 * Models on a Lie group whose Jacobians are formed, not differentiated (docs/guide/groups.md, "Jacobians that do
 * not depend on the estimate" and open question 8; a prototype): localVelocity(), the motion of a group by a velocity
 * in its local frame, and observedInParent() and observedInLocal(), the two measurements of a PoseGroup that the
 * invariant extended Kalman filters are built on. Each returns its Jacobian in closed form [returned-jacobians], and
 * each measurement names the carry that suits it, so that a measurement by one of them needs neither a method nor a
 * carry: <tt>observe(sight, z)</tt>.
 */

#include <tuple>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Models/NamedArguments.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Selection.h>
#include <EmrysFilter/Spaces/Subspace.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

/** Writes through \a groupBlock and \a velocityBlock the Jacobian of \f$ X' = X \cdot \mathrm{Exp}(w) \f$, with
 * \f$ w = u \, \Delta t \f$ the step \a step and \a moved the value \f$ X' \f$, over the differences of the group
 * \a group and of the velocity, in the frame of each block of the group: \f$ \mathrm{Ad}_{\mathrm{Exp}(-w)} \f$ and
 * \f$ \Delta t \, J_r(w) \f$ in the local frame, and the identity and \f$ \Delta t \, \mathrm{Ad}_{X'} J_r(w) \f$ in
 * the parent frame, where the step on the right is moved to the left. The velocity's block is left as it is unless
 * \a velocity.
 */
template <typename T, typename G, typename Moved, typename Step, typename GroupBlock, typename VelocityBlock>
void
localVelocityJacobians(
    G const & group,
    Moved const & moved,
    Step const & step,
    T dt,
    GroupBlock && groupBlock,
    VelocityBlock && velocityBlock,
    bool velocity
)
{
    if constexpr (IsBlockwiseGroup<G>)
    {
        forEachGroupPart(
            group,
            [&](auto const & block, Eigen::Index v, Eigen::Index n, Eigen::Index dv, Eigen::Index dn) {
                localVelocityJacobians(
                    block,
                    moved.segment(v, n),
                    step.segment(dv, dn),
                    dt,
                    groupBlock.block(dv, dv, dn, dn),
                    velocityBlock.block(dv, dv, dn, dn),
                    velocity
                );
            }
        );
    }
    else if constexpr (isParentFrame<G>)
    {
        groupBlock.setIdentity();
        if (velocity)
        {
            velocityBlock = dt * (Emrys::adjoint(group, moved) * Emrys::rightJacobian(group, step));
        }
    }
    else
    {
        groupBlock = Emrys::adjoint(group, Emrys::exp(group, (-step).eval()));
        if (velocity)
        {
            velocityBlock = dt * Emrys::rightJacobian(group, step);
        }
    }
}

/** The step of localVelocity(): the group block \a Group moved by the velocity \a Velocity over the step. */
template <typename Group, typename Velocity>
struct LocalVelocityStep
{
    /** \returns whether the Jacobian's columns of the input's block \a Name are the identity onto the output's block of
     * that name (identityColumnsOf()): the group's, where its differences are in its parent frame or it commutes, so
     * that the step on the right moves to the left unchanged; not a Blockwise group's, whose parts may differ
     */
    template <typename Name, typename In>
    [[nodiscard]] static consteval bool
    identityColumns()
    {
        if constexpr (std::is_same_v<Name, Group>)
        {
            using G = std::remove_cvref_t<decltype(pathBlock<Group>(std::declval<In const &>()))>;
            return !IsBlockwiseGroup<G> && (isParentFrame<G> || isAbelian<G>);
        }
        else
        {
            return false;
        }
    }

    /** \returns \f$ X \cdot \mathrm{Exp}(u \, \Delta t) \f$ with its Jacobian over the differences of \a in
     * (localVelocityJacobians()): in the local frame \f$ \mathrm{Ad}_{\mathrm{Exp}(-u \Delta t)} \f$ in the group's
     * columns and \f$ \Delta t \, J_r(u \Delta t) \f$ in the velocity's, neither of which depends on \f$ X \f$; in the
     * parent frame the identity and \f$ \Delta t \, \mathrm{Ad}_{X'} J_r(u \Delta t) \f$
     */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    operator()(In const & in, Out const & out, X const & x, TimeScalar dt) const
    {
        return step(in, out, x, dt, true);
    }

    /** \returns the call's step with the velocity's columns zero unless \a wanted, one flag per block read in the
     * order of reads(), the group's then the velocity's, or EveryBlock, asks for them: a sure velocity's are never
     * read
     */
    template <typename Wanted, typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] auto
    withWanted(Wanted const & wanted, In const & in, Out const & out, X const & x, TimeScalar dt) const
    {
        if constexpr (std::is_same_v<Wanted, EveryBlock>)
        {
            return step(in, out, x, dt, true);
        }
        else
        {
            return step(in, out, x, dt, wanted[1]);
        }
    }

private:

    /** \returns the step, with the velocity's columns when \a velocity */
    template <typename In, typename Out, typename X, typename TimeScalar>
    [[nodiscard]] static auto
    step(In const & in, Out const & out, X const & x, TimeScalar dt, bool velocity)
    {
        using T = ScalarOf<X>;
        auto const & group = pathBlock<Group>(in);
        using G = std::remove_cvref_t<decltype(group)>;
        ValueVector<G, T> const value = block<Group>(in, x);
        DifferenceVector<G, T> const turn = T(dt) * block<Velocity>(in, x);
        using JacobianMatrix = MatrixOf<
            T,
            valueDimensionAtCompileTime<DifferenceSpace<Out>>,
            valueDimensionAtCompileTime<DifferenceSpace<In>>,
            maxValueDimensionAtCompileTime<DifferenceSpace<Out>>,
            maxValueDimensionAtCompileTime<DifferenceSpace<In>>>;
        JacobianMatrix jacobian = JacobianMatrix::Zero(differenceDimension(out), differenceDimension(in));
        // The step is on the right in either frame: plus() steps on the left in the parent frame.
        ValueVector<G, T> const moved = Emrys::compose(group, value, Emrys::exp(group, turn));
        localVelocityJacobians(
            group,
            moved,
            turn,
            T(dt),
            diffBlock<Group, Group>(out, in, jacobian),
            diffBlock<Group, Velocity>(out, in, jacobian),
            velocity
        );
        auto y = zeros<T>(out);
        block<Group>(out, y) = moved;
        return withJacobian(std::move(y), std::move(jacobian));
    }
};

/** The function of observedInParent() and observedInLocal(): the pose at \a PosePath acting on the point whose part
 * that only turns is \a point and whose weights on the pose's vectors are \a weights, or when \a Inverse the
 * pose's inverse acting on it.
 */
template <typename PosePath, bool Inverse, typename Point, typename... Weights>
struct PoseAction;

/** Whether \a T is a weight of observedInParent() or observedInLocal(): a number placed on a path by on(). */
template <typename T>
inline constexpr bool isPoseWeight = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename X, typename Path, typename Selection>
inline constexpr bool isPoseWeight<OnPath<X, Path, Selection>> = std::is_arithmetic_v<X>;

/// \endcond

/** \returns the measurement model of observedInParent() or observedInLocal(): the weights among \a arguments in a
 * tuple, given to the function, and the rest given to measurementModel() as its policies.
 */
template <typename Pose, bool Inverse, typename Point, typename... Arguments>
[[nodiscard]] auto
poseActionModel(Point const & point, Arguments &&... arguments)
{
    using Held = typename CrtpDerived<Point>::PlainObject;
    auto weights = std::tuple_cat([&] {
        if constexpr (isPoseWeight<std::remove_cvref_t<Arguments>>)
        {
            return std::tuple<std::remove_cvref_t<Arguments>>{arguments};
        }
        else
        {
            return std::tuple<>{};
        }
    }()...);
    auto policies = std::tuple_cat([&] {
        if constexpr (isPoseWeight<std::remove_cvref_t<Arguments>>)
        {
            return std::tuple<>{};
        }
        else
        {
            return std::forward_as_tuple(std::forward<Arguments>(arguments));
        }
    }()...);
    return std::apply(
        [&]<typename... Weights>(Weights &&... weight) {
            return std::apply(
                [&](auto &&... policy) {
                    return measurementModel(
                        PoseAction<Pose, Inverse, Held, std::remove_cvref_t<Weights>...>{
                            point,
                            std::tuple{std::forward<Weights>(weight)...}
                        },
                        reads(path<Pose>),
                        std::forward<decltype(policy)>(policy)...
                    );
                },
                std::move(policies)
            );
        },
        std::move(weights)
    );
}

template <typename PosePath, bool Inverse, typename Point, typename... Weights>
struct PoseAction
{
    /** The carry that suits the measurement, which a measurement that names none takes. */
    using DefaultCarry = std::conditional_t<Inverse, carries::Parent, carries::Local>;

    /** The method of a measurement that names none: the Jacobian is exact and formed here. */
    using DefaultMethod = methods::Linearized;

    Point point;                     ///< the part of the point that only turns, \f$ b_0 \f$
    std::tuple<Weights...> weights;  ///< the weight of each vector named, <tt>on<Position>(1.0)</tt>

    /** \returns \f$ R b_0 + \sum c_i v_i \f$, or when \a Inverse \f$ R^T (b_0 - \sum c_i v_i) \f$, with its
     * Jacobian over the pose's differences, where \f$ G \f$ is the rotation's actionJacobian(),
     * \f$ -[\cdot]_\times \f$ for a UnitQuaternion: in the local frame \f$ R \, [G(b_0), \; c_i I] \f$, or
     * \f$ [-G(y), \; -c_i I] \f$ with \f$ y \f$ the value returned; in the parent frame \f$ [G(y), \; c_i I] \f$, or
     * \f$ -R^T [G(b_0), \; c_i I] \f$
     */
    template <typename In, typename X>
    [[nodiscard]] auto
    operator()(In const & in, X const & x) const
    {
        using T = ScalarOf<X>;
        auto const & pose = pathBlock<PosePath>(in);
        using PoseSpace = std::remove_cvref_t<decltype(pose)>;
        static_assert(IsPoseGroup<PoseSpace>, "observedInParent() and observedInLocal() take the path of a PoseGroup");
        constexpr int N = PoseSpace::VectorDimension;
        constexpr int Rd = PoseSpace::RotationDifferenceDimension;
        using Vector = Eigen::Matrix<T, N, 1>;
        using Turn = Eigen::Matrix<T, N, N>;
        using JacobianMatrix = MatrixOf<
            T,
            N,
            valueDimensionAtCompileTime<DifferenceSpace<PoseSpace>>,
            N,
            maxValueDimensionAtCompileTime<DifferenceSpace<PoseSpace>>>;
        ValueVector<PoseSpace, T> const value = block<PosePath>(in, x);
        Turn turn;
        pose.turn(value, turn);
        Vector weighted = Vector::Zero();
        JacobianMatrix jacobian = JacobianMatrix::Zero(N, differenceDimension(pose));
        std::apply(
            [&](auto const &... weight) {
                (addWeighted(pose, value, turn, weight, weighted, jacobian), ...);
            },
            weights
        );
        Vector const fixed = point.template cast<T>();
        Eigen::Matrix<T, N, Rd> action;
        Vector y;
        if constexpr (Inverse)
        {
            y = turn.transpose() * (fixed - weighted);
            if constexpr (isParentFrame<PoseSpace>)
            {
                actionJacobianInto(pose.rotation(), fixed, action);
                jacobian.template leftCols<Rd>() = -(turn.transpose() * action);
            }
            else
            {
                actionJacobianInto(pose.rotation(), y, action);
                jacobian.template leftCols<Rd>() = -action;
            }
        }
        else
        {
            y = turn * fixed + weighted;
            if constexpr (isParentFrame<PoseSpace>)
            {
                actionJacobianInto(pose.rotation(), y, action);
                jacobian.template leftCols<Rd>() = action;
            }
            else
            {
                actionJacobianInto(pose.rotation(), fixed, action);
                jacobian.template leftCols<Rd>() = turn * action;
            }
        }
        return withJacobian(std::move(y), std::move(jacobian));
    }

private:

    /** Adds the vector that \a weight names, or the one element of it that its selection names, times its weight, to
     * \a weighted, and its columns to \a jacobian.
     */
    template <
        typename Pose,
        typename Value,
        typename Turn,
        typename Scalar,
        typename Vector,
        typename Selection,
        typename Sum,
        typename J>
    static void
    addWeighted(
        Pose const & pose,
        Value const & value,
        Turn const & turn,
        OnPath<Scalar, Vector, Selection> const & weight,
        Sum & weighted,
        J & jacobian
    )
    {
        using T = typename Sum::Scalar;
        constexpr int N = Pose::VectorDimension;
        Eigen::Index start = 0;
        if constexpr (std::is_same_v<Selection, NoSelection>)
        {
            static_assert(
                !endsAtRepeated<AsTagPath<Vector>>,
                "a weight on a Repeated vector of a pose names one of its elements: on(path<Feet>[k], c)"
            );
            weighted += T(weight.value) * block<Vector>(pose, value);
            start = differenceBlockRows<Vector>(pose).start;
        }
        else
        {
            static_assert(
                RepetitionIndex<Selection>,
                "a weight on a Repeated vector of a pose names one element, on(path<Feet>[k], c); a weight on several "
                "is one on() of each"
            );
            auto const element = static_cast<Eigen::Index>(weight.selection);
            weighted += T(weight.value) * block<Vector>(pose, value, element);
            start = diffIdx<Vector>(pose, element).first();
        }
        // A vector's columns: R in the local frame and the identity under the inverse, the identity in the parent
        // frame and R^T under the inverse, negated under the inverse.
        using Turned = Eigen::Matrix<T, N, N>;
        Turned const columns = isParentFrame<Pose> ? (Inverse ? Turned{turn.transpose()} : Turned::Identity())
                                                   : (Inverse ? Turned::Identity() : Turned{turn});
        jacobian.template middleCols<N>(start) = (Inverse ? -T(weight.value) : T(weight.value)) * columns;
    }
};

}  // namespace internal

/** \ingroup Models
 * \returns the process model that moves the Lie group block at the tag path \a Group by the velocity it reads under
 * the tag \a Velocity, a block of the group's differences given in its local frame, over each step:
 * \f[ X' = X \cdot \mathrm{Exp}(u \, \Delta t). \f]
 * A UnitQuaternion turned by a gyroscope's rate is one, and a pose moved by a twist. The velocity is an input of
 * the call, <tt>sure<Twist>(u)</tt> or a %Gaussian over it, or a block of the state. \a policies are the model's
 * others, such as its noise.
 *
 * The model returns its Jacobian, \f$ \mathrm{Ad}_{\mathrm{Exp}(-u \Delta t)} \f$ in the group and
 * \f$ \Delta t \, J_r(u \Delta t) \f$ in the velocity, so Linearized never differentiates it, and neither depends
 * on the estimate: the dynamics are group-affine in the sense of \ref Barrau2017 "Barrau and Bonnabel (2017)".
 */
template <typename Group, typename Velocity, typename... Policies>
[[nodiscard]] auto
localVelocity(Policies &&... policies)
{
    return processModel(
        internal::LocalVelocityStep<Group, Velocity>{},
        reads(path<Group>, path<Velocity>),
        writes(path<Group>),
        std::forward<Policies>(policies)...
    );
}

/** \ingroup Models
 * \returns the measurement model of a point fixed in the local frame of the PoseGroup at the tag path \a Pose,
 * observed in its parent frame: \f$ y = X \cdot b = R \, b_0 + \sum_i c_i v_i \f$, where \a point is \f$ b_0 \f$, a
 * vector in the local frame. Among \a arguments, each number placed by on() names one of the pose's vectors and
 * its weight \f$ c_i \f$, <tt>on<Position>(1.0)</tt>, or one element of a Repeated vector,
 * <tt>on(path<Feet>[k], 1.0)</tt>; the others are the model's policies: its noise, and its output space if not
 * plain. A position fix through an antenna's lever arm is
 * <tt>observedInParent<Body>(arm, on<Position>(1.0), additiveNoise(R))</tt>, and a velocity fix names the
 * velocity with a zero point.
 *
 * The model returns its Jacobian, \f$ R \, [G(b_0), \; c_i I] \f$ over the pose's local-frame differences, and a
 * measurement by it that names no method is linearized, and one that names no carry takes carries::Local: the update
 * of the left-invariant extended Kalman filter of \ref Barrau2017 "Barrau and Bonnabel (2017)".
 */
template <typename Pose, typename Point, typename... Arguments>
[[nodiscard]] auto
observedInParent(Point const & point, Arguments &&... arguments)
{
    return internal::poseActionModel<Pose, false>(point, std::forward<Arguments>(arguments)...);
}

/** \ingroup Models
 * \returns the measurement model of a point fixed in the parent frame, observed in the local frame of the
 * PoseGroup at the tag path \a Pose: \f$ y = X^{-1} \cdot b = R^T (b_0 - \sum_i c_i v_i) \f$, where \a point is
 * \f$ b_0 \f$, a vector in the parent frame, and \a arguments are weights and policies as for observedInParent().
 * A landmark seen from the body is <tt>observedInLocal<Body>(landmark, on<Position>(1.0), additiveNoise(R))</tt>, a
 * foot seen from the body <tt>observedInLocal<Body>(zero, on<Position>(-1.0), on(path<Feet>[k], 1.0), ...)</tt>,
 * and a magnetometer or a gravity direction names no vector.
 *
 * The model returns its Jacobian, \f$ [-G(\hat y), \; -c_i I] \f$ over the pose's local-frame differences, which
 * depends on the estimate only through the predicted measurement. A measurement by it that names no method is
 * linearized, and one that names no carry takes carries::Parent: the update of the right-invariant extended Kalman
 * filter of \ref Barrau2017 "Barrau and Bonnabel (2017)".
 */
template <typename Pose, typename Point, typename... Arguments>
[[nodiscard]] auto
observedInLocal(Point const & point, Arguments &&... arguments)
{
    return internal::poseActionModel<Pose, true>(point, std::forward<Arguments>(arguments)...);
}

}  // namespace Emrys
