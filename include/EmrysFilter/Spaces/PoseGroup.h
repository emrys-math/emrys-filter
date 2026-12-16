#pragma once

/** \file
 * The family of groups of a rotation and the vectors it turns (docs/guide/groups.md; a prototype, not yet a
 * decision): PoseGroup, which is \f$ SE(3) \f$ with one vector, \f$ SE_2(3) \f$ with two, and \f$ SE_k(3) \f$ with
 * a Repeated block among them, whose count is known at run time; and the Rotation concept, which says what a space
 * provides to head one. UnitQuaternion heads the groups of space, and a Periodic heading those of the plane,
 * \f$ SE_k(2) \f$. Read Reset.h next.
 */

#include <array>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <type_traits>
#include <utility>

#include <Eigen/LU>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

/** Whether \a R has a rotation's members of its own: \c ActionDimension, the size of the vectors it turns, and
 * rotationMatrix(q, out), integratedRotation(d, out), and actionJacobian(v, out) (see Rotation).
 */
template <typename R>
concept HasRotationMembers = requires(R const & rotation, Eigen::MatrixXd & m) {
    typename std::integral_constant<int, R::ActionDimension>;
    rotation.rotationMatrix(m.col(0), m.middleRows(0, 0));
    rotation.integratedRotation(m.col(0), m.middleRows(0, 0));
    rotation.actionJacobian(m.col(0), m.middleRows(0, 0));
};

/** Whether the rotation \a R gives a PoseGroup's right Jacobian in closed form: its own rightJacobian(d, out) and
 * actionRightJacobian(d, v, out), the block below its columns for a vector's step \a v (see Rotation).
 */
template <typename R>
concept HasClosedRightJacobian = requires(R const & rotation, Eigen::MatrixXd & m) {
    rotation.rightJacobian(m.col(0), m.middleRows(0, 0));
    rotation.actionRightJacobian(m.col(0), m.col(0), m.middleRows(0, 0));
};

/** A Periodic space of one fixed coordinate, or a tag derived from one: a heading, which turns vectors of the plane.
 * Its period is one turn, whatever its unit.
 */
template <typename R>
concept IsPlanarHeading = IsPeriodic<R> && R::FixedValueDimension == 1 && R::ValueDimensionStep == 0;

/** The size of the vectors that the rotation \a R turns. */
template <typename R>
struct ActionDimensionOf
{
    static constexpr int value = 2;  ///< a heading turns vectors of the plane
};

/// \cond INTERNAL_SPECIALIZATIONS
template <HasRotationMembers R>
struct ActionDimensionOf<R>
{
    static constexpr int value = R::ActionDimension;
};

/// \endcond

/** Radians per unit of the heading \a R: a period is one turn. */
template <typename R>
inline constexpr double radiansPerUnit = 2 * std::numbers::pi / R::period();

/** Writes the matrix by which the value \a q of the rotation \a rotation turns a vector through \a out. */
template <typename R, typename Q, typename Out>
void
rotationMatrixInto(R const & rotation, Eigen::MatrixBase<Q> const & q, Eigen::MatrixBase<Out> const & out)
{
    if constexpr (HasRotationMembers<R>)
    {
        rotation.rotationMatrix(q, out);
    }
    else
    {
        using T = typename Out::Scalar;
        T const angle = T(q(0)) * radiansPerUnit<R>;
        T const c = Eigen::numext::cos(angle);
        T const s = Eigen::numext::sin(angle);
        writable(out) << c, -s, s, c;
    }
}

/** Writes \f$ V(d) = \int_0^1 R(\mathrm{Exp}(s d)) \, ds \f$ of the rotation \a rotation through \a out: the matrix
 * that turns a vector's step into the vector's change over a step \a d of the rotation.
 */
template <typename R, typename D, typename Out>
void
integratedRotationInto(R const & rotation, Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out)
{
    if constexpr (HasRotationMembers<R>)
    {
        rotation.integratedRotation(d, out);
    }
    else
    {
        using T = typename Out::Scalar;
        T const angle = T(d(0)) * radiansPerUnit<R>;
        T const angle2 = angle * angle;
        T a = T(1) - angle2 / T(6);
        T b = angle / T(2) - angle * angle2 / T(24);
        if (angle2 >= T(1e-8))
        {
            a = Eigen::numext::sin(angle) / angle;
            b = (T(1) - Eigen::numext::cos(angle)) / angle;
        }
        writable(out) << a, -b, b, a;
    }
}

/** Whether the rotation \a R steps by a chart of its own (Emrys::charts), as a UnitQuaternion does: it has
 * chartRotationMatrix(d, out), the matrix of the rotation from its identity by the step \a d, chartLeftJacobian(d,
 * out), by which a PoseGroup it heads moves its vectors by their steps, and chartRightJacobian(d, out) and
 * chartActionRightJacobian(d, v, out), the blocks of the pose's reset Jacobian; and it turns vectors of the size of its
 * differences.
 */
template <typename R>
concept HasChartMembers = HasRotationMembers<R> && R::ActionDimension == DifferenceSpaceOf<R>::type::FixedValueDimension
                       && requires(R const & rotation, Eigen::MatrixXd & m) {
                              rotation.chartRotationMatrix(m.col(0), m.middleRows(0, 0));
                              rotation.chartLeftJacobian(m.col(0), m.middleRows(0, 0));
                              rotation.chartRightJacobian(m.col(0), m.middleRows(0, 0));
                              rotation.chartActionRightJacobian(m.col(0), m.col(0), m.middleRows(0, 0));
                          };

/** Writes through \a out the matrix by which the rotation \a rotation, stepped from its identity by \a d with plus(),
 * turns a vector: chartRotationMatrix(), or the rotation matrix of \f$ \mathrm{Exp}(d) \f$ for a rotation without a
 * chart.
 */
template <typename R, typename D, typename Out>
void
chartTurnInto(R const & rotation, Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out)
{
    if constexpr (HasChartMembers<R>)
    {
        rotation.chartRotationMatrix(d, out);
    }
    else
    {
        Eigen::Matrix<typename Out::Scalar, R::FixedValueDimension, 1> value;
        expInto(rotation, d, value);
        rotationMatrixInto(rotation, value, out);
    }
}

/** Writes through \a out the matrix by which a PoseGroup headed by \a rotation moves a vector by its step when the
 * rotation steps by \a d with plus(): the chart's left Jacobian, chartLeftJacobian(), and \f$ V(d) \f$ for a rotation
 * without a chart.
 */
template <typename R, typename D, typename Out>
void
chartLeftJacobianInto(R const & rotation, Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out)
{
    if constexpr (HasChartMembers<R>)
    {
        rotation.chartLeftJacobian(d, out);
    }
    else
    {
        integratedRotationInto(rotation, d, out);
    }
}

/** Writes through \a out the derivative of \f$ R(\mathrm{Exp}(\phi)) v \f$ in the rotation's step \f$ \phi \f$ at
 * zero: how a small step of the rotation \a rotation moves the vector \a v.
 */
template <typename R, typename V, typename Out>
void
actionJacobianInto(R const & rotation, Eigen::MatrixBase<V> const & v, Eigen::MatrixBase<Out> const & out)
{
    if constexpr (HasRotationMembers<R>)
    {
        rotation.actionJacobian(v, out);
    }
    else
    {
        using T = typename Out::Scalar;
        writable(out) << T(-v(1)) * radiansPerUnit<R>, T(v(0)) * radiansPerUnit<R>;
    }
}

/** The nodes of the 12-point Gauss-Legendre rule on [0, 1], by which PoseGroup integrates its right Jacobian. */
inline constexpr std::array<double, 12> unitGaussLegendreNodes{
    0.0092196828766404,
    0.04794137181476255,
    0.11504866290284765,
    0.20634102285669125,
    0.3160842505009099,
    0.43738329574426555,
    0.56261670425573445,
    0.6839157494990901,
    0.79365897714330875,
    0.88495133709715235,
    0.95205862818523745,
    0.9907803171233596
};

/** The weights of the nodes of unitGaussLegendreNodes. */
inline constexpr std::array<double, 12> unitGaussLegendreWeights{
    0.0235876681932559,
    0.0534696629976592,
    0.0800391642716731,
    0.10158371336153295,
    0.1167462682691774,
    0.1245735229067014,
    0.1245735229067014,
    0.1167462682691774,
    0.10158371336153295,
    0.0800391642716731,
    0.0534696629976592,
    0.0235876681932559
};

}  // namespace internal

/** \ingroup Spaces
 * \brief A group that can head a PoseGroup: a rotation, which turns vectors.
 *
 * UnitQuaternion is one, turning vectors of three coordinates, and so is a Periodic space of one coordinate, a
 * heading in any unit, turning vectors of the plane. A rotation written from scratch is a fixed-size LieGroup with
 *  - <tt>static constexpr int ActionDimension</tt>, the size \f$ n \f$ of the vectors it turns;
 *  - <tt>rotationMatrix(q, out)</tt>, the \f$ n \f$ by \f$ n \f$ matrix \f$ R(q) \f$ by which the value \a q turns
 *    a vector, a homomorphism: \f$ R(a \cdot b) = R(a) R(b) \f$;
 *  - <tt>integratedRotation(d, out)</tt>, \f$ V(d) = \int_0^1 R(\mathrm{Exp}(s d)) \, ds \f$, with its series near
 *    zero;
 *  - <tt>actionJacobian(v, out)</tt>, the \f$ n \f$ by \f$ k \f$ derivative of \f$ R(\mathrm{Exp}(\phi)) v \f$ in
 *    the rotation's step \f$ \phi \f$ of \f$ k \f$ coordinates, at zero,
 *
 * each const, in any scalar, writing through \a out as plus() does. With two more, its own
 * <tt>rightJacobian(d, out)</tt> and <tt>actionRightJacobian(d, v, out)</tt>, the \f$ n \f$ by \f$ k \f$ block
 * \f$ \int_0^1 G(s \, V(-s d) \, v) \, \mathrm{Ad}_{\mathrm{Exp}(-s d)} \, ds \f$ with \f$ G \f$ its
 * actionJacobian(), the PoseGroup it heads gives its right Jacobian in closed form, as a UnitQuaternion and a heading
 * do; without them, by a quadrature.
 */
template <typename R>
concept Rotation =
    LieGroup<R> && R::ValueDimensionStep == 0 && (internal::HasRotationMembers<R> || internal::IsPlanarHeading<R>);

namespace internal
{

/** What may follow a pose's rotation: a block, or, last, the frame of its differences. */
template <typename T>
concept PoseArgument = Space<T> || GroupFrame<T>;

/** The frame and the blocks of a PoseGroup's arguments after its rotation, \a Args: \c Frame, the last argument if it
 * is a frame and frames::Local otherwise, and \c Blocks, the others, as a std::tuple type.
 */
template <typename... Args>
struct PoseArguments
{
    /// no frame given
    using Frame = frames::Local;

    /// no blocks
    using Blocks = std::tuple<>;
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename A, typename... Rest>
struct PoseArguments<A, Rest...>
{
    static_assert(
        !GroupFrame<A> || sizeof...(Rest) == 0,
        "a pose's frame comes last, after its blocks: PoseGroup<Attitude, Position, frames::Parent>"
    );
    using Frame = std::conditional_t<GroupFrame<A>, A, typename PoseArguments<Rest...>::Frame>;
    using Blocks = std::conditional_t<
        GroupFrame<A>,
        std::tuple<>,
        decltype(std::tuple_cat(
            std::declval<std::tuple<A>>(),
            std::declval<typename PoseArguments<Rest...>::Blocks>()
        ))>;
};

/// \endcond

/** The Composite of the rotation \a R and the blocks of \a Members, a std::tuple type. */
template <typename R, typename Members>
struct CompositeOfMembers;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename R, typename... Members>
struct CompositeOfMembers<R, std::tuple<Members...>>
{
    using type = Composite<R, Members...>;  ///< the Composite
};

/// \endcond

/** The Composite that holds the blocks of a PoseGroup of the rotation \a R and the arguments \a Args. */
template <typename R, typename... Args>
using PoseCompositeOf = typename CompositeOfMembers<R, typename PoseArguments<Args...>::Blocks>::type;

}  // namespace internal

template <Rotation R, internal::PoseArgument... Members>
class PoseGroup;

namespace internal
{

/** Declared, never defined: matched by a pointer to a PoseGroup or a tag derived from one. */
template <typename R, typename... Members>
decltype(std::tuple_cat(std::declval<std::tuple<R>>(), std::declval<typename PoseArguments<Members...>::Blocks>())) *
extendedPoseBlocks(PoseGroup<R, Members...> const *);

/** The PoseGroup of the rotation \a R and the blocks \a Members with its differences in the frame \a Frame: with
 * frames::Parent last for the parent frame, and with no frame for the local one, as a user writes it.
 */
template <typename Frame, typename R, typename... Members>
using PoseGroupIn = std::conditional_t<
    std::is_same_v<Frame, frames::Parent>,
    PoseGroup<R, Members..., frames::Parent>,
    PoseGroup<R, Members...>>;

/** A PoseGroup, or a tag derived from one. */
template <typename T>
concept IsPoseGroup = requires(T const * t) { extendedPoseBlocks(t); };

/** Whether \a M is a child of a pose, among its members: a PoseGroup, or a Repeated of one. */
template <typename M>
inline constexpr bool isPoseChild = [] {
    if constexpr (IsPoseGroup<M>)
    {
        return true;
    }
    else if constexpr (IsRepeated<M>)
    {
        return IsPoseGroup<RepeatedBlock<M>>;
    }
    else
    {
        return false;
    }
}();

/** \returns one flag per member of a pose, the std::tuple type of \a Members, whether it is a child. */
template <typename... Members>
[[nodiscard]] consteval std::array<bool, sizeof...(Members)>
poseChildFlags(std::tuple<Members...> *)
{
    return {isPoseChild<Members>...};
}

/** \returns whether every member of a pose, the std::tuple type of \a Members, is a vector, a linear block of whole
 * vectors of \a N coordinates, or a child.
 */
template <int N, typename... Members>
[[nodiscard]] consteval bool
poseMembersFit(std::tuple<Members...> *)
{
    static_assert(
        ((isLinear<Members> || isPoseChild<Members>) && ...),
        "the blocks after a pose's rotation are its vectors, linear blocks, and its children, each a PoseGroup or a "
        "Repeated of one"
    );
    static_assert(
        ((isPoseChild<Members> || (Members::FixedValueDimension % N == 0 && Members::ValueDimensionStep % N == 0))
         && ...),
        "each vector of a pose holds whole vectors of the size the rotation turns"
    );
    return true;
}

/** The frame of the PoseGroup \a M, or of the PoseGroup that the Repeated \a M repeats, a child of a pose. */
template <typename M>
struct ChildFrameOf
{
    using type = typename FrameOf<M>::type;  ///< a PoseGroup's frame
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename M>
    requires IsRepeated<M>
struct ChildFrameOf<M>
{
    using type = typename FrameOf<RepeatedBlock<M>>::type;  ///< the repeated pose's frame
};

/// \endcond

/** \returns whether every child among the members of a pose, the std::tuple type of \a Members, has its
 * differences in the frame \a Frame.
 */
template <typename Frame, typename... Members>
[[nodiscard]] consteval bool
childrenInFrame(std::tuple<Members...> *)
{
    return ((!isPoseChild<Members> || std::is_same_v<typename ChildFrameOf<Members>::type, Frame>) && ...);
}

/** Whether the flags \a child, one per member of a pose, have every child after every vector. */
template <std::size_t Count>
[[nodiscard]] consteval bool
childrenFollowVectors(std::array<bool, Count> const & child)
{
    bool seen = false;
    for (bool const c : child)
    {
        if (seen && !c)
        {
            return false;
        }
        seen = seen || c;
    }
    return true;
}

}  // namespace internal

/** \ingroup Spaces
 * \brief A rotation followed by vectors that turn with it, as one Lie group: \f$ SE(3) \f$ with one vector,
 * \f$ SE_2(3) \f$ with two, and \f$ SE_k(3) \f$ with any number (docs/guide/groups.md).
 *
 * The blocks are the user's tags, as in a Composite, and a Repeated may be among the vectors, so that the group's
 * size is known only at run time:
 * \code
 * struct Attitude : UnitQuaternion<> {};
 * struct Velocity : Linear<3> {};
 * struct Position : Linear<3> {};
 * struct Foot : Linear<3> {};
 * struct Feet : Repeated<Foot> { using Repeated::Repeated; };
 * struct Body : PoseGroup<Attitude, Velocity, Position, Feet> { using PoseGroup::PoseGroup; };
 * \endcode
 * It holds the values of <tt>Composite<Attitude, Velocity, Position, Feet></tt>, in that order, and names them by
 * the same paths. It differs in its product, a rigid motion after another,
 * \f[ (R_a, v_a) \cdot (R_b, v_b) = (R_a R_b, \; v_a + R_a v_b), \f]
 * applied to every vector alike, and so in its \f$ \boxplus \f$ and \f$ \boxminus \f$: with \f$ V \f$ the rotation's
 * integratedRotation(), which for a UnitQuaternion is the left Jacobian of SO(3),
 * \f[ (R, v_i) \boxplus (\phi, \rho_i) = (R \, \mathrm{Exp}(\phi), \; v_i + R \, V(\phi) \, \rho_i). \f]
 * A vector's difference is then a step of that vector on the right side at the value: to first order
 * \f$ v_i + R \rho_i \f$. The extended Kalman filter on this space is the invariant extended Kalman filter of
 * \ref Barrau2017 "Barrau and Bonnabel (2017)", with the error they call left-invariant.
 *
 * The rotation \a R is a Rotation, and \a Members its vectors and then its children. Each vector is a linear block
 * that holds whole vectors of the size the rotation turns: <tt>Linear<3></tt> or a Repeated of it under a
 * UnitQuaternion, <tt>Linear<2></tt> under a heading. Each child is a PoseGroup, or a Repeated of one, whose values
 * are in this pose's frame: the transform from it to the child's own. The group of a pose with children is the
 * product of its nodes' groups, so a child's \f$ \boxplus \f$, adjoint, and Jacobians are its own, as a block of a
 * Composite's are, and the rotation turns the vectors alone:
 * \code
 * struct Shin : PoseGroup<Knee, Ankle> {};
 * struct Robot : PoseGroup<Attitude, Velocity, Position, Shin> {};
 * \endcode
 * The reset Jacobian is the group's right Jacobian, in closed form under a UnitQuaternion and a heading, and under a
 * rotation written from scratch that gives the members Rotation names for it; otherwise integrated by a 12-point
 * Gauss-Legendre rule over the adjoint.
 *
 * A pose steps by its rotation's chart (decisions.md [rotation-charts]): under a UnitQuaternion in another chart than
 * the rotation vector, \f$ \mathrm{Exp}(\phi) \f$ above becomes the chart's rotation \f$ R(\phi) \f$ and
 * \f$ V(\phi) \f$ the chart's left Jacobian \f$ J(\phi) \f$, the step \f$ (R(\phi), J(\phi) \, \rho_i) \f$ of
 * \ref Barfoot2021 "Barfoot, Forbes, and D'Eleuterio (2021)", and the reset Jacobian is that step's
 * (chartResetJacobian()). exp(), log(), and the adjoint stay the group's.
 *
 * Its differences are in its local frame, as above, unless its last argument is frames::Parent, which puts them in
 * its parent frame, the one its value is written in (Emrys::frames):
 * \f[ (R, v_i) \boxplus (\phi, \rho_i) = \mathrm{Exp}(\phi, \rho_i) \cdot (R, v_i)
 *     = (\mathrm{Exp}(\phi) \, R, \; \mathrm{Exp}(\phi) \, v_i + V(\phi) \, \rho_i), \f]
 * a step of each vector in the parent frame, to first order \f$ v_i + \rho_i + \phi \times v_i \f$ under a
 * UnitQuaternion, and its reset Jacobian is the left Jacobian, \f$ J_r(-d) \f$. The extended Kalman filter on it is
 * Barrau and Bonnabel's with the error they call right-invariant:
 * \code
 * struct Attitude : UnitQuaternion<frames::Parent> {};
 * struct Body : PoseGroup<Attitude, Velocity, Position, frames::Parent> {};
 * \endcode
 * A rotation whose product does not commute has its differences in the pose's frame, and so does each child; a
 * heading has one frame and heads a pose in either.
 */
template <Rotation R, internal::PoseArgument... Members>
class PoseGroup : public internal::PoseCompositeOf<R, Members...>
{
    /** The Composite that holds the blocks. */
    using Base = internal::PoseCompositeOf<R, Members...>;

    /** The blocks after the rotation, as a std::tuple type. */
    using MemberTuple = typename internal::PoseArguments<Members...>::Blocks;

    /** How many blocks follow the rotation. */
    static constexpr std::size_t MemberCount = std::tuple_size_v<MemberTuple>;

    /** Which members are children, in order. */
    static constexpr std::array<bool, MemberCount> Children =
        internal::poseChildFlags(static_cast<MemberTuple *>(nullptr));

    static constexpr int N = internal::ActionDimensionOf<R>::value;                       ///< the vectors' size
    static constexpr int Rv = R::FixedValueDimension;                                     ///< the rotation's values
    static constexpr int Rd = internal::DifferenceSpaceOf<R>::type::FixedValueDimension;  ///< and differences

    static_assert(internal::poseMembersFit<N>(static_cast<MemberTuple *>(nullptr)));
    static_assert(internal::childrenFollowVectors(Children), "a pose's children follow its vectors");

public:

    /** The frame of the differences, frames::Local or frames::Parent: the last argument if it is one. */
    using Frame = typename internal::PoseArguments<Members...>::Frame;

private:

    /** Whether the differences are in the parent frame. */
    static constexpr bool InParent = std::is_same_v<Frame, frames::Parent>;

    static_assert(
        internal::isAbelianGroup<R>() || std::is_same_v<typename internal::FrameOf<R>::type, Frame>,
        "a pose's rotation has its differences in the pose's frame: under PoseGroup<..., frames::Parent> the "
        "rotation is a UnitQuaternion<frames::Parent>, and under a pose in the local frame a UnitQuaternion<>"
    );
    static_assert(
        internal::childrenInFrame<Frame>(static_cast<MemberTuple *>(nullptr)),
        "a pose's children have their differences in the pose's frame"
    );


    /** A square matrix of the vectors' size, in \a T. */
    template <typename T>
    using Turn = Eigen::Matrix<T, N, N>;

public:

    using Base::Base;

    PoseGroup() = default;

    static constexpr int VectorDimension = N;               ///< the size of each vector
    static constexpr int RotationValueDimension = Rv;       ///< the rotation's values, which come first
    static constexpr int RotationDifferenceDimension = Rd;  ///< the rotation's differences, which come first

    /** Writes through \a out, a square matrix of the vectors' size, the matrix by which the value \a x turns its
     * vectors' right-side steps into left-side steps: the rotation matrix of its rotation.
     */
    template <typename X, typename Out>
    void
    turn(Eigen::MatrixBase<X> const & x, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        Eigen::Matrix<T, Rv, 1> const q = x.template head<Rv>().template cast<T>();
        internal::rotationMatrixInto(rotation(), q, out);
    }

    /** Writes through \a before and \a step, square matrices of the vectors' size, how plus() moves each vector
     * \f$ v_i \f$ of the value \a x by a step whose rotation's part is \a phi and whose vector's part is \f$ \rho_i
     * \f$: to \f$ \mathrm{before} \, v_i + \mathrm{step} \, \rho_i \f$. In the local frame \a before is the identity
     * and
     * \a step is \f$ R \, V(\phi) \f$ (vectorStep()); in the parent frame \a before is the rotation matrix of
     * \f$ \mathrm{Exp}(\phi) \f$ and \a step is \f$ V(\phi) \f$. Under a rotation with a chart, \f$ \mathrm{Exp} \f$
     * and
     * \f$ V \f$ are the chart's rotation and left Jacobian.
     */
    template <typename X, typename Phi, typename Before, typename Step>
    void
    vectorMove(
        Eigen::MatrixBase<X> const & x,
        Eigen::MatrixBase<Phi> const & phi,
        Eigen::MatrixBase<Before> const & before,
        Eigen::MatrixBase<Step> const & step
    ) const
    {
        using T = typename Step::Scalar;
        if constexpr (InParent)
        {
            Eigen::Matrix<T, Rd, 1> const rotationStep = phi.template head<Rd>().template cast<T>();
            internal::chartTurnInto(rotation(), rotationStep, before);
            internal::chartLeftJacobianInto(rotation(), rotationStep, step);
        }
        else
        {
            writable(before).setIdentity();
            vectorStep(x, phi, step);
        }
    }

    /** Writes through \a out, a square matrix of the vectors' size, \f$ R \, V(\phi) \f$: the matrix by which
     * plus() moves each vector of the value \a x by its part of a step in the local frame, for a step whose rotation's
     * part is \a phi.
     */
    template <typename X, typename Phi, typename Out>
    void
    vectorStep(
        Eigen::MatrixBase<X> const & x,
        Eigen::MatrixBase<Phi> const & phi,
        Eigen::MatrixBase<Out> const & out
    ) const
    {
        using T = typename Out::Scalar;
        Eigen::Matrix<T, Rv, 1> const q = x.template head<Rv>().template cast<T>();
        Eigen::Matrix<T, Rd, 1> const rotationStep = phi.template head<Rd>().template cast<T>();
        Turn<T> turn;
        Turn<T> integrated;
        internal::rotationMatrixInto(rotation(), q, turn);
        internal::chartLeftJacobianInto(rotation(), rotationStep, integrated);
        writable(out) = turn * integrated;
    }

    /** \returns the rotation's block */
    [[nodiscard]] R const &
    rotation() const
    {
        return this->template block<0>();
    }

    /** \returns the number of vectors, the repetitions of a Repeated block counted each, and not its children's */
    [[nodiscard]] Eigen::Index
    vectorCount() const
    {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return (Eigen::Index{0} + ... + (Children[I] ? 0 : this->template block<I + 1>().valueDimension())) / N;
        }(std::make_index_sequence<MemberCount>{});
    }

    /** Calls \a f(child, valueStart, differenceStart) for each child, with the offsets of its first value and
     * difference coordinates in the pose's.
     */
    template <typename F>
    void
    forEachChild(F && f) const
    {
        Eigen::Index value = Rv + vectorCount() * N;
        Eigen::Index difference = Rd + vectorCount() * N;
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (
                [&] {
                    if constexpr (Children[I])
                    {
                        auto const & child = this->template block<I + 1>();
                        f(child, value, difference);
                        value += Emrys::valueDimension(child);
                        difference += Emrys::differenceDimension(child);
                    }
                }(),
                ...
            );
        }(std::make_index_sequence<MemberCount>{});
    }

    /** \returns whether the pose has children among its members */
    [[nodiscard]] static constexpr bool
    hasChildren()
    {
        return [] {
            for (bool const child : Children)
            {
                if (child)
                {
                    return true;
                }
            }
            return false;
        }();
    }

    /** Writes \f$ x \boxplus d \f$ through \a out, column by column: \f$ x \cdot \mathrm{Exp}(d) \f$ in the local
     * frame and \f$ \mathrm{Exp}(d) \cdot x \f$ in the parent frame.
     */
    template <typename X, typename D, typename Out>
    void
    plus(Eigen::MatrixBase<X> const & x, Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        auto & o = writable(out);
        Eigen::Index const m = vectorCount();
        for (Eigen::Index j = 0; j < o.cols(); ++j)
        {
            Eigen::Matrix<T, Rv, 1> const q = x.col(j).template head<Rv>().template cast<T>();
            Eigen::Matrix<T, Rd, 1> const phi = d.col(j).template head<Rd>().template cast<T>();
            Eigen::Matrix<T, Rv, 1> moved;
            Turn<T> before;
            Turn<T> step;
            if constexpr (InParent)
            {
                // The rotation's step from its identity, computed once: it moves the rotation, Exp(phi) q, and turns
                // the vectors, where vectorMove() would compute it again.
                Eigen::Matrix<T, Rv, 1> origin;
                internal::identityInto(rotation(), origin);
                Eigen::Matrix<T, Rv, 1> turn;
                internal::plusInto(rotation(), origin, phi, turn);
                internal::composeInto(rotation(), turn, q, moved);
                internal::rotationMatrixInto(rotation(), turn, before);
                internal::chartLeftJacobianInto(rotation(), phi, step);
            }
            else
            {
                internal::plusInto(rotation(), q, phi, moved);
                vectorMove(q, phi, before, step);
            }
            o.col(j).template head<Rv>() = moved;
            for (Eigen::Index i = 0; i < m; ++i)
            {
                o.col(j).template segment<N>(Rv + i * N) =
                    before * x.col(j).template segment<N>(Rv + i * N).template cast<T>()
                    + step * d.col(j).template segment<N>(Rd + i * N).template cast<T>();
            }
        }
        forEachChild([&](auto const & child, Eigen::Index v, Eigen::Index dv) {
            Eigen::Index const n = Emrys::valueDimension(child);
            Eigen::Index const dn = Emrys::differenceDimension(child);
            internal::plusInto(child, x.middleRows(v, n), d.middleRows(dv, dn), o.middleRows(v, n));
        });
    }

    /** Writes \f$ a \boxminus b \f$ through \a out, column by column: \f$ \mathrm{Log}(b^{-1} \cdot a) \f$ in the
     * local frame and \f$ \mathrm{Log}(a \cdot b^{-1}) \f$ in the parent frame.
     */
    template <typename A, typename B, typename Out>
    void
    minus(Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<B> const & b, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        auto & o = writable(out);
        Eigen::Index const m = vectorCount();
        for (Eigen::Index j = 0; j < o.cols(); ++j)
        {
            Eigen::Matrix<T, Rv, 1> const qa = a.col(j).template head<Rv>().template cast<T>();
            Eigen::Matrix<T, Rv, 1> const qb = b.col(j).template head<Rv>().template cast<T>();
            Eigen::Matrix<T, Rd, 1> phi;
            internal::minusInto(rotation(), qa, qb, phi);
            o.col(j).template head<Rd>() = phi;
            Turn<T> turn;
            Turn<T> integrated;
            internal::chartLeftJacobianInto(rotation(), phi, integrated);
            if constexpr (InParent)
            {
                internal::chartTurnInto(rotation(), phi, turn);
                Turn<T> const back = integrated.inverse();
                for (Eigen::Index i = 0; i < m; ++i)
                {
                    o.col(j).template segment<N>(Rd + i * N) =
                        back
                        * (a.col(j).template segment<N>(Rv + i * N).template cast<T>()
                           - turn * b.col(j).template segment<N>(Rv + i * N).template cast<T>());
                }
            }
            else
            {
                internal::rotationMatrixInto(rotation(), qb, turn);
                Turn<T> const back = integrated.inverse() * turn.transpose();
                for (Eigen::Index i = 0; i < m; ++i)
                {
                    o.col(j).template segment<N>(Rd + i * N) =
                        back
                        * (a.col(j).template segment<N>(Rv + i * N).template cast<T>()
                           - b.col(j).template segment<N>(Rv + i * N).template cast<T>());
                }
            }
        }
        forEachChild([&](auto const & child, Eigen::Index v, Eigen::Index dv) {
            Eigen::Index const n = Emrys::valueDimension(child);
            Eigen::Index const dn = Emrys::differenceDimension(child);
            internal::minusInto(child, a.middleRows(v, n), b.middleRows(v, n), o.middleRows(dv, dn));
        });
    }

    /** Writes the product \f$ a \cdot b \f$ through \a out: the rotations' product, and each vector of \a b turned by
     * \a a's rotation and added to \a a's.
     */
    template <typename A, typename B, typename Out>
    void
    compose(Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<B> const & b, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        auto & o = writable(out);
        Eigen::Matrix<T, Rv, 1> const qa = a.template head<Rv>().template cast<T>();
        Eigen::Matrix<T, Rv, 1> const qb = b.template head<Rv>().template cast<T>();
        Eigen::Matrix<T, Rv, 1> q;
        internal::composeInto(rotation(), qa, qb, q);
        o.template head<Rv>() = q;
        Turn<T> turn;
        internal::rotationMatrixInto(rotation(), qa, turn);
        for (Eigen::Index i = 0; i < vectorCount(); ++i)
        {
            o.template segment<N>(Rv + i * N) = a.template segment<N>(Rv + i * N).template cast<T>()
                                              + turn * b.template segment<N>(Rv + i * N).template cast<T>();
        }
        forEachChild([&](auto const & child, Eigen::Index v, Eigen::Index) {
            Eigen::Index const n = Emrys::valueDimension(child);
            internal::composeInto(child, a.segment(v, n), b.segment(v, n), o.segment(v, n));
        });
    }

    /** Writes the inverse of \a a through \a out: the rotation's inverse, and each vector turned back and negated. */
    template <typename A, typename Out>
    void
    inverse(Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        auto & o = writable(out);
        Eigen::Matrix<T, Rv, 1> const qa = a.template head<Rv>().template cast<T>();
        Eigen::Matrix<T, Rv, 1> q;
        internal::inverseInto(rotation(), qa, q);
        o.template head<Rv>() = q;
        Turn<T> turn;
        internal::rotationMatrixInto(rotation(), qa, turn);
        for (Eigen::Index i = 0; i < vectorCount(); ++i)
        {
            o.template segment<N>(Rv + i * N) =
                -(turn.transpose() * a.template segment<N>(Rv + i * N).template cast<T>());
        }
        forEachChild([&](auto const & child, Eigen::Index v, Eigen::Index) {
            Eigen::Index const n = Emrys::valueDimension(child);
            internal::inverseInto(child, a.segment(v, n), o.segment(v, n));
        });
    }

    /** Writes the identity through \a out: the rotation's identity and zero vectors. */
    template <typename Out>
    void
    identity(Eigen::MatrixBase<Out> const & out) const
    {
        auto & o = writable(out);
        o.setZero();
        internal::identityInto(rotation(), o.template head<Rv>());
        forEachChild([&](auto const & child, Eigen::Index v, Eigen::Index) {
            internal::identityInto(child, o.segment(v, Emrys::valueDimension(child)));
        });
    }

    /** Writes \f$ \mathrm{Exp}(d) \f$ through \a out: the rotation's exponential, and each vector's step turned by
     * the rotation's integratedRotation().
     */
    template <typename D, typename Out>
    void
    exp(Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        auto & o = writable(out);
        Eigen::Matrix<T, Rd, 1> const phi = d.template head<Rd>().template cast<T>();
        Eigen::Matrix<T, Rv, 1> q;
        internal::expInto(rotation(), phi, q);
        o.template head<Rv>() = q;
        Turn<T> integrated;
        internal::integratedRotationInto(rotation(), phi, integrated);
        for (Eigen::Index i = 0; i < vectorCount(); ++i)
        {
            o.template segment<N>(Rv + i * N) = integrated * d.template segment<N>(Rd + i * N).template cast<T>();
        }
        forEachChild([&](auto const & child, Eigen::Index v, Eigen::Index dv) {
            internal::expInto(
                child,
                d.segment(dv, Emrys::differenceDimension(child)),
                o.segment(v, Emrys::valueDimension(child))
            );
        });
    }

    /** Writes \f$ \mathrm{Log}(a) \f$ through \a out, the inverse of exp(). */
    template <typename A, typename Out>
    void
    log(Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        auto & o = writable(out);
        Eigen::Matrix<T, Rv, 1> const q = a.template head<Rv>().template cast<T>();
        Eigen::Matrix<T, Rd, 1> phi;
        internal::logInto(rotation(), q, phi);
        o.template head<Rd>() = phi;
        Turn<T> integrated;
        internal::integratedRotationInto(rotation(), phi, integrated);
        Turn<T> const back = integrated.inverse();
        for (Eigen::Index i = 0; i < vectorCount(); ++i)
        {
            o.template segment<N>(Rd + i * N) = back * a.template segment<N>(Rv + i * N).template cast<T>();
        }
        forEachChild([&](auto const & child, Eigen::Index v, Eigen::Index dv) {
            internal::logInto(
                child,
                a.segment(v, Emrys::valueDimension(child)),
                o.segment(dv, Emrys::differenceDimension(child))
            );
        });
    }

    /** Writes the adjoint \f$ \mathrm{Ad}_a \f$ through \a out, a square matrix over the differences: the rotation's
     * adjoint in its own rows; the rotation matrix in each vector's; and below the rotation's columns, for the vector
     * \f$ v_i \f$, \f$ -G(v_i) \, \mathrm{Ad}_R \f$ with \f$ G \f$ the rotation's actionJacobian(), which for a
     * UnitQuaternion is \f$ [v_i]_\times R \f$.
     */
    template <typename A, typename Out>
    void
    adjoint(Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        auto & o = writable(out);
        o.setZero();
        Eigen::Matrix<T, Rv, 1> const q = a.template head<Rv>().template cast<T>();
        Eigen::Matrix<T, Rd, Rd> own;
        internal::adjointInto(rotation(), q, own);
        o.template topLeftCorner<Rd, Rd>() = own;
        Turn<T> turn;
        internal::rotationMatrixInto(rotation(), q, turn);
        for (Eigen::Index i = 0; i < vectorCount(); ++i)
        {
            Eigen::Matrix<T, N, 1> const v = a.template segment<N>(Rv + i * N).template cast<T>();
            Eigen::Matrix<T, N, Rd> action;
            internal::actionJacobianInto(rotation(), v, action);
            o.template block<N, Rd>(Rd + i * N, 0) = -(action * own);
            o.template block<N, N>(Rd + i * N, Rd + i * N) = turn;
        }
        forEachChild([&](auto const & child, Eigen::Index v, Eigen::Index dv) {
            Eigen::Index const dn = Emrys::differenceDimension(child);
            internal::adjointInto(child, a.segment(v, Emrys::valueDimension(child)), o.block(dv, dv, dn, dn));
        });
    }

    /** Writes the right Jacobian \f$ J_r(d) = \int_0^1 \mathrm{Ad}_{\mathrm{Exp}(-s d)} \, ds \f$ through \a out.
     * It is block lower triangular: the rotation's own right Jacobian in its rows; \f$ V(-\phi) \f$ in each vector's,
     * with \f$ \phi \f$ the rotation's step; and below the rotation's columns, for the vector's step \f$ \rho_i
     * \f$, \f$ \int_0^1 G(s \, V(-s\phi) \, \rho_i) \, \mathrm{Ad}_{\mathrm{Exp}(-s\phi)} \, ds \f$, with \f$ G
     * \f$ the rotation's action Jacobian. Under a UnitQuaternion that block is \ref Barfoot2017 "Barfoot (2017)"'s
     * \f$ Q(-\rho_i, -\phi) \f$, and under a heading of angle \f$ a \f$ it is \f$ k J M \rho_i \f$, with
     * \f$ k \f$ the radians per unit, \f$ J \f$ the quarter turn, and \f$ M \f$ the matrix of
     * \f$ (1 - \cos a) / a^2 \f$ on its diagonal and \f$ \pm (a - \sin a) / a^2 \f$ off it, by series below a
     * small angle. A rotation written from scratch without the members Rotation names for it has it by a 12-point
     * Gauss-Legendre rule, exact to rounding for steps of a turn or less.
     */
    template <typename D, typename Out>
    void
    rightJacobian(Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out) const
    {
        if constexpr (internal::IsPlanarHeading<R> || internal::HasClosedRightJacobian<R>)
        {
            closedRightJacobian(d, out);
        }
        else
        {
            integratedRightJacobian(d, out);
        }
    }

    /** Writes rightJacobian() of \a d through \a out in closed form, under a rotation that has one. */
    template <typename D, typename Out>
    void
    closedRightJacobian(Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        auto & o = writable(out);
        o.setZero();
        Eigen::Matrix<T, Rd, 1> const phi = d.template head<Rd>().template cast<T>();
        Eigen::Matrix<T, Rd, 1> const back = -phi;
        Turn<T> reversed;
        internal::integratedRotationInto(rotation(), back, reversed);
        if constexpr (internal::IsPlanarHeading<R>)
        {
            o(0, 0) = T(1);
            T const k = T(internal::radiansPerUnit<R>);
            T const angle = k * phi(0);
            T const angle2 = angle * angle;
            T diagonal = T(0.5) - angle2 / T(24);
            T off = angle / T(6) - angle * angle2 / T(120);
            if (angle2 >= T(1e-8))
            {
                diagonal = (T(1) - Eigen::numext::cos(angle)) / angle2;
                off = (angle - Eigen::numext::sin(angle)) / angle2;
            }
            Turn<T> m;
            m << diagonal, off, -off, diagonal;
            Turn<T> quarter;
            quarter << T(0), T(-1), T(1), T(0);
            Turn<T> const block = k * quarter * m;
            for (Eigen::Index i = 0; i < vectorCount(); ++i)
            {
                Eigen::Matrix<T, N, 1> const rho = d.template segment<N>(Rd + i * N).template cast<T>();
                o.template block<N, 1>(Rd + i * N, 0) = block * rho;
                o.template block<N, N>(Rd + i * N, Rd + i * N) = reversed;
            }
        }
        else
        {
            Eigen::Matrix<T, Rd, Rd> own;
            rotation().rightJacobian(phi, own);
            o.template topLeftCorner<Rd, Rd>() = own;
            for (Eigen::Index i = 0; i < vectorCount(); ++i)
            {
                Eigen::Matrix<T, N, 1> const rho = d.template segment<N>(Rd + i * N).template cast<T>();
                Eigen::Matrix<T, N, Rd> below;
                rotation().actionRightJacobian(phi, rho, below);
                o.template block<N, Rd>(Rd + i * N, 0) = below;
                o.template block<N, N>(Rd + i * N, Rd + i * N) = reversed;
            }
        }
        forEachChild([&](auto const & child, Eigen::Index, Eigen::Index dv) {
            Eigen::Index const dn = Emrys::differenceDimension(child);
            internal::rightJacobianInto(child, d.segment(dv, dn), o.block(dv, dv, dn, dn));
        });
    }

    /** Writes rightJacobian() of \a d through \a out by a 12-point Gauss-Legendre rule over the adjoint, which is
     * exact to rounding for steps of a turn or less: what a rotation without a closed form gives it by.
     */
    template <typename D, typename Out>
    void
    integratedRightJacobian(Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        using Value =
            Eigen::Matrix<T, valueDimensionAtCompileTime<Base>, 1, 0, maxValueDimensionAtCompileTime<Base>, 1>;
        using Difference = Eigen::Matrix<
            T,
            valueDimensionAtCompileTime<DifferenceSpace<Base>>,
            1,
            0,
            maxValueDimensionAtCompileTime<DifferenceSpace<Base>>,
            1>;
        using Matrix = internal::MatrixOf<
            T,
            valueDimensionAtCompileTime<DifferenceSpace<Base>>,
            valueDimensionAtCompileTime<DifferenceSpace<Base>>,
            maxValueDimensionAtCompileTime<DifferenceSpace<Base>>,
            maxValueDimensionAtCompileTime<DifferenceSpace<Base>>>;
        auto & o = writable(out);
        Eigen::Index const n = d.size();
        o.setZero();
        auto value = internal::uninitialized<Value>();
        value.resize(this->valueDimension());
        auto scaled = internal::uninitialized<Difference>();
        scaled.resize(n);
        auto term = internal::uninitialized<Matrix>();
        term.resize(n, n);
        for (std::size_t k = 0; k < internal::unitGaussLegendreNodes.size(); ++k)
        {
            scaled = -internal::unitGaussLegendreNodes[k] * d.template cast<T>();
            exp(scaled, value);
            adjoint(value, term);
            o += internal::unitGaussLegendreWeights[k] * term;
        }
    }

    /** Writes the reset Jacobian at the step \a d through \a out, whatever the value (decisions.md
     * [covariance-reset]), each child's block its own, since a child is in the pose's frame. Under a rotation with a
     * chart, as a UnitQuaternion has, it is chartResetJacobian(); otherwise rightJacobian() of \a d in the local
     * frame, and of \f$ -d \f$, the left Jacobian, in the parent frame.
     */
    template <typename X, typename D, typename Out>
    void
    resetJacobian(
        Eigen::MatrixBase<X> const & x,
        Eigen::MatrixBase<D> const & d,
        Eigen::MatrixBase<Out> const & out
    ) const
    {
        if constexpr (internal::HasChartMembers<R>)
        {
            chartResetJacobian(x, d, out);
        }
        else if constexpr (InParent)
        {
            rightJacobian((-d).eval(), out);
        }
        else
        {
            rightJacobian(d, out);
        }
    }

    /** Writes through \a out the reset Jacobian at the step \a d under a rotation with a chart: the right Jacobian of
     * the pose's step \f$ (R(\phi), J(\phi) \rho_i) \f$ of \ref Barfoot2021 "Barfoot, Forbes, and D'Eleuterio
     * (2021)" (eqs. 34 and 39) at \a d in the local frame and at \f$ -d \f$ in the parent frame, with \f$ J \f$ the
     * chart's left Jacobian. It is block lower triangular: the rotation's chartRightJacobian() in its rows and in each
     * vector's, since \f$ R(\phi)^T J(\phi) \f$ is the chart's right Jacobian, and below the rotation's columns
     * the rotation's chartActionRightJacobian() of the vector's step. In the default chart it is rightJacobian().
     */
    template <typename X, typename D, typename Out>
    void
    chartResetJacobian(
        Eigen::MatrixBase<X> const & x,
        Eigen::MatrixBase<D> const & d,
        Eigen::MatrixBase<Out> const & out
    ) const
    {
        using T = typename Out::Scalar;
        T const sign = InParent ? T(-1) : T(1);
        auto & o = writable(out);
        o.setZero();
        Eigen::Matrix<T, Rd, 1> const phi = sign * d.template head<Rd>().template cast<T>();
        Eigen::Matrix<T, Rd, Rd> own;
        rotation().chartRightJacobian(phi, own);
        o.template topLeftCorner<Rd, Rd>() = own;
        for (Eigen::Index i = 0; i < vectorCount(); ++i)
        {
            Eigen::Matrix<T, N, 1> const rho = sign * d.template segment<N>(Rd + i * N).template cast<T>();
            Eigen::Matrix<T, N, Rd> below;
            rotation().chartActionRightJacobian(phi, rho, below);
            o.template block<N, Rd>(Rd + i * N, 0) = below;
            o.template block<N, N>(Rd + i * N, Rd + i * N) = own;
        }
        forEachChild([&](auto const & child, Eigen::Index v, Eigen::Index dv) {
            Eigen::Index const dn = Emrys::differenceDimension(child);
            internal::groupResetJacobianInto(
                child,
                x.middleRows(v, Emrys::valueDimension(child)),
                d.segment(dv, dn),
                o.block(dv, dv, dn, dn)
            );
        });
    }

    /** Equal when every stored parameter and size is. */
    friend bool
    operator==(PoseGroup const &, PoseGroup const &) = default;
};

namespace internal
{

/// \cond INTERNAL_SPECIALIZATIONS
template <typename R, typename... Members>
inline constexpr bool IsUntagged<PoseGroup<R, Members...>>{true};
/// \endcond

template <typename S>
consteval bool
containsPose();

/** Whether any of the blocks in the tuple type \a Blocks contains a PoseGroup. */
template <typename Blocks>
struct AnyContainsPose;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Blocks>
struct AnyContainsPose<std::tuple<Blocks...>> : std::bool_constant<(containsPose<Blocks>() || ...)>
{};

/// \endcond

/** \returns whether the space \a S is a PoseGroup or has one among its blocks, at any depth */
template <typename S>
consteval bool
containsPose()
{
    if constexpr (IsPoseGroup<S>)
    {
        return true;
    }
    else if constexpr (IsComposite<S>)
    {
        return AnyContainsPose<CompositeBlocks<S>>::value;
    }
    else if constexpr (IsRepeated<S>)
    {
        return containsPose<RepeatedBlock<S>>();
    }
    else
    {
        return false;
    }
}

/** \returns whether the space \a S is a PoseGroup whose differences are in its parent frame or has one among its
 * blocks, at any depth (a pose's children are in its frame)
 */
template <typename S>
consteval bool
containsParentPose()
{
    if constexpr (IsPoseGroup<S>)
    {
        return isParentFrame<S>;
    }
    else if constexpr (IsComposite<S>)
    {
        return []<typename... Blocks>(std::tuple<Blocks...> *) {
            return (containsParentPose<Blocks>() || ...);
        }(static_cast<CompositeBlocks<S> *>(nullptr));
    }
    else if constexpr (IsRepeated<S>)
    {
        return containsParentPose<RepeatedBlock<S>>();
    }
    else
    {
        return false;
    }
}

/** Calls \a f(pose, valueOffset, differenceOffset) for each PoseGroup of \a space, in order, with the offsets
 * of its first value and difference coordinates: \a space itself, each one among the blocks of a Composite, each
 * repetition's of a Repeated block, and each pose's children after the pose.
 */
template <typename S, typename F>
void
forEachPose(S const & space, F && f, Eigen::Index valueOffset = 0, Eigen::Index differenceOffset = 0)
{
    if constexpr (IsPoseGroup<S>)
    {
        f(space, valueOffset, differenceOffset);
        space.forEachChild([&](auto const & child, Eigen::Index value, Eigen::Index difference) {
            forEachPose(child, f, valueOffset + value, differenceOffset + difference);
        });
    }
    else if constexpr (!containsPose<S>())
    {}
    else if constexpr (IsComposite<S>)
    {
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ((forEachPose(space.template block<I>(), f, valueOffset, differenceOffset),
              valueOffset += valueDimension(space.template block<I>()),
              differenceOffset += differenceDimension(space.template block<I>())),
             ...);
        }(std::make_index_sequence<std::tuple_size_v<CompositeBlocks<S>>>{});
    }
    else
    {
        auto const & block = space.block();
        Eigen::Index const values = valueDimension(block);
        Eigen::Index const differences = differenceDimension(block);
        for (Eigen::Index k = 0; k < space.count(); ++k)
        {
            forEachPose(block, f, valueOffset + k * values, differenceOffset + k * differences);
        }
    }
}

/** The rotation and the members of the PoseGroup \a P, or of a tag derived from one, as a std::tuple type. */
template <typename P>
using PoseTupleOf = std::remove_pointer_t<decltype(extendedPoseBlocks(static_cast<P const *>(nullptr)))>;

/** The members of the PoseGroup \a P after its rotation that are vectors, or with \a Children those that are
 * children, as a std::tuple type.
 */
template <typename P, bool Children>
struct PoseMembersOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename P, bool Children>
    requires IsPoseGroup<P>
struct PoseMembersOf<P, Children>
{
    using type = decltype([]<typename R, typename... Members>(std::tuple<R, Members...> *) {
        return std::tuple_cat(
            std::conditional_t<isPoseChild<Members> == Children, std::tuple<Members>, std::tuple<>>{}...
        );
    }(static_cast<PoseTupleOf<P> *>(nullptr)));
};

/// \endcond

/** The inputs a Join stands for: \a P itself, or the inputs of a Join or a tag derived from one. */
template <typename P>
struct JoinInputsOf
{
    using type = std::tuple<P>;  ///< a pose that is not a Join stands for itself
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename P>
    requires requires { typename P::JoinInputs; }
struct JoinInputsOf<P>
{
    using type = typename P::JoinInputs;
};

/// \endcond

/** How many of \a Types are \a T. */
template <typename T, typename... Types>
inline constexpr int typeCount = (0 + ... + int{std::is_same_v<T, Types>});

/** The PoseGroup that a Join of \a Inputs, a std::tuple of poses that are not Joins, flattens to: their rotation,
 * then every input's vectors in order, then every input's children.
 */
template <typename Inputs>
struct JoinedPose;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename First, typename... Rest>
struct JoinedPose<std::tuple<First, Rest...>>
{
    static_assert((IsPoseGroup<First> && ... && IsPoseGroup<Rest>), "a Join's inputs are PoseGroups, or Joins of them");
    using R = std::tuple_element_t<0, PoseTupleOf<First>>;  ///< the rotation the inputs share
    static_assert(
        (std::is_same_v<R, std::tuple_element_t<0, PoseTupleOf<Rest>>> && ...),
        "a Join's inputs share one rotation, the same tag in each: Join<P1, P2> is the pose of poses that share a "
        "rotation (docs/guide/groups.md, §3)"
    );
    using Vectors = decltype(std::tuple_cat(
        std::declval<typename PoseMembersOf<First, false>::type>(),
        std::declval<typename PoseMembersOf<Rest, false>::type>()...
    ));  ///< every input's vectors, in order
    using Children = decltype(std::tuple_cat(
        std::declval<typename PoseMembersOf<First, true>::type>(),
        std::declval<typename PoseMembersOf<Rest, true>::type>()...
    ));                                           ///< every input's children, in order
    using Frame = typename FrameOf<First>::type;  ///< the frame the inputs share
    static_assert(
        (std::is_same_v<Frame, typename FrameOf<Rest>::type> && ...),
        "a Join's inputs have their differences in one frame (frames::Local, frames::Parent)"
    );
    using type = decltype([]<typename... V, typename... C>(std::tuple<V...> *, std::tuple<C...> *) {
        static_assert(
            ((typeCount<V, V..., C...> == 1) && ...) && ((typeCount<C, V..., C...> == 1) && ...),
            "a Join's inputs have no vector or child in common: each block of the joined pose is one input's"
        );
        return static_cast<PoseGroupIn<Frame, R, V..., C...> *>(nullptr);
    }(static_cast<Vectors *>(nullptr), static_cast<Children *>(nullptr)));
};

/// \endcond

/** The inputs of a Join of \a Poses, each Join among them replaced by its own inputs. */
template <typename... Poses>
using FlatJoinInputs = decltype(std::tuple_cat(std::declval<typename JoinInputsOf<Poses>::type>()...));

/** The PoseGroup that a Join of \a Poses derives from. */
template <typename... Poses>
using JoinBaseOf = std::remove_pointer_t<typename JoinedPose<FlatJoinInputs<Poses...>>::type>;

}  // namespace internal

/** \ingroup Spaces
 * \brief The pose of poses that share a rotation, the fiber product \f$ P_1 \times_{SO(3)} P_2 \f$
 * (docs/guide/groups.md, §3): one PoseGroup of their rotation, then every input's vectors in order, then every
 * input's children.
 *
 * \code
 * struct Body : PoseGroup<Attitude, Velocity, Position> {};
 * struct Legs : PoseGroup<Attitude, LeftFoot, RightFoot> {};
 * struct Robot : Join<Body, Legs> {};  // the group of PoseGroup<Attitude, Velocity, Position, LeftFoot, RightFoot>
 * \endcode
 * Every input's rotation is the same tag, and the inputs' other blocks are distinct; a Join of Joins flattens. Each
 * is a compile error otherwise. Its blocks are named by their own tags, unique in the Join, so <tt>path<LeftFoot></tt>
 * names a foot; an input's values are not contiguous in the Join's, so the input's tag names it only to
 * <tt>marginal<Legs>()</tt>, a Gaussian over \a Legs, and to join(), which puts Gaussians over the inputs together.
 */
template <typename... Poses>
class Join : public internal::JoinBaseOf<Poses...>
{
    /** The flattened pose. */
    using Base = internal::JoinBaseOf<Poses...>;

public:

    using JoinInputs = internal::FlatJoinInputs<Poses...>;  ///< the inputs, each Join among them flattened

    using Base::Base;

    Join() = default;
};

namespace internal
{

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Poses>
inline constexpr bool IsUntagged<Join<Poses...>>{true};
/// \endcond

/** Where the block that a path names sits in a pose. */
enum class PosePart
{
    none,      ///< in no pose, or a pose whole
    rotation,  ///< the rotation of a pose, whose differences are its own
    vectors    ///< among the vectors of a pose, whose differences are steps on the pose's right side
};

/** The pose that the block a path names is a part of: \a Unit is the path of the pose from the space the path was
 * looked up in, WholeSpace if the pose is that space, and void if the block is a part of no pose.
 */
template <typename Unit, PosePart Part>
struct PoseLocation
{
    using UnitPath = Unit;                  ///< the pose's path, WholeSpace, or void
    static constexpr PosePart part = Part;  ///< which part of the pose the block is
};

/** \returns the position among \a Blocks of the first block that holds \a Tag, or their count */
template <typename Tag, typename... Blocks>
consteval std::size_t
blockHolding(std::tuple<Blocks...> *)
{
    constexpr auto counts = std::array<int, sizeof...(Blocks)>{countTag<Tag, Blocks>()...};
    for (std::size_t i = 0; i < counts.size(); ++i)
    {
        if (counts[i] > 0)
        {
            return i;
        }
    }
    return sizeof...(Blocks);
}

/** The path of the tags in the tuple type \a Chain, or WholeSpace if it has none. */
template <typename Chain>
struct PathOfChain;

/// \cond INTERNAL_SPECIALIZATIONS
template <>
struct PathOfChain<std::tuple<>>
{
    using type = WholeSpace;
};

template <typename First, typename... Rest>
struct PathOfChain<std::tuple<First, Rest...>>
{
    using type = TagPath<First, Rest...>;
};

template <typename Chain, typename Added>
struct ChainWith;

template <typename... Chain, typename Added>
struct ChainWith<std::tuple<Chain...>, Added>
{
    using type = std::tuple<Chain..., Added>;
};

/// \endcond

/** \returns a PoseLocation saying which pose of the space \a S, if any, the block named by the tags \a Tag,
 * \a Rest is a part of, with \a Chain the tagged blocks entered on the way down to \a S. A pose named whole is a part
 * of none, and so is a path that runs on through a Repeated block.
 */
template <typename Chain, typename S, typename Tag, typename... Rest>
consteval auto
locatePose()
{
    if constexpr (std::is_same_v<S, Tag>)
    {
        if constexpr (sizeof...(Rest) == 0 || IsRepeated<Tag>)
        {
            return PoseLocation<void, PosePart::none>{};
        }
        else
        {
            return locatePose<Chain, S, Rest...>();
        }
    }
    else if constexpr (IsComposite<S>)
    {
        using Blocks = CompositeBlocks<S>;
        constexpr std::size_t i = blockHolding<Tag>(static_cast<Blocks *>(nullptr));
        if constexpr (i == std::tuple_size_v<Blocks>)
        {
            return PoseLocation<void, PosePart::none>{};
        }
        else if constexpr (IsPoseGroup<S> && !isPoseChild<std::tuple_element_t<i, Blocks>>)
        {
            return PoseLocation<typename PathOfChain<Chain>::type, i == 0 ? PosePart::rotation : PosePart::vectors>{};
        }
        else if constexpr (IsPoseGroup<S>)
        {
            // A child is a pose of its own: the block is located in it, and the child named whole is a part of none.
            using Child = std::tuple_element_t<i, Blocks>;
            return locatePose<typename ChainWith<Chain, Child>::type, Child, Tag, Rest...>();
        }
        else
        {
            using Block = std::tuple_element_t<i, Blocks>;
            if constexpr (IsUntagged<Block>)
            {
                static_assert(
                    !IsPoseGroup<Block>,
                    "a model that reads or writes a part of a PoseGroup finds the pose by its tag: derive one, "
                    "such "
                    "as struct Body : PoseGroup<Attitude, Position> {}"
                );
                return locatePose<Chain, Block, Tag, Rest...>();
            }
            else
            {
                return locatePose<typename ChainWith<Chain, Block>::type, Block, Tag, Rest...>();
            }
        }
    }
    else
    {
        return PoseLocation<void, PosePart::none>{};
    }
}

/** The PoseLocation of the block that the path \a P, a tag or a TagPath, names in the space \a S. */
template <typename S, typename P>
struct PoseLocationOf
{
    using type = PoseLocation<void, PosePart::none>;  ///< a space without a pose has no part of one
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename S, typename P>
    requires(containsPose<S>() && !std::is_same_v<P, WholeSpace> && !isTagPath<P>)
struct PoseLocationOf<S, P>
{
    using type = decltype(locatePose<std::tuple<>, S, P>());
};

template <typename S, typename... Tags>
    requires(containsPose<S>())
struct PoseLocationOf<S, TagPath<Tags...>>
{
    using type = decltype(locatePose<std::tuple<>, S, Tags...>());
};

/// \endcond

/** Which part of a pose the block that the path \a P names in the space \a S is. */
template <typename S, typename P>
inline constexpr PosePart posePartOf = PoseLocationOf<S, P>::type::part;

/** Multiplies a matrix on the right by \f$ C \f$, or by \f$ C^{-1} \f$ when \a Inverse, where \f$ C \f$ is the
 * derivative of the coordinates of some vectors of \a pose, as they are stored, and of its rotation, in its
 * differences, at the value whose rotation is \a q and whose vectors read are \a v, whole vectors one after another:
 * from columns over the blocks' own differences to columns over the pose's, or back. The matrix is given as its
 * columns over the rotation's differences, \a rotationColumns, and over the vectors', \a vectorColumns, as many as
 * \a v. In the local frame \f$ C \f$ turns each vector's columns by the rotation matrix \f$ \hat{R} \f$ and leaves the
 * rotation's; in the parent frame it leaves each vector's, and adds to the rotation's the vector's times the rotation's
 * actionJacobian() at the vector, since a step of the rotation turns the vectors as well (Emrys::frames).
 */
template <bool Inverse = false, typename Pose, typename Q, typename V, typename RotationColumns, typename VectorColumns>
void
turnColumns(
    Pose const & pose,
    Eigen::MatrixBase<Q> const & q,
    Eigen::MatrixBase<V> const & v,
    [[maybe_unused]] RotationColumns && rotationColumns,
    VectorColumns && vectorColumns
)
{
    using T = typename std::remove_cvref_t<VectorColumns>::Scalar;
    constexpr int N = Pose::VectorDimension;
    constexpr int Rd = Pose::RotationDifferenceDimension;
    EMRYS_FILTER_ASSERT(vectorColumns.cols() % N == 0 && "the columns are whole vectors of the pose");
    EMRYS_FILTER_ASSERT(vectorColumns.cols() == v.size() && "one column per coordinate of the vectors read");
    if constexpr (std::is_same_v<typename Pose::Frame, frames::Parent>)
    {
        for (Eigen::Index c = 0; c < vectorColumns.cols(); c += N)
        {
            Eigen::Matrix<T, N, Rd> action;
            actionJacobianInto(pose.rotation(), v.template segment<N>(c).template cast<T>().eval(), action);
            if constexpr (Inverse)
            {
                rotationColumns -= vectorColumns.template middleCols<N>(c) * action;
            }
            else
            {
                rotationColumns += vectorColumns.template middleCols<N>(c) * action;
            }
        }
    }
    else
    {
        Eigen::Matrix<T, N, N> turn;
        pose.turn(q, turn);
        if constexpr (Inverse)
        {
            turn.transposeInPlace();
        }
        for (Eigen::Index c = 0; c < vectorColumns.cols(); c += N)
        {
            vectorColumns.template middleCols<N>(c) = (vectorColumns.template middleCols<N>(c) * turn).eval();
        }
    }
}

/** Multiplies a matrix on the left by \f$ C \f$, or by \f$ C^{-1} \f$ when \a Inverse, with \f$ C \f$ as turnColumns()
 * says: from rows over the pose's differences to rows over the blocks' own, or back. The matrix is given as its rows
 * over the rotation's differences, \a rotationRows, and over the vectors', \a vectorRows, as many as \a v. In the
 * local frame each vector's rows are turned by \f$ \hat{R} \f$; in the parent frame each gains the rotation's
 * actionJacobian() at the vector times the rotation's rows.
 */
template <bool Inverse = false, typename Pose, typename Q, typename V, typename RotationRows, typename VectorRows>
void
turnRows(
    Pose const & pose,
    Eigen::MatrixBase<Q> const & q,
    Eigen::MatrixBase<V> const & v,
    [[maybe_unused]] RotationRows const & rotationRows,
    VectorRows && vectorRows
)
{
    using T = typename std::remove_cvref_t<VectorRows>::Scalar;
    constexpr int N = Pose::VectorDimension;
    constexpr int Rd = Pose::RotationDifferenceDimension;
    EMRYS_FILTER_ASSERT(vectorRows.rows() % N == 0 && "the rows are whole vectors of the pose");
    EMRYS_FILTER_ASSERT(vectorRows.rows() == v.size() && "one row per coordinate of the vectors read");
    if constexpr (std::is_same_v<typename Pose::Frame, frames::Parent>)
    {
        for (Eigen::Index r = 0; r < vectorRows.rows(); r += N)
        {
            Eigen::Matrix<T, N, Rd> action;
            actionJacobianInto(pose.rotation(), v.template segment<N>(r).template cast<T>().eval(), action);
            if constexpr (Inverse)
            {
                vectorRows.template middleRows<N>(r) -= action * rotationRows;
            }
            else
            {
                vectorRows.template middleRows<N>(r) += action * rotationRows;
            }
        }
    }
    else
    {
        Eigen::Matrix<T, N, N> turn;
        pose.turn(q, turn);
        if constexpr (Inverse)
        {
            turn.transposeInPlace();
        }
        for (Eigen::Index r = 0; r < vectorRows.rows(); r += N)
        {
            vectorRows.template middleRows<N>(r) = (turn * vectorRows.template middleRows<N>(r)).eval();
        }
    }
}

}  // namespace internal

}  // namespace Emrys
