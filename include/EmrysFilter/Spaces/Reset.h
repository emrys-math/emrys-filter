#pragma once

/** \file
 * The covariance reset (decisions.md [covariance-reset]): hasIdentityReset<>, resetJacobian(), and
 * resetCovariance(), which carry a covariance from the tangent space at a value to the one at that
 * value moved by a step, block by block, and compile to nothing on a space whose every block moves
 * its differences unchanged; and the carries, carries::reset(), carries::local(), and carries::parent(), the
 * policy by which a measurement's update chooses what carries its covariance, with carryCovariance()
 * (docs/guide/groups.md, a prototype). The Kalman update and the %Gaussian conditional call it (Condition.h,
 * Indexing.h), and so does the smoother (GaussianHistory.h); the information forms of the %Gaussian move
 * their reference through the inverse Jacobians (internal::resetInfoAt(), [gaussian-forms]). Read
 * UnitQuaternion.h next, for a space that supplies its reset in closed form.
 */

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include <Eigen/LU>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

namespace internal
{

/** Whether \a S writes its reset Jacobian in closed form: a resetJacobian(x, d, out) the library
 * can call on Eigen blocks.
 */
template <typename S>
concept HasResetJacobian = requires(S const & space, Eigen::MatrixXd & block) {
    space.resetJacobian(block.col(0), block.col(0), block.middleRows(0, 0));
};

/** Whether \a S declares its reset Jacobian the identity, with
 * <tt>static constexpr bool identityReset = true;</tt>.
 */
template <typename S>
concept DeclaresIdentityReset = requires { requires bool(S::identityReset); };

template <typename S>
consteval bool
identityResetOf();

/** Whether every one of the blocks in the tuple type \a Blocks has an identity reset. */
template <typename Blocks>
struct AllIdentityReset;

/** Whether every one of \a Blocks has an identity reset. */
template <typename... Blocks>
struct AllIdentityReset<std::tuple<Blocks...>> : std::bool_constant<(identityResetOf<Blocks>() && ...)>
{};

/** \returns whether the reset Jacobian of \a S is the identity: declared so; otherwise not where
 * \a S writes one; for a Composite or Repeated, whether every block's is; and otherwise whether
 * \a S has no plus() of its own.
 */
template <typename S>
consteval bool
identityResetOf()
{
    if constexpr (DeclaresIdentityReset<S>)
    {
        return true;
    }
    else if constexpr (HasResetJacobian<S>)
    {
        return false;
    }
    else if constexpr (HasGroupMembers<S>)
    {
        return isAbelianGroup<S>();
    }
    else if constexpr (IsComposite<S>)
    {
        return AllIdentityReset<CompositeBlocks<S>>::value;
    }
    else if constexpr (IsRepeated<S>)
    {
        return identityResetOf<RepeatedBlock<S>>();
    }
    else
    {
        return !HasPlus<S>;
    }
}

}  // namespace internal

/** \ingroup Spaces
 * Whether the reset Jacobian of \a S is the identity, so that a covariance needs no change when its
 * mean moves (decisions.md [covariance-reset]). True for a space with no plus() of its own, such as Linear and
 * Periodic; for one that declares
 * <tt>static constexpr bool identityReset = true;</tt>; and for a Composite or Repeated whose blocks
 * all have it. Where it holds, resetCovariance() does nothing at all.
 */
template <typename S>
inline constexpr bool hasIdentityReset = internal::identityResetOf<S>();

namespace carries
{

struct Reset;
struct Local;
struct Parent;

}  // namespace carries

namespace internal
{

/** Writes through \a out the reset Jacobian of \a block, a block without an identity reset, at the
 * value \a x and the step \a d, with \a moved its \f$ x \boxplus d \f$: the block's own
 * resetJacobian(), or else the derivative of \f$ (x \boxplus (d + \epsilon)) \boxminus \f$ \a moved
 * in \f$ \epsilon \f$ at zero, by forward-mode automatic differentiation of the block's plus() and
 * minus(), with a derivative vector of the block's difference dimension.
 */
template <typename Block, typename X, typename D, typename Moved, typename Out>
void
blockResetJacobian(
    Block const & block,
    Eigen::MatrixBase<X> const & x,
    Eigen::MatrixBase<D> const & d,
    [[maybe_unused]] Eigen::MatrixBase<Moved> const & moved,
    Eigen::MatrixBase<Out> const & out
)
{
    if constexpr (HasResetJacobian<Block>)
    {
        block.resetJacobian(x, d, out);
    }
    else if constexpr (HasGroupMembers<Block>)
    {
        // A group's reset is its right Jacobian at the step, whatever the value.
        block.rightJacobian(d, out);
    }
    else
    {
        using Scalar = typename Out::Scalar;
        constexpr int K = valueDimensionAtCompileTime<DifferenceSpace<Block>>;
        constexpr int KMax = maxValueDimensionAtCompileTime<DifferenceSpace<Block>>;
        constexpr int V = valueDimensionAtCompileTime<Block>;
        constexpr int VMax = maxValueDimensionAtCompileTime<Block>;
        using Dual = Eigen::AutoDiffScalar<Eigen::Matrix<Scalar, K, 1, Eigen::ColMajor, KMax, 1>>;
        using DualValue = Eigen::Matrix<Dual, V, 1, Eigen::ColMajor, VMax, 1>;
        using DualDifference = Eigen::Matrix<Dual, K, 1, Eigen::ColMajor, KMax, 1>;
        Eigen::Index const k = differenceDimension(block);
        auto step = internal::uninitialized<DualDifference>();
        step.resize(k);
        for (Eigen::Index i = 0; i < k; ++i)
        {
            step(i) = Dual{Scalar(d(i)), int(k), int(i)};
        }
        DualValue const start = x.template cast<Dual>();
        DualValue const end = moved.template cast<Dual>();
        DualValue perturbed = DualValue::Zero(start.size());
        plusInto(block, start, step, perturbed);
        DualDifference error = DualDifference::Zero(k);
        minusInto(block, perturbed, end, error);
        auto & o = writable(out);
        for (Eigen::Index r = 0; r < k; ++r)
        {
            // Of a run-time size, the derivatives of a coordinate that does not depend on the step
            // would be empty; the Jacobian of a space whose minus() undoes its plus() is invertible.
            EMRYS_FILTER_ASSERT(
                error(r).derivatives().size() == k && "each coordinate of the difference must depend on the step"
            );
            o.row(r) = error(r).derivatives().transpose();
        }
    }
}

/** Calls \a f(block, valueOffset, differenceOffset) for each block of \a space whose reset is not
 * the identity, in order, with the offsets of its first value and difference coordinates: each
 * such block of a Composite, each repetition of a Repeated block, and a space with a
 * resetJacobian() of its own or written from scratch as a whole. Blocks with an identity reset are
 * passed over at compile time.
 */
template <typename S, typename F>
void
forEachResetBlock(S const & space, F && f, Eigen::Index valueOffset = 0, Eigen::Index differenceOffset = 0)
{
    if constexpr (hasIdentityReset<S>)
    {}
    else if constexpr (IsComposite<S> && !HasResetJacobian<S> && !HasGroupMembers<S>)
    {
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ((forEachResetBlock(space.template block<I>(), f, valueOffset, differenceOffset),
              valueOffset += valueDimension(space.template block<I>()),
              differenceOffset += differenceDimension(space.template block<I>())),
             ...);
        }(std::make_index_sequence<std::tuple_size_v<CompositeBlocks<S>>>{});
    }
    else if constexpr (IsRepeated<S> && !HasResetJacobian<S> && !HasGroupMembers<S>)
    {
        auto const & block = space.block();
        Eigen::Index const values = valueDimension(block);
        Eigen::Index const differences = differenceDimension(block);
        for (Eigen::Index k = 0; k < space.count(); ++k)
        {
            forEachResetBlock(block, f, valueOffset + k * values, differenceOffset + k * differences);
        }
    }
    else
    {
        f(space, valueOffset, differenceOffset);
    }
}

/** Refuses, with a message that names it, the block \a Block of a space whose update asked for the adjoint carry
 * though the block is not a Lie group.
 */
template <typename Block>
struct AdjointCarryNeedsGroup
{
    static_assert(
        isLieGroup<Block>(),
        "carries::parent() carries a covariance by a group's adjoint, and this block of the state is not a Lie group: "
        "its space has a plus() of its own and no group members (see LieGroup). Use carries::reset()"
    );

    static constexpr bool value = true;  ///< read to make the assertion
};

/** Whether the invariant carry \a Carry, carries::Local or carries::Parent, keeps the error of the frame that the
 * differences of the group \a S are in, so that it is the identity on \a S.
 */
template <typename Carry, typename S>
inline constexpr bool carryMatchesFrame = std::is_same_v<Carry, carries::Parent> == isParentFrame<S>;

/** \returns whether the invariant carry \a Carry, carries::Local or carries::Parent, moves any block of \a S: a group
 * whose product does not commute and whose differences are in the other frame than the carry's error.
 */
template <typename Carry, typename S>
consteval bool
carriesSomeBlock()
{
    if constexpr (HasGroupMembers<S>)
    {
        return !isAbelianGroup<S>() && !carryMatchesFrame<Carry, S>;
    }
    else if constexpr (IsComposite<S>)
    {
        return []<typename... Blocks>(std::tuple<Blocks...> *) {
            return (carriesSomeBlock<Carry, Blocks>() || ...);
        }(static_cast<CompositeBlocks<S> *>(nullptr));
    }
    else if constexpr (IsRepeated<S>)
    {
        return carriesSomeBlock<Carry, RepeatedBlock<S>>();
    }
    else
    {
        return false;
    }
}

/** Refuses at compile time carries::Parent on a space with a block that is not a Lie group, whose adjoint it would
 * need (AdjointCarryNeedsGroup); every other carry passes.
 */
template <typename Carry, typename S>
consteval void
checkCarry()
{
    if constexpr (!std::is_same_v<Carry, carries::Parent> || HasGroupMembers<S>)
    {}
    else if constexpr (IsComposite<S>)
    {
        []<typename... Blocks>(std::tuple<Blocks...> *) {
            (checkCarry<Carry, Blocks>(), ...);
        }(static_cast<CompositeBlocks<S> *>(nullptr));
    }
    else if constexpr (IsRepeated<S>)
    {
        checkCarry<Carry, RepeatedBlock<S>>();
    }
    else
    {
        static_assert(AdjointCarryNeedsGroup<S>::value);
    }
}

/** Calls \a f(block, valueOffset, differenceOffset) for each block of \a space that the invariant carry \a Carry,
 * carries::Local or carries::Parent, moves (carriesSomeBlock()), in order: each such block of a Composite, each
 * repetition of a Repeated block, and a group with members of its own as a whole. Under carries::Parent a block that is
 * not a group fails to compile (AdjointCarryNeedsGroup); carries::Local leaves one as it is.
 */
template <typename Carry, typename S, typename F>
void
forEachCarriedBlock(S const & space, F && f, Eigen::Index valueOffset = 0, Eigen::Index differenceOffset = 0)
{
    if constexpr (HasGroupMembers<S>)
    {
        if constexpr (!isAbelianGroup<S>() && !carryMatchesFrame<Carry, S>)
        {
            f(space, valueOffset, differenceOffset);
        }
    }
    else if constexpr (IsComposite<S>)
    {
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ((forEachCarriedBlock<Carry>(space.template block<I>(), f, valueOffset, differenceOffset),
              valueOffset += valueDimension(space.template block<I>()),
              differenceOffset += differenceDimension(space.template block<I>())),
             ...);
        }(std::make_index_sequence<std::tuple_size_v<CompositeBlocks<S>>>{});
    }
    else if constexpr (IsRepeated<S>)
    {
        auto const & block = space.block();
        Eigen::Index const values = valueDimension(block);
        Eigen::Index const differences = differenceDimension(block);
        for (Eigen::Index k = 0; k < space.count(); ++k)
        {
            forEachCarriedBlock<Carry>(block, f, valueOffset + k * values, differenceOffset + k * differences);
        }
    }
    else if constexpr (std::is_same_v<Carry, carries::Parent>)
    {
        static_assert(AdjointCarryNeedsGroup<S>::value);
    }
}

/** Replaces \a cov by \f$ G \, \mathrm{cov} \, G^T \f$, where \f$ G \f$ is the identity but for
 * the square block \a g at rows and columns \a offset: the strip \f$ G P_{o,:} \f$ is formed once
 * and written into those rows and, transposed, into those columns, and the diagonal block
 * \f$ g P_{oo} g^T \f$ is made exactly symmetric. Reads and writes \a cov whole.
 */
template <typename Cov, typename G>
void
congruence(Eigen::MatrixBase<Cov> const & cov, Eigen::Index offset, G const & g)
{
    using Scalar = typename Cov::Scalar;
    constexpr int K = G::RowsAtCompileTime;
    constexpr int KMax = G::MaxRowsAtCompileTime;
    constexpr int N = Cov::ColsAtCompileTime;
    constexpr int NMax = Cov::MaxColsAtCompileTime;
    auto & p = writable(cov);
    Eigen::Index const k = g.rows();
    auto strip = internal::uninitialized<MatrixOf<Scalar, K, N, KMax, NMax>>();
    strip.resize(k, p.cols());
    strip.noalias() = multiply(g, middleRowsOf<K>(p, offset, k));
    middleRowsOf<K>(p, offset, k) = strip;
    middleColsOf<K>(p, offset, k) = strip.transpose();
    auto diagonal = internal::uninitialized<MatrixOf<Scalar, K, K, KMax, KMax>>();
    diagonal.resize(k, k);
    diagonal.noalias() = multiply(middleColsOf<K>(strip, offset, k), g.transpose());
    blockOf<K, K>(p, offset, offset, k, k) = Scalar(0.5) * (diagonal + diagonal.transpose());
}

/** Carries \a cov, of which only the whole matrix is read, from the tangent space at \a x to the
 * one at \a moved, which is \f$ x \boxplus d \f$, or the reverse when \a Inverse: by
 * \f$ G \, \mathrm{cov} \, G^T \f$ with \f$ G \f$ the reset Jacobian of \a space at \a x and \a d,
 * or by \f$ G^{-1} \mathrm{cov} \, G^{-T} \f$, block by block (see resetCovariance()). Does nothing
 * where \a space has an identity reset (hasIdentityReset).
 */
template <bool Inverse = false, typename S, typename X, typename D, typename Moved, typename Cov>
void
resetCovarianceAt(
    S const & space,
    Eigen::MatrixBase<X> const & x,
    Eigen::MatrixBase<D> const & d,
    Eigen::MatrixBase<Moved> const & moved,
    Eigen::MatrixBase<Cov> const & cov
)
{
    if constexpr (!hasIdentityReset<S>)
    {
        EMRYS_FILTER_ASSERT(
            x.size() == valueDimension(space) && moved.size() == valueDimension(space)
            && d.size() == differenceDimension(space) && cov.rows() == differenceDimension(space)
            && cov.cols() == differenceDimension(space) && "the value, step, and covariance must fit the space"
        );
        forEachResetBlock(space, [&](auto const & block, Eigen::Index values, Eigen::Index differences) {
            using Block = std::remove_cvref_t<decltype(block)>;
            using Scalar = typename Cov::Scalar;
            constexpr int K = valueDimensionAtCompileTime<DifferenceSpace<Block>>;
            constexpr int V = valueDimensionAtCompileTime<Block>;
            constexpr int KMax = maxValueDimensionAtCompileTime<DifferenceSpace<Block>>;
            Eigen::Index const v = valueDimension(block);
            Eigen::Index const k = differenceDimension(block);
            MatrixOf<Scalar, K, K, KMax, KMax> g = MatrixOf<Scalar, K, K, KMax, KMax>::Zero(k, k);
            blockResetJacobian(
                block,
                middleRowsOf<V>(x, values, v),
                middleRowsOf<K>(d, differences, k),
                middleRowsOf<V>(moved, values, v),
                g
            );
            if constexpr (Inverse)
            {
                using Matrix = MatrixOf<Scalar, K, K, KMax, KMax>;
                g = inverseFrom<Matrix>(Eigen::PartialPivLU<Matrix>{g});
            }
            congruence(cov, differences, g);
        });
    }
}

/** Calls \a f(differenceOffset, gInverse) for each block of \a space whose reset is not the
 * identity, with \a gInverse the inverse of the block's reset Jacobian at the value \a x and the
 * step \a d, where \a moved is \f$ x \boxplus d \f$. The information forms of the %Gaussian apply
 * these to move their reference (decisions.md [covariance-reset], [gaussian-forms]), where a covariance's reset applies
 * \f$ G \f$ itself. Does nothing where \a space has an identity reset (hasIdentityReset).
 */
template <typename S, typename X, typename D, typename Moved, typename F>
void
forEachInverseResetJacobian(
    S const & space,
    Eigen::MatrixBase<X> const & x,
    Eigen::MatrixBase<D> const & d,
    Eigen::MatrixBase<Moved> const & moved,
    F && f
)
{
    if constexpr (!hasIdentityReset<S>)
    {
        EMRYS_FILTER_ASSERT(
            x.size() == valueDimension(space) && moved.size() == valueDimension(space)
            && d.size() == differenceDimension(space) && "the value and step must fit the space"
        );
        forEachResetBlock(space, [&](auto const & block, Eigen::Index values, Eigen::Index differences) {
            using Block = std::remove_cvref_t<decltype(block)>;
            using Scalar = typename X::Scalar;
            constexpr int K = valueDimensionAtCompileTime<DifferenceSpace<Block>>;
            constexpr int V = valueDimensionAtCompileTime<Block>;
            constexpr int KMax = maxValueDimensionAtCompileTime<DifferenceSpace<Block>>;
            Eigen::Index const v = valueDimension(block);
            Eigen::Index const k = differenceDimension(block);
            MatrixOf<Scalar, K, K, KMax, KMax> g = MatrixOf<Scalar, K, K, KMax, KMax>::Zero(k, k);
            blockResetJacobian(
                block,
                middleRowsOf<V>(x, values, v),
                middleRowsOf<K>(d, differences, k),
                middleRowsOf<V>(moved, values, v),
                g
            );
            using Matrix = MatrixOf<Scalar, K, K, KMax, KMax>;
            g = inverseFrom<Matrix>(Eigen::PartialPivLU<Matrix>{g});
            f(differences, g);
        });
    }
}

/** Carries the precision \a information, read and written whole and symmetric, and the
 * information vector \a vector of a %Gaussian in information form from the tangent space at \a x to
 * the one at \a moved, which is \f$ x \boxplus d \f$: \f$ \Lambda \leftarrow G^{-T} \Lambda G^{-1} \f$
 * and \f$ \eta \leftarrow G^{-T} \eta \f$, block by block, with \f$ G \f$ the reset Jacobian of
 * resetJacobian() (decisions.md [covariance-reset], [gaussian-forms]). It is the information form's counterpart of
 * resetCovarianceAt(): where an error \f$ \epsilon \f$ at \a x is \f$ G \epsilon \f$ at \a moved,
 * a quadratic form in the error moves by the inverse. \a vector must already be re-expressed
 * about \a moved, \f$ \eta - \Lambda d \f$, since that is what \f$ G^{-T} \f$ applies to. Does
 * nothing where \a space has an identity reset (hasIdentityReset).
 */
template <typename S, typename X, typename D, typename Moved, typename Info, typename Vector>
void
resetInfoAt(
    S const & space,
    Eigen::MatrixBase<X> const & x,
    Eigen::MatrixBase<D> const & d,
    Eigen::MatrixBase<Moved> const & moved,
    Eigen::MatrixBase<Info> const & info,
    Eigen::MatrixBase<Vector> const & vector
)
{
    forEachInverseResetJacobian(space, x, d, moved, [&](Eigen::Index differences, auto const & gInverse) {
        using GInverse = std::remove_cvref_t<decltype(gInverse)>;
        GInverse const gInverseTransposed = gInverse.transpose();
        congruence(info, differences, gInverseTransposed);
        auto & eta = writable(vector);
        Eigen::Index const k = gInverse.rows();
        middleRowsOf<GInverse::RowsAtCompileTime>(eta, differences, k) =
            gInverseTransposed * middleRowsOf<GInverse::RowsAtCompileTime>(eta, differences, k);
    });
}

}  // namespace internal

/** \ingroup Spaces
 * \returns the reset Jacobian of \a space at the value \a x and the step \a d, dense: the identity
 * but for the blocks without an identity reset, where
 * \f[ G = \frac{\partial}{\partial \epsilon} \Big[ \big(x \boxplus (d + \epsilon)\big) \boxminus (x \boxplus d)
 * \Big]_{\epsilon = 0}, \f] which takes an error at \a x to the same error seen from \f$ x \boxplus d \f$ (decisions.md
 * [covariance-reset]). A block gives its own in closed form with a member <tt>resetJacobian(x, d, out)</tt>, declares
 * it the identity with <tt>static constexpr bool identityReset = true;</tt>, or has it computed by forward-mode
 * automatic differentiation of its plus() and minus(). For tests and for callers who want \f$ G \f$ itself;
 * resetCovariance() applies it without forming it.
 *
 * For a unit quaternion with \f$ q \boxplus \delta = q \otimes \mathrm{Exp}(\delta) \f$ it is the
 * right Jacobian of SO(3), \f$ J_r(d) \f$, in the closed form of
 * \ref Sola2018 "Solà, Deray, and Atchuthan (2018)", eq. (143). The reset is that of the
 * error-state Kalman filter of \ref Sola2017 "Solà (2017)", §6.3, eqs. (284) to (288), which keeps
 * only the first-order \f$ I - \tfrac12 [d]_\times \f$ (eq. 294), and of
 * \ref Mueller2017 "Mueller, Hehn, and D'Andrea (2017)", who derive it for a filter with an attitude
 * and show it is missing from the multiplicative extended Kalman filter of
 * \ref Markley2003 "Markley (2003)", whose reset moves the attitude and leaves the covariance
 * unchanged. The departure from all three is generality: the Jacobian comes from the space,
 * block by block, by differentiating its own \f$ \boxplus \f$ and \f$ \boxminus \f$ unless it gives
 * a closed form, rather than being written for an attitude.
 */
template <Space S, typename XDerived, typename DDerived>
[[nodiscard]] auto
resetJacobian(S const & space, Eigen::MatrixBase<XDerived> const & x, Eigen::MatrixBase<DDerived> const & d)
{
    using Scalar = typename XDerived::Scalar;
    constexpr int N = valueDimensionAtCompileTime<DifferenceSpace<S>>;
    constexpr int NMax = maxValueDimensionAtCompileTime<DifferenceSpace<S>>;
    Eigen::Index const n = differenceDimension(space);
    auto result = internal::uninitialized<internal::MatrixOf<Scalar, N, N, NMax, NMax>>();
    result.setIdentity(n, n);
    if constexpr (!hasIdentityReset<S>)
    {
        auto const moved = Emrys::plus(space, x, d);
        internal::forEachResetBlock(space, [&](auto const & block, Eigen::Index values, Eigen::Index differences) {
            using Block = std::remove_cvref_t<decltype(block)>;
            constexpr int K = valueDimensionAtCompileTime<DifferenceSpace<Block>>;
            constexpr int V = valueDimensionAtCompileTime<Block>;
            Eigen::Index const v = valueDimension(block);
            Eigen::Index const k = differenceDimension(block);
            internal::blockResetJacobian(
                block,
                internal::middleRowsOf<V>(x, values, v),
                internal::middleRowsOf<K>(d, differences, k),
                internal::middleRowsOf<V>(moved, values, v),
                internal::blockOf<K, K>(result, differences, differences, k, k)
            );
        });
    }
    return result;
}

/** \ingroup Spaces
 * Carries the covariance \a cov from the tangent space at \a x to the one at
 * \f$ x \boxplus d \f$, in place: \f$ P \leftarrow G P G^T \f$, with \f$ G \f$ the reset Jacobian
 * of resetJacobian() (decisions.md [covariance-reset]). An update that moves a mean by a step and keeps the
 * covariance computed at the old mean calls it, as the Kalman update and the %Gaussian conditional
 * do.
 *
 * \a cov is read and written whole, and must be symmetric; it may be a block of a larger matrix.
 * Where \a space has an identity reset (hasIdentityReset), this does nothing and compiles to
 * nothing. Otherwise only the blocks
 * that need it are touched: for a block of \f$ k \f$ rows at offset \f$ o \f$ in an \f$ n \f$-row
 * covariance, the strip \f$ G P_{o,:} \f$ is formed once and written into those rows and,
 * transposed, into those columns, and the diagonal block \f$ G P_{oo} G^T \f$ is made exactly
 * symmetric, about \f$ 4 k^2 n \f$ flops. A symmetric \a cov stays exactly symmetric, and as a
 * congruence it keeps a positive semidefinite one so. Allocates nothing for a bounded space.
 *
 * See resetJacobian() for the sources.
 */
template <Space S, typename XDerived, typename DDerived, typename CovDerived>
void
resetCovariance(
    S const & space,
    Eigen::MatrixBase<XDerived> const & x,
    Eigen::MatrixBase<DDerived> const & d,
    Eigen::MatrixBase<CovDerived> const & cov
)
{
    if constexpr (!hasIdentityReset<S>)
    {
        auto const moved = Emrys::plus(space, x, d);
        internal::resetCovarianceAt(space, x, d, moved, cov);
    }
}

/** \ingroup Spaces
 * \brief What carries a covariance when an update moves its mean, each made by its factory (docs/guide/groups.md):
 * reset(), local(), and parent(). The types beside them name a carry where a type is needed.
 *
 * An update computes its posterior covariance in the tangent space at the prior mean and moves the mean by a step
 * \f$ \delta \f$, \f$ \hat{X}^+ = \hat{X} \boxplus \delta \f$. The covariance then becomes \f$ G P G^T \f$. A
 * group's error has two forms, the local frame's \f$ \xi = \log(\hat{X}^{-1} X) \f$ and the parent frame's
 * \f$ \zeta = \log(X \hat{X}^{-1}) = \mathrm{Ad}_{\hat{X}} \xi \f$, and its differences are one of them, by its frame
 * (Emrys::frames). local() and parent() keep one of those errors fixed across the step, which is what the invariant
 * filters do, and reset() keeps the distribution, to first order. The carry of the space's own frame is the identity;
 * the other is the adjoint, \f$ \mathrm{Ad}_{\mathrm{Exp}(-\delta)} \f$ for parent() on differences in the local
 * frame and \f$ \mathrm{Ad}_{\mathrm{Exp}(\delta)} \f$ for local() on differences in the parent frame; the reset is
 * \f$ J_r(\delta) \f$ and \f$ J_l(\delta) \f$ there. The three \f$ G \f$ agree at zeroth order in \f$ \delta \f$
 * and differ by half its adjoint each. On a group whose product commutes all three are the identity, and a block of a
 * Composite takes the carry in its own frame. A carry is a policy of a filter's update alone: every other operation
 * that moves a mean keeps the distribution, by the reset.
 *
 * Under a sigma-point method the update spreads its points from the space's differences whatever its carry, and the
 * carry of the space's own frame keeps the error the points were spread in, which is UKF-M of \ref Brossard2020 in
 * that frame. A model of a known form names the carry its form matches as its default under Linearized
 * (observedInParent(), observedInLocal()); under any other method the default is the reset. These pairs have a source:
 *
 * | Carry    | Linearized                           | A sigma-point method                                 |
 * |----------|--------------------------------------|------------------------------------------------------|
 * | local()  | left-invariant EKF, \ref Barrau2017  | UKF-M, \ref Brossard2020, on differences in the local frame |
 * | parent() | right-invariant EKF, \ref Barrau2017 | UKF-M, \ref Brossard2020, on differences in the parent frame |
 * | reset()  | decisions.md [covariance-reset]      | the same                                             |
 *
 * Under <tt>methods::iterated(methods::linearized())</tt> the mean iterates and the covariance follows the carry,
 * after the iterated invariant EKF of Goffin, Barrau, Bonnabel, Br&uuml;ls, and Sacr&eacute; (2024,
 * <a href="https://arxiv.org/abs/2404.10665">arXiv:2404.10665</a>): under local() or parent() on a measurement of
 * the form that matches it, observedInParent() or observedInLocal(), the covariance is the linearization's at the
 * prior, carried once over the whole step, a case the paper derives for local() and states for parent(); under
 * reset(), and on any other measurement, it is the last iterate's, as decisions.md [iterated-update] says, which is
 * the paper's iterated EKF on the group under reset(). An iterated sigma-point method, the iterated posterior
 * linearization filter, spreads each iterate's points from the space's differences by the posterior covariance moved
 * to the iterate by the reset, which keeps the distribution, and carries the last linearization's posterior once,
 * over the whole step, by its carry; one iteration is the update without iterating. No source gives this filter under
 * an invariant carry.
 *
 * A carry other than the one of the space's frame under a sigma-point method keeps an error the points were not spread
 * in, which no source describes; each step is still correct to first order.
 *
 * Under a matched pair the library's sigma-point filter is UKF-M in its frame, and departs from \ref Brossard2020
 * "Brossard, Barrau, and Bonnabel (2020)" step for step in three places. UKF-M propagates the mean through the model
 * without noise and takes only the covariance from the points; the library takes the points' weighted tangent-space
 * mean about the center point. UKF-M spreads one set of points over the state and another over the noise; the library
 * spreads one set over the state and the uncertain inputs together, and adds additive noise to the covariance. UKF-M
 * leaves the transport after an update to the user; the library carries by the update's carry, which under a matched
 * pair keeps the error of UKF-M's frame, as UKF-M's update without a transport does.
 *
 * The forms of the Gaussian take the carries as follows (#110):
 *
 * | Form                         | reset() | local()                  | parent()                 |
 * |------------------------------|---------|--------------------------|--------------------------|
 * | GaussianParams               | yes     | yes                      | yes                      |
 * | SqrtGaussianParams, U-D form | yes     | yes                      | yes                      |
 * | the information forms        | yes     | no                       | no                       |
 *
 * The square-root and U-D forms carry their factor, \f$ G S \f$ triangularized or \f$ G U \f$ with \f$ D \f$
 * by modifiedWeightedGramSchmidt(), and agree with the covariance form. Under an iterated update whose covariance is
 * the linearization's at the prior they fold that linearization into their factor and carry it once over the whole
 * step. An information form adds information about its
 * reference and never solves for the posterior mean that a carry would move the reference to, and a singular precision
 * has none. Each refusal is a compile error on a space where the carry does something.
 */
namespace carries
{

/** \ingroup Spaces
 * The reset: \f$ G \f$ the space's reset Jacobian (resetJacobian(), decisions.md [covariance-reset]), which for a
 * group is its right Jacobian at the step. The default, the only carry defined for a space that is not a group, and
 * the one that makes a filter the same filter whichever side its differences are on.
 */
struct Reset
{};

/** \ingroup Spaces
 * \returns the Reset carry, the default
 */
[[nodiscard]] constexpr Reset
reset()
{
    return {};
}

/** \ingroup Spaces
 * The local frame's error kept fixed: \f$ G = I \f$ on differences in the local frame, the covariance kept as the
 * update computed it, and \f$ G = \mathrm{Ad}_{\mathrm{Exp}(\delta)} \f$ on differences in the parent frame, since
 * \f$ \mathrm{Ad}_{\hat{X}^+} \mathrm{Ad}_{\hat{X}}^{-1} = \mathrm{Ad}_{\mathrm{Exp}(\delta)} \f$ there. This is
 * the left-invariant extended Kalman filter of \ref Barrau2017 "Barrau and Bonnabel (2017)", whose Jacobian does not
 * depend on the estimate for a point fixed in the local frame and observed in the parent frame,
 * \f$ y = X \cdot b \f$ (observedInParent()): a position or a velocity fix.
 */
struct Local
{};

/** \ingroup Spaces
 * \returns the Local carry
 */
[[nodiscard]] constexpr Local
local()
{
    return {};
}

/** \ingroup Spaces
 * The parent frame's error kept fixed: \f$ G = I \f$ on differences in the parent frame, and
 * \f$ G = \mathrm{Ad}_{\mathrm{Exp}(-\delta)} \f$ on differences in the local frame, block by block, since
 * \f$ \mathrm{Ad}_{\hat{X}^+}^{-1} \mathrm{Ad}_{\hat{X}} = \mathrm{Ad}_{\mathrm{Exp}(-\delta)} \f$ there. This is
 * the right-invariant extended Kalman filter of \ref Barrau2017 "Barrau and Bonnabel (2017)", whose Jacobian does not
 * depend on the estimate for a point fixed in the parent frame and observed in the local frame, \f$ y = X^{-1} \cdot b
 * \f$ (observedInLocal()): a landmark, a magnetic field, a gravity direction. Every block of the space must be a
 * LieGroup; a block that is not fails to compile.
 */
struct Parent
{};

/** \ingroup Spaces
 * \returns the Parent carry
 */
[[nodiscard]] constexpr Parent
parent()
{
    return {};
}

}  // namespace carries

/** \ingroup Spaces
 * One of the carries: carries::Reset, carries::Local, or carries::Parent.
 */
template <typename T>
concept CovarianceCarry =
    std::is_same_v<T, carries::Reset> || std::is_same_v<T, carries::Local> || std::is_same_v<T, carries::Parent>;

namespace internal
{

/** \returns the parent carry's block \f$ \mathrm{Ad}_{\mathrm{Exp}(-d_b)} \f$ of the group \a block, whose step
 * \f$ d_b \f$ is the rows of \a d at \a differences, or \f$ \mathrm{Ad}_{\mathrm{Exp}(d_b)} \f$ with \a Inverse.
 */
template <bool Inverse, typename Scalar, typename Block, typename D>
[[nodiscard]] auto
adjointCarryBlock(Block const & block, Eigen::MatrixBase<D> const & d, Eigen::Index differences)
{
    constexpr int K = valueDimensionAtCompileTime<DifferenceSpace<Block>>;
    constexpr int V = valueDimensionAtCompileTime<Block>;
    constexpr int KMax = maxValueDimensionAtCompileTime<DifferenceSpace<Block>>;
    constexpr int VMax = maxValueDimensionAtCompileTime<Block>;
    Eigen::Index const k = differenceDimension(block);
    Eigen::Matrix<Scalar, K, 1, Eigen::ColMajor, KMax, 1> const back =
        Inverse ? Eigen::Matrix<Scalar, K, 1, Eigen::ColMajor, KMax, 1>{middleRowsOf<K>(d, differences, k)}
                : Eigen::Matrix<Scalar, K, 1, Eigen::ColMajor, KMax, 1>{-middleRowsOf<K>(d, differences, k)};
    auto step = internal::uninitialized<Eigen::Matrix<Scalar, V, 1, Eigen::ColMajor, VMax, 1>>();
    step.resize(valueDimension(block));
    expInto(block, back, step);
    MatrixOf<Scalar, K, K, KMax, KMax> g = MatrixOf<Scalar, K, K, KMax, KMax>::Zero(k, k);
    adjointInto(block, step, g);
    return g;
}

/** Carries \a cov, read and written whole, by the carry \a Carry of \a space after its mean moved from \a x by the
 * step \a d to \a moved: the reset (resetCovarianceAt()), or, for an invariant carry, the congruence of each block it
 * moves (forEachCarriedBlock()) by \f$ \mathrm{Ad}_{\mathrm{Exp}(-d)} \f$ under carries::Parent and
 * \f$ \mathrm{Ad}_{\mathrm{Exp}(d)} \f$ under carries::Local. With \a Inverse it carries \a cov the other way, from
 * \a moved back to \a x: by the inverse reset, or the adjoint of the opposite step.
 */
template <typename Carry, bool Inverse = false, typename S, typename X, typename D, typename Moved, typename Cov>
void
carryCovarianceAt(
    S const & space,
    [[maybe_unused]] Eigen::MatrixBase<X> const & x,
    [[maybe_unused]] Eigen::MatrixBase<D> const & d,
    [[maybe_unused]] Eigen::MatrixBase<Moved> const & moved,
    [[maybe_unused]] Eigen::MatrixBase<Cov> const & cov
)
{
    if constexpr (std::is_same_v<Carry, carries::Reset>)
    {
        resetCovarianceAt<Inverse>(space, x, d, moved, cov);
    }
    else
    {
        constexpr bool Back = Inverse != std::is_same_v<Carry, carries::Local>;
        forEachCarriedBlock<Carry>(space, [&](auto const & block, Eigen::Index, Eigen::Index differences) {
            congruence(cov, differences, adjointCarryBlock<Back, typename Cov::Scalar>(block, d, differences));
        });
    }
}

/** Whether the carry \a Carry changes nothing on the space \a S, so that an update need not keep the step. */
template <typename Carry, typename S>
inline constexpr bool carriesNothing = [] {
    if constexpr (std::is_same_v<Carry, carries::Reset>)
    {
        return hasIdentityReset<S>;
    }
    else
    {
        checkCarry<Carry, S>();
        return !carriesSomeBlock<Carry, S>();
    }
}();

/** \returns the matrix \f$ G \f$ of the carry \a Carry of \a space after its mean moved from \a x by the step \a d
 * (see Emrys::carries), for a form that carries a factor of its covariance rather than the covariance, as
 * \f$ G S \f$ or \f$ G U \f$: the reset Jacobian (resetJacobian()), or for an invariant carry the identity but for
 * the adjoint at each block it moves, as carryCovarianceAt() says. A form whose carry changes nothing
 * (carriesNothing) need not form it.
 */
template <typename Carry, typename S, typename X, typename D>
[[nodiscard]] auto
carryJacobian(S const & space, Eigen::MatrixBase<X> const & x, Eigen::MatrixBase<D> const & d)
{
    if constexpr (std::is_same_v<Carry, carries::Reset>)
    {
        return resetJacobian(space, x, d);
    }
    else
    {
        using Scalar = typename X::Scalar;
        constexpr int N = valueDimensionAtCompileTime<DifferenceSpace<S>>;
        constexpr int NMax = maxValueDimensionAtCompileTime<DifferenceSpace<S>>;
        Eigen::Index const n = differenceDimension(space);
        auto result = internal::uninitialized<MatrixOf<Scalar, N, N, NMax, NMax>>();
        result.setIdentity(n, n);
        constexpr bool Back = std::is_same_v<Carry, carries::Local>;
        forEachCarriedBlock<Carry>(space, [&](auto const & block, Eigen::Index, Eigen::Index differences) {
            auto const g = adjointCarryBlock<Back, Scalar>(block, d, differences);
            result.block(differences, differences, g.rows(), g.cols()) = g;
        });
        return result;
    }
}

}  // namespace internal

/** \ingroup Spaces
 * Carries the covariance \a cov by \a carry after its mean moved from \a x by the step \a d, in place:
 * \f$ P \leftarrow G P G^T \f$ with \f$ G \f$ the carry's (see Emrys::carries). With carries::reset() it is
 * resetCovariance().
 */
template <CovarianceCarry Carry, Space S, typename XDerived, typename DDerived, typename CovDerived>
void
carryCovariance(
    Carry const &,
    S const & space,
    Eigen::MatrixBase<XDerived> const & x,
    Eigen::MatrixBase<DDerived> const & d,
    Eigen::MatrixBase<CovDerived> const & cov
)
{
    if constexpr (!internal::carriesNothing<Carry, S>)
    {
        auto const moved = Emrys::plus(space, x, d);
        internal::carryCovarianceAt<Carry>(space, x, d, moved, cov);
    }
}

}  // namespace Emrys
