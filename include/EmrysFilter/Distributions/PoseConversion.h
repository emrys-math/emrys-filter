#pragma once

/** \file
 * asComposite() and asPose<>(), which turn a Gaussian over a space with a PoseGroup into one over the Composite of
 * the pose's blocks and back (docs/guide/groups.md, question 10), and asSpace<>(), which turns one into the same
 * space with its groups' differences in the other frame (question 14). Read Gaussian.h first.
 */

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include <Eigen/Core>

#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

namespace Emrys
{

namespace internal
{

/** A Gaussian in moments: a GaussianParams, a Gaussian, or a marginal of one, with a space, a mean, and the lower
 * triangle of a covariance.
 */
template <typename T>
concept HasGaussianMoments = requires(T const & t) {
    t.space();
    t.mean();
    t.covarianceLower();
};

/** \returns the Composite of the blocks of \a pose, the space that holds them apart */
template <typename R, typename... Members>
[[nodiscard]] PoseCompositeOf<R, Members...>
poseBlocksOf(PoseGroup<R, Members...> const & pose)
{
    return pose;
}

/** The Composite of the blocks of the PoseGroup \a Pose. */
template <typename Pose>
using PoseBlocksOf = decltype(poseBlocksOf(std::declval<Pose const &>()));

/** \returns \a space with each PoseGroup in it turned into the Composite of its blocks, at any depth, a pose's
 * children too; a Composite or Repeated block that holds a pose becomes an untagged one of the turned blocks
 */
template <typename S>
[[nodiscard]] auto
unposedSpace(S const & space)
{
    if constexpr (IsPoseGroup<S>)
    {
        return unposedSpace(poseBlocksOf(space));
    }
    else if constexpr (!containsPose<S>())
    {
        return space;
    }
    else if constexpr (IsComposite<S>)
    {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return Composite<decltype(unposedSpace(space.template block<I>()))...>{
                unposedSpace(space.template block<I>())...
            };
        }(std::make_index_sequence<std::tuple_size_v<CompositeBlocks<S>>>{});
    }
    else
    {
        auto block = unposedSpace(space.block());
        return Repeated<decltype(block), S::MaxCount>{std::move(block), space.count()};
    }
}

/** The space that unposedSpace() turns the PoseGroup \a Pose into: the Composite of its blocks, its children turned
 * too.
 */
template <typename Pose>
using UnposedOf = decltype(unposedSpace(std::declval<Pose const &>()));

/** \returns the space \a Target, a PoseGroup or a block of one, from \a unposed, the space unposedSpace() turns it
 * into: the inverse of unposedSpace() for one pose and its children
 */
template <typename Target, typename S>
[[nodiscard]] Target
posedLike(S const & unposed)
{
    if constexpr (std::is_same_v<Target, S>)
    {
        return unposed;
    }
    else if constexpr (IsPoseGroup<Target>)
    {
        using Blocks = PoseBlocksOf<Target>;
        Target pose{};
        static_cast<Blocks &>(pose) = [&]<typename... Each>(std::type_identity<std::tuple<Each...>>) {
            return [&]<std::size_t... I>(std::index_sequence<I...>) {
                return Blocks{posedLike<Each>(unposed.template block<I>())...};
            }(std::index_sequence_for<Each...>{});
        }(std::type_identity<CompositeBlocks<Blocks>>{});
        return pose;
    }
    else
    {
        static_assert(IsRepeated<Target>, "a pose's member that holds a pose is a child or a Repeated of children");
        return Target{posedLike<RepeatedBlock<Target>>(unposed.block()), unposed.count()};
    }
}

/** \returns how many blocks of the space \a S are \a Block, at any depth, \a S itself included */
template <typename Block, typename S>
consteval int
countBlocks()
{
    if constexpr (std::is_same_v<S, Block>)
    {
        return 1;
    }
    else if constexpr (IsComposite<S>)
    {
        return []<typename... Blocks>(std::type_identity<std::tuple<Blocks...>>) {
            return (0 + ... + countBlocks<Block, Blocks>());
        }(std::type_identity<CompositeBlocks<S>>{});
    }
    else if constexpr (IsRepeated<S>)
    {
        return countBlocks<Block, RepeatedBlock<S>>();
    }
    else
    {
        return 0;
    }
}

/** \returns \a space with its block that is the Composite of the blocks of \a Pose turned into \a Pose; a Composite
 * or Repeated block that holds it becomes an untagged one of the turned blocks
 */
template <typename Pose, typename S>
[[nodiscard]] auto
posedSpace(S const & space)
{
    using Blocks = UnposedOf<Pose>;
    if constexpr (std::is_same_v<S, Blocks>)
    {
        return posedLike<Pose>(space);
    }
    else if constexpr (countBlocks<Blocks, S>() == 0)
    {
        return space;
    }
    else if constexpr (IsComposite<S>)
    {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return Composite<decltype(posedSpace<Pose>(space.template block<I>()))...>{
                posedSpace<Pose>(space.template block<I>())...
            };
        }(std::make_index_sequence<std::tuple_size_v<CompositeBlocks<S>>>{});
    }
    else
    {
        auto block = posedSpace<Pose>(space.block());
        return Repeated<decltype(block), S::MaxCount>{std::move(block), space.count()};
    }
}

/** Turns, in the full symmetric \a cov, the rows and columns of each pose of \a space, its children's included, whose
 * first value and difference are at \a valueStart and \a differenceStart in \a mean and \a cov: from the pose's
 * differences to its blocks' own coordinates, \f$ C P C^T \f$, or back when \a Back is set (turnRows()). In the
 * pose's local frame that turns each vector's rows and columns by the rotation matrix at \a mean; in its parent frame
 * it adds to each vector's the rotation's, turned by the rotation's actionJacobian() at the vector.
 */
template <bool Back, typename S, typename Mean, typename Cov>
void
turnVectorRowsAt(S const & space, Mean const & mean, Cov & cov, Eigen::Index valueOffset, Eigen::Index differenceOffset)
{
    forEachPose(
        space,
        [&](auto const & pose, Eigen::Index valueStart, Eigen::Index differenceStart) {
            using PoseSpace = std::remove_cvref_t<decltype(pose)>;
            constexpr int Rv = PoseSpace::RotationValueDimension;
            constexpr int Rd = PoseSpace::RotationDifferenceDimension;
            Eigen::Index const size = pose.vectorCount() * PoseSpace::VectorDimension;
            auto const rotation = mean.template segment<Rv>(valueStart);
            auto const vectors = mean.segment(valueStart + Rv, size);
            // C P, then C (C P)^T, which is C P C^T transposed and so the same, P being symmetric.
            for (int pass = 0; pass < 2; ++pass)
            {
                turnRows<Back>(
                    pose,
                    rotation,
                    vectors,
                    cov.template middleRows<Rd>(differenceStart),
                    cov.middleRows(differenceStart + Rd, size)
                );
                cov.transposeInPlace();
            }
        },
        valueOffset,
        differenceOffset
    );
}

/** Turns, in the full symmetric \a cov, the rows and columns of each vector of each pose of \a posed by the pose's
 * rotation matrix at \a mean, \f$ \hat{R} \f$, or by its transpose when \a Back is set; only of the poses of type
 * \a Only unless it is void.
 */
template <bool Back, typename Only, typename Posed, typename Mean, typename Cov>
void
turnVectorRows(Posed const & posed, Mean const & mean, Cov & cov)
{
    if constexpr (!std::is_void_v<Only>)
    {
        // The poses of type Only, each with its children.
        forEachPose(posed, [&](auto const & pose, Eigen::Index valueStart, Eigen::Index differenceStart) {
            if constexpr (std::is_same_v<std::remove_cvref_t<decltype(pose)>, Only>)
            {
                turnVectorRowsAt<Back>(pose, mean, cov, valueStart, differenceStart);
            }
        });
    }
    else
    {
        turnVectorRowsAt<Back>(posed, mean, cov, 0, 0);
    }
}

/** Declared, never defined: matched by a pointer to a UnitQuaternion or a tag derived from one. */
template <typename Frame, typename Chart>
Frame *
unitQuaternionFrame(UnitQuaternion<Frame, Chart> const *);

/** A UnitQuaternion, or a tag derived from one. */
template <typename T>
concept IsUnitQuaternion = requires(T const * t) { unitQuaternionFrame(t); };

template <typename A, typename B>
[[nodiscard]] consteval bool
sameUpToFrame();

/** \returns whether the std::tuple types \a A and \a B hold blocks that are pairwise sameUpToFrame() */
template <typename... A, typename... B>
[[nodiscard]] consteval bool
blocksSameUpToFrame(std::tuple<A...> *, std::tuple<B...> *)
{
    if constexpr (sizeof...(A) != sizeof...(B))
    {
        return false;
    }
    else
    {
        return (sameUpToFrame<A, B>() && ...);
    }
}

/** \returns whether the space \a B is the space \a A with the differences of none, some, or all of its groups in the
 * other frame: the same Composite, Repeated, PoseGroup, and UnitQuaternion blocks in the same order, each
 * UnitQuaternion in the same chart, the same linear blocks up to their tags, and otherwise the same types.
 */
template <typename A, typename B>
[[nodiscard]] consteval bool
sameUpToFrame()
{
    if constexpr (std::is_same_v<A, B>)
    {
        return true;
    }
    else if constexpr (IsComposite<A> && IsComposite<B>)
    {
        return blocksSameUpToFrame(
            static_cast<CompositeBlocks<A> *>(nullptr),
            static_cast<CompositeBlocks<B> *>(nullptr)
        );
    }
    else if constexpr (IsRepeated<A> && IsRepeated<B>)
    {
        return A::MaxCount == B::MaxCount && sameUpToFrame<RepeatedBlock<A>, RepeatedBlock<B>>();
    }
    else if constexpr (IsPoseGroup<A> && IsPoseGroup<B>)
    {
        return blocksSameUpToFrame(
            static_cast<std::remove_pointer_t<decltype(extendedPoseBlocks(std::declval<A const *>()))> *>(nullptr),
            static_cast<std::remove_pointer_t<decltype(extendedPoseBlocks(std::declval<B const *>()))> *>(nullptr)
        );
    }
    else if constexpr (IsUnitQuaternion<A> && IsUnitQuaternion<B>)
    {
        return std::is_same_v<typename A::Chart, typename B::Chart>;
    }
    else if constexpr (isLinear<A> && isLinear<B>)
    {
        return valueDimensionAtCompileTime<A> == valueDimensionAtCompileTime<B>
            && maxValueDimensionAtCompileTime<A> == maxValueDimensionAtCompileTime<B>;
    }
    else
    {
        return false;
    }
}

/** Writes into \a turn, the identity where no group changes frame, the derivative at \a mean of the differences of
 * \a target in those of \a source, sameUpToFrame(), from the first value and difference at \a valueStart and
 * \a differenceStart: for a group whose frame changes, \f$ \mathrm{Ad}_X \f$ from the local frame to the parent and
 * \f$ \mathrm{Ad}_{X^{-1}} \f$ back.
 */
template <typename Source, typename Target, typename Mean, typename Turn>
void
frameTurnInto(
    Source const & source,
    Target const & target,
    Mean const & mean,
    Turn & turn,
    Eigen::Index valueStart,
    Eigen::Index differenceStart
)
{
    if constexpr (IsPoseGroup<Source> || IsUnitQuaternion<Source>)
    {
        if constexpr (isParentFrame<Source> != isParentFrame<Target>)
        {
            Eigen::Index const d = differenceDimension(source);
            auto const at = mean.segment(valueStart, valueDimension(source)).eval();
            turn.block(differenceStart, differenceStart, d, d) =
                isParentFrame<Source> ? Emrys::adjoint(source, Emrys::inverse(source, at)) : Emrys::adjoint(source, at);
        }
    }
    else if constexpr (IsComposite<Source>)
    {
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ((frameTurnInto(
                  source.template block<I>(),
                  target.template block<I>(),
                  mean,
                  turn,
                  valueStart,
                  differenceStart
              ),
              valueStart += valueDimension(source.template block<I>()),
              differenceStart += differenceDimension(source.template block<I>())),
             ...);
        }(std::make_index_sequence<std::tuple_size_v<CompositeBlocks<Source>>>{});
    }
    else if constexpr (IsRepeated<Source>)
    {
        EMRYS_FILTER_ASSERT(
            source.count() == target.count() && "asSpace<Target>() takes a target with as many repetitions"
        );
        Eigen::Index const v = valueDimension(source.block());
        Eigen::Index const k = differenceDimension(source.block());
        for (Eigen::Index i = 0; i < source.count(); ++i)
        {
            frameTurnInto(source.block(), target.block(), mean, turn, valueStart + i * v, differenceStart + i * k);
        }
    }
}

}  // namespace internal

/** \ingroup Distributions
 * \returns \a gaussian over \a target, the space of \a gaussian with the differences of some of its groups in the
 * other frame: the same mean, and the covariance \f$ T P T^T \f$, with \f$ T \f$ the identity but for each group
 * whose frame changes, where it is \f$ \mathrm{Ad}_{\hat{X}} \f$ from the local frame to the parent and
 * \f$ \mathrm{Ad}_{\hat{X}^{-1}} \f$ back, at the group's mean \f$ \hat{X} \f$ (docs/guide/groups.md, question 14).
 *
 * It is exact: the two frames' differences at the mean are related by \f$ \hat{X} \cdot \mathrm{Exp}(\xi) =
 * \mathrm{Exp}(\mathrm{Ad}_{\hat{X}} \xi) \cdot \hat{X} \f$, which is linear, so the Gaussian over one is the
 * Gaussian over the other, and in every chart of a rotation (Emrys::charts), whose vector the adjoint turns as it turns
 * a rotation vector. It is how a filter in one frame takes a prior, or gives an estimate, in the other:
 * \code
 * struct WorldAttitude : UnitQuaternion<frames::Parent> {};
 * struct WorldBody : PoseGroup<WorldAttitude, Velocity, Position, frames::Parent> {};
 * auto const world = asSpace<Composite<WorldBody, Bias>>(local);
 * \endcode
 * \a Target is refused at compile time unless it is the space of \a gaussian with only frames changed: the same
 * Composite, Repeated, PoseGroup, and UnitQuaternion blocks in the same order, each UnitQuaternion in the same chart,
 * its linear blocks of the same sizes but under any tags. \a target is \a Target{} unless given, and must have the same
 * dimensions as the space of
 * \a gaussian.
 */
template <typename Target, typename Source>
    requires internal::HasGaussianMoments<Source>
[[nodiscard]] auto
asSpace(Source const & gaussian, Target const & target = Target{})
{
    using Space = std::remove_cvref_t<decltype(gaussian.space())>;
    using Scalar = typename std::remove_cvref_t<decltype(gaussian.mean())>::Scalar;
    constexpr bool sameSpace = internal::sameUpToFrame<Space, Target>();
    static_assert(
        sameSpace,
        "asSpace<Target>() turns a Gaussian into the same space with the differences of some of its groups in the "
        "other frame: the target has the same Composite, Repeated, PoseGroup, and UnitQuaternion blocks in the same "
        "order, each rotation in the same chart, and linear blocks of the same sizes"
    );
    if constexpr (sameSpace)
    {
        auto const & space = gaussian.space();
        EMRYS_FILTER_ASSERT(
            valueDimension(target) == valueDimension(space) && differenceDimension(target) == differenceDimension(space)
            && "asSpace<Target>() takes a target with the dimensions of the Gaussian's space"
        );
        DifferenceMatrix<Space, Space, Scalar> cov = gaussian.covarianceLower();
        cov = gaussian.covarianceLower().template selfadjointView<Eigen::Lower>();
        DifferenceMatrix<Space, Space, Scalar> turn =
            DifferenceMatrix<Space, Space, Scalar>::Identity(differenceDimension(space), differenceDimension(space));
        internal::frameTurnInto(space, target, gaussian.mean(), turn, 0, 0);
        DifferenceMatrix<Space, Space, Scalar> turned = turn * cov * turn.transpose();
        return GaussianParams<Target, Scalar>{target, gaussian.mean().eval(), std::move(turned)};
    }
    else
    {
        return GaussianParams<Target, Scalar>{};
    }
}

/** \ingroup Distributions
 * \returns \a gaussian over the space with each PoseGroup in it turned into the Composite of the pose's blocks: the
 * same mean, and the covariance with each vector's differences turned from the pose's differences into the vector's
 * own coordinates (docs/guide/groups.md, question 10).
 *
 * The rotation's differences are the same steps in both spaces, so the covariance is \f$ C P C^T \f$ for \f$ C \f$ the
 * derivative of the blocks' coordinates in the pose's differences at the mean, the cross-covariances between the
 * vectors and with the rotation included. In the pose's local frame \f$ C = \mathrm{blockdiag}(I, \hat{R}, \dots,
 * \hat{R}) \f$, with \f$ \hat{R} \f$ the rotation at the mean; in its parent frame \f$ C \f$ is the identity but for
 * \f$ G(\hat{v}_i) \f$, the rotation's actionJacobian() at each vector, in that vector's rows and the rotation's
 * columns, since a step of the rotation turns the vectors. That is first order as a statement about the
 * distribution: in the local frame a vector moves by \f$ \hat{R} \, V(\phi) \, \rho \f$, and \f$ V(\phi) = I \f$
 * only at \f$ \phi = 0 \f$. The exact Gaussian over the vectors in their own coordinates is the conditional given the
 * rotation, conditional<Rotation>(). asPose<>() turns the result back, exactly at the same mean, since \f$ T \f$ is
 * invertible.
 *
 * A Composite or Repeated block that holds a pose becomes an untagged one, so a path that named the pose's tag names
 * the vectors by their own tags after the conversion: `asComposite(state).marginal<Position>()`. A pose's children are
 * turned too, each child's vectors by its own rotation into its own coordinates, which are its parent's frame.
 */
template <typename Source>
    requires internal::HasGaussianMoments<Source>
[[nodiscard]] auto
asComposite(Source const & gaussian)
{
    using Scalar = typename std::remove_cvref_t<decltype(gaussian.mean())>::Scalar;
    auto space = internal::unposedSpace(gaussian.space());
    auto cov = gaussian.covarianceLower().eval();
    cov = gaussian.covarianceLower().template selfadjointView<Eigen::Lower>();
    internal::turnVectorRows<false, void>(gaussian.space(), gaussian.mean(), cov);
    return GaussianParams<decltype(space), Scalar>{std::move(space), gaussian.mean().eval(), std::move(cov)};
}

/** \ingroup Distributions
 * \returns \a gaussian with the one block of its space that is the Composite of the blocks of \a Pose turned into
 * \a Pose, the inverse of asComposite(): the same mean, and the covariance with each vector's differences turned from
 * its own coordinates into the pose's differences by \f$ C^{-1} \f$, \f$ \hat{R}^T \f$ in the local frame
 * (docs/guide/groups.md, question 10).
 *
 * It is how a prior over a pose is given in each vector's own coordinates: a Gaussian over the Composite, by
 * independent() or with cross-covariances, then asPose<Pose>(). It is first order, as asComposite() says.
 */
template <internal::IsPoseGroup Pose, typename Source>
    requires internal::HasGaussianMoments<Source>
[[nodiscard]] auto
asPose(Source const & gaussian)
{
    using Space = std::remove_cvref_t<decltype(gaussian.space())>;
    using Scalar = typename std::remove_cvref_t<decltype(gaussian.mean())>::Scalar;
    static_assert(
        internal::countBlocks<internal::UnposedOf<Pose>, Space>() == 1,
        "asPose<Pose>() turns the one block of the space that is the Composite of the pose's blocks, as "
        "asComposite() leaves it, into the pose; the space has none of them, or more than one"
    );
    auto space = internal::posedSpace<Pose>(gaussian.space());
    auto cov = gaussian.covarianceLower().eval();
    cov = gaussian.covarianceLower().template selfadjointView<Eigen::Lower>();
    internal::turnVectorRows<true, Pose>(space, gaussian.mean(), cov);
    return GaussianParams<decltype(space), Scalar>{std::move(space), gaussian.mean().eval(), std::move(cov)};
}

/** \ingroup Distributions
 * \returns the product density of \a parts, Gaussians over siblings, as one over the Composite of their spaces: the
 * means side by side and the covariances block-diagonal (docs/guide/groups.md, question 2). The name is
 * CategoricalParams::independent()'s. Parts that are not independent are put together by inserting one into the
 * other by a model, insert(), which forms their cross-covariance.
 */
template <typename... Parts>
    requires(sizeof...(Parts) > 0 && (internal::HasGaussianMoments<Parts> && ...))
[[nodiscard]] auto
independent(Parts const &... parts)
{
    using Scalar = std::common_type_t<typename std::remove_cvref_t<decltype(parts.mean())>::Scalar...>;
    using Space = Composite<std::remove_cvref_t<decltype(parts.space())>...>;
    auto space = Space{parts.space()...};
    auto mean = internal::uninitialized<ValueVector<Space, Scalar>>();
    mean.resize(valueDimension(space));
    auto cov = internal::uninitialized<DifferenceMatrix<Space, Space, Scalar>>();
    cov.setZero(differenceDimension(space), differenceDimension(space));
    Eigen::Index value = 0;
    Eigen::Index difference = 0;
    (
        [&] {
            Eigen::Index const n = parts.mean().size();
            Eigen::Index const d = parts.covarianceLower().rows();
            mean.segment(value, n) = parts.mean().template cast<Scalar>();
            cov.block(difference, difference, d, d) =
                parts.covarianceLower().template cast<Scalar>().template selfadjointView<Eigen::Lower>();
            value += n;
            difference += d;
        }(),
        ...
    );
    return GaussianParams<Space, Scalar>{std::move(space), std::move(mean), std::move(cov)};
}

/** \ingroup Distributions
 * \returns the Markov combination of \a a and \a b, Gaussians over poses that share a rotation, as one over their
 * Join: the rotation's marginal from \a a, and each input's other blocks conditionally independent of the other's
 * given the rotation (\ref Dawid1993 "Dawid and Lauritzen (1993)"), which is the composition
 * \f$ a \triangleright b \f$ of \ref Jirousek2011 "Jiroušek (2011)" when the two disagree on the rotation
 * (docs/guide/groups.md, question 2).
 *
 * Over the differences, with \f$ \phi \f$ the rotation's and \f$ \rho_a \f$, \f$ \rho_b \f$ the others', \f$ b \f$'s
 * are regressed on its rotation, \f$ \rho_b = B \phi + e \f$, and that regression is taken with \f$ a \f$'s \f$ \phi
 * \f$. It is exact when the two rotation means are equal. Otherwise \f$ b \f$ is first expressed about \f$ a \f$'s
 * rotation mean, \f$ \delta^* = \hat{R}_a \boxminus \hat{R}_b \f$, by its reset Jacobian, to first order, and its
 * other blocks' mean moves by its regression on the rotation, \f$ B \delta^* \f$. Taking apart and putting back is not
 * lossless: the join of two marginals has no covariance between the inputs' blocks given the rotation. Inserting by
 * a model, insert(), forms it. Poses whose size is known only at run time are not joined.
 */
template <typename A, typename B>
    requires internal::HasGaussianMoments<A> && internal::HasGaussianMoments<B>
[[nodiscard]] auto
join(A const & a, B const & b)
{
    using PA = std::remove_cvref_t<decltype(a.space())>;
    using PB = std::remove_cvref_t<decltype(b.space())>;
    static_assert(
        internal::IsPoseGroup<PA> && internal::IsPoseGroup<PB>,
        "join() puts Gaussians over poses that share a rotation together over their Join; independent() puts "
        "siblings together"
    );
    using Joined = Join<PA, PB>;
    static_assert(FixedSizeSpace<Joined>, "join() takes poses whose size is known at compile time");
    using Scalar = std::common_type_t<
        typename std::remove_cvref_t<decltype(a.mean())>::Scalar,
        typename std::remove_cvref_t<decltype(b.mean())>::Scalar>;
    using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    constexpr int Rv = PA::RotationValueDimension;
    constexpr int Rd = PA::RotationDifferenceDimension;
    PA const & pa = a.space();
    PB const & pb = b.space();

    // b expressed about a's rotation mean: its mean moved by delta*, and its covariance by the reset Jacobian, with
    // the mean of its differences then -delta*.
    ValueVector<PB, Scalar> const bMean = b.mean().template cast<Scalar>();
    Eigen::Matrix<Scalar, Rv, 1> const aRotation = a.mean().template head<Rv>().template cast<Scalar>();
    Eigen::Matrix<Scalar, Rv, 1> const bRotation = bMean.template head<Rv>();
    DifferenceVector<PB, Scalar> star = DifferenceVector<PB, Scalar>::Zero();
    star.template head<Rd>() = Emrys::minus(pb.rotation(), aRotation, bRotation);
    ValueVector<PB, Scalar> const moved = Emrys::plus(pb, bMean, star);
    DifferenceMatrix<PB, PB, Scalar> const reset = Emrys::resetJacobian(pb, bMean, star);
    DifferenceMatrix<PB, PB, Scalar> const bCov =
        b.covarianceLower().template cast<Scalar>().template selfadjointView<Eigen::Lower>();
    Matrix const s = reset * bCov * reset.transpose();

    // b's other differences given its rotation's: rho_b = c + B phi + e, with c = B delta*.
    Eigen::Index const nb = s.rows() - Rd;
    Matrix const sRotation = s.topLeftCorner(Rd, Rd);
    Matrix const sCross = s.bottomLeftCorner(nb, Rd);
    Matrix const gain = sRotation.ldlt().solve(sCross.transpose()).transpose();
    Matrix const residual = s.bottomRightCorner(nb, nb) - gain * sCross.transpose();
    DifferenceVector<PB, Scalar> shift = DifferenceVector<PB, Scalar>::Zero();
    shift.tail(nb) = gain * star.template head<Rd>();
    ValueVector<PB, Scalar> const bJoined = Emrys::plus(pb, moved, shift);

    // The joint in the order of a's rows and then b's other rows.
    DifferenceMatrix<PA, PA, Scalar> const aCov =
        a.covarianceLower().template cast<Scalar>().template selfadjointView<Eigen::Lower>();
    Eigen::Index const na = aCov.rows() - Rd;
    Eigen::Index const total = aCov.rows() + nb;
    Matrix joint = Matrix::Zero(total, total);
    joint.topLeftCorner(aCov.rows(), aCov.rows()) = aCov;
    Matrix const bOnA = gain * aCov.topRows(Rd);
    joint.bottomLeftCorner(nb, aCov.rows()) = bOnA;
    joint.topRightCorner(aCov.rows(), nb) = bOnA.transpose();
    joint.bottomRightCorner(nb, nb) = gain * aCov.topLeftCorner(Rd, Rd) * gain.transpose() + residual;

    // Into the Join's order: the rotation, a's vectors, b's vectors, a's children, b's children.
    constexpr int N = PA::VectorDimension;
    Eigen::Index const aVectors = pa.vectorCount() * N;
    Eigen::Index const bVectors = pb.vectorCount() * N;
    Eigen::Index const aChildRows = na - aVectors;
    Eigen::Index const bChildRows = nb - bVectors;
    Eigen::Index const aChildValues = valueDimension(pa) - Rv - aVectors;
    Eigen::Index const bChildValues = valueDimension(pb) - Rv - bVectors;
    auto rows = Eigen::VectorXi{total};
    Eigen::Index next = 0;
    auto const take = [&](Eigen::Index start, Eigen::Index count) {
        for (Eigen::Index i = 0; i < count; ++i)
        {
            rows(next++) = static_cast<int>(start + i);
        }
    };
    take(0, Rd);
    take(Rd, aVectors);
    take(Rd + na, bVectors);
    take(Rd + aVectors, aChildRows);
    take(Rd + na + bVectors, bChildRows);
    auto const joined = Joined{};
    ValueVector<Joined, Scalar> mean;
    mean << aRotation, a.mean().segment(Rv, aVectors).template cast<Scalar>(), bJoined.segment(Rv, bVectors),
        a.mean().segment(Rv + aVectors, aChildValues).template cast<Scalar>(),
        bJoined.segment(Rv + bVectors, bChildValues);
    DifferenceMatrix<Joined, Joined, Scalar> const cov = joint(rows, rows);
    return GaussianParams<Joined, Scalar>{joined, std::move(mean), cov};
}

}  // namespace Emrys
