#pragma once

/** \file
 * asComposite() and asPose<>(), which turn a Gaussian over a space with a PoseGroup into one over the Composite of
 * the pose's blocks and back (docs/guide/groups.md, question 10). Read Gaussian.h first.
 */

#include <cstddef>
#include <type_traits>
#include <utility>

#include <Eigen/Core>

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/PoseGroup.h>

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
template <typename R, typename... Vectors>
[[nodiscard]] Composite<R, Vectors...>
poseBlocksOf(PoseGroup<R, Vectors...> const & pose)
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

/** Turns, in the full symmetric \a cov, the rows and columns of each vector of each pose of \a space, its children's
 * included, whose first value and difference are at \a valueStart and \a differenceStart in \a mean and \a cov: by
 * the pose's rotation matrix at \a mean, or by its transpose when \a Back is set.
 */
template <bool Back, typename S, typename Mean, typename Cov>
void
turnVectorRowsAt(S const & space, Mean const & mean, Cov & cov, Eigen::Index valueOffset, Eigen::Index differenceOffset)
{
    using Scalar = typename Cov::Scalar;
    forEachPose(
        space,
        [&](auto const & pose, Eigen::Index valueStart, Eigen::Index differenceStart) {
            using Pose = std::remove_cvref_t<decltype(pose)>;
            constexpr int Size = Pose::VectorDimension;
            constexpr int Rv = Pose::RotationValueDimension;
            constexpr int Rd = Pose::RotationDifferenceDimension;
            Eigen::Matrix<Scalar, Rv, 1> const rotation = mean.template segment<Rv>(valueStart);
            Eigen::Matrix<Scalar, Size, Size> turn;
            pose.turn(rotation, turn);
            if constexpr (Back)
            {
                turn.transposeInPlace();
            }
            Eigen::Index const count = pose.vectorCount();
            for (Eigen::Index i = 0; i < count; ++i)
            {
                Eigen::Index const row = differenceStart + Rd + i * Size;
                cov.middleRows(row, Size) = (turn * cov.middleRows(row, Size)).eval();
            }
            for (Eigen::Index i = 0; i < count; ++i)
            {
                Eigen::Index const row = differenceStart + Rd + i * Size;
                cov.middleCols(row, Size) = (cov.middleCols(row, Size) * turn.transpose()).eval();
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

}  // namespace internal

/** \ingroup Distributions
 * \returns \a gaussian over the space with each PoseGroup in it turned into the Composite of the pose's blocks: the
 * same mean, and the covariance with each vector's rows turned from the pose's local frame into the vector's own
 * coordinates, the parent frame (docs/guide/groups.md, question 10).
 *
 * The rotation's rows are the same right-side steps in both spaces, so with \f$ \hat{R} \f$ the rotation at the mean
 * the covariance is \f$ T P T^T \f$ for \f$ T = \mathrm{blockdiag}(I, \hat{R}, \dots, \hat{R}) \f$, the
 * cross-covariances between the vectors and with the rotation included. That is first order as a statement about the
 * distribution: a vector moves by \f$ \hat{R} \, V(\phi) \, \rho \f$, and \f$ V(\phi) = I \f$ only at \f$ \phi = 0
 * \f$. The exact Gaussian over the vectors in their own coordinates is the conditional given the rotation,
 * conditional<Rotation>(). asPose<>() turns the result back, exactly at the same mean, since \f$ T \f$ is invertible.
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
 * \a Pose, the inverse of asComposite(): the same mean, and the covariance with each vector's rows turned from its
 * own coordinates into the pose's local frame by \f$ \hat{R}^T \f$ (docs/guide/groups.md, question 10).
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

}  // namespace Emrys
