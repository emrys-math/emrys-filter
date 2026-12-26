#pragma once

/** \file
 * The forms of the covariances that points have about themselves, their kernels: SharedKernel, DiagonalKernels, and
 * FullKernels for the particles of a ParticleSet (decisions.md [resampler-shape]), and NoKernel, SharedKernel, and
 * KernelPerCell for the cells of a PointGrid (decisions.md [rb-point-mass]). Read ParticleSet.h next.
 */

#include <type_traits>

namespace Emrys
{

/** \ingroup Distributions
 * \brief One kernel for every point: the bandwidth of a ParticleSet's kernel density estimate, if it has one, which is
 * a set's default (decisions.md [resampler-shape]), or the covariance that every cell of a PointGrid has about its
 * center.
 */
struct SharedKernel
{};

/** \ingroup Distributions
 * \brief The kernels of a ParticleSet whose particles each have one, a covariance about the particle with no
 * correlation between differences, held as its variances, one per difference: the spread of a box along each axis,
 * as a lattice's cells have (decisions.md [resampler-shape]).
 */
struct DiagonalKernels
{};

/** \ingroup Distributions
 * \brief The kernels of a ParticleSet whose particles each have one, a covariance of its own about the particle
 * (decisions.md [resampler-shape]).
 */
struct FullKernels
{};

/** \ingroup Distributions
 * \brief The cells of a PointGrid have no covariance about their centers, so each is a point mass: a grid's default.
 */
struct NoKernel
{};

/** \ingroup Distributions
 * \brief Each cell of a PointGrid has a covariance of its own about its center, as cells of different sizes do.
 */
struct KernelPerCell
{};

namespace internal
{

/** SharedKernel, DiagonalKernels, or FullKernels. */
template <typename K>
concept KernelForm =
    std::is_same_v<K, SharedKernel> || std::is_same_v<K, DiagonalKernels> || std::is_same_v<K, FullKernels>;

/** NoKernel, SharedKernel, or KernelPerCell. */
template <typename K>
concept GridKernelForm =
    std::is_same_v<K, NoKernel> || std::is_same_v<K, SharedKernel> || std::is_same_v<K, KernelPerCell>;

}  // namespace internal

}  // namespace Emrys
