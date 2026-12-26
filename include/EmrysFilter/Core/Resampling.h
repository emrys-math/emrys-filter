#pragma once

/** \file
 * The resamplers: function objects that draw ancestors in proportion to weights, which
 * ParticleSet::resample() and the Resample upkeep action call. Multinomial, stratified,
 * systematic, and residual resampling, sequentially or under an execution policy, with the
 * Resampler and ResamplerUnder concepts; the regularized resampler; and a resampler made by
 * resampler() from a choice of parents, by ancestors or by offspring counts, and a function per child,
 * with its named arguments offspring(), readsStates(), writesWeights(), and writesKernels()
 * (decisions.md [resampler-shape]). Read ChiSquared.h next.
 */

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <random>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <EmrysFilter/Core/Execution.h>
#include <EmrysFilter/Core/Macros.h>

namespace Emrys
{

/** \defgroup Resamplers Resamplers
 * \ingroup Core
 *
 * A resampler is a function object called as \c r(weights, ancestors, rng). It
 * fills every element of \a ancestors with an index into \a weights, drawn so
 * that index \c i is chosen in proportion to \c weights[i]. \a weights are
 * nonnegative linear weights with a positive sum; they need not be normalized.
 * Zero-weight indices are never chosen. \a ancestors may be any length. The library's resamplers take
 * weights in a standard floating-point type, so a set in an autodiff scalar cannot be resampled by them.
 *
 * The four resamplers are the ones \ref Hol2006 "Hol, Schön, and Gustafsson (2006)" compare;
 * \ref Arulampalam2002 "Arulampalam et al. (2002)" describe their place in a particle filter.
 * All four invert the cumulative sum of the weights at a set of positions in [0, 1), and differ
 * only in how the positions are drawn (internal::invertCumulative()).
 *
 * A resampler that needs storage sized by the counts, as resamplers::Multinomial and
 * resamplers::Residual do, also takes it: \c r(weights, ancestors, rng, scratch) with \a scratch a
 * <tt>std::span\<Scalar\></tt> of at least <tt>weights.size() + ancestors.size()</tt> elements it
 * may use freely (ResamplerWithScratch). ParticleSet::resample() keeps that scratch and passes it,
 * so such a resampler allocates nothing there, while its three-argument form allocates what it
 * needs (see \ref Allocation). resamplers::Stratified and resamplers::Systematic need none.
 *
 * Each also runs under an execution policy as \c r(policy, weights, ancestors, rng) (see
 * \ref Execution). The draws stay sequential, in the order the sequential form takes them; the
 * cumulative sum is then a scan under the policy and each ancestor a binary search into it. The
 * sum is the one collective operation that \ref Murray2016 "Murray, Lee, and Jacob (2016)" find
 * these resamplers need in parallel. The ancestors are Sequential's but for rounding at the
 * boundaries between particles, except that resamplers::Multinomial leaves them in the order of
 * its draws rather than sorted, which is the same draw of ancestors. resamplers::Residual's ancestors are
 * not sorted under any policy: its deterministic copies come first, then the remainder's.
 *
 * A resampler may also do more than copy its ancestors (decisions.md [resampler-shape]). resampler() makes one from
 * a choice of parents and a function per child, as measurementModel() makes a model from a function and named
 * arguments. The parents are chosen by a resampler above, an ancestor per child, or by offspring(), a count of
 * children per parent, the counts of \ref Douc2005 "Douc, Cappé, and Moulines (2005)", §2, laid out by a scan so
 * that the children of a parent are adjacent and the number of children follows from the counts. The function
 * per child, if given, writes each child from its parent: its value, and with writesWeights() its weight and with
 * writesKernels() its kernel, into one output, as a model's function writes its value and its Jacobian. Without
 * one, each child is a copy of its parent with weight \f$ 1/M \f$, which is what the resamplers above make.
 *
 * \code
 * // Splits each particle whose box is wider than a tenth into 2^d boxes, each a child.
 * auto const refine = Emrys::resampler(
 *     Emrys::offspring([](auto const & states, auto const & weights, auto counts) { ... }, Emrys::readsStates()),
 *     [](auto const & parent, Eigen::Index rank, Eigen::Index count, auto & child) { ... },
 *     Emrys::writesWeights(), Emrys::writesKernels());
 * \endcode
 *
 * resamplers::regularized() is the resampler of the regularized particle filter, which moves each child by a draw
 * from the kernel of the set it was drawn from.
 *
 * \sa ParticleSet::resample()
 */

/** \ingroup Resamplers
 * Requirements on a resampler for scalar type \a Scalar and random generator \a G.
 */
template <typename R, typename Scalar, typename G>
concept Resampler = requires(R const & r, std::span<Scalar const> weights, std::span<Eigen::Index> ancestors, G & rng) {
    r(weights, ancestors, rng);
};

/** \ingroup Resamplers
 * A Resampler that also takes scratch, called as \c r(weights, ancestors, rng, scratch) with
 * \a scratch a <tt>std::span\<Scalar\></tt> of at least <tt>weights.size() + ancestors.size()</tt>
 * elements. ParticleSet::resample() calls a resampler this way if it can, with scratch it keeps.
 */
template <typename R, typename Scalar, typename G>
concept ResamplerWithScratch = Resampler<R, Scalar, G>
                            && requires(
                                   R const & r,
                                   std::span<Scalar const> weights,
                                   std::span<Eigen::Index> ancestors,
                                   G & rng,
                                   std::span<Scalar> scratch
                            ) { r(weights, ancestors, rng, scratch); };

/** \ingroup Resamplers
 * A Resampler that also runs under the execution policy \a P, called as
 * \c r(policy, weights, ancestors, rng). ParticleSet::resample() under a policy calls a resampler
 * this way if it can, and as a plain Resampler otherwise.
 */
template <typename R, typename P, typename Scalar, typename G>
concept ResamplerUnder =
    ExecutionPolicy<P>
    && requires(R const & r, P && policy, std::span<Scalar const> weights, std::span<Eigen::Index> ancestors, G & rng) {
           r(std::forward<P>(policy), weights, ancestors, rng);
       };

namespace internal
{

/** \returns a uniform draw from [0, 1). Guards against std::uniform_real_distribution returning 1. */
template <std::floating_point Scalar, std::uniform_random_bit_generator G>
[[nodiscard]] Scalar
uniform01(G & rng)
{
    auto uniform = std::uniform_real_distribution<Scalar>{Scalar(0), Scalar(1)};
    return std::min(uniform(rng), std::nextafter(Scalar(1), Scalar(0)));
}

/** Fills \a ancestors by inverting the cumulative weights at positions \c u(j),
 * which must be nondecreasing in [0, 1). Zero-weight indices are never chosen. The walk stops at
 * the last positive weight rather than at the weights' sum, so NaN weights still give ancestors in
 * range when the assertions are compiled out [value-preconditions].
 */
template <typename Scalar, typename Positions>
void
invertCumulative(std::span<Scalar const> weights, std::span<Eigen::Index> ancestors, Positions u)
{
    EMRYS_FILTER_ASSERT(!weights.empty());
    Scalar total = 0;
    std::size_t lastPositive = 0;
    for (std::size_t i = 0; i < weights.size(); ++i)
    {
        EMRYS_FILTER_ASSERT(weights[i] >= Scalar(0) && "weights must be nonnegative");
        total += weights[i];
        if (weights[i] > Scalar(0))
        {
            lastPositive = i;
        }
    }
    EMRYS_FILTER_ASSERT(total > Scalar(0) && "weights must have a positive sum");

    std::size_t i = 0;
    Scalar cumulative = weights[0];
    for (std::size_t j = 0; j < ancestors.size(); ++j)
    {
        Scalar const position = u(j) * total;
        while (i < lastPositive && position >= cumulative)
        {
            cumulative += weights[++i];
        }
        ancestors[j] = Eigen::Index(i);
    }
}

/** invertCumulative() under \a policy, with \a u(j) a pure function of \c j, since the positions
 * are read in any order. The cumulative weights are a cumulativeSum() and each ancestor the
 * first index whose cumulative weight exceeds its position, which is what the sequential walk
 * finds. Under Sequential it is invertCumulative().
 */
template <ExecutionPolicy P, typename Scalar, typename Positions>
void
invertCumulative(P && policy, std::span<Scalar const> weights, std::span<Eigen::Index> ancestors, Positions const & u)
{
    if constexpr (isSequential<P>)
    {
        invertCumulative(weights, ancestors, u);
    }
    else
    {
        EMRYS_FILTER_ASSERT(!weights.empty());
        Eigen::Index const count = Eigen::Index(weights.size());
        auto cumulative = scratchVector<Scalar>(policy, weights.size());
        cumulativeSum(policy, weights, std::span<Scalar>{cumulative});
        // The last positive weight, or -1 for none, as the largest index of each range's.
        Eigen::Index const foundPositive = reduceRanges(
            policy,
            count,
            [&](Eigen::Index begin, Eigen::Index length) {
                Eigen::Index last = -1;
                for (Eigen::Index i = begin; i < begin + length; ++i)
                {
                    EMRYS_FILTER_ASSERT(weights[std::size_t(i)] >= Scalar(0) && "weights must be nonnegative");
                    if (weights[std::size_t(i)] > Scalar(0))
                    {
                        last = i;
                    }
                }
                return last;
            },
            [](Eigen::Index a, Eigen::Index b) {
                return b >= 0 ? b : a;
            }
        );
        Scalar const total = cumulative.back();
        EMRYS_FILTER_ASSERT(foundPositive >= 0 && total > Scalar(0) && "weights must have a positive sum");
        // With none positive, as when every weight is NaN, the ancestors are the first index, as
        // the sequential walk leaves them, rather than -1.
        Eigen::Index const lastPositive = std::max(foundPositive, Eigen::Index{0});
        forEachIndex(std::forward<P>(policy), Eigen::Index(ancestors.size()), [&](Eigen::Index j) {
            Scalar const position = u(std::size_t(j)) * total;
            auto const above = std::upper_bound(cumulative.begin(), cumulative.end(), position);
            ancestors[std::size_t(j)] = std::min(Eigen::Index(above - cumulative.begin()), lastPositive);
        });
    }
}

/** \returns \a count uniform draws from [0, 1) with \a rng, in order, as uniform01() draws them,
 * in scratch for \a policy (see scratchVector()).
 */
template <std::floating_point Scalar, typename P, std::uniform_random_bit_generator G>
[[nodiscard]] auto
uniforms01(P const & policy, std::size_t count, G & rng)
{
    auto draws = scratchVector<Scalar>(policy, count);
    std::ranges::generate(draws, [&] {
        return uniform01<Scalar>(rng);
    });
    return draws;
}

}  // namespace internal

/** \ingroup Resamplers
 * \brief The named argument that an offspring function reads the particles' states, made by readsStates().
 */
struct ReadsStates
{};

/** \ingroup NamedArguments
 * \returns the named argument of offspring() that its function reads the particles' states, taken first, as a
 * matrix of columns: <tt>g(states, weights, counts)</tt>
 */
[[nodiscard]] constexpr ReadsStates
readsStates()
{
    return {};
}

/** \ingroup Resamplers
 * \brief The named argument that a resampler's function per child writes the child's weight, made by
 * writesWeights().
 */
struct WritesWeights
{};

/** \ingroup NamedArguments
 * \returns the named argument of resampler() that its function per child writes the child's log-weight,
 * <tt>logWeight(child)</tt>. Without it every child weighs \f$ 1/M \f$.
 */
[[nodiscard]] constexpr WritesWeights
writesWeights()
{
    return {};
}

/** \ingroup Resamplers
 * \brief The named argument that a resampler's function per child writes the child's kernel, made by
 * writesKernels().
 */
struct WritesKernels
{};

/** \ingroup NamedArguments
 * \returns the named argument of resampler() that its function per child writes the child's kernel,
 * <tt>kernel(child)</tt>, which a set with a kernel per particle has (DiagonalKernels, FullKernels). Without it each
 * child keeps its parent's kernel.
 */
[[nodiscard]] constexpr WritesKernels
writesKernels()
{
    return {};
}

/** \ingroup Resamplers
 * \brief A choice of parents by the number of children each has, made by offspring().
 *
 * \tparam G             the function that writes the counts
 * \tparam ReadsStates_  whether it reads the particles' states, readsStates()
 */
template <typename G, bool ReadsStates_ = false>
struct Offspring
{
    static constexpr bool FunctionReadsStates = ReadsStates_;  ///< whether the function reads the states

    G function;  ///< writes the counts
};

/** \ingroup Resamplers
 * \returns the choice of parents by \a function, which writes how many children each particle has, the offspring
 * counts of \ref Douc2005 "Douc, Cappé, and Moulines (2005)", §2: <tt>g(weights, counts)</tt>, or
 * <tt>g(weights, counts, rng)</tt> where it draws, told apart by their number of arguments. \c weights is a
 * <tt>std::span\<Scalar const\></tt> of the normalized linear weights and \c counts a
 * <tt>std::span\<Eigen::Index\></tt> of one count per particle, each at least zero, which sum to at least one. The
 * children of a parent are adjacent, in the parents' order, so their number is the counts' sum.
 */
template <typename G>
[[nodiscard]] constexpr Offspring<std::remove_cvref_t<G>>
offspring(G && function)
{
    return {std::forward<G>(function)};
}

/** \ingroup Resamplers
 * \returns offspring() whose \a function also reads the particles' states, first:
 * <tt>g(states, weights, counts)</tt> or <tt>g(states, weights, counts, rng)</tt>, with \c states a matrix whose
 * columns are the particles' values
 */
template <typename G>
[[nodiscard]] constexpr Offspring<std::remove_cvref_t<G>, true>
offspring(G && function, ReadsStates)
{
    return {std::forward<G>(function)};
}

namespace internal
{

/** The function per child of a resampler that has none: each child is a copy of its parent. */
struct CopiesParents
{};

/** Whether \a T is an Offspring. */
template <typename T>
inline constexpr bool isOffspring = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename G, bool ReadsStates>
inline constexpr bool isOffspring<Offspring<G, ReadsStates>>{true};
/// \endcond

/** Whether \a T is a named argument of resampler(). */
template <typename T>
concept ResamplerArgument =
    std::same_as<std::remove_cvref_t<T>, WritesWeights> || std::same_as<std::remove_cvref_t<T>, WritesKernels>
    || std::same_as<std::remove_cvref_t<T>, Batched>;

/** How many of \a Arguments are \a T. */
template <typename T, typename... Arguments>
inline constexpr std::size_t countOf = (std::size_t(std::same_as<std::remove_cvref_t<Arguments>, T>) + ... + 0);

/** The size of batched() among \a arguments, or the default batch size without it. */
template <typename... Arguments>
[[nodiscard]] constexpr Eigen::Index
batchSizeOf(Arguments const &... arguments)
{
    Eigen::Index size = defaultBatchSize;
    (
        [&] {
            if constexpr (std::same_as<Arguments, Batched>)
            {
                size = arguments.size;
            }
        }(),
        ...
    );
    return size;
}

}  // namespace internal

/** \ingroup Resamplers
 * \brief A resampler made by resampler(): a choice of parents and a function per child (decisions.md
 * [resampler-shape]).
 *
 * ParticleSet::resample() runs it: the parents first, by \a Parents_, a resampler that chooses an ancestor per
 * child or an Offspring; then, if \a Child_ is a function, it once per child. Each child starts as a copy of its
 * parent, with its value, its kernel, and a log-weight of \f$ -\log M \f$, and the function writes what it
 * declares. It is called in one of four forms, told apart by their number of arguments:
 *
 * - <tt>f(parent, child)</tt>,
 * - <tt>f(parent, child, rng)</tt>, where it draws,
 * - <tt>f(parent, rank, count, child)</tt>, where it reads the child's place among its parent's \c count children,
 *   \c rank from zero, and
 * - <tt>f(parent, rank, count, child, rng)</tt>.
 *
 * \c parent is read through <tt>value(parent)</tt>, <tt>logWeight(parent)</tt>, its normalized log-weight, and, in
 * a set with a kernel per particle, <tt>kernel(parent)</tt>; \c child is written through <tt>value(child)</tt>,
 * and with writesWeights() <tt>logWeight(child)</tt> and with writesKernels() <tt>kernel(child)</tt>. Given
 * batched(), the function is called with batches, \c parents and \c children, whose column \c j is child \c j's,
 * read and written through <tt>values()</tt>, <tt>logWeights()</tt>, and <tt>kernel(batch, j)</tt>, and \c ranks
 * and \c counts spans, as a model's batched function is (decisions.md [batched-functions]).
 *
 * \tparam Parents_        the resampler of the ancestors, or an Offspring
 * \tparam Child_          the function per child, or internal::CopiesParents for none
 * \tparam WritesWeights_  whether the function writes the children's weights, writesWeights()
 * \tparam WritesKernels_  whether it writes their kernels, writesKernels()
 * \tparam Batched_        whether it takes the children in batches, batched()
 */
template <
    typename Parents_,
    typename Child_ = internal::CopiesParents,
    bool WritesWeights_ = false,
    bool WritesKernels_ = false,
    bool Batched_ = false>
class ComposedResampler
{
public:

    /** The choice of parents. */
    using ParentsType = Parents_;
    /** The function per child. */
    using ChildType = Child_;

    static constexpr bool ByOffspring = internal::isOffspring<Parents_>;  ///< whether the parents come by counts
    static constexpr bool HasChild = !std::is_same_v<Child_, internal::CopiesParents>;  ///< whether a function runs
    static constexpr bool ChildWritesWeights = WritesWeights_;  ///< whether the function writes the weights
    static constexpr bool ChildWritesKernels = WritesKernels_;  ///< whether the function writes the kernels
    static constexpr bool ChildIsBatched = Batched_;            ///< whether the function takes batches

    /** The resampler of \a parents and \a child, whose batches hold at most \a batchSize children. */
    template <typename P, typename C>
    constexpr ComposedResampler(P && parents, C && child, Eigen::Index batchSize)
        : m_parents(std::forward<P>(parents))
        , m_child(std::forward<C>(child))
        , m_batchSize{batchSize}
    {}

    /** \returns the choice of parents */
    [[nodiscard]] constexpr Parents_ const &
    parents() const noexcept
    {
        return m_parents;
    }

    /** \returns the function per child */
    [[nodiscard]] constexpr Child_ const &
    child() const noexcept
    {
        return m_child;
    }

    /** \returns the most children a batched function is given in one call */
    [[nodiscard]] constexpr Eigen::Index
    batchSize() const noexcept
    {
        return m_batchSize;
    }

private:

    Parents_ m_parents;                             ///< the choice of parents
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Child_ m_child;  ///< the function per child
    Eigen::Index m_batchSize;                       ///< the most children of one batched call
};

/** \ingroup Resamplers
 * \returns the resampler whose parents are chosen by \a parents, a resampler such as resamplers::systematic() or an
 * offspring(), each child a copy of its parent with weight \f$ 1/M \f$
 */
template <typename P>
    requires(!internal::ResamplerArgument<P>)
[[nodiscard]] constexpr ComposedResampler<std::remove_cvref_t<P>>
resampler(P && parents)
{
    return {std::forward<P>(parents), internal::CopiesParents{}, internal::defaultBatchSize};
}

/** \ingroup Resamplers
 * \returns the resampler whose parents are chosen by \a parents and whose children are written by \a child, with
 * the named arguments \a arguments: writesWeights(), writesKernels(), and batched(), each at most once (see
 * ComposedResampler)
 */
template <typename P, typename C, typename... Arguments>
    requires(!internal::ResamplerArgument<P> && !internal::ResamplerArgument<C>)
[[nodiscard]] constexpr auto
resampler(P && parents, C && child, Arguments &&... arguments)
{
    static_assert(
        (internal::ResamplerArgument<Arguments> && ...),
        "resampler() takes the parents, a function per child, then writesWeights(), writesKernels(), and batched()"
    );
    static_assert(
        internal::countOf<WritesWeights, Arguments...> <= 1 && internal::countOf<WritesKernels, Arguments...> <= 1
            && internal::countOf<Batched, Arguments...> <= 1,
        "resampler() takes each named argument at most once"
    );
    return ComposedResampler<
        std::remove_cvref_t<P>,
        std::remove_cvref_t<C>,
        internal::countOf<WritesWeights, Arguments...> == 1,
        internal::countOf<WritesKernels, Arguments...> == 1,
        internal::countOf<Batched, Arguments...> == 1>{
        std::forward<P>(parents),
        std::forward<C>(child),
        internal::batchSizeOf(std::remove_cvref_t<Arguments>(arguments)...)
    };
}

namespace internal
{

/** Whether \a T is a ComposedResampler. */
template <typename T>
inline constexpr bool isComposedResampler = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Parents, typename Child, bool W, bool K, bool B>
inline constexpr bool isComposedResampler<ComposedResampler<Parents, Child, W, K, B>>{true};
/// \endcond

/** Whether \a R chooses its parents by offspring(), so that its counts give the number of children. */
template <typename R>
inline constexpr bool resamplesByOffspring = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Parents, typename Child, bool W, bool K, bool B>
inline constexpr bool resamplesByOffspring<ComposedResampler<Parents, Child, W, K, B>>{isOffspring<Parents>};
/// \endcond

}  // namespace internal

/** \ingroup Resamplers
 * \brief The resamplers, each made by its factory (decisions.md [policy-factories]): multinomial(),
 * stratified(), systematic(), and residual(), which choose the ancestors, and regularized(), which moves the
 * children too. The types beside them name a resampler where a
 * type is needed.
 */
namespace resamplers
{

/** \ingroup Resamplers
 * \brief Draws each ancestor independently. Highest variance; mainly a reference.
 *
 * The resampling of the bootstrap filter of \ref Gordon1993 "Gordon, Salmond, and Smith (1993)":
 * \f$ M \f$ independent uniforms, sorted, invert the cumulative weights.
 */
struct Multinomial
{
    /** Fills \a ancestors with indices into \a weights, each drawn independently in proportion
     * to its weight, using \a rng, sorting the draws in \a scratch, which has at least as many
     * elements as \a ancestors.
     */
    template <std::floating_point Scalar, std::uniform_random_bit_generator G>
    void
    operator()(
        std::span<Scalar const> weights,
        std::span<Eigen::Index> ancestors,
        G & rng,
        std::span<Scalar> scratch
    ) const
    {
        EMRYS_FILTER_ASSERT(scratch.size() >= ancestors.size() && "the scratch must hold a draw per ancestor");
        auto const positions = scratch.first(ancestors.size());
        std::ranges::generate(positions, [&] {
            return internal::uniform01<Scalar>(rng);
        });
        std::ranges::sort(positions);
        internal::invertCumulative(weights, ancestors, [&](std::size_t j) {
            return positions[j];
        });
    }

    /** As the form with scratch, allocating the scratch for the draws. */
    template <std::floating_point Scalar, std::uniform_random_bit_generator G>
    void
    operator()(std::span<Scalar const> weights, std::span<Eigen::Index> ancestors, G & rng) const
    {
        auto positions = std::vector<Scalar>(ancestors.size());
        (*this)(weights, ancestors, rng, std::span<Scalar>{positions});
    }

    /** As the sequential form, under \a policy: the uniforms are drawn as it draws them but not
     * sorted, so each ancestor is the inversion of its own draw, and the ancestors come in the
     * order of the draws. Under Sequential it is the sequential form.
     */
    template <ExecutionPolicy P, std::floating_point Scalar, std::uniform_random_bit_generator G>
    void
    operator()(P && policy, std::span<Scalar const> weights, std::span<Eigen::Index> ancestors, G & rng) const
    {
        if constexpr (internal::isSequential<P>)
        {
            (*this)(weights, ancestors, rng);
        }
        else
        {
            auto const positions = internal::uniforms01<Scalar>(policy, ancestors.size(), rng);
            internal::invertCumulative(std::forward<P>(policy), weights, ancestors, [&](std::size_t j) {
                return positions[j];
            });
        }
    }
};

/** \ingroup Resamplers
 * \returns the multinomial resampler, Multinomial
 */
[[nodiscard]] constexpr Multinomial
multinomial()
{
    return {};
}

/** \ingroup Resamplers
 * \brief Draws one uniform in each of \a M equal strata of [0, 1).
 *
 * Stratified sampling as \ref Kitagawa1996 "Kitagawa (1996)" applies it to the Monte Carlo
 * filter, as given in \ref Douc2005 "Douc, Cappé, and Moulines (2005)", §2.3: position \f$ j \f$ is
 * \f$ (j + u_j) / M \f$ with independent \f$ u_j \f$.
 */
struct Stratified
{
    /** Fills \a ancestors with indices into \a weights, one drawn in each stratum of [0, 1),
     * using \a rng.
     */
    template <std::floating_point Scalar, std::uniform_random_bit_generator G>
    void
    operator()(std::span<Scalar const> weights, std::span<Eigen::Index> ancestors, G & rng) const
    {
        Scalar const m = Scalar(ancestors.size());
        internal::invertCumulative(weights, ancestors, [&](std::size_t j) {
            return (Scalar(j) + internal::uniform01<Scalar>(rng)) / m;
        });
    }

    /** As the sequential form, under \a policy, with the uniforms drawn first in stratum order,
     * as the sequential form draws them. Under Sequential it is the sequential form.
     */
    template <ExecutionPolicy P, std::floating_point Scalar, std::uniform_random_bit_generator G>
    void
    operator()(P && policy, std::span<Scalar const> weights, std::span<Eigen::Index> ancestors, G & rng) const
    {
        if constexpr (internal::isSequential<P>)
        {
            (*this)(weights, ancestors, rng);
        }
        else
        {
            Scalar const m = Scalar(ancestors.size());
            auto const offsets = internal::uniforms01<Scalar>(policy, ancestors.size(), rng);
            internal::invertCumulative(std::forward<P>(policy), weights, ancestors, [&](std::size_t j) {
                return (Scalar(j) + offsets[j]) / m;
            });
        }
    }
};

/** \ingroup Resamplers
 * \returns the stratified resampler, Stratified
 */
[[nodiscard]] constexpr Stratified
stratified()
{
    return {};
}

/** \ingroup Resamplers
 * \brief Uses one uniform offset for \a M evenly spaced positions in [0, 1).
 *
 * Index \c i is chosen either floor or ceil of \f$ M w_i / \sum w \f$ times. Low
 * variance and cheap; the usual default.
 *
 * The systematic resampling of \ref Carpenter1999 "Carpenter, Clifford, and Fearnhead (1999)",
 * as given in \ref Douc2005 "Douc, Cappé, and Moulines (2005)", §2.4, who credit Carpenter et al.;
 * \ref Arulampalam2002 "Arulampalam et al. (2002)", §V-A, credit
 * \ref Kitagawa1996 "Kitagawa (1996)" instead: position \f$ j \f$ is \f$ (j + u) / M \f$ with one
 * uniform \f$ u \f$ for all.
 */
struct Systematic
{
    /** Fills \a ancestors with indices into \a weights at \f$ M \f$ evenly spaced positions
     * offset by one uniform draw from \a rng.
     */
    template <std::floating_point Scalar, std::uniform_random_bit_generator G>
    void
    operator()(std::span<Scalar const> weights, std::span<Eigen::Index> ancestors, G & rng) const
    {
        Scalar const m = Scalar(ancestors.size());
        Scalar const offset = internal::uniform01<Scalar>(rng);
        internal::invertCumulative(weights, ancestors, [&](std::size_t j) {
            return (Scalar(j) + offset) / m;
        });
    }

    /** As the sequential form, under \a policy. Under Sequential it is the sequential form. */
    template <ExecutionPolicy P, std::floating_point Scalar, std::uniform_random_bit_generator G>
    void
    operator()(P && policy, std::span<Scalar const> weights, std::span<Eigen::Index> ancestors, G & rng) const
    {
        Scalar const m = Scalar(ancestors.size());
        Scalar const offset = internal::uniform01<Scalar>(rng);
        internal::invertCumulative(std::forward<P>(policy), weights, ancestors, [&](std::size_t j) {
            return (Scalar(j) + offset) / m;
        });
    }
};

/** \ingroup Resamplers
 * \returns the systematic resampler, Systematic, the usual default
 */
[[nodiscard]] constexpr Systematic
systematic()
{
    return {};
}

/** \ingroup Resamplers
 * \brief Chooses index \c i floor(\f$ M w_i / \sum w \f$) times deterministically,
 * then draws the remainder with \a Inner from the fractional parts.
 *
 * Residual resampling (\ref Liu1998 "Liu and Chen (1998)"), as given in
 * \ref Douc2005 "Douc, Cappé, and Moulines (2005)", §2.2, equations (4) and (5): the integer parts are
 * deterministic, and only the \f$ M - \sum_i \lfloor M w_i / \sum w \rfloor \f$ remaining
 * ancestors are random. \a Inner draws them (decisions.md [residual-remainder]):
 * - Stratified, the default: by Douc et al., §3.3, stratified sampling of the remainder can only lower
 *   the conditional variance against the multinomial remainder.
 * - Multinomial: the remainder of Liu and Chen's definition, which Douc et al. give.
 * - Systematic: residual systematic resampling, after \ref Bolic2004 "Bolić, Djurić, and Hong (2004)".
 */
template <typename Inner = Stratified>
struct Residual
{
    Inner fractional{};  ///< the resampler for the remainder, applied to the fractional parts

    /** Fills \a ancestors with floor(\f$ M w_i / \sum w \f$) copies of each index \c i, then
     * draws the rest with #fractional from the fractional parts, using \a rng. The fractional parts
     * are kept in \a scratch, which has at least <tt>weights.size() + ancestors.size()</tt>
     * elements; what follows them is #residual's scratch, if it takes any.
     */
    template <std::floating_point Scalar, std::uniform_random_bit_generator G>
    void
    operator()(
        std::span<Scalar const> weights,
        std::span<Eigen::Index> ancestors,
        G & rng,
        std::span<Scalar> scratch
    ) const
    {
        EMRYS_FILTER_ASSERT(
            scratch.size() >= weights.size() + ancestors.size()
            && "the scratch must hold a fraction per weight and a draw per ancestor"
        );
        Scalar total = 0;
        for (Scalar const & w : weights)
        {
            EMRYS_FILTER_ASSERT(w >= Scalar(0) && "weights must be nonnegative");
            total += w;
        }
        EMRYS_FILTER_ASSERT(total > Scalar(0) && "weights must have a positive sum");

        Scalar const m = Scalar(ancestors.size());
        auto const fractions = scratch.first(weights.size());
        std::size_t out = 0;
        for (std::size_t i = 0; i < weights.size(); ++i)
        {
            Scalar const expected = m * weights[i] / total;
            Scalar const copies = std::floor(expected);
            fractions[i] = expected - copies;
            // Converting a negative or NaN count to std::size_t is undefined, so it takes no copies.
            std::size_t const count = copies > Scalar(0) ? std::size_t(copies) : 0;
            std::size_t const taken = std::min(count, ancestors.size() - out);
            std::ranges::fill_n(ancestors.begin() + std::ptrdiff_t(out), std::ptrdiff_t(taken), Eigen::Index(i));
            out += taken;
        }
        if (out < ancestors.size())
        {
            if constexpr (ResamplerWithScratch<Inner, Scalar, G>)
            {
                fractional(
                    std::span<Scalar const>{fractions},
                    ancestors.subspan(out),
                    rng,
                    scratch.subspan(weights.size())
                );
            }
            else
            {
                fractional(std::span<Scalar const>{fractions}, ancestors.subspan(out), rng);
            }
        }
    }

    /** As the form with scratch, allocating the scratch. */
    template <std::floating_point Scalar, std::uniform_random_bit_generator G>
    void
    operator()(std::span<Scalar const> weights, std::span<Eigen::Index> ancestors, G & rng) const
    {
        auto scratch = std::vector<Scalar>(weights.size() + ancestors.size());
        (*this)(weights, ancestors, rng, std::span<Scalar>{scratch});
    }

    /** As the sequential form, under \a policy: the total is a reduction, each index's copies and
     * fraction a for-each, and the copies are placed by a scan of their counts. The remainder is
     * drawn by #fractional under \a policy if it runs under one. Under Sequential it is the
     * sequential form.
     */
    template <ExecutionPolicy P, std::floating_point Scalar, std::uniform_random_bit_generator G>
    void
    operator()(P && policy, std::span<Scalar const> weights, std::span<Eigen::Index> ancestors, G & rng) const
    {
        if constexpr (internal::isSequential<P>)
        {
            (*this)(weights, ancestors, rng);
        }
        else
        {
            Eigen::Index const count = Eigen::Index(weights.size());
            Scalar const total = internal::reduceRanges(
                policy,
                count,
                [&](Eigen::Index begin, Eigen::Index length) {
                    Scalar sum = 0;
                    for (Scalar const & w : weights.subspan(std::size_t(begin), std::size_t(length)))
                    {
                        EMRYS_FILTER_ASSERT(w >= Scalar(0) && "weights must be nonnegative");
                        sum += w;
                    }
                    return sum;
                },
                [](Scalar a, Scalar b) {
                    return a + b;
                }
            );
            EMRYS_FILTER_ASSERT(total > Scalar(0) && "weights must have a positive sum");

            Scalar const m = Scalar(ancestors.size());
            auto fractions = internal::scratchVector<Scalar>(policy, weights.size());
            auto ends = internal::scratchVector<Eigen::Index>(policy, weights.size());
            internal::forEachIndex(policy, count, [&](Eigen::Index i) {
                Scalar const expected = m * weights[std::size_t(i)] / total;
                Scalar const copies = std::floor(expected);
                fractions[std::size_t(i)] = expected - copies;
                // As in the sequential form, a negative or NaN count takes no copies.
                ends[std::size_t(i)] = copies > Scalar(0) ? Eigen::Index(copies) : 0;
            });
            internal::cumulativeSum(policy, std::span<Eigen::Index const>{ends}, std::span<Eigen::Index>{ends});
            Eigen::Index const size = Eigen::Index(ancestors.size());
            internal::forEachIndex(policy, count, [&](Eigen::Index i) {
                Eigen::Index const begin = i == 0 ? 0 : ends[std::size_t(i - 1)];
                // The parents past the last slot have no children there: fill_n() takes a negative count as none.
                std::ranges::fill_n(
                    ancestors.begin() + std::min(begin, size),
                    std::min(ends[std::size_t(i)], size) - begin,
                    i
                );
            });
            std::size_t const out = std::size_t(std::min(ends.back(), size));
            if (out < ancestors.size())
            {
                auto const remainder = std::span<Scalar const>{fractions};
                if constexpr (ResamplerUnder<Inner, P, Scalar, G>)
                {
                    fractional(std::forward<P>(policy), remainder, ancestors.subspan(out), rng);
                }
                else
                {
                    fractional(remainder, ancestors.subspan(out), rng);
                }
            }
        }
    }
};

/** \ingroup Resamplers
 * \returns the residual resampler, a Residual drawing the remainder with \a inner: Stratified by
 * default, or multinomial() or systematic()
 */
template <typename Inner = Stratified>
[[nodiscard]] constexpr Residual<Inner>
residual(Inner inner = {})
{
    return {std::move(inner)};
}

/** \ingroup Resamplers
 * \brief Draws the ancestors with \a Inner, then moves each child by a draw from its parent's kernel: the
 * resampling of the regularized particle filter.
 *
 * The regularized particle filter of \ref Musso2001 "Musso, Oudjane, and Le Gland (2001)", as given in
 * \ref Arulampalam2002 "Arulampalam et al. (2002)", §V-B3, Algorithm 6: the children are drawn from the
 * kernel density estimate of the weighted set, rather than from its particles. In a set with a shared kernel the
 * kernel is the set's kdeBandwidth() before the draw, Silverman's rule unless one is stored, which for a
 * %Gaussian kernel is Musso et al.'s optimal bandwidth with the effective sample size for the count; in a set
 * with a kernel per particle it is the parent's own. Each child keeps its parent's kernel, and the moves are added
 * in the tangent space and normalized. In a Rao-Blackwellized state each child keeps its parent's %Gaussian over
 * the rest, as \ref He2019 "He, Khedher, and Spreij (2019)" keep each moved parameter's Kalman filter
 * (decisions.md [resampler-shape]).
 *
 * The normals are drawn in the children's order, after the ancestors, so that the draws under a policy are
 * Sequential's.
 */
template <typename Inner = Systematic>
struct Regularized
{
    Inner inner{};  ///< the resampler of the ancestors
};

/** \ingroup Resamplers
 * \returns the regularized resampler, a Regularized drawing the ancestors with \a inner (Systematic by default)
 */
template <typename Inner = Systematic>
[[nodiscard]] constexpr Regularized<Inner>
regularized(Inner inner = {})
{
    return {std::move(inner)};
}

}  // namespace resamplers

namespace internal
{

/** Whether \a T is a resamplers::Regularized. */
template <typename T>
inline constexpr bool isRegularized = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Inner>
inline constexpr bool isRegularized<resamplers::Regularized<Inner>>{true};
/// \endcond

}  // namespace internal

/** \ingroup Resamplers
 * Whether ParticleSet::resample() takes \a R with scalar \a Scalar and generator \a G: a Resampler, a
 * resamplers::Regularized of one, or a ComposedResampler, whose parts are checked where it runs (decisions.md
 * [resampler-shape]).
 */
template <typename R, typename Scalar, typename G>
concept ParticleSetResampler =
    Resampler<R, Scalar, G> || internal::isComposedResampler<R> || internal::isRegularized<R>;

}  // namespace Emrys
