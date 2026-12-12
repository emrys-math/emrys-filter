#pragma once

/** \file
 * The split of a %Gaussian into a mixture along the columns of a root of its covariance
 * (decisions.md [splitting-hooks]): splitAlongRoot(), whose children MixtureParams::split() takes, the
 * UnivariateSplit concept that each column's split meets, and the library's, splits::Binomial, of
 * \ref Raitoharju2015 "Raitoharju, Ali-Löytty, and Piché (2015)". Read Mixture.h first.
 */

#include <cmath>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <type_traits>
#include <utility>

#include <Eigen/Core>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

/** \defgroup Splits Splits
 * \ingroup Distributions
 *
 * A univariate split divides a unit normal into \f$ m \f$ normal children of variance \f$ 1/m \f$
 * each, child \f$ k \f$ of them with a weight and a mean, its offset, and keeps the parent's moments:
 * the weights sum to one, the offsets' weighted mean is zero, and their weighted second moment is
 * \f$ 1 - 1/m \f$, the variance the children's own leaves to their spread. splitAlongRoot() applies one
 * along each column of a root of a %Gaussian's covariance, and its children have the parent's mean
 * and covariance whatever split meets those three conditions (decisions.md [splitting-hooks]).
 *
 * The children's variance fixes how a count reduces a nonlinearity: along a direction whose
 * curvature is \f$ \lambda \f$, children of variance \f$ 1/m \f$ have curvature \f$ \lambda / m \f$,
 * which is what splitCounts() assumes in choosing the counts. A split of the user's own meets the
 * UnivariateSplit concept, which checks its members; that it keeps the moments, the concept cannot
 * check, and a test of the user's own does, with the sums above for each count it is used with.
 * The library's is splits::Binomial, whose density approaches the parent's as the count grows.
 */

/** \ingroup Splits
 * A univariate split (see \ref Splits): <tt>split.logWeight(m, k)</tt>, the log of the weight of child
 * \a k of \a m, and <tt>split.offset(m, k)</tt>, its mean in the parent's standard deviations, for
 * \f$ 0 \le k < m \f$, each child having variance \f$ 1/m \f$. A count of one is never asked for:
 * that child is the parent.
 */
template <typename S>
concept UnivariateSplit = std::copy_constructible<S> && requires(S const & split, Eigen::Index m, Eigen::Index k) {
    { split.logWeight(m, k) } -> std::convertible_to<double>;
    { split.offset(m, k) } -> std::convertible_to<double>;
};

/** \ingroup Splits
 * \brief The univariate splits, each made by its factory (decisions.md [policy-factories]): binomial().
 */
namespace splits
{

/** \ingroup Splits
 * \brief The binomial split of \ref Raitoharju2015 "Raitoharju, Ali-Löytty, and Piché (2015)", eqs.
 * 19 and 44–46: child \f$ k \f$ of \f$ m \f$, from zero, has the binomial weight
 * \f$ \binom{m-1}{k} 2^{1-m} \f$ and the offset \f$ (2k - m + 1)/\sqrt{m} \f$.
 *
 * The offsets are the standardized binomial distribution of \f$ m - 1 \f$ fair trials scaled by
 * \f$ \sqrt{(m - 1)/m} \f$, so with the children's variance \f$ 1/m \f$ the mixture has unit variance,
 * and neighbouring children are \f$ 2/\sqrt{m} \f$ apart, as close as two of variance \f$ 1/m \f$
 * can be while their equal mixture stays unimodal (the paper's Appendix 1, \f$ m = \sigma^2 + 1 \f$).
 * As \f$ m \f$ grows, the mixture's distribution function converges uniformly to the parent's and its
 * density converges too (the paper's eq. 26).
 */
struct Binomial
{
    /** \returns the log of \f$ \binom{m-1}{k} 2^{1-m} \f$, the weight of child \a k of \a m */
    [[nodiscard]] double
    logWeight(Eigen::Index m, Eigen::Index k) const
    {
        EMRYS_FILTER_ASSERT(m >= 1 && k >= 0 && k < m && "child k of m counts from zero");
        using std::log;
        Eigen::Index const trials = m - 1;
        Eigen::Index const fewer = k < trials - k ? k : trials - k;
        double logChoose = 0;
        for (Eigen::Index j = 1; j <= fewer; ++j)
        {
            logChoose += log(double(trials - fewer + j) / double(j));
        }
        return logChoose - double(trials) * log(2.0);
    }

    /** \returns \f$ (2k - m + 1)/\sqrt{m} \f$, the mean of child \a k of \a m in the parent's standard
     * deviations
     */
    [[nodiscard]] double
    offset(Eigen::Index m, Eigen::Index k) const
    {
        EMRYS_FILTER_ASSERT(m >= 1 && k >= 0 && k < m && "child k of m counts from zero");
        using std::sqrt;
        return double(2 * k - m + 1) / sqrt(double(m));
    }
};

/** \ingroup Splits
 * \returns the binomial split of \ref Raitoharju2015 "Raitoharju, Ali-Löytty, and Piché (2015)"
 */
[[nodiscard]] constexpr Binomial
binomial()
{
    return {};
}

}  // namespace splits

/** \ingroup Splits
 * The count of children along each column of a root, which splitAlongRoot() takes: a vector of
 * Eigen::Index over the differences of \a Space_, bounded as they are.
 */
template <Space Space_>
using SplitCounts = Eigen::Matrix<
    Eigen::Index,
    valueDimensionAtCompileTime<DifferenceSpace<Space_>>,
    1,
    Eigen::ColMajor,
    maxValueDimensionAtCompileTime<DifferenceSpace<Space_>>,
    1>;

namespace internal
{

/** The children of a %Gaussian split along a root (see splitAlongRoot()), computed one at a time:
 * child \a l's digits in the mixed radix of the counts pick a child of each column's split.
 */
template <Space Space_, RealScalar Scalar_, typename Split>
class RootSplitChildren
{
public:

    using MomentsType = Moments<Space_, Scalar_>;                       ///< a child's mean and covariance
    using VectorType = typename MomentsType::VectorType;                ///< a value
    using MatrixType = typename MomentsType::MatrixType;                ///< a matrix over differences
    using DifferenceType = typename MomentsType::DifferenceVectorType;  ///< a difference

    /** The children of the %Gaussian with mean \a mean in \a space, whose covariance has the root
     * \a root, split along each column by \a split into the number of children \a counts gives.
     */
    RootSplitChildren(Space_ space, VectorType mean, MatrixType root, SplitCounts<Space_> counts, Split split)
        : m_space{std::move(space)}
        , m_mean{std::move(mean)}
        , m_root{std::move(root)}
        , m_counts{std::move(counts)}
        , m_split{std::move(split)}
    {
        EMRYS_FILTER_ASSERT(
            m_root.rows() == m_root.cols() && m_root.cols() == m_counts.size()
            && "the root is square over the differences, with a count per column"
        );
        Eigen::Index const n = m_root.cols();
        m_size = 1;
        for (Eigen::Index i = 0; i < n; ++i)
        {
            EMRYS_FILTER_ASSERT(m_counts(i) >= 1 && "every column has at least one child");
            m_size *= m_counts(i);
        }
        // The children's covariance, the parent's with each column's variance divided by its count.
        MatrixType scaled = m_root;
        for (Eigen::Index i = 0; i < n; ++i)
        {
            scaled.col(i) /= Eigen::numext::sqrt(Scalar_(m_counts(i)));
        }
        m_covariance = scaled * scaled.transpose();
    }

    /** \brief An iterator over the children, which computes each as it is read. */
    class iterator
    {
    public:

        using value_type = std::pair<Scalar_, MomentsType>;  ///< a child's log relative weight and moments
        using difference_type = std::ptrdiff_t;              ///< a distance between children
        using iterator_concept = std::forward_iterator_tag;  ///< a forward iterator

        iterator() = default;

        /** An iterator at child \a l of \a children. */
        iterator(RootSplitChildren const * children, Eigen::Index l)
            : m_children{children}
            , m_l{l}
        {}

        /** \returns the child, computed */
        [[nodiscard]] value_type
        operator*() const
        {
            return m_children->child(m_l);
        }

        /** Steps to the next child. */
        iterator &
        operator++()
        {
            ++m_l;
            return *this;
        }

        /** Steps to the next child, returning the iterator as it was. */
        iterator
        operator++(int)
        {
            iterator const before = *this;
            ++m_l;
            return before;
        }

        /** Equal at the same child of the same children. */
        [[nodiscard]] bool
        operator==(iterator const &) const = default;

    private:

        RootSplitChildren const * m_children = nullptr;  ///< the children
        Eigen::Index m_l = 0;                            ///< the child
    };

    /** \returns the number of children, the product of the counts */
    [[nodiscard]] Eigen::Index
    size() const
    {
        return m_size;
    }

    /** \returns an iterator at the first child */
    [[nodiscard]] iterator
    begin() const
    {
        return {this, 0};
    }

    /** \returns an iterator past the last child */
    [[nodiscard]] iterator
    end() const
    {
        return {this, m_size};
    }

    /** \returns child \a l's log-weight relative to the parent's and its moments */
    [[nodiscard]] std::pair<Scalar_, MomentsType>
    child(Eigen::Index l) const
    {
        EMRYS_FILTER_ASSERT(l >= 0 && l < m_size && "l is a child");
        Eigen::Index const n = m_root.cols();
        DifferenceType offsets = DifferenceType::Zero(n);
        Scalar_ logWeight = 0;
        Eigen::Index rest = l;
        for (Eigen::Index i = 0; i < n; ++i)
        {
            Eigen::Index const m = m_counts(i);
            Eigen::Index const k = rest % m;
            rest /= m;
            if (m > 1)
            {
                logWeight += Scalar_(m_split.logWeight(m, k));
                offsets(i) = Scalar_(m_split.offset(m, k));
            }
        }
        DifferenceType const step = m_root * offsets;
        return {logWeight, MomentsType{Emrys::plus(m_space, m_mean, step), m_covariance}};
    }

private:

    EMRYS_FILTER_NO_UNIQUE_ADDRESS Space_ m_space;  ///< the parent's space
    VectorType m_mean;                              ///< the parent's mean
    MatrixType m_root;                              ///< the root the split runs along
    MatrixType m_covariance;                        ///< every child's covariance
    SplitCounts<Space_> m_counts;                   ///< the children along each column
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Split m_split;   ///< each column's split
    Eigen::Index m_size = 1;                        ///< the number of children
};

}  // namespace internal

/** \ingroup Splits
 * \returns the children of \a parent, a GaussianParams or anything with its \c space(), \c mean(), and
 * \c covarianceLower(), split along each column \f$ a_i \f$ of \a root, a root of its covariance
 * \f$ P = A A^T \f$, into \f$ m_i \f$ children by \a split, the binomial split by default: a range of
 * (log relative weight, Moments) pairs, as MixtureParams::split() takes them, one per element of the
 * Cartesian product of each column's children (decisions.md [splitting-hooks]).
 *
 * The child that takes child \f$ k_i \f$ along each column has mean \f$ \mu \boxplus A s \f$ with
 * \f$ s_i \f$ that child's offset, covariance \f$ A \, \mathrm{diag}(1/m_i) A^T \f$, and the product of
 * the children's weights, so the children have the parent's mean and covariance (\ref Raitoharju2015
 * "Raitoharju, Ali-Löytty, and Piché (2015)", eqs. 20–25, where \f$ A = T (\Sigma + I)^{1/2} \f$). A
 * column with a count of one is not split. Any root serves, and the choice is the split's: a
 * Cholesky factor splits along its columns, and \f$ L V \f$, with \f$ V \f$ the eigenvectors of
 * \f$ L^T H L \f$ for a Hessian \f$ H \f$, along the directions that splitCounts() chooses counts for.
 * In a space with a plus() of its own the offset is applied by it, and the children's covariance stays
 * in the parent's tangent space, which is exact in a vector space and a first-order approximation on a
 * manifold.
 *
 * The children are computed as they are read, from a copy of the parent's mean and the root, so the
 * range may outlive \a parent and allocates nothing in a bounded space. There are \f$ \prod_i m_i \f$
 * of them.
 *
 * \code
 * mixture.split(i, Emrys::splitAlongRoot(mixture[i].component, root, counts));
 * \endcode
 *
 * \sa splitCounts(), MixtureParams::split(), \ref Splits
 */
template <typename Parent, typename RootDerived, typename CountsDerived, typename Split = splits::Binomial>
[[nodiscard]] auto
splitAlongRoot(
    Parent const & parent,
    Eigen::MatrixBase<RootDerived> const & root,
    Eigen::MatrixBase<CountsDerived> const & counts,
    Split split = {}
)
{
    static_assert(
        UnivariateSplit<Split>,
        "a univariate split gives split.logWeight(m, k) and split.offset(m, k), the log-weight and mean of child k "
        "of m, each of variance 1/m"
    );
    using SpaceType = std::remove_cvref_t<decltype(parent.space())>;
    using Scalar = typename Parent::Scalar;
    using Children = internal::RootSplitChildren<SpaceType, Scalar, Split>;
    if constexpr (UnivariateSplit<Split>)
    {
        typename Children::MatrixType rootCopy{root};
        SplitCounts<SpaceType> countsCopy{counts};
        return Children{parent.space(), parent.mean(), std::move(rootCopy), std::move(countsCopy), std::move(split)};
    }
}

}  // namespace Emrys
