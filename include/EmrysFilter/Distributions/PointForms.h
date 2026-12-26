#pragma once

/** \file
 * What a form of the %Gaussian gives a Rao-Blackwellized state whose points hold it (decisions.md
 * [rao-blackwellized-core], [gaussian-forms]): internal::PointForm for the covariance, square-root, and U-D forms,
 * which names what the form stores beside its mean, the same form over another space, and the steps a filter takes with
 * what is stored alone: conditioning the rest on the sampled block, taking the rest's marginal, and merging several
 * into one; and SplitOrder, the order of the rows in which a propagation's factors are conditioned with no second
 * factorization. An information form has no PointForm. Everything here is in `internal`. Read Conditionals.h next.
 */

#include <cmath>
#include <expected>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>

#include <Eigen/Cholesky>

#include <EmrysFilter/Core/Cholesky.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Core/Triangularization.h>
#include <EmrysFilter/Core/UdFactorization.h>
#include <EmrysFilter/Core/Weights.h>
#include <EmrysFilter/Distributions/Component.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/Roots.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/Statistics.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/Subspace.h>

namespace Emrys::internal
{

template <typename Form>
struct PointForm;

/** How the rest of a state depends on its sampled block under a joint %Gaussian: a factor of the
 * block's covariance, for drawing the block; the gain \f$ G = P_{rp} P_{pp}^{+} \f$, by which a
 * draw's offset from the block's mean moves the rest's mean; and the rest's covariance given the
 * block, \f$ P_{rr} - G P_{pr} \f$, as the form of the joint %Gaussian holds one (PointForm).
 */
template <typename Factor, typename Gain, typename Spread>
struct SampledConditioning
{
    Factor factor;  ///< \f$ F \f$ with \f$ F F^T = P_{pp} \f$, for drawing the block
    Gain gain;      ///< \f$ G = P_{rp} P_{pp}^{+} \f$
    Spread spread;  ///< \f$ P_{rr} - G P_{pr} \f$, the rest's covariance given the block, as the form holds it
};

/** How a state's rest and its sampled block are drawn under a joint %Gaussian in which they are independent, as a step
 * that moves each by itself leaves them: a factor of the block's covariance, which every point shares, and the rest's
 * covariance, which the draw leaves as it is, with no gain.
 */
template <typename Factor, typename Spread>
struct IndependentConditioning
{
    Factor const & factor;  ///< \f$ F \f$ with \f$ F F^T = P_{pp} \f$, for drawing the block; it outlives this
    Spread spread;          ///< \f$ P_{rr} \f$, the rest's covariance
};

/** The rest's covariance of a joint %Gaussian whose sampled block is known exactly, as a static
 * block's is after a propagation that does not write it: the rest's own block of the joint
 * covariance, with no conditioning to do.
 */
template <typename Spread>
struct RestMarginal
{
    Spread spread;  ///< \f$ P_{rr} \f$, as the form holds it
};

/** The matrix types of the conditioning of the rest on the sampled block, in \a Scalar, under the BlockSplit
 * \a Split, typed by the blocks' bounds.
 */
template <typename Split, typename Scalar>
struct SplitMatrices
{
    /// the block's types
    using SampledMoments = Moments<typename Split::SampledSpace, Scalar>;
    /// the rest's types
    using RestMoments = Moments<typename Split::RestSpace, Scalar>;
    /// over the block's differences
    using SampledMatrix = typename SampledMoments::MatrixType;
    /// over the rest's differences
    using RestMatrix = typename RestMoments::MatrixType;

    static constexpr int P = SampledMoments::DifferenceDimensionAtCompileTime;        ///< the block's differences
    static constexpr int PMax = SampledMoments::MaxDifferenceDimensionAtCompileTime;  ///< a bound on them
    static constexpr int R = RestMoments::DifferenceDimensionAtCompileTime;           ///< the rest's differences
    static constexpr int RMax = RestMoments::MaxDifferenceDimensionAtCompileTime;     ///< a bound on them

    /// the block's differences by the rest's
    using SampledRest = MatrixOf<Scalar, P, R, PMax, RMax>;
    /// the rest's differences by the block's
    using Gain = MatrixOf<Scalar, R, P, RMax, PMax>;

    /// the rest's differences by the whole state's
    using RestRows = MatrixOf<Scalar, R, sizeSum<P, R>, RMax, sizeSum<PMax, RMax>>;

    /// the block's differences by the whole state's
    using SampledRows = MatrixOf<Scalar, P, sizeSum<P, R>, PMax, sizeSum<PMax, RMax>>;
};

/** The order of the rows of a propagation's factors that a whole state has: every row where it is. */
struct StateOrder
{
    /** Leaves \a matrix, with a row per difference of the state, as it is. */
    template <typename Matrix>
    void
    orderRows(Matrix & /*matrix*/) const
    {}

    /** Leaves the covariance \a matrix over the state's differences as it is. */
    template <typename Matrix>
    void
    orderSymmetric(Matrix & /*matrix*/) const
    {}
};

/** The order of the rows of a propagation's factors in which a triangular factor of the whole state's covariance holds
 * the conditioning of the rest on the block that \a Split samples: the block's rows first when \a SampledFirst, as a
 * lower-triangular root needs, and last otherwise, as the U-D factors need, with the rest's in order beside them.
 */
template <bool SampledFirst, typename Split>
class SplitOrder
{
public:

    /** The order of \a split, which must outlive it. */
    explicit SplitOrder(Split const & split)
        : m_split{split}
    {}

    /** \returns whether the state has its rows in this order already */
    [[nodiscard]] bool
    isStates() const
    {
        return m_split.get().sampledDifferenceRows().start
            == (SampledFirst ? Eigen::Index(0) : m_split.get().restDifferenceIndices().size());
    }

    /** Puts the rows of \a matrix, one per difference of the state, in this order. */
    template <typename Matrix>
    void
    orderRows(Matrix & matrix) const
    {
        if (isStates())
        {
            return;
        }
        using Types = SplitMatrices<Split, typename Matrix::Scalar>;
        constexpr int Cols = Matrix::ColsAtCompileTime;
        BlockRows const sampled = m_split.get().sampledDifferenceRows();
        auto const & rest = m_split.get().restDifferenceIndices();
        Eigen::Index const p = sampled.size;
        Eigen::Index const r = rest.size();
        Eigen::Index const cols = matrix.cols();
        Matrix const source = matrix;
        blockOf<Types::P, Cols>(matrix, SampledFirst ? 0 : r, 0, p, cols) =
            blockOf<Types::P, Cols>(source, sampled.start, 0, p, cols);
        auto ordered = blockOf<Types::R, Cols>(matrix, SampledFirst ? p : 0, 0, r, cols);
        if (sampled.start == 0 || sampled.start == r)
        {
            // The rest's rows are together, so they are copied as a block of their size.
            ordered = blockOf<Types::R, Cols>(source, sampled.start == 0 ? p : 0, 0, r, cols);
        }
        else
        {
            ordered = source(rest, Eigen::placeholders::all);
        }
    }

    /** Puts the rows and the columns of \a matrix, a covariance over the state's differences with both its triangles,
     * in this order.
     */
    template <typename Matrix>
    void
    orderSymmetric(Matrix & matrix) const
    {
        if (isStates())
        {
            return;
        }
        orderRows(matrix);
        matrix.transposeInPlace();
        orderRows(matrix);
    }

private:

    std::reference_wrapper<Split const> m_split;  ///< the split
};

/** A whole state's propagation in the form \a Form_, which holds factors: its mean, in the state's order, and its
 * factors in the SplitOrder that PointForm::orderOf() gives, for PointForm::conditionOrdered() alone. It is no
 * \a Form_, whose factors are in the state's order.
 */
template <typename Form_>
class SplitPropagation
{
public:

    /// the form
    using Form = Form_;

    /** The propagation whose mean and factors \a whole holds, its factors in the split's order. */
    explicit SplitPropagation(Form whole)
        : m_whole{std::move(whole)}
    {}

    /** \returns the mean, in the state's order */
    [[nodiscard]] typename Form::VectorType const &
    mean() const
    {
        return m_whole.mean();
    }

    /** \returns the factors, in the split's order */
    [[nodiscard]] auto const &
    orderedSpread() const
    {
        return PointForm<Form>::spreadOf(m_whole);
    }

private:

    Form m_whole;  ///< the mean and the factors
};

/** \returns the SampledConditioning of the joint covariance \a cov over the whole state, split by
 * \a split. A singular block covariance, as a noiseless block has, is inverted where it is not
 * zero.
 *
 * The conditional %Gaussian of internal::conditionMoments() with the block as the given
 * coordinates, factored so that the Rao-Blackwellized particle filter's propagation
 * (\ref Schon2005 "Schön, Gustafsson, and Nordlund (2005)", §IV) can draw the block and
 * condition the rest on every particle with one factorization, which gives both the block's
 * factor, as defaultRoot() gives it, and the gain. A block that is not positive definite takes a second, a pivoted one.
 */
template <typename Split, typename CovDerived>
[[nodiscard]] auto
sampledConditioning(Split const & split, Eigen::MatrixBase<CovDerived> const & cov)
{
    using Types = SplitMatrices<Split, typename CovDerived::Scalar>;
    using SampledMatrix = typename Types::SampledMatrix;
    using RestMatrix = typename Types::RestMatrix;
    BlockRows const rows = split.sampledDifferenceRows();
    auto const & rest = split.restDifferenceIndices();
    SampledMatrix const sampled = blockOf<Types::P, Types::P>(cov, rows.start, rows.start, rows.size, rows.size);
    // Typed by the blocks' bounds: evaluating an indexed view would give an unbounded matrix.
    typename Types::SampledRest const sampledRest = cov(Eigen::seqN(rows.start, rows.size), rest);
    auto const conditioningBy = [&](SampledMatrix factor, typename Types::Gain gain) {
        RestMatrix restCov = cov(rest, rest);
        restCov -= multiply(gain, sampledRest);
        internal::symmetrize(restCov);
        return SampledConditioning{std::move(factor), std::move(gain), std::move(restCov)};
    };
    auto const cholesky = CholeskyFactorization<SampledMatrix>{sampled};
    if (cholesky.isPositiveDefinite())
    {
        return conditioningBy(cholesky.lower(), cholesky.template transposedSolve<typename Types::Gain>(sampledRest));
    }
    auto const ldlt = Eigen::LDLT<SampledMatrix>{sampled};
    return conditioningBy(pivotedRoot(ldlt), transposedSolve<typename Types::Gain>(ldlt, sampledRest));
}

/** \returns the RestMarginal of the joint covariance \a cov over the whole state, split by \a split:
 * its rest's block, symmetrized
 */
template <typename Split, typename CovDerived>
[[nodiscard]] auto
restMarginal(Split const & split, Eigen::MatrixBase<CovDerived> const & cov)
{
    using RestMatrix = typename SplitMatrices<Split, typename CovDerived::Scalar>::RestMatrix;
    auto const & rest = split.restDifferenceIndices();
    RestMatrix restCov = cov(rest, rest);
    internal::symmetrize(restCov);
    return RestMarginal<RestMatrix>{std::move(restCov)};
}

/** \returns the log-density at an \a offset from the mean of the %Gaussian whose covariance has the triangular root
 * \a factor in \a Triangle, or NumericError::NotPositiveDefinite where the root has a zero on its diagonal
 */
template <Eigen::UpLoType Triangle, typename Factor, typename Offset>
[[nodiscard]] std::expected<typename Factor::Scalar, NumericError>
rootLogDensity(Eigen::MatrixBase<Factor> const & factor, Eigen::MatrixBase<Offset> const & offset)
{
    using Scalar = typename Factor::Scalar;
    if ((factor.diagonal().array() == Scalar(0)).any())
    {
        return std::unexpected{NumericError::NotPositiveDefinite};
    }
    typename Offset::PlainObject whitened = offset;
    solveInPlace(factor.derived().template triangularView<Triangle>(), whitened);
    return Scalar(-0.5) * (scalarFromCount<Scalar>(offset.size()) * log2Pi<Scalar>() + whitened.squaredNorm())
         - factor.diagonal().array().abs().log().sum();
}

/** What the points of a Rao-Blackwellized state hold beside their means in the form \a Form of the %Gaussian: its
 * \c Spread, the covariance or its factors, and the steps that read it alone. Declared for the forms a point may hold,
 * the covariance form, the square-root form, and the U-D form. The information forms have none (decisions.md
 * [rao-blackwellized-core]): the update of one with no information has no likelihood to weight its point by, and
 * several have no merge.
 */
template <typename Form>
struct PointForm;

/** The covariance form: a point holds the covariance itself. */
template <Space Space_, RealScalar Scalar_>
struct PointForm<GaussianParams<Space_, Scalar_>>
{
    /// the form
    using Form = GaussianParams<Space_, Scalar_>;
    /// the covariance, of which the lower triangle is read
    using Spread = typename Form::MatrixType;

    /// the same form over \a Other
    template <Space Other>
    using Over = GaussianParams<Other, Scalar_>;

    static constexpr bool IsRoot = false;  ///< the covariance, and no factors of it

    /** \returns the covariance of \a gaussian */
    [[nodiscard]] static Spread const &
    spreadOf(Form const & gaussian)
    {
        return gaussian.covarianceLower();
    }

    /** \returns the covariance \a spread itself */
    [[nodiscard]] static Spread const &
    covarianceOf(Spread const & spread)
    {
        // NOLINTNEXTLINE(bugprone-return-const-ref-from-parameter): the identity; callers hold the matrix
        return spread;
    }

    /** \returns the order of a propagation's rows in which condition() reads its covariance: the state's */
    template <typename Split>
    [[nodiscard]] static StateOrder
    orderOf(Split const & /*split*/)
    {
        return {};
    }

    /** \returns the conditioning of the rest on the block that \a split samples, under the whole state's covariance
     * \a whole
     */
    template <typename Split>
    [[nodiscard]] static auto
    condition(Split const & split, Spread const & whole)
    {
        return sampledConditioning(split, whole);
    }

    /** \returns the rest's covariance under the whole state's \a whole, whose sampled block is known */
    template <typename Split>
    [[nodiscard]] static auto
    restOf(Split const & split, Spread const & whole)
    {
        return restMarginal(split, whole);
    }

    /** \returns the moment-matched %Gaussian in \a space of \a count Gaussians with the means \a meanAt(i), covariances
     * \a spreadAt(i), and log-weights \a logWeightAt(i), whose log-sum is \a logTotal
     */
    template <typename MeanAt, typename SpreadAt, typename LogWeightAt>
    [[nodiscard]] static Form
    merge(
        Space_ const & space,
        Eigen::Index count,
        MeanAt const & meanAt,
        SpreadAt const & spreadAt,
        LogWeightAt const & logWeightAt,
        Scalar_ logTotal
    )
    {
        return Form{
            space,
            mixtureMomentsIn<typename Form::MomentsType>(space, count, meanAt, spreadAt, logWeightAt, logTotal)
        };
    }
};

/** The square-root form: a point holds the lower-triangular root of the covariance. */
template <Space Space_, RealScalar Scalar_>
struct PointForm<SqrtGaussianParams<Space_, Scalar_>>
{
    /// the form
    using Form = SqrtGaussianParams<Space_, Scalar_>;
    /// the lower-triangular root
    using Spread = typename Form::MatrixType;

    /// the same form over \a Other
    template <Space Other>
    using Over = SqrtGaussianParams<Other, Scalar_>;

    static constexpr bool IsRoot = true;                             ///< a factor of the covariance
    static constexpr Eigen::UpLoType FactorTriangle = Eigen::Lower;  ///< the triangle of a conditioning's factor

    /** \returns the root of \a gaussian */
    [[nodiscard]] static Spread const &
    spreadOf(Form const & gaussian)
    {
        return gaussian.root();
    }

    /** \returns the covariance \f$ S S^T \f$ of the root \a spread, formed here */
    [[nodiscard]] static typename Form::MatrixType
    covarianceOf(Spread const & spread)
    {
        typename Form::MatrixType result = multiply(asTriangular<Eigen::Lower>(spread), spread.transpose());
        return result;
    }

    /** \returns the order of a propagation's rows in which conditionOrdered() reads its factors */
    template <typename Split>
    [[nodiscard]] static auto
    orderOf(Split const & split)
    {
        return SplitOrder<true, Split>{split};
    }

    /** \returns the conditioning of the rest on the block that \a split samples, under the whole state's root
     * \a whole, by conditionOrdered(), its rows triangularized in orderOf()'s order unless they are in it
     */
    template <typename Split>
    [[nodiscard]] static auto
    condition(Split const & split, Spread const & whole)
    {
        auto const order = orderOf(split);
        if (order.isStates())
        {
            return conditionOrdered(split, whole);
        }
        Spread rows = whole;
        order.orderRows(rows);
        return conditionOrdered(split, Spread{lowerTriangularRoot(rows)});
    }

    /** \returns the conditioning of the rest on the block that \a split samples, under the whole state's root
     * \a ordered, whose rows are in orderOf()'s order, with no covariance formed. With the block's rows first,
     * \f[ S = \begin{bmatrix} L_{pp} & 0 \\ L_{rp} & L_{rr} \end{bmatrix}, \f]
     * the block's factor is \f$ L_{pp} \f$, the gain \f$ G = L_{rp} L_{pp}^{-1} \f$, and the rest's root given the
     * block \f$ L_{rr} \f$. Where \f$ L_{pp} \f$ is singular, as a noiseless block's is, \f$ G \f$ is the gain by
     * the block covariance's inverse where it is not zero, and the rest's root the triangularized
     * \f$ [\,L_{rp} - G L_{pp} \;\; L_{rr}\,] \f$.
     */
    template <typename Split>
    [[nodiscard]] static auto
    conditionOrdered(Split const & split, Spread const & ordered)
    {
        using Types = SplitMatrices<Split, Scalar_>;
        using SampledMatrix = typename Types::SampledMatrix;
        using RestMatrix = typename Types::RestMatrix;
        using Gain = typename Types::Gain;
        using Transposed = typename Types::SampledRest;
        Eigen::Index const p = split.sampledDifferenceRows().size;
        Eigen::Index const r = split.restDifferenceIndices().size();
        SampledMatrix factor = blockOf<Types::P, Types::P>(ordered, 0, 0, p, p);
        RestMatrix restRoot = blockOf<Types::R, Types::R>(ordered, p, p, r, r);
        auto const crossed = blockOf<Types::R, Types::P>(ordered, p, 0, r, p);
        if ((factor.diagonal().array() != Scalar_(0)).all())
        {
            // G L_pp = L_rp, solved as its transpose.
            Transposed solved = crossed.transpose();
            solveInPlace(factor.transpose().template triangularView<Eigen::Upper>(), solved);
            return SampledConditioning{std::move(factor), Gain{solved.transpose()}, std::move(restRoot)};
        }
        SampledMatrix const sampled = multiply(factor, factor.transpose());
        Transposed const sampledRest = multiply(factor, crossed.transpose());
        auto gain = transposedSolve<Gain>(Eigen::LDLT<SampledMatrix>{sampled}, sampledRest);
        typename Types::RestRows left(r, p + r);
        left.leftCols(p) = crossed;
        left.leftCols(p).noalias() -= multiply(gain, factor);
        left.rightCols(r) = restRoot;
        restRoot = lowerTriangularRoot(left);
        return SampledConditioning{std::move(factor), std::move(gain), std::move(restRoot)};
    }

    /** \returns the rest's root under the whole state's \a whole, whose sampled block is known: its rows of the root,
     * triangularized unless they are the first
     */
    template <typename Split>
    [[nodiscard]] static auto
    restOf(Split const & split, Spread const & whole)
    {
        using Types = SplitMatrices<Split, Scalar_>;
        using RestMatrix = typename Types::RestMatrix;
        auto const & rest = split.restDifferenceIndices();
        Eigen::Index const r = rest.size();
        if (split.sampledDifferenceRows().start == r)
        {
            return RestMarginal<RestMatrix>{RestMatrix{whole.topLeftCorner(r, r)}};
        }
        typename Types::RestRows const rows = whole(rest, Eigen::placeholders::all);
        return RestMarginal<RestMatrix>{RestMatrix{lowerTriangularRoot(rows)}};
    }

    /** \returns the moment-matched %Gaussian of several, as the covariance form's merge() gives it, by mergedRoots() */
    template <typename MeanAt, typename SpreadAt, typename LogWeightAt>
    [[nodiscard]] static Form
    merge(
        Space_ const & space,
        Eigen::Index count,
        MeanAt const & meanAt,
        SpreadAt const & spreadAt,
        LogWeightAt const & logWeightAt,
        Scalar_ logTotal
    )
    {
        return mergedRoots<Form>(space, count, meanAt, spreadAt, logWeightAt, logTotal);
    }
};

/** The U-D form: a point holds the factors \f$ U \f$ and \f$ D \f$ of the covariance. */
template <Space Space_, RealScalar Scalar_>
struct PointForm<UdGaussianParams<Space_, Scalar_>>
{
    /// the form
    using Form = UdGaussianParams<Space_, Scalar_>;
    /// \f$ U \f$ and \f$ D \f$
    using Spread = typename Form::UdType;

    /// the same form over \a Other
    template <Space Other>
    using Over = UdGaussianParams<Other, Scalar_>;

    static constexpr bool IsRoot = true;                             ///< factors of the covariance
    static constexpr Eigen::UpLoType FactorTriangle = Eigen::Upper;  ///< the triangle of a conditioning's factor

    /** \returns the factors of \a gaussian */
    [[nodiscard]] static Spread const &
    spreadOf(Form const & gaussian)
    {
        return gaussian.ud();
    }

    /** \returns the covariance \f$ U D U^T \f$ of the factors \a spread, formed here */
    [[nodiscard]] static typename Form::MatrixType
    covarianceOf(Spread const & spread)
    {
        typename Form::MatrixType const scaled = spread.unitUpper * spread.diagonal.asDiagonal();
        typename Form::MatrixType result = multiply(asTriangular<Eigen::Upper>(scaled), spread.unitUpper.transpose());
        internal::symmetrize(result);
        return result;
    }

    /** \returns the order of a propagation's rows in which conditionOrdered() reads its factors */
    template <typename Split>
    [[nodiscard]] static auto
    orderOf(Split const & split)
    {
        return SplitOrder<false, Split>{split};
    }

    /** \returns the conditioning of the rest on the block that \a split samples, under the whole state's factors
     * \a whole, by conditionOrdered(), its rows factored again by modifiedWeightedGramSchmidt() in orderOf()'s order
     * unless they are in it
     */
    template <typename Split>
    [[nodiscard]] static auto
    condition(Split const & split, Spread const & whole)
    {
        auto const order = orderOf(split);
        if (order.isStates())
        {
            return conditionOrdered(split, whole);
        }
        typename Form::MatrixType rows = whole.unitUpper;
        order.orderRows(rows);
        return conditionOrdered(split, Spread{modifiedWeightedGramSchmidt(rows, whole.diagonal)});
    }

    /** \returns the conditioning of the rest on the block that \a split samples, under the whole state's factors
     * \a ordered, whose rows are in orderOf()'s order, with no covariance formed. With the block's rows last,
     * \f[ U = \begin{bmatrix} U_{rr} & U_{rp} \\ 0 & U_{pp} \end{bmatrix}, \f]
     * the block's factor is \f$ U_{pp} D_p^{1/2} \f$, the gain \f$ G = U_{rp} U_{pp}^{-1} \f$, which a singular block
     * covariance leaves defined, and the rest's factors given the block \f$ U_{rr} \f$ and \f$ D_r \f$.
     */
    template <typename Split>
    [[nodiscard]] static auto
    conditionOrdered(Split const & split, Spread const & ordered)
    {
        using Types = SplitMatrices<Split, Scalar_>;
        using SampledMatrix = typename Types::SampledMatrix;
        using Gain = typename Types::Gain;
        Eigen::Index const p = split.sampledDifferenceRows().size;
        Eigen::Index const r = split.restDifferenceIndices().size();
        SampledMatrix const upper = blockOf<Types::P, Types::P>(ordered.unitUpper, r, r, p, p);
        // G U_pp = U_rp, solved as its transpose.
        typename Types::SampledRest solved = blockOf<Types::R, Types::P>(ordered.unitUpper, 0, r, r, p).transpose();
        solveInPlace(upper.transpose().template triangularView<Eigen::UnitLower>(), solved);
        auto spread = UdFactors<typename Types::RestMatrix>{};
        spread.unitUpper = blockOf<Types::R, Types::R>(ordered.unitUpper, 0, 0, r, r);
        spread.diagonal = blockOf<Types::R, 1>(ordered.diagonal, 0, 0, r, 1);
        SampledMatrix factor = upper * blockOf<Types::P, 1>(ordered.diagonal, r, 0, p, 1).cwiseSqrt().asDiagonal();
        return SampledConditioning{std::move(factor), Gain{solved.transpose()}, std::move(spread)};
    }

    /** \returns the rest's factors under the whole state's \a whole, whose sampled block is known: its rows of
     * \f$ U \f$, factored again with the weights \f$ D \f$ unless they are the last
     */
    template <typename Split>
    [[nodiscard]] static auto
    restOf(Split const & split, Spread const & whole)
    {
        using Types = SplitMatrices<Split, Scalar_>;
        using RestMatrix = typename Types::RestMatrix;
        using Factors = UdFactors<RestMatrix>;
        auto const & rest = split.restDifferenceIndices();
        Eigen::Index const r = rest.size();
        if (split.sampledDifferenceRows().start == 0)
        {
            return RestMarginal<Factors>{Factors{
                RestMatrix{whole.unitUpper.bottomRightCorner(r, r)},
                typename Factors::DiagonalType{whole.diagonal.tail(r)}
            }};
        }
        typename Types::RestRows rows = whole.unitUpper(rest, Eigen::placeholders::all);
        return RestMarginal<Factors>{modifiedWeightedGramSchmidt(rows, whole.diagonal)};
    }

    /** \returns the moment-matched %Gaussian of several, as the covariance form's merge() gives it, by
     * mergedUdFactors()
     */
    template <typename MeanAt, typename SpreadAt, typename LogWeightAt>
    [[nodiscard]] static Form
    merge(
        Space_ const & space,
        Eigen::Index count,
        MeanAt const & meanAt,
        SpreadAt const & spreadAt,
        LogWeightAt const & logWeightAt,
        Scalar_ logTotal
    )
    {
        return mergedUdFactors<Form>(space, count, meanAt, spreadAt, logWeightAt, logTotal);
    }
};

/** \returns the conditioning of the rest on the block that \a split samples under \a propagated, a whole state's
 * propagation in a form with a PointForm
 */
template <typename Split, typename Form>
[[nodiscard]] auto
conditionPropagated(Split const & split, Form const & propagated)
{
    return PointForm<Form>::condition(split, PointForm<Form>::spreadOf(propagated));
}

/** \returns the conditioning of the rest on the block that \a split samples under \a propagated, whose factors are in
 * the split's order, so that none are factored again
 */
template <typename Split, typename Form>
[[nodiscard]] auto
conditionPropagated(Split const & split, SplitPropagation<Form> const & propagated)
{
    return PointForm<Form>::conditionOrdered(split, propagated.orderedSpread());
}

/** Whether a point of a Rao-Blackwellized state may hold \a C as its %Gaussian over the rest: a form with a
 * PointForm.
 */
template <typename C>
concept PointGaussian = requires { typename PointForm<C>::Spread; };

/** Whether \a C is a PointGaussian that holds factors of its covariance: the square-root and U-D forms, whose steps
 * may fail where the covariance form's cannot (decisions.md [fallible-steps]).
 */
template <typename C>
concept RootPointGaussian = PointGaussian<C> && PointForm<C>::IsRoot;

/** What the form \a Form stores beside its mean. */
template <PointGaussian Form>
using SpreadOf = typename PointForm<Form>::Spread;

/** The form \a Form over the space \a Other. */
template <PointGaussian Form, Space Other>
using FormOver = typename PointForm<Form>::template Over<Other>;

}  // namespace Emrys::internal
