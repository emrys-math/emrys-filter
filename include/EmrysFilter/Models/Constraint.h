#pragma once

/** \file
 * Linear constraints on a filter's state that its model does not enforce, applied to the state after an update
 * (decisions.md [state-constraints]): equality<Paths...>(D, d), \f$ D x = d \f$, and inequality<Paths...>(D, lower,
 * upper), \f$ a \le D x \le b \f$, on blocks whose values form a vector space, and constrain(), which applies one to a
 * filter's state(): a %Gaussian in the covariance, square-root, or U-D form, a mixture or a hybrid of them, a particle
 * set, or a Rao-Blackwellized particle or grid state. An equality projects the estimate onto the constraint surface
 * (\ref Simon2002 "Simon and Chia (2002)", as given in \ref Gupta2007 "Gupta and Hauser (2007)", §3.1), and an
 * inequality truncates its density at the bounds (\ref Simon2010 "Simon and Simon (2010)"). Each %Gaussian form takes
 * either one row at a time as a scalar measurement it already folds in. Read Consistency.h next.
 */

#include <array>
#include <cstddef>
#include <expected>
#include <limits>
#include <type_traits>
#include <utility>

#include <Eigen/QR>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/NumericError.h>
#include <EmrysFilter/Core/Weights.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GridGaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/MeasurementReads.h>
#include <EmrysFilter/Models/NamedArguments.h>
#include <EmrysFilter/Models/UdSteps.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/Subspace.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

/** \ingroup Models
 * \brief The linear equality constraint \f$ D x = d \f$ on the blocks \a Paths of a state, as equality() makes it
 * and constrain() applies it (decisions.md [state-constraints]).
 *
 * \tparam Coefficients  \f$ D \f$'s type, a row per constraint and a column per coordinate of the blocks, in order
 * \tparam Values        \f$ d \f$'s type, a column vector with an entry per row of \f$ D \f$
 * \tparam Paths         the blocks, each a tag or a TagPath, whose values form a vector space
 */
template <typename Coefficients, typename Values, typename... Paths>
struct LinearEquality
{
    Coefficients coefficients;  ///< \f$ D \f$
    Values values;              ///< \f$ d \f$
};

/** \ingroup Models
 * \brief The linear inequality constraint \f$ a \le D x \le b \f$, row by row, on the blocks \a Paths of a state, as
 * inequality() makes it and constrain() applies it (decisions.md [state-constraints]).
 *
 * \tparam Coefficients  \f$ D \f$'s type, a row per constraint and a column per coordinate of the blocks, in order
 * \tparam Bounds        the type of \f$ a \f$ and \f$ b \f$, column vectors with an entry per row of \f$ D \f$
 * \tparam Paths         the blocks, each a tag or a TagPath, whose values form a vector space
 */
template <typename Coefficients, typename Bounds, typename... Paths>
struct LinearInequality
{
    Coefficients coefficients;  ///< \f$ D \f$
    Bounds lower;               ///< \f$ a \f$, \f$ -\infty \f$ in a row with no lower bound
    Bounds upper;               ///< \f$ b \f$, \f$ +\infty \f$ in a row with no upper bound
};

namespace internal
{

/** Whether \a T is a LinearEquality. */
template <typename T>
inline constexpr bool isLinearEquality = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Coefficients, typename Values, typename... Paths>
inline constexpr bool isLinearEquality<LinearEquality<Coefficients, Values, Paths...>>{true};
/// \endcond

/** Whether \a T is a LinearInequality. */
template <typename T>
inline constexpr bool isLinearInequality = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Coefficients, typename Bounds, typename... Paths>
inline constexpr bool isLinearInequality<LinearInequality<Coefficients, Bounds, Paths...>>{true};

/// \endcond

/** Checks, when a constraint is made, what its blocks \a Paths must be wherever it is applied: at least one, each
 * named once, none inside a repeated block, and each one whose values form a vector space.
 */
template <typename... Paths>
consteval void
checkConstraintPaths()
{
    static_assert(sizeof...(Paths) > 0, "a constraint names at least one block of the state: equality<Position>(D, d)");
    static_assert(distinctTypes<AsTagPath<Paths>...>(), "a constraint names each block once");
    static_assert(
        (!RunsThroughRepeated<AsTagPath<Paths>> && ...),
        "a constraint names a whole block, not a block inside each repetition of a repeated one"
    );
    static_assert(
        (isLinear<PathTag<AsTagPath<Paths>>> && ...),
        "a constraint names only blocks whose values form a vector space: a Periodic coordinate or a group has no "
        "linear constraint (decisions.md [state-constraints])"
    );
}

}  // namespace internal

/** \ingroup Models
 * \returns the constraint \f$ D x = d \f$ on the blocks \a Paths, \a coefficients being \f$ D \f$ and \a values
 * \f$ d \f$, for constrain() (decisions.md [state-constraints]). \f$ D \f$ has a row per constraint and a column per
 * coordinate of the blocks, the first block's first, in the order \a Paths names them, so that one constraint may
 * span blocks: <tt>equality<Position>(Eigen::RowVector2d{1, 1}, Eigen::Matrix<double, 1, 1>{length})</tt>. Each
 * block's values must form a vector space.
 */
template <typename... Paths, MatrixExpression C, MatrixExpression V>
[[nodiscard]] LinearEquality<
    typename internal::CrtpDerived<C>::PlainObject,
    typename internal::CrtpDerived<V>::PlainObject,
    internal::AsTagPath<Paths>...>
equality(C && coefficients, V && values)
{
    internal::checkConstraintPaths<Paths...>();
    static_assert(internal::CrtpDerived<V>::ColsAtCompileTime == 1, "a constraint's values are a column vector");
    EMRYS_FILTER_ASSERT(coefficients.rows() == values.rows() && "an equality has a value per row of its coefficients");
    return {std::forward<C>(coefficients), std::forward<V>(values)};
}

/** \ingroup Models
 * \returns the constraint \f$ a \le D x \le b \f$, row by row, on the blocks \a Paths, \a coefficients being
 * \f$ D \f$, \a lower \f$ a \f$, and \a upper \f$ b \f$, for constrain() (decisions.md [state-constraints]). \f$ D \f$
 * is laid out as for equality(). A row with one bound gives the other as an infinity: a quantity that is never
 * negative is <tt>inequality<Rate>(Eigen::Matrix<double, 1, 1>{1}, Eigen::Matrix<double, 1, 1>{0},
 * Eigen::Matrix<double, 1, 1>{inf})</tt>. Each row's lower bound must be below its upper bound; equal bounds are an
 * equality().
 */
template <typename... Paths, MatrixExpression C, MatrixExpression L, MatrixExpression U>
[[nodiscard]] LinearInequality<
    typename internal::CrtpDerived<C>::PlainObject,
    typename internal::CrtpDerived<L>::PlainObject,
    internal::AsTagPath<Paths>...>
inequality(C && coefficients, L && lower, U && upper)
{
    internal::checkConstraintPaths<Paths...>();
    using Bounds = typename internal::CrtpDerived<L>::PlainObject;
    static_assert(Bounds::ColsAtCompileTime == 1, "a constraint's bounds are column vectors");
    EMRYS_FILTER_ASSERT(
        coefficients.rows() == lower.rows() && coefficients.rows() == upper.rows()
        && "an inequality has a lower and an upper bound per row of its coefficients"
    );
    EMRYS_FILTER_ASSERT(
        (lower.array() < upper.array()).all()
        && "each lower bound is below its upper bound; equal bounds are an equality"
    );
    return {std::forward<C>(coefficients), std::forward<L>(lower), Bounds{std::forward<U>(upper)}};
}

namespace internal
{

/** The rows of a constraint's blocks in a state's space: where each block is in a value, such as a mean, and in a
 * difference, such as a row of a covariance, and how many coordinates they have together, the columns of
 * \f$ D \f$.
 */
template <std::size_t Count>
struct ConstraintBlocks
{
    std::array<BlockRows, Count> values{};       ///< each block's rows in a value
    std::array<BlockRows, Count> differences{};  ///< each block's rows in a difference
    Eigen::Index columns = 0;                    ///< the blocks' coordinates together
};

/** \returns the rows of the blocks \a Paths, each a TagPath, in \a space, the state's space. */
template <typename... Paths, typename Space>
[[nodiscard]] ConstraintBlocks<sizeof...(Paths)>
constraintBlocks(Space const & space)
{
    static_assert(
        ([]<typename First, typename... Rest>(TagPath<First, Rest...> *) {
            return countTag<First, Space>() > 0;
        }(static_cast<Paths *>(nullptr))
         && ...),
        "a path of a constraint names no block of the state"
    );
    static_assert((liesInNoOther<Paths, Paths...> && ...), "a block of a constraint lies in another it names");
    auto blocks = ConstraintBlocks<sizeof...(Paths)>{};
    std::size_t i = 0;
    (
        [&] {
            blocks.values[i] = blockRows<Paths>(space);
            blocks.differences[i] = differenceBlockRows<Paths>(space);
            blocks.columns += blocks.differences[i].size;
            ++i;
        }(),
        ...
    );
    return blocks;
}

/** \returns \f$ d^T x \f$ for \a row, a row of \f$ D \f$, and the blocks \a blocks of the value \a x. */
template <std::size_t Count, typename Row, typename Vector>
[[nodiscard]] typename Vector::Scalar
constraintValue(ConstraintBlocks<Count> const & blocks, Eigen::MatrixBase<Row> const & row, Vector const & x)
{
    using Scalar = typename Vector::Scalar;
    Scalar sum = 0;
    Eigen::Index column = 0;
    for (std::size_t b = 0; b < Count; ++b)
    {
        BlockRows const rows = blocks.values[b];
        sum += Scalar(row.segment(column, rows.size).dot(x.segment(rows.start, rows.size).transpose()));
        column += rows.size;
    }
    return sum;
}

/** \returns \a row, a row of \f$ D \f$, as a row over the whole state's differences, \a n of them, zero outside the
 * blocks \a blocks: the Jacobian \f$ h^T \f$ of the constraint as a scalar measurement. The blocks' values form a
 * vector space, so a coordinate of a value is the coordinate of a difference at the block's difference rows.
 */
template <typename RowType, std::size_t Count, typename Row>
[[nodiscard]] RowType
scatteredRow(ConstraintBlocks<Count> const & blocks, Eigen::MatrixBase<Row> const & row, Eigen::Index n)
{
    RowType scattered = RowType::Zero(1, n);
    Eigen::Index column = 0;
    for (std::size_t b = 0; b < Count; ++b)
    {
        BlockRows const rows = blocks.differences[b];
        scattered.segment(rows.start, rows.size) = row.segment(column, rows.size);
        column += rows.size;
    }
    return scattered;
}

/** The mean, the variance, and the log of the mass of a standard normal variable truncated to an interval. */
template <typename Scalar>
struct TruncatedMoments
{
    Scalar mean;      ///< \f$ \mathrm{E}[z \mid c \le z \le d] \f$
    Scalar variance;  ///< \f$ \mathrm{Var}[z \mid c \le z \le d] \f$, not negative
    Scalar logMass;   ///< \f$ \log P(c \le z \le d) \f$
};

/** \returns \f$ \log \varphi(x) \f$, the standard normal log-density at \a x. */
template <typename Scalar>
[[nodiscard]] Scalar
logStandardNormal(Scalar const & x)
{
    return Scalar(-x * x / Scalar(2) - log2Pi<Scalar>() / Scalar(2));
}

/** \returns \f$ (x - m) \varphi(x) \f$, zero at an infinite \a x, where the product of an infinity and a zero would
 * be NaN.
 */
template <typename Scalar>
[[nodiscard]] Scalar
centredEdge(Scalar const & x, Scalar const & m)
{
    if (!isFinite(x))
    {
        return Scalar(0);
    }
    return Scalar((x - m) * Eigen::numext::exp(logStandardNormal<Scalar>(x)));
}

/** \returns \f$ s(x) = 2 / (x + 3 / (x + 4 / (x + \cdots))) \f$, the tail of the continued fraction of Laplace for
 * the Mills ratio, \f$ R(x) = Q(x) / \varphi(x) = 1 / (x + 1 / (x + s(x))) \f$, at \a x, evaluated from its
 * eightieth term, where it has converged to rounding for the \f$ x \ge 4 \f$ it is used at.
 */
template <typename Scalar>
[[nodiscard]] Scalar
millsTail(Scalar const & x)
{
    Scalar tail = 0;
    for (int k = 80; k >= 2; --k)
    {
        tail = Scalar(Scalar(k) / Scalar(x + tail));
    }
    return tail;
}

/** \returns the moments of a standard normal variable truncated to \f$ [m - h, m + h] \f$, \a middle and \a half,
 * with \f$ h \max(1, |m|) \le 1 \f$, from the expansion of the density about \f$ m \f$: with \f$ t = z - m \f$,
 * \f$ \varphi(m + t) = \varphi(m) \sum_n \mathrm{He}_n(-m) t^n / n! \f$, the Hermite polynomials' generating
 * function, so that each moment \f$ \int_{-h}^{h} t^k \varphi(m + t) \, dt \f$ is a series of the even powers of
 * \f$ h \f$, summed here to the twenty-ninth \f$ \mathrm{He}_n \f$, past which its terms are below rounding. The mean
 * and the variance are computed about \f$ m \f$ and \f$ m \f$'s own offset, so the variance, of order \f$ h^2 \f$,
 * loses no digits to the square of a mean far from zero.
 */
template <typename Scalar>
[[nodiscard]] TruncatedMoments<Scalar>
narrowTruncatedNormal(Scalar const & middle, Scalar const & half)
{
    Scalar previous = Scalar(1);                      // He_{n-1}(m) / (n-1)!
    Scalar current = middle;                          // He_n(m) / n!
    Scalar power = Scalar(1);                         // h^n
    Scalar mass = Scalar(1);                          // the sum of the even terms of the zeroth moment, over 2 h
    Scalar first = Scalar(0);                         // of the odd terms of the first, over 2 h
    Scalar second = Scalar(half * half / Scalar(3));  // of the even terms of the second, over 2 h
    for (int n = 1; n <= 29; ++n)
    {
        power = Scalar(power * half);
        if (n % 2 == 0)
        {
            mass = Scalar(mass + current * power / Scalar(n + 1));
            second = Scalar(second + current * power * half * half / Scalar(n + 3));
        }
        else
        {
            first = Scalar(first - current * power * half / Scalar(n + 2));
        }
        Scalar const next = Scalar((middle * current - previous) / Scalar(n + 1));
        previous = current;
        current = next;
    }
    Scalar const offset = Scalar(first / mass);
    return {
        Scalar(middle + offset),
        Scalar(second / mass - offset * offset),
        Scalar(Eigen::numext::log(Scalar(Scalar(2) * half * mass)) + logStandardNormal<Scalar>(middle))
    };
}

/** \returns the moments of a standard normal variable truncated to \f$ [c, d] \f$, \a lower and \a upper, with
 * \f$ c < d \f$ and either infinite: with \f$ Z = \Phi(d) - \Phi(c) \f$,
 * \f[ \mu = \frac{\varphi(c) - \varphi(d)}{Z}, \qquad
 *     \sigma^2 = 1 + \frac{c \varphi(c) - d \varphi(d)}{Z} - \mu^2, \f]
 * Eqs. (10) to (13) of \ref Simon2010 "Simon and Simon (2010)", in its NASA report's numbering, written with
 * \f$ \Phi \f$ and \f$ \varphi \f$ in place of its \f$ \operatorname{erf} \f$ and \f$ \alpha \f$. (Its Eq. (11) defines
 * \f$ \operatorname{erf} \f$ with \f$ e^{-t^2/2} \f$ where the error function has \f$ e^{-t^2} \f$; Eqs. (10), (12),
 * and (13) hold with the error function.)
 *
 * The source's formulas lose every digit where the interval is narrow or lies far in a tail, as when an estimate is
 * many standard deviations outside a bound, so the interval is first reflected to have \f$ d > 0 \f$, and then:
 * - an interval narrow against its distance from zero, \f$ h \max(1, |m|) \le 1 \f$ with \f$ h = (d - c) / 2 \f$ and
 *   \f$ m \f$ its midpoint, takes the expansion of the density about \f$ m \f$ (narrowTruncatedNormal());
 * - otherwise the variance is taken about the mean, \f$ \sigma^2 = 1 - ((d - \mu) \varphi(d) - (c - \mu)
 *   \varphi(c)) / Z \f$, which integration by parts gives and which has no \f$ \mu^2 \f$ to cancel; and
 *   - an interval about zero, \f$ c < 0 < d \f$, takes \f$ Z \f$ from \f$ \operatorname{erf} \f$, which is accurate
 *     near zero;
 *   - an interval with \f$ 0 \le c < 4 \f$ takes \f$ Z \f$ from \f$ \operatorname{erfc} \f$, which is accurate there;
 *   - an interval with \f$ c \ge 4 \f$ takes everything relative to \f$ \varphi(c) \f$, through the Mills ratio
 *     from its continued fraction (millsTail()), so that nothing underflows: \f$ Z / \varphi(c) = R(c) - q R(d) \f$
 *     with \f$ q = \varphi(d) / \varphi(c) \f$, and the mean's offset from \f$ c \f$, \f$ \mu - c = (R(c) e(c) - q
 *     R(d) (e(d) + d - c)) / (Z / \varphi(c)) \f$ with \f$ e(x) = 1 / R(x) - x = 1 / (x + s(x)) \f$, from the
 *     continued fraction too, since \f$ \mu - c \f$ is far smaller than \f$ c \f$; where \f$ q \f$ is below rounding,
 *     the one-sided tail, whose variance \f$ (s (c + s) - 1) / (c + s)^2 \f$, \f$ s = s(c) \f$, has no cancellation.
 *
 * What is left is rounding, which grows with \f$ c^2 \f$ in the variance; tests/Models/constraints.cpp compares each
 * branch, and each switch between them, with the moments to 80 digits.
 */
template <typename Scalar>
[[nodiscard]] TruncatedMoments<Scalar>
truncatedStandardNormal(Scalar lower, Scalar upper)
{
    bool const reflected = upper <= Scalar(0);
    if (reflected)
    {
        Scalar const flipped = -lower;
        lower = -upper;
        upper = flipped;
    }
    auto result = TruncatedMoments<Scalar>{};
    Scalar const width = Scalar(upper - lower);
    Scalar const middle = Scalar(lower + upper) / Scalar(2);
    Scalar const reach = Eigen::numext::maxi(Scalar(1), Scalar(Eigen::numext::abs(middle)));
    Scalar const epsilon = Eigen::NumTraits<Scalar>::epsilon();
    if (isFinite(width) && width * reach <= Scalar(2))
    {
        result = narrowTruncatedNormal<Scalar>(middle, Scalar(width / Scalar(2)));
    }
    else if (lower < Scalar(4))
    {
        Scalar const root2 = Eigen::numext::sqrt(Scalar(2));
        Scalar const mass = lower < Scalar(0)
                              ? Scalar((erfOf<Scalar>(upper / root2) - erfOf<Scalar>(lower / root2)) / Scalar(2))
                              : Scalar((erfcOf<Scalar>(lower / root2) - erfcOf<Scalar>(upper / root2)) / Scalar(2));
        Scalar const atLower = Eigen::numext::exp(logStandardNormal<Scalar>(lower));
        Scalar const atUpper = Eigen::numext::exp(logStandardNormal<Scalar>(upper));
        result.mean = Scalar((atLower - atUpper) / mass);
        result.variance =
            Scalar(Scalar(1) - (centredEdge(upper, result.mean) - centredEdge(lower, result.mean)) / mass);
        result.logMass = Eigen::numext::log(mass);
    }
    else
    {
        Scalar const tail = millsTail(lower);
        Scalar const spread = Scalar(lower + tail);
        Scalar const excess = Scalar(Scalar(1) / spread);                 // e(c) = 1 / R(c) - c
        Scalar const ratio = Scalar(Scalar(1) / Scalar(lower + excess));  // R(c)
        Scalar const decay = isFinite(upper)
                               ? Scalar(Eigen::numext::exp(Scalar(-width * Scalar(lower + upper) / Scalar(2))))
                               : Scalar(0);
        if (decay <= epsilon)
        {
            result.mean = Scalar(lower + excess);
            result.variance = Scalar(Scalar(tail * spread - Scalar(1)) / Scalar(spread * spread));
            result.logMass = Scalar(logStandardNormal<Scalar>(lower) + Eigen::numext::log(ratio));
        }
        else
        {
            Scalar const upperExcess = Scalar(Scalar(1) / Scalar(upper + millsTail(upper)));
            Scalar const upperRatio = Scalar(Scalar(1) / Scalar(upper + upperExcess));
            Scalar const scaled = Scalar(ratio - decay * upperRatio);  // Z / phi(c)
            Scalar const offset =
                Scalar(Scalar(ratio * excess - decay * upperRatio * Scalar(upperExcess + width)) / scaled);
            result.mean = Scalar(lower + offset);
            result.variance = Scalar(Scalar(1) - Scalar(Scalar(width - offset) * decay + offset) / scaled);
            result.logMass = Scalar(logStandardNormal<Scalar>(lower) + Eigen::numext::log(scaled));
        }
    }
    result.variance = Eigen::numext::maxi(result.variance, Scalar(0));
    if (reflected)
    {
        result.mean = -result.mean;
    }
    return result;
}

/** \returns the variance of each of \a gaussian's difference coordinates, the diagonal of its covariance */
template <typename Space, typename Scalar>
[[nodiscard]] typename GaussianParams<Space, Scalar>::DifferenceVectorType
coordinateVariances(GaussianParams<Space, Scalar> const & gaussian)
{
    return gaussian.covarianceLower().diagonal();
}

/** \returns the variance of each of \a gaussian's difference coordinates, the squared norms of its root's rows */
template <typename Space, typename Scalar>
[[nodiscard]] typename SqrtGaussianParams<Space, Scalar>::DifferenceVectorType
coordinateVariances(SqrtGaussianParams<Space, Scalar> const & gaussian)
{
    return gaussian.root().template triangularView<Eigen::Lower>().toDenseMatrix().rowwise().squaredNorm();
}

/** \returns the variance of each of \a gaussian's difference coordinates, \f$ \sum_k U_{jk}^2 D_k \f$ */
template <typename Space, typename Scalar>
[[nodiscard]] typename UdGaussianParams<Space, Scalar>::DifferenceVectorType
coordinateVariances(UdGaussianParams<Space, Scalar> const & gaussian)
{
    auto const & factors = gaussian.ud();
    auto const upper = factors.unitUpper.template triangularView<Eigen::UnitUpper>().toDenseMatrix();
    return upper.array().square().matrix() * factors.diagonal;
}

/** \returns \f$ h P h^T \f$ for the row \a h over \a gaussian's differences */
template <typename Space, typename Scalar, typename Row>
[[nodiscard]] Scalar
rowVariance(GaussianParams<Space, Scalar> const & gaussian, Row const & h)
{
    typename GaussianParams<Space, Scalar>::DifferenceVectorType const crossed =
        gaussian.covarianceLower().template selfadjointView<Eigen::Lower>() * h.transpose();
    return Scalar(h.dot(crossed.transpose()));
}

/** \returns \f$ h P h^T = \lVert h S \rVert^2 \f$ for the row \a h over \a gaussian's differences */
template <typename Space, typename Scalar, typename Row>
[[nodiscard]] Scalar
rowVariance(SqrtGaussianParams<Space, Scalar> const & gaussian, Row const & h)
{
    return Scalar((gaussian.root().template triangularView<Eigen::Lower>().transpose() * h.transpose()).squaredNorm());
}

/** \returns \f$ h P h^T = \sum_j d_j f_j^2 \f$, \f$ f = U^T h^T \f$, for the row \a h over \a gaussian's
 * differences
 */
template <typename Space, typename Scalar, typename Row>
[[nodiscard]] Scalar
rowVariance(UdGaussianParams<Space, Scalar> const & gaussian, Row const & h)
{
    auto const & factors = gaussian.ud();
    typename UdGaussianParams<Space, Scalar>::DifferenceVectorType const folded =
        factors.unitUpper.template triangularView<Eigen::UnitUpper>().transpose() * h.transpose();
    return Scalar((folded.array().square() * factors.diagonal.array()).sum());
}

/** Conditions \a state in place on the scalar measurement \f$ h x + v \f$, \f$ \mathrm{Var}[v] = r \f$, \a noise,
 * whose residual is \a residual: \f$ P \leftarrow P - u u^T / (h P h^T + r) \f$ with \f$ u = P h^T \f$, the mean
 * moved by \f$ u \, \mathit{residual} / (h P h^T + r) \f$ and the covariance carried to it by the reset
 * [covariance-reset]. The rank-one update is formed in the lower triangle alone, so the result stays exactly
 * symmetric.
 */
template <typename Space, typename Scalar, typename Row>
void
foldConstraintRow(GaussianParams<Space, Scalar> & state, Row const & h, Scalar residual, Scalar noise)
{
    using Params = GaussianParams<Space, Scalar>;
    using Vector = typename Params::VectorType;
    using Difference = typename Params::DifferenceVectorType;
    auto & moments = GaussianAccess::moments(state);
    auto & cov = moments.covarianceLower();
    Difference const crossed = cov.template selfadjointView<Eigen::Lower>() * h.transpose();
    Scalar const innovation = Scalar(h.dot(crossed.transpose()) + noise);
    cov.template selfadjointView<Eigen::Lower>().rankUpdate(crossed, Scalar(Scalar(-1) / innovation));
    Difference const step = crossed * Scalar(residual / innovation);
    if constexpr (carriesNothing<carries::Reset, Space>)
    {
        moments.mean() = Emrys::plus(state.space(), moments.mean(), step);
    }
    else
    {
        Vector const start = moments.mean();
        moments.mean() = Emrys::plus(state.space(), start, step);
        cov.template triangularView<Eigen::StrictlyUpper>() = cov.transpose();
        carryCovarianceAt<carries::Reset>(state.space(), start, step, moments.mean(), cov);
    }
}

/** The MeasurementLinearization of the scalar measurement \f$ h x + v \f$ of a state in \a Space, with
 * \f$ \mathrm{Var}[v] = \f$ \a noise and residual \a residual, which the square-root and U-D forms fold in.
 */
template <typename Space, typename Scalar, typename Row>
[[nodiscard]] MeasurementLinearization<Space, Linear<1>, Scalar>
constraintLinearization(Row const & h, Scalar residual, Scalar noise)
{
    auto linearization = MeasurementLinearization<Space, Linear<1>, Scalar>{};
    linearization.predicted.setZero(1);
    linearization.residual.setConstant(1, residual);
    linearization.jacobian = h;
    linearization.noise.setConstant(1, 1, noise);
    return linearization;
}

/** Conditions the square-root form \a state on the scalar measurement of \a h with noise \a noise and residual
 * \a residual, by foldIntoSqrt(), which takes a zero noise.
 *
 * \returns nothing, or the GaussianError of foldIntoSqrt(), with \a state unchanged
 */
template <typename Space, typename Scalar, typename Row>
[[nodiscard]] std::expected<void, GaussianError>
foldConstraintRow(SqrtGaussianParams<Space, Scalar> & state, Row const & h, Scalar residual, Scalar noise)
{
    auto const folded = foldIntoSqrt<carries::Reset>(state, constraintLinearization<Space>(h, residual, noise));
    if (!folded)
    {
        return std::unexpected{folded.error()};
    }
    return {};
}

/** Conditions the U-D form \a state on the scalar measurement of \a h with noise \a noise and residual \a residual,
 * by foldIntoUd(), whose biermanUpdate() takes a zero noise.
 *
 * \returns nothing, or the GaussianError of foldIntoUd(), with \a state unchanged
 */
template <typename Space, typename Scalar, typename Row>
[[nodiscard]] std::expected<void, GaussianError>
foldConstraintRow(UdGaussianParams<Space, Scalar> & state, Row const & h, Scalar residual, Scalar noise)
{
    auto const folded = foldIntoUd<carries::Reset, false>(state, constraintLinearization<Space>(h, residual, noise));
    if (!folded)
    {
        return std::unexpected{folded.error()};
    }
    return {};
}

/** Whether \a T is a %Gaussian form that a constraint conditions: the covariance, square-root, or U-D form. */
template <typename T>
inline constexpr bool isConstrainableForm = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Space, typename Scalar>
inline constexpr bool isConstrainableForm<GaussianParams<Space, Scalar>>{true};

template <typename Space, typename Scalar>
inline constexpr bool isConstrainableForm<SqrtGaussianParams<Space, Scalar>>{true};

template <typename Space, typename Scalar>
inline constexpr bool isConstrainableForm<UdGaussianParams<Space, Scalar>>{true};
/// \endcond

/** Whether \a T is an information form of the %Gaussian, which a constraint refuses. */
template <typename T>
inline constexpr bool isRefusedInfoForm = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Space, typename Scalar>
inline constexpr bool isRefusedInfoForm<InfoGaussianParams<Space, Scalar>>{true};

template <typename Space, typename Scalar>
inline constexpr bool isRefusedInfoForm<SqrtInfoGaussianParams<Space, Scalar>>{true};

/// \endcond

/** How close to zero a quantity is taken as zero, relative to its scale: Eigen's dummy precision of \a Scalar,
 * \f$ 10^{-12} \f$ in \c double, which leaves room for what a projection and the propagations after it leave
 * behind.
 */
template <typename Scalar>
[[nodiscard]] Scalar
constraintTolerance()
{
    return Scalar(Eigen::NumTraits<Scalar>::dummy_precision());
}

/** The scale of \f$ h P h^T \f$ and of \f$ h x \f$, against which constraintTolerance() decides they are zero:
 * \f$ (\sum_j |h_j| \sigma_j)^2 \f$ with \f$ \sigma_j^2 \f$ the coordinates' variances, which bounds \f$ h P h^T \f$,
 * and \f$ |d| + \sum_j |h_j x_j| \f$ for the value \f$ d \f$ the row is held to.
 */
template <typename Scalar>
struct RowScale
{
    Scalar variance;  ///< the scale of \f$ h P h^T \f$
    Scalar value;     ///< the scale of \f$ h x - d \f$
};

/** \returns the RowScale of \a row, a row of \f$ D \f$, on the blocks \a blocks of a state with mean \a mean and
 * coordinate variances \a variances, held to \a target
 */
template <std::size_t Count, typename Row, typename Vector, typename Variances>
[[nodiscard]] RowScale<typename Vector::Scalar>
rowScale(
    ConstraintBlocks<Count> const & blocks,
    Eigen::MatrixBase<Row> const & row,
    Vector const & mean,
    Variances const & variances,
    typename Vector::Scalar target
)
{
    using Scalar = typename Vector::Scalar;
    Scalar spread = 0;
    Scalar size = Eigen::numext::abs(target);
    Eigen::Index column = 0;
    for (std::size_t b = 0; b < Count; ++b)
    {
        BlockRows const valueRows = blocks.values[b];
        BlockRows const differenceRows = blocks.differences[b];
        for (Eigen::Index k = 0; k < valueRows.size; ++k)
        {
            Scalar const weight = Eigen::numext::abs(Scalar(row(column + k)));
            spread += Scalar(weight * Eigen::numext::sqrt(Scalar(variances(differenceRows.start + k))));
            size += Scalar(weight * Eigen::numext::abs(Scalar(mean(valueRows.start + k))));
        }
        column += valueRows.size;
    }
    return {Scalar(spread * spread), size};
}

/** Conditions the %Gaussian form \a state on the equality \f$ h x = \f$ \a target of row \a row of \f$ D \f$, as a
 * scalar measurement with no noise: the projection of \ref Gupta2007 "Gupta and Hauser (2007)", Eqs. (3.5) and
 * (3.9), with \f$ W = P^{-1} \f$, one row at a time. A row whose variance is zero to constraintTolerance() is one the
 * state is already certain of: it changes nothing if the state meets it, as after the same constraint was applied
 * before, and is an error otherwise.
 *
 * \returns the log-density of \a target under \f$ h x \f$, \f$ \log \mathcal{N}(d; h \mu, h P h^T) \f$, zero for a
 *          row met with certainty; or, with \a state changed by the rows before, GaussianError::NotPositiveDefinite
 *          for a row the state is certain of and does not meet, or the GaussianError of the form's fold
 */
template <typename Form, std::size_t Count, typename Row>
[[nodiscard]] std::expected<typename Form::Scalar, NumericError>
equalityRow(
    Form & state,
    ConstraintBlocks<Count> const & blocks,
    Eigen::MatrixBase<Row> const & row,
    typename Form::Scalar target
)
{
    using Scalar = typename Form::Scalar;
    using RowType =
        MatrixOf<Scalar, 1, Form::DifferenceDimensionAtCompileTime, 1, Form::MaxDifferenceDimensionAtCompileTime>;
    auto const h = scatteredRow<RowType>(blocks, row, state.differenceDimension());
    Scalar const value = constraintValue(blocks, row, state.mean());
    Scalar const residual = Scalar(target - value);
    Scalar const variance = rowVariance(state, h);
    auto const scale = rowScale(blocks, row, state.mean(), coordinateVariances(state), target);
    Scalar const tolerance = constraintTolerance<Scalar>();
    if (variance <= tolerance * scale.variance)
    {
        if (Eigen::numext::abs(residual) <= tolerance * scale.value)
        {
            return Scalar(0);
        }
        return std::unexpected{GaussianError::NotPositiveDefinite};
    }
    if constexpr (std::is_same_v<Form, GaussianParams<typename Form::SpaceType, Scalar>>)
    {
        foldConstraintRow(state, h, residual, Scalar(0));
    }
    else if (auto const folded = foldConstraintRow(state, h, residual, Scalar(0)); !folded)
    {
        return std::unexpected{folded.error()};
    }
    return Scalar(-(log2Pi<Scalar>() + Eigen::numext::log(variance) + residual * residual / variance) / Scalar(2));
}

/** Conditions the %Gaussian form \a state on the inequality \a lower \f$ \le h x \le \f$ \a upper of row \a row of
 * \f$ D \f$: the truncation of \ref Simon2010 "Simon and Simon (2010)", Eqs. (5) to (15) for one constraint, which
 * replaces the %Gaussian by the mean and covariance of its density truncated to the bounds. Composing the source's
 * transformation (5) to (7) with its inverse (15) gives the closed form this computes, with no eigendecomposition or
 * Gram-Schmidt step: with \f$ \sigma^2 = h P h^T \f$, \f$ u = P h^T \f$, and the truncated standard normal's mean
 * \f$ \tilde\mu \f$ and variance \f$ \tilde\sigma^2 \f$ (truncatedStandardNormal()),
 * \f[ \tilde x = \hat x + u \, \tilde\mu / \sigma, \qquad
 *     \tilde P = P - u u^T (1 - \tilde\sigma^2) / \sigma^2. \f]
 * That is the update by a scalar measurement of \f$ h x \f$ with noise \f$ r = \sigma^2 \tilde\sigma^2 /
 * (1 - \tilde\sigma^2) \f$ and residual \f$ \tilde\mu \sigma / (1 - \tilde\sigma^2) \f$, which each form folds in as
 * it folds a measurement. Bounds that cut off less than rounding change nothing. A row whose variance is zero to
 * constraintTolerance() changes nothing if the state meets it and is an error otherwise.
 *
 * \returns the log of the mass the state gives the bounds, \f$ \log P(a \le h x \le b) \f$, zero for a row met with
 *          certainty; or, with \a state changed by the rows before, NumericError::ZeroSum for a row the state is
 *          certain of and does not meet, or the GaussianError of the form's fold
 */
template <typename Form, std::size_t Count, typename Row>
[[nodiscard]] std::expected<typename Form::Scalar, NumericError>
inequalityRow(
    Form & state,
    ConstraintBlocks<Count> const & blocks,
    Eigen::MatrixBase<Row> const & row,
    typename Form::Scalar lower,
    typename Form::Scalar upper
)
{
    using Scalar = typename Form::Scalar;
    using RowType =
        MatrixOf<Scalar, 1, Form::DifferenceDimensionAtCompileTime, 1, Form::MaxDifferenceDimensionAtCompileTime>;
    auto const h = scatteredRow<RowType>(blocks, row, state.differenceDimension());
    Scalar const value = constraintValue(blocks, row, state.mean());
    Scalar const variance = rowVariance(state, h);
    Scalar const tolerance = constraintTolerance<Scalar>();
    auto const scale = rowScale(blocks, row, state.mean(), coordinateVariances(state), Scalar(0));
    if (variance <= tolerance * scale.variance)
    {
        Scalar const slack = Scalar(tolerance * scale.value);
        if (value >= Scalar(lower - slack) && value <= Scalar(upper + slack))
        {
            return Scalar(0);
        }
        return std::unexpected{NumericError::ZeroSum};
    }
    Scalar const deviation = Eigen::numext::sqrt(variance);
    auto const truncated =
        truncatedStandardNormal<Scalar>(Scalar((lower - value) / deviation), Scalar((upper - value) / deviation));
    Scalar const shrink = Scalar(Scalar(1) - truncated.variance);
    if (shrink <= Eigen::NumTraits<Scalar>::epsilon())
    {
        return truncated.logMass;
    }
    Scalar const noise = Scalar(variance * truncated.variance / shrink);
    Scalar const residual = Scalar(truncated.mean * deviation / shrink);
    if constexpr (std::is_same_v<Form, GaussianParams<typename Form::SpaceType, Scalar>>)
    {
        foldConstraintRow(state, h, residual, noise);
    }
    else if (auto const folded = foldConstraintRow(state, h, residual, noise); !folded)
    {
        return std::unexpected{folded.error()};
    }
    return truncated.logMass;
}

/** \returns the rows of the constraint \a constraint in \a space, after asserting that its coefficients have a
 * column per coordinate of its blocks
 */
template <typename Coefficients, typename Values, typename... Paths, typename Space>
[[nodiscard]] ConstraintBlocks<sizeof...(Paths)>
resolveConstraint(
    [[maybe_unused]] LinearEquality<Coefficients, Values, Paths...> const & constraint,
    Space const & space
)
{
    auto const blocks = constraintBlocks<Paths...>(space);
    EMRYS_FILTER_ASSERT(
        constraint.coefficients.cols() == blocks.columns && "a constraint has a column per coordinate of its blocks"
    );
    return blocks;
}

/** \returns the rows of the constraint \a constraint in \a space, as above */
template <typename Coefficients, typename Bounds, typename... Paths, typename Space>
[[nodiscard]] ConstraintBlocks<sizeof...(Paths)>
resolveConstraint(
    [[maybe_unused]] LinearInequality<Coefficients, Bounds, Paths...> const & constraint,
    Space const & space
)
{
    auto const blocks = constraintBlocks<Paths...>(space);
    EMRYS_FILTER_ASSERT(
        constraint.coefficients.cols() == blocks.columns && "a constraint has a column per coordinate of its blocks"
    );
    return blocks;
}

/** Applies \a constraint's rows, in order, to the %Gaussian form \a state, on a copy that replaces \a state only if
 * every row succeeds, so that an error leaves \a state as it was.
 *
 * \returns the sum of the rows' log-factors (equalityRow(), inequalityRow()): the log-density of the equality's
 *          values, or the log of the mass inside the inequality's bounds, each row given the rows before; or the
 *          NumericError of the first row that failed, with \a state unchanged
 */
template <typename Form, typename Constraint, std::size_t Count>
[[nodiscard]] std::expected<typename Form::Scalar, NumericError>
constrainFormAt(Form & state, Constraint const & constraint, ConstraintBlocks<Count> const & blocks)
{
    using Scalar = typename Form::Scalar;
    EMRYS_FILTER_ASSERT(
        constraint.coefficients.cols() == blocks.columns && "a constraint has a column per coordinate of its blocks"
    );
    Form work = state;
    Scalar logFactor = 0;
    for (Eigen::Index i = 0; i < constraint.coefficients.rows(); ++i)
    {
        auto const factor = [&] {
            if constexpr (isLinearEquality<Constraint>)
            {
                return equalityRow(work, blocks, constraint.coefficients.row(i), Scalar(constraint.values(i)));
            }
            else
            {
                return inequalityRow(
                    work,
                    blocks,
                    constraint.coefficients.row(i),
                    Scalar(constraint.lower(i)),
                    Scalar(constraint.upper(i))
                );
            }
        }();
        if (!factor)
        {
            return std::unexpected{factor.error()};
        }
        logFactor += *factor;
    }
    state = std::move(work);
    return logFactor;
}

/** constrainFormAt() of \a state with \a constraint's blocks resolved in its space. */
template <typename Form, typename Constraint>
[[nodiscard]] std::expected<typename Form::Scalar, NumericError>
constrainForm(Form & state, Constraint const & constraint)
{
    return constrainFormAt(state, constraint, resolveConstraint(constraint, state.space()));
}

/** Applies \a constraint, whose blocks \a blocks are resolved in the hybrid's space, to the component of each mode
 * of \a hybrid and reweights the modes by each component's log-factor (constrainFormAt()). A mode whose component
 * cannot meet the constraint keeps its component and takes weight zero. Whether some mode of positive weight can meet
 * it is found first, on copies of the components, so that an error leaves \a hybrid as it was.
 *
 * \returns the log of the factor by which the hybrid's total weight changed, which is its log-factor as a whole; or
 *          NumericError::ZeroSum, with \a hybrid unchanged, if no mode of positive weight can meet the constraint
 */
template <typename Component, typename ModeSpace, typename Allocator, typename Constraint, std::size_t Count>
[[nodiscard]] std::expected<typename HybridParams<Component, ModeSpace, Allocator>::Scalar, NumericError>
constrainHybridAt(
    HybridParams<Component, ModeSpace, Allocator> & hybrid,
    Constraint const & constraint,
    ConstraintBlocks<Count> const & blocks
)
{
    using Scalar = typename HybridParams<Component, ModeSpace, Allocator>::Scalar;
    Scalar const none = -Eigen::NumTraits<Scalar>::infinity();
    auto modes = hybrid.modes();
    auto logWeights = modes.logWeights().eval();
    auto before = LogSumExp<Scalar>{};
    auto after = LogSumExp<Scalar>{};
    before.add(logWeights);
    for (Eigen::Index m = 0; m < hybrid.size(); ++m)
    {
        auto copy = hybrid.conditional(m);
        if (auto const factor = constrainFormAt(copy, constraint, blocks))
        {
            after.add(Scalar(logWeights(m) + *factor));
        }
    }
    if (!(after.value() > none))
    {
        return std::unexpected{NumericError::ZeroSum};
    }
    for (Eigen::Index m = 0; m < hybrid.size(); ++m)
    {
        Scalar factor = none;
        hybrid.updateConditional(m, [&](auto & component) {
            if (auto const constrained = constrainFormAt(component, constraint, blocks))
            {
                factor = *constrained;
            }
        });
        logWeights(m) += factor;
    }
    modes.setLogWeights(logWeights);
    hybrid.setModes(std::move(modes));
    return Scalar(after.value() - before.value());
}

/** Applies \a constraint, its blocks resolved as \a blocks, to \a element, a %Gaussian form or a hybrid of them,
 * a component of a mixture or a point's distribution in a Rao-Blackwellized state.
 *
 * \returns the element's log-factor (constrainFormAt(), constrainHybridAt()), or the NumericError that left it
 *          unchanged
 */
template <typename Element, typename Constraint, std::size_t Count>
[[nodiscard]] std::expected<typename Element::Scalar, NumericError>
constrainElementAt(Element & element, Constraint const & constraint, ConstraintBlocks<Count> const & blocks)
{
    if constexpr (isConstrainableForm<Element>)
    {
        return constrainFormAt(element, constraint, blocks);
    }
    else
    {
        return constrainHybridAt(element, constraint, blocks);
    }
}

/** Whether \a T is a constraint that constrain() takes: a LinearEquality or a LinearInequality. */
template <typename T>
inline constexpr bool isConstraint = isLinearEquality<T> || isLinearInequality<T>;

/** \returns the moments of the particles \a particles, the rows of the blocks \a blocks, and the projection
 * of each particle's value onto \f$ D x = d \f$ of \a constraint: \f$ x_i \leftarrow x_i - P D^T (D P D^T)^+
 * (D x_i - d) \f$ with \f$ P \f$ the particles' weighted covariance, the metric of the %Gaussian forms' projection
 * (\ref Gupta2007 "Gupta and Hauser (2007)", Eq. (3.5) with \f$ W = P^{-1} \f$), so that it does not depend on the
 * blocks' units. \f$ (D P D^T)^+ \f$ is the pseudo-inverse of a complete orthogonal decomposition at
 * constraintTolerance(), so that a row the particles already agree on, as after the same constraint was applied
 * before, leaves them as they are; the particles' mean must meet the constraint along every such row, which is
 * checked before any particle moves.
 *
 * \returns nothing; NumericError::NotPositiveDefinite, with \a particles unchanged, if the particles all agree on a
 *          row of \f$ D x \f$ that differs from \f$ d \f$; or the WeightError of their weights' moments
 */
template <
    typename Space,
    typename Scalar,
    typename Allocator,
    typename Coefficients,
    typename Values,
    typename... Paths,
    std::size_t Count>
[[nodiscard]] std::expected<void, NumericError>
projectParticlesAt(
    ParticleSet<Space, SharedKernel, Scalar, Allocator> & particles,
    LinearEquality<Coefficients, Values, Paths...> const & constraint,
    ConstraintBlocks<Count> const & blocks
)
{
    using Set = ParticleSet<Space, SharedKernel, Scalar, Allocator>;
    using Matrix = typename Set::MomentsType::MatrixType;
    using Rows = MatrixOf<
        Scalar,
        Coefficients::RowsAtCompileTime,
        Set::DifferenceDimensionAtCompileTime,
        Coefficients::MaxRowsAtCompileTime,
        Set::MaxDifferenceDimensionAtCompileTime>;
    using Square = MatrixOf<
        Scalar,
        Coefficients::RowsAtCompileTime,
        Coefficients::RowsAtCompileTime,
        Coefficients::MaxRowsAtCompileTime,
        Coefficients::MaxRowsAtCompileTime>;
    using Gain = MatrixOf<
        Scalar,
        Set::DifferenceDimensionAtCompileTime,
        Coefficients::RowsAtCompileTime,
        Set::MaxDifferenceDimensionAtCompileTime,
        Coefficients::MaxRowsAtCompileTime>;
    using Residual = MatrixOf<Scalar, Coefficients::RowsAtCompileTime, 1, Coefficients::MaxRowsAtCompileTime, 1>;
    auto const moments = particles.moments();
    if (!moments)
    {
        return std::unexpected{moments.error()};
    }
    Eigen::Index const q = constraint.coefficients.rows();
    Eigen::Index const n = particles.differenceDimension();
    Rows scattered(q, n);
    for (Eigen::Index i = 0; i < q; ++i)
    {
        using RowType =
            MatrixOf<Scalar, 1, Set::DifferenceDimensionAtCompileTime, 1, Set::MaxDifferenceDimensionAtCompileTime>;
        scattered.row(i) = scatteredRow<RowType>(blocks, constraint.coefficients.row(i), n);
    }
    Matrix const covariance = symmetricFromLower<Matrix>(moments->covarianceLower());
    Gain const crossed = covariance * scattered.transpose();
    Square const innovation = scattered * crossed;
    // The size of the values D x - d is formed from, against which a residual or a spread is zero: the particles'
    // moments are rounded relative to it, so that the variance along a coordinate on which they all agree is
    // rounding, not zero, and the decomposition's own threshold, relative to its largest pivot, would take it for
    // a spread.
    Scalar size = Scalar(constraint.values.cwiseAbs().sum());
    for (Eigen::Index i = 0; i < q; ++i)
    {
        size += Scalar(Scalar(constraint.coefficients.row(i).cwiseAbs().sum()) * moments->mean().cwiseAbs().maxCoeff());
    }
    Scalar const tolerance = constraintTolerance<Scalar>();
    Scalar const floor = Scalar(Scalar(tolerance * size) * Scalar(tolerance * size));
    Scalar const largest = q > 0 ? Scalar(innovation.diagonal().cwiseAbs().maxCoeff()) : Scalar(0);
    auto decomposition = Eigen::CompleteOrthogonalDecomposition<Square>(q, q);
    decomposition.setThreshold(largest > floor ? Eigen::numext::maxi(tolerance, Scalar(floor / largest)) : Scalar(1));
    decomposition.compute(innovation);
    auto const residualOf = [&](auto const & value) {
        auto residual = internal::uninitialized<Residual>();
        residual.resize(q);
        for (Eigen::Index i = 0; i < q; ++i)
        {
            residual(i) = Scalar(constraintValue(blocks, constraint.coefficients.row(i), value) - constraint.values(i));
        }
        return residual;
    };
    Residual const meanResidual = residualOf(moments->mean());
    Residual const explained = innovation * decomposition.solve(meanResidual);
    if (Scalar((meanResidual - explained).cwiseAbs().maxCoeff()) > tolerance * size)
    {
        return std::unexpected{NumericError::NotPositiveDefinite};
    }
    Gain const gain = crossed * decomposition.pseudoInverse();
    particles.forEach([&](auto & particle) {
        typename Set::MomentsType::DifferenceVectorType const step = -(gain * residualOf(particle.state()));
        particle.setState(Emrys::plus(particles.space(), particle.state(), step));
    });
    return {};
}

/** Zeroes the weight of each particle of \a particles outside \a constraint's bounds, \f$ a \le D x_i \le b \f$:
 * the indicator of the bounds as a likelihood, which truncates the particles' density at them.
 *
 * \returns nothing, or NumericError::ZeroSum, with \a particles unchanged, if no particle of positive weight lies
 *          inside the bounds
 */
template <
    typename Space,
    typename Scalar,
    typename Allocator,
    typename Coefficients,
    typename Bounds,
    typename... Paths,
    std::size_t Count>
[[nodiscard]] std::expected<void, NumericError>
truncateParticlesAt(
    ParticleSet<Space, SharedKernel, Scalar, Allocator> & particles,
    LinearInequality<Coefficients, Bounds, Paths...> const & constraint,
    ConstraintBlocks<Count> const & blocks
)
{
    auto const inside = [&](auto const & value) {
        for (Eigen::Index i = 0; i < constraint.coefficients.rows(); ++i)
        {
            Scalar const d = constraintValue(blocks, constraint.coefficients.row(i), value);
            if (!(d >= Scalar(constraint.lower(i)) && d <= Scalar(constraint.upper(i))))
            {
                return false;
            }
        }
        return true;
    };
    auto kept = LogSumExp<Scalar>{};
    for (Eigen::Index k = 0; k < particles.size(); ++k)
    {
        if (inside(particles.state(k)))
        {
            kept.add(particles.logWeight(k));
        }
    }
    if (!(kept.value() > -Eigen::NumTraits<Scalar>::infinity()))
    {
        return std::unexpected{NumericError::ZeroSum};
    }
    particles.reweight([&](auto const & particle) {
        return inside(particle.state()) ? Scalar(0) : -Eigen::NumTraits<Scalar>::infinity();
    });
    return {};
}

}  // namespace internal

/** \ingroup Models
 * Applies \a constraint, made by equality() or inequality(), to \a state, a %Gaussian in the covariance,
 * square-root, or U-D form, such as a KalmanFilter's state() (decisions.md [state-constraints]).
 *
 * An equality \f$ D x = d \f$ projects the estimate onto the constraint surface in the metric of its covariance, the
 * constrained estimate of least error covariance among the projections (\ref Simon2002 "Simon and Chia (2002)", as
 * given in \ref Gupta2007 "Gupta and Hauser (2007)", §3.1, Eqs. (3.5) and (3.9)): \f$ \tilde x = \hat x - P D^T
 * (D P D^T)^{-1} (D \hat x - d) \f$ and \f$ \tilde P = (I - P D^T (D P D^T)^{-1} D) P \f$. That is the Kalman update
 * by \f$ D x \f$ observed without noise, which each form folds in one row at a time without forming
 * \f$ R^{-1} \f$, so the ill-conditioning of a measurement given a tiny \f$ R \f$ in its place does not arise. The
 * result's covariance is singular along \f$ D \f$: correct, not an error. Sigma-point methods spread from pivoted
 * axes and take it; a density read before the next propagation adds noise needs
 * <tt>toDensity(roots::ridge())</tt> (decisions.md [covariance-repair]), knowing that the ridge widens the
 * constrained directions.
 *
 * An inequality \f$ a \le D x \le b \f$ truncates the %Gaussian at each row's bounds and replaces it by the
 * truncated density's mean and covariance, one row at a time in order (\ref Simon2010 "Simon and Simon (2010)"):
 * an approximation, since the truncated density is not %Gaussian, and one that depends on the rows' order. It moves
 * an estimate that meets the bounds too, toward their inside, as the truncated density's mean does.
 *
 * A row the state is already certain of, to a relative \f$ 10^{-12} \f$ in \c double (Eigen's dummy precision),
 * changes nothing if the state meets it: applying an equality again after a propagation that preserves it is free.
 * On a group or another space with a reset, the step that moves the mean carries the covariance as an update's does
 * [covariance-reset].
 *
 * \returns nothing; or, with \a state unchanged, NumericError::NotPositiveDefinite where \a state is certain of a
 *          value of \f$ D x \f$ that an equality contradicts, NumericError::ZeroSum where it is certain of one
 *          outside an inequality's bounds, or the GaussianError of the form's update
 */
template <typename State, typename Constraint>
    requires(internal::isConstrainableForm<State> && internal::isConstraint<Constraint>)
[[nodiscard]] std::expected<void, NumericError>
constrain(State & state, Constraint const & constraint)
{
    return internal::constrainForm(state, constraint).transform([](auto) {});
}

/** \ingroup Models
 * The information forms take no constraint: their update adds \f$ H^T R^{-1} H \f$ to the precision, which an
 * equality's \f$ R = 0 \f$ makes infinite, and they hold no covariance for a truncation to change. A static_assert
 * names the conversion.
 */
template <typename State, typename Constraint>
    requires(internal::isRefusedInfoForm<State> && internal::isConstraint<Constraint>)
std::expected<void, NumericError>
constrain(State &, Constraint const &)
{
    static_assert(
        internal::alwaysFalse<State>,
        "an information form takes no constraint: an equality makes its precision infinite, and it holds no "
        "covariance to truncate; convert the state with toGaussian() or toSqrt(), constrain it, and convert it back "
        "(decisions.md [state-constraints])"
    );
    return {};
}

/** \ingroup Models
 * Applies \a constraint to each component of \a mixture, a mixture of %Gaussians in the covariance, square-root, or
 * U-D form, such as a GaussianMixtureFilter's state(), as constrain() does to one, and reweights each component by
 * what the constraint says of it: by the density of an equality's values under it, \f$ \mathcal{N}(d; D \mu_k,
 * D P_k D^T) \f$, the exact conditioning of the mixture on \f$ D x = d \f$, and by the mass it gives an inequality's
 * bounds, \f$ P_k(a \le D x \le b) \f$, the truncated mixture's weights (decisions.md [state-constraints]). A
 * component that cannot meet the constraint is removed, and the weights are normalized.
 *
 * Whether some component meets the constraint is found first, on copies of the components, so that an error leaves
 * the mixture as it was; the constraint's work is then done again on the components themselves.
 *
 * \returns nothing, or, with \a mixture unchanged, NumericError::ZeroSum if no component can meet the constraint, or
 *          the WeightError of its weights
 */
template <typename Component, typename Allocator, typename Constraint>
    requires(internal::isConstrainableForm<Params<Component>> && internal::isConstraint<Constraint>)
[[nodiscard]] std::expected<void, NumericError>
constrain(MixtureParams<Component, Allocator> & mixture, Constraint const & constraint)
{
    using Scalar = typename MixtureParams<Component, Allocator>::Scalar;
    Scalar const none = -Eigen::NumTraits<Scalar>::infinity();
    auto kept = LogSumExp<Scalar>{};
    for (auto const & entry : mixture)
    {
        auto copy = entry.component;
        if (auto const factor = internal::constrainForm(copy, constraint))
        {
            kept.add(Scalar(entry.logWeight + *factor));
        }
    }
    if (!(kept.value() > none))
    {
        return std::unexpected{NumericError::ZeroSum};
    }
    mixture.reweight([&](auto & entry) {
        Scalar factor = none;
        entry.updateComponent([&](auto & component) {
            if (auto const constrained = internal::constrainForm(component, constraint))
            {
                factor = *constrained;
            }
        });
        return factor;
    });
    mixture.removeIf([&](auto const & entry) {
        return !(entry.logWeight > none);
    });
    if (auto const normalized = mixture.normalize(); !normalized)
    {
        return std::unexpected{normalized.error()};
    }
    return {};
}

/** \ingroup Models
 * Applies \a constraint to the component of each mode of \a hybrid, a hybrid of %Gaussians in the covariance,
 * square-root, or U-D form, such as an ImmFilter's state(), and reweights the modes as constrain() of a mixture
 * reweights its components (decisions.md [state-constraints]). A mode whose component cannot meet the constraint
 * keeps its component and takes weight zero.
 *
 * \returns nothing, or, with \a hybrid unchanged, NumericError::ZeroSum if no mode's component can meet the
 *          constraint
 */
template <typename Component, typename ModeSpace, typename Allocator, typename Constraint>
    requires(internal::isConstrainableForm<Params<Component>> && internal::isConstraint<Constraint>)
[[nodiscard]] std::expected<void, NumericError>
constrain(HybridParams<Component, ModeSpace, Allocator> & hybrid, Constraint const & constraint)
{
    return internal::constrainHybridAt(hybrid, constraint, internal::resolveConstraint(constraint, hybrid.space()))
        .transform([](auto) {});
}

/** \ingroup Models
 * Applies \a constraint to \a particles, such as a ParticleFilter's state() (decisions.md [state-constraints]). An
 * inequality zeroes the weight of each particle outside its bounds, the indicator of the bounds taken as a
 * likelihood, which truncates the particles' density exactly. An equality, which no particle meets with probability
 * one, moves each particle onto the constraint surface by the projection the %Gaussian forms take, in the metric of
 * the particles' weighted covariance (\ref Gupta2007 "Gupta and Hauser (2007)", Eq. (3.5) with \f$ W = P^{-1} \f$),
 * and keeps the weights; the particles' spread along the surface is kept, and their spread across it is lost.
 *
 * \returns nothing; or, with \a particles unchanged, NumericError::ZeroSum if no particle of positive weight lies
 *          inside an inequality's bounds, NumericError::NotPositiveDefinite if every particle agrees on a value of
 *          \f$ D x \f$ that an equality contradicts, or the WeightError of the weights
 */
template <typename Space, typename Scalar, typename Allocator, typename Constraint>
    requires internal::isConstraint<Constraint>
[[nodiscard]] std::expected<void, NumericError>
constrain(ParticleSet<Space, SharedKernel, Scalar, Allocator> & particles, Constraint const & constraint)
{
    auto const blocks = internal::resolveConstraint(constraint, particles.space());
    if constexpr (internal::isLinearEquality<Constraint>)
    {
        return internal::projectParticlesAt(particles, constraint, blocks);
    }
    else
    {
        return internal::truncateParticlesAt(particles, constraint, blocks);
    }
}

namespace internal
{

/** Write access to the parts of the Rao-Blackwellized states that constrain() changes, each touching the state's
 * stamp as a mutator does (decisions.md [view-stamp]).
 */
struct ConstraintAccess
{
    /** \returns the particles of \a state, a ParticleGaussianParams, to move or reweight */
    template <typename State>
    [[nodiscard]] static auto &
    particles(State & state)
    {
        state.m_stamp.touchValues();
        return state.m_particles;
    }

    /** \returns the points' distributions over the rest of \a state, to condition */
    template <typename State>
    [[nodiscard]] static auto &
    conditionals(State & state)
    {
        state.m_stamp.touchValues();
        return state.m_conditionals;
    }

    /** \returns the log-weights of the live cells of \a state, a GridGaussianParams, to change */
    template <typename State>
    [[nodiscard]] static auto &
    cellLogWeights(State & state)
    {
        state.m_stamp.touchShape();
        return state.m_logWeights;
    }

    /** Normalizes the cells' weights of \a state and removes the cells of weight zero. */
    template <typename State>
    static void
    normalizeCells(State & state)
    {
        state.normalizeAndRemoveDead();
    }

    /** Sets the center of each live cell of \a state, whose grid stores its centers, to the columns of \a centers,
     * one per live cell in order.
     */
    template <typename State, typename Centers>
    static void
    setLiveCenters(State & state, Centers const & centers)
    {
        state.m_stamp.touchValues();
        auto & stored = state.m_grid.m_centers;
        Eigen::Index const rows = centers.rows();
        for (Eigen::Index i = 0; i < centers.cols(); ++i)
        {
            Eigen::Index const cell = state.m_cells[std::size_t(i)];
            for (Eigen::Index k = 0; k < rows; ++k)
            {
                stored[std::size_t(cell * rows + k)] = centers(k, i);
            }
        }
    }
};

/** Whether every block the constraint \a C names lies in the block \a Sampled names. */
template <typename Sampled, typename C>
inline constexpr bool constraintInSampled = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Sampled, typename Coefficients, typename Values, typename... Paths>
inline constexpr bool constraintInSampled<Sampled, LinearEquality<Coefficients, Values, Paths...>> =
    (pathLiesIn<Paths, Sampled> && ...);

template <typename Sampled, typename Coefficients, typename Bounds, typename... Paths>
inline constexpr bool constraintInSampled<Sampled, LinearInequality<Coefficients, Bounds, Paths...>> =
    (pathLiesIn<Paths, Sampled> && ...);
/// \endcond

/** Whether every block the constraint \a C names lies outside the block \a Sampled names, neither in it nor
 * holding it.
 */
template <typename Sampled, typename C>
inline constexpr bool constraintInRest = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Sampled, typename Coefficients, typename Values, typename... Paths>
inline constexpr bool constraintInRest<Sampled, LinearEquality<Coefficients, Values, Paths...>> =
    ((!pathLiesIn<Paths, Sampled> && !pathLiesIn<Sampled, Paths>) && ...);

template <typename Sampled, typename Coefficients, typename Bounds, typename... Paths>
inline constexpr bool constraintInRest<Sampled, LinearInequality<Coefficients, Bounds, Paths...>> =
    ((!pathLiesIn<Paths, Sampled> && !pathLiesIn<Sampled, Paths>) && ...);

/// \endcond

/** Checks that the constraint \a C names blocks of a Rao-Blackwellized state's block \a Sampled alone or of its rest
 * alone.
 */
template <typename Sampled, typename C>
consteval void
checkConstraintSplit()
{
    static_assert(
        constraintInSampled<Sampled, C> || constraintInRest<Sampled, C>,
        "a constraint on a Rao-Blackwellized state names blocks of its sampled block alone, or of the "
        "rest alone, not of both (decisions.md [state-constraints])"
    );
}

/** \returns \a blocks, resolved in a whole state, as rows of its block at \a sampledValues and \a sampledDifferences
 * alone, which holds them
 */
template <std::size_t Count>
[[nodiscard]] ConstraintBlocks<Count>
blocksInSampled(ConstraintBlocks<Count> blocks, BlockRows sampledValues, BlockRows sampledDifferences)
{
    for (std::size_t b = 0; b < Count; ++b)
    {
        blocks.values[b].start -= sampledValues.start;
        blocks.differences[b].start -= sampledDifferences.start;
    }
    return blocks;
}

/** \returns \a blocks, resolved in a whole state, as rows of the rest of it without its block at \a sampledValues
 * and \a sampledDifferences, which holds none of them; the rest keeps the order of the state's other blocks
 */
template <std::size_t Count>
[[nodiscard]] ConstraintBlocks<Count>
blocksInRest(ConstraintBlocks<Count> blocks, BlockRows sampledValues, BlockRows sampledDifferences)
{
    for (std::size_t b = 0; b < Count; ++b)
    {
        if (blocks.values[b].start > sampledValues.start)
        {
            blocks.values[b].start -= sampledValues.size;
        }
        if (blocks.differences[b].start > sampledDifferences.start)
        {
            blocks.differences[b].start -= sampledDifferences.size;
        }
    }
    return blocks;
}

/** Applies \a constraint, resolved as \a blocks in the rest's space, to each point's own distribution of
 * \a conditionals, a store of PerPointCovariance, \a count of them, and reweights the points by their log-factors
 * (constrainElementAt()) through \a reweight, called with a function from a point's position to its log-factor, or
 * \f$ -\infty \f$ for a point that cannot meet the constraint. \a logWeightOf gives a point's log-weight. Whether
 * some point of positive weight can meet it is found first, on copies of the distributions.
 *
 * \returns nothing, or NumericError::ZeroSum, with nothing changed, if no point of positive weight can meet it
 */
template <typename Conditionals, typename Constraint, std::size_t Count, typename LogWeightOf, typename Reweight>
[[nodiscard]] std::expected<void, NumericError>
constrainPerPoint(
    Conditionals & conditionals,
    Constraint const & constraint,
    ConstraintBlocks<Count> const & blocks,
    Eigen::Index count,
    LogWeightOf const & logWeightOf,
    Reweight const & reweight
)
{
    using Scalar = typename Conditionals::Scalar;
    Scalar const none = -Eigen::NumTraits<Scalar>::infinity();
    auto kept = LogSumExp<Scalar>{};
    for (Eigen::Index i = 0; i < count; ++i)
    {
        auto copy = std::as_const(conditionals).conditional(i);
        if (auto const factor = constrainElementAt(copy, constraint, blocks))
        {
            kept.add(Scalar(logWeightOf(i) + *factor));
        }
    }
    if (!(kept.value() > none))
    {
        return std::unexpected{NumericError::ZeroSum};
    }
    reweight([&](Eigen::Index i) {
        auto const factor = constrainElementAt(conditionals.conditional(i), constraint, blocks);
        return factor ? *factor : none;
    });
    return {};
}

/** Applies the equality \a constraint, resolved as \a blocks in the rest's space, to the points of \a conditionals,
 * a store of SharedCovariance, \a count of them, whose rest has no reset, and reweights them as
 * constrainPerPoint() does. The covariance's update does not depend on a point's mean, so each row's gain is taken
 * once from the shared covariance, which stays shared, and every mean moves by it (equalityRow()).
 *
 * \returns nothing, or, with nothing changed, NumericError::ZeroSum if no point of positive weight meets the rows the
 *          covariance is certain of
 */
template <typename Conditionals, typename Constraint, std::size_t Count, typename LogWeightOf, typename Reweight>
[[nodiscard]] std::expected<void, NumericError>
constrainShared(
    Conditionals & conditionals,
    Constraint const & constraint,
    ConstraintBlocks<Count> const & blocks,
    Eigen::Index count,
    LogWeightOf const & logWeightOf,
    Reweight const & reweight
)
{
    using Scalar = typename Conditionals::Scalar;
    using Matrix = std::remove_cvref_t<decltype(conditionals.sharedCovariance())>;
    using Vector = MatrixOf<Scalar, Matrix::RowsAtCompileTime, 1, Matrix::MaxRowsAtCompileTime, 1>;
    using RowType = MatrixOf<Scalar, 1, Matrix::RowsAtCompileTime, 1, Matrix::MaxRowsAtCompileTime>;
    using Gains = Eigen::Matrix<
        Scalar,
        Matrix::RowsAtCompileTime,
        Eigen::Dynamic,
        Eigen::ColMajor,
        Matrix::MaxRowsAtCompileTime,
        Eigen::Dynamic>;
    Scalar const none = -Eigen::NumTraits<Scalar>::infinity();
    Scalar const tolerance = constraintTolerance<Scalar>();
    Eigen::Index const q = constraint.coefficients.rows();
    Matrix cov = symmetricFromLower<Matrix>(conditionals.sharedCovariance());
    Eigen::Index const n = cov.rows();
    Gains gains(n, q);
    Eigen::Array<Scalar, Eigen::Dynamic, 1> variances(q);
    for (Eigen::Index r = 0; r < q; ++r)
    {
        auto const h = scatteredRow<RowType>(blocks, constraint.coefficients.row(r), n);
        Vector const crossed = cov * h.transpose();
        Scalar const variance = Scalar(h.dot(crossed.transpose()));
        Scalar spread = 0;
        for (Eigen::Index j = 0; j < n; ++j)
        {
            spread += Scalar(Eigen::numext::abs(Scalar(h(j))) * Eigen::numext::sqrt(Scalar(cov(j, j))));
        }
        bool const certain = variance <= tolerance * spread * spread;
        variances(r) = certain ? Scalar(0) : variance;
        gains.col(r) = certain ? Vector(Vector::Zero(n)) : Vector(crossed / variance);
        if (!certain)
        {
            cov.noalias() -= crossed * crossed.transpose() / variance;
        }
    }
    auto const apply = [&](Vector & mean) -> std::expected<Scalar, NumericError> {
        Scalar factor = 0;
        for (Eigen::Index r = 0; r < q; ++r)
        {
            auto const row = constraint.coefficients.row(r);
            Scalar const residual = Scalar(Scalar(constraint.values(r)) - constraintValue(blocks, row, mean));
            if (variances(r) == Scalar(0))
            {
                Scalar size = Eigen::numext::abs(Scalar(constraint.values(r)));
                size += Scalar(Scalar(row.cwiseAbs().sum()) * mean.cwiseAbs().maxCoeff());
                if (Eigen::numext::abs(residual) > tolerance * size)
                {
                    return std::unexpected{NumericError::ZeroSum};
                }
                continue;
            }
            mean = Emrys::plus(conditionals.space(), mean, Vector(gains.col(r) * residual));
            factor -= Scalar(
                (log2Pi<Scalar>() + Eigen::numext::log(variances(r)) + residual * residual / variances(r)) / Scalar(2)
            );
        }
        return factor;
    };
    auto means = conditionals.means();
    auto kept = LogSumExp<Scalar>{};
    for (Eigen::Index i = 0; i < count; ++i)
    {
        Vector mean = means.col(i);
        if (auto const factor = apply(mean))
        {
            kept.add(Scalar(logWeightOf(i) + *factor));
        }
    }
    if (!(kept.value() > none))
    {
        return std::unexpected{NumericError::ZeroSum};
    }
    reweight([&](Eigen::Index i) {
        Vector mean = means.col(i);
        auto const factor = apply(mean);
        if (!factor)
        {
            return none;
        }
        means.col(i) = mean;
        return *factor;
    });
    conditionals.sharedSpread() = cov;
    return {};
}

/** constrainShared() of a store whose shared covariance is held as factors, in the square-root or U-D form: each
 * point's %Gaussian is constrained as constrainPerPoint() constrains one, and since the update of the factors does not
 * depend on the point's mean, every point that meets the constraint gives the same factors, which stay shared.
 *
 * \returns what constrainShared() returns
 */
template <typename Conditionals, typename Constraint, std::size_t Count, typename LogWeightOf, typename Reweight>
[[nodiscard]] std::expected<void, NumericError>
constrainSharedFactors(
    Conditionals & conditionals,
    Constraint const & constraint,
    ConstraintBlocks<Count> const & blocks,
    Eigen::Index count,
    LogWeightOf const & logWeightOf,
    Reweight const & reweight
)
{
    using Scalar = typename Conditionals::Scalar;
    using Form = PointForm<typename Conditionals::ConditionalType>;
    Scalar const none = -Eigen::NumTraits<Scalar>::infinity();
    auto spread = conditionals.sharedSpread();
    auto kept = LogSumExp<Scalar>{};
    for (Eigen::Index i = 0; i < count; ++i)
    {
        auto copy = conditionals.conditional(i);
        if (auto const factor = constrainElementAt(copy, constraint, blocks))
        {
            kept.add(Scalar(logWeightOf(i) + *factor));
            spread = Form::spreadOf(copy);
        }
    }
    if (!(kept.value() > none))
    {
        return std::unexpected{NumericError::ZeroSum};
    }
    reweight([&](Eigen::Index i) {
        auto copy = conditionals.conditional(i);
        auto const factor = constrainElementAt(copy, constraint, blocks);
        if (!factor)
        {
            return none;
        }
        conditionals.means().col(i) = copy.mean();
        return *factor;
    });
    conditionals.sharedSpread() = spread;
    return {};
}

/** Applies \a constraint, resolved as \a blocks in the rest's space, to the rest of a Rao-Blackwellized state whose
 * points' distributions are \a conditionals, \a Shared or not: constrainShared() for an equality on a shared
 * covariance, which a rest with a reset or a truncation cannot keep shared, so both are refused at compile time;
 * constrainPerPoint() otherwise.
 */
template <
    bool Shared,
    typename RestSpace,
    typename Conditionals,
    typename Constraint,
    std::size_t Count,
    typename LogWeightOf,
    typename Reweight>
[[nodiscard]] std::expected<void, NumericError>
constrainRest(
    Conditionals & conditionals,
    Constraint const & constraint,
    ConstraintBlocks<Count> const & blocks,
    Eigen::Index count,
    LogWeightOf const & logWeightOf,
    Reweight const & reweight
)
{
    if constexpr (Shared)
    {
        static_assert(
            isLinearEquality<Constraint>,
            "a truncation gives each point a covariance of its own, so a Rao-Blackwellized state with "
            "SharedCovariance takes only an equality on the rest; use PerPointCovariance for an inequality "
            "(decisions.md [state-constraints])"
        );
        static_assert(
            carriesNothing<carries::Reset, RestSpace>,
            "the reset after a projection depends on each point's step, so a Rao-Blackwellized state with "
            "SharedCovariance takes a constraint on the rest only where the rest has no reset; use "
            "PerPointCovariance (decisions.md [state-constraints])"
        );
        if constexpr (RootPointGaussian<typename Conditionals::ConditionalType>)
        {
            return constrainSharedFactors(conditionals, constraint, blocks, count, logWeightOf, reweight);
        }
        else
        {
            return constrainShared(conditionals, constraint, blocks, count, logWeightOf, reweight);
        }
    }
    else
    {
        return constrainPerPoint(conditionals, constraint, blocks, count, logWeightOf, reweight);
    }
}

}  // namespace internal

/** \ingroup Models
 * Applies \a constraint to \a state, the state of an RbParticleFilter (decisions.md [state-constraints]). A
 * constraint names blocks of the sampled block alone, or of the rest alone:
 * - on the sampled block, the particles are constrained as constrain() of a ParticleSet constrains them, an equality
 *   moving them onto the constraint surface and an inequality zeroing the weights outside its bounds, and each keeps
 *   its distribution over the rest;
 * - on the rest, each particle's distribution is constrained as constrain() of a %Gaussian or of a hybrid constrains
 *   it, and the particle reweighted by what the constraint says of it, as constrain() of a mixture reweights a
 *   component. With SharedCovariance the covariance stays shared, so the state takes only an equality there, on a
 *   rest with no reset.
 *
 * \returns nothing, or the NumericError of the particles' or the distributions' constraint, with \a state unchanged
 */
template <
    Space S,
    typename Path,
    typename Covariance,
    RealScalar Scalar,
    typename Allocator,
    typename Component,
    typename Constraint>
    requires internal::isConstraint<Constraint>
[[nodiscard]] std::expected<void, NumericError>
constrain(
    ParticleGaussianParams<S, Path, Covariance, SharedKernel, Scalar, Allocator, Component> & state,
    Constraint const & constraint
)
{
    using PointsState = ParticleGaussianParams<S, Path, Covariance, SharedKernel, Scalar, Allocator, Component>;
    internal::checkConstraintSplit<Path, Constraint>();
    auto const blocks = internal::resolveConstraint(constraint, state.space());
    if constexpr (internal::constraintInSampled<Path, Constraint>)
    {
        auto const local = internal::blocksInSampled(blocks, state.sampledRows(), state.sampledDifferenceRows());
        auto & particles = internal::ConstraintAccess::particles(state);
        if constexpr (internal::isLinearEquality<Constraint>)
        {
            return internal::projectParticlesAt(particles, constraint, local);
        }
        else
        {
            return internal::truncateParticlesAt(particles, constraint, local);
        }
    }
    else
    {
        auto const local = internal::blocksInRest(blocks, state.sampledRows(), state.sampledDifferenceRows());
        auto & particles = internal::ConstraintAccess::particles(state);
        auto & conditionals = internal::ConstraintAccess::conditionals(state);
        return internal::constrainRest<std::is_same_v<Covariance, SharedCovariance>, typename PointsState::RestSpace>(
            conditionals,
            constraint,
            local,
            particles.size(),
            [&](Eigen::Index i) {
                return particles.logWeight(i);
            },
            [&](auto const & factorOf) {
                particles.reweight([&](auto const & particle) {
                    return factorOf(particle.index());
                });
            }
        );
    }
}

/** \ingroup Models
 * Applies \a constraint to \a state, the state of an RbPointMassFilter (decisions.md [state-constraints]). A constraint
 * names blocks of the sampled block alone, or of the rest alone:
 * - on the sampled block, an inequality zeroes the weight of each cell whose center lies outside its bounds, and an
 *   equality projects the centers of the live cells onto the constraint surface, in the metric of their weighted
 *   covariance, as constrain() of a ParticleSet projects particles. A regular grid's centers are fixed by its first
 *   center, its spacing, and its counts, so it takes no equality there, which is refused at compile time; a grid of
 *   stored points (pointGrid()) does. Each cell keeps its distribution over the rest.
 * - on the rest, each cell's distribution is constrained and the cell reweighted, as constrain() of an
 *   RbParticleFilter's state does it to a particle.
 * The cells' weights are then normalized, and the cells of weight zero removed.
 *
 * \returns nothing, or the NumericError of the cells' or the distributions' constraint, with \a state unchanged
 */
template <typename Grid, typename Covariance, typename Component, typename Constraint>
    requires internal::isConstraint<Constraint>
[[nodiscard]] std::expected<void, NumericError>
constrain(GridGaussianParams<Grid, Covariance, Component> & state, Constraint const & constraint)
{
    using PointsState = GridGaussianParams<Grid, Covariance, Component>;
    using Scalar = typename PointsState::Scalar;
    using Path = typename Grid::PathType;
    Scalar const none = -Eigen::NumTraits<Scalar>::infinity();
    internal::checkConstraintSplit<Path, Constraint>();
    auto const blocks = internal::resolveConstraint(constraint, state.grid().space());
    BlockRows const sampledValues = state.grid().sampledRows();
    BlockRows const sampledDifferences = state.grid().sampledDifferenceRows();
    if constexpr (internal::constraintInSampled<Path, Constraint>)
    {
        auto const local = internal::blocksInSampled(blocks, sampledValues, sampledDifferences);
        if constexpr (internal::isLinearEquality<Constraint>)
        {
            static_assert(
                !Grid::Regular,
                "a regular grid's centers are fixed by its first center, its spacing, and its counts, so an equality "
                "cannot move them; lay the grid with pointGrid() to constrain its centers (decisions.md "
                "[state-constraints])"
            );
            using SampledSpace = typename PointsState::SampledSpace;
            auto centers = ParticleSet<SampledSpace, SharedKernel, Scalar>{state.grid().sampledSpace()};
            for (Eigen::Index i = 0; i < state.size(); ++i)
            {
                centers.add(state.logWeight(i), state.center(i));
            }
            if (auto const projected = internal::projectParticlesAt(centers, constraint, local); !projected)
            {
                return projected;
            }
            internal::ConstraintAccess::setLiveCenters(state, centers.states());
            return {};
        }
        else
        {
            auto kept = LogSumExp<Scalar>{};
            auto const inside = [&](auto const & center) {
                for (Eigen::Index r = 0; r < constraint.coefficients.rows(); ++r)
                {
                    Scalar const d = internal::constraintValue(local, constraint.coefficients.row(r), center);
                    if (!(d >= Scalar(constraint.lower(r)) && d <= Scalar(constraint.upper(r))))
                    {
                        return false;
                    }
                }
                return true;
            };
            for (Eigen::Index i = 0; i < state.size(); ++i)
            {
                if (inside(state.center(i)))
                {
                    kept.add(state.logWeight(i));
                }
            }
            if (!(kept.value() > none))
            {
                return std::unexpected{NumericError::ZeroSum};
            }
            auto & logWeights = internal::ConstraintAccess::cellLogWeights(state);
            for (Eigen::Index i = 0; i < state.size(); ++i)
            {
                if (!inside(state.center(i)))
                {
                    logWeights[std::size_t(i)] = none;
                }
            }
            internal::ConstraintAccess::normalizeCells(state);
            return {};
        }
    }
    else
    {
        auto const local = internal::blocksInRest(blocks, sampledValues, sampledDifferences);
        auto & conditionals = internal::ConstraintAccess::conditionals(state);
        auto const constrained =
            internal::constrainRest<std::is_same_v<Covariance, SharedCovariance>, typename PointsState::RestSpace>(
                conditionals,
                constraint,
                local,
                state.size(),
                [&](Eigen::Index i) {
                    return state.logWeight(i);
                },
                [&](auto const & factorOf) {
                    auto & logWeights = internal::ConstraintAccess::cellLogWeights(state);
                    for (Eigen::Index i = 0; i < Eigen::Index(logWeights.size()); ++i)
                    {
                        logWeights[std::size_t(i)] += factorOf(i);
                    }
                }
            );
        if (!constrained)
        {
            return constrained;
        }
        internal::ConstraintAccess::normalizeCells(state);
        return {};
    }
}

}  // namespace Emrys
