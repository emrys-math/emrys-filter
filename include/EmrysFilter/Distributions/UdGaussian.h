#pragma once

/** \file
 * The U-D form of the %Gaussian (decisions.md [gaussian-forms]): its parameters UdGaussianParams, which hold a mean and
 * the factors of the covariance \f$ U D U^T \f$, a unit upper-triangular \f$ U \f$ and a diagonal \f$ D \f$
 * (UdFactorization.h), its marginal<Path>() by modifiedWeightedGramSchmidt(), its ComponentTraits, and toUd(), which
 * converts any form to it. Its density is a UdGaussian, a FormGaussian. Read InfoGaussian.h next.
 */

#include <expected>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Print.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Core/Stamp.h>
#include <EmrysFilter/Core/Triangularization.h>
#include <EmrysFilter/Core/UdFactorization.h>
#include <EmrysFilter/Distributions/Component.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/Statistics.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Indexing.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Selection.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Distributions/ZeroMean.h>

namespace Emrys
{

namespace internal
{

template <typename Source, typename Selection, typename SubSpace>
class UdComponentMarginal;

struct UdAccess;

}  // namespace internal

/** \ingroup Distributions
 * \brief A %Gaussian kept as a mean and the factors \f$ U \f$ and \f$ D \f$ of its covariance.
 *
 * The [multivariate normal distribution](https://en.wikipedia.org/wiki/Multivariate_normal_distribution)
 * with covariance \f$ \Sigma = U D U^T \f$, where the unit upper-triangular \f$ U \f$ and the diagonal \f$ D \f$ are
 * what is stored and the covariance is formed only on request (decisions.md [gaussian-forms]): the factorization of
 * \ref Bierman1977 "Bierman (1977)", as given in \ref Thornton1976 "Thornton (1976)", Eq. (2.48). A filter that keeps
 * it updates the factors by biermanUpdate() and modifiedWeightedGramSchmidt(), which add and subtract no covariances
 * and take no square root, so no entry of \f$ D \f$ becomes negative and the covariance the factors stand for stays
 * positive semidefinite, where the covariance form's subtraction can lose that. It is the square-root form's
 * alternative where a square root is costly, and the form of a filter whose measurements arrive as scalars.
 *
 * Only the part of \f$ U \f$ above its diagonal is kept of a matrix passed in: the diagonal is set to one and what is
 * below it to zero. No entry of \f$ D \f$ may be negative, which the constructors and setUd() assert rather than
 * return as an error: no step of a filter makes one, so one can come only from the caller. A zero in \f$ D \f$ makes
 * the covariance singular:
 * covariance() and covarianceRoot() still succeed, and precision(), precisionRoot(), and toDensity() return
 * GaussianError::NotPositiveDefinite.
 *
 * The space and dimension contract is Gaussian's [sizes-and-dimensions]: the mean is a value with valueDimension()
 * coordinates, normalized whenever it is set, and the factors are over its differences. toDensity() returns a
 * FormGaussian, which checks this object for changes as Gaussian checks a GaussianParams. marginal<Path>() returns
 * parameters, since its factors are computed rather than selected; a conditional goes through toGaussian() and back.
 * insert() and erase() change the factors themselves, by modifiedWeightedGramSchmidt().
 *
 * covarianceRoot() and precisionRoot() are the roots the factors give without a factorization,
 * \f$ U D^{1/2} \f$ and \f$ D^{-1/2} U^{-1} \f$, both upper triangular (RootTriangle), where the covariance
 * and square-root forms' are lower triangular; toSqrt() gives the lower-triangular root.
 *
 * It is a Component [component-first], as the square-root form is: a mixture or a hybrid holds it, collapsing
 * by modifiedWeightedGramSchmidt() without forming a covariance, and the Gaussian mixture and IMM filters run the
 * U-D steps on each component. It is an UncertainInput by its upper-triangular covarianceRoot().
 *
 * \tparam Space_   space of the coordinates (see \ref Spaces)
 * \tparam Scalar_  scalar type, \c double by default
 *
 * \sa toUd(), UdFactors, class GaussianParams, GaussianForm, rootTriangle
 */
template <Space Space_, RealScalar Scalar_ = double>
class UdGaussianParams
{
public:

    using MomentsType = Moments<Space_, Scalar_>;                             ///< the mean and covariance together
    using Scalar = typename MomentsType::Scalar;                              ///< the scalar type
    using Index = typename MomentsType::Index;                                ///< Eigen's index type
    using VectorType = typename MomentsType::VectorType;                      ///< a value, such as the mean
    using DifferenceVectorType = typename MomentsType::DifferenceVectorType;  ///< a difference, such as a residual
    using MatrixType = typename MomentsType::MatrixType;                      ///< a matrix over differences
    using SpaceType = Space_;                                                 ///< the space the values live in
    using DensityType = FormGaussian<UdGaussianParams>;                       ///< the view toDensity() returns
    using UdType = UdFactors<MatrixType>;                                     ///< \f$ U \f$ and \f$ D \f$ together

    /// the length of a value, or Eigen::Dynamic
    static constexpr int ValueDimensionAtCompileTime = MomentsType::ValueDimensionAtCompileTime;

    /// a bound on the length of a value, or Eigen::Dynamic
    static constexpr int MaxValueDimensionAtCompileTime = MomentsType::MaxValueDimensionAtCompileTime;

    /// the length of a difference and the rows of the factors, or Eigen::Dynamic
    static constexpr int DifferenceDimensionAtCompileTime = MomentsType::DifferenceDimensionAtCompileTime;

    /// a bound on the length of a difference, or Eigen::Dynamic
    static constexpr int MaxDifferenceDimensionAtCompileTime = MomentsType::MaxDifferenceDimensionAtCompileTime;

    static constexpr bool IsParams = true;     ///< parameters, which views check
    static constexpr bool IsInfoForm = false;  ///< holds factors of the covariance, not of the precision
    static constexpr bool IsSqrtForm = false;  ///< holds \f$ U \f$ and \f$ D \f$, not a triangular root

    /// the triangle of covarianceRoot() and precisionRoot(), \f$ U D^{1/2} \f$ and \f$ D^{-1/2} U^{-1} \f$
    static constexpr Eigen::UpLoType RootTriangle = Eigen::Upper;

    /// the axes a sigma-point method that names none spreads it by: the triangle of its roots, falling
    /// back to the pivoted root (decisions.md [sigma-point-axes])
    using Axes = roots::WithFallbacks<roots::Triangular<RootTriangle>, roots::Pivoted>;

    /** Constructs a UdGaussianParams in a default space, with a zero mean and a zero covariance. */
    UdGaussianParams()
        : UdGaussianParams{Space_{}}
    {}

    /** Constructs a UdGaussianParams in \a space, with a zero mean and a zero covariance: \f$ U = I \f$ and
     * \f$ D = 0 \f$.
     */
    explicit UdGaussianParams(Space_ space)
        : m_space{std::move(space)}
    {
        m_mean.setZero(Emrys::valueDimension(m_space));
        m_ud.unitUpper.setIdentity(differenceDimension(), differenceDimension());
        m_ud.diagonal.setZero(differenceDimension());
    }

    /** Constructs a UdGaussianParams from \a mean, the part of \a unitUpper above its diagonal, and \a diagonal, the
     * diagonal of \f$ D \f$ as a vector, in a default space resized to fit them.
     */
    template <MatrixExpression Mean, MatrixExpression UnitUpper, MatrixExpression Diagonal>
        requires internal::SizedByLength<Space_>
    UdGaussianParams(Mean && mean, UnitUpper && unitUpper, Diagonal && diagonal)
        : m_mean{std::forward<Mean>(mean)}
        , m_ud{MatrixType{std::forward<UnitUpper>(unitUpper)}, DifferenceVectorType{std::forward<Diagonal>(diagonal)}}
    {
        fitSpace();
    }

    /** UdGaussianParams(mean, unitUpper, diagonal) in \a space, which is resized to fit them if it has one resizable
     * block.
     */
    template <MatrixExpression Mean, MatrixExpression UnitUpper, MatrixExpression Diagonal>
    UdGaussianParams(Space_ space, Mean && mean, UnitUpper && unitUpper, Diagonal && diagonal)
        : m_mean{std::forward<Mean>(mean)}
        , m_ud{MatrixType{std::forward<UnitUpper>(unitUpper)}, DifferenceVectorType{std::forward<Diagonal>(diagonal)}}
        , m_space{std::move(space)}
    {
        fitSpace();
    }

    /** Constructs a UdGaussianParams in \a space from \a mean and the factors \a ud, as udFactorize() and
     * modifiedWeightedGramSchmidt() return them; \a space is resized to fit them if it has one resizable block.
     */
    template <MatrixExpression Mean>
    UdGaussianParams(Space_ space, Mean && mean, UdType ud)
        : m_mean{std::forward<Mean>(mean)}
        , m_ud{std::move(ud)}
        , m_space{std::move(space)}
    {
        fitSpace();
    }

    /** Constructs the zero-mean %Gaussian of the factors \a given, in a default space sized by them (decisions.md
     * [zero-mean-gaussians]); or of a Variance or a StandardDeviation, or of a covariance that is diagonal by
     * its type, <tt>v.asDiagonal()</tt> or <tt>s * Matrix::Identity()</tt>, with \f$ U = I \f$ and \f$ D \f$ the
     * variances. The mean is the space's identity(), as GaussianParams(Given &&) has it. Any other covariance is
     * factorized by toUd(), which can fail.
     */
    template <typename Given>
        requires(std::same_as<std::remove_cvref_t<Given>, UdType> || internal::ZeroMeanSpread<Given>
                 || internal::DiagonalCovariance<Given> || internal::BareVector<Given>)
             && internal::SizedByLength<Space_>
    explicit UdGaussianParams(Given && given)
        : UdGaussianParams{std::in_place, internal::spaceFittedTo<Space_>(given), std::forward<Given>(given)}
    {}

    /** The zero-mean %Gaussian of \a given in \a space, which is resized to fit it if it has one resizable block
     * (see UdGaussianParams(Given &&)).
     */
    template <typename Given>
        requires std::same_as<std::remove_cvref_t<Given>, UdType> || internal::ZeroMeanSpread<Given>
              || internal::DiagonalCovariance<Given> || internal::BareVector<Given>
    UdGaussianParams(Space_ space, Given && given)
        : UdGaussianParams{std::in_place, internal::fittedSpace(std::move(space), given), std::forward<Given>(given)}
    {}

    /** Constructs a UdGaussianParams from \a mean and \a spread, a Variance or a StandardDeviation of a scalar for
     * every axis or a vector of one entry per axis, or a covariance that is diagonal by its type, with \f$ U = I \f$
     * and \f$ D \f$ the variances, in a default space sized by the mean (decisions.md [zero-mean-gaussians]).
     */
    template <MatrixExpression Mean, internal::DiagonalSpread Spread>
        requires internal::SizedByLength<Space_>
    UdGaussianParams(Mean && mean, Spread const & spread)
        : UdGaussianParams{std::in_place, internal::spaceFittedToMean(Space_{}, mean), std::forward<Mean>(mean), spread}
    {}

    /** UdGaussianParams(mean, spread) in \a space, which is resized to fit the mean if it has one resizable block. */
    template <MatrixExpression Mean, internal::DiagonalSpread Spread>
    UdGaussianParams(Space_ space, Mean && mean, Spread const & spread)
        : UdGaussianParams{
              std::in_place,
              internal::spaceFittedToMean(std::move(space), mean),
              std::forward<Mean>(mean),
              spread
          }
    {}

    /** \returns the number of coordinates of the mean (see \ref Spaces) */
    [[nodiscard]] Index
    valueDimension() const
    {
        return Emrys::valueDimension(m_space);
    }

    /** \returns the number of rows and columns of \f$ U \f$ (see \ref Spaces) */
    [[nodiscard]] Index
    differenceDimension() const
    {
        return Emrys::differenceDimension(m_space);
    }

    /** \returns the space, with its sizes */
    [[nodiscard]] Space_ const &
    space() const
    {
        return m_space;
    }

    /** \returns the mean, a value in the space */
    [[nodiscard]] VectorType const &
    mean() const
    {
        return m_mean;
    }

    /** \returns the stored \f$ U \f$ and \f$ D \f$ together, which biermanUpdate() updates a copy of
     * [roots-and-factors]
     */
    [[nodiscard]] UdType const &
    ud() const
    {
        return m_ud;
    }

    /** \returns the stored \f$ U \f$, with ones on its diagonal and zeros below it */
    [[nodiscard]] MatrixType const &
    unitUpper() const
    {
        return m_ud.unitUpper;
    }

    /** \returns the diagonal of the stored \f$ D \f$, as a vector */
    [[nodiscard]] DifferenceVectorType const &
    diagonal() const
    {
        return m_ud.diagonal;
    }

    /** \returns the mean and the covariance \f$ U D U^T \f$ together, formed on request */
    [[nodiscard]] MomentsType
    moments() const
    {
        return MomentsType{m_mean, *(covariance())};
    }

    /** Sets the mean, normalized by the space, moving \a mean if it is an rvalue of the stored type. */
    template <MatrixExpression Mean>
    void
    setMean(Mean && mean)
    {
        m_stamp.touchValues();
        EMRYS_FILTER_ASSERT(mean.size() == valueDimension());
        m_mean = std::forward<Mean>(mean);
        normalizeValues(m_space, m_mean);
    }

    /** Sets \f$ U \f$ to the part of \a unitUpper above its diagonal and \f$ D \f$ to \a diagonal, its diagonal
     * as a vector, moving either one passed as an rvalue of the stored type.
     */
    template <MatrixExpression UnitUpper, MatrixExpression Diagonal>
    void
    setUd(UnitUpper && unitUpper, Diagonal && diagonal)
    {
        m_stamp.touchValues();
        EMRYS_FILTER_ASSERT(unitUpper.rows() == differenceDimension() && unitUpper.cols() == differenceDimension());
        EMRYS_FILTER_ASSERT(diagonal.size() == differenceDimension());
        m_ud.unitUpper = std::forward<UnitUpper>(unitUpper);
        m_ud.diagonal = std::forward<Diagonal>(diagonal);
        cleanFactors();
    }

    /** Sets \f$ U \f$ and \f$ D \f$ to \a ud, as udFactorize() and modifiedWeightedGramSchmidt() return them. */
    void
    setUd(UdType ud)
    {
        m_stamp.touchValues();
        EMRYS_FILTER_ASSERT(
            ud.unitUpper.rows() == differenceDimension() && ud.unitUpper.cols() == differenceDimension()
        );
        EMRYS_FILTER_ASSERT(ud.diagonal.size() == differenceDimension());
        m_ud = std::move(ud);
        cleanFactors();
    }

    /** Inserts into the resizable block named by the tag path \a Path, before its element \a element, entries
     * that are an affine function of the existing ones with noise independent of them, as
     * GaussianParams::insert() takes them: their mean \a mean, \f$ H \f$ \a jacobian, and \f$ Q \f$
     * \a residual, of which only the lower triangle is read. The space's block grows to match.
     *
     * With the existing entries split at the new ones into \f$ a \f$ before and \f$ b \f$ after, and
     * \f$ Q = U_Q D_Q U_Q^T \f$ by udFactorize() (or its pivoted root with unit weights where a pivot is
     * negative, as a step factors its noise), the new entries are \f$ H U v + U_Q v_Q \f$ in the independent
     * \f$ v \f$ of \f$ U \f$ and \f$ D \f$. So the rows of \f$ U \f$ at \f$ b \f$ and its columns there are
     * kept, with \f$ H U \f$'s columns at \f$ b \f$ as the new entries' rows there, and the rest, the
     * rows of \f$ a \f$ and the new entries over \f$ v_a \f$ and \f$ v_Q \f$, is factored again by
     * modifiedWeightedGramSchmidt(): nothing is inverted, no covariance is formed, and the cost grows with
     * the entries before the new ones. Entries independent of those before them need no factoring.
     */
    template <typename Path, typename MeanDerived, typename JacobianDerived, typename ResidualDerived>
    void
    insert(
        Index element,
        Eigen::MatrixBase<MeanDerived> const & mean,
        Eigen::MatrixBase<JacobianDerived> const & jacobian,
        Eigen::MatrixBase<ResidualDerived> const & residual
    )
    {
        m_stamp.touchShape();
        Index const n = differenceDimension();
        EMRYS_FILTER_ASSERT(
            jacobian.cols() == n && residual.rows() == jacobian.rows() && residual.cols() == jacobian.rows()
        );
        using Spread = internal::MatrixOf<
            Scalar,
            Eigen::Dynamic,
            Eigen::Dynamic,
            JacobianDerived::MaxRowsAtCompileTime,
            MaxDifferenceDimensionAtCompileTime>;
        using Noise = internal::SquareMatrixOf<ResidualDerived>;
        using NoiseWeights = typename UdFactors<Noise>::DiagonalType;
        Spread const spread = internal::multiply(jacobian, internal::asTriangular<Eigen::Upper>(m_ud.unitUpper));
        Noise const noise = residual;
        auto noiseFactors = udFactorize(noise);
        bool const factored = noiseFactors.has_value();
        Noise const noiseColumns = factored ? Noise{noiseFactors->unitUpper} : Noise{roots::Pivoted{}.root(noise)};
        NoiseWeights const noiseWeights =
            factored ? NoiseWeights{noiseFactors->diagonal} : NoiseWeights{NoiseWeights::Ones(noise.rows())};
        auto const rows = internal::growBlock<Path>(m_space, element, mean.size());
        Index const k = rows.differenceStart;
        Index const m = rows.differenceCount;
        Index const after = n - k;
        Index const top = k + m;
        EMRYS_FILTER_ASSERT(jacobian.rows() == m);
        auto ud = UdType{};
        ud.unitUpper = MatrixType::Zero(n + m, n + m);
        ud.diagonal.resize(n + m);
        if (factored && spread.leftCols(k).isZero(Scalar(0)))
        {
            ud.unitUpper.topLeftCorner(k, k) = m_ud.unitUpper.topLeftCorner(k, k);
            ud.unitUpper.block(k, k, m, m) = noiseColumns;
            ud.diagonal.head(k) = m_ud.diagonal.head(k);
            ud.diagonal.segment(k, m) = noiseWeights;
        }
        else
        {
            MatrixType columns = MatrixType::Zero(top, top);
            columns.topLeftCorner(k, k) = m_ud.unitUpper.topLeftCorner(k, k);
            columns.bottomLeftCorner(m, k) = spread.leftCols(k);
            columns.bottomRightCorner(m, m) = noiseColumns;
            DifferenceVectorType weights(top);
            weights.head(k) = m_ud.diagonal.head(k);
            weights.tail(m) = noiseWeights;
            auto const factors = modifiedWeightedGramSchmidt(columns, weights);
            ud.unitUpper.topLeftCorner(top, top) = factors.unitUpper;
            ud.diagonal.head(top) = factors.diagonal;
        }
        ud.unitUpper.topRightCorner(k, after) = m_ud.unitUpper.topRightCorner(k, after);
        ud.unitUpper.block(k, top, m, after) = spread.rightCols(after);
        ud.unitUpper.bottomRightCorner(after, after) = m_ud.unitUpper.bottomRightCorner(after, after);
        ud.diagonal.tail(after) = m_ud.diagonal.tail(after);
        m_ud = std::move(ud);
        internal::insertRows(m_mean, rows.start, mean);
        normalizeValues(m_space, m_mean);
    }

    /** insert() of entries independent of the existing ones, with covariance \a cov, of which only the lower
     * triangle is read: dense or diagonal, or a Variance or a StandardDeviation, as the constructors take it.
     */
    template <typename Path, typename MeanDerived, internal::InsertedCovariance Cov>
    void
    insert(Index element, Eigen::MatrixBase<MeanDerived> const & mean, Cov const & given)
    {
        auto const & cov = internal::denseInsertedCovariance<Path, Space_, Scalar, MaxDifferenceDimensionAtCompileTime>(
            given,
            mean.size()
        );
        using Jacobian = internal::MatrixOf<
            Scalar,
            Eigen::Dynamic,
            Eigen::Dynamic,
            std::remove_cvref_t<decltype(cov)>::MaxRowsAtCompileTime,
            MaxDifferenceDimensionAtCompileTime>;
        insert<Path>(element, mean, Jacobian::Zero(cov.rows(), differenceDimension()), cov);
    }

    /** Removes the elements \a elements of the resizable block named by the tag path \a Path, as
     * GaussianParams::erase() does: the marginal of the rest. The rows of \f$ U \f$ before the removed entries
     * are factored again over their columns and the removed ones' by modifiedWeightedGramSchmidt(), so the cost
     * grows with the entries before them; the rows after are kept.
     */
    template <typename Path, internal::RepetitionChoice Choice>
    void
    erase(Choice const & elements)
    {
        m_stamp.touchShape();
        internal::forEachErasedRun<Path>(m_space, elements, [&](Index element, Index count) {
            auto const rows = internal::shrinkBlock<Path>(m_space, element, count);
            internal::eraseRows(m_mean, rows.start, rows.count);
            Index const k = rows.differenceStart;
            Index const m = rows.differenceCount;
            Index const after = m_ud.unitUpper.rows() - k - m;
            auto ud = UdType{};
            ud.unitUpper = MatrixType::Zero(k + after, k + after);
            ud.diagonal.resize(k + after);
            if (k > 0)
            {
                MatrixType columns = m_ud.unitUpper.topLeftCorner(k, k + m);
                DifferenceVectorType const weights = m_ud.diagonal.head(k + m);
                auto const factors = modifiedWeightedGramSchmidt(columns, weights);
                ud.unitUpper.topLeftCorner(k, k) = factors.unitUpper;
                ud.diagonal.head(k) = factors.diagonal;
            }
            ud.unitUpper.topRightCorner(k, after) = m_ud.unitUpper.topRightCorner(k, after);
            ud.unitUpper.bottomRightCorner(after, after) = m_ud.unitUpper.bottomRightCorner(after, after);
            ud.diagonal.tail(after) = m_ud.diagonal.tail(after);
            m_ud = std::move(ud);
        });
    }

    /** \returns the covariance \f$ U D U^T \f$, formed on request. Never fails. */
    [[nodiscard]] std::expected<MatrixType, GaussianError>
    covariance() const
    {
        MatrixType const scaled = m_ud.unitUpper * m_ud.diagonal.asDiagonal();
        MatrixType result =
            internal::multiply(internal::asTriangular<Eigen::Upper>(scaled), m_ud.unitUpper.transpose());
        internal::symmetrize(result);
        return result;
    }

    /** \returns the precision \f$ U^{-T} D^{-1} U^{-1} \f$, or the GaussianError of precisionRoot() */
    [[nodiscard]] std::expected<MatrixType, GaussianError>
    precision() const
    {
        auto root = precisionRoot();
        if (!root)
        {
            return std::unexpected{root.error()};
        }
        MatrixType result = internal::multiply(root->transpose(), *root);
        internal::symmetrize(result);
        return result;
    }

    /** \returns the upper-triangular \f$ S = U D^{1/2} \f$, with \f$ S S^T = \Sigma \f$ and zeros below the
     * diagonal: the root the stored factors give without a factorization [roots-and-factors]. Never fails.
     */
    [[nodiscard]] std::expected<MatrixType, GaussianError>
    covarianceRoot() const
    {
        MatrixType result = m_ud.unitUpper * m_ud.diagonal.cwiseSqrt().asDiagonal();
        return result;
    }

    /** \returns the upper-triangular \f$ R = D^{-1/2} U^{-1} \f$, with \f$ R^T R = \Sigma^{-1} \f$, or
     * GaussianError::NotPositiveDefinite if \f$ D \f$ has a zero, or GaussianError::NonFinite if a factor is not
     * finite
     */
    [[nodiscard]] std::expected<MatrixType, GaussianError>
    precisionRoot() const
    {
        if (auto checked = checkFactors(); !checked)
        {
            return std::unexpected{checked.error()};
        }
        MatrixType inverse = MatrixType::Identity(differenceDimension(), differenceDimension());
        internal::solveInPlace(m_ud.unitUpper.template triangularView<Eigen::UnitUpper>(), inverse);
        MatrixType result = m_ud.diagonal.cwiseSqrt().cwiseInverse().asDiagonal() * inverse;
        return result;
    }

    /** \returns the marginal of the subspace named by the path \a Path (a tag or a TagPath), in that subspace, as a
     * UdGaussianParams: the mean's entries, and the factors of \f$ U_k D U_k^T \f$ for the rows \f$ U_k \f$ of
     * \f$ U \f$ at the block's differences, by modifiedWeightedGramSchmidt(), so the block's covariance is never
     * formed. Never fails. Unlike GaussianParams::marginal(), it returns parameters, since the factors are computed
     * rather than selected.
     */
    template <typename Path, typename... Paths>
    [[nodiscard]] auto
    marginal() const
    {
        return internal::marginalOverPath<Path, Paths...>(m_space, [&](auto const & kept, auto const & keptSpace) {
            return marginalAt(kept, keptSpace);
        });
    }

    /** marginal<Path>() of repetition \a element of the repeated block \a Path starts at (see
     * GaussianParams::marginal(element)).
     */
    template <typename Path, internal::RepetitionChoice Choice>
    [[nodiscard]] auto
    marginal(Choice const & element) const
    {
        return internal::marginalOverElement<Path>(m_space, element, [&](auto const & kept, auto const & keptSpace) {
            return marginalAt(kept, keptSpace);
        });
    }

    /** Checks the factors and computes \f$ \log|\Sigma| = \sum_i \log D_{ii} \f$, writing it to a cache when it has
     * changed, which the density reads.
     *
     * \returns nothing, or GaussianError::NonFinite or GaussianError::NotPositiveDefinite as precision() returns them
     */
    [[nodiscard]] std::expected<void, GaussianError>
    factorize() const
    {
        if (auto checked = checkFactors(); !checked)
        {
            return std::unexpected{checked.error()};
        }
        // Unchanged, it writes nothing, so factorizing what is factorized only reads.
        Scalar const logDeterminant = m_ud.diagonal.array().log().sum();
        if (m_logDeterminant != logDeterminant)
        {
            m_logDeterminant = logDeterminant;
        }
        return {};
    }

    /** Refused: the factors need no repair, standing for a positive semidefinite covariance by construction. */
    template <typename R>
    [[nodiscard]] std::expected<void, GaussianError>
    factorize(R const & /*repair*/) const
    {
        static_assert(
            internal::alwaysFalse<R>,
            "a U-D form's factors stand for a positive semidefinite covariance by construction and have no repair; "
            "repairing a covariance is the covariance form's (decisions.md [gaussian-forms])"
        );
        return factorize();
    }

    /** factorize(), so that the cache it writes is not safe on one object from two threads at once while the factors
     * change. Threads should share the density instead (see \ref Distributions).
     *
     * \returns a FormGaussian that checks this object, or the GaussianError of factorize()
     */
    [[nodiscard]] std::expected<DensityType, GaussianError>
    toDensity() const &
    {
        if (auto factorized = factorize(); !factorized)
        {
            return std::unexpected{factorized.error()};
        }
        return DensityType{*this};
    }

    /** A density of a temporary would outlive it. */
    void
    toDensity() const && = delete;

private:

    /** \returns \a given, the only argument of a zero-mean %Gaussian or the one after a mean, as its factors over \a n
     * difference coordinates: factors forwarded as they are, and a Variance, a StandardDeviation, or a diagonal
     * covariance as \f$ U = I \f$ and \f$ D \f$ its variances
     */
    template <typename Given>
    [[nodiscard]] static decltype(auto)
    udOf(Given && given, [[maybe_unused]] Index n)
    {
        if constexpr (internal::VarianceArgument<Given>)
        {
            return UdType{
                MatrixType::Identity(n, n),
                internal::diagonalFrom<
                    internal::DiagonalOf::variances,
                    Scalar,
                    DifferenceDimensionAtCompileTime,
                    MaxDifferenceDimensionAtCompileTime>(given, n)
                    .diagonal()
            };
        }
        else if constexpr (internal::DiagonalCovariance<Given>)
        {
            EMRYS_FILTER_ASSERT(
                given.rows() == n && given.cols() == n && "a covariance is square over the differences"
            );
            return UdType{MatrixType::Identity(n, n), DifferenceVectorType{given.diagonal()}};
        }
        else
        {
            return std::forward<Given>(given);
        }
    }

    /** The zero-mean %Gaussian of \a given in \a space, already sized for it. */
    template <typename Given>
    UdGaussianParams(std::in_place_t, Space_ space, Given && given)
        : m_mean{internal::zeroMeanIn<Scalar_>(space)}
        , m_ud{udOf(std::forward<Given>(given), Emrys::differenceDimension(space))}
        , m_space{std::move(space)}
    {
        fitSpace();
    }

    /** The %Gaussian of \a mean and \a spread in \a space, already sized for them. */
    template <typename Mean, typename Spread>
    UdGaussianParams(std::in_place_t, Space_ space, Mean && mean, Spread const & spread)
        : m_mean{std::forward<Mean>(mean)}
        , m_ud{udOf(spread, Emrys::differenceDimension(space))}
        , m_space{std::move(space)}
    {
        fitSpace();
    }

    friend DensityType;  ///< the view reads the mean, the log-determinant, and the factors

    /** A container's density reads the log-determinant without a view. */
    friend struct ComponentTraits<UdGaussianParams>;

    /** A container's marginal makes each component's from a resolved selection. */
    template <typename, typename, typename>
    friend class internal::UdComponentMarginal;

    /** A density checks the stamp. */
    template <typename>
    friend class internal::ValuesCheck;

    friend struct internal::UdAccess;

    /** \returns nothing if the factors are finite with a positive \f$ D \f$, otherwise the GaussianError that says
     *           which
     */
    [[nodiscard]] std::expected<void, GaussianError>
    checkFactors() const
    {
        if (!allFinite(m_ud.unitUpper) || !allFinite(m_ud.diagonal))
        {
            return std::unexpected{GaussianError::NonFinite};
        }
        if (!(m_ud.diagonal.array() > Scalar(0)).all())
        {
            return std::unexpected{GaussianError::NotPositiveDefinite};
        }
        return {};
    }

    /** \returns the marginal over the resolved coordinates \a kept, which form \a keptSpace: the mean's entries and
     * the factors of the selected rows of \f$ U \f$ weighted by \f$ D \f$ (see marginal<Path>())
     */
    template <typename Kept, typename KeptSpace>
    [[nodiscard]] UdGaussianParams<KeptSpace, Scalar>
    marginalAt(Kept const & kept, KeptSpace const & keptSpace) const
    {
        using Result = UdGaussianParams<KeptSpace, Scalar>;
        using Rows = internal::MatrixOf<
            Scalar,
            Result::DifferenceDimensionAtCompileTime,
            DifferenceDimensionAtCompileTime,
            Result::MaxDifferenceDimensionAtCompileTime,
            MaxDifferenceDimensionAtCompileTime>;
        typename Result::VectorType mean = m_mean(kept.values);
        Rows rows = m_ud.unitUpper(kept.differences, Eigen::placeholders::all);
        return Result{keptSpace, std::move(mean), modifiedWeightedGramSchmidt(rows, m_ud.diagonal)};
    }

    /** \returns marginalAt(kept, keptSpace), for FormGaussian, since it never fails */
    template <typename Kept, typename KeptSpace>
    [[nodiscard]] UdGaussianParams<KeptSpace, Scalar>
    densityMarginalAt(Kept const & kept, KeptSpace const & keptSpace) const
    {
        return marginalAt(kept, keptSpace);
    }

    /** \returns moments(), for FormGaussian */
    [[nodiscard]] MomentsType
    densityMoments() const
    {
        return moments();
    }

    /** \returns the mean, for FormGaussian */
    [[nodiscard]] VectorType const &
    densityMean() const
    {
        return m_mean;
    }

    /** Whitens \a residual in place: \f$ D^{-1/2} U^{-1} r \f$. */
    void
    whitenInPlace(DifferenceVectorType & residual) const
    {
        internal::solveInPlace(m_ud.unitUpper.template triangularView<Eigen::UnitUpper>(), residual);
        residual.array() /= m_ud.diagonal.array().sqrt();
    }

    /** Colors the standard normals in the columns of \a normals into \a colored: \f$ U D^{1/2} z \f$. */
    void
    colorInto(auto & colored, auto const & normals) const
    {
        colored = m_ud.diagonal.cwiseSqrt().asDiagonal() * normals;
        // The product by the upper-triangular U in place: row i reads only the rows below it, which are not yet
        // written.
        Eigen::Index const n = colored.rows();
        for (Eigen::Index i = 0; i < n; ++i)
        {
            for (Eigen::Index k = i + 1; k < n; ++k)
            {
                colored.row(i) += m_ud.unitUpper(i, k) * colored.row(k);
            }
        }
    }

    /** Resizes a space with one resizable block to the mean, checks the sizes, normalizes the mean, and cleans the
     * factors (cleanFactors()).
     */
    void
    fitSpace()
    {
        internal::fitValueDimension(m_space, m_mean.size());
        EMRYS_FILTER_ASSERT(
            m_ud.unitUpper.rows() == differenceDimension() && m_ud.unitUpper.cols() == differenceDimension()
            && m_ud.diagonal.size() == differenceDimension()
            && "the factors must have a row and a column per difference coordinate of the space"
        );
        normalizeValues(m_space, m_mean);
        cleanFactors();
    }

    /** Sets the diagonal of \f$ U \f$ to one and what is below it to zero, and checks that no entry of \f$ D \f$ is
     * negative.
     */
    void
    cleanFactors()
    {
        m_ud.unitUpper.template triangularView<Eigen::StrictlyLower>().setZero();
        m_ud.unitUpper.diagonal().setOnes();
        EMRYS_FILTER_ASSERT(
            !(m_ud.diagonal.array() < Scalar(0)).any() && "no entry of the diagonal factor may be negative"
        );
    }

    VectorType m_mean;                              ///< the mean
    UdType m_ud;                                    ///< \f$ U \f$ and \f$ D \f$
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Space_ m_space;  ///< the space, kept in step with the mean's size
    mutable Scalar m_logDeterminant{};              ///< \f$ \log|\Sigma| \f$, set by toDensity()
    internal::Stamp m_stamp;                        ///< what views check [view-stamp]
};

namespace internal
{

/** Write access to a U-D form's factors where they are, for an update that folds scalars into them in place
 * (decisions.md [borrowed-intermediates]), as GaussianAccess gives a covariance form's moments.
 */
struct UdAccess
{
    /** \returns \a params' factors to change in place. The stamp is left as it is: the caller either puts the
     * factors back as they were, or records the change by a mutator, such as UdGaussianParams::setMean(), before
     * any view reads them, and keeps \f$ U \f$ unit upper triangular and \f$ D \f$ with no negative entry.
     */
    template <typename Space, typename Scalar>
    [[nodiscard]] static typename UdGaussianParams<Space, Scalar>::UdType &
    factors(UdGaussianParams<Space, Scalar> & params)
    {
        return params.m_ud;
    }
};

/** The marginal of one UdGaussianParams component of a mixture or a hybrid, over the coordinates the container's
 * marginal resolved once (an internal::SharedSelection, \a Selection), which form \a SubSpace: parameters, as
 * UdGaussianParams::marginal<Path>() returns, since the factors of the selected rows are computed by
 * modifiedWeightedGramSchmidt() rather than selected (decisions.md [element-marginals]).
 */
template <typename Source, typename Selection, typename SubSpace>
class UdComponentMarginal : public UdGaussianParams<SubSpace, typename Source::Scalar>
{
public:

    using ParamsType = UdGaussianParams<SubSpace, typename Source::Scalar>;  ///< what copy() returns

    /** The marginal of \a source over the coordinates \a shared resolved. */
    UdComponentMarginal(Source const & source, Selection shared)
        : ParamsType{source.marginalAt(
              Coordinates<
                  decltype(shared.resolved->indices) const &,
                  decltype(shared.resolved->differenceIndices) const &>{
                  shared.resolved->indices,
                  shared.resolved->differenceIndices
              },
              shared.resolved->space
          )}
    {}

    /** \returns the marginal's parameters */
    [[nodiscard]] ParamsType
    copy() const
    {
        return *this;
    }
};

/** \returns the moment-matched %Gaussian in \a space of \a count U-D forms, as the U-D form \a Form: of the means
 * \a meanAt(i), the factors \a udAt(i), and the log-weights \a logWeightAt(i), whose log-sum is \a logTotal. The mean
 * is the tangent-space mean the covariance form's collapse takes, and the factors are modifiedWeightedGramSchmidt()'s
 * of the columns \f$ U_i \f$ and \f$ d_i = \mu_i \boxminus \mu \f$ with the weights \f$ \hat w_i D_i \f$ and \f$ \hat
 * w_i \f$, folded in one at a time beside the factors so far, so that no covariance is formed, no square root taken,
 * and nothing sized by the count allocated. Those of zero weight are left out.
 */
template <typename Form, typename MeanAt, typename UdAt, typename LogWeightAt>
[[nodiscard]] Form
mergedUdFactors(
    typename Form::SpaceType const & space,
    Eigen::Index count,
    MeanAt const & meanAt,
    UdAt const & udAt,
    LogWeightAt const & logWeightAt,
    typename Form::Scalar logTotal
)
{
    using Scalar = typename Form::Scalar;
    typename Form::VectorType mean =
        pointMomentsIn<typename Form::MomentsType>(space, count, meanAt, logWeightAt, logTotal).mean();
    constexpr int Rows = Form::DifferenceDimensionAtCompileTime;
    constexpr int MaxRows = Form::MaxDifferenceDimensionAtCompileTime;
    constexpr int Cols = Rows == Eigen::Dynamic ? Eigen::Dynamic : 2 * Rows + 1;
    constexpr int MaxCols = MaxRows == Eigen::Dynamic ? Eigen::Dynamic : 2 * MaxRows + 1;
    using Stack = internal::MatrixOf<Scalar, Rows, Cols, MaxRows, MaxCols>;
    using StackWeights = Eigen::Matrix<Scalar, Cols, 1, Eigen::ColMajor, MaxCols, 1>;
    Eigen::Index const n = differenceDimension(space);
    auto factors = typename Form::UdType{};
    factors.unitUpper.setIdentity(n, n);
    factors.diagonal.setZero(n);
    auto stack = Stack{n, 2 * n + 1};
    auto stackWeights = StackWeights{2 * n + 1};
    for (Eigen::Index i = 0; i < count; ++i)
    {
        Scalar const logWeight = logWeightAt(i);
        if (logWeight == -Eigen::NumTraits<Scalar>::infinity())
        {
            continue;
        }
        auto const & ud = udAt(i);
        Scalar const weight = Eigen::numext::exp(logWeight - logTotal);
        stack.leftCols(n) = factors.unitUpper;
        stack.middleCols(n, n) = ud.unitUpper;
        stack.col(2 * n) = Emrys::minus(space, meanAt(i), mean);
        stackWeights.head(n) = factors.diagonal;
        stackWeights.segment(n, n) = weight * ud.diagonal;
        stackWeights(2 * n) = weight;
        factors = modifiedWeightedGramSchmidt(stack, stackWeights);
    }
    return Form{space, std::move(mean), std::move(factors)};
}

}  // namespace internal

/** ComponentTraits of a %Gaussian in U-D form (decisions.md [component-first], [gaussian-forms]). */
template <Space Space_, RealScalar Scalar_>
struct ComponentTraits<UdGaussianParams<Space_, Scalar_>>
{
    using Type = UdGaussianParams<Space_, Scalar_>;  ///< the component

    /** A marginal of one component, which borrows the selection the marginal of its container resolved (an
     * internal::SharedSelection) as \a Selection: parameters, since its factors are computed.
     */
    template <typename Selection, typename SubSpace>
    using MarginalType = internal::UdComponentMarginal<Type, Selection, SubSpace>;

    /** \returns the log-density of \a gaussian at \a x, from its factors and the log-determinant factorize() cached,
     * which must be current (see UdGaussianParams::factorize())
     */
    template <typename Derived>
    [[nodiscard]] static Scalar_
    logDensity(Type const & gaussian, Eigen::MatrixBase<Derived> const & x)
    {
        typename Type::DifferenceVectorType residual = Emrys::minus(gaussian.space(), x, gaussian.mean());
        gaussian.whitenInPlace(residual);
        Scalar_ const dimension = internal::scalarFromCount<Scalar_>(gaussian.differenceDimension());
        return Scalar_(-0.5) * (dimension * log2Pi<Scalar_>() + gaussian.m_logDeterminant + residual.squaredNorm());
    }

    /** \returns the moment-matched %Gaussian of \a count U-D forms, \a componentAt(i) with log-weight
     * \a logWeightAt(i), not necessarily normalized, in U-D form: the tangent-space mean the covariance form's
     * collapse takes, and the factors of \f$ \sum_i \hat w_i (U_i D_i U_i^T + d_i d_i^T) \f$, with
     * \f$ d_i = \mu_i \boxminus \mu \f$, by modifiedWeightedGramSchmidt() of the columns \f$ U_i \f$ and \f$ d_i \f$
     * with the weights \f$ \hat w_i D_i \f$ and \f$ \hat w_i \f$, so that no covariance is formed and no square root
     * taken. The columns are folded in one component at a time, beside the factors so far, so it allocates nothing
     * sized by the count. Components of zero weight are left out, and when one alone has weight the result is that
     * component.
     *
     * The covariance is the covariance form's collapse (\ref Hashimzade2024 "Hashimzade et al. (2024)",
     * equation (12)) where differences are plain; elsewhere the spread of the means is taken about the mean itself.
     */
    template <typename ComponentAt, typename LogWeightAt>
    [[nodiscard]] static Type
    collapse(Eigen::Index count, ComponentAt componentAt, LogWeightAt logWeightAt)
    {
        auto const weights = internal::collapseWeights<Scalar_>(count, logWeightAt);
        if (weights.kept == 1)
        {
            return Type{componentAt(weights.only)};
        }
        Type const & first = componentAt(0);
        return internal::mergedUdFactors<Type>(
            first.space(),
            count,
            [&](Eigen::Index i) -> decltype(auto) {
                return componentAt(i).mean();
            },
            [&](Eigen::Index i) -> decltype(auto) {
                return componentAt(i).ud();
            },
            logWeightAt,
            weights.logTotal
        );
    }

    /** \returns the mean and covariance of \a gaussian, its covariance from its factors */
    [[nodiscard]] static typename Type::MomentsType
    moments(Type const & gaussian)
    {
        return gaussian.moments();
    }
};

/** \ingroup Distributions
 * \brief The %Gaussian in U-D form, which evaluates its density: what UdGaussianParams::toDensity() returns
 * (decisions.md [gaussian-forms], [params-and-density]). It reads its parameters' cached log-determinant and must not
 * outlive them [view-stamp].
 *
 * \tparam Space_   the state space (see \ref Spaces)
 * \tparam Scalar_  scalar type, \c double by default
 */
template <Space Space_, RealScalar Scalar_ = double>
using UdGaussian = FormGaussian<UdGaussianParams<Space_, Scalar_>>;

/** \ingroup Distributions
 * \returns \a form in the U-D form: its mean and the factors \f$ U \f$ and \f$ D \f$ of its covariance in a
 * UdGaussianParams in the same space, or the GaussianError of the accessors it reads.
 *
 * The covariance form's covariance is factorized by udFactorize(), which takes a positive semidefinite one and
 * returns GaussianError::NotPositiveDefinite for one that is not. A square-root or information form gives the
 * factors of \f$ S S^T \f$ from its covarianceRoot() \f$ S \f$ by modifiedWeightedGramSchmidt() with unit weights,
 * so that the covariance is not formed; an information form's root lives at its reference, and on a space with a
 * reset Jacobian \f$ G \f$ it is carried to the mean as \f$ G S \f$ first (decisions.md [covariance-reset], as
 * toSqrt() carries it).
 *
 * \sa toGaussian(), toSqrt(), toInfo(), toSqrtInfo()
 */
template <GaussianForm G>
[[nodiscard]] std::expected<UdGaussianParams<typename G::SpaceType, typename G::Scalar>, GaussianError>
toUd(G const & form)
{
    using Result = UdGaussianParams<typename G::SpaceType, typename G::Scalar>;
    if constexpr (std::is_same_v<G, Result>)
    {
        return form;
    }
    else
    {
        std::expected<typename G::VectorType, GaussianError> mean = form.mean();
        if (!mean)
        {
            return std::unexpected{mean.error()};
        }
        if constexpr (isSqrtForm<G> || isInfoForm<G>)
        {
            auto root = form.covarianceRoot();
            if (!root)
            {
                return std::unexpected{root.error()};
            }
            typename Result::MatrixType rows = std::move(*root);
            if constexpr (isInfoForm<G> && !hasIdentityReset<typename G::SpaceType>)
            {
                auto const step = Emrys::minus(form.space(), *mean, form.reference());
                auto const g = resetJacobian(form.space(), form.reference(), step);
                rows = typename Result::MatrixType{internal::multiply(g, rows)};
            }
            auto const weights = Result::DifferenceVectorType::Ones(form.differenceDimension());
            return Result{form.space(), std::move(*mean), modifiedWeightedGramSchmidt(rows, weights)};
        }
        else
        {
            auto covariance = form.covariance();
            if (!covariance)
            {
                return std::unexpected{covariance.error()};
            }
            auto factors = udFactorize(*covariance);
            if (!factors)
            {
                return std::unexpected{factors.error()};
            }
            return Result{form.space(), std::move(*mean), std::move(*factors)};
        }
    }
}

}  // namespace Emrys

#ifndef EMRYS_FILTER_NO_IO

namespace Emrys
{

namespace internal
{

/** Describes \a gaussian: its dimension, mean, and covariance. */
template <typename Space_, typename Scalar_>
void
describe(std::ostream & stream, UdGaussianParams<Space_, Scalar_> const & gaussian, Indent indent)
{
    stream << indent << "U-D Gaussian";
    printDimension(stream, gaussian.valueDimension(), gaussian.differenceDimension());
    printMoments(stream, indent.deeper(), gaussian.moments());
}

}  // namespace internal

}  // namespace Emrys

#endif  // EMRYS_FILTER_NO_IO
