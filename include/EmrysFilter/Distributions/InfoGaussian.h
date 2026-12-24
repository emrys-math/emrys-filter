#pragma once

/** \file
 * The information form of the %Gaussian (decisions.md [gaussian-forms]): its parameters InfoGaussianParams, which
 * holds the precision and the information vector about a reference value; its factor
 * operations, addInfo(), multiply(), marginal<Path>(), and conditional<Path>(); and
 * toInfo(), which converts any form to it. Its density is an InfoGaussian, a FormGaussian. Read
 * SqrtInfoGaussian.h next.
 */

#include <expected>
#include <limits>
#include <type_traits>
#include <utility>

#include <Eigen/Cholesky>
#include <Eigen/QR>

#include <EmrysFilter/Core/Cholesky.h>
#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Print.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Core/Stamp.h>
#include <EmrysFilter/Core/Triangularization.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Indexing.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Selection.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Distributions/ZeroMean.h>

namespace Emrys
{

/** \ingroup Distributions
 * \brief A %Gaussian kept as its precision and information vector, about a reference value.
 *
 * The [multivariate normal distribution](https://en.wikipedia.org/wiki/Multivariate_normal_distribution)
 * in [canonical (information)
 * form](https://en.wikipedia.org/wiki/Multivariate_normal_distribution#Canonical_form): the
 * precision \f$ \Lambda = \Sigma^{-1} \f$ and the information vector \f$ \eta = \Lambda \delta \f$,
 * where the mean is \f$ \mu = x_0 \boxplus \delta \f$ for the stored reference value \f$ x_0 \f$.
 * On a linear space the reference is only an origin; on a space with \f$ \boxplus \f$ the
 * information lives in the differences at it, as a covariance lives in the differences at a mean,
 * and moving the reference carries it by the reset Jacobian of decisions.md [covariance-reset] (setReference()).
 *
 * The form's free operation is the one the covariance form pays for: combining independent
 * information about the same state, from a measurement or another factor, adds precisions and
 * information vectors (addInfo(), multiply()). Its cost is the mean, a solve with
 * \f$ \Lambda \f$. And it states what the covariance form cannot: a prior with no information at
 * all, \f$ \Lambda = 0 \f$, which is well defined here until something asks for the mean, the
 * covariance, or the density, each of which returns GaussianError::Singular while
 * \f$ \Lambda \f$ is not positive definite [gaussian-forms].
 *
 * Only the lower triangle of the precision is read, as only that of a %Gaussian's covariance is.
 * The Cholesky factorization of the precision is cached, as Gaussian caches its covariance's, and
 * survives changes to the information vector. The matrices the accessors give, the precision, the
 * covariance, and their factors, are in the differences at the reference; moments() and the
 * conversions to a covariance form carry the covariance to the differences at the mean [covariance-reset].
 * toDensity() returns an InfoGaussian, which checks this object for changes as Gaussian
 * checks a GaussianParams.
 * marginal<Path>() and conditional<Path>() return parameters, since their matrices are computed
 * rather than selected. The density's marginal<Path>() cannot fail, as this one's can
 * (decisions.md [form-densities]). insert() and erase() change the precision and the information vector
 * themselves.
 *
 * \tparam Space_   space of the coordinates (see \ref Spaces)
 * \tparam Scalar_  scalar type, \c double by default
 *
 * \sa toInfo(), multiply(), class GaussianParams, GaussianForm
 */
template <Space Space_, RealScalar Scalar_ = double>
class InfoGaussianParams
{
public:

    using MomentsType = Moments<Space_, Scalar_>;         ///< the mean and covariance together
    using Scalar = typename MomentsType::Scalar;          ///< the scalar type
    using Index = typename MomentsType::Index;            ///< Eigen's index type
    using VectorType = typename MomentsType::VectorType;  ///< a value, such as the reference

    /** A difference, or the information vector. */
    using DifferenceVectorType = typename MomentsType::DifferenceVectorType;

    using MatrixType = typename MomentsType::MatrixType;   ///< a matrix over differences
    using SpaceType = Space_;                              ///< the space the values live in
    using DensityType = FormGaussian<InfoGaussianParams>;  ///< the view toDensity() returns

    /// the length of a value, or Eigen::Dynamic
    static constexpr int ValueDimensionAtCompileTime = MomentsType::ValueDimensionAtCompileTime;

    /// a bound on the length of a value, or Eigen::Dynamic
    static constexpr int MaxValueDimensionAtCompileTime = MomentsType::MaxValueDimensionAtCompileTime;

    /// the length of a difference and the rows of the precision, or Eigen::Dynamic
    static constexpr int DifferenceDimensionAtCompileTime = MomentsType::DifferenceDimensionAtCompileTime;

    /// a bound on the length of a difference, or Eigen::Dynamic
    static constexpr int MaxDifferenceDimensionAtCompileTime = MomentsType::MaxDifferenceDimensionAtCompileTime;

    static constexpr bool IsParams = true;     ///< parameters, which views check
    static constexpr bool IsInfoForm = true;   ///< holds the precision
    static constexpr bool IsSqrtForm = false;  ///< holds the precision whole, not a factor

    /// the triangle of covarianceRoot() and precisionRoot(), \f$ R^{-1} \f$ and \f$ R \f$, \f$ R^T R = \Lambda \f$
    static constexpr Eigen::UpLoType RootTriangle = Eigen::Upper;

    /// the axes a sigma-point method that names none spreads it by: the triangle of its roots, falling
    /// back to the pivoted root (decisions.md [sigma-point-axes])
    using Axes = roots::WithFallbacks<roots::Triangular<RootTriangle>, roots::Pivoted>;

    /** Constructs an InfoGaussianParams in a default space, with a zero reference and no
     * information.
     */
    InfoGaussianParams()
        : InfoGaussianParams{Space_{}}
    {}

    /** Constructs an InfoGaussianParams in \a space, with a zero reference and no information. */
    explicit InfoGaussianParams(Space_ space)
        : m_space{std::move(space)}
    {
        m_reference.setZero(Emrys::valueDimension(m_space));
        m_infoMatrix.setZero(differenceDimension(), differenceDimension());
        m_infoVector.setZero(differenceDimension());
    }

    /** Constructs an InfoGaussianParams about \a reference, with the lower triangle of
     * \a infoMatrix, a matrix or a diagonal, as the precision and \a infoVector as \f$ \eta \f$, moving any
     * passed as an rvalue of the stored type, in a default space resized to fit them.
     */
    template <MatrixExpression Reference, CovarianceExpression Matrix, MatrixExpression Vector>
        requires internal::SizedByLength<Space_>
    InfoGaussianParams(Reference && reference, Matrix && infoMatrix, Vector && infoVector)
        : m_reference{std::forward<Reference>(reference)}
        , m_infoMatrix{std::forward<Matrix>(infoMatrix)}
        , m_infoVector{std::forward<Vector>(infoVector)}
    {
        fitSpace();
    }

    /** InfoGaussianParams(reference, infoMatrix, infoVector) in \a space, which is
     * resized to fit them if it has one resizable block.
     */
    template <MatrixExpression Reference, CovarianceExpression Matrix, MatrixExpression Vector>
    InfoGaussianParams(Space_ space, Reference && reference, Matrix && infoMatrix, Vector && infoVector)
        : m_reference{std::forward<Reference>(reference)}
        , m_infoMatrix{std::forward<Matrix>(infoMatrix)}
        , m_infoVector{std::forward<Vector>(infoVector)}
        , m_space{std::move(space)}
    {
        fitSpace();
    }

    /** Copies the data and any valid factorization. Views of \a other do not see the copy. */
    InfoGaussianParams(InfoGaussianParams const & other)
        : m_reference{other.m_reference}
        , m_infoMatrix{other.m_infoMatrix}
        , m_infoVector{other.m_infoVector}
        , m_space{other.m_space}
        , m_cholesky{other.m_factorValid ? other.m_cholesky : std::nullopt}
        , m_factorValid{other.m_factorValid}
    {
        if (m_factorValid)
        {
            m_root = other.m_root;
            m_logDeterminant = other.m_logDeterminant;
        }
    }

    /** Moves the data and any valid factorization; a view of \a other may not be read afterward. */
    InfoGaussianParams(InfoGaussianParams && other) noexcept
        : m_reference{std::move(other.m_reference)}
        , m_infoMatrix{std::move(other.m_infoMatrix)}
        , m_infoVector{std::move(other.m_infoVector)}
        , m_space{std::move(other.m_space)}
        , m_cholesky{other.m_factorValid ? std::move(other.m_cholesky) : std::nullopt}
        , m_factorValid{other.m_factorValid}
    {
        if (m_factorValid)
        {
            m_root = std::move(other.m_root);
            m_logDeterminant = other.m_logDeterminant;
        }
        other.m_stamp.touchShape();
        other.m_factorValid = false;
    }

    /** Copies the data and any valid factorization; a view of this object may not be read
     * afterward.
     */
    InfoGaussianParams &
    operator=(InfoGaussianParams const & other)
    {
        m_stamp.touchShape();
        m_reference = other.m_reference;
        m_infoMatrix = other.m_infoMatrix;
        m_infoVector = other.m_infoVector;
        m_space = other.m_space;
        if (other.m_factorValid)
        {
            m_cholesky = other.m_cholesky;
            m_root = other.m_root;
            m_logDeterminant = other.m_logDeterminant;
        }
        m_factorValid = other.m_factorValid;
        return *this;
    }

    /** Moves the data and any valid factorization; a view of either object may not be read
     * afterward.
     */
    InfoGaussianParams &
    operator=(InfoGaussianParams && other) noexcept
    {
        m_stamp.touchShape();
        other.m_stamp.touchShape();
        m_reference = std::move(other.m_reference);
        m_infoMatrix = std::move(other.m_infoMatrix);
        m_infoVector = std::move(other.m_infoVector);
        m_space = std::move(other.m_space);
        if (other.m_factorValid)
        {
            m_cholesky = std::move(other.m_cholesky);
            m_root = std::move(other.m_root);
            m_logDeterminant = other.m_logDeterminant;
        }
        m_factorValid = other.m_factorValid;
        other.m_factorValid = false;
        return *this;
    }

    /** Constructs the zero-mean %Gaussian whose precision is the lower triangle of \a given, or a diagonal, in a
     * default space sized by it (decisions.md [zero-mean-gaussians]), about the space's identity() with a zero
     * information vector, as GaussianParams(Given &&) has the mean; or of a Variance or a StandardDeviation, whose
     * precision is the diagonal of the inverse variances, each of which must be positive. A covariance is converted by
     * toInfo(), since its inverse can fail.
     */
    template <typename Given>
        requires(CovarianceExpression<Given> || internal::ZeroMeanSpread<Given>) && internal::SizedByLength<Space_>
    explicit InfoGaussianParams(Given && given)
        : InfoGaussianParams{std::in_place, internal::spaceFittedTo<Space_>(given), std::forward<Given>(given)}
    {}

    /** The zero-mean %Gaussian of \a given in \a space, which is resized to fit it if it has one resizable block
     * (see InfoGaussianParams(Given &&)).
     */
    template <typename Given>
        requires CovarianceExpression<Given> || internal::ZeroMeanSpread<Given>
    InfoGaussianParams(Space_ space, Given && given)
        : InfoGaussianParams{std::in_place, internal::fittedSpace(std::move(space), given), std::forward<Given>(given)}
    {}

    /** Constructs the %Gaussian from \a mean and \a spread, a Variance or a StandardDeviation of a scalar for every
     * axis or a vector of one entry per axis, about the mean as its reference point, with a zero information vector and
     * the diagonal of the inverse variances as its precision, each of which must be positive, in a default space sized
     * by the mean (decisions.md [zero-mean-gaussians]).
     */
    template <MatrixExpression Mean, internal::VarianceArgument Spread>
        requires internal::SizedByLength<Space_>
    InfoGaussianParams(Mean && mean, Spread const & spread)
        : InfoGaussianParams{
              std::in_place,
              internal::spaceFittedToMean(Space_{}, mean),
              std::forward<Mean>(mean),
              spread
          }
    {}

    /** InfoGaussianParams(mean, spread) in \a space, which is resized to fit the mean if it has one resizable block. */
    template <MatrixExpression Mean, internal::VarianceArgument Spread>
    InfoGaussianParams(Space_ space, Mean && mean, Spread const & spread)
        : InfoGaussianParams{
              std::in_place,
              internal::spaceFittedToMean(std::move(space), mean),
              std::forward<Mean>(mean),
              spread
          }
    {}

    /** \returns the number of coordinates of a value (see \ref Spaces) */
    [[nodiscard]] Index
    valueDimension() const
    {
        return Emrys::valueDimension(m_space);
    }

    /** \returns the number of rows and columns of the precision (see \ref Spaces) */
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

    /** \returns the reference value \f$ x_0 \f$, at whose differences the information lives */
    [[nodiscard]] VectorType const &
    reference() const
    {
        return m_reference;
    }

    /** \returns the stored precision \f$ \Lambda \f$; only its lower triangle is guaranteed to be read */
    [[nodiscard]] MatrixType const &
    infoMatrix() const
    {
        return m_infoMatrix;
    }

    /** \returns the information vector \f$ \eta = \Lambda \delta \f$ about the reference */
    [[nodiscard]] DifferenceVectorType const &
    infoVector() const
    {
        return m_infoVector;
    }

    /** Moves the reference to \a reference, normalized by the space, and re-expresses the
     * information about it. With \f$ d = x_0' \boxminus x_0 \f$ the step and \f$ G \f$ the reset
     * Jacobian of the space at \f$ x_0 \f$ and \f$ d \f$ (decisions.md [covariance-reset], resetJacobian()),
     * \f[ \Lambda' = G^{-T} \Lambda G^{-1}, \qquad \eta' = G^{-T} (\eta - \Lambda d), \f]
     * which is the quadratic form of the density written in the differences at the new reference,
     * where an error \f$ \epsilon \f$ at \f$ x_0 \f$ is \f$ G (\epsilon - d) \f$. On a space with
     * an identity reset \f$ G \f$ is the identity, the distribution is unchanged exactly, and the
     * factorization survives; elsewhere it is the first-order transport of [covariance-reset] and the
     * factorization is invalidated.
     */
    template <typename Derived>
    void
    setReference(Eigen::MatrixBase<Derived> const & reference)
    {
        m_stamp.touchValues();
        EMRYS_FILTER_ASSERT(reference.size() == valueDimension());
        VectorType moved = reference;
        normalizeValues(m_space, moved);
        DifferenceVectorType const shift = Emrys::minus(m_space, moved, m_reference);
        // The product and the reset read the precision whole, so mirror the lower triangle first:
        // a dense product keeps fixed sizes fixed (internal::multiply()), where a self-adjoint view's never does.
        m_infoMatrix.template triangularView<Eigen::StrictlyUpper>() = m_infoMatrix.transpose();
        m_infoVector.noalias() -= internal::multiply(m_infoMatrix, shift);
        if constexpr (!hasIdentityReset<Space_>)
        {
            internal::resetInfoAt(m_space, m_reference, shift, moved, m_infoMatrix, m_infoVector);
            m_factorValid = false;
        }
        m_reference = std::move(moved);
    }

    /** Sets the precision to the lower triangle of \a infoMatrix and the information vector
     * to \a infoVector, about the current reference, moving either one passed as an rvalue
     * of the stored type, and invalidates the factorization.
     */
    template <MatrixExpression Matrix, MatrixExpression Vector>
    void
    setInfo(Matrix && infoMatrix, Vector && infoVector)
    {
        m_stamp.touchValues();
        EMRYS_FILTER_ASSERT(
            infoMatrix.rows() == differenceDimension() && infoMatrix.cols() == differenceDimension()
            && infoVector.size() == differenceDimension()
        );
        m_infoMatrix = std::forward<Matrix>(infoMatrix);
        m_infoVector = std::forward<Vector>(infoVector);
        m_factorValid = false;
    }

    /** Adds \a infoMatrix (its lower triangle) to the precision and \a infoVector to
     * the information vector, both about the current reference: independent information, such as
     * \f$ H^T R^{-1} H \f$ and \f$ H^T R^{-1} (z - h(x_0)) \f$ from a measurement linearized at the
     * reference. Exact, and independent of the order in which information arrives. Invalidates
     * the factorization.
     */
    template <typename MatrixDerived, typename VectorDerived>
    void
    addInfo(Eigen::MatrixBase<MatrixDerived> const & infoMatrix, Eigen::MatrixBase<VectorDerived> const & infoVector)
    {
        m_stamp.touchValues();
        EMRYS_FILTER_ASSERT(
            infoMatrix.rows() == differenceDimension() && infoMatrix.cols() == differenceDimension()
            && infoVector.size() == differenceDimension()
        );
        m_infoMatrix.template triangularView<Eigen::Lower>() += infoMatrix;
        m_infoVector += infoVector;
        m_factorValid = false;
    }

    /** Inserts into the resizable block named by the tag path \a Path, before its element \a element, entries
     * that are an affine function of the existing ones with noise independent of them, stated about the
     * reference:
     * \f[ y = y_0 \boxplus \bigl( H (x \boxminus x_0) + e \bigr), \qquad e \sim N(0, Q), \f]
     * where \f$ y_0 \f$ is \a reference, the new entries' value at the state's reference \f$ x_0 \f$, which
     * becomes their reference, \f$ H \f$ is \a jacobian, a row per difference coordinate of the new entries
     * and a column per existing one, and \f$ Q \f$ is \a residual, of which only the lower triangle is read.
     * It is GaussianParams::insert() with the relation taken at the reference rather than at the mean; at a
     * reference that is the mean the two agree. The space's block grows to match.
     *
     * The precision of the joint is the existing one with \f$ H^T Q^{-1} H \f$ added, and the new rows
     * \f$ [\,-Q^{-1} H \;\; Q^{-1}\,] \f$; the information vector gains zeros at the new entries and is
     * otherwise unchanged. Nothing of the existing state is inverted. A \f$ Q \f$ that is not positive
     * definite, as entries with no noise of their own give, has no precision: the precision is then left not
     * finite, which factorize() reports as GaussianError::NonFinite.
     */
    template <typename Path, typename ReferenceDerived, typename JacobianDerived, typename ResidualDerived>
    void
    insert(
        Index element,
        Eigen::MatrixBase<ReferenceDerived> const & reference,
        Eigen::MatrixBase<JacobianDerived> const & jacobian,
        Eigen::MatrixBase<ResidualDerived> const & residual
    )
    {
        m_stamp.touchShape();
        [[maybe_unused]] Index const n = differenceDimension();
        Index const m = jacobian.rows();
        EMRYS_FILTER_ASSERT(jacobian.cols() == n && residual.rows() == m && residual.cols() == m);
        using Weight = internal::SquareMatrixOf<JacobianDerived>;
        using Weighted = internal::MatrixOf<
            Scalar,
            Eigen::Dynamic,
            Eigen::Dynamic,
            JacobianDerived::MaxRowsAtCompileTime,
            MaxDifferenceDimensionAtCompileTime>;
        // Q^-1 and Q^-1 H, by Q's Cholesky factorization.
        auto const cholesky = CholeskyFactorization<Weight>{Weight{residual}};
        Weight weight = Weight::Identity(m, m);
        Weighted weighted = jacobian;
        if (cholesky.isPositiveDefinite())
        {
            cholesky.solveInPlace(weight);
            cholesky.solveInPlace(weighted);
        }
        else
        {
            weight.setConstant(std::numeric_limits<Scalar>::quiet_NaN());
            weighted.setConstant(std::numeric_limits<Scalar>::quiet_NaN());
        }
        m_infoMatrix.template triangularView<Eigen::Lower>() += internal::multiply(jacobian.transpose(), weighted);
        auto const rows = internal::growBlock<Path>(m_space, element, reference.size());
        EMRYS_FILTER_ASSERT(rows.differenceCount == m);
        internal::insertSymmetric(m_infoMatrix, rows.differenceStart, weight, -weighted);
        internal::insertRows(m_infoVector, rows.differenceStart, DifferenceVectorType::Zero(m));
        internal::insertRows(m_reference, rows.start, reference);
        normalizeValues(m_space, m_reference);
        m_factorValid = false;
    }

    /** insert() of entries independent of the existing ones, with mean \a mean, which becomes their
     * reference, and covariance \a cov, of which only the lower triangle is read: dense or diagonal, or a Variance or
     * a StandardDeviation, as the constructors take it.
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
     * GaussianParams::erase() does: the marginal of the rest, the Schur complement of the removed entries
     * \f$ r \f$ in the precision, \f$ \Lambda_{kk} - \Lambda_{kr} \Lambda_{rr}^{-1} \Lambda_{rk} \f$, with
     * \f$ \eta_k - \Lambda_{kr} \Lambda_{rr}^{-1} \eta_r \f$, as marginal<Path>() takes it. Where
     * \f$ \Lambda_{rr} \f$ is singular, some direction of the removed entries holding no information, its
     * pseudo-inverse stands for its inverse, which is the marginal of a precision that is positive
     * semidefinite; so it never fails.
     */
    template <typename Path, internal::RepetitionChoice Choice>
    void
    erase(Choice const & elements)
    {
        m_stamp.touchShape();
        internal::forEachErasedRun<Path>(m_space, elements, [&](Index element, Index count) {
            auto const rows = internal::shrinkBlock<Path>(m_space, element, count);
            internal::eraseRows(m_reference, rows.start, rows.count);
            Index const k = rows.differenceStart;
            Index const m = rows.differenceCount;
            Index const n = m_infoMatrix.rows();
            MatrixType info = internal::symmetricFromLower<MatrixType>(m_infoMatrix);
            MatrixType const removed = info.block(k, k, m, m);
            AugmentedType coupled(m, n + 1);
            coupled.leftCols(n) = info.middleRows(k, m);
            coupled.col(n) = m_infoVector.segment(k, m);
            auto const cholesky = CholeskyFactorization<MatrixType>{removed};
            AugmentedType solved = coupled;
            if (cholesky.isPositiveDefinite())
            {
                cholesky.solveInPlace(solved);
            }
            else
            {
                solved = Eigen::CompleteOrthogonalDecomposition<MatrixType>{removed}.solve(coupled);
            }
            m_infoVector.noalias() -= internal::multiply(info.middleCols(k, m), solved.col(n));
            info -= internal::multiply(info.middleCols(k, m), solved.leftCols(n));
            internal::eraseSymmetric(info, k, m);
            internal::eraseRows(m_infoVector, k, m);
            m_infoMatrix = std::move(info);
        });
        m_factorValid = false;
    }

    /** \returns the mean \f$ x_0 \boxplus \Lambda^{-1} \eta \f$, solved with the cached
     * factorization, or the GaussianError of factorize().
     */
    [[nodiscard]] std::expected<VectorType, GaussianError>
    mean() const
    {
        if (auto factorized = factorize(); !factorized)
        {
            return std::unexpected{factorized.error()};
        }
        return solvedMean();
    }

    /** \returns the mean and the covariance together, both solved with the cached factorization,
     * the covariance carried to the differences at the mean as toGaussian() carries it, or the
     * GaussianError of factorize()
     */
    [[nodiscard]] std::expected<MomentsType, GaussianError>
    moments() const
    {
        if (auto factorized = factorize(); !factorized)
        {
            return std::unexpected{factorized.error()};
        }
        return momentsWithMean(solvedMean());
    }

    /** \returns the covariance \f$ \Lambda^{-1} \f$, in the differences at the reference, or the
     * GaussianError of factorize()
     */
    [[nodiscard]] std::expected<MatrixType, GaussianError>
    covariance() const
    {
        if (auto factorized = factorize(); !factorized)
        {
            return std::unexpected{factorized.error()};
        }
        MatrixType result = MatrixType::Identity(differenceDimension(), differenceDimension());
        m_cholesky->solveInPlace(result);
        return result;
    }

    /** \returns the precision, with both triangles filled from the lower one. Never fails. */
    [[nodiscard]] std::expected<MatrixType, GaussianError>
    precision() const
    {
        MatrixType result = m_infoMatrix.template selfadjointView<Eigen::Lower>();
        return result;
    }

    /** \returns \f$ R^{-1} \f$ for the upper-triangular Cholesky factor \f$ R \f$ of the precision:
     * upper triangular, with \f$ R^{-1} R^{-T} = \Sigma \f$. Or the GaussianError of factorize().
     */
    [[nodiscard]] std::expected<MatrixType, GaussianError>
    covarianceRoot() const
    {
        if (auto factorized = factorize(); !factorized)
        {
            return std::unexpected{factorized.error()};
        }
        MatrixType result = MatrixType::Identity(differenceDimension(), differenceDimension());
        internal::solveInPlace(m_root.template triangularView<Eigen::Upper>(), result);
        return result;
    }

    /** \returns the upper-triangular Cholesky factor \f$ R \f$ of the precision, with
     * \f$ R^T R = \Lambda \f$, or the GaussianError of factorize()
     */
    [[nodiscard]] std::expected<MatrixType, GaussianError>
    precisionRoot() const
    {
        if (auto factorized = factorize(); !factorized)
        {
            return std::unexpected{factorized.error()};
        }
        return m_root;
    }

    /** Factorizes the precision if it has changed since the last factorization.
     *
     * It is \c const because it writes only the cached factorization, which the accessors that
     * need it also fill, so none of them is safe on one object from two threads at once until a
     * factorization has succeeded. toDensity() writes the solved mean each time. Threads should
     * share the density instead (see \ref Distributions).
     *
     * \returns nothing on success, GaussianError::Singular if the precision is not positive
     *          definite, as it is not while some direction has no information, or
     *          GaussianError::NonFinite if it is not finite.
     */
    [[nodiscard]] std::expected<void, GaussianError>
    factorize() const
    {
        if (m_factorValid)
        {
            return {};
        }
        if (!m_cholesky)
        {
            m_cholesky.emplace();
        }
        m_cholesky->compute(m_infoMatrix);
        if (!m_cholesky->isPositiveDefinite())
        {
            // As in GaussianParams::factorize(): a NaN fails the factorization, and is told apart
            // here, where the failure is already known.
            return std::unexpected{
                internal::lowerFinite(m_infoMatrix) ? GaussianError::Singular : GaussianError::NonFinite
            };
        }
        // An infinity can pass every pivot's test, and reaches the log-determinant.
        Scalar const logDeterminant = -m_cholesky->logDeterminant();
        if (!isFinite(logDeterminant))
        {
            return std::unexpected{GaussianError::NonFinite};
        }
        MatrixType const lower = m_cholesky->lower();
        m_root = lower.transpose();
        m_logDeterminant = logDeterminant;
        m_factorValid = true;
        return {};
    }

    /** Factorizes the precision if needed (see factorize()) and solves for the mean, writing
     * both to the cache, so it is not safe on one object from two threads at once.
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
        m_densityMean = solvedMean();
        return DensityType{*this};
    }

    /** A density of a temporary would outlive it. */
    void
    toDensity() const && = delete;

    /** \returns the marginal of the subspace named by the path \a Path (a tag or a TagPath), in
     * that subspace, as an InfoGaussianParams about the matching entries of the reference, or
     * GaussianError::Singular if the precision of the rest is not positive definite, or
     * GaussianError::NonFinite if it is not finite.
     *
     * Marginalizing in the information form is the
     * [Schur complement](https://en.wikipedia.org/wiki/Schur_complement) of the rest \f$ r \f$
     * in the precision, \f$ \Lambda_{kk} - \Lambda_{kr} \Lambda_{rr}^{-1} \Lambda_{rk} \f$, with
     * \f$ \eta_k - \Lambda_{kr} \Lambda_{rr}^{-1} \eta_r \f$: a solve, where the covariance form
     * takes a block. Unlike GaussianParams::marginal(), it returns parameters, since the result is
     * computed rather than selected.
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

    /** \returns the distribution of the other coordinates given that the subspace named by the
     * path \a GivenPath (a tag or a TagPath) equals \a values, which are in that subspace: an
     * InfoGaussianParams in the space of the remaining blocks, about the matching entries of the
     * reference.
     *
     * Conditioning in the information form takes a block, where the covariance form solves:
     * the precision is \f$ \Lambda_{tt} \f$ and the information vector
     * \f$ \eta_t - \Lambda_{tg} (v \boxminus x_{0,g}) \f$, from the
     * [canonical form](https://en.wikipedia.org/wiki/Multivariate_normal_distribution#Canonical_form)
     * of the joint with the given offset fixed. Never fails. There is no conditionalWithEvidence():
     * the evidence needs the given block's marginal covariance, which this form does not hold
     * (decisions.md [conditional-evidence]).
     */
    template <typename GivenPath, typename Derived, internal::RepetitionChoice... Repetitions>
        requires(sizeof...(Repetitions) <= 1)
    [[nodiscard]] auto
    conditional(Eigen::MatrixBase<Derived> const & values, Repetitions const &... repetitions) const
    {
        // The conditional over the differences; given a pose's rotation, \a adjust(vector) then takes its vectors'
        // differences to their own coordinates, as GaussianParams::conditional() does (movePoseVectorsGivenRotation()).
        auto const conditionIn = [&](auto const & target,
                                     auto const & given,
                                     auto const & targetSpace,
                                     auto const & givenSpace,
                                     auto const & adjust) {
            using GivenSpace = std::remove_cvref_t<decltype(givenSpace)>;
            using Result = InfoGaussianParams<std::remove_cvref_t<decltype(targetSpace)>, Scalar>;
            constexpr int GivenSize = valueDimensionAtCompileTime<DifferenceSpace<GivenSpace>>;
            constexpr int GivenMaxSize = maxValueDimensionAtCompileTime<DifferenceSpace<GivenSpace>>;
            constexpr int TargetSize = Result::DifferenceDimensionAtCompileTime;
            constexpr int TargetMaxSize = Result::MaxDifferenceDimensionAtCompileTime;
            using GivenVector = Eigen::Matrix<Scalar, GivenSize, 1, Eigen::ColMajor, GivenMaxSize, 1>;
            using CrossMatrix = internal::MatrixOf<Scalar, TargetSize, GivenSize, TargetMaxSize, GivenMaxSize>;
            EMRYS_FILTER_ASSERT(values.size() == given.values.size());

            typename Result::VectorType reference = m_reference(target.values);
            typename Result::MatrixType matrix =
                internal::lowerSymmetricBlock(m_infoMatrix, target.differences, target.differences);
            typename Result::DifferenceVectorType vector = m_infoVector(target.differences);
            // MSVC can't form the empty products of a conditional on everything or on nothing.
            if constexpr (TargetSize != 0 && GivenSize != 0)
            {
                GivenVector const offset = Emrys::minus(givenSpace, values, m_reference(given.values));
                CrossMatrix const cross =
                    internal::lowerSymmetricBlock(m_infoMatrix, target.differences, given.differences);
                vector.noalias() -= internal::multiply(cross, offset);
            }
            adjust(matrix, vector, reference);
            return Result{targetSpace, std::move(reference), std::move(matrix), std::move(vector)};
        };
        using Space = std::remove_cvref_t<decltype(m_space)>;
        if constexpr (sizeof...(Repetitions) == 0
                      && internal::posePartOf<Space, GivenPath> == internal::PosePart::rotation)
        {
            return internal::poseRotationConditional<GivenPath>(
                m_space,
                [&](auto const & target,
                    auto const & given,
                    auto const & targetSpace,
                    auto const & givenSpace,
                    auto const & pose,
                    Eigen::Index valueStart,
                    Eigen::Index differenceStart) {
                    // About the reference, moved with the rotation in the parent frame, a vector's difference is rho
                    // and its own coordinates step * rho, so the precision becomes step^-T Lambda step^-1 and the
                    // information vector step^-T eta.
                    using PoseSpace = std::remove_cvref_t<decltype(pose)>;
                    constexpr int Size = PoseSpace::VectorDimension;
                    auto const move =
                        internal::poseVectorMoveAt<Scalar>(pose, m_reference, values, givenSpace, valueStart);
                    Eigen::Matrix<Scalar, Size, Size> const inverse = move.step.partialPivLu().inverse();
                    Eigen::Index const count = pose.vectorCount();
                    auto const adjust = [&](auto & matrix, auto & vector, auto & reference) {
                        internal::movePoseVectorReference(pose, move, valueStart, reference);
                        for (Eigen::Index i = 0; i < count; ++i)
                        {
                            Eigen::Index const row = differenceStart + i * Size;
                            matrix.middleRows(row, Size) = (inverse.transpose() * matrix.middleRows(row, Size)).eval();
                            vector.template segment<Size>(row) =
                                (inverse.transpose() * vector.template segment<Size>(row)).eval();
                        }
                        for (Eigen::Index i = 0; i < count; ++i)
                        {
                            Eigen::Index const row = differenceStart + i * Size;
                            matrix.middleCols(row, Size) = (matrix.middleCols(row, Size) * inverse).eval();
                        }
                    };
                    return conditionIn(target, given, targetSpace, givenSpace, adjust);
                }
            );
        }
        else
        {
            return internal::tagConditional<GivenPath>(
                m_space,
                [&](auto const & target, auto const & given, auto const & targetSpace, auto const & givenSpace) {
                    return conditionIn(target, given, targetSpace, givenSpace, [](auto &, auto &, auto &) {});
                },
                repetitions...
            );
        }
    }

private:

    /** The zero-mean %Gaussian of \a given in \a space, already sized for it. */
    template <typename Given>
    InfoGaussianParams(std::in_place_t, Space_ space, Given && given)
        : m_reference{internal::zeroMeanIn<Scalar_>(space)}
        , m_infoMatrix{internal::zeroMeanMatrix<internal::DiagonalOf::precisions, MatrixType>(
              std::forward<Given>(given),
              Emrys::differenceDimension(space)
          )}
        , m_infoVector{DifferenceVectorType::Zero(Emrys::differenceDimension(space))}
        , m_space{std::move(space)}
    {
        fitSpace();
    }

    /** The %Gaussian of \a mean and \a spread in \a space, already sized for them. */
    template <typename Mean, typename Spread>
    InfoGaussianParams(std::in_place_t, Space_ space, Mean && mean, Spread const & spread)
        : m_reference{std::forward<Mean>(mean)}
        , m_infoMatrix{internal::zeroMeanMatrix<internal::DiagonalOf::precisions, MatrixType>(
              spread,
              Emrys::differenceDimension(space)
          )}
        , m_infoVector{DifferenceVectorType::Zero(Emrys::differenceDimension(space))}
        , m_space{std::move(space)}
    {
        fitSpace();
    }

    friend DensityType;  ///< the view reads the mean, the log-determinant, and the factorization

    /** A density checks the stamp. */
    template <typename>
    friend class internal::ValuesCheck;

    /** The data array \f$ [\,R \;\; R \delta\,] \f$, a column wider than the precision. */
    using AugmentedType = internal::MatrixOf<
        Scalar,
        DifferenceDimensionAtCompileTime,
        DifferenceDimensionAtCompileTime == Eigen::Dynamic ? Eigen::Dynamic : DifferenceDimensionAtCompileTime + 1,
        MaxDifferenceDimensionAtCompileTime,
        MaxDifferenceDimensionAtCompileTime == Eigen::Dynamic ? Eigen::Dynamic
                                                              : MaxDifferenceDimensionAtCompileTime + 1>;

    /** \returns the marginal over the resolved coordinates \a kept, which form \a keptSpace, by
     * the Schur complement of every other coordinate (see marginal<Path>())
     */
    template <typename Kept, typename KeptSpace>
    [[nodiscard]] std::expected<InfoGaussianParams<KeptSpace, Scalar>, GaussianError>
    marginalAt(Kept const & kept, KeptSpace const & keptSpace) const
    {
        using Result = InfoGaussianParams<KeptSpace, Scalar>;
        using Expected = std::expected<Result, GaussianError>;
        constexpr int D = DifferenceDimensionAtCompileTime;
        constexpr int DMax = MaxDifferenceDimensionAtCompileTime;
        constexpr int KeptSize = Result::DifferenceDimensionAtCompileTime;
        constexpr int KeptMaxSize = Result::MaxDifferenceDimensionAtCompileTime;
        Eigen::Index const n = differenceDimension();
        auto const rest =
            internal::resolveIndices<D, DMax>(n, internal::complementIndices<D, DMax>(n, kept.differences));
        using RestIndices = std::remove_cvref_t<decltype(rest)>;
        constexpr int RestSize = RestIndices::RowsAtCompileTime;
        constexpr int RestMaxSize = RestIndices::MaxRowsAtCompileTime;
        using RestMatrix = internal::MatrixOf<Scalar, RestSize, RestSize, RestMaxSize, RestMaxSize>;
        using RestVector = Eigen::Matrix<Scalar, RestSize, 1, Eigen::ColMajor, RestMaxSize, 1>;
        using CrossMatrix = internal::MatrixOf<Scalar, RestSize, KeptSize, RestMaxSize, KeptMaxSize>;

        typename Result::VectorType reference = m_reference(kept.values);
        typename Result::MatrixType matrix =
            internal::lowerSymmetricBlock(m_infoMatrix, kept.differences, kept.differences);
        typename Result::DifferenceVectorType vector = m_infoVector(kept.differences);
        // MSVC can't form the empty products of a marginal over the whole space or over nothing.
        if constexpr (RestSize != 0 && KeptSize != 0)
        {
            if (rest.size() > 0 && kept.differences.size() > 0)
            {
                RestMatrix const restInfo = internal::lowerSymmetricBlock(m_infoMatrix, rest, rest);
                auto const cholesky = CholeskyFactorization<RestMatrix>{restInfo};
                if (!cholesky.isPositiveDefinite())
                {
                    return Expected{std::unexpected{
                        internal::lowerFinite(restInfo) ? GaussianError::Singular : GaussianError::NonFinite
                    }};
                }
                if (!isFinite(cholesky.logDeterminant()))
                {
                    return Expected{std::unexpected{GaussianError::NonFinite}};
                }
                CrossMatrix const cross = internal::lowerSymmetricBlock(m_infoMatrix, rest, kept.differences);
                CrossMatrix solved = cross;
                cholesky.solveInPlace(solved);
                RestVector const restVector = m_infoVector(rest);
                matrix.noalias() -= internal::multiply(cross.transpose(), solved);
                vector.noalias() -= internal::multiply(solved.transpose(), restVector);
            }
        }
        return Expected{Result{keptSpace, std::move(reference), std::move(matrix), std::move(vector)}};
    }

    /** \returns the marginal over the resolved coordinates \a kept, which form \a keptSpace, from
     * the valid factorization, for FormGaussian. With \f$ \Lambda = R^T R \f$ the data array
     * \f$ [\,R \;\; R \delta\,] \f$, where \f$ R \delta = R^{-T} \eta \f$, is triangularized with
     * the rest's columns first, as SqrtInfoGaussianParams::marginal<Path>() triangularizes its
     * own, and the trailing block \f$ [\,T \;\; t\,] \f$ gives the precision \f$ T^T T \f$ and the
     * information vector \f$ T^T t \f$. Nothing is factorized, so nothing fails.
     */
    template <typename Kept, typename KeptSpace>
    [[nodiscard]] InfoGaussianParams<KeptSpace, Scalar>
    densityMarginalAt(Kept const & kept, KeptSpace const & keptSpace) const
    {
        using Result = InfoGaussianParams<KeptSpace, Scalar>;
        constexpr int D = DifferenceDimensionAtCompileTime;
        constexpr int DMax = MaxDifferenceDimensionAtCompileTime;
        Eigen::Index const n = differenceDimension();
        Eigen::Index const k = kept.differences.size();
        auto const rest =
            internal::resolveIndices<D, DMax>(n, internal::complementIndices<D, DMax>(n, kept.differences));
        Eigen::Index const r = rest.size();

        MatrixType const & factor = m_root;
        DifferenceVectorType whitened = m_infoVector;
        m_cholesky->whitenInPlace(whitened);
        AugmentedType stacked(n, n + 1);
        stacked.leftCols(r) = factor(Eigen::placeholders::all, rest);
        stacked.middleCols(r, k) = factor(Eigen::placeholders::all, kept.differences);
        stacked.col(n) = whitened;
        triangularize(stacked);

        typename Result::VectorType reference = m_reference(kept.values);
        auto matrix = internal::uninitialized<typename Result::MatrixType>();
        matrix.resize(k, k);
        auto vector = internal::uninitialized<typename Result::DifferenceVectorType>();
        vector.resize(k);
        // MSVC can't form the empty products of a marginal over nothing.
        if constexpr (Result::DifferenceDimensionAtCompileTime != 0)
        {
            typename Result::MatrixType const trailing = stacked.block(r, r, k, k);
            typename Result::DifferenceVectorType const tail = stacked.col(n).tail(k);
            matrix.noalias() = internal::multiply(trailing.transpose(), trailing);
            vector.noalias() = internal::multiply(trailing.transpose(), tail);
        }
        return Result{keptSpace, std::move(reference), std::move(matrix), std::move(vector)};
    }

    /** \returns the mean and the covariance together, with the mean \a mean solved with the valid
     * factorization and the covariance carried to the differences at it
     */
    [[nodiscard]] MomentsType
    momentsWithMean(VectorType mean) const
    {
        auto result = MomentsType{std::move(mean), *(covariance())};
        if constexpr (!hasIdentityReset<Space_>)
        {
            DifferenceVectorType const step = Emrys::minus(m_space, result.mean(), m_reference);
            resetCovariance(m_space, m_reference, step, result.covarianceLower());
        }
        return result;
    }

    /** \returns the moments with the mean toDensity() solved for, for FormGaussian */
    [[nodiscard]] MomentsType
    densityMoments() const
    {
        return momentsWithMean(m_densityMean);
    }

    /** \returns the mean from the valid factorization */
    [[nodiscard]] VectorType
    solvedMean() const
    {
        DifferenceVectorType const offset = m_cholesky->solve(m_infoVector);
        VectorType result = Emrys::plus(m_space, m_reference, offset);
        return result;
    }

    /** \returns the mean toDensity() solved for, for FormGaussian */
    [[nodiscard]] VectorType const &
    densityMean() const
    {
        return m_densityMean;
    }

    /** Whitens \a residual in place: \f$ R r \f$, so that its squared norm is \f$ r^T \Lambda r \f$. */
    void
    whitenInPlace(DifferenceVectorType & residual) const
    {
        residual = internal::multiply(m_root, residual).eval();
    }

    /** Colors the standard normals in the columns of \a normals in place: \f$ R^{-1} z \f$, whose
     * covariance is \f$ R^{-1} R^{-T} = \Sigma \f$.
     */
    void
    colorInto(auto & colored, auto const & normals) const
    {
        colored = normals;
        internal::solveInPlace(m_root.template triangularView<Eigen::Upper>(), colored);
    }

    /** Resizes a space with one resizable block to the reference, checks the sizes, and normalizes
     * the reference.
     */
    void
    fitSpace()
    {
        internal::fitValueDimension(m_space, m_reference.size());
        EMRYS_FILTER_ASSERT(
            m_infoMatrix.rows() == differenceDimension() && m_infoMatrix.cols() == differenceDimension()
            && m_infoVector.size() == differenceDimension()
            && "the precision and information vector must have a row per difference coordinate of the space"
        );
        normalizeValues(m_space, m_reference);
    }

    VectorType m_reference;                         ///< the reference value \f$ x_0 \f$
    MatrixType m_infoMatrix;                        ///< the precision \f$ \Lambda \f$, lower triangle
    DifferenceVectorType m_infoVector;              ///< the information vector \f$ \eta \f$
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Space_ m_space;  ///< the space, kept in step with the reference's size

    // Factorization cache, filled lazily by factorize().
    /// the Cholesky factorization \f$ \Lambda = L L^T \f$, absent until one is made
    mutable std::optional<CholeskyFactorization<MatrixType>> m_cholesky;

    /// the upper factor \f$ R = L^T \f$ from that factorization, which whitening multiplies by and
    /// coloring solves by; read only while the factorization is valid
    mutable MatrixType m_root;

    mutable Scalar m_logDeterminant{};  ///< \f$ \log|\Sigma| = -\log|\Lambda| \f$ from the factorization
    mutable bool m_factorValid{false};  ///< whether the cache matches the precision
    mutable VectorType m_densityMean;   ///< the mean, solved by toDensity()
    internal::Stamp m_stamp;            ///< what views check [view-stamp]
};

/** \ingroup Distributions
 * \brief The %Gaussian in information form, which evaluates its density: what
 * InfoGaussianParams::toDensity() returns (decisions.md [gaussian-forms], [params-and-density]). It reads its
 * parameters' cached factorization and must not outlive them [view-stamp].
 *
 * \tparam Space_   the state space (see \ref Spaces)
 * \tparam Scalar_  scalar type, \c double by default
 */
template <Space Space_, RealScalar Scalar_ = double>
using InfoGaussian = FormGaussian<InfoGaussianParams<Space_, Scalar_>>;

/** \ingroup Distributions
 * \returns the normalized product of the densities \a first and \a second, about \a first's
 * reference: \a second is moved there (InfoGaussianParams::setReference()) and their precisions
 * and information vectors are added. This is how independent information about one state
 * combines, from two sensors, two factors of a graph, or a prior and a likelihood.
 */
template <Space Space_, RealScalar Scalar_>
[[nodiscard]] InfoGaussianParams<Space_, Scalar_>
multiply(InfoGaussianParams<Space_, Scalar_> const & first, InfoGaussianParams<Space_, Scalar_> const & second)
{
    using Result = InfoGaussianParams<Space_, Scalar_>;
    EMRYS_FILTER_ASSERT(first.differenceDimension() == second.differenceDimension());
    Result moved = second;
    moved.setReference(first.reference());
    // Built from parts rather than as a copy of first, whose cached factorization would be copied
    // only to be invalidated. Only the lower triangles are reliable, as in every stored matrix.
    return Result{
        first.space(),
        first.reference(),
        typename Result::MatrixType{first.infoMatrix() + moved.infoMatrix()},
        typename Result::DifferenceVectorType{first.infoVector() + moved.infoVector()}
    };
}

/** \ingroup Distributions
 * \returns \a form in the information form, or the GaussianError of the accessors it reads.
 *
 * A covariance form gives an InfoGaussianParams about its mean, with \f$ \eta = 0 \f$ and its
 * precision(). An information form keeps its reference and gives its precision() and its
 * infoVector().
 *
 * \sa toGaussian(), toSqrt(), toSqrtInfo()
 */
template <GaussianForm G>
[[nodiscard]] std::expected<InfoGaussianParams<typename G::SpaceType, typename G::Scalar>, GaussianError>
toInfo(G const & form)
{
    using Result = InfoGaussianParams<typename G::SpaceType, typename G::Scalar>;
    auto precision = form.precision();
    if (!precision)
    {
        return std::unexpected{precision.error()};
    }
    if constexpr (isInfoForm<G>)
    {
        return Result{form.space(), form.reference(), std::move(*precision), form.infoVector()};
    }
    else
    {
        std::expected<typename G::VectorType, GaussianError> mean = form.mean();
        if (!mean)
        {
            return std::unexpected{mean.error()};
        }
        return Result{
            form.space(),
            std::move(*mean),
            std::move(*precision),
            Result::DifferenceVectorType::Zero(form.differenceDimension())
        };
    }
}

}  // namespace Emrys

#ifndef EMRYS_FILTER_NO_IO

namespace Emrys
{

namespace internal
{

/** Describes \a gaussian: its dimension, and its mean and covariance where its precision is
 * positive definite.
 */
template <typename Space_, typename Scalar_>
void
describe(std::ostream & stream, InfoGaussianParams<Space_, Scalar_> const & gaussian, Indent indent)
{
    stream << indent << "information Gaussian";
    printDimension(stream, gaussian.valueDimension(), gaussian.differenceDimension());
    printMoments(stream, indent.deeper(), gaussian.moments());
}

}  // namespace internal

}  // namespace Emrys

#endif  // EMRYS_FILTER_NO_IO
