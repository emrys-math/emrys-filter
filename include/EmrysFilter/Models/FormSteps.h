#pragma once

/** \file
 * The propagation and update steps of the square-root and information forms of the %Gaussian
 * (decisions.md [gaussian-forms]): internal::propagateInPlace() and internal::updateInPlace() overloaded on
 * SqrtGaussianParams, InfoGaussianParams, and SqrtInfoGaussianParams, which
 * KalmanRecursion calls as it calls the covariance form's. The method's job ends at a
 * linearization, internal::linearizeMeasurementAt() for an update and internal::linearizeAt() or
 * internal::transformRoot() for a propagation, and each form folds it in with what it holds. Read
 * UdSteps.h next.
 */

#include <cstddef>
#include <expected>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>

#include <Eigen/Cholesky>
#include <Eigen/LU>

#include <EmrysFilter/Core/CarlsonUpdate.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/ScaledIdentity.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Core/Triangularization.h>
#include <EmrysFilter/Core/UdFactorization.h>
#include <EmrysFilter/Distributions/Component.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/PointForms.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Indexing.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

namespace internal
{

/** Whether \a C is a square-root or information form of the %Gaussian: a GaussianForm other than
 * %Gaussian itself, whose steps this header supplies and which takes measurement noise of one
 * component (decisions.md [gaussian-forms]).
 */
template <typename C>
inline constexpr bool isOtherGaussianForm = GaussianForm<C> && !isGaussian<C>;

/** A %Gaussian over \a Space_ given by its mean and a root of its covariance triangular in \a Triangle, as
 * an UncertainInput whose root() its own axes, the Triangular axes of \a Triangle, take as it is
 * (Transform::root()): the blocks a measurement reads from a form, in the triangle of the form's roots, lower
 * from a square-root form and upper from the U-D form or an information form through its covarianceRoot()
 * (decisions.md [gaussian-forms], [sigma-point-axes]). Its covariance is formed only on request.
 */
template <Space Space_, RealScalar Scalar_, Eigen::UpLoType Triangle = Eigen::Lower>
class RootInput
{
public:

    using Scalar = Scalar_;                               ///< the scalar type
    using SpaceType = Space_;                             ///< the space the values live in
    using MomentsType = Moments<Space_, Scalar_>;         ///< supplies the vector and matrix types
    using VectorType = typename MomentsType::VectorType;  ///< a value
    using MatrixType = typename MomentsType::MatrixType;  ///< a matrix over differences

    /// the axes a sigma-point method that names none spreads it from, which take its root as it is
    using Axes = roots::WithFallbacks<roots::Triangular<Triangle>, roots::Pivoted>;

    /// the length of a value, or Eigen::Dynamic
    static constexpr int ValueDimensionAtCompileTime = MomentsType::ValueDimensionAtCompileTime;

    /// a bound on the length of a value, or Eigen::Dynamic
    static constexpr int MaxValueDimensionAtCompileTime = MomentsType::MaxValueDimensionAtCompileTime;

    /// the length of a difference, or Eigen::Dynamic
    static constexpr int DifferenceDimensionAtCompileTime = MomentsType::DifferenceDimensionAtCompileTime;

    /// a bound on the length of a difference, or Eigen::Dynamic
    static constexpr int MaxDifferenceDimensionAtCompileTime = MomentsType::MaxDifferenceDimensionAtCompileTime;

    /** The %Gaussian in \a space with mean \a mean and the root \a root of its covariance, triangular in
     * \a Triangle.
     */
    RootInput(Space_ space, VectorType mean, MatrixType root)
        : m_space{std::move(space)}
        , m_mean{std::move(mean)}
        , m_root{std::move(root)}
    {}

    /** \returns the space */
    [[nodiscard]] Space_ const &
    space() const
    {
        return m_space;
    }

    /** \returns the mean */
    [[nodiscard]] VectorType const &
    mean() const
    {
        return m_mean;
    }

    /** \returns the root \f$ S \f$ of the covariance, triangular in \a Triangle */
    [[nodiscard]] MatrixType const &
    root() const
    {
        return m_root;
    }

    /** \returns the covariance \f$ S S^T \f$, formed on request */
    [[nodiscard]] MatrixType
    covarianceLower() const
    {
        MatrixType result = multiply(asTriangular<Triangle>(m_root), m_root.transpose());
        return result;
    }

    /** \returns the number of coordinates of the mean */
    [[nodiscard]] Eigen::Index
    valueDimension() const
    {
        return Emrys::valueDimension(m_space);
    }

    /** \returns the number of difference coordinates */
    [[nodiscard]] Eigen::Index
    differenceDimension() const
    {
        return Emrys::differenceDimension(m_space);
    }

private:

    EMRYS_FILTER_NO_UNIQUE_ADDRESS Space_ m_space;  ///< the space
    VectorType m_mean;                              ///< the mean
    MatrixType m_root;                              ///< the root, triangular in \a Triangle
};

/** What every form folds in from a measurement (decisions.md [gaussian-forms]): the residual of the
 * observation from the predicted measurement, the Jacobian \f$ H \f$ of the measurement in the
 * whole state's differences at the point the method linearized at, and \f$ S_0 = \Omega + R \f$,
 * everything in the innovation's covariance that \f$ H P H^T \f$ does not explain: the
 * measurement's additive noise, its input noise carried through the function, and the
 * linearization error a sigma-point method sees. The innovation's covariance is then
 * \f$ H P H^T + S_0 \f$. Where the additive noise is diagonal and nothing else adds to it, as by a
 * linear method with no uncertain input of the call, \f$ S_0 \f$ is an `Eigen::DiagonalMatrix`, or an
 * internal::ScaledIdentity where the noise is equal on every axis by its type; it is dense otherwise
 * (decisions.md [diagonal-noise]).
 *
 * \tparam Space            the state's space
 * \tparam MeasurementSpace  the measurement space
 * \tparam Noise            \f$ S_0 \f$'s type, dense by default
 */
template <
    typename Space,
    typename MeasurementSpace,
    typename Scalar,
    typename Noise = typename StatisticalLinearization<Space, MeasurementSpace, Scalar>::ErrorMatrix>
struct MeasurementLinearization
{
    using SpaceType = Space;                        ///< the state's space
    using MeasurementSpaceType = MeasurementSpace;  ///< the measurement space

    /// the statistical linearization's types
    using Linearization = StatisticalLinearization<Space, MeasurementSpace, Scalar>;

    /** \f$ H \f$: measurement differences by state differences */
    using JacobianMatrix = typename Linearization::JacobianMatrix;

    using NoiseMatrix = Noise;  ///< \f$ S_0 \f$, over the measurement's differences, dense or diagonal
    /// \f$ H P H^T + S_0 \f$ and the like, dense whatever \f$ S_0 \f$ is
    using InnovationMatrix = typename Linearization::ErrorMatrix;
    using MeasurementVector = typename GaussianParams<MeasurementSpace, Scalar>::VectorType;  ///< a measurement
    using InnovationVector =
        typename GaussianParams<MeasurementSpace, Scalar>::DifferenceVectorType;  ///< the residual's type

    MeasurementSpace space;       ///< the measurement space
    MeasurementVector predicted;  ///< \f$ \hat z \f$, moved by the additive noise's mean
    InnovationVector residual;    ///< \f$ r = z \boxminus \hat z \f$; empty for a model read without an observation
    JacobianMatrix jacobian;      ///< \f$ H \f$
    NoiseMatrix noise;            ///< \f$ S_0 \f$, symmetric
};

/** Sets the residual of \a linearization, a MeasurementLinearization, to the observation of
 * \a resolved, a measurement resolved against the state's space, less its predicted measurement,
 * if it observes one.
 */
template <typename Scalar, typename R, typename Linearization>
void
observeLinearization(R const & resolved, Linearization & linearization)
{
    if constexpr (R::HasObservation)
    {
        linearization.residual = observedResidual<Scalar>(resolved, linearization.space, linearization.predicted);
    }
}

/** What a linear method gives assembleLinearization() for \f$ \Omega \f$ where the measurement has no uncertain
 * input of the call, so that \f$ \Omega \f$ is zero by type and \f$ S_0 \f$ is the additive noise alone
 * (decisions.md [diagonal-noise]).
 */
struct ZeroOmega
{};

/** Whether the measurement \a R, resolved against a state's space, has additive noise of one component whose
 * covariance is diagonal (decisions.md [diagonal-noise]).
 */
template <typename R>
inline constexpr bool hasDiagonalNoise = [] {
    if constexpr (R::HasAdditiveNoise && !R::MixtureNoise)
    {
        return DiagonalExpression<typename R::NoiseType::Distribution>;
    }
    else
    {
        return false;
    }
}();

/** Whether the measurement \a R, resolved against a state's space, has additive noise that is equal on every axis by
 * its type (decisions.md [diagonal-noise]).
 */
template <typename R>
inline constexpr bool hasEqualNoise = [] {
    if constexpr (hasDiagonalNoise<R>)
    {
        return isScaledIdentity<typename R::NoiseType::Distribution>;
    }
    else
    {
        return false;
    }
}();

/** The diagonal \f$ S_0 \f$ in \a Scalar of the measurement \a R, whose noise is diagonal and nothing adds to it, over
 * \a Size differences, at most \a MaxSize: a ScaledIdentity where the noise is one, and a diagonal matrix otherwise.
 */
template <typename R, typename Scalar, int Size, int MaxSize>
using DiagonalNoiseOf = std::conditional_t<
    hasEqualNoise<R>,
    ScaledIdentity<Scalar, Size, MaxSize>,
    Eigen::DiagonalMatrix<Scalar, Size, MaxSize>>;

/** \returns the MeasurementLinearization of \a resolved, a measurement resolved against the
 * state's space \a space, over the blocks \a reads it reads, from the predicted measurement
 * \a predicted in \a measurementSpace, the Jacobian \a readJacobian in the blocks read, and the
 * unexplained covariance \a omega before additive noise: the Jacobian placed at the blocks'
 * difference coordinates, the predicted measurement moved by the additive noise's mean and the
 * observation's residual from it, and \f$ S_0 \f$ with the noise's covariance added. Given ZeroOmega for
 * \a omega and a diagonal noise, \f$ S_0 \f$ is that diagonal (decisions.md [diagonal-noise]).
 */
template <
    typename Scalar,
    typename Space,
    typename Reads,
    typename R,
    typename MeasurementSpace,
    typename Predicted,
    typename ReadJacobian,
    typename Omega>
[[nodiscard]] auto
assembleLinearization(
    Space const & space,
    Reads const & reads,
    R const & resolved,
    MeasurementSpace const & measurementSpace,
    Predicted const & predicted,
    ReadJacobian const & readJacobian,
    Omega const & omega
)
{
    constexpr bool Diagonal = std::is_same_v<Omega, ZeroOmega>;
    static_assert(!Diagonal || hasDiagonalNoise<R>, "Omega is zero by type only beside a diagonal noise");
    using Dense = MeasurementLinearization<Space, MeasurementSpace, Scalar>;
    using Result = std::conditional_t<
        Diagonal,
        MeasurementLinearization<
            Space,
            MeasurementSpace,
            Scalar,
            DiagonalNoiseOf<
                R,
                Scalar,
                Dense::NoiseMatrix::RowsAtCompileTime,
                Dense::NoiseMatrix::MaxRowsAtCompileTime>>,
        Dense>;
    using MeasurementVector = typename Result::MeasurementVector;
    using InnovationVector = typename Result::InnovationVector;
    using NoiseMatrix = typename Result::NoiseMatrix;
    Eigen::Index const m = differenceDimension(measurementSpace);
    Eigen::Index const n = differenceDimension(space);
    // The prediction and the noise are written below, on every path.
    auto result = Result{
        measurementSpace,
        internal::uninitialized<MeasurementVector>(),
        InnovationVector{},
        Result::JacobianMatrix::Zero(m, n),
        [&] {
            if constexpr (isScaledIdentity<NoiseMatrix>)
            {
                return NoiseMatrix{Scalar(resolved.noise().distribution().scale()), m};
            }
            else
            {
                return internal::uninitialized<NoiseMatrix>();
            }
        }()
    };
    result.jacobian(Eigen::placeholders::all, reads.differenceIndices()) = readJacobian;
    if constexpr (Diagonal)
    {
        result.predicted = predicted;
        if constexpr (!isScaledIdentity<NoiseMatrix>)
        {
            result.noise = NoiseMatrix{resolved.noise().distribution().diagonal().template cast<Scalar>()};
        }
    }
    else if constexpr (!R::HasAdditiveNoise)
    {
        result.predicted = predicted;
        result.noise = omega;
        internal::symmetrize(result.noise);
    }
    else
    {
        static_assert(
            !R::MixtureNoise,
            "a square-root or information form takes measurement noise of one component; mixture noise, whose "
            "branches are collapsed by moment matching, is the covariance form's (decisions.md [gaussian-forms])"
        );
        auto const & noise = resolved.noise().distribution();
        result.predicted = plusNoiseMean(measurementSpace, predicted, noise);
        result.noise = omega;
        addNoiseCovariance(result.noise, noise);
        internal::symmetrize(result.noise);
    }
    observeLinearization<Scalar>(resolved, result);
    return result;
}

/** \returns the MeasurementLinearization of \a resolved, a measurement resolved against \a space,
 * by \a method, a linear method (Linearized), at the state \a point in \a space: the measurement
 * and its Jacobian at the point, with the call's uncertain inputs carried through the function's
 * Jacobian in them. Needs no covariance, so an information form with no information linearizes at
 * its reference. \a method may be a GivenLinearization, the function's value and Jacobian at the point
 * from a staged update's batch, which it then takes in place of calling the function (decisions.md
 * [batched-functions]).
 */
template <typename Scalar, typename Space, typename R, typename Method>
[[nodiscard]] auto
linearizeMeasurementAtPoint(
    Space const & space,
    typename Moments<Space, Scalar>::VectorType const & point,
    R const & resolved,
    Method const & method
)
{
    using Reads = typename R::Reads;
    using ReadPoint = PointInput<typename Reads::JointSpace, Scalar>;
    auto const & reads = resolved.reads();
    auto const read = ReadPoint{reads.space(), typename ReadPoint::VectorType{point(reads.indices())}};
    auto const f = ResolvedFunction{resolved};
    static_assert(
        isLinearMethod<Method> || isGivenLinearization<Method>,
        "a linearization at a point is for a method that linearizes once at the means"
    );
    return linearizeMeasurement(resolved, method, f, read, [&](auto const & problem, auto const & linearized) {
        using Problem = std::remove_cvref_t<decltype(problem)>;
        using Omega = typename Problem::OutputMatrix;
        Eigen::Index const k = reads.differenceIndices().size();
        auto const readJacobian =
            linearized.jacobian.template middleCols<Reads::DifferenceSize>(problem.differenceOffset(0), k);
        if constexpr (R::InputCount == 0 && hasDiagonalNoise<R>)
        {
            return assembleLinearization<Scalar>(
                space,
                reads,
                resolved,
                problem.outputSpace(),
                linearized.mean,
                readJacobian,
                ZeroOmega{}
            );
        }
        else
        {
            Omega const omega = inputsCovariance<Omega>(resolved, problem, linearized.jacobian);
            return assembleLinearization<Scalar>(
                space,
                reads,
                resolved,
                problem.outputSpace(),
                linearized.mean,
                readJacobian,
                omega
            );
        }
    });
}

/** \returns the MeasurementLinearization of \a resolved, whose method is linear (Linearized), at
 * the state \a point in \a space (see linearizeMeasurementAtPoint() with a method).
 */
template <typename Scalar, typename Space, typename R>
[[nodiscard]] auto
linearizeMeasurementAtPoint(
    Space const & space,
    typename Moments<Space, Scalar>::VectorType const & point,
    R const & resolved
)
{
    return linearizeMeasurementAtPoint<Scalar>(space, point, resolved, resolved.method());
}

/** The last linearization of an Iterated method, about the prior mean, and how the iteration
 * ended (decisions.md [iterated-update]).
 */
template <typename Linearization>
struct IteratedLinearization
{
    Linearization linearization;  ///< the MeasurementLinearization folded in
    std::size_t iterations;       ///< the linearizations made
    bool converged;               ///< whether a step within the tolerance stopped them
};

/** A triangular root \a root of a prior covariance, \f$ P = L L^T \f$ with \f$ L \f$ triangular in
 * \a Mode (\c Eigen::Lower or \c Eigen::Upper) and zero in the other triangle, which an Iterated
 * method steps by without forming \f$ P \f$ (iterateMeasurementLinearization()).
 */
template <typename Root, unsigned int Mode>
struct TriangularRoot
{
    Root const & root;  ///< \f$ L \f$
};

/** The triangle of the prior's spread \a Spread, which a sigma-point method's points at an Iterated update's
 * iterates are spread in, the form's own axes (decisions.md [sigma-point-axes]): a TriangularRoot's, and lower
 * for a covariance, the covariance form's.
 */
template <typename Spread>
inline constexpr Eigen::UpLoType spreadTriangle = Eigen::Lower;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Root, unsigned int Mode>
inline constexpr Eigen::UpLoType spreadTriangle<TriangularRoot<Root, Mode>>{static_cast<Eigen::UpLoType>(Mode)};

/// \endcond

/** \returns the root of the covariance \a cov, of which only the lower triangle is read, triangular in
 * \a Triangle: by the Triangular axes of \a Triangle, or, where \a cov is not positive definite, the
 * triangularization of its pivoted root, so that it never fails.
 */
template <Eigen::UpLoType Triangle, typename Derived>
[[nodiscard]] SquareMatrixOf<Derived>
triangularRootOfCovariance(Eigen::MatrixBase<Derived> const & cov)
{
    return triangularRootOf<Triangle>(roots::WithFallbacks<roots::Triangular<Triangle>, roots::Pivoted>{}.root(cov));
}

/** \returns iterationScale() of the covariance \a cov */
template <typename Cov>
[[nodiscard]] auto
spreadScale(Eigen::MatrixBase<Cov> const & cov, typename Cov::Scalar tolerance)
{
    return iterationScale(cov, tolerance);
}

/** \returns iterationScale() of the covariance \f$ L L^T \f$ of \a spread, whose diagonal is the
 * squared norms of \f$ L \f$'s rows
 */
template <typename Root, unsigned int Mode>
[[nodiscard]] auto
spreadScale(TriangularRoot<Root, Mode> const & spread, typename Root::Scalar tolerance)
{
    using Scalar = typename Root::Scalar;
    EMRYS_FILTER_ASSERT(tolerance >= Scalar(0) && "an iteration's tolerance must not be negative");
    using Result = Eigen::Matrix<Scalar, Root::RowsAtCompileTime, 1, Eigen::ColMajor, Root::MaxRowsAtCompileTime, 1>;
    Result result = spread.root.rowwise().norm() * tolerance;
    return result;
}

/** \returns the block of the covariance \a cov at the coordinates \a indices */
template <typename Cov, typename Indices>
[[nodiscard]] auto
readBlockCovariance(Eigen::MatrixBase<Cov> const & cov, Indices const & indices)
{
    using Result = MatrixOf<
        typename Cov::Scalar,
        IndexSetSize<Indices>::size,
        IndexSetSize<Indices>::size,
        IndexSetSize<Indices>::maxSize,
        IndexSetSize<Indices>::maxSize>;
    Result result = lowerSymmetricBlock(cov, indices, indices);
    return result;
}

/** \returns the block of the covariance \f$ L L^T \f$ of \a spread at the coordinates \a indices,
 * from \f$ L \f$'s rows there
 */
template <typename Root, unsigned int Mode, typename Indices>
[[nodiscard]] auto
readBlockCovariance(TriangularRoot<Root, Mode> const & spread, Indices const & indices)
{
    using Result = MatrixOf<
        typename Root::Scalar,
        IndexSetSize<Indices>::size,
        IndexSetSize<Indices>::size,
        IndexSetSize<Indices>::maxSize,
        IndexSetSize<Indices>::maxSize>;
    auto const rows = spread.root(indices, Eigen::placeholders::all);
    auto result = Result{};
    result.resize(indices.size(), indices.size());
    result.noalias() = multiply(rows, rows.transpose());
    return result;
}

/** Sets \a crossed to \f$ P H^T \f$ and adds \f$ H P H^T \f$ to \a innovationCov, for the
 * Jacobian \a jacobian and the covariance \a cov
 */
template <typename Cov, typename Jacobian, typename Crossed, typename InnovationCov>
void
addSpread(
    Eigen::MatrixBase<Cov> const & cov,
    Jacobian const & jacobian,
    Crossed & crossed,
    InnovationCov & innovationCov
)
{
    crossed.noalias() = multiply(cov, jacobian.transpose());
    innovationCov.noalias() += multiply(jacobian, crossed);
}

/** Sets \a crossed to \f$ P H^T = L (H L)^T \f$ and adds \f$ (H L) (H L)^T \f$ to
 * \a innovationCov, for the Jacobian \a jacobian and the root of \a spread: two triangular
 * products and one symmetric one, no more work than with \f$ P \f$, and \f$ P \f$ never formed.
 */
template <typename Root, unsigned int Mode, typename Jacobian, typename Crossed, typename InnovationCov>
void
addSpread(
    TriangularRoot<Root, Mode> const & spread,
    Jacobian const & jacobian,
    Crossed & crossed,
    InnovationCov & innovationCov
)
{
    using Scaled = std::remove_cvref_t<decltype(jacobian.eval())>;
    auto scaled = internal::uninitialized<Scaled>();
    scaled.resize(jacobian.rows(), jacobian.cols());
    scaled.noalias() = multiply(jacobian, asTriangular<Mode>(spread.root));
    crossed.noalias() = multiply(asTriangular<Mode>(spread.root), scaled.transpose());
    innovationCov.noalias() += multiply(scaled, scaled.transpose());
}

/** Carries \a linearization, a MeasurementLinearization of \a resolved taken at the point
 * \f$ b \boxplus \delta \f$ in its own chart, to the chart of the base point \f$ b \f$, whose
 * blocks read \a reads are at \a readBase, with \a step the \f$ \delta \f$ (decisions.md
 * [iterated-update], [linearization-reference]): the Jacobian in the blocks read times the reset Jacobian
 * (toPriorChart()), the predicted measurement moved back along it to \f$ \delta = 0 \f$, and the residual
 * formed again from there.
 */
template <typename Scalar, typename Reads, typename R, typename ReadBase, typename Step, typename Linearization>
void
toBaseChart(
    Reads const & reads,
    R const & resolved,
    ReadBase const & readBase,
    Step const & step,
    Linearization & linearization
)
{
    using ReadDifference = typename Moments<typename Reads::JointSpace, Scalar>::DifferenceVectorType;
    using ReadJacobian = MatrixOf<
        Scalar,
        Linearization::JacobianMatrix::RowsAtCompileTime,
        Reads::DifferenceSize,
        Linearization::JacobianMatrix::MaxRowsAtCompileTime,
        Reads::DifferenceMaxSize>;
    ReadDifference const readStep = step(reads.differenceIndices());
    ReadJacobian readJacobian = linearization.jacobian(Eigen::placeholders::all, reads.differenceIndices());
    toPriorChart(reads, readJacobian, readBase, readStep);
    linearization.jacobian(Eigen::placeholders::all, reads.differenceIndices()) = readJacobian;
    auto back = internal::uninitialized<typename Linearization::InnovationVector>();
    back.resize(linearization.jacobian.rows());
    back.noalias() = -multiply(linearization.jacobian, step);
    linearization.predicted = Emrys::plus(linearization.space, linearization.predicted, back);
    observeLinearization<Scalar>(resolved, linearization);
}

/** \returns the MeasurementLinearization of \a resolved, a measurement resolved against \a space,
 * linearized about \a about, a linearizedAbout() reference, in the chart of the state \a base in
 * \a space, which a form folds in as it folds one at its mean (decisions.md
 * [linearization-reference]): by a linear method at the reference's point
 * (linearizeMeasurementAtPoint()), or by a sigma-point method over the reference's distribution,
 * its points spread from the triangular root of its covariance at the blocks read, in the triangle of its own axes
 * (linearizeMeasurementAtRoot()), then carried to \a base's chart (toBaseChart()).
 */
template <typename Scalar, typename Space, typename R, typename Reference>
[[nodiscard]] auto
linearizeMeasurementAbout(
    Space const & space,
    typename Moments<Space, Scalar>::VectorType const & base,
    LinearizedAbout<Reference> const & about,
    R const & resolved
)
{
    using About = LinearizedAbout<Reference>;
    using Method = typename R::Method;
    using Reads = typename R::Reads;
    using Vector = typename Moments<Space, Scalar>::VectorType;
    using Difference = typename Moments<Space, Scalar>::DifferenceVectorType;
    static_assert(checkReference<Method, About, Space>());
    auto const & reads = resolved.reads();
    Vector const point = about.mean();
    EMRYS_FILTER_ASSERT(
        point.size() == valueDimension(space) && "a point to linearize about must have the prior's value dimension"
    );
    auto attempt = [&] {
        if constexpr (isLinearMethod<Method>)
        {
            return linearizeMeasurementAtPoint<Scalar>(space, point, resolved);
        }
        else if constexpr (About::IsDistribution)
        {
            // In the triangle of the reference's own axes (decisions.md [sigma-point-axes]).
            constexpr Eigen::UpLoType Triangle =
                axesTriangle<InputAxes<std::remove_cvref_t<typename About::ReferenceType>>>;
            using Input = RootInput<typename Reads::JointSpace, Scalar, Triangle>;
            auto const cov = readBlockCovariance(about.reference.covarianceLower(), reads.differenceIndices());
            auto const input = Input{
                reads.space(),
                typename Input::VectorType{point(reads.indices())},
                triangularRootOfCovariance<Triangle>(cov)
            };
            return linearizeMeasurementAtRoot<Scalar>(space, reads, input, resolved);
        }
    }();
    using ReadVector = typename Moments<typename Reads::JointSpace, Scalar>::VectorType;
    Difference const step = Emrys::minus(space, point, base);
    ReadVector const readBase = base(reads.indices());
    return withValue(std::move(attempt), [&](auto linearization) {
        toBaseChart<Scalar>(reads, resolved, readBase, step, linearization);
        return linearization;
    });
}

/** One Iterated update's iteration of a measurement resolved against \a Space, linearized at each iterate
 * \f$ \mu \boxplus \delta_i \f$ and stepping from the prior's spread, \a Spread, its covariance or a TriangularRoot
 * of it (iterateMeasurementLinearization(), decisions.md [iterated-update]): the step \f$ \delta \f$, the
 * root of the posterior covariance of the blocks read, in the spread's triangle (spreadTriangle), that a sigma-point
 * method spreads its points by at the iterate, the iterations taken, and whether a step within the tolerance stopped
 * them. A staged update keeps these in its scratch between rounds (iterateRootsForUpdate()). Valid while the space, the
 * mean, the spread, and the measurement are.
 */
template <typename Scalar, typename Space, typename Spread, typename R>
class RootIteration
{
public:

    using Reads = typename R::Reads;                                                      ///< the blocks read
    using Vector = typename Moments<Space, Scalar>::VectorType;                           ///< a state
    using Difference = typename Moments<Space, Scalar>::DifferenceVectorType;             ///< a step
    using ReadVector = typename Moments<typename Reads::JointSpace, Scalar>::VectorType;  ///< the blocks read
    using Method = typename R::Method;                                                    ///< the Iterated method
    using Inner = std::remove_cvref_t<decltype(std::declval<Method const &>().method)>;   ///< its inner method

    /// whether the inner method spreads points, and so keeps a root to spread them by
    static constexpr bool Spreads = !isLinearMethod<Inner>;

    /// the triangle of that root, the form's (spreadTriangle)
    static constexpr Eigen::UpLoType SpreadTriangle = spreadTriangle<Spread>;

    /// whether the measurement considers blocks, which the iterates keep at the prior (decisions.md [consider-states])
    static constexpr bool Considers = R::ConsiderType::Count > 0;

    /// a matrix over the blocks read
    using ReadMatrix = MatrixOf<
        Scalar,
        Reads::DifferenceSize,
        Reads::DifferenceSize,
        Reads::DifferenceMaxSize,
        Reads::DifferenceMaxSize>;

    /// the root the points are spread by, or std::monostate
    using SpreadMatrix = std::conditional_t<Spreads, ReadMatrix, std::monostate>;

    /** The iteration of \a resolved from the prior mean \a mean in \a space, with the prior's \a spread, at its
     * start.
     */
    RootIteration(Space const & space, Vector const & mean, std::optional<Spread> const & spread, R const & resolved)
        : m_space{space}
        , m_mean{mean}
        , m_spread{spread}
        , m_resolved{resolved}
        , m_readMean{mean(resolved.reads().indices())}
        , m_considered{consideredRows(resolved, space)}
        , delta{Difference::Zero(differenceDimension(space))}
    {
        // A sigma-point method spreads its points by a root of the posterior covariance of the blocks read at
        // the iterate, in the form's triangle and the iterate's chart, the prior's at first [sigma-point-sets],
        // [sigma-point-axes]. A linear method reads no covariance, so it keeps none.
        if constexpr (Spreads)
        {
            EMRYS_FILTER_ASSERT(spread && "a sigma-point method needs the prior's covariance to spread its points");
            m_priorReadCov = readBlockCovariance(*spread, resolved.reads().differenceIndices());
            spreadRoot = triangularRootOfCovariance<SpreadTriangle>(m_priorReadCov);
        }
        if (spread)
        {
            m_scale = spreadScale(*spread, Scalar(resolved.method().tolerance));
        }
    }

    /** \returns the state at the iterate, where Linearized evaluates the function */
    [[nodiscard]] Vector
    point() const
    {
        return iteration == 0 ? m_mean : Vector{Emrys::plus(m_space, m_mean, delta)};
    }

    /** \returns the blocks read at the iterate, spread by spreadRoot, where a sigma-point method spreads its
     * points
     */
    [[nodiscard]] RootInput<typename Reads::JointSpace, Scalar, SpreadTriangle>
    rootInput() const
    {
        auto const & reads = m_resolved.reads();
        return RootInput<typename Reads::JointSpace, Scalar, SpreadTriangle>{
            reads.space(),
            iteration == 0 ? m_readMean
                           : ReadVector{Emrys::plus(reads.space(), m_readMean, delta(reads.differenceIndices()))},
            spreadRoot
        };
    }

    /** \returns the linearization about the iterate, carried to the prior's chart at \f$ \delta = 0 \f$, or, by
     * axes that can fail, a \c std::expected of it (decisions.md [sigma-point-axes]): by Linearized at the
     * iterate or by a sigma-point method over its posterior, or from \a evaluation, a staged update's
     * GivenEvaluation or GivenPoints there, in place of evaluating the function, the same to within rounding.
     */
    template <typename Evaluation = std::monostate>
    [[nodiscard]] auto
    atIterate(Evaluation const & evaluation = {}) const
    {
        return withValue(linearizeAtIterate(evaluation), [&](auto result) {
            if (iteration > 0)
            {
                toBaseChart<Scalar>(m_resolved.reads(), m_resolved, m_readMean, delta, result);
            }
            return result;
        });
    }

    /** \returns the iteration's result at the last linearization, atIterate(\a evaluation): an
     * IteratedLinearization with the iterations taken, in a \c std::expected with the error that would end it.
     * A member, not a lambda: MSVC rejects a generic lambda that holds one, and confuses its closure with others'.
     */
    template <typename Evaluation = std::monostate>
    [[nodiscard]] auto
    last(Evaluation const & evaluation = {}) const
    {
        using Linearization = typename ValueOfOutcome<decltype(atIterate())>::type;
        using Result = std::expected<IteratedLinearization<Linearization>, GaussianError>;
        return withValue(atIterate(evaluation), [&](Linearization linearization) {
            return Result{IteratedLinearization<Linearization>{std::move(linearization), iteration + 1, converged}};
        });
    }

    /** Steps from \a linearization, the one at the iterate (atIterate()): \f$ \delta_{i+1} = P H^T (H P H^T +
     * S_0)^{-1} r \f$ from the prior's spread, and a sigma-point method's spreadRoot, the posterior's at the blocks
     * read carried to the next iterate's chart. The blocks the measurement considers are not stepped, and keep their
     * prior covariance with each other in spreadRoot (decisions.md [consider-states]).
     *
     * \returns GaussianError::NotPositiveDefinite where \f$ H P H^T + S_0 \f$ is not positive definite, which ends
     *          the iteration, leaving it as it was (decisions.md [innovation-cholesky]), and nothing otherwise.
     */
    template <typename Linearization>
    [[nodiscard]] std::optional<GaussianError>
    step(Linearization const & linearization)
    {
        using Gain = MatrixOf<
            Scalar,
            Linearization::JacobianMatrix::ColsAtCompileTime,
            Linearization::JacobianMatrix::RowsAtCompileTime,
            Linearization::JacobianMatrix::MaxColsAtCompileTime,
            Linearization::JacobianMatrix::MaxRowsAtCompileTime>;
        using InnovationMatrix = typename Linearization::InnovationMatrix;
        using ReadDifference = typename Moments<typename Reads::JointSpace, Scalar>::DifferenceVectorType;
        auto const & reads = m_resolved.reads();
        Gain crossed(delta.size(), linearization.residual.size());
        InnovationMatrix innovationCov = linearization.noise;
        addSpread(*m_spread, linearization.jacobian, crossed, innovationCov);
        auto const cholesky = CholeskyFactorization<InnovationMatrix>{innovationCov};
        if (!cholesky.isPositiveDefinite())
        {
            return GaussianError::NotPositiveDefinite;
        }
        auto next = internal::uninitialized<Difference>();
        next.resize(delta.size());
        next.noalias() = multiply(crossed, cholesky.solve(linearization.residual));
        if constexpr (Considers)
        {
            // The considered blocks stay at the prior mean at every iterate [consider-states].
            zeroConsideredRows(next, m_considered);
        }
        if constexpr (Spreads)
        {
            // The posterior covariance of the blocks read, P_SS - C_S S^-1 C_S^T with C_S the rows of
            // P H^T at them, carried to the next iterate's chart.
            auto const readCross = std::as_const(crossed)(reads.differenceIndices(), Eigen::placeholders::all);
            using ReadCross = MatrixOf<
                Scalar,
                Reads::DifferenceSize,
                Gain::ColsAtCompileTime,
                Reads::DifferenceMaxSize,
                Gain::MaxColsAtCompileTime>;
            ReadMatrix posterior = m_priorReadCov;
            posterior.noalias() -=
                multiply(transposedSolve<ReadCross>(cholesky, readCross.transpose()), readCross.transpose());
            if constexpr (Considers)
            {
                // The considered blocks the model reads keep their covariance with each other.
                keepConsideredReadCovariance(posterior, m_priorReadCov, reads.differenceIndices(), m_considered);
            }
            if constexpr (!hasIdentityReset<typename Reads::JointSpace>)
            {
                ReadDifference const nextReadStep = next(reads.differenceIndices());
                auto const reset = resetJacobian(reads.space(), m_readMean, nextReadStep);
                posterior = multiply(multiply(reset, posterior), reset.transpose()).eval();
            }
            spreadRoot = triangularRootOfCovariance<SpreadTriangle>(posterior);
        }
        converged = withinScale(next, delta, m_scale);
        delta = next;
        ++iteration;
        return std::nullopt;
    }

private:

    /** The linearization about the iterate in its own chart (atIterate()). Its own function, since MSVC rejects
     * a lambda inside one whose call decltype names.
     */
    template <typename Evaluation>
    [[nodiscard]] auto
    linearizeAtIterate(Evaluation const & evaluation) const
    {
        auto const & inner = m_resolved.method().method;
        if constexpr (Spreads)
        {
            if constexpr (isGivenPoints<Evaluation>)
            {
                return linearizeMeasurementGiven<Scalar>(
                    m_space,
                    m_resolved.reads(),
                    rootInput(),
                    m_resolved,
                    evaluation
                );
            }
            else
            {
                static_cast<void>(evaluation);
                return linearizeMeasurementAtRoot<Scalar>(m_space, m_resolved.reads(), rootInput(), m_resolved, inner);
            }
        }
        else if constexpr (isGivenEvaluation<Evaluation>)
        {
            static_cast<void>(inner);
            return linearizeMeasurementAtPoint<Scalar>(
                m_space,
                point(),
                m_resolved,
                GivenLinearization<R, Evaluation>{m_resolved, evaluation}
            );
        }
        else
        {
            static_cast<void>(evaluation);
            return linearizeMeasurementAtPoint<Scalar>(m_space, point(), m_resolved, inner);
        }
    }

    Space const & m_space;                   ///< the state's space
    Vector const & m_mean;                   ///< the prior mean
    std::optional<Spread> const & m_spread;  ///< the prior's spread
    R const & m_resolved;                    ///< the measurement
    ReadVector m_readMean;                   ///< the prior mean of the blocks read
    /// the rows of the blocks the measurement considers, which no iterate steps
    decltype(consideredRows(std::declval<R const &>(), std::declval<Space const &>())) m_considered;
    SpreadMatrix m_priorReadCov =
        internal::uninitialized<SpreadMatrix>();  ///< their prior covariance, where the points are spread
    /// the largest step that stops the iteration, per coordinate, where there is a spread
    decltype(spreadScale(std::declval<Spread const &>(), Scalar{})) m_scale{};

public:

    Difference delta;           ///< \f$ \delta \f$ of the iterate
    SpreadMatrix spreadRoot{};  ///< the root the points are spread by there, or std::monostate
    std::size_t iteration = 0;  ///< the iterations taken
    bool converged = false;     ///< whether a step within the tolerance stopped them
};

/** \returns the MeasurementLinearization of \a resolved, a measurement resolved against \a space
 * whose method is Iterated, about the prior mean \a mean in \a space, a form folds in as it folds
 * one by Linearized (decisions.md [iterated-update]): the measurement linearized at each iterate
 * \f$ \mu \boxplus \delta_i \f$, its Jacobian carried to the prior's chart and its propagation to
 * \f$ \delta = 0 \f$, as Iterated describes, with the step
 * \f$ \delta_{i+1} = P H^T (H P H^T + S_0)^{-1} r \f$ from the prior's \a spread: its covariance, or
 * a TriangularRoot of it, which the square-root forms pass so that no covariance is formed (RootIteration). The
 * step is only the next point to linearize at; the form's own fold of the last linearization
 * gives the posterior. Without a spread, as an information form with no information has none,
 * there is nothing to step by, and the one linearization is at \a mean. An iterate's
 * \f$ H P H^T + S_0 \f$ that is not positive definite ends the iteration with
 * GaussianError::NotPositiveDefinite (decisions.md [innovation-cholesky]). \a given, a GivenIterate from a staged
 * update (iterateRootsForUpdate()), gives where the iteration ended and the function's evaluation there, and only
 * the last linearization is made, from it, the same to within rounding.
 */
template <typename Scalar, typename Space, typename Spread, typename R, typename Given = std::monostate>
[[nodiscard]] auto
iterateMeasurementLinearization(
    Space const & space,
    typename Moments<Space, Scalar>::VectorType const & mean,
    std::optional<Spread> const & spread,
    R const & resolved,
    Given const & given = {}
)
{
    auto iterate = RootIteration<Scalar, Space, Spread, R>{space, mean, spread, resolved};
    using Linearization = typename ValueOfOutcome<decltype(iterate.atIterate())>::type;
    using Result = decltype(iterate.last());
    if constexpr (isGivenIterate<Given>)
    {
        iterate.delta = given.readStep;
        iterate.spreadRoot = given.spreadCov;
        iterate.iteration = given.iteration;
        iterate.converged = given.converged;
        if (given.failure)
        {
            return Result{std::unexpected{*given.failure}};
        }
        return iterate.last(given.evaluation);
    }
    else
    {
        static_cast<void>(given);
        if (!spread)
        {
            return iterate.last();
        }
        // A step that moved too little to count stops the iteration at the linearization after it.
        while (iterate.iteration + 1 < resolved.method().maxIterations && !iterate.converged)
        {
            auto attempt = iterate.atIterate();
            if constexpr (isExpected<decltype(attempt)>)
            {
                if (!attempt)
                {
                    return Result{std::unexpected{attempt.error()}};
                }
            }
            Linearization const & linearization = [&]() -> Linearization const & {
                if constexpr (isExpected<decltype(attempt)>)
                {
                    return *attempt;
                }
                else
                {
                    return attempt;
                }
            }();
            if (auto const failure = iterate.step(linearization))
            {
                return Result{std::unexpected{*failure}};
            }
        }
        return iterate.last();
    }
}

/** \returns \a update, a FilterUpdate or one in a \c std::expected, with each branch reporting the
 * iterations of \a iterated, an IteratedLinearization
 */
template <typename Update, typename Iterated>
[[nodiscard]] Update
withIterations(Update update, Iterated const & iterated)
{
    auto const report = [&](auto & filterUpdate) {
        for (auto & branch : filterUpdate.branches)
        {
            branch.iterations = iterated.iterations;
            branch.converged = iterated.converged;
        }
    };
    if constexpr (requires { update.has_value(); })
    {
        if (update)
        {
            report(*update);
        }
    }
    else
    {
        report(update);
    }
    return update;
}

/** \returns the MeasurementLinearization of \a resolved over the blocks \a reads of a state in \a space from
 * \a predicted, the measurement's propagation by a sigma-point method in the root form: its statistical
 * linearization in the blocks read [covariance-update-forms], \f$ H_S = \Psi^T S^{-1} \f$ for the root
 * \f$ S \f$ that spread the points, and \f$ N + \Omega \f$ from the propagation's parts (decisions.md
 * [linearization-forms]).
 */
template <typename Scalar, typename Space, typename Reads, typename R, typename Predicted>
[[nodiscard]] auto
linearizationOfPredicted(Space const & space, Reads const & reads, R const & resolved, Predicted const & predicted)
{
    // H_S and N + Omega from the propagation's parts: a solve with the root that spread the points, the
    // read blocks' own factor where they hold one, and no subtraction (decisions.md [linearization-forms]).
    auto const [jacobian, omega] = statisticalLinearization(predicted);
    return assembleLinearization<Scalar>(
        space,
        reads,
        resolved,
        predicted.output().space(),
        predicted.output().mean(),
        jacobian,
        omega
    );
}

/** \returns the MeasurementLinearization of \a resolved, a measurement resolved against \a space,
 * by any method, over the blocks \a reads of a state in \a space given as \a read, an
 * UncertainInput over those blocks with a root() of its own or a covariance: the measurement's
 * propagation by the method, then its statistical linearization in the blocks read
 * [covariance-update-forms], \f$ H_S = \Psi^T S^{-1} \f$ for the root \f$ S \f$ that spread the
 * points, or the Jacobian, and \f$ N + \Omega \f$ from the propagation's parts (decisions.md
 * [linearization-forms]). The method is \a byMethod, the measurement's own or, at an iterate of an
 * Iterated method, its inner method (decisions.md [sigma-point-sets]). By a method spread by axes
 * that can fail, a \c std::expected of it, with their error when their root of the blocks read fails
 * (decisions.md [sigma-point-axes]).
 */
template <typename Scalar, typename Space, typename Reads, typename Read, typename R, typename Method>
[[nodiscard]] auto
linearizeMeasurementAtRoot(
    Space const & space,
    Reads const & reads,
    Read const & read,
    R const & resolved,
    Method const & method
)
{
    auto const f = ResolvedFunction{resolved};
    return withValue(transformMeasurement(resolved, method, f, read), [&](auto const & predicted) {
        return linearizationOfPredicted<Scalar>(space, reads, resolved, predicted);
    });
}

/** linearizeMeasurementAtRoot() of \a read by the measurement's own sigma-point method from \a given, a
 * GivenPoints: the root that spread its points and the function's values there, from a staged update's batch
 * (evaluateRootsForUpdate(), decisions.md [batched-functions]), in place of evaluating the function.
 * linearizeMeasurementAtRoot()'s to within rounding, with the coordinates affine() names factored out as it factors
 * them.
 */
template <typename Scalar, typename Space, typename Reads, typename Read, typename R, typename Given>
[[nodiscard]] auto
linearizeMeasurementGiven(
    Space const & space,
    Reads const & reads,
    Read const & read,
    R const & resolved,
    Given const & given
)
{
    auto const f = ResolvedFunction{resolved};
    auto const predicted = std::apply(
        [&](auto const &... inputs) {
            return transformGivenPoints(
                factoringAffine<false>(pointsMethodOf(resolved.method()), resolved),
                given,
                f,
                resolved.space(),
                withCross(read),
                inputs...
            );
        },
        resolved.inputs()
    );
    return linearizationOfPredicted<Scalar>(space, reads, resolved, predicted);
}

/** linearizeMeasurementAtRoot() by the measurement's own method. */
template <typename Scalar, typename Space, typename Reads, typename Read, typename R>
[[nodiscard]] auto
linearizeMeasurementAtRoot(Space const & space, Reads const & reads, Read const & read, R const & resolved)
{
    return linearizeMeasurementAtRoot<Scalar>(space, reads, read, resolved, resolved.method());
}

/** The MeasurementLinearization of the measurement \a M over a state in \a Space, whatever its
 * method: in the measurement space the measurement resolves to there.
 */
template <typename Scalar, typename Space, typename M>
using LinearizationOf = MeasurementLinearization<Space, typename ResolvedMeasurement<Scalar, M, Space>::Out, Scalar>;

/** \returns the covariance of an innovation under a prior with no information in some direction:
 * infinite on the diagonal, so that the log-likelihood it gives is \f$ -\infty \f$ and the NIS zero
 */
template <typename Matrix>
[[nodiscard]] Matrix
infiniteCovariance(Eigen::Index m)
{
    Matrix result = Matrix::Zero(m, m);
    result.diagonal().setConstant(std::numeric_limits<typename Matrix::Scalar>::infinity());
    return result;
}

/** \returns the FilterUpdate of one branch with the innovation \a innovation, accepted unless
 * \a accepted says otherwise
 */
template <typename MeasurementSpace, typename Scalar>
[[nodiscard]] FilterUpdate<MeasurementSpace, 1, Scalar>
oneBranch(Innovation<MeasurementSpace, Scalar> innovation, bool accepted = true)
{
    return FilterUpdate<MeasurementSpace, 1, Scalar>{
        {FilterBranch<MeasurementSpace, Scalar>{Scalar(0), std::move(innovation), 0, 0}},
        Scalar(0),
        accepted
    };
}

/** \returns a lower-triangular root of the measurement noise \a noise, \f$ S_0 \f$: lowerRootOfCovariance(), its
 * Cholesky factor, or, for a noise that is not positive definite, the pivoted root triangularized, which has a zero
 * on its diagonal where \f$ S_0 \f$ is singular
 */
template <typename NoiseMatrix>
[[nodiscard]] NoiseMatrix
lowerNoiseRoot(NoiseMatrix const & noise)
{
    return NoiseMatrix{lowerRootOfCovariance(noise)};
}

/** \returns the root of the diagonal measurement noise \a noise, \f$ S_0 \f$: the diagonal of its standard
 * deviations, with a zero where a variance is zero, as the dense noise's pivoted root has, and with no
 * factorization (decisions.md [diagonal-noise])
 */
template <typename Scalar, int Size, int MaxSize>
[[nodiscard]] Eigen::DiagonalMatrix<Scalar, Size, MaxSize>
lowerNoiseRoot(Eigen::DiagonalMatrix<Scalar, Size, MaxSize> const & noise)
{
    return Eigen::DiagonalMatrix<Scalar, Size, MaxSize>{noise.diagonal().cwiseMax(Scalar(0)).cwiseSqrt()};
}

/** \returns the root of the measurement noise \a noise, equal on every axis: its standard deviation times the identity,
 * zero where the variance is (decisions.md [diagonal-noise])
 */
template <typename Scalar, int Size, int MaxSize>
[[nodiscard]] ScaledIdentity<Scalar, Size, MaxSize>
lowerNoiseRoot(ScaledIdentity<Scalar, Size, MaxSize> const & noise)
{
    Scalar const variance = noise.scale();
    return {variance > Scalar(0) ? Scalar(Eigen::numext::sqrt(variance)) : Scalar(0), noise.rows()};
}

/** The reflections of the array form of the Kalman update (see foldIntoSqrt()): given the noise
 * columns \a lower, whose top rows are a lower-triangular root \f$ S_0^{1/2} \f$ and whose other
 * rows are zero, and the state columns \a columns, \f$ H R \f$ above \f$ R \f$ for a root
 * \f$ R \f$ of the prior covariance, leaves in \a lower the first columns of the lower-triangular
 * factor \f$ L \f$ of \f$ W = [\,\text{noise columns}\;\; \text{state columns}\,] \f$, with a
 * nonnegative diagonal, and in \a columns, below the rows it zeroes, a root of the posterior
 * covariance.
 *
 * Column \f$ j \f$ of \f$ L \f$ comes from noise column \f$ j \f$ and the state columns alone: a
 * reflection of those columns from the right that leaves row \f$ j \f$ only in the noise column's,
 * which is then column \f$ j \f$ of \f$ L \f$, and the state columns zero at row \f$ j \f$; no other
 * column of \f$ W \f$ is nonzero at row \f$ j \f$ or above. Whole columns are reflected, since what
 * lies above row \f$ j \f$ in them is zero.
 */
/** One reflection of reflectNoiseColumns(), of noise column \a j and the state columns, over their rows from
 * \a j down, \a tailRows of them: the rows above are zero in every column it touches. \a Tail is the number of
 * those rows where it is fixed, for blocks of fixed sizes.
 */
template <int Tail, typename StateColumns, typename NoiseColumns>
void
reflectNoiseColumn(StateColumns & columns, NoiseColumns & lower, Eigen::Index j, Eigen::Index tailRows)
{
    using Scalar = typename NoiseColumns::Scalar;
    using Weights = MatrixOf<Scalar, StateColumns::ColsAtCompileTime, 1, StateColumns::MaxColsAtCompileTime, 1>;
    using Product = MatrixOf<Scalar, Tail, 1, Tail == Eigen::Dynamic ? NoiseColumns::MaxRowsAtCompileTime : Tail, 1>;
    auto noiseColumn = lower.col(j);
    Scalar const head = noiseColumn(j);
    Scalar const tailNorm = columns.row(j).squaredNorm();
    // As Eigen's makeHouseholder(): no reflection where the row's tail is zero, and a NaN reflected through.
    if (!(tailNorm == Scalar(0)))
    {
        Scalar const length = Eigen::numext::sqrt(head * head + tailNorm);
        Scalar const beta = head >= Scalar(0) ? -length : length;
        Scalar const tau = (beta - head) / beta;
        // The reflection is I - tau u u^T, with u = (1, v) and v the row's tail divided by head - beta; W u is
        // the noise column plus the state columns weighted by v.
        auto const v = plainFrom<Weights>(columns.row(j).transpose() / (head - beta));
        auto noise = middleRowsOf<Tail>(noiseColumn, j, tailRows);
        auto state = middleRowsOf<Tail>(columns, j, tailRows);
        auto product = plainFrom<Product>(noise);
        product.noalias() += multiply(state, v);
        product *= tau;
        noise -= product;
        state.noalias() -= multiply(product, v.transpose());
        noiseColumn(j) = beta;
        columns.row(j).setZero();
    }
    if (noiseColumn(j) < Scalar(0))
    {
        middleRowsOf<Tail>(noiseColumn, j, tailRows) *= Scalar(-1);
    }
}

/// reflectNoiseColumns() with sizes fixed: one reflectNoiseColumn() for each noise column \a J, its blocks fixed
template <typename StateColumns, typename NoiseColumns, int... J>
void
reflectNoiseColumnsFixed(StateColumns & columns, NoiseColumns & lower, std::integer_sequence<int, J...>)
{
    constexpr int Rows = NoiseColumns::RowsAtCompileTime;
    (reflectNoiseColumn<Rows - J>(columns, lower, J, Rows - J), ...);
}

/** The reflections of the array form of the Kalman update (see foldIntoSqrt()): given the noise
 * columns \a lower, whose top rows are a lower-triangular root \f$ S_0^{1/2} \f$ and whose other
 * rows are zero, and the state columns \a columns, \f$ H R \f$ above \f$ R \f$ for a root
 * \f$ R \f$ of the prior covariance, leaves in \a lower the first columns of the lower-triangular
 * factor \f$ L \f$ of \f$ W = [\,\text{noise columns}\;\; \text{state columns}\,] \f$, with a
 * nonnegative diagonal, and in \a columns, below the rows it zeroes, a root of the posterior
 * covariance.
 *
 * Column \f$ j \f$ of \f$ L \f$ comes from noise column \f$ j \f$ and the state columns alone: a
 * reflection of those columns from the right that leaves row \f$ j \f$ only in the noise column's,
 * which is then column \f$ j \f$ of \f$ L \f$, and the state columns zero at row \f$ j \f$; no other
 * column of \f$ W \f$ is nonzero at row \f$ j \f$ or above, so each reflection reads and writes rows
 * \f$ j \f$ and below alone. With the sizes fixed, each reflection's blocks are fixed too, for speed at a
 * filter's sizes [benchmarks].
 */
template <typename StateColumns, typename NoiseColumns>
void
reflectNoiseColumns(StateColumns & columns, NoiseColumns & lower)
{
    if constexpr (NoiseColumns::RowsAtCompileTime != Eigen::Dynamic && NoiseColumns::ColsAtCompileTime != Eigen::Dynamic
                  && StateColumns::ColsAtCompileTime != Eigen::Dynamic)
    {
        reflectNoiseColumnsFixed(columns, lower, std::make_integer_sequence<int, NoiseColumns::ColsAtCompileTime>{});
    }
    else
    {
        Eigen::Index const rows = lower.rows();
        for (Eigen::Index j = 0; j < lower.cols(); ++j)
        {
            reflectNoiseColumn<Eigen::Dynamic>(columns, lower, j, rows - j);
        }
    }
}

/** The carry of a fold of the square-root or U-D form that carries its factor by nothing: the fold of an Iterated
 * update's linearization at the prior, whose factor the update carries once over the whole step (#110,
 * keepsPriorJacobian).
 */
struct Uncarried
{};

/** Whether a fold of the square-root or U-D form carries its factor by the carry \a Carry on \a Space: not for
 * Uncarried, nor for a carry whose matrix is the identity there (carriesNothing).
 */
template <typename Carry, typename Space>
inline constexpr bool foldCarries = [] {
    if constexpr (std::is_same_v<Carry, Uncarried>)
    {
        return false;
    }
    else
    {
        return !carriesNothing<Carry, Space>;
    }
}();

/** \returns the root of the square-root or U-D form \a state's posterior by \a fold, a call that folds a linearization
 * into a copy of the form by Uncarried, of the linearization of \a resolved at the prior mean, before any carry: the
 * factor that an Iterated update under keepsPriorJacobian carries once over the whole step, as the covariance form's
 * iteratedUpdate() carries its covariance (#110, Goffin et al. 2024). \a get reads the factor from the folded copy.
 * Nothing where the fold fails, and the update then keeps the last iterate's, as the covariance form does.
 */
template <typename Scalar, typename Form, typename R, typename Fold, typename Get>
[[nodiscard]] auto
foldedAtPrior(Form const & state, R const & resolved, Fold const & fold, Get const & get)
{
    auto atPrior = state;
    auto const folded = fold(
        atPrior,
        linearizeMeasurementAtPoint<Scalar>(state.space(), state.mean(), resolved, resolved.method().method)
    );
    using Factor = std::remove_cvref_t<decltype(get(atPrior))>;
    return folded ? std::optional<Factor>{get(atPrior)} : std::optional<Factor>{};
}

/** The array form of the square-root form's update (foldIntoSqrt()), formed from the lower-triangular root of the prior
 * covariance and a measurement's linearization and reflected: the innovation's factor \f$ L_{yy} \f$, the gain's factor
 * \f$ L_{xy} \f$, and a root of the posterior covariance. \a Considers says whether the measurement considers blocks,
 * for which it keeps what the Joseph form's root reads of the array before the reflections change it.
 */
template <typename Space, typename MeasurementSpace, typename Scalar, bool Considers>
class SqrtUpdateArray
{
    using StateTypes = Moments<Space, Scalar>;                                           ///< the state's types
    using InnovationTypes = Moments<MeasurementSpace, Scalar>;                           ///< the innovation's types
    static constexpr int N = StateTypes::DifferenceDimensionAtCompileTime;               ///< the state's differences
    static constexpr int NMax = StateTypes::MaxDifferenceDimensionAtCompileTime;         ///< a bound on them
    static constexpr int M = InnovationTypes::DifferenceDimensionAtCompileTime;          ///< the innovation's
    static constexpr int MMax = InnovationTypes::MaxDifferenceDimensionAtCompileTime;    ///< a bound on them
    using StateColumns = MatrixOf<Scalar, sizeSum<M, N>, N, sizeSum<MMax, NMax>, NMax>;  ///< W's state columns
    using NoiseColumns = MatrixOf<Scalar, sizeSum<M, N>, M, sizeSum<MMax, NMax>, MMax>;  ///< W's noise columns

    /// H S, kept for the consider update; nothing for the full update
    using SpreadJacobian = std::conditional_t<Considers, MatrixOf<Scalar, M, N, MMax, NMax>, std::monostate>;
    /// S_0^{1/2}, kept for the consider update; nothing for the full update
    using NoiseRoot = std::conditional_t<Considers, typename InnovationTypes::MatrixType, std::monostate>;

public:

    using MatrixType = typename StateTypes::MatrixType;     ///< a matrix over the state's differences
    using GainFactor = MatrixOf<Scalar, N, M, NMax, MMax>;  ///< \f$ L_{xy} \f$

    /** Forms the array from \a factor, the prior's lower-triangular root, and \a linearization, and reflects it. */
    template <typename Linearization>
    SqrtUpdateArray(MatrixType const & factor, Linearization const & linearization)
        : m_n{factor.rows()}
        , m_m{linearization.jacobian.rows()}
        , m_columns(m_m + m_n, m_n)
        , m_lower(m_m + m_n, m_m)
    {
        // The columns of W, the state's and the noise's. The noise's root is lower triangular, so its
        // column j is zero above row j: the pivoted root of a noise that is not positive definite is
        // triangularized first.
        blockOf<M, N>(m_columns, 0, 0, m_m, m_n).noalias() =
            multiply(linearization.jacobian, asTriangular<Eigen::Lower>(factor));
        blockOf<N, N>(m_columns, m_m, 0, m_n, m_n) = factor;
        blockOf<M, M>(m_lower, 0, 0, m_m, m_m) = lowerNoiseRoot(linearization.noise);
        blockOf<N, M>(m_lower, m_m, 0, m_n, m_m).setZero();
        if constexpr (Considers)
        {
            m_spreadJacobian = blockOf<M, N>(m_columns, 0, 0, m_m, m_n);
            m_noiseRoot = blockOf<M, M>(m_lower, 0, 0, m_m, m_m);
        }
        reflectNoiseColumns(m_columns, m_lower);
    }

    /** \returns \f$ L_{yy} \f$, the innovation covariance's lower-triangular factor */
    [[nodiscard]] auto
    innovationFactor() const
    {
        return blockOf<M, M>(m_lower, 0, 0, m_m, m_m);
    }

    /** \returns whether \f$ L_{yy} \f$ has a zero on its diagonal, which makes the innovation covariance singular */
    [[nodiscard]] bool
    isSingular() const
    {
        return (innovationFactor().diagonal().array() == Scalar(0)).any();
    }

    /** \returns the innovation covariance's log-determinant */
    [[nodiscard]] Scalar
    logDeterminant() const
    {
        return Scalar(2) * innovationFactor().diagonal().array().abs().log().sum();
    }

    /** \returns \f$ L_{xy} \f$, the gain times \f$ L_{yy} \f$ */
    [[nodiscard]] GainFactor
    gainFactor() const
    {
        return blockOf<N, M>(m_lower, m_m, 0, m_n, m_m);
    }

    /** \returns a root of the posterior covariance, square and not triangular: what the reflections left of the state
     * columns, or, with blocks considered, the Joseph form's from the prior's \a factor and \a gainFactor, whose rows
     * at the considered blocks are zero
     */
    [[nodiscard]] MatrixType
    posteriorRoot([[maybe_unused]] MatrixType const & factor, [[maybe_unused]] GainFactor const & gainFactor) const
    {
        if constexpr (Considers)
        {
            // The Joseph form's root [(I - K~ H) S, K~ S_0^(1/2)], with K~ = (K L_yy) L_yy^-1 solved
            // from the right, as its transpose: L_yy^T K~^T = (K L_yy)^T.
            using GainTranspose = MatrixOf<Scalar, M, N, MMax, NMax>;
            GainTranspose gainT = gainFactor.transpose();
            internal::solveInPlace(innovationFactor().transpose().template triangularView<Eigen::Upper>(), gainT);
            using JosephRoot = MatrixOf<Scalar, N, sizeSum<N, M>, NMax, sizeSum<NMax, MMax>>;
            JosephRoot joseph(m_n, m_n + m_m);
            joseph.leftCols(m_n) = factor;
            joseph.leftCols(m_n).noalias() -= multiply(gainT.transpose(), m_spreadJacobian);
            joseph.rightCols(m_m).noalias() = multiply(gainT.transpose(), m_noiseRoot);
            return MatrixType{lowerTriangularRoot(joseph)};
        }
        else
        {
            return MatrixType{blockOf<N, N>(m_columns, m_m, 0, m_n, m_n)};
        }
    }

private:

    Eigen::Index m_n;        ///< the state's differences
    Eigen::Index m_m;        ///< the innovation's
    StateColumns m_columns;  ///< the state columns, reflected
    NoiseColumns m_lower;    ///< the noise columns, reflected
    EMRYS_FILTER_NO_UNIQUE_ADDRESS SpreadJacobian m_spreadJacobian =
        internal::uninitialized<SpreadJacobian>();  ///< \f$ H S \f$, or nothing
    EMRYS_FILTER_NO_UNIQUE_ADDRESS NoiseRoot m_noiseRoot =
        internal::uninitialized<NoiseRoot>();  ///< \f$ S_0^{1/2} \f$, or nothing
};

/** \returns whether every entry of \a matrix below its diagonal is zero: whether a covariance of which only the lower
 * triangle is read is diagonal, and so its own U-D factors.
 */
template <typename Matrix>
[[nodiscard]] bool
hasZeroStrictLower(Matrix const & matrix)
{
    for (Eigen::Index j = 0; j < matrix.cols(); ++j)
    {
        for (Eigen::Index i = j + 1; i < matrix.rows(); ++i)
        {
            if (matrix(i, j) != typename Matrix::Scalar(0))
            {
                return false;
            }
        }
    }
    return true;
}

/** Makes the components of a measurement \f$ r = H \delta + v \f$ independent, for an update that folds them in one at
 * a time: the noise \a noise, \f$ S_0 = U_R D_R U_R^T \f$, is factorized by udFactorize(), \a rows, \f$ H \f$, and
 * \a residual, \f$ r \f$ or a matrix over the measurement, are multiplied by \f$ U_R^{-1} \f$ in place, and
 * \a variances is set to \f$ D_R \f$ (\ref Ramos2022 "Ramos et al. (2022)", Appendix III.D). A diagonal noise is its
 * own factors, so \a rows and \a residual stay as they are, and may be constant for one diagonal by type
 * (decisions.md [diagonal-noise]).
 *
 * \returns nothing, or, with \a rows and \a residual unchanged, the error of udFactorize(), which a diagonal noise's
 *          variances are checked for as udFactorize() checks its pivots
 */
template <typename Noise, typename Rows, typename Residual, typename Variances>
[[nodiscard]] std::optional<GaussianError>
decorrelateMeasurement(
    Noise const & noise,
    [[maybe_unused]] Rows & rows,
    [[maybe_unused]] Residual & residual,
    Variances & variances
)
{
    variances = noise.diagonal();
    if constexpr (!DiagonalExpression<Noise>)
    {
        // A dense noise that is diagonal, as independent readings have, skips the factorization and the solves for
        // the same result.
        if (!internal::hasZeroStrictLower(noise))
        {
            auto const factors = udFactorize(noise);
            if (!factors)
            {
                return factors.error();
            }
            auto const upper = factors->unitUpper.template triangularView<Eigen::UnitUpper>();
            internal::solveInPlace(upper, rows);
            internal::solveInPlace(upper, residual);
            variances = factors->diagonal;
            return std::nullopt;
        }
    }
    for (Eigen::Index j = variances.size() - 1; j >= 0; --j)
    {
        if (!isFinite(variances(j)))
        {
            return GaussianError::NonFinite;
        }
        if (variances(j) < typename Variances::Scalar(0))
        {
            return GaussianError::NotPositiveDefinite;
        }
    }
    return std::nullopt;
}

/** Folds a measurement's independent components into the lower-triangular \a root of a covariance by carlsonUpdate(),
 * one at a time: row \f$ i \f$ of \a rows, \f$ h_i \f$, with the variance \f$ i \f$ of \a variances. With
 * \f$ \bar K_i = P_{i-1} h_i^T \f$ and \f$ \alpha_i \f$ what each update gives, \a deviations is set to
 * \f$ \sqrt{\alpha_i} \f$ and the columns of \a gain to \f$ \bar K_i / \sqrt{\alpha_i} \f$, so that with
 * \f$ G \f$ for \a gain the posterior is \f$ P - G G^T \f$, and a residual whose whitened innovations are \f$ w \f$
 * (whitenByScalars()) moves the mean by \f$ G w \f$.
 *
 * \returns nothing, or, with \a root, \a gain, and \a deviations unspecified, GaussianError::NonFinite if a scalar's
 *          innovation variance is not finite, or GaussianError::NotPositiveDefinite if it is zero
 */
template <typename Root, typename Rows, typename Variances, typename Gain>
[[nodiscard]] std::optional<GaussianError>
foldScalars(Root & root, Rows const & rows, Variances const & variances, Gain & gain, Variances & deviations)
{
    using Scalar = typename Root::Scalar;
    MatrixOf<Scalar, Root::RowsAtCompileTime, 1, Root::MaxRowsAtCompileTime, 1> scalarGain(root.rows());
    for (Eigen::Index i = 0; i < rows.rows(); ++i)
    {
        Scalar const variance = carlsonUpdate(root, rows.row(i), variances(i), scalarGain);
        if (!isFinite(variance))
        {
            return GaussianError::NonFinite;
        }
        if (!(variance > Scalar(0)))
        {
            return GaussianError::NotPositiveDefinite;
        }
        deviations(i) = Eigen::numext::sqrt(variance);
        gain.col(i) = scalarGain / deviations(i);
    }
    return std::nullopt;
}

/** Turns \a residual, a decorrelated residual or a matrix whose columns are some, into the whitened innovations of the
 * scalars foldScalars() folded in: \f$ w_i = \bigl(r_i - h_i \sum_{j < i} G_j w_j\bigr) / \sqrt{\alpha_i} \f$, the
 * innovation of each given those before it, over its standard deviation. They are independent with unit variances, so
 * the NIS is \f$ |w|^2 \f$.
 */
template <typename Rows, typename Gain, typename Deviations, typename Residual>
void
whitenByScalars(Rows const & rows, Gain const & gain, Deviations const & deviations, Residual & residual)
{
    for (Eigen::Index i = 0; i < rows.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < i; ++j)
        {
            residual.row(i) -= rows.row(i).dot(gain.col(j)) * residual.row(j);
        }
        residual.row(i) /= deviations(i);
    }
}

/** \returns the lower-triangular root of the consider update's posterior [consider-states], from the full update's
 * \a root and \a gain, the gain \f$ G \f$ of foldScalars(): with \f$ \tilde G \f$ the rows of \f$ G \f$ at the blocks
 * \a considered and zeros elsewhere, the root of \f$ P^+ + \tilde G \tilde G^T \f$. The Joseph form of a gain
 * \f$ \tilde K \f$ is the optimal gain's posterior plus \f$ (K - \tilde K) S (K - \tilde K)^T \f$, which is
 * \f$ \tilde G \tilde G^T \f$ where \f$ \tilde K \f$ is \f$ K \f$ with its rows at the considered blocks zeroed. It
 * adds to the considered rows alone what the full update took from them, so the other rows of the array are of the
 * posterior's size, and the triangularization rounds each row relative to its own.
 */
template <typename Root, typename Gain, std::size_t K>
[[nodiscard]] Root
consideredRoot(Root const & root, Gain const & gain, ConsideredRows<K> const & considered)
{
    constexpr int N = Root::RowsAtCompileTime;
    constexpr int NMax = Root::MaxRowsAtCompileTime;
    constexpr int M = Gain::ColsAtCompileTime;
    constexpr int MMax = Gain::MaxColsAtCompileTime;
    using Stacked = MatrixOf<typename Root::Scalar, N, sizeSum<N, M>, NMax, sizeSum<NMax, MMax>>;
    Eigen::Index const n = root.rows();
    Eigen::Index const m = gain.cols();
    Stacked stacked = Stacked::Zero(n, n + m);
    stacked.leftCols(n) = root;
    for (BlockRows const rows : considered)
    {
        stacked.block(rows.start, n, rows.size, m) = gain.middleRows(rows.start, rows.size);
    }
    return lowerTriangularRoot(stacked);
}

/** foldIntoSqrt() under updates::Carlson (decisions.md [covariance-update-forms]): the measurement's components are
 * made independent by decorrelateMeasurement() and folded into the root one at a time by carlsonUpdate()
 * (foldScalars()), with no array of the prior's root beside the noise's. The root it leaves is triangular, so it is
 * triangularized again only where a carry or a consider update changes it (consideredRoot()). The covariance reported
 * with the innovation,
 * \f$ (H S)(H S)^T + S_0 \f$, is formed for the report alone, and only its lower triangle, the part an Innovation
 * reads, as foldIntoUd() forms it. Its arguments are foldIntoSqrt()'s.
 *
 * \returns what foldIntoSqrt() returns, or, with \a state unchanged, GaussianError::NonFinite if a scalar's innovation
 *          variance is not finite, or the error of udFactorize() if \f$ S_0 \f$ has no factorization, as foldIntoUd()
 *          does
 */
template <
    typename Carry,
    typename Space,
    typename Scalar,
    typename MeasurementSpace,
    typename Noise,
    typename Accept,
    std::size_t K,
    typename Kept>
[[nodiscard]] std::expected<FilterUpdate<MeasurementSpace, 1, Scalar>, GaussianError>
foldIntoSqrtByScalars(
    SqrtGaussianParams<Space, Scalar> & state,
    MeasurementLinearization<Space, MeasurementSpace, Scalar, Noise> const & linearization,
    Accept const & accept,
    ConsideredRows<K> const & considered,
    Kept const & kept
)
{
    using Form = SqrtGaussianParams<Space, Scalar>;
    using Linearization = MeasurementLinearization<Space, MeasurementSpace, Scalar, Noise>;
    using InnovationMatrix = typename GaussianParams<MeasurementSpace, Scalar>::MatrixType;
    using Jacobian = typename Linearization::JacobianMatrix;
    using InnovationVector = typename Linearization::InnovationVector;
    using Gain = typename Eigen::Transpose<Jacobian>::PlainObject;
    auto const & space = state.space();
    Eigen::Index const m = linearization.residual.size();

    // The rows folded in: U_R^{-1} H, a copy to solve in, or H itself where the noise is diagonal by type.
    using Rows = std::conditional_t<DiagonalExpression<Noise>, Jacobian const &, Jacobian>;
    Rows rows = linearization.jacobian;
    InnovationVector whitened = linearization.residual;
    InnovationVector noiseVariances(m);
    if (auto const error = decorrelateMeasurement(linearization.noise, rows, whitened, noiseVariances))
    {
        return std::unexpected{*error};
    }
    typename Form::MatrixType posterior = state.root();
    Gain gain(state.differenceDimension(), m);
    InnovationVector deviations(m);
    if (auto const error = foldScalars(posterior, rows, noiseVariances, gain, deviations))
    {
        return std::unexpected{*error};
    }
    whitenByScalars(rows, gain, deviations, whitened);
    auto const statistics =
        InnovationStatistics<Scalar>{whitened.squaredNorm(), Scalar(2) * deviations.array().log().sum()};

    // The innovation's covariance from the prior's root: S = S_0 + (H S)(H S)^T, its lower triangle alone.
    Gain const projected = multiply(linearization.jacobian, asTriangular<Eigen::Lower>(state.root())).transpose();
    InnovationMatrix innovationCov = linearization.noise;
    for (Eigen::Index j = 0; j < m; ++j)
    {
        for (Eigen::Index i = j; i < m; ++i)
        {
            innovationCov(i, j) += projected.col(i).dot(projected.col(j));
        }
    }
    if constexpr (acceptsByNis<Accept>)
    {
        if (!accept(statistics.nis, m))
        {
            return oneBranch(
                Innovation<MeasurementSpace, Scalar>{linearization.residual, std::move(innovationCov), statistics},
                false
            );
        }
    }

    if constexpr (K > 0)
    {
        posterior = consideredRoot(posterior, gain, considered);
        zeroConsideredRows(gain, considered);
    }
    typename Form::DifferenceVectorType const step = multiply(gain, whitened);
    typename Form::VectorType const start = state.mean();
    if constexpr (!std::is_same_v<Kept, std::monostate>)
    {
        if (kept)
        {
            posterior = *kept;
        }
    }
    if constexpr (foldCarries<Carry, Space>)
    {
        auto const g = carryJacobian<Carry>(space, start, step);
        posterior = lowerTriangularRoot(typename Form::MatrixType{multiply(g, asTriangular<Eigen::Lower>(posterior))});
    }
    state.setMean(Emrys::plus(space, start, step));
    state.setRoot(std::move(posterior));
    return oneBranch(
        Innovation<MeasurementSpace, Scalar>{linearization.residual, std::move(innovationCov), statistics}
    );
}

/** Folds the linearization \a linearization of a measurement into the square-root form \a state
 * (decisions.md [gaussian-forms]): the joint of the innovation and the state has the rectangular root
 * \f[ W = \begin{bmatrix} H S & S_0^{1/2} \\ S & 0 \end{bmatrix}, \qquad
 *     W W^T = \begin{bmatrix} H P H^T + S_0 & H P \\ P H^T & P \end{bmatrix}, \f]
 * whose lower-triangular factor \f$ L \f$ holds the innovation's factor \f$ L_{yy} \f$, the gain
 * through \f$ K = L_{xy} L_{yy}^{-1} \f$, and the posterior factor \f$ L_{xx} \f$, since
 * \f$ L_{xx} L_{xx}^T = P - K (H P H^T + S_0) K^T \f$. No covariance is formed, and the posterior
 * factor is positive semidefinite by construction. The mean moves by \f$ K r \f$ and the factor is
 * carried to the new mean by the carry \a Carry's \f$ G \f$ (carryJacobian(), Emrys::carries), by default the
 * reset Jacobian [covariance-reset], applied to the factor and triangularized again, so that
 * \f$ (G L_{xx})(G L_{xx})^T = G P^+ G^T \f$ is the covariance form's carried posterior. This is the array form of the
 * Kalman update of \ref Kaminski1971 "Kaminski, Bryson, and Schmidt (1971)", whose eq. (61) is the array for one
 * scalar measurement, taken over a vector one whitened by its noise's Cholesky factor, eqs. (49) to (51); with
 * \f$ H \f$ and \f$ S_0 \f$ the statistical linearization of whatever method made them.
 *
 * \f$ L \f$ is \f$ W \f$ triangularized by reflections from the right, and \f$ W \f$'s shape
 * lets each reflection be small: with \f$ S_0^{1/2} \f$ lower triangular, column \f$ j \f$ of
 * \f$ L \f$ comes from noise column \f$ j \f$ and the \f$ n \f$ state columns alone, since no
 * other column of \f$ W \f$ is nonzero at row \f$ j \f$. So each of the \f$ m \f$ reflections
 * is over \f$ n + 1 \f$ columns, where a triangularization of the whole \f$ W \f$ makes
 * reflections over up to \f$ m + n \f$; the state columns left at the end are a root of the
 * posterior covariance, triangularized once. \f$ S_0^{1/2} \f$ is \f$ S_0 \f$'s Cholesky
 * factor, or, for a noise that is not positive definite, the pivoted root of defaultRoot()
 * triangularized. At 3D with 24 anchors this took the square-root EKF's step from 1.08 times
 * mherb/kalman's to 0.62 [benchmarks].
 *
 * With \a kept, an optional root, the posterior's root is it where it holds one, before the carry: the root of the
 * linearization at the prior that an Iterated update under keepsPriorJacobian carries over the whole step
 * (foldedAtPrior()), while the mean moves by this linearization's step.
 *
 * With blocks \a considered, the consider update [consider-states]: the gain \f$ \tilde K \f$ is
 * \f$ K \f$ with its rows there zeroed, so the mean moves by \f$ \tilde K r \f$, and since
 * \f$ \tilde K \f$ is not optimal, the posterior is the Joseph form's,
 * \f$ (I - \tilde K H) P (I - \tilde K H)^T + \tilde K S_0 \tilde K^T \f$, whose root is
 * \f$ [\,(I - \tilde K H) S \;\; \tilde K S_0^{1/2}\,] \f$ triangularized, positive semidefinite by
 * construction as updates::Joseph is in the covariance form. Its rows at the considered blocks are
 * \f$ S \f$'s and zero, so the considered blocks keep \f$ P_{cc} \f$ to rounding; every other
 * entry is the full update's. The innovation, and so the NIS and log-likelihood, are the
 * linearization's whether blocks are considered or not.
 *
 * Householder reflections round relative to the array's largest entries, so a posterior much smaller than \f$ S \f$
 * keeps their error: under updates::Carlson as \a Update the measurement is folded in by foldIntoSqrtByScalars()
 * instead (decisions.md [covariance-update-forms]).
 *
 * \a accept, an acceptor (see AcceptEvery), is asked on the NIS before \a state is written
 * (decisions.md [update-outcomes]).
 *
 * \returns the update with its one branch, whose innovation has its NIS and log-determinant from
 *          \f$ L_{yy} \f$, not accepted, with \a state unchanged, if \a accept refused it; or
 *          GaussianError::NotPositiveDefinite, with \a state unchanged, if \f$ L_{yy} \f$ has a zero
 *          on its diagonal, which makes the innovation covariance singular (decisions.md
 *          [innovation-cholesky])
 */
template <
    typename Carry = carries::Reset,
    typename Update = updates::Standard,
    typename Space,
    typename Scalar,
    typename MeasurementSpace,
    typename Noise,
    typename Accept = AcceptEvery,
    std::size_t K = 0,
    typename Kept = std::monostate>
[[nodiscard]] std::expected<FilterUpdate<MeasurementSpace, 1, Scalar>, GaussianError>
foldIntoSqrt(
    SqrtGaussianParams<Space, Scalar> & state,
    MeasurementLinearization<Space, MeasurementSpace, Scalar, Noise> const & linearization,
    Accept const & accept = {},
    ConsideredRows<K> const & considered = {},
    Kept const & kept = {}
)
{
    if constexpr (std::is_same_v<Update, updates::Carlson>)
    {
        return foldIntoSqrtByScalars<Carry>(state, linearization, accept, considered, kept);
    }
    else
    {
        using Form = SqrtGaussianParams<Space, Scalar>;
        using InnovationGaussian = GaussianParams<MeasurementSpace, Scalar>;
        constexpr bool Considers = K > 0;
        auto const & space = state.space();
        Eigen::Index const m = linearization.residual.size();
        auto const & factor = state.root();

        auto const array = SqrtUpdateArray<Space, MeasurementSpace, Scalar, Considers>{factor, linearization};
        if (array.isSingular())
        {
            return std::unexpected{GaussianError::NotPositiveDefinite};
        }
        auto const innovationFactor = array.innovationFactor();
        auto gainFactor = array.gainFactor();
        if constexpr (Considers)
        {
            // K L_yy's rows at the considered blocks zeroed, so the step leaves them [consider-states].
            zeroConsideredRows(gainFactor, considered);
        }

        typename InnovationGaussian::DifferenceVectorType whitened = linearization.residual;
        internal::solveInPlace(innovationFactor.template triangularView<Eigen::Lower>(), whitened);
        auto const statistics = InnovationStatistics<Scalar>{whitened.squaredNorm(), array.logDeterminant()};
        auto innovationCov = internal::plainFrom<typename InnovationGaussian::MatrixType>(
            multiply(innovationFactor, innovationFactor.transpose())
        );
        if constexpr (acceptsByNis<Accept>)
        {
            if (!accept(statistics.nis, m))
            {
                return oneBranch(
                    Innovation<MeasurementSpace, Scalar>{linearization.residual, std::move(innovationCov), statistics},
                    false
                );
            }
        }

        typename Form::DifferenceVectorType const step = multiply(gainFactor, whitened);
        typename Form::VectorType const start = state.mean();
        // What the reflections left of the state columns, below the rows they zeroed, is a root of the
        // posterior covariance; carried to the new mean by the carry, where it changes anything, and
        // triangularized once.
        typename Form::MatrixType posterior = array.posteriorRoot(factor, gainFactor);
        if constexpr (!std::is_same_v<Kept, std::monostate>)
        {
            if (kept)
            {
                posterior = *kept;
            }
        }
        if constexpr (foldCarries<Carry, Space>)
        {
            auto const g = carryJacobian<Carry>(space, start, step);
            posterior = lowerTriangularRoot(typename Form::MatrixType{multiply(g, posterior)});
        }
        else
        {
            posterior = lowerTriangularRoot(posterior);
        }
        state.setMean(Emrys::plus(space, start, step));
        state.setRoot(std::move(posterior));
        return oneBranch(
            Innovation<MeasurementSpace, Scalar>{linearization.residual, std::move(innovationCov), statistics}
        );
    }
}

/** The blocks \a reads of the square-root form \a state as a RootInput: the mean's entries and
 * the lower-triangular factor of the factor's rows at the blocks, by triangularization, so that
 * the sigma points of an update spread from the state's own factor (decisions.md [gaussian-forms],
 * [sigma-point-axes]).
 */
template <typename Reads, typename Space, typename Scalar>
[[nodiscard]] RootInput<typename Reads::JointSpace, Scalar>
readRoot(Reads const & reads, SqrtGaussianParams<Space, Scalar> const & state)
{
    using Result = RootInput<typename Reads::JointSpace, Scalar>;
    using Rows = MatrixOf<
        Scalar,
        Reads::DifferenceSize,
        SqrtGaussianParams<Space, Scalar>::DifferenceDimensionAtCompileTime,
        Reads::DifferenceMaxSize,
        SqrtGaussianParams<Space, Scalar>::MaxDifferenceDimensionAtCompileTime>;
    Rows const rows = state.root()(reads.differenceIndices(), Eigen::placeholders::all);
    return Result{reads.space(), typename Result::VectorType{state.mean()(reads.indices())}, lowerTriangularRoot(rows)};
}

/** The blocks \a reads of a state as a RootInput in \a Triangle, from the \a point the measurement is
 * linearized at and \a covarianceRoot, any \f$ C \f$ with \f$ C C^T = \Sigma \f$: the root of the blocks'
 * marginal triangular in \a Triangle, by triangularization of \f$ C \f$'s rows there, so that no covariance
 * is formed (decisions.md [gaussian-forms]). The U-D form and the information forms give their upper
 * covarianceRoot() and read in the upper triangle, the triangle of their axes (decisions.md
 * [sigma-point-axes]), and a particle filter gives a factor of its process noise and reads in the lower.
 */
template <Eigen::UpLoType Triangle = Eigen::Lower, typename Reads, typename Point, typename Root>
[[nodiscard]] RootInput<typename Reads::JointSpace, typename Root::Scalar, Triangle>
readRootOf(Reads const & reads, Point const & point, Root const & covarianceRoot)
{
    using Scalar = typename Root::Scalar;
    using Result = RootInput<typename Reads::JointSpace, Scalar, Triangle>;
    using Rows = MatrixOf<
        Scalar,
        Reads::DifferenceSize,
        Root::ColsAtCompileTime,
        Reads::DifferenceMaxSize,
        Root::MaxColsAtCompileTime>;
    Rows const rows = covarianceRoot(reads.differenceIndices(), Eigen::placeholders::all);
    return Result{reads.space(), typename Result::VectorType{point(reads.indices())}, triangularRootIn<Triangle>(rows)};
}

/** \a state, a square-root form, conditioned in place on \a measurement, whose noise has one
 * component, by the measurement's own method (decisions.md [gaussian-forms]): a linear method is linearized
 * at the mean, and a sigma-point method spreads its points from the factor's rows at the blocks
 * read, then foldIntoSqrt(). Given a linearizedAbout() \a reference, the measurement is linearized
 * about it instead, in the mean's chart (linearizeMeasurementAbout(), [linearization-reference]). Given a
 * GivenEvaluation or a GivenPoints, a staged update's evaluation of the function at the mean or at the
 * points (evaluateRootsForUpdate(), decisions.md [batched-functions]), the update takes it in place of
 * calling the function, and is the same to within rounding. A measurement that considers blocks is folded by
 * the Joseph form with the gain's rows there zeroed, and an Iterated method's iterates keep them at
 * the prior (foldIntoSqrt(), RootIteration, decisions.md [consider-states]). An Iterated update under
 * keepsPriorJacobian takes the root of the linearization at the prior, carried once over the whole step, as the
 * covariance form does (foldedAtPrior(), #110). updates::Carlson changes how each fold is computed (foldIntoSqrt()).
 * \a accept, an acceptor (see AcceptEvery), is asked on the NIS before \a state is written
 * (decisions.md [update-outcomes]).
 *
 * \returns the update without its posterior (see FilterUpdate), accepted unless \a accept refused
 *          it, with \a state unchanged; or GaussianError::NotPositiveDefinite, with \a state
 *          unchanged, if the innovation covariance is singular (decisions.md [innovation-cholesky])
 */
template <
    bool Statistics,
    typename Space,
    typename Scalar,
    Measurement M,
    typename Reference = NoReference,
    typename Accept = AcceptEvery>
[[nodiscard]] auto
updateInPlace(
    SqrtGaussianParams<Space, Scalar> & state,
    M const & measurement,
    Reference const & reference = {},
    Accept const & accept = {}
)
{
    static_assert(
        !hasInnovationRepair<M>,
        "repairing the innovation covariance is the covariance form's (decisions.md [gaussian-forms])"
    );
    static_assert(internal::checkNoiseFixedForForm<M>());
    static_assert(
        M::HasMethod,
        "a Kalman update pushes the prior through the model by a method: observe(method, model, z)"
    );
    using Method = typename M::MethodType;
    using Carry = typename M::CarryType;
    using Update = typename M::FormType;
    auto const & space = state.space();
    auto const resolved = resolveMeasurement<Scalar>(measurement, space);
    // The blocks considered, which the fold keeps as the prior has them [consider-states].
    auto const considered = consideredRows(resolved, space);
    if constexpr (isLinearizedAbout<Reference>)
    {
        return withValue(
            linearizeMeasurementAbout<Scalar>(space, state.mean(), reference, resolved),
            [&](auto const & linearization) {
                return foldIntoSqrt<Carry, Update>(state, linearization, accept, considered);
            }
        );
    }
    else if constexpr (isGivenEvaluation<Reference>)
    {
        using Given = GivenLinearization<std::remove_cvref_t<decltype(resolved)>, Reference>;
        return foldIntoSqrt<Carry, Update>(
            state,
            linearizeMeasurementAtPoint<Scalar>(space, state.mean(), resolved, Given{resolved, reference}),
            accept,
            considered
        );
    }
    else if constexpr (isGivenPoints<Reference>)
    {
        auto const & reads = resolved.reads();
        return foldIntoSqrt<Carry, Update>(
            state,
            linearizeMeasurementGiven<Scalar>(space, reads, readRoot(reads, state), resolved, reference),
            accept,
            considered
        );
    }
    else if constexpr (isIterated<Method>)
    {
        // The factor only places the iterates; the fold of the last linearization is the factor's own.
        using Matrix = typename SqrtGaussianParams<Space, Scalar>::MatrixType;
        auto const spread = std::optional<TriangularRoot<Matrix, Eigen::Lower>>{std::in_place, state.root()};
        // A staged update iterated already, in batches (decisions.md [batched-functions]).
        auto const iterated = [&] {
            if constexpr (isGivenIterate<Reference>)
            {
                return iterateMeasurementLinearization<Scalar>(space, state.mean(), spread, resolved, reference);
            }
            else
            {
                return iterateMeasurementLinearization<Scalar>(space, state.mean(), spread, resolved);
            }
        }();
        // Under keepsPriorJacobian the root is the linearization's at the prior, carried over the whole step.
        using Resolved = std::remove_cvref_t<decltype(resolved)>;
        static_assert(!(keepsPriorJacobian<Resolved> && isGivenIterate<Reference>));
        auto const kept = [&] {
            if constexpr (keepsPriorJacobian<Resolved>)
            {
                return foldedAtPrior<Scalar>(
                    state,
                    resolved,
                    [&](auto & copy, auto const & linearization) {
                        return foldIntoSqrt<Uncarried, Update>(copy, linearization, AcceptEvery{}, considered);
                    },
                    [](auto const & copy) {
                        return Matrix{copy.root()};
                    }
                );
            }
            else
            {
                return std::monostate{};
            }
        }();
        using Result = decltype(foldIntoSqrt<Carry, Update>(state, iterated->linearization, accept, considered, kept));
        if (!iterated)
        {
            return Result{std::unexpected{iterated.error()}};
        }
        return withIterations(
            foldIntoSqrt<Carry, Update>(state, iterated->linearization, accept, considered, kept),
            *iterated
        );
    }
    else if constexpr (isLinearMethod<Method>)
    {
        return foldIntoSqrt<Carry, Update>(
            state,
            linearizeMeasurementAtPoint<Scalar>(space, state.mean(), resolved),
            accept,
            considered
        );
    }
    else
    {
        auto const & reads = resolved.reads();
        return withValue(
            linearizeMeasurementAtRoot<Scalar>(space, reads, readRoot(reads, state), resolved),
            [&](auto const & linearization) {
                return foldIntoSqrt<Carry, Update>(state, linearization, accept, considered);
            }
        );
    }
}

/** Folds the linearization \a linearization of a measurement into the information form \a state,
 * whose reference is the point the measurement was linearized at (decisions.md [gaussian-forms]):
 * \f$ \Lambda \leftarrow \Lambda + H^T S_0^{-1} H \f$ and
 * \f$ \eta \leftarrow \eta + H^T S_0^{-1} r \f$, the extended information filter's update
 * (\ref Mutambara1998 "Mutambara (1998)"), exact and independent of the order the measurements
 * arrive in. With \a covarianceRoot a root \f$ L \f$ of the prior's covariance at the reference, the
 * innovation's covariance is \f$ (H L)(H L)^T + S_0 \f$, which needs no \f$ \Sigma = L L^T \f$ formed,
 * as foldIntoSqrtInfo() forms it; without one, as a prior with no
 * information has none, it is infinite (infiniteCovariance()), and its NIS zero. \a accept, an
 * acceptor (see AcceptEvery), is asked on the NIS before \a state is written (decisions.md
 * [update-outcomes]), which then factors \f$ H \Sigma H^T + S_0 \f$.
 *
 * \returns the update with its one branch, not accepted, with \a state unchanged, if \a accept
 *          refused it; or GaussianError::NotPositiveDefinite if \f$ S_0 \f$ does not factorize
 */
template <typename Space, typename Scalar, typename MeasurementSpace, typename Noise, typename Accept = AcceptEvery>
[[nodiscard]] std::expected<FilterUpdate<MeasurementSpace, 1, Scalar>, GaussianError>
foldIntoInfo(
    InfoGaussianParams<Space, Scalar> & state,
    MeasurementLinearization<Space, MeasurementSpace, Scalar, Noise> const & linearization,
    std::optional<typename InfoGaussianParams<Space, Scalar>::MatrixType> const & covarianceRoot,
    Accept const & accept = {}
)
{
    using InnovationMatrix = typename GaussianParams<MeasurementSpace, Scalar>::MatrixType;
    using Lin = MeasurementLinearization<Space, MeasurementSpace, Scalar, Noise>;
    Eigen::Index const m = linearization.residual.size();
    auto const cholesky = covarianceFactorization<InnovationMatrix>(linearization.noise);
    if (!cholesky.isPositiveDefinite())
    {
        return std::unexpected{GaussianError::NotPositiveDefinite};
    }
    typename Lin::JacobianMatrix whitened = linearization.jacobian;
    cholesky.solveInPlace(whitened);
    auto added = internal::uninitialized<typename InfoGaussianParams<Space, Scalar>::MatrixType>();
    added.noalias() = multiply(linearization.jacobian.transpose(), whitened);
    auto vector = internal::uninitialized<typename InfoGaussianParams<Space, Scalar>::DifferenceVectorType>();
    vector.noalias() = multiply(linearization.jacobian.transpose(), cholesky.solve(linearization.residual));

    auto innovation = [&] {
        if (!covarianceRoot)
        {
            // The statistics of an infinite covariance, stated rather than computed from it.
            return Innovation<MeasurementSpace, Scalar>{
                linearization.residual,
                infiniteCovariance<InnovationMatrix>(m),
                InnovationStatistics<Scalar>{Scalar(0), std::numeric_limits<Scalar>::infinity()}
            };
        }
        typename Lin::JacobianMatrix const scaled = multiply(linearization.jacobian, *covarianceRoot);
        InnovationMatrix innovationCov = linearization.noise;
        innovationCov.noalias() += multiply(scaled, scaled.transpose());
        return Innovation<MeasurementSpace, Scalar>{linearization.residual, std::move(innovationCov)};
    }();
    if constexpr (acceptsByNis<Accept>)
    {
        if (!accept(innovation.nis(), m))
        {
            return oneBranch(std::move(innovation), false);
        }
    }
    state.addInfo(added, vector);
    return oneBranch(std::move(innovation));
}

/** \a state, an information form, conditioned in place on \a measurement, whose noise has one
 * component, by the measurement's own method (decisions.md [gaussian-forms]). The reference moves to the mean,
 * where the measurement is linearized; a prior with no information keeps its reference and
 * linearizes there, which a linear method can do and a sigma-point method, needing a covariance
 * root, cannot. Then foldIntoInfo(). Given a linearizedAbout() \a reference, the measurement is
 * linearized about it instead, in the chart of the form's reference
 * (linearizeMeasurementAbout(), [linearization-reference]), and a sigma-point method spreads over the
 * reference's distribution, so a prior with no information takes it too. \a accept, an acceptor
 * (see AcceptEvery), is asked on the NIS before the information is added (decisions.md
 * [update-outcomes]); one it refuses leaves the distribution as it was, about its mean.
 *
 * \returns the update without its posterior (see FilterUpdate), accepted unless \a accept refused
 *          it; or GaussianError::Singular when a sigma-point method meets a prior with no
 *          information, or the GaussianError of the precision's factorization
 */
template <
    bool Statistics,
    typename Space,
    typename Scalar,
    Measurement M,
    typename Reference = NoReference,
    typename Accept = AcceptEvery>
[[nodiscard]] auto
updateInPlace(
    InfoGaussianParams<Space, Scalar> & state,
    M const & measurement,
    Reference const & reference = {},
    Accept const & accept = {}
)
{
    static_assert(
        !hasInnovationRepair<M>,
        "repairing the innovation covariance is the covariance form's (decisions.md [gaussian-forms])"
    );
    static_assert(internal::checkNoiseFixedForForm<M>());
    static_assert(internal::checkNotCarlson<typename M::FormType>());
    static_assert(
        std::is_same_v<typename M::CarryType, carries::Reset> || hasIdentityReset<Space>,
        "an information form takes carries::reset() alone (#110): its update adds information about its reference "
        "and never solves for the posterior mean, which a carry moves the reference to and a singular precision "
        "has none of. Filter in a Gaussian, a SqrtGaussian, or a UdGaussian to name another carry"
    );
    static_assert(
        !hasConsider<M>,
        "a consider() update is the covariance and square-root forms': an information form adds H^T R^-1 H and "
        "forms no gain whose rows it could zero (decisions.md [consider-states]); filter in a Gaussian or a "
        "SqrtGaussian"
    );
    static_assert(
        M::HasMethod,
        "a Kalman update pushes the prior through the model by a method: observe(method, model, z)"
    );
    using Form = InfoGaussianParams<Space, Scalar>;
    using Method = typename M::MethodType;
    using Lin = LinearizationOf<Scalar, Space, M>;
    using Result = std::expected<FilterUpdate<typename Lin::MeasurementSpaceType, 1, Scalar>, GaussianError>;
    auto const & space = state.space();
    auto const resolved = resolveMeasurement<Scalar>(measurement, space);

    auto const mean = state.mean();
    if (!mean && mean.error() != GaussianError::Singular)
    {
        return Result{std::unexpected{mean.error()}};
    }
    auto root = std::optional<typename Form::MatrixType>{};
    if (mean)
    {
        state.setReference(*mean);
        auto factor = state.covarianceRoot();
        if (!factor)
        {
            return Result{std::unexpected{factor.error()}};
        }
        root = std::move(*factor);
    }
    if constexpr (isLinearizedAbout<Reference>)
    {
        return withValue(
            linearizeMeasurementAbout<Scalar>(space, state.reference(), reference, resolved),
            [&](auto const & linearization) {
                return foldIntoInfo(state, linearization, root, accept);
            }
        );
    }
    else if constexpr (isIterated<Method>)
    {
        // The iteration steps by the upper root R^-1, whose triangle a sigma-point method's iterates are spread in
        // (decisions.md [sigma-point-axes]); the fold reads only the root too.
        auto spread = std::optional<TriangularRoot<typename Form::MatrixType, Eigen::Upper>>{};
        if (root)
        {
            spread.emplace(*root);
        }
        else if constexpr (!isLinearMethod<std::remove_cvref_t<decltype(measurement.method().method)>>)
        {
            return Result{std::unexpected{GaussianError::Singular}};
        }
        auto const iterated = iterateMeasurementLinearization<Scalar>(space, state.reference(), spread, resolved);
        if (!iterated)
        {
            return Result{std::unexpected{iterated.error()}};
        }
        return withIterations(foldIntoInfo(state, iterated->linearization, root, accept), *iterated);
    }
    else if constexpr (isLinearMethod<Method>)
    {
        return foldIntoInfo(
            state,
            linearizeMeasurementAtPoint<Scalar>(space, state.reference(), resolved),
            root,
            accept
        );
    }
    else
    {
        if (!root)
        {
            return Result{std::unexpected{GaussianError::Singular}};
        }
        auto const & reads = resolved.reads();
        return withValue(
            linearizeMeasurementAtRoot<Scalar>(
                space,
                reads,
                readRootOf<Eigen::Upper>(reads, state.reference(), *root),
                resolved
            ),
            [&](auto const & linearization) {
                return foldIntoInfo(state, linearization, root, accept);
            }
        );
    }
}

/** Folds the linearization \a linearization of a measurement into the square-root information
 * form \a state, whose reference is the point the measurement was linearized at (decisions.md
 * [gaussian-forms]): with \f$ L_0 L_0^T = S_0 \f$, the whitened rows \f$ [\,L_0^{-1} H \;\; L_0^{-1} r\,] \f$ are
 * stacked under the data array \f$ [\,R \;\; r\,] \f$ and triangularized,
 * \f[ Q^T \begin{bmatrix} R & r \\ L_0^{-1} H & L_0^{-1} r \end{bmatrix}
 *     = \begin{bmatrix} R^+ & r^+ \\ 0 & e \end{bmatrix}, \f]
 * the measurement update of \ref Bierman1977 "Bierman (1977)", as given in
 * \ref Ke2024 "Ke et al. (2024)", §II, equations (1) to (5). The residual \f$ e \f$ is
 * the increase in the least-squares cost, which is the innovation's NIS, and the innovation's
 * log-determinant follows from the factors' diagonals:
 * \f$ \log|S| = \log|S_0| + 2 \sum_i \log|R^+_{ii}| - 2 \sum_i \log|R_{ii}| \f$. With
 * \a covarianceRoot the prior's \f$ R^{-1} \f$ the innovation's covariance is
 * \f$ H \Sigma H^T + S_0 \f$; without one it is infinite (infiniteCovariance()) and so is its
 * log-determinant. \a accept, an acceptor (see AcceptEvery), is asked on the NIS before \a state is
 * written (decisions.md [update-outcomes]).
 *
 * \returns the update with its one branch, not accepted, with \a state unchanged, if \a accept
 *          refused it; or GaussianError::NotPositiveDefinite if \f$ S_0 \f$ does not factorize
 */
template <typename Space, typename Scalar, typename MeasurementSpace, typename Noise, typename Accept = AcceptEvery>
[[nodiscard]] std::expected<FilterUpdate<MeasurementSpace, 1, Scalar>, GaussianError>
foldIntoSqrtInfo(
    SqrtInfoGaussianParams<Space, Scalar> & state,
    MeasurementLinearization<Space, MeasurementSpace, Scalar, Noise> const & linearization,
    std::optional<typename SqrtInfoGaussianParams<Space, Scalar>::MatrixType> const & covarianceRoot,
    Accept const & accept = {}
)
{
    using Form = SqrtInfoGaussianParams<Space, Scalar>;
    using InnovationGaussian = GaussianParams<MeasurementSpace, Scalar>;
    using InnovationMatrix = typename InnovationGaussian::MatrixType;
    constexpr int N = Form::DifferenceDimensionAtCompileTime;
    constexpr int NMax = Form::MaxDifferenceDimensionAtCompileTime;
    constexpr int M = InnovationGaussian::DifferenceDimensionAtCompileTime;
    constexpr int MMax = InnovationGaussian::MaxDifferenceDimensionAtCompileTime;
    using Stacked = MatrixOf<Scalar, sizeSum<N, M>, sizeSum<N, 1>, sizeSum<NMax, MMax>, sizeSum<NMax, 1>>;
    Eigen::Index const n = state.differenceDimension();
    Eigen::Index const m = linearization.residual.size();

    auto const cholesky = covarianceFactorization<InnovationMatrix>(linearization.noise);
    if (!cholesky.isPositiveDefinite())
    {
        return std::unexpected{GaussianError::NotPositiveDefinite};
    }
    Stacked stacked(n + m, n + 1);
    stacked.topLeftCorner(n, n) = state.infoRoot();
    stacked.col(n).head(n) = state.whitenedOffset();
    typename MeasurementLinearization<Space, MeasurementSpace, Scalar, Noise>::JacobianMatrix whitened =
        linearization.jacobian;
    cholesky.whitenInPlace(whitened);
    stacked.bottomLeftCorner(m, n) = whitened;
    auto whitenedResidual = linearization.residual;
    cholesky.whitenInPlace(whitenedResidual);
    stacked.col(n).tail(m) = whitenedResidual;
    Scalar const priorLogDet = Scalar(2) * state.infoRoot().diagonal().array().abs().log().sum();
    triangularize(stacked);

    Scalar const nis = stacked.col(n).tail(m).squaredNorm();
    Scalar logDeterminant = std::numeric_limits<Scalar>::infinity();
    InnovationMatrix innovationCov = infiniteCovariance<InnovationMatrix>(m);
    if (covarianceRoot)
    {
        Scalar const posteriorLogDet = Scalar(2) * stacked.diagonal().head(n).array().abs().log().sum();
        logDeterminant = cholesky.logDeterminant() + posteriorLogDet - priorLogDet;
        typename MeasurementLinearization<Space, MeasurementSpace, Scalar, Noise>::JacobianMatrix const scaled =
            multiply(linearization.jacobian, *covarianceRoot);
        innovationCov = linearization.noise;
        innovationCov.noalias() += multiply(scaled, scaled.transpose());
    }
    auto innovation = Innovation<MeasurementSpace, Scalar>{
        linearization.residual,
        std::move(innovationCov),
        InnovationStatistics<Scalar>{nis, logDeterminant}
    };
    if constexpr (acceptsByNis<Accept>)
    {
        if (!accept(nis, m))
        {
            return oneBranch(std::move(innovation), false);
        }
    }
    state.setRoot(
        typename Form::MatrixType{stacked.topLeftCorner(n, n)},
        typename Form::DifferenceVectorType{stacked.col(n).head(n)}
    );
    return oneBranch(std::move(innovation));
}

/** \a state, a square-root information form, conditioned in place on \a measurement, whose
 * noise has one component, by the measurement's own method (decisions.md [gaussian-forms]), as
 * updateInPlace() of an InfoGaussianParams does, with or without a linearizedAbout() \a reference,
 * and with \a accept as it takes one, then foldIntoSqrtInfo().
 *
 * \returns the update without its posterior (see FilterUpdate), accepted unless \a accept refused
 *          it; or GaussianError::Singular when a sigma-point method meets a prior with no
 *          information
 */
template <
    bool Statistics,
    typename Space,
    typename Scalar,
    Measurement M,
    typename Reference = NoReference,
    typename Accept = AcceptEvery>
[[nodiscard]] auto
updateInPlace(
    SqrtInfoGaussianParams<Space, Scalar> & state,
    M const & measurement,
    Reference const & reference = {},
    Accept const & accept = {}
)
{
    static_assert(
        !hasInnovationRepair<M>,
        "repairing the innovation covariance is the covariance form's (decisions.md [gaussian-forms])"
    );
    static_assert(internal::checkNoiseFixedForForm<M>());
    static_assert(internal::checkNotCarlson<typename M::FormType>());
    static_assert(
        std::is_same_v<typename M::CarryType, carries::Reset> || hasIdentityReset<Space>,
        "an information form takes carries::reset() alone (#110): its update adds information about its reference "
        "and never solves for the posterior mean, which a carry moves the reference to and a singular precision "
        "has none of. Filter in a Gaussian, a SqrtGaussian, or a UdGaussian to name another carry"
    );
    static_assert(
        !hasConsider<M>,
        "a consider() update is the covariance and square-root forms': an information form adds H^T R^-1 H and "
        "forms no gain whose rows it could zero (decisions.md [consider-states]); filter in a Gaussian or a "
        "SqrtGaussian"
    );
    static_assert(
        M::HasMethod,
        "a Kalman update pushes the prior through the model by a method: observe(method, model, z)"
    );
    using Form = SqrtInfoGaussianParams<Space, Scalar>;
    using Method = typename M::MethodType;
    using Lin = LinearizationOf<Scalar, Space, M>;
    using Result = std::expected<FilterUpdate<typename Lin::MeasurementSpaceType, 1, Scalar>, GaussianError>;
    auto const & space = state.space();
    auto const resolved = resolveMeasurement<Scalar>(measurement, space);

    auto const mean = state.mean();
    if (!mean && mean.error() != GaussianError::Singular)
    {
        return Result{std::unexpected{mean.error()}};
    }
    auto root = std::optional<typename Form::MatrixType>{};
    if (mean)
    {
        state.setReference(*mean);
        auto factor = state.covarianceRoot();
        root = std::move(*factor);
    }
    if constexpr (isLinearizedAbout<Reference>)
    {
        return withValue(
            linearizeMeasurementAbout<Scalar>(space, state.reference(), reference, resolved),
            [&](auto const & linearization) {
                return foldIntoSqrtInfo(state, linearization, root, accept);
            }
        );
    }
    else if constexpr (isIterated<Method>)
    {
        auto spread = std::optional<TriangularRoot<typename Form::MatrixType, Eigen::Upper>>{};
        if (root)
        {
            spread.emplace(*root);
        }
        else if constexpr (!isLinearMethod<std::remove_cvref_t<decltype(measurement.method().method)>>)
        {
            return Result{std::unexpected{GaussianError::Singular}};
        }
        auto const iterated = iterateMeasurementLinearization<Scalar>(space, state.reference(), spread, resolved);
        if (!iterated)
        {
            return Result{std::unexpected{iterated.error()}};
        }
        return withIterations(foldIntoSqrtInfo(state, iterated->linearization, root, accept), *iterated);
    }
    else if constexpr (isLinearMethod<Method>)
    {
        return foldIntoSqrtInfo(
            state,
            linearizeMeasurementAtPoint<Scalar>(space, state.reference(), resolved),
            root,
            accept
        );
    }
    else
    {
        if (!root)
        {
            return Result{std::unexpected{GaussianError::Singular}};
        }
        auto const & reads = resolved.reads();
        return withValue(
            linearizeMeasurementAtRoot<Scalar>(
                space,
                reads,
                readRootOf<Eigen::Upper>(reads, state.reference(), *root),
                resolved
            ),
            [&](auto const & linearization) {
                return foldIntoSqrtInfo(state, linearization, root, accept);
            }
        );
    }
}

/** The blocks read by a measurement over a whole %Gaussian: every difference coordinate, as assembleLinearization()
 * asks for them.
 */
template <int Size, int MaxSize>
struct EveryDifference
{
    IndexVector<Size, MaxSize> indices;  ///< every coordinate, in order

    /** \returns the coordinates */
    [[nodiscard]] IndexVector<Size, MaxSize> const &
    differenceIndices() const
    {
        return indices;
    }
};

/** \returns the MeasurementLinearization over \a rest, the %Gaussian over a state outside a given block as an
 * UncertainInput whose root its method takes, of the measurement \a f, a BlockGivenMeasurement, at the block's
 * \a value: by a linear method at the mean of \a rest, or from a sigma-point method's moments over it, as
 * linearizeMeasurementAtPoint() and linearizeMeasurementAtRoot() take a measurement of a whole state. By axes that can
 * fail, a \c std::expected of it.
 */
template <typename Scalar, typename Rest, typename F, typename Value>
[[nodiscard]] auto
linearizeGivenBlock(Rest const & rest, F const & f, Value const & value)
{
    auto const & resolved = f.resolved();
    using R = std::remove_cvref_t<decltype(resolved)>;
    using Space = typename Rest::SpaceType;
    constexpr int N = Rest::DifferenceDimensionAtCompileTime;
    constexpr int NMax = Rest::MaxDifferenceDimensionAtCompileTime;
    Space const & space = rest.space();
    auto const reads = EveryDifference<N, NMax>{consecutiveIndices<N, NMax>(0, rest.differenceDimension())};
    return std::apply(
        [&](auto const &... inputs) {
            if constexpr (isLinearMethod<typename R::Method>)
            {
                return linearizeMeasurementOver(
                    resolved,
                    resolved.method(),
                    f,
                    [&](auto const & problem, auto const & linearized) {
                        using Problem = std::remove_cvref_t<decltype(problem)>;
                        auto const assembled = [&](auto const & omega) {
                            return assembleLinearization<Scalar>(
                                space,
                                reads,
                                resolved,
                                problem.outputSpace(),
                                linearized.mean,
                                middleColsOf<N>(
                                    linearized.jacobian,
                                    problem.differenceOffset(0),
                                    rest.differenceDimension()
                                ),
                                omega
                            );
                        };
                        if constexpr (R::InputCount == 0 && !UncertainInput<Value> && hasDiagonalNoise<R>)
                        {
                            return assembled(ZeroOmega{});
                        }
                        else
                        {
                            // The uncertain inputs carried through the Jacobian, the given block's value too where it
                            // is one.
                            Eigen::Index const m = problem.outputDifferenceSize();
                            typename Problem::OutputMatrix omega = Problem::OutputMatrix::Zero(m, m);
                            problem.forEachUncertain([&]<std::size_t I>(auto const & input) {
                                if constexpr (I != 0)
                                {
                                    using In = std::remove_cvref_t<decltype(input)>;
                                    using Cov = MatrixOf<
                                        Scalar,
                                        In::DifferenceDimensionAtCompileTime,
                                        In::DifferenceDimensionAtCompileTime,
                                        In::MaxDifferenceDimensionAtCompileTime,
                                        In::MaxDifferenceDimensionAtCompileTime>;
                                    auto const block = middleColsOf<In::DifferenceDimensionAtCompileTime>(
                                        linearized.jacobian,
                                        problem.differenceOffset(I),
                                        input.differenceDimension()
                                    );
                                    omega.noalias() += multiply(
                                        multiply(block, symmetricFromLower<Cov>(covarianceLowerOf(input))),
                                        block.transpose()
                                    );
                                }
                            });
                            return assembled(omega);
                        }
                    },
                    withCross(rest),
                    value,
                    inputs...
                );
            }
            else
            {
                return withValue(
                    transformMeasurementOver(resolved, resolved.method(), f, withCross(rest), value, inputs...),
                    [&](auto const & predicted) {
                        return linearizationOfPredicted<Scalar>(space, reads, resolved, predicted);
                    }
                );
            }
        },
        resolved.inputs()
    );
}

/** A compile-time error unless the square-root and U-D forms take the measurement \a M given the block named by the
 * path
 * \a P, the measurement resolved as \a R: one with a method, not Iterated, that repairs no innovation covariance, has
 * noise the forms take, and considers nothing in the given block.
 */
template <typename M, typename R, typename P>
consteval void
checkGivenUpdateOfForm()
{
    static_assert(
        R::HasMethod,
        "a Kalman update pushes the prior through the model by a method: observe(method, model, z)"
    );
    static_assert(!isIterated<typename R::Method>, "an update given a block does not support Iterated yet");
    static_assert(
        !considersInto<typename R::ConsiderType, P>,
        "consider() names blocks of the rest, the Gaussian part; the given block is known at each point, and "
        "there is nothing of it to consider (decisions.md [consider-states])"
    );
    static_assert(
        !hasInnovationRepair<M>,
        "repairing the innovation covariance is the covariance form's (decisions.md [gaussian-forms])"
    );
    static_assert(internal::checkNoiseFixedForForm<M>());
}

/** \returns the square-root form \a rest as the UncertainInput a measurement given a block is linearized over, its root
 * taken as it is
 */
template <typename Method, typename Space, typename Scalar>
[[nodiscard]] RootInput<Space, Scalar>
givenBlockPrior(SqrtGaussianParams<Space, Scalar> const & rest)
{
    return {rest.space(), rest.mean(), rest.root()};
}

/** \a rest, a square-root form over a state outside a given block, conditioned in place on the measurement \a f, a
 * BlockGivenMeasurement, at the block's \a value: updateInPlace() of the form with the block given, as
 * updateBranchesWith() is the covariance form's (decisions.md [gaussian-forms], [rao-blackwellized-core]). \a accept,
 * an acceptor (see AcceptEvery), is asked on the NIS before \a rest is written.
 *
 * \returns what foldIntoSqrt() returns
 */
template <
    bool Statistics,
    typename Rest,
    typename Scalar,
    typename StateScalar,
    typename Space,
    typename P,
    typename M,
    typename Selection,
    typename Value,
    typename Accept = AcceptEvery>
[[nodiscard]] auto
updateInPlaceGiven(
    SqrtGaussianParams<Rest, Scalar> & rest,
    BlockGivenMeasurement<StateScalar, Space, P, M, Selection> const & f,
    Value const & value,
    Accept const & accept = {}
)
{
    using R = std::remove_cvref_t<decltype(f.resolved())>;
    checkGivenUpdateOfForm<M, R, P>();
    auto const considered = consideredRows(f.resolved(), rest.space());
    return withValue(
        linearizeGivenBlock<Scalar>(givenBlockPrior<typename R::Method>(rest), f, value),
        [&](auto const & linearization) {
            return foldIntoSqrt<typename M::CarryType, typename M::FormType>(rest, linearization, accept, considered);
        }
    );
}

/** One update of a square-root or U-D form for every point of a Rao-Blackwellized state whose points share a covariance
 * (decisions.md [rao-blackwellized-core]): what depends on the shared factors and the measurement's Jacobian alone. A
 * point whose innovation is \f$ r \f$ has the whitened innovation \f$ w = W r \f$, the NIS \f$ |w|^2 \f$, and the step
 * \f$ G w \f$ of its mean.
 *
 * \tparam Form              the %Gaussian over the rest
 * \tparam MeasurementSpace  the measurement space
 */
template <typename Form, typename MeasurementSpace>
struct SharedFormUpdate
{
    using Scalar = typename Form::Scalar;                           ///< the scalar type
    using InnovationTypes = Moments<MeasurementSpace, Scalar>;      ///< the innovation's types
    using InnovationMatrix = typename InnovationTypes::MatrixType;  ///< a matrix over the innovation

    /// the state's differences by the innovation's
    using Gain = MatrixOf<
        Scalar,
        Form::DifferenceDimensionAtCompileTime,
        InnovationTypes::DifferenceDimensionAtCompileTime,
        Form::MaxDifferenceDimensionAtCompileTime,
        InnovationTypes::MaxDifferenceDimensionAtCompileTime>;

    InnovationMatrix whitener;  ///< \f$ W \f$, with \f$ W S W^T = I \f$ for the innovation covariance \f$ S \f$
    Gain gain;                  ///< \f$ G = K W^{-1} \f$, its rows at the considered blocks zero
    Scalar logDeterminant;      ///< \f$ \log|S| \f$
    SpreadOf<Form> posterior;   ///< the posterior covariance's factors, as the form holds them
};

/** \returns the SharedFormUpdate of the square-root form \a prior by \a linearization, with the blocks \a considered
 * kept, as foldIntoSqrt() updates one: \f$ W = L_{yy}^{-1} \f$ and \f$ G = L_{xy} \f$; or
 * GaussianError::NotPositiveDefinite where it returns it. Under updates::Carlson as \a Update they are those of
 * foldScalars(), \f$ W \f$ by whitenByScalars() of \f$ U_R^{-1} \f$, with the errors of foldIntoSqrtByScalars(). The
 * factor is carried to no point's mean, which is part of the shared approximation (decisions.md [covariance-reset]).
 */
template <
    typename Space,
    typename Scalar,
    typename MeasurementSpace,
    typename Noise,
    std::size_t K,
    CovarianceUpdate Update>
[[nodiscard]] std::expected<SharedFormUpdate<SqrtGaussianParams<Space, Scalar>, MeasurementSpace>, GaussianError>
sharedFormUpdate(
    SqrtGaussianParams<Space, Scalar> const & prior,
    MeasurementLinearization<Space, MeasurementSpace, Scalar, Noise> const & linearization,
    ConsideredRows<K> const & considered,
    Update const &
)
{
    using Result = SharedFormUpdate<SqrtGaussianParams<Space, Scalar>, MeasurementSpace>;
    using InnovationMatrix = typename Result::InnovationMatrix;
    if constexpr (std::is_same_v<Update, updates::Carlson>)
    {
        using InnovationVector = typename Result::InnovationTypes::DifferenceVectorType;
        Eigen::Index const m = linearization.jacobian.rows();
        auto rows = linearization.jacobian;
        InnovationMatrix whitener = InnovationMatrix::Identity(m, m);
        InnovationVector noiseVariances(m);
        if (auto const error = decorrelateMeasurement(linearization.noise, rows, whitener, noiseVariances))
        {
            return std::unexpected{*error};
        }
        auto posterior = prior.root();
        typename Result::Gain gain(prior.differenceDimension(), m);
        InnovationVector deviations(m);
        if (auto const error = foldScalars(posterior, rows, noiseVariances, gain, deviations))
        {
            return std::unexpected{*error};
        }
        whitenByScalars(rows, gain, deviations, whitener);
        if constexpr (K > 0)
        {
            posterior = consideredRoot(posterior, gain, considered);
            zeroConsideredRows(gain, considered);
        }
        Scalar const logDeterminant = Scalar(2) * deviations.array().log().sum();
        return Result{std::move(whitener), std::move(gain), logDeterminant, std::move(posterior)};
    }
    else
    {
        auto const array = SqrtUpdateArray<Space, MeasurementSpace, Scalar, (K > 0)>{prior.root(), linearization};
        if (array.isSingular())
        {
            return std::unexpected{GaussianError::NotPositiveDefinite};
        }
        Eigen::Index const m = linearization.jacobian.rows();
        auto gain = array.gainFactor();
        if constexpr (K > 0)
        {
            zeroConsideredRows(gain, considered);
        }
        InnovationMatrix whitener = InnovationMatrix::Identity(m, m);
        internal::solveInPlace(array.innovationFactor().template triangularView<Eigen::Lower>(), whitener);
        auto posterior = lowerTriangularRoot(array.posteriorRoot(prior.root(), gain));
        return Result{std::move(whitener), std::move(gain), array.logDeterminant(), std::move(posterior)};
    }
}

/** Moves the square-root form \a state forward by the affine step with transition \a transition,
 * process noise root \a noiseRoot (\f$ Q = G G^T \f$), and propagated mean \a mean:
 * \f$ S' = \mathrm{tri}([\,F S \;\; G\,]) \f$, the lower-triangular factor of
 * \f$ F P F^T + Q \f$ without forming it (\ref Kaminski1971 "Kaminski, Bryson, and Schmidt
 * (1971)", eq. (53)).
 */
template <typename Space, typename Scalar, typename Transition, typename NoiseRoot, typename Mean>
void
propagateRoot(
    SqrtGaussianParams<Space, Scalar> & state,
    Transition const & transition,
    NoiseRoot const & noiseRoot,
    Mean && mean
)
{
    using Form = SqrtGaussianParams<Space, Scalar>;
    constexpr int N = Form::DifferenceDimensionAtCompileTime;
    constexpr int NMax = Form::MaxDifferenceDimensionAtCompileTime;
    using Stacked = MatrixOf<Scalar, N, sizeSum<N, N>, NMax, sizeSum<NMax, NMax>>;
    Eigen::Index const n = state.differenceDimension();
    Stacked stacked(n, 2 * n);
    stacked.leftCols(n).noalias() = multiply(transition, asTriangular<Eigen::Lower>(state.root()));
    stacked.rightCols(n) = noiseRoot;
    state.setMean(std::forward<Mean>(mean));
    state.setRoot(lowerTriangularRoot(stacked));
}

/** Sets the square-root form \a state to a sigma-point propagation's result, \a deviations, a SigmaRoot, with
 * the process noise \a noise, whose root is \a noiseRoot, added: the mean, and the factor triangularized from
 * the weighted deviations beside the noise root (\ref VanDerMerwe2001 "van der Merwe and Wan (2001)"), or, under
 * a negative center weight, the factor of the covariance they form with the center's term subtracted. The factor's
 * rows are in the order \a order, a StateOrder or a SplitOrder.
 *
 * \returns nothing, or GaussianError::NotPositiveDefinite, with \a state unchanged, when that covariance is
 *          not positive definite
 */
template <
    typename Space,
    typename Scalar,
    typename Deviations,
    typename NoiseRoot,
    typename Noise,
    typename Order = StateOrder>
[[nodiscard]] std::expected<void, GaussianError>
applyRootDeviations(
    SqrtGaussianParams<Space, Scalar> & state,
    Deviations deviations,
    NoiseRoot const & noiseRoot,
    Noise const & noise,
    Order const & order = {}
)
{
    using Form = SqrtGaussianParams<Space, Scalar>;
    using MatrixType = typename Form::MatrixType;
    constexpr int N = Form::DifferenceDimensionAtCompileTime;
    constexpr int NMax = Form::MaxDifferenceDimensionAtCompileTime;
    Eigen::Index const n = state.differenceDimension();
    Eigen::Index const points = deviations.root.cols();
    if (!deviations.centerNegative)
    {
        using Stacked = MatrixOf<Scalar, N, sizeSum<Deviations::Points, N>, NMax, sizeSum<Deviations::MaxPoints, NMax>>;
        Stacked stacked(n, points + n);
        stacked.leftCols(points) = deviations.root;
        stacked.rightCols(n) = noiseRoot;
        order.orderRows(stacked);
        state.setMean(typename Form::VectorType{std::move(deviations.mean)});
        state.setRoot(lowerTriangularRoot(stacked));
        return {};
    }
    auto const spread = deviations.root.leftCols(points - 1);
    auto const center = deviations.root.col(points - 1);
    MatrixType cov = denseCovariance<MatrixType>(noise);
    cov.noalias() += multiply(spread, spread.transpose());
    cov.noalias() -= multiply(center, center.transpose());
    internal::symmetrize(cov);
    order.orderSymmetric(cov);
    auto const cholesky = CholeskyFactorization<MatrixType>{cov};
    if (!cholesky.isPositiveDefinite())
    {
        return std::unexpected{GaussianError::NotPositiveDefinite};
    }
    state.setMean(typename Form::VectorType{std::move(deviations.mean)});
    state.setRoot(cholesky.lower());
    return {};
}

/** Sets the square-root form \a state to the propagation whose moments are \a moments in their root form
 * (rootMoments()), with the noise's root \a noiseRoot: the mean, and the triangularized stack of the explained
 * factor, the unexplained factor, and \a noiseRoot, so that no covariance is formed (decisions.md
 * [second-order-methods], [divided-difference-methods]), its rows in the order \a order.
 */
template <typename Space, typename Scalar, typename Moments, typename NoiseRoot, typename Order = StateOrder>
void
applyRootMoments(
    SqrtGaussianParams<Space, Scalar> & state,
    Moments const & moments,
    NoiseRoot const & noiseRoot,
    Order const & order = {}
)
{
    using Form = SqrtGaussianParams<Space, Scalar>;
    constexpr int N = Form::DifferenceDimensionAtCompileTime;
    constexpr int NMax = Form::MaxDifferenceDimensionAtCompileTime;
    using Explained = decltype(moments.explained);
    using Unexplained = decltype(moments.unexplained);
    using Stacked = MatrixOf<
        Scalar,
        N,
        sizeSum<Explained::ColsAtCompileTime, Unexplained::ColsAtCompileTime, N>,
        NMax,
        sizeSum<Explained::MaxColsAtCompileTime, Unexplained::MaxColsAtCompileTime, NMax>>;
    Eigen::Index const n = state.differenceDimension();
    Eigen::Index const width = moments.explained.cols();
    Eigen::Index const pairs = moments.unexplained.cols();
    Stacked stacked(n, width + pairs + n);
    stacked.leftCols(width) = moments.explained;
    stacked.middleCols(width, pairs) = moments.unexplained;
    stacked.rightCols(n) = noiseRoot;
    order.orderRows(stacked);
    state.setMean(typename Form::VectorType{moments.mean});
    state.setRoot(lowerTriangularRoot(stacked));
}

/** Sets the square-root form \a state to the propagation of \a input, a RootInput, through \a f by \a method, which has
 * no reference and calls no Jacobian of its own, with the uncertain inputs \a inputs and the process noise \a noise,
 * whose root is \a noiseRoot, added: what propagateRootWithNoise() does by each method. \a input is over the state's
 * space, or over a part of it where \a f holds the rest, as a point of a Rao-Blackwellized state's does; it is a copy,
 * so \a state may be what it was made from. A method with no root form calls \a throughMoments. The root's rows are in
 * the order \a order: the StateOrder of a state, or a SplitOrder, in which \a state only carries the root to its
 * conditioning (SplitPropagation).
 *
 * \returns nothing, or the error of applyRootDeviations() or \a throughMoments, with \a state unchanged
 */
template <
    typename Method,
    typename F,
    typename Input,
    typename NoiseRoot,
    typename Noise,
    typename Space,
    typename Scalar,
    typename ThroughMoments,
    typename Order,
    typename... Inputs>
[[nodiscard]] std::expected<void, GaussianError>
stepRootThrough(
    Method const & method,
    F const & f,
    Input const & input,
    NoiseRoot const & noiseRoot,
    [[maybe_unused]] Noise const & noise,
    SqrtGaussianParams<Space, Scalar> & state,
    [[maybe_unused]] ThroughMoments const & throughMoments,
    [[maybe_unused]] Order const & order,
    Inputs const &... inputs
)
{
    using Form = SqrtGaussianParams<Space, Scalar>;
    using Problem = Transform<F const, Space, Input, Inputs...>;
    constexpr int N = Form::DifferenceDimensionAtCompileTime;
    constexpr int NMax = Form::MaxDifferenceDimensionAtCompileTime;
    auto const & space = state.space();
    Eigen::Index const n = state.differenceDimension();
    if constexpr (isLinearMethod<Method>)
    {
        auto const problem = Problem{f, space, input, inputs...};
        auto const linearized = linearizeAt(method, problem);
        using Stacked = MatrixOf<
            Scalar,
            N,
            sizeSum<Problem::InputDifferenceSize, N>,
            NMax,
            sizeSum<Problem::InputDifferenceMaxSize, NMax>>;
        Stacked stacked(n, problem.inputDifferenceSize() + n);
        problem.forEachUncertain([&]<std::size_t I>(auto const & inSpace) {
            Eigen::Index const d = inSpace.differenceDimension();
            Eigen::Index const offset = problem.differenceOffset(I);
            using In = std::remove_cvref_t<decltype(inSpace)>;
            auto const block = middleColsOf<In::DifferenceDimensionAtCompileTime>(linearized.jacobian, offset, d);
            if constexpr (I == 0)
            {
                stacked.middleCols(offset, d).noalias() = multiply(block, asTriangular<Eigen::Lower>(inSpace.root()));
            }
            else
            {
                using Cov = MatrixOf<
                    Scalar,
                    In::DifferenceDimensionAtCompileTime,
                    In::DifferenceDimensionAtCompileTime,
                    In::MaxDifferenceDimensionAtCompileTime,
                    In::MaxDifferenceDimensionAtCompileTime>;
                stacked.middleCols(offset, d).noalias() =
                    multiply(block, defaultRoot(symmetricFromLower<Cov>(covarianceLowerOf(inSpace))));
            }
        });
        stacked.rightCols(n) = noiseRoot;
        order.orderRows(stacked);
        state.setMean(typename Form::VectorType{linearized.mean});
        state.setRoot(lowerTriangularRoot(stacked));
        return {};
    }
    else if constexpr (factorsMoments<Method>)
    {
        auto const problem = Problem{f, space, input, inputs...};
        applyRootMoments(state, rootMoments(method, problem, problem.root()), noiseRoot, order);
        return {};
    }
    else if constexpr (isSigmaPointMethod<Method>)
    {
        auto const problem = Problem{f, space, input, inputs...};
        return applyRootDeviations(state, transformRoot(method, problem), noiseRoot, noise, order);
    }
    else
    {
        return throughMoments();
    }
}

/** Moves the square-root form \a state forward by \a dt through \a model by \a method with the
 * process noise \a noise added (decisions.md [gaussian-forms]): the body of both forms of propagateInPlace().
 *
 * A model that gives its Jacobian with no uncertain inputs, under Linearized, is propagated by
 * propagateRoot() with it [returned-jacobians]. Any other Linearized step is differentiated at the means and its
 * Jacobian's blocks times the inputs' roots are stacked with the noise root. SecondOrder stacks \f$ J L \f$ for the
 * joint root \f$ L \f$, a factor of its \f$ \Omega \f$ (secondOrderRoot()), and the noise root, and triangularizes
 * them, so no covariance is formed; a DividedDifference method stacks its \f$ S^{(1)} \f$ and \f$ S^{(2)} \f$
 * (dividedDifferenceRoot()) so, as the DD filters of \ref Norgaard2000 "Nørgaard, Poulsen, and Ravn (2000)" do. A
 * sigma-point method (Unscented, Cubature, SphericalSimplex, GaussHermite) spreads its points from the factor itself
 * (Transform::root()) and triangularizes their weighted deviations with the noise root (\ref VanDerMerwe2001 "van der
 * Merwe and Wan (2001)", Algorithm 3.1, eqs. (17) and (20)); a negative center weight, which only an Unscented with
 * \f$ \alpha < 1 \f$ and a small
 * \f$ \beta \f$ gives, has its term subtracted from the formed covariance, which is then
 * factorized and may fail, where their eq. (21) downdates the factor by it. Any other method propagates through
 * the covariance and factorizes the result, as does any step given a linearizedAbout() reference
 * first among \a inputs [linearization-reference].
 *
 * \returns nothing, or GaussianError::NotPositiveDefinite when a negative center weight leaves
 *          the propagated covariance indefinite
 */
template <
    typename Method,
    typename Space,
    typename Scalar,
    typename R,
    typename Noise,
    typename Reference = NoReference>
[[nodiscard]] std::expected<void, GaussianError>
propagateRootWithNoise(
    Method const & method,
    SqrtGaussianParams<Space, Scalar> & state,
    R const & resolved,
    Scalar dt,
    Noise const & noise,
    Reference const & about = {}
)
{
    using Form = SqrtGaussianParams<Space, Scalar>;
    using MatrixType = typename Form::MatrixType;
    auto const & space = state.space();
    // Through the covariance, factorized after: for a reference, and for a method with no root form.
    // Generic, so that only a branch that calls it instantiates the propagation through the moments.
    auto const throughMoments = [&]() -> std::expected<void, GaussianError> {
        auto covariance = state.covariance();
        auto const prior = GaussianParams<Space, Scalar>{space, state.mean(), std::move(*covariance)};
        GaussianParams<Space, Scalar> const propagated = propagateWithNoise(method, prior, resolved, dt, noise, about);
        state.setMean(propagated.mean());
        // The pivoted root is not triangular, so it is triangularized before the form keeps its lower triangle.
        state.setRoot(lowerTriangularRoot(defaultRoot(symmetricFromLower<MatrixType>(propagated.covarianceLower()))));
        return {};
    };
    if constexpr (isLinearizedAbout<Reference>)
    {
        return throughMoments();
    }
    else if constexpr (propagatesByJacobian<Method, R>)
    {
        auto step = stepWithJacobian(resolved, state.mean(), dt);
        MatrixType const noiseRoot = defaultRoot(denseCovariance<MatrixType>(noiseAt(noise, step.value)));
        propagateRoot(state, step.jacobian, noiseRoot, std::move(step.value));
        return {};
    }
    else if constexpr (isFramedNoise<Noise>)
    {
        // Noise turned at the step's mean, which the transform gives only after the factor is stacked.
        return throughMoments();
    }
    else
    {
        return std::apply(
            [&](auto const &... inputs) -> std::expected<void, GaussianError> {
                MatrixType const noiseRoot = defaultRoot(denseCovariance<MatrixType>(noise));
                static_assert(internal::stepTransformTakes<Method, std::remove_cvref_t<decltype(resolved)>>());
                auto const f = ProcessStep{resolved, dt};
                return stepRootThrough(
                    method,
                    f,
                    RootInput<Space, Scalar>{space, state.mean(), state.root()},
                    noiseRoot,
                    noise,
                    state,
                    throughMoments,
                    StateOrder{},
                    inputs...
                );
            },
            resolved.inputs()
        );
    }
}

/** propagate() of the square-root form \a state into itself, by \a method through \a model over
 * \a dt with the call's \a args (see propagateRootWithNoise()).
 */
template <typename Method, typename Space, typename Scalar, ProcessModel Model, typename... Args>
[[nodiscard]] std::expected<void, GaussianError>
propagateInPlace(
    Method const & method,
    SqrtGaussianParams<Space, Scalar> & state,
    Model const & model,
    Scalar dt,
    Args const &... args
)
{
    static_assert(
        !givesProcessNoise<Args...>,
        "processNoise() is the covariance form's (decisions.md [adaptive-noise]); filter in a Gaussian"
    );
    internal::assertPartitions(model, state.space());
    return withReference(
        [&](auto const & about, auto const &... inputs) {
            auto const call = modelWith(std::cref(model), inputs...);
            auto const resolved = resolveProcess(call, state.space());
            auto const noise = resolved.template noise<Scalar>(dt, state.mean());
            return propagateRootWithNoise(method, state, resolved, dt, noise, about);
        },
        args...
    );
}

/** The square-root form's fixed-step propagation reads the model's factor of the noise, which a
 * filter in that form keeps (decisions.md [fixed-step-models]).
 */
template <typename Space, typename Scalar>
inline constexpr StepCaches stepCachesRead<SqrtGaussianParams<Space, Scalar>> =
    propagationStepCaches | StepCaches::NoiseRoot;

/** propagate() of the square-root form \a state into itself over \a model's fixed step with
 * \a inputs: by the cached transition and the factor of the noise where the model caches them and
 * there are no inputs, and otherwise by the model's method over its step (see
 * propagateRootWithNoise()).
 */
template <
    typename Space,
    typename Scalar,
    typename Space_,
    typename Model_,
    typename Method_,
    typename Scalar_,
    StepCaches Caches_,
    typename... Args>
[[nodiscard]] std::expected<void, GaussianError>
propagateInPlace(
    SqrtGaussianParams<Space, Scalar> & state,
    FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_> const & model,
    Args const &... args
)
{
    static_assert(
        !givesProcessNoise<Args...>,
        "processNoise() is the covariance form's (decisions.md [adaptive-noise]); filter in a Gaussian"
    );
    using Model = FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>;
    static_assert(std::is_same_v<Space, Space_>, "the model must be over the state's space");
    static_assert(std::is_same_v<Scalar, Scalar_>, "the model's scalar must be the state's");
    internal::assertPartitions(model, state.space());
    if constexpr (Model::FixesTransition && sizeof...(Args) == 0)
    {
        static_assert(
            Model::CachesTransition && Model::HoldsNoiseRoot,
            "a square-root filter's fixed-step model keeps the factor of its noise: "
            "give the filter fixedStep(model, dt), or name its model with "
            "StepCaches::Noise | StepCaches::Transition | StepCaches::NoiseRoot"
        );
        if constexpr (Model::CachesTransition && Model::HoldsNoiseRoot)
        {
            auto next = model.propagate(state.space(), state.mean());
            auto const & noiseRoot = noiseRootAt(model.noiseRoot(), next);
            propagateRoot(state, model.transition(), noiseRoot, std::move(next));
        }
        return {};
    }
    else
    {
        return withReference(
            [&](auto const & about, auto const &... inputs) {
                auto const call = modelWith(std::cref(model.model()), inputs...);
                auto const resolved = resolveProcess(call, state.space());
                return propagateRootWithNoise(model.method(), state, resolved, model.timeStep(), model.noise(), about);
            },
            args...
        );
    }
}

/** \returns the prior an information form propagates through its moments \a gaussian (toGaussian()) by
 * \a Method: where \a Method is a sigma-point method that names no axes, a RootInput of the upper-triangular root
 * of \a gaussian's covariance, \f$ R^{-1} \f$, so that it spreads from the form's own axes (decisions.md
 * [sigma-point-axes]); and otherwise \a gaussian itself.
 */
template <typename Method, typename Space, typename Scalar>
[[nodiscard]] decltype(auto)
infoPropagationPrior(GaussianParams<Space, Scalar> const & gaussian)
{
    if constexpr (isSigmaPointMethod<Method> && !isSpread<Method>)
    {
        return RootInput<Space, Scalar, Eigen::Upper>{
            gaussian.space(),
            gaussian.mean(),
            triangularRootOfCovariance<Eigen::Upper>(gaussian.covarianceLower())
        };
    }
    else
    {
        return (gaussian);
    }
}

/** propagate() of the information form \a state into itself, through its moments (decisions.md
 * [gaussian-forms]): the covariance form's propagate() of toGaussian(), converted back, with the reference at
 * the propagated mean, and a sigma-point method's points spread from the form's own axes (infoPropagationPrior()).
 *
 * \returns nothing, or GaussianError::Singular while \a state has no information in some
 *          direction, since the moments are then undefined
 */
template <typename Method, typename Space, typename Scalar, typename Model, typename... Inputs>
[[nodiscard]] std::expected<void, GaussianError>
propagateInPlace(
    Method const & method,
    InfoGaussianParams<Space, Scalar> & state,
    Model const & model,
    Scalar dt,
    Inputs const &... inputs
)
{
    static_assert(
        !givesProcessNoise<Inputs...>,
        "processNoise() is the covariance form's (decisions.md [adaptive-noise]); filter in a Gaussian"
    );
    auto const gaussian = toGaussian(state);
    if (!gaussian)
    {
        return std::unexpected{gaussian.error()};
    }
    auto info = toInfo(Emrys::propagate(method, infoPropagationPrior<Method>(*gaussian), model, dt, inputs...));
    if (!info)
    {
        return std::unexpected{info.error()};
    }
    state = std::move(*info);
    return {};
}

/** propagate() of the information form \a state into itself over \a model's fixed step, through
 * its moments (see propagateInPlace(method, state, model, dt, inputs...)).
 */
template <
    typename Space,
    typename Scalar,
    typename Space_,
    typename Model_,
    typename Method_,
    typename Scalar_,
    StepCaches Caches_,
    typename... Inputs>
[[nodiscard]] std::expected<void, GaussianError>
propagateInPlace(
    InfoGaussianParams<Space, Scalar> & state,
    FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_> const & model,
    Inputs const &... inputs
)
{
    static_assert(
        !givesProcessNoise<Inputs...>,
        "processNoise() is the covariance form's (decisions.md [adaptive-noise]); filter in a Gaussian"
    );
    auto const gaussian = toGaussian(state);
    if (!gaussian)
    {
        return std::unexpected{gaussian.error()};
    }
    auto info = toInfo(Emrys::propagate(infoPropagationPrior<Method_>(*gaussian), model, inputs...));
    if (!info)
    {
        return std::unexpected{info.error()};
    }
    state = std::move(*info);
    return {};
}

/** Moves the square-root information form \a state forward by the affine step
 * \f$ x' = F x + w \f$ with \f$ w \sim \mathcal N(0, Q) \f$, \f$ Q = G G^T \f$, whose transition is
 * \a transition, noise root \a noiseRoot, and propagated reference \a propagated: the time update
 * of \ref Bierman1977 "Bierman (1977)". With \f$ w = \nu_w \f$ and
 * \f$ R F^{-1} (x' - G w) = r + \nu \f$ the data array over \f$ (w, x') \f$ is triangularized,
 * \f[ Q^T \begin{bmatrix} I & 0 & 0 \\ -R F^{-1} G & R F^{-1} & r \end{bmatrix}
 *     = \begin{bmatrix} R_{ww} & R_{wx} & r_w \\ 0 & R' & r' \end{bmatrix}, \f]
 * and the trailing block is the propagated array, the marginal over \f$ x' \f$ (see
 * SqrtInfoGaussianParams::marginal()); propagateRootInfoByInverse() forms it without the identity's rows. A prior
 * with no information propagates as any other, which is what the form is for; the step's Jacobian must be invertible
 * instead. Bierman whitens the noise by its own factor; here \f$ w \f$ is standard normal and \f$ G \f$ carries the
 * covariance, so a singular \f$ Q \f$ works too.
 *
 * \returns nothing, or GaussianError::Singular if \a transition is singular
 */
template <typename Space, typename Scalar, typename Transition, typename NoiseRoot>
[[nodiscard]] std::expected<void, GaussianError>
propagateRootInfo(
    SqrtInfoGaussianParams<Space, Scalar> & state,
    Transition const & transition,
    NoiseRoot const & noiseRoot,
    typename SqrtInfoGaussianParams<Space, Scalar>::VectorType propagated
)
{
    using MatrixType = typename SqrtInfoGaussianParams<Space, Scalar>::MatrixType;
    auto const lu = Eigen::FullPivLU<MatrixType>{transition};
    if (!lu.isInvertible())
    {
        return std::unexpected{GaussianError::Singular};
    }
    propagateRootInfoByInverse(state, inverseFrom<MatrixType>(lu), noiseRoot, std::move(propagated));
    return {};
}

/** The reflection of propagateRootInfoByInverse() that zeroes noise column \a k of Bierman's array below its
 * identity, given the array's bottom rows as \a noise, \f$ -R F^{-1} G \f$ as the earlier reflections left it, and
 * \a columns, \f$ [\,R F^{-1} \;\; r\,] \f$ as they left it.
 *
 * Row \a k of the identity is still \f$ e_k^T \f$, since each earlier reflection read and wrote only its own row of
 * the identity and the bottom rows, so the reflection acts on that row and the bottom rows alone: on
 * \f$ (1, w) \f$, with \f$ w \f$ noise column \a k, it is \f$ I - \tau u u^T \f$ with \f$ u = (1, v) \f$,
 * \f$ v = w / (1 + \ell) \f$, \f$ \tau = (1 + \ell) / \ell \f$, and \f$ \ell = \sqrt{1 + w^T w} \f$, as Eigen's
 * makeHouseholder() gives it. Every other column it touches is zero in row \a k, so its bottom rows \f$ c \f$ become
 * \f$ c - \tau v (v^T c) \f$; row \a k, which the marginal drops, is not formed. The noise columns before \a k are
 * zero and stay so, which lets every reflection take the whole of \a noise, at the one size of every column.
 */
template <typename NoiseColumns, typename StateColumns>
void
reflectTimeUpdateNoise(NoiseColumns & noise, StateColumns & columns, Eigen::Index k)
{
    using Scalar = typename NoiseColumns::Scalar;
    using Column = MatrixOf<Scalar, NoiseColumns::RowsAtCompileTime, 1, NoiseColumns::MaxRowsAtCompileTime, 1>;
    using NoiseWeights = MatrixOf<Scalar, 1, NoiseColumns::ColsAtCompileTime, 1, NoiseColumns::MaxColsAtCompileTime>;
    using StateWeights = MatrixOf<Scalar, 1, StateColumns::ColsAtCompileTime, 1, StateColumns::MaxColsAtCompileTime>;
    Scalar const tailNorm = noise.col(k).squaredNorm();
    // As Eigen's makeHouseholder(): no reflection where the column is zero, and a NaN reflected through.
    if (!(tailNorm == Scalar(0)))
    {
        Scalar const length = Eigen::numext::sqrt(Scalar(1) + tailNorm);
        auto const v = plainFrom<Column>(noise.col(k) / (Scalar(1) + length));
        auto const tauV = plainFrom<Column>(v * ((Scalar(1) + length) / length));
        auto const noiseWeights = plainFrom<NoiseWeights>(multiply(v.transpose(), noise));
        auto const stateWeights = plainFrom<StateWeights>(multiply(v.transpose(), columns));
        noise.noalias() -= multiply(tauV, noiseWeights);
        columns.noalias() -= multiply(tauV, stateWeights);
        noise.col(k).setZero();
    }
}

/** propagateRootInfo() with the transition's inverse \a inverse already in hand, as a
 * FixedStepModel keeps it, so that a fixed step inverts the transition once rather than on every
 * propagation.
 *
 * Bierman's array is \f$ 2n \f$ by \f$ 2n + 1 \f$, but its top rows are the identity beside zeros, and the marginal
 * over \f$ x' \f$ is its bottom right. So each noise column is zeroed below the identity by one reflection of its
 * own row of the identity and the bottom rows (reflectTimeUpdateNoise()), which leaves the identity's rows out of
 * the work, and the bottom rows' state columns are then triangularized, an \f$ n \f$ by \f$ n + 1 \f$ array in
 * place of the whole. The factor is the same, to rounding, and the reflections skip the identity's rows, which the
 * whole array's triangularization carries through each of its first \f$ n \f$ reflections; every reflection has the
 * same sizes, so they share one instantiation where the whole array's took one for each of its \f$ 2n \f$ columns.
 */
template <typename Space, typename Scalar, typename Inverse, typename NoiseRoot>
void
propagateRootInfoByInverse(
    SqrtInfoGaussianParams<Space, Scalar> & state,
    Inverse const & inverse,
    NoiseRoot const & noiseRoot,
    typename SqrtInfoGaussianParams<Space, Scalar>::VectorType propagated
)
{
    using Form = SqrtInfoGaussianParams<Space, Scalar>;
    using MatrixType = typename Form::MatrixType;
    constexpr int N = Form::DifferenceDimensionAtCompileTime;
    constexpr int NMax = Form::MaxDifferenceDimensionAtCompileTime;
    using StateColumns = MatrixOf<Scalar, N, sizeSum<N, 1>, NMax, sizeSum<NMax, 1>>;
    Eigen::Index const n = state.differenceDimension();

    MatrixType const scaled = multiply(asTriangular<Eigen::Upper>(state.infoRoot()), inverse);
    auto noise = plainFrom<MatrixType>(-multiply(scaled, noiseRoot));
    auto columns = internal::uninitialized<StateColumns>();
    columns.resize(n, n + 1);
    columns.leftCols(n) = scaled;
    columns.col(n) = state.whitenedOffset();
    for (Eigen::Index k = 0; k < n; ++k)
    {
        reflectTimeUpdateNoise(noise, columns, k);
    }
    triangularize(columns);
    state = Form{
        state.space(),
        std::move(propagated),
        MatrixType{columns.leftCols(n)},
        typename Form::DifferenceVectorType{columns.col(n)}
    };
}

/** Moves the square-root information form \a state forward by \a dt through \a model by
 * \a method with the process noise \a noise added (decisions.md [gaussian-forms]): the body of both forms of
 * propagateInPlace().
 *
 * Under Linearized the step is linearized at the mean, to which the reference moves, or at the
 * reference while the form has no information: a model with no uncertain inputs that gives its
 * Jacobian gives it there [returned-jacobians], and any other step is differentiated there, the uncertain inputs' terms
 * added to the noise; then propagateRootInfo(). With a linearizedAbout() reference first among \a inputs, the step
 * is linearized about it and carried to that chart (linearizeStepAbout(), [linearization-reference]), which a
 * form with no information takes too. Any other method propagates through the moments, which a form with no
 * information lacks.
 *
 * \returns nothing, GaussianError::Singular if the step's Jacobian is singular or a sigma-point
 *          method meets a prior with no information, or the GaussianError of the conversion back
 */
template <
    typename Method,
    typename Space,
    typename Scalar,
    typename R,
    typename Noise,
    typename Reference = NoReference>
[[nodiscard]] std::expected<void, GaussianError>
propagateRootInfoWithNoise(
    Method const & method,
    SqrtInfoGaussianParams<Space, Scalar> & state,
    R const & resolved,
    Scalar dt,
    Noise const & noise,
    Reference const & about = {}
)
{
    using Form = SqrtInfoGaussianParams<Space, Scalar>;
    using MatrixType = typename Form::MatrixType;
    using VectorType = typename Form::VectorType;
    auto const & space = state.space();
    Eigen::Index const n = state.differenceDimension();
    if constexpr (isLinearMethod<Method>)
    {
        auto const mean = state.mean();
        if (mean)
        {
            state.setReference(*mean);
        }
        else if (mean.error() != GaussianError::Singular)
        {
            return std::unexpected{mean.error()};
        }
        VectorType const & reference = state.reference();
        // The noise at the step's mean, where a part placed in the other frame than its group's is turned (noiseAt()).
        auto const noiseAtMean = [&](auto const & next) {
            return denseCovariance<MatrixType>(noiseAt(noise, next));
        };
        if constexpr (isLinearizedAbout<Reference>)
        {
            // The step linearized about the given reference, in the chart of the form's own.
            auto const linearization = linearizeStepAbout(method, resolved, space, dt, reference, about);
            MatrixType total = noiseAtMean(linearization.value);
            total += linearization.error();
            return propagateRootInfo(
                state,
                linearization.jacobian,
                defaultRoot(total),
                VectorType{linearization.value}
            );
        }
        else if constexpr (propagatesByJacobian<Method, R>)
        {
            auto step = stepWithJacobian(resolved, reference, dt);
            normalizeValues(space, step.value);
            return propagateRootInfo(state, step.jacobian, defaultRoot(noiseAtMean(step.value)), std::move(step.value));
        }
        else
        {
            return std::apply(
                [&](auto const &... inputs) -> std::expected<void, GaussianError> {
                    static_assert(internal::stepTransformTakes<Method, std::remove_cvref_t<decltype(resolved)>>());
                    auto const f = ProcessStep{resolved, dt};
                    using Point = PointInput<Space, Scalar>;
                    using Problem =
                        Transform<decltype(f) const, Space, Point, std::remove_cvref_t<decltype(inputs)>...>;
                    auto const point = Point{space, reference};
                    auto const problem = Problem{f, space, point, inputs...};
                    auto const linearized = linearizeAt(method, problem);
                    MatrixType const transition = linearized.jacobian.middleCols(problem.differenceOffset(0), n);
                    MatrixType total = noiseAtMean(linearized.mean);
                    problem.forEachUncertain([&]<std::size_t I>(auto const & inSpace) {
                        if constexpr (I != 0)
                        {
                            using In = std::remove_cvref_t<decltype(inSpace)>;
                            using Cov = MatrixOf<
                                Scalar,
                                In::DifferenceDimensionAtCompileTime,
                                In::DifferenceDimensionAtCompileTime,
                                In::MaxDifferenceDimensionAtCompileTime,
                                In::MaxDifferenceDimensionAtCompileTime>;
                            Eigen::Index const d = inSpace.differenceDimension();
                            auto const block = middleColsOf<In::DifferenceDimensionAtCompileTime>(
                                linearized.jacobian,
                                problem.differenceOffset(I),
                                d
                            );
                            total.noalias() += multiply(
                                multiply(block, symmetricFromLower<Cov>(covarianceLowerOf(inSpace))),
                                block.transpose()
                            );
                        }
                    });
                    return propagateRootInfo(state, transition, defaultRoot(total), VectorType{linearized.mean});
                },
                resolved.inputs()
            );
        }
    }
    else
    {
        auto const gaussian = toGaussian(state);
        if (!gaussian)
        {
            return std::unexpected{gaussian.error()};
        }
        auto result =
            toSqrtInfo(propagateWithNoise(method, infoPropagationPrior<Method>(*gaussian), resolved, dt, noise, about));
        if (!result)
        {
            return std::unexpected{result.error()};
        }
        state = std::move(*result);
        return {};
    }
}

/** propagate() of the square-root information form \a state into itself, by \a method through
 * \a model over \a dt with \a inputs (see propagateRootInfoWithNoise()).
 */
template <typename Method, typename Space, typename Scalar, ProcessModel Model, typename... Args>
[[nodiscard]] std::expected<void, GaussianError>
propagateInPlace(
    Method const & method,
    SqrtInfoGaussianParams<Space, Scalar> & state,
    Model const & model,
    Scalar dt,
    Args const &... args
)
{
    static_assert(
        !givesProcessNoise<Args...>,
        "processNoise() is the covariance form's (decisions.md [adaptive-noise]); filter in a Gaussian"
    );
    internal::assertPartitions(model, state.space());
    return withReference(
        [&](auto const & about, auto const &... inputs) {
            auto const call = modelWith(std::cref(model), inputs...);
            auto const resolved = resolveProcess(call, state.space());
            if constexpr (hasStateNoise<Model>)
            {
                // The noise of the step from the prior mean, which a root of the information solves for.
                auto const mean = state.mean();
                if (!mean)
                {
                    return std::expected<void, GaussianError>{std::unexpect, mean.error()};
                }
                return propagateRootInfoWithNoise(
                    method,
                    state,
                    resolved,
                    dt,
                    resolved.template noise<Scalar>(dt, *mean),
                    about
                );
            }
            else
            {
                return propagateRootInfoWithNoise(
                    method,
                    state,
                    resolved,
                    dt,
                    resolved.template noise<Scalar>(dt),
                    about
                );
            }
        },
        args...
    );
}

/** The square-root information form's fixed-step propagation reads the model's factor of the
 * noise and its inverse of the transition, which a filter in that form keeps (decisions.md
 * [fixed-step-models]).
 */
template <typename Space, typename Scalar>
inline constexpr StepCaches stepCachesRead<SqrtInfoGaussianParams<Space, Scalar>> =
    propagationStepCaches | StepCaches::NoiseRoot | StepCaches::TransitionInverse;

/** propagate() of the square-root information form \a state into itself over \a model's fixed
 * step with \a inputs: by the inverse of the cached transition and the factor of the noise where
 * the model caches them and there are no inputs, and otherwise by the model's method over its step
 * (see propagateRootInfoWithNoise()).
 */
template <
    typename Space,
    typename Scalar,
    typename Space_,
    typename Model_,
    typename Method_,
    typename Scalar_,
    StepCaches Caches_,
    typename... Args>
[[nodiscard]] std::expected<void, GaussianError>
propagateInPlace(
    SqrtInfoGaussianParams<Space, Scalar> & state,
    FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_> const & model,
    Args const &... args
)
{
    static_assert(
        !givesProcessNoise<Args...>,
        "processNoise() is the covariance form's (decisions.md [adaptive-noise]); filter in a Gaussian"
    );
    using Model = FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>;
    static_assert(std::is_same_v<Space, Space_>, "the model must be over the state's space");
    static_assert(std::is_same_v<Scalar, Scalar_>, "the model's scalar must be the state's");
    internal::assertPartitions(model, state.space());
    if constexpr (Model::FixesTransition && sizeof...(Args) == 0)
    {
        static_assert(
            Model::CachesTransition && Model::HoldsNoiseRoot && Model::HoldsTransitionInverse,
            "a square-root information filter's fixed-step model keeps the factor of its noise and the inverse of "
            "its transition: give the filter fixedStep(model, dt), or name its model with "
            "StepCaches::Noise | StepCaches::Transition | StepCaches::NoiseRoot | StepCaches::TransitionInverse"
        );
        if constexpr (Model::CachesTransition && Model::HoldsNoiseRoot && Model::HoldsTransitionInverse)
        {
            using VectorType = typename SqrtInfoGaussianParams<Space, Scalar>::VectorType;
            auto const mean = state.mean();
            if (mean)
            {
                state.setReference(*mean);
            }
            else if (mean.error() != GaussianError::Singular)
            {
                return std::unexpected{mean.error()};
            }
            VectorType propagated = model.propagate(state.space(), state.reference());
            normalizeValues(state.space(), propagated);
            // The fixed step keeps its transition's inverse and its noise's root [fixed-step-models].
            if (!model.transitionInverse())
            {
                return std::unexpected{GaussianError::Singular};
            }
            auto const & noiseRoot = noiseRootAt(model.noiseRoot(), propagated);
            propagateRootInfoByInverse(state, *(model.transitionInverse()), noiseRoot, std::move(propagated));
            return {};
        }
        else
        {
            return {};
        }
    }
    else
    {
        return withReference(
            [&](auto const & about, auto const &... inputs) {
                auto const call = modelWith(std::cref(model.model()), inputs...);
                auto const resolved = resolveProcess(call, state.space());
                return propagateRootInfoWithNoise(
                    model.method(),
                    state,
                    resolved,
                    model.timeStep(),
                    model.noise(),
                    about
                );
            },
            args...
        );
    }
}

/** Moves \a count square-root forms in \a space in place over \a dt through the resolved model \a resolved by
 * \a method with the process noise \a noise, as propagateRootWithNoise() moves each, in stages (decisions.md
 * [batched-functions]): under Linearized the function is called once per batch of the states' means
 * (evaluateEachForStep()), and each state takes its step from its own column (propagateRoot()); under a
 * sigma-point or divided-difference method each state spreads its points from its own factor, as a RootInput, the
 * function is called once per batch of every state's points (evaluatePointsForEach()), and each state takes its
 * deviations from its own outputs (finishRoot(), applyRootDeviations()), or a divided-difference method its factors
 * (finishRootMoments(), applyRootMoments()). \a stateAt(i) gives state \a i, and
 * \a forEachState(policy, f) calls <tt>f(i, state)</tt> for each under \a policy, where \a f returns a
 * \c std::expected that holds a state's error, with the state unchanged. Each state's result is the one
 * propagateRootWithNoise() gives it, to within rounding.
 */
template <
    typename P,
    typename Method,
    typename Space,
    typename R,
    typename Scalar,
    typename StateAt,
    typename ForEachState,
    typename Scratch,
    typename Noise>
void
propagateRootsStaged(
    P && policy,
    Method const & method,
    Space const & space,
    R const & resolved,
    Scalar dt,
    Eigen::Index count,
    StateAt const & stateAt,
    ForEachState const & forEachState,
    Scratch & scratch,
    Noise const & noise
)
{
    using Form = SqrtGaussianParams<Space, Scalar>;
    using MatrixType = typename Form::MatrixType;
    if constexpr (isFramedNoise<Noise>)
    {
        // Noise placed in the other frame than its group's is turned at each state's own mean, so each state steps
        // alone (propagateRootWithNoise()).
        forEachState(std::forward<P>(policy), [&](Eigen::Index, Form & state) -> std::expected<void, GaussianError> {
            return propagateRootWithNoise(method, state, resolved, dt, noise);
        });
        return;
    }
    MatrixType const noiseRoot = defaultRoot(denseCovariance<MatrixType>(noise));
    if constexpr (std::is_same_v<Method, methods::Linearized>)
    {
        auto const evaluations = evaluateEachForStep<Scalar>(
            policy,
            resolved,
            dt,
            count,
            [&](Eigen::Index i) -> auto const & {
                return stateAt(i).mean();
            },
            scratch
        );
        forEachState(std::forward<P>(policy), [&](Eigen::Index i, Form & state) -> std::expected<void, GaussianError> {
            auto const given = evaluations.given(i);
            auto step = resolved.stepFrom(state.mean(), given.value, given.jacobian);
            propagateRoot(state, step.jacobian, noiseRoot, std::move(step.value));
            return {};
        });
    }
    else
    {
        static_assert(internal::stepTransformTakes<Method, std::remove_cvref_t<decltype(resolved)>>());
        auto const f = ProcessStep{resolved, dt};
        auto const identityState = [](Eigen::Index, auto const & point) -> auto const & {
            return point;
        };
        using Input = RootInput<Space, Scalar>;
        std::apply(
            [&](auto const &... inputs) {
                using Problem = Transform<
                    std::remove_const_t<decltype(f)> const,
                    Space,
                    Input,
                    std::remove_cvref_t<decltype(inputs)>...>;
                auto const staged = evaluatePointsForEach<Scalar>(
                    policy,
                    method,
                    count,
                    [&](Eigen::Index i, auto const & use) {
                        auto const & state = stateAt(i);
                        auto const input = Input{space, state.mean(), state.root()};
                        use(Problem{SizedOutput{}, f, space, input, inputs...});
                    },
                    scratch,
                    ProcessColumns<R, Scalar, decltype(identityState)>{resolved, dt, identityState}
                );
                forEachState(
                    std::forward<P>(policy),
                    [&](Eigen::Index i, Form & state) -> std::expected<void, GaussianError> {
                        auto const given = staged.given(i);
                        auto const input = Input{space, state.mean(), state.root()};
                        auto const problem = Problem{SizedOutput{}, f, space, input, inputs...};
                        if constexpr (factorsMoments<Method>)
                        {
                            applyRootMoments(
                                state,
                                finishRootMoments(method, problem, given.root, given.outputs),
                                noiseRoot
                            );
                            return std::expected<void, GaussianError>{};
                        }
                        else
                        {
                            return applyRootDeviations(
                                state,
                                finishRoot(method, problem, given.root, given.outputs),
                                noiseRoot,
                                noise
                            );
                        }
                    }
                );
            },
            resolved.inputs()
        );
    }
}

/** propagateInPlace(method, state, model, dt, inputs...) of \a count square-root forms in \a space, staged where
 * stagesPropagation says so (propagateRootsStaged()): \a stateAt(i) gives state \a i, and \a forEachState,
 * \a policy, and \a scratch are as it takes them.
 */
template <
    typename P,
    typename Method,
    typename Space,
    typename Scalar,
    ProcessModel Model,
    typename StateAt,
    typename ForEachState,
    typename Scratch,
    typename... Inputs>
    requires stagesPropagation<Method, Space, Model, Inputs...>
void
propagateRootsEach(
    P && policy,
    Method const & method,
    Space const & space,
    Model const & model,
    Scalar dt,
    Eigen::Index count,
    StateAt const & stateAt,
    ForEachState const & forEachState,
    Scratch & scratch,
    Inputs const &... inputs
)
{
    static_assert(
        !givesProcessNoise<Inputs...>,
        "processNoise() is the covariance form's (decisions.md [adaptive-noise]); filter in a Gaussian"
    );
    assertPartitions(model, space);
    auto const call = modelWith(std::cref(model), inputs...);
    auto const resolved = resolveProcess(call, space);
    // Every state's step adds the same Q, computed once.
    auto const q = resolved.template noise<Scalar>(dt);
    propagateRootsStaged(
        std::forward<P>(policy),
        method,
        space,
        resolved,
        dt,
        count,
        stateAt,
        forEachState,
        scratch,
        q
    );
}

/** propagateInPlace(state, model, inputs...) of \a count square-root forms in \a space over the fixed step of
 * \a model, staged where stagesFixedStepPropagation says so (propagateRootsStaged()), with the model's cached
 * \f$ Q \f$: \a stateAt, \a forEachState, \a policy, and \a scratch as it takes them.
 */
template <
    typename P,
    typename Space,
    typename Space_,
    typename Model_,
    typename Method_,
    typename Scalar_,
    StepCaches Caches_,
    typename StateAt,
    typename ForEachState,
    typename Scratch,
    typename... Inputs>
    requires stagesFixedStepPropagation<Space, FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_>, Inputs...>
void
propagateRootsEach(
    P && policy,
    Space const & space,
    FixedStepModel<Space_, Model_, Method_, Scalar_, Caches_> const & model,
    Eigen::Index count,
    StateAt const & stateAt,
    ForEachState const & forEachState,
    Scratch & scratch,
    Inputs const &... inputs
)
{
    static_assert(
        !givesProcessNoise<Inputs...>,
        "processNoise() is the covariance form's (decisions.md [adaptive-noise]); filter in a Gaussian"
    );
    assertPartitions(model, space);
    auto const call = modelWith(std::cref(model.model()), inputs...);
    auto const resolved = resolveProcess(call, space);
    propagateRootsStaged(
        std::forward<P>(policy),
        model.method(),
        space,
        resolved,
        model.timeStep(),
        count,
        stateAt,
        forEachState,
        scratch,
        model.noise()
    );
}

/** The first stages of an Iterated update by \a measurement of \a count square-root forms in \a space, \a stateAt(i)
 * state \a i, where stagesIteratedUpdate says so (decisions.md [batched-functions], [iterated-update]): the
 * iterations run in lockstep, as iterateEachForUpdate() runs the covariance form's, each round evaluating the
 * function at the iterate of every state still iterating, at its point under Linearized (evaluateEachForUpdateBy())
 * or at the sigma points of the blocks read there under a sigma-point method (evaluatePointsForUpdateOf()), and
 * stepping each from its evaluation (RootIteration); a last round evaluates every state at its last iterate. Each
 * state's iteration is kept in \a scratch before the evaluations, under \a policy. \returns the staged iterates,
 * whose given(i) state \a i's updateInPlace() takes in place of a reference.
 */
template <typename Scalar, typename P, Measurement M, typename Space, typename StateAt, typename Scratch>
    requires stagesIteratedUpdate<Scalar, Space, M>
[[nodiscard]] auto
iterateRootsForUpdate(
    P && policy,
    M const & measurement,
    Space const & space,
    Eigen::Index count,
    StateAt const & stateAt,
    Scratch & scratch
)
{
    auto const resolved = resolveMeasurement<Scalar>(measurement, space);
    using R = std::remove_cvref_t<decltype(resolved)>;
    using Matrix = typename SqrtGaussianParams<Space, Scalar>::MatrixType;
    using Spread = TriangularRoot<Matrix, Eigen::Lower>;
    using Iteration = RootIteration<Scalar, Space, Spread, R>;
    using Difference = typename Iteration::Difference;
    using SpreadMatrix = typename Iteration::SpreadMatrix;
    using ReadMatrix = typename Iteration::ReadMatrix;
    constexpr bool Spreads = Iteration::Spreads;
    Eigen::Index const n = count > 0 ? stateAt(Eigen::Index{0}).differenceDimension() : Eigen::Index{0};
    Eigen::Index const k = resolved.reads().differenceIndices().size();
    // Each state's iteration: the iterations taken, whether a step within the tolerance stopped them, the error of a
    // step that failed, the step delta, and the root the points are spread by (StagedIterates); then the states of
    // a round.
    Eigen::Index const spreadAt = 3 + n;
    Eigen::Index const stride = spreadAt + (Spreads ? k * k : 0);
    Eigen::Index const roundAt = stride * count;
    Eigen::Index const kept = roundAt + count;
    scratch.resize(std::size_t(kept));
    auto const record = [&](Eigen::Index i) {
        return scratch.data() + stride * i;
    };
    auto const spreadOf = [&](Eigen::Index i) {
        return std::optional<Spread>{std::in_place, stateAt(i).root()};
    };
    auto const store = [&](Eigen::Index i, Iteration const & iterate) {
        Scalar * const r = record(i);
        r[0] = Scalar(iterate.iteration);
        r[1] = iterate.converged ? Scalar(1) : Scalar(0);
        Eigen::Map<Difference>{r + 3, n} = iterate.delta;
        if constexpr (Spreads)
        {
            Eigen::Map<ReadMatrix>{r + spreadAt, k, k} = iterate.spreadRoot;
        }
    };
    auto const load = [&](Eigen::Index i, std::optional<Spread> const & spread) {
        Scalar const * const r = record(i);
        auto iterate = Iteration{space, stateAt(i).mean(), spread, resolved};
        iterate.iteration = std::size_t(r[0]);
        iterate.converged = r[1] != Scalar(0);
        iterate.delta = Eigen::Map<Difference const>{r + 3, n};
        if constexpr (Spreads)
        {
            iterate.spreadRoot = Eigen::Map<ReadMatrix const>{r + spreadAt, k, k};
        }
        return iterate;
    };
    for (Eigen::Index i = 0; i < count; ++i)
    {
        record(i)[2] = Scalar(0);
        store(i, Iteration{space, stateAt(i).mean(), spreadOf(i), resolved});
    }

    // The function at the iterates of \a live states, state stateOf(j) the j-th, each as its update evaluates it
    // there (RootIteration::atIterate()).
    auto const evaluateAt = [&](Eigen::Index live, auto const & stateOf) {
        if constexpr (Spreads)
        {
            return evaluatePointsForUpdateOf<Scalar>(
                policy,
                measurement,
                space,
                live,
                [&](Eigen::Index j, auto const &, auto const & use) {
                    Eigen::Index const i = stateOf(j);
                    auto const spread = spreadOf(i);
                    use(load(i, spread).rootInput());
                },
                scratch,
                kept
            );
        }
        else
        {
            return evaluateEachForUpdateBy<Scalar>(
                policy,
                measurement,
                space,
                live,
                [&](Eigen::Index j, auto && column, auto const & at) {
                    Eigen::Index const i = stateOf(j);
                    auto const spread = spreadOf(i);
                    at.template gatherAtState<Scalar>(column, load(i, spread).point());
                },
                scratch,
                kept
            );
        }
    };

    // State i's step from \a evaluation, the function's at its iterate.
    auto const advance = [&](Eigen::Index i, auto const & evaluation) {
        auto const spread = spreadOf(i);
        auto iterate = load(i, spread);
        auto const failure = iterate.step(iterate.atIterate(evaluation));
        if (failure)
        {
            record(i)[2] = Scalar(1 + static_cast<int>(*failure));
            return;
        }
        store(i, iterate);
    };

    // A round evaluates and steps the states still iterating, until none is.
    std::size_t const maxIterations = resolved.method().maxIterations;
    auto const roundState = [&](Eigen::Index j) {
        return Eigen::Index(scratch.data()[roundAt + j]);
    };
    for (;;)
    {
        Eigen::Index live = 0;
        for (Eigen::Index i = 0; i < count; ++i)
        {
            Scalar const * const r = record(i);
            if (std::size_t(r[0]) + 1 < maxIterations && r[1] == Scalar(0) && r[2] == Scalar(0))
            {
                scratch.data()[roundAt + live++] = Scalar(i);
            }
        }
        if (live == 0)
        {
            break;
        }
        auto const evaluations = evaluateAt(live, roundState);
        forEachIndex(policy, live, [&](Eigen::Index j) {
            advance(roundState(j), evaluations.given(j));
        });
    }
    auto evaluations = evaluateAt(count, [](Eigen::Index i) {
        return i;
    });
    using Evaluations = decltype(evaluations);
    return StagedIterates<Scalar, Difference, SpreadMatrix, Evaluations>{
        std::move(evaluations),
        scratch.data(),
        stride,
        n,
        k
    };
}

/** The first stages of an update by \a measurement of \a count square-root forms in \a space, \a stateAt(i) state
 * \a i, where stagesAnyUpdate says so (decisions.md [batched-functions]): under Linearized the function's value and
 * Jacobian at each state's mean in one call per batch (evaluateEachForUpdate()), and under a sigma-point method its
 * values at every state's points, each spread from the rows of its factor at the blocks read as updateInPlace()
 * spreads them (readRoot(), evaluatePointsForUpdateOf()), and under an Iterated method in rounds at the iterates
 * (iterateRootsForUpdate()), into \a scratch under \a policy. \returns the staged evaluations, whose given(i) each
 * state's updateInPlace() takes in place of a reference.
 */
template <typename Scalar, typename P, Measurement M, typename Space, typename StateAt, typename Scratch>
    requires stagesAnyUpdate<Scalar, Space, M>
[[nodiscard]] auto
evaluateRootsForUpdate(
    P && policy,
    M const & measurement,
    Space const & space,
    Eigen::Index count,
    StateAt const & stateAt,
    Scratch & scratch
)
{
    if constexpr (stagesUpdate<Scalar, Space, M>)
    {
        return evaluateEachForUpdate<Scalar>(
            std::forward<P>(policy),
            measurement,
            space,
            count,
            [&](Eigen::Index i) -> auto const & {
                return stateAt(i).mean();
            },
            scratch
        );
    }
    else if constexpr (stagesPointsUpdate<Scalar, Space, M>)
    {
        return evaluatePointsForUpdateOf<Scalar>(
            std::forward<P>(policy),
            measurement,
            space,
            count,
            [&](Eigen::Index i, auto const & reads, auto const & use) {
                use(readRoot(reads, stateAt(i)));
            },
            scratch
        );
    }
    else
    {
        return iterateRootsForUpdate<Scalar>(std::forward<P>(policy), measurement, space, count, stateAt, scratch);
    }
}

}  // namespace internal

}  // namespace Emrys
