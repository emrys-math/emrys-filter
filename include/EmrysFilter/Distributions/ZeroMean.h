#pragma once

/** \file
 * What the five forms of the %Gaussian share to be built zero-mean from one argument, or from a mean and a Variance or
 * a StandardDeviation, and what a Product shares with them to place one by on() or onEach() (decisions.md
 * [zero-mean-gaussians]): the identity of the space as the mean, a default space sized by the argument or the mean, the
 * covariance of entries an insert() adds, and the compile errors for a bare scalar, a bare vector, and a space with no
 * identity. Everything here is in `internal`. Read Gaussian.h next.
 */

#include <concepts>
#include <optional>
#include <type_traits>

#include <Eigen/Core>

#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/ScaledIdentity.h>
#include <EmrysFilter/Core/UdFactorization.h>
#include <EmrysFilter/Core/Variance.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/Subspace.h>

namespace Emrys::internal
{

/** Whether \a T, however qualified, is a vector at compile time of more than one entry, or of a number known only at
 * run time: a matrix of one entry is a covariance of one axis.
 */
template <typename T>
concept BareVector = MatrixExpression<T> && bool(std::remove_cvref_t<T>::IsVectorAtCompileTime)
                  && std::remove_cvref_t<T>::SizeAtCompileTime != 1;

/** Whether \a T, however qualified, is the spread of a zero-mean %Gaussian as a form's one-argument constructor takes
 * it beside the form's own matrix: a Variance or a StandardDeviation, or a bare floating-point scalar, which
 * checkZeroMeanArgument() refuses with a message.
 */
template <typename T>
concept ZeroMeanSpread = VarianceArgument<T> || std::floating_point<std::remove_cvref_t<T>>;

/** Whether \a T, however qualified, is a covariance that is diagonal by its type: a diagonal, or a scaled identity
 * given as a matrix expression. It is its own factor \f$ D \f$ in \f$ U D U^T \f$, with \f$ U = I \f$.
 */
template <typename T>
concept DiagonalCovariance = DiagonalExpression<T> || ScaledIdentityExpression<T>;

/** What UdGaussianParams takes after a mean: a Variance, a StandardDeviation, or a DiagonalCovariance. */
template <typename T>
concept DiagonalSpread = VarianceArgument<T> || DiagonalCovariance<T>;

/** \returns true, and refuses at compile time \a T as the only argument of a zero-mean %Gaussian: a bare scalar, which
 * reads as a variance or a standard deviation alike, and a bare vector, which reads as a mean or as variances alike
 */
template <typename T>
consteval bool
checkZeroMeanArgument()
{
    using X = std::remove_cvref_t<T>;
    static_assert(
        !std::is_arithmetic_v<X>,
        "a bare scalar is not taken as the spread of a zero-mean Gaussian, since it reads as a variance or a "
        "standard deviation alike: give Variance{s} or StandardDeviation{s}, s times the identity "
        "([zero-mean-gaussians])"
    );
    static_assert(
        !BareVector<X>,
        "a bare vector is not taken as the spread of a zero-mean Gaussian, since it reads as a mean or as variances "
        "alike: give Variance{v} or StandardDeviation{v}, one entry per axis, or the covariance v.asDiagonal() "
        "([zero-mean-gaussians])"
    );
    return true;
}

/** \returns the mean of a zero-mean %Gaussian over \a space, in \a Scalar: the identity of the group, zero in Linear
 * and (0, 0, 0, 1) in UnitQuaternion. A space that is no group has no identity, which is refused at compile time.
 */
template <typename Scalar, typename S>
[[nodiscard]] ValueVector<S, Scalar>
zeroMeanIn(S const & space)
{
    if constexpr (LieGroup<S>)
    {
        return identity<Scalar>(space);
    }
    else
    {
        static_assert(
            LieGroup<S>,
            "a zero-mean Gaussian has the identity of its space as its mean, and a space that is no group has none: "
            "give the mean with the covariance, as GaussianParams{mean, cov} takes them ([zero-mean-gaussians])"
        );
        return uninitialized<ValueVector<S, Scalar>>();
    }
}

/** \returns the number of value coordinates of an instance of \a S with \a n difference coordinates: \a n where the
 * two are the same, and otherwise the repetitions or entries the differences count, times their values' size. \a S
 * has at most one resizable block, which a space sized by an argument alone must.
 */
template <typename S>
[[nodiscard]] Eigen::Index
valueDimensionForDifferences(Eigen::Index n)
{
    using Differences = DifferenceSpace<S>;
    if constexpr (S::ValueDimensionStep == 0)
    {
        return S::FixedValueDimension;
    }
    else
    {
        Eigen::Index const extra = n - Differences::FixedValueDimension;
        EMRYS_FILTER_ASSERT(
            extra >= 0 && extra % Differences::ValueDimensionStep == 0
            && "the matrix has a row per difference coordinate of the space"
        );
        return S::FixedValueDimension + extra / Differences::ValueDimensionStep * S::ValueDimensionStep;
    }
}

/** Whether \a T is a UdFactors. */
template <typename T>
inline constexpr bool isUdFactors = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Matrix>
inline constexpr bool isUdFactors<UdFactors<Matrix>>{true};

/// \endcond

/** \returns \a space with its one resizable block sized by \a given, the only argument of a zero-mean %Gaussian: by
 * a matrix's rows over the differences, a UdFactors' diagonal, or the entries of a Variance or a StandardDeviation of
 * a vector. One of a scalar sizes nothing, and a space with several resizable blocks is not resized; either must
 * already have the size, which the form checks. Refuses at compile time a bare scalar or vector
 * (checkZeroMeanArgument()).
 */
template <typename S, typename T>
[[nodiscard]] S
fittedSpace(S space, T const & given)
{
    static_assert(checkZeroMeanArgument<T>());
    constexpr bool Sized = [] {
        if constexpr (VarianceArgument<T>)
        {
            return !holdsScalar<T>;
        }
        else
        {
            return !std::is_arithmetic_v<T> && !BareVector<T>;
        }
    }();
    if constexpr (SizedByLength<S> && S::ValueDimensionStep != 0)
    {
        if constexpr (Sized)
        {
            Eigen::Index const n = [&] {
                if constexpr (VarianceArgument<T>)
                {
                    return Eigen::Index(given.value.size());
                }
                else if constexpr (isUdFactors<std::remove_cvref_t<T>>)
                {
                    return Eigen::Index(given.diagonal.size());
                }
                else
                {
                    return Eigen::Index(given.rows());
                }
            }();
            fitValueDimension(space, valueDimensionForDifferences<S>(n));
        }
    }
    return space;
}

/** \returns \a space sized by \a mean, which a form's constructor takes with a Variance or a StandardDeviation: a
 * space with one resizable block is resized to the mean's coordinates, and any other must already have them, which is
 * asserted (fitValueDimension())
 */
template <typename S, typename Mean>
[[nodiscard]] S
spaceFittedToMean(S space, Mean const & mean)
{
    fitValueDimension(space, Eigen::Index(mean.size()));
    return space;
}

/** Whether \a T, however qualified, is the covariance of entries inserted with their mean, as insert() takes it: a
 * covariance, dense or diagonal, or a Variance or a StandardDeviation.
 */
template <typename T>
concept InsertedCovariance = CovarianceExpression<T> || VarianceArgument<T>;

// Here rather than in GridGaussian.h, where Doxygen 1.18 misreads the class GridGaussian after a concept defined
// in the file.
/** Whether \a T, however qualified, is the covariance every cell of a PointGrid has about its center, \a Matrix over
 * the block's differences, as a grid with SharedCovariance takes it: a \c std::optional of \a Matrix, none if empty, or
 * \c std::nullopt; a covariance, dense or diagonal; or a Variance or a StandardDeviation, of a scalar for every axis of
 * the block or a vector of one entry per axis (decisions.md [zero-mean-gaussians]).
 */
template <typename T, typename Matrix>
concept CellCovarianceArgument =
    std::same_as<std::remove_cvref_t<T>, std::optional<Matrix>> || std::same_as<std::remove_cvref_t<T>, std::nullopt_t>
    || CovarianceExpression<T> || VarianceArgument<T>;

/** \returns \a cov, the InsertedCovariance of entries of \a rows value coordinates inserted into the block named by
 * \a Path of a space of type \a S, as a dense matrix of \a Scalar with at most \a MaxRows rows: a dense matrix itself,
 * a diagonal's dense matrix, and a Variance's or a StandardDeviation's dense diagonal of its variances, over the
 * entries' difference coordinates
 */
template <typename Path, typename S, typename Scalar, int MaxRows, InsertedCovariance T>
[[nodiscard]] decltype(auto)
denseInsertedCovariance(T const & cov, [[maybe_unused]] Eigen::Index rows)
{
    if constexpr (VarianceArgument<T>)
    {
        return diagonalFrom<DiagonalOf::variances, Scalar, Eigen::Dynamic, MaxRows>(
                   cov,
                   insertedDifferenceCount<Path, S>(rows)
        )
            .toDenseMatrix();
    }
    else if constexpr (DiagonalExpression<T>)
    {
        return cov.toDenseMatrix();
    }
    else
    {
        return (cov);
    }
}

/** \returns a default instance of \a S sized by \a given (fittedSpace()). A Variance or a StandardDeviation of a
 * scalar sizes nothing, so it takes a space of fixed size, and is refused at compile time on any other.
 */
template <typename S, typename T>
[[nodiscard]] S
spaceFittedTo(T const & given)
{
    if constexpr (VarianceArgument<T>)
    {
        static_assert(
            !holdsScalar<T> || S::ValueDimensionStep == 0,
            "a Variance or a StandardDeviation of a scalar sizes no space, so a space sized at run time is given "
            "with it: GaussianParams{space, Variance{s}} ([zero-mean-gaussians])"
        );
    }
    return fittedSpace(S{}, given);
}

/** \returns \a given, the only argument of a zero-mean %Gaussian, as the covariance GaussianParams holds over \a n
 * difference coordinates: a covariance forwarded as it is, and a Variance or a StandardDeviation as the diagonal of
 * its variances
 */
template <typename Scalar, int Size, int MaxSize, typename T>
[[nodiscard]] decltype(auto)
zeroMeanCovariance(T && given, [[maybe_unused]] Eigen::Index n)
{
    static_assert(checkZeroMeanArgument<T>());
    if constexpr (VarianceArgument<T>)
    {
        return diagonalFrom<DiagonalOf::variances, Scalar, Size, MaxSize>(given, n);
    }
    else
    {
        return std::forward<T>(given);
    }
}

/** \returns \a given, the only argument of a zero-mean %Gaussian, as the \a Matrix a form holds over \a n difference
 * coordinates: the form's own matrix forwarded as it is, and a Variance or a StandardDeviation as the dense matrix of
 * its diagonal \a What
 */
template <DiagonalOf What, typename Matrix, typename T>
[[nodiscard]] decltype(auto)
zeroMeanMatrix(T && given, [[maybe_unused]] Eigen::Index n)
{
    static_assert(checkZeroMeanArgument<T>());
    if constexpr (VarianceArgument<T>)
    {
        return Matrix(
            diagonalFrom<What, typename Matrix::Scalar, Matrix::RowsAtCompileTime, Matrix::MaxRowsAtCompileTime>(
                given,
                n
            )
        );
    }
    else
    {
        return std::forward<T>(given);
    }
}

}  // namespace Emrys::internal
