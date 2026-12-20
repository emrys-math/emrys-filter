// Variance and StandardDeviation ([zero-mean-gaussians]): each holds a scalar, a double for an integer, or a plain
// column vector of a vector expression of a matrix or an array, and internal::diagonalFrom() gives the diagonal that
// each form of the Gaussian holds: variances, standard deviations, precisions, or roots of the precision, a scalar
// repeated on every axis.
// Headers under test: Core/Variance.h.

#include <EmrysFilter/Core/Variance.h>

#include <gtest/gtest.h>

#include <tuple>
#include <type_traits>

#include <Eigen/Core>

using Emrys::StandardDeviation;
using Emrys::Variance;
using Emrys::internal::diagonalFrom;
using Emrys::internal::DiagonalOf;

namespace
{

template <DiagonalOf What, typename T>
Eigen::Vector3d
diagonalOf(T const & given)
{
    return diagonalFrom<What, double, 3, 3>(given, 3).diagonal();
}

}  // namespace

// A scalar is held as it is, an integer as a double, and a vector expression of a matrix or an array as a plain column
// vector of its scalar.
TEST(Variance, DeducesWhatItHolds)
{
    static_assert(std::is_same_v<decltype(Variance{0.5}), Variance<double>>);
    static_assert(std::is_same_v<decltype(Variance{0.5F}), Variance<float>>);
    static_assert(std::is_same_v<decltype(StandardDeviation{2}), StandardDeviation<double>>);
    static_assert(std::is_same_v<decltype(Variance{Eigen::Vector3d::Ones()}), Variance<Eigen::Vector3d>>);
    static_assert(std::is_same_v<decltype(Variance{Eigen::VectorXf{}}), Variance<Eigen::VectorXf>>);
    static_assert(
        std::is_same_v<decltype(StandardDeviation{Eigen::Array2d::Ones()}), StandardDeviation<Eigen::Vector2d>>
    );
    static_assert(Emrys::internal::holdsScalar<Variance<double>>);
    static_assert(!Emrys::internal::holdsScalar<StandardDeviation<Eigen::Vector2d>>);
    static_assert(std::is_same_v<Emrys::internal::VarianceScalar<Variance<Eigen::Vector2f>>, float>);
    static_assert(Emrys::internal::VarianceArgument<StandardDeviation<double> const &>);
    static_assert(!Emrys::internal::VarianceArgument<double>);
    static_assert(!std::is_convertible_v<double, Variance<double>>);

    auto const sigmas = Eigen::Vector3d{1.0, 2.0, 3.0};
    auto const squares = Variance{sigmas.array().square()};
    EXPECT_EQ(squares.value, (Eigen::Vector3d{1.0, 4.0, 9.0}));
    EXPECT_EQ(StandardDeviation{2}.value, 2.0);
}

// A variance is a covariance's entry and a standard deviation a root's; each gives the others by a square, a square
// root, or a reciprocal, and a scalar repeats on every axis.
TEST(Variance, GivesEachDiagonal)
{
    auto const variance = Variance{Eigen::Vector3d{4.0, 1.0, 0.25}};
    EXPECT_EQ(diagonalOf<DiagonalOf::variances>(variance), (Eigen::Vector3d{4.0, 1.0, 0.25}));
    EXPECT_EQ(diagonalOf<DiagonalOf::standardDeviations>(variance), (Eigen::Vector3d{2.0, 1.0, 0.5}));
    EXPECT_EQ(diagonalOf<DiagonalOf::precisions>(variance), (Eigen::Vector3d{0.25, 1.0, 4.0}));
    EXPECT_EQ(diagonalOf<DiagonalOf::precisionRoots>(variance), (Eigen::Vector3d{0.5, 1.0, 2.0}));

    auto const deviation = StandardDeviation{2.0};
    EXPECT_EQ(diagonalOf<DiagonalOf::variances>(deviation), Eigen::Vector3d::Constant(4.0));
    EXPECT_EQ(diagonalOf<DiagonalOf::standardDeviations>(deviation), Eigen::Vector3d::Constant(2.0));
    EXPECT_EQ(diagonalOf<DiagonalOf::precisions>(deviation), Eigen::Vector3d::Constant(0.25));
    EXPECT_EQ(diagonalOf<DiagonalOf::precisionRoots>(deviation), Eigen::Vector3d::Constant(0.5));

    auto const runTime = diagonalFrom<DiagonalOf::variances, float, Eigen::Dynamic, 4>(Variance{0.5}, 2);
    EXPECT_EQ(runTime.diagonal(), (Eigen::Vector2f{0.5F, 0.5F}));
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// A negative entry is no variance, a vector of another length than the axes no diagonal of them, and a zero variance no
// precision.
TEST(VarianceDeathTest, AssertsItsEntries)
{
    EXPECT_DEATH(std::ignore = Variance{-1.0}, "a variance is not negative");
    EXPECT_DEATH((std::ignore = StandardDeviation{Eigen::Vector2d{1.0, -1.0}}), "a standard deviation is not negative");
    EXPECT_DEATH(
        (diagonalOf<DiagonalOf::variances>(Variance{Eigen::Vector2d::Ones()})),
        "a Variance or a StandardDeviation of a vector has an entry per axis"
    );
    EXPECT_DEATH(
        diagonalOf<DiagonalOf::precisions>(Variance{0.0}),
        "an information form takes a positive variance or standard deviation"
    );
}
#endif
