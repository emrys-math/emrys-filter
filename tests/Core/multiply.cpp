// The products of Core/Multiply.h: where isLargeFixedShape() puts the boundary at
// largeProductSize, which kind of expression multiply() and asTriangular() return on each side of
// their compile-time choice, and that each agrees with Eigen's own product. The filters' use of
// them at a fixed size past the boundary is in tests/Filters/large_fixed.cpp.

#include <EmrysFilter/Core/Multiply.h>

#include <gtest/gtest.h>

#include <type_traits>

#include <Eigen/Core>

namespace
{

using Emrys::internal::isLargeFixedShape;
using Emrys::internal::largeProductSize;

// Eigen's threshold, and the shapes on either side of it: an inner dimension of seven is small and
// of eight large, and two outer dimensions of eight are large while one is not.
static_assert(largeProductSize == 8);
static_assert(!isLargeFixedShape(3, 7, 3));
static_assert(isLargeFixedShape(3, 8, 3));
static_assert(!isLargeFixedShape(7, 3, 8));
static_assert(!isLargeFixedShape(8, 3, 7));
static_assert(isLargeFixedShape(8, 3, 8));
static_assert(!isLargeFixedShape(8, 1, 8));
static_assert(!isLargeFixedShape(1, 8, 1));
static_assert(!isLargeFixedShape(Eigen::Dynamic, 8, 3));

template <int Rows, int Cols>
using Matrix = Eigen::Matrix<double, Rows, Cols>;

// Whether multiply() of two dense operands returns Eigen's lazy product, its fixed-size kernel.
template <typename Lhs, typename Rhs>
constexpr bool isLazy = std::is_same_v<
    decltype(Emrys::internal::multiply(std::declval<Lhs const &>(), std::declval<Rhs const &>())),
    Eigen::Product<Lhs, Rhs, Eigen::LazyProduct>>;

static_assert(!isLazy<Matrix<3, 7>, Matrix<7, 3>>);
static_assert(isLazy<Matrix<3, 8>, Matrix<8, 3>>);
static_assert(!isLazy<Eigen::MatrixXd, Eigen::MatrixXd>);

}  // namespace

// Below and at the boundary, and at run-time sizes, multiply() is Eigen's product to rounding.
TEST(Multiply, AgreesWithEigensProduct)
{
    Matrix<3, 7> const a7 = Matrix<3, 7>::Random();
    Matrix<7, 3> const b7 = Matrix<7, 3>::Random();
    EXPECT_TRUE((Matrix<3, 3>{Emrys::internal::multiply(a7, b7)}).isApprox(Matrix<3, 3>{a7 * b7}, 1e-15));
    Matrix<3, 8> const a8 = Matrix<3, 8>::Random();
    Matrix<8, 3> const b8 = Matrix<8, 3>::Random();
    EXPECT_TRUE((Matrix<3, 3>{Emrys::internal::multiply(a8, b8)}).isApprox(Matrix<3, 3>{a8 * b8}, 1e-15));
    Eigen::MatrixXd const a = Eigen::MatrixXd::Random(4, 9);
    Eigen::MatrixXd const b = Eigen::MatrixXd::Random(9, 2);
    EXPECT_TRUE(Eigen::MatrixXd{Emrys::internal::multiply(a, b)}.isApprox(a * b, 1e-15));
}

// asTriangular() of a fixed size is a dense copy with the other triangle zeroed, which multiply()
// then takes by its fixed-size kernel past the boundary; of a dynamic size it is the triangular
// view, which multiply() leaves to Eigen's product with a view.
TEST(Multiply, AsTriangularIsDenseAtAFixedSizeAndAViewOtherwise)
{
    using Large = Matrix<9, 9>;
    Large const full = Large::Random();
    auto const lower = Emrys::internal::asTriangular<Eigen::Lower>(full);
    auto const upper = Emrys::internal::asTriangular<Eigen::Upper>(full);
    static_assert(std::is_same_v<std::remove_const_t<decltype(lower)>, Large>);
    static_assert(std::is_same_v<std::remove_const_t<decltype(upper)>, Large>);
    EXPECT_EQ(lower, Large{full.triangularView<Eigen::Lower>()});
    EXPECT_EQ(upper, Large{full.triangularView<Eigen::Upper>()});
    EXPECT_TRUE(lower.triangularView<Eigen::StrictlyUpper>().toDenseMatrix().isZero(0.0));
    EXPECT_TRUE(upper.triangularView<Eigen::StrictlyLower>().toDenseMatrix().isZero(0.0));

    Matrix<9, 2> const rhs = Matrix<9, 2>::Random();
    static_assert(isLazy<Large, Matrix<9, 2>>);
    Matrix<9, 2> const product = Emrys::internal::multiply(lower, rhs);
    EXPECT_TRUE(product.isApprox(Matrix<9, 2>{full.triangularView<Eigen::Lower>() * rhs}, 1e-14));

    Eigen::MatrixXd const dynamic = full;
    auto const view = Emrys::internal::asTriangular<Eigen::Lower>(dynamic);
    static_assert(
        std::is_same_v<std::remove_const_t<decltype(view)>, Eigen::TriangularView<Eigen::MatrixXd const, Eigen::Lower>>
    );
    Eigen::MatrixXd const dynamicRhs = rhs;
    Eigen::MatrixXd const viewProduct = Emrys::internal::multiply(view, dynamicRhs);
    EXPECT_TRUE(viewProduct.isApprox(Eigen::MatrixXd{product}, 1e-14));

    // A triangular view of a fixed size, not a MatrixBase, takes Eigen's product at any size.
    auto const fixedView = full.triangularView<Eigen::Lower>();
    Matrix<9, 2> const fixedViewProduct = Emrys::internal::multiply(fixedView, rhs);
    EXPECT_TRUE(fixedViewProduct.isApprox(product, 1e-14));
}
