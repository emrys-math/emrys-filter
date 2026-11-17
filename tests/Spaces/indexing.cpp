// The symmetric blocks of Spaces/Indexing.h, which a covariance stored by its lower triangle is read
// through: symmetricFromLower(), lowerSymmetricBlock(), lowerSymmetricSelection(), and
// lowerSymmetricCross() each promise to read only the lower triangle, whatever order the indices
// are in, which a strict upper triangle of NaN would show. Expected values are the blocks of the
// full symmetric matrix, taken with Eigen's own indexing.

#include <EmrysFilter/Spaces/Indexing.h>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

namespace
{

// A symmetric 4×4 with distinct entries, and the same with NaN above the diagonal.
Eigen::Matrix4d
full()
{
    return Eigen::Matrix4d{{4.0, 1.0, 2.0, 3.0}, {1.0, 5.0, 6.0, 7.0}, {2.0, 6.0, 8.0, 9.0}, {3.0, 7.0, 9.0, 10.0}};
}

Eigen::Matrix4d
lowerOnly()
{
    Eigen::Matrix4d m = full();
    m.triangularView<Eigen::StrictlyUpper>().setConstant(std::numeric_limits<double>::quiet_NaN());
    return m;
}

}  // namespace

// From a plain matrix and from an expression, symmetricFromLower() is the full matrix.
TEST(Indexing, SymmetricFromLowerReadsOnlyTheLowerTriangle)
{
    Eigen::Matrix4d const lower = lowerOnly();
    EXPECT_EQ(Emrys::internal::symmetricFromLower<Eigen::Matrix4d>(lower), full());
    EXPECT_EQ(Emrys::internal::symmetricFromLower<Eigen::MatrixXd>(2.0 * lower), Eigen::MatrixXd{2.0 * full()});
}

// A block at rows and columns in any order, above the diagonal and below it, a selection on both
// axes, a single entry, and a cross block are the full matrix's.
TEST(Indexing, SymmetricBlocksReadOnlyTheLowerTriangle)
{
    using Emrys::internal::IndexVector;
    Eigen::Matrix4d const lower = lowerOnly();
    Eigen::Matrix4d const symmetric = full();
    auto const rows = IndexVector<Eigen::Dynamic, Eigen::Dynamic>{{3, 0}};
    auto const cols = IndexVector<Eigen::Dynamic, Eigen::Dynamic>{{1, 2, 3}};
    Eigen::MatrixXd const block = Emrys::internal::lowerSymmetricBlock(lower, rows, cols);
    EXPECT_EQ(block, Eigen::MatrixXd{symmetric(rows, cols)});

    auto const indices = std::vector<Eigen::Index>{3, 1};
    Eigen::MatrixXd const selection =
        Emrys::internal::lowerSymmetricSelection<Eigen::Dynamic, Eigen::Dynamic>(lower, indices);
    EXPECT_EQ(selection, Eigen::MatrixXd{symmetric(indices, indices)});
    EXPECT_EQ((Emrys::internal::lowerSymmetricSelection<Eigen::Dynamic, Eigen::Dynamic>(lower, Eigen::Index{2})), 8.0);

    Eigen::MatrixXd const cross = Emrys::internal::lowerSymmetricCross<Eigen::Dynamic, Eigen::Dynamic>(
        lower,
        std::vector<Eigen::Index>{0, 2},
        std::vector<Eigen::Index>{3, 1}
    );
    EXPECT_EQ(cross, (Eigen::MatrixXd{{3.0, 1.0}, {9.0, 6.0}}));
    EXPECT_EQ(
        (Emrys::internal::lowerSymmetricCross<Eigen::Dynamic, Eigen::Dynamic>(lower, Eigen::Index{1}, Eigen::Index{3})),
        7.0
    );
}
