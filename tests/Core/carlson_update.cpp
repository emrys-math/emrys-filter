// carlsonUpdate() from Core/CarlsonUpdate.h, the update of a lower-triangular root by one scalar measurement that
// updates::Carlson is built on (decisions.md [covariance-update-forms]): against the covariance update formed in plain
// Eigen, with sizes fixed and at run time; and the noiseless measurement, where the code departs from its source. Its
// rounding in float is tested through the filters, in Filters/sqrt_filter_carlson_rounding.cpp.

#include <EmrysFilter/Core/CarlsonUpdate.h>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include <limits>

namespace
{

using Vector5 = Eigen::Matrix<double, 5, 1>;
using Matrix5 = Eigen::Matrix<double, 5, 5>;

// A lower-triangular root with a positive diagonal, whose covariance has eigenvalues spread over three decades.
Matrix5
makeRoot()
{
    return Matrix5{
        {1.0, 0.0, 0.0, 0.0, 0.0},
        {-0.4, 2.0, 0.0, 0.0, 0.0},
        {0.2, -0.5, 0.05, 0.0, 0.0},
        {0.9, 0.1, -0.3, 4.0, 0.0},
        {-0.6, 0.8, 0.4, -0.2, 0.1}
    };
}

// Whether s is lower triangular, exactly, with no negative entry on its diagonal.
template <typename Matrix>
bool
isLowerRoot(Matrix const & s)
{
    Matrix const strictlyUpper = s.template triangularView<Eigen::StrictlyUpper>();
    return strictlyUpper.isZero(0.0) && (s.diagonal().array() >= 0.0).all();
}

}  // namespace

// One scalar update of the root is the conventional update P - P a a^T P / alpha of the covariance it stands for,
// formed in plain Eigen; the unweighted gain is P a and the returned alpha is a^T P a + r. A root of run-time size and
// the coefficients as a row of a Jacobian give the same.
TEST(CarlsonUpdate, IsTheKalmanUpdate)
{
    Matrix5 const p = makeRoot() * makeRoot().transpose();
    auto const a = Vector5{0.5, -1.0, 0.25, 2.0, 0.1};
    double const r = 0.3;

    Matrix5 root = makeRoot();
    auto gain = Eigen::Matrix<double, 5, 1>{};
    double const alpha = Emrys::carlsonUpdate(root, a, r, gain);

    Vector5 const pa = p * a;
    double const expectedAlpha = a.dot(pa) + r;
    Matrix5 const expected = p - pa * pa.transpose() / expectedAlpha;
    EXPECT_NEAR(alpha, expectedAlpha, 1e-12 * expectedAlpha);
    EXPECT_TRUE(gain.isApprox(pa, 1e-12));
    EXPECT_TRUE(isLowerRoot(root));
    Matrix5 const updated = root * root.transpose();
    EXPECT_TRUE(updated.isApprox(expected, 1e-11));

    Eigen::MatrixXd dynamicRoot = makeRoot();
    Eigen::MatrixXd const jacobian = a.transpose();
    auto dynamicGain = Eigen::VectorXd{5};
    double const dynamicAlpha = Emrys::carlsonUpdate(dynamicRoot, jacobian.row(0), r, dynamicGain);
    EXPECT_NEAR(dynamicAlpha, alpha, 1e-12 * alpha);
    EXPECT_TRUE(dynamicRoot.isApprox(root, 1e-12));
    EXPECT_TRUE(dynamicGain.isApprox(gain, 1e-12));
}

// The upper triangle of the root is neither read nor written.
TEST(CarlsonUpdate, ReadsTheLowerTriangleAlone)
{
    auto const a = Vector5{0.5, -1.0, 0.25, 2.0, 0.1};
    Matrix5 root = makeRoot();
    Matrix5 marked = makeRoot();
    marked.triangularView<Eigen::StrictlyUpper>().setConstant(std::numeric_limits<double>::quiet_NaN());
    auto gain = Eigen::Matrix<double, 5, 1>{};
    double const alpha = Emrys::carlsonUpdate(root, a, 0.3, gain);
    EXPECT_EQ(Emrys::carlsonUpdate(marked, a, 0.3, gain), alpha);
    Matrix5 const lower = marked.triangularView<Eigen::Lower>();
    EXPECT_EQ(lower, root);
    EXPECT_TRUE(marked.row(0).tail<4>().hasNaN());
}

// A measurement with no noise, which the source's r > 0 excludes, is taken at the limit: the updated covariance is
// P - P a a^T P / (a^T P a), singular along a. The rows measured are a dense one, the first coordinate, whose f is zero
// in every column but the first, and the last coordinate.
TEST(CarlsonUpdate, TakesANoiselessMeasurement)
{
    Matrix5 const p = makeRoot() * makeRoot().transpose();
    for (auto const & a :
         {Vector5{0.5, -1.0, 0.25, 2.0, 0.1}, Vector5{1.0, 0.0, 0.0, 0.0, 0.0}, Vector5{0.0, 0.0, 0.0, 0.0, 1.0}})
    {
        Matrix5 root = makeRoot();
        auto gain = Eigen::Matrix<double, 5, 1>{};
        double const alpha = Emrys::carlsonUpdate(root, a, 0.0, gain);
        Vector5 const pa = p * a;
        Matrix5 const expected = p - pa * pa.transpose() / a.dot(pa);
        EXPECT_NEAR(alpha, a.dot(pa), 1e-12 * alpha);
        EXPECT_TRUE(gain.isApprox(pa, 1e-12));
        EXPECT_TRUE(isLowerRoot(root));
        Matrix5 const updated = root * root.transpose();
        EXPECT_TRUE((updated - expected).isZero(1e-10));
        // The measured combination has no variance left.
        EXPECT_NEAR((root.transpose() * a).norm(), 0.0, 1e-10);
    }
}

// A noiseless measurement of a coordinate that has no variance gives an innovation with none: alpha is zero, the root
// is left as it was, and there is no gain.
TEST(CarlsonUpdate, LeavesTheRootWhenTheInnovationHasNoVariance)
{
    Eigen::Matrix3d const before{{0.0, 0.0, 0.0}, {0.0, 2.0, 0.0}, {0.0, 0.5, 1.0}};
    Eigen::Matrix3d root = before;
    auto gain = Eigen::Matrix<double, 3, 1>{};
    EXPECT_EQ(Emrys::carlsonUpdate(root, Eigen::Vector3d{1.0, 0.0, 0.0}, 0.0, gain), 0.0);
    EXPECT_EQ(root, before);
    EXPECT_TRUE(gain.isZero(0.0));
}

// A noise so small beside the prior that the ratio of the partial sums is below float's smallest number, which a square
// root of the quotient would take as zero: the posterior keeps the noise's standard deviation, 1e-18, to rounding.
TEST(CarlsonUpdate, DoesNotUnderflowOnAVeryPreciseMeasurement)
{
    auto root = Eigen::Matrix2f{{1e4F, 0.0F}, {0.0F, 1e4F}};
    auto gain = Eigen::Matrix<float, 2, 1>{};
    float const alpha = Emrys::carlsonUpdate(root, Eigen::Vector2f{0.0F, 1.0F}, 1e-36F, gain);
    EXPECT_FLOAT_EQ(alpha, 1e8F);
    EXPECT_NEAR(root(1, 1) / 1e-18F, 1.0F, 1e-5F);
    EXPECT_EQ(root(0, 0), 1e4F);
}
