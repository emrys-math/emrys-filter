// Inserting into and erasing from a resizable block of every form of the Gaussian, in the parameters each stores
// (#109): the square-root form's root, the U-D form's factors, the information form's precision, and the
// square-root information form's data array. Each form's insert() of entries that are an affine function of the
// state, insert() of independent entries, by a covariance, a diagonal, or a StandardDeviation ([zero-mean-gaussians]),
// and erase() is compared with GaussianParams's, which forms the covariance
// and cross-covariance directly, before, between, and after the existing elements; erasing what was inserted
// restores the state; a noiseless insertion is singular in the root forms and has no precision in the information
// forms; and an information form erases a block with no information by its pseudo-inverse. Headers under test:
// Distributions/SqrtGaussian.h, Distributions/UdGaussian.h, Distributions/InfoGaussian.h,
// Distributions/SqrtInfoGaussian.h, Distributions/Gaussian.h. Decisions: [gaussian-forms],
// [several-resizable-blocks].

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>

#include <gtest/gtest.h>

#include <cmath>
#include <type_traits>

using Emrys::Composite;
using Emrys::GaussianError;
using Emrys::GaussianParams;
using Emrys::InfoGaussianParams;
using Emrys::Linear;
using Emrys::RadiansPi;
using Emrys::Repeated;
using Emrys::SqrtGaussianParams;
using Emrys::SqrtInfoGaussianParams;
using Emrys::UdGaussianParams;

namespace
{

// A pose and a variable number of landmarks, each a position and an orientation, which wraps.
struct Pose : Linear<3>
{};

struct Orientation : RadiansPi<>
{};

struct Landmark : Composite<Linear<2>, Orientation>
{};

struct Landmarks : Repeated<Landmark>
{
    using Repeated::Repeated;
};

using Map = Composite<Pose, Landmarks>;

Map
makeMap(Eigen::Index landmarks)
{
    return Map{Pose{}, Landmarks{Landmark{}, landmarks}};
}

// A state of two landmarks whose every pair of coordinates is correlated, so a misplaced block shows.
GaussianParams<Map>
prior()
{
    Eigen::MatrixXd a = Eigen::MatrixXd::Identity(9, 9);
    for (int i = 0; i < 9; ++i)
    {
        for (int j = 0; j < 9; ++j)
        {
            a(i, j) += 0.2 * std::sin(1.0 + 3.0 * i + 7.0 * j);
        }
    }
    Eigen::VectorXd const mean = Eigen::VectorXd::LinSpaced(9, 0.0, 0.8);
    return GaussianParams<Map>{makeMap(2), mean, Eigen::MatrixXd{a * a.transpose()}};
}

// The new landmark's mean, whose orientation needs wrapping, its Jacobian in every existing coordinate, and the
// covariance of its own noise.
Eigen::Vector3d
landmarkMean()
{
    return {5.0, -5.0, 4.0};
}

Eigen::MatrixXd
landmarkJacobian()
{
    Eigen::MatrixXd h(3, 9);
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 9; ++j)
        {
            h(i, j) = 0.5 * std::cos(2.0 + 5.0 * i + 3.0 * j);
        }
    }
    return h;
}

Eigen::Matrix3d
landmarkNoise()
{
    return Eigen::Matrix3d{{0.5, 0.1, 0.0}, {0.1, 0.4, 0.05}, {0.0, 0.05, 0.2}};
}

template <typename Form>
Form
convert(GaussianParams<Map> const & g)
{
    if constexpr (std::is_same_v<Form, SqrtGaussianParams<Map>>)
    {
        return *Emrys::toSqrt(g);
    }
    else if constexpr (std::is_same_v<Form, UdGaussianParams<Map>>)
    {
        return *Emrys::toUd(g);
    }
    else if constexpr (std::is_same_v<Form, InfoGaussianParams<Map>>)
    {
        return *Emrys::toInfo(g);
    }
    else
    {
        return *Emrys::toSqrtInfo(g);
    }
}

// The form, as a GaussianParams, has the expected mean, by the space's minus(), which takes a wrapped orientation's
// short way, and the expected covariance, to tol.
template <typename Form>
void
expectAgrees(GaussianParams<Map> const & expected, Form const & form, double tol)
{
    auto const actual = Emrys::toGaussian(form);
    ASSERT_TRUE(actual.has_value());
    ASSERT_EQ(actual->valueDimension(), expected.valueDimension());
    ASSERT_EQ(actual->space().template block<1>().count(), expected.space().template block<1>().count());
    EXPECT_LT(Emrys::minus(expected.space(), actual->mean(), expected.mean()).norm(), tol);
    Eigen::MatrixXd const actualCov = actual->covarianceLower().template selfadjointView<Eigen::Lower>();
    Eigen::MatrixXd const expectedCov = expected.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((actualCov - expectedCov).norm(), tol * expectedCov.norm());
}

template <typename Form>
class FormInsertion : public testing::Test
{};

using Forms = testing::
    Types<SqrtGaussianParams<Map>, UdGaussianParams<Map>, InfoGaussianParams<Map>, SqrtInfoGaussianParams<Map>>;
TYPED_TEST_SUITE(FormInsertion, Forms);

}  // namespace

// Entries that are an affine function of the state, inserted before the first landmark, between the two, and after
// the last, give each form what GaussianParams's cross-covariance HP and covariance HPH^T + Q give. The information
// forms are converted about their mean, so the relation stated about their reference is the same one. The bound is
// rounding in a 12-coordinate factorization, relative to the covariance's norm.
TYPED_TEST(FormInsertion, AnAffineInsertAgreesWithTheCovarianceForm)
{
    for (Eigen::Index element = 0; element <= 2; ++element)
    {
        auto expected = prior();
        auto form = convert<TypeParam>(expected);
        expected.template insert<Landmarks>(element, landmarkMean(), landmarkJacobian(), landmarkNoise());
        form.template insert<Landmarks>(element, landmarkMean(), landmarkJacobian(), landmarkNoise());
        expectAgrees(expected, form, 1e-10);
    }
}

// The affine insert() of GaussianParams is its insertWithCross() given HP and HPH^T + Q, which the plain-Eigen
// products give to rounding.
TEST(FormInsertion, TheCovarianceFormsAffineInsertIsItsInsertWithCross)
{
    auto byJacobian = prior();
    auto byCross = prior();
    Eigen::MatrixXd const p = byCross.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::MatrixXd const h = landmarkJacobian();
    byJacobian.insert<Landmarks>(1, landmarkMean(), h, landmarkNoise());
    byCross
        .insertWithCross<Landmarks>(1, landmarkMean(), Eigen::MatrixXd{h * p * h.transpose() + landmarkNoise()}, h * p);
    Eigen::MatrixXd const a = byJacobian.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::MatrixXd const b = byCross.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((a - b).norm(), 1e-12 * b.norm());
    EXPECT_EQ(byJacobian.mean(), byCross.mean());
}

// Entries independent of the state give each form what GaussianParams's insert() of a mean and a covariance gives,
// at each position, to rounding.
TYPED_TEST(FormInsertion, AnIndependentInsertAgreesWithTheCovarianceForm)
{
    for (Eigen::Index element = 0; element <= 2; ++element)
    {
        auto expected = prior();
        auto form = convert<TypeParam>(expected);
        expected.template insert<Landmarks>(element, landmarkMean(), landmarkNoise());
        form.template insert<Landmarks>(element, landmarkMean(), landmarkNoise());
        expectAgrees(expected, form, 1e-10);
    }
}

// Each form inserts entries given their spread, a StandardDeviation or a diagonal, as GaussianParams's insert() of the
// dense covariance they stand for gives them ([zero-mean-gaussians]).
TYPED_TEST(FormInsertion, AnInsertTakesASpreadOrADiagonal)
{
    auto const variances = Eigen::Vector3d{0.25, 0.25, 0.25};
    for (Eigen::Index element = 0; element <= 2; ++element)
    {
        auto expected = prior();
        auto bySpread = convert<TypeParam>(expected);
        auto byDiagonal = convert<TypeParam>(expected);
        expected.template insert<Landmarks>(element, landmarkMean(), Eigen::Matrix3d(variances.asDiagonal()));
        bySpread.template insert<Landmarks>(element, landmarkMean(), Emrys::StandardDeviation{0.5});
        byDiagonal.template insert<Landmarks>(element, landmarkMean(), variances.asDiagonal());
        expectAgrees(expected, bySpread, 1e-10);
        expectAgrees(expected, byDiagonal, 1e-10);
    }
}

// Erasing an inserted landmark leaves the marginal of the rest, which is the state before the insertion.
TYPED_TEST(FormInsertion, ErasingTheInsertedElementRestoresTheState)
{
    for (Eigen::Index element = 0; element <= 2; ++element)
    {
        auto const original = prior();
        auto form = convert<TypeParam>(original);
        form.template insert<Landmarks>(element, landmarkMean(), landmarkJacobian(), landmarkNoise());
        form.template erase<Landmarks>(element);
        expectAgrees(original, form, 1e-10);
    }
}

// Erasing existing landmarks, one or two at once, gives each form GaussianParams's marginal of the rest.
TYPED_TEST(FormInsertion, EraseAgreesWithTheCovarianceForm)
{
    auto expected = prior();
    expected.template insert<Landmarks>(1, landmarkMean(), landmarkJacobian(), landmarkNoise());
    auto form = convert<TypeParam>(expected);
    auto expectedFirst = expected;
    auto formFirst = form;
    expectedFirst.template erase<Landmarks>(0);
    formFirst.template erase<Landmarks>(0);
    expectAgrees(expectedFirst, formFirst, 1e-10);
    expected.template erase<Landmarks>(Eigen::seqN(1, 2));
    form.template erase<Landmarks>(Eigen::seqN(1, 2));
    expectAgrees(expected, form, 1e-10);
}

// Entries that are an exact function of the state, with no noise of their own, make the covariance singular,
// which the root forms hold: their covariance is GaussianParams's HPH^T, to rounding.
TEST(FormInsertion, ANoiselessInsertIsSingularInTheRootForms)
{
    auto expected = prior();
    auto root = *Emrys::toSqrt(expected);
    auto ud = *Emrys::toUd(expected);
    Eigen::Matrix3d const none = Eigen::Matrix3d::Zero();
    expected.insert<Landmarks>(1, landmarkMean(), landmarkJacobian(), none);
    root.insert<Landmarks>(1, landmarkMean(), landmarkJacobian(), none);
    ud.insert<Landmarks>(1, landmarkMean(), landmarkJacobian(), none);
    expectAgrees(expected, root, 1e-10);
    expectAgrees(expected, ud, 1e-10);
}

// The same entries have no precision: the information forms are left not finite, which they report where they
// report a state they cannot use.
TEST(FormInsertion, ANoiselessInsertHasNoPrecision)
{
    auto info = *Emrys::toInfo(prior());
    auto sqrtInfo = *Emrys::toSqrtInfo(prior());
    Eigen::Matrix3d const none = Eigen::Matrix3d::Zero();
    info.insert<Landmarks>(1, landmarkMean(), landmarkJacobian(), none);
    sqrtInfo.insert<Landmarks>(1, landmarkMean(), landmarkJacobian(), none);
    EXPECT_EQ(info.factorize().error(), GaussianError::NonFinite);
    EXPECT_EQ(sqrtInfo.mean().error(), GaussianError::NonFinite);
}

// A landmark with no information at all is erased by the pseudo-inverse of its block of the precision, or by the
// triangularization of the data array, which needs no inverse: what is left is the pose's own information, exactly
// the blocks it was given.
TEST(FormInsertion, ErasingABlockWithNoInformation)
{
    Eigen::Matrix3d const posePrecision{{2.0, 0.3, 0.1}, {0.3, 1.5, -0.2}, {0.1, -0.2, 1.2}};
    Eigen::Vector3d const poseVector{0.4, -0.3, 0.2};
    Eigen::MatrixXd precision = Eigen::MatrixXd::Zero(6, 6);
    precision.topLeftCorner<3, 3>() = posePrecision;
    Eigen::VectorXd vector = Eigen::VectorXd::Zero(6);
    vector.head<3>() = poseVector;
    Eigen::VectorXd const reference = Eigen::VectorXd::LinSpaced(6, 0.0, 0.5);
    auto info = InfoGaussianParams<Map>{makeMap(1), reference, precision, vector};
    info.erase<Landmarks>(0);
    ASSERT_EQ(info.differenceDimension(), 3);
    EXPECT_LT((Eigen::Matrix3d{info.infoMatrix().selfadjointView<Eigen::Lower>()} - posePrecision).norm(), 1e-12);
    EXPECT_LT((info.infoVector() - poseVector).norm(), 1e-12);

    Eigen::Matrix3d const poseRoot = posePrecision.llt().matrixU();
    Eigen::MatrixXd root = Eigen::MatrixXd::Zero(6, 6);
    root.topLeftCorner<3, 3>() = poseRoot;
    Eigen::VectorXd offset = Eigen::VectorXd::Zero(6);
    offset.head<3>() = Eigen::Vector3d{0.3, 0.1, -0.2};
    auto sqrtInfo = SqrtInfoGaussianParams<Map>{makeMap(1), reference, root, offset};
    sqrtInfo.erase<Landmarks>(0);
    ASSERT_EQ(sqrtInfo.differenceDimension(), 3);
    Eigen::Matrix3d const kept = sqrtInfo.infoRoot().transpose() * sqrtInfo.infoRoot();
    EXPECT_LT((kept - posePrecision).norm(), 1e-12);
    EXPECT_LT((sqrtInfo.infoVector() - poseRoot.transpose() * offset.head<3>()).norm(), 1e-12);
}

// A landmark between two others whose rows carry a single direction of information: the square-root information
// form eliminates its columns with pivoting, and what is left agrees with the information form's erase, which
// takes the pseudo-inverse of the landmark's block, including the information on the landmark after it.
TEST(FormInsertion, ErasingAPartlyInformedBlockBetweenOthers)
{
    Eigen::MatrixXd root = Eigen::MatrixXd::Zero(9, 9);
    Eigen::MatrixXd const full = Eigen::MatrixXd::Random(9, 9);
    root.topRows(3) = full.topRows(3).triangularView<Eigen::Upper>();
    root.block(0, 3, 3, 3).setZero();
    root.row(3).tail(6) = full.row(3).tail(6);
    root.bottomRightCorner(3, 3) = full.bottomRightCorner(3, 3).triangularView<Eigen::Upper>();
    for (Eigen::Index i : {0, 1, 2, 3, 6, 7, 8})
    {
        root(i, i) = 2.0 + std::abs(root(i, i));
    }
    Eigen::VectorXd const offset = Eigen::VectorXd::LinSpaced(9, -0.4, 0.4);
    Eigen::VectorXd const reference = Eigen::VectorXd::LinSpaced(9, 0.0, 0.8);
    auto sqrtInfo = SqrtInfoGaussianParams<Map>{makeMap(2), reference, root, offset};
    auto info = InfoGaussianParams<Map>{
        makeMap(2),
        reference,
        Eigen::MatrixXd{root.transpose() * root},
        Eigen::VectorXd{root.transpose() * offset}
    };
    sqrtInfo.erase<Landmarks>(0);
    info.erase<Landmarks>(0);
    ASSERT_EQ(sqrtInfo.differenceDimension(), 6);
    Eigen::MatrixXd const kept = sqrtInfo.infoRoot().transpose() * sqrtInfo.infoRoot();
    Eigen::MatrixXd const expected = info.infoMatrix().selfadjointView<Eigen::Lower>();
    EXPECT_LT((kept - expected).norm(), 1e-10);
    EXPECT_LT((sqrtInfo.infoVector() - info.infoVector()).norm(), 1e-10);
}
