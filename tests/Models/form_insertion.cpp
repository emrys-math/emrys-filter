// insert<Path>(state, element, method, model, inputs...) on every form of the Gaussian (#109): a landmark placed
// from a pose and an uncertain sighting is inserted into a Composite, linearized and by sigma points, and each form
// agrees with GaussianParams; the call returns nothing where its linearization cannot fail and a std::expected where
// it can; and an information form with no information inserts by a linear method at its reference and refuses a
// sigma-point method. Headers under test: Models/Insertion.h, with the forms' insert() in Distributions/. The
// insertion into a pose's vectors and children on every form is in group_run_time.cpp. Decision: [gaussian-forms].

#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Models/Insertion.h>
#include <EmrysFilter/Models/MeasurementModel.h>

#include <gtest/gtest.h>

#include <cmath>
#include <expected>
#include <type_traits>

using Emrys::block;
using Emrys::Composite;
using Emrys::GaussianError;
using Emrys::GaussianParams;
using Emrys::InfoGaussianParams;
using Emrys::Linear;
using Emrys::path;
using Emrys::Repeated;
using Emrys::SqrtGaussianParams;
using Emrys::SqrtInfoGaussianParams;
using Emrys::UdGaussianParams;

namespace methods = Emrys::methods;
namespace roots = Emrys::roots;

namespace
{

// A pose, its heading a plain coordinate, and a run of landmarks.
struct Pose : Linear<3>
{};

struct Landmark : Linear<2>
{};

struct Landmarks : Repeated<Landmark>
{
    using Repeated::Repeated;
};

struct Map : Composite<Pose, Landmarks>
{
    using Composite::Composite;
};

// A sighting: range and bearing from the pose.
struct Sighting : Linear<2>
{};

GaussianParams<Map>
prior()
{
    Eigen::MatrixXd a = Eigen::MatrixXd::Identity(7, 7);
    for (int i = 0; i < 7; ++i)
    {
        for (int j = 0; j < 7; ++j)
        {
            a(i, j) += 0.1 * std::sin(1.0 + 3.0 * i + 7.0 * j);
        }
    }
    Eigen::VectorXd mean(7);
    mean << 1.0, -0.5, 0.3, 4.0, 2.0, -3.0, 1.5;
    return GaussianParams<Map>{Map{Pose{}, Landmarks{Landmark{}, 2}}, mean, Eigen::MatrixXd{0.2 * a * a.transpose()}};
}

// The landmark the sighting places: the pose's position plus the range along the heading turned by the bearing,
// with noise of its own.
auto
sighted()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & in, auto const & x) {
            using std::cos;
            using std::sin;
            auto const pose = block<Pose>(in, x);
            auto const seen = block<Sighting>(in, x);
            T const angle = pose(2) + seen(1);
            return Eigen::Matrix<T, 2, 1>{pose(0) + seen(0) * cos(angle), pose(1) + seen(0) * sin(angle)};
        },
        Emrys::reads(path<Pose>, path<Sighting>),
        Emrys::outputSpace(Landmark{}),
        Emrys::additiveNoise(Eigen::Matrix2d{{0.01, 0.002}, {0.002, 0.02}})
    );
}

GaussianParams<Sighting>
sighting()
{
    return GaussianParams<Sighting>{Eigen::Vector2d{3.0, 0.4}, Eigen::Vector2d{0.04, 0.003}.asDiagonal()};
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

// Calls \a insert, and checks its result where it returns one.
template <typename Insert>
void
inserted(Insert const & insert)
{
    if constexpr (std::is_void_v<std::invoke_result_t<Insert const &>>)
    {
        insert();
    }
    else
    {
        auto const result = insert();
        ASSERT_TRUE(result.has_value());
    }
}

template <typename Form>
void
expectAgrees(GaussianParams<Map> const & expected, Form const & form, double tol)
{
    auto const actual = Emrys::toGaussian(form);
    ASSERT_TRUE(actual.has_value());
    ASSERT_EQ(actual->valueDimension(), expected.valueDimension());
    EXPECT_LT((actual->mean() - expected.mean()).norm(), tol);
    Eigen::MatrixXd const actualCov = actual->covarianceLower().template selfadjointView<Eigen::Lower>();
    Eigen::MatrixXd const expectedCov = expected.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((actualCov - expectedCov).norm(), tol * expectedCov.norm());
}

template <typename Form>
class FormInsertionByModel : public testing::Test
{};

using Forms = testing::
    Types<SqrtGaussianParams<Map>, UdGaussianParams<Map>, InfoGaussianParams<Map>, SqrtInfoGaussianParams<Map>>;
TYPED_TEST_SUITE(FormInsertionByModel, Forms);

}  // namespace

// Linearized, each form inserts what GaussianParams inserts, before the landmarks and after them: the forms linearize
// at the mean (the information forms after moving their reference to it), so H, the predicted landmark, and the noise
// with the sighting's carried through are the same, and only the fold differs, to rounding.
TYPED_TEST(FormInsertionByModel, LinearizedAgreesWithTheCovarianceForm)
{
    for (Eigen::Index element : {0, 2})
    {
        auto expected = prior();
        auto form = convert<TypeParam>(expected);
        Emrys::insert<Landmarks>(expected, element, methods::linearized(), sighted(), sighting());
        inserted([&] {
            return Emrys::insert<Landmarks>(form, element, methods::linearized(), sighted(), sighting());
        });
        expectAgrees(expected, form, 1e-10);
    }
}

// By the unscented transform, spread by the axes of the form's own triangle, each form inserts what GaussianParams
// inserts when spread by the same axes: the points are the same, so H is the same statistical linearization and the
// residual the same linearization error, to rounding.
TYPED_TEST(FormInsertionByModel, UnscentedAgreesWithTheCovarianceFormSpreadByTheSameAxes)
{
    auto expected = prior();
    auto form = convert<TypeParam>(expected);
    auto const axes = roots::triangular<TypeParam::RootTriangle>(roots::pivoted());
    Emrys::insert<Landmarks>(expected, 1, methods::spread(methods::unscented(), axes), sighted(), sighting());
    inserted([&] {
        return Emrys::insert<Landmarks>(form, 1, methods::unscented(), sighted(), sighting());
    });
    expectAgrees(expected, form, 1e-10);
}

// What the call returns: nothing where the linearization cannot fail, a std::expected where it can, by a
// sigma-point method on an information form or by axes whose root can fail.
TEST(FormInsertionByModel, ReturnsAnExpectedOnlyWhereItCanFail)
{
    auto g = prior();
    auto root = *Emrys::toSqrt(g);
    auto ud = *Emrys::toUd(g);
    auto info = *Emrys::toInfo(g);
    auto sqrtInfo = *Emrys::toSqrtInfo(g);
    using Expected = std::expected<void, GaussianError>;
    static_assert(
        std::is_void_v<decltype(Emrys::insert<Landmarks>(g, 0, methods::linearized(), sighted(), sighting()))>
    );
    static_assert(
        std::is_void_v<decltype(Emrys::insert<Landmarks>(g, 0, methods::unscented(), sighted(), sighting()))>
    );
    static_assert(
        std::is_same_v<
            decltype(Emrys::insert<
                     Landmarks>(g, 0, methods::spread(methods::unscented(), roots::cholesky()), sighted(), sighting())),
            Expected>
    );
    static_assert(
        std::is_void_v<decltype(Emrys::insert<Landmarks>(root, 0, methods::unscented(), sighted(), sighting()))>
    );
    static_assert(
        std::is_void_v<decltype(Emrys::insert<Landmarks>(ud, 0, methods::unscented(), sighted(), sighting()))>
    );
    static_assert(
        std::is_void_v<decltype(Emrys::insert<Landmarks>(info, 0, methods::linearized(), sighted(), sighting()))>
    );
    static_assert(std::is_same_v<
                  decltype(Emrys::insert<Landmarks>(info, 0, methods::unscented(), sighted(), sighting())),
                  Expected>);
    static_assert(std::is_same_v<
                  decltype(Emrys::insert<Landmarks>(sqrtInfo, 0, methods::unscented(), sighted(), sighting())),
                  Expected>);

    // Axes that can fail, on a covariance they can take, succeed.
    auto const byCholesky =
        Emrys::insert<Landmarks>(g, 0, methods::spread(methods::unscented(), roots::cholesky()), sighted(), sighting());
    EXPECT_TRUE(byCholesky.has_value());
    EXPECT_EQ(g.differenceDimension(), 9);
}

// An information form with no information has no mean to move its reference to and no covariance to spread points
// from: a linear method inserts at the reference, where the landmark's value is the model's there and its precision
// is the inverse of the noise with the sighting carried through, and a sigma-point method returns
// GaussianError::Singular and leaves the state as it was.
TEST(FormInsertionByModel, AnInformationFormWithNoInformation)
{
    Eigen::VectorXd reference(7);
    reference << 1.0, -0.5, 0.3, 4.0, 2.0, -3.0, 1.5;
    auto const space = Map{Pose{}, Landmarks{Landmark{}, 2}};
    auto info = InfoGaussianParams<Map>{space, reference, Eigen::MatrixXd::Zero(7, 7), Eigen::VectorXd::Zero(7)};
    auto sqrtInfo =
        SqrtInfoGaussianParams<Map>{space, reference, Eigen::MatrixXd::Zero(7, 7), Eigen::VectorXd::Zero(7)};

    auto refused = info;
    auto const unscented = Emrys::insert<Landmarks>(refused, 2, methods::unscented(), sighted(), sighting());
    ASSERT_FALSE(unscented.has_value());
    EXPECT_EQ(unscented.error(), GaussianError::Singular);
    EXPECT_EQ(refused.differenceDimension(), 7);
    auto const refusedRoot = Emrys::insert<Landmarks>(sqrtInfo, 2, methods::unscented(), sighted(), sighting());
    ASSERT_FALSE(refusedRoot.has_value());
    EXPECT_EQ(refusedRoot.error(), GaussianError::Singular);
    EXPECT_EQ(sqrtInfo.differenceDimension(), 7);

    Emrys::insert<Landmarks>(info, 2, methods::linearized(), sighted(), sighting());
    ASSERT_EQ(info.differenceDimension(), 9);
    // The landmark at the reference: (1 + 3 cos 0.7, -0.5 + 3 sin 0.7).
    Eigen::Vector2d const expected{1.0 + 3.0 * std::cos(0.7), -0.5 + 3.0 * std::sin(0.7)};
    EXPECT_LT((info.reference().tail<2>() - expected).norm(), 1e-12);
    // Its own block of the precision is the inverse of the noise and the sighting's covariance carried through
    // the Jacobian in the sighting, (cos, sin) and the range times (-sin, cos).
    Eigen::Matrix2d inputJacobian;
    inputJacobian << std::cos(0.7), -3.0 * std::sin(0.7), std::sin(0.7), 3.0 * std::cos(0.7);
    Eigen::Matrix2d const residual =
        Eigen::Matrix2d{{0.01, 0.002}, {0.002, 0.02}}
        + inputJacobian * Eigen::Vector2d{0.04, 0.003}.asDiagonal() * inputJacobian.transpose();
    Eigen::Matrix2d const landmarkPrecision =
        info.infoMatrix().bottomRightCorner<2, 2>().selfadjointView<Eigen::Lower>();
    EXPECT_LT((landmarkPrecision - residual.inverse()).norm(), 1e-9 * residual.inverse().norm());
    EXPECT_LT(info.infoVector().norm(), 1e-15);
}
