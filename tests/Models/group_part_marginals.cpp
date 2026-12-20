// The marginals and conditionals of a PoseGroup's parts ([pose-parts]): the marginal of a vector is the pose of the
// rotation and the vector, two vectors are taken in the order named, the conditional given the rotation is over the
// vectors in their own coordinates, in every form and a mixture as in the covariance form, and asComposite() turns
// the vectors' differences into their own coordinates.

#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/PoseConversion.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include "Models/group_parts_problem.h"

#include <Eigen/Geometry>

#include <cmath>
#include <numbers>

using Emrys::block;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::PoseGroup;
using Emrys::UnitQuaternion;
using namespace EmrysTest::GroupParts;

namespace
{

// The marginal over a pose's rotation and one of its vectors is over the smaller pose of the two, with the rotation's
// rows and the vector's ([pose-parts]). The rotation's marginal is its own. A vector's marginal
// without the rotation is a compile error (tests/Distributions/compile_errors.cpp).
TEST(GroupParts, MarginalOfAVectorIsThePoseOfTheRotationAndTheVector)
{
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    auto const marginal = prior.marginal<Emrys::TagPath<Body, Attitude>, Emrys::TagPath<Body, Position>>();
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(marginal.space())>, PoseGroup<Attitude, Position>>);
    Eigen::Matrix<double, 7, 1> const mean = marginal.mean();
    EXPECT_EQ(mean.head<4>(), prior.mean().head<4>());
    EXPECT_EQ(mean.tail<3>(), prior.mean().segment<3>(7));
    Eigen::Matrix<double, 6, 6> const cov = marginal.covarianceLower().template selfadjointView<Eigen::Lower>();
    StateMatrix const p = priorCovariance();
    EXPECT_LT((cov.topLeftCorner<3, 3>() - p.topLeftCorner<3, 3>()).norm(), 1e-15);
    EXPECT_LT((cov.bottomRightCorner<3, 3>() - p.block<3, 3>(6, 6)).norm(), 1e-15);
    EXPECT_LT((cov.bottomLeftCorner<3, 3>() - p.block<3, 3>(6, 0)).norm(), 1e-15);

    // Exact, not first order: a state moved by a difference has the smaller pose moved by that difference's part.
    Emrys::DifferenceVector<State> step = Emrys::DifferenceVector<State>::LinSpaced(15, -0.8, 0.9);
    StateVector const moved = Emrys::plus<State>(prior.mean(), step);
    Eigen::Matrix<double, 6, 1> subStep;
    subStep << step.head<3>(), step.segment<3>(6);
    Eigen::Matrix<double, 7, 1> const subMoved = Emrys::plus(marginal.space(), mean, subStep);
    EXPECT_LT((subMoved.head<4>() - moved.head<4>()).norm(), 1e-14);
    EXPECT_LT((subMoved.tail<3>() - moved.segment<3>(7)).norm(), 1e-14);

    static_assert(std::is_same_v<std::remove_cvref_t<decltype(prior.marginal<Attitude>().space())>, Attitude>);
}

// The marginal over the rotation and two vectors named out of their order in the pose takes the vectors in the order
// named, and the covariance's blocks in that order.
TEST(GroupParts, MarginalOfTwoVectorsTakesThemInTheOrderNamed)
{
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    auto const marginal = prior.marginal<Attitude, Foot, Position>();
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(marginal.space())>, PoseGroup<Attitude, Foot, Position>>);
    Eigen::Matrix<double, 10, 1> const mean = marginal.mean();
    EXPECT_EQ(mean.head<4>(), prior.mean().head<4>());
    EXPECT_EQ(mean.segment<3>(4), prior.mean().segment<3>(10));
    EXPECT_EQ(mean.tail<3>(), prior.mean().segment<3>(7));
    Eigen::Matrix<double, 9, 9> const cov = marginal.covarianceLower().template selfadjointView<Eigen::Lower>();
    StateMatrix const p = priorCovariance();
    Eigen::Vector3i const rows{0, 9, 6};
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            EXPECT_LT((cov.block<3, 3>(3 * i, 3 * j) - p.block<3, 3>(rows[i], rows[j])).norm(), 1e-15);
        }
    }
}

// The conditional given the attitude returns the pose's vectors in their own coordinates, with the bias: the
// differences' Gaussian conditioned on the attitude's step phi, each vector's difference then carried by the matrix A
// that plus() applies to them at that step, v = v-hat + A rho, which is affine in rho and so exact
// ([pose-parts]). A is found here from plus() itself, column by column.
TEST(GroupParts, ConditionalGivenTheRotationIsOverTheVectorsInTheirOwnCoordinates)
{
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    StateVector const x = priorMean();
    StateMatrix const p = priorCovariance();
    Eigen::Vector3d const phi{0.3, -0.2, 0.5};
    Eigen::Vector4d const attitude = Emrys::plus(UnitQuaternion<>{}, Eigen::Vector4d{x.head<4>()}, phi);

    auto const given = prior.conditional<Emrys::TagPath<Body, Attitude>>(attitude);
    static_assert(Emrys::valueDimensionAtCompileTime<std::remove_cvref_t<decltype(given.space())>> == 12);

    // The differences' conditional given the attitude's step.
    Eigen::Matrix<double, 12, 3> const cross = p.bottomLeftCorner<12, 3>();
    Eigen::Matrix3d const attitudeCov = p.topLeftCorner<3, 3>();
    Eigen::Matrix<double, 12, 3> const gain = cross * attitudeCov.inverse();
    Eigen::Matrix<double, 12, 1> const rows = gain * phi;
    Eigen::Matrix<double, 12, 12> const rowsCov = p.bottomRightCorner<12, 12>() - gain * cross.transpose();

    // A from plus(): the vectors moved by the step phi and a unit row, less those moved by phi alone.
    Emrys::DifferenceVector<State> base = Emrys::DifferenceVector<State>::Zero();
    base.head<3>() = phi;
    StateVector const atPhi = Emrys::plus<State>(x, base);
    Eigen::Matrix3d a;
    for (int k = 0; k < 3; ++k)
    {
        Emrys::DifferenceVector<State> unit = base;
        unit(6 + k) = 1.0;
        a.col(k) = Emrys::plus<State>(x, unit).segment<3>(7) - atPhi.segment<3>(7);
    }
    Eigen::Matrix<double, 12, 12> carry = Eigen::Matrix<double, 12, 12>::Identity();
    for (int i = 0; i < 3; ++i)
    {
        carry.block<3, 3>(3 * i, 3 * i) = a;
    }
    Eigen::Matrix<double, 12, 1> const expectedMean = x.tail<12>() + carry * rows;
    Eigen::Matrix<double, 12, 12> const expectedCov = carry * rowsCov * carry.transpose();

    Eigen::Matrix<double, 12, 1> const mean = given.mean();
    Eigen::Matrix<double, 12, 12> const cov = given.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((mean - expectedMean).norm(), 1e-12);
    EXPECT_LT((cov - expectedCov).norm(), 1e-12);

    // The evidence is the density of the attitude's step.
    auto const withEvidence = prior.conditionalWithEvidence<Emrys::TagPath<Body, Attitude>>(attitude);
    ASSERT_TRUE(withEvidence.has_value());
    double const expectedLog = -0.5 * phi.dot(attitudeCov.inverse() * phi) - 0.5 * std::log(attitudeCov.determinant())
                             - 1.5 * std::log(2.0 * std::numbers::pi);
    EXPECT_NEAR(withEvidence->logEvidence, expectedLog, 1e-12);
    EXPECT_LT((Eigen::Matrix<double, 12, 1>{withEvidence->conditional.mean()} - expectedMean).norm(), 1e-12);
}

// The information forms and a Gaussian mixture condition on a pose's rotation as the covariance form does: each
// vector's differences taken to its own coordinates, about the information forms' reference, here the mean, whose chart
// is the covariance form's, and at each component's mean.
TEST(GroupParts, EveryFormAndAMixtureConditionOnTheRotationAsTheCovarianceFormDoes)
{
    using GivenAttitude = Emrys::TagPath<Body, Attitude>;
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    StateVector const x = priorMean();
    Eigen::Vector4d const attitude =
        Emrys::plus(UnitQuaternion<>{}, Eigen::Vector4d{x.head<4>()}, Eigen::Vector3d{0.3, -0.2, 0.5});
    auto const expected = prior.conditional<GivenAttitude>(attitude);
    Eigen::Matrix<double, 12, 12> const expectedCov = expected.covarianceLower().selfadjointView<Eigen::Lower>();

    Emrys::DifferenceVector<State> away = Emrys::DifferenceVector<State>::Zero();
    away.head<9>() << 0.2, 0.1, -0.3, 0.5, -0.4, 0.2, 1.0, -0.5, 0.3;
    StateVector const reference = Emrys::plus<State>(x, away);
    auto const info = Emrys::toInfo(prior);
    auto const rootInfo = Emrys::toSqrtInfo(prior);
    ASSERT_TRUE(info && rootInfo);
    auto const check = [&](auto const & given) {
        auto const mean = given.mean();
        auto const cov = given.covariance();
        ASSERT_TRUE(mean && cov);
        EXPECT_LT((*mean - expected.mean()).norm(), 1e-10);
        EXPECT_LT(
            (Eigen::Matrix<double, 12, 12>{cov->template selfadjointView<Eigen::Lower>()} - expectedCov).norm(),
            1e-10
        );
    };
    check(info->conditional<GivenAttitude>(attitude));
    check(rootInfo->conditional<GivenAttitude>(attitude));

    auto mixture = Emrys::GaussianMixtureParams<State>{};
    mixture.add(std::log(0.5), x, priorCovariance());
    mixture.add(std::log(2.0), reference, (2.0 * priorCovariance()).eval());
    auto const conditional = mixture.conditional<GivenAttitude>(attitude);
    ASSERT_TRUE(conditional);
    ASSERT_EQ(conditional->size(), 2);
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        auto const one = mixture[i].component.conditional<GivenAttitude>(attitude);
        auto const & result = (*conditional)[i].component;
        EXPECT_LT((result.mean() - one.mean()).norm(), 1e-12);
        EXPECT_LT((result.covarianceLower() - one.covarianceLower()).norm(), 1e-12);
    }
}

// asComposite() turns each vector's differences into its own coordinates by the rotation at the mean, T P T^T with
// T = blockdiag(I, R, R, R, I), and asPose<>() turns them back ([pose-parts]). A vector's own
// covariance then comes out of a marginal of the Composite, R P R^T.
TEST(GroupParts, AsCompositeTurnsTheVectorsDifferencesIntoTheirOwnCoordinates)
{
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    auto const separate = Emrys::asComposite(prior);
    using Separate = Composite<Composite<Attitude, Velocity, Position, Foot>, Bias>;
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(separate.space())>, Separate>);
    EXPECT_EQ(separate.mean(), prior.mean());

    Eigen::Matrix3d const turn = Eigen::Quaterniond{Eigen::Vector4d{priorMean().head<4>()}}.toRotationMatrix();
    StateMatrix t = StateMatrix::Identity();
    for (int i = 0; i < 3; ++i)
    {
        t.block<3, 3>(3 + 3 * i, 3 + 3 * i) = turn;
    }
    StateMatrix const p = priorCovariance();
    StateMatrix const expected = t * p * t.transpose();
    StateMatrix const cov = separate.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((cov - expected).norm(), 1e-14);

    Eigen::Matrix3d const position = separate.marginal<Position>().covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((position - turn * p.block<3, 3>(6, 6) * turn.transpose()).norm(), 1e-14);

    auto const back = Emrys::asPose<Body>(separate);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(back.space())>, State>);
    EXPECT_EQ(back.mean(), prior.mean());
    StateMatrix const roundTrip = back.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((roundTrip - p).norm(), 1e-14);

    // A Gaussian over the pose alone turns into one over the Composite of its blocks and back.
    auto const body = prior.marginal<Body>();
    auto const bodyBlocks = Emrys::asComposite(body);
    static_assert(
        std::is_same_v<std::remove_cvref_t<decltype(bodyBlocks.space())>, Composite<Attitude, Velocity, Position, Foot>>
    );
    auto const bodyBack = Emrys::asPose<Body>(bodyBlocks);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(bodyBack.space())>, Body>);
    Eigen::Matrix<double, 12, 12> const bodyCov = bodyBack.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((bodyCov - p.topLeftCorner<12, 12>()).norm(), 1e-14);
}

}  // namespace
