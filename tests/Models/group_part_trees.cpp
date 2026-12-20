// Trees of poses ([pose-parts]): asSpace() turns a group into the other frame by its adjoint, a pose with a child is
// taken apart as the composite of its nodes, and models of a child's parts act on that composite; join() puts the
// marginals of a join's inputs back together, and independent() puts siblings side by side.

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
using Emrys::path;
using Emrys::PoseGroup;
using Emrys::UnitQuaternion;

namespace methods = Emrys::methods;
using namespace EmrysTest::GroupParts;

namespace
{
using Nodes = Composite<Trunk, Shin, Bias>;

Emrys::ValueVector<Tree>
treeMean()
{
    Emrys::ValueVector<Tree> x;
    x << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 1.5, -2.0, 0.5,
        UnitQuaternion<>::exp(Eigen::Vector3d{-0.3, 0.2, 0.5}).coeffs(), 0.1, -0.2, -0.5, 0.01, -0.02, 0.03;
    return x;
}

// asSpace<>() takes a Gaussian to the same space with a group's differences in the other frame: the pose's by its
// adjoint at the mean, Ad P Ad^T, and back by the inverse's. It is exact: the difference xi in the local frame and
// Ad xi in the parent frame step to the same value, so the two Gaussians are one distribution.
TEST(GroupParts, AsSpaceTurnsAGroupIntoTheOtherFrameByItsAdjoint)
{
    struct WorldAttitude : UnitQuaternion<Emrys::frames::Parent>
    {};

    struct WorldBody : PoseGroup<WorldAttitude, Velocity, Position, Foot, Emrys::frames::Parent>
    {};

    using WorldState = Composite<WorldBody, Bias>;
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    auto const world = Emrys::asSpace<WorldState>(prior);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(world.space())>, WorldState>);
    EXPECT_EQ(world.mean(), prior.mean());

    StateMatrix ad = StateMatrix::Identity();
    ad.topLeftCorner<12, 12>() = Emrys::adjoint<Body>(priorMean().head<13>().eval());
    StateMatrix const p = priorCovariance();
    StateMatrix const cov = world.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((cov - ad * p * ad.transpose()).norm(), 1e-13);

    Eigen::Matrix<double, 15, 1> xi;
    xi << 0.3, -0.2, 0.1, 0.5, -0.4, 0.2, 1.0, 0.3, -0.6, 0.2, 0.1, -0.3, 0.01, 0.02, -0.03;
    StateVector const fromLocal = Emrys::plus<State>(priorMean(), xi);
    StateVector const fromWorld = Emrys::plus<WorldState>(priorMean(), (ad * xi).eval());
    EXPECT_LT(Emrys::minus<State>(fromWorld, fromLocal).norm(), 1e-12);

    auto const back = Emrys::asSpace<State>(world);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(back.space())>, State>);
    EXPECT_EQ(back.mean(), prior.mean());
    StateMatrix const roundTrip = back.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((roundTrip - p).norm(), 1e-12);

    // A rotation alone, and a target of the same frames, which changes nothing.
    using Turning = Composite<Attitude, Bias>;
    using WorldTurning = Composite<WorldAttitude, Bias>;
    Eigen::Matrix<double, 7, 1> q;
    q << priorMean().head<4>(), 0.01, -0.02, 0.03;
    Eigen::Matrix<double, 6, 6> const turningCov =
        p.bottomRightCorner<6, 6>() + 0.1 * Eigen::Matrix<double, 6, 6>::Identity();
    auto const turning = GaussianParams<Turning>{q, turningCov};
    auto const worldTurning = Emrys::asSpace<WorldTurning>(turning);
    Eigen::Matrix<double, 6, 6> turn = Eigen::Matrix<double, 6, 6>::Identity();
    turn.topLeftCorner<3, 3>() = Emrys::adjoint<Attitude>(q.head<4>().eval());
    Eigen::Matrix<double, 6, 6> const turned = worldTurning.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((turned - turn * turningCov * turn.transpose()).norm(), 1e-13);
    Eigen::Matrix<double, 6, 6> const same =
        Emrys::asSpace<Turning>(turning).covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((same - turningCov).norm(), 1e-15);
}

// A tree's conversions, marginals, and conditional: a node's marginal without its parent is exact, its vector's
// differences are turned by its own rotation, and given the parent's rotation the child remains a pose, as in the
// Composite of the nodes.
TEST(GroupParts, APoseWithAChildIsTakenApartAsTheCompositeOfItsNodes)
{
    auto const tree = GaussianParams<Tree>{treeMean(), priorCovariance()};
    auto const nodes = GaussianParams<Nodes>{treeMean(), priorCovariance()};
    StateMatrix const p = priorCovariance();

    // A child alone, without its parent, and the child's rotation with its vector, by the child's own differences.
    auto const shin = tree.marginal<Shin>();
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(shin.space())>, Shin>);
    Eigen::Matrix<double, 6, 6> const shinCov = shin.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((shinCov - p.block<6, 6>(6, 6)).norm(), 1e-15);
    auto const kneeAndAnkle = tree.marginal<Knee, Ankle>();
    Eigen::Matrix<double, 6, 6> const kneeAndAnkleCov =
        kneeAndAnkle.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((kneeAndAnkleCov - p.block<6, 6>(6, 6)).norm(), 1e-15);

    // Each pose's vectors turned by its own rotation, the child's by the knee.
    auto const separate = Emrys::asComposite(tree);
    using Separate = Composite<Composite<Attitude, Position, Composite<Knee, Ankle>>, Bias>;
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(separate.space())>, Separate>);
    StateMatrix t = StateMatrix::Identity();
    t.block<3, 3>(3, 3) = Eigen::Quaterniond{Eigen::Vector4d{treeMean().head<4>()}}.toRotationMatrix();
    t.block<3, 3>(9, 9) = Eigen::Quaterniond{Eigen::Vector4d{treeMean().segment<4>(7)}}.toRotationMatrix();
    StateMatrix const turned = separate.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((turned - t * p * t.transpose()).norm(), 1e-14);
    auto const back = Emrys::asPose<Robot>(separate);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(back.space())>, Tree>);
    StateMatrix const roundTrip = back.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((roundTrip - p).norm(), 1e-14);

    // Given the parent's rotation: the parent's vector in its own coordinates, the child still a pose, as given the
    // same rotation of the Composite of the nodes.
    Eigen::Vector4d const attitude =
        Emrys::plus(UnitQuaternion<>{}, Eigen::Vector4d{treeMean().head<4>()}, Eigen::Vector3d{0.3, -0.2, 0.5});
    auto const given = tree.conditional<Emrys::TagPath<Robot, Attitude>>(attitude);
    auto const givenNodes = nodes.conditional<Emrys::TagPath<Trunk, Attitude>>(attitude);
    Eigen::Matrix<double, 13, 1> const mean = given.mean();
    Eigen::Matrix<double, 13, 1> const nodesMean = givenNodes.mean();
    EXPECT_LT((mean - nodesMean).norm(), 1e-14);
    Eigen::Matrix<double, 12, 12> const cov = given.covarianceLower().template selfadjointView<Eigen::Lower>();
    Eigen::Matrix<double, 12, 12> const nodesCov =
        givenNodes.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((cov - nodesCov).norm(), 1e-14);
}

// A model of a child's parts: a measurement of the ankle from the knee, which reads them in their own coordinates,
// gives the tree the posterior it gives the Composite of its nodes.
TEST(GroupParts, ModelsOfAChildsPartsActAsOnTheCompositeOfItsNodes)
{
    auto const sight = Emrys::measurementModel(
        []<typename T>(auto const & in, auto const & x) {
            Eigen::Quaternion<T> const q{UnitQuaternion<>::map(block<Knee>(in, x))};
            return Eigen::Matrix<T, 3, 1>{q.conjugate() * block<Ankle>(in, x)};
        },
        Emrys::reads(path<Knee>, path<Ankle>),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(fixNoise())
    );
    auto const tree = GaussianParams<Tree>{treeMean(), priorCovariance()};
    auto const nodes = GaussianParams<Nodes>{treeMean(), priorCovariance()};
    Eigen::Vector3d const z{0.2, -0.4, 0.3};
    auto const updated = Emrys::update(tree, Emrys::observe(Emrys::methods::linearized(), sight, z));
    auto const updatedNodes = Emrys::update(nodes, Emrys::observe(Emrys::methods::linearized(), sight, z));
    ASSERT_TRUE(updated.has_value() && updatedNodes.has_value());
    Emrys::ValueVector<Tree> const mean = updated->branches[0].posterior.mean();
    Emrys::ValueVector<Tree> const nodesMean = updatedNodes->branches[0].posterior.mean();
    EXPECT_LT((mean - nodesMean).norm(), 1e-13);
    StateMatrix const cov = updated->branches[0].posterior.covarianceLower().template selfadjointView<Eigen::Lower>();
    StateMatrix const nodesCov =
        updatedNodes->branches[0].posterior.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((cov - nodesCov).norm(), 1e-13);
    EXPECT_GT((mean - treeMean()).norm(), 0.01);
}

// A Gaussian over the Join whose inputs' vectors are independent given the attitude: rho_trunk = A phi + e_t and
// rho_legs = B phi + e_l, so the Markov combination of its inputs' marginals is the Gaussian itself.
GaussianParams<Walking>
walking()
{
    Eigen::Matrix<double, 12, 12> root = Eigen::Matrix<double, 12, 12>::Zero();
    root.topLeftCorner<3, 3>() = Eigen::Vector3d{0.3, 0.2, 0.4}.asDiagonal();
    for (int i = 0; i < 9; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            root(3 + i, j) = 0.1 * std::sin(1.0 + 2.0 * i + 5.0 * j);
        }
    }
    root.block<3, 3>(3, 3) = 0.2 * Eigen::Matrix3d::Identity();
    root.block<6, 6>(6, 6) = 0.15 * Eigen::Matrix<double, 6, 6>::Identity();
    root(7, 6) = 0.05;
    root(10, 8) = -0.04;
    Emrys::ValueVector<Walking> mean;
    mean << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 1.5, -2.0, 0.5, 0.3, 0.2, -1.0, -0.3, 0.2,
        -1.0;
    return GaussianParams<Walking>{mean, root * root.transpose()};
}

// marginal<>() of a Join's input is a Gaussian over the input, and join() of the two puts them back, exactly at equal
// rotation means ([pose-parts]).
TEST(GroupParts, JoinPutsTheMarginalsOfAJoinsInputsBackTogether)
{
    auto const whole = walking();
    auto const trunk = whole.marginal<Trunk>();
    auto const legs = whole.marginal<Legs>();
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(trunk.space())>, Trunk>);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(legs.space())>, Legs>);
    Eigen::Matrix<double, 12, 12> const p = whole.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::Matrix<double, 9, 9> const legsCov = legs.covarianceLower().template selfadjointView<Eigen::Lower>();
    Eigen::Matrix<double, 9, 9> expectedLegs;
    expectedLegs << p.topLeftCorner<3, 3>(), p.block<3, 6>(0, 6), p.block<6, 3>(6, 0), p.block<6, 6>(6, 6);
    EXPECT_LT((legsCov - expectedLegs).norm(), 1e-15);

    auto const joined = Emrys::join(trunk, legs);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(joined.space())>, Emrys::Join<Trunk, Legs>>);
    EXPECT_LT((joined.mean() - whole.mean()).norm(), 1e-15);
    Eigen::Matrix<double, 12, 12> const cov = joined.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((cov - p).norm(), 1e-13);

    // With legs about another attitude, the rotation's marginal is the trunk's, and the feet's mean moves by their
    // regression on the attitude, as their conditional given the trunk's attitude does to first order.
    auto const legsElsewhere = GaussianParams<Legs>{
        Emrys::ValueVector<Legs>{Emrys::plus<Legs>(
            legs.mean(),
            Emrys::DifferenceVector<Legs>{Emrys::DifferenceVector<Legs>{{0.01, -0.005, 0.008, 0, 0, 0, 0, 0, 0}}}
        )},
        legsCov
    };
    auto const near = Emrys::join(trunk, legsElsewhere);
    Eigen::Matrix<double, 12, 12> const nearCov = near.covarianceLower().template selfadjointView<Eigen::Lower>();
    Eigen::Matrix<double, 6, 6> const trunkPart = nearCov.topLeftCorner<6, 6>();
    Eigen::Matrix<double, 6, 6> const trunkCov = trunk.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((trunkPart - trunkCov).norm(), 1e-15);
    Eigen::Matrix<double, 6, 1> const feet = near.mean().tail<6>();
    Eigen::Matrix<double, 6, 1> const given =
        legsElsewhere.conditional<Attitude>(Eigen::Vector4d{trunk.mean().head<4>()}).mean();
    EXPECT_LT((feet - given).norm(), 1e-3);
    EXPECT_GT((feet - whole.mean().tail<6>()).norm(), 1e-3);
}

// independent() of siblings is their product density over the Composite of their spaces.
TEST(GroupParts, IndependentPutsSiblingsSideBySide)
{
    auto const whole = walking();
    auto const trunk = whole.marginal<Trunk>();
    auto const bias = GaussianParams<Bias>{Eigen::Vector3d{0.1, 0.2, 0.3}, 0.01 * Eigen::Matrix3d::Identity()};
    auto const both = Emrys::independent(trunk, bias);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(both.space())>, Composite<Trunk, Bias>>);
    Eigen::Matrix<double, 10, 1> const mean = both.mean();
    EXPECT_EQ(mean.head<7>(), trunk.mean());
    EXPECT_EQ(mean.tail<3>(), bias.mean());
    Eigen::Matrix<double, 9, 9> const cov = both.covarianceLower().template selfadjointView<Eigen::Lower>();
    Eigen::Matrix<double, 6, 6> const trunkCov = trunk.covarianceLower().template selfadjointView<Eigen::Lower>();
    Eigen::Matrix<double, 6, 6> const trunkPart = cov.topLeftCorner<6, 6>();
    Eigen::Matrix<double, 6, 3> const between = cov.topRightCorner<6, 3>();
    Eigen::Matrix3d const biasPart = cov.bottomRightCorner<3, 3>();
    EXPECT_EQ((trunkPart - trunkCov).norm(), 0.0);
    EXPECT_EQ(between.norm(), 0.0);
    EXPECT_EQ((biasPart - 0.01 * Eigen::Matrix3d::Identity()).norm(), 0.0);
}

}  // namespace
