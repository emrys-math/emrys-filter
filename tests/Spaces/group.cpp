// Lie groups as spaces ([lie-groups]): which spaces satisfy LieGroup; the group members of
// Linear, Periodic, UnitQuaternion, Composite, and Repeated through the free functions of Spaces/Group.h; and
// PoseGroup, the family of a rotation and the vectors it turns, of fixed size, of run-time size, and in the plane
// under a heading in degrees; each group with its differences in its local frame and in its parent frame
// (Emrys::frames), and the carries of either frame, which agree once a covariance is turned between the two.
// checks::checkGroup() checks each group's members against each other; expected values for the poses come from Eigen's
// 4 by 4 homogeneous matrices and its matrix exponential, an implementation independent of the space's.

#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/TagPath.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>
#include <EmrysFilter/Checks/GroupChecks.h>

#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <unsupported/Eigen/MatrixFunctions>

#include <numbers>

using Emrys::block;
using Emrys::Composite;
using Emrys::Degrees360;
using Emrys::DifferenceMatrix;
using Emrys::DifferenceVector;
using Emrys::hasIdentityReset;
using Emrys::isAbelian;
using Emrys::LieGroup;
using Emrys::Linear;
using Emrys::PoseGroup;
using Emrys::RadiansPi;
using Emrys::Repeated;
using Emrys::Rotation;
using Emrys::Space;
using Emrys::UnitQuaternion;
using Emrys::ValueVector;
using Emrys::checks::checkGroup;
namespace frames = Emrys::frames;
namespace carries = Emrys::carries;

namespace
{

struct Attitude : UnitQuaternion<>
{};

struct Velocity : Linear<3>
{};

struct Position : Linear<3>
{};

struct Foot : Linear<3>
{};

struct Feet : Repeated<Foot>
{
    using Repeated::Repeated;
};

struct Bias : Linear<3>
{};

struct Heading : RadiansPi<>
{};

struct Compass : Degrees360<>
{};

struct Place : Linear<2>
{};

struct Pose : PoseGroup<Attitude, Position>
{};

struct Navigation : PoseGroup<Attitude, Velocity, Position>
{};

struct Body : PoseGroup<Attitude, Velocity, Position, Feet>
{
    using PoseGroup::PoseGroup;
};

struct PlanarPose : PoseGroup<Compass, Place>
{};

// A pose with a child: a shin's pose in the body's frame, its knee's rotation and its ankle's position.
struct Knee : UnitQuaternion<>
{};

struct Ankle : Linear<3>
{};

struct Shin : PoseGroup<Knee, Ankle>
{};

struct Robot : PoseGroup<Attitude, Position, Shin>
{};

struct Shins : Repeated<Shin>
{
    using Repeated::Repeated;
};

struct Walker : PoseGroup<Attitude, Position, Shins>
{
    using PoseGroup::PoseGroup;
};

// The same groups with their differences in their parent frames.
struct WorldAttitude : UnitQuaternion<frames::Parent>
{};

struct WorldPose : PoseGroup<WorldAttitude, Position, frames::Parent>
{};

struct WorldPlanarPose : PoseGroup<Compass, Place, frames::Parent>
{};

struct WorldKnee : UnitQuaternion<frames::Parent>
{};

struct WorldShin : PoseGroup<WorldKnee, Ankle, frames::Parent>
{};

struct WorldRobot : PoseGroup<WorldAttitude, Position, WorldShin, frames::Parent>
{};

// A space with a plus() of its own that is not a group: a unit direction would be one.
struct NotAGroup
{
    static constexpr int FixedValueDimension = 1;
    static constexpr int ValueDimensionStep = 0;
    static constexpr int MaxValueDimension = 1;

    [[nodiscard]] static constexpr Eigen::Index
    valueDimension()
    {
        return 1;
    }

    [[nodiscard]] Linear<1>
    difference() const
    {
        return {};
    }

    template <typename X, typename D, Emrys::WritableMatrix Out>
    void
    plus(Eigen::MatrixBase<X> const & x, Eigen::MatrixBase<D> const & d, Out && out) const
    {
        out = x + d;
    }

    template <typename A, typename B, Emrys::WritableMatrix Out>
    void
    minus(Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<B> const & b, Out && out) const
    {
        out = a - b;
    }

    [[maybe_unused]] friend bool
    operator==(NotAGroup const &, NotAGroup const &) = default;
};

static_assert(LieGroup<Linear<3>>);
static_assert(LieGroup<Heading>);
static_assert(LieGroup<UnitQuaternion<>>);
static_assert(LieGroup<Attitude>);
static_assert(LieGroup<Composite<Attitude, Bias>>);
static_assert(LieGroup<Repeated<Attitude>>);
static_assert(LieGroup<Pose>);
static_assert(LieGroup<Body>);
static_assert(LieGroup<Composite<Body, Bias>>);
static_assert(LieGroup<PlanarPose>);
static_assert(Space<NotAGroup> && !LieGroup<NotAGroup>);
static_assert(!LieGroup<Composite<Position, NotAGroup>>);

static_assert(Rotation<Attitude>);
static_assert(Rotation<Compass>);
static_assert(!Rotation<Position>);

static_assert(isAbelian<Composite<Position, Heading>>);
static_assert(!isAbelian<Attitude>);
static_assert(!isAbelian<Composite<Pose, Bias>>);

static_assert(Emrys::GroupFrame<frames::Local> && Emrys::GroupFrame<frames::Parent>);
static_assert(std::is_same_v<Attitude::Frame, frames::Local> && std::is_same_v<Pose::Frame, frames::Local>);
static_assert(std::is_same_v<WorldAttitude::Frame, frames::Parent> && std::is_same_v<WorldPose::Frame, frames::Parent>);
static_assert(LieGroup<WorldRobot> && LieGroup<Composite<WorldPose, Attitude, Bias>>);
static_assert(std::is_same_v<
              Emrys::internal::PoseCompositeOf<WorldAttitude, Position, frames::Parent>,
              Composite<WorldAttitude, Position>>);

static_assert(Space<Body> && !hasIdentityReset<Body>);
static_assert(std::is_empty_v<Navigation>);
static_assert(Emrys::valueDimensionAtCompileTime<Navigation> == 10);
static_assert(Emrys::valueDimensionAtCompileTime<Emrys::DifferenceSpace<Navigation>> == 9);
static_assert(Emrys::valueDimensionAtCompileTime<Body> == Eigen::Dynamic);

constexpr double tolerance = 1e-12;

// The 4 by 4 homogeneous matrix of a pose value (x, y, z, w, p).
Eigen::Matrix4d
homogeneous(Eigen::Matrix<double, 7, 1> const & x)
{
    Eigen::Matrix4d result = Eigen::Matrix4d::Identity();
    result.topLeftCorner<3, 3>() = Eigen::Quaterniond{x(3), x(0), x(1), x(2)}.toRotationMatrix();
    result.topRightCorner<3, 1>() = x.tail<3>();
    return result;
}

// The 4 by 4 matrix of the Lie algebra element of a pose difference (phi, rho).
Eigen::Matrix4d
hat(Eigen::Matrix<double, 6, 1> const & d)
{
    Eigen::Matrix4d result = Eigen::Matrix4d::Zero();
    result.topLeftCorner<3, 3>() << 0, -d(2), d(1), d(2), 0, -d(0), -d(1), d(0), 0;
    result.topRightCorner<3, 1>() = d.tail<3>();
    return result;
}

Eigen::Matrix<double, 7, 1>
somePose(double scale)
{
    Eigen::Matrix<double, 7, 1> x;
    x.head<4>() = UnitQuaternion<>::exp(scale * Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs();
    x.tail<3>() = scale * Eigen::Vector3d{1.5, -2.0, 0.5};
    return x;
}

TEST(Group, AdditiveGroupsComposeByAddition)
{
    Eigen::Vector3d const a{1, 2, 3};
    Eigen::Vector3d const b{0.5, -1, 4};
    EXPECT_TRUE(Emrys::compose<Position>(a, b).isApprox(a + b));
    EXPECT_TRUE(Emrys::inverse<Position>(a).isApprox(-a));
    EXPECT_TRUE(Emrys::identity<Position>().isZero());
    EXPECT_TRUE(Emrys::exp<Position>(a).isApprox(a));
    EXPECT_TRUE(Emrys::adjoint<Position>(a).isIdentity());
    EXPECT_LT(checkGroup(Position{}, a, b, Eigen::Vector3d{0.1, 0.2, -0.3}).largestResidual(), tolerance);

    // A heading wraps: 3 rad and 1 rad compose to 4 - 2 pi.
    Eigen::Matrix<double, 1, 1> const three{3.0};
    Eigen::Matrix<double, 1, 1> const one{1.0};
    EXPECT_NEAR(Emrys::compose<Heading>(three, one)(0), 4.0 - 2 * std::numbers::pi, tolerance);
    EXPECT_LT(checkGroup(Heading{}, three, one, Eigen::Matrix<double, 1, 1>{0.7}).largestResidual(), tolerance);
}

TEST(Group, UnitQuaternionIsAGroup)
{
    Eigen::Vector4d const a = UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs();
    Eigen::Vector4d const b = UnitQuaternion<>::exp(Eigen::Vector3d{-1.1, 0.3, 0.2}).coeffs();
    Eigen::Vector3d const d{0.3, 0.5, -0.4};
    EXPECT_LT(checkGroup(Attitude{}, a, b, d).largestResidual(), tolerance);
    Eigen::Quaterniond const product = Eigen::Quaterniond{a} * Eigen::Quaterniond{b};
    EXPECT_TRUE(Emrys::compose<Attitude>(a, b).isApprox(product.coeffs()));
    EXPECT_TRUE(Emrys::adjoint<Attitude>(a).isApprox(Eigen::Quaterniond{a}.toRotationMatrix()));
    EXPECT_LT((Emrys::log<Attitude>(Emrys::exp<Attitude>(d)) - d).norm(), 1e-14);
}

TEST(Group, CompositeIsAGroupBlockByBlock)
{
    using State = Composite<Attitude, Bias>;
    Eigen::Matrix<double, 7, 1> a;
    a << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 1, 2, 3;
    Eigen::Matrix<double, 7, 1> b;
    b << UnitQuaternion<>::exp(Eigen::Vector3d{-1.1, 0.3, 0.2}).coeffs(), -1, 0.5, 2;
    Eigen::Matrix<double, 6, 1> d;
    d << 0.3, 0.5, -0.4, 0.1, 0.2, 0.3;
    EXPECT_LT(checkGroup(State{}, a, b, d).largestResidual(), tolerance);
    DifferenceMatrix<State> const ad = Emrys::adjoint<State>(a);
    EXPECT_TRUE(ad.bottomRightCorner(3, 3).isIdentity());
    EXPECT_TRUE(ad.topRightCorner(3, 3).isZero());
}

TEST(Group, PoseMatchesHomogeneousMatrices)
{
    auto const a = somePose(1.0);
    auto const b = somePose(-0.6);
    Eigen::Matrix<double, 6, 1> d;
    d << 0.3, 0.5, -0.4, 1.0, -2.0, 0.7;

    EXPECT_TRUE(homogeneous(Emrys::compose<Pose>(a, b)).isApprox(homogeneous(a) * homogeneous(b), 1e-12));
    EXPECT_TRUE(homogeneous(Emrys::inverse<Pose>(a)).isApprox(homogeneous(a).inverse(), 1e-12));
    EXPECT_TRUE(homogeneous(Emrys::exp<Pose>(d)).isApprox(hat(d).exp(), 1e-12));
    EXPECT_TRUE(homogeneous(Emrys::plus<Pose>(a, d)).isApprox(homogeneous(a) * hat(d).exp(), 1e-12));
    // Ad_a d is the element whose matrix is a hat(d) a^-1.
    Eigen::Matrix<double, 6, 1> const turned = Emrys::adjoint<Pose>(a) * d;
    EXPECT_TRUE(hat(turned).isApprox(homogeneous(a) * hat(d) * homogeneous(a).inverse(), 1e-12));
    EXPECT_LT(checkGroup(Pose{}, a, b, d).largestResidual(), 1e-11);

    // A position's difference is a step in the local frame: a step in it alone moves the position by R times it.
    Eigen::Matrix<double, 6, 1> alone = Eigen::Matrix<double, 6, 1>::Zero();
    alone.tail<3>() << 0.1, 0.2, 0.3;
    Eigen::Matrix<double, 7, 1> const moved = Emrys::plus<Pose>(a, alone);
    EXPECT_TRUE(moved.head<4>().isApprox(a.head<4>()));
    EXPECT_TRUE(
        (moved.tail<3>() - a.tail<3>()).isApprox(Eigen::Quaterniond{a(3), a(0), a(1), a(2)} * alone.tail<3>().eval())
    );
}

TEST(Group, ResetJacobianIsTheRightJacobian)
{
    auto const x = somePose(1.0);
    Eigen::Matrix<double, 6, 1> d;
    d << 0.3, 0.5, -0.4, 1.0, -2.0, 0.7;
    // By differences of plus() and minus(), as the reset is defined [covariance-reset].
    Eigen::Matrix<double, 7, 1> const moved = Emrys::plus<Pose>(x, d);
    Eigen::Matrix<double, 6, 6> numeric;
    double const h = 1e-6;
    for (int k = 0; k < 6; ++k)
    {
        Eigen::Matrix<double, 6, 1> up = d;
        Eigen::Matrix<double, 6, 1> down = d;
        up(k) += h;
        down(k) -= h;
        numeric.col(k) = (Emrys::minus<Pose>(Emrys::plus<Pose>(x, up), moved)
                          - Emrys::minus<Pose>(Emrys::plus<Pose>(x, down), moved))
                       / (2 * h);
    }
    Eigen::Matrix<double, 6, 6> const reset = Emrys::resetJacobian(Pose{}, x, d);
    EXPECT_TRUE(reset.isApprox(numeric, 1e-8));
    EXPECT_TRUE(reset.isApprox(Emrys::rightJacobian<Pose>(d)));
    EXPECT_TRUE(Emrys::leftJacobian<Pose>(d).isApprox(Emrys::rightJacobian<Pose>((-d).eval())));
}

TEST(Group, ClosedRightJacobianAgreesWithTheQuadrature)
{
    // Steps from below the series' threshold to most of a turn, under a quaternion and under a heading in degrees.
    for (double const scale : {1e-5, 0.05, 0.3, 1.0, 2.5})
    {
        Eigen::Matrix<double, 9, 1> d;
        d << 0.3, 0.5, -0.4, 1.0, -2.0, 0.7, -0.6, 0.2, 1.5;
        d.head<3>() *= scale;
        Eigen::Matrix<double, 9, 9> closed;
        Eigen::Matrix<double, 9, 9> integrated;
        Navigation{}.closedRightJacobian(d, closed);
        Navigation{}.integratedRightJacobian(d, integrated);
        EXPECT_LT((closed - integrated).cwiseAbs().maxCoeff(), 1e-12) << "scale " << scale;

        Eigen::Vector3d planar{57.0 * scale, 0.4, -0.2};
        Eigen::Matrix3d closedPlanar;
        Eigen::Matrix3d integratedPlanar;
        PlanarPose{}.closedRightJacobian(planar, closedPlanar);
        PlanarPose{}.integratedRightJacobian(planar, integratedPlanar);
        EXPECT_LT((closedPlanar - integratedPlanar).cwiseAbs().maxCoeff(), 1e-12) << "scale " << scale;
    }
}

// A child's group is its own: the tree's product, inverse, plus, adjoint, and right Jacobian are the parent's on its
// rotation and vectors and the child's on the child, which the rotation does not turn ([pose-groups]).
TEST(Group, APoseWithAChildIsTheProductOfItsNodes)
{
    Eigen::Matrix<double, 14, 1> a;
    a << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 1, 2, 3,
        UnitQuaternion<>::exp(Eigen::Vector3d{-0.3, 0.2, 0.5}).coeffs(), 0.1, -0.2, -0.5;
    Eigen::Matrix<double, 14, 1> b;
    b << UnitQuaternion<>::exp(Eigen::Vector3d{-1.1, 0.3, 0.2}).coeffs(), 0.2, -0.4, 1,
        UnitQuaternion<>::exp(Eigen::Vector3d{0.6, 0.1, -0.4}).coeffs(), -0.3, 0.4, 0.2;
    Eigen::Matrix<double, 12, 1> d;
    d << 0.3, 0.5, -0.4, 1.0, -2.0, 0.7, -0.2, 0.1, 0.3, 0.5, 0.4, -0.6;
    EXPECT_LT(checkGroup(Robot{}, a, b, d).largestResidual(), 1e-11);
    EXPECT_EQ(Robot{}.vectorCount(), 1);

    Eigen::Matrix<double, 7, 1> parentA = a.head<7>();
    Eigen::Matrix<double, 7, 1> parentB = b.head<7>();
    Eigen::Matrix<double, 7, 1> childA = a.tail<7>();
    Eigen::Matrix<double, 7, 1> childB = b.tail<7>();
    Eigen::Matrix<double, 14, 1> const product = Emrys::compose<Robot>(a, b);
    EXPECT_TRUE(product.head<7>().isApprox(Emrys::compose<Pose>(parentA, parentB)));
    EXPECT_TRUE(product.tail<7>().isApprox(Emrys::compose<Shin>(childA, childB)));
    Eigen::Matrix<double, 14, 1> const moved = Emrys::plus<Robot>(a, d);
    EXPECT_TRUE(moved.head<7>().isApprox(Emrys::plus<Pose>(parentA, d.head<6>().eval())));
    EXPECT_TRUE(moved.tail<7>().isApprox(Emrys::plus<Shin>(childA, d.tail<6>().eval())));

    DifferenceMatrix<Robot> const ad = Emrys::adjoint<Robot>(a);
    Eigen::Matrix<double, 6, 6> const parentAdjoint = ad.topLeftCorner<6, 6>();
    Eigen::Matrix<double, 6, 6> const childAdjoint = ad.bottomRightCorner<6, 6>();
    Eigen::Matrix<double, 6, 6> const above = ad.topRightCorner<6, 6>();
    Eigen::Matrix<double, 6, 6> const below = ad.bottomLeftCorner<6, 6>();
    EXPECT_TRUE(parentAdjoint.isApprox(Emrys::adjoint<Pose>(parentA)));
    EXPECT_TRUE(childAdjoint.isApprox(Emrys::adjoint<Shin>(childA)));
    EXPECT_TRUE(above.isZero());
    EXPECT_TRUE(below.isZero());

    Eigen::Matrix<double, 12, 12> closed;
    Eigen::Matrix<double, 12, 12> integrated;
    Robot{}.closedRightJacobian(d, closed);
    Robot{}.integratedRightJacobian(d, integrated);
    EXPECT_LT((closed - integrated).cwiseAbs().maxCoeff(), 1e-12);
    Eigen::Matrix<double, 6, 6> const childJacobian = closed.bottomRightCorner<6, 6>();
    EXPECT_TRUE(childJacobian.isApprox(Emrys::rightJacobian<Shin>(d.tail<6>().eval())));
}

// Children of run-time count: a Repeated of child poses.
TEST(Group, APoseWithARepeatedChild)
{
    auto const space = Walker{Attitude{}, Position{}, Shins{Shin{}, 2}};
    ASSERT_EQ(valueDimension(space), 21);
    ASSERT_EQ(differenceDimension(space), 18);
    EXPECT_EQ(space.vectorCount(), 1);
    Eigen::VectorXd a(21);
    a << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 1, 2, 3,
        UnitQuaternion<>::exp(Eigen::Vector3d{-0.3, 0.2, 0.5}).coeffs(), 0.1, -0.2, -0.5,
        UnitQuaternion<>::exp(Eigen::Vector3d{0.2, 0.1, -0.3}).coeffs(), -0.1, 0.2, -0.5;
    Eigen::VectorXd b(21);
    b << UnitQuaternion<>::exp(Eigen::Vector3d{-1.1, 0.3, 0.2}).coeffs(), 0.2, -0.4, 1,
        UnitQuaternion<>::exp(Eigen::Vector3d{0.6, 0.1, -0.4}).coeffs(), -0.3, 0.4, 0.2,
        UnitQuaternion<>::exp(Eigen::Vector3d{-0.5, 0.3, 0.1}).coeffs(), 0.3, 0.1, -0.4;
    Eigen::VectorXd const d = Eigen::VectorXd::LinSpaced(18, -0.5, 0.6);
    EXPECT_LT(checkGroup(space, a, b, d).largestResidual(), 1e-11);
    Eigen::Matrix<double, 7, 1> const secondShin = a.tail<7>();
    EXPECT_TRUE(Emrys::plus(space, a, d).tail<7>().isApprox(Emrys::plus<Shin>(secondShin, d.tail<6>().eval())));
}

TEST(Group, RunTimeSizedGroup)
{
    auto const space = Body{Attitude{}, Velocity{}, Position{}, Feet{Foot{}, 2}};
    ASSERT_EQ(valueDimension(space), 16);
    ASSERT_EQ(differenceDimension(space), 15);
    Eigen::VectorXd a(16);
    a << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 1, 2, 3, -1, 0.5, 2, 0.3, 0.1, -0.2, 4, 5, 6;
    Eigen::VectorXd b(16);
    b << UnitQuaternion<>::exp(Eigen::Vector3d{-1.1, 0.3, 0.2}).coeffs(), 0.2, -0.4, 1, 2, 2, -3, 1, 1, 1, -2, 0, 3;
    Eigen::VectorXd const d = Eigen::VectorXd::LinSpaced(15, -0.5, 0.6);
    EXPECT_LT(checkGroup(space, a, b, d).largestResidual(), 1e-11);
    // At a zero difference, where the attitude's exp() and log() take their small-angle branches.
    EXPECT_LT(checkGroup(space, a, b, Eigen::VectorXd::Zero(15)).largestResidual(), 1e-11);
    // A group with no coordinates has nothing to check.
    Eigen::VectorXd const none(0);
    EXPECT_EQ(checkGroup(Feet{Foot{}, 0}, none, none, none).largestResidual(), 0);

    // The second foot by its path, and its part of a difference.
    EXPECT_TRUE(block<Feet>(space, a, 1).isApprox(Eigen::Vector3d{4, 5, 6}));
    EXPECT_EQ(Emrys::diffIdx<Feet>(space, 1).first(), 12);

    // Each foot is turned as the position is: the pose of the attitude and one foot agrees with the whole.
    struct FootPose : PoseGroup<Attitude, Foot>
    {};

    Eigen::Matrix<double, 7, 1> footA;
    footA << a.head<4>(), a.tail<3>();
    Eigen::Matrix<double, 6, 1> footD;
    footD << d.head<3>(), d.tail<3>();
    Eigen::VectorXd const moved = Emrys::plus(space, a, d);
    EXPECT_TRUE(moved.tail<3>().isApprox(Emrys::plus<FootPose>(footA, footD).tail<3>()));
}

TEST(Group, PlanarPoseUnderAHeadingInDegrees)
{
    Eigen::Vector3d const a{30.0, 1.0, 2.0};
    Eigen::Vector3d const b{100.0, -0.5, 0.3};
    Eigen::Vector3d const d{20.0, 0.4, -0.2};
    EXPECT_LT(checkGroup(PlanarPose{}, a, b, d).largestResidual(), 1e-11);

    double const radians = 30.0 * std::numbers::pi / 180.0;
    Eigen::Rotation2Dd const turn{radians};
    Eigen::Vector3d const product = Emrys::compose<PlanarPose>(a, b);
    EXPECT_NEAR(product(0), 130.0, tolerance);
    EXPECT_TRUE(product.tail<2>().isApprox(a.tail<2>() + turn * b.tail<2>().eval()));
    // The heading's row of the adjoint is in degrees: a degree of turn at a moves the parent-frame step by
    // -[1]x p, per radian.
    DifferenceMatrix<PlanarPose> const ad = Emrys::adjoint<PlanarPose>(a);
    EXPECT_NEAR(ad(1, 0), a(2) * std::numbers::pi / 180.0, tolerance);
    EXPECT_NEAR(ad(2, 0), -a(1) * std::numbers::pi / 180.0, tolerance);
}

// The reset Jacobian of \a S at \a x and the step \a d by central differences of plus() and minus(), as the reset is
// defined [covariance-reset].
template <typename S, typename X, typename D>
Eigen::MatrixXd
numericReset(X const & x, D const & d)
{
    ValueVector<S> const moved = Emrys::plus<S>(x, d);
    Eigen::Index const n = d.size();
    Eigen::MatrixXd result(n, n);
    double const h = 1e-6;
    for (Eigen::Index k = 0; k < n; ++k)
    {
        DifferenceVector<S> up = d;
        DifferenceVector<S> down = d;
        up(k) += h;
        down(k) -= h;
        result.col(k) =
            (Emrys::minus<S>(Emrys::plus<S>(x, up), moved) - Emrys::minus<S>(Emrys::plus<S>(x, down), moved)) / (2 * h);
    }
    return result;
}

TEST(Group, ParentFrameAttitudeStepsOnTheLeft)
{
    Eigen::Vector4d const a = UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs();
    Eigen::Vector4d const b = UnitQuaternion<>::exp(Eigen::Vector3d{-1.1, 0.3, 0.2}).coeffs();
    Eigen::Vector3d const d{0.3, 0.5, -0.4};
    EXPECT_LT(checkGroup(WorldAttitude{}, a, b, d).largestResidual(), tolerance);
    Eigen::Quaterniond const moved = UnitQuaternion<>::exp(d) * Eigen::Quaterniond{a};
    EXPECT_TRUE(Emrys::plus<WorldAttitude>(a, d).isApprox(moved.coeffs()));
    EXPECT_TRUE(Emrys::minus<WorldAttitude>(Emrys::plus<WorldAttitude>(a, d), a).isApprox(d));
    // The product, exponential, and adjoint are the group's whatever the frame.
    EXPECT_TRUE(Emrys::compose<WorldAttitude>(a, b).isApprox(Emrys::compose<Attitude>(a, b)));
    EXPECT_TRUE(Emrys::adjoint<WorldAttitude>(a).isApprox(Emrys::adjoint<Attitude>(a)));
    // The reset Jacobian is the left Jacobian.
    Eigen::Matrix3d const reset = Emrys::resetJacobian(WorldAttitude{}, a, d);
    EXPECT_TRUE(reset.isApprox(numericReset<WorldAttitude>(a, d), 1e-8));
    EXPECT_TRUE(reset.isApprox(Emrys::leftJacobian<Attitude>(d)));
}

TEST(Group, ParentFramePoseMatchesHomogeneousMatrices)
{
    auto const a = somePose(1.0);
    auto const b = somePose(-0.6);
    Eigen::Matrix<double, 6, 1> d;
    d << 0.3, 0.5, -0.4, 1.0, -2.0, 0.7;
    EXPECT_TRUE(homogeneous(Emrys::plus<WorldPose>(a, d)).isApprox(hat(d).exp() * homogeneous(a), 1e-12));
    EXPECT_TRUE(Emrys::minus<WorldPose>(Emrys::plus<WorldPose>(a, d), a).isApprox(d, 1e-12));
    EXPECT_LT(checkGroup(WorldPose{}, a, b, d).largestResidual(), 1e-11);

    // A position's difference is a step in the parent frame: a step in it alone moves the position by itself.
    Eigen::Matrix<double, 6, 1> alone = Eigen::Matrix<double, 6, 1>::Zero();
    alone.tail<3>() << 0.1, 0.2, 0.3;
    Eigen::Matrix<double, 7, 1> const moved = Emrys::plus<WorldPose>(a, alone);
    EXPECT_TRUE(moved.head<4>().isApprox(a.head<4>()));
    EXPECT_TRUE((moved.tail<3>() - a.tail<3>()).isApprox(alone.tail<3>()));

    // The reset Jacobian is the left Jacobian, and a difference in one frame is the adjoint of the other's.
    Eigen::Matrix<double, 6, 6> const reset = Emrys::resetJacobian(WorldPose{}, a, d);
    EXPECT_TRUE(reset.isApprox(numericReset<WorldPose>(a, d), 1e-8));
    EXPECT_TRUE(reset.isApprox(Emrys::leftJacobian<Pose>(d)));
    Eigen::Matrix<double, 7, 1> const local = Emrys::plus<Pose>(a, d);
    Eigen::Matrix<double, 6, 1> const turned = Emrys::adjoint<Pose>(a) * d;
    EXPECT_TRUE(Emrys::plus<WorldPose>(a, turned).isApprox(local, 1e-12));
}

TEST(Group, ParentFramePlanarPoseAndChildren)
{
    Eigen::Vector3d const a{30.0, 1.0, 2.0};
    Eigen::Vector3d const b{100.0, -0.5, 0.3};
    Eigen::Vector3d const d{20.0, 0.4, -0.2};
    EXPECT_LT(checkGroup(WorldPlanarPose{}, a, b, d).largestResidual(), 1e-11);
    EXPECT_TRUE(Emrys::resetJacobian(WorldPlanarPose{}, a, d).isApprox(numericReset<WorldPlanarPose>(a, d), 1e-7));

    Eigen::Matrix<double, 14, 1> x;
    x << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 1, 2, 3,
        UnitQuaternion<>::exp(Eigen::Vector3d{-0.3, 0.2, 0.5}).coeffs(), 0.1, -0.2, -0.5;
    Eigen::Matrix<double, 14, 1> y;
    y << UnitQuaternion<>::exp(Eigen::Vector3d{-1.1, 0.3, 0.2}).coeffs(), 0.2, -0.4, 1,
        UnitQuaternion<>::exp(Eigen::Vector3d{0.6, 0.1, -0.4}).coeffs(), -0.3, 0.4, 0.2;
    Eigen::Matrix<double, 12, 1> step;
    step << 0.3, 0.5, -0.4, 1.0, -2.0, 0.7, -0.2, 0.1, 0.3, 0.5, 0.4, -0.6;
    EXPECT_LT(checkGroup(WorldRobot{}, x, y, step).largestResidual(), 1e-11);
    EXPECT_TRUE(Emrys::resetJacobian(WorldRobot{}, x, step).isApprox(numericReset<WorldRobot>(x, step), 1e-8));

    // A Composite takes each block in its own frame.
    using Mixed = Composite<WorldAttitude, Attitude, Bias>;
    Eigen::Matrix<double, 11, 1> m;
    m << x.head<4>(), y.head<4>(), 1, 2, 3;
    Eigen::Matrix<double, 11, 1> n;
    n << y.head<4>(), x.head<4>(), -1, 0.5, 2;
    Eigen::Matrix<double, 9, 1> e;
    e << 0.3, 0.5, -0.4, -0.2, 0.1, 0.3, 0.1, 0.2, 0.3;
    EXPECT_LT(checkGroup(Mixed{}, m, n, e).largestResidual(), tolerance);
}

// Each carry keeps the same distribution in either frame: carried in one frame and turned to the other at the new mean,
// by its adjoint, a covariance is the one carried in the other frame.
TEST(Group, CarriesAgreeInEitherFrame)
{
    auto const x = somePose(1.0);
    Eigen::Matrix<double, 6, 1> d;
    d << 0.3, 0.5, -0.4, 1.0, -2.0, 0.7;
    Eigen::Matrix<double, 6, 6> square = Eigen::Matrix<double, 6, 6>::Random();
    Eigen::Matrix<double, 6, 6> const local = square * square.transpose() + Eigen::Matrix<double, 6, 6>::Identity();
    Eigen::Matrix<double, 6, 6> const turn = Emrys::adjoint<Pose>(x);
    Eigen::Matrix<double, 6, 6> const parent = turn * local * turn.transpose();
    // The same move of the mean in each frame.
    Eigen::Matrix<double, 7, 1> const moved = Emrys::plus<Pose>(x, d);
    Eigen::Matrix<double, 6, 1> const parentStep = turn * d;
    ASSERT_TRUE(Emrys::plus<WorldPose>(x, parentStep).isApprox(moved, 1e-12));
    Eigen::Matrix<double, 6, 6> const turnMoved = Emrys::adjoint<Pose>(moved);

    auto const agree = [&](auto carry) {
        Eigen::Matrix<double, 6, 6> inLocal = local;
        Eigen::Matrix<double, 6, 6> inParent = parent;
        Emrys::carryCovariance(carry, Pose{}, x, d, inLocal);
        Emrys::carryCovariance(carry, WorldPose{}, x, parentStep, inParent);
        return (turnMoved * inLocal * turnMoved.transpose()).isApprox(inParent, 1e-10);
    };
    EXPECT_TRUE(agree(carries::reset()));
    EXPECT_TRUE(agree(carries::local()));
    EXPECT_TRUE(agree(carries::parent()));

    // The carry of the space's own frame is the identity, and the other is the adjoint of the step.
    static_assert(Emrys::internal::carriesNothing<carries::Parent, WorldPose>);
    static_assert(!Emrys::internal::carriesNothing<carries::Local, WorldPose>);
    static_assert(Emrys::internal::carriesNothing<carries::Local, Pose>);
    static_assert(!Emrys::internal::carriesNothing<carries::Local, Composite<Pose, WorldPose>>);
    static_assert(Emrys::internal::carriesNothing<carries::Parent, Composite<Position, Heading>>);
    Eigen::Matrix<double, 6, 6> const g = Emrys::internal::carryJacobian<carries::Local>(WorldPose{}, x, parentStep);
    EXPECT_TRUE(g.isApprox(Emrys::adjoint<Pose>(Emrys::exp<Pose>(parentStep))));
}

}  // namespace

// The reset Jacobian of a Composite of groups, as a pose's chart gives a child, is each block's own on the diagonal:
// the attitude's right Jacobian and the identity of the linear block.
TEST(Group, ACompositeOfGroupsResetsEachBlock)
{
    using Pair = Composite<Attitude, Position>;
    ValueVector<Pair> x;
    x << Eigen::Quaterniond{Eigen::AngleAxisd{0.4, Eigen::Vector3d::UnitY()}}.coeffs(), 1.0, -2.0, 0.5;
    DifferenceVector<Pair> d;
    d << 0.2, -0.1, 0.3, 0.5, 0.4, -0.6;
    DifferenceMatrix<Pair> reset;
    Emrys::internal::groupResetJacobianInto(Pair{}, x, d, reset);
    DifferenceMatrix<Pair> expected = DifferenceMatrix<Pair>::Zero();
    expected.topLeftCorner<3, 3>() = Emrys::rightJacobian<Attitude>(d.head<3>().eval());
    expected.bottomRightCorner<3, 3>().setIdentity();
    EXPECT_TRUE(reset.isApprox(expected));
}
