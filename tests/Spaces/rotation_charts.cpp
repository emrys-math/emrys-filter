// The charts of a rotation's differences of Spaces/RotationCharts.h ([rotation-charts]): the
// generating functions of each family and the aliases that make two spellings of one chart one type; a
// UnitQuaternion's chart maps, whose closed forms for Cayley<1>, Cayley<2>, and the rotation vector match the generic
// path that a chart written from scratch takes; plus() and minus() in a chart, the reset Jacobian against central
// differences of plus() and minus() in either frame, for a UnitQuaternion and a PoseGroup it heads; the pose's step of
// Barfoot, Forbes, and D'Eleuterio (2021); the adjoint relating the frames in a chart; and a Kalman filter in a chart.
// Expected values of the charts' vectors come from Eigen's AngleAxis and the published generating functions.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/RotationCharts.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/TagPath.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include <Eigen/Geometry>

#include <array>
#include <cmath>
#include <type_traits>

using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::minus;
using Emrys::plus;
using Emrys::PoseGroup;
using Emrys::RotationChart;
using Emrys::UnitQuaternion;

namespace charts = Emrys::charts;
namespace frames = Emrys::frames;
namespace methods = Emrys::methods;

namespace
{

// Charts written from scratch with the built-in charts' functions, which take the generic path.
struct GenericRotationVector : charts::RotationVector
{};

struct GenericGibbs : charts::Cayley<1>
{};

struct GenericModified : charts::Cayley<2>
{};

static_assert(RotationChart<charts::RotationVector>);
static_assert(RotationChart<charts::Cayley<3>>);
static_assert(RotationChart<charts::GeneralizedRodrigues<0.5>>);
static_assert(RotationChart<GenericGibbs>);
static_assert(!RotationChart<int>);
static_assert(std::is_same_v<charts::GeneralizedRodrigues<0.0>, charts::Cayley<1>>);
static_assert(std::is_same_v<charts::GeneralizedRodrigues<1.0>, charts::Cayley<2>>);
static_assert(std::is_same_v<
              UnitQuaternion<frames::Local, charts::GeneralizedRodrigues<1.0>>,
              UnitQuaternion<frames::Local, charts::Cayley<2>>>);
static_assert(std::is_same_v<UnitQuaternion<>::Chart, charts::RotationVector>);

Eigen::Vector3d const axis = Eigen::Vector3d{1.0, -2.0, 0.5}.normalized();

// Chart vectors from small to well past a half radian, and one near a half turn.
std::array<Eigen::Vector3d, 4> const steps{
    Eigen::Vector3d{2e-5, -1e-5, 3e-5},
    Eigen::Vector3d{0.1, -0.2, 0.05},
    Eigen::Vector3d{0.7, 0.4, -0.9},
    Eigen::Vector3d{-1.1, 0.3, 0.6},
};

Eigen::Quaterniond const turned{Eigen::AngleAxisd{0.8, Eigen::Vector3d{0.3, 0.9, -0.2}.normalized()}};

template <typename Chart>
using Attitude = UnitQuaternion<frames::Local, Chart>;

template <typename Chart>
using ParentAttitude = UnitQuaternion<frames::Parent, Chart>;

double
largest(Eigen::MatrixXd const & m)
{
    return m.cwiseAbs().maxCoeff();
}

// Each family's generating function: angle() inverts generating(), and the two derivatives match central
// differences.
template <typename Chart>
void
expectConsistentGenerating()
{
    for (double const angle : {1e-3, 0.4, 1.3, 2.6})
    {
        EXPECT_NEAR(Chart::angle(Chart::generating(angle)), angle, 1e-14) << angle;
        double const h = 1e-6;
        EXPECT_NEAR(
            Chart::generatingDerivative(angle),
            (Chart::generating(angle + h) - Chart::generating(angle - h)) / (2 * h),
            1e-8
        ) << angle;
        EXPECT_NEAR(
            Chart::generatingSecondDerivative(angle),
            (Chart::generatingDerivative(angle + h) - Chart::generatingDerivative(angle - h)) / (2 * h),
            1e-7
        ) << angle;
    }
    EXPECT_NEAR(Chart::generatingDerivative(0.0), 1.0, 1e-15);
}

TEST(RotationCharts, GeneratingFunctionsAreConsistent)
{
    expectConsistentGenerating<charts::RotationVector>();
    expectConsistentGenerating<charts::Cayley<1>>();
    expectConsistentGenerating<charts::Cayley<2>>();
    expectConsistentGenerating<charts::Cayley<5>>();
    expectConsistentGenerating<charts::GeneralizedRodrigues<0.5>>();
    expectConsistentGenerating<charts::GeneralizedRodrigues<2.0>>();
}

// The second family at a = 0 and a = 1 is the first at m = 1 and m = 2, function by function.
TEST(RotationCharts, GeneralizedRodriguesMeetsCayleyAtZeroAndOne)
{
    using Zero = Emrys::internal::GeneralizedRodriguesChart<0.0>;
    using One = Emrys::internal::GeneralizedRodriguesChart<1.0>;
    for (double const angle : {0.3, 1.7, 2.9})
    {
        EXPECT_NEAR(Zero::generating(angle), charts::Cayley<1>::generating(angle), 1e-14);
        EXPECT_NEAR(One::generating(angle), charts::Cayley<2>::generating(angle), 1e-14);
        EXPECT_NEAR(Zero::generatingDerivative(angle), charts::Cayley<1>::generatingDerivative(angle), 1e-13);
        EXPECT_NEAR(One::generatingDerivative(angle), charts::Cayley<2>::generatingDerivative(angle), 1e-14);
        EXPECT_NEAR(
            Zero::generatingSecondDerivative(angle),
            charts::Cayley<1>::generatingSecondDerivative(angle),
            1e-12
        );
        EXPECT_NEAR(
            One::generatingSecondDerivative(angle),
            charts::Cayley<2>::generatingSecondDerivative(angle),
            1e-14
        );
        double const norm = Zero::generating(angle);
        EXPECT_NEAR(Zero::angle(norm), charts::Cayley<1>::angle(norm), 1e-14);
    }
}

// The chart's vector of a rotation by an angle about an axis is the generating function of the angle along the axis:
// the Gibbs vector 2 tan(theta / 2), the modified Rodrigues parameters 4 tan(theta / 4), and the second family's
// f sin(theta / 2) / (a + cos(theta / 2)).
TEST(RotationCharts, ChartVectorIsTheGeneratingFunctionAlongTheAxis)
{
    double const angle = 1.1;
    Eigen::Quaterniond const q{Eigen::AngleAxisd{angle, axis}};
    EXPECT_LT((Attitude<charts::Cayley<1>>::chartOf(q) - 2 * std::tan(angle / 2) * axis).norm(), 1e-15);
    EXPECT_LT((Attitude<charts::Cayley<2>>::chartOf(q) - 4 * std::tan(angle / 4) * axis).norm(), 1e-15);
    EXPECT_LT((Attitude<charts::Cayley<3>>::chartOf(q) - 6 * std::tan(angle / 6) * axis).norm(), 1e-15);
    double const a = 0.5;
    double const f = 2 * (a + 1);
    Eigen::Vector3d const expected = f * std::sin(angle / 2) / (a + std::cos(angle / 2)) * axis;
    EXPECT_LT((Attitude<charts::GeneralizedRodrigues<0.5>>::chartOf(q) - expected).norm(), 1e-15);
    // q and -q are one rotation and one vector.
    EXPECT_LT(
        (Attitude<charts::Cayley<2>>::chartOf(Eigen::Quaterniond{-q.coeffs()})
         - Attitude<charts::Cayley<2>>::chartOf(q))
            .norm(),
        1e-15
    );
}

// The closed forms of Built and the generic path of Generic, the same chart, agree map by map, at the
// zero step too.
template <typename Built, typename Generic>
void
expectClosedFormsMatchGeneric(double tolerance)
{
    using B = Attitude<Built>;
    using G = Attitude<Generic>;
    Eigen::Vector3d const rho{0.4, -1.2, 0.7};
    for (Eigen::Vector3d const & d : steps)
    {
        EXPECT_LT((B::chartRotation(d).coeffs() - G::chartRotation(d).coeffs()).norm(), 1e-15) << d.transpose();
        Eigen::Quaterniond const q = turned * B::chartRotation(d);
        EXPECT_LT((B::chartOf(q) - G::chartOf(q)).norm(), 1e-14) << d.transpose();
        EXPECT_LT(largest(B::chartRightJacobian(d) - G::chartRightJacobian(d)), 1e-14) << d.transpose();
        EXPECT_LT(largest(B::chartActionRightJacobian(d, rho) - G::chartActionRightJacobian(d, rho)), tolerance)
            << d.transpose();
    }
    // At the zero step the generic path's chart has no second derivative, as every chart's is odd.
    Eigen::Vector3d const zero = Eigen::Vector3d::Zero();
    EXPECT_LT(largest(B::chartActionRightJacobian(zero, rho) - G::chartActionRightJacobian(zero, rho)), tolerance);
}

TEST(RotationCharts, ClosedFormsMatchTheGenericPath)
{
    expectClosedFormsMatchGeneric<charts::RotationVector, GenericRotationVector>(1e-14);
    expectClosedFormsMatchGeneric<charts::Cayley<1>, GenericGibbs>(1e-12);
    expectClosedFormsMatchGeneric<charts::Cayley<2>, GenericModified>(1e-12);
}

// Every chart agrees with the rotation vector to first order: its vector of Exp(d) is d to third order.
template <typename Chart>
void
expectFirstOrderRotationVector()
{
    for (double const scale : {1e-2, 1e-3})
    {
        Eigen::Vector3d const d = scale * axis;
        Eigen::Vector3d const chart = Attitude<Chart>::chartOf(UnitQuaternion<>::exp(d));
        EXPECT_LT((chart - d).norm(), scale * scale * scale) << scale;
    }
}

TEST(RotationCharts, AgreeWithTheRotationVectorToFirstOrder)
{
    expectFirstOrderRotationVector<charts::Cayley<1>>();
    expectFirstOrderRotationVector<charts::Cayley<2>>();
    expectFirstOrderRotationVector<charts::Cayley<4>>();
    expectFirstOrderRotationVector<charts::GeneralizedRodrigues<0.5>>();
}

// minus() undoes plus() in every chart and frame, and a step is the chart's rotation on the frame's side.
template <typename S>
void
expectPlusAndMinusInvert()
{
    S const space{};
    for (Eigen::Vector3d const & d : steps)
    {
        Eigen::Vector4d const moved = plus(space, turned.coeffs(), d);
        EXPECT_LT((minus(space, moved, turned.coeffs()) - d).norm(), 1e-14) << d.transpose();
        Eigen::Quaterniond const step = S::chartRotation(d);
        Eigen::Quaterniond const expected =
            std::is_same_v<typename S::Frame, frames::Parent> ? step * turned : turned * step;
        EXPECT_LT((Eigen::Quaterniond{moved}.coeffs() - expected.coeffs()).norm(), 1e-15) << d.transpose();
    }
}

TEST(RotationCharts, MinusUndoesPlus)
{
    expectPlusAndMinusInvert<Attitude<charts::Cayley<1>>>();
    expectPlusAndMinusInvert<Attitude<charts::Cayley<2>>>();
    expectPlusAndMinusInvert<ParentAttitude<charts::Cayley<2>>>();
    expectPlusAndMinusInvert<Attitude<charts::Cayley<3>>>();
    expectPlusAndMinusInvert<ParentAttitude<charts::GeneralizedRodrigues<0.5>>>();
}

// The reset Jacobian against central differences of the change of (x [+] (d + e)) [-] (x [+] d) in e at zero.
template <typename S>
void
expectResetMatchesDifferences(S const & space, Emrys::ValueVector<S> const & x, Emrys::DifferenceVector<S> const & d)
{
    using Difference = Emrys::DifferenceVector<S>;
    Emrys::ValueVector<S> const moved = plus(space, x, d);
    Eigen::MatrixXd const closed = Emrys::resetJacobian(space, x, d);
    double const h = 1e-6;
    for (Eigen::Index j = 0; j < d.size(); ++j)
    {
        Difference const e = h * Difference::Unit(d.size(), j);
        Difference const column = (minus(space, plus(space, x, Difference{d + e}), moved)
                                   - minus(space, plus(space, x, Difference{d - e}), moved))
                                / (2 * h);
        EXPECT_LT((column - closed.col(j)).norm(), 1e-8) << "column " << j << " at " << d.transpose();
    }
}

template <typename Chart>
void
expectAttitudeResets()
{
    for (Eigen::Vector3d const & d : steps)
    {
        expectResetMatchesDifferences(Attitude<Chart>{}, Eigen::Vector4d{turned.coeffs()}, d);
        expectResetMatchesDifferences(ParentAttitude<Chart>{}, Eigen::Vector4d{turned.coeffs()}, d);
    }
}

TEST(RotationCharts, AttitudeResetMatchesDifferences)
{
    expectAttitudeResets<charts::Cayley<1>>();
    expectAttitudeResets<charts::Cayley<2>>();
    expectAttitudeResets<GenericModified>();
    expectAttitudeResets<charts::GeneralizedRodrigues<0.5>>();
}

struct Velocity : Linear<3>
{};

struct Position : Linear<3>
{};

template <typename Chart>
struct Body : PoseGroup<Attitude<Chart>, Velocity, Position>
{};

template <typename Chart>
struct WorldBody : PoseGroup<ParentAttitude<Chart>, Velocity, Position, frames::Parent>
{};

Eigen::Matrix<double, 10, 1>
poseValue()
{
    auto x = Eigen::Matrix<double, 10, 1>{};
    x << turned.coeffs(), 0.3, -0.2, 0.1, 4.0, -1.0, 2.5;
    return x;
}

Eigen::Matrix<double, 9, 1>
poseStep(Eigen::Vector3d const & phi)
{
    auto d = Eigen::Matrix<double, 9, 1>{};
    d << phi, 0.4, -0.3, 0.2, 1.5, 0.5, -2.0;
    return d;
}

template <typename Chart>
void
expectPoseResets()
{
    for (Eigen::Vector3d const & phi : steps)
    {
        expectResetMatchesDifferences(Body<Chart>{}, poseValue(), poseStep(phi));
        expectResetMatchesDifferences(WorldBody<Chart>{}, poseValue(), poseStep(phi));
    }
}

TEST(RotationCharts, PoseResetMatchesDifferences)
{
    expectPoseResets<charts::RotationVector>();
    expectPoseResets<charts::Cayley<1>>();
    expectPoseResets<charts::Cayley<2>>();
    expectPoseResets<GenericModified>();
    expectPoseResets<charts::GeneralizedRodrigues<0.5>>();
}

// A pose steps from its identity to (R(phi), J(phi) rho), with J the chart's left Jacobian (Barfoot, Forbes, and
// D'Eleuterio 2021, eq. 34), and its step back is its inverse, T(-xi) = T(xi)^-1.
template <typename Chart>
void
expectPoseStep()
{
    using Pose = Body<Chart>;
    Pose const pose{};
    Eigen::Matrix<double, 10, 1> const identity = Emrys::identity(pose);
    for (Eigen::Vector3d const & phi : steps)
    {
        Eigen::Matrix<double, 9, 1> const d = poseStep(phi);
        Eigen::Matrix<double, 10, 1> const stepped = plus(pose, identity, d);
        EXPECT_LT((stepped.head<4>() - Attitude<Chart>::chartRotation(phi).coeffs()).norm(), 1e-15);
        Eigen::Matrix3d const left = Attitude<Chart>::chartRightJacobian(Eigen::Vector3d{-phi});
        EXPECT_LT((stepped.segment<3>(4) - left * d.segment<3>(3)).norm(), 1e-14);
        EXPECT_LT((stepped.segment<3>(7) - left * d.segment<3>(6)).norm(), 1e-14);
        Eigen::Matrix<double, 10, 1> const back = plus(pose, identity, Eigen::Matrix<double, 9, 1>{-d});
        EXPECT_LT(largest(minus(pose, back, Emrys::inverse(pose, stepped))), 1e-14) << phi.transpose();
    }
}

TEST(RotationCharts, PoseStepsByTheChartsLeftJacobian)
{
    expectPoseStep<charts::RotationVector>();
    expectPoseStep<charts::Cayley<1>>();
    expectPoseStep<charts::Cayley<2>>();
    expectPoseStep<charts::GeneralizedRodrigues<0.5>>();
}

// The adjoint relates the frames in every chart exactly: x [+]local xi = x [+]parent Ad_x xi, so asSpace() and the
// carries hold whatever the chart.
template <typename Chart>
void
expectAdjointRelatesFrames()
{
    Body<Chart> const local{};
    WorldBody<Chart> const parent{};
    Eigen::Matrix<double, 10, 1> const x = poseValue();
    Eigen::Matrix<double, 9, 9> const adjoint = Emrys::adjoint(local, x);
    for (Eigen::Vector3d const & phi : steps)
    {
        Eigen::Matrix<double, 9, 1> const xi = poseStep(phi);
        Eigen::Matrix<double, 9, 1> const zeta = adjoint * xi;
        EXPECT_LT(largest(minus(local, plus(local, x, xi), plus(parent, x, zeta))), 1e-13) << phi.transpose();
    }
}

TEST(RotationCharts, AdjointRelatesTheFramesInEveryChart)
{
    expectAdjointRelatesFrames<charts::Cayley<1>>();
    expectAdjointRelatesFrames<charts::Cayley<2>>();
    expectAdjointRelatesFrames<charts::GeneralizedRodrigues<0.5>>();
}

struct VectorAttitude : UnitQuaternion<>
{};

struct ModifiedAttitude : Attitude<charts::Cayley<2>>
{};

// Random-walk noise on the attitude at Tag, which does not move.
template <typename Tag>
auto
attitudeWalk()
{
    return Emrys::processModel(
        [](auto const &, auto const &, auto const & x, auto) {
            return x;
        },
        Emrys::reads(Emrys::path<Tag>),
        Emrys::writes(Emrys::path<Tag>),
        Emrys::continuousNoise(Emrys::on<Tag>(0.01))
    );
}

// The measured direction in the world frame of the body's x axis under the attitude at Tag.
template <typename Tag, typename Method>
auto
direction(Method method, Eigen::Vector3d const & observed)
{
    auto const model = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            Eigen::Matrix<T, 3, 1> const v = Eigen::Vector3d::UnitX().cast<T>();
            return Eigen::Matrix<T, 3, 1>{Tag::map(Emrys::block<Tag>(inSpace, x)) * v};
        },
        Emrys::reads(Emrys::path<Tag>),
        Emrys::additiveNoise(GaussianParams<Linear<3>>{Eigen::Vector3d::Zero(), 0.001 * Eigen::Matrix3d::Identity()})
    );
    return observe(method, model, observed);
}

// A Kalman filter over an attitude in the modified Rodrigues parameters. Under Linearized the update's difference is
// the rotation vector filter's, since a model's Jacobian at the mean is the same in every chart, and the chart applies
// it; under Unscented it runs, keeps a unit quaternion, and lands near the linearized estimate.
TEST(RotationCharts, KalmanFilterUpdatesInAChart)
{
    Eigen::Quaterniond const truth = turned * Eigen::Quaterniond{Eigen::AngleAxisd{0.05, Eigen::Vector3d::UnitY()}};
    Eigen::Vector3d const observed = truth * Eigen::Vector3d::UnitX();
    Eigen::Vector4d const start = turned.coeffs();
    Eigen::Matrix3d const cov = 0.05 * Eigen::Matrix3d::Identity();
    auto inVector = KalmanFilter{attitudeWalk<VectorAttitude>(), GaussianParams<VectorAttitude>{start, cov}};
    auto inChart = KalmanFilter{attitudeWalk<ModifiedAttitude>(), GaussianParams<ModifiedAttitude>{start, cov}};
    auto unscented = KalmanFilter{
        attitudeWalk<ModifiedAttitude>(),
        GaussianParams<ModifiedAttitude>{start, cov},
        methods::unscented()
    };
    ASSERT_TRUE(inVector.update(direction<VectorAttitude>(methods::linearized(), observed)).value().accepted);
    ASSERT_TRUE(inChart.update(direction<ModifiedAttitude>(methods::linearized(), observed)).value().accepted);
    ASSERT_TRUE(unscented.update(direction<ModifiedAttitude>(methods::unscented(), observed)).value().accepted);
    Eigen::Vector3d const step = minus(UnitQuaternion<>{}, inVector.state().mean(), start);
    Eigen::Vector4d const expected = plus(ModifiedAttitude{}, start, step);
    EXPECT_LT((inChart.state().mean() - expected).norm(), 1e-14);
    EXPECT_GT((inChart.state().mean() - inVector.state().mean()).norm(), 0.0);
    EXPECT_NEAR(unscented.state().mean().norm(), 1.0, 1e-14);
    EXPECT_LT((inChart.state().mean() - unscented.state().mean()).norm(), 0.02);
}

}  // namespace
