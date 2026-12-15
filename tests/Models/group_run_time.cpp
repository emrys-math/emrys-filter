// A PoseGroup whose size is known at run time (docs/guide/groups.md, section 9 and question 3): a body with a
// Repeated block of feet among its vectors, and one with a Repeated block of child poses. A foot is inserted as a
// function of the pose and a leg's kinematics by insert<Path>(state, element, method, model, inputs...)
// (Models/Insertion.h), a model placed on each foot predicts beside the body's, a measurement reads the feet, and a
// foot is erased; a child is inserted as a function of the state. Expected values are written out in plain Eigen from
// the pose's differences: a foot's difference is its step on the right side. The square-root, U-D, information, and
// square-root information forms insert a foot and a child as GaussianParams does, and erase them (#109).

#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Insertion.h>
#include <EmrysFilter/Models/GroupModels.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include <Eigen/Geometry>

using Emrys::block;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::path;
using Emrys::PoseGroup;
using Emrys::Repeated;
using Emrys::UnitQuaternion;

namespace methods = Emrys::methods;

namespace
{

struct Attitude : UnitQuaternion<>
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

struct Leg : Linear<3>
{};

struct Body : PoseGroup<Attitude, Position, Feet>
{
    using PoseGroup::PoseGroup;
};

struct State : Composite<Body, Bias>
{
    using Composite::Composite;
};

// A body with a run of limbs, each a child pose: a joint's rotation in the body's frame and a point it carries.
struct Joint : UnitQuaternion<>
{};

struct Tip : Linear<3>
{};

struct Limb : PoseGroup<Joint, Tip>
{};

struct Limbs : Repeated<Limb>
{
    using Repeated::Repeated;
};

struct Crawler : PoseGroup<Attitude, Position, Limbs>
{
    using PoseGroup::PoseGroup;
};

struct Rig : Composite<Crawler, Bias>
{
    using Composite::Composite;
};

// The joint's angles, as a rotation vector, measured.
struct Angles : Linear<3>
{};

Eigen::Matrix3d
skew(Eigen::Vector3d const & v)
{
    Eigen::Matrix3d m;
    m << 0, -v(2), v(1), v(2), 0, -v(0), -v(1), v(0), 0;
    return m;
}

State
spaceWith(Eigen::Index feet)
{
    return State{Body{Attitude{}, Position{}, Feet{Foot{}, feet}}, Bias{}};
}

GaussianParams<State>
prior()
{
    Eigen::VectorXd mean(10);
    mean << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 1.5, -2.0, 0.5, 0.01, -0.02, 0.03;
    Eigen::MatrixXd a = Eigen::MatrixXd::Identity(9, 9);
    for (int i = 0; i < 9; ++i)
    {
        for (int j = 0; j < 9; ++j)
        {
            a(i, j) += 0.05 * std::sin(1.0 + 3.0 * i + 7.0 * j);
        }
    }
    return GaussianParams<State>{spaceWith(0), mean, Eigen::MatrixXd{0.3 * a * a.transpose()}};
}

// A foot at the end of a leg: the body's position plus the leg's vector, given in the body frame, turned to the world.
auto
placedFoot()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & in, auto const & x) {
            Eigen::Quaternion<T> const q{UnitQuaternion<>::map(block<Attitude>(in, x))};
            Eigen::Matrix<T, 3, 1> const leg = block<Leg>(in, x);
            return Eigen::Matrix<T, 3, 1>{block<Position>(in, x) + q * leg};
        },
        Emrys::reads(path<Attitude>, path<Position>, path<Leg>),
        Emrys::outputSpace(Foot{})
    );
}

// The limb's joint is the measured angles less the bias, and its tip a fixed arm turned by the joint.
auto
placedLimb()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & in, auto const & x) {
            Eigen::Matrix<T, 3, 1> const angles = block<Angles>(in, x) - block<Bias>(in, x);
            Eigen::Quaternion<T> const q = UnitQuaternion<>::exp(angles);
            Eigen::Matrix<T, 7, 1> limb;
            limb << q.coeffs(), q * Eigen::Matrix<T, 3, 1>{T(0.1), T(-0.05), T(-0.4)};
            return limb;
        },
        Emrys::reads(path<Bias>, path<Angles>),
        Emrys::outputSpace(Limb{})
    );
}

GaussianParams<Rig>
rigPrior()
{
    Eigen::VectorXd mean(10);
    mean << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 1.5, -2.0, 0.5, 0.01, -0.02, 0.03;
    Eigen::MatrixXd a = Eigen::MatrixXd::Identity(9, 9);
    for (int i = 0; i < 9; ++i)
    {
        for (int j = 0; j < 9; ++j)
        {
            a(i, j) += 0.05 * std::sin(2.0 + 5.0 * i + 3.0 * j);
        }
    }
    return GaussianParams<Rig>{
        Rig{Crawler{Attitude{}, Position{}, Limbs{Limb{}, 0}}, Bias{}},
        mean,
        Eigen::MatrixXd{0.3 * a * a.transpose()}
    };
}

TEST(GroupRunTime, InsertAFootFromThePoseAndErase)
{
    auto state = prior();
    Eigen::Vector3d const leg{0.2, -0.1, -0.6};
    Eigen::Matrix3d const legNoise = Eigen::Vector3d{0.001, 0.002, 0.004}.asDiagonal();
    Eigen::MatrixXd const p = state.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::Quaterniond const q{Eigen::Vector4d{state.mean().head<4>()}};
    Eigen::Vector3d const position = state.mean().segment<3>(4);

    Emrys::insert<Emrys::TagPath<Body, Feet>>(
        state,
        0,
        methods::linearized(),
        placedFoot(),
        GaussianParams<Leg>{leg, legNoise}
    );
    ASSERT_EQ(state.space().template block<0>().vectorCount(), 2);
    ASSERT_EQ(state.valueDimension(), 13);
    ASSERT_EQ(state.differenceDimension(), 12);
    EXPECT_TRUE(block<Feet>(state.space(), state.mean(), 0).isApprox(position + q * leg));

    // Over the pose's differences the foot's step is -leg^ phi + rho_p + l with l the leg's own error: no rotation in
    // it.
    Eigen::MatrixXd h = Eigen::MatrixXd::Zero(3, 9);
    h.leftCols<3>() = -skew(leg);
    h.middleCols<3>(3) = Eigen::Matrix3d::Identity();
    Eigen::MatrixXd const cov = state.covarianceLower().selfadjointView<Eigen::Lower>();
    // The foot sits after the position: rows 6 to 8, before the bias.
    EXPECT_LT((cov.block<3, 3>(6, 6) - (h * p * h.transpose() + legNoise)).norm(), 1e-12);
    Eigen::MatrixXd expectedCross(3, 9);
    expectedCross << (h * p).leftCols<6>(), (h * p).rightCols<3>();
    Eigen::MatrixXd cross(3, 9);
    cross << cov.block<3, 6>(6, 0), cov.block<3, 3>(6, 9);
    EXPECT_LT((cross - expectedCross).norm(), 1e-12);

    // The group's members follow the count.
    Eigen::VectorXd const moved = Emrys::plus(state.space(), state.mean(), Eigen::VectorXd::Constant(12, 0.1));
    EXPECT_EQ(moved.size(), 13);
    EXPECT_EQ(Emrys::adjoint(state.space(), state.mean()).rows(), 12);

    state.erase<Emrys::TagPath<Body, Feet>>(0);
    EXPECT_EQ(state.valueDimension(), 10);
    Eigen::MatrixXd const erased = state.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((erased - p).norm(), 1e-12);
}

TEST(GroupRunTime, PredictAndUpdateWithFeet)
{
    auto state = prior();
    Eigen::Matrix3d const legNoise = 0.002 * Eigen::Matrix3d::Identity();
    for (Eigen::Vector3d const & leg : {Eigen::Vector3d{0.2, -0.1, -0.6}, Eigen::Vector3d{-0.2, 0.1, -0.6}})
    {
        Emrys::insert<Emrys::TagPath<Body, Feet>>(
            state,
            state.space().template block<0>().vectorCount() - 1,
            methods::linearized(),
            placedFoot(),
            GaussianParams<Leg>{leg, legNoise}
        );
    }
    ASSERT_EQ(state.differenceDimension(), 15);

    // The body turns at a known rate and holds its position; each foot and the bias walk at random.
    Eigen::Vector3d const rate{0.3, -0.5, 0.8};
    auto const turning = Emrys::processModel(
        [rate]<typename T>(auto const & in, auto const & out, auto const & x, double dt) {
            Eigen::Quaternion<T> const q{UnitQuaternion<>::map(block<Attitude>(in, x))};
            auto y = Emrys::zeros<T>(out);
            block<Attitude>(out, y) = (q * UnitQuaternion<>::exp((dt * rate).eval()).template cast<T>()).coeffs();
            block<Position>(out, y) = block<Position>(in, x);
            return y;
        },
        Emrys::reads(path<Attitude>, path<Position>),
        Emrys::writes(path<Attitude>, path<Position>),
        Emrys::continuousNoise(Emrys::on<Attitude>(0.01 * Eigen::Matrix3d::Identity()))
    );
    auto const motion = Emrys::blockwise(
        turning,
        Emrys::onEach<Emrys::TagPath<Body, Feet>>(Emrys::RandomWalk<Foot>{0.05}),
        Emrys::RandomWalk<Bias>{0.001}
    );
    double const dt = 0.4;
    Eigen::MatrixXd const before = state.covarianceLower().selfadjointView<Eigen::Lower>();
    auto const predicted = Emrys::propagate(methods::linearized(), state, motion, dt);
    Eigen::MatrixXd const after = predicted.covarianceLower().template selfadjointView<Eigen::Lower>();
    // Each foot stays where it was in the world, so its differences turn from those at the old attitude to those at the
    // new.
    Eigen::Matrix3d const turn = UnitQuaternion<>::exp((dt * rate).eval()).toRotationMatrix();
    for (int foot = 0; foot < 2; ++foot)
    {
        int const r = 6 + 3 * foot;
        Eigen::Matrix3d const expected =
            turn.transpose() * before.block<3, 3>(r, r) * turn + 0.05 * dt * Eigen::Matrix3d::Identity();
        EXPECT_LT((after.block<3, 3>(r, r) - expected).norm(), 1e-12);
    }

    // The feet seen from the body through the legs: y_i = R^T (f_i - p), which reads the whole run of feet.
    auto const kinematics = Emrys::measurementModel(
        []<typename T>(auto const & in, auto const & x) {
            Eigen::Quaternion<T> const q{UnitQuaternion<>::map(block<Attitude>(in, x))};
            auto const feet = block<Feet>(in, x);
            Eigen::Matrix<T, Eigen::Dynamic, 1> y(feet.size());
            for (Eigen::Index i = 0; i < feet.size() / 3; ++i)
            {
                y.template segment<3>(3 * i) =
                    q.conjugate() * (feet.template segment<3>(3 * i) - block<Position>(in, x)).eval();
            }
            return y;
        },
        Emrys::reads(path<Attitude>, path<Position>, path<Body, Feet>),
        Emrys::outputSpace(Linear<Eigen::Dynamic>{6}),
        Emrys::additiveNoise(Eigen::MatrixXd{0.01 * Eigen::MatrixXd::Identity(6, 6)})
    );
    Eigen::VectorXd z(6);
    z << 0.25, -0.1, -0.55, -0.2, 0.15, -0.62;
    auto const updated =
        Emrys::update(predicted, Emrys::observe(methods::linearized(), kinematics, z, Emrys::carries::parent()));
    ASSERT_TRUE(updated.has_value());
    Eigen::MatrixXd const posterior = updated->branches[0].posterior.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT(posterior.trace(), after.trace());
    EXPECT_TRUE(updated->branches[0].posterior.mean().allFinite());

    // The second foot alone seen from the body, R^T (f_1 - p), by weights on the position and on one element of the
    // feet: the model's own Jacobian against the function's differentiated, under the same carry.
    Eigen::Matrix3d const footNoise = 0.01 * Eigen::Matrix3d::Identity();
    auto const secondFoot = Emrys::observedInLocal<Body>(
        Eigen::Vector3d{Eigen::Vector3d::Zero()},
        Emrys::on<Position>(1.0),
        Emrys::on(path<Feet>[1], -1.0),
        Emrys::outputSpace(Foot{}),
        Emrys::additiveNoise(footNoise)
    );
    auto const secondFootByFunction = Emrys::measurementModel(
        []<typename T>(auto const & in, auto const & x) {
            Eigen::Quaternion<T> const q{UnitQuaternion<>::map(block<Attitude>(in, x))};
            Eigen::Matrix<T, 3, 1> const foot = block<Feet>(in, x).template segment<3>(3);
            return Eigen::Matrix<T, 3, 1>{q.conjugate() * (foot - block<Position>(in, x)).eval()};
        },
        Emrys::reads(path<Attitude>, path<Position>, path<Body, Feet>),
        Emrys::outputSpace(Foot{}),
        Emrys::additiveNoise(footNoise)
    );
    Eigen::Vector3d const seen{-0.2, 0.15, -0.62};
    auto const byWeights = Emrys::update(predicted, Emrys::observe(secondFoot, seen));
    auto const byFunction = Emrys::update(
        predicted,
        Emrys::observe(methods::linearized(), secondFootByFunction, seen, Emrys::carries::parent())
    );
    ASSERT_TRUE(byWeights.has_value() && byFunction.has_value());
    auto const & weighted = byWeights->branches[0].posterior;
    auto const & differentiated = byFunction->branches[0].posterior;
    EXPECT_LT((weighted.mean() - differentiated.mean()).norm(), 1e-11);
    Eigen::MatrixXd const weightedCovariance = weighted.covarianceLower().template selfadjointView<Eigen::Lower>();
    Eigen::MatrixXd const differentiatedCovariance =
        differentiated.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((weightedCovariance - differentiatedCovariance).norm(), 1e-11);
}

// A child is inserted by a model that returns its pose in its parent's frame, and its differences are the method's, by
// the child's own minus(): no turn by the parent's rotation, which the child's differences do not hold.
TEST(GroupRunTime, InsertAChildPoseFromTheState)
{
    auto const placed = placedLimb();
    auto state = rigPrior();
    Eigen::VectorXd const mean = state.mean();
    Eigen::MatrixXd const p = state.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::Vector3d const angles{0.3, 0.2, -0.5};
    Eigen::Matrix3d const angleNoise = Eigen::Vector3d{0.001, 0.002, 0.003}.asDiagonal();

    Emrys::insert<Emrys::TagPath<Crawler, Limbs>>(
        state,
        0,
        methods::linearized(),
        placed,
        GaussianParams<Angles>{angles, angleNoise}
    );
    ASSERT_EQ(state.valueDimension(), 17);
    ASSERT_EQ(state.differenceDimension(), 15);

    // The limb's mean and the Jacobian of g(bias, angles) minus g at the mean, over the limb's own differences, by
    // finite differences.
    auto const g = [](Eigen::Vector3d const & biasAt, Eigen::Vector3d const & anglesAt) {
        Eigen::Quaterniond const q = UnitQuaternion<>::exp(Eigen::Vector3d{anglesAt - biasAt});
        Eigen::Matrix<double, 7, 1> limb;
        limb << q.coeffs(), q * Eigen::Vector3d{0.1, -0.05, -0.4};
        return limb;
    };
    Eigen::Vector3d const bias = mean.tail<3>();
    Eigen::Matrix<double, 7, 1> const expectedMean = g(bias, angles);
    Eigen::Matrix<double, 7, 1> const limbMean = state.mean().segment<7>(7);
    EXPECT_LT((limbMean - expectedMean).norm(), 1e-12);
    Eigen::Matrix<double, 6, 6> h;
    double const step = 1e-6;
    for (int j = 0; j < 6; ++j)
    {
        Eigen::Matrix<double, 6, 1> e = Eigen::Matrix<double, 6, 1>::Zero();
        e(j) = step;
        Eigen::Matrix<double, 7, 1> const up = g(bias + e.head<3>(), angles + e.tail<3>());
        Eigen::Matrix<double, 7, 1> const down = g(bias - e.head<3>(), angles - e.tail<3>());
        h.col(j) = (Emrys::minus(Limb{}, up, expectedMean) - Emrys::minus(Limb{}, down, expectedMean)) / (2 * step);
    }
    Eigen::Matrix<double, 6, 3> const hBias = h.leftCols<3>();
    Eigen::Matrix<double, 6, 3> const hAngles = h.rightCols<3>();
    Eigen::Matrix<double, 6, 6> const expectedCov =
        hBias * p.bottomRightCorner<3, 3>() * hBias.transpose() + hAngles * angleNoise * hAngles.transpose();
    Eigen::MatrixXd const cov = state.covarianceLower().selfadjointView<Eigen::Lower>();
    // The limb sits after the position: rows 6 to 11, before the bias.
    EXPECT_LT((cov.block<6, 6>(6, 6) - expectedCov).norm(), 1e-8);
    Eigen::MatrixXd const expectedCross = hBias * p.bottomRows<3>();
    Eigen::MatrixXd cross(6, 9);
    cross << cov.block<6, 6>(6, 0), cov.block<6, 3>(6, 12);
    EXPECT_LT((cross - expectedCross).norm(), 1e-8);

    // The parent's rows are unchanged, and the limb is erased.
    Eigen::MatrixXd old(9, 9);
    old << cov.topLeftCorner<6, 6>(), cov.block<6, 3>(0, 12), cov.block<3, 6>(12, 0), cov.block<3, 3>(12, 12);
    EXPECT_LT((old - p).norm(), 1e-12);
    EXPECT_EQ(Emrys::adjoint(state.space(), state.mean()).rows(), 15);
    state.erase<Emrys::TagPath<Crawler, Limbs>>(0);
    EXPECT_EQ(state.valueDimension(), 10);
}

// Each form other than GaussianParams, given by the conversion from it.
struct ToSqrt
{
    template <typename S>
    static auto
    from(GaussianParams<S> const & g)
    {
        return *Emrys::toSqrt(g);
    }
};

struct ToUd
{
    template <typename S>
    static auto
    from(GaussianParams<S> const & g)
    {
        return *Emrys::toUd(g);
    }
};

struct ToInfo
{
    template <typename S>
    static auto
    from(GaussianParams<S> const & g)
    {
        return *Emrys::toInfo(g);
    }
};

struct ToSqrtInfo
{
    template <typename S>
    static auto
    from(GaussianParams<S> const & g)
    {
        return *Emrys::toSqrtInfo(g);
    }
};

// The form, as a GaussianParams, has the expected mean, by the space's minus(), and covariance, to tol relative to
// the covariance's norm.
template <typename S, typename Form>
void
expectAgrees(GaussianParams<S> const & expected, Form const & form, double tol)
{
    auto const actual = Emrys::toGaussian(form);
    ASSERT_TRUE(actual.has_value());
    ASSERT_EQ(actual->valueDimension(), expected.valueDimension());
    EXPECT_LT(Emrys::minus(expected.space(), actual->mean(), expected.mean()).norm(), tol);
    Eigen::MatrixXd const actualCov = actual->covarianceLower().template selfadjointView<Eigen::Lower>();
    Eigen::MatrixXd const expectedCov = expected.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((actualCov - expectedCov).norm(), tol * expectedCov.norm());
}

template <typename To>
class GroupRunTimeForms : public testing::Test
{};

using Forms = testing::Types<ToSqrt, ToUd, ToInfo, ToSqrtInfo>;
TYPED_TEST_SUITE(GroupRunTimeForms, Forms);

// A foot among the body's vectors, placed by the leg, is inserted into each form as into GaussianParams: the same
// linearization at the mean, its rows turned by the rotation there, folded into the form's own parameters; erasing it
// restores the prior. The bound is rounding in a 12-coordinate factorization.
TYPED_TEST(GroupRunTimeForms, InsertAFootFromThePoseAndErase)
{
    Eigen::Vector3d const leg{0.2, -0.1, -0.6};
    Eigen::Matrix3d const legNoise = Eigen::Vector3d{0.001, 0.002, 0.004}.asDiagonal();
    auto expected = prior();
    auto form = TypeParam::from(expected);
    Emrys::insert<Emrys::TagPath<Body, Feet>>(
        expected,
        0,
        methods::linearized(),
        placedFoot(),
        GaussianParams<Leg>{leg, legNoise}
    );
    Emrys::insert<Emrys::TagPath<Body, Feet>>(
        form,
        0,
        methods::linearized(),
        placedFoot(),
        GaussianParams<Leg>{leg, legNoise}
    );
    expectAgrees(expected, form, 1e-10);
    form.template erase<Emrys::TagPath<Body, Feet>>(0);
    expectAgrees(prior(), form, 1e-10);
}

// A child pose, placed from the bias and measured angles, is inserted into each covariance form as into
// GaussianParams, by the child's own minus() with no turn, and erasing it restores the prior. The information forms
// cannot hold its singular noise.
TYPED_TEST(GroupRunTimeForms, InsertAChildPoseFromTheStateAndErase)
{
    Eigen::Vector3d const angles{0.3, 0.2, -0.5};
    Eigen::Matrix3d const angleNoise = Eigen::Vector3d{0.001, 0.002, 0.003}.asDiagonal();
    auto expected = rigPrior();
    auto form = TypeParam::from(expected);
    Emrys::insert<Emrys::TagPath<Crawler, Limbs>>(
        expected,
        0,
        methods::linearized(),
        placedLimb(),
        GaussianParams<Angles>{angles, angleNoise}
    );
    Emrys::insert<Emrys::TagPath<Crawler, Limbs>>(
        form,
        0,
        methods::linearized(),
        placedLimb(),
        GaussianParams<Angles>{angles, angleNoise}
    );
    if constexpr (decltype(form)::IsInfoForm)
    {
        // Six coordinates of the limb are placed by three angles, so its noise is singular and the joint has no
        // precision: an information form holds a non-finite one rather than failing silently.
        auto const actual = Emrys::toGaussian(form);
        ASSERT_FALSE(actual.has_value());
        EXPECT_EQ(actual.error(), Emrys::GaussianError::NonFinite);
    }
    else
    {
        expectAgrees(expected, form, 1e-10);
        form.template erase<Emrys::TagPath<Crawler, Limbs>>(0);
        expectAgrees(rigPrior(), form, 1e-10);
    }
}

}  // namespace
