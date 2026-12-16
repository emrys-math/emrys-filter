// Models that read or write a part of a PoseGroup (docs/guide/groups.md, open question 1; a prototype): a
// measurement that reads the position alone, as a function and as a matrix; and process models side by side that
// each write some parts of one pose, one of them returning its Jacobian. A part's differences are steps
// on the pose's right side, so a model that names a part sees the part's own values and differences, and the
// library turns between the two. Expected values come from the same models written over the whole state, which
// reads and writes the pose as one block and is differentiated through the pose's own plus() and minus().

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

#include <Eigen/Geometry>

#include <cmath>
#include <numbers>

using Emrys::block;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::path;
using Emrys::PoseGroup;
using Emrys::UnitQuaternion;

namespace methods = Emrys::methods;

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

struct Bias : Linear<3>
{};

struct Fix : Linear<3>
{};

struct Body : PoseGroup<Attitude, Velocity, Position, Foot>
{};

using State = Composite<Body, Bias>;

using StateVector = Emrys::ValueVector<State>;
using StateMatrix = Emrys::DifferenceMatrix<State>;

Eigen::Vector3d const rate{0.3, -0.5, 0.8};  // the body's turn rate, known

StateVector
priorMean()
{
    StateVector x;
    x << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 0.5, 1.0, -0.2, 1.5, -2.0, 0.5, 2.0, 0.3,
        -1.0, 0.01, -0.02, 0.03;
    return x;
}

StateMatrix
priorCovariance()
{
    StateMatrix a = StateMatrix::Identity();
    for (int i = 0; i < 15; ++i)
    {
        for (int j = 0; j < 15; ++j)
        {
            a(i, j) += 0.05 * std::sin(1.0 + 3.0 * i + 7.0 * j);
        }
    }
    return 0.3 * a * a.transpose();
}

Eigen::Matrix3d
fixNoise()
{
    return Eigen::Vector3d{0.04, 0.09, 0.02}.asDiagonal();
}

template <typename A, typename B>
void
expectSame(A const & a, B const & b, double tolerance)
{
    EXPECT_LT(Emrys::minus<State>(a.mean(), b.mean()).norm(), tolerance);
    StateMatrix const ca = a.covarianceLower().template selfadjointView<Eigen::Lower>();
    StateMatrix const cb = b.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((ca - cb).norm(), tolerance);
}

static_assert(Emrys::internal::posePartOf<State, Position> == Emrys::internal::PosePart::vectors);
static_assert(
    Emrys::internal::posePartOf<State, Emrys::TagPath<Body, Attitude>> == Emrys::internal::PosePart::rotation
);
static_assert(Emrys::internal::posePartOf<State, Body> == Emrys::internal::PosePart::none);
static_assert(Emrys::internal::posePartOf<State, Bias> == Emrys::internal::PosePart::none);
static_assert(Emrys::internal::posePartOf<Body, Foot> == Emrys::internal::PosePart::vectors);

// A pose with a child, and the same blocks as a Composite of the parent's pose and the child: the tree's group is the
// product of its nodes' (docs/guide/groups.md, §3).
struct Knee : UnitQuaternion<>
{};

struct Ankle : Linear<3>
{};

struct Shin : PoseGroup<Knee, Ankle>
{};

struct Robot : PoseGroup<Attitude, Position, Shin>
{};

struct Trunk : PoseGroup<Attitude, Position>
{};

using Tree = Composite<Robot, Bias>;
using Nodes = Composite<Trunk, Shin, Bias>;

static_assert(Emrys::internal::posePartOf<Tree, Shin> == Emrys::internal::PosePart::none);
static_assert(Emrys::internal::posePartOf<Tree, Knee> == Emrys::internal::PosePart::rotation);
static_assert(Emrys::internal::posePartOf<Tree, Ankle> == Emrys::internal::PosePart::vectors);
static_assert(Emrys::internal::posePartOf<Tree, Position> == Emrys::internal::PosePart::vectors);
static_assert(
    std::is_same_v<Emrys::internal::PoseLocationOf<Tree, Ankle>::type::UnitPath, Emrys::TagPath<Robot, Shin>>
);

Emrys::ValueVector<Tree>
treeMean()
{
    Emrys::ValueVector<Tree> x;
    x << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 1.5, -2.0, 0.5,
        UnitQuaternion<>::exp(Eigen::Vector3d{-0.3, 0.2, 0.5}).coeffs(), 0.1, -0.2, -0.5, 0.01, -0.02, 0.03;
    return x;
}

// A position fix that reads the position alone, against one that reads the whole state.
TEST(GroupParts, MeasurementOfOnePartMatchesTheWholeStateModel)
{
    auto const byPart = Emrys::measurementModel(
        [](auto const & in, auto const & x) {
            return block<Position>(in, x).eval();
        },
        Emrys::reads(path<Position>),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(fixNoise())
    );
    auto const whole = Emrys::measurementModel(
        [](auto const & x) {
            return x.template segment<3>(7).eval();
        },
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(fixNoise())
    );
    auto const byMatrix = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Emrys::TagPath<Body, Position>>(Eigen::Matrix3d::Identity())),
        Emrys::additiveNoise(fixNoise())
    );
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    Eigen::Vector3d const z{2.5, -1.0, 1.2};

    auto const expected = Emrys::update(prior, Emrys::observe(methods::linearized(), whole, z));
    auto const part = Emrys::update(prior, Emrys::observe(methods::linearized(), byPart, z));
    auto const matrix = Emrys::update(prior, Emrys::observe(byMatrix, z));
    ASSERT_TRUE(expected.has_value() && part.has_value() && matrix.has_value());
    expectSame(part->branches[0].posterior, expected->branches[0].posterior, 1e-11);
    expectSame(matrix->branches[0].posterior, expected->branches[0].posterior, 1e-11);
    // The posterior moved, and not as a Composite of the same blocks would move it: the fix corrects the attitude
    // through the position's right-side differences.
    EXPECT_GT(Emrys::minus<State>(part->branches[0].posterior.mean(), priorMean()).norm(), 0.1);

    // Under sigma points the part's read spreads over the smaller pose of the attitude and the position, and the
    // whole-state model's over the state, so the two agree only to the order the points capture.
    auto const expectedPoints = Emrys::update(prior, Emrys::observe(methods::unscented(), whole, z));
    auto const partPoints = Emrys::update(prior, Emrys::observe(methods::unscented(), byPart, z));
    ASSERT_TRUE(expectedPoints.has_value() && partPoints.has_value());
    EXPECT_LT(
        Emrys::minus<State>(partPoints->branches[0].posterior.mean(), expectedPoints->branches[0].posterior.mean())
            .norm(),
        0.05
    );
}

// A read of vectors of a pose takes the smaller pose of the rotation and the vectors read, in the order read, and
// no other vector; a rotation read alone is its own block (docs/guide/groups.md, Q1).
template <typename... Paths>
using ReadsOf = Emrys::internal::
    ReadBlocks<State, std::tuple<Emrys::internal::ReadItem<Paths, Emrys::internal::PathTag<Paths>>...>>;

static_assert(std::is_same_v<ReadsOf<Emrys::TagPath<Position>>::JointSpace, PoseGroup<Attitude, Position>>);
static_assert(std::is_same_v<
              ReadsOf<Emrys::TagPath<Foot>, Emrys::TagPath<Bias>, Emrys::TagPath<Position>>::JointSpace,
              Composite<PoseGroup<Attitude, Foot, Position>, Bias>>);
static_assert(std::is_same_v<ReadsOf<Emrys::TagPath<Body, Attitude>>::JointSpace, Attitude>);
static_assert(std::is_same_v<
              ReadsOf<Emrys::TagPath<Position>, Emrys::TagPath<Body, Attitude>>::JointSpace,
              PoseGroup<Attitude, Position>>);

// The coordinates a read takes are known when the code is compiled where the state's layout is (#132): one run of the
// state's, as the rotation and the vectors after it in order, a rotation or a block alone, the pose whole, or the state
// whole, is an IndexRun, which Eigen makes a block; any other, as vectors that skip one of the pose or are out of its
// order, is StaticIndices. Both are the coordinates the reads build when they are constructed, which a Debug build
// asserts, and the reads keep no vector of them.
TEST(GroupParts, ReadCoordinatesKnownWhenCompiled)
{
    using Emrys::internal::IndexRun;
    using Emrys::internal::StaticIndices;
    static_assert(std::is_same_v<ReadsOf<Emrys::TagPath<Body, Attitude>>::DifferenceIndices, IndexRun<0, 3>>);
    static_assert(std::is_same_v<ReadsOf<Emrys::TagPath<Body, Attitude>>::Indices, IndexRun<0, 4>>);
    static_assert(std::is_same_v<ReadsOf<Emrys::TagPath<Velocity>>::DifferenceIndices, IndexRun<0, 6>>);
    static_assert(std::is_same_v<ReadsOf<Emrys::TagPath<Velocity>>::Indices, IndexRun<0, 7>>);
    static_assert(
        std::is_same_v<ReadsOf<Emrys::TagPath<Velocity>, Emrys::TagPath<Position>>::DifferenceIndices, IndexRun<0, 9>>
    );
    static_assert(std::is_same_v<ReadsOf<Emrys::TagPath<Body>>::DifferenceIndices, IndexRun<0, 12>>);
    static_assert(
        std::is_same_v<ReadsOf<Emrys::TagPath<Body>, Emrys::TagPath<Bias>>::DifferenceIndices, IndexRun<0, 15>>
    );
    static_assert(std::is_same_v<ReadsOf<Emrys::TagPath<Bias>>::DifferenceIndices, IndexRun<12, 3>>);
    static_assert(std::is_same_v<ReadsOf<Emrys::TagPath<Bias>>::Indices, IndexRun<13, 3>>);
    static_assert(std::is_same_v<
                  ReadsOf<Emrys::TagPath<Position>>::DifferenceIndices,
                  StaticIndices<std::array<Eigen::Index, 6>{0, 1, 2, 6, 7, 8}>>);
    static_assert(std::is_same_v<
                  ReadsOf<Emrys::TagPath<Position>, Emrys::TagPath<Velocity>>::DifferenceIndices,
                  StaticIndices<std::array<Eigen::Index, 9>{0, 1, 2, 6, 7, 8, 3, 4, 5}>>);
    static_assert(std::is_same_v<
                  ReadsOf<Emrys::TagPath<Foot>, Emrys::TagPath<Bias>>::DifferenceIndices,
                  StaticIndices<std::array<Eigen::Index, 9>{0, 1, 2, 9, 10, 11, 12, 13, 14}>>);
    static_assert(std::is_empty_v<ReadsOf<Emrys::TagPath<Position>, Emrys::TagPath<Velocity>>::DifferenceIndices>);
    constexpr Emrys::internal::NoSelection none{};
    auto const expectCoordinates = [](auto const & reads, std::initializer_list<Eigen::Index> expected) {
        auto const & indices = reads.differenceIndices();
        ASSERT_EQ(indices.size(), Eigen::Index(expected.size()));
        Eigen::Index i = 0;
        for (Eigen::Index const index : expected)
        {
            EXPECT_EQ(indices[i++], index);
        }
    };
    expectCoordinates(ReadsOf<Emrys::TagPath<Bias>>{State{}, none}, {12, 13, 14});
    expectCoordinates(
        ReadsOf<Emrys::TagPath<Position>, Emrys::TagPath<Velocity>>{State{}, none, none},
        {0, 1, 2, 6, 7, 8, 3, 4, 5}
    );
    expectCoordinates(
        ReadsOf<Emrys::TagPath<Foot>, Emrys::TagPath<Bias>>{State{}, none, none},
        {0, 1, 2, 9, 10, 11, 12, 13, 14}
    );
}

// A measurement of the foot from the position, corrected by the bias, reads two vectors of the pose out of their
// order in it, with a block between them that is not a part of the pose. The smaller pose's differences are not one run
// of the state's.
TEST(GroupParts, MeasurementOfTwoPartsReadsTheSmallerPose)
{
    auto const byParts = Emrys::measurementModel(
        [](auto const & in, auto const & x) {
            return (block<Foot>(in, x) - block<Position>(in, x) + block<Bias>(in, x)).eval();
        },
        Emrys::reads(path<Foot>, path<Bias>, path<Position>),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(fixNoise())
    );
    auto const whole = Emrys::measurementModel(
        [](auto const & x) {
            return (x.template segment<3>(10) - x.template segment<3>(7) + x.template segment<3>(13)).eval();
        },
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(fixNoise())
    );
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    Eigen::Vector3d const z{0.2, 2.0, -1.8};

    auto const expected = Emrys::update(prior, Emrys::observe(methods::linearized(), whole, z));
    auto const parts = Emrys::update(prior, Emrys::observe(methods::linearized(), byParts, z));
    ASSERT_TRUE(expected.has_value() && parts.has_value());
    expectSame(parts->branches[0].posterior, expected->branches[0].posterior, 1e-11);
    EXPECT_GT(Emrys::minus<State>(parts->branches[0].posterior.mean(), priorMean()).norm(), 0.1);
}

// The attitude turned by a known rate, returning its Jacobian over the attitude's own differences.
auto
turning()
{
    return Emrys::processModel(
        [](auto const & in, auto const & out, auto const & x, double dt, auto & output) {
            Eigen::Quaterniond const step = UnitQuaternion<>::exp((dt * rate).eval());
            Eigen::Quaterniond const q{UnitQuaternion<>::map(block<Attitude>(in, x))};
            auto y = Emrys::zeros<double>(out);
            block<Attitude>(out, y) = (q * step).coeffs();
            Emrys::value(output) = y;
            if (Emrys::wantsJacobians(output))
            {
                Emrys::jacobian(output) = step.toRotationMatrix().transpose();
            }
        },
        Emrys::writesJacobians(),
        Emrys::reads(path<Attitude>),
        Emrys::writes(path<Attitude>),
        Emrys::continuousNoise(0.01 * Eigen::Matrix3d::Identity())
    );
}

// The same steps over the whole state: the attitude turns, the position moves with the velocity, the foot and the
// bias stay.
auto
wholeStateMotion()
{
    StateMatrix density = StateMatrix::Zero();
    density.diagonal() << 0.01, 0.01, 0.01, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.05, 0.05, 0.05, 0.001, 0.001, 0.001;
    return Emrys::processModel(
        []<typename T>(auto const & x, double dt) {
            Eigen::Matrix<T, 16, 1> y = x;
            Eigen::Quaternion<T> const q{x(3), x(0), x(1), x(2)};
            Eigen::Quaternion<T> const step = UnitQuaternion<>::exp((dt * rate).eval()).template cast<T>();
            y.template head<4>() = (q * step).coeffs();
            y.template segment<3>(7) = x.template segment<3>(7) + dt * x.template segment<3>(4);
            return y;
        },
        Emrys::continuousNoise(density)
    );
}

// Separate models write the attitude, the velocity and position, the foot, and the bias. Each sees its own blocks:
// the foot's random walk has the identity as its Jacobian, and over the pose's differences it is R'^T R.
TEST(GroupParts, ModelsSideBySideWriteThePartsOfOnePose)
{
    auto const sideBySide = Emrys::blockwise(
        turning(),
        Emrys::ConstantVelocity<Position, Velocity>{0.2},
        Emrys::RandomWalk<Foot>{0.05},
        Emrys::RandomWalk<Bias>{0.001}
    );
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    double const dt = 0.4;
    auto const expected = Emrys::propagate(methods::linearized(), prior, wholeStateMotion(), dt);
    auto const predicted = Emrys::propagate(methods::linearized(), prior, sideBySide, dt);
    // The velocity's noise drives the position within the step, which the whole-state model's discretization
    // of a diagonal density leaves out: compare the means and the covariance apart from that block.
    EXPECT_LT(Emrys::minus<State>(predicted.mean(), expected.mean()).norm(), 1e-12);
    StateMatrix const a = predicted.covarianceLower().selfadjointView<Eigen::Lower>();
    StateMatrix b = expected.covarianceLower().selfadjointView<Eigen::Lower>();
    // Q of a constant-velocity model over dt, over the pose's differences: the same on the right side, being isotropic.
    b.block<3, 3>(3, 3) += Eigen::Matrix3d::Zero();
    b.block<3, 3>(6, 6) += 0.2 * dt * dt * dt / 3 * Eigen::Matrix3d::Identity();
    b.block<3, 3>(3, 6) += 0.2 * dt * dt / 2 * Eigen::Matrix3d::Identity();
    b.block<3, 3>(6, 3) += 0.2 * dt * dt / 2 * Eigen::Matrix3d::Identity();
    EXPECT_LT((a - b).norm(), 1e-11);

    // The foot's rows against the attitude's: the turn from its differences at the old attitude to those at the new.
    StateMatrix const p = priorCovariance();
    Eigen::Matrix3d const turn = UnitQuaternion<>::exp((dt * rate).eval()).toRotationMatrix();
    Eigen::Matrix3d const footCov = a.block<3, 3>(9, 9);
    Eigen::Matrix3d const footExpected =
        turn.transpose() * p.block<3, 3>(9, 9) * turn + 0.05 * dt * Eigen::Matrix3d::Identity();
    EXPECT_LT((footCov - footExpected).norm(), 1e-12);
}

// The marginal over a pose's rotation and one of its vectors is over the smaller pose of the two, with the rotation's
// rows and the vector's (docs/guide/groups.md, question 2). The rotation's marginal is its own. A vector's marginal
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

    auto const attitude = prior.marginal<Attitude>();
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(attitude.space())>, Attitude>);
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
// (docs/guide/groups.md, question 2). A is found here from plus() itself, column by column.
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
// T = blockdiag(I, R, R, R, I), and asPose<>() turns them back (docs/guide/groups.md, question 10). A vector's own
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

// Two poses that share the attitude, and their Join.
struct LeftFoot : Linear<3>
{};

struct RightFoot : Linear<3>
{};

struct Legs : PoseGroup<Attitude, LeftFoot, RightFoot>
{};

struct Walking : Emrys::Join<Trunk, Legs>
{};

static_assert(
    std::is_same_v<Emrys::internal::PoseTupleOf<Walking>, std::tuple<Attitude, Position, LeftFoot, RightFoot>>
);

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
// rotation means (docs/guide/groups.md, question 2).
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

// additiveNoise() placed by path on an output whose differences have other sizes than its values: the pose's 12
// rows and one of its parts' 3, each given as a covariance over the block's differences. A part's is in the pose's
// local frame, as its differences are, and says so by localFrame(), here of a diagonal (docs/guide/groups.md, question
// 11).
TEST(GroupParts, AdditiveNoisePlacedOnAPoseAndOnAPart)
{
    Eigen::Matrix<double, 12, 12> const bodyNoise =
        Eigen::Matrix<double, 12, 1>::LinSpaced(12, 0.01, 0.12).asDiagonal();
    Eigen::Matrix3d const biasNoise = 0.002 * Eigen::Matrix3d::Identity();
    auto const hold = Emrys::processModel(
        [](auto const & x, double) {
            return x.eval();
        },
        Emrys::reads(path<Body>, path<Bias>),
        Emrys::writes(path<Body>, path<Bias>),
        Emrys::additiveNoise(Emrys::on<Body>(bodyNoise), Emrys::on<Bias>(biasNoise))
    );
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    auto const predicted = Emrys::propagate(prior, Emrys::fixedStep(hold, 1.0, methods::linearized()));
    StateMatrix expected = priorCovariance();
    expected.topLeftCorner<12, 12>() += bodyNoise;
    expected.bottomRightCorner<3, 3>() += biasNoise;
    StateMatrix const cov = predicted.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((cov - expected).norm(), 1e-12);

    Eigen::Matrix3d const footNoise = Eigen::Vector3d{0.1, 0.2, 0.3}.asDiagonal();
    auto const holdFoot = Emrys::processModel(
        [](auto const & x, double) {
            return x.eval();
        },
        Emrys::reads(path<Body>, path<Bias>),
        Emrys::writes(path<Body>, path<Bias>),
        Emrys::additiveNoise(
            Emrys::on<Emrys::TagPath<Body, Foot>>(Emrys::localFrame(Eigen::Vector3d{0.1, 0.2, 0.3}.asDiagonal()))
        )
    );
    StateMatrix const withFoot = Emrys::propagate(prior, Emrys::fixedStep(holdFoot, 1.0, methods::linearized()))
                                     .covarianceLower()
                                     .selfadjointView<Eigen::Lower>();
    StateMatrix expectedFoot = priorCovariance();
    expectedFoot.block<3, 3>(9, 9) += footNoise;
    EXPECT_LT((withFoot - expectedFoot).norm(), 1e-12);
}

}  // namespace
