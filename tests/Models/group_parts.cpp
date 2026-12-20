// Models that read or write a part of a PoseGroup ([pose-parts]): a measurement that reads the position alone, as a
// function and as a matrix, or two parts, which reads the smaller pose; process models side by side that each write
// some parts of one pose, one of them returning its Jacobian; and additive noise placed on a pose and on a part. A
// part's differences are steps in the pose's frame, so a model that names a part sees the part's own values and
// differences, and the library turns between the two. Expected values come from the same models written over the
// whole state, which reads and writes the pose as one block and is differentiated through the pose's own plus() and
// minus(). The marginals and conditionals are in group_part_marginals.cpp, and the trees of poses in
// group_part_trees.cpp.

#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/PoseConversion.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Simulation.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include "Models/group_parts_problem.h"

#include <Eigen/Geometry>

#include <cmath>
#include <numbers>
#include <random>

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

static_assert(Emrys::internal::posePartOf<Tree, Shin> == Emrys::internal::PosePart::none);
static_assert(Emrys::internal::posePartOf<Tree, Knee> == Emrys::internal::PosePart::rotation);
static_assert(Emrys::internal::posePartOf<Tree, Ankle> == Emrys::internal::PosePart::vectors);
static_assert(Emrys::internal::posePartOf<Tree, Position> == Emrys::internal::PosePart::vectors);
static_assert(
    std::is_same_v<Emrys::internal::PoseLocationOf<Tree, Ankle>::type::UnitPath, Emrys::TagPath<Robot, Shin>>
);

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
    // through the position's local-frame differences.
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

// A simulated measurement of a part is its function's value at the state: one that writes its Jacobian, which the
// library turns into the state's differences, draws what one that returns its value alone draws from the same seed.
TEST(GroupParts, ASimulatedMeasurementOfAPartIsItsValue)
{
    auto const byValue = Emrys::measurementModel(
        [](auto const & in, auto const & x) {
            return block<Position>(in, x).eval();
        },
        Emrys::reads(path<Position>),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(fixNoise())
    );
    auto const byJacobian = Emrys::measurementModel(
        [](auto const & in, auto const &, auto const & x, auto & output) {
            Emrys::value(output) = block<Position>(in, x);
            if (Emrys::wantsJacobian<Position>(output))
            {
                Emrys::jacobian<Position>(output) = Eigen::Matrix3d::Identity();
            }
        },
        Emrys::writesJacobians(),
        Emrys::reads(path<Position>),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(fixNoise())
    );
    auto first = std::mt19937_64{3};
    auto second = std::mt19937_64{3};
    Eigen::Vector3d const a = Emrys::simulate(State{}, priorMean(), byValue, first);
    Eigen::Vector3d const b = Emrys::simulate(State{}, priorMean(), byJacobian, second);
    EXPECT_EQ(a, b);
}

// A read of vectors of a pose takes the smaller pose of the rotation and the vectors read, in the order read, and
// no other vector; a rotation read alone is its own block ([pose-parts]).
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
    // Q of a constant-velocity model over dt, over the pose's differences: the same in the local frame, being
    // isotropic.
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

static_assert(
    std::is_same_v<Emrys::internal::PoseTupleOf<Walking>, std::tuple<Attitude, Position, LeftFoot, RightFoot>>
);

// additiveNoise() placed by path on an output whose differences have other sizes than its values: the pose's 12
// rows and one of its parts' 3, each given as a covariance over the block's differences. A part's is in the pose's
// local frame, as its differences are, and says so by localFrame(), here of a diagonal ([pose-parts]).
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
