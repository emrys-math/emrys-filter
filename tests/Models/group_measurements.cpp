// The measurement models on a Lie group whose Jacobians are formed in closed form ([group-models];
// Models/GroupModels.h): the pose's actions in the parent frame, observedInParent(), and observedInLocal(), each
// checked against the same model written as a plain function and differentiated automatically, each measurement's
// carry against the one named by hand, and an iterated invariant update that keeps the linearization at the prior.

#include "Models/group_problem.h"

using namespace EmrysTest::GroupModels;

// observedInLocal() and observedInParent() on a pose in the parent frame match the same measurements written as plain
// functions and differentiated over the parent frame's differences.
TEST(GroupModels, PoseActionsInTheParentFrameMatchTheFunctions)
{
    Eigen::Vector3d const landmark{4.0, 1.0, -2.0};
    Eigen::Vector3d const arm{0.3, -0.1, 0.2};
    auto const sight = Emrys::observedInLocal<WorldBody>(
        landmark,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const sightByFunction = Emrys::measurementModel(
        [landmark]<typename T>(auto const & in, auto const & x) {
            Eigen::Quaternion<T> const q{UnitQuaternion<>::map(block<WorldAttitude>(in, x))};
            return Eigen::Matrix<T, 3, 1>{q.conjugate() * (landmark - block<Position>(in, x)).eval()};
        },
        Emrys::reads(path<WorldAttitude>, path<Position>),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const fix = Emrys::observedInParent<WorldBody>(
        arm,
        Emrys::on<Position>(1.0),
        Emrys::on<Velocity>(0.5),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const fixByFunction = Emrys::measurementModel(
        [arm]<typename T>(auto const & in, auto const & x) {
            Eigen::Quaternion<T> const q{UnitQuaternion<>::map(block<WorldAttitude>(in, x))};
            return Eigen::Matrix<T, 3, 1>{
                block<Position>(in, x) + T(0.5) * block<Velocity>(in, x) + q * arm.template cast<T>()
            };
        },
        Emrys::reads(path<WorldAttitude>, path<Velocity>, path<Position>),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const prior = GaussianParams<WorldState>{priorMean(), priorCovariance()};
    auto const expectSame = [](auto const & a, auto const & b) {
        ASSERT_TRUE(a.has_value() && b.has_value());
        EXPECT_LT(
            Emrys::minus<WorldState>(a->branches[0].posterior.mean(), b->branches[0].posterior.mean()).norm(),
            1e-11
        );
        EXPECT_LT((full(a->branches[0].posterior) - full(b->branches[0].posterior)).norm(), 1e-11);
    };
    Eigen::Vector3d const z{1.0, 2.5, -3.0};
    // Under the reset, and under the carry that suits each measurement, which it takes when none is named.
    expectSame(
        Emrys::update(prior, Emrys::observe(sight, z, carries::reset())),
        Emrys::update(prior, Emrys::observe(methods::linearized(), sightByFunction, z, carries::reset()))
    );
    expectSame(
        Emrys::update(prior, Emrys::observe(sight, z)),
        Emrys::update(prior, Emrys::observe(methods::linearized(), sightByFunction, z, carries::parent()))
    );
    expectSame(
        Emrys::update(prior, Emrys::observe(fix, z, carries::reset())),
        Emrys::update(prior, Emrys::observe(methods::linearized(), fixByFunction, z, carries::reset()))
    );
    expectSame(
        Emrys::update(prior, Emrys::observe(fix, z)),
        Emrys::update(prior, Emrys::observe(methods::linearized(), fixByFunction, z, carries::local()))
    );
}

TEST(GroupModels, ObservedInBodyMatchesTheFunctionAndCarriesByTheAdjoint)
{
    Eigen::Vector3d const landmark{4.0, 1.0, -2.0};
    auto const sight = Emrys::observedInLocal<Body>(
        landmark,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const byFunction = Emrys::measurementModel(
        [landmark]<typename T>(auto const & in, auto const & x) {
            Eigen::Quaternion<T> const q{UnitQuaternion<>::map(block<Attitude>(in, x))};
            return Eigen::Matrix<T, 3, 1>{q.conjugate() * (landmark - block<Position>(in, x)).eval()};
        },
        Emrys::reads(path<Attitude>, path<Position>),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    Eigen::Vector3d const z{1.0, 2.5, -3.0};
    // No method and no carry named: linearized, with carries::parent().
    auto const updated = Emrys::update(prior, Emrys::observe(sight, z));
    auto const expected = Emrys::update(prior, Emrys::observe(methods::linearized(), byFunction, z, carries::parent()));
    auto const reset = Emrys::update(prior, Emrys::observe(sight, z, carries::reset()));
    ASSERT_TRUE(updated.has_value() && expected.has_value() && reset.has_value());
    EXPECT_LT(
        Emrys::minus<State>(updated->branches[0].posterior.mean(), expected->branches[0].posterior.mean()).norm(),
        1e-11
    );
    EXPECT_LT((full(updated->branches[0].posterior) - full(expected->branches[0].posterior)).norm(), 1e-11);
    // A carry named is taken instead.
    EXPECT_GT((full(updated->branches[0].posterior) - full(reset->branches[0].posterior)).norm(), 1e-4);
}

TEST(GroupModels, ObservedInWorldMatchesTheFunctionAndCarriesNothing)
{
    Eigen::Vector3d const arm{0.3, -0.1, 0.2};
    auto const fix = Emrys::observedInParent<Body>(
        arm,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const byFunction = Emrys::measurementModel(
        [arm]<typename T>(auto const & in, auto const & x) {
            Eigen::Quaternion<T> const q{UnitQuaternion<>::map(block<Attitude>(in, x))};
            return Eigen::Matrix<T, 3, 1>{block<Position>(in, x) + q * arm};
        },
        Emrys::reads(path<Attitude>, path<Position>),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    Eigen::Vector3d const z{2.5, -1.0, 1.2};
    auto const updated = Emrys::update(prior, Emrys::observe(fix, z));
    auto const expected = Emrys::update(prior, Emrys::observe(methods::linearized(), byFunction, z, carries::local()));
    ASSERT_TRUE(updated.has_value() && expected.has_value());
    EXPECT_LT(
        Emrys::minus<State>(updated->branches[0].posterior.mean(), expected->branches[0].posterior.mean()).norm(),
        1e-11
    );
    EXPECT_LT((full(updated->branches[0].posterior) - full(expected->branches[0].posterior)).norm(), 1e-11);

    // A velocity fix: the velocity alone, with no point.
    auto const speed = Emrys::observedInParent<Body>(
        Eigen::Vector3d{Eigen::Vector3d::Zero()},
        Emrys::on<Velocity>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const velocityByMatrix = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Velocity>(Eigen::Matrix3d::Identity())),
        Emrys::additiveNoise(noise())
    );
    auto const bySpeed = Emrys::update(prior, Emrys::observe(speed, z));
    auto const byMatrix = Emrys::update(prior, Emrys::observe(velocityByMatrix, z, carries::local()));
    ASSERT_TRUE(bySpeed.has_value() && byMatrix.has_value());
    EXPECT_LT((full(bySpeed->branches[0].posterior) - full(byMatrix->branches[0].posterior)).norm(), 1e-11);
}

// Under Iterated an invariant carry that matches its measurement's form takes the covariance of the linearization at
// the prior, carried once over the whole step, while the mean iterates: the iterated invariant EKF of Goffin et al.
// (2024), whose one iteration is the invariant EKF ([covariance-carries]). The noise is not isotropic, so
// the last iterate's linearization would give another covariance.
TEST(GroupModels, IteratedInvariantUpdateKeepsTheLinearizationAtThePrior)
{
    Eigen::Vector3d const landmark{4.0, 1.0, -2.0};
    auto const sight = Emrys::observedInLocal<Body>(
        landmark,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const fix = Emrys::observedInParent<Body>(
        Eigen::Vector3d{0.3, -0.1, 0.2},
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Fix{}),
        Emrys::additiveNoise(noise())
    );
    auto const prior = GaussianParams<State>{priorMean(), priorCovariance()};
    auto const once = methods::iterated(methods::linearized(), Emrys::IteratedOptions<double>{.maxIterations = 1});
    auto const iterated = methods::iterated(methods::linearized());

    // The left-invariant filter: a fix, carried by nothing, so the covariance is the plain update's.
    Eigen::Vector3d const fixed{6.5, -4.0, 3.2};
    auto const fixPlain = Emrys::update(prior, Emrys::observe(methods::linearized(), fix, fixed));
    auto const fixOnce = Emrys::update(prior, Emrys::observe(once, fix, fixed));
    auto const fixIterated = Emrys::update(prior, Emrys::observe(iterated, fix, fixed));
    ASSERT_TRUE(fixPlain.has_value() && fixOnce.has_value() && fixIterated.has_value());
    auto const & plainFixPosterior = fixPlain->branches[0].posterior;
    EXPECT_LT(Emrys::minus<State>(fixOnce->branches[0].posterior.mean(), plainFixPosterior.mean()).norm(), 1e-12);
    EXPECT_LT((full(fixOnce->branches[0].posterior) - full(plainFixPosterior)).norm(), 1e-12);
    EXPECT_GT(Emrys::minus<State>(fixIterated->branches[0].posterior.mean(), plainFixPosterior.mean()).norm(), 1e-3);
    EXPECT_LT((full(fixIterated->branches[0].posterior) - full(plainFixPosterior)).norm(), 1e-12);

    // The right-invariant filter: a landmark, carried by the adjoint, once over the whole step.
    Eigen::Vector3d const seen{-1.0, 4.5, -5.0};
    auto const sightPlain = Emrys::update(prior, Emrys::observe(methods::linearized(), sight, seen));
    auto const sightOnce = Emrys::update(prior, Emrys::observe(once, sight, seen));
    auto const sightIterated = Emrys::update(prior, Emrys::observe(iterated, sight, seen));
    ASSERT_TRUE(sightPlain.has_value() && sightOnce.has_value() && sightIterated.has_value());
    auto const & plainSightPosterior = sightPlain->branches[0].posterior;
    EXPECT_LT(Emrys::minus<State>(sightOnce->branches[0].posterior.mean(), plainSightPosterior.mean()).norm(), 1e-12);
    EXPECT_LT((full(sightOnce->branches[0].posterior) - full(plainSightPosterior)).norm(), 1e-12);
    auto const & last = sightIterated->branches[0].posterior;
    EXPECT_GT(Emrys::minus<State>(last.mean(), plainSightPosterior.mean()).norm(), 1e-3);
    // The plain update's covariance before its carry, carried instead over the iterated step.
    StateMatrix expected = full(plainSightPosterior);
    Emrys::DifferenceVector<State> const plainStep = Emrys::minus<State>(plainSightPosterior.mean(), priorMean());
    Emrys::carryCovariance(
        carries::parent(),
        State{},
        StateVector{plainSightPosterior.mean()},
        Emrys::DifferenceVector<State>{-plainStep},
        expected
    );
    Emrys::DifferenceVector<State> const iteratedStep = Emrys::minus<State>(last.mean(), priorMean());
    Emrys::carryCovariance(carries::parent(), State{}, priorMean(), iteratedStep, expected);
    EXPECT_LT((full(last) - expected).norm(), 1e-11);
}
