// linearizedAbout() ([linearization-reference]) with mixture noise, which branches from the one linearization, on a
// unit quaternion, where a model's own Jacobian and the differentiated one agree about a point, and in a KalmanFilter,
// whose update is the free update, with mixture noise reduced as the free branches are.

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>

#include "Models/linearized_about_problem.h"
#include "Models/iterated_problem.h"

using namespace EmrysTest::IteratedProblem;

using Emrys::GaussianMixtureParams;
using Emrys::KalmanFilter;
using Emrys::linearizedAbout;

namespace methods = Emrys::methods;
using namespace EmrysTest::LinearizedAbout;

// With mixture noise the one linearization about the reference serves every component: each branch's
// posterior is the update about the reference with that component alone.
TEST(LinearizedAbout, MixtureNoiseBranchesFromOneLinearization)
{
    GaussianParams<State> const prior = makePoorPrior();
    auto noise = GaussianMixtureParams<RangeBearingSpace>{RangeBearingSpace{}};
    noise.add(std::log(0.8), Eigen::Vector2d::Zero(), rangeBearingNoise);
    noise.add(std::log(0.2), Eigen::Vector2d{0.5, 0.0}, 25.0 * rangeBearingNoise);
    auto const about = linearizedAbout(nearTarget);
    auto const updated =
        Emrys::update(prior, observe(methods::linearized(), makeRangeBearingModel(noise), rangeAndBearing), about);
    ASSERT_TRUE(updated);
    ASSERT_EQ(updated->branches.size(), 2u);
    std::size_t k = 0;
    for (auto const & entry : noise)
    {
        auto const alone = Emrys::update(
            prior,
            observe(methods::linearized(), makeRangeBearingModel(entry.component), rangeAndBearing),
            about
        );
        ASSERT_TRUE(alone);
        expectSameGaussian(updated->branches[k].posterior, alone->branches.front().posterior, 1e-14);
        ++k;
    }
}

// On a unit quaternion a gyroscope-driven step about a point away from the mean takes its Jacobian
// there: a model that returns it [returned-jacobians] and the same model differentiated agree to
// rounding, and about the mean itself the propagation is the propagation without a reference.
TEST(LinearizedAbout, PropagateAboutAPointOnAUnitQuaternion)
{
    GaussianParams<GyroState> const prior = makeGyroInitial();
    auto const rate = Emrys::sure<GyroRate>(Eigen::Vector3d{0.3, -0.2, 0.5});
    double const dt = 0.1;
    auto step = Eigen::Matrix<double, 6, 1>{};
    step << 0.05, -0.04, 0.03, 0.002, 0.001, -0.003;
    Eigen::Matrix<double, 7, 1> const point = Emrys::plus(prior.space(), prior.mean(), step);
    auto const about = linearizedAbout(point);

    auto const given = Emrys::propagate(methods::linearized(), prior, makeGyroModel<GyroTurn>(), dt, about, rate);
    auto const differentiated =
        Emrys::propagate(methods::linearized(), prior, makeGyroModel<DifferentiatedGyroTurn>(), dt, about, rate);
    EXPECT_LT(Emrys::minus(prior.space(), given.mean(), differentiated.mean()).norm(), 1e-12);
    EXPECT_LT((given.covarianceLower() - differentiated.covarianceLower()).norm(), 1e-12);

    auto const plain = Emrys::propagate(methods::linearized(), prior, makeGyroModel<GyroTurn>(), dt, rate);
    auto const atMean = Emrys::propagate(
        methods::linearized(),
        prior,
        makeGyroModel<GyroTurn>(),
        dt,
        linearizedAbout(prior.mean()),
        rate
    );
    EXPECT_LT(Emrys::minus(prior.space(), atMean.mean(), plain.mean()).norm(), 1e-12);
    EXPECT_LT((atMean.covarianceLower() - plain.covarianceLower()).norm(), 1e-12);
    // The point moved the propagation: the step is not affine in the bias.
    EXPECT_GT((given.covarianceLower() - plain.covarianceLower()).norm(), 1e-9);
    // The reference is a named argument, given after the input as well as before it.
    auto const after = Emrys::propagate(methods::linearized(), prior, makeGyroModel<GyroTurn>(), dt, rate, about);
    expectSameGaussian(after, given, 0.0);
}

// A KalmanFilter's update about a reference is the free update about it, whose one branch it keeps, and
// the update into a reused result fills the same.
TEST(LinearizedAbout, KalmanFilterUpdateIsTheFreeUpdate)
{
    GaussianParams<State> const prior = makePoorPrior();
    auto const measurement = makeRangeBearing(rangeAndBearing, methods::linearized());
    auto const about = linearizedAbout(nearTarget);
    auto const expected = Emrys::update(prior, measurement, about);
    ASSERT_TRUE(expected);
    auto filter = KalmanFilter{makeModel(), prior};
    auto const report = filter.update(measurement, about);
    ASSERT_TRUE(report);
    expectSameGaussian(filter.state(), expected->branches.front().posterior, 1e-14);
    EXPECT_NEAR(report->logLikelihood(), expected->logLikelihood(), 1e-14);

    auto reused = KalmanFilter{makeModel(), prior};
    auto result = *report;
    result.branches.front().logWeight = 1.0;
    ASSERT_TRUE(reused.update(measurement, about, Emrys::reductions::collapse(), result));
    expectSameGaussian(reused.state(), filter.state(), 0.0);
    EXPECT_EQ(result.branches.front().logWeight, report->branches.front().logWeight);

    // The reference is a named argument, given after the policy as well as before it.
    auto after = KalmanFilter{makeModel(), prior};
    ASSERT_TRUE(after.update(measurement, Emrys::reductions::collapse(), about));
    expectSameGaussian(after.state(), filter.state(), 0.0);
    auto reusedAfter = KalmanFilter{makeModel(), prior};
    ASSERT_TRUE(reusedAfter.update(measurement, Emrys::reductions::collapse(), about, result));
    expectSameGaussian(reusedAfter.state(), filter.state(), 0.0);
}

// A KalmanFilter's update about a reference under mixture noise, whose branches are as many as the noise's components,
// reduces the free update's branches by its policy: Collapse matches the moments of the branches by hand, and Select
// keeps the branch of the greatest weight. The update into a reused result, which holds the branches between calls, is
// the same update and leaves the same result as the returning one.
TEST(LinearizedAbout, KalmanFilterUpdateWithMixtureNoiseReducesTheFreeBranches)
{
    GaussianParams<State> const prior = makePoorPrior();
    auto noise = GaussianMixtureParams<RangeBearingSpace>{RangeBearingSpace{}};
    noise.add(std::log(0.8), Eigen::Vector2d::Zero(), rangeBearingNoise);
    noise.add(std::log(0.2), Eigen::Vector2d{0.5, 0.0}, 25.0 * rangeBearingNoise);
    auto const measurement = observe(methods::linearized(), makeRangeBearingModel(noise), rangeAndBearing);
    auto const about = linearizedAbout(nearTarget);
    auto const free = Emrys::update(prior, measurement, about);
    ASSERT_TRUE(free);
    ASSERT_EQ(free->branches.size(), 2u);

    auto const normalizer = std::log(std::exp(free->branches[0].logWeight) + std::exp(free->branches[1].logWeight));
    Vector4 mean = Vector4::Zero();
    for (auto const & branch : free->branches)
    {
        mean += std::exp(branch.logWeight - normalizer) * branch.posterior.mean();
    }
    Matrix4 covariance = Matrix4::Zero();
    for (auto const & branch : free->branches)
    {
        Vector4 const offset = branch.posterior.mean() - mean;
        covariance += std::exp(branch.logWeight - normalizer)
                    * (Matrix4{branch.posterior.covarianceLower()} + offset * offset.transpose());
    }

    auto collapsing = KalmanFilter{makeModel(), prior};
    auto const collapsed = collapsing.update(measurement, about);
    ASSERT_TRUE(collapsed);
    EXPECT_TRUE(collapsed->accepted);
    EXPECT_LE((collapsing.state().mean() - mean).norm(), 1e-12);
    EXPECT_LE((Matrix4{collapsing.state().covarianceLower()} - covariance).norm(), 1e-12);
    EXPECT_EQ(collapsed->branches.size(), 2u);
    EXPECT_NEAR(collapsed->logLikelihood(), free->logLikelihood(), 1e-14);

    auto selecting = KalmanFilter{makeModel(), prior};
    ASSERT_TRUE(selecting.update(measurement, about, Emrys::reductions::select()));
    auto const heavier = free->branches[0].logWeight >= free->branches[1].logWeight ? 0u : 1u;
    expectSameGaussian(selecting.state(), free->branches[heavier].posterior, 1e-14);

    auto reused = KalmanFilter{makeModel(), prior};
    auto result = *collapsed;
    result.branches.front().logWeight = 1.0;
    ASSERT_TRUE(reused.update(measurement, about, Emrys::reductions::collapse(), result));
    expectSameGaussian(reused.state(), collapsing.state(), 0.0);
    ASSERT_EQ(result.branches.size(), 2u);
    for (std::size_t k = 0; k < 2; ++k)
    {
        EXPECT_EQ(result.branches[k].logWeight, collapsed->branches[k].logWeight);
        EXPECT_EQ(result.branches[k].nis(), collapsed->branches[k].nis());
    }
    EXPECT_EQ(result.logLikelihood(), collapsed->logLikelihood());
}
