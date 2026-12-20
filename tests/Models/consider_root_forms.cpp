// A consider update in the square-root form ([consider-states]): it gives the covariance form's update, considers a
// block the model does not read, and its reset leaves the considered block. The U-D form is in consider_ud_form.cpp.

#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "unequal_dimensions.h"
#include "Models/consider_problem.h"
#include "Models/consider_root_forms_problem.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::additiveNoise;
using Emrys::block;
using Emrys::consider;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::path;
using Emrys::reads;

namespace methods = Emrys::methods;
using namespace EmrysTest::Consider;
using namespace EmrysTest::ConsiderRootForms;

// The square-root form's consider update against the covariance form's, under each method: every
// entry of the posterior is the covariance form's to rounding, the considered row's mean is the
// prior's exactly, since the step there is zero, and its variance the prior's to rounding, since the
// Joseph form's root keeps S's rows there; the NIS and log-likelihood are the covariance form's. Through
// a SqrtKalmanFilter, so that the filter's update in place takes it. The scaled range is nonlinear in
// the bias, so an Iterated update agrees only if its iterates keep the bias at the prior, and
// Iterated<Unscented> only if the posterior of the blocks read it spreads its points by keeps the
// bias's variance.
TEST(Consider, TheSquareRootFormGivesTheCovarianceFormsUpdate)
{
    GaussianParams<State> const prior = makePrior();
    auto const process =
        Emrys::blockwise(Emrys::RandomWalk<Position>{0.1}, Emrys::RandomWalk<Bias>{0.1}, Emrys::RandomWalk<Drift>{0.1});
    auto const z = Vector1{5.6};
    auto const check = [&](auto const & method, auto const & model, double tolerance) {
        auto const full = Emrys::update(prior, observe(method, model, z));
        auto const reference = Emrys::update(prior, observe(method, model, z, consider(path<Bias>)));
        auto filter = Emrys::SqrtKalmanFilter{process, Emrys::toSqrt(prior).value()};
        auto const updated = filter.update(observe(method, model, z, consider(path<Bias>)));
        ASSERT_TRUE(full && reference && updated);
        auto const & expected = reference->branches[0].posterior;
        Vector4 const mean = filter.state().mean();
        Matrix4 const cov = *filter.state().covariance();
        EXPECT_LT((mean - Vector4{expected.mean()}).norm(), tolerance);
        EXPECT_EQ(mean(biasRow), prior.mean()(biasRow));
        EXPECT_LT((cov - Matrix4{expected.covarianceLower()}).norm(), tolerance);
        EXPECT_NEAR(cov(biasRow, biasRow), prior.covarianceLower()(biasRow, biasRow), 1e-15);
        EXPECT_NEAR(updated->branches[0].nis(), reference->branches[0].nis(), 1e-13);
        EXPECT_NEAR(updated->logLikelihood(), reference->logLikelihood(), 1e-13);
        // The full update does move the bias, so the test sees a difference.
        EXPECT_GT(std::abs(full->branches[0].posterior.mean()(biasRow) - prior.mean()(biasRow)), 1e-3);
    };
    auto const iterate = Emrys::IteratedOptions<>{.tolerance = 1e-12, .maxIterations = 20};
    auto const range = makeRangeModel(rangeNoise);
    check(methods::linearized(), range, 1e-14);
    auto const scaled = makeScaledRangeModel(rangeNoise);
    check(methods::linearized(), scaled, 1e-14);
    check(methods::iterated(methods::linearized(), iterate), scaled, 1e-10);
    check(methods::iterated(methods::unscented(), iterate), scaled, 1e-10);
}

// The square-root form reaches a considered block the model doesn't read through its rows of the root:
// the drift keeps its mean exactly and its variance to rounding, and its covariance with the rest is
// the covariance form's.
TEST(Consider, TheSquareRootFormConsidersABlockTheModelDoesNotRead)
{
    GaussianParams<State> const prior = makePrior();
    auto const measurement =
        observe(methods::linearized(), makeRangeModel(rangeNoise), Vector1{5.6}, consider(path<Drift>));
    auto const reference = Emrys::update(prior, measurement);
    auto root = Emrys::toSqrt(prior).value();
    ASSERT_TRUE(reference && Emrys::internal::updateInPlace<false>(root, measurement));
    auto const & expected = reference->branches[0].posterior;
    Matrix4 const cov = *root.covariance();
    EXPECT_LT((Vector4{root.mean()} - Vector4{expected.mean()}).norm(), 1e-14);
    EXPECT_EQ(root.mean()(driftRow), prior.mean()(driftRow));
    EXPECT_LT((cov - Matrix4{expected.covarianceLower()}).norm(), 1e-14);
    EXPECT_NEAR(cov(driftRow, driftRow), prior.covarianceLower()(driftRow, driftRow), 1e-15);
    // The drift's covariance with the position did change.
    EXPECT_GT(std::abs(cov(driftRow, 0) - prior.covarianceLower()(driftRow, 0)), 1e-3);
}

// On a pose, the square-root form's consider update of the position, which the model doesn't read, is
// the covariance form's, the attitude's reset included, and the position keeps its mean exactly.
TEST(Consider, TheSquareRootFormsResetLeavesTheConsideredBlock)
{
    namespace ud = EmrysTest::UnequalDimensions;
    GaussianParams<ud::Pose> const prior = ud::pose();
    Eigen::Vector3d const body = Eigen::Vector3d::UnitX();
    auto const model = measurementModel(
        [body]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return EmrysTest::rotate(Eigen::Matrix<T, 4, 1>{block<ud::Orientation>(inSpace, x)}, body).eval();
        },
        reads(path<ud::Orientation>),
        additiveNoise(GaussianParams<Linear<3>>{Eigen::Vector3d::Zero(), 0.001 * Eigen::Matrix3d::Identity()})
    );
    Eigen::Vector3d const observed = EmrysTest::rotate(
        EmrysTest::multiply(ud::turned, EmrysTest::exponential(Eigen::Vector3d{0.2, -0.1, 0.15})),
        body
    );
    auto const measurement = observe(methods::linearized(), model, observed, consider(path<ud::Position>));
    auto const reference = Emrys::update(prior, measurement);
    auto root = Emrys::toSqrt(prior).value();
    ASSERT_TRUE(reference && Emrys::internal::updateInPlace<false>(root, measurement));
    auto const & expected = reference->branches[0].posterior;
    using Matrix5 = Eigen::Matrix<double, 5, 5>;
    Matrix5 const cov = *root.covariance();
    EXPECT_LT((root.mean().template head<4>() - expected.mean().template head<4>()).norm(), 1e-14);
    EXPECT_EQ(Eigen::Vector2d{root.mean().template tail<2>()}, Eigen::Vector2d{prior.mean().tail<2>()});
    EXPECT_LT((cov - Matrix5{expected.covarianceLower()}).norm(), 1e-13);
    // The attitude moved enough for the reset to matter.
    EXPECT_GT(Emrys::minus(prior.space(), root.mean(), prior.mean()).template head<3>().norm(), 0.05);
}
