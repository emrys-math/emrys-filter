// A consider update in the U-D form ([consider-states]): it gives the covariance form's update, and two correlated
// readings are considered as one measurement in the square-root and U-D forms. The square-root form's other cases are
// in consider_root_forms.cpp.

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

using EmrysTest::FormFilters::spreadAsIn;

namespace methods = Emrys::methods;
using namespace EmrysTest::Consider;
using namespace EmrysTest::ConsiderRootForms;

// The U-D form's consider update against the covariance form's, as the square-root form's is above:
// every entry of the posterior to rounding, the considered mean exactly, its variance to rounding, and
// the NIS and log-likelihood the covariance form's. The measurement is one scalar, so the whole gain is
// the scalar's.
TEST(Consider, TheUdFormGivesTheCovarianceFormsUpdate)
{
    GaussianParams<State> const prior = makePrior();
    auto const process =
        Emrys::blockwise(Emrys::RandomWalk<Position>{0.1}, Emrys::RandomWalk<Bias>{0.1}, Emrys::RandomWalk<Drift>{0.1});
    auto const z = Vector1{5.6};
    auto const check = [&](auto const & method, auto const & model, double tolerance) {
        auto const upper = spreadAsIn<Emrys::UdGaussianParams<State>>(method);
        auto const reference = Emrys::update(prior, observe(upper, model, z, consider(path<Bias>)));
        auto filter = Emrys::UdKalmanFilter{process, Emrys::toUd(prior).value()};
        auto const updated = filter.update(observe(method, model, z, consider(path<Bias>)));
        ASSERT_TRUE(reference && updated);
        auto const & expected = reference->branches[0].posterior;
        Vector4 const mean = filter.state().mean();
        Matrix4 const cov = *filter.state().covariance();
        EXPECT_LT((mean - Vector4{expected.mean()}).norm(), tolerance);
        EXPECT_EQ(mean(biasRow), prior.mean()(biasRow));
        EXPECT_LT((cov - Matrix4{expected.covarianceLower()}).norm(), tolerance);
        EXPECT_NEAR(cov(biasRow, biasRow), prior.covarianceLower()(biasRow, biasRow), 1e-15);
        EXPECT_NEAR(updated->branches[0].nis(), reference->branches[0].nis(), 1e-13);
        EXPECT_NEAR(updated->logLikelihood(), reference->logLikelihood(), 1e-13);
    };
    auto const iterate = Emrys::IteratedOptions<>{.tolerance = 1e-12, .maxIterations = 20};
    auto const range = makeRangeModel(rangeNoise);
    check(methods::linearized(), range, 1e-14);
    auto const scaled = makeScaledRangeModel(rangeNoise);
    check(methods::linearized(), scaled, 1e-14);
    check(methods::iterated(methods::linearized(), iterate), scaled, 1e-10);
    check(methods::iterated(methods::unscented(), iterate), scaled, 1e-10);
}

// Two readings with correlated noise, considering the bias, which both read, and the drift, which
// neither does. The U-D form decorrelates the readings and folds them one at a time, so it gives the
// consider update of the whole measurement only by zeroing rows of the whole measurement's gain: a
// second reading folded after the first had kept the prior's P_cc would see a different covariance.
// The square-root and U-D forms both give the covariance form's posterior.
TEST(Consider, TwoCorrelatedReadingsAreConsideredAsOneMeasurement)
{
    GaussianParams<State> const prior = makePrior();
    auto const model = measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const p = block<Position>(inSpace, x);
            T const b = block<Bias>(inSpace, x)(0);
            return Eigen::Matrix<T, 2, 1>{Eigen::numext::sqrt(T(p.squaredNorm())) + b, p(0) - p(1) + T(2) * b};
        },
        reads(path<Position>, path<Bias>),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Matrix2d{{0.04, 0.012}, {0.012, 0.09}}})
    );
    auto const measurement =
        observe(methods::linearized(), model, Eigen::Vector2d{5.6, -0.7}, consider(path<Bias>, path<Drift>));
    auto const reference = Emrys::update(prior, measurement);
    auto root = Emrys::toSqrt(prior).value();
    auto ud = Emrys::toUd(prior).value();
    ASSERT_TRUE(reference);
    ASSERT_TRUE(Emrys::internal::updateInPlace<false>(root, measurement));
    ASSERT_TRUE(Emrys::internal::updateInPlace<false>(ud, measurement));
    auto const & expected = reference->branches[0].posterior;
    auto const check = [&](auto const & state) {
        Vector4 const mean = state.mean();
        Matrix4 const cov = *state.covariance();
        EXPECT_LT((mean - Vector4{expected.mean()}).norm(), 1e-14);
        EXPECT_LT((cov - Matrix4{expected.covarianceLower()}).norm(), 1e-14);
        for (Eigen::Index const c : {biasRow, driftRow})
        {
            EXPECT_EQ(mean(c), prior.mean()(c)) << c;
        }
        Eigen::Matrix2d const considered{
            {cov(biasRow, biasRow), cov(biasRow, driftRow)},
            {cov(driftRow, biasRow), cov(driftRow, driftRow)}
        };
        Matrix4 const priorCov = prior.covarianceLower();
        Eigen::Matrix2d const priorConsidered{
            {priorCov(biasRow, biasRow), priorCov(biasRow, driftRow)},
            {priorCov(driftRow, biasRow), priorCov(driftRow, driftRow)}
        };
        EXPECT_LT((considered - priorConsidered).norm(), 1e-15);
    };
    check(root);
    check(ud);
}
