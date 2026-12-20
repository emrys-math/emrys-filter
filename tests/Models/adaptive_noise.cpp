// A measurement's noise replaced or adapted for one call (decisions.md [adaptive-noise]): measurementNoise() of a
// covariance replaces the model's under any method; variationalBayes() with an InverseGamma prior is Sarkka and
// Nummenmaa's algorithm 1, with an InverseWishart prior Sarkka and Hartikainen's algorithm 1, and with
// uncertainPrediction() Huang et al.'s algorithm 1, each against hand code of the paper's equations on a linear fix,
// the posterior noise written back; StudentT noise is Piche et al.'s algorithm 1, by default, and a Gaussian's update
// in the limit of many degrees of freedom; mEstimator() with Huber's loss is the plain update within the threshold
// and reweights an outlier as Watson et al.'s eq. 8; Huber's threshold and efficiency; and processNoise() replaces
// the model's Q for one step. Headers under test: Models/AdaptiveNoise.h, Models/Methods.h, Models/Measurement.h,
// Models/IteratedUpdate.h, Models/ProcessModel.h.

#include <EmrysFilter/Distributions/InverseGamma.h>
#include <EmrysFilter/Distributions/InverseWishart.h>
#include <EmrysFilter/Distributions/StudentT.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/AdaptiveNoise.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"

#include <cmath>
#include <type_traits>

using namespace EmrysTest::FormFilters;

using Emrys::affine;
using Emrys::forgetting;
using Emrys::InverseGamma;
using Emrys::InverseWishart;
using Emrys::KalmanFilter;
using Emrys::measurementNoise;
using Emrys::on;
using Emrys::processModel;
using Emrys::processNoise;
using Emrys::StudentT;
using Emrys::uncertainPrediction;

namespace losses = Emrys::losses;

namespace
{

// The covariance of g with both triangles filled.
template <typename G>
auto
full(G const & g)
{
    using Matrix = std::remove_cvref_t<decltype(g.covarianceLower())>;
    return Matrix{g.covarianceLower().template selfadjointView<Eigen::Lower>()};
}

using Matrix24 = Eigen::Matrix<double, 2, 4>;

Matrix24 const fixJacobian = (Matrix24{} << Eigen::Matrix2d::Identity(), Eigen::Matrix2d::Zero()).finished();

// A fix of the position with no noise of its own, which the call gives.
auto const bareFix = measurementModel(
    [](auto const & inSpace, auto const &, auto const & x) {
        return block<Position>(inSpace, x);
    },
    reads(path<Position>),
    outputSpace(Linear<2>{})
);

// The same fix, affine, as Huang et al.'s linear model.
auto const affineFix = measurementModel(affine(on<Position>(Eigen::Matrix2d::Identity())), outputSpace(Linear<2>{}));

// One Kalman update of (m, P) by z = H x + v, v ~ N(0, R).
struct HandUpdate
{
    Vector4 mean;
    Matrix4 cov;
};

HandUpdate
kalman(Vector4 const & m, Matrix4 const & p, Eigen::Vector2d const & z, Eigen::Matrix2d const & r)
{
    Eigen::Matrix2d const s = fixJacobian * p * fixJacobian.transpose() + r;
    Eigen::Matrix<double, 4, 2> const k = p * fixJacobian.transpose() * s.inverse();
    return {m + k * (z - fixJacobian * m), p - k * s * k.transpose()};
}

// E[(z - H x)(z - H x)^T] over N(m, P).
Eigen::Matrix2d
expectedOuter(HandUpdate const & u, Eigen::Vector2d const & z)
{
    Eigen::Vector2d const r = z - fixJacobian * u.mean;
    return r * r.transpose() + fixJacobian * u.cov * fixJacobian.transpose();
}

Eigen::Vector2d const z{2.5, -1.5};

}  // namespace

// measurementNoise(R) is the update of a model whose noise is R, under any method.
TEST(AdaptiveNoise, AFixedNoiseReplacesTheModels)
{
    auto const given = update(makeInitial(), observe(methods::linearized(), bareFix, z, measurementNoise(fixNoise)));
    auto const own = update(makeInitial(), makeFix(z));
    ASSERT_TRUE(given && own);
    EXPECT_LT((given->branches[0].posterior.mean() - own->branches[0].posterior.mean()).norm(), 1e-13);
    EXPECT_LT((full(given->branches[0].posterior) - full(own->branches[0].posterior)).norm(), 1e-13);
    auto const unscented = update(makeInitial(), observe(methods::unscented(), bareFix, z, measurementNoise(fixNoise)));
    ASSERT_TRUE(unscented);
    EXPECT_LT((unscented->branches[0].posterior.mean() - own->branches[0].posterior.mean()).norm(), 1e-12);
}

// Sarkka and Nummenmaa (2009), algorithm 1: alpha = 1/2 + rho alpha, beta = rho beta + (1/2) E[(z - Hx)_i^2], the
// update with diag(beta / alpha), N times; the posterior written back.
TEST(AdaptiveNoise, AnInverseGammaPriorIsSarkkaAndNummenmaa)
{
    double const rho = 0.9;
    std::size_t const n = 3;
    auto noise = InverseGamma<Linear<2>>::fromMeanAndDegreesOfFreedom(Eigen::Vector2d{0.5, 2.0}, 5.0);
    Eigen::Vector2d const alpha = (rho * noise.shape().array() + 0.5).matrix();
    Eigen::Vector2d const predictedBeta = rho * noise.scale();
    Eigen::Vector2d beta = predictedBeta;
    auto const prior = makeInitial();
    HandUpdate u{prior.mean(), full(prior)};
    for (std::size_t i = 0; i < n; ++i)
    {
        u = kalman(prior.mean(), full(prior), z, Eigen::Matrix2d{beta.cwiseQuotient(alpha).asDiagonal()});
        beta = predictedBeta + 0.5 * expectedOuter(u, z).diagonal();
    }

    auto const result = update(
        prior,
        observe(
            methods::variationalBayes(methods::linearized(), {.iterations = n}),
            bareFix,
            z,
            measurementNoise(noise, forgetting(rho))
        )
    );
    ASSERT_TRUE(result);
    EXPECT_LT((result->branches[0].posterior.mean() - u.mean).norm(), 1e-12);
    EXPECT_LT((full(result->branches[0].posterior) - u.cov).norm(), 1e-12);
    EXPECT_LT((noise.shape() - alpha).norm(), 1e-14);
    EXPECT_LT((noise.scale() - beta).norm(), 1e-12);
}

// Sarkka and Hartikainen (2013), algorithm 1: nu = 1 + rho (nu - p - 1) + p + 1, V = rho V + E[(z - Hx)(z - Hx)^T],
// the update with V / (nu - p - 1), N times.
TEST(AdaptiveNoise, AnInverseWishartPriorIsSarkkaAndHartikainen)
{
    double const rho = 0.95;
    std::size_t const n = 4;
    auto noise = InverseWishart<Linear<2>>::fromMeanAndDegreesOfFreedom(fixNoise, 8.0).value();
    double const nu = rho * (noise.degreesOfFreedom() - 3.0) + 3.0 + 1.0;
    Eigen::Matrix2d const predictedScale = rho * noise.scaleMatrix();
    Eigen::Matrix2d scale = predictedScale;
    auto const prior = makeInitial();
    HandUpdate u{prior.mean(), full(prior)};
    for (std::size_t i = 0; i < n; ++i)
    {
        u = kalman(prior.mean(), full(prior), z, scale / (nu - 3.0));
        scale = predictedScale + expectedOuter(u, z);
    }

    auto const result = update(
        prior,
        observe(
            methods::variationalBayes(methods::linearized(), {.iterations = n}),
            bareFix,
            z,
            measurementNoise(noise, forgetting(rho))
        )
    );
    ASSERT_TRUE(result);
    EXPECT_LT((result->branches[0].posterior.mean() - u.mean).norm(), 1e-12);
    EXPECT_LT((full(result->branches[0].posterior) - u.cov).norm(), 1e-12);
    EXPECT_NEAR(noise.degreesOfFreedom(), nu, 1e-13);
    EXPECT_LT((noise.scaleMatrix() - scale).norm(), 1e-11);
}

// A filter carries the prior from update to update through the reference.
TEST(AdaptiveNoise, AFilterCarriesThePriorBetweenUpdates)
{
    auto noise = InverseWishart<Linear<2>>::fromMeanAndDegreesOfFreedom(fixNoise, 8.0).value();
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    for (int k = 0; k < 3; ++k)
    {
        filter.propagate(timeStep);
        auto const result = filter.update(observe(methods::variationalBayes(), bareFix, z, measurementNoise(noise)));
        ASSERT_TRUE(result && result->accepted);
    }
    EXPECT_NEAR(noise.degreesOfFreedom(), 11.0, 1e-12);
}

// Huang et al. (2018), algorithm 1: q(P) and q(R) from the current q(x), the prior's first, then the update with
// E[P^-1]^-1 = (A + tau P~) / (tau + 1) and E[R^-1]^-1 = U / (u - m - 1).
TEST(AdaptiveNoise, UncertainPredictionIsHuang)
{
    double const tau = 3.0;
    double const rho = 0.98;
    std::size_t const n = 5;
    auto noise = InverseWishart<Linear<2>>::fromMeanAndDegreesOfFreedom(fixNoise, 8.0).value();
    double const u = rho * (noise.degreesOfFreedom() - 3.0) + 3.0 + 1.0;
    Eigen::Matrix2d const predictedScale = rho * noise.scaleMatrix();
    auto const prior = makeInitial();
    Matrix4 const nominal = full(prior);
    HandUpdate current{prior.mean(), nominal};
    Eigen::Matrix2d scale = predictedScale;
    for (std::size_t i = 0; i < n; ++i)
    {
        Vector4 const moved = current.mean - prior.mean();
        Matrix4 const predictedCov = (current.cov + moved * moved.transpose() + tau * nominal) / (tau + 1.0);
        scale = predictedScale + expectedOuter(current, z);
        current = kalman(prior.mean(), predictedCov, z, scale / (u - 3.0));
    }

    auto const result = update(
        prior,
        observe(
            methods::variationalBayes(methods::linearized(), {.iterations = n}),
            affineFix,
            z,
            measurementNoise(noise, forgetting(rho)),
            uncertainPrediction(tau)
        )
    );
    ASSERT_TRUE(result);
    EXPECT_LT((result->branches[0].posterior.mean() - current.mean).norm(), 1e-12);
    EXPECT_LT((full(result->branches[0].posterior) - current.cov).norm(), 1e-12);
    EXPECT_LT((noise.scaleMatrix() - scale).norm(), 1e-11);
}

// Piche et al. (2012), algorithm 1: lambda = 1, then N updates with R / lambda, lambda = (nu + d) / (nu + gamma),
// gamma = tr(E[(z - Hx)(z - Hx)^T] R^-1); the default for StudentT noise.
TEST(AdaptiveNoise, StudentTNoiseIsPiche)
{
    double const nu = 4.0;
    auto const t = StudentT<Linear<2>>::create(Eigen::Vector2d::Zero(), fixNoise, nu).value();
    auto const model = measurementModel(
        [](auto const & inSpace, auto const &, auto const & x) {
            return block<Position>(inSpace, x);
        },
        reads(path<Position>),
        additiveNoise(t)
    );
    Eigen::Vector2d const outlier{9.0, -7.0};
    auto const prior = makeInitial();
    double lambda = 1.0;
    HandUpdate u{prior.mean(), full(prior)};
    for (std::size_t i = 0; i < 5; ++i)
    {
        u = kalman(prior.mean(), full(prior), outlier, fixNoise / lambda);
        double const gamma = (fixNoise.inverse() * expectedOuter(u, outlier)).trace();
        lambda = (nu + 2.0) / (nu + gamma);
    }
    auto const byDefault = update(prior, observe(methods::linearized(), model, outlier));
    auto const named = update(prior, observe(methods::variationalBayes(), model, outlier));
    ASSERT_TRUE(byDefault && named);
    EXPECT_LT((byDefault->branches[0].posterior.mean() - u.mean).norm(), 1e-12);
    EXPECT_LT((full(byDefault->branches[0].posterior) - u.cov).norm(), 1e-12);
    EXPECT_LT((named->branches[0].posterior.mean() - u.mean).norm(), 1e-12);
    // The outlier moves the state less than under Gaussian noise of the scale.
    auto const gaussian = update(prior, makeFix(outlier));
    ASSERT_TRUE(gaussian);
    EXPECT_LT((u.mean - prior.mean()).norm(), (gaussian->branches[0].posterior.mean() - prior.mean()).norm());
}

// With many degrees of freedom, StudentT noise is the Gaussian of its scale.
TEST(AdaptiveNoise, StudentTWithManyDegreesOfFreedomIsGaussian)
{
    auto const t = StudentT<Linear<2>>::create(Eigen::Vector2d::Zero(), fixNoise, 1e9).value();
    auto const model = measurementModel(
        [](auto const & inSpace, auto const &, auto const & x) {
            return block<Position>(inSpace, x);
        },
        reads(path<Position>),
        additiveNoise(t)
    );
    auto const student = update(makeInitial(), observe(methods::linearized(), model, z));
    auto const gaussian = update(makeInitial(), makeFix(z));
    ASSERT_TRUE(student && gaussian);
    EXPECT_LT((student->branches[0].posterior.mean() - gaussian->branches[0].posterior.mean()).norm(), 1e-7);
}

// Huber's threshold for 95% efficiency is 1.345, the efficiency formula inverts, and fromThreshold() is constexpr.
TEST(AdaptiveNoise, HuberThresholdAndEfficiency)
{
    constexpr auto paper = losses::Huber::fromThreshold(1.5);
    static_assert(paper.threshold() == 1.5);
    static_assert(losses::huber().threshold() == 1.3449975085120447);
    EXPECT_NEAR(Emrys::internal::huberEfficiency(losses::huber().threshold()), 0.95, 1e-12);
    EXPECT_NEAR(losses::Huber::fromEfficiency(0.95).threshold(), 1.3449975085120447, 1e-9);
    EXPECT_NEAR(losses::Huber::fromEfficiency(0.99).threshold(), 2.010, 1e-3);
    EXPECT_EQ(paper.weight(1.0), 1.0);
    EXPECT_EQ(paper.weight(-3.0), 0.5);
}

// Within the threshold everywhere, the M-estimator is the plain update; an outlier beyond it has its variance divided
// by its weight, along the whitened residual (Watson et al. 2019, eq. 8).
TEST(AdaptiveNoise, TheMEstimatorReweightsAnOutlier)
{
    auto const prior = makeInitial();
    auto const model = measurementModel(
        [](auto const & inSpace, auto const &, auto const & x) {
            return block<Position>(inSpace, x);
        },
        reads(path<Position>),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), fixNoise})
    );
    Eigen::Vector2d const near{0.1, -0.1};
    auto const quiet = update(prior, observe(methods::mEstimator(losses::huber()), model, near));
    auto const plain = update(prior, makeFix(near));
    ASSERT_TRUE(quiet && plain);
    EXPECT_LT((quiet->branches[0].posterior.mean() - plain->branches[0].posterior.mean()).norm(), 1e-12);

    Eigen::Vector2d const outlier{9.0, -7.0};
    auto const k = losses::huber();
    Eigen::Matrix2d const root = fixNoise.llt().matrixL();
    auto const robust = update(prior, observe(methods::mEstimator(losses::huber()), model, outlier));
    ASSERT_TRUE(robust);
    // The fifth update is with the noise the fourth posterior's residual gave.
    HandUpdate last{prior.mean(), full(prior)};
    Eigen::Matrix2d r = fixNoise;
    for (std::size_t i = 0; i < 5; ++i)
    {
        last = kalman(prior.mean(), full(prior), outlier, r);
        if (i + 1 < 5)
        {
            Eigen::Vector2d const e =
                root.triangularView<Eigen::Lower>().solve(Eigen::Vector2d{outlier - fixJacobian * last.mean});
            Eigen::Vector2d inverse;
            for (int j = 0; j < 2; ++j)
            {
                inverse(j) = 1.0 / k.weight(e(j));
            }
            r = root * inverse.asDiagonal() * root.transpose();
        }
    }
    EXPECT_LT((robust->branches[0].posterior.mean() - last.mean).norm(), 1e-12);
}

// processNoise(Q) for one step is the step of the model whose Q it is.
TEST(AdaptiveNoise, ProcessNoiseReplacesTheModelsQ)
{
    Matrix4 f = Matrix4::Identity();
    f.topRightCorner<2, 2>() = timeStep * Eigen::Matrix2d::Identity();
    Matrix4 const q = Vector4{0.01, 0.02, 0.1, 0.2}.asDiagonal();
    Matrix4 const given = Vector4{0.3, 0.1, 0.05, 0.4}.asDiagonal();
    auto const step = Emrys::fixedStep(processModel(affine(f), additiveNoise(q)), timeStep);
    auto const replaced = Emrys::propagate(makeInitial(), step, processNoise(given));
    auto const expected =
        Emrys::propagate(makeInitial(), Emrys::fixedStep(processModel(affine(f), additiveNoise(given)), timeStep));
    EXPECT_LT((replaced.mean() - expected.mean()).norm(), 1e-14);
    EXPECT_LT((full(replaced) - full(expected)).norm(), 1e-13);

    auto filter = KalmanFilter{makeModel(), makeInitial()};
    filter.propagate(timeStep, processNoise(given));
    Matrix4 const expectedCov = f * full(makeInitial()) * f.transpose() + given;
    EXPECT_LT((full(filter.state()) - expectedCov).norm(), 1e-12);
}
