// The log-likelihood of a measurement model whose additive noise is a mixture and that has an uncertain input it is
// affine in, in Models/Likelihood.h (internal::widenedLogDensity()): the log of the weighted sum of the components'
// densities, each widened by the input's covariance through the function's Jacobian in it, by the function's
// own per-point form and batched. The expected value is written out from the Gaussian density.

#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Likelihood.h>
#include <EmrysFilter/Models/Measurement.h>

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

using Emrys::additiveNoise;
using Emrys::affine;
using Emrys::block;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::path;
using Emrys::reads;
using Emrys::ScalarOf;
using Emrys::writes;

namespace
{

struct Position : Linear<2>
{};

struct RangeBias : Linear<1>
{};

struct Range : Linear<1>
{};

struct Inlier
{};

struct Outlier
{};

struct Sensor : Emrys::Named<Inlier, Outlier>
{};

constexpr double inlierWeight = 0.7;
constexpr double outlierWeight = 0.3;
constexpr double inlierVariance = 0.25;
constexpr double outlierVariance = 4.0;
constexpr double outlierMean = 0.5;
constexpr double biasMean = 0.1;
constexpr double biasVariance = 0.04;

auto
noiseOfRange()
{
    return Emrys::byMode<Sensor>(
        Emrys::when<Inlier>(
            GaussianParams<Range>{Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{inlierVariance}}
        ).weight(inlierWeight),
        Emrys::when<Outlier>(
            GaussianParams<Range>{
                Eigen::Matrix<double, 1, 1>{outlierMean},
                Eigen::Matrix<double, 1, 1>{outlierVariance}
            }
        ).weight(outlierWeight)
    );
}

// The range from the origin plus a bias, per point.
auto
biasedRange()
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = Emrys::zeros<T>(outSpace);
            y(0) = Eigen::numext::sqrt(T(block<Position>(inSpace, x).squaredNorm())) + block<RangeBias>(inSpace, x)(0);
            return y;
        },
        reads(path<Position>, path<RangeBias>),
        writes(path<Range>),
        affine(path<RangeBias>),
        additiveNoise(noiseOfRange())
    );
}

// The same range, batched.
auto
batchedBiasedRange()
{
    return measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = ScalarOf<decltype(x)>;
            auto const p = block<Position>(inSpace, x);
            auto const b = block<RangeBias>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = Eigen::numext::sqrt(T(p.col(j).squaredNorm())) + b(0, j);
            }
        },
        Emrys::batched(),
        reads(path<Position>, path<RangeBias>),
        writes(path<Range>),
        affine(path<RangeBias>),
        additiveNoise(noiseOfRange())
    );
}

double
logDensity(double residual, double variance)
{
    return -0.5 * residual * residual / variance - 0.5 * std::log(2 * std::numbers::pi * variance);
}

}  // namespace

// The log-likelihood at a point is the log of the weighted sum of the components' densities of the observation, each
// of its variance and the bias's together, about the range plus the bias's mean and the component's mean; a point of
// the batched form, and the points of a matrix of them, give the same.
TEST(LikelihoodMixture, AMixtureOfNoiseWithAnUncertainAffineInputWidensEachComponent)
{
    double const z = 3.2;
    auto const bias =
        GaussianParams<RangeBias>{Eigen::Matrix<double, 1, 1>{biasMean}, Eigen::Matrix<double, 1, 1>{biasVariance}};
    Eigen::Matrix<double, 2, 3> states;
    states << 3.0, 1.0, -2.0, 4.0, 0.5, 2.5;
    auto const observation = Eigen::Matrix<double, 1, 1>{z};
    Eigen::ArrayXd expected(3);
    for (Eigen::Index j = 0; j < 3; ++j)
    {
        double const range = states.col(j).norm() + biasMean;
        double const inlier = std::log(inlierWeight) + logDensity(z - range, inlierVariance + biasVariance);
        double const outlier =
            std::log(outlierWeight) + logDensity(z - range - outlierMean, outlierVariance + biasVariance);
        expected(j) = std::log(std::exp(inlier) + std::exp(outlier));
    }
    auto const check = [&](auto const & model) {
        Eigen::ArrayXd const likelihoods = Emrys::logLikelihoods(observe(model, observation, bias), Position{}, states);
        ASSERT_EQ(likelihoods.size(), 3);
        for (Eigen::Index j = 0; j < 3; ++j)
        {
            EXPECT_NEAR(likelihoods(j), expected(j), 1e-12) << j;
            EXPECT_NEAR(
                Emrys::logLikelihood(observe(model, observation, bias), Position{}, Eigen::Vector2d{states.col(j)}),
                expected(j),
                1e-12
            ) << j;
        }
    };
    check(biasedRange());
    check(batchedBiasedRange());
}
