#pragma once

// What the tests of the consider update share (tests/Models/consider*.cpp, decisions.md [consider-states]): the
// state of a position, a bias, and a drift, its prior and range models, the map of landmarks and its selections, and
// the comparisons of a consider posterior with the full update's.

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

#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::additiveNoise;
using Emrys::block;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::path;
using Emrys::reads;

namespace EmrysTest::Consider
{

struct Position : Linear<2>
{};

struct Bias : Linear<1>
{};

struct Drift : Linear<1>
{};

using State = Composite<Position, Bias, Drift>;

using Vector1 = Eigen::Matrix<double, 1, 1>;
using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

// The difference rows of each block of State.
constexpr Eigen::Index biasRow = 2;
constexpr Eigen::Index driftRow = 3;

// A prior whose blocks are all correlated, so that every block of the posterior moves under the
// full update.
inline GaussianParams<State>
makePrior()
{
    auto const cov =
        Matrix4{{1.0, 0.2, 0.3, 0.1}, {0.2, 2.0, -0.2, 0.25}, {0.3, -0.2, 0.5, 0.05}, {0.1, 0.25, 0.05, 0.8}};
    return {State{}, Vector4{3.0, 4.0, 0.2, -0.1}, cov};
}

// A range from the origin read with an additive bias, h(p, b) = |p| + b: nonlinear in the position
// and linear in the bias, so that an Iterated update's iterates of the position are the same whether
// the bias moves or not.
template <typename Noise>
auto
makeRangeModel(Noise noise)
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 1, 1>{
                Eigen::numext::sqrt(T(block<Position>(inSpace, x).squaredNorm())) + block<Bias>(inSpace, x)(0)
            };
        },
        reads(path<Position>, path<Bias>),
        additiveNoise(std::move(noise))
    );
}

auto const rangeNoise = GaussianParams<Linear<1>>{Vector1{0.0}, Vector1{0.04}};

// The rows of a 4-vector or the rows and columns of a 4 by 4 matrix outside the considered row c.
inline Eigen::Matrix<double, 3, 1>
rest(Vector4 const & v, Eigen::Index c)
{
    auto result = Eigen::Matrix<double, 3, 1>{};
    for (Eigen::Index i = 0, k = 0; i < 4; ++i)
    {
        if (i != c)
        {
            result(k++) = v(i);
        }
    }
    return result;
}

// The posterior of a consider update must equal the full update's outside the considered row c,
// cross-covariance included, and the prior's at c: its mean and variance exactly.
template <typename Considered, typename Full>
void
expectConsiderPosterior(
    Considered const & considered,
    Full const & full,
    GaussianParams<State> const & prior,
    Eigen::Index c,
    double tolerance
)
{
    Vector4 const mean = considered.mean();
    Matrix4 const cov = considered.covarianceLower();
    Matrix4 const fullCov = full.covarianceLower();
    EXPECT_LT((rest(mean, c) - rest(Vector4{full.mean()}, c)).norm(), tolerance);
    EXPECT_EQ(mean(c), prior.mean()(c));
    EXPECT_EQ(cov(c, c), prior.covarianceLower()(c, c));
    for (Eigen::Index i = 0; i < 4; ++i)
    {
        for (Eigen::Index j = 0; j <= i; ++j)
        {
            if (i != c || j != c)
            {
                EXPECT_NEAR(cov(i, j), fullCov(i, j), tolerance) << i << ", " << j;
            }
        }
    }
    EXPECT_TRUE(cov.isApprox(cov.transpose(), 1e-14));
}

using Vector8 = Eigen::Matrix<double, 8, 1>;
using Matrix8 = Eigen::Matrix<double, 8, 8>;

inline Vector8
mapMean()
{
    Vector8 mean;
    mean << 1.0, 2.0, 10.0, 4.0, -3.0, 8.0, 6.0, -7.0;
    return mean;
}

// A covariance with every block correlated with every other: A A^T + I / 2 for a fixed full A.
inline Matrix8
mapCovariance()
{
    Matrix8 a;
    for (Eigen::Index i = 0; i < 8; ++i)
    {
        for (Eigen::Index j = 0; j < 8; ++j)
        {
            a(i, j) = 0.3 * std::sin(1.0 + 3.0 * double(i) + 7.0 * double(j));
        }
    }
    return a * a.transpose() + 0.5 * Matrix8::Identity();
}

// The prior over the rest of a map, the blocks not given, at the rows \a rows of the map's moments.
template <typename Rest>
GaussianParams<Rest>
restPrior(std::vector<Eigen::Index> const & rows)
{
    auto const n = Eigen::Index(rows.size());
    Eigen::VectorXd mean(n);
    Eigen::MatrixXd covariance(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
    {
        mean(i) = mapMean()(rows[std::size_t(i)]);
        for (Eigen::Index j = 0; j < n; ++j)
        {
            covariance(i, j) = mapCovariance()(rows[std::size_t(i)], rows[std::size_t(j)]);
        }
    }
    return {mean, covariance};
}

}  // namespace EmrysTest::Consider
