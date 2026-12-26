#pragma once

// What the tests of the Rao-Blackwellized point-mass filter share (tests/Filters/rb_point_mass*.cpp and
// point_mass_filter.cpp, decisions.md [rb-point-mass]): the state of a position on a grid and the rest, its model and
// prior, ranges to beacons, by any method, and ranges known only by their likelihood, quantized.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/GridGaussian.h>
#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Models/SwitchingModel.h>
#include <EmrysFilter/Models/Reduction.h>

#include <gtest/gtest.h>

#include <functional>
#include <string>
#include <sstream>
#include <span>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::additiveNoise;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::ContinuousTimeMarkovChain;
using Emrys::Gaussian;
using Emrys::GaussianParams;
using Emrys::given;
using Emrys::GridAxis;
using Emrys::GridGaussianParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::PerPointCovariance;
using Emrys::pointGrid;
using Emrys::PointMassFilter;
using Emrys::RadiansPi;
using Emrys::RandomWalk;
using Emrys::RbPointMassFilter;
using Emrys::regularGrid;
using Emrys::ScalarOf;
using Emrys::SharedCovariance;

namespace methods = Emrys::methods;
namespace reductions = Emrys::reductions;
namespace upkeep = Emrys::upkeep;

namespace EmrysTest::RbPointMass
{

constexpr double pi = std::numbers::pi;

struct Position : Linear<2>
{};

struct Bias : Linear<1>
{};

struct Drift : Linear<1>
{};

struct Scale : Linear<1>
{};

using State = Composite<Position, Bias, Drift>;
using Rest = Composite<Bias, Drift>;

using Vector1 = Eigen::Matrix<double, 1, 1>;
constexpr double rangeVariance = 0.25;
constexpr double biasDensity = 0.01;
constexpr double timeStep = 1.0;

inline std::array<Eigen::Vector2d, 4> const beacons{
    {Eigen::Vector2d{-40, -30}, Eigen::Vector2d{60, -20}, Eigen::Vector2d{10, 70}, Eigen::Vector2d{-50, 50}}
};

inline auto
makeModel()
{
    return ConstantVelocity<Bias, Drift>{biasDensity};
}

inline GaussianParams<Linear<1>>
rangeNoise()
{
    return {Vector1::Zero(), Vector1{rangeVariance}};
}

// A range to a beacon plus the clock bias: nonlinear in position, affine in the bias, by method,
// with any further arguments of observe(), such as a covariance update form.
template <typename Method = methods::Linearized, typename... Args>
auto
makeRange(double z, Eigen::Vector2d const & beacon, Method const & method = {}, Args const &... args)
{
    auto const range = Emrys::measurementModel(
        [beacon]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const d = (Emrys::block<Position>(inSpace, x) - beacon.cast<T>()).eval();
            return Eigen::Matrix<T, 1, 1>{Eigen::numext::sqrt(T(d.squaredNorm())) + Emrys::block<Bias>(inSpace, x)(0)};
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Bias>),
        additiveNoise(rangeNoise())
    );
    return observe(method, range, Vector1{z}, args...);
}

// The same range for a known position, as a measurement of the bias alone, with any further arguments of
// observe().
template <typename... Args>
auto
makeRangeAt(double z, Eigen::Vector2d const & beacon, Eigen::Vector2d const & p, Args const &... args)
{
    auto const range = Emrys::measurementModel(
        [r = (p - beacon).norm()]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 1, 1>{T(r) + Emrys::block<Bias>(inSpace, x)(0)};
        },
        Emrys::reads(Emrys::path<Bias>),
        additiveNoise(rangeNoise())
    );
    return observe(methods::linearized(), range, Vector1{z}, args...);
}

inline GaussianParams<Rest>
initialRest()
{
    return {Rest{}, Eigen::Vector2d{0.5, 0}, Eigen::Vector2d{4, 0.01}.asDiagonal().toDenseMatrix()};
}

inline double
rangeFrom(Eigen::Vector2d const & p, std::size_t beacon, double bias)
{
    return (p - beacons[beacon]).norm() + bias;
}

// The probability of every cell of the grid of \a state, zero for one no longer live.
template <typename GridState>
Eigen::ArrayXd
cellProbabilities(GridState const & state)
{
    Eigen::ArrayXd result = Eigen::ArrayXd::Zero(state.grid().size());
    for (Eigen::Index i = 0; i < state.size(); ++i)
    {
        result(state.cell(i)) = std::exp(state.logWeight(i));
    }
    return result;
}

// What operator<< writes, as a string.
template <typename T>
std::string
printed(T const & value)
{
    auto stream = std::ostringstream{};
    stream << value;
    return stream.str();
}

// Everything after the first line of a description.
inline std::string
afterFirstLine(std::string const & text)
{
    return text.substr(text.find('\n'));
}

constexpr double quantum = 2.0;
constexpr double timingDeviation = 0.5;

// The integral of the standard normal distribution function up to t, phi(t) + t Phi(t).
inline double
integratedNormal(double t)
{
    return std::exp(-0.5 * t * t) / std::sqrt(2 * pi) + t * 0.5 * std::erfc(-t / std::numbers::sqrt2);
}

// The log-density at e of a triangle on [-quantum, quantum] convolved with a Gaussian of standard
// deviation timingDeviation, in closed form: the triangle is a second difference of ramps, and a
// ramp convolved with the Gaussian is sigma * integratedNormal(x / sigma). The density is even, so
// it is evaluated at -|e|, where the terms do not cancel.
inline double
triangleGaussianLogDensity(double e)
{
    double const s = timingDeviation;
    double const t = -std::abs(e) / s;
    double const h = quantum / s;
    double const density =
        s * (integratedNormal(t + h) - 2 * integratedNormal(t) + integratedNormal(t - h)) / (quantum * quantum);
    return density > 0 ? std::log(density) : -std::numeric_limits<double>::infinity();
}

// The same density as the integral of the triangle times the Gaussian, by Simpson's rule on 2000
// intervals with the triangle's peak at a node, for the hand computation.
inline double
triangleGaussianDensityByQuadrature(double e)
{
    int const intervals = 2000;
    double const h = 2 * quantum / intervals;
    double sum = 0;
    for (int k = 0; k <= intervals; ++k)
    {
        double const t = -quantum + k * h;
        double const weight = k == 0 || k == intervals ? 1 : (k % 2 == 1 ? 4 : 2);
        double const r = (e - t) / timingDeviation;
        double const gaussian = std::exp(-0.5 * r * r) / (std::sqrt(2 * pi) * timingDeviation);
        sum += weight * (quantum - std::abs(t)) / (quantum * quantum) * gaussian;
    }
    return sum * h / 3;
}

// A range to a beacon from a position alone, its error a quantization triangle convolved with
// Gaussian noise, known only by its likelihood: its measurement() is a model with logLikelihood(g)
// and no function, so no noise for a Kalman update.
struct QuantizedRange
{
    double z;
    Eigen::Vector2d beacon;

    [[nodiscard]] double
    logLikelihood(Eigen::Vector2d const & p) const
    {
        return triangleGaussianLogDensity(z - (p - beacon).norm());
    }

    [[nodiscard]] auto
    measurement() const
    {
        return observe(
            Emrys::measurementModel(
                Emrys::reads(Emrys::path<Position>),
                Emrys::logLikelihood([beacon = beacon](auto const & inSpace, auto const & x, auto const & observed) {
                    return triangleGaussianLogDensity(
                        observed(0) - (Emrys::block<Position>(inSpace, x) - beacon).norm()
                    );
                })
            ),
            Vector1{z}
        );
    }
};

static_assert(Emrys::Measurement<decltype(QuantizedRange{}.measurement())>);
static_assert(!decltype(QuantizedRange{}.measurement())::ModelType::HasFunction);

// The ranges from the truth with errors from the triangle's support and beyond it.
inline std::array<QuantizedRange, 4>
quantizedRanges(Eigen::Vector2d const & truth)
{
    auto const errors = std::array<double, 4>{1.3, -0.5, 0.1, -2.4};
    auto ranges = std::array<QuantizedRange, 4>{};
    for (std::size_t b = 0; b < beacons.size(); ++b)
    {
        ranges[b] = QuantizedRange{(truth - beacons[b]).norm() + errors[b], beacons[b]};
    }
    return ranges;
}

template <typename Covariance>
Eigen::ArrayXd
checkPointMassTakesALikelihood(Eigen::ArrayXd const & expected, double evidence)
{
    using Whole = Composite<Position>;
    auto const grid = regularGrid<Whole, Position>(Eigen::Vector2d{-50, -50}, Eigen::Vector2d{5, 5}, {21, 21});
    auto filter = PointMassFilter{grid, Covariance{}};
    double logLikelihood = 0;
    for (auto const & range : quantizedRanges(Eigen::Vector2d{17.3, -8.6}))
    {
        auto const result = filter.update(range.measurement());
        EXPECT_TRUE(result);
        if (!result)
        {
            return {};
        }
        EXPECT_TRUE(result->accepted);
        EXPECT_EQ(result->innovationSize(), 0);
        EXPECT_TRUE(result->nis().isNaN().all());
        logLikelihood += result->logLikelihood();
    }
    EXPECT_NEAR(logLikelihood, evidence, 1e-9);
    // The cells whose likelihood underflows to zero are removed, and count as probability zero.
    auto const & state = filter.state();
    EXPECT_LT(state.size(), grid.size());
    Eigen::ArrayXd weights = Eigen::ArrayXd::Zero(grid.size());
    for (Eigen::Index i = 0; i < state.size(); ++i)
    {
        weights(state.cell(i)) = std::exp(state.logWeights()(i));
    }
    EXPECT_LT((weights - expected).abs().maxCoeff(), 1e-9);
    return weights;
}

}  // namespace EmrysTest::RbPointMass
