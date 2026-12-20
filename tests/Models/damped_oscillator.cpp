// DampedOscillator: the stochastic damped harmonic oscillator on a value block and its rate, discretized exactly, for
// damping ratios below, at, and above critical damping and a part in a million and in a billion from it, short steps
// and steps long beside its time scales, in double and float, under every method, and over a fixed step. Expected
// values come from Van Loan's exponential worked in plain Eigen, from Example 6.6 of Särkkä and Solin (2019), and from
// the stationary covariance, which the model's parameters give in closed form; a long simulation checks the
// autocorrelation, negative lobe included. Headers under test: Models/ProcessModel.h.

#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Simulation.h>

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <random>
#include <type_traits>
#include <vector>

using Emrys::Composite;
using Emrys::DampedOscillator;
using Emrys::DampingRatio;
using Emrys::FixedStepModel;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::NaturalFrequency;
using Emrys::StationaryVariance;

namespace methods = Emrys::methods;

namespace
{

// A sensor's bias and its rate, two coordinates each, so that each coordinate's step must be the same.
struct Bias : Linear<2>
{};

struct BiasRate : Linear<2>
{};

using State = Composite<Bias, BiasRate>;

// One coordinate of a value and its rate, for the published example and the simulation.
struct SpringValue : Linear<1>
{};

struct SpringRate : Linear<1>
{};

using Spring = Composite<SpringValue, SpringRate>;

constexpr double frequency = 1.3;
constexpr double biasVariance = 0.4;

using Matrix2 = Eigen::Matrix2d;
using Matrix4 = Eigen::Matrix4d;
using Vector4 = Eigen::Vector4d;

auto
oscillator(double zeta)
{
    return DampedOscillator<Bias, BiasRate>{
        NaturalFrequency{frequency},
        DampingRatio{zeta},
        StationaryVariance{biasVariance}
    };
}

// A per-coordinate 2 x 2 matrix over the value and the rate, as a matrix over the state's four coordinates.
Matrix4
onEachCoordinate(Matrix2 const & m)
{
    Matrix4 result = Matrix4::Zero();
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            result.block<2, 2>(2 * i, 2 * j) = m(i, j) * Matrix2::Identity();
        }
    }
    return result;
}

// The transition and noise of one coordinate over dt from Van Loan's exponential of [[-F, L q L'], [0, F']] dt, which
// holds Phi' in its bottom right and Phi^-1 Q in its top right.
struct Discretized
{
    Matrix2 transition;
    Matrix2 noise;
};

Discretized
vanLoan(double zeta, double dt)
{
    Matrix2 const f{{0.0, 1.0}, {-frequency * frequency, -2 * zeta * frequency}};
    double const q = 4 * zeta * frequency * frequency * frequency * biasVariance;
    Matrix4 c = Matrix4::Zero();
    c.topLeftCorner<2, 2>() = -f;
    c(1, 3) = q;
    c.bottomRightCorner<2, 2>() = f.transpose();
    Matrix4 const e = (c * dt).exp();
    Matrix2 const phi = e.bottomRightCorner<2, 2>().transpose();
    return {phi, phi * e.topRightCorner<2, 2>()};
}

// The stationary covariance, diag(sigma^2, w0^2 sigma^2) on each coordinate.
Matrix4
stationary()
{
    return onEachCoordinate(Matrix2{{biasVariance, 0.0}, {0.0, frequency * frequency * biasVariance}});
}

// A positive definite covariance over the four coordinates, correlated between them.
Matrix4
priorCovariance()
{
    Matrix4 a;
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            a(i, j) = 0.2 * std::sin(1.0 + 2.0 * i + 3.0 * j);
        }
    }
    return a * a.transpose() + 0.1 * Matrix4::Identity();
}

GaussianParams<State>
prior()
{
    return GaussianParams<State>{State{}, Vector4{0.3, -0.2, 1.0, 0.5}, priorCovariance()};
}

// The covariance of a propagation, both triangles.
template <typename G>
auto
covarianceOf(G const & gaussian)
{
    return gaussian.covarianceLower().template selfadjointView<Eigen::Lower>().toDenseMatrix();
}

// Damping ratios underdamped, at the half-power point, critical, overdamped, and a part in a million and in a billion
// from critical on either side, where the transition's series takes over from the trigonometric and hyperbolic forms.
std::vector<double> const dampingRatios{
    0.1,
    std::numbers::sqrt2 / 2,
    1.0,
    2.0,
    1 - 1e-6,
    1 + 1e-6,
    1 - 1e-9,
    1 + 1e-9,
};

// The mean and covariance of a propagation over dt, and its noise alone, against Van Loan's, each entry of the noise to
// rounding of the stationary covariance, the accuracy of P - Phi P Phi' (#163).
void
expectVanLoans(double zeta, double dt)
{
    auto const exact = vanLoan(zeta, dt);
    Matrix4 const phi = onEachCoordinate(exact.transition);
    Matrix4 const expected = phi * priorCovariance() * phi.transpose() + onEachCoordinate(exact.noise);
    auto const propagated = Emrys::propagate(methods::linearized(), prior(), oscillator(zeta), dt);
    EXPECT_LT((propagated.mean() - phi * prior().mean()).norm(), 1e-13) << zeta << ' ' << dt;
    EXPECT_LT((covarianceOf(propagated) - expected).norm(), 1e-13 * expected.norm()) << zeta << ' ' << dt;

    auto const certain = GaussianParams<State>{State{}, Vector4::Zero(), Matrix4::Zero()};
    Matrix4 const noise = covarianceOf(Emrys::propagate(methods::linearized(), certain, oscillator(zeta), dt));
    Matrix4 const expectedNoise = onEachCoordinate(exact.noise);
    Matrix4 const p = stationary();
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            double const scale = std::sqrt(p(i, i) * p(j, j));
            EXPECT_LT(std::abs(noise(i, j) - expectedNoise(i, j)), 1e-14 * scale)
                << zeta << ' ' << dt << ' ' << i << ' ' << j;
        }
    }
}

}  // namespace

// The transition and noise are Van Loan's, for every damping ratio, over steps from a fiftieth of the period to most
// of one. Over a shorter step both Van Loan's matrix and P - Phi P Phi' leave the value's noise, of the order of
// (w0 dt)^2 of the rate's, in their rounding (#163), and over a longer one heavy damping leaves Van Loan's in its,
// through e^{-F dt}; HoldsItsStationaryCovariance covers that.
TEST(DampedOscillator, IsVanLoansDiscretization)
{
    for (double const zeta : dampingRatios)
    {
        for (double const dt : {0.1, 0.7})
        {
            expectVanLoans(zeta, dt);
        }
    }
}

// The spring model of Example 6.6 of Särkkä and Solin (2019), nu = 1, gamma = 1/10, q = 1, over dt = 1/2, so
// w0 = 1, zeta = 1/20, and sigma^2 = q / (4 zeta w0^3) = 5, gives their transition (6.49) and noise (6.50), shown to
// four decimals.
TEST(DampedOscillator, IsTheSpringModelOfSarkkaAndSolin)
{
    auto const model =
        DampedOscillator<SpringValue, SpringRate>{NaturalFrequency{1.0}, DampingRatio{0.05}, StationaryVariance{5.0}};
    auto const certain = GaussianParams<Spring>{Spring{}, Eigen::Vector2d::Zero(), Matrix2::Zero()};
    Matrix2 const noise = covarianceOf(Emrys::propagate(methods::linearized(), certain, model, 0.5));
    Matrix2 const expectedNoise{{0.0382, 0.1093}, {0.1093, 0.4386}};
    EXPECT_LT((noise - expectedNoise).cwiseAbs().maxCoeff(), 5e-5);

    Matrix2 transition;
    for (int j = 0; j < 2; ++j)
    {
        auto const unit = GaussianParams<Spring>{Spring{}, Eigen::Vector2d::Unit(j), Matrix2::Zero()};
        transition.col(j) = Emrys::propagate(methods::linearized(), unit, model, 0.5).mean();
    }
    Matrix2 const expectedTransition{{0.8796, 0.4676}, {-0.4676, 0.8328}};
    EXPECT_LT((transition - expectedTransition).cwiseAbs().maxCoeff(), 5e-5);
}

// The stationary covariance stays, Phi P Phi' + Q = P, for every damping ratio, more heavily damped ones included,
// over steps from a ten-thousandth of the period to a million periods.
TEST(DampedOscillator, HoldsItsStationaryCovariance)
{
    Matrix4 const p = stationary();
    auto const stationaryPrior = GaussianParams<State>{State{}, Vector4::Zero(), p};
    std::vector<double> ratios = dampingRatios;
    ratios.push_back(20.0);
    for (double const zeta : ratios)
    {
        for (double const dt : {1e-4, 0.05, 1.0, 30.0, 1e6})
        {
            auto const propagated = Emrys::propagate(methods::linearized(), stationaryPrior, oscillator(zeta), dt);
            EXPECT_LT((covarianceOf(propagated) - p).norm(), 1e-12 * p.norm()) << zeta << ' ' << dt;
        }
    }
}

// Two steps compose into one of twice the step, for each damping ratio and a short step and a long one, the mean and
// covariance to rounding of their size.
TEST(DampedOscillator, TwoStepsComposeIntoOne)
{
    for (double const zeta : dampingRatios)
    {
        for (double const dt : {0.1, 5.0})
        {
            auto const once = Emrys::propagate(methods::linearized(), prior(), oscillator(zeta), 2 * dt);
            auto const half = Emrys::propagate(methods::linearized(), prior(), oscillator(zeta), dt);
            auto const twice = Emrys::propagate(methods::linearized(), half, oscillator(zeta), dt);
            EXPECT_LT((twice.mean() - once.mean()).norm(), 1e-12 * prior().mean().norm()) << zeta << ' ' << dt;
            EXPECT_LT((covarianceOf(twice) - covarianceOf(once)).norm(), 1e-12 * covarianceOf(once).norm())
                << zeta << ' ' << dt;
        }
    }
}

// On either side of where the transition's series takes over from the trigonometric and hyperbolic forms, at
// w0^2 |1 - zeta^2| dt^2 = 1/4, the step is Van Loan's.
TEST(DampedOscillator, IsVanLoansWhereItsSeriesTakesOver)
{
    for (double const zeta : {0.5, 2.0})
    {
        double const edge = 0.5 / (frequency * std::sqrt(std::abs(1 - zeta * zeta)));
        expectVanLoans(zeta, edge * (1 - 1e-12));
        expectVanLoans(zeta, edge * (1 + 1e-12));
    }
}

// A long simulation of one coordinate, lightly damped, has the autocorrelation R(tau) = sigma^2 e^{-zeta w0 tau}
// (cos(wd tau) + zeta w0 / wd sin(wd tau)), at no lag, a quarter period, where it is near zero, and a half period,
// where its negative lobe is near -0.7 sigma^2. The run is 4000 correlation times long, so a sample autocorrelation
// strays from R by about 0.016 sigma^2, its standard deviation; the bound is a tenth.
TEST(DampedOscillator, HasTheAutocorrelationWithItsNegativeLobe)
{
    double const w0 = 2.0;
    double const zeta = 0.1;
    double const variance = 1.0;
    double const dt = 0.05;
    auto const model = DampedOscillator<SpringValue, SpringRate>{
        NaturalFrequency{w0},
        DampingRatio{zeta},
        StationaryVariance{variance}
    };
    double const wd = w0 * std::sqrt(1 - zeta * zeta);
    double const period = 2 * std::numbers::pi / wd;
    int const steps = int(4000 / (zeta * w0) / dt);

    auto rng = std::mt19937_64{20261220};
    auto normal = std::normal_distribution<double>{};
    Eigen::Vector2d truth{std::sqrt(variance) * normal(rng), w0 * std::sqrt(variance) * normal(rng)};
    std::vector<double> path;
    path.reserve(std::size_t(steps));
    for (int k = 0; k < steps; ++k)
    {
        truth = Emrys::simulate<Spring>(truth, model, dt, rng);
        path.push_back(truth(0));
    }
    auto const sampleAutocorrelation = [&](int lag) {
        double sum = 0;
        for (std::size_t k = 0; k + std::size_t(lag) < path.size(); ++k)
        {
            sum += path[k] * path[k + std::size_t(lag)];
        }
        return sum / double(path.size() - std::size_t(lag));
    };
    for (double const fraction : {0.0, 0.25, 0.5})
    {
        int const lag = int(std::lround(fraction * period / dt));
        double const tau = lag * dt;
        double const expected =
            variance * std::exp(-zeta * w0 * tau) * (std::cos(wd * tau) + zeta * w0 / wd * std::sin(wd * tau));
        EXPECT_LT(std::abs(sampleAutocorrelation(lag) - expected), 0.1 * variance) << fraction;
    }
    double const halfPeriod = double(std::lround(0.5 * period / dt)) * dt;
    EXPECT_LT(
        variance * std::exp(-zeta * w0 * halfPeriod)
            * (std::cos(wd * halfPeriod) + zeta * w0 / wd * std::sin(wd * halfPeriod)),
        -0.6 * variance
    );
}

// The model is affine, so every method propagates it alike, and a fixed step gives the general step's result.
TEST(DampedOscillator, PropagatesAlikeUnderEveryMethodAndOverAFixedStep)
{
    double const dt = 0.3;
    for (double const zeta : {0.1, 1.0, 2.0})
    {
        auto const linearized = Emrys::propagate(methods::linearized(), prior(), oscillator(zeta), dt);
        auto const check = [&](auto const & method) {
            auto const propagated = Emrys::propagate(method, prior(), oscillator(zeta), dt);
            EXPECT_LT((propagated.mean() - linearized.mean()).norm(), 1e-12) << zeta;
            EXPECT_LT((covarianceOf(propagated) - covarianceOf(linearized)).norm(), 1e-12) << zeta;
        };
        check(methods::unscented());
        check(methods::cubature());

        auto const fixedStep = FixedStepModel{oscillator(zeta), State{}, dt};
        auto const fixed = Emrys::propagate(prior(), fixedStep);
        EXPECT_LT((fixed.mean() - linearized.mean()).norm(), 1e-14) << zeta;
        EXPECT_LT((covarianceOf(fixed) - covarianceOf(linearized)).norm(), 1e-14) << zeta;
    }
}

// The model keeps its parameters, and the named arguments deduce their scalar.
TEST(DampedOscillator, KeepsItsParameters)
{
    auto const model = oscillator(0.3);
    static_assert(std::is_same_v<decltype(model)::Scalar, double>);
    static_assert(std::is_same_v<decltype(NaturalFrequency{1.0f}), NaturalFrequency<float>>);
    static_assert(std::is_same_v<decltype(DampingRatio{1}), DampingRatio<double>>);
    EXPECT_EQ(model.naturalFrequency(), frequency);
    EXPECT_EQ(model.dampingRatio(), 0.3);
    EXPECT_EQ(model.variance(), biasVariance);
}

// An oscillator in float computes in float and agrees with the same oscillator in double, relative to the size of the
// mean and of the covariance, over a short step and a long one, below and above critical damping.
TEST(DampedOscillator, FloatAgreesWithDouble)
{
    Matrix4 const p = priorCovariance();
    auto const single = GaussianParams<State, float>{
        State{},
        Eigen::Vector4f{0.3f, -0.2f, 1.0f, 0.5f},
        Eigen::Matrix4f{p.cast<float>()}
    };
    for (double const zeta : {0.1, 1.0, 2.0})
    {
        auto const model = DampedOscillator<Bias, BiasRate, float>{
            NaturalFrequency{float(frequency)},
            DampingRatio{float(zeta)},
            StationaryVariance{float(biasVariance)}
        };
        static_assert(std::is_same_v<decltype(model)::Scalar, float>);
        for (float const dt : {0.1f, 5.0f})
        {
            auto const inFloat = Emrys::propagate(methods::linearized(), single, model, dt);
            auto const inDouble = Emrys::propagate(methods::linearized(), prior(), oscillator(zeta), double(dt));
            Vector4 const mean = inFloat.mean().cast<double>();
            Matrix4 const covariance = covarianceOf(inFloat).cast<double>();
            EXPECT_LT((mean - inDouble.mean()).norm(), 1e-6 * prior().mean().norm()) << zeta << ' ' << dt;
            EXPECT_LT((covariance - covarianceOf(inDouble)).norm(), 1e-6 * covarianceOf(inDouble).norm())
                << zeta << ' ' << dt;
        }
    }
}
