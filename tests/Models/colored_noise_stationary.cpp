// ColoredNoise's stationary prior and its general piece: the prior stays under propagation and gives the sum of the
// pieces' output variances, a general piece equals linearTimeDerivative() over the whole state, and a long simulation's
// output has the sum of the pieces' autocorrelations, closed forms of Särkkä and Solin (2019), (6.72), for an
// Ornstein-Uhlenbeck process and a damped oscillator. Headers under test: Models/ColoredNoise.h, Models/Simulation.h.
// The evidence for [colored-noise], with colored_noise.cpp.

#include <EmrysFilter/Models/Simulation.h>

#include "Models/colored_noise_problem.h"

#include <cmath>
#include <cstddef>
#include <numbers>
#include <random>
#include <vector>

using namespace EmrysTest::Colored;

namespace
{

// Every kind of piece that has a stationary covariance, one coordinate a state.
using A2 = Eigen::Matrix2d;
using L2 = Eigen::Vector2d;

struct Settled
    : ColoredNoiseStates<
          1,
          OuProcess<>,
          DampedOscillator<>,
          OuCascadeOf<OuProcess<>, OuProcess<>>,
          LinearTimeDerivative<A2, L2>>
{};

using SettledState = Composite<Settled>;

A2 const generalDrift{{0.0, 1.0}, {-4.0, -0.6}};
L2 const generalInput{0.0, 0.7};

auto
settled()
{
    return ColoredNoise<Settled>{
        OuProcess<>{TimeConstant{slowTime}, StationaryVariance{slowVariance}},
        weighted(
            DampedOscillator<>{NaturalFrequency{frequency}, DampingRatio{damping}, StationaryVariance{swingVariance}},
            1.0,
            0.3
        ),
        weighted(
            Emrys::ouCascade(
                OuProcess<>{TimeConstant{topTime}, StationaryVariance{topVariance}},
                OuProcess<>{TimeConstant{middleTime}, StationaryVariance{middleVariance}}
            ),
            1.0,
            -0.5
        ),
        weighted(Emrys::linearTimeDerivative(generalDrift, generalInput), 0.2, 1.0)
    };
}

// Each piece alone, for the variance of its output.
struct OnlyOu : ColoredNoiseStates<1, OuProcess<>>
{};

struct OnlySwing : ColoredNoiseStates<1, DampedOscillator<>>
{};

struct OnlyCascade : ColoredNoiseStates<1, OuCascadeOf<OuProcess<>, OuProcess<>>>
{};

struct OnlyGeneral : ColoredNoiseStates<1, LinearTimeDerivative<A2, L2>>
{};

// A general piece alone, beside the same model over the whole state.
struct General : ColoredNoiseStates<1, LinearTimeDerivative<A2, L2>>
{};

using GeneralState = Composite<General>;

// An Ornstein-Uhlenbeck process and an oscillator, for the simulation.
struct Summed : ColoredNoiseStates<1, OuProcess<>, DampedOscillator<>>
{};

using SummedState = Composite<Summed>;

// The variance of the output of \a noise at its stationary covariance, C P C'.
template <typename Noise>
double
outputVariance(Noise const & noise)
{
    auto const c = noise.outputMatrix();
    auto const p = covarianceOf(noise.stationary());
    return (c * p * c.transpose())(0, 0);
}

}  // namespace

// The stationary prior stays under propagation, P = Phi P Phi' + Q, over steps from far shorter than the pieces' time
// scales to of their order, so it solves the Lyapunov equation of each piece; the Ornstein-Uhlenbeck process's and the
// oscillator's are their closed forms, and the output's variance is the sum of the pieces' alone, R(0) of the sum. The
// general piece's noise is Van Loan's over the whole step, which over a step long beside its time scale is left in its
// rounding, as linearTimeDerivative()'s is, so the steps stop there.
TEST(ColoredNoise, HoldsItsStationaryPrior)
{
    auto const model = settled();
    auto const stationary = model.stationary();
    Eigen::Matrix<double, 7, 7> const p = covarianceOf(stationary);
    EXPECT_EQ(stationary.mean(), (Eigen::Matrix<double, 7, 1>::Zero()));
    EXPECT_NEAR(p(0, 0), slowVariance, 1e-15);
    EXPECT_NEAR(p(1, 1), swingVariance, 1e-15);
    EXPECT_NEAR(p(2, 2), frequency * frequency * swingVariance, 1e-15);
    EXPECT_EQ(p(1, 2), 0.0);
    EXPECT_EQ((p.block<1, 6>(0, 1)), (Eigen::Matrix<double, 1, 6>::Zero()));
    for (double const dt : {1e-3, 0.1, 2.0})
    {
        auto const propagated = Emrys::propagate(methods::linearized(), stationary, model, dt);
        EXPECT_LT((covarianceOf(propagated) - p).norm(), 1e-12 * p.norm()) << dt;
    }

    double const sum =
        outputVariance(ColoredNoise<OnlyOu>{OuProcess<>{TimeConstant{slowTime}, StationaryVariance{slowVariance}}})
        + outputVariance(
            ColoredNoise<OnlySwing>{weighted(
                DampedOscillator<>{
                    NaturalFrequency{frequency},
                    DampingRatio{damping},
                    StationaryVariance{swingVariance}
                },
                1.0,
                0.3
            )}
        )
        + outputVariance(
            ColoredNoise<OnlyCascade>{weighted(
                Emrys::ouCascade(
                    OuProcess<>{TimeConstant{topTime}, StationaryVariance{topVariance}},
                    OuProcess<>{TimeConstant{middleTime}, StationaryVariance{middleVariance}}
                ),
                1.0,
                -0.5
            )}
        )
        + outputVariance(
            ColoredNoise<OnlyGeneral>{weighted(Emrys::linearTimeDerivative(generalDrift, generalInput), 0.2, 1.0)}
        );
    EXPECT_NEAR(outputVariance(model), sum, 1e-14 * sum);
    EXPECT_NEAR(
        outputVariance(ColoredNoise<OnlyOu>{OuProcess<>{TimeConstant{slowTime}, StationaryVariance{slowVariance}}}),
        slowVariance,
        1e-15
    );
}

// A general piece is linearTimeDerivative(A, L) with white noise of unit spectral density, over its block: it
// propagates as the same model written over the whole state does, to rounding.
TEST(ColoredNoise, AGeneralPieceIsALinearTimeDerivative)
{
    auto const piece = ColoredNoise<General>{Emrys::linearTimeDerivative(generalDrift, generalInput)};
    auto const whole = Emrys::processModel(
        Emrys::linearTimeDerivative(generalDrift, generalInput),
        Emrys::continuousNoise(Eigen::Matrix<double, 1, 1>{1.0})
    );
    auto const prior = GaussianParams<GeneralState>{
        GeneralState{},
        Eigen::Vector2d{0.5, -0.3},
        Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.4}}
    };
    for (double const dt : {0.01, 0.7})
    {
        auto const a = Emrys::propagate(methods::linearized(), prior, piece, dt);
        auto const b = Emrys::propagate(methods::linearized(), prior, whole, dt);
        EXPECT_LT((a.mean() - b.mean()).norm(), 1e-14) << dt;
        EXPECT_LT((covarianceOf(a) - covarianceOf(b)).norm(), 1e-14) << dt;
    }
}

// A long simulation's output has the autocorrelation of the sum, sigma_1^2 e^{-tau / T} of the Ornstein-Uhlenbeck
// process plus the oscillator's value's, sigma_2^2 e^{-zeta w0 tau} (cos(wd tau) + zeta w0 / wd sin(wd tau)), at no
// lag, a quarter of the oscillator's period, and a half. The run is 4000 of the longest correlation time, so a sample
// autocorrelation strays from it by about 0.02 of the output's variance, its standard deviation; the bound is a tenth.
TEST(ColoredNoise, HasTheAutocorrelationOfTheSum)
{
    double const ouTime = 1.0;
    double const ouVariance = 0.5;
    double const w0 = 3.0;
    double const zeta = 0.2;
    double const oscillatorVariance = 1.0;
    double const dt = 0.05;
    auto const model = ColoredNoise<Summed>{
        OuProcess<>{TimeConstant{ouTime}, StationaryVariance{ouVariance}},
        DampedOscillator<>{NaturalFrequency{w0}, DampingRatio{zeta}, StationaryVariance{oscillatorVariance}}
    };
    double const wd = w0 * std::sqrt(1 - zeta * zeta);
    double const period = 2 * std::numbers::pi / wd;
    double const longest = 1 / (zeta * w0);
    int const steps = int(4000 * longest / dt);
    double const variance = ouVariance + oscillatorVariance;

    auto rng = std::mt19937_64{20261222};
    auto normal = std::normal_distribution<double>{};
    Eigen::Vector3d truth{
        std::sqrt(ouVariance) * normal(rng),
        std::sqrt(oscillatorVariance) * normal(rng),
        w0 * std::sqrt(oscillatorVariance) * normal(rng)
    };
    std::vector<double> path;
    path.reserve(std::size_t(steps));
    for (int k = 0; k < steps; ++k)
    {
        truth = Emrys::simulate<SummedState>(truth, model, dt, rng);
        path.push_back(model.output(truth)(0));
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
        double const expected = ouVariance * std::exp(-tau / ouTime)
                              + oscillatorVariance * std::exp(-zeta * w0 * tau)
                                    * (std::cos(wd * tau) + zeta * w0 / wd * std::sin(wd * tau));
        EXPECT_LT(std::abs(sampleAutocorrelation(lag) - expected), 0.1 * variance) << fraction;
    }
}
