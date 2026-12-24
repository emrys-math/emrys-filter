// Additive noise that is equal on every axis ([diagonal-noise]): additiveNoise(), on(), and onEach() hold
// s * Matrix::Identity() as a ScaledIdentity, a Variance or a StandardDeviation of a scalar is placed as one, and the
// likelihood, a simulated measurement, and the update of each form of the Gaussian give with it what they give with the
// same noise as a dense matrix. Headers under test: Core/ScaledIdentity.h, Core/Cholesky.h, Spaces/TagPath.h,
// Models/NamedArguments.h, Models/FormSteps.h, Models/Simulation.h.

#include <EmrysFilter/Core/ScaledIdentity.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/Likelihood.h>
#include <EmrysFilter/Models/Simulation.h>

#include <gtest/gtest.h>

#include "Models/diagonal_noise_problem.h"

#include <cmath>
#include <random>
#include <type_traits>

using namespace EmrysTest::DiagonalNoise;
using Emrys::on;
using Emrys::Variance;
using Emrys::internal::ScaledIdentity;

namespace
{

constexpr double fixVariance = 0.8;

using Equal = ScaledIdentity<double, 2, 2>;

// The fix with its noise as one variance and as the dense matrix it is, evaluated so that its type says nothing.
auto const equalFix = fixModel(Variance{fixVariance});
auto const denseEqualFix = fixModel(Eigen::Matrix2d{fixVariance * Eigen::Matrix2d::Identity()});

// Two copies of filter take the same fixes, one given each noise, and agree in likelihood, NIS, and state; with any
// further arguments of observe().
template <typename Filter, typename... Args>
void
expectEqualMatchesDense(Filter const & filter, double tolerance, Args const &... args)
{
    auto equal = filter;
    auto dense = filter;
    for (int k = 1; k <= 4; ++k)
    {
        static_cast<void>(equal.propagate(timeStep));
        static_cast<void>(dense.propagate(timeStep));
        auto const fromEqual = equal.update(observe(Emrys::methods::linearized(), equalFix, fixAt(k), args...));
        auto const fromDense = dense.update(observe(Emrys::methods::linearized(), denseEqualFix, fixAt(k), args...));
        ASSERT_TRUE(fromEqual && fromDense);
        EXPECT_NEAR(fromEqual->logLikelihood(), fromDense->logLikelihood(), tolerance);
        EXPECT_NEAR(fromEqual->branches[0].nis(), fromDense->branches[0].nis(), tolerance);
        auto const expected = Emrys::toGaussian(dense.state());
        ASSERT_TRUE(expected);
        expectSameState(equal.state(), *expected, tolerance);
    }
}

}  // namespace

// A scaled identity is known by the expression's type, whichever side the scalar is on, and a matrix that only happens
// to be one, or a rectangular or run-time-sized identity, stays the matrix it is.
TEST(EqualNoise, AScaledIdentityIsHeldAsOne)
{
    using Identity = Eigen::Matrix2d;
    auto const left = additiveNoise(0.8 * Identity::Identity());
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(left)>::Distribution, Equal>);
    EXPECT_EQ(left.distribution().scale(), 0.8);
    EXPECT_EQ(left.distribution().toDenseMatrix(), Eigen::Matrix2d(0.8 * Identity::Identity()));
    static_assert(std::is_same_v<decltype(additiveNoise(Identity::Identity() * 0.8))::Distribution, Equal>);
    static_assert(std::is_same_v<decltype(additiveNoise(Identity::Identity() / 2.0))::Distribution, Equal>);
    static_assert(std::is_same_v<decltype(additiveNoise(Identity::Identity()))::Distribution, Equal>);
    EXPECT_EQ(additiveNoise(Identity::Identity() / 2.0).distribution().scale(), 0.5);
    static_assert(std::is_same_v<decltype(on<Position>(0.8 * Identity::Identity()).value), Equal>);
    static_assert(std::is_same_v<decltype(Emrys::onEach<Position>(0.8 * Identity::Identity()).value), Equal>);

    static_assert(std::is_same_v<decltype(additiveNoise(Identity{Identity::Identity()}))::Distribution, Identity>);
    static_assert(std::is_same_v<decltype(on<Position>(Eigen::MatrixXd::Identity(2, 3)).value), Eigen::MatrixXd>);
    static_assert(std::is_same_v<
                  decltype(on<Position>(Eigen::Matrix<double, 2, 3>::Identity()).value),
                  Eigen::Matrix<double, 2, 3>>);
}

// It is assigned as a matrix is, which Eigen's expression of a constant is not, at a fixed and at a run-time size.
TEST(EqualNoise, AScaledIdentityIsAssigned)
{
    auto fixed = Equal{};
    EXPECT_EQ(fixed.scale(), 0.0);
    fixed = Equal{0.5, 2};
    EXPECT_EQ(fixed.toDenseMatrix(), Eigen::Matrix2d(0.5 * Eigen::Matrix2d::Identity()));
    auto sized = ScaledIdentity<double, Eigen::Dynamic, 6>{};
    EXPECT_EQ(sized.rows(), 0);
    sized = ScaledIdentity<double, Eigen::Dynamic, 6>{2.0, 4};
    EXPECT_EQ(Eigen::MatrixXd(sized), Eigen::MatrixXd(2.0 * Eigen::MatrixXd::Identity(4, 4)));
}

// The likelihood at points is the dense noise's to rounding, and noise with no density has none.
TEST(EqualNoise, TheLikelihoodMatchesTheDenseNoise)
{
    Eigen::Matrix<double, 4, Eigen::Dynamic> const states =
        3.0 * Eigen::Matrix<double, 4, Eigen::Dynamic>::Random(4, 9);
    auto const z = Eigen::Vector2d{0.5, -0.25};
    auto const fromEqual = Emrys::logLikelihoods<State>(observe(equalFix, z), states);
    auto const fromDense = Emrys::logLikelihoods<State>(observe(denseEqualFix, z), states);
    for (Eigen::Index j = 0; j < states.cols(); ++j)
    {
        EXPECT_NEAR(fromEqual(j), fromDense(j), 1e-12 * std::abs(fromDense(j)));
    }
    EXPECT_FALSE(Emrys::internal::noiseDensity(Equal{0.0, 2}));
    EXPECT_FALSE(Emrys::internal::noiseDensity(Equal{std::nan(""), 2}));
}

// A simulated measurement draws the normals the dense noise draws, times the standard deviation.
TEST(EqualNoise, ASimulatedMeasurementDrawsAsTheDenseNoiseDoes)
{
    auto fromEqual = std::mt19937_64{7};
    auto fromDense = std::mt19937_64{7};
    Eigen::Vector4d const x{1.0, 2.0, 0.5, -0.5};
    for (int k = 0; k < 5; ++k)
    {
        Eigen::Vector2d const equal = Emrys::simulate(State{}, x, equalFix, fromEqual);
        Eigen::Vector2d const dense = Emrys::simulate(State{}, x, denseEqualFix, fromDense);
        EXPECT_LT((equal - dense).norm(), 1e-14);
    }
}

// The update of each form of the Gaussian is the one with the dense noise, to rounding.
TEST(EqualNoise, EachFormMatchesTheDenseNoise)
{
    auto const initial = makeInitial();
    auto const model = makeModel();
    expectEqualMatchesDense(Emrys::KalmanFilter{model, initial}, 1e-12);
    expectEqualMatchesDense(Emrys::KalmanFilter{model, initial}, 1e-12, Emrys::updates::joseph());
    expectEqualMatchesDense(Emrys::SqrtKalmanFilter{model, Emrys::toSqrt(initial).value()}, 1e-12);
    expectEqualMatchesDense(Emrys::UdKalmanFilter{model, Emrys::toUd(initial).value()}, 1e-12);
    expectEqualMatchesDense(Emrys::InfoFilter{model, Emrys::toInfo(initial).value()}, 1e-10);
    expectEqualMatchesDense(Emrys::SqrtInfoFilter{model, Emrys::toSqrtInfo(initial).value()}, 1e-10);
}
