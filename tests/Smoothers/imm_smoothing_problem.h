#pragma once

// What the tests of the IMM smoother and its history share (tests/Smoothers/imm_smoothing.cpp,
// tests/Smoothers/hybrid_history.cpp, [smoothing]).

#include "Smoothers/smoothing_problem.h"

using namespace EmrysTest::Smoothing;

namespace EmrysTest::ImmSmoothing
{

struct Cruise
{};

struct Maneuvering
{};

struct Maneuver : Named<Cruise, Maneuvering>
{};

constexpr double quiet = 0.01;
constexpr double agile = 4.0;

// A chain that leaves cruise less readily than it leaves a maneuver, at rates 0.1 and 0.3 per unit
// time, so that a swapped index in the backward transition shows.
ContinuousTimeMarkovChain<Maneuver> const chain =
    ContinuousTimeMarkovChain<Maneuver>::create(Eigen::Matrix2d{{0.0, 0.1}, {0.3, 0.0}}).value();

inline auto
makeMotion()
{
    return byMode<Maneuver>(
        when<Cruise>(ConstantVelocity<Position, Velocity>{quiet}),
        when<Maneuvering>(ConstantVelocity<Position, Velocity>{agile})
    );
}

inline auto
makeImm()
{
    auto const start = Eigen::Vector2d{0.7, 0.3};
    return ImmFilter{
        chain,
        makeMotion(),
        HybridParams{CategoricalParams<Maneuver>::fromWeights(Maneuver{}, start), makeInitial()}
    };
}

// Runs the IMM over fixes at steps 0 to stepCount through one kept joint, recording each
// propagation in history.
template <typename Filter, typename History>
void
runImm(Filter & filter, History & history)
{
    EXPECT_TRUE(filter.update(makeFix(fixAt(0))));
    auto joint = filter.propagateJoint(timeStep);
    history.push(joint);
    EXPECT_TRUE(filter.update(makeFix(fixAt(1))));
    for (int k = 2; k <= stepCount; ++k)
    {
        filter.propagateJoint(timeStep, joint);
        history.push(joint);
        EXPECT_TRUE(filter.update(makeFix(fixAt(k))));
    }
}

// The density of N(mean, cov) at x, by hand.
inline double
normalDensity(Vector4 const & x, Vector4 const & mean, Matrix4 const & cov)
{
    Vector4 const r = x - mean;
    double const squaredDistance = r.dot(cov.inverse() * r);
    return std::exp(-0.5 * squaredDistance) / std::sqrt(std::pow(2 * std::numbers::pi, 4) * cov.determinant());
}

// One mode's smoothed Gaussian and probability, by hand.
struct HandMode
{
    Vector4 mean;
    Matrix4 cov;
    double probability = 0;
};

}  // namespace EmrysTest::ImmSmoothing
