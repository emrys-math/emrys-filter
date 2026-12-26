#pragma once

// What the tests of the Rao-Blackwellized filters over the square-root and U-D forms share
// (tests/Filters/rb_forms*.cpp, decisions.md [gaussian-forms], [rao-blackwellized-core]): a state whose sampled block,
// a place on a line, lies between the two blocks of the rest, so that neither form finds its rows where a triangular
// factor needs them; its model, prior, and ranges; the conversions of a Gaussian to each form; and the comparison of
// the states of two filters. The place has one coordinate, so that every form's root of its covariance is the same
// positive number and filters that draw it from the same seed draw the same values.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/GridGaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Models/SwitchingModel.h>

#include <gtest/gtest.h>

#include <cmath>
#include <expected>
#include <functional>
#include <random>
#include <string>
#include <type_traits>
#include <utility>

using Emrys::additiveNoise;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::drawParticleGaussian;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::NumericError;
using Emrys::PerPointCovariance;
using Emrys::RandomWalk;
using Emrys::RbParticleFilter;
using Emrys::RbPointMassFilter;
using Emrys::SharedCovariance;

namespace methods = Emrys::methods;
namespace reductions = Emrys::reductions;
namespace upkeep = Emrys::upkeep;

namespace EmrysTest::RbForms
{

using Index = Eigen::Index;
using Vector1 = Eigen::Matrix<double, 1, 1>;

struct Rate : Linear<1>
{};

struct Place : Linear<1>
{};

struct Bias : Linear<1>
{};

using State = Composite<Rate, Place, Bias>;
using Rest = Emrys::ParticleGaussianParams<State, Place>::RestSpace;

constexpr double timeStep = 0.5;

// The Gaussian as it is, and converted to each form that holds factors.
struct AsCovariance
{
    template <typename G>
    G
    operator()(G const & gaussian) const
    {
        return gaussian;
    }
};

struct AsRoot
{
    template <typename G>
    auto
    operator()(G const & gaussian) const
    {
        return toSqrt(gaussian).value();
    }
};

struct AsUd
{
    template <typename G>
    auto
    operator()(G const & gaussian) const
    {
        return toUd(gaussian).value();
    }
};

// The place moves at the rate, and the bias walks.
inline auto
makeModel(double density = 0.4)
{
    return Emrys::blockwise(ConstantVelocity<Place, Rate>{density}, RandomWalk<Bias>{0.05});
}

// Every pair of coordinates correlated.
inline GaussianParams<State>
makePrior()
{
    return {
        State{},
        Eigen::Vector3d{0.6, 1.0, -0.2},
        Eigen::Matrix3d{{0.5, 0.3, 0.1}, {0.3, 2.0, -0.4}, {0.1, -0.4, 0.8}}
    };
}

inline GaussianParams<Rest>
makeRest()
{
    return {Rest{}, Eigen::Vector2d{0.6, -0.2}, Eigen::Matrix2d{{0.5, 0.1}, {0.1, 0.8}}};
}

// The distance from a point 3 off the line, plus the bias and a tenth of the rate: nonlinear in the place, affine in
// the rest, so that every method gives the same update of the rest.
template <typename Method = methods::Linearized, typename... Args>
auto
makeRange(double z, Method const & method = {}, double variance = 0.3, Args const &... args)
{
    return observe(
        method,
        Emrys::measurementModel(
            []<typename T>(auto const & inSpace, auto const &, auto const & x) {
                T const place = Emrys::block<Place>(inSpace, x)(0);
                return Eigen::Matrix<T, 1, 1>{
                    Eigen::numext::sqrt(T(place * place + T(9))) + Emrys::block<Bias>(inSpace, x)(0)
                    + T(0.1) * Emrys::block<Rate>(inSpace, x)(0)
                };
            },
            Emrys::reads(Emrys::path<Rate>, Emrys::path<Place>, Emrys::path<Bias>),
            additiveNoise(GaussianParams<Linear<1>>{Vector1::Zero(), Vector1{variance}})
        ),
        Vector1{z},
        args...
    );
}

// Calls `call` and returns whether it succeeded: a propagation of covariances returns nothing, since it cannot fail.
template <typename Call>
bool
succeeds(Call && call)
{
    if constexpr (std::is_void_v<std::invoke_result_t<Call>>)
    {
        std::forward<Call>(call)();
        return true;
    }
    else
    {
        return std::forward<Call>(call)().has_value();
    }
}

// Checks two Gaussians, in any forms, against each other.
template <typename Actual, typename Expected>
void
expectSameGaussian(Actual const & actual, Expected const & expected, std::string const & name, double tolerance = 1e-9)
{
    auto const a = toGaussian(actual).value();
    auto const b = toGaussian(expected).value();
    EXPECT_LT((a.mean() - b.mean()).cwiseAbs().maxCoeff(), tolerance) << name;
    Eigen::MatrixXd const covariance = a.covarianceLower().template selfadjointView<Eigen::Lower>();
    Eigen::MatrixXd const expectedCovariance = b.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((covariance - expectedCovariance).cwiseAbs().maxCoeff(), tolerance) << name;
}

// The normalized weights of a categorical distribution's parameters.
template <typename Weights>
Eigen::ArrayXd
normalizedWeights(Weights const & weights)
{
    Eigen::ArrayXd const scaled = (weights.logWeights() - weights.logWeights().maxCoeff()).exp();
    return scaled / scaled.sum();
}

// Checks what a point holds, a Gaussian or a hybrid of them, against another's.
template <typename Actual, typename Expected>
void
expectSameConditional(
    Actual const & actual,
    Expected const & expected,
    std::string const & name,
    double tolerance = 1e-9
)
{
    if constexpr (requires { actual.modes(); })
    {
        Eigen::ArrayXd const difference = normalizedWeights(actual.modes()) - normalizedWeights(expected.modes());
        EXPECT_LT(difference.abs().maxCoeff(), tolerance) << name;
        for (Index m = 0; m < difference.size(); ++m)
        {
            expectSameGaussian(
                actual.conditional(m),
                expected.conditional(m),
                name + ", mode " + std::to_string(m),
                tolerance
            );
        }
    }
    else
    {
        expectSameGaussian(actual, expected, name, tolerance);
    }
}

// Checks the points, weights, and conditionals of two Rao-Blackwellized states against each other.
template <typename Actual, typename Expected>
void
expectSameState(Actual const & actual, Expected const & expected, std::string const & name, double tolerance = 1e-9)
{
    ASSERT_EQ(actual.size(), expected.size()) << name;
    for (Index i = 0; i < actual.size(); ++i)
    {
        auto const at = name + ", point " + std::to_string(i);
        if constexpr (requires { actual.particle(i); })
        {
            EXPECT_NEAR(actual.particle(i)(0), expected.particle(i)(0), tolerance) << at;
        }
        else
        {
            EXPECT_EQ(actual.cell(i), expected.cell(i)) << at;
        }
        EXPECT_NEAR(actual.logWeight(i), expected.logWeight(i), tolerance) << at;
        expectSameConditional(actual.conditional(i), expected.conditional(i), at, tolerance);
    }
}

// Checks two updates' results against each other.
template <typename Actual, typename Expected>
void
expectSameUpdate(Actual const & actual, Expected const & expected, std::string const & name, double tolerance = 1e-9)
{
    ASSERT_TRUE(actual.has_value()) << name;
    ASSERT_TRUE(expected.has_value()) << name;
    EXPECT_EQ(actual->accepted, expected->accepted) << name;
    EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), tolerance) << name;
    ASSERT_EQ(actual->nis().size(), expected->nis().size()) << name;
    for (Index i = 0; i < expected->nis().size(); ++i)
    {
        // A gate leaves a rejected point no NIS, which is then NaN.
        ASSERT_EQ(std::isnan(actual->nis()(i)), std::isnan(expected->nis()(i))) << name << ", point " << i;
        if (!std::isnan(expected->nis()(i)))
        {
            EXPECT_NEAR(actual->nis()(i), expected->nis()(i), tolerance) << name << ", point " << i;
        }
    }
}

struct Steady
{};

struct Maneuvering
{};

struct Mode : Emrys::Named<Steady, Maneuvering>
{};

// A model whose modes differ in how fast the rate changes.
inline auto
makeSwitching()
{
    return Emrys::SwitchingModel{
        Emrys::ContinuousTimeMarkovChain<Mode>::persistent(0.2),
        Emrys::byMode<Mode>(Emrys::when<Steady>(makeModel(0.1)), Emrys::when<Maneuvering>(makeModel(2.0)))
    };
}

// The modes start from different Gaussians, so the chain's mixing moves each.
template <typename Convert, typename Space>
auto
makeHybrid(GaussianParams<Space> const & first)
{
    auto other = first;
    other.setMean((first.mean().array() + 0.4).matrix().eval());
    using Form = decltype(Convert{}(first));
    auto hybrid = Emrys::HybridParams<Emrys::Density<Form>, Mode>{
        Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Vector2d{0.7, 0.3}),
        Convert{}(first)
    };
    hybrid.setConditional(1, Convert{}(other));
    return hybrid;
}

}  // namespace EmrysTest::RbForms
