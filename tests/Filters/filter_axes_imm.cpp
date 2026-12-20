// The axes of the IMM filter ([coverage]): in float it tracks the double filter to float rounding, and over
// square-root components it equals the covariance form. The AMM filter's are in filter_axes_amm.cpp. Header under
// test: Filters/ImmFilter.h.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/AmmFilter.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Discrete.h>

#include "Filters/form_filters.h"
#include "relative_difference.h"
#include "Filters/filter_axes_problem.h"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <type_traits>
#include <vector>

using Emrys::byMode;
using Emrys::CategoricalParams;
using Emrys::ConstantVelocity;
using Emrys::ContinuousTimeMarkovChain;
using Emrys::GaussianParams;
using Emrys::HybridParams;
using Emrys::Named;
using Emrys::SqrtGaussianParams;
using Emrys::toGaussian;
using Emrys::toSqrt;
using Emrys::when;
using namespace EmrysTest::FilterAxes;

namespace
{

struct Calm
{};

struct Rough
{};

struct Pace : Named<Calm, Rough>
{};

template <typename Scalar>
auto
makePace(double calm = 0.01, double rough = 4.0)
{
    return byMode<Pace>(
        when<Calm>(ConstantVelocity<Position, Velocity, Scalar>{Scalar(calm)}),
        when<Rough>(ConstantVelocity<Position, Velocity, Scalar>{Scalar(rough)})
    );
}

template <typename Scalar>
auto
makePaceModes()
{
    return CategoricalParams<Pace, Scalar>::fromWeights(Pace{}, Eigen::Array<Scalar, 2, 1>{Scalar(0.7), Scalar(0.3)});
}

template <typename Scalar>
auto
makePaceHybrid()
{
    return HybridParams{
        makePaceModes<Scalar>(),
        std::vector<GaussianParams<State, Scalar>>{
            makeGaussian<Scalar>(firstMean<Scalar>()),
            makeGaussian<Scalar>(secondMean<Scalar>(), 2.0)
        }
    };
}

template <typename Scalar>
auto
makePaceRoots()
{
    return HybridParams{
        makePaceModes<Scalar>(),
        std::vector<SqrtGaussianParams<State, Scalar>>{
            toSqrt(makeGaussian<Scalar>(firstMean<Scalar>())).value(),
            toSqrt(makeGaussian<Scalar>(secondMean<Scalar>(), 2.0)).value()
        }
    };
}

// Whether two IMM or AMM states agree in their mode probabilities and each mode's moments, within \a bound relative
// to their size.
template <typename A, typename B>
void
expectSameHybrids(A const & a, B const & b, double bound)
{
    for (Eigen::Index m = 0; m < 2; ++m)
    {
        EXPECT_LE(
            EmrysTest::relativeDifference(
                a.modes().toDensity().value().probability(m),
                b.modes().toDensity().value().probability(m)
            ),
            bound
        );
        expectSameMoments(toGaussian(a.conditional(m)).value(), toGaussian(b.conditional(m)).value(), bound);
    }
}

}  // namespace

// An IMM filter in float follows the double one through eight propagations and updates, in the covariance form and in
// the square-root form, and the square-root form follows the covariance form in double to rounding: the mode
// probabilities, the modes' moments, and the log-likelihoods agree, in float to 5e-6 relative to their size, where the
// worst seen is 4.5e-7 and a wrong mixing or mode update is of order one, and in the square-root form to 1e-10.
TEST(FilterAxes, ImmFilterTracksTheDoubleFilterInFloatAndInRootForm)
{
    auto const chain = [](auto scalar) {
        return ContinuousTimeMarkovChain<Pace, decltype(scalar)>::persistent(decltype(scalar)(0.2));
    };
    auto exact = Emrys::ImmFilter{chain(0.0), makePace<double>(), makePaceHybrid<double>()};
    auto rounded = Emrys::ImmFilter{chain(0.0F), makePace<float>(), makePaceHybrid<float>()};
    auto roots = Emrys::ImmFilter{chain(0.0), makePace<double>(), makePaceRoots<double>()};
    auto roundedRoots = Emrys::ImmFilter{chain(0.0F), makePace<float>(), makePaceRoots<float>()};
    static_assert(std::is_same_v<decltype(rounded)::Scalar, float>);
    static_assert(std::is_same_v<
                  std::remove_cvref_t<decltype(roundedRoots.state().conditional(0))>,
                  SqrtGaussianParams<State, float>>);

    double const bound = 5e-6;
    for (int k = 1; k <= 8; ++k)
    {
        exact.propagate(1.0);
        rounded.propagate(1.0);
        ASSERT_TRUE(roots.propagate(1.0));
        ASSERT_TRUE(roundedRoots.propagate(1.0));
        auto const fix = makeFix<double>(observedAt<double>(k));
        auto const floatFix = makeFix<float>(observedAt<float>(k));
        auto const expected = exact.update(fix);
        auto const fromFloat = rounded.update(floatFix);
        auto const fromRoots = roots.update(fix);
        auto const fromFloatRoots = roundedRoots.update(floatFix);
        ASSERT_TRUE(expected && fromFloat && fromRoots && fromFloatRoots);
        EXPECT_LE(EmrysTest::relativeDifference(fromFloat->logLikelihood(), expected->logLikelihood()), bound) << k;
        EXPECT_NEAR(fromRoots->logLikelihood(), expected->logLikelihood(), 1e-10) << k;
        EXPECT_LE(EmrysTest::relativeDifference(fromFloatRoots->logLikelihood(), expected->logLikelihood()), bound)
            << k;
        expectSameHybrids(rounded.state(), exact.state(), bound);
        expectSameHybrids(roots.state(), exact.state(), 1e-10);
        expectSameHybrids(roundedRoots.state(), exact.state(), bound);
    }
}
