// A mixture of square-root components propagates each component and stops at an error, and an IMM of fixed-step
// models propagates roots as it propagates covariances and stops at an error ([gaussian-forms]). Headers under test:
// Filters/MixtureFilter.h, Filters/ImmFilter.h.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Discrete.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "Filters/sqrt_filters.h"
#include "user_policies.h"
#include "Filters/sqrt_filters_problem.h"

#include <Eigen/LU>

#include <cmath>
#include <type_traits>

using namespace EmrysTest::FormFilters;

using Emrys::FixedStepModel;
using Emrys::GaussianError;
using Emrys::SqrtGaussianParams;
using Emrys::toGaussian;
using Emrys::toSqrt;

namespace methods = Emrys::methods;
using namespace EmrysTest::SqrtFilterCases;

namespace
{

// A model that doubles its value at every step, with no noise, so that the sigma points' deviations double and
// the propagated covariance is four times the prior's.
auto
doubling()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double) {
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Level>(outSpace, y) = T(2) * Emrys::block<Level>(inSpace, x);
            return y;
        },
        Emrys::reads(path<Level>),
        Emrys::writes(path<Level>),
        Emrys::continuousNoise(Emrys::on<Level>(0.0))
    );
}

// The mixture of two components, the second known exactly: its propagated covariance is zero, which an unscented step
// with a negative center weight cannot factor, while the first's is positive definite.
auto
rootsWithAKnownOne()
{
    auto roots = Emrys::MixtureParams<Emrys::SqrtGaussian<Held>>{Held{}};
    roots.add(std::log(0.4), SqrtGaussianParams<Held>{Vector1{1.0}, Vector1{std::sqrt(2.0)}});
    roots.add(std::log(0.6), SqrtGaussianParams<Held>{Vector1{3.0}, Vector1{0.0}});
    return roots;
}

}  // namespace

// A mixture of square-root components is the one whose propagation can report an error, as its recursion's propagate()
// does: a component that cannot take the step keeps its prior while the others move, under Sequential and under a
// policy that runs the components on several threads, the error returned being the one a component reported. Over a
// fixed-step model propagate(Steps{n}) stops at the first step that reports an error, so the first component has moved
// once, not n times, under each policy; where every step succeeds it takes the n steps, as n calls do.
TEST(SqrtFilters, AMixtureOfRootsPropagatesEachComponentAndStopsAtAnError)
{
    auto const method = methods::unscented<0.5, 0.0>();
    auto const expectMovedOnce = [](auto const & filter, int steps) {
        // The known component keeps its prior; the other has taken the given number of doubling steps.
        EXPECT_EQ(filter.state()[1].component.mean(), Vector1{3.0});
        EXPECT_EQ(filter.state()[1].component.root(), Vector1{0.0});
        EXPECT_NEAR(filter.state()[0].component.mean()(0), std::pow(2.0, steps), 1e-12);
        EXPECT_NEAR(std::abs(filter.state()[0].component.root()(0, 0)), std::pow(2.0, steps) * std::sqrt(2.0), 1e-12);
        EXPECT_EQ(filter.state()[0].logWeight, std::log(0.4));
        EXPECT_EQ(filter.state()[1].logWeight, std::log(0.6));
    };

    auto sequential = Emrys::MixtureFilter{doubling(), rootsWithAKnownOne(), method};
    EXPECT_EQ(sequential.propagate(1.0).error(), GaussianError::NotPositiveDefinite);
    expectMovedOnce(sequential, 1);

    auto threaded = Emrys::MixtureFilter{doubling(), rootsWithAKnownOne(), method};
    EXPECT_EQ(threaded.propagate(EmrysTest::ThreadsPolicy{}, 1.0).error(), GaussianError::NotPositiveDefinite);
    expectMovedOnce(threaded, 1);

    auto reversed = Emrys::MixtureFilter{doubling(), rootsWithAKnownOne(), method};
    EXPECT_EQ(reversed.propagate(EmrysTest::ReversedPolicy{}, 1.0).error(), GaussianError::NotPositiveDefinite);
    expectMovedOnce(reversed, 1);

    auto const fixed = FixedStepModel{doubling(), Held{}, 1.0, method};
    auto counted = Emrys::MixtureFilter{fixed, rootsWithAKnownOne()};
    EXPECT_EQ(counted.propagate(Emrys::Steps{3}).error(), GaussianError::NotPositiveDefinite);
    expectMovedOnce(counted, 1);
    auto countedThreaded = Emrys::MixtureFilter{fixed, rootsWithAKnownOne()};
    EXPECT_EQ(
        countedThreaded.propagate(EmrysTest::ThreadsPolicy{}, Emrys::Steps{3}).error(),
        GaussianError::NotPositiveDefinite
    );
    expectMovedOnce(countedThreaded, 1);

    // Where every step succeeds the count is taken whole, and the result holds no error.
    auto roots = Emrys::MixtureParams<Emrys::SqrtGaussian<Held>>{Held{}};
    roots.add(std::log(0.4), SqrtGaussianParams<Held>{Vector1{1.0}, Vector1{std::sqrt(2.0)}});
    roots.add(std::log(0.6), SqrtGaussianParams<Held>{Vector1{3.0}, Vector1{1.0}});
    auto taken = Emrys::MixtureFilter{fixed, roots};
    ASSERT_TRUE(taken.propagate(Emrys::Steps{3}));
    auto once = Emrys::MixtureFilter{fixed, roots};
    for (int k = 0; k < 3; ++k)
    {
        ASSERT_TRUE(once.propagate());
    }
    auto threadedSteps = Emrys::MixtureFilter{fixed, roots};
    ASSERT_TRUE(threadedSteps.propagate(EmrysTest::ThreadsPolicy{}, Emrys::Steps{3}));
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        EXPECT_EQ(taken.state()[i].component.mean(), once.state()[i].component.mean());
        EXPECT_EQ(taken.state()[i].component.root(), once.state()[i].component.root());
        EXPECT_EQ(threadedSteps.state()[i].component.mean(), once.state()[i].component.mean());
        EXPECT_EQ(threadedSteps.state()[i].component.root(), once.state()[i].component.root());
    }
    EXPECT_NEAR(taken.state()[0].component.mean()(0), 8.0, 1e-12);
    EXPECT_NEAR(std::abs(taken.state()[1].component.root()(0, 0)), 8.0, 1e-12);
}

namespace
{

struct Calm
{};

struct Rough
{};

struct Pace : Emrys::Named<Calm, Rough>
{};

}  // namespace

// An IMM filter of fixed-step models over square-root components propagates as the covariance form does, by propagate()
// and by propagate(Steps{3}), which equals three calls; the square-root form's propagation returns its error, so that
// the count stops at the first step that reports one, and the filter keeps what that step left, as one call does.
TEST(SqrtFilters, AnImmOfFixedStepModelsPropagatesRootsAsCovariancesAndStopsAtAnError)
{
    auto const chain = Emrys::ContinuousTimeMarkovChain<Pace>::persistent(0.2);
    auto const motion = Emrys::byMode<Pace>(
        Emrys::when<Calm>(FixedStepModel{makeModel(0.01), State{}, timeStep}),
        Emrys::when<Rough>(FixedStepModel{makeModel(4.0), State{}, timeStep})
    );
    auto const probabilities = Emrys::CategoricalParams<Pace>::fromWeights(Pace{}, Eigen::Array2d{0.7, 0.3});
    auto const calm = makeInitial();
    auto const rough =
        GaussianParams<State>{State{}, Vector4{1.0, -1.0, 0.0, 2.0}, Matrix4{2.0 * calm.covarianceLower()}};
    auto const covariances = std::vector<GaussianParams<State>>{calm, rough};
    auto const roots = std::vector<SqrtGaussianParams<State>>{toSqrt(calm).value(), toSqrt(rough).value()};

    auto const expectSame = [](auto const & root, auto const & covariance) {
        EXPECT_NEAR(
            (root.state().modes().toDensity().value().probabilities()
             - covariance.state().modes().toDensity().value().probabilities())
                .abs()
                .maxCoeff(),
            0.0,
            1e-12
        );
        for (Eigen::Index m = 0; m < 2; ++m)
        {
            expectSameState(root.state().conditional(m), toGaussian(covariance.state().conditional(m)).value(), 1e-10);
        }
    };

    auto covariance = Emrys::ImmFilter{chain, motion, Emrys::HybridParams{probabilities, covariances}};
    auto root = Emrys::ImmFilter{chain, motion, Emrys::HybridParams{probabilities, roots}};
    static_assert(
        std::is_same_v<std::remove_cvref_t<decltype(root.state().conditional(0))>, SqrtGaussianParams<State>>
    );
    covariance.propagate();
    ASSERT_TRUE(root.propagate());
    expectSame(root, covariance);

    auto counted = Emrys::ImmFilter{chain, motion, Emrys::HybridParams{probabilities, roots}};
    ASSERT_TRUE(counted.propagate(Emrys::Steps{3}));
    auto once = Emrys::ImmFilter{chain, motion, Emrys::HybridParams{probabilities, roots}};
    for (int k = 0; k < 3; ++k)
    {
        ASSERT_TRUE(once.propagate());
    }
    EXPECT_EQ(counted.state().modes().logWeights().matrix(), once.state().modes().logWeights().matrix());
    for (Eigen::Index m = 0; m < 2; ++m)
    {
        EXPECT_EQ(counted.state().conditional(m).mean(), once.state().conditional(m).mean());
        EXPECT_EQ(counted.state().conditional(m).root(), once.state().conditional(m).root());
    }
    ASSERT_TRUE(root.propagate(Emrys::Steps{0}));

    // A mode known exactly cannot take a step of the unscented method with a negative center weight: the count returns
    // the error of the first step, and the state is the one a single call leaves.
    auto const method = methods::unscented<0.5, 0.0>();
    auto const doubled = FixedStepModel{doubling(), Held{}, 1.0, method};
    auto const known = SqrtGaussianParams<Held>{Vector1{3.0}, Vector1{0.0}};
    auto const hybrid =
        Emrys::HybridParams<Emrys::SqrtGaussian<Held>, Single>{Emrys::CategoricalParams<Single>{}, known};
    auto failing = Emrys::ImmFilter{Emrys::ContinuousTimeMarkovChain<Single>{}, doubled, hybrid};
    auto single = Emrys::ImmFilter{Emrys::ContinuousTimeMarkovChain<Single>{}, doubled, hybrid};
    EXPECT_EQ(failing.propagate(Emrys::Steps{3}).error(), GaussianError::NotPositiveDefinite);
    EXPECT_EQ(single.propagate().error(), GaussianError::NotPositiveDefinite);
    EXPECT_EQ(failing.state().conditional(0).mean(), single.state().conditional(0).mean());
    EXPECT_EQ(failing.state().conditional(0).root(), single.state().conditional(0).root());
}
