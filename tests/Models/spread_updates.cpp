// A spread rule ([sigma-point-axes]) as an update's method: Iterated relinearizes it, an update reports axes that
// fail as not positive definite, and an update by Cholesky axes on a positive-definite prior is the rule's, in each
// form. The spread of the points themselves is in spread.cpp.

#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include <cmath>
#include <vector>
#include "user_axes.h"
#include "Models/iterated_problem.h"

namespace methods = Emrys::methods;
namespace roots = Emrys::roots;

TEST(Spread, ASpreadRuleIsAnUpdatesMethodAndIteratedRelinearizesIt)
{
    using namespace EmrysTest::IteratedProblem;
    // The poor prior with its position correlated, so that its principal axes are not its Cholesky factor's.
    Matrix4 cov = makePoorPrior().covarianceLower();
    cov(1, 0) = 1.5;
    auto const prior = GaussianParams<State>{State{}, makePoorPrior().mean(), cov};
    auto const spread = methods::spread(methods::cubature(), roots::principal());
    auto const once = Emrys::update(prior, makeRangeBearing(rangeAndBearing, spread));
    auto const iteratedOnce = Emrys::update(
        prior,
        makeRangeBearing(rangeAndBearing, methods::iterated(spread, {.tolerance = 0.0, .maxIterations = 1}))
    );
    auto const plain = Emrys::update(prior, makeRangeBearing(rangeAndBearing, methods::cubature()));
    ASSERT_TRUE(once && iteratedOnce && plain);
    auto const & posterior = once->branches.front().posterior;
    EXPECT_LE((iteratedOnce->branches.front().posterior.mean() - posterior.mean()).norm(), 1e-12);
    EXPECT_LE((iteratedOnce->branches.front().posterior.covarianceLower() - posterior.covarianceLower()).norm(), 1e-12);
    EXPECT_GT((plain->branches.front().posterior.mean() - posterior.mean()).norm(), 1e-9);
    // Iterated to convergence under the principal axes too.
    auto const converged = Emrys::update(prior, makeRangeBearing(rangeAndBearing, methods::iterated(spread)));
    ASSERT_TRUE(converged);
    EXPECT_TRUE(converged->branches.front().converged);
}

TEST(Spread, AnUpdateReportsAxesThatFailAsNotPositiveDefinite)
{
    using namespace EmrysTest::IteratedProblem;
    auto const spread = methods::spread(methods::cubature(), roots::cholesky());
    // The position, the block the range and bearing read, known exactly across (1, 1): its Cholesky factorization meets
    // a pivot of exactly zero.
    Matrix4 cov = makePoorPrior().covarianceLower();
    cov.topLeftCorner<2, 2>().setConstant(1.0);
    cov(2, 0) = cov(3, 1) = 0.0;
    auto const singular = GaussianParams<State>{State{}, makePoorPrior().mean(), cov};
    auto const expectFails = [](auto const & outcome) {
        ASSERT_FALSE(outcome);
        EXPECT_EQ(outcome.error(), Emrys::GaussianError::NotPositiveDefinite);
    };
    expectFails(Emrys::update(singular, makeRangeBearing(rangeAndBearing, spread)));
    expectFails(Emrys::update(singular, makeRangeBearing(rangeAndBearing, methods::iterated(spread))));
    expectFails(Emrys::update(singular, makeRangeBearing(rangeAndBearing, spread), Emrys::linearizedAbout(singular)));
    // The default axes fall back to a pivoted root, and the update goes through.
    EXPECT_TRUE(Emrys::update(singular, makeRangeBearing(rangeAndBearing, methods::cubature())));
}

TEST(Spread, AnUpdateByCholeskyAxesOnAPositiveDefinitePriorIsTheRules)
{
    using namespace EmrysTest::IteratedProblem;
    auto const spread = methods::spread(methods::cubature(), roots::cholesky());
    auto const prior = makePoorPrior();
    auto const expectSame = [](auto const & fromSpread, auto const & fromRule) {
        ASSERT_TRUE(fromSpread && fromRule);
        auto const & a = fromSpread->branches.front();
        auto const & b = fromRule->branches.front();
        EXPECT_EQ(a.posterior.mean(), b.posterior.mean());
        EXPECT_EQ(a.posterior.covarianceLower(), b.posterior.covarianceLower());
        EXPECT_EQ(a.logLikelihood(), b.logLikelihood());
        EXPECT_EQ(a.iterations, b.iterations);
    };
    expectSame(
        Emrys::update(prior, makeRangeBearing(rangeAndBearing, spread)),
        Emrys::update(prior, makeRangeBearing(rangeAndBearing, methods::cubature()))
    );
    expectSame(
        Emrys::update(prior, makeRangeBearing(rangeAndBearing, methods::iterated(spread))),
        Emrys::update(prior, makeRangeBearing(rangeAndBearing, methods::iterated(methods::cubature())))
    );
    expectSame(
        Emrys::update(prior, makeRangeBearing(rangeAndBearing, spread), Emrys::linearizedAbout(prior)),
        Emrys::update(prior, makeRangeBearing(rangeAndBearing, methods::cubature()), Emrys::linearizedAbout(prior))
    );
    // The square-root and information forms take the spread too, and equal the Kalman filter under it.
    auto const byMethod = [](int k, auto const & by) {
        return makeRangeBearing(rangeBearingAt(k), by);
    };
    expectFormsEqualKalman(makeModel(), makeInitial(), spread, byMethod);
    expectFormsEqualKalman(makeModel(), makeInitial(), methods::iterated(spread), byMethod);
}
