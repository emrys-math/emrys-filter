// Each filter gives with noise given by its variances ([diagonal-noise]) what it gives with the same noise given
// densely: KalmanFilter under Linearized, Unscented, updates::joseph(), and an iterated method, and the square-root,
// information, and U-D filters, in their updates and their propagations by a diagonal Q. Headers under test:
// Models/IteratedUpdate.h, Models/FormSteps.h.

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/CramerRao.h>
#include <EmrysFilter/Models/Likelihood.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Simulation.h>
#include <EmrysFilter/Spaces/TagPath.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "Models/diagonal_noise_problem.h"

#include <functional>
#include <random>
#include <type_traits>

using namespace EmrysTest::FormFilters;
using Emrys::InfoFilter;
using Emrys::KalmanFilter;
using Emrys::SqrtInfoFilter;
using Emrys::SqrtKalmanFilter;
using Emrys::toInfo;
using Emrys::toSqrt;
using Emrys::toSqrtInfo;
using Emrys::toUd;
using Emrys::UdKalmanFilter;

namespace updates = Emrys::updates;
using namespace EmrysTest::DiagonalNoise;

namespace
{

// Propagates filter over the step, true where it propagated: a KalmanFilter always does, and a form filter says.
template <typename Filter>
bool
propagated(Filter & filter)
{
    if constexpr (std::is_void_v<decltype(filter.propagate(timeStep))>)
    {
        filter.propagate(timeStep);
        return true;
    }
    else
    {
        return filter.propagate(timeStep).has_value();
    }
}

// Two filters, one given each noise, propagate and alternate a fix with a range and bearing by method, with any
// further arguments of observe(); at each step their log-likelihoods, NIS, and states agree to tolerance.
template <typename Filter, typename Method, typename... Args>
void
expectDiagonalMatchesDense(Filter diagonal, Filter dense, Method const & method, double tolerance, Args const &... args)
{
    auto const expectSame = [&](auto const & fromDiagonal, auto const & fromDense) {
        ASSERT_TRUE(fromDiagonal && fromDense);
        EXPECT_TRUE(fromDiagonal->accepted && fromDense->accepted);
        EXPECT_NEAR(fromDiagonal->logLikelihood(), fromDense->logLikelihood(), tolerance);
        EXPECT_NEAR(fromDiagonal->branches[0].nis(), fromDense->branches[0].nis(), tolerance);
        auto const expected = Emrys::toGaussian(dense.state());
        ASSERT_TRUE(expected);
        expectSameState(diagonal.state(), *expected, tolerance);
    };
    for (int k = 1; k <= 6; ++k)
    {
        ASSERT_TRUE(propagated(diagonal));
        ASSERT_TRUE(propagated(dense));
        if (k % 2 == 0)
        {
            auto const fromDiagonal = diagonal.update(observe(method, diagonalFix, fixAt(k), args...));
            expectSame(fromDiagonal, dense.update(observe(method, denseFix, fixAt(k), args...)));
        }
        else
        {
            auto const fromDiagonal =
                diagonal.update(observe(method, diagonalRangeBearing, rangeBearingAt(k), args...));
            expectSame(fromDiagonal, dense.update(observe(method, denseRangeBearing, rangeBearingAt(k), args...)));
        }
    }
}

}  // namespace

// The Kalman filter's covariance form gives with a diagonal noise what it gives with the dense one, under each
// method and the Joseph form, which reads the noise again. The tolerance is rounding: the diagonal is added to S
// alone, where the dense noise adds its zeros too.
TEST(DiagonalNoise, KalmanFilterMatchesTheDenseNoise)
{
    expectDiagonalMatchesDense(
        KalmanFilter{makeModel(), makeInitial()},
        KalmanFilter{makeModel(), makeInitial()},
        methods::linearized(),
        1e-12
    );
    expectDiagonalMatchesDense(
        KalmanFilter{makeModel(), makeInitial(), methods::unscented()},
        KalmanFilter{makeModel(), makeInitial(), methods::unscented()},
        methods::unscented(),
        1e-12
    );
    expectDiagonalMatchesDense(
        KalmanFilter{makeModel(), makeInitial()},
        KalmanFilter{makeModel(), makeInitial()},
        methods::linearized(),
        1e-12,
        updates::joseph()
    );
    expectDiagonalMatchesDense(
        KalmanFilter{makeModel(), makeInitial()},
        KalmanFilter{makeModel(), makeInitial()},
        methods::iterated(methods::linearized()),
        1e-12
    );
}

// The square-root, information, square-root information, and U-D filters fold the linearization in with the
// diagonal noise added to it, and agree with themselves given the dense noise to rounding.
TEST(DiagonalNoise, FormFiltersMatchTheDenseNoise)
{
    auto const initial = makeInitial();
    expectDiagonalMatchesDense(
        SqrtKalmanFilter{makeModel(), toSqrt(initial).value()},
        SqrtKalmanFilter{makeModel(), toSqrt(initial).value()},
        methods::linearized(),
        1e-12
    );
    expectDiagonalMatchesDense(
        InfoFilter{makeModel(), toInfo(initial).value()},
        InfoFilter{makeModel(), toInfo(initial).value()},
        methods::linearized(),
        1e-10
    );
    expectDiagonalMatchesDense(
        SqrtInfoFilter{makeModel(), toSqrtInfo(initial).value()},
        SqrtInfoFilter{makeModel(), toSqrtInfo(initial).value()},
        methods::linearized(),
        1e-10
    );
    expectDiagonalMatchesDense(
        UdKalmanFilter{makeModel(), toUd(initial).value()},
        UdKalmanFilter{makeModel(), toUd(initial).value()},
        methods::linearized(),
        1e-12
    );
}

namespace
{

// Propagates filter over its fixed step, true where it propagated: a KalmanFilter always does, and a form filter says.
template <typename Filter>
bool
steppedOnce(Filter & filter)
{
    if constexpr (std::is_void_v<decltype(filter.propagate())>)
    {
        filter.propagate();
        return true;
    }
    else
    {
        return filter.propagate().has_value();
    }
}

// Two filters, one given each Q, propagate over the fixed step and take a fix in turn; their states agree to
// tolerance at each step.
template <typename DiagonalFilter, typename DenseFilter>
void
expectPropagatesAsTheDenseQ(DiagonalFilter diagonal, DenseFilter dense, double tolerance)
{
    for (int k = 1; k <= 4; ++k)
    {
        ASSERT_TRUE(steppedOnce(diagonal));
        ASSERT_TRUE(steppedOnce(dense));
        auto const expected = Emrys::toGaussian(dense.state());
        ASSERT_TRUE(expected);
        expectSameState(diagonal.state(), *expected, tolerance);
        ASSERT_TRUE(diagonal.update(observe(methods::linearized(), denseFix, fixAt(k))));
        ASSERT_TRUE(dense.update(observe(methods::linearized(), denseFix, fixAt(k))));
    }
}

}  // namespace

// Each Gaussian form with a propagation of its own propagates by a diagonal Q as by the dense one: the covariance form
// adds it on the diagonal, the square-root forms stack its standard deviations, and the U-D form weighs the identity's
// columns by its variances. The information form propagates through the covariance form (#139).
TEST(DiagonalNoise, FiltersPropagateByADiagonalQAsByTheDenseQ)
{
    auto const initial = makeInitial();
    auto const diagonal = Emrys::fixedStep(constantVelocity(processVariances.asDiagonal()), timeStep);
    auto const dense = Emrys::fixedStep(constantVelocity(Eigen::Matrix4d{processVariances.asDiagonal()}), timeStep);
    expectPropagatesAsTheDenseQ(KalmanFilter{diagonal, initial}, KalmanFilter{dense, initial}, 1e-13);
    expectPropagatesAsTheDenseQ(
        SqrtKalmanFilter{diagonal, toSqrt(initial).value()},
        SqrtKalmanFilter{dense, toSqrt(initial).value()},
        1e-12
    );
    expectPropagatesAsTheDenseQ(
        SqrtInfoFilter{diagonal, toSqrtInfo(initial).value()},
        SqrtInfoFilter{dense, toSqrtInfo(initial).value()},
        1e-10
    );
    expectPropagatesAsTheDenseQ(
        UdKalmanFilter{diagonal, toUd(initial).value()},
        UdKalmanFilter{dense, toUd(initial).value()},
        1e-12
    );
}
