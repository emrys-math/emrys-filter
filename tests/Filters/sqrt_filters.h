#pragma once

// The checks shared by the tests of the square-root filters (tests/Filters/sqrt_filter*.cpp, decisions.md
// [gaussian-forms]): steps of a position fix on the Kalman filter and on both square-root filters, compared at each
// step.

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"

namespace EmrysTest::SqrtFilters
{

// Runs steps of a position fix by method on the Kalman filter and on both square-root filters,
// propagating each with propagate, and checks their states, log-likelihoods, and NIS against the
// Kalman filter's at each step.
template <typename Kalman, typename Root, typename Info, typename Method, typename Propagate>
void
expectBothMatchTheKalmanFilter(
    Kalman & kalman,
    Root & root,
    Info & info,
    Method const & method,
    Propagate propagate,
    int steps,
    double tolerance
)
{
    using namespace EmrysTest::FormFilters;
    for (int k = 1; k <= steps; ++k)
    {
        propagate(kalman);
        ASSERT_TRUE(propagate(root));
        ASSERT_TRUE(propagate(info));
        auto const expected = kalman.update(makeFix(fixAt(k), method));
        auto const fromRoot = root.update(makeFix(fixAt(k), method));
        auto const fromInfo = info.update(makeFix(fixAt(k), method));
        ASSERT_TRUE(expected && fromRoot && fromInfo);
        EXPECT_TRUE(fromRoot->accepted && fromInfo->accepted);
        EXPECT_NEAR(fromRoot->logLikelihood(), expected->logLikelihood(), tolerance);
        EXPECT_NEAR(fromInfo->logLikelihood(), expected->logLikelihood(), tolerance);
        EXPECT_NEAR(fromRoot->branches[0].nis(), expected->branches[0].nis(), tolerance);
        EXPECT_NEAR(fromInfo->branches[0].nis(), expected->branches[0].nis(), tolerance);
        expectSameState(root.state(), kalman.state(), tolerance);
        expectSameState(info.state(), kalman.state(), tolerance);
    }
}

// expectBothMatchTheKalmanFilter() over a model that takes a step, on filters propagating by method.
template <typename Model, typename Method>
void
expectBothMatchOverTheStep(Model const & model, Method const & method, int steps, double tolerance)
{
    using namespace EmrysTest::FormFilters;
    auto kalman = Emrys::KalmanFilter{model, makeInitial(), method};
    auto root = Emrys::SqrtKalmanFilter{model, Emrys::toSqrt(makeInitial()).value(), method};
    auto info = Emrys::SqrtInfoFilter{model, Emrys::toSqrtInfo(makeInitial()).value(), method};
    expectBothMatchTheKalmanFilter(
        kalman,
        root,
        info,
        method,
        [](auto & filter) {
            return filter.propagate(timeStep);
        },
        steps,
        tolerance
    );
}

}  // namespace EmrysTest::SqrtFilters
