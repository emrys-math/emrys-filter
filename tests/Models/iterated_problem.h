#pragma once

// The problem shared by the tests of the Iterated method (tests/Models/iterated.cpp,
// iterated_posterior_linearization.cpp, iterated_forms.cpp, and
// iterated_*attitude.cpp; decisions.md [iterated-update] and [sigma-point-sets]): a poor prior far from a
// target at (4, 3), its precise range and bearing, their values and Jacobian by hand, the range-bearing measurement
// with its noise passed through the measurement function, and the runs that compare the square-root and information
// forms with the Kalman filter. The forms tests are split by model, since each form over each model is a large
// instantiation and the methods share most of it.

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>

#include "Filters/form_filters.h"

#include <cmath>
#include <utility>

namespace EmrysTest::IteratedProblem
{

using namespace EmrysTest::FormFilters;

using Matrix2 = Eigen::Matrix2d;
using Jacobian = Eigen::Matrix<double, 2, 4>;

// A prior far from the target at (4, 3) and wide enough that one linearization at its mean misses
// the posterior's mode by much more than rounding.
inline GaussianParams<State>
makePoorPrior()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 4.0, 4.0, 1.0, 1.0;
    cov(0, 2) = cov(2, 0) = 1.2;
    cov(1, 3) = cov(3, 1) = -0.6;
    return {State{}, Vector4{2.0, 0.5, 1.0, 0.5}, cov};
}

inline Eigen::Vector2d const rangeAndBearing{5.0, std::atan2(3.0, 4.0)};

// Range and bearing from the origin of the state x, and their Jacobian in it, by hand.
inline std::pair<Eigen::Vector2d, Jacobian>
rangeBearingOf(Vector4 const & x)
{
    Eigen::Vector2d const p = x.head<2>();
    double const r = p.norm();
    Jacobian h = Jacobian::Zero();
    h.block<1, 2>(0, 0) = p.transpose() / r;
    h.block<1, 2>(1, 0) = Eigen::RowVector2d{-p(1), p(0)} / (r * r);
    return {Eigen::Vector2d{r, std::atan2(p(1), p(0))}, h};
}

// The noise of a range and bearing that passes through the function, an input of the call.
struct RangeBearingNoise : Linear<2>
{};

// Range and bearing with the noise passed through the measurement function, where it only adds.
template <typename Method>
auto
makeRangeBearingWithInputNoise(Eigen::Vector2d const & z, Method const & method)
{
    auto const rangeBearing = measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const p = block<Position>(inSpace, x);
            auto const w = block<RangeBearingNoise>(inSpace, x);
            return Eigen::Matrix<T, 2, 1>{
                Eigen::numext::sqrt(T(p.squaredNorm())) + w(0),
                Eigen::numext::atan2(T(p(1)), T(p(0))) + w(1)
            };
        },
        reads(path<Position>, path<RangeBearingNoise>),
        outputSpace(RangeBearingSpace{})
    );
    return observe(
        method,
        rangeBearing,
        z,
        GaussianParams<RangeBearingNoise>{Eigen::Vector2d::Zero(), rangeBearingNoise}
    );
}

// Runs a Kalman filter and the filter makeFilter(model, initial) from initial under model over four steps, each
// updated by makeMeasurement(k, method), and checks that the filter equals the Kalman filter in state and
// log-likelihood, to tolerance, and reports the same iterations. A form that spreads from the upper-triangular root,
// as the information forms do (Upper), is compared with a Kalman filter whose method is spread from its axes
// (spreadAsIn(), [sigma-point-axes]), and the square-root form with the one spread from its own, the lower.
template <bool Upper>
void
expectFormEqualsKalman(
    auto const & model,
    auto const & initial,
    auto const & method,
    auto const & makeMeasurement,
    auto const & makeFilter,
    double tolerance = 1e-9
)
{
    auto const kalmanMethod = [&] {
        if constexpr (Upper)
        {
            return spreadAsIn<Emrys::InfoGaussianParams<State>>(method);
        }
        else
        {
            return method;
        }
    }();
    auto kalman = Emrys::KalmanFilter{model, initial};
    auto filter = makeFilter(model, initial);
    for (int k = 1; k <= 4; ++k)
    {
        kalman.propagate(timeStep);
        ASSERT_TRUE(filter.propagate(timeStep));
        auto const expected = kalman.update(makeMeasurement(k, kalmanMethod));
        auto const actual = filter.update(makeMeasurement(k, method));
        ASSERT_TRUE(expected && actual);
        EXPECT_EQ(actual->branches.front().iterations, expected->branches.front().iterations);
        EXPECT_EQ(actual->branches.front().converged, expected->branches.front().converged);
        EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), tolerance);
        expectSameState(filter.state(), kalman.state(), tolerance);
    }
}

// expectFormEqualsKalman() for the square-root filter.
void
expectSqrtEqualsKalman(
    auto const & model,
    auto const & initial,
    auto const & method,
    auto const & makeMeasurement,
    double tolerance = 1e-9
)
{
    expectFormEqualsKalman<false>(
        model,
        initial,
        method,
        makeMeasurement,
        [](auto const & m, auto const & from) {
            return Emrys::SqrtKalmanFilter{m, Emrys::toSqrt(from).value()};
        },
        tolerance
    );
}

// expectFormEqualsKalman() for the information filter.
void
expectInfoEqualsKalman(
    auto const & model,
    auto const & initial,
    auto const & method,
    auto const & makeMeasurement,
    double tolerance = 1e-9
)
{
    expectFormEqualsKalman<true>(
        model,
        initial,
        method,
        makeMeasurement,
        [](auto const & m, auto const & from) {
            return Emrys::InfoFilter{m, Emrys::toInfo(from).value()};
        },
        tolerance
    );
}

// expectFormEqualsKalman() for the square-root information filter.
void
expectSqrtInfoEqualsKalman(
    auto const & model,
    auto const & initial,
    auto const & method,
    auto const & makeMeasurement,
    double tolerance = 1e-9
)
{
    expectFormEqualsKalman<true>(
        model,
        initial,
        method,
        makeMeasurement,
        [](auto const & m, auto const & from) {
            return Emrys::SqrtInfoFilter{m, Emrys::toSqrtInfo(from).value()};
        },
        tolerance
    );
}

// The square-root, information, and square-root information filters each equal the Kalman filter, as
// expectFormEqualsKalman() checks.
void
expectFormsEqualKalman(
    auto const & model,
    auto const & initial,
    auto const & method,
    auto const & makeMeasurement,
    double tolerance = 1e-9
)
{
    expectSqrtEqualsKalman(model, initial, method, makeMeasurement, tolerance);
    expectInfoEqualsKalman(model, initial, method, makeMeasurement, tolerance);
    expectSqrtInfoEqualsKalman(model, initial, method, makeMeasurement, tolerance);
}

}  // namespace EmrysTest::IteratedProblem
