// Batched functions in the square-root form ([batched-functions]): a mixture filter over square-root components
// updates in one call, with affine coordinates factored out, and by Iterated in rounds. Its propagation is in
// batched_forms.cpp.

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include "standard_policies.h"
#include "relative_difference.h"
#include "Models/batched_forms_problem.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <execution>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::GaussianParams;
using Emrys::Linear;
using EmrysTest::agreesToRounding;
namespace methods = Emrys::methods;
using namespace EmrysTest::BatchedForms;

namespace
{

struct Range : Linear<1>
{};

GaussianParams<Linear<1>>
rangeNoise()
{
    return {Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.25}};
}

// The range from the origin, batched, writing each point's Jacobian.
auto
rangeModel(Emrys::Batched batched)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            ++calls;
            calledColumns += int(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                double const range = p.col(j).norm();
                Emrys::values(y)(0, j) = range;
                if (Emrys::wantsJacobian<Position>(y))
                {
                    Emrys::jacobian<Position>(y, j) = (p.col(j) / range).transpose();
                }
            }
        },
        batched,
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// A sight of the position along a fixed line plus a term in the speed, batched, with the position, in which it is
// linear, in affine().
auto
affineSightModel(Emrys::Batched batched)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            calledColumns += int(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            auto const v = Emrys::block<Velocity>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = p(0, j) - T(0.5) * p(1, j) + T(0.1) * T(v.col(j).squaredNorm());
            }
        },
        batched,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise()),
        Emrys::affine(Emrys::path<Position>)
    );
}

// Updates the mixture of makeMixture() by \a method through \a measurement(batched), and checks that the update calls
// the function \a expectedCalls times over \a columns columns, and that each component is, to within rounding, what a
// square-root filter's update gives it alone, and the mixture's weights and log-likelihood those at batched(1), under
// Sequential and, where the library runs it, in parallel.
template <typename MeasurementModel, typename Method>
void
checkUpdate(MeasurementModel const & measurement, Method const & method, int expectedCalls, int columns)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const run = [&](Emrys::Batched batched, auto const & policy) {
        auto filter = Emrys::MixtureFilter{turnModel(batched), makeMixture(), method};
        resetCalls();
        auto const updated = filter.update(policy, observe(method, measurement(batched), z));
        EXPECT_TRUE(updated.has_value());
        return std::pair{std::move(filter), updated.has_value() ? updated->logLikelihood() : 0.0};
    };
    auto const [single, singleLogLikelihood] = run(Emrys::batched(1), Emrys::execution::sequential);
    auto const check = [&](auto const & policy) {
        auto const [whole, logLikelihood] = run(Emrys::batched(), policy);
        EXPECT_EQ(calls, expectedCalls);
        EXPECT_EQ(calledColumns, columns);
        EXPECT_TRUE(agreesToRounding(logLikelihood, singleLogLikelihood));
        for (Eigen::Index i = 0; i < whole.state().size(); ++i)
        {
            EXPECT_TRUE(agreesToRounding(whole.state()[i].logWeight, single.state()[i].logWeight)) << i;
            expectSame(whole.state()[i].component, single.state()[i].component, i);
        }
    };
    check(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    check(std::execution::par);
#endif
    auto const mixture = makeMixture();
    for (Eigen::Index i = 0; i < mixture.size(); ++i)
    {
        auto alone = Emrys::SqrtKalmanFilter{turnModel(Emrys::batched()), mixture[i].component, method};
        ASSERT_TRUE(alone.update(observe(method, measurement(Emrys::batched()), z)).has_value());
        expectSame(single.state()[i].component, alone.state(), i);
    }
}

}  // namespace

// A mixture filter over the square-root form updates its three components by Linearized through the Jacobians a
// batched range model writes in one call of a column per component, and by the unscented and cubature transforms,
// DD1, and DD2 in one call over every component's points, each spread from the rows of its own factor at the
// position.
TEST(BatchedForms, SqrtMixtureFilterUpdatesInOneCall)
{
    checkUpdate(rangeModel, methods::linearized(), 1, 3);
    checkUpdate(rangeModel, methods::unscented(), 1, 3 * 5);
    checkUpdate(rangeModel, methods::cubature(), 1, 3 * 4);
    checkUpdate(rangeModel, methods::dividedDifference<1>(), 1, 3 * 5);
    checkUpdate(rangeModel, methods::dividedDifference<2>(), 1, 3 * 5);
}

// With the position in affine(), the square-root form's update factors it out of the points as it does alone, its
// points over the velocity, 2 * 2 + 1 per component, in one call.
TEST(BatchedForms, SqrtMixtureFilterUpdatesWithAffineCoordinatesFactoredOut)
{
    checkUpdate(affineSightModel, methods::unscented(), 1, 3 * 5);
}

// The square-root form's Iterated update runs in rounds over the components: each round one call at the iterates of
// the components still iterating, and a last one at every component's last iterate, so as many calls as the most
// evaluations one component's update makes alone, and as many columns, times the points, as all of theirs; under
// Sequential and in parallel; at batched(1) the components and the log-likelihood agree to within rounding, and each
// component is the one a square-root Kalman filter gives it.
TEST(BatchedForms, SqrtMixtureFilterUpdatesByIteratedInRounds)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const check = [&](auto const & method, int points) {
        auto const mixture = makeMixture();
        int most = 0;
        int all = 0;
        auto alone = std::vector<Emrys::SqrtGaussianParams<State>>{};
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            auto filter =
                Emrys::SqrtKalmanFilter{turnModel(Emrys::batched()), mixture[i].component, methods::linearized()};
            resetCalls();
            ASSERT_TRUE(filter.update(observe(method, rangeModel(Emrys::batched()), z)).has_value());
            most = std::max(most, calls);
            all += calls;
            alone.push_back(filter.state());
        }
        EXPECT_GT(most, 2);
        auto const run = [&](Emrys::Batched batched, auto const & policy) {
            auto filter = Emrys::MixtureFilter{turnModel(batched), makeMixture(), methods::linearized()};
            resetCalls();
            auto const updated = filter.update(policy, observe(method, rangeModel(batched), z));
            EXPECT_TRUE(updated.has_value());
            return std::pair{std::move(filter), updated.has_value() ? updated->logLikelihood() : 0.0};
        };
        auto const [single, singleLogLikelihood] = run(Emrys::batched(1), Emrys::execution::sequential);
        EXPECT_EQ(calls, all * points);
        auto const compare = [&](auto const & policy) {
            auto const [whole, logLikelihood] = run(Emrys::batched(), policy);
            EXPECT_EQ(calls, most);
            EXPECT_EQ(calledColumns, all * points);
            EXPECT_TRUE(agreesToRounding(logLikelihood, singleLogLikelihood));
            for (Eigen::Index i = 0; i < whole.state().size(); ++i)
            {
                EXPECT_TRUE(agreesToRounding(whole.state()[i].logWeight, single.state()[i].logWeight)) << i;
                expectSame(whole.state()[i].component, single.state()[i].component, i);
            }
        };
        compare(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
        compare(std::execution::par);
#endif
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            expectSame(single.state()[i].component, alone[std::size_t(i)], i);
        }
    };
    check(methods::iterated(methods::linearized(), {.tolerance = 1e-9, .maxIterations = 8}), 1);
    check(methods::iterated(methods::unscented(), {.tolerance = 1e-9, .maxIterations = 8}), 5);
    check(methods::iterated(methods::cubature(), {.tolerance = 1e-9, .maxIterations = 3}), 4);
}
