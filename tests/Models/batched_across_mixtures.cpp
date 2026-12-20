// A batched function called across a Gaussian mixture filter's components (#66; [batched-functions]): the filter
// propagates and updates by Linearized through the Jacobians a batched model writes in one call over its components,
// over a fixed step, and by the iterated update in rounds, each as a Kalman filter propagates or updates it alone.
// The sigma-point propagations are in batched_across_mixture_propagation.cpp and the sigma-point updates in
// batched_across_mixture_updates.cpp.
#include "relative_difference.h"
#include "Models/batched_across_problem.h"

using namespace EmrysTest::BatchedAcross;
using EmrysTest::agreesToRounding;

// A Gaussian mixture filter propagates its three components by Linearized through the Jacobians a batched model
// writes in one call of a column per component, and in calls of at most two columns at batched(2); each component is,
// to within rounding, the one a Kalman filter propagates alone.
TEST(BatchedAcross, MixtureFilterPropagatesByLinearizedInOneCallOverItsComponents)
{
    auto const mixture = makeMixture();
    for (auto const & [batched, expectedCalls] :
         {std::pair{Emrys::batched(), 1}, std::pair{Emrys::batched(2), 2}, std::pair{Emrys::batched(1), 3}})
    {
        auto filter = Emrys::GaussianMixtureFilter{quadraticDragModel(batched), mixture, methods::linearized()};
        resetCalls();
        filter.propagate(timeStep);
        EXPECT_EQ(calls, expectedCalls);
        EXPECT_EQ(calledColumns, 3);
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            auto alone =
                Emrys::KalmanFilter{quadraticDragModel(Emrys::batched()), mixture[i].component, methods::linearized()};
            alone.propagate(timeStep);
            EXPECT_TRUE(agreesToRounding(filter.state()[i].component.mean(), alone.state().mean())) << i;
            EXPECT_TRUE(
                agreesToRounding(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower())
            ) << i;
        }
    }
}

// Over a fixed step, the mixture's components are propagated in one call likewise, each as a Kalman filter over the
// same step propagates it alone.
TEST(BatchedAcross, MixtureFilterPropagatesOverAFixedStepInOneCallOverItsComponents)
{
    auto const mixture = makeMixture();
    auto const step = [] {
        return Emrys::fixedStep(quadraticDragModel(Emrys::batched()), timeStep, methods::linearized());
    };
    auto filter = Emrys::GaussianMixtureFilter{step(), mixture};
    resetCalls();
    filter.propagate();
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(calledColumns, 3);
    for (Eigen::Index i = 0; i < mixture.size(); ++i)
    {
        auto alone = Emrys::KalmanFilter{step(), mixture[i].component};
        alone.propagate();
        EXPECT_TRUE(agreesToRounding(filter.state()[i].component.mean(), alone.state().mean())) << i;
        EXPECT_TRUE(agreesToRounding(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower()))
            << i;
    }
}

// A Gaussian mixture filter updates its three components by Linearized through the Jacobians a batched range model
// writes in one call of a column per component, under Sequential and in parallel; each component, its weight, and the
// update's log-likelihood are, to within rounding, those of the update that evaluates the model at each component,
// batched(1).
TEST(BatchedAcross, MixtureFilterUpdatesByLinearizedInOneCallOverItsComponents)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const run = [&](Emrys::Batched batched, auto const & policy) {
        auto filter = Emrys::GaussianMixtureFilter{quadraticDragModel(batched), makeMixture(), methods::linearized()};
        resetCalls();
        auto const updated = filter.update(policy, observe(methods::linearized(), rangeModel(batched), z));
        EXPECT_TRUE(updated.has_value());
        return std::pair{std::move(filter), updated.has_value() ? updated->logLikelihood() : 0.0};
    };
    auto const [single, singleLogLikelihood] = run(Emrys::batched(1), Emrys::execution::sequential);
    EXPECT_EQ(calls, 3);
    auto const check = [&](auto const & policy) {
        auto const [whole, logLikelihood] = run(Emrys::batched(), policy);
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(calledColumns, 3);
        EXPECT_TRUE(agreesToRounding(logLikelihood, singleLogLikelihood));
        for (Eigen::Index i = 0; i < whole.state().size(); ++i)
        {
            EXPECT_TRUE(agreesToRounding(whole.state()[i].logWeight, single.state()[i].logWeight)) << i;
            EXPECT_TRUE(agreesToRounding(whole.state()[i].component.mean(), single.state()[i].component.mean())) << i;
            EXPECT_TRUE(agreesToRounding(
                whole.state()[i].component.covarianceLower(),
                single.state()[i].component.covarianceLower()
            )) << i;
        }
    };
    check(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    check(std::execution::par);
#endif
    // Each posterior component is the one a Kalman filter that evaluates the model at its mean gives it.
    auto const mixture = makeMixture();
    for (Eigen::Index i = 0; i < mixture.size(); ++i)
    {
        auto alone =
            Emrys::KalmanFilter{quadraticDragModel(Emrys::batched()), mixture[i].component, methods::linearized()};
        ASSERT_TRUE(alone.update(observe(methods::linearized(), rangeModel(Emrys::batched()), z)).has_value());
        EXPECT_TRUE(agreesToRounding(single.state()[i].component.mean(), alone.state().mean())) << i;
        EXPECT_TRUE(agreesToRounding(single.state()[i].component.covarianceLower(), alone.state().covarianceLower()))
            << i;
    }
}

// A Gaussian mixture filter updates by an Iterated method in rounds over its components: each round one call of the
// batched range model at the iterates of the components still iterating, and a last one at every component's last
// iterate, so as many calls as the most evaluations one component's update makes alone, and as many columns, times
// the points, as all of theirs; under Sequential and in parallel; at batched(1), a call per evaluation, the
// components and the log-likelihood agree to within rounding, and each component is the one a Kalman filter gives it.
TEST(BatchedAcross, MixtureFilterUpdatesByIteratedInRoundsOverItsComponents)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const check = [&](auto const & method, int points) {
        // The calls each component's update makes alone, and the components it gives.
        auto const mixture = makeMixture();
        int most = 0;
        int all = 0;
        auto alone = std::vector<GaussianParams<State>>{};
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            auto filter =
                Emrys::KalmanFilter{quadraticDragModel(Emrys::batched()), mixture[i].component, methods::linearized()};
            resetCalls();
            ASSERT_TRUE(filter.update(observe(method, rangeModel(Emrys::batched()), z)).has_value());
            most = std::max(most, calls);
            all += calls;
            alone.push_back(filter.state());
        }
        EXPECT_GT(most, 2);
        auto const run = [&](Emrys::Batched batched, auto const & policy) {
            auto filter =
                Emrys::GaussianMixtureFilter{quadraticDragModel(batched), makeMixture(), methods::linearized()};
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
                EXPECT_TRUE(agreesToRounding(whole.state()[i].component.mean(), single.state()[i].component.mean()))
                    << i;
                EXPECT_TRUE(agreesToRounding(
                    whole.state()[i].component.covarianceLower(),
                    single.state()[i].component.covarianceLower()
                )) << i;
            }
        };
        compare(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
        compare(std::execution::par);
#endif
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            EXPECT_TRUE(agreesToRounding(single.state()[i].component.mean(), alone[std::size_t(i)].mean())) << i;
            EXPECT_TRUE(
                agreesToRounding(single.state()[i].component.covarianceLower(), alone[std::size_t(i)].covarianceLower())
            ) << i;
        }
    };
    check(methods::iterated(methods::linearized(), {.tolerance = 1e-9, .maxIterations = 8}), 1);
    check(methods::iterated(methods::unscented(), {.tolerance = 1e-9, .maxIterations = 8}), 5);
    check(methods::iterated(methods::cubature(), {.tolerance = 1e-9, .maxIterations = 3}), 4);
}

namespace
{

// The drift of a reading: a constant item of affine() on the velocity, which the batched functions below never read.
Eigen::Matrix<double, 1, 2> const driftColumns{{0.3, -0.2}};

// The range from the origin plus the velocity's drift, batched with each point's Jacobian of the position, and the
// drift a constant item.
auto
driftingRangeModel()
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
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
        Emrys::batched(),
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise()),
        Emrys::affine(Emrys::on<Velocity>(driftColumns))
    );
}

// A sight along a fixed line plus the velocity's drift, batched with the one Jacobian of the position written once for
// every column, shared(path<Position>), and the drift a constant item.
auto
driftingSightModel()
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            auto const p = Emrys::block<Position>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = p(0, j) - 0.5 * p(1, j);
            }
            if (Emrys::wantsJacobian<Position>(y))
            {
                Emrys::jacobian<Position>(y) = Eigen::Matrix<double, 1, 2>{{1.0, -0.5}};
            }
        },
        Emrys::batched(),
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise()),
        Emrys::affine(Emrys::shared(Emrys::path<Position>), Emrys::on<Velocity>(driftColumns))
    );
}

// The range from the origin and a constant second row, batched and generic in its scalar, so that Linearized
// differentiates it: the constant row carries no derivatives.
auto
rangeAndConstantModel()
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            auto const p = Emrys::block<Position>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = Eigen::numext::sqrt(T(p.col(j).squaredNorm()));
                Emrys::values(y)(1, j) = T(1.0);
            }
        },
        Emrys::batched(),
        Emrys::reads(Emrys::path<Position>),
        Emrys::outputSpace(Linear<2>{}),
        Emrys::additiveNoise(
            GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Vector2d{0.25, 0.01}.asDiagonal()}
        )
    );
}

// The two models above written as one function of a point, which reads the velocity and declares it affine, as the
// constant item makes it in theirs, so that a sigma-point method factors it out of both alike.
template <bool Sight>
auto
wholeDriftModel()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = Emrys::zeros<T>(outSpace);
            auto const p = Emrys::block<Position>(inSpace, x);
            auto const v = Emrys::block<Velocity>(inSpace, x);
            T const seen = Sight ? T(p(0) - T(0.5) * p(1)) : T(Eigen::numext::sqrt(T(p.squaredNorm())));
            y(0) = seen + T(0.3) * v(0) - T(0.2) * v(1);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise()),
        Emrys::affine(Emrys::path<Velocity>)
    );
}

}  // namespace

// A batched model with a constant item of affine() updates a mixture's components in one call as the model written as
// one function does: by Linearized, with the Jacobian of the position written per column or once for every column, and
// the constant columns added at each column; by the unscented transform, which wants no Jacobian of either.
TEST(BatchedAcross, MixtureFilterUpdatesThroughABatchedModelWithConstantItems)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const check = [&](auto const & method, auto const & batchedModel, auto const & wholeModel, char const * name) {
        auto batchedFilter =
            Emrys::GaussianMixtureFilter{quadraticDragModel(Emrys::batched()), makeMixture(), methods::linearized()};
        auto wholeFilter =
            Emrys::GaussianMixtureFilter{quadraticDragModel(Emrys::batched()), makeMixture(), methods::linearized()};
        auto const updated = batchedFilter.update(observe(method, batchedModel, z));
        auto const expected = wholeFilter.update(observe(method, wholeModel, z));
        ASSERT_TRUE(updated.has_value()) << name;
        ASSERT_TRUE(expected.has_value()) << name;
        EXPECT_TRUE(agreesToRounding(updated->logLikelihood(), expected->logLikelihood())) << name;
        for (Eigen::Index i = 0; i < batchedFilter.state().size(); ++i)
        {
            auto const & component = batchedFilter.state()[i].component;
            auto const & reference = wholeFilter.state()[i].component;
            EXPECT_TRUE(agreesToRounding(component.mean(), reference.mean())) << name << ' ' << i;
            EXPECT_TRUE(agreesToRounding(component.covarianceLower(), reference.covarianceLower())) << name << ' ' << i;
        }
    };
    check(methods::linearized(), driftingRangeModel(), wholeDriftModel<false>(), "range, linearized");
    check(methods::linearized(), driftingSightModel(), wholeDriftModel<true>(), "sight, linearized");
    check(methods::unscented(), driftingRangeModel(), wholeDriftModel<false>(), "range, unscented");
}

// The iterated update of a mixture fails with the component it cannot linearize: a range at the origin has no
// Jacobian, so the round that evaluates that component records its failure, and the update reports it.
TEST(BatchedAcross, MixtureFilterIteratedUpdateFailsWithAComponentItCannotLinearize)
{
    auto mixture = makeMixture();
    auto atOrigin = Emrys::GaussianMixtureParams<State>{State{}};
    for (auto const & entry : mixture)
    {
        atOrigin.add(entry.logWeight, entry.component.mean(), entry.component.covarianceLower());
    }
    atOrigin.add(std::log(0.1), Vector4{0.0, 0.0, 1.0, 1.0}, mixture[0].component.covarianceLower());
    auto filter = Emrys::GaussianMixtureFilter{quadraticDragModel(Emrys::batched()), atOrigin, methods::linearized()};
    auto const method = methods::iterated(methods::linearized(), {.tolerance = 1e-9, .maxIterations = 8});
    EXPECT_FALSE(filter.update(observe(method, rangeModel(Emrys::batched()), Eigen::Matrix<double, 1, 1>{3.0})));
}

// A batched model that Linearized differentiates, with a row of its output that depends on nothing it reads, updates a
// mixture as the model without that row does: the row has no derivatives, so its Jacobian is zero, and read at its
// value it adds nothing.
TEST(BatchedAcross, MixtureFilterUpdatesThroughABatchedModelWithAConstantRow)
{
    auto withRow =
        Emrys::GaussianMixtureFilter{quadraticDragModel(Emrys::batched()), makeMixture(), methods::linearized()};
    auto without =
        Emrys::GaussianMixtureFilter{quadraticDragModel(Emrys::batched()), makeMixture(), methods::linearized()};
    ASSERT_TRUE(withRow.update(observe(methods::linearized(), rangeAndConstantModel(), Eigen::Vector2d{3.0, 1.0})));
    ASSERT_TRUE(
        without.update(observe(methods::linearized(), rangeModel(Emrys::batched()), Eigen::Matrix<double, 1, 1>{3.0}))
    );
    for (Eigen::Index i = 0; i < withRow.state().size(); ++i)
    {
        EXPECT_TRUE(agreesToRounding(withRow.state()[i].logWeight, without.state()[i].logWeight)) << i;
        EXPECT_TRUE(agreesToRounding(withRow.state()[i].component.mean(), without.state()[i].component.mean())) << i;
        EXPECT_TRUE(agreesToRounding(
            withRow.state()[i].component.covarianceLower(),
            without.state()[i].component.covarianceLower()
        )) << i;
    }
}
