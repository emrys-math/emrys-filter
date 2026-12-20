// Measurement ([templated-measurements], [method-per-measurement], [weighted-branches]): a partial measurement updates
// the full state, noise by reference matches noise by copy, the statistics on demand match those with the gain, noise
// through the function matches additive noise where it adds, a returned Jacobian matches automatic differentiation,
// range-bearing on a tagged subspace, mixture noise gives one branch per component and favors the outlier component
// for an outlier, a reusable update moves and copies into another allocator, and the point-wise log-likelihood.

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <Eigen/LU>

#include <gtest/gtest.h>

#include "Models/models_problem.h"

#include <cmath>
#include <functional>
#include <memory_resource>
#include <numbers>
#include <span>
#include <type_traits>

using Emrys::additiveNoise;
using Emrys::block;
using Emrys::Composite;
using Emrys::Constant;
using Emrys::GaussianMixtureParams;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::logLikelihood;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::outputSpace;
using Emrys::path;
using Emrys::RadiansPi;
using Emrys::reads;
using Emrys::ScalarOf;
using Emrys::Zero;

namespace methods = Emrys::methods;
using namespace EmrysTest::Models;

namespace
{

// The noise of a position fix that passes through the function, an input of the call.
struct FixNoise : Linear<2>
{};

}  // namespace

// A measurement reading only Position and Bias updates the whole state identically to a
// transform linearized over the whole state.
TEST(Measurement, PartialUpdateMatchesAFullStateUpdate)
{
    // Linearizing only the blocks read gives the same update as linearizing over the whole state.
    auto const x = makeState();
    auto const z = Eigen::Vector2d{11.2, -3.7};
    auto const partial = Emrys::update(x, makeFix(z, methods::linearized()));

    auto const fullMeasurement = []<typename T>(auto const & s) {
        return Eigen::Matrix<T, 2, 1>{s.template head<2>() + Eigen::Matrix<T, 2, 1>::Constant(s(6))};
    };
    auto const full = Emrys::condition(
        x,
        Emrys::transform(
            Emrys::methods::linearized(),
            fullMeasurement,
            Emrys::additiveNoise(makeNoise()),
            Emrys::withCross(x)
        ),
        z
    );
    ASSERT_TRUE(partial);
    ASSERT_TRUE(full);
    EXPECT_LT((partial->branches[0].posterior.mean() - full->posterior.mean()).norm(), 1e-12);
    EXPECT_LT((partial->branches[0].posterior.covarianceLower() - full->posterior.covarianceLower()).norm(), 1e-12);
    EXPECT_NEAR(partial->logLikelihood(), full->logLikelihood(), 1e-12);
}

// additiveNoise(std::cref(noise)) refers to the noise rather than copying it, and
// observe(method, std::cref(model), z) to the model, and each updates exactly as the copy does.
TEST(Measurement, NoiseByReferenceMatchesNoiseByCopy)
{
    using Emrys::internal::NamedArgumentKind;
    auto const x = makeState();
    auto const z = Eigen::Vector2d{11.2, -3.7};
    GaussianParams<Linear<2>> const noise = makeNoise();
    auto const byReference = observe(
        methods::linearized(),
        measurementModel(biasedPosition, reads(path<Position>, path<Bias>), additiveNoise(std::cref(noise))),
        z
    );
    auto const & referredNoise =
        byReference.model().template namedArgument<NamedArgumentKind::additiveNoise>().distribution();
    static_assert(std::is_same_v<decltype(referredNoise), GaussianParams<Linear<2>> const &>);
    EXPECT_EQ(&referredNoise, &noise);
    auto const referred = Emrys::update(x, byReference);
    auto const copied = Emrys::update(x, makeFix(z, methods::linearized()));
    ASSERT_TRUE(referred);
    ASSERT_TRUE(copied);
    EXPECT_EQ(referred->branches[0].posterior.mean(), copied->branches[0].posterior.mean());
    EXPECT_EQ(referred->branches[0].posterior.covarianceLower(), copied->branches[0].posterior.covarianceLower());
    EXPECT_EQ(referred->logLikelihood(), copied->logLikelihood());

    auto const model = makeFixModel();
    auto const byModelReference = observe(methods::linearized(), std::cref(model), z);
    EXPECT_EQ(&byModelReference.model(), &model);
    auto const modelReferred = Emrys::update(x, byModelReference);
    ASSERT_TRUE(modelReferred);
    EXPECT_EQ(modelReferred->branches[0].posterior.mean(), copied->branches[0].posterior.mean());
    EXPECT_EQ(modelReferred->logLikelihood(), copied->logLikelihood());
}

// An update computes its NIS and log-likelihood only when asked for [innovation-statistics]: computed later from the
// innovation they equal those an update that reads them computes with its gain, to rounding, and
// the innovation holds the residual and covariance that a hand Kalman step gives.
TEST(Measurement, StatisticsOnDemandMatchStatisticsWithTheGain)
{
    auto const x = makeState();
    auto const z = Eigen::Vector2d{11.2, -3.7};
    auto const later = Emrys::update(x, makeFix(z, methods::linearized()));
    auto const withGain = Emrys::internal::updateBranches<true>(x, makeFix(z, methods::linearized()));
    ASSERT_TRUE(later);
    ASSERT_TRUE(withGain);
    EXPECT_EQ(later->branches[0].posterior.mean(), withGain->branches[0].posterior.mean());
    EXPECT_NEAR(later->branches[0].nis(), withGain->branches[0].nis(), 1e-12);
    EXPECT_NEAR(later->logLikelihood(), withGain->logLikelihood(), 1e-12);

    KalmanStep const expected = kalman(x.mean(), x.covarianceLower(), z, R);
    Eigen::Matrix2d const s = H * x.covarianceLower() * H.transpose() + R;
    EXPECT_LT((later->branches[0].innovation.residual() - (z - H * x.mean())).norm(), 1e-12);
    EXPECT_LT((later->branches[0].innovation.covarianceLower() - s).norm(), 1e-12);
    EXPECT_NEAR(later->branches[0].nis(), expected.nis, 1e-10);
    EXPECT_NEAR(later->logLikelihood(), expected.logLikelihood, 1e-10);
}

// Noise the function reads as an input of the call, by its tag, gives the same update as
// additiveNoise() when the function adds it.
TEST(Measurement, InputNoiseMatchesAdditiveNoiseWhenItAdds)
{
    auto const x = makeState();
    auto const z = Eigen::Vector2d{11.2, -3.7};
    auto const throughModel = measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & state) {
            return Eigen::Matrix<T, 2, 1>{
                block<Position>(inSpace, state) + Eigen::Matrix<T, 2, 1>::Constant(block<Bias>(inSpace, state)(0))
                + block<FixNoise>(inSpace, state)
            };
        },
        reads(path<Position>, path<Bias>, path<FixNoise>)
    );
    auto const noise = GaussianParams<FixNoise>{Eigen::Vector2d::Zero(), R};
    auto const byInput = Emrys::update(x, observe(methods::unscented(), throughModel, z, noise));
    auto const byAddition = Emrys::update(x, makeFix(z, methods::unscented()));
    ASSERT_TRUE(byInput);
    ASSERT_TRUE(byAddition);
    EXPECT_LT((byInput->branches[0].posterior.mean() - byAddition->branches[0].posterior.mean()).norm(), 1e-10);
    EXPECT_LT(
        (byInput->branches[0].posterior.covarianceLower() - byAddition->branches[0].posterior.covarianceLower()).norm(),
        1e-10
    );
    EXPECT_NEAR(byInput->logLikelihood(), byAddition->logLikelihood(), 1e-10);
}

// A measurement function that returns its Jacobian with its value (writesJacobians(), [returned-jacobians]), one
// matrix over its input's differences, the two blocks read and then the noise it reads from the call, updates as
// the same function differentiated automatically does. The noise's scale depends on the position, so each block
// matters.
TEST(Measurement, AReturnedJacobianMatchesAutoDiff)
{
    auto const x = makeState();
    auto const z = Eigen::Vector2d{11.2, -3.7};
    // The function that returns its Jacobian calls this one, so it deduces its scalar.
    auto const measure = [](auto const & inSpace, auto const &, auto const & state) {
        using T = ScalarOf<decltype(state)>;
        auto const p = block<Position>(inSpace, state);
        return Eigen::Matrix<T, 2, 1>{
            p + Eigen::Matrix<T, 2, 1>::Constant(block<Bias>(inSpace, state)(0))
            + T(0.1) * p(0) * block<FixNoise>(inSpace, state)
        };
    };
    auto const returning =
        [&](auto const & inSpace, auto const & outSpace, Eigen::Matrix<double, 5, 1> const & state, auto & output) {
            Eigen::Vector2d const p = block<Position>(inSpace, state);
            Eigen::Vector2d const v = block<FixNoise>(inSpace, state);
            Eigen::Matrix<double, 2, 5> jacobian = Eigen::Matrix<double, 2, 5>::Zero();
            jacobian.leftCols<2>() = Eigen::Matrix2d::Identity();
            jacobian.col(0) += 0.1 * v;
            jacobian.col(2) = Eigen::Vector2d::Ones();
            jacobian.rightCols<2>() = 0.1 * p(0) * Eigen::Matrix2d::Identity();
            Emrys::value(output) = measure(inSpace, outSpace, state);
            if (Emrys::wantsJacobians(output))
            {
                Emrys::jacobian(output) = jacobian;
            }
        };
    auto const read = reads(path<Position>, path<Bias>, path<FixNoise>);
    auto const noise = GaussianParams<FixNoise>{Eigen::Vector2d::Zero(), R};
    auto const automatic = Emrys::update(x, observe(methods::linearized(), measurementModel(measure, read), z, noise));
    auto const supplied = Emrys::update(
        x,
        observe(
            methods::linearized(),
            measurementModel(returning, Emrys::writesJacobians(), read, outputSpace(Linear<2>{})),
            z,
            noise
        )
    );
    ASSERT_TRUE(automatic);
    ASSERT_TRUE(supplied);
    EXPECT_LT((supplied->branches[0].posterior.mean() - automatic->branches[0].posterior.mean()).norm(), 1e-12);
    EXPECT_LT(
        (supplied->branches[0].posterior.covarianceLower() - automatic->branches[0].posterior.covarianceLower()).norm(),
        1e-12
    );
    EXPECT_NEAR(supplied->logLikelihood(), automatic->logLikelihood(), 1e-12);
}

// A range-bearing measurement on a nested tag path with a periodic bearing matches the hand EKF
// with the bearing residual wrapped, for an observation just across the seam, and its likelihood
// at a point is the noise's density at that wrapped residual, though the noise is over Linear<2>
// ([sensors]).
TEST(Measurement, RangeBearingOnATaggedSubspace)
{
    // Range and bearing to the platform's position, through a nested tag path, with a periodic bearing.
    struct Platform : Composite<Position, Velocity>
    {};

    struct Range : Linear<1>
    {};

    struct Bearing : RadiansPi<1>
    {};

    using Nested = Composite<Platform, Bias>;
    using RangeBearing = Composite<Range, Bearing>;
    Eigen::Matrix<double, 5, 5> const p0 = makeCov().topLeftCorner<5, 5>();
    auto const x = GaussianParams<Nested>{Nested{}, Eigen::Matrix<double, 5, 1>{-3.0, -0.1, 1.0, 0.5, 0.2}, p0};

    auto const z = Eigen::Vector2d{3.1, pi - 0.02};  // just across the seam from the predicted bearing
    auto const r = Eigen::Matrix2d{{0.01, 0.0}, {0.0, 0.0004}};
    auto const rangeBearing = measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & state) {
            auto const p = block<Position>(inSpace, state);
            return Eigen::Matrix<T, 2, 1>{
                Eigen::numext::sqrt(T(p.squaredNorm())),
                Eigen::numext::atan2(T(p(1)), T(p(0)))
            };
        },
        reads(path<Platform, Position>),
        outputSpace(RangeBearing{}),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), r})
    );
    auto const updated = Emrys::update(x, observe(methods::linearized(), rangeBearing, z));
    ASSERT_TRUE(updated);

    // The EKF by hand, with the bearing residual wrapped.
    Eigen::Vector2d const p = x.mean().head<2>();
    double const r2 = p.squaredNorm();
    Eigen::Matrix<double, 2, 5> h = Eigen::Matrix<double, 2, 5>::Zero();
    h.leftCols<2>() << p(0) / std::sqrt(r2), p(1) / std::sqrt(r2), -p(1) / r2, p(0) / r2;
    auto innovation = Eigen::Vector2d{z(0) - std::sqrt(r2), z(1) - std::atan2(p(1), p(0))};
    innovation(1) = std::remainder(innovation(1), 2 * pi);
    Eigen::Matrix2d const s = h * p0 * h.transpose() + r;
    Eigen::Matrix<double, 5, 2> const k = p0 * h.transpose() * s.inverse();
    ASSERT_LT(std::abs(innovation(1)), 0.1);
    EXPECT_LT((updated->branches[0].posterior.mean() - (x.mean() + k * innovation)).norm(), 1e-10);
    EXPECT_LT((updated->branches[0].posterior.covarianceLower() - (p0 - k * h * p0)).norm(), 1e-10);
    EXPECT_NEAR(updated->branches[0].nis(), innovation.dot(s.inverse() * innovation), 1e-10);

    double const atMean = logLikelihood(observe(rangeBearing, z), Nested{}, x.mean());
    double const expected =
        -0.5 * (2 * std::log(2 * pi) + std::log(r.determinant()) + innovation.dot(r.inverse() * innovation));
    EXPECT_NEAR(atMean, expected, 1e-10);
}

// Mixture noise [additive-noise], [weighted-branches] gives one branch per component from a single transform (the
// function is called once per sigma point), each with the Kalman posterior for its component and the posterior
// log-weight prior times likelihood over the evidence.
TEST(Measurement, MixtureNoiseGivesOneBranchPerComponent)
{
    // A narrow inlier and a wide outlier with an offset; one transform serves both.
    auto const x = makeState();
    auto const z = Eigen::Vector2d{11.2, -3.7};
    auto const offset = Eigen::Vector2d{1.5, -0.5};
    auto noise = GaussianMixtureParams<Linear<2>>{2};
    noise.add(std::log(0.9), Eigen::Vector2d::Zero(), R);
    noise.add(std::log(0.1), offset, 25 * R);

    int calls = 0;
    auto const counted = [&calls](auto const & inSpace, auto const & outSpace, auto const & state) {
        ++calls;
        return biasedPosition(inSpace, outSpace, state);
    };
    auto const updated = Emrys::update(
        x,
        observe(
            methods::unscented(),
            measurementModel(counted, reads(path<Position>, path<Bias>), additiveNoise(noise)),
            z
        )
    );
    ASSERT_TRUE(updated);
    EXPECT_EQ(calls, 2 * 3 + 1);  // sigma points over the three coordinates read, once
    ASSERT_EQ(updated->branches.size(), 2u);

    KalmanStep const inlier = kalman(x.mean(), x.covarianceLower(), z, R);
    KalmanStep const outlier = kalman(x.mean(), x.covarianceLower(), z, 25 * R, offset);
    double const evidence = std::log(0.9 * std::exp(inlier.logLikelihood) + 0.1 * std::exp(outlier.logLikelihood));
    EXPECT_NEAR(updated->logLikelihood(), evidence, 1e-10);
    auto const expected = std::array<KalmanStep, 2>{inlier, outlier};
    auto const priorWeights = std::array<double, 2>{0.9, 0.1};
    for (std::size_t k = 0; k < 2; ++k)
    {
        auto const & branch = updated->branches[k];
        EXPECT_EQ(branch.component, Eigen::Index(k));
        EXPECT_EQ(branch.mode, 0);
        EXPECT_LT((branch.posterior.mean() - expected[k].mean).norm(), 1e-10);
        EXPECT_LT((branch.posterior.covarianceLower() - expected[k].cov).norm(), 1e-10);
        EXPECT_NEAR(branch.logLikelihood(), expected[k].logLikelihood, 1e-10);
        EXPECT_NEAR(branch.nis(), expected[k].nis, 1e-10);
        EXPECT_NEAR(branch.logWeight, std::log(priorWeights[k]) + expected[k].logLikelihood - evidence, 1e-10);
    }
}

// Branch weights sum to one; an observation near the predicted measurement favors the inlier component and one
// far away the outlier component.
TEST(Measurement, AnOutlierFavorsTheOutlierComponent)
{
    auto const x = makeState();
    auto noise = GaussianMixtureParams<Linear<2>>{2};
    noise.add(std::log(0.95), Eigen::Vector2d::Zero(), R);
    noise.add(std::log(0.05), Eigen::Vector2d::Zero(), 400 * R);
    Eigen::Vector2d const expected = H * x.mean();
    auto const fix = measurementModel(
        [](auto const & inSpace, auto const &, Eigen::Vector3d const & state, auto & output) {
            Eigen::Matrix<double, 2, 3> jacobian;
            jacobian << Eigen::Matrix2d::Identity(), Eigen::Vector2d::Ones();
            Emrys::value(output) = Eigen::Vector2d{
                block<Position>(inSpace, state) + Eigen::Vector2d::Constant(block<Bias>(inSpace, state)(0))
            };
            if (Emrys::wantsJacobians(output))
            {
                Emrys::jacobian(output) = jacobian;
            }
        },
        Emrys::writesJacobians(),
        reads(path<Position>, path<Bias>),
        additiveNoise(noise)
    );
    auto const weights = [&](Eigen::Vector2d const & z) {
        auto const updated = Emrys::update(x, observe(methods::linearized(), std::cref(fix), z)).value();
        return Eigen::Vector2d{std::exp(updated.branches[0].logWeight), std::exp(updated.branches[1].logWeight)};
    };
    Eigen::Vector2d const near = weights(expected + Eigen::Vector2d{0.3, -0.2});
    Eigen::Vector2d const far = weights(expected + Eigen::Vector2d{40.0, 30.0});
    EXPECT_NEAR(near.sum(), 1.0, 1e-12);
    EXPECT_GT(near(0), 0.9);
    EXPECT_GT(far(1), 0.999);

    // With noise of one component the update's one branch is held in place, so the update has no
    // allocator but the default.
    auto const single = makeFixModel();
    auto const updated = Emrys::update(x, observe(methods::linearized(), std::cref(single), expected));
    ASSERT_TRUE(updated);
    EXPECT_EQ(updated->get_allocator(), Emrys::DefaultAllocator{});
}

// A result reused across updates moves like the update it is, keeping the allocator it was made
// with when the allocators are equal.
TEST(Measurement, AReusableUpdateMoves)
{
    using Result = Emrys::ReusableFilterUpdate<State, Linear<2>>;
    auto result = Result{};
    result.accepted = true;
    auto moved = Result{};
    moved = std::move(result);
    EXPECT_TRUE(moved.accepted);
    EXPECT_TRUE(moved.branches.empty());
}

// A result reused across updates copies into storage from another allocator with its fields.
TEST(Measurement, AReusableUpdateCopiesIntoAnotherAllocator)
{
    using Pmr = std::pmr::polymorphic_allocator<>;
    using Result = Emrys::ReusableFilterUpdate<State, Linear<2>, double, Pmr>;
    auto first = std::pmr::monotonic_buffer_resource{};
    auto second = std::pmr::monotonic_buffer_resource{};
    auto result = Result{Pmr{&first}};
    result.accepted = true;
    Emrys::internal::MixtureEvidenceAccess::setMixtureLogLikelihood(result, -1.5);
    auto const copy = Result{result, Pmr{&second}};
    EXPECT_EQ(result.get_allocator(), Pmr{&first});
    EXPECT_EQ(copy.get_allocator(), Pmr{&second});
    EXPECT_TRUE(copy.accepted);
    EXPECT_EQ(copy.logLikelihood(), -1.5);
}

// Under Iterated each noise component's branch is its own iterated update, and a component whose
// innovation covariance can't be factorized fails the whole update.
TEST(Measurement, IteratedMixtureNoiseFailsWithAComponent)
{
    auto const x = makeState();
    auto noise = GaussianMixtureParams<Linear<2>>{2};
    noise.add(std::log(0.9), Eigen::Vector2d::Zero(), R);
    noise.add(std::log(0.1), Eigen::Vector2d::Zero(), -1000 * R);
    auto const fix = measurementModel(biasedPosition, reads(path<Position>, path<Bias>), additiveNoise(noise));
    EXPECT_EQ(
        Emrys::update(x, observe(methods::iterated(methods::linearized()), std::cref(fix), Eigen::Vector2d{1.0, 2.0}))
            .error(),
        Emrys::GaussianError::NotPositiveDefinite
    );
}

namespace
{

// The range to the origin plus the bias, h(p, b) = |p| + b.
auto const biasedRange = []<typename T>(auto const & inSpace, auto const &, auto const & x) {
    return Eigen::Matrix<T, 1, 1>{
        Eigen::numext::sqrt(T(block<Position>(inSpace, x).squaredNorm())) + block<Bias>(inSpace, x)(0)
    };
};

GaussianParams<Linear<1>>
rangeNoise()
{
    return {Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{0.25}};
}

}  // namespace

// logLikelihood(measurement, space, point) is the additive noise's density at the residual, or the
// model's own logLikelihood(g) when it has one, whatever else the call was given, and a model with
// its own likelihood updates like any other.
TEST(Measurement, LogLikelihoodAtAStatePoint)
{
    auto const point = Vector7{3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.5};
    auto const z = Eigen::Vector2d{3.5, 4.0};

    // From the additive noise's density at the residual.
    auto const fix = makeFix(z, methods::linearized());
    Eigen::Vector2d const residual = z - H * point;
    double const gaussian =
        -0.5 * (2 * std::log(2 * pi) + std::log(R.determinant()) + residual.dot(R.inverse() * residual));
    EXPECT_NEAR(logLikelihood(fix, State{}, point), gaussian, 1e-12);

    // The model's own, when it has one: Laplace noise with the Gaussian's scale, for filters that weight
    // state points.
    auto const laplace = measurementModel(
        biasedRange,
        reads(path<Position>, path<Bias>),
        additiveNoise(rangeNoise()),
        logLikelihood([](auto const & inSpace, auto const & x, auto const & observed) {
            return -std::log(2 * 0.5)
                 - std::abs(observed(0) - block<Position>(inSpace, x).norm() - block<Bias>(inSpace, x)(0)) / 0.5;
        })
    );
    auto const range = observe(methods::linearized(), laplace, Eigen::Matrix<double, 1, 1>{6.0});
    EXPECT_NEAR(logLikelihood(range, State{}, point), -std::log(1.0) - 0.5 / 0.5, 1e-12);
    auto const joseph =
        observe(methods::linearized(), laplace, Eigen::Matrix<double, 1, 1>{6.0}, Emrys::updates::joseph());
    EXPECT_NEAR(logLikelihood(joseph, State{}, point), -std::log(1.0) - 0.5 / 0.5, 1e-12);

    // A model with its own likelihood updates like any other, by its additive noise.
    auto const updated = Emrys::update(makeState(), range);
    ASSERT_TRUE(updated);
    EXPECT_EQ(updated->branches.size(), 1u);
    EXPECT_TRUE(std::isfinite(updated->logLikelihood()));
}

// logLikelihoods() of a measurement whose observation holds its model by value, a temporary at the
// call, evaluates the noise it holds. The expected values are the 1-D Gaussian density with variance
// 0.25 at each residual.
TEST(Measurement, LogLikelihoodsOfAModelHeldByTheObservation)
{
    auto points = Eigen::Matrix<double, 7, 2>{};
    points.col(0) << 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.5;
    points.col(1) << 6.0, 8.0, 0.0, 0.0, 0.0, 0.0, -1.0;
    Eigen::ArrayXd const result = Emrys::logLikelihoods(
        observe(
            measurementModel(biasedRange, reads(path<Position>, path<Bias>), additiveNoise(rangeNoise())),
            Eigen::Matrix<double, 1, 1>{6.0}
        ),
        State{},
        points
    );
    ASSERT_EQ(result.size(), 2);
    for (Eigen::Index j = 0; j < 2; ++j)
    {
        double const residual = 6.0 - points.col(j).head<2>().norm() - points(6, j);
        double const expected = -0.5 * (std::log(2 * pi) + std::log(0.25) + residual * residual / 0.25);
        EXPECT_NEAR(result(j), expected, 1e-12) << j;
    }
}
