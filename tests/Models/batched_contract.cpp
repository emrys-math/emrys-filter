// The contract of a batched function (#66; [batched-functions]): column j of what it writes depends only on
// column j of what it is given, and a call holds at least one column and at most the number batched(n) allows,
// with nothing else promised. A batched process model and a batched measurement model that assume nothing else, at
// batched(3), give every filter that calls a batched function the results of their per-point forms, and no call
// holds more than three columns: the Kalman filter under Linearized, Unscented, and Cubature, its square-root,
// information, and square-root information forms, a Gaussian mixture filter, the particle filter, and the
// Rao-Blackwellized particle filter with a shared covariance and with one per particle.

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <random>
#include <type_traits>

using Emrys::Composite;
using Emrys::GaussianMixtureParams;
using Emrys::GaussianParams;
using Emrys::Linear;
namespace methods = Emrys::methods;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Range : Linear<1>
{};

struct Steady
{};

struct Drifting
{};

// Two modes of one dynamics, so that a switching model of batched modes can be matched against a per-point one.
struct Mode : Emrys::Named<Steady, Drifting>
{};

using State = Composite<Position, Velocity>;
using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

// The most columns a batched function below may be given in one call.
constexpr Eigen::Index columnBound = 3;

// The fewest and the most columns any call of the batched functions below was given.
std::atomic<Eigen::Index> fewestColumns{0};
std::atomic<Eigen::Index> mostColumns{0};

void
resetColumns()
{
    fewestColumns = std::numeric_limits<Eigen::Index>::max();
    mostColumns = 0;
}

void
countColumns(Eigen::Index columns)
{
    Eigen::Index fewest = fewestColumns;
    while (columns < fewest && !fewestColumns.compare_exchange_weak(fewest, columns))
    {}
    Eigen::Index most = mostColumns;
    while (columns > most && !mostColumns.compare_exchange_weak(most, columns))
    {}
}

// Expects every call since resetColumns() to have held between one column and columnBound.
void
expectWithinTheBound()
{
    EXPECT_GE(fewestColumns, 1);
    EXPECT_LE(mostColumns, columnBound);
    EXPECT_GT(mostColumns, 0) << "no batched function was called";
}

GaussianParams<Linear<1>>
rangeNoise()
{
    return {Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.25}};
}

// A range from the origin to the position, per point.
auto
rangeModel()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = Emrys::zeros<T>(outSpace);
            y(0) = Eigen::numext::sqrt(T(Emrys::block<Position>(inSpace, x).squaredNorm()));
            return y;
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// The same range batched at columnBound, assuming of its columns only that each stands alone.
auto
batchedRangeModel()
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            countColumns(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = Eigen::numext::sqrt(T(p.col(j).squaredNorm()));
            }
        },
        Emrys::batched(columnBound),
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// The rate of the range from the origin, the velocity along the position, per point.
auto
rangeRateModel()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = Emrys::zeros<T>(outSpace);
            auto const p = Emrys::block<Position>(inSpace, x);
            y(0) = p.dot(Emrys::block<Velocity>(inSpace, x)) / Eigen::numext::sqrt(T(p.squaredNorm()));
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// The same rate batched at columnBound, assuming of its columns only that each stands alone.
auto
batchedRangeRateModel()
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            countColumns(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            auto const v = Emrys::block<Velocity>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = p.col(j).dot(v.col(j)) / Eigen::numext::sqrt(T(p.col(j).squaredNorm()));
            }
        },
        Emrys::batched(columnBound),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// A velocity turning at a rate proportional to the speed, per point, so that the step is not linear, with any
// further named arguments, such as affine().
template <typename... Extra>
auto
turnModel(Extra... extra)
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            auto const v = Emrys::block<Velocity>(inSpace, x);
            T const angle = T(0.1 * dt) * Eigen::numext::sqrt(T(v.squaredNorm()));
            T const c = Eigen::numext::cos(angle);
            T const s = Eigen::numext::sin(angle);
            Emrys::block<Position>(outSpace, y) = Emrys::block<Position>(inSpace, x) + T(dt) * v;
            Emrys::block<Velocity>(outSpace, y)(0) = c * v(0) - s * v(1);
            Emrys::block<Velocity>(outSpace, y)(1) = s * v(0) + c * v(1);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05)),
        extra...
    );
}

// The same step batched at columnBound, assuming of its columns only that each stands alone.
template <typename... Extra>
auto
batchedTurnModel(Extra... extra)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            countColumns(x.cols());
            auto const v = Emrys::block<Velocity>(inSpace, x);
            auto values = Emrys::values(y);
            Emrys::block<Position>(outSpace, values) = Emrys::block<Position>(inSpace, x) + T(dt) * v;
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                T const angle = T(0.1 * dt) * Eigen::numext::sqrt(T(v.col(j).squaredNorm()));
                T const c = Eigen::numext::cos(angle);
                T const s = Eigen::numext::sin(angle);
                Emrys::block<Velocity>(outSpace, values)(0, j) = c * v(0, j) - s * v(1, j);
                Emrys::block<Velocity>(outSpace, values)(1, j) = s * v(0, j) + c * v(1, j);
            }
        },
        Emrys::batched(columnBound),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05)),
        extra...
    );
}

Matrix4
initialCovariance()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 4.0, 4.0, 1.0, 1.0;
    cov(0, 2) = cov(2, 0) = 1.2;
    cov(1, 3) = cov(3, 1) = -0.8;
    return cov;
}

GaussianParams<State>
makeInitial(Vector4 const & mean = Vector4{3.0, 1.0, 1.0, 0.5})
{
    return {State{}, mean, initialCovariance()};
}

GaussianMixtureParams<State>
makeMixture()
{
    auto mixture = GaussianMixtureParams<State>{State{}};
    mixture.add(std::log(0.2), Vector4{3.0, 1.0, 1.0, 0.5}, initialCovariance());
    mixture.add(std::log(0.3), Vector4{-2.0, 4.0, 0.0, 1.0}, initialCovariance());
    mixture.add(std::log(0.5), Vector4{1.0, -3.0, -1.0, 0.0}, initialCovariance());
    return mixture;
}

auto const rangeReading = Eigen::Matrix<double, 1, 1>{3.5};
constexpr double timeStep = 0.5;

// Propagates a filter over the time step, expecting it to succeed where its propagation can fail.
template <typename Filter>
void
propagateOnce(Filter & filter)
{
    if constexpr (std::is_void_v<decltype(filter.propagate(timeStep))>)
    {
        filter.propagate(timeStep);
    }
    else
    {
        ASSERT_TRUE(filter.propagate(timeStep));
    }
}

// Two steps of a filter made by make() from a model and a method, with the batched models and with the per-point
// ones, checked by expectSame(batched, perPoint), and every call of the batched functions within columnBound.
template <typename Make, typename Method, typename Expect>
void
expectTheContractHolds(Make const & make, Method const & method, Expect const & expectSame)
{
    auto perPoint = make(turnModel(), method);
    auto batched = make(batchedTurnModel(), method);
    resetColumns();
    for (int k = 0; k < 2; ++k)
    {
        propagateOnce(perPoint);
        propagateOnce(batched);
        ASSERT_TRUE(perPoint.update(observe(method, rangeModel(), rangeReading)));
        ASSERT_TRUE(batched.update(observe(method, batchedRangeModel(), rangeReading)));
    }
    expectWithinTheBound();
    expectSame(batched, perPoint);
}

// Expects two filters' Gaussians to agree to rounding.
auto const sameGaussian = [](auto const & batched, auto const & perPoint) {
    EXPECT_LT((batched.state().mean() - perPoint.state().mean()).norm(), 1e-12);
    EXPECT_LT((batched.state().covarianceLower() - perPoint.state().covarianceLower()).norm(), 1e-12);
};

}  // namespace

// The Kalman filter under Linearized, which calls the function at a batch of one column, and under the
// sigma-point methods, whose points outnumber columnBound: 2 * 4 + 1 for Unscented and 2 * 4 for Cubature in the
// propagation, so each transform is split into calls of at most three.
TEST(BatchedContract, KalmanFilter)
{
    auto const make = [](auto model, auto const & method) {
        return Emrys::KalmanFilter{model, makeInitial(), method};
    };
    expectTheContractHolds(make, methods::linearized(), sameGaussian);
    expectTheContractHolds(make, methods::unscented(), sameGaussian);
    expectTheContractHolds(make, methods::cubature(), sameGaussian);
}

// The square-root, information, and square-root information forms under Unscented.
TEST(BatchedContract, OtherGaussianForms)
{
    // The information forms' mean is solved for, and comes in a std::expected.
    auto const meanOf = [](auto const & filter) {
        auto const mean = filter.state().mean();
        if constexpr (requires { mean.error(); })
        {
            return mean.value();
        }
        else
        {
            return mean;
        }
    };
    auto const sameMean = [&](auto const & batched, auto const & perPoint) {
        EXPECT_LT((meanOf(batched) - meanOf(perPoint)).norm(), 1e-10);
    };
    expectTheContractHolds(
        [](auto model, auto const & method) {
            return Emrys::SqrtKalmanFilter{model, Emrys::toSqrt(makeInitial()).value(), method};
        },
        methods::unscented(),
        sameMean
    );
    expectTheContractHolds(
        [](auto model, auto const & method) {
            return Emrys::InfoFilter{model, Emrys::toInfo(makeInitial()).value(), method};
        },
        methods::unscented(),
        sameMean
    );
    expectTheContractHolds(
        [](auto model, auto const & method) {
            return Emrys::SqrtInfoFilter{model, Emrys::toSqrtInfo(makeInitial()).value(), method};
        },
        methods::unscented(),
        sameMean
    );
}

// A Gaussian mixture filter of three components under Unscented and Linearized.
TEST(BatchedContract, GaussianMixtureFilter)
{
    auto const make = [](auto model, auto const & method) {
        return Emrys::GaussianMixtureFilter{model, makeMixture(), method};
    };
    auto const sameComponents = [](auto const & batched, auto const & perPoint) {
        ASSERT_EQ(batched.state().size(), perPoint.state().size());
        auto other = perPoint.state().begin();
        for (auto const & entry : batched.state())
        {
            EXPECT_NEAR(entry.logWeight, other->logWeight, 1e-12);
            EXPECT_LT((entry.component.mean() - other->component.mean()).norm(), 1e-12);
            EXPECT_LT((entry.component.covarianceLower() - other->component.covarianceLower()).norm(), 1e-12);
            ++other;
        }
    };
    expectTheContractHolds(make, methods::unscented(), sameComponents);
    expectTheContractHolds(make, methods::linearized(), sameComponents);
}

// The particle filter, whose batches of particles are at most columnBound, from the same generator.
TEST(BatchedContract, ParticleFilter)
{
    auto const particles = [] {
        auto rng = std::mt19937_64{5};
        auto const initial = makeInitial();
        return Emrys::ParticleSet<State>{State{}, Emrys::drawSamples(initial.toDensity().value(), 20, rng)};
    };
    auto perPoint = Emrys::ParticleFilter{turnModel(), particles()};
    auto batched = Emrys::ParticleFilter{batchedTurnModel(), particles()};
    auto first = std::mt19937_64{7};
    auto second = std::mt19937_64{7};
    resetColumns();
    perPoint.propagate(timeStep, first);
    batched.propagate(timeStep, second);
    ASSERT_TRUE(perPoint.update(observe(rangeModel(), rangeReading)));
    ASSERT_TRUE(batched.update(observe(batchedRangeModel(), rangeReading)));
    expectWithinTheBound();
    EXPECT_LT((batched.state().states() - perPoint.state().states()).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((batched.state().logWeights() - perPoint.state().logWeights()).abs().maxCoeff(), 1e-12);
}

// The Rao-Blackwellized particle filter over the position, with the velocity's Gaussian shared by the particles and
// with one per particle, from the same generator.
TEST(BatchedContract, RbParticleFilter)
{
    auto const check = []<typename Covariance>() {
        auto const make = [](auto model) {
            auto rng = std::mt19937_64{5};
            return Emrys::RbParticleFilter{
                model,
                Emrys::drawParticleGaussian<Position, Covariance>(makeInitial(), 10, rng)
            };
        };
        auto perPoint = make(turnModel());
        auto batched = make(batchedTurnModel());
        auto first = std::mt19937_64{7};
        auto second = std::mt19937_64{7};
        resetColumns();
        for (int k = 0; k < 2; ++k)
        {
            perPoint.propagate(timeStep, first);
            batched.propagate(timeStep, second);
            ASSERT_TRUE(perPoint.update(observe(methods::unscented(), rangeModel(), rangeReading)));
            ASSERT_TRUE(batched.update(observe(methods::unscented(), batchedRangeModel(), rangeReading)));
        }
        expectWithinTheBound();
        auto const & expected = perPoint.state();
        auto const & actual = batched.state();
        EXPECT_LT((actual.particles().states() - expected.particles().states()).cwiseAbs().maxCoeff(), 1e-10);
        for (Eigen::Index i = 0; i < actual.size(); ++i)
        {
            EXPECT_LT((actual.conditional(i).mean() - expected.conditional(i).mean()).norm(), 1e-10) << i;
        }
    };
    check.template operator()<Emrys::SharedCovariance>();
    check.template operator()<Emrys::PerPointCovariance>();
}

// The factored transform, which spreads its points over the velocity alone and carries the position, in which the
// step is affine, exactly, in calls of at most three with the Jacobian in the position by autodiff.
TEST(BatchedContract, FactoredTransform)
{
    auto const affine = Emrys::affine(Emrys::path<Position>);
    auto perPoint = Emrys::KalmanFilter{turnModel(affine), makeInitial(), methods::unscented()};
    auto batched = Emrys::KalmanFilter{batchedTurnModel(affine), makeInitial(), methods::unscented()};
    resetColumns();
    for (int k = 0; k < 2; ++k)
    {
        propagateOnce(perPoint);
        propagateOnce(batched);
    }
    expectWithinTheBound();
    sameGaussian(batched, perPoint);
}

// The iterated updates, over Linearized at a batch of one column and over Cubature, the iterated posterior
// linearization filter, whose four points outnumber columnBound.
TEST(BatchedContract, IteratedUpdates)
{
    auto const check = [](auto const & method) {
        auto perPoint = Emrys::KalmanFilter{turnModel(), makeInitial(), methods::unscented()};
        auto batched = Emrys::KalmanFilter{batchedTurnModel(), makeInitial(), methods::unscented()};
        resetColumns();
        ASSERT_TRUE(perPoint.update(observe(method, rangeModel(), rangeReading)));
        ASSERT_TRUE(batched.update(observe(method, batchedRangeModel(), rangeReading)));
        expectWithinTheBound();
        sameGaussian(batched, perPoint);
    };
    check(methods::iterated());
    check(methods::iterated(methods::cubature()));
}

// An IMM filter of two modes of batched models, each mode's transform in calls of at most three.
TEST(BatchedContract, ImmFilter)
{
    auto const chain = Emrys::ContinuousTimeMarkovChain<Mode>::persistent(0.2);
    auto const initial = Emrys::HybridGaussianParams<State, Mode>{
        Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Vector2d{0.6, 0.4}),
        makeInitial()
    };
    auto perPoint = Emrys::ImmFilter{
        chain,
        Emrys::byMode<Mode>(Emrys::when<Steady>(turnModel()), Emrys::when<Drifting>(turnModel())),
        initial,
        methods::unscented()
    };
    auto batched = Emrys::ImmFilter{
        chain,
        Emrys::byMode<Mode>(Emrys::when<Steady>(batchedTurnModel()), Emrys::when<Drifting>(batchedTurnModel())),
        initial,
        methods::unscented()
    };
    resetColumns();
    for (int k = 0; k < 2; ++k)
    {
        propagateOnce(perPoint);
        propagateOnce(batched);
        ASSERT_TRUE(perPoint.update(observe(methods::unscented(), rangeModel(), rangeReading)));
        ASSERT_TRUE(batched.update(observe(methods::unscented(), batchedRangeModel(), rangeReading)));
    }
    expectWithinTheBound();
    auto const expected = perPoint.state().toDensity()->collapsed();
    auto const actual = batched.state().toDensity()->collapsed();
    EXPECT_LT((actual.mean() - expected.mean()).norm(), 1e-12);
    EXPECT_LT((actual.covarianceLower() - expected.covarianceLower()).norm(), 1e-12);
}

// A Rao-Blackwellized point-mass filter over 25 cells of the position, none at the origin, with the velocity's Gaussian
// per cell, updated by the range rate, which reads both, in calls of at most three: each cell's unscented transform
// over the velocity has five points.
TEST(BatchedContract, RbPointMassFilter)
{
    auto const grid = Emrys::regularGrid<State, Position>(Eigen::Vector2d{-3, -3}, Eigen::Vector2d{2, 2}, {5, 5});
    auto const rest =
        GaussianParams<Velocity>{Velocity{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}};
    auto const rate = Eigen::Matrix<double, 1, 1>{0.4};
    auto perPoint = Emrys::RbPointMassFilter{Emrys::RandomWalk<Velocity>{0.1}, grid, rest, Emrys::PerPointCovariance{}};
    auto batched = Emrys::RbPointMassFilter{Emrys::RandomWalk<Velocity>{0.1}, grid, rest, Emrys::PerPointCovariance{}};
    resetColumns();
    ASSERT_TRUE(perPoint.update(observe(methods::unscented(), rangeRateModel(), rate)));
    ASSERT_TRUE(batched.update(observe(methods::unscented(), batchedRangeRateModel(), rate)));
    expectWithinTheBound();
    EXPECT_LT((batched.state().logWeights() - perPoint.state().logWeights()).abs().maxCoeff(), 1e-10);
    for (Eigen::Index i = 0; i < grid.size(); ++i)
    {
        EXPECT_LT((batched.state().conditional(i).mean() - perPoint.state().conditional(i).mean()).norm(), 1e-10) << i;
    }
}
