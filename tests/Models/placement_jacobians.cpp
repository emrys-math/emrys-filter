// Models placed with the Jacobians their functions know or the coordinates they are affine in (roadmap step 17z;
// decisions.md [model-placement], [returned-jacobians], [affine-coordinates], [whole-state-models]), in
// Models/Placement.h and Models/ProcessModel.h: onEach() of a process model whose function returns its Jacobian and
// reads an input outside the repeated block, which is affine in both, under every method; on<Path>() of a measurement
// model with an output space, fixed and computed, which updates as the model written for the whole path does;
// blockwise() of measurement models with a batched part, with a likelihood of their own, and with Jacobians of their
// own. Expected values come from the closed forms of the affine maps and from the same models written
// without the feature under test.

#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Likelihood.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cmath>
#include <type_traits>

using Emrys::additiveNoise;
using Emrys::block;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::CountFrom;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::on;
using Emrys::onEach;
using Emrys::outputSpace;
using Emrys::path;
using Emrys::reads;
using Emrys::Repeated;
using Emrys::ScalarOf;
using Emrys::writes;

namespace methods = Emrys::methods;

namespace
{

struct Drift : Linear<2>
{};

struct DriftOffset : Linear<2>
{};

struct Drifts : Repeated<Drift, 4>
{
    using Repeated::Repeated;
};

using Field = Composite<DriftOffset, Drifts>;

constexpr double timeConstant = 4.0;
constexpr double stationaryVariance = 0.3;
constexpr double timeStep = 0.5;

[[nodiscard]] auto
driftAboutOffset()
{
    return Emrys::OrnsteinUhlenbeck<Drift, Emrys::RevertingTo<DriftOffset>>{
        Emrys::TimeConstant{timeConstant},
        Emrys::StationaryVariance{stationaryVariance}
    };
}

// A Gaussian over a field of three drifts, correlated between the offset and the first, and between neighbors.
[[nodiscard]] GaussianParams<Field>
makeField()
{
    Eigen::VectorXd mean(8);
    mean << 0.5, -1.0, 1.5, -0.4, -2.0, 3.0, 0.7, 0.2;
    Eigen::MatrixXd cov = Eigen::VectorXd::LinSpaced(8, 0.5, 1.2).asDiagonal();
    for (Eigen::Index i = 0; i + 1 < 8; ++i)
    {
        cov(i, i + 1) = cov(i + 1, i) = 0.1;
    }
    cov(0, 2) = cov(2, 0) = 0.2;
    return GaussianParams<Field>{Field{DriftOffset{}, Drifts{Drift{}, 3}}, mean, cov};
}

struct Pose : Linear<2>
{};

struct Landmark : Linear<2>
{};

struct Landmarks : Repeated<Landmark, 8>
{
    using Repeated::Repeated;
};

struct Scene : Composite<Pose, Landmarks>
{
    using Composite::Composite;
};

struct Spare : Linear<2>
{};

using World = Composite<Scene, Spare>;

struct Range : Linear<1>
{};

struct Ranges : Repeated<Range, 8>
{
    using Repeated::Repeated;
};

// The range from the pose to each landmark, one per repetition of the output space out.
constexpr auto rangesToLandmarks = [](auto const & inSpace, auto const & outSpace, auto const & x) {
    using T = ScalarOf<decltype(x)>;
    auto const landmarks = block<Landmarks>(inSpace, x);
    auto const pose = block<Pose>(inSpace, x);
    auto y = Emrys::zeros<T>(outSpace);
    for (Eigen::Index k = 0; k < outSpace.count(); ++k)
    {
        T const dx = T(landmarks(2 * k)) - T(pose(0));
        T const dy = T(landmarks(2 * k + 1)) - T(pose(1));
        y(k) = Eigen::numext::sqrt(T(dx * dx + dy * dy));
    }
    return y;
};

[[nodiscard]] GaussianParams<World>
makeWorld(Eigen::Index count)
{
    Eigen::Index const n = 2 + 2 * count + 2;
    Eigen::VectorXd mean(n);
    for (Eigen::Index i = 0; i < n; ++i)
    {
        mean(i) = 3.0 * std::sin(1.0 + double(i));
    }
    Eigen::MatrixXd cov = Eigen::MatrixXd::Identity(n, n);
    for (Eigen::Index i = 0; i + 1 < n; ++i)
    {
        cov(i, i + 1) = cov(i + 1, i) = 0.2;
    }
    return GaussianParams<World>{World{Scene{Pose{}, Landmarks{Landmark{}, count}}, Spare{}}, mean, cov};
}

[[nodiscard]] Eigen::MatrixXd
rangeNoise(Eigen::Index count)
{
    return 0.04 * Eigen::MatrixXd::Identity(count, count);
}

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Bearing : Linear<1>
{};

using Plane = Composite<Position, Velocity>;

std::atomic<int> batchedCalls{0};
std::atomic<int> batchedColumns{0};

[[nodiscard]] GaussianParams<Plane>
makePlane()
{
    Eigen::Matrix4d cov = Eigen::Vector4d{4.0, 3.0, 1.0, 0.5}.asDiagonal();
    cov(0, 1) = cov(1, 0) = 0.8;
    cov(0, 2) = cov(2, 0) = 0.3;
    return GaussianParams<Plane>{Plane{}, Eigen::Vector4d{3.0, 4.0, 0.5, -0.2}, cov};
}

[[nodiscard]] GaussianParams<Range>
noiseOfRange()
{
    return {Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.04}};
}

[[nodiscard]] GaussianParams<Bearing>
noiseOfBearing()
{
    return {Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.01}};
}

// The range to the origin and the bearing from it, each its own model of the position, differentiated.
auto
rangePart()
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return T{block<Position>(inSpace, x).norm()};
        },
        reads(path<Position>),
        writes(path<Range>),
        additiveNoise(noiseOfRange())
    );
}

auto
bearingPart()
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const p = block<Position>(inSpace, x);
            return T{Eigen::numext::atan2(p(1), p(0))};
        },
        reads(path<Position>),
        writes(path<Bearing>),
        additiveNoise(noiseOfBearing())
    );
}

// The same range, batched: a call of every column of the points a sigma-point method gives it.
auto
batchedRangePart()
{
    return measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = ScalarOf<decltype(x)>;
            ++batchedCalls;
            batchedColumns += int(x.cols());
            auto const p = block<Position>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = Eigen::numext::sqrt(T(p.col(j).squaredNorm()));
            }
        },
        Emrys::batched(),
        reads(path<Position>),
        writes(path<Range>),
        additiveNoise(noiseOfRange())
    );
}

// The range and the bearing, each writing its Jacobian over the position with its value.
auto
rangePartWithJacobian()
{
    return measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & output) {
            auto const p = block<Position>(inSpace, x);
            Emrys::value(output) = Eigen::Matrix<double, 1, 1>{p.norm()};
            if (Emrys::wantsJacobians(output))
            {
                Emrys::jacobian(output) = Eigen::Matrix<double, 1, 2>{p.transpose() / p.norm()};
            }
        },
        Emrys::writesJacobians(),
        reads(path<Position>),
        writes(path<Range>),
        additiveNoise(noiseOfRange())
    );
}

auto
bearingPartWithJacobian()
{
    return measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & output) {
            auto const p = block<Position>(inSpace, x);
            Emrys::value(output) = Eigen::Matrix<double, 1, 1>{std::atan2(p(1), p(0))};
            if (Emrys::wantsJacobians(output))
            {
                Emrys::jacobian(output) = Eigen::Matrix<double, 1, 2>{-p(1), p(0)} / p.squaredNorm();
            }
        },
        Emrys::writesJacobians(),
        reads(path<Position>),
        writes(path<Bearing>),
        additiveNoise(noiseOfBearing())
    );
}

// The range, with the log-likelihood of its observation of its own, a Gaussian of the given deviation, and no noise.
auto
rangePartWithLikelihood(double deviation)
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return T{block<Position>(inSpace, x).norm()};
        },
        reads(path<Position>),
        writes(path<Range>),
        Emrys::logLikelihood([deviation]<typename T>(auto const & inSpace, auto const & x, auto const & observed) {
            T const r = (T(observed(0)) - T(block<Position>(inSpace, x).norm())) / T(deviation);
            return T(-0.5) * r * r;
        })
    );
}

auto
bearingPartWithLikelihood(double deviation)
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const p = block<Position>(inSpace, x);
            return T{Eigen::numext::atan2(p(1), p(0))};
        },
        reads(path<Position>),
        writes(path<Bearing>),
        Emrys::logLikelihood([deviation]<typename T>(auto const & inSpace, auto const & x, auto const & observed) {
            auto const p = block<Position>(inSpace, x);
            T const r = (T(observed(0)) - Eigen::numext::atan2(T(p(1)), T(p(0)))) / T(deviation);
            return T(-0.5) * r * r;
        })
    );
}

template <typename A, typename B>
void
expectSameGaussian(A const & a, B const & b, double tolerance = 1e-12)
{
    EXPECT_LT((a.mean() - b.mean()).norm(), tolerance);
    EXPECT_LT((a.covarianceLower() - b.covarianceLower()).norm(), tolerance);
}

}  // namespace

// An Ornstein-Uhlenbeck model about a mean, placed on every drift of a field with the mean outside the repeated
// block, returns its Jacobian and is affine in the block and in the mean. Every method gives the moments of the
// affine map, phi x_i + (1 - phi) m on each drift with phi = exp(-dt / tau), plus its process noise
// sigma^2 (1 - phi^2) on each: the Jacobian assembled from each repetition's, the input outside the repetition read
// by each, and the declared coordinates factored out by the sigma-point methods.
TEST(PlacementJacobians, OnEachPlacesAReturnedJacobianAndAnInputOutsideTheRepeatedBlock)
{
    auto const prior = makeField();
    double const phi = std::exp(-timeStep / timeConstant);
    Eigen::MatrixXd f = Eigen::MatrixXd::Identity(8, 8);
    Eigen::MatrixXd q = Eigen::MatrixXd::Zero(8, 8);
    for (Eigen::Index i = 0; i < 3; ++i)
    {
        f.block<2, 2>(2 + 2 * i, 2 + 2 * i) = phi * Eigen::Matrix2d::Identity();
        f.block<2, 2>(2 + 2 * i, 0) = (1.0 - phi) * Eigen::Matrix2d::Identity();
        q.block<2, 2>(2 + 2 * i, 2 + 2 * i) = stationaryVariance * (1.0 - phi * phi) * Eigen::Matrix2d::Identity();
    }
    Eigen::VectorXd const mean = f * prior.mean();
    Eigen::MatrixXd const p = prior.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::MatrixXd const cov = f * p * f.transpose() + q;

    auto const field = blockwise(onEach<Drifts>(driftAboutOffset()), Emrys::Constant<DriftOffset>{});
    using Placed = std::remove_cvref_t<decltype(onEach<Drifts>(driftAboutOffset()))>;
    static_assert(std::is_same_v<
                  typename Placed::template NamedArgumentType<Emrys::internal::NamedArgumentKind::affine>,
                  Emrys::Affine<Drifts, DriftOffset>>);
    auto const check = [&](auto const & method) {
        auto const propagated = Emrys::propagate(method, prior, field, timeStep);
        EXPECT_LT((propagated.mean() - mean).norm(), 1e-12);
        Eigen::MatrixXd const actual = propagated.covarianceLower().template selfadjointView<Eigen::Lower>();
        EXPECT_LT((actual - cov).norm(), 1e-12);
    };
    check(methods::linearized());
    check(methods::unscented());
    check(methods::cubature());
}

// A measurement model with an output space, placed on the scene of a world with a spare block, updates as the model
// written for the whole paths does: with its output space a fixed one, and with it a function of the space of the
// block it is placed on, which the placement calls with that block's space (decisions.md [model-placement],
// [measurement-space-functions]).
TEST(PlacementJacobians, AMeasurementModelWithAnOutputSpaceIsPlacedOnABlock)
{
    constexpr Eigen::Index count = 3;
    auto const prior = makeWorld(count);
    Eigen::Vector3d const z{3.1, 2.2, 4.0};
    auto const noise = [] {
        return additiveNoise(
            GaussianParams<Linear<Eigen::Dynamic, 8>>{Eigen::VectorXd::Zero(count), rangeNoise(count)}
        );
    };
    auto const fixed = measurementModel(
        rangesToLandmarks,
        reads(path<Landmarks>, path<Pose>),
        outputSpace(Ranges{Range{}, count}),
        noise()
    );
    auto const computed = measurementModel(
        rangesToLandmarks,
        reads(path<Landmarks>, path<Pose>),
        outputSpace(CountFrom<Landmarks, Ranges>{}),
        noise()
    );
    auto const byHand = measurementModel(
        rangesToLandmarks,
        reads(path<Scene, Landmarks>, path<Scene, Pose>),
        outputSpace(Ranges{Range{}, count}),
        noise()
    );
    auto const check = [&](auto const & method) {
        auto const expected = Emrys::update(prior, observe(method, byHand, z));
        ASSERT_TRUE(expected);
        for (bool const isComputed : {false, true})
        {
            auto const placed = isComputed ? Emrys::update(prior, observe(method, on<Scene>(computed), z))
                                           : Emrys::update(prior, observe(method, on<Scene>(fixed), z));
            ASSERT_TRUE(placed) << isComputed;
            expectSameGaussian(placed->branches.front().posterior, expected->branches.front().posterior);
            EXPECT_NEAR(placed->logLikelihood(), expected->logLikelihood(), 1e-10);
        }
    };
    check(methods::linearized());
    check(methods::unscented());
}

// A part of a composition that is batched is called once over the columns a sigma-point method gives it, with the
// other parts called at each column, and the update is the composition of per-point parts': the range reads the
// position, two coordinates, so five points.
TEST(PlacementJacobians, ACompositionOfMeasurementModelsCallsItsBatchedPartOnce)
{
    auto const prior = makePlane();
    Eigen::Vector2d const z{5.1, 0.95};
    auto const byPoint = blockwise(rangePart(), bearingPart());
    auto const byBatch = blockwise(batchedRangePart(), bearingPart());
    static_assert(decltype(byBatch)::FunctionType::TakesBatches);
    static_assert(!decltype(byPoint)::FunctionType::TakesBatches);
    auto const check = [&](auto const & method) {
        auto const expected = Emrys::update(prior, observe(method, byPoint, z));
        batchedCalls = 0;
        batchedColumns = 0;
        auto const updated = Emrys::update(prior, observe(method, byBatch, z));
        ASSERT_TRUE(expected && updated);
        expectSameGaussian(updated->branches.front().posterior, expected->branches.front().posterior);
        EXPECT_NEAR(updated->logLikelihood(), expected->logLikelihood(), 1e-10);
    };
    check(methods::unscented());
    EXPECT_EQ(batchedCalls, 1);
    EXPECT_EQ(batchedColumns, 5);
    check(methods::cubature());
}

// A composition of measurement models whose functions write their Jacobians, the parts' placed in the whole's, updates
// as the composition of differentiated parts does, under Linearized and under a sigma-point method.
TEST(PlacementJacobians, ACompositionOfMeasurementModelsAssemblesTheJacobiansItsPartsWrite)
{
    auto const prior = makePlane();
    Eigen::Vector2d const z{5.1, 0.95};
    auto const byAutoDiff = blockwise(rangePart(), bearingPart());
    auto const byJacobian = blockwise(rangePartWithJacobian(), bearingPartWithJacobian());
    auto const check = [&](auto const & method) {
        auto const expected = Emrys::update(prior, observe(method, byAutoDiff, z));
        auto const updated = Emrys::update(prior, observe(method, byJacobian, z));
        ASSERT_TRUE(expected && updated);
        expectSameGaussian(updated->branches.front().posterior, expected->branches.front().posterior);
        EXPECT_NEAR(updated->logLikelihood(), expected->logLikelihood(), 1e-10);
    };
    check(methods::linearized());
    check(methods::iterated());
    check(methods::unscented());
}

// A composition of measurement models that each have a log-likelihood has the sum of theirs, each at its own input and
// its block of the observation, whether it weighs one point or a matrix of them, and has no noise, since no part has
// any.
TEST(PlacementJacobians, ACompositionOfMeasurementModelsSumsTheLikelihoodsOfItsParts)
{
    double const rangeDeviation = 0.3;
    double const bearingDeviation = 0.1;
    auto const radar = blockwise(rangePartWithLikelihood(rangeDeviation), bearingPartWithLikelihood(bearingDeviation));
    static_assert(!decltype(radar)::template has<Emrys::internal::NamedArgumentKind::additiveNoise>);
    Eigen::Vector2d const z{5.1, 0.95};
    auto const weigher = observe(radar, z);
    Eigen::Matrix<double, 4, 3> states;
    states << 3.0, 3.1, -1.0, 4.0, 3.9, 2.0, 0.5, 0.0, 1.0, -0.2, 0.0, 1.0;
    auto const likelihoods = Emrys::logLikelihoods<Plane>(weigher, states);
    ASSERT_EQ(likelihoods.size(), 3);
    for (Eigen::Index j = 0; j < 3; ++j)
    {
        double const range = std::hypot(states(0, j), states(1, j));
        double const bearing = std::atan2(states(1, j), states(0, j));
        double const rangeResidual = (z(0) - range) / rangeDeviation;
        double const bearingResidual = (z(1) - bearing) / bearingDeviation;
        double const expected = -0.5 * rangeResidual * rangeResidual - 0.5 * bearingResidual * bearingResidual;
        EXPECT_NEAR(likelihoods(j), expected, 1e-12) << j;
        EXPECT_NEAR(Emrys::logLikelihood<Plane>(weigher, Eigen::Vector4d{states.col(j)}), expected, 1e-12) << j;
    }
}
