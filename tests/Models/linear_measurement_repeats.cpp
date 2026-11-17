// Linear measurement models of Columns repeated with the block they read ([linear-sensors], [placed-repetitions]):
// each repetition reads its block, columns on one repetition read it, noise is placed on the selected repetitions,
// they repeat as the function does, into a periodic space, and an affine map without a function repeats as the
// columns do.

#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Simulation.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>

#include <Eigen/LU>

#include <gtest/gtest.h>

#include "Models/linear_measurement_problem.h"

#include <array>
#include <cmath>
#include <numbers>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::additiveNoise;
using Emrys::affine;
using Emrys::block;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::on;
using Emrys::onEach;
using Emrys::outputSpace;
using Emrys::path;
using Emrys::RadiansPi;
using Emrys::reads;

namespace methods = Emrys::methods;
using namespace EmrysTest::LinearMeasurement;

namespace
{

struct Offset : Linear<2>
{};

struct Offsets : Emrys::Repeated<Offset, 8>
{
    using Repeated::Repeated;
};

// Each landmark's position relative to the vehicle's, z_i = l_i - p, by its columns: the identity
// on each landmark and minus the identity on the position, with the noise on each offset.
auto
makeRelative()
{
    return measurementModel(
        affine(onEach<Landmarks>(Eigen::Matrix2d::Identity()), on<Position>(-Eigen::Matrix2d::Identity())),
        additiveNoise(onEach<>(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), offsetNoise}))
    );
}

// The same measurement as a model without a function, affine() of its columns.
auto
makeRelativeMap()
{
    return measurementModel(
        affine(onEach<Landmarks>(Eigen::Matrix2d::Identity()), on<Position>(-Eigen::Matrix2d::Identity())),
        additiveNoise(onEach<>(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), offsetNoise}))
    );
}

// The same measurement as a function, in a space of offsets counted from the landmarks.
auto
makeRelativeFunction()
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto const landmarks = block<Landmarks>(inSpace, x);
            auto const position = block<Position>(inSpace, x);
            auto result = Emrys::zeros<T>(outSpace);
            for (Eigen::Index i = 0; i < outSpace.count(); ++i)
            {
                result.template segment<2>(2 * i) = landmarks.template segment<2>(2 * i) - position;
            }
            return result;
        },
        reads(path<Landmarks>, path<Position>),
        outputSpace(Emrys::CountFrom<Landmarks, Offsets>{}),
        additiveNoise(onEach<Offsets>(GaussianParams<Offset>{Eigen::Vector2d::Zero(), offsetNoise}))
    );
}

}  // namespace

// Columns that repeat give the hand Kalman update with H = [-1 (x) I, I (x) I] in the state's
// order and R = I (x) R_1, and one model follows the count of landmarks without being rebuilt.
TEST(LinearMeasurement, RepeatsWithTheBlockItReadsEachOf)
{
    auto const relative = makeRelative();
    for (Eigen::Index const count : {Eigen::Index{2}, Eigen::Index{4}})
    {
        auto const prior = makeMap(count);
        Eigen::Index const n = 2 + 2 * count;
        Eigen::MatrixXd full = Eigen::MatrixXd::Zero(2 * count, n);
        Eigen::MatrixXd r = Eigen::MatrixXd::Zero(2 * count, 2 * count);
        for (Eigen::Index i = 0; i < count; ++i)
        {
            full.block<2, 2>(2 * i, 0) = -Eigen::Matrix2d::Identity();
            full.block<2, 2>(2 * i, 2 + 2 * i) = Eigen::Matrix2d::Identity();
            r.block<2, 2>(2 * i, 2 * i) = offsetNoise;
        }
        Eigen::VectorXd const observed = Eigen::VectorXd::LinSpaced(2 * count, 0.5, -1.5);
        Eigen::MatrixXd const p = prior.covarianceLower().selfadjointView<Eigen::Lower>();
        Eigen::MatrixXd const s = full * p * full.transpose() + r;
        Eigen::MatrixXd const k = p * full.transpose() * s.inverse();

        auto const updated = Emrys::update(prior, observe(methods::linearized(), relative, observed));
        ASSERT_TRUE(updated);
        auto const & posterior = updated->branches[0].posterior;
        EXPECT_LT((posterior.mean() - (prior.mean() + k * (observed - full * prior.mean()))).norm(), 1e-12);
        Eigen::MatrixXd const expected = p - k * full * p;
        Eigen::MatrixXd const lower = posterior.covarianceLower().template triangularView<Eigen::Lower>();
        EXPECT_LT((lower - Eigen::MatrixXd{expected.triangularView<Eigen::Lower>()}).norm(), 1e-12);
    }
}

// Columns placed on one landmark measure it alone, in a measurement space of one repetition's
// rows.
TEST(LinearMeasurement, ColumnsOnOneRepetitionReadIt)
{
    auto const relative = measurementModel(
        affine(on(path<Landmarks>[2], Eigen::Matrix2d::Identity()), on<Position>(-Eigen::Matrix2d::Identity())),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), offsetNoise})
    );
    auto const [full, r] = handRelativeTo(3, {2});
    expectHandUpdate(makeMap(3), relative, full, r, Eigen::Vector2d{0.5, -0.2});
}

// Additive noise placed on one repetition of the measurement and on each of a sequence of the
// others gives the hand Kalman update with those blocks of R ([placed-repetitions]).
TEST(LinearMeasurement, NoiseIsPlacedOnSelectedRepetitions)
{
    Eigen::Matrix2d const nearNoise{{0.05, 0.01}, {0.01, 0.04}};
    auto const relative = measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto const landmarks = block<Landmarks>(inSpace, x);
            auto const position = block<Position>(inSpace, x);
            auto result = Emrys::zeros<T>(outSpace);
            for (Eigen::Index i = 0; i < outSpace.count(); ++i)
            {
                result.template segment<2>(2 * i) = landmarks.template segment<2>(2 * i) - position;
            }
            return result;
        },
        reads(path<Landmarks>, path<Position>),
        outputSpace(Emrys::CountFrom<Landmarks, Offsets>{}),
        additiveNoise(
            on(path<Offsets>[0], nearNoise),
            onEach(
                path<Offsets>[Eigen::seqN(1, 2)],
                GaussianParams<Offset> {
                    Eigen::Vector2d::Zero(), offsetNoise
                }
            )
        )
    );
    auto [full, r] = handRelativeTo(3, {0, 1, 2});
    r.topLeftCorner<2, 2>() = nearNoise;
    expectHandUpdate(makeMap(3), relative, full, r, Eigen::VectorXd::LinSpaced(6, 1.0, -1.0));
}

// Columns that repeat update, weigh points, and simulate as the function does in the space that
// CountFrom counts, with the noise placed on each offset in both.
TEST(LinearMeasurement, RepeatsAsTheFunctionDoes)
{
    auto const relative = makeRelative();
    auto const function = makeRelativeFunction();
    auto const prior = makeMap(3);
    Eigen::VectorXd const observed = Eigen::VectorXd::LinSpaced(6, 1.0, -1.0);
    auto const a = Emrys::update(prior, observe(methods::linearized(), relative, observed));
    auto const b = Emrys::update(prior, observe(methods::linearized(), function, observed));
    ASSERT_TRUE(a);
    ASSERT_TRUE(b);
    expectSamePosterior(a->branches[0].posterior, b->branches[0].posterior);
    EXPECT_NEAR(a->logLikelihood(), b->logLikelihood(), 1e-12);

    auto rng = std::mt19937_64{3};
    // The prior's covariance is positive definite by construction, so toDensity() can't fail here.
    Eigen::MatrixXd const states = Emrys::drawSamples(prior.toDensity().value(), 10, rng).collect();
    auto const & space = prior.space();
    auto const weights = Emrys::logLikelihoods(observe(relative, observed), space, states);
    auto const expected = Emrys::logLikelihoods(observe(function, observed), space, states);
    EXPECT_LT((weights - expected).matrix().norm(), 1e-12);

    auto linearDraws = std::mt19937_64{4};
    auto functionDraws = std::mt19937_64{4};
    for (Eigen::Index i = 0; i < states.cols(); ++i)
    {
        Eigen::VectorXd const fromLinear = Emrys::simulate(space, states.col(i), relative, linearDraws);
        Eigen::VectorXd const fromFunction = Emrys::simulate(space, states.col(i), function, functionDraws);
        EXPECT_LT((fromLinear - fromFunction).norm(), 1e-12);
    }
}

namespace
{

struct Course : RadiansPi<1>
{};

struct Courses : Emrys::Repeated<Course, 4>
{
    using Repeated::Repeated;
};

using Fleet = Composite<Position, Courses>;

struct Bearing : RadiansPi<1>
{};

struct Bearings : Emrys::Repeated<Bearing, 4>
{
    using Repeated::Repeated;
};

}  // namespace

// Columns that repeat into a periodic space that CountFrom counts: each course's residual wraps on
// its own, so the course at 3.1 rad observed at -3.1 rad moves past pi, and the one at 0.5 rad
// observed at 0.6 rad moves toward it.
TEST(LinearMeasurement, RepeatsIntoAPeriodicSpace)
{
    auto const compasses = measurementModel(
        affine(onEach<Courses>(Vector1{1.0})),
        outputSpace(Emrys::CountFrom<Courses, Bearings>{}),
        additiveNoise(onEach<Bearings>(GaussianParams<Bearing>{Vector1{0.0}, Vector1{0.01}}))
    );
    auto const prior = GaussianParams<Fleet>{
        Fleet{Position{}, Courses{Course{}, 2}},
        Eigen::Vector4d{1.0, 2.0, 3.1, 0.5},
        Eigen::Vector4d{1.0, 1.0, 0.04, 0.04}.asDiagonal().toDenseMatrix()
    };
    auto const updated = Emrys::update(prior, observe(methods::linearized(), compasses, Eigen::Vector2d{-3.1, 0.6}));
    ASSERT_TRUE(updated);
    double const residual = 2 * std::numbers::pi - 6.2;
    EXPECT_NEAR(updated->branches[0].innovation.residual()(0), residual, 1e-12);
    EXPECT_NEAR(updated->branches[0].posterior.mean()(2), 3.1 + 0.8 * residual - 2 * std::numbers::pi, 1e-12);
    EXPECT_NEAR(updated->branches[0].posterior.mean()(3), 0.5 + 0.8 * 0.1, 1e-12);
}

// affine() of onEach<Landmarks>(H) and on<Position>(H) without a function repeats the measurement with
// the landmarks as Columns does, for every count, without a method given.
TEST(LinearMeasurement, AnAffineMapWithoutAFunctionRepeatsAsColumnsDo)
{
    for (Eigen::Index const count : {Eigen::Index{2}, Eigen::Index{4}})
    {
        auto const prior = makeMap(count);
        Eigen::VectorXd const observed = Eigen::VectorXd::LinSpaced(2 * count, 0.5, -1.5);
        auto const a = Emrys::update(prior, observe(makeRelativeMap(), observed));
        auto const b = Emrys::update(prior, observe(makeRelative(), observed));
        ASSERT_TRUE(a && b);
        EXPECT_LT((a->branches[0].posterior.mean() - b->branches[0].posterior.mean()).norm(), 1e-14);
        EXPECT_LT(
            (a->branches[0].posterior.covarianceLower() - b->branches[0].posterior.covarianceLower()).norm(),
            1e-14
        );
    }
}
