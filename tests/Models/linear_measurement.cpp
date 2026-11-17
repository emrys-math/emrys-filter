// Linear measurement models, measurementModel() of a matrix or of Columns, of Models/MeasurementModel.h
// ([linear-sensors]): a model made from its matrix H gives the hand Kalman update on blocks read out of the state's
// order and the same posterior as the function H x under each covariance update and mixture noise, wraps a periodic
// residual, weights particles and simulates as the function does, and takes its Jacobian from the matrix rather than
// by differentiating, with no method needed. The forms are in linear_measurement_forms.cpp and
// linear_measurement_form_repeats.cpp, and the repetitions in linear_measurement_repeats.cpp. Its compile errors are in
// tests/Models/compile_errors.cpp, and its updates' allocation in tests/allocation.cpp.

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
using Emrys::GaussianMixtureParams;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::on;
using Emrys::outputSpace;
using Emrys::path;
using Emrys::RadiansPi;
using Emrys::reads;

namespace methods = Emrys::methods;
using namespace EmrysTest::LinearMeasurement;

namespace
{

struct Heading : RadiansPi<1>
{};

using Pose = Composite<Position, Heading>;

}  // namespace

// The model's function is H x with its Jacobian H, its columns placed by block, so no differentiation
// happens whatever method the call names.
TEST(LinearMeasurement, ReturnsItsMatrixAsTheJacobian)
{
    auto const linear = makeLinear(makeNoise());
    auto const inSpace = Composite<Velocity, Position>{};
    Eigen::Vector4d x;
    x << 0.5, -0.25, 1.0, -2.0;
    auto const returned = linear.function()(inSpace, Linear<3>{}, x);
    EXPECT_TRUE(returned.value.isApprox(h * x, 1e-15));
    EXPECT_EQ(returned.jacobian, h);
}

// Reading the velocity and then the position, the update is the hand Kalman update with H placed
// in the state's columns of those blocks: K = P H^T S^{-1}, S = H P H^T + R.
TEST(LinearMeasurement, MatchesTheHandKalmanUpdateOnBlocksOutOfOrder)
{
    auto const prior = makePrior();
    Eigen::Matrix<double, 3, 5> full = Eigen::Matrix<double, 3, 5>::Zero();
    full.rightCols<2>() = h.leftCols<2>();
    full.leftCols<2>() = h.rightCols<2>();
    Matrix5 const p = prior.covarianceLower();
    Eigen::Matrix3d const s = full * p * full.transpose() + makeNoise().covarianceLower();
    Eigen::Matrix<double, 5, 3> const k = p * full.transpose() * s.inverse();

    auto const updated = Emrys::update(prior, observe(methods::linearized(), makeLinear(makeNoise()), reading));
    ASSERT_TRUE(updated);
    EXPECT_LT(
        (updated->branches[0].posterior.mean() - (prior.mean() + k * (reading - full * prior.mean()))).norm(),
        1e-12
    );
    EXPECT_LT((updated->branches[0].posterior.covarianceLower() - (p - k * full * p)).norm(), 1e-12);
}

// The matrix and the function under Linearized give the same posterior and likelihood, under each
// covariance update and under noise of two components.
TEST(LinearMeasurement, GivesTheFunctionsPosterior)
{
    auto const prior = makePrior();
    auto const check = [&](auto const & linear, auto const & function, auto const &... form) {
        auto const a = Emrys::update(prior, observe(methods::linearized(), linear, reading, form...));
        auto const b = Emrys::update(prior, observe(methods::linearized(), function, reading, form...));
        ASSERT_TRUE(a);
        ASSERT_TRUE(b);
        ASSERT_EQ(a->branches.size(), b->branches.size());
        for (std::size_t i = 0; i < a->branches.size(); ++i)
        {
            expectSamePosterior(a->branches[i].posterior, b->branches[i].posterior);
            EXPECT_NEAR(a->branches[i].logWeight, b->branches[i].logWeight, 1e-12);
        }
        EXPECT_NEAR(a->logLikelihood(), b->logLikelihood(), 1e-12);
    };
    check(makeLinear(makeNoise()), makeFunction(makeNoise()));
    check(makeLinear(makeNoise()), makeFunction(makeNoise()), Emrys::updates::joseph());
    check(makeLinear(makeNoise()), makeFunction(makeNoise()), Emrys::updates::symmetric());

    auto mixture = GaussianMixtureParams<Linear<3>>{Linear<3>{}};
    mixture.add(std::log(0.9), makeNoise());
    mixture.add(std::log(0.1), Eigen::Vector3d{1.0, 0.0, -1.0}, 25.0 * Eigen::Matrix3d::Identity());
    check(makeLinear(mixture), makeFunction(mixture));
}

// A heading read through a periodic measurement space: with the prior at 3.1 rad and the
// observation at -3.1 rad, the residual wraps to 2 pi - 6.2, as the function's and Columns' given
// the space do, and the posterior heading moves past pi rather than back across the circle.
TEST(LinearMeasurement, WrapsAPeriodicResidual)
{
    auto const prior = GaussianParams<Pose>{
        Pose{},
        Eigen::Vector3d{1.0, 2.0, 3.1},
        Eigen::Vector3d{1.0, 1.0, 0.04}.asDiagonal().toDenseMatrix()
    };
    auto const noise = GaussianParams<Linear<1>>{Vector1{0.0}, Vector1{0.01}};
    auto const compass =
        measurementModel(affine(on<Heading>(Vector1{1.0})), outputSpace(RadiansPi<1>{}), additiveNoise(noise));
    auto const function = measurementModel(
        [](auto const & inSpace, auto const &, auto const & x) {
            return block<Heading>(inSpace, x);
        },
        reads(path<Heading>),
        outputSpace(RadiansPi<1>{}),
        additiveNoise(noise)
    );
    auto const columns =
        measurementModel(affine(on<Heading>(Vector1{1.0})), outputSpace(RadiansPi<1>{}), additiveNoise(noise));
    using Resolved = decltype(Emrys::internal::resolveMeasurement<double>(
        observe(methods::linearized(), columns, Vector1{}),
        Pose{}
    ));
    static_assert(std::is_same_v<typename Resolved::Out, RadiansPi<1>>);
    auto const a = Emrys::update(prior, observe(methods::linearized(), compass, Vector1{-3.1}));
    auto const b = Emrys::update(prior, observe(methods::linearized(), function, Vector1{-3.1}));
    auto const c = Emrys::update(prior, observe(methods::linearized(), columns, Vector1{-3.1}));
    ASSERT_TRUE(a);
    ASSERT_TRUE(b);
    ASSERT_TRUE(c);
    expectSamePosterior(a->branches[0].posterior, b->branches[0].posterior);
    expectSamePosterior(a->branches[0].posterior, c->branches[0].posterior);
    double const residual = 2 * std::numbers::pi - 6.2;
    EXPECT_NEAR(a->branches[0].innovation.residual()(0), residual, 1e-12);
    double const moved = 3.1 + 0.04 / 0.05 * residual - 2 * std::numbers::pi;
    EXPECT_NEAR(a->branches[0].posterior.mean()(2), moved, 1e-12);
}

// The filters that weight points weigh by the matrix's propagation as by the function's, and a
// simulation from one seed draws the same measurements from either.
TEST(LinearMeasurement, WeighsAndSimulatesAsTheFunctionDoes)
{
    auto const linear = makeLinear(makeNoise());
    auto const function = makeFunction(makeNoise());
    auto rng = std::mt19937_64{3};
    auto const prior = makePrior();
    // The prior's covariance is positive definite by construction, so toDensity() can't fail here.
    Eigen::Matrix<double, 5, 20> const states = Emrys::drawSamples(prior.toDensity().value(), 20, rng).collect();
    auto const a = Emrys::logLikelihoods(observe(linear, reading), State{}, states);
    auto const b = Emrys::logLikelihoods(observe(function, reading), State{}, states);
    EXPECT_LT((a - b).matrix().norm(), 1e-12);

    auto linearDraws = std::mt19937_64{4};
    auto functionDraws = std::mt19937_64{4};
    for (Eigen::Index i = 0; i < states.cols(); ++i)
    {
        Eigen::Vector3d const fromLinear = Emrys::simulate(State{}, states.col(i), linear, linearDraws);
        Eigen::Vector3d const fromFunction = Emrys::simulate(State{}, states.col(i), function, functionDraws);
        EXPECT_LT((fromLinear - fromFunction).norm(), 1e-12);
    }
}

// Columns that don't repeat are the matrix split by block: the same Jacobian over the blocks read,
// and the same posterior.
TEST(LinearMeasurement, ColumnsWithoutRepetitionAreTheMatrix)
{
    auto const columns = measurementModel(
        affine(on<Velocity>(h.leftCols<2>()), on<Position>(h.rightCols<2>())),
        additiveNoise(makeNoise())
    );
    auto const inSpace = Composite<Velocity, Position>{};
    Eigen::Vector4d x;
    x << 0.5, -0.25, 1.0, -2.0;
    auto const returned = columns.function()(inSpace, Linear<3>{}, x);
    EXPECT_TRUE(returned.value.isApprox(h * x, 1e-15));
    EXPECT_EQ(returned.jacobian, h);

    auto const prior = makePrior();
    auto const a = Emrys::update(prior, observe(methods::linearized(), columns, reading));
    auto const b = Emrys::update(prior, observe(methods::linearized(), makeLinear(makeNoise()), reading));
    ASSERT_TRUE(a);
    ASSERT_TRUE(b);
    expectSamePosterior(a->branches[0].posterior, b->branches[0].posterior);
}

// A model given its matrix, or its matrix by block, needs no method: observe(model, z) pushes the
// state through by Linearized, which is exact for it, and gives the posterior that
// observe(methods::linearized(), model, z) does. A function's measurement given no method has none.
TEST(LinearMeasurement, NeedsNoMethod)
{
    auto const linear = makeLinear(makeNoise());
    auto const columns = measurementModel(
        affine(on<Velocity>(h.leftCols<2>()), on<Position>(h.rightCols<2>())),
        additiveNoise(makeNoise())
    );
    static_assert(std::is_same_v<decltype(observe(linear, reading))::MethodType, methods::Linearized>);
    static_assert(std::is_same_v<decltype(observe(columns, reading))::MethodType, methods::Linearized>);
    static_assert(
        std::is_same_v<decltype(observe(makeFunction(makeNoise()), reading))::MethodType, Emrys::internal::NoMethod>
    );

    auto const prior = makePrior();
    auto const check = [&](auto const & model) {
        auto const a = Emrys::update(prior, observe(model, reading));
        auto const b = Emrys::update(prior, observe(methods::linearized(), model, reading));
        ASSERT_TRUE(a);
        ASSERT_TRUE(b);
        expectSamePosterior(a->branches[0].posterior, b->branches[0].posterior);
    };
    check(linear);
    check(columns);
}
