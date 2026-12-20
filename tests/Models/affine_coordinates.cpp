// Affine coordinates declared with a model ([affine-coordinates]): a sigma-point method spreads its
// points over the coordinates the model's affine() does not name and carries the named ones exactly by their
// Gaussian given the rest. A bilinear model and noise scaled by the state get Isserlis' moments from a sigma-point
// method; Linearized ignores the declaration; an affine noise input matches additive noise. The sigma-point rules
// share the factored transform and differ only in their points and weights, so Unscented stands for them, with
// Cubature, which has no center point, beside it where the moments are checked. The routes to the function's
// Jacobian and a sure input are in affine_coordinate_routes.cpp, the constant items of affine() in
// constant_items.cpp, and the Jacobians a method asks a function for in affine_jacobians.cpp.

#include <cmath>
#include <tuple>

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include "Models/affine_coordinates_problem.h"

#include <EmrysFilter/Distributions.h>
#include <EmrysFilter/Models.h>
#include <EmrysFilter/Spaces.h>

using Emrys::additiveNoise;
using Emrys::affine;
using Emrys::block;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::Constant;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::path;
using Emrys::processModel;
using Emrys::reads;
using Emrys::update;
using Emrys::writes;
using Emrys::zeros;

namespace methods = Emrys::methods;
using namespace EmrysTest::AffineCoordinates;

namespace
{

struct Value : Linear<1>
{};

struct Product : Linear<1>
{};

using Bilinear = Composite<Scale, Value, Product>;

// p' = s v, affine in v given s, with s and v kept: Isserlis' theorem gives its moments. The model
// declaring v affine, and the same model declaring nothing.
[[nodiscard]] auto
productModels()
{
    auto const f = []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double) {
        auto y = zeros<T>(outSpace);
        block<Product>(outSpace, y) = block<Scale>(inSpace, x)(0) * block<Value>(inSpace, x);
        return y;
    };
    return std::tuple{
        blockwise(
            processModel(f, reads(path<Scale>, path<Value>), writes(path<Product>), affine(path<Value>)),
            Constant<Scale>{},
            Constant<Value>{}
        ),
        blockwise(
            processModel(f, reads(path<Scale>, path<Value>), writes(path<Product>)),
            Constant<Scale>{},
            Constant<Value>{}
        )
    };
}

[[nodiscard]] GaussianParams<Bilinear>
bilinearPrior()
{
    Eigen::Vector3d const mean{2.0, -1.0, 0.0};
    Eigen::Vector3d const variances{0.5, 0.3, 1.0};
    return {Bilinear{}, mean, Eigen::Matrix3d{variances.asDiagonal()}};
}

// The moments of s v for independent Gaussian s and v (Isserlis): mean mu_s mu_v, variance
// mu_s^2 s_v + mu_v^2 s_s + s_s s_v, and covariance mu_v s_s with s and mu_s s_v with v.
void
expectIsserlis(GaussianParams<Bilinear> const & propagated, double tolerance)
{
    double const ms = 2.0, mv = -1.0, ss = 0.5, sv = 0.3;
    Eigen::Matrix3d const cov = propagated.covarianceLower();
    EXPECT_NEAR(propagated.mean()(2), ms * mv, tolerance);
    EXPECT_NEAR(cov(2, 2), ms * ms * sv + mv * mv * ss + ss * sv, tolerance);
    EXPECT_NEAR(cov(2, 0), mv * ss, tolerance);
    EXPECT_NEAR(cov(2, 1), ms * sv, tolerance);
}

}  // namespace

// A sigma-point method factors the declared coordinate out of the bilinear model and gets Isserlis' moments, where
// the full transform over the same points does not. The rules share the factored transform and differ only in their
// unit points and weights, so two are run: Unscented, with a center point, and Cubature, without one.
TEST(AffineCoordinates, SigmaPointMethodsGiveIsserlisMomentsOnABilinearModel)
{
    auto const [declared, undeclared] = productModels();
    auto const prior = bilinearPrior();
    auto const check = [&](auto const & method, bool fullMisses) {
        expectIsserlis(Emrys::propagate(method, prior, declared, 1.0), 1e-12);
        auto const full = Emrys::propagate(method, prior, undeclared, 1.0);
        if (fullMisses)
        {
            double const variance = full.covarianceLower()(2, 2);
            EXPECT_GT(std::abs(variance - (4.0 * 0.3 + 1.0 * 0.5 + 0.5 * 0.3)), 1e-6);
        }
    };
    check(methods::unscented(), true);
    check(methods::cubature(), true);
}

namespace
{

// x' = x + s w, noise scaled by the state, affine in x and w given s.
[[nodiscard]] auto
scaledNoiseModel()
{
    return blockwise(
        processModel(
            []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double) {
                auto y = zeros<T>(outSpace);
                block<Position>(outSpace, y) =
                    block<Position>(inSpace, x) + block<Scale>(inSpace, x)(0) * block<Noise>(inSpace, x);
                return y;
            },
            reads(path<Position>, path<Scale>, path<Noise>),
            writes(path<Position>),
            affine(path<Position>, path<Noise>)
        ),
        Constant<Scale>{}
    );
}

}  // namespace

// Noise scaled by the state: Var(x') = s_x + (mu_s^2 + s_s) s_w for a sigma-point method, with a center point and
// without one.
TEST(AffineCoordinates, NoiseScaledByTheStateIsExactForASigmaPointMethod)
{
    auto const model = scaledNoiseModel();
    Eigen::Vector2d const mean{1.0, 2.0};
    Eigen::Matrix2d cov;
    cov << 0.4, 0.1, 0.1, 0.5;
    auto const prior = GaussianParams<Scaled>{Scaled{}, mean, cov};
    auto const noise = GaussianParams<Noise>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.2}};
    double const expected = 0.4 + (4.0 + 0.5) * 0.2;
    auto const check = [&](auto const & method) {
        auto const propagated = Emrys::propagate(method, prior, model, 1.0, noise);
        EXPECT_NEAR(propagated.mean()(0), 1.0, 1e-12);
        EXPECT_NEAR(propagated.covarianceLower()(0, 0), expected, 1e-12);
        EXPECT_NEAR(propagated.covarianceLower()(1, 0), 0.1, 1e-12);
    };
    check(methods::unscented());
    check(methods::cubature());
}

// Linearized ignores the declaration: the model with and without it propagates the same, bitwise.
TEST(AffineCoordinates, LinearizedIgnoresTheDeclaration)
{
    auto const [declared, undeclared] = productModels();
    auto const prior = bilinearPrior();
    auto const a = Emrys::propagate(methods::linearized(), prior, declared, 1.0);
    auto const b = Emrys::propagate(methods::linearized(), prior, undeclared, 1.0);
    EXPECT_EQ(a.mean(), b.mean());
    EXPECT_EQ(a.covarianceLower(), b.covarianceLower());
}

namespace
{

struct Range : Linear<1>
{};

struct RangeNoise : Linear<1>
{};

using Plane = Composite<Planar, Velocity>;

}  // namespace

// A measurement model whose noise is an input it declares affine updates by the unscented transform as the model
// with that noise additive does: the points spread over the state alone.
TEST(AffineCoordinates, AnAffineNoiseInputMatchesAdditiveNoise)
{
    double const r = 0.04;
    auto const throughFunction = measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return T{block<Planar>(inSpace, x).norm() + block<RangeNoise>(inSpace, x)(0)};
        },
        reads(path<Planar>, path<RangeNoise>),
        writes(path<Range>),
        affine(path<RangeNoise>)
    );
    auto const additive = measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return T{block<Planar>(inSpace, x).norm()};
        },
        reads(path<Planar>),
        writes(path<Range>),
        additiveNoise(GaussianParams<Range>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{r}})
    );
    Eigen::Vector4d const mean{3.0, 4.0, 0.5, -0.2};
    Eigen::Matrix4d root = Eigen::Matrix4d::Identity();
    root(1, 0) = 0.3;
    auto const prior = GaussianParams<Plane>{Plane{}, mean, root * root.transpose()};
    Eigen::Matrix<double, 1, 1> const z{5.2};
    auto const noise = GaussianParams<RangeNoise>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{r}};
    auto const a = update(prior, observe(methods::unscented(), throughFunction, z, noise));
    auto const b = update(prior, observe(methods::unscented(), additive, z));
    ASSERT_TRUE(a && b);
    EXPECT_LT((a->branches.front().posterior.mean() - b->branches.front().posterior.mean()).norm(), 1e-12);
    EXPECT_LT(
        (a->branches.front().posterior.covarianceLower() - b->branches.front().posterior.covarianceLower()).norm(),
        1e-12
    );
}

// A row of the output that does not depend on the affine coordinates carries no derivatives in them, and its columns
// of the factored Jacobian are zero: a constant second row, read at its value with noise of its own, adds nothing to
// the update of the first.
TEST(AffineCoordinates, AnOutputRowThatIgnoresTheAffineCoordinatesAddsNothing)
{
    double const r = 0.04;
    auto const withConstantRow = measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = zeros<T>(outSpace);
            y(0) = T(block<Planar>(inSpace, x).norm()) + block<Velocity>(inSpace, x)(0);
            y(1) = T(1.0);
            return y;
        },
        reads(path<Planar>, path<Velocity>),
        Emrys::outputSpace(Linear<2>{}),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Vector2d{r, r}.asDiagonal()}),
        affine(path<Velocity>)
    );
    auto const oneRow = measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return T{T(block<Planar>(inSpace, x).norm()) + block<Velocity>(inSpace, x)(0)};
        },
        reads(path<Planar>, path<Velocity>),
        writes(path<Range>),
        additiveNoise(GaussianParams<Range>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{r}}),
        affine(path<Velocity>)
    );
    Eigen::Vector4d const mean{3.0, 4.0, 0.5, -0.2};
    Eigen::Matrix4d root = Eigen::Matrix4d::Identity();
    root(1, 0) = 0.3;
    auto const prior = GaussianParams<Plane>{Plane{}, mean, root * root.transpose()};
    auto const a = update(prior, observe(methods::unscented(), withConstantRow, Eigen::Vector2d{5.2, 1.0}));
    auto const b = update(prior, observe(methods::unscented(), oneRow, Eigen::Matrix<double, 1, 1>{5.2}));
    ASSERT_TRUE(a && b);
    EXPECT_LT((a->branches.front().posterior.mean() - b->branches.front().posterior.mean()).norm(), 1e-12);
    EXPECT_LT(
        (a->branches.front().posterior.covarianceLower() - b->branches.front().posterior.covarianceLower()).norm(),
        1e-12
    );
}
