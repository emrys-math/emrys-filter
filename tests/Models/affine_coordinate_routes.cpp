// Affine coordinates ([affine-coordinates]): the function's Jacobian in them comes from what it returns, from a
// blockwise model's parts, or by automatic differentiation, which agree at the same number of calls; and a sure input
// is not factored.

#include <cmath>
#include <tuple>

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include "Models/affine_coordinates_problem.h"

#include <EmrysFilter/Distributions.h>
#include <EmrysFilter/Models.h>
#include <EmrysFilter/Spaces.h>

using Emrys::affine;
using Emrys::block;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::Constant;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::path;
using Emrys::processModel;
using Emrys::reads;
using Emrys::sure;
using Emrys::writes;
using Emrys::zeros;

namespace methods = Emrys::methods;
using namespace EmrysTest::AffineCoordinates;

// A name the call gives as sure has no spread to factor: the propagation equals the model's without that name in its
// affine(), bitwise.
TEST(AffineCoordinates, ASureInputIsNotFactored)
{
    auto const f = []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double) {
        auto y = zeros<T>(outSpace);
        block<Position>(outSpace, y) =
            block<Position>(inSpace, x) + block<Scale>(inSpace, x)(0) * block<Noise>(inSpace, x);
        return y;
    };
    auto const withName = blockwise(
        processModel(
            f,
            reads(path<Position>, path<Scale>, path<Noise>),
            writes(path<Position>),
            affine(path<Position>, path<Noise>)
        ),
        Constant<Scale>{}
    );
    auto const withoutName = blockwise(
        processModel(
            f,
            reads(path<Position>, path<Scale>, path<Noise>),
            writes(path<Position>),
            affine(path<Position>)
        ),
        Constant<Scale>{}
    );
    Eigen::Matrix2d cov;
    cov << 0.4, 0.1, 0.1, 0.5;
    auto const prior = GaussianParams<Scaled>{Scaled{}, Eigen::Vector2d{1.0, 2.0}, cov};
    auto const w = sure<Noise>(Eigen::Matrix<double, 1, 1>{0.3});
    auto const a = Emrys::propagate(methods::unscented(), prior, withName, 1.0, w);
    auto const b = Emrys::propagate(methods::unscented(), prior, withoutName, 1.0, w);
    EXPECT_EQ(a.mean(), b.mean());
    EXPECT_EQ(a.covarianceLower(), b.covarianceLower());
}

namespace
{

struct Heading : Linear<1>
{};

using Turning = Composite<Planar, Velocity, Heading>;

constexpr double timeStep = 0.5;

// R(theta) v, the velocity turned by the heading.
template <typename V, typename T>
[[nodiscard]] auto
turned(V const & v, T const & theta)
{
    using std::cos;
    using std::sin;
    using S = std::remove_cvref_t<T>;
    Eigen::Matrix<S, 2, 1> r;
    r << cos(theta) * v(0) - sin(theta) * v(1), sin(theta) * v(0) + cos(theta) * v(1);
    return r;
}

// The position's step and its Jacobian over (p, v, theta): [I, dt R, dt R' v].
[[nodiscard]] Eigen::Matrix<double, 2, 5>
positionJacobian(Eigen::Vector2d const & v, double theta, double dt)
{
    Eigen::Matrix<double, 2, 5> j = Eigen::Matrix<double, 2, 5>::Zero();
    j.block<2, 2>(0, 0).setIdentity();
    j.block<2, 2>(0, 2) << std::cos(theta), -std::sin(theta), std::sin(theta), std::cos(theta);
    j.block<2, 2>(0, 2) *= dt;
    j.block<2, 1>(0, 4) << dt * (-std::sin(theta) * v(0) - std::cos(theta) * v(1)),
        dt * (std::cos(theta) * v(0) - std::sin(theta) * v(1));
    return j;
}

}  // namespace

// The function's Jacobian in the affine coordinates comes from what it returns, from a blockwise model's parts' blocks,
// or by automatic differentiation, and the three give one propagation to 1e-12 with the function called once per
// point: three points over the heading, the one coordinate not declared affine.
TEST(AffineCoordinates, TheThreeRoutesToTheJacobianAgreeAtTheSameCalls)
{
    int calls = 0;
    auto const byAutoDiff = processModel(
        [&calls]<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            ++calls;
            auto y = zeros<T>(outSpace);
            auto const theta = block<Heading>(inSpace, x)(0);
            block<Planar>(outSpace, y) = block<Planar>(inSpace, x) + dt * turned(block<Velocity>(inSpace, x), theta);
            block<Velocity>(outSpace, y) = block<Velocity>(inSpace, x);
            block<Heading>(outSpace, y) = block<Heading>(inSpace, x);
            return y;
        },
        reads(path<Planar>, path<Velocity>, path<Heading>),
        writes(path<Planar>, path<Velocity>, path<Heading>),
        affine(path<Planar>, path<Velocity>)
    );
    auto const byReturned = processModel(
        [&calls](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & output) {
            ++calls;
            Eigen::Matrix<double, 5, 1> y;
            double const theta = block<Heading>(inSpace, x)(0);
            Eigen::Vector2d const v = block<Velocity>(inSpace, x);
            y.head<2>() = block<Planar>(inSpace, x) + dt * turned(v, theta);
            y.segment<2>(2) = v;
            y(4) = theta;
            Eigen::Matrix<double, 5, 5> j = Eigen::Matrix<double, 5, 5>::Identity();
            j.topRows<2>() = positionJacobian(v, theta, dt);
            static_cast<void>(outSpace);
            Emrys::value(output) = y;
            if (Emrys::wantsJacobians(output))
            {
                Emrys::jacobian(output) = j;
            }
        },
        Emrys::writesJacobians(),
        reads(path<Planar>, path<Velocity>, path<Heading>),
        writes(path<Planar>, path<Velocity>, path<Heading>),
        affine(path<Planar>, path<Velocity>)
    );
    auto const byParts = blockwise(
        processModel(
            [&calls](auto const & inSpace, auto const &, auto const & x, double dt, auto & output) {
                ++calls;
                double const theta = block<Heading>(inSpace, x)(0);
                Eigen::Vector2d const v = block<Velocity>(inSpace, x);
                Eigen::Vector2d const y = block<Planar>(inSpace, x) + dt * turned(v, theta);
                Emrys::value(output) = y;
                if (Emrys::wantsJacobians(output))
                {
                    Emrys::jacobian(output) = positionJacobian(v, theta, dt);
                }
            },
            Emrys::writesJacobians(),
            reads(path<Planar>, path<Velocity>, path<Heading>),
            writes(path<Planar>),
            affine(path<Planar>, path<Velocity>)
        ),
        Constant<Velocity>{},
        Constant<Heading>{}
    );
    Eigen::Matrix<double, 5, 1> mean;
    mean << 1.0, -2.0, 3.0, 0.5, 0.7;
    Eigen::Matrix<double, 5, 5> root = Eigen::Matrix<double, 5, 5>::Identity();
    root(4, 2) = 0.3;
    root(3, 1) = 0.2;
    auto const prior = GaussianParams<Turning>{Turning{}, mean, root * root.transpose()};

    calls = 0;
    auto const a = Emrys::propagate(methods::unscented(), prior, byAutoDiff, timeStep);
    EXPECT_EQ(calls, 3);
    calls = 0;
    auto const b = Emrys::propagate(methods::unscented(), prior, byReturned, timeStep);
    EXPECT_EQ(calls, 3);
    calls = 0;
    auto const c = Emrys::propagate(methods::unscented(), prior, byParts, timeStep);
    EXPECT_EQ(calls, 3);
    EXPECT_LT((a.mean() - b.mean()).norm(), 1e-12);
    EXPECT_LT((a.covarianceLower() - b.covarianceLower()).norm(), 1e-12);
    EXPECT_LT((a.mean() - c.mean()).norm(), 1e-12);
    EXPECT_LT((a.covarianceLower() - c.covarianceLower()).norm(), 1e-12);
}
