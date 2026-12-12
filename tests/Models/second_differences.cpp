// withSecondDifferences() of Models/Transform.h and OutputWithSecondDifferences of Models/Linearization.h
// ([splitting-hooks]): on a quadratic, the second difference along each column s_j of the root is
// c^2 / 2 s_j^T A_k s_j exactly, for Unscented's points, Gauss-Hermite's of an odd order, and a point set of the
// user's own that declares axisPairs(); under along(d) the first column is the second difference along d; along a
// coordinate a model declares affine they are zero and along the others the factored transform's points give them;
// an additive noise leaves them unchanged; and condition() takes the result as an OutputWithCross. The rules that
// are refused are cases in compile_errors.cpp.

#include <EmrysFilter/Models/Hessians.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include <cmath>

namespace methods = Emrys::methods;
namespace roots = Emrys::roots;

using Emrys::block;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::withCross;
using Emrys::withSecondDifferences;

namespace
{

using Three = Linear<3>;

[[nodiscard]] GaussianParams<Three>
makeInput()
{
    auto a = Eigen::Matrix3d{};
    a << 1.0, 0.0, 0.0, 0.6, 0.8, 0.0, -0.3, 0.5, 0.7;
    return {Eigen::Vector3d{1.0, -0.5, 2.0}, (a * a.transpose()).eval()};
}

// Two quadratic forms of the input, with linear parts, whose second differences along s are
// c^2 / 2 s^T A_k s wherever the points are.
[[nodiscard]] Eigen::Matrix3d
curvature(int k)
{
    auto a = Eigen::Matrix3d{};
    if (k == 0)
    {
        a << 2.0, 0.5, -1.0, 0.5, 1.0, 0.0, -1.0, 0.0, 3.0;
    }
    else
    {
        a << -1.0, 0.0, 0.25, 0.0, 4.0, 1.5, 0.25, 1.5, 0.5;
    }
    return a;
}

Eigen::Vector2d
quadratic(Eigen::Vector3d const & x)
{
    return Eigen::Vector2d{
        0.5 * x.dot(curvature(0) * x) + x(0) - 2.0 * x(2),
        0.5 * x.dot(curvature(1) * x) + 3.0 * x(1)
    };
}

// c^2 / 2 s_j^T A_k s_j for each column s_j of root, the second differences of quadratic().
[[nodiscard]] Eigen::Matrix<double, 2, 3>
expectedSecondDifferences(Eigen::Matrix3d const & root, double c)
{
    auto expected = Eigen::Matrix<double, 2, 3>{};
    for (int k = 0; k < 2; ++k)
    {
        for (int j = 0; j < 3; ++j)
        {
            expected(k, j) = 0.5 * c * c * root.col(j).dot(curvature(k) * root.col(j));
        }
    }
    return expected;
}

// Cubature's points with the mean added as a center: 2n + 1 points, the center of weight 1/3 and the others at
// +-sqrt(3n/2) e_j, which keeps mean zero and identity covariance, and which declares its center and pairs.
struct CenteredCubature
{
    [[nodiscard]] static constexpr Eigen::Index
    pointCount(Eigen::Index n)
    {
        return 2 * n + 1;
    }

    template <typename Points, typename Weights>
    static Eigen::Index
    unitPoints(Eigen::Index n, Points & points, Weights & weights)
    {
        using Scalar = typename Points::Scalar;
        Scalar const radius = std::sqrt(Scalar(1.5) * Scalar(n));
        points.setZero();
        weights(0) = Scalar(1) / Scalar(3);
        for (Eigen::Index j = 0; j < n; ++j)
        {
            points(j, 1 + j) = radius;
            points(j, 1 + n + j) = -radius;
            weights(1 + j) = Scalar(1) / Scalar(3 * n);
            weights(1 + n + j) = Scalar(1) / Scalar(3 * n);
        }
        return 0;
    }

    [[nodiscard]] static constexpr Emrys::AxisPoints
    axisPairs(Eigen::Index n, Eigen::Index j)
    {
        return {0, 1 + j, 1 + n + j};
    }
};

static_assert(Emrys::AxisPairedPointSet<CenteredCubature>);
static_assert(Emrys::AxisPairedPointSet<methods::GaussHermite<3>>);
static_assert(!Emrys::AxisPairedPointSet<methods::GaussHermite<4>>);
static_assert(!Emrys::AxisPairedPointSet<methods::Cubature>);
static_assert(!Emrys::AxisPairedPointSet<methods::SphericalSimplex<>>);

}  // namespace

// Unscented's points are the center and +-c s_j with c = sqrt(n + lambda), so a quadratic's second differences are
// c^2 / 2 s_j^T A_k s_j; the tolerance is rounding in sums of terms of order ten.
TEST(SecondDifferences, UnscentedGivesTheQuadraticFormAlongEachColumnOfTheRoot)
{
    auto const x = makeInput();
    auto const check = [&](auto const & rule) {
        auto const result = Emrys::transform(rule, quadratic, withSecondDifferences(x));
        double const c = Emrys::internal::sigmaWeights<double, 3>(rule, 3).scale;
        EXPECT_LT((result.secondDifferences() - expectedSecondDifferences(result.root(), c)).norm(), 1e-12);
    };
    check(methods::unscented());
    check(methods::fourthMomentUnscented());
}

// Gauss-Hermite's outermost pair on each axis is at +-xi_max s_j, with xi_max the greatest root of H_p: sqrt(3) for
// three points per coordinate, and for five the greatest eigenvalue of internal::hermiteRule().
TEST(SecondDifferences, GaussHermiteOfAnOddOrderUsesItsOutermostPair)
{
    auto const x = makeInput();
    auto const three = Emrys::transform(methods::gaussHermite<3>(), quadratic, withSecondDifferences(x));
    EXPECT_LT((three.secondDifferences() - expectedSecondDifferences(three.root(), std::sqrt(3.0))).norm(), 1e-12);
    auto const five = Emrys::transform(methods::gaussHermite<5>(), quadratic, withSecondDifferences(x));
    double const outermost = Emrys::internal::hermiteRule<double, 5>().first(4);
    EXPECT_LT((five.secondDifferences() - expectedSecondDifferences(five.root(), outermost)).norm(), 1e-11);
}

// A point set of the user's own that declares axisPairs() gets them, at its own radius, sqrt(3n/2).
TEST(SecondDifferences, AUsersPointSetThatDeclaresItsPairsGetsThem)
{
    auto const x = makeInput();
    auto const result = Emrys::transform(CenteredCubature{}, quadratic, withSecondDifferences(x));
    EXPECT_LT((result.secondDifferences() - expectedSecondDifferences(result.root(), std::sqrt(4.5))).norm(), 1e-12);
}

// Under along(d) the first column of the root lies along d, so the first second difference is the curvature
// along d across the spread, and it is the same whichever way the rest of the root is taken.
TEST(SecondDifferences, AlongPutsTheDirectionsSecondDifferenceFirst)
{
    auto const x = makeInput();
    Eigen::Vector3d const d{0.0, 1.0, -1.0};
    auto const method = methods::spread(methods::unscented(), roots::along(d, roots::pivoted()));
    auto const result = Emrys::transform(method, quadratic, withSecondDifferences(x));
    Eigen::Vector3d const s = result.root().col(0);
    EXPECT_LT((s.normalized() - d.normalized()).norm(), 1e-12);
    double const c = Emrys::internal::sigmaWeights<double, 3>(methods::unscented(), 3).scale;
    for (int k = 0; k < 2; ++k)
    {
        EXPECT_NEAR(result.secondDifferences()(k, 0), 0.5 * c * c * s.dot(curvature(k) * s), 1e-12);
    }
}

// The result is an OutputWithCross in the root form with the second differences beside it: its moments are the
// plain mark's, bit for bit, and condition() takes it.
TEST(SecondDifferences, TheResultIsTheRootFormWithTheSecondDifferencesBeside)
{
    auto const x = makeInput();
    auto const marked = Emrys::transform(methods::unscented(), quadratic, withSecondDifferences(x));
    auto const plain = Emrys::transform(methods::unscented(), quadratic, withCross(x));
    EXPECT_EQ(marked.output().mean(), plain.output().mean());
    EXPECT_EQ(marked.output().covarianceLower(), plain.output().covarianceLower());
    EXPECT_EQ(marked.whitenedCross(), plain.whitenedCross());
    auto const fromMarked = Emrys::condition(x, marked, Eigen::Vector2d{1.0, 2.0});
    auto const fromPlain = Emrys::condition(x, plain, Eigen::Vector2d{1.0, 2.0});
    ASSERT_TRUE(fromMarked.has_value());
    ASSERT_TRUE(fromPlain.has_value());
    EXPECT_EQ(fromMarked->posterior.mean(), fromPlain->posterior.mean());
}

namespace
{

struct Scale : Linear<1>
{};

struct Value : Linear<1>
{};

using Pair = Composite<Scale, Value>;

// y = s^2 + s v: affine in v given s.
auto const scaled = []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
    auto y = Emrys::zeros<T>(outSpace);
    T const s = block<Scale>(inSpace, x)(0);
    y(0) = s * s + s * block<Value>(inSpace, x)(0);
    return y;
};

[[nodiscard]] GaussianParams<Pair>
pairPrior()
{
    return {Pair{}, Eigen::Vector2d{0.5, -1.0}, Eigen::Matrix2d{Eigen::Vector2d{0.4, 0.9}.asDiagonal()}};
}

}  // namespace

// A model declaring v affine spreads its points over s alone: along s the second difference is c^2 sigma_s^2
// with c = sqrt(1 + lambda) over one coordinate, and along v it is zero by the declaration. The model declaring
// nothing spreads over both, c = sqrt(2 + lambda), and gives zero along v too, since the function is affine there.
// The inputs are the prior's two marginals, independent as its diagonal covariance makes them, each marked in turn.
TEST(SecondDifferences, AlongADeclaredAffineCoordinateTheyAreZero)
{
    auto const prior = pairPrior();
    auto const s = prior.marginal<Scale>();
    auto const v = prior.marginal<Value>();
    auto const declared = Emrys::measurementModel(
        scaled,
        Emrys::reads(Emrys::path<Scale>, Emrys::path<Value>),
        Emrys::outputSpace(Linear<1>{}),
        Emrys::affine(Emrys::path<Value>)
    );
    auto const undeclared = Emrys::measurementModel(
        scaled,
        Emrys::reads(Emrys::path<Scale>, Emrys::path<Value>),
        Emrys::outputSpace(Linear<1>{})
    );
    double const one = Emrys::internal::sigmaWeights<double, 1>(methods::unscented(), 1).scale;
    double const two = Emrys::internal::sigmaWeights<double, 2>(methods::unscented(), 2).scale;
    auto const alongS = [&](auto const & model) {
        return Emrys::transform(methods::unscented(), model, withSecondDifferences(s), v).secondDifferences()(0, 0);
    };
    auto const alongV = [&](auto const & model) {
        return Emrys::transform(methods::unscented(), model, s, withSecondDifferences(v)).secondDifferences()(0, 0);
    };
    EXPECT_NEAR(alongS(declared), one * one * 0.4, 1e-12);
    EXPECT_EQ(alongV(declared), 0.0);
    EXPECT_NEAR(alongS(undeclared), two * two * 0.4, 1e-12);
    EXPECT_NEAR(alongV(undeclared), 0.0, 1e-12);
}

// An additive noise moves every point's output alike, so the second differences with it are those without it.
TEST(SecondDifferences, AnAdditiveNoiseLeavesThemUnchanged)
{
    auto const x = makeInput();
    auto const noise = GaussianParams<Linear<2>>{Eigen::Vector2d{0.5, -0.5}, Eigen::Matrix2d::Identity()};
    auto const noisy =
        Emrys::transform(methods::unscented(), quadratic, Emrys::additiveNoise(noise), withSecondDifferences(x));
    auto const quiet = Emrys::transform(methods::unscented(), quadratic, withSecondDifferences(x));
    EXPECT_EQ(noisy.secondDifferences(), quiet.secondDifferences());
    EXPECT_NE(noisy.output().mean(), quiet.output().mean());
}

namespace
{

struct Planar : Linear<2>
{};

struct Rate : Linear<2>
{};

// Affine in the rate given the position, and coupled to it: f = (p0^2 + p0 p1 r0 + p1 r1, p . r).
auto const coupled = []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
    auto y = Emrys::zeros<T>(outSpace);
    auto const p = block<Planar>(inSpace, x);
    auto const r = block<Rate>(inSpace, x);
    y(0) = p(0) * p(0) + p(0) * p(1) * r(0) + p(1) * r(1);
    y(1) = p.dot(r);
    return y;
};

}  // namespace

// Where the model declares affine(), the mixed block is half the difference of the Jacobians in the affine
// coordinates at each pair of points: c S_j^T times the Hessian's block that couples the spread to the affine
// coordinates, which hessians() gives, by Unscented's points and Gauss-Hermite's. Marking the affine input instead
// gives rows of zeros, since its columns are not spread, and an additive noise leaves the block unchanged.
TEST(SecondDifferences, TheMixedBlockIsTheHessiansCouplingTerm)
{
    auto a = Eigen::Matrix2d{};
    a << 0.6, 0.0, 0.2, 0.5;
    auto const position = GaussianParams<Planar>{Eigen::Vector2d{1.0, -0.5}, (a * a.transpose()).eval()};
    auto const rate = GaussianParams<Rate>{Eigen::Vector2d{0.3, 2.0}, Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.1}}};
    auto const reads = Emrys::reads(Emrys::path<Planar>, Emrys::path<Rate>);
    auto const model =
        Emrys::measurementModel(coupled, reads, Emrys::outputSpace(Linear<2>{}), Emrys::affine(Emrys::path<Rate>));
    auto const expansion = Emrys::hessians(model, position, rate);
    auto const check = [&](auto const & method, double c) {
        auto const y = Emrys::transform(method, model, withSecondDifferences(position), rate);
        for (Eigen::Index k = 0; k < 2; ++k)
        {
            Eigen::Matrix2d const coupling = expansion.hessian(k).block(0, 2, 2, 2);
            Eigen::Matrix2d const expected = c * y.root().transpose() * coupling;
            EXPECT_LT((y.mixedSecondDifferences(k) - expected).norm(), 1e-12) << k;
        }
    };
    check(methods::unscented(), Emrys::internal::sigmaWeights<double, 2>(methods::unscented(), 2).scale);
    check(methods::gaussHermite<3>(), std::sqrt(3.0));

    auto const ofRate = Emrys::transform(methods::unscented(), model, position, withSecondDifferences(rate));
    EXPECT_TRUE(ofRate.mixedSecondDifferences().isZero());

    auto const noise = GaussianParams<Linear<2>>{Eigen::Vector2d{0.5, -0.5}, Eigen::Matrix2d::Identity()};
    auto const noisy = Emrys::transform(
        methods::unscented(),
        Emrys::measurementModel(coupled, reads, Emrys::affine(Emrys::path<Rate>), Emrys::additiveNoise(noise)),
        withSecondDifferences(position),
        rate
    );
    auto const quiet = Emrys::transform(methods::unscented(), model, withSecondDifferences(position), rate);
    EXPECT_EQ(noisy.mixedSecondDifferences(), quiet.mixedSecondDifferences());
}
