// hessians() of Models/Hessians.h and writesHessians() of Models/PointOutput.h ([splitting-hooks]): on a quadratic the
// Hessians are its matrices exactly, by automatic differentiation and from a function that writes them, and to
// rounding by finite differences and by the differences at the sigma points; over two inputs read by tag the joint
// Hessian is laid out in the order the inputs are given, with a sure input held fixed; range and bearing match their
// closed forms by every source; the sigma-point differences find the direction of an exponential's curvature (Table 1
// of Raitoharju et al. 2015); and the second-order mean correction 1/2 tr(H_k P) makes the mean of a quadratic the
// unscented transform's, which is exact.
// The refusals are cases in compile_errors.cpp.

#include <EmrysFilter/Models/Hessians.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace methods = Emrys::methods;

using Emrys::block;
using Emrys::GaussianParams;
using Emrys::Linear;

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

[[nodiscard]] Eigen::Matrix<double, 2, 3>
linearPart()
{
    auto b = Eigen::Matrix<double, 2, 3>{};
    b << 1.0, 0.0, -2.0, 0.0, 3.0, 0.0;
    return b;
}

// 1/2 x^T A_k x + b_k^T x, generic in its scalar.
auto const quadratic = []<typename T>(auto const & x) {
    Eigen::Matrix<T, 3, 3> const a0 = curvature(0).cast<T>();
    Eigen::Matrix<T, 3, 3> const a1 = curvature(1).cast<T>();
    Eigen::Matrix<T, 2, 1> const linear = linearPart().cast<T>() * x;
    return Eigen::Matrix<T, 2, 1>{T(0.5) * x.dot(a0 * x) + linear(0), T(0.5) * x.dot(a1 * x) + linear(1)};
};

// The quadratic at a point, written with its Jacobian and Hessians.
auto const writtenQuadratic = [](auto const &, auto const &, auto const & x, auto & y) {
    Eigen::Vector3d const v = x;
    Eigen::Vector2d const linear = linearPart() * v;
    Emrys::value(y) =
        Eigen::Vector2d{0.5 * v.dot(curvature(0) * v) + linear(0), 0.5 * v.dot(curvature(1) * v) + linear(1)};
    if (Emrys::wantsJacobians(y))
    {
        Emrys::jacobian(y).row(0) = (curvature(0) * v).transpose() + linearPart().row(0);
        Emrys::jacobian(y).row(1) = (curvature(1) * v).transpose() + linearPart().row(1);
    }
    if (Emrys::wantsHessians(y))
    {
        Emrys::hessian(y, 0) = curvature(0);
        Emrys::hessian(y, 1) = curvature(1);
    }
};

template <typename Expansion>
void
expectQuadratic(Expansion const & expansion, Eigen::Vector3d const & mean, double tolerance)
{
    EXPECT_TRUE(expansion.value().isApprox(quadratic.template operator()<double>(mean), 1e-12));
    for (int k = 0; k < 2; ++k)
    {
        Eigen::RowVector3d const gradient = (curvature(k) * mean).transpose() + linearPart().row(k);
        EXPECT_LT((expansion.jacobian().row(k) - gradient).norm(), tolerance) << k;
        EXPECT_LT((expansion.hessian(k) - curvature(k)).norm(), tolerance) << k;
    }
}

}  // namespace

TEST(Hessians, AutoDiffOfAQuadraticIsExact)
{
    auto const x = makeInput();
    auto const expansion = Emrys::hessians(quadratic, x);
    static_assert(decltype(expansion)::HessiansMatrix::RowsAtCompileTime == 6);
    static_assert(decltype(expansion)::HessiansMatrix::ColsAtCompileTime == 3);
    EXPECT_EQ(Emrys::valueDimension(expansion.space()), 2);
    expectQuadratic(expansion, x.mean(), 1e-12);
}

TEST(Hessians, WrittenHessiansAreRead)
{
    auto const x = makeInput();
    auto const model =
        Emrys::measurementModel(writtenQuadratic, Emrys::writesHessians(), Emrys::outputSpace(Linear<2>{}));
    expectQuadratic(Emrys::hessians(model, x), x.mean(), 1e-12);
    // The same function serves a transform, which asks for no Hessians.
    auto const predicted = Emrys::transform(methods::linearized(), model, x);
    EXPECT_TRUE(predicted.mean().isApprox(quadratic.operator()<double>(x.mean()), 1e-12));
}

TEST(Hessians, FiniteDifferencesOfAQuadraticAgreeToRounding)
{
    auto const x = makeInput();
    expectQuadratic(Emrys::hessians(Emrys::finiteDifferences(), quadratic, x), x.mean(), 1e-6);
    // A function that is not generic is differenced when asked.
    auto const plain = [](Eigen::Vector3d const & v) {
        return quadratic.operator()<double>(v);
    };
    expectQuadratic(Emrys::hessians(Emrys::finiteDifferences(), plain, x), x.mean(), 1e-6);
    expectQuadratic(Emrys::hessians(Emrys::finiteDifferences(1e-3), plain, x), x.mean(), 1e-6);
}

TEST(Hessians, SigmaPointDifferencesOfAQuadraticAreExact)
{
    // The second differences along the root's columns and their sums are exact for a quadratic whatever the step
    // (Raitoharju et al. 2015, eq. 47), so only rounding separates them from the closed form.
    auto const x = makeInput();
    expectQuadratic(Emrys::hessians(Emrys::sigmaPointDifferences(), quadratic, x), x.mean(), 1e-9);
    expectQuadratic(Emrys::hessians(Emrys::sigmaPointDifferences(0.3), quadratic, x), x.mean(), 1e-9);
    expectQuadratic(Emrys::hessians(Emrys::sigmaPointDifferences(3.0), quadratic, x), x.mean(), 1e-9);
}

TEST(Hessians, SigmaPointDifferencesFindTheDirectionOfAnExponential)
{
    // Raitoharju et al. (2015), Table 1: y = exp(a^T x) under an identity covariance is curved along a alone, and
    // the principal eigenvector of L^T H L from the differences at the unscented points of alpha = 0.5, kappa = 0,
    // gamma = 0.5 sqrt(2), points within a degree of it on average over directions around the half circle, as the
    // paper's 0.8 degrees is an average; the worst is between the axes and their diagonals.
    auto const exponential = [](Eigen::Vector2d const & a) {
        return [a]<typename T>(auto const & x) {
            return Eigen::Matrix<T, 1, 1>{Eigen::numext::exp(a.cast<T>().dot(x))};
        };
    };
    double const gamma = 0.5 * std::sqrt(2.0);
    double total = 0;
    int const directions = 36;
    for (int k = 0; k < directions; ++k)
    {
        double const angle = (k + 0.5) * std::numbers::pi / directions;
        Eigen::Vector2d const a{std::cos(angle), std::sin(angle)};
        auto const x = GaussianParams<Linear<2>>{Eigen::Vector2d{0.3, -0.2}, Eigen::Matrix2d::Identity()};
        auto const expansion = Emrys::hessians(Emrys::sigmaPointDifferences(gamma), exponential(a), x);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> const eigen{Eigen::Matrix2d{expansion.hessian(0)}};
        Eigen::Vector2d const direction = eigen.eigenvectors().col(1);
        double const degrees = std::acos(std::min(1.0, std::abs(direction.dot(a)))) * 180 / std::numbers::pi;
        total += degrees;
    }
    EXPECT_LT(total / directions, 1.0);
}

namespace
{

struct Position : Linear<2>
{};

struct Offset : Linear<2>
{};

struct Gain : Linear<1>
{};

// g p . o, over three inputs read by tag.
auto const product = []<typename T>(auto const & inSpace, auto const & x) {
    auto const p = block<Position>(inSpace, x);
    auto const o = block<Offset>(inSpace, x);
    auto const g = block<Gain>(inSpace, x);
    return Eigen::Matrix<T, 1, 1>{g(0) * p.dot(o)};
};

auto const writtenProduct = [](auto const & inSpace, auto const &, auto const & x, auto & y) {
    Eigen::Vector2d const p = block<Position>(inSpace, x);
    Eigen::Vector2d const o = block<Offset>(inSpace, x);
    double const g = block<Gain>(inSpace, x)(0);
    Emrys::value(y) = Eigen::Matrix<double, 1, 1>{g * p.dot(o)};
    if (Emrys::wantsJacobians(y))
    {
        Emrys::jacobian(y) << g * o.transpose(), g * p.transpose(), p.dot(o);
    }
    if (Emrys::wantsHessians(y))
    {
        auto h = Emrys::hessian(y, 0);
        h.setZero();
        h.template block<2, 2>(0, 2) = g * Eigen::Matrix2d::Identity();
        h.template block<2, 2>(2, 0) = g * Eigen::Matrix2d::Identity();
        h.template block<2, 1>(0, 4) = o;
        h.template block<1, 2>(4, 0) = o.transpose();
        h.template block<2, 1>(2, 4) = p;
        h.template block<1, 2>(4, 2) = p.transpose();
    }
};

}  // namespace

TEST(Hessians, JointInputIsInTheOrderGiven)
{
    auto const position = GaussianParams<Position>{Eigen::Vector2d{1.0, 2.0}, Eigen::Matrix2d::Identity()};
    auto const offset = GaussianParams<Offset>{Eigen::Vector2d{-0.5, 3.0}, 0.25 * Eigen::Matrix2d::Identity()};
    double const gain = 1.5;
    auto const reads = Emrys::reads(Emrys::path<Position>, Emrys::path<Offset>, Emrys::path<Gain>);
    // The inputs in another order than reads(), with the gain sure: the joint input is (offset, position).
    auto expected = Eigen::Matrix4d{};
    expected << Eigen::Matrix2d::Zero(), gain * Eigen::Matrix2d::Identity(), gain * Eigen::Matrix2d::Identity(),
        Eigen::Matrix2d::Zero();
    auto expectedJacobian = Eigen::RowVector4d{};
    expectedJacobian << gain * position.mean().transpose(), gain * offset.mean().transpose();
    auto const sure = Emrys::sure<Gain>(Eigen::Matrix<double, 1, 1>{gain});

    auto const automatic = Emrys::hessians(product, reads, offset, position, sure);
    EXPECT_TRUE(automatic.hessian(0).isApprox(expected, 1e-12));
    EXPECT_TRUE(automatic.jacobian().isApprox(expectedJacobian, 1e-12));
    EXPECT_NEAR(automatic.value()(0), gain * position.mean().dot(offset.mean()), 1e-12);

    auto const model =
        Emrys::measurementModel(writtenProduct, Emrys::writesHessians(), reads, Emrys::outputSpace(Linear<1>{}));
    auto const written = Emrys::hessians(model, offset, position, sure);
    EXPECT_TRUE(written.hessian(0).isApprox(expected, 1e-12));
    EXPECT_TRUE(written.jacobian().isApprox(expectedJacobian, 1e-12));

    auto const differenced = Emrys::hessians(Emrys::finiteDifferences(), product, reads, offset, position, sure);
    EXPECT_LT((differenced.hessian(0) - expected).norm(), 1e-6);

    // The product is bilinear, so the differences at the joint input's sigma points are exact.
    auto const sigma = Emrys::hessians(Emrys::sigmaPointDifferences(), product, reads, offset, position, sure);
    EXPECT_LT((sigma.hessian(0) - expected).norm(), 1e-9);
    EXPECT_LT((sigma.jacobian() - expectedJacobian).norm(), 1e-9);
}

TEST(Hessians, RangeAndBearingMatchTheirClosedForms)
{
    auto const rangeBearing = []<typename T>(auto const & x) {
        return Eigen::Matrix<T, 2, 1>{Eigen::numext::sqrt(x.squaredNorm()), Eigen::numext::atan2(x(1), x(0))};
    };
    auto const x = GaussianParams<Linear<2>>{Eigen::Vector2d{3.0, 4.0}, 0.04 * Eigen::Matrix2d::Identity()};
    double const r = 5.0;
    Eigen::Vector2d const u = x.mean() / r;
    Eigen::Matrix2d const rangeHessian = (Eigen::Matrix2d::Identity() - u * u.transpose()) / r;
    // atan2(y, x): d/dx = -y / r^2, d/dy = x / r^2.
    double const px = x.mean()(0);
    double const py = x.mean()(1);
    double const r4 = r * r * r * r;
    auto bearingHessian = Eigen::Matrix2d{};
    bearingHessian << 2 * px * py / r4, (py * py - px * px) / r4, (py * py - px * px) / r4, -2 * px * py / r4;

    auto const automatic = Emrys::hessians(rangeBearing, x);
    EXPECT_TRUE(automatic.hessian(0).isApprox(rangeHessian, 1e-12));
    EXPECT_TRUE(automatic.hessian(1).isApprox(bearingHessian, 1e-12));

    auto const differenced = Emrys::hessians(Emrys::finiteDifferences(), rangeBearing, x);
    EXPECT_LT((differenced.hessian(0) - rangeHessian).norm(), 1e-6);
    EXPECT_LT((differenced.hessian(1) - bearingHessian).norm(), 1e-6);
}

TEST(Hessians, SecondOrderMeanOfAQuadraticIsTheUnscentedMean)
{
    auto const x = makeInput();
    auto const expansion = Emrys::hessians(quadratic, x);
    Eigen::Matrix3d const p = x.covariance().value();
    Eigen::Vector2d corrected = expansion.value();
    for (int k = 0; k < 2; ++k)
    {
        corrected(k) += 0.5 * (expansion.hessian(k) * p).trace();
    }
    auto const unscented = Emrys::transform(methods::unscented(), quadratic, x);
    EXPECT_TRUE(corrected.isApprox(unscented.mean(), 1e-12));
}
