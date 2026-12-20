// methods::spread() of Models/Methods.h ([sigma-point-axes]): a rule spread by the default axes is the
// rule; along(d) puts the first pair of points on the line through the mean along d; the axes leave a linear
// function's moments alone and move a nonlinear one's; and the axes of the user's own in tests/user_axes.h spread a
// transform's points. A spread rule as an update's method, and as the method an Iterated relinearizes, is in
// spread_updates.cpp. That each form spreads from its own axes when a rule names none is in sqrt_filter_unscented.cpp,
// info_filter_sigma_points.cpp, ud_filter_methods.cpp, and iterated_forms.cpp, whose Kalman tolerances are rounding.

#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include <cmath>
#include <vector>
#include "user_axes.h"
#include "Models/iterated_problem.h"

namespace methods = Emrys::methods;
namespace roots = Emrys::roots;

using Emrys::withCross;

namespace
{

using Three = Emrys::Linear<3>;

[[nodiscard]] Emrys::GaussianParams<Three>
makeInput()
{
    Eigen::Matrix3d a;
    a << 1.0, 0.0, 0.0, 0.6, 0.8, 0.0, -0.3, 0.5, 0.7;
    return {Eigen::Vector3d{1.0, -0.5, 2.0}, (a * a.transpose()).eval()};
}

// A function bent enough that the moments of a sigma-point rule depend on its root.
Eigen::Vector2d
bent(Eigen::Vector3d const & x)
{
    return Eigen::Vector2d{std::sin(x(0)) * x(1), std::exp(0.3 * x(2)) + x(0) * x(0) * x(0)};
}

// An affine function, whose moments every root gives exactly.
Eigen::Vector2d
affine(Eigen::Vector3d const & x)
{
    return Eigen::Vector2d{x(0) - 2.0 * x(1) + 0.5, 3.0 * x(2) + x(1)};
}

template <typename A, typename B>
[[nodiscard]] double
distance(A const & a, B const & b)
{
    return (a.output().mean() - b.output().mean()).norm()
         + (a.output().covarianceLower() - b.output().covarianceLower()).norm()
         + (a.crossCovariance() - b.crossCovariance()).norm();
}

}  // namespace

TEST(Spread, ByTheDefaultAxesIsTheRule)
{
    auto const x = makeInput();
    auto const check = [&](auto const & rule) {
        auto const plain = Emrys::transform(rule, bent, withCross(x));
        auto const spread =
            Emrys::transform(methods::spread(rule, roots::cholesky(roots::pivoted())), bent, withCross(x));
        EXPECT_EQ(distance(plain, spread), 0.0);
    };
    check(methods::cubature());
    check(methods::unscented());
    check(methods::sphericalSimplex());
    check(methods::gaussHermite<3>());
}

TEST(Spread, AlongPutsTheFirstPairOnTheLineThroughTheMean)
{
    auto const x = makeInput();
    Eigen::Vector3d const d{1.0, 1.0, -0.5};
    std::vector<Eigen::Vector3d> seen;
    auto const record = [&](Eigen::Vector3d const & v) {
        seen.push_back(v);
        return bent(v);
    };
    [[maybe_unused]] auto const moments =
        Emrys::transform(methods::spread(methods::cubature(), roots::along(d, roots::pivoted())), record, withCross(x));
    ASSERT_EQ(seen.size(), 6U);
    // The cubature rule's plus points come first, its first at mu + sqrt(3) s_1.
    double const length = std::sqrt(3.0) * d.norm() / std::sqrt(d.dot(x.covarianceLower().llt().solve(d)));
    Eigen::Vector3d const first = seen[0] - x.mean();
    Eigen::Vector3d const opposite = seen[3] - x.mean();
    EXPECT_LE((first - length * d.normalized()).norm(), 1e-12);
    EXPECT_LE((opposite + length * d.normalized()).norm(), 1e-12);
}

TEST(Spread, TheAxesMoveANonlinearFunctionsMomentsAndNotAnAffineOnes)
{
    auto const x = makeInput();
    auto const check = [&](auto const & axes) {
        auto const spread = methods::spread(methods::cubature(), axes);
        EXPECT_LE(
            distance(
                Emrys::transform(spread, affine, withCross(x)),
                Emrys::transform(methods::cubature(), affine, withCross(x))
            ),
            1e-12
        );
        EXPECT_GT(
            distance(
                Emrys::transform(spread, bent, withCross(x)),
                Emrys::transform(methods::cubature(), bent, withCross(x))
            ),
            1e-6
        );
    };
    check(roots::principal());
    check(roots::symmetric());
    check(roots::along(Eigen::Vector3d{0.0, 1.0, 1.0}, roots::pivoted()));
    check(roots::withFallbacks(EmrysTest::ReversedCholesky{}, roots::pivoted()));
}
