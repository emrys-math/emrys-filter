// The rounding of the square-root form's two updates and of the U-D form's in float (decisions.md
// [covariance-update-forms], [gaussian-forms]): updates::Carlson keeps the posterior of precise measurements to
// rounding where the array update's error grows with the prior's spread, but for the order of the coordinates in which
// an entry of its root cancels. Headers under test: Core/CarlsonUpdate.h, Models/FormSteps.h, Models/UdSteps.h.

#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include "relative_difference.h"

using Emrys::additiveNoise;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::SqrtKalmanFilter;
using Emrys::toSqrt;
using Emrys::toUd;
using Emrys::UdKalmanFilter;

namespace methods = Emrys::methods;
namespace updates = Emrys::updates;

namespace
{

// A state of N coordinates that does not move.
template <int N>
struct Still : Linear<N>
{};

// The relative difference of the covariance in float from the one in double, after each form's updates.
struct FloatErrors
{
    double array;    // SqrtKalmanFilter's own update
    double carlson;  // under updates::Carlson
    double ud;       // UdKalmanFilter
};

// Updates a prior of sigma^2 I by a scalar measurement of unit variance through each row of rows in turn, in float by
// each form, and in double by the information form in plain Eigen, P^-1 = I / sigma^2 + sum of a a^T, which adds terms
// that are not negative.
template <int M, int N>
FloatErrors
floatErrors(Eigen::Matrix<float, M, N> const & rows, float sigma)
{
    using Space = Still<N>;
    using Covariance = Eigen::Matrix<double, N, N>;
    using Reading = Eigen::Matrix<float, 1, 1>;
    auto const model = Emrys::RandomWalk<Space, float>{0.0F};
    auto const prior = GaussianParams<Space, float>{
        Eigen::Matrix<float, N, 1>::Zero(),
        Eigen::Matrix<float, N, N>{sigma * sigma * Eigen::Matrix<float, N, N>::Identity()}
    };
    auto array = SqrtKalmanFilter{model, toSqrt(prior).value()};
    auto carlson = SqrtKalmanFilter{model, toSqrt(prior).value()};
    auto ud = UdKalmanFilter{model, toUd(prior).value()};
    Covariance information = Covariance::Identity() / (double(sigma) * double(sigma));
    for (Eigen::Index i = 0; i < M; ++i)
    {
        Eigen::Matrix<float, 1, N> const row = rows.row(i);
        auto const reading = Emrys::measurementModel(
            Emrys::affine(row),
            additiveNoise(GaussianParams<Linear<1>, float>{Reading::Zero(), Reading::Identity()})
        );
        auto const z = Reading{1.0F};
        EXPECT_TRUE(array.update(observe(methods::linearized(), reading, z)));
        EXPECT_TRUE(carlson.update(observe(methods::linearized(), reading, z, updates::carlson())));
        EXPECT_TRUE(ud.update(observe(methods::linearized(), reading, z)));
        information += row.template cast<double>().transpose() * row.template cast<double>();
    }
    Covariance const exact = information.llt().solve(Covariance::Identity());
    return {
        EmrysTest::relativeDifference(*array.state().covariance(), exact),
        EmrysTest::relativeDifference(*carlson.state().covariance(), exact),
        EmrysTest::relativeDifference(*ud.state().covariance(), exact)
    };
}

}  // namespace

// Four scalar measurements of unit variance that determine a state of four coordinates, in float, from priors of
// standard deviation 1e2, 1e3, and 1e4. The array update's error grows in proportion to the prior's spread, since its
// reflections round relative to the prior's root; Carlson's and the U-D form's stay at rounding. The bounds are set
// from a port of each update to float32: the array's error there is above 1e-6 at 1e2 and grows tenfold with each prior
// but for a factor of three, and the other two stay below 3e-6.
TEST(SqrtFilterCarlsonRounding, KeepsThePosteriorInFloatWhereTheArrayLosesIt)
{
    Eigen::Matrix<float, 4, 4> const rows{
        {1.0F, 0.4F, -0.7F, 0.3F},
        {-0.5F, 1.2F, 0.6F, 0.8F},
        {0.9F, -0.3F, 1.1F, -0.4F},
        {0.2F, 0.7F, -0.6F, 1.3F}
    };
    double array = 0.0;
    for (float const sigma : {1e2F, 1e3F, 1e4F})
    {
        auto const errors = floatErrors(rows, sigma);
        EXPECT_LE(errors.carlson, 3e-6) << "sigma " << sigma;
        EXPECT_LE(errors.ud, 3e-6) << "sigma " << sigma;
        EXPECT_GT(errors.array, 3.0 * array) << "sigma " << sigma;
        EXPECT_LT(errors.array, double(sigma) * 1e-6) << "sigma " << sigma;
        array = errors.array;
    }
    EXPECT_GT(array, 1e-4);
}

// The example of Thornton (1976), Section 2.6: a pair of standard deviation 1e4 measured through (1, 1e-4) and (1, 1)
// with unit variance. In the order the source gives, the second measurement cancels two entries of about 7e3 in a row
// of the lower-triangular root, and Carlson's update loses the digits the array loses; with the coordinates exchanged
// it keeps the posterior to rounding. The U-D form, whose factor is upper triangular, does the reverse, and the array
// loses them in both orders. The bounds are about ten times the errors of a port of each update to float32: 3.5e-4,
// 1.9e-4, and 3.7e-8 in the source's order, and 2.6e-4, 7.6e-8, and 9.3e-5 in the other, for the array, Carlson's, and
// the U-D form.
TEST(SqrtFilterCarlsonRounding, ThorntonsExampleDependsOnTheOrderOfTheCoordinates)
{
    auto const asGiven = floatErrors(Eigen::Matrix<float, 2, 2>{{1.0F, 1e-4F}, {1.0F, 1.0F}}, 1e4F);
    EXPECT_LE(asGiven.array, 4e-3);
    EXPECT_LE(asGiven.carlson, 2e-3);
    EXPECT_LE(asGiven.ud, 4e-7);
    EXPECT_GT(asGiven.carlson, 10.0 * asGiven.ud);

    auto const exchanged = floatErrors(Eigen::Matrix<float, 2, 2>{{1e-4F, 1.0F}, {1.0F, 1.0F}}, 1e4F);
    EXPECT_LE(exchanged.array, 3e-3);
    EXPECT_LE(exchanged.carlson, 8e-7);
    EXPECT_LE(exchanged.ud, 1e-3);
    EXPECT_GT(exchanged.ud, 10.0 * exchanged.carlson);
    EXPECT_GT(exchanged.array, 10.0 * exchanged.carlson);
}
