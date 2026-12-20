// Linear measurement models ([linear-sensors], [placed-repetitions]) in every Gaussian form: the same posterior as the
// function H x over selected repetitions.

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
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::on;
using Emrys::onEach;
using Emrys::path;

namespace methods = Emrys::methods;
using namespace EmrysTest::LinearMeasurement;

namespace
{

// The landmarks \a seen, in that order, relative to the vehicle's position, by Columns that read
// each landmark listed into a repetition of the measurement.
template <typename Seen>
auto
makeRelativeTo(Seen const & seen)
{
    return measurementModel(
        affine(onEach(path<Landmarks>[seen], Eigen::Matrix2d::Identity()), on<Position>(-Eigen::Matrix2d::Identity())),
        additiveNoise(onEach<>(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), offsetNoise}))
    );
}

}  // namespace

// Columns that read each landmark of a list, or of a sequence, measure those landmarks in that
// order, and the measurement space they infer has the selection's count ([placed-repetitions]).
TEST(LinearMeasurement, RepeatsOverTheRepetitionsSelected)
{
    auto const prior = makeMap(4);
    {
        auto const [full, r] = handRelativeTo(4, {3, 1});
        expectHandUpdate(prior, makeRelativeTo(std::array{3, 1}), full, r, Eigen::Vector4d{0.5, -0.2, 1.1, 0.4});
    }
    {
        auto const [full, r] = handRelativeTo(4, {1, 2, 3});
        expectHandUpdate(prior, makeRelativeTo(Eigen::seqN(1, 3)), full, r, Eigen::VectorXd::LinSpaced(6, 0.5, -1.5));
    }

    // The square-root and information forms update through the same columns as the covariance form.
    auto const relative = makeRelativeTo(std::array{3, 1});
    Eigen::Vector4d const observed{0.5, -0.2, 1.1, 0.4};
    auto const expected = Emrys::update(prior, observe(methods::linearized(), relative, observed));
    ASSERT_TRUE(expected);
    auto const & reference = expected->branches[0].posterior;
    auto const still = Emrys::blockwise(Emrys::Constant<Position>{}, Emrys::Constant<Landmarks>{});
    auto const expectNear = [&](auto filter) {
        ASSERT_TRUE(filter.update(observe(methods::linearized(), relative, observed)));
        auto const gaussian = Emrys::toGaussian(filter.state());
        ASSERT_TRUE(gaussian);
        EXPECT_LT((gaussian->mean() - reference.mean()).norm(), 1e-9);
        EXPECT_LT((gaussian->covarianceLower() - reference.covarianceLower()).norm(), 1e-9);
    };
    expectNear(Emrys::SqrtKalmanFilter{still, Emrys::toSqrt(prior).value()});
    expectNear(Emrys::InfoFilter{still, Emrys::toInfo(prior).value()});
    expectNear(Emrys::SqrtInfoFilter{still, Emrys::toSqrtInfo(prior).value()});
}
