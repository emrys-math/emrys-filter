// The axes of the Gaussian mixture filter ([coverage]): over a heading on both sides of its seam and over a unit
// quaternion, whose update resets each component's covariance; and the Kalman filter and the Gaussian mixture filter
// over a space of unbounded run-time size, which equal the textbook arithmetic on dense matrices. Headers under test:
// Filters/MixtureFilter.h, Filters/KalmanFilter.h.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/AmmFilter.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Discrete.h>

#include "Filters/form_filters.h"
#include "relative_difference.h"
#include "Filters/filter_axes_problem.h"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <type_traits>
#include <vector>

using Emrys::additiveNoise;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::GaussianMixtureFilter;
using Emrys::GaussianMixtureParams;
using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::RadiansPi;
using Emrys::Repeated;

namespace methods = Emrys::methods;
namespace reductions = Emrys::reductions;
using namespace EmrysTest::FilterAxes;

namespace
{

struct Heading : RadiansPi<1>
{};

struct Rate : Linear<1>
{};

using Turning = Composite<Heading, Rate>;

GaussianParams<Turning>
makeTurning(double heading)
{
    return GaussianParams<Turning>{
        Turning{},
        Eigen::Vector2d{heading, 0.1},
        Eigen::Matrix2d{{0.2, 0.01}, {0.01, 0.05}}
    };
}

// A reading of the heading, by the difference around the circle.
template <typename Noise>
auto
makeHeadingFix(double z, Noise noise)
{
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            [](auto const & inSpace, auto const &, auto const & x) {
                return Emrys::block<Heading>(inSpace, x);
            },
            Emrys::reads(Emrys::path<Heading>),
            Emrys::outputSpace(Heading{}),
            additiveNoise(std::move(noise))
        ),
        Eigen::Matrix<double, 1, 1>{z}
    );
}

}  // namespace

// A mixture of two headings on either side of the seam at pi, measured near it, updates each component as the Kalman
// filter does, which takes the difference around the circle: Collapse leaves one posterior per prior with that
// posterior's mean, and Keep with two noise components leaves each posterior of each prior and noise component, whose
// mean wraps the same way. The weights are the priors' times their likelihoods.
TEST(FilterAxes, AGaussianMixtureFilterUpdatesComponentsOnBothSidesOfASeam)
{
    constexpr double pi = std::numbers::pi;
    auto const plainNoise =
        GaussianParams<Linear<1>>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.05}};
    auto robust = GaussianMixtureParams<Linear<1>>{1};
    robust.add(std::log(0.7), Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.05});
    robust.add(std::log(0.3), Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.8});
    double const z = pi - 0.05;

    auto prior = GaussianMixtureParams<Turning>{Turning{}};
    prior.add(std::log(0.5), makeTurning(pi - 0.2).mean(), makeTurning(pi - 0.2).covarianceLower());
    prior.add(std::log(0.5), makeTurning(-pi + 0.1).mean(), makeTurning(-pi + 0.1).covarianceLower());

    auto collapsing = GaussianMixtureFilter{ConstantVelocity<Heading, Rate>{0.01}, prior};
    auto const collapsed = collapsing.update(makeHeadingFix(z, plainNoise));
    ASSERT_TRUE(collapsed && collapsed->accepted);
    ASSERT_EQ(collapsing.state().size(), 2);
    auto weights = Eigen::Array2d{};
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        auto const alone = Emrys::update(prior[i].component, makeHeadingFix(z, plainNoise));
        ASSERT_TRUE(alone);
        auto const & posterior = alone->branches[0].posterior;
        EXPECT_NEAR((collapsing.state()[i].component.mean() - posterior.mean()).norm(), 0.0, 1e-12) << i;
        EXPECT_NEAR(
            (collapsing.state()[i].component.covarianceLower() - posterior.covarianceLower()).norm(),
            0.0,
            1e-12
        );
        EXPECT_GE(collapsing.state()[i].component.mean()(0), -pi);
        EXPECT_LT(collapsing.state()[i].component.mean()(0), pi);
        weights(i) = std::log(0.5) + alone->logLikelihood();
    }
    weights -= std::log(weights.exp().sum());
    EXPECT_NEAR(collapsing.state()[0].logWeight, weights(0), 1e-12);
    EXPECT_NEAR(collapsing.state()[1].logWeight, weights(1), 1e-12);

    auto keeping = GaussianMixtureFilter{ConstantVelocity<Heading, Rate>{0.01}, prior};
    auto const kept = keeping.update(makeHeadingFix(z, robust), reductions::keep());
    ASSERT_TRUE(kept && kept->accepted);
    ASSERT_EQ(keeping.state().size(), 4);
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        for (Eigen::Index j = 0; j < 2; ++j)
        {
            auto const noise = GaussianParams<Linear<1>>{
                Eigen::Matrix<double, 1, 1>::Zero(),
                Eigen::Matrix<double, 1, 1>{j == 0 ? 0.05 : 0.8}
            };
            auto const alone = Emrys::update(prior[i].component, makeHeadingFix(z, noise));
            ASSERT_TRUE(alone);
            auto const & component = keeping.state()[2 * i + j].component;
            EXPECT_NEAR((component.mean() - alone->branches[0].posterior.mean()).norm(), 0.0, 1e-12) << i << j;
            EXPECT_LT(std::abs(component.mean()(0)), pi);
        }
    }
}

// A mixture of attitudes updates each component as the Kalman filter does, including the reset of each component's
// covariance to the tangent space at the moved mean [covariance-reset]: over four propagations and updates, under
// Collapse, the components' means and covariances equal those of one Kalman filter per component, and the
// quaternions stay unit.
TEST(FilterAxes, AGaussianMixtureFilterResetsEachComponentOverAUnitQuaternion)
{
    using namespace EmrysTest::FormFilters;
    auto const first = makeAttitudeInitial();
    auto mean = first.mean();
    mean.tail<4>() += Eigen::Vector4d{1.0, -1.0, 0.2, 0.1};
    auto const second = GaussianParams<Motion>{mean, Eigen::MatrixXd{2.0 * first.covarianceLower()}};

    auto prior = GaussianMixtureParams<Motion>{Motion{}};
    prior.add(std::log(0.5), first.mean(), first.covarianceLower());
    prior.add(std::log(0.5), second.mean(), second.covarianceLower());
    auto mixture = GaussianMixtureFilter{makeAttitudeModel(), prior};
    auto firstFilter = KalmanFilter{makeAttitudeModel(), first};
    auto secondFilter = KalmanFilter{makeAttitudeModel(), second};
    for (int k = 1; k <= 4; ++k)
    {
        mixture.propagate(1.0);
        firstFilter.propagate(1.0);
        secondFilter.propagate(1.0);
        auto const updated = mixture.update(makeDirection(k));
        ASSERT_TRUE(updated && updated->accepted);
        ASSERT_TRUE(firstFilter.update(makeDirection(k)));
        ASSERT_TRUE(secondFilter.update(makeDirection(k)));
        EXPECT_NEAR((mixture.state()[0].component.mean() - firstFilter.state().mean()).norm(), 0.0, 1e-10) << k;
        EXPECT_NEAR((mixture.state()[1].component.mean() - secondFilter.state().mean()).norm(), 0.0, 1e-10) << k;
        EXPECT_NEAR(
            (mixture.state()[0].component.covarianceLower() - firstFilter.state().covarianceLower()).norm(),
            0.0,
            1e-10
        );
        EXPECT_NEAR(
            (mixture.state()[1].component.covarianceLower() - secondFilter.state().covarianceLower()).norm(),
            0.0,
            1e-10
        );
        EXPECT_NEAR(mixture.state()[0].component.mean().head<4>().norm(), 1.0, 1e-14);
    }
}

namespace
{

struct Landmark : Linear<2>
{};

// Any number of landmarks, the count chosen when the space is made.
struct Landmarks : Repeated<Landmark>
{
    using Repeated::Repeated;
};

using Map = Composite<Position, Landmarks>;

constexpr Eigen::Index landmarkCount = 3;

Map
makeMap()
{
    return Map{Position{}, Landmarks{Landmark{}, landmarkCount}};
}

// A vehicle at (1, 2) and landmarks about it, with every pair of coordinates correlated.
GaussianParams<Map>
makeMapPrior(double scale)
{
    Eigen::Index const n = 2 + 2 * landmarkCount;
    Eigen::VectorXd mean = Eigen::VectorXd::LinSpaced(n, 1.0, double(n));
    Eigen::MatrixXd cov = Eigen::MatrixXd::Constant(n, n, 0.1 * scale);
    cov.diagonal().array() += (1.0 + 0.1 * Eigen::ArrayXd::LinSpaced(n, 0.0, double(n - 1))) * scale;
    return GaussianParams<Map>{makeMap(), mean, cov};
}

auto
makeMapFix(Eigen::Vector2d const & z)
{
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
            additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), fixNoise<double>()})
        ),
        z
    );
}

}  // namespace

// A Kalman filter and a Gaussian mixture filter over a vehicle and landmarks counted when the space is made, whose
// size is known only at run time, propagate and update as the dense arithmetic does: the vehicle and the landmarks walk
// with density 0.2, and a fix of the vehicle's position corrects the landmarks through the correlation.
TEST(FilterAxes, FiltersRunOverASpaceOfUnboundedRunTimeSize)
{
    // The landmarks drift toward the origin by a tenth a second, with density 0.2 on each coordinate.
    auto const drift = Emrys::processModel(
        []<typename T>(auto const & x, double dt) {
            return Eigen::Matrix<T, Eigen::Dynamic, 1>{(1.0 - 0.1 * dt) * x};
        },
        Emrys::reads(Emrys::path<Landmarks>),
        Emrys::writes(Emrys::path<Landmarks>),
        Emrys::continuousNoise(0.2)
    );
    auto const model = Emrys::blockwise(Emrys::RandomWalk<Position>{0.2}, drift);
    auto const prior = makeMapPrior(1.0);
    Eigen::Index const n = prior.mean().size();
    ASSERT_EQ(n, 8);
    static_assert(Emrys::valueDimensionAtCompileTime<Map> == Eigen::Dynamic);

    auto filter = KalmanFilter{model, prior};
    auto mixture = [&] {
        auto components = GaussianMixtureParams<Map>{makeMap()};
        components.add(std::log(0.5), prior.mean(), prior.covarianceLower());
        components.add(std::log(0.5), prior.mean() + Eigen::VectorXd::Ones(n), makeMapPrior(2.0).covarianceLower());
        return GaussianMixtureFilter{model, components};
    }();

    Eigen::VectorXd mean = prior.mean();
    Eigen::MatrixXd cov = prior.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::MatrixXd h = Eigen::MatrixXd::Zero(2, n);
    h.leftCols<2>().setIdentity();
    for (int k = 1; k <= 3; ++k)
    {
        double const dt = 0.5;
        filter.propagate(dt);
        mixture.propagate(dt);
        Eigen::MatrixXd f = Eigen::MatrixXd::Identity(n, n);
        f.bottomRightCorner(n - 2, n - 2) *= 1.0 - 0.1 * dt;
        mean = f * mean;
        cov = f * cov * f.transpose() + 0.2 * dt * Eigen::MatrixXd::Identity(n, n);
        auto const z = Eigen::Vector2d{1.0 + 0.3 * k, 2.0 - 0.2 * k};
        ASSERT_TRUE(filter.update(makeMapFix(z)));
        ASSERT_TRUE(mixture.update(makeMapFix(z)));
        Eigen::MatrixXd const innovation = h * cov * h.transpose() + fixNoise<double>();
        Eigen::MatrixXd const gain = cov * h.transpose() * innovation.inverse();
        mean += gain * (z - h * mean);
        cov = (Eigen::MatrixXd::Identity(n, n) - gain * h) * cov;
        EXPECT_LT((filter.state().mean() - mean).norm(), 1e-10) << k;
        Eigen::MatrixXd const filtered = filter.state().covarianceLower().selfadjointView<Eigen::Lower>();
        EXPECT_LT((filtered - cov).norm(), 1e-10) << k;
    }
    EXPECT_EQ(mixture.state().size(), 2);
    EXPECT_EQ(mixture.state()[0].component.mean().size(), n);
    EXPECT_LT((mixture.state()[0].component.mean() - mean).norm(), 1e-10);
}
