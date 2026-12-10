// The axes of the Gaussian, mixture, and multiple-model filters that their other tests run on one point of each
// ([coverage]): the information and square-root information forms, the Gaussian mixture filter, the IMM filter, and the
// AMM filter in float, each tracking the double filter to float rounding; the AMM filter and the IMM filter over
// square-root components, which equal the covariance form; the Gaussian mixture filter over a heading on both
// sides of its seam and over a unit quaternion, whose update resets each component's covariance; and the Kalman filter
// and the Gaussian mixture filter over a space of unbounded run-time size, which equal the textbook arithmetic on dense
// matrices. Headers under test: Filters/InfoFilter.h, Filters/SqrtInfoFilter.h, Filters/MixtureFilter.h,
// Filters/ImmFilter.h, Filters/AmmFilter.h, Filters/KalmanFilter.h.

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

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <type_traits>
#include <vector>

using Emrys::additiveNoise;
using Emrys::byMode;
using Emrys::CategoricalParams;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::ContinuousTimeMarkovChain;
using Emrys::GaussianMixtureFilter;
using Emrys::GaussianMixtureParams;
using Emrys::GaussianParams;
using Emrys::HybridParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::Named;
using Emrys::RadiansPi;
using Emrys::Repeated;
using Emrys::SqrtGaussianParams;
using Emrys::toGaussian;
using Emrys::toInfo;
using Emrys::toSqrt;
using Emrys::toSqrtInfo;
using Emrys::when;

namespace methods = Emrys::methods;
namespace reductions = Emrys::reductions;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

using State = Composite<Position, Velocity>;

struct Calm
{};

struct Rough
{};

struct Pace : Named<Calm, Rough>
{};

template <typename Scalar>
using Vector4 = Eigen::Matrix<Scalar, 4, 1>;

template <typename Scalar>
using Matrix4 = Eigen::Matrix<Scalar, 4, 4>;

template <typename Scalar>
using Vector2 = Eigen::Matrix<Scalar, 2, 1>;

template <typename Scalar>
using Matrix2 = Eigen::Matrix<Scalar, 2, 2>;

template <typename Scalar>
auto
makeModel(double density = 0.1)
{
    return ConstantVelocity<Position, Velocity, Scalar>{Scalar(density)};
}

template <typename Scalar>
GaussianParams<State, Scalar>
makeGaussian(Vector4<Scalar> const & mean, double spread = 1.0)
{
    Matrix4<Scalar> cov = Matrix4<Scalar>::Zero();
    cov.diagonal() << Scalar(4), Scalar(4), Scalar(1), Scalar(1);
    cov(0, 2) = cov(2, 0) = Scalar(1.2);
    return {State{}, mean, Scalar(spread) * cov};
}

template <typename Scalar>
Matrix2<Scalar>
fixNoise()
{
    return Matrix2<Scalar>{{Scalar(1), Scalar(0.2)}, {Scalar(0.2), Scalar(0.8)}};
}

// A position fix with Gaussian noise.
template <typename Scalar>
auto
makeFix(Vector2<Scalar> const & z)
{
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Matrix2<Scalar>::Identity())),
            additiveNoise(GaussianParams<Linear<2>, Scalar>{Vector2<Scalar>::Zero(), fixNoise<Scalar>()})
        ),
        z
    );
}

// A position fix whose noise is inlier or outlier, a memoryless mixture.
template <typename Scalar>
auto
makeRobustFix(Vector2<Scalar> const & z)
{
    auto noise = GaussianMixtureParams<Linear<2>, Scalar>{2};
    noise.add(std::log(Scalar(0.8)), Vector2<Scalar>::Zero(), fixNoise<Scalar>());
    noise.add(std::log(Scalar(0.2)), Vector2<Scalar>{Scalar(2), Scalar(-1)}, Scalar(16) * fixNoise<Scalar>());
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Matrix2<Scalar>::Identity())),
            additiveNoise(std::move(noise))
        ),
        z
    );
}

// The position the target is observed at on step k.
template <typename Scalar>
Vector2<Scalar>
observedAt(int k)
{
    return Vector2<Scalar>{Scalar(0.4 * k + 0.1), Scalar(0.2 * k - 0.1)};
}

template <typename Scalar>
Vector4<Scalar>
firstMean()
{
    return Vector4<Scalar>{Scalar(0), Scalar(0), Scalar(1), Scalar(0.5)};
}

template <typename Scalar>
Vector4<Scalar>
secondMean()
{
    return Vector4<Scalar>{Scalar(1), Scalar(-1), Scalar(0.5), Scalar(1)};
}

// Whether a's mean and covariance are within \a bound of b's, relative to their size (relative_difference.h).
template <typename Scalar, typename Other>
void
expectSameMoments(GaussianParams<State, Scalar> const & a, GaussianParams<State, Other> const & b, double bound)
{
    EXPECT_LE(EmrysTest::relativeDifference(a.mean(), b.mean()), bound);
    EXPECT_LE(EmrysTest::relativeDifference(a.covarianceLower(), b.covarianceLower()), bound);
}

}  // namespace

// The information and square-root information filters in float follow the covariance form in double through ten
// propagations and updates: the means, the covariances formed from the information, and the log-likelihoods agree to
// 3e-6 relative to their size (relative_difference.h), where the worst seen is 3.1e-7, about three times float's
// epsilon, and a wrong step of either form is of order one.
TEST(FilterAxes, TheInformationFormsTrackTheCovarianceFormInFloat)
{
    auto reference = KalmanFilter{makeModel<double>(), makeGaussian<double>(firstMean<double>())};
    auto info = Emrys::InfoFilter{makeModel<float>(), toInfo(makeGaussian<float>(firstMean<float>())).value()};
    auto rootInfo =
        Emrys::SqrtInfoFilter{makeModel<float>(), toSqrtInfo(makeGaussian<float>(firstMean<float>())).value()};
    static_assert(std::is_same_v<decltype(info)::Scalar, float>);
    static_assert(std::is_same_v<decltype(rootInfo)::Scalar, float>);
    double const infoBound = 3e-6;
    for (int k = 1; k <= 10; ++k)
    {
        reference.propagate(1.0);
        ASSERT_TRUE(info.propagate(1.0));
        ASSERT_TRUE(rootInfo.propagate(1.0));
        auto const expected = reference.update(makeFix<double>(observedAt<double>(k)));
        auto const fromInfo = info.update(makeFix<float>(observedAt<float>(k)));
        auto const fromRoot = rootInfo.update(makeFix<float>(observedAt<float>(k)));
        ASSERT_TRUE(expected && fromInfo && fromRoot);
        EXPECT_TRUE(fromInfo->accepted && fromRoot->accepted);
        EXPECT_LE(EmrysTest::relativeDifference(fromInfo->logLikelihood(), expected->logLikelihood()), infoBound) << k;
        EXPECT_LE(EmrysTest::relativeDifference(fromRoot->logLikelihood(), expected->logLikelihood()), infoBound) << k;
        expectSameMoments(toGaussian(info.state()).value(), reference.state(), infoBound);
        expectSameMoments(toGaussian(rootInfo.state()).value(), reference.state(), infoBound);
    }
}

// A Gaussian mixture filter in float follows the double one through a propagation and an update under Collapse, under
// Keep with mixture noise, and under a Gate: the components, log-weights, and log-likelihood agree to 4e-6 relative to
// their size, where the worst seen is 4.1e-7, and a wrong reweighting or reduction is of order one.
TEST(FilterAxes, AGaussianMixtureFilterTracksTheDoubleFilterInFloat)
{
    auto const run = []<typename Scalar>(Scalar, auto const & policy) {
        auto mixture = GaussianMixtureParams<State, Scalar>{State{}};
        mixture.add(
            std::log(Scalar(0.6)),
            firstMean<Scalar>(),
            makeGaussian<Scalar>(firstMean<Scalar>()).covarianceLower()
        );
        mixture.add(
            std::log(Scalar(0.4)),
            secondMean<Scalar>(),
            makeGaussian<Scalar>(secondMean<Scalar>(), 2.0).covarianceLower()
        );
        auto filter = GaussianMixtureFilter{makeModel<Scalar>(), mixture};
        filter.propagate(1.0);
        auto const updated = filter.update(makeRobustFix<Scalar>(observedAt<Scalar>(2)), policy);
        EXPECT_TRUE(updated && updated->accepted);
        return std::pair{filter.state(), updated->logLikelihood()};
    };
    double const mixtureBound = 4e-6;
    auto const expectSameMixtures = [&](auto const & policy) {
        auto const [exact, exactEvidence] = run(0.0, policy);
        auto const [rounded, roundedEvidence] = run(0.0F, policy);
        ASSERT_EQ(rounded.size(), exact.size());
        for (Eigen::Index i = 0; i < exact.size(); ++i)
        {
            EXPECT_LE(EmrysTest::relativeDifference(rounded[i].logWeight, exact[i].logWeight), mixtureBound) << i;
            expectSameMoments(rounded[i].component, exact[i].component, mixtureBound);
        }
        EXPECT_LE(EmrysTest::relativeDifference(roundedEvidence, exactEvidence), mixtureBound);
    };
    expectSameMixtures(reductions::collapse());
    expectSameMixtures(reductions::keep());
    expectSameMixtures(reductions::gate(0.99));
}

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

namespace
{

template <typename Scalar>
auto
makePace(double calm = 0.01, double rough = 4.0)
{
    return byMode<Pace>(
        when<Calm>(ConstantVelocity<Position, Velocity, Scalar>{Scalar(calm)}),
        when<Rough>(ConstantVelocity<Position, Velocity, Scalar>{Scalar(rough)})
    );
}

template <typename Scalar>
auto
makePaceModes()
{
    return CategoricalParams<Pace, Scalar>::fromWeights(Pace{}, Eigen::Array<Scalar, 2, 1>{Scalar(0.7), Scalar(0.3)});
}

template <typename Scalar>
auto
makePaceHybrid()
{
    return HybridParams{
        makePaceModes<Scalar>(),
        std::vector<GaussianParams<State, Scalar>>{
            makeGaussian<Scalar>(firstMean<Scalar>()),
            makeGaussian<Scalar>(secondMean<Scalar>(), 2.0)
        }
    };
}

template <typename Scalar>
auto
makePaceRoots()
{
    return HybridParams{
        makePaceModes<Scalar>(),
        std::vector<SqrtGaussianParams<State, Scalar>>{
            toSqrt(makeGaussian<Scalar>(firstMean<Scalar>())).value(),
            toSqrt(makeGaussian<Scalar>(secondMean<Scalar>(), 2.0)).value()
        }
    };
}

// Whether two IMM or AMM states agree in their mode probabilities and each mode's moments, within \a bound relative
// to their size.
template <typename A, typename B>
void
expectSameHybrids(A const & a, B const & b, double bound)
{
    for (Eigen::Index m = 0; m < 2; ++m)
    {
        EXPECT_LE(
            EmrysTest::relativeDifference(
                a.modes().toDensity().value().probability(m),
                b.modes().toDensity().value().probability(m)
            ),
            bound
        );
        expectSameMoments(toGaussian(a.conditional(m)).value(), toGaussian(b.conditional(m)).value(), bound);
    }
}

}  // namespace

// An IMM filter and an AMM filter in float follow the double ones through eight propagations and updates, in the
// covariance form and in the square-root form, and the square-root form follows the covariance form in double to
// rounding: the mode probabilities, the modes' moments, and the log-likelihoods agree, in float to 5e-6 relative to
// their size, where the worst seen is 4.5e-7 and a wrong mixing or mode update is of order one, and in the square-root
// form to 1e-10.
TEST(FilterAxes, ImmAndAmmFiltersTrackTheDoubleFiltersInFloatAndInRootForm)
{
    auto const chain = [](auto scalar) {
        return ContinuousTimeMarkovChain<Pace, decltype(scalar)>::persistent(decltype(scalar)(0.2));
    };
    auto exact = Emrys::ImmFilter{chain(0.0), makePace<double>(), makePaceHybrid<double>()};
    auto rounded = Emrys::ImmFilter{chain(0.0F), makePace<float>(), makePaceHybrid<float>()};
    auto roots = Emrys::ImmFilter{chain(0.0), makePace<double>(), makePaceRoots<double>()};
    auto roundedRoots = Emrys::ImmFilter{chain(0.0F), makePace<float>(), makePaceRoots<float>()};
    auto autonomous = Emrys::AmmFilter{makePace<double>(), makePaceHybrid<double>()};
    auto autonomousFloat = Emrys::AmmFilter{makePace<float>(), makePaceHybrid<float>()};
    auto autonomousRoots = Emrys::AmmFilter{makePace<double>(), makePaceRoots<double>()};
    auto autonomousRoundedRoots = Emrys::AmmFilter{makePace<float>(), makePaceRoots<float>()};
    static_assert(std::is_same_v<decltype(rounded)::Scalar, float>);
    static_assert(std::is_same_v<decltype(autonomousFloat)::Scalar, float>);
    static_assert(std::is_same_v<
                  std::remove_cvref_t<decltype(roundedRoots.state().conditional(0))>,
                  SqrtGaussianParams<State, float>>);

    double const immBound = 5e-6;
    for (int k = 1; k <= 8; ++k)
    {
        exact.propagate(1.0);
        rounded.propagate(1.0);
        ASSERT_TRUE(roots.propagate(1.0));
        ASSERT_TRUE(roundedRoots.propagate(1.0));
        autonomous.propagate(1.0);
        autonomousFloat.propagate(1.0);
        ASSERT_TRUE(autonomousRoots.propagate(1.0));
        ASSERT_TRUE(autonomousRoundedRoots.propagate(1.0));
        auto const fix = makeFix<double>(observedAt<double>(k));
        auto const floatFix = makeFix<float>(observedAt<float>(k));
        auto const expected = exact.update(fix);
        auto const fromFloat = rounded.update(floatFix);
        auto const fromRoots = roots.update(fix);
        auto const fromFloatRoots = roundedRoots.update(floatFix);
        auto const autonomousExpected = autonomous.update(fix);
        auto const autonomousFromFloat = autonomousFloat.update(floatFix);
        auto const autonomousFromRoots = autonomousRoots.update(fix);
        auto const autonomousFromFloatRoots = autonomousRoundedRoots.update(floatFix);
        ASSERT_TRUE(expected && fromFloat && fromRoots && fromFloatRoots);
        ASSERT_TRUE(autonomousExpected && autonomousFromFloat && autonomousFromRoots && autonomousFromFloatRoots);
        EXPECT_LE(EmrysTest::relativeDifference(fromFloat->logLikelihood(), expected->logLikelihood()), immBound) << k;
        EXPECT_NEAR(fromRoots->logLikelihood(), expected->logLikelihood(), 1e-10) << k;
        EXPECT_LE(EmrysTest::relativeDifference(fromFloatRoots->logLikelihood(), expected->logLikelihood()), immBound)
            << k;
        EXPECT_LE(
            EmrysTest::relativeDifference(autonomousFromFloat->logLikelihood(), autonomousExpected->logLikelihood()),
            immBound
        ) << k;
        EXPECT_NEAR(autonomousFromRoots->logLikelihood(), autonomousExpected->logLikelihood(), 1e-10) << k;
        EXPECT_LE(
            EmrysTest::relativeDifference(
                autonomousFromFloatRoots->logLikelihood(),
                autonomousExpected->logLikelihood()
            ),
            immBound
        ) << k;
        expectSameHybrids(rounded.state(), exact.state(), immBound);
        expectSameHybrids(roots.state(), exact.state(), 1e-10);
        expectSameHybrids(roundedRoots.state(), exact.state(), immBound);
        expectSameHybrids(autonomousFloat.state(), autonomous.state(), immBound);
        expectSameHybrids(autonomousRoots.state(), autonomous.state(), 1e-10);
        expectSameHybrids(autonomousRoundedRoots.state(), autonomous.state(), immBound);
    }
}
