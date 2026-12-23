// Allocation control [allocation] of the numerics beside the filters: the roots of a bounded covariance and solves
// with them, a transform marked for its second differences, hessians(), splitting by nonlinearity
// ([splitting-hooks]), a bearing by atan2Of() under automatic differentiation, the posterior Cramer-Rao bound's step,
// the closed-form divergences [divergences], and single draws with their log-densities and the Monte Carlo divergences
// under Sequential allocate nothing. Part of the allocation test target, built with EIGEN_RUNTIME_NO_MALLOC;
// allocation.cpp replaces the global operator new.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Divergence.h>
#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Filters/HiddenMarkovFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Smoothers/CategoricalHistory.h>
#include <EmrysFilter/Smoothers/FixedPointSmoother.h>
#include <EmrysFilter/Smoothers/GaussianHistory.h>
#include <EmrysFilter/Models/CramerRao.h>
#include <EmrysFilter/Models/Emission.h>
#include <EmrysFilter/Models/Hessians.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/NonlinearSplit.h>
#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include "Spaces/unit_quaternion.h"
#include "allocation.h"
#include "allocation_problem.h"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <random>
#include <type_traits>

using namespace EmrysTest::Allocation;

using Emrys::CategoricalParams;

namespace methods = Emrys::methods;
using namespace EmrysTest::AllocationCases;

// Every root of a bounded covariance allocates nothing: each of the library's axes, from the covariance and
// from a wide factor, the ridge, and a list with its report.
TEST(Allocation, RootsOfABoundedCovarianceAllocateNothing)
{
    namespace roots = Emrys::roots;
    using Bounded = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, 4, 4>;
    using Wide = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, 4, 8>;
    Wide factor = Wide::Zero(4, 6);
    factor.leftCols<4>() = Eigen::Matrix4d::Identity();
    factor(1, 0) = 0.5;
    factor(3, 5) = 0.25;
    Bounded const cov = factor * factor.transpose();
    Bounded semidefinite = cov;
    semidefinite.row(2).setZero();
    semidefinite.col(2).setZero();
    Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, 4, 1> const direction =
        Eigen::Vector4d{1.0, 2.0, 0.0, -1.0};
    double total = 0.0;
    expectStepsAllocateNothing([&](int /*k*/) {
        total += roots::squareRoot(roots::cholesky(roots::pivoted()), cov).sum();
        total += roots::squareRoot(roots::cholesky(roots::ridge<1.0, 1e-9>(), roots::pivoted()), semidefinite).sum();
        total += roots::squareRoot(roots::principal(), cov).sum();
        total += roots::squareRoot(roots::symmetric(), cov).sum();
        total += roots::squareRoot(roots::along(direction, roots::pivoted()), cov).sum();
        total += Emrys::internal::rootFromFactor(roots::cholesky(roots::pivoted()), factor).sum();
        total += Emrys::internal::rootFromFactor(roots::principal(), factor).sum();
        total += Emrys::internal::rootFromFactor(roots::along(direction, roots::pivoted()), factor).sum();
        total +=
            roots::squareRootWithReport(roots::cholesky(roots::ridge(), roots::pivoted()), semidefinite).root.sum();
    });
    EXPECT_TRUE(std::isfinite(total));
}

// A transform of the bounded state marked by withSecondDifferences() ([splitting-hooks]) allocates nothing under
// Unscented's points, an odd Gauss-Hermite grid's, and a rule spread along a direction, nor through the factored
// transform of a model that declares a block affine.
TEST(Allocation, SecondDifferencesAllocateNothing)
{
    namespace roots = Emrys::roots;
    GaussianParams<State> const state = makeInitial();
    auto const position = state.marginal<Position>();
    auto const velocity = state.marginal<Velocity>();
    auto const range = []<typename T>(auto const & x) {
        return Eigen::Matrix<T, 2, 1>{Eigen::numext::sqrt(T(x.squaredNorm() + 1.0)), x(0) * x(1)};
    };
    // Affine in the velocity given the position: the position's range times the velocity's sum.
    auto const scaled = []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
        auto y = Emrys::zeros<T>(outSpace);
        auto const p = Emrys::block<Position>(inSpace, x);
        y(0) = Eigen::numext::sqrt(T(p.squaredNorm() + 1.0)) * Emrys::block<Velocity>(inSpace, x).sum();
        return y;
    };
    auto const model = Emrys::measurementModel(
        scaled,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::outputSpace(Linear<1>{}),
        Emrys::affine(Emrys::path<Velocity>)
    );
    Eigen::Vector2d const d{1.0, -1.0};
    double total = 0.0;
    expectStepsAllocateNothing([&](int /*k*/) {
        total += Emrys::transform(methods::unscented(), range, Emrys::withSecondDifferences(position))
                     .secondDifferences()
                     .sum();
        total += Emrys::transform(methods::gaussHermite<3>(), range, Emrys::withSecondDifferences(position))
                     .secondDifferences()
                     .sum();
        total += Emrys::transform(
                     methods::spread(methods::unscented(), roots::along(d, roots::pivoted())),
                     range,
                     Emrys::withSecondDifferences(position)
        )
                     .secondDifferences()
                     .sum();
        auto const factored =
            Emrys::transform(methods::unscented(), model, Emrys::withSecondDifferences(position), velocity);
        total += factored.secondDifferences().sum() + factored.mixedSecondDifferences().sum();
    });
    EXPECT_TRUE(std::isfinite(total));
}

// hessians() ([splitting-hooks]) allocates nothing over bounded inputs, by automatic differentiation forward over
// forward, by finite differences, and from a function that writes its Hessians over two inputs read by tag.
TEST(Allocation, HessiansAllocateNothing)
{
    GaussianParams<State> const state = makeInitial();
    auto const position = state.marginal<Position>();
    auto const velocity = state.marginal<Velocity>();
    auto const range = []<typename T>(auto const & x) {
        return Eigen::Matrix<T, 2, 1>{Eigen::numext::sqrt(T(x.squaredNorm() + 1.0)), x(0) * x(1)};
    };
    auto const written = Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            auto const p = Emrys::block<Position>(inSpace, x);
            auto const v = Emrys::block<Velocity>(inSpace, x);
            Emrys::value(y)(0) = p.dot(v);
            if (Emrys::wantsJacobians(y))
            {
                Emrys::jacobian(y) << v.transpose(), p.transpose();
            }
            if (Emrys::wantsHessians(y))
            {
                auto h = Emrys::hessian(y, 0);
                h.setZero();
                h.template topRightCorner<2, 2>().setIdentity();
                h.template bottomLeftCorner<2, 2>().setIdentity();
            }
        },
        Emrys::writesHessians(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::outputSpace(Linear<1>{})
    );
    double total = 0.0;
    expectStepsAllocateNothing([&](int /*k*/) {
        total += Emrys::hessians(range, state).hessians().sum();
        total += Emrys::hessians(range, position).hessians().sum();
        total += Emrys::hessians(Emrys::finiteDifferences(), range, position).hessians().sum();
        total += Emrys::hessians(written, position, velocity).hessians().sum();
        total += Emrys::hessians(Emrys::sigmaPointDifferences(), range, position).hessians().sum();
    });
    EXPECT_TRUE(std::isfinite(total));
}

// A bearing by atan2Of() allocates nothing under automatic differentiation, where Eigen's atan2 of two AutoDiffScalar
// values returns derivatives of dynamic size: linearized over a fixed state and over a bounded one, whose dual numbers
// have a run-time number of derivatives, and its Hessians forward over forward over each.
TEST(Allocation, BearingsByAutomaticDifferentiationAllocateNothing)
{
    GaussianParams<State> const state = makeInitial();
    GaussianParams<BoundedState> const bounded = makeBoundedInitial();
    auto const bearing = []<typename T>(auto const & x) {
        return Eigen::Matrix<T, 1, 1>{Emrys::atan2Of<T>(x(1) + 1.0, x(0) + 2.0)};
    };
    double total = 0.0;
    expectStepsAllocateNothing([&](int /*k*/) {
        total += Emrys::transform(methods::linearized(), bearing, state).mean().sum();
        total += Emrys::transform(methods::linearized(), bearing, bounded).mean().sum();
        total += Emrys::hessians(bearing, state).hessians().sum();
        total += Emrys::hessians(bearing, bounded).hessians().sum();
    });
    EXPECT_TRUE(std::isfinite(total));
}

// A split by nonlinearity ([splitting-hooks]) allocates nothing on a bounded space where the mixture has room for the
// children: the Hessians at the sigma points, the eigendecomposition, the counts, and the children computed as they
// are read.
TEST(Allocation, SplittingByNonlinearityAllocatesNothing)
{
    using Plane = Linear<2>;
    auto const range = Emrys::measurementModel(
        []<typename T>(auto const & x) {
            return Eigen::Matrix<T, 1, 1>{Eigen::numext::sqrt(x.squaredNorm())};
        },
        Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{1.0})
    );
    auto const prior = GaussianParams<Plane>{Eigen::Vector2d{5.0, 0.0}, Eigen::Vector2d{1.0, 10.0}.asDiagonal()};
    auto const split = Emrys::upkeep::splitByNonlinearity(range, 0.25, 32);
    auto mixture = Emrys::GaussianMixtureParams<Plane>{Emrys::Capacity{32}};
    double total = 0.0;
    expectStepsAllocateNothing([&](int /*k*/) {
        auto const choice = Emrys::chooseSplit(prior, range, 0.25, 32).value();
        for (auto const & [logWeight, child] : Emrys::splitAlongRoot(prior, choice.root, choice.counts))
        {
            total += logWeight + child.mean().sum();
        }
        mixture.clear();
        mixture.add(0.0, prior);
        EXPECT_TRUE(split(mixture).value());
        total += double(mixture.size());
    });
    EXPECT_TRUE(std::isfinite(total));
}

// The root form's solve with its root ([linearization-forms]) allocates nothing on a bounded
// size, whether the root is a Cholesky factor, solved by triangular substitution, or a pivoted root of
// a semidefinite matrix or a principal root, solved by a pivoted LDLT of S S^T.
TEST(Allocation, SolvesWithARootAllocateNothing)
{
    namespace roots = Emrys::roots;
    using Bounded = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, 4, 4>;
    using Whitened = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, 4, 2>;
    Bounded cov = Bounded::Identity(4, 4);
    cov(1, 0) = 0.5;
    cov(0, 1) = 0.5;
    Bounded semidefinite = cov;
    semidefinite.row(2).setZero();
    semidefinite.col(2).setZero();
    Whitened whitened = Whitened::Ones(4, 2);
    whitened.row(2).setZero();
    Bounded const lower = roots::squareRoot(roots::cholesky(), cov).value();
    Bounded const pivoted = roots::squareRoot(roots::pivoted(), semidefinite);
    Bounded const principal = roots::squareRoot(roots::principal(), cov);
    double total = 0.0;
    expectStepsAllocateNothing([&](int /*k*/) {
        total += Emrys::internal::solveWithRoot<Whitened>(lower, whitened).sum();
        total += Emrys::internal::solveWithRoot<Whitened>(pivoted, whitened).sum();
        total += Emrys::internal::solveWithRoot<Whitened>(principal, whitened).sum();
    });
    EXPECT_TRUE(std::isfinite(total));
}

// The posterior Cramér-Rao bound ([cramer-rao-bound]) steps over three truths held in a fixed-size
// matrix without allocating: by the model's transition, and through a position fix at each truth.
TEST(Allocation, PosteriorCramerRaoBoundStepsWithoutAllocating)
{
    auto bound = Emrys::PosteriorCramerRaoBound<State>::create(makeInitial()).value();
    auto truths = Eigen::Matrix<double, 4, 3>{};
    truths << 0.0, 1.0, -2.0,  //
        0.0, 0.5, 1.0,         //
        1.0, 0.0, 0.5,         //
        0.5, 1.0, -0.5;
    expectStepsAllocateNothing([&](int) {
        static_cast<void>(bound.propagate(makeModel(), truths, timeStep));
        EXPECT_TRUE(bound.update(truths, makeFixModel()));
        static_cast<void>(bound.covariance());
    });
}

// The closed-form divergences [divergences] are sized by the space, so on a bounded one they allocate
// nothing at all, the ground metric's singular-value decomposition included, nor between two forms,
// such as an information form's density and a square-root form's, and neither does the
// collapse bracket of a mixture, which factorizes one fixed-size covariance and loops over the
// components. The mixture allocates its components when built, before the steps.
TEST(Allocation, ClosedFormDivergencesAllocateNothing)
{
    GaussianParams<State> const p = makeInitial();
    GaussianParams<State> q = makeInitial();
    q.setMean(Vector4{1.0, -0.5, 0.8, 0.7});
    auto const pDensity = p.toDensity();
    auto const qDensity = q.toDensity();
    ASSERT_TRUE(pDensity && qDensity);
    auto const pInfo = Emrys::toInfo(p).value();
    auto const qSqrt = Emrys::toSqrt(q).value();
    auto const pInfoDensity = pInfo.toDensity();
    auto const qSqrtDensity = qSqrt.toDensity();
    ASSERT_TRUE(pInfoDensity && qSqrtDensity);
    auto metric = Emrys::GroundMetric{State{}};
    metric.combine<Position, Velocity>(2.0);
    metric.scale<Velocity>(0);
    auto const firstWeights = CategoricalParams<Mode>::fromWeights(Mode{}, Vector4{0.4, 0.3, 0.2, 0.1});
    auto const secondWeights = CategoricalParams<Mode>::fromWeights(Mode{}, Vector4{0.1, 0.2, 0.3, 0.4});
    auto const first = firstWeights.toDensity().value();
    auto const second = secondWeights.toDensity().value();
    auto mixtureParams = Emrys::GaussianMixtureParams<State>{State{}};
    mixtureParams.add(std::log(0.4), p.mean(), p.covarianceLower());
    mixtureParams.add(std::log(0.6), q.mean(), q.covarianceLower());
    auto const mixture = mixtureParams.toDensity();
    ASSERT_TRUE(mixture);
    double total = 0;
    expectStepsAllocateNothing([&](int) {
        auto const bounds = Emrys::kullbackLeiblerCollapseBounds(*mixture);
        total += bounds.lower + bounds.upper;
        total += Emrys::kullbackLeibler(*pDensity, *qDensity) + Emrys::bhattacharyya(*pDensity, *qDensity)
               + Emrys::hellinger(*pDensity, *qDensity) + Emrys::wasserstein(*pDensity, *qDensity)
               + Emrys::wasserstein(*pDensity, *qDensity, metric) + Emrys::expectedSquaredError(p, q.mean(), metric)
               + Emrys::kullbackLeibler(first, second) + Emrys::hellinger(first, second)
               + Emrys::jensenShannon(first, second);
        total += Emrys::kullbackLeibler(*pInfoDensity, *qSqrtDensity)
               + Emrys::bhattacharyya(*pInfoDensity, *qSqrtDensity)
               + Emrys::wasserstein(*qSqrtDensity, *pInfoDensity, metric);
    });
    EXPECT_GT(total, 0);
}

// On a bounded space a draw with its log-density, from a Gaussian or a mixture, allocates nothing,
// and so do the Monte Carlo divergences under Sequential, which take their draws one at a time and
// add each term to a running mean [allocation]. The mixture allocates its components when built,
// before the steps.
TEST(Allocation, SingleDrawsAndMonteCarloDivergencesAllocateNothing)
{
    GaussianParams<State> const p = makeInitial();
    GaussianParams<State> q = makeInitial();
    q.setMean(Vector4{1.0, -0.5, 0.8, 0.7});
    auto mixtureParams = Emrys::GaussianMixtureParams<State>{State{}};
    mixtureParams.add(std::log(0.4), p.mean(), p.covarianceLower());
    mixtureParams.add(std::log(0.6), q.mean(), q.covarianceLower());
    auto const pDensity = p.toDensity();
    auto const qDensity = q.toDensity();
    auto const mixture = mixtureParams.toDensity();
    ASSERT_TRUE(pDensity && qDensity && mixture);
    auto const method = Emrys::MonteCarlo{200};
    auto rng = std::mt19937_64{11};
    double total = 0;
    expectStepsAllocateNothing([&](int) {
        total += Emrys::drawSampleWithLogDensity(*pDensity, rng).logDensity
               + Emrys::drawSampleWithLogDensity(*mixture, rng).logDensity;
        total += Emrys::kullbackLeibler(method, *mixture, *qDensity, rng).value
               + Emrys::bhattacharyya(method, *pDensity, *qDensity, rng).value
               + Emrys::hellinger(method, *mixture, *pDensity, rng).value
               + Emrys::jensenShannon(method, *mixture, *qDensity, rng).value;
    });
    EXPECT_TRUE(std::isfinite(total));
}
