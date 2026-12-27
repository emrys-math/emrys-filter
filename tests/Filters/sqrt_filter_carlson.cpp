// updates::Carlson in the square-root form (decisions.md [covariance-update-forms], [gaussian-forms]): given to a
// measurement of a SqrtKalmanFilter it changes how the root is updated and not the posterior, so the filter equals the
// covariance form in double under each kind of method, with correlated, diagonal, and singular noise, and behind a
// gate. An update that cannot be made leaves the state. Attitudes, considered blocks, and Rao-Blackwellized filters are
// in sqrt_filter_carlson_blocks.cpp, and the rounding in float in sqrt_filter_carlson_rounding.cpp. Header under test:
// Models/FormSteps.h.

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"

#include <limits>

using Emrys::additiveNoise;
using Emrys::GaussianError;
using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::SqrtKalmanFilter;
using Emrys::toSqrt;

namespace methods = Emrys::methods;
namespace reductions = Emrys::reductions;
namespace updates = Emrys::updates;
namespace forms = EmrysTest::FormFilters;

namespace
{

using forms::Vector4;

// The root of a filter's state is lower triangular with no negative entry on its diagonal.
template <typename Filter>
void
expectLowerRoot(Filter const & filter)
{
    auto const & root = filter.state().root();
    EXPECT_TRUE(root.template triangularView<Eigen::StrictlyUpper>().toDenseMatrix().isZero(0.0));
    EXPECT_TRUE((root.diagonal().array() >= 0.0).all());
}

// A fix of the position, with noise given as a covariance, dense or diagonal by type.
template <typename Noise, typename... Args>
auto
observePosition(Eigen::Vector2d const & z, Noise const & noise, Args const &... args)
{
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            [](auto const & inSpace, auto const &, auto const & x) {
                return Emrys::block<forms::Position>(inSpace, x);
            },
            Emrys::reads(Emrys::path<forms::Position>),
            additiveNoise(noise)
        ),
        z,
        args...
    );
}

}  // namespace

// Over a run of fixes with correlated noise and of ranges and bearings, by a linearized, a sigma-point, and an iterated
// method, the filter's states, NIS, and log-likelihoods are those of the covariance form, whose sigma points spread
// from the same axes.
TEST(SqrtFilterCarlson, MatchesTheCovarianceFormUnderEachMethod)
{
    auto const check = [](auto const & method) {
        auto prior = forms::makeInitial();
        prior.setMean(Vector4{3.0, 1.0, 1.0, 0.5});
        auto kalman = KalmanFilter{forms::makeModel(), prior};
        auto root = SqrtKalmanFilter{forms::makeModel(), toSqrt(prior).value()};
        auto const same = forms::spreadAsIn<Emrys::SqrtGaussianParams<forms::State>>(method);
        for (int k = 1; k <= 5; ++k)
        {
            kalman.propagate(forms::timeStep);
            ASSERT_TRUE(root.propagate(forms::timeStep));
            Eigen::Vector2d const z = forms::rangeBearingAt(k);
            auto const expected = kalman.update(forms::makeRangeBearing(z, same));
            auto const actual = root.update(forms::makeRangeBearing(z, method, updates::carlson()));
            ASSERT_TRUE(expected && actual);
            EXPECT_NEAR(actual->branches[0].nis(), expected->branches[0].nis(), 1e-8);
            EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), 1e-8);
            forms::expectSameState(root.state(), kalman.state(), 1e-8);

            Eigen::Vector2d const fix = forms::fixAt(k) + Eigen::Vector2d{3.0, 1.0};
            ASSERT_TRUE(kalman.update(observePosition(fix, forms::fixNoise)));
            ASSERT_TRUE(root.update(observePosition(fix, forms::fixNoise, updates::carlson())));
            forms::expectSameState(root.state(), kalman.state(), 1e-8);
            expectLowerRoot(root);
        }
    };
    auto const iterate = Emrys::IteratedOptions<>{.tolerance = 1e-12, .maxIterations = 20};
    check(methods::linearized());
    check(methods::cubature());
    check(methods::iterated(methods::linearized(), iterate));
}

// A noise diagonal by type, the same noise dense, one with a noiseless reading, and a correlated one of rank one with
// an exact zero pivot, give the covariance form's update, and the innovation reports its covariance.
TEST(SqrtFilterCarlson, TakesDiagonalAndSingularNoise)
{
    auto const z = Eigen::Vector2d{0.5, 0.2};
    auto const check = [&](auto const & noise) {
        auto kalman = KalmanFilter{forms::makeModel(), forms::makeInitial()};
        auto root = SqrtKalmanFilter{forms::makeModel(), toSqrt(forms::makeInitial()).value()};
        auto const expected = kalman.update(observePosition(z, noise));
        auto const actual = root.update(observePosition(z, noise, updates::carlson()));
        ASSERT_TRUE(expected && actual);
        EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), 1e-12);
        Eigen::Matrix2d const difference =
            actual->branches[0].innovation.covarianceLower() - expected->branches[0].innovation.covarianceLower();
        EXPECT_TRUE(Eigen::Matrix2d{difference.triangularView<Eigen::Lower>()}.isZero(1e-12));
        forms::expectSameState(root.state(), kalman.state(), 1e-12);
        expectLowerRoot(root);
    };
    auto const variances = Eigen::Vector2d{0.3, 0.7};
    check(variances.asDiagonal());
    check(Eigen::Matrix2d{variances.asDiagonal()});
    check(Eigen::Vector2d{0.3, 0.0}.asDiagonal().toDenseMatrix().eval());
    check(Eigen::Matrix2d{Eigen::Matrix2d::Ones()});
}

// A gate refuses a far fix before the state is written, and takes a near one.
TEST(SqrtFilterCarlson, AGateDecidesBeforeTheStateIsWritten)
{
    auto kalman = KalmanFilter{forms::makeModel(), forms::makeInitial()};
    auto root = SqrtKalmanFilter{forms::makeModel(), toSqrt(forms::makeInitial()).value()};
    auto const before = root.state();
    auto const gate = reductions::gate(0.99);
    auto const refused =
        root.update(observePosition(Eigen::Vector2d{40.0, 0.5}, forms::fixNoise, updates::carlson()), gate);
    ASSERT_TRUE(refused);
    EXPECT_FALSE(refused->accepted);
    EXPECT_EQ(root.state().mean(), before.mean());
    EXPECT_EQ(root.state().root(), before.root());

    auto const near = Eigen::Vector2d{0.5, 0.2};
    auto const taken = root.update(observePosition(near, forms::fixNoise, updates::carlson()), gate);
    ASSERT_TRUE(taken && kalman.update(observePosition(near, forms::fixNoise)));
    EXPECT_TRUE(taken->accepted);
    forms::expectSameState(root.state(), kalman.state(), 1e-12);
}

// An update that cannot be made returns its error and leaves the state: a noise that is not positive semidefinite,
// diagonal or correlated, or not finite; a second noiseless reading of a coordinate the first leaves without variance,
// which fails after the first has folded in; and a reading so steep that its innovation's variance is not finite.
TEST(SqrtFilterCarlson, AnUpdateThatCannotBeMadeLeavesTheState)
{
    auto root = SqrtKalmanFilter{forms::makeModel(), toSqrt(forms::makeInitial()).value()};
    auto const before = root.state();
    auto const z = Eigen::Vector2d{0.5, 0.2};
    auto const expectError = [&](auto const & measurement, GaussianError error) {
        auto const updated = root.update(measurement);
        ASSERT_FALSE(updated);
        EXPECT_EQ(updated.error(), error);
        EXPECT_EQ(root.state().mean(), before.mean());
        EXPECT_EQ(root.state().root(), before.root());
    };
    double const nan = std::numeric_limits<double>::quiet_NaN();
    auto const carlson = updates::carlson();
    auto const indefinite = Eigen::Matrix2d{{1.0, 2.0}, {2.0, 1.0}};
    expectError(observePosition(z, indefinite, carlson), GaussianError::NotPositiveDefinite);
    expectError(
        observePosition(z, Eigen::Vector2d{1.0, -1.0}.asDiagonal().toDenseMatrix().eval(), carlson),
        GaussianError::NotPositiveDefinite
    );
    expectError(
        observePosition(z, Eigen::Vector2d{1.0, nan}.asDiagonal().toDenseMatrix().eval(), carlson),
        GaussianError::NonFinite
    );
    // The rows of S below the first have a zero there, so the first scalar leaves a column that is exactly zero.
    auto const through = [&](Eigen::Matrix<double, 2, 4> const & rows, Eigen::Matrix2d const & noise) {
        return observe(
            methods::linearized(),
            Emrys::measurementModel(
                Emrys::affine(rows),
                additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), noise})
            ),
            z,
            carlson
        );
    };
    Eigen::Matrix<double, 2, 4> const twice{{1.0, 0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0}};
    expectError(through(twice, Eigen::Matrix2d::Zero()), GaussianError::NotPositiveDefinite);
    Eigen::Matrix<double, 2, 4> const steep{{1.0, 0.0, 0.0, 0.0}, {0.0, 1e200, 0.0, 0.0}};
    expectError(through(steep, Eigen::Matrix2d::Identity()), GaussianError::NonFinite);
}
