// The U-D Kalman filter (decisions.md [filters-and-recursions], [gaussian-forms]): UdKalmanFilter deduces its types
// and runs the Kalman recursion's steps on the factors U and D. On a measurement far more precise than the prior,
// in double and, as the example of Thornton (1976), in float, it stays positive definite where the covariance form
// does not, beside SqrtKalmanFilter. It equals KalmanFilter on a measurement with more outputs than the state has
// differences, with correlated noise and with a noiseless reading. A gate rejects before the state is written, and
// an update whose innovation has no variance or whose noise has no factorization fails with the state unchanged, as
// does one whose later scalar has no variance after its first has folded into the factors.
// A process noise of deficient rank propagates as the Kalman filter's does. Its agreement with KalmanFilter under
// each method is in ud_filter_methods.cpp, and on an attitude in ud_filter_attitude.cpp and
// ud_filter_returned_jacobian.cpp. Headers under test: Filters/UdKalmanFilter.h and Models/UdSteps.h.

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Models/UdSteps.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "Filters/ud_filter.h"
#include "relative_difference.h"

#include <expected>
#include <limits>
#include <tuple>
#include <type_traits>

using namespace EmrysTest::FormFilters;

using EmrysTest::UdFilters::expectFactors;

using Emrys::FixedStepModel;
using Emrys::GaussianError;
using Emrys::KalmanFilter;
using Emrys::SqrtKalmanFilter;
using Emrys::toSqrt;
using Emrys::toUd;
using Emrys::UdGaussianParams;
using Emrys::UdKalmanFilter;

namespace methods = Emrys::methods;
namespace reductions = Emrys::reductions;

namespace
{

// A state of two coordinates that does not move, in the scalar given, for the example of Thornton (1976).
struct Pair : Linear<2>
{};

// A caller's upkeep on any state, counting its calls; it changes nothing.
struct Count
{
    int * calls;

    template <typename State_>
    [[nodiscard]] std::expected<bool, Emrys::NumericError>
    operator()(State_ &) const
    {
        ++*calls;
        return false;
    }
};

// The scalar measurement z = a x + v of the pair, with unit variance.
template <typename Scalar>
auto
observeRow(Eigen::Matrix<Scalar, 1, 2> const & a, Scalar z)
{
    using Reading = Linear<1>;
    return observe(
        methods::linearized(),
        measurementModel(
            Emrys::affine(a),
            additiveNoise(
                GaussianParams<Reading, Scalar>{
                    Eigen::Matrix<Scalar, 1, 1>::Zero(),
                    Eigen::Matrix<Scalar, 1, 1>::Identity()
                }
            )
        ),
        Eigen::Matrix<Scalar, 1, 1>{z}
    );
}

}  // namespace

// The deduction guides pick the space, model, and method, with a fixed-step model's own, which keeps the root of
// its noise; the state is the form; the initial factors are those of the Gaussian's covariance; and a filter given
// an upkeep, after the state or after a method, deduces it and runs it in maintain().
TEST(UdFilter, DeducesItsTypesAndHoldsItsParts)
{
    auto filter = UdKalmanFilter{makeModel(), toUd(makeInitial()).value()};
    static_assert(std::is_same_v<decltype(filter), UdKalmanFilter<State, decltype(makeModel()), methods::Linearized>>);
    static_assert(std::is_same_v<decltype(filter)::StateType, UdGaussianParams<State>>);
    auto const unscented = UdKalmanFilter{makeModel(), toUd(makeInitial()).value(), methods::unscented<0.5>()};
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(unscented.method())>, methods::Unscented<0.5>>);
    auto const factors = Emrys::udFactorize(makeInitial().covarianceLower());
    ASSERT_TRUE(factors);
    EXPECT_EQ(filter.state().unitUpper(), factors->unitUpper);
    EXPECT_EQ(filter.state().diagonal(), factors->diagonal);

    auto const fixed = FixedStepModel{makeModel(), State{}, timeStep, methods::unscented()};
    auto fixedFilter = UdKalmanFilter{fixed, toUd(makeInitial()).value()};
    static_assert(std::is_same_v<decltype(fixedFilter)::MethodType, methods::Unscented<>>);
    static_assert(std::remove_cvref_t<decltype(fixedFilter.model())>::HoldsNoiseRoot);

    int calls = 0;
    auto kept = UdKalmanFilter{makeModel(), toUd(makeInitial()).value(), Count{&calls}};
    static_assert(std::is_same_v<decltype(kept)::UpkeepType, Count>);
    static_assert(std::is_same_v<decltype(kept)::MethodType, methods::Linearized>);
    auto keptByMethod = UdKalmanFilter{makeModel(), toUd(makeInitial()).value(), methods::unscented(), Count{&calls}};
    static_assert(std::is_same_v<decltype(keptByMethod)::UpkeepType, Count>);
    static_assert(std::is_same_v<decltype(keptByMethod)::MethodType, methods::Unscented<>>);
    EXPECT_TRUE(kept.maintain().has_value());
    EXPECT_TRUE(keptByMethod.maintain().has_value());
    EXPECT_EQ(calls, 2);
}

// A fix with variance 1e-12 on a prior with variance 1e6, the example of [covariance-update-forms]: the covariance
// form's standard update subtracts to a posterior variance of exactly zero, so the Gaussian has no density, while
// the U-D form keeps the posterior variance at 1e-12, as the square-root form beside it does, and has a density.
TEST(UdFilter, StaysPositiveDefiniteWhereTheCovarianceFormCannot)
{
    Matrix4 cov = Matrix4::Identity();
    cov(0, 0) = cov(1, 1) = 1e6;
    auto const prior = GaussianParams<State>{State{}, Vector4::Zero(), cov};
    Eigen::Matrix2d const precise = 1e-12 * Eigen::Matrix2d::Identity();
    auto const z = Eigen::Vector2d{3.0, -2.0};

    auto kalman = KalmanFilter{makeModel(), prior};
    ASSERT_TRUE(kalman.update(makeFix<Position>(z, methods::linearized(), precise)));
    EXPECT_EQ(kalman.state().covarianceLower()(0, 0), 0.0);
    EXPECT_EQ(kalman.state().toDensity().error(), GaussianError::NotPositiveDefinite);

    auto ud = UdKalmanFilter{makeModel(), toUd(prior).value()};
    ASSERT_TRUE(ud.update(makeFix<Position>(z, methods::linearized(), precise)));
    EXPECT_NEAR(ud.state().covariance().value()(0, 0), 1e-12, 1e-15);
    EXPECT_TRUE(ud.state().toDensity().has_value());
    EXPECT_TRUE(ud.state().mean().head<2>().isApprox(z, 1e-12));

    auto root = SqrtKalmanFilter{makeModel(), toSqrt(prior).value()};
    ASSERT_TRUE(root.update(makeFix<Position>(z, methods::linearized(), precise)));
    EXPECT_TRUE(root.state().toDensity().has_value());
    EXPECT_TRUE(ud.state().covariance()->isApprox(*root.state().covariance(), 1e-9));
}

// The example of Thornton (1976), Section 2.6, Eqs. (2.81) and (2.82), in float, through the filters: the prior
// covariance is sigma^2 I with sigma = 1 / epsilon, the measurements are z_1 = x_1 + epsilon x_2 + nu_1 and
// z_2 = x_1 + x_2 + nu_2 with unit variances, and epsilon is small enough that 1 + epsilon^2 rounds to 1. The
// covariance form in float loses the variance of x_1 at the first measurement, where the exact one is about 2, and
// after the second its state has no density. The U-D form in float, and the square-root form beside it, keep a
// density after each measurement. The U-D form follows the covariance form in double: the worst relative
// difference seen (relative_difference.h) is 1.3e-8 in the covariance, 3.3e-8 in the mean, and less in the
// log-likelihood, and the bound is ten times the worst. The square-root form's covariance is further from it,
// 3.5e-4 at worst, since its array loses the unit noise beside a root of 1e4; its bound is ten times that too.
TEST(UdFilter, ThorntonsExampleInFloatStaysPositiveDefiniteWhereTheCovarianceFormDoesNot)
{
    float const epsilon = 1e-4F;
    ASSERT_EQ(1.0F + epsilon * epsilon, 1.0F);
    float const sigma = 1.0F / epsilon;
    Eigen::Matrix<float, 2, 2> const rows{{1.0F, epsilon}, {1.0F, 1.0F}};
    Eigen::Vector2f const readings{3.0F, -1.0F};
    auto const model = Emrys::RandomWalk<Pair, float>{0.0F};
    auto const exactModel = Emrys::RandomWalk<Pair>{0.0};
    Eigen::Matrix2f const cov = sigma * sigma * Eigen::Matrix2f::Identity();
    auto const prior = GaussianParams<Pair, float>{Eigen::Vector2f::Zero(), cov};
    auto const exactPrior = GaussianParams<Pair>{Eigen::Vector2d::Zero(), cov.cast<double>()};

    auto exact = KalmanFilter{exactModel, exactPrior};
    auto kalman = KalmanFilter{model, prior};
    auto ud = UdKalmanFilter{model, toUd(prior).value()};
    auto root = SqrtKalmanFilter{model, toSqrt(prior).value()};
    static_assert(std::is_same_v<decltype(ud)::Scalar, float>);
    double const bound = 4e-7;
    double const rootBound = 4e-3;
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        Eigen::Matrix<float, 1, 2> const row = rows.row(i);
        Eigen::Matrix<double, 1, 2> const exactRow = row.cast<double>();
        auto const expected = exact.update(observeRow<double>(exactRow, double(readings(i))));
        ASSERT_TRUE(expected);
        std::ignore = kalman.update(observeRow<float>(row, readings(i)));
        auto const fromUd = ud.update(observeRow<float>(row, readings(i)));
        auto const fromRoot = root.update(observeRow<float>(row, readings(i)));
        ASSERT_TRUE(fromUd && fromRoot);

        ASSERT_TRUE(ud.state().toDensity().has_value());
        ASSERT_TRUE(root.state().toDensity().has_value());
        Eigen::Matrix2d const exactCov = exact.state().covarianceLower().selfadjointView<Eigen::Lower>();
        EXPECT_LE(EmrysTest::relativeDifference(*ud.state().covariance(), exactCov), bound)
            << EmrysTest::relativeDifference(*ud.state().covariance(), exactCov);
        EXPECT_LE(EmrysTest::relativeDifference(*root.state().covariance(), exactCov), rootBound)
            << EmrysTest::relativeDifference(*root.state().covariance(), exactCov);
        EXPECT_LE(EmrysTest::relativeDifference(ud.state().mean(), exact.state().mean()), bound)
            << EmrysTest::relativeDifference(ud.state().mean(), exact.state().mean());
        EXPECT_LE(EmrysTest::relativeDifference(fromUd->logLikelihood(), expected->logLikelihood()), bound)
            << EmrysTest::relativeDifference(fromUd->logLikelihood(), expected->logLikelihood());
        if (i == 0)
        {
            EXPECT_NEAR(exactCov(0, 0), 2.0, 1e-3);
            EXPECT_LE(kalman.state().covarianceLower()(0, 0), 0.0F);
        }
    }
    EXPECT_EQ(kalman.state().toDensity().error(), GaussianError::NotPositiveDefinite);
}

// A measurement with more outputs than the state has differences, six readings of the whole state through a dense
// matrix, folds into the U-D form as the Kalman filter updates: with a correlated noise, which the update makes
// diagonal by its factors, and with one reading noiseless, whose pivot in those factors is exactly zero and whose
// scalar update has no noise.
TEST(UdFilter, MoreOutputsThanDifferencesMatchTheKalmanFilter)
{
    using Readings = Linear<6>;
    using Vector6 = Eigen::Matrix<double, 6, 1>;
    using Matrix6 = Eigen::Matrix<double, 6, 6>;
    Eigen::Matrix<double, 6, 4> const a{
        {1.0, 0.0, 0.5, 0.0},
        {0.0, 1.0, 0.0, -0.3},
        {0.7, 0.2, 0.0, 0.0},
        {0.0, 0.0, 1.0, 0.4},
        {-0.2, 0.9, 0.0, 1.0},
        {0.3, 0.3, 0.3, 0.3}
    };
    Eigen::Matrix<double, 6, 3> const
        shape{{0.5, 0.1, 0.0}, {0.2, 0.4, 0.1}, {0.0, 0.3, 0.6}, {-0.1, 0.0, 0.2}, {0.3, -0.2, 0.0}, {0.0, 0.1, 0.4}};
    Matrix6 const correlated = shape * shape.transpose() + 0.2 * Matrix6::Identity();
    Matrix6 semidefinite = correlated;
    semidefinite.row(2).setZero();
    semidefinite.col(2).setZero();
    for (Matrix6 const & r : {correlated, semidefinite})
    {
        auto const model = measurementModel(
            [a]<typename T>(auto const &, auto const &, auto const & x) {
                Eigen::Matrix<T, 6, 1> y = a.template cast<T>() * x;
                return y;
            },
            outputSpace(Readings{}),
            additiveNoise(GaussianParams<Readings>{Vector6::Zero(), r})
        );
        auto kalman = KalmanFilter{makeModel(), makeInitial()};
        auto ud = UdKalmanFilter{makeModel(), toUd(makeInitial()).value()};
        for (int k = 1; k <= 4; ++k)
        {
            kalman.propagate(timeStep);
            ASSERT_TRUE(ud.propagate(timeStep));
            Vector6 const z = a * Vector4{fixAt(k)(0), fixAt(k)(1), 1.0, 0.5} + 0.1 * Vector6::Constant(double(k));
            auto const expected = kalman.update(observe(methods::linearized(), model, z));
            auto const actual = ud.update(observe(methods::linearized(), model, z));
            ASSERT_TRUE(expected && actual);
            EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), 1e-9);
            EXPECT_NEAR(actual->branches[0].nis(), expected->branches[0].nis(), 1e-9);
            expectSameState(ud.state(), kalman.state(), 1e-9);
            expectFactors(ud);
        }
    }
}

// A fix far from the propagation is rejected by a gate before the state is written: the factors and the mean are
// the ones before, bit for bit, and the NIS and log-likelihood reported are the covariance form's. A fix near it
// passes the gate and leaves the state Collapse leaves.
TEST(UdFilter, AGateDecidesBeforeTheStateIsWritten)
{
    auto reference = KalmanFilter{makeModel(), makeInitial()};
    reference.propagate(timeStep);
    auto filter = UdKalmanFilter{makeModel(), toUd(makeInitial()).value()};
    ASSERT_TRUE(filter.propagate(timeStep));
    auto const before = filter.state();

    auto const far = makeFix(Eigen::Vector2d{40.0, 0.5});
    auto const collapsed = reference.update(far);
    ASSERT_TRUE(collapsed);
    for (auto const & gated :
         {filter.update(far, reductions::gate(0.99)), filter.update(far, reductions::gate(0.99, reductions::select()))})
    {
        ASSERT_TRUE(gated);
        EXPECT_FALSE(gated->accepted);
        EXPECT_NEAR(gated->branches[0].nis(), collapsed->branches[0].nis(), 1e-9);
        EXPECT_NEAR(gated->logLikelihood(), collapsed->logLikelihood(), 1e-9);
        EXPECT_TRUE(filter.state().mean() == before.mean());
        EXPECT_TRUE(filter.state().unitUpper() == before.unitUpper());
        EXPECT_TRUE(filter.state().diagonal() == before.diagonal());
    }

    auto plain = filter;
    auto const near = makeFix(fixAt(1));
    auto const passed = filter.update(near, reductions::gate(0.99));
    auto const direct = plain.update(near);
    ASSERT_TRUE(passed && direct);
    EXPECT_TRUE(passed->accepted);
    // The gate's NIS is summed over the update's scalars; the plain update keeps none, so its Innovation computes
    // the NIS from S when asked (#123). The two agree to rounding.
    EXPECT_NEAR(passed->branches[0].nis(), direct->branches[0].nis(), 1e-12 * direct->branches[0].nis());
    EXPECT_TRUE(filter.state().unitUpper() == plain.state().unitUpper());
    EXPECT_TRUE(filter.state().diagonal() == plain.state().diagonal());
}

// A noiseless fix of a position the state knows exactly has an innovation with no variance, and a noise that is
// not positive semidefinite has no factorization, whether diagonal, which the update takes as its own factors, or
// correlated, which it factorizes: each update fails with NotPositiveDefinite, or NonFinite for a NaN variance, and
// leaves the state as it was. A
// noiseless fix of an uncertain position is taken, and leaves the position with no variance, as the covariance form
// computes.
TEST(UdFilter, AnUpdateThatCannotBeMadeLeavesTheState)
{
    auto const z = Eigen::Vector2d{0.5, 0.2};
    Eigen::Matrix2d const none = Eigen::Matrix2d::Zero();
    auto const noiseless = makeFix(z, methods::linearized(), none);

    auto filter = UdKalmanFilter{makeModel(), toUd(makeInitial()).value()};
    auto kalman = KalmanFilter{makeModel(), makeInitial()};
    auto const expected = kalman.update(noiseless);
    auto const taken = filter.update(noiseless);
    ASSERT_TRUE(expected && taken);
    EXPECT_NEAR(taken->logLikelihood(), expected->logLikelihood(), 1e-12);
    expectSameState(filter.state(), kalman.state(), 1e-12);
    EXPECT_TRUE(filter.state().mean().head<2>().isApprox(z, 1e-15));
    Eigen::Matrix2d const fixed = filter.state().covariance()->topLeftCorner<2, 2>();
    EXPECT_TRUE(fixed.isZero(1e-15));
    EXPECT_EQ(filter.state().toDensity().error(), GaussianError::NotPositiveDefinite);

    auto const before = filter.state();
    EXPECT_EQ(filter.update(noiseless).error(), GaussianError::NotPositiveDefinite);
    Eigen::Matrix2d const indefinite = -100.0 * Eigen::Matrix2d::Identity();
    EXPECT_EQ(filter.update(makeFix(z, methods::linearized(), indefinite)).error(), GaussianError::NotPositiveDefinite);
    Eigen::Matrix2d const correlated{{1.0, 2.0}, {2.0, 1.0}};
    EXPECT_EQ(filter.update(makeFix(z, methods::linearized(), correlated)).error(), GaussianError::NotPositiveDefinite);
    EXPECT_EQ(
        filter.update(makeFix(z, methods::iterated(methods::linearized()), indefinite)).error(),
        GaussianError::NotPositiveDefinite
    );
    // The unscented transform's innovation covariance, factorized as U and D, fails as well.
    auto const unscentedIndefinite = filter.update(makeFix(z, methods::unscented(), indefinite));
    ASSERT_FALSE(unscentedIndefinite);
    EXPECT_EQ(unscentedIndefinite.error(), GaussianError::NotPositiveDefinite);
    // A diagonal noise's variances are the update's own factors, checked as a factorization checks its pivots.
    auto const diagonalFix = [&](Eigen::Vector2d const & variances) {
        auto const read = [](auto const & inSpace, auto const &, auto const & x) {
            return block<Position>(inSpace, x);
        };
        return observe(
            methods::linearized(),
            measurementModel(read, reads(path<Position>), additiveNoise(variances.asDiagonal())),
            z
        );
    };
    EXPECT_EQ(
        filter.update(diagonalFix(Eigen::Vector2d{1.0, std::numeric_limits<double>::quiet_NaN()})).error(),
        GaussianError::NonFinite
    );
    EXPECT_EQ(filter.update(diagonalFix(Eigen::Vector2d{1.0, -1.0})).error(), GaussianError::NotPositiveDefinite);
    EXPECT_TRUE(filter.state().mean() == before.mean());
    EXPECT_TRUE(filter.state().unitUpper() == before.unitUpper());
    EXPECT_TRUE(filter.state().diagonal() == before.diagonal());

    // A reading so steep that the variance of a scalar's innovation is not finite fails with NonFinite, here of a
    // position that is uncertain, and leaves that state too.
    auto const steep = observe(
        methods::linearized(),
        measurementModel(
            [](auto const & inSpace, auto const &, auto const & x) {
                return (1e200 * block<Position>(inSpace, x)).eval();
            },
            reads(path<Position>),
            additiveNoise(Eigen::Vector2d{1.0, 1.0}.asDiagonal())
        ),
        z
    );
    auto uncertain = UdKalmanFilter{makeModel(), toUd(makeInitial()).value()};
    auto const atFirst = uncertain.state();
    auto const steepResult = uncertain.update(steep);
    ASSERT_FALSE(steepResult);
    EXPECT_EQ(steepResult.error(), GaussianError::NonFinite);
    EXPECT_TRUE(uncertain.state().mean() == atFirst.mean());
    EXPECT_TRUE(uncertain.state().unitUpper() == atFirst.unitUpper());
    EXPECT_TRUE(uncertain.state().diagonal() == atFirst.diagonal());
}

// Two noiseless readings of the same coordinate: the first scalar folds into the factors, which the update changes
// where the state holds them, and the second then has no variance. The update fails with NotPositiveDefinite, and
// the factors and the mean are the ones before, bit for bit. The coordinate is the last: its row of U is a unit row,
// so the first scalar sets its pivot to zero exactly and the second's variance is zero exactly, contracted to fused
// multiply-adds or not, where a reading of the first coordinate would sum over a column of U and keep a rounding.
TEST(UdFilter, AnUpdateThatFailsAfterItsFirstScalarLeavesTheState)
{
    using Readings = Linear<2>;
    auto const twice = measurementModel(
        []<typename T>(auto const &, auto const &, auto const & x) {
            Eigen::Matrix<T, 2, 1> y{x(3), x(3)};
            return y;
        },
        outputSpace(Readings{}),
        additiveNoise(GaussianParams<Readings>{Eigen::Vector2d::Zero(), Eigen::Matrix2d::Zero()})
    );
    auto filter = UdKalmanFilter{makeModel(), toUd(makeInitial()).value()};
    ASSERT_TRUE(filter.propagate(timeStep));
    ASSERT_GT(filter.state().covariance().value()(3, 3), 0.0);
    auto const before = filter.state();

    EXPECT_EQ(
        filter.update(observe(methods::linearized(), twice, Eigen::Vector2d{0.5, 0.5})).error(),
        GaussianError::NotPositiveDefinite
    );
    EXPECT_TRUE(filter.state().mean() == before.mean());
    EXPECT_TRUE(filter.state().unitUpper() == before.unitUpper());
    EXPECT_TRUE(filter.state().diagonal() == before.diagonal());
}

// A process noise of rank one, a spectral density g g^T over the whole state, has a U-D factorization only if its
// last pivot rounds to zero or above; where it is negative the propagation stacks the noise's pivoted root instead.
// Either way the U-D filter equals the Kalman filter: over steps of g g^T, whose pivot rounds either way; with the
// noise of ones, whose pivot is exactly zero; and with a noise whose pivot is -1e-12, far from rounding, which the
// pivoted root clamps, so that the U-D filter's noise differs from the Kalman filter's by that much at each step
// and the states agree to 1e-9 over the ten.
TEST(UdFilter, ANoiseOfDeficientRankPropagatesAsTheKalmanFilterDoes)
{
    struct Place : Linear<1>
    {};

    struct Speed : Linear<1>
    {};

    using Track = Composite<Place, Speed>;
    Eigen::Vector2d const g{0.7, 1.3};
    Eigen::Matrix2d const rankOne = g * g.transpose();
    Eigen::Matrix2d const ones = Eigen::Matrix2d::Ones();
    Eigen::Matrix2d const indefinite{{1.0, 1.0}, {1.0, 1.0 - 1e-12}};
    ASSERT_TRUE(Emrys::udFactorize(ones).has_value());
    ASSERT_EQ(Emrys::udFactorize(indefinite).error(), GaussianError::NotPositiveDefinite);
    auto const pivoted = Emrys::internal::weightedColumnsOf(indefinite);
    EXPECT_EQ(pivoted.weights, Eigen::Vector2d::Ones());
    EXPECT_TRUE((pivoted.columns * pivoted.columns.transpose()).isApprox(indefinite, 1e-11));
    auto const factors = Emrys::internal::udFactorsOf(indefinite);
    EXPECT_TRUE((factors.diagonal.array() >= 0.0).all());
    Eigen::Matrix2d const product = factors.unitUpper * factors.diagonal.asDiagonal() * factors.unitUpper.transpose();
    EXPECT_TRUE(product.isApprox(indefinite, 1e-11));

    Eigen::Matrix2d const cov{{2.0, 0.3}, {0.3, 1.0}};
    auto const initial = GaussianParams<Track>{Eigen::Vector2d{1.0, -0.5}, cov};
    for (Eigen::Matrix2d const & density : {rankOne, ones, indefinite})
    {
        auto const model = Emrys::processModel(
            [](auto const &, auto const &, auto const & x, auto dt) {
                using T = ScalarOf<decltype(x)>;
                return Eigen::Matrix<T, 2, 1>{x(0) + T(dt) * x(1), x(1)};
            },
            Emrys::continuousNoise(density)
        );
        auto kalman = KalmanFilter{model, initial};
        auto ud = UdKalmanFilter{model, toUd(initial).value()};
        auto unscentedKalman = KalmanFilter{model, initial, methods::unscented()};
        auto unscented = UdKalmanFilter{model, toUd(initial).value(), methods::unscented()};
        for (double const dt : {1.0, 0.3, 0.7, 0.9, 1.3, 0.6, 0.05, 1.7, 0.11, 1.0})
        {
            kalman.propagate(dt);
            ASSERT_TRUE(ud.propagate(dt));
            expectSameState(ud.state(), kalman.state(), 1e-9);
            expectFactors(ud);
            unscentedKalman.propagate(dt);
            ASSERT_TRUE(unscented.propagate(dt));
            expectSameState(unscented.state(), unscentedKalman.state(), 1e-9);
        }
    }
}
