// The propagation of a point-mass filter whose process model moves the sampled block ([rb-point-mass]): the cells'
// probabilities and Gaussians are the sums of Pocoma et al. (2023), Algorithm 1, computed by hand over a small grid,
// with and without a rest; a run on a linear Gaussian model matches the Kalman filter, over the whole state and
// Rao-Blackwellized, with a time step, a fixed step, and Steps{n}; a sure input moves the block; a pruned cell that
// probability reaches is live again; a periodic block wraps; a step that reaches no cell, or whose block has no process
// noise, returns its error with the state unchanged; and the filters deduce their types. Headers under test:
// Filters/RbPointMassFilter.h, Distributions/GridGaussian.h.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GridGaussian.h>
#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <numbers>
#include <type_traits>
#include <vector>

using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::GaussianParams;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::NumericError;
using Emrys::PerPointCovariance;
using Emrys::PointMassFilter;
using Emrys::RandomWalk;
using Emrys::RbPointMassFilter;
using Emrys::regularGrid;
using Emrys::SharedCovariance;
using Emrys::Steps;

namespace methods = Emrys::methods;
namespace upkeep = Emrys::upkeep;

namespace
{

using Index = Eigen::Index;
using Vector1 = Eigen::Matrix<double, 1, 1>;

struct Position : Linear<2>
{};

struct Place : Linear<1>
{};

struct Rate : Linear<1>
{};

struct Push : Linear<1>
{};

using Track = Composite<Place, Rate>;

// The density of N(0, variance) at x, by hand.
double
normal(double x, double variance)
{
    return std::exp(-0.5 * x * x / variance) / std::sqrt(2 * std::numbers::pi * variance);
}

// A fix of the place with the variance given.
auto
makeFix(double z, double variance)
{
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            []<typename T>(auto const & inSpace, auto const &, auto const & x) {
                return Eigen::Matrix<T, 1, 1>{Emrys::block<Place>(inSpace, x)};
            },
            Emrys::reads(Emrys::path<Place>),
            Emrys::additiveNoise(GaussianParams<Linear<1>>{Vector1::Zero(), Vector1{variance}})
        ),
        Vector1{z}
    );
}

// Cells of the place 0.25 apart over [-reach, reach].
template <typename State>
auto
makePlaces(int reach = 15)
{
    return regularGrid<State, Place>(Vector1{double(-reach)}, Vector1{0.25}, {8 * reach + 1});
}

// Weights the cells by N(mean, variance) at their centers.
template <typename State>
void
weightByNormal(State & state, double mean, double variance)
{
    Eigen::ArrayXd logWeights(state.grid().size());
    for (Index c = 0; c < logWeights.size(); ++c)
    {
        double const d = state.grid().center(c)(0) - mean;
        logWeights(c) = -0.5 * d * d / variance;
    }
    ASSERT_TRUE(
        state.setWeights(Emrys::CategoricalParams<typename State::CellsType>{state.grid().cells(), logWeights})
    );
}

// Over a 4 by 3 grid with uneven weights, each cell's probability after a random walk is the sum over every cell of its
// probability times the walk's density between the centers, normalized over the grid, for unequal spacings.
TEST(GridPropagation, MatchesAConvolutionByHand)
{
    using Whole = Composite<Position>;
    auto const grid = regularGrid<Whole, Position>(Eigen::Vector2d{-1, 2}, Eigen::Vector2d{1.0, 0.5}, {4, 3});
    double const density = 0.8;
    double const dt = 0.5;
    auto filter = PointMassFilter{RandomWalk<Position>{density}, grid};
    Eigen::ArrayXd weights(12);
    weights << 1, 2, 0, 4, 1, 1, 3, 0, 2, 5, 1, 2;
    using Cells = std::remove_cvref_t<decltype(grid)>::CellsType;
    ASSERT_TRUE(filter.state().setWeights(Emrys::CategoricalParams<Cells>{grid.cells(), weights.log().eval()}));
    ASSERT_EQ(filter.state().size(), 10);

    Eigen::ArrayXd expected = Eigen::ArrayXd::Zero(12);
    for (Index j = 0; j < 12; ++j)
    {
        for (Index c = 0; c < 12; ++c)
        {
            Eigen::Vector2d const d = grid.center(j) - grid.center(c);
            expected(j) += weights(c) * normal(d(0), density * dt) * normal(d(1), density * dt);
        }
    }
    expected /= expected.sum();

    ASSERT_TRUE(filter.propagate(dt));
    // The two empty cells are live again.
    ASSERT_EQ(filter.state().size(), 12);
    EXPECT_LT((filter.state().logWeights().exp() - expected).abs().maxCoeff(), 1e-14);
}

// With a rest, each cell's probability and Gaussian are Pocoma et al.'s equations (21) to (26) in scalars: a source at
// p with rate N(m, P) moves to place p + dt m with variance S = dt^2 P + Qpp, the rate given the arrival at p_j has
// gain G = (dt P + Qpr) / S, and the arrivals merge by their moments. The sources have unequal rates and variances.
TEST(GridPropagation, MergesTheRestByHand)
{
    auto const grid = regularGrid<Track, Place>(Vector1{0.0}, Vector1{1.0}, {3});
    using Rest = std::remove_cvref_t<decltype(grid)>::RestSpace;
    double const q = 1.5;
    double const dt = 0.7;
    auto filter = RbPointMassFilter{
        ConstantVelocity<Place, Rate>{q},
        Emrys::GridGaussianParams{grid, GaussianParams<Rest>{Rest{}, Vector1{0.4}, Vector1{0.9}}, PerPointCovariance{}}
    };
    // A fix of the rate plus the place squared gives each cell a rate of its own, and a gain that differs with it.
    auto const curved = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            T const p = Emrys::block<Place>(inSpace, x)(0);
            return Eigen::Matrix<T, 1, 1>{(T(1) + p) * Emrys::block<Rate>(inSpace, x)(0)};
        },
        Emrys::reads(Emrys::path<Place>, Emrys::path<Rate>),
        Emrys::additiveNoise(GaussianParams<Linear<1>>{Vector1::Zero(), Vector1{0.5}})
    );
    ASSERT_TRUE(filter.update(observe(methods::linearized(), curved, Vector1{1.1})));
    auto const before = filter.state();
    ASSERT_EQ(before.size(), 3);
    ASSERT_GT(std::abs(before.conditional(0).covarianceLower()(0) - before.conditional(2).covarianceLower()(0)), 0.1);

    double const qpp = q * dt * dt * dt / 3;
    double const qpr = q * dt * dt / 2;
    double const qrr = q * dt;
    ASSERT_TRUE(filter.propagate(dt));
    ASSERT_EQ(filter.state().size(), 3);
    double total = 0;
    std::vector<double> weight(3);
    for (Index j = 0; j < 3; ++j)
    {
        double w = 0;
        double first = 0;
        double second = 0;
        for (Index c = 0; c < 3; ++c)
        {
            double const m = before.conditional(c).mean()(0);
            double const p = before.conditional(c).covarianceLower()(0);
            double const s = dt * dt * p + qpp;
            double const cross = dt * p + qpr;
            double const offset = double(j) - (double(c) + dt * m);
            double const arriving = std::exp(before.logWeight(c)) * normal(offset, s);
            double const mean = m + cross / s * offset;
            w += arriving;
            first += arriving * mean;
            second += arriving * (p + qrr - cross * cross / s + mean * mean);
        }
        weight[std::size_t(j)] = w;
        total += w;
        EXPECT_NEAR(filter.state().conditional(j).mean()(0), first / w, 1e-12);
        EXPECT_NEAR(filter.state().conditional(j).covarianceLower()(0), second / w - first * first / (w * w), 1e-12);
    }
    for (Index j = 0; j < 3; ++j)
    {
        EXPECT_NEAR(std::exp(filter.state().logWeight(j)), weight[std::size_t(j)] / total, 1e-13);
    }
}

// On a linear Gaussian model the grid's moments are the Kalman filter's: over the whole state, for a random walk whose
// deviation over a step is twice the spacing, and the evidences agree.
TEST(GridPropagation, PointMassMatchesTheKalmanFilter)
{
    using Whole = Composite<Place>;
    auto const model = RandomWalk<Place>{0.25};
    auto grid = PointMassFilter{model, makePlaces<Whole>()};
    weightByNormal(grid.state(), 0.5, 1.0);
    auto kalman = KalmanFilter{model, GaussianParams<Whole>{Whole{}, Vector1{0.5}, Vector1{1.0}}};
    for (double const z : {0.9, 0.2, 1.4, 2.0, 1.1})
    {
        ASSERT_TRUE(grid.propagate(1.0));
        kalman.propagate(1.0);
        auto const gridUpdate = grid.update(makeFix(z, 0.3));
        auto const kalmanUpdate = kalman.update(makeFix(z, 0.3));
        ASSERT_TRUE(gridUpdate);
        ASSERT_TRUE(kalmanUpdate);
        EXPECT_NEAR(gridUpdate->logLikelihood(), kalmanUpdate->logLikelihood(), 1e-9);
        auto const collapsed = grid.state().toDensity()->collapsed();
        EXPECT_NEAR(collapsed.mean()(0), kalman.state().mean()(0), 1e-9);
        EXPECT_NEAR(collapsed.covarianceLower()(0), kalman.state().covarianceLower()(0), 1e-9);
    }
}

// The same for a constant velocity whose place is gridded and whose rate is each cell's Gaussian: the place's spread,
// the rate's, and their covariance, all through the merge. A fixed step, and Steps{n}, give what the time step does.
TEST(GridPropagation, RbPointMassMatchesTheKalmanFilter)
{
    auto const model = ConstantVelocity<Place, Rate>{0.5};
    // Wide enough that the last steps, without a fix, leave no more than rounding past the edge.
    auto const places = makePlaces<Track>(30);
    using Rest = std::remove_cvref_t<decltype(places)>::RestSpace;
    auto const rate = GaussianParams<Rest>{Rest{}, Vector1{0.8}, Vector1{0.04}};
    auto grid = RbPointMassFilter{model, Emrys::GridGaussianParams{places, rate, PerPointCovariance{}}};
    auto fixed =
        RbPointMassFilter{Emrys::fixedStep(model, 1.0), Emrys::GridGaussianParams{places, rate, PerPointCovariance{}}};
    weightByNormal(grid.state(), -1.0, 1.0);
    weightByNormal(fixed.state(), -1.0, 1.0);
    auto kalman = KalmanFilter{
        model,
        GaussianParams<Track>{
            Track{},
            Eigen::Vector2d{-1.0, 0.8},
            Eigen::Vector2d{1.0, 0.04}.asDiagonal().toDenseMatrix()
        }
    };
    auto const expectKalman = [&](auto const & filter) {
        auto const collapsed = filter.state().toDensity()->collapsed();
        EXPECT_LT((collapsed.mean() - kalman.state().mean()).cwiseAbs().maxCoeff(), 1e-9);
        EXPECT_LT((collapsed.covarianceLower() - kalman.state().covarianceLower()).cwiseAbs().maxCoeff(), 1e-9);
    };
    for (double const z : {-0.1, 0.9, 1.3, 2.4})
    {
        ASSERT_TRUE(grid.propagate(1.0));
        ASSERT_TRUE(fixed.propagate());
        kalman.propagate(1.0);
        expectKalman(grid);
        ASSERT_TRUE(grid.update(makeFix(z, 0.3)));
        ASSERT_TRUE(fixed.update(makeFix(z, 0.3)));
        ASSERT_TRUE(kalman.update(makeFix(z, 0.3)));
        expectKalman(grid);
        expectKalman(fixed);
    }
    ASSERT_TRUE(fixed.propagate(Steps{2}));
    kalman.propagate(1.0);
    kalman.propagate(1.0);
    expectKalman(fixed);
}

// A sure input moves the block, with a sigma-point method and with a function given for one state at a time: the grid's
// mean moves by the push times the step.
TEST(GridPropagation, TakesASureInput)
{
    auto const pushed = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Place>(outSpace, y) =
                Emrys::block<Place>(inSpace, x)
                + T(dt) * (Emrys::block<Rate>(inSpace, x) + Emrys::block<Push>(inSpace, x));
            Emrys::block<Rate>(outSpace, y) = Emrys::block<Rate>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Place>, Emrys::path<Rate>, Emrys::path<Push>),
        Emrys::writes(Emrys::path<Place>, Emrys::path<Rate>),
        Emrys::continuousNoise(Emrys::on<Place>(Vector1{0.1}))
    );
    auto const places = makePlaces<Track>();
    using Rest = std::remove_cvref_t<decltype(places)>::RestSpace;
    auto filter = RbPointMassFilter{
        pushed,
        Emrys::GridGaussianParams{
            places,
            GaussianParams<Rest>{Rest{}, Vector1{0.5}, Vector1{0.1}},
            PerPointCovariance{}
        },
        methods::unscented()
    };
    weightByNormal(filter.state(), 0.0, 0.5);
    ASSERT_TRUE(filter.propagate(2.0, Emrys::sure<Push>(Vector1{1.25})));
    auto const collapsed = filter.state().toDensity()->collapsed();
    EXPECT_NEAR(collapsed.mean()(0), 3.5, 1e-9);
    EXPECT_NEAR(collapsed.mean()(1), 0.5, 1e-9);
}

// A pruned cell comes back when probability reaches it, and one farther than rounding from every source stays dead.
TEST(GridPropagation, RevivesOnlyTheCellsItReaches)
{
    using Whole = Composite<Place>;
    auto filter = PointMassFilter{RandomWalk<Place>{0.25}, makePlaces<Whole>()};
    weightByNormal(filter.state(), 0.0, 0.01);
    static_cast<void>(upkeep::pruneToSize(1)(filter.state()));
    ASSERT_EQ(filter.state().size(), 1);
    ASSERT_EQ(filter.state().center(0)(0), 0.0);
    ASSERT_TRUE(filter.propagate(1.0));
    EXPECT_GT(filter.state().size(), 20);
    // Nine deviations of 0.5 is 4.5, short of the grid's edges at 15.
    EXPECT_LT(std::abs(filter.state().center(0)(0)), 4.5);
    EXPECT_LT(std::abs(filter.state().center(filter.state().size() - 1)(0)), 4.5);
    EXPECT_NEAR(filter.state().logWeights().exp().sum(), 1.0, 1e-14);
}

// Probability near the end of a periodic axis passes to its other end.
TEST(GridPropagation, WrapsAPeriodicBlock)
{
    struct Heading : Emrys::RadiansPi<>
    {};

    double const step = 2 * std::numbers::pi / 72;
    auto const grid = regularGrid<Composite<Heading>, Heading>(Vector1{-std::numbers::pi}, Vector1{step}, {72});
    auto filter = PointMassFilter{RandomWalk<Heading>{step * step}, grid};
    using Cells = std::remove_cvref_t<decltype(grid)>::CellsType;
    Eigen::ArrayXd logWeights = Eigen::ArrayXd::Constant(72, -std::numeric_limits<double>::infinity());
    logWeights(71) = 0;
    ASSERT_TRUE(filter.state().setWeights(Emrys::CategoricalParams<Cells>{grid.cells(), logWeights}));
    ASSERT_TRUE(filter.propagate(1.0));
    auto const first = filter.state().find(0);
    auto const before = filter.state().find(70);
    ASSERT_TRUE(first);
    ASSERT_TRUE(before);
    EXPECT_NEAR(filter.state().logWeight(*first), filter.state().logWeight(*before), 1e-12);
}

// A step that carries every cell off the grid leaves no probability on it, and one without process noise on the block
// gives it no density: each returns its error and leaves the state as it was.
TEST(GridPropagation, FailsWithTheStateUnchanged)
{
    auto const places = makePlaces<Track>();
    using Rest = std::remove_cvref_t<decltype(places)>::RestSpace;
    auto leaving = RbPointMassFilter{
        ConstantVelocity<Place, Rate>{0.5},
        Emrys::GridGaussianParams{
            places,
            GaussianParams<Rest>{Rest{}, Vector1{100.0}, Vector1{0.04}},
            PerPointCovariance{}
        }
    };
    weightByNormal(leaving.state(), 0.0, 1.0);
    Eigen::ArrayXd const weights = leaving.state().logWeights();
    auto const left = leaving.propagate(1.0);
    ASSERT_FALSE(left);
    EXPECT_EQ(left.error(), NumericError::ZeroSum);
    ASSERT_EQ(leaving.state().size(), weights.size());
    EXPECT_TRUE((leaving.state().logWeights() == weights).all());
    EXPECT_EQ(leaving.state().conditional(60).mean()(0), 100.0);

    using Whole = Composite<Place>;
    auto noiseless = PointMassFilter{RandomWalk<Place>{0.0}, makePlaces<Whole>()};
    auto const still = noiseless.propagate(1.0);
    ASSERT_FALSE(still);
    EXPECT_EQ(still.error(), NumericError::NotPositiveDefinite);
    EXPECT_EQ(noiseless.state().size(), 121);
}

// What the model writes says whether the block moves: propagate() returns nothing under a model of the rest alone, and
// whether it succeeded under a model of the whole state. The state gives the filter its covariance form.
// PointMassFilter deduces its arguments with a model, a covariance form, a method, and an upkeep.
TEST(GridPropagation, DeducesFromWhatTheModelWrites)
{
    auto const places = makePlaces<Track>();
    using Grid = std::remove_cvref_t<decltype(places)>;
    auto const rate = GaussianParams<Grid::RestSpace>{Grid::RestSpace{}, Vector1{0.0}, Vector1{1.0}};
    auto still = RbPointMassFilter{RandomWalk<Rate>{0.1}, Emrys::GridGaussianParams{places, rate}};
    auto moving = RbPointMassFilter{
        ConstantVelocity<Place, Rate>{0.1},
        Emrys::GridGaussianParams{places, rate, PerPointCovariance{}}
    };
    static_assert(std::is_same_v<decltype(still)::StateType::CovarianceType, SharedCovariance>);
    static_assert(std::is_same_v<decltype(moving)::StateType::CovarianceType, PerPointCovariance>);
    static_assert(std::is_void_v<decltype(still.propagate(1.0))>);
    static_assert(std::is_same_v<decltype(moving.propagate(1.0)), std::expected<void, NumericError>>);

    using Whole = Composite<Place>;
    auto const whole = makePlaces<Whole>();
    using WholeGrid = std::remove_cvref_t<decltype(whole)>;
    using Walk = RandomWalk<Place>;
    auto const plain = PointMassFilter{Walk{0.1}, whole};
    static_assert(std::is_same_v<
                  decltype(plain),
                  PointMassFilter<WholeGrid, SharedCovariance, upkeep::None, Walk, methods::Linearized> const>);
    // A fixed-step model's method is its own, with an upkeep after the grid or not.
    auto fixed = PointMassFilter{Emrys::fixedStep(Walk{0.1}, 1.0, methods::unscented()), whole};
    auto fixedPruning =
        PointMassFilter{Emrys::fixedStep(Walk{0.1}, 1.0, methods::unscented()), whole, upkeep::pruneToSize(5)};
    static_assert(std::is_same_v<decltype(fixed)::MethodType, decltype(methods::unscented())>);
    static_assert(std::is_same_v<decltype(fixedPruning)::MethodType, decltype(methods::unscented())>);
    ASSERT_TRUE(fixed.propagate());
    ASSERT_TRUE(fixedPruning.propagate(Steps{2}));
    auto const perPoint = PointMassFilter{Walk{0.1}, whole, PerPointCovariance{}, methods::linearized()};
    static_assert(std::is_same_v<decltype(perPoint)::StateType::CovarianceType, PerPointCovariance>);
    auto all = PointMassFilter{Walk{0.1}, whole, SharedCovariance{}, methods::unscented(), upkeep::pruneToSize(5)};
    static_assert(std::is_same_v<decltype(all)::MethodType, decltype(methods::unscented())>);
    auto pruning = PointMassFilter{Walk{0.1}, whole, upkeep::pruneToSize(5)};
    ASSERT_TRUE(pruning.maintain());
    EXPECT_EQ(pruning.state().size(), 5);
    auto both = PointMassFilter{Walk{0.1}, whole, PerPointCovariance{}, upkeep::pruneToSize(5)};
    ASSERT_TRUE(both.maintain());
    EXPECT_EQ(both.state().size(), 5);
}

}  // namespace
