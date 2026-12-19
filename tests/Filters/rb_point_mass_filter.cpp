// RbPointMassFilter, GridGaussian, and PointMassFilter ([rb-point-mass],
// [rao-blackwellized-core], [fixed-step-models], [likelihood-measurements]): an update given a block matches the Kalman
// update,
// grids order their cells, shared and per-point covariances match a Kalman filter per cell, a fixed-step model matches
// the step, collapsing over cells, localization on a fine grid, cell-dependent Jacobians, gates reject contradicted
// cells, cells with covariances of their own, subdivision keeps the collapsed state and each cell's Gaussian, and
// PointMassFilter matches the Bayes posterior under both covariance forms, takes a measurement known only by its
// likelihood, which leaves a Rao-Blackwellized grid's Gaussians alone, deduces its defaults, and covers periodic and
// bounded coordinates. With a switching model, each cell holds a hybrid and is an IMM filter given its
// center, through ImmRecursion's update given a block.
// The pure point-mass filter is in point_mass_filter.cpp, and the hybrid cells in rb_point_mass_hybrid.cpp.

#include "Filters/rb_point_mass_problem.h"

using namespace EmrysTest::RbPointMass;

// update(prior, measurement, given<Position>(space, p)) is the Kalman update of the rest with the
// position known, and with a Gaussian position the innovation covariance widens by the range's
// Jacobian times its covariance.
TEST(RbPointMassFilter, UpdateGivenABlockMatchesTheKalmanUpdate)
{
    auto const prior = GaussianParams<Rest>{Rest{}, Eigen::Vector2d{1.0, 0.1}, Eigen::Matrix2d{{2.0, 0.3}, {0.3, 0.5}}};
    auto const p = Eigen::Vector2d{12, -7};
    double const z = 55.0;
    auto const updated = update(prior, makeRange(z, beacons[0]), given<Position>(State{}, p));

    auto const h = Eigen::RowVector2d{1, 0};
    double const s = h * prior.covarianceLower() * h.transpose() + rangeVariance;
    double const innovation = z - (p - beacons[0]).norm() - prior.mean()(0);
    Eigen::Vector2d const k = prior.covarianceLower() * h.transpose() / s;
    ASSERT_TRUE(updated);
    ASSERT_EQ(updated->branches.size(), 1u);
    EXPECT_TRUE(updated->branches[0].posterior.mean().isApprox(prior.mean() + k * innovation, 1e-12));
    EXPECT_TRUE(updated->branches[0].posterior.covarianceLower().isApprox(
        prior.covarianceLower() - k * s * k.transpose(),
        1e-12
    ));
    EXPECT_NEAR(updated->logLikelihood(), -0.5 * (std::log(2 * pi * s) + innovation * innovation / s), 1e-12);

    // A Gaussian position widens the innovation by the range's sensitivity to it, and the rest is
    // updated as before with the wider innovation.
    auto const c = Eigen::Matrix2d{{0.5, 0.1}, {0.1, 0.3}};
    auto const position = GaussianParams<Position>{Position{}, p, c};
    auto const widened =
        update(prior, makeRange(z, beacons[0], methods::linearized()), given<Position>(State{}, position));
    Eigen::RowVector2d const j = (p - beacons[0]).normalized().transpose();
    double const sw = s + j * c * j.transpose();
    Eigen::Vector2d const kw = prior.covarianceLower() * h.transpose() / sw;
    ASSERT_TRUE(widened);
    EXPECT_TRUE(widened->branches[0].posterior.mean().isApprox(prior.mean() + kw * innovation, 1e-12));
    EXPECT_TRUE(widened->branches[0].posterior.covarianceLower().isApprox(
        prior.covarianceLower() - kw * sw * kw.transpose(),
        1e-12
    ));
    EXPECT_NEAR(widened->logLikelihood(), -0.5 * (std::log(2 * pi * sw) + innovation * innovation / sw), 1e-12);
}

// A range that returns its Jacobian with its value (writesJacobians(), [returned-jacobians]), one matrix over
// the blocks read, updates given a block as the range differentiated automatically does, with the
// position known or Gaussian: the position's columns go to the given block and the bias's to the rest.
TEST(RbPointMassFilter, UpdateGivenABlockTakesAReturnedJacobian)
{
    auto const prior = GaussianParams<Rest>{Rest{}, Eigen::Vector2d{1.0, 0.1}, Eigen::Matrix2d{{2.0, 0.3}, {0.3, 0.5}}};
    auto const p = Eigen::Vector2d{12, -7};
    double const z = 55.0;
    auto const returningRange = Emrys::measurementModel(
        [beacon = beacons[0]](auto const & inSpace, auto const &, Eigen::Vector3d const & x, auto & output) {
            Eigen::Vector2d const d = Emrys::block<Position>(inSpace, x) - beacon;
            double const r = d.norm();
            Eigen::RowVector3d jacobian;
            jacobian << d.transpose() / r, 1.0;
            Emrys::value(output) = Vector1{r + Emrys::block<Bias>(inSpace, x)(0)};
            if (Emrys::wantsJacobians(output))
            {
                Emrys::jacobian(output) = jacobian;
            }
        },
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Bias>),
        additiveNoise(rangeNoise())
    );
    auto const returning = observe(methods::linearized(), returningRange, Vector1{z});
    auto const expectSame = [](auto const & actual, auto const & expected) {
        ASSERT_TRUE(actual && expected);
        ASSERT_EQ(actual->branches.size(), 1u);
        EXPECT_TRUE(actual->branches[0].posterior.mean().isApprox(expected->branches[0].posterior.mean(), 1e-12));
        EXPECT_TRUE(actual->branches[0].posterior.covarianceLower().isApprox(
            expected->branches[0].posterior.covarianceLower(),
            1e-12
        ));
        EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), 1e-12);
    };
    expectSame(
        update(prior, returning, given<Position>(State{}, p)),
        update(prior, makeRange(z, beacons[0]), given<Position>(State{}, p))
    );
    auto const uncertain = GaussianParams<Position>{Position{}, p, Eigen::Matrix2d{{0.5, 0.1}, {0.1, 0.3}}};
    expectSame(
        update(prior, returning, given<Position>(State{}, uncertain)),
        update(prior, makeRange(z, beacons[0]), given<Position>(State{}, uncertain))
    );
}

// regularGrid<Position>() names the rest space and the cells type, tagged by the block with an axis
// per coordinate, numbers its cells with the last axis fastest, maps coordinates to centers from
// its first, and reports the pinned rows and rest indices.
TEST(RbPointMassFilter, GridsHaveTheirCellsInOrder)
{
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-10, 5}, Eigen::Vector2d{2, 0.5}, {3, 4});
    static_assert(std::is_same_v<decltype(grid)::RestSpace, Rest>);
    static_assert(std::is_same_v<decltype(grid)::CellsType, Emrys::GridCells<Position>>);
    static_assert(std::is_same_v<
                  Emrys::internal::DiscreteProductAxes<Emrys::GridCells<Position>>,
                  std::tuple<GridAxis<Position, 0>, GridAxis<Position, 1>>>);
    EXPECT_EQ(Emrys::valueOf(grid.cells(), Emrys::at<Emrys::GridCells<Position>>(2, 3)), 11);
    EXPECT_EQ(
        Emrys::valueOf(grid.cells(), Emrys::at<GridAxis<Position, 1>>(3), Emrys::at<GridAxis<Position, 0>>(2)),
        11
    );
    EXPECT_EQ(grid.size(), 12);
    EXPECT_EQ(grid.first(), (Eigen::Vector2d{-10, 5}));
    EXPECT_EQ(grid.center(0), (Eigen::Vector2d{-10, 5}));
    EXPECT_EQ(grid.center(1), (Eigen::Vector2d{-10, 5.5}));
    EXPECT_EQ(grid.center(4), (Eigen::Vector2d{-8, 5}));
    EXPECT_EQ(grid.center(grid.cells().value({2, 3})), (Eigen::Vector2d{-6, 6.5}));
    EXPECT_EQ(grid.pinnedRows().start, 0);
    EXPECT_EQ(grid.restIndices(), (Eigen::Vector2<Eigen::Index>{2, 3}));
}

// Every cell of the filter is checked against a KalmanFilter on the bias alone, with the cell's
// position built into the measurement, and the cell probabilities against the sums of those
// filters' log-likelihoods.
template <typename Covariance>
void
expectMatchesKalmanFiltersPerCell()
{
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-4, -6}, Eigen::Vector2d{3, 4}, {4, 5});
    auto filter = RbPointMassFilter{makeModel(), grid, initialRest(), Covariance{}};
    auto kalman = std::vector<KalmanFilter<Gaussian<Rest>, decltype(makeModel())>>{};
    for (Eigen::Index c = 0; c < grid.size(); ++c)
    {
        kalman.emplace_back(makeModel(), initialRest());
    }
    Eigen::ArrayXd logLikelihoods = Eigen::ArrayXd::Zero(grid.size());

    auto const truth = Eigen::Vector2d{1.5, -2.0};
    for (int k = 0; k < 6; ++k)
    {
        std::size_t const b = std::size_t(k) % beacons.size();
        double const z = rangeFrom(truth, b, 1.0 + 0.1 * k) + 0.3 * std::sin(k);
        filter.propagate(timeStep);
        auto const result = filter.update(makeRange(z, beacons[b]));
        ASSERT_TRUE(result);
        ASSERT_TRUE(result->accepted);
        ASSERT_TRUE(std::ranges::equal(result->cells(), filter.state().cells()));
        for (Eigen::Index c = 0; c < grid.size(); ++c)
        {
            kalman[std::size_t(c)].propagate(timeStep);
            auto const cell = kalman[std::size_t(c)].update(makeRangeAt(z, beacons[b], grid.center(c)));
            ASSERT_TRUE(cell) << c;
            EXPECT_NEAR(result->logLikelihoods()(c), cell->logLikelihood(), 1e-9) << c;
            EXPECT_NEAR(result->nis()(c), cell->branches[0].nis(), 1e-9) << c;
            logLikelihoods(c) += cell->logLikelihood();
        }
    }
    Eigen::ArrayXd const expected =
        (logLikelihoods - logLikelihoods.maxCoeff()).exp() / (logLikelihoods - logLikelihoods.maxCoeff()).exp().sum();
    EXPECT_TRUE(filter.state().toCategorical().logWeights().exp().isApprox(expected, 1e-9));
    if constexpr (std::is_same_v<Covariance, SharedCovariance>)
    {
        EXPECT_EQ(filter.state().sharedCovariance(), filter.state().conditional(0).covarianceLower());
    }
    for (Eigen::Index c = 0; c < grid.size(); ++c)
    {
        EXPECT_TRUE(filter.state().conditional(c).mean().isApprox(kalman[std::size_t(c)].state().mean(), 1e-9)) << c;
        EXPECT_TRUE(filter.state().conditional(c).covarianceLower().isApprox(
            kalman[std::size_t(c)].state().covarianceLower(),
            1e-9
        )) << c;
    }
}

// With a shared covariance, over six range updates every cell's log-likelihood, NIS, and Gaussian
// match a KalmanFilter on the bias with the cell's position built in, and the cell probabilities
// are the normalized products of those likelihoods.
TEST(RbPointMassFilter, SharedCovarianceMatchesAKalmanFilterPerCell)
{
    expectMatchesKalmanFiltersPerCell<SharedCovariance>();
}

// The same check as the shared-covariance test with a covariance per cell.
TEST(RbPointMassFilter, PerPointCovarianceMatchesAKalmanFilterPerCell)
{
    expectMatchesKalmanFiltersPerCell<PerPointCovariance>();
}

template <typename Covariance>
void
expectFixedStepMatchesTheStep()
{
    using Emrys::FixedStepModel;

    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-4, -6}, Eigen::Vector2d{3, 4}, {4, 5});
    auto cached = Emrys::RbPointMassFilter{
        FixedStepModel{makeModel(), grid.restSpace(), timeStep},
        grid,
        initialRest(),
        Covariance{}
    };
    static_assert(std::is_same_v<typename decltype(cached)::MethodType, methods::Linearized>);
    auto unscented = Emrys::RbPointMassFilter{
        FixedStepModel{makeModel(), grid.restSpace(), timeStep, Emrys::methods::unscented<0.5>()},
        grid,
        initialRest(),
        Covariance{}
    };
    static_assert(std::is_same_v<typename decltype(unscented)::MethodType, Emrys::methods::Unscented<0.5>>);
    EXPECT_EQ(unscented.method().alpha, 0.5);
    auto continuousCached = RbPointMassFilter{makeModel(), grid, initialRest(), Covariance{}};
    auto continuousUnscented =
        RbPointMassFilter{makeModel(), grid, initialRest(), Covariance{}, Emrys::methods::unscented<0.5>()};

    auto const expectSame = [&](auto const & filter, auto const & expected, double tolerance) {
        Eigen::ArrayXd const probabilities = filter.state().toCategorical().logWeights().exp();
        EXPECT_LE((probabilities - expected.state().toCategorical().logWeights().exp()).matrix().norm(), tolerance);
        for (Eigen::Index c = 0; c < grid.size(); ++c)
        {
            auto const & cell = filter.state().conditional(c);
            auto const & other = expected.state().conditional(c);
            EXPECT_LE((cell.mean() - other.mean()).norm(), tolerance) << c;
            EXPECT_LE((cell.covarianceLower() - other.covarianceLower()).norm(), tolerance) << c;
        }
    };
    auto const truth = Eigen::Vector2d{1.5, -2.0};
    for (int k = 0; k < 4; ++k)
    {
        std::size_t const b = std::size_t(k) % beacons.size();
        double const z = rangeFrom(truth, b, 1.0 + 0.1 * k) + 0.3 * std::sin(k);
        cached.propagate();
        continuousCached.propagate(timeStep);
        unscented.propagate();
        continuousUnscented.propagate(timeStep);
        ASSERT_TRUE(cached.update(makeRange(z, beacons[b])));
        ASSERT_TRUE(continuousCached.update(makeRange(z, beacons[b])));
        ASSERT_TRUE(unscented.update(makeRange(z, beacons[b])));
        ASSERT_TRUE(continuousUnscented.update(makeRange(z, beacons[b])));
        expectSame(cached, continuousCached, 1e-12);
        expectSame(unscented, continuousUnscented, 0.0);
    }
}

// With a FixedStepModel [fixed-step-models] over the grid's rest, under both covariance forms, the filter deduces
// through the abbreviation, takes the model's method, and over four ranges matches the same filter
// propagating over the step: exactly under Unscented, which takes the same path with the same noise,
// and to rounding under Linearized, which propagates by the cached transition.
TEST(RbPointMassFilter, AFixedStepModelMatchesTheStep)
{
    expectFixedStepMatchesTheStep<SharedCovariance>();
    expectFixedStepMatchesTheStep<PerPointCovariance>();
}

// With a shared covariance, a range observed with a covariance update form updates the one covariance in
// its form: the symmetric and Joseph forms equal the standard form to rounding, which is the same
// update in exact arithmetic, and their shared covariance is exactly symmetric.
TEST(RbPointMassFilter, SharedCovarianceUsesTheMeasurementsForm)
{
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-4, -6}, Eigen::Vector2d{3, 4}, {4, 5});
    auto const run = [&](auto const & form) {
        auto filter = RbPointMassFilter{makeModel(), grid, initialRest(), SharedCovariance{}};
        auto const truth = Eigen::Vector2d{1.5, -2.0};
        for (int k = 0; k < 4; ++k)
        {
            std::size_t const b = std::size_t(k) % beacons.size();
            filter.propagate(timeStep);
            EXPECT_TRUE(filter.update(makeRange(rangeFrom(truth, b, 1.0), beacons[b], methods::linearized(), form)));
        }
        return Eigen::Matrix2d{filter.state().conditional(0).covarianceLower()};
    };
    Eigen::Matrix2d const standard = run(Emrys::updates::standard());
    Eigen::Matrix2d const symmetric = run(Emrys::updates::symmetric());
    Eigen::Matrix2d const joseph = run(Emrys::updates::joseph());
    EXPECT_TRUE(symmetric.isApprox(standard, 1e-12));
    EXPECT_TRUE(joseph.isApprox(standard, 1e-12));
    EXPECT_EQ(symmetric, symmetric.transpose());
    EXPECT_EQ(joseph, joseph.transpose());
}

// collapsed() of two cells with covariances about their centers has the probability-weighted mean,
// the spread of the centers plus the cell covariance in the position block, and the shared rest
// covariance.
TEST(RbPointMassFilter, CollapsesOverCells)
{
    // Two cells with a covariance about their centers.
    auto const centers = Eigen::Matrix<double, 2, 2>{{0, 10}, {0, 0}};
    Eigen::Matrix2d const c = Eigen::Vector2d{1.0 / 12, 1.0 / 12}.asDiagonal();
    auto const grid = pointGrid<State, Position>(centers, c);
    auto filter = RbPointMassFilter{makeModel(), grid, initialRest(), PerPointCovariance{}};
    ASSERT_TRUE(filter.state().setWeights(Emrys::CategoricalParams{grid.cells(), Eigen::Array2d{0.25, 0.75}.log()}));
    auto const collapsed = filter.state().toDensity()->collapsed();
    EXPECT_TRUE(collapsed.mean().isApprox(Eigen::Vector4d{7.5, 0, 0.5, 0}, 1e-14));
    Eigen::Matrix4d expected = Eigen::Matrix4d::Zero();
    expected(0, 0) = 0.25 * 0.75 * 100;
    expected.topLeftCorner<2, 2>() += c;
    expected.bottomRightCorner<2, 2>() = initialRest().covarianceLower();
    EXPECT_TRUE(collapsed.covarianceLower().isApprox(expected, 1e-14));
}

// A static receiver on a 101-by-101 grid with a drifting clock bias is located within 1 unit after
// 40 ranges, the axis marginals peak at the truth and match the dense categorical's, PruneBelow leaves
// under 200 sorted cells with their Gaussians and the estimate unchanged, and the filter runs on
// with them.
TEST(RbPointMassFilter, LocalizesOnAFineGrid)
{
    // A static receiver somewhere in a 100 m square, with ranges to four beacons and a drifting
    // clock bias, on a 1 m grid of 10201 cells.
    auto rng = std::mt19937_64{3};
    auto normal = std::normal_distribution<double>{};
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-50, -50}, Eigen::Vector2d{1, 1}, {101, 101});
    auto filter = RbPointMassFilter{makeModel(), grid, initialRest()};
    static_assert(std::is_same_v<decltype(filter)::GridType, std::remove_const_t<decltype(grid)>>);

    auto const truth = Eigen::Vector2d{17.3, -8.6};
    double bias = 1.0;
    for (int k = 0; k < 40; ++k)
    {
        bias += 0.05;
        std::size_t const b = std::size_t(k) % beacons.size();
        filter.propagate(timeStep);
        ASSERT_TRUE(
            filter.update(makeRange(rangeFrom(truth, b, bias) + std::sqrt(rangeVariance) * normal(rng), beacons[b]))
        );
    }
    auto const & state = filter.state();
    auto const estimate = state.toDensity()->collapsed();
    EXPECT_LT((estimate.mean().head<2>() - truth).norm(), 1.0) << estimate.mean().transpose();
    EXPECT_LT((state.center(state.mostProbable()) - truth).norm(), 1.5);
    EXPECT_NEAR(estimate.mean()(2), bias, 0.5);

    // Each axis's marginal peaks at the truth's row and column, and matches the dense one.
    auto const xWeights = state.marginal<GridAxis<Position, 0>>();
    auto const x = xWeights.toDensity().value();
    EXPECT_NEAR(double(x.mostProbable()) - 50, truth(0), 1.0);
    EXPECT_TRUE(
        x.probabilities().isApprox(state.toCategorical().marginal<GridAxis<Position, 0>>().logWeights().exp(), 1e-12)
    );

    // Pruning removes all but the cells that matter, and the estimate barely moves. The cells
    // left keep their Gaussians.
    Eigen::Index const best = state.cell(state.mostProbable());
    auto const bestMean = state.conditional(state.mostProbable()).mean().eval();
    auto const pruned = upkeep::pruneBelow(1e-12)(filter.state());
    ASSERT_TRUE(pruned.has_value());
    EXPECT_TRUE(*pruned);
    EXPECT_LT(state.size(), 200);
    EXPECT_TRUE(std::is_sorted(state.cells().begin(), state.cells().end()));
    EXPECT_NEAR(state.logWeights().exp().sum(), 1.0, 1e-12);
    EXPECT_TRUE(state.toDensity()->collapsed().mean().isApprox(estimate.mean(), 1e-6));
    ASSERT_TRUE(state.find(best).has_value());
    EXPECT_EQ(state.conditional(state.find(best).value()).mean(), bestMean);
    EXPECT_FALSE(state.find(0).has_value());

    // The filter goes on with the cells left.
    filter.propagate(timeStep);
    auto const result = filter.update(makeRange(rangeFrom(truth, 0, bias + 0.05), beacons[0]));
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->accepted);
    EXPECT_EQ(result->logLikelihoods().size(), Eigen::Index(result->cells().size()));
}

// A range with an unknown scale factor, whose Jacobian in the scale is each cell's range, localizes
// within 1 unit and leaves the cells with different covariances.
TEST(RbPointMassFilter, PerPointCovariancesFollowACellDependentJacobian)
{
    // A range with an unknown scale factor: its Jacobian in the scale is the cell's true range,
    // so the cells' covariances differ.
    using ScaledState = Composite<Position, Scale>;
    auto rng = std::mt19937_64{5};
    auto normal = std::normal_distribution<double>{};
    auto const grid = regularGrid<ScaledState, Position>(Eigen::Vector2d{-20, -20}, Eigen::Vector2d{1, 1}, {41, 41});
    auto filter = RbPointMassFilter{
        RandomWalk<Scale>{1e-8},
        grid,
        GaussianParams<Scale>{Scale{}, Vector1{0}, Vector1{1e-4}},
        PerPointCovariance{}
    };
    auto const truth = Eigen::Vector2d{6.2, -11.7};
    constexpr double scale = 0.004;
    for (int k = 0; k < 24; ++k)
    {
        std::size_t const b = std::size_t(k) % beacons.size();
        double const z = (1 + scale) * (truth - beacons[b]).norm() + std::sqrt(rangeVariance) * normal(rng);
        filter.propagate(timeStep);
        auto const scaledRange = Emrys::measurementModel(
            [beacon = beacons[b]]<typename T>(auto const & inSpace, auto const &, auto const & x) {
                return Eigen::Matrix<T, 1, 1>{
                    (T(1) + Emrys::block<Scale>(inSpace, x)(0))
                    * Eigen::numext::sqrt(T((Emrys::block<Position>(inSpace, x) - beacon.cast<T>()).squaredNorm()))
                };
            },
            Emrys::reads(Emrys::path<Position>, Emrys::path<Scale>),
            additiveNoise(rangeNoise())
        );
        ASSERT_TRUE(filter.update(observe(methods::linearized(), scaledRange, Vector1{z})));
    }
    EXPECT_LT((filter.state().toDensity()->collapsed().mean().head<2>() - truth).norm(), 1.0);
    EXPECT_NE(
        filter.state().conditional(0).covarianceLower()(0, 0),
        filter.state().conditional(grid.size() - 1).covarianceLower()(0, 0)
    );
}

// Under a Gate, cells whose innovation fails get log-likelihood minus infinity and are removed, the
// survivor renormalizes to one, and a measurement no cell can explain is rejected and changes
// nothing.
TEST(RbPointMassFilter, AGateRejectsCellsAMeasurementContradicts)
{
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-20, 0}, Eigen::Vector2d{20, 1}, {3, 1});
    auto filter = RbPointMassFilter{makeModel(), grid, initialRest(), PerPointCovariance{}};
    // The truth is at the middle cell; the outer cells are 20 m off, which the bias can't explain.
    double const z = rangeFrom(Eigen::Vector2d{0, 0}, 1, 0.5);
    auto const result = filter.update(makeRange(z, beacons[1]), reductions::gate(0.997));
    ASSERT_TRUE(result);
    ASSERT_TRUE(result->accepted);
    EXPECT_TRUE(std::ranges::equal(result->cells(), std::vector<Eigen::Index>{0, 1, 2}));
    EXPECT_FALSE(std::isfinite(result->logLikelihoods()(0)));
    EXPECT_FALSE(std::isfinite(result->logLikelihoods()(2)));
    // The rejected cells are gone.
    ASSERT_EQ(filter.state().size(), 1);
    EXPECT_EQ(filter.state().cell(0), 1);
    EXPECT_EQ(filter.state().logWeight(0), 0.0);

    // A measurement no cell can explain is rejected and changes nothing.
    auto const before = filter.state().conditional(0).mean();
    auto const far = filter.update(makeRange(z + 1000, beacons[1]), reductions::gate(0.997));
    ASSERT_TRUE(far);
    EXPECT_FALSE(far->accepted);
    EXPECT_EQ(filter.state().conditional(0).mean(), before);
    EXPECT_EQ(filter.state().size(), 1);
    EXPECT_EQ(filter.state().logWeight(0), 0.0);
}

// pointGrid() with a covariance per cell makes each cell's update the Kalman update given a
// Gaussian position with that covariance, the probabilities follow, and collapsing weights each
// cell's covariance by its probability.
TEST(RbPointMassFilter, CellsMayHaveCovariancesOfTheirOwn)
{
    // Three cells of different sizes; each widens its own innovation by its own covariance.
    auto const centers = Eigen::Matrix<double, 2, 3>{{-5, 0, 8}, {2, 0, -3}};
    auto const covariances = std::vector<Eigen::Matrix2d>{
        Eigen::Matrix2d{{0.1, 0.0}, {0.0, 0.1}},
        Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.5}},
        Eigen::Matrix2d{{4.0, -1.0}, {-1.0, 2.0}}
    };
    auto const grid = pointGrid<State, Position>(centers, covariances);
    static_assert(std::is_same_v<decltype(grid)::CellCovarianceType, PerPointCovariance>);
    EXPECT_EQ(grid.cellCovariance(2), covariances[2]);

    // A regular grid takes covariances per cell in flat-index order too.
    auto const regular = regularGrid<State, Position>(
        Eigen::Vector2d{-5, 0},
        Eigen::Vector2d{1, 1},
        {3, 1},
        std::span<Eigen::Matrix2d const>{covariances}
    );
    static_assert(std::is_same_v<decltype(regular)::CellCovarianceType, PerPointCovariance>);
    EXPECT_EQ(regular.center(2), (Eigen::Vector2d{-3, 0}));
    EXPECT_EQ(regular.cellCovariance(1), covariances[1]);
    auto filter = RbPointMassFilter{makeModel(), grid, initialRest(), PerPointCovariance{}};

    double const z = 60.0;
    auto const result = filter.update(makeRange(z, beacons[1], methods::linearized()));
    ASSERT_TRUE(result);
    ASSERT_TRUE(result->accepted);
    auto joint = Eigen::Array3d{};
    for (Eigen::Index c = 0; c < 3; ++c)
    {
        auto const pinned = GaussianParams<Position>{Position{}, centers.col(c), covariances[std::size_t(c)]};
        auto const expected =
            update(initialRest(), makeRange(z, beacons[1], methods::linearized()), given<Position>(State{}, pinned));
        ASSERT_TRUE(expected) << c;
        EXPECT_NEAR(result->logLikelihoods()(c), expected->logLikelihood(), 1e-12) << c;
        EXPECT_TRUE(filter.state().conditional(c).mean().isApprox(expected->branches[0].posterior.mean(), 1e-12)) << c;
        EXPECT_TRUE(filter.state().conditional(c).covarianceLower().isApprox(
            expected->branches[0].posterior.covarianceLower(),
            1e-12
        )) << c;
        joint(c) = std::exp(expected->logLikelihood()) / 3;
    }
    Eigen::Array3d const p = joint / joint.sum();
    EXPECT_TRUE(filter.state().toCategorical().logWeights().exp().isApprox(p, 1e-12));

    // Collapsing weights each cell's covariance by its probability.
    Eigen::Vector2d mean = Eigen::Vector2d::Zero();
    for (Eigen::Index c = 0; c < 3; ++c)
    {
        mean += p(c) * centers.col(c);
    }
    Eigen::Matrix2d cov = Eigen::Matrix2d::Zero();
    for (Eigen::Index c = 0; c < 3; ++c)
    {
        Eigen::Vector2d const d = centers.col(c) - mean;
        cov += p(c) * (covariances[std::size_t(c)] + d * d.transpose());
    }
    auto const collapsed = filter.state().toDensity()->collapsed();
    EXPECT_TRUE(collapsed.mean().head<2>().isApprox(mean, 1e-12));
    EXPECT_TRUE((collapsed.covarianceLower().topLeftCorner<2, 2>().isApprox(cov, 1e-12)));
}

namespace
{

template <typename State>
concept Subdividable = requires(State & state) { state.subdivide(Eigen::Index{2}); };

}  // namespace

// subdivide() exists for a regular grid with a shared cell covariance and not for an irregular
// point grid, whose cells are PointCells, or a regular grid with a covariance per cell.
TEST(GridGaussian, OnlyARegularGridWithOneCellCovarianceSubdivides)
{
    using Regular = decltype(regularGrid<State, Position>(Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones(), {2, 2}));
    using Irregular = decltype(pointGrid<State, Position>(Eigen::Matrix2d::Zero()));
    using RegularPerCell = decltype(regularGrid<State, Position>(
        Eigen::Vector2d::Zero(),
        Eigen::Vector2d::Ones(),
        {2, 2},
        std::vector<Eigen::Matrix2d>{}
    ));
    static_assert(Regular::Regular && !Irregular::Regular && RegularPerCell::Regular);
    static_assert(std::is_same_v<Irregular::CellsType, Emrys::PointCells<Position>>);
    static_assert(Subdividable<GridGaussianParams<Regular>>);
    static_assert(Subdividable<GridGaussianParams<Regular, PerPointCovariance>>);
    static_assert(!Subdividable<GridGaussianParams<Irregular>>);
    static_assert(!Subdividable<GridGaussianParams<RegularPerCell, PerPointCovariance>>);
}

// Splitting cells whose covariance is that of a uniform box leaves the collapsed state unchanged:
// the children's spread and covariances add up to the parent's covariance.
template <typename Covariance>
void
expectSubdivisionKeepsTheCollapsedState(Eigen::Index factor)
{
    auto const spacing = Eigen::Vector2d{2, 0.5};
    Eigen::Matrix2d const box = (spacing.array().square() / 12).matrix().asDiagonal();
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-10, 5}, spacing, {3, 4}, box);
    auto state = GridGaussianParams{grid, initialRest(), Covariance{}};
    Eigen::ArrayXd weights = Eigen::ArrayXd::LinSpaced(12, 1, 12);
    weights(5) = 0;  // a dead cell has no children
    ASSERT_TRUE(state.setWeights(Emrys::CategoricalParams{grid.cells(), weights.log()}));
    ASSERT_EQ(state.size(), 11);
    // Weights that give every live cell weight zero are refused, and the weights stay as they were
    // ([update-outcomes]).
    Eigen::ArrayXd const zero = Eigen::ArrayXd::Zero(12);
    auto const refused = state.setWeights(Emrys::CategoricalParams{grid.cells(), zero.log()});
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error(), Emrys::WeightError::ZeroSum);
    ASSERT_EQ(state.size(), 11);
    auto const before = state.toDensity()->collapsed();

    state.subdivide(factor);
    Eigen::Index const children = factor * factor;
    ASSERT_EQ(state.size(), 11 * children);
    EXPECT_TRUE(std::is_sorted(state.cells().begin(), state.cells().end()));
    auto const & refined = state.grid();
    EXPECT_EQ(refined.size(), 12 * children);
    EXPECT_TRUE(refined.spacing().isApprox(spacing / double(factor), 1e-15));
    EXPECT_TRUE(refined.cellCovariance(0).isApprox(box / double(children), 1e-15));
    auto const after = state.toDensity()->collapsed();
    EXPECT_TRUE(after.mean().isApprox(before.mean(), 1e-12));
    EXPECT_TRUE(after.covarianceLower().isApprox(before.covarianceLower(), 1e-12));

    // Cell (2, 3) of the old grid becomes (2 k + a, 3 k + b), each with a share of its
    // probability, around its center.
    Eigen::Vector2d const parentCenter = grid.center(grid.cells().value({2, 3}));
    double const parentProbability = weights(grid.cells().value({2, 3})) / weights.sum();
    Eigen::Vector2d meanOfChildren = Eigen::Vector2d::Zero();
    for (Eigen::Index a = 0; a < factor; ++a)
    {
        for (Eigen::Index b = 0; b < factor; ++b)
        {
            auto const i = state.find(refined.cells().value({2 * factor + a, 3 * factor + b}));
            ASSERT_TRUE(i.has_value());
            EXPECT_NEAR(std::exp(state.logWeight(*i)), parentProbability / double(children), 1e-14);
            EXPECT_EQ(state.conditional(*i).mean(), initialRest().mean());
            meanOfChildren += state.center(*i) / double(children);
        }
    }
    EXPECT_TRUE(meanOfChildren.isApprox(parentCenter, 1e-14));
    EXPECT_FALSE(state.find(refined.cells().value({1 * factor, 1 * factor})).has_value());
}

// Splitting each live cell into factor-squared children with the uniform-box covariance leaves the
// collapsed state unchanged, keeps the cells sorted, shares each parent's probability among its
// children about its center, and gives a dead cell no children, for factors 2 and 3 and both
// covariance forms.
TEST(GridGaussian, SubdivisionKeepsTheCollapsedState)
{
    expectSubdivisionKeepsTheCollapsedState<SharedCovariance>(2);
    expectSubdivisionKeepsTheCollapsedState<SharedCovariance>(3);
    expectSubdivisionKeepsTheCollapsedState<PerPointCovariance>(2);
}

// upkeep::whenSize(std::less{}, 4, upkeep::subdivide(2)) subdivides when fewer than four cells are live, not after, and
// each child gets a copy of its parent's Gaussian.
TEST(GridGaussian, SubdivisionCarriesEachCellsGaussian)
{
    // Cells with Gaussians of their own: each child gets a copy of its parent's.
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{0, 0}, Eigen::Vector2d{20, 20}, {3, 1});
    auto filter = RbPointMassFilter{makeModel(), grid, initialRest(), PerPointCovariance{}};
    ASSERT_TRUE(filter.update(makeRange(rangeFrom(Eigen::Vector2d{20, 0}, 1, 0.5), beacons[1])));
    auto parents = std::vector<GaussianParams<Rest>>{};
    for (Eigen::Index i = 0; i < 3; ++i)
    {
        parents.push_back(filter.state().conditional(i));
    }
    ASSERT_NE(parents[0].mean(), parents[1].mean());

    auto const refine = upkeep::whenSize(std::less{}, 4, upkeep::subdivide(2));
    ASSERT_TRUE(refine(filter.state()).value());
    ASSERT_EQ(filter.state().size(), 12);
    EXPECT_FALSE(refine(filter.state()).value());  // 12 cells are enough
    auto const & refined = filter.state().grid();
    for (Eigen::Index i = 0; i < filter.state().size(); ++i)
    {
        auto const coordinates = refined.cells().coordinates(filter.state().cell(i));
        auto const & parent = parents[std::size_t(coordinates[0] / 2)];
        EXPECT_EQ(filter.state().conditional(i).mean(), parent.mean()) << i;
        EXPECT_EQ(filter.state().conditional(i).covarianceLower(), parent.covarianceLower()) << i;
    }
}

// Starting on a 5-unit grid and pruning and subdividing whenever fewer than 100 cells are live
// reaches a 0.625-unit grid with under 1000 cells alive at once, the position within 1 unit, and
// the bias within three standard deviations.
TEST(RbPointMassFilter, RefinesACoarseGrid)
{
    // The receiver of LocalizesOnAFineGrid on a 5 m grid of 441 cells, each widened by its own
    // box. Pruning and subdividing whenever fewer than 100 cells are left reach a 0.625 m grid.
    auto rng = std::mt19937_64{3};
    auto normal = std::normal_distribution<double>{};
    double const spacing = 5;
    Eigen::Matrix2d const box = Eigen::Matrix2d::Identity() * spacing * spacing / 12;
    auto const grid =
        regularGrid<State, Position>(Eigen::Vector2d{-50, -50}, Eigen::Vector2d{spacing, spacing}, {21, 21}, box);
    auto filter = RbPointMassFilter{makeModel(), grid, initialRest()};
    auto const prune = upkeep::pruneBelow(1e-9);
    auto const refine = upkeep::whenSize(std::less{}, 100, upkeep::subdivide(2));

    auto const truth = Eigen::Vector2d{17.3, -8.6};
    double bias = 1.0;
    Eigen::Index mostCells = 0;
    for (int k = 0; k < 60; ++k)
    {
        bias += 0.05;
        std::size_t const b = std::size_t(k) % beacons.size();
        filter.propagate(timeStep);
        auto const result = filter.update(makeRange(
            rangeFrom(truth, b, bias) + std::sqrt(rangeVariance) * normal(rng),
            beacons[b],
            methods::linearized()
        ));
        ASSERT_TRUE(result);
        ASSERT_TRUE(result->accepted);
        ASSERT_TRUE(prune(filter.state()).has_value());
        if (filter.state().grid().spacing()(0) > 0.7)
        {
            ASSERT_TRUE(refine(filter.state()).has_value());
        }
        mostCells = std::max(mostCells, filter.state().size());
    }
    // Over 20 seeds the position error is at most 0.48 m, at most 324 cells are alive at once,
    // and the bias error is within twice its standard deviation.
    auto const & state = filter.state();
    EXPECT_DOUBLE_EQ(state.grid().spacing()(0), 0.625);
    EXPECT_LT(mostCells, 1000);
    auto const estimate = state.toDensity()->collapsed();
    EXPECT_LT((estimate.mean().head<2>() - truth).norm(), 1.0) << estimate.mean().transpose();
    EXPECT_LT((state.center(state.mostProbable()) - truth).norm(), 1.0);
    EXPECT_LT(std::abs(estimate.mean()(2) - bias), 3 * std::sqrt(estimate.covarianceLower()(2, 2)));
}

namespace
{

template <typename Covariance>
void
checkLikelihoodLeavesTheRest()
{
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-50, -50}, Eigen::Vector2d{5, 5}, {21, 21});
    auto filter = RbPointMassFilter{makeModel(), grid, initialRest(), Covariance{}};
    auto const truth = Eigen::Vector2d{17.3, -8.6};
    filter.propagate(timeStep);
    // A range to a beacon off the grid: the first beacon lies on a grid point, where the range's
    // Jacobian is undefined, so a cell with its own covariance has an innovation covariance of NaN
    // there and the update fails [innovation-cholesky].
    ASSERT_TRUE(filter.update(makeRange(rangeFrom(truth, 1, 0.5), beacons[1])));
    auto const before = filter.state();
    auto const range = quantizedRanges(truth)[1];
    auto const result = filter.update(range.measurement());
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->accepted);
    EXPECT_EQ(result->innovationSize(), 0);

    Eigen::ArrayXd joint = Eigen::ArrayXd{before.size()};
    for (Eigen::Index i = 0; i < before.size(); ++i)
    {
        joint(i) = before.logWeights()(i) + range.logLikelihood(before.center(i));
    }
    double const evidence = std::log(joint.exp().sum());
    EXPECT_NEAR(result->logLikelihood(), evidence, 1e-12);

    // The cells whose likelihood underflows to zero are removed; the others keep their Gaussians.
    auto const & after = filter.state();
    EXPECT_EQ(after.size(), joint.isFinite().count());
    EXPECT_LT(after.size(), before.size());
    for (Eigen::Index i = 0; i < after.size(); ++i)
    {
        auto const k = before.find(after.cell(i));
        ASSERT_TRUE(k);
        EXPECT_NEAR(after.logWeights()(i), joint(*k) - evidence, 1e-12);
        EXPECT_EQ(after.conditional(i).mean(), before.conditional(*k).mean());
        EXPECT_EQ(after.conditional(i).covarianceLower(), before.conditional(*k).covarianceLower());
    }
}

}  // namespace

// In a Rao-Blackwellized grid over the position, with a clock bias and drift as the rest, a
// likelihood over the position alone multiplies each cell's probability by the likelihood at its
// center, removes the cells where it underflows to zero, and leaves every other cell's Gaussian
// exactly as it was, under both covariance forms.
TEST(RbPointMassFilter, ALikelihoodOverTheGridLeavesTheRest)
{
    checkLikelihoodLeavesTheRest<SharedCovariance>();
    checkLikelihoodLeavesTheRest<PerPointCovariance>();
}

// A Rao-Blackwellized grid prints its cell count and the dimension on the first line, then the
// lines the collapsed Gaussian prints under its own first line.
TEST(RbPointMassFilter, PrintsItsStateCollapsed)
{
    auto const spacing = Eigen::Vector2d{2, 0.5};
    Eigen::Matrix2d const box = (spacing.array().square() / 12).matrix().asDiagonal();
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-10, 5}, spacing, {3, 4}, box);
    auto const state = GridGaussianParams{grid, initialRest(), SharedCovariance{}};
    std::string const text = printed(state);
    EXPECT_EQ(text.substr(0, text.find('\n')), "Rao-Blackwellized grid of 12 cells of dimension 4");
    EXPECT_EQ(afterFirstLine(text), afterFirstLine(printed(state.toDensity()->collapsed())));
}

// The collapse is the density's (decisions.md [params-and-density]): toDensity() factorizes the
// cells' Gaussians, so a covariance that isn't positive definite fails it, shared or per cell, and
// prints as its error. A filter's step changes the state, so a density made before it is stale
// [view-stamp].
TEST(GridGaussian, ItsDensityChecksTheCells)
{
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-10, 5}, Eigen::Vector2d{2, 0.5}, {3, 4});
    auto const state = GridGaussianParams{grid, initialRest(), SharedCovariance{}};
    auto const density = state.toDensity();
    ASSERT_TRUE(density);
    EXPECT_EQ(density->moments().mean(), density->collapsed().mean());
    EXPECT_EQ(density->size(), 12);

    auto broken = initialRest();
    broken.setCovariance(-broken.covarianceLower());
    auto const shared = GridGaussianParams{grid, broken, SharedCovariance{}};
    EXPECT_EQ(shared.toDensity().error(), Emrys::GaussianError::NotPositiveDefinite);
    auto const perCell = GridGaussianParams{grid, broken, PerPointCovariance{}};
    EXPECT_EQ(perCell.toDensity().error(), Emrys::GaussianError::NotPositiveDefinite);
    EXPECT_NE(printed(perCell).find("not positive definite"), std::string::npos) << printed(perCell);
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)

TEST(GridGaussianDeathTest, ADensityReadAfterAStepFails)
{
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-10, 5}, Eigen::Vector2d{2, 0.5}, {3, 4});
    auto filter = RbPointMassFilter{makeModel(), grid, initialRest()};
    auto const before = filter.state().toDensity();
    ASSERT_TRUE(before);
    EXPECT_DEATH(
        {
            filter.propagate(0.1);
            std::ignore = before->collapsed();
        },
        "changed while a view"
    );
}

#endif
