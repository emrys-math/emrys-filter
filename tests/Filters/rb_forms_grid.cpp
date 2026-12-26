// RbPointMassFilter over the square-root and U-D forms ([rb-point-mass], [gaussian-forms]): a grid whose cells hold
// factors keeps the probabilities and Gaussians of the grid whose cells hold covariances, to rounding, where the model
// leaves the block, with a shared covariance and with one per cell, by a time step, a fixed step, and a sigma-point
// method, with a gate; and where the model moves the block, which conditions and merges the cells' Gaussians in their
// factors. A propagation of factors returns whether it succeeded, and one that fails leaves the state as it was.
// Headers under test: Filters/RbPointMassFilter.h, Filters/RbForms.h, Filters/RbUpdate.h, Distributions/GridGaussian.h.

#include "Filters/rb_forms_problem.h"

using namespace EmrysTest::RbForms;

namespace
{

auto
makeCells()
{
    return Emrys::regularGrid<State, Place>(Vector1{-3.0}, Vector1{0.25}, {33});
}

// The rest moves and the place does not.
auto
makeRestModel(double density = 0.3)
{
    return Emrys::blockwise(RandomWalk<Rate>{density}, RandomWalk<Bias>{0.05});
}

template <typename Covariance, typename Convert, typename Make, typename Move, typename Fix>
void
expectSameRun(std::string const & name, Make const & make, Move const & move, Fix const & fix)
{
    auto filter = make(Emrys::GridGaussianParams{makeCells(), Convert{}(makeRest()), Covariance{}});
    auto expected = make(Emrys::GridGaussianParams{makeCells(), makeRest(), Covariance{}});
    for (double const z : {3.4, 3.1, 3.9, 4.2})
    {
        ASSERT_TRUE(succeeds([&] {
            return move(filter);
        })) << name;
        ASSERT_TRUE(succeeds([&] {
            return move(expected);
        })) << name;
        expectSameState(filter.state(), expected.state(), name + ", propagated");
        expectSameUpdate(fix(filter, z), fix(expected, z), name);
        expectSameState(filter.state(), expected.state(), name + ", updated");
    }
}

template <typename Make, typename Move, typename Fix>
void
expectEveryFormRuns(Make const & make, Move const & move, Fix const & fix)
{
    expectSameRun<SharedCovariance, AsRoot>("shared roots", make, move, fix);
    expectSameRun<PerPointCovariance, AsRoot>("roots per cell", make, move, fix);
    expectSameRun<SharedCovariance, AsUd>("shared U-D factors", make, move, fix);
    expectSameRun<PerPointCovariance, AsUd>("U-D factors per cell", make, move, fix);
}

auto const overStep = [](auto & filter) {
    return filter.propagate(timeStep);
};

auto const byRange = [](auto & filter, double z) {
    return filter.update(makeRange(z));
};

}  // namespace

TEST(RbFormsGrid, AStaticBlockMatchesTheCovarianceForm)
{
    expectEveryFormRuns(
        [](auto state) {
            return RbPointMassFilter{makeRestModel(), std::move(state)};
        },
        overStep,
        byRange
    );
    expectEveryFormRuns(
        [](auto state) {
            return RbPointMassFilter{makeRestModel(), std::move(state), methods::cubature()};
        },
        overStep,
        [](auto & filter, double z) {
            return filter.update(makeRange(z, methods::cubature()));
        }
    );
}

// A fixed-step model caches what the form's propagation reads: the transition and a root of the noise.
TEST(RbFormsGrid, AFixedStepMatchesTheCovarianceForm)
{
    auto const make = [](auto state) {
        return RbPointMassFilter{Emrys::fixedStep(makeRestModel(), timeStep), std::move(state)};
    };
    expectEveryFormRuns(
        make,
        [](auto & filter) {
            return filter.propagate();
        },
        byRange
    );
    expectEveryFormRuns(
        make,
        [](auto & filter) {
            return filter.propagate(Emrys::Steps{2});
        },
        byRange
    );
}

// A gate that rejects a cell removes it, in every form.
TEST(RbFormsGrid, AGateMatchesTheCovarianceForm)
{
    auto const make = [](auto state) {
        return RbPointMassFilter{makeRestModel(), std::move(state)};
    };
    auto const gated = [](auto & filter, double z) {
        return filter.update(makeRange(z), reductions::gate(0.6));
    };
    expectSameRun<PerPointCovariance, AsRoot>("gated roots", make, overStep, gated);
    expectSameRun<PerPointCovariance, AsUd>("gated U-D factors", make, overStep, gated);
}

// Where the model moves the place, probability passes between the cells: each cell's whole state is propagated in the
// form, conditioned on the place at each center within the factors, and the Gaussians that reach a cell are merged with
// no covariance formed.
TEST(RbFormsGrid, AMovingBlockMatchesTheCovarianceForm)
{
    auto const check = [](auto const & make, auto const & move) {
        expectSameRun<PerPointCovariance, AsRoot>("moving roots", make, move, byRange);
        expectSameRun<PerPointCovariance, AsUd>("moving U-D factors", make, move, byRange);
    };
    check(
        [](auto state) {
            return RbPointMassFilter{makeModel(), std::move(state)};
        },
        overStep
    );
    check(
        [](auto state) {
            return RbPointMassFilter{Emrys::fixedStep(makeModel(), timeStep), std::move(state)};
        },
        [](auto & filter) {
            return filter.propagate(Emrys::Steps{2});
        }
    );
}

// Cells known exactly, moved without process noise by an unscented step with a negative center weight, have no factors:
// propagate() returns the error, over a step and over several, and leaves every cell as it was. Without process noise
// on the block, a moving block has no density, in every form.
TEST(RbFormsGrid, APropagationThatFailsLeavesTheState)
{
    auto const check = [](auto covariance) {
        auto const known = Emrys::SqrtGaussianParams<Rest>{Rest{}, Eigen::Vector2d{0.6, -0.2}, Eigen::Matrix2d::Zero()};
        auto const still = Emrys::blockwise(RandomWalk<Rate>{0.0}, RandomWalk<Bias>{0.0});
        auto const state = Emrys::GridGaussianParams{makeCells(), known, covariance};
        auto filter = RbPointMassFilter{still, state, methods::unscented<0.5, 0.0>()};
        static_assert(std::is_same_v<decltype(filter.propagate(1.0)), std::expected<void, NumericError>>);
        auto const moved = filter.propagate(1.0);
        ASSERT_FALSE(moved);
        EXPECT_EQ(moved.error(), NumericError::NotPositiveDefinite);
        auto fixed = RbPointMassFilter{Emrys::fixedStep(still, 1.0, methods::unscented<0.5, 0.0>()), state};
        EXPECT_FALSE(fixed.propagate(Emrys::Steps{2}));
        for (Index i = 0; i < state.size(); ++i)
        {
            EXPECT_EQ(filter.state().conditional(i).mean(), known.mean()) << i;
            EXPECT_EQ(filter.state().conditional(i).root(), known.root()) << i;
        }
    };
    check(SharedCovariance{});
    check(PerPointCovariance{});

    // The rate is known, so nothing makes the place's motion uncertain.
    Eigen::Vector2d const mean{0.6, -0.2};
    auto const noiseless = [](auto const & known) {
        auto filter =
            RbPointMassFilter{makeModel(0.0), Emrys::GridGaussianParams{makeCells(), known, PerPointCovariance{}}};
        auto const moved = filter.propagate(1.0);
        ASSERT_FALSE(moved);
        EXPECT_EQ(moved.error(), NumericError::NotPositiveDefinite);
        EXPECT_EQ(filter.state().size(), 33);
    };
    noiseless(GaussianParams<Rest>{Rest{}, mean, Eigen::Matrix2d{{0.0, 0.0}, {0.0, 0.8}}});
    noiseless(Emrys::SqrtGaussianParams<Rest>{Rest{}, mean, Eigen::Matrix2d{{0.0, 0.0}, {0.0, 0.9}}});
    noiseless(
        Emrys::UdGaussianParams<Rest>{
            Rest{},
            mean,
            Eigen::Matrix2d{Eigen::Matrix2d::Identity()},
            Eigen::Vector2d{0.0, 0.8}
        }
    );
}
