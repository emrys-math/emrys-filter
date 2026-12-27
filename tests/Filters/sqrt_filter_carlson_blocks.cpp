// updates::Carlson (decisions.md [covariance-update-forms]) where a square-root filter does more with the root than
// update it: carries it to an attitude's new mean, keeps a considered block, and updates the Gaussian of each cell of a
// Rao-Blackwellized grid, with a covariance of its own and with a shared one. Each must equal the covariance form.
// Headers under test: Models/FormSteps.h, Filters/RbUpdate.h.

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "Filters/rb_forms_problem.h"
#include "Models/consider_problem.h"

using Emrys::KalmanFilter;
using Emrys::SqrtKalmanFilter;
using Emrys::toSqrt;

namespace updates = Emrys::updates;
namespace forms = EmrysTest::FormFilters;
namespace considering = EmrysTest::Consider;
namespace blocks = EmrysTest::RbForms;

namespace
{

// The root of a filter's state is lower triangular with no negative entry on its diagonal.
template <typename Filter>
void
expectLowerRoot(Filter const & filter)
{
    auto const & root = filter.state().root();
    EXPECT_TRUE(root.template triangularView<Eigen::StrictlyUpper>().toDenseMatrix().isZero(0.0));
    EXPECT_TRUE((root.diagonal().array() >= 0.0).all());
}

}  // namespace

// On an attitude, whose update carries the covariance to the new mean by the reset, the state is the covariance form's.
TEST(SqrtFilterCarlsonBlocks, CarriesTheRootOnAnAttitude)
{
    namespace unequal = EmrysTest::UnequalDimensions;
    Eigen::Vector3d const body = Eigen::Vector3d::UnitX();
    Eigen::Matrix3d const noise{{0.002, 0.001, 0.0}, {0.001, 0.003, 0.0}, {0.0, 0.0, 0.001}};
    auto const model = Emrys::measurementModel(
        [body]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return EmrysTest::rotate(Eigen::Matrix<T, 4, 1>{Emrys::block<unequal::Orientation>(inSpace, x)}, body)
                .eval();
        },
        Emrys::reads(Emrys::path<unequal::Orientation>),
        additiveNoise(GaussianParams<Linear<3>>{Eigen::Vector3d::Zero(), noise})
    );
    Eigen::Vector3d const observed = EmrysTest::rotate(
        EmrysTest::multiply(unequal::turned, EmrysTest::exponential(Eigen::Vector3d{0.2, -0.1, 0.15})),
        body
    );
    auto kalman = KalmanFilter{forms::makeAttitudeModel(), forms::makeAttitudeInitial()};
    auto root = SqrtKalmanFilter{forms::makeAttitudeModel(), toSqrt(forms::makeAttitudeInitial()).value()};
    auto const before = kalman.state();
    ASSERT_TRUE(kalman.update(observe(methods::linearized(), model, observed)));
    ASSERT_TRUE(root.update(observe(methods::linearized(), model, observed, updates::carlson())));
    forms::expectSameState(root.state(), kalman.state(), 1e-12);
    expectLowerRoot(root);
    // The attitude moved enough for the reset to matter.
    EXPECT_GT(Emrys::minus(before.space(), root.state().mean(), before.mean()).template head<3>().norm(), 0.05);
}

// A considered block, the bias the model reads or the drift it does not, keeps its mean exactly and its variance to
// rounding, and the rest of the posterior is the covariance form's consider update.
TEST(SqrtFilterCarlsonBlocks, ConsidersABlock)
{
    namespace c = considering;
    auto const prior = c::makePrior();
    auto const check = [&](auto const & considered, Eigen::Index row) {
        auto const model = c::makeRangeModel(c::rangeNoise);
        auto const z = c::Vector1{5.6};
        auto const process = Emrys::blockwise(
            Emrys::RandomWalk<c::Position>{0.1},
            Emrys::RandomWalk<c::Bias>{0.1},
            Emrys::RandomWalk<c::Drift>{0.1}
        );
        auto kalman = KalmanFilter{process, prior};
        auto root = SqrtKalmanFilter{process, toSqrt(prior).value()};
        auto const expected = kalman.update(observe(methods::linearized(), model, z, considered));
        auto const actual = root.update(observe(methods::linearized(), model, z, considered, updates::carlson()));
        ASSERT_TRUE(expected && actual);
        EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), 1e-12);
        forms::expectSameState(root.state(), kalman.state(), 1e-13);
        EXPECT_EQ(root.state().mean()(row), prior.mean()(row));
        EXPECT_NEAR(root.state().covariance().value()(row, row), prior.covarianceLower()(row, row), 1e-14);
        expectLowerRoot(root);
    };
    check(Emrys::consider(Emrys::path<c::Bias>), c::biasRow);
    check(Emrys::consider(Emrys::path<c::Drift>), c::driftRow);
}

// A Rao-Blackwellized grid over the root, with a covariance per cell and with one that every cell shares, each cell's
// Gaussian updated by the range given the cell, keeps the covariance form's probabilities and Gaussians, with and
// without a considered bias.
TEST(SqrtFilterCarlsonBlocks, ARaoBlackwellizedGridMatchesTheCovarianceForm)
{
    auto const check = [](auto covariance, auto const &... args) {
        auto const cells =
            Emrys::regularGrid<blocks::State, blocks::Place>(blocks::Vector1{-3.0}, blocks::Vector1{0.25}, {33});
        auto const model = Emrys::blockwise(RandomWalk<blocks::Rate>{0.3}, RandomWalk<blocks::Bias>{0.05});
        auto root =
            RbPointMassFilter{model, Emrys::GridGaussianParams{cells, toSqrt(blocks::makeRest()).value(), covariance}};
        auto expected = RbPointMassFilter{model, Emrys::GridGaussianParams{cells, blocks::makeRest(), covariance}};
        for (double const z : {3.4, 3.1, 3.9})
        {
            ASSERT_TRUE(root.propagate(blocks::timeStep));
            expected.propagate(blocks::timeStep);
            blocks::expectSameUpdate(
                root.update(blocks::makeRange(z, methods::linearized(), 0.3, updates::carlson(), args...)),
                expected.update(blocks::makeRange(z, methods::linearized(), 0.3, args...)),
                "update"
            );
            blocks::expectSameState(root.state(), expected.state(), "state");
        }
    };
    check(PerPointCovariance{});
    check(SharedCovariance{});
    check(SharedCovariance{}, Emrys::consider(Emrys::path<blocks::Bias>));
}
