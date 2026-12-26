// An update given a block that is uncertain, of a batched measurement model, in Models/Measurement.h
// (internal::BlockGivenMeasurement::evaluateBatch()): the sigma points spread the given block with the rest, so the
// batched function is called once over points that each have a column of the given block of their own, and the
// update is the per-point model's.

#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Measurement.h>

#include <gtest/gtest.h>

#include <atomic>

using Emrys::block;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::path;
using Emrys::reads;
using Emrys::ScalarOf;
using Emrys::writes;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Range : Linear<1>
{};

using State = Composite<Position, Velocity>;

std::atomic<int> rangeCalls{0};
std::atomic<int> rangeColumns{0};

GaussianParams<Range>
rangeNoise()
{
    return {Range{}, Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.25}};
}

// The range from the origin to the position, shifted by the velocity's first coordinate, per point and batched, so
// that the given block and the rest both matter.
auto
shiftedRange()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = Emrys::zeros<T>(outSpace);
            y(0) = Eigen::numext::sqrt(T(block<Position>(inSpace, x).squaredNorm())) + block<Velocity>(inSpace, x)(0);
            return y;
        },
        reads(path<Position>, path<Velocity>),
        writes(path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

auto
batchedShiftedRange()
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = ScalarOf<decltype(x)>;
            ++rangeCalls;
            rangeColumns += int(x.cols());
            auto const p = block<Position>(inSpace, x);
            auto const v = block<Velocity>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = Eigen::numext::sqrt(T(p.col(j).squaredNorm())) + v(0, j);
            }
        },
        Emrys::batched(),
        reads(path<Position>, path<Velocity>),
        writes(path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

}  // namespace

// The rest is the velocity, two coordinates, and the given position is uncertain, two more, so the unscented
// transform has 2 * 4 + 1 points, one call over them, each with its own column of the given block.
TEST(BatchedGiven, AnUpdateGivenAnUncertainBlockCallsAMeasurementModelOnce)
{
    using Rest = Emrys::ParticleGaussianParams<State, Position>::RestSpace;
    auto const prior =
        GaussianParams<Rest>{Rest{}, Eigen::Vector2d{0.5, -0.2}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}};
    auto const z = Eigen::Matrix<double, 1, 1>{3.1};
    auto const uncertain =
        GaussianParams<Position>{Position{}, Eigen::Vector2d{3.0, 1.0}, Eigen::Matrix2d{{0.5, 0.1}, {0.1, 0.4}}};
    auto const position = Emrys::given<Position>(State{}, uncertain);
    auto const expected = Emrys::update(prior, observe(Emrys::methods::unscented(), shiftedRange(), z), position);
    ASSERT_TRUE(expected);
    rangeCalls = 0;
    rangeColumns = 0;
    auto const updated = Emrys::update(prior, observe(Emrys::methods::unscented(), batchedShiftedRange(), z), position);
    ASSERT_TRUE(updated);
    EXPECT_EQ(rangeCalls, 1);
    EXPECT_EQ(rangeColumns, 9);
    EXPECT_LT((updated->branches.front().posterior.mean() - expected->branches.front().posterior.mean()).norm(), 1e-12);
    EXPECT_LT(
        (updated->branches.front().posterior.covarianceLower() - expected->branches.front().posterior.covarianceLower())
            .norm(),
        1e-12
    );
    EXPECT_NEAR(updated->logLikelihood(), expected->logLikelihood(), 1e-12);
}
