// transform() of models, in Models/Transform.h (internal::ModelTransform) and Models/Batched.h
// (internal::callBatchedWithJacobians()), over the forms a model's function takes that the other tests give it one
// at a time: a batched model under a sigma-point method that factors out an affine input and under Linearized, a
// batched model of the whole state, a batched model with an input that is surely known and one that is uncertain, a
// returned Jacobian of a function that reads a state and a surely known input, a model affine in one input that
// reads a surely known one, and a linear measurement model of dynamic rows; and the automatic differentiation of a
// batched model that gives no Jacobians, where its output space has a difference of its own or a coordinate does not
// depend on the input differentiated. Expected values come from the same models written per point, which the other
// tests check.

#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <type_traits>

using Emrys::additiveNoise;
using Emrys::affine;
using Emrys::block;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::outputSpace;
using Emrys::path;
using Emrys::RadiansPi;
using Emrys::reads;
using Emrys::ScalarOf;
using Emrys::sure;
using Emrys::withCross;
using Emrys::writes;

namespace methods = Emrys::methods;

namespace
{

struct Position : Linear<2>
{};

struct Offset : Linear<2>
{};

struct Scale : Linear<1>
{};

struct Range : Linear<1>
{};

struct Bearing : RadiansPi<>
{};

struct Fix : Linear<2>
{};

std::atomic<int> batchCalls{0};
std::atomic<int> batchColumns{0};

GaussianParams<Position>
makePosition()
{
    return {Position{}, Eigen::Vector2d{3.0, 4.0}, Eigen::Matrix2d{{1.0, 0.3}, {0.3, 2.0}}};
}

GaussianParams<Scale>
makeScale()
{
    return {Scale{}, Eigen::Matrix<double, 1, 1>{0.1}, Eigen::Matrix<double, 1, 1>{0.04}};
}

GaussianParams<Offset>
makeOffset()
{
    return {Offset{}, Eigen::Vector2d{-1.0, 0.5}, Eigen::Matrix2d{{0.5, 0.1}, {0.1, 0.3}}};
}

GaussianParams<Range>
rangeNoise()
{
    return {Range{}, Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.25}};
}

GaussianParams<Fix>
fixNoise()
{
    return {Fix{}, Eigen::Vector2d::Zero(), Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.3}}};
}

template <typename A, typename B>
void
expectSame(A const & a, B const & b, double tolerance = 1e-12)
{
    EXPECT_LT((a.mean() - b.mean()).norm(), tolerance);
    EXPECT_LT((a.covarianceLower() - b.covarianceLower()).norm(), tolerance);
}

// A range scaled by an input, (1 + s) |p|, per point, and batched; the scale is affine.
auto
scaledRange()
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = Emrys::zeros<T>(outSpace);
            y(0) = (T(1) + block<Scale>(inSpace, x)(0))
                 * Eigen::numext::sqrt(T(block<Position>(inSpace, x).squaredNorm()));
            return y;
        },
        reads(path<Position>, path<Scale>),
        writes(path<Range>),
        affine(path<Scale>),
        additiveNoise(rangeNoise())
    );
}

auto
batchedScaledRange()
{
    return measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = ScalarOf<decltype(x)>;
            ++batchCalls;
            batchColumns += int(x.cols());
            auto const p = block<Position>(inSpace, x);
            auto const s = block<Scale>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = (T(1) + s(0, j)) * Eigen::numext::sqrt(T(p.col(j).squaredNorm()));
            }
        },
        Emrys::batched(),
        reads(path<Position>, path<Scale>),
        writes(path<Range>),
        affine(path<Scale>),
        additiveNoise(rangeNoise())
    );
}

// The range from the position moved by an offset, scaled by an input: the offset is the input a test gives as surely
// known, and the scale is uncertain, per point and batched.
auto
movedRange()
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = Emrys::zeros<T>(outSpace);
            y(0) = (T(1) + block<Scale>(inSpace, x)(0))
                 * Eigen::numext::sqrt(T((block<Position>(inSpace, x) + block<Offset>(inSpace, x)).squaredNorm()));
            return y;
        },
        reads(path<Position>, path<Offset>, path<Scale>),
        writes(path<Range>),
        additiveNoise(rangeNoise())
    );
}

auto
batchedMovedRange()
{
    return measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = ScalarOf<decltype(x)>;
            auto const p = block<Position>(inSpace, x);
            auto const o = block<Offset>(inSpace, x);
            auto const s = block<Scale>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = (T(1) + s(0, j)) * Eigen::numext::sqrt(T((p.col(j) + o.col(j)).squaredNorm()));
            }
        },
        Emrys::batched(),
        reads(path<Position>, path<Offset>, path<Scale>),
        writes(path<Range>),
        additiveNoise(rangeNoise())
    );
}

}  // namespace

// A batched model that is affine in an input is called once over the points of a sigma-point method, the coordinates
// of the affine input factored out and differentiated through the batch, and transform() of it, and of it under
// Linearized, is the per-point model's.
TEST(TransformModels, ABatchedModelAffineInAnInputTransformsAsThePerPointModelDoes)
{
    auto const position = makePosition();
    auto const scale = makeScale();
    auto const check = [&](auto const & method) {
        batchCalls = 0;
        auto const batched = Emrys::transform(method, batchedScaledRange(), position, scale);
        EXPECT_GE(batchCalls, 1);
        expectSame(batched, Emrys::transform(method, scaledRange(), position, scale));
    };
    check(methods::linearized());
    check(methods::unscented());
    check(methods::cubature());
    // The unscented transform of the factored model: one call over the five points of the position.
    batchCalls = 0;
    batchColumns = 0;
    std::ignore = Emrys::transform(methods::unscented(), batchedScaledRange(), position, scale);
    EXPECT_EQ(batchCalls, 1);
    EXPECT_EQ(batchColumns, 5);
}

// A batched model that reads a surely known input, with another input uncertain, is given the known input as it is at
// each point, and transforms as the per-point model does.
TEST(TransformModels, ABatchedModelWithASurelyKnownInputTransformsAsThePerPointModelDoes)
{
    auto const position = makePosition();
    auto const scale = makeScale();
    auto const offset = sure<Offset>(Eigen::Vector2d{-1.0, 0.5});
    auto const check = [&](auto const & method) {
        expectSame(
            Emrys::transform(method, batchedMovedRange(), position, offset, scale),
            Emrys::transform(method, movedRange(), position, offset, scale)
        );
    };
    check(methods::linearized());
    check(methods::unscented());
    check(methods::cubature());
}

// A model affine in an input that reads a surely known one, given first, is factored as the same model with the known
// value written into its function: the known input takes no coordinates of the joint input.
TEST(TransformModels, AFactoredModelWithASurelyKnownInputTransformsAsTheModelWithTheValueBuiltIn)
{
    auto const position = makePosition();
    auto const scale = makeScale();
    Eigen::Vector2d const shift{-1.0, 0.5};
    auto const factored = measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = Emrys::zeros<T>(outSpace);
            y(0) = (T(1) + block<Scale>(inSpace, x)(0))
                 * Eigen::numext::sqrt(T((block<Position>(inSpace, x) + block<Offset>(inSpace, x)).squaredNorm()));
            return y;
        },
        reads(path<Offset>, path<Position>, path<Scale>),
        writes(path<Range>),
        affine(path<Scale>),
        additiveNoise(rangeNoise())
    );
    auto const builtIn = measurementModel(
        [shift]<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = Emrys::zeros<T>(outSpace);
            Eigen::Matrix<T, 2, 1> const moved = block<Position>(inSpace, x) + shift.cast<T>();
            y(0) = (T(1) + block<Scale>(inSpace, x)(0)) * Eigen::numext::sqrt(T(moved.squaredNorm()));
            return y;
        },
        reads(path<Position>, path<Scale>),
        writes(path<Range>),
        affine(path<Scale>),
        additiveNoise(rangeNoise())
    );
    auto const offset = sure<Offset>(shift);
    expectSame(
        Emrys::transform(methods::unscented(), factored, offset, position, scale),
        Emrys::transform(methods::unscented(), builtIn, position, scale)
    );
}

// A batched model of the whole state, which reads and writes the state's one space, transforms as the per-point
// model does, with the output space from the noise it is given.
TEST(TransformModels, ABatchedModelOfTheWholeStateTransformsAsThePerPointModelDoes)
{
    auto const state =
        GaussianParams<Linear<2>>{Linear<2>{}, Eigen::Vector2d{3.0, 4.0}, Eigen::Matrix2d{{1.0, 0.3}, {0.3, 2.0}}};
    auto const perPoint = measurementModel(
        []<typename T>(auto const & x) {
            return Eigen::Matrix<T, 2, 1>{Eigen::numext::sqrt(T(x.squaredNorm())), x(0) * x(1)};
        },
        additiveNoise(fixNoise())
    );
    auto const batched = measurementModel(
        [](auto const & x, auto & y) {
            using T = ScalarOf<decltype(x)>;
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = Eigen::numext::sqrt(T(x.col(j).squaredNorm()));
                Emrys::values(y)(1, j) = x(0, j) * x(1, j);
            }
        },
        Emrys::batched(),
        additiveNoise(fixNoise())
    );
    auto const check = [&](auto const & method) {
        expectSame(Emrys::transform(method, batched, state), Emrys::transform(method, perPoint, state));
    };
    check(methods::linearized());
    check(methods::unscented());
    check(methods::cubature());
}

// A function that returns its Jacobian over a state and a surely known input, so with one uncertain input, gives the
// Jacobian of the state alone, and the transform of it under Linearized is the automatic differentiation's.
TEST(TransformModels, AReturnedJacobianOfAFunctionThatReadsASurelyKnownInputIsTheStatesAlone)
{
    auto const position = makePosition();
    Eigen::Vector2d const shift{-1.0, 0.5};
    auto const automatic = [](auto const & inSpace, auto const & x) {
        using T = ScalarOf<decltype(x)>;
        using std::atan2;
        using std::sqrt;
        Eigen::Matrix<T, 2, 1> const d = block<Position>(inSpace, x) + block<Offset>(inSpace, x);
        return Eigen::Matrix<T, 2, 1>{sqrt(d.squaredNorm()), atan2(d(1), d(0))};
    };
    auto const supplied = [&](auto const & inSpace, Eigen::Matrix<double, 4, 1> const & joint, auto & output) {
        Eigen::Vector2d const d =
            Eigen::Vector2d{block<Position>(inSpace, joint)} + Eigen::Vector2d{block<Offset>(inSpace, joint)};
        double const r2 = d.squaredNorm();
        double const r = std::sqrt(r2);
        Emrys::value(output) = Eigen::Vector2d{r, std::atan2(d(1), d(0))};
        if (Emrys::wantsJacobians(output))
        {
            Eigen::Matrix<double, 2, 4> jacobian;
            jacobian << d(0) / r, d(1) / r, d(0) / r, d(1) / r, -d(1) / r2, d(0) / r2, -d(1) / r2, d(0) / r2;
            Emrys::jacobian(output) = jacobian;
        }
    };
    auto const known = sure<Offset>(shift);
    auto const read = reads(path<Position>, path<Offset>);
    auto const output = outputSpace(Linear<2>{});
    auto const fromAutomatic =
        Emrys::transform(methods::linearized(), automatic, read, output, withCross(position), known);
    auto const fromSupplied = Emrys::transform(
        methods::linearized(),
        supplied,
        Emrys::writesJacobians(),
        read,
        output,
        withCross(position),
        known
    );
    expectSame(fromAutomatic.output(), fromSupplied.output());
    EXPECT_LT((fromAutomatic.crossCovariance() - fromSupplied.crossCovariance()).norm(), 1e-12);
}

// A linear measurement model of dynamic rows, with no noise to name the output space, has the output space of its
// rows, and transforms as the matrix product does.
TEST(TransformModels, ALinearModelOfDynamicRowsTransformsAsTheMatrixProductDoes)
{
    Eigen::MatrixXd h(3, 2);
    h << 1.0, 0.5, -0.5, 2.0, 0.0, 1.5;
    auto const state = makePosition();
    auto const model = measurementModel(affine(h));
    Eigen::MatrixXd const covariance = state.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::MatrixXd const expected = h * covariance * h.transpose();
    auto const check = [&](auto const & method) {
        auto const output = Emrys::transform(method, model, state);
        ASSERT_EQ(output.mean().size(), 3);
        EXPECT_LT((output.mean() - h * state.mean()).norm(), 1e-12);
        Eigen::MatrixXd const actual = output.covarianceLower().template selfadjointView<Eigen::Lower>();
        EXPECT_LT((actual - expected).norm(), 1e-12);
    };
    check(methods::linearized());
    check(methods::unscented());
}

// The automatic differentiation of a batched model that gives no Jacobians, with a bearing in an output space that
// has a difference of its own, and a range that does not depend on the offset the factored transform differentiates
// in, gives the per-point model's moments: the difference of the bearing is the output space's, and the range's
// derivative with respect to the offset is zero.
TEST(TransformModels, AutomaticDifferentiationOfABatchedModelUsesTheOutputSpacesDifferenceAndZeroDerivatives)
{
    auto const position = makePosition();
    auto const offset = makeOffset();

    struct Polar : Emrys::Composite<Range, Bearing>
    {};

    auto const perPoint = measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = Emrys::zeros<T>(outSpace);
            auto const p = block<Position>(inSpace, x);
            auto const o = block<Offset>(inSpace, x);
            block<Range>(outSpace, y)(0) = Eigen::numext::sqrt(T(p.squaredNorm()));
            block<Bearing>(outSpace, y)(0) = Eigen::numext::atan2(T(p(1) + o(1)), T(p(0) + o(0)));
            return y;
        },
        reads(path<Position>, path<Offset>),
        writes(path<Range>, path<Bearing>),
        affine(path<Offset>),
        additiveNoise(GaussianParams<Polar>{Polar{}, Eigen::Vector2d::Zero(), Eigen::Matrix2d{{0.1, 0.0}, {0.0, 0.02}}})
    );
    auto const batched = measurementModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, auto & y) {
            using T = ScalarOf<decltype(x)>;
            auto const p = block<Position>(inSpace, x);
            auto const o = block<Offset>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                block<Range>(outSpace, Emrys::values(y))(0, j) = Eigen::numext::sqrt(T(p.col(j).squaredNorm()));
                block<Bearing>(outSpace, Emrys::values(y))(0, j) =
                    Eigen::numext::atan2(T(p(1, j) + o(1, j)), T(p(0, j) + o(0, j)));
            }
        },
        Emrys::batched(),
        reads(path<Position>, path<Offset>),
        writes(path<Range>, path<Bearing>),
        affine(path<Offset>),
        additiveNoise(GaussianParams<Polar>{Polar{}, Eigen::Vector2d::Zero(), Eigen::Matrix2d{{0.1, 0.0}, {0.0, 0.02}}})
    );
    auto const check = [&](auto const & method) {
        expectSame(
            Emrys::transform(method, batched, position, offset),
            Emrys::transform(method, perPoint, position, offset)
        );
    };
    check(methods::unscented());
    check(methods::cubature());
}
