// The constant items of affine() ([affine-coordinates]), on<Name>(H) and offset(), give the same result under
// Linearized and under a sigma-point method as the model written as one function, in a measurement model, a process
// model, and transform(), with the function called as often and never given the constant input. A model without a
// function, affine() alone, is its exact affine map under both, and a process model of it caches its transition.

#include <cmath>
#include <tuple>

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <EmrysFilter/Distributions.h>
#include <EmrysFilter/Models.h>
#include <EmrysFilter/Spaces.h>

using Emrys::additiveNoise;
using Emrys::affine;
using Emrys::block;
using Emrys::Composite;
using Emrys::Constant;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::offset;
using Emrys::on;
using Emrys::outputSpace;
using Emrys::path;
using Emrys::processModel;
using Emrys::reads;
using Emrys::ScalarOf;
using Emrys::update;
using Emrys::writes;
using Emrys::zeros;

namespace methods = Emrys::methods;

namespace
{

// A place, read by a nonlinear function, a lean, which enters only by a constant matrix, and a drift,
// which moves the place.
struct Place : Linear<2>
{};

struct Lean : Linear<2>
{};

struct Drift : Linear<2>
{};

// A reading of the place: a sighting and a level, each with a constant offset.
struct Seen : Linear<2>
{};

struct Level : Linear<1>
{};

using Reading = Composite<Seen, Level>;

using Surveyed = Composite<Place, Lean, Drift>;

// The constant part: the lean's columns over the reading's three rows, and the offsets of its blocks.
Eigen::Matrix<double, 3, 2>
leanColumns()
{
    return Eigen::Matrix<double, 3, 2>{{0.7, -0.2}, {0.1, 0.5}, {-0.3, 0.4}};
}

Eigen::Vector2d const seenOffset{0.25, -0.5};
Eigen::Matrix<double, 1, 1> const levelOffset{0.75};

// g(place), the part that depends on the place alone, in T.
template <typename T, typename X>
Eigen::Vector<T, 3>
reading(X const & place)
{
    using std::cos;
    using std::sin;
    return Eigen::Vector<T, 3>{
        T(0.1) * place(0) * place(0) + sin(place(1)),
        T(0.2) * place(0) * place(1),
        cos(place(0))
    };
}

// Its Jacobian over the place.
template <typename T, typename X>
Eigen::Matrix<T, 3, 2>
readingJacobian(X const & place)
{
    using std::cos;
    using std::sin;
    return Eigen::Matrix<T, 3, 2>{
        {T(0.2) * place(0), cos(place(1))},
        {T(0.2) * place(1), T(0.2) * place(0)},
        {-sin(place(0)), T(0)}
    };
}

GaussianParams<Surveyed>
surveyed()
{
    Eigen::Matrix<double, 6, 6> a;
    for (int i = 0; i < 6; ++i)
    {
        for (int j = 0; j < 6; ++j)
        {
            a(i, j) = 0.15 * std::sin(1.0 + 2.0 * i + 3.0 * j);
        }
    }
    Eigen::Matrix<double, 6, 1> mean;
    mean << 0.8, -0.3, 0.4, 0.6, -0.2, 0.1;
    return {
        Surveyed{},
        mean,
        Eigen::Matrix<double, 6, 6>{a * a.transpose() + 0.1 * Eigen::Matrix<double, 6, 6>::Identity()}
    };
}

GaussianParams<Reading>
readingNoise()
{
    return {Reading{}, Eigen::Vector3d::Zero(), Eigen::Vector3d{0.04, 0.09, 0.01}.asDiagonal()};
}

template <typename Method>
class ConstantItemsTest : public ::testing::Test
{};

// A linearization and a sigma-point method: the sigma-point rules share the transform that reads a constant item.
using ConstantMethods = ::testing::Types<methods::Linearized, methods::Unscented<>>;

}  // namespace

TYPED_TEST_SUITE(ConstantItemsTest, ConstantMethods);

// A measurement model with on<Lean>(H) and offset() in affine() updates as the model whose function
// adds H lean + c itself, reading the lean with path<Lean> affine, under Linearized and Unscented, with the
// function called as often and given the place alone; with a function that returns its Jacobian and
// with one that a method differentiates.
TYPED_TEST(ConstantItemsTest, AMeasurementModelUpdatesAsTheWholeFunction)
{
    auto const prior = surveyed();
    Eigen::Vector3d const z{0.9, -0.4, 1.3};
    int constantCalls = 0;
    int wholeCalls = 0;
    auto const constant = measurementModel(
        [&]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            static_assert(std::is_same_v<std::remove_cvref_t<decltype(inSpace)>, Composite<Place>>);
            ++constantCalls;
            return reading<T>(block<Place>(inSpace, x));
        },
        reads(path<Place>),
        affine(on<Lean>(leanColumns()), offset(on<Seen>(seenOffset), on<Level>(levelOffset))),
        outputSpace(Reading{}),
        additiveNoise(readingNoise())
    );
    auto const whole = measurementModel(
        [&]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            ++wholeCalls;
            Eigen::Vector<T, 3> y =
                reading<T>(block<Place>(inSpace, x)) + leanColumns().cast<T>() * block<Lean>(inSpace, x);
            y.template head<2>() += seenOffset.cast<T>();
            y.template tail<1>() += levelOffset.cast<T>();
            return y;
        },
        reads(path<Place>, path<Lean>),
        affine(path<Lean>),
        outputSpace(Reading{}),
        additiveNoise(readingNoise())
    );
    auto const expectSame = [&](auto const & a, auto const & b) {
        auto const x = update(prior, observe(TypeParam{}, a, z));
        auto const y = update(prior, observe(TypeParam{}, b, z));
        ASSERT_TRUE(x && y);
        auto const & p = x->branches.front().posterior;
        auto const & q = y->branches.front().posterior;
        EXPECT_LT((p.mean() - q.mean()).norm(), 1e-10);
        EXPECT_LT((p.covarianceLower() - q.covarianceLower()).norm(), 1e-10);
        EXPECT_GT((p.mean() - prior.mean()).norm(), 1e-3);
    };
    expectSame(constant, whole);
    EXPECT_EQ(constantCalls, wholeCalls);
    EXPECT_GT(constantCalls, 0);

    // The function returns its Jacobian over the place; the model adds H in the lean's columns.
    auto const returning = measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x, auto & output) {
            Emrys::value(output) = reading<T>(block<Place>(inSpace, x));
            if (Emrys::wantsJacobians(output))
            {
                Emrys::jacobian(output) = readingJacobian<double>(block<Place>(inSpace, x));
            }
        },
        Emrys::writesJacobians(),
        reads(path<Place>),
        affine(on<Lean>(leanColumns()), offset(on<Seen>(seenOffset), on<Level>(levelOffset))),
        outputSpace(Reading{}),
        additiveNoise(readingNoise())
    );
    expectSame(returning, whole);
}

// offset(c) of the whole output gives the same model as the offset by block.
TEST(ConstantItems, AWholeOffsetIsTheOffsetByBlock)
{
    auto const f = []<typename T>(auto const & inSpace, auto const &, auto const & x) {
        return reading<T>(block<Place>(inSpace, x));
    };
    Eigen::Vector3d const c{seenOffset(0), seenOffset(1), levelOffset(0)};
    auto const byBlock = measurementModel(
        f,
        reads(path<Place>),
        affine(on<Lean>(leanColumns()), offset(on<Seen>(seenOffset), on<Level>(levelOffset))),
        outputSpace(Reading{}),
        additiveNoise(readingNoise())
    );
    auto const whole = measurementModel(
        f,
        reads(path<Place>),
        affine(offset(c), on<Lean>(leanColumns())),
        outputSpace(Reading{}),
        additiveNoise(readingNoise())
    );
    auto const z = Eigen::Vector3d{0.9, -0.4, 1.3};
    auto const x = update(surveyed(), observe(methods::unscented(), byBlock, z));
    auto const y = update(surveyed(), observe(methods::unscented(), whole, z));
    ASSERT_TRUE(x && y);
    EXPECT_LT((x->branches.front().posterior.mean() - y->branches.front().posterior.mean()).norm(), 1e-14);
}

// A process model with on<Drift>(H) in affine() holds one step, so it propagates over fixedStep(), and
// does as the model whose function adds H drift itself, under Linearized and Unscented, with the function called
// as often.
TYPED_TEST(ConstantItemsTest, AProcessModelPropagatesAsTheWholeFunctionOverItsStep)
{
    constexpr double dt = 0.5;
    Eigen::Matrix2d const driftColumns{{dt, 0.1}, {0.0, dt}};
    int constantCalls = 0;
    int wholeCalls = 0;
    auto const constant = Emrys::blockwise(
        processModel(
            [&]<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double) {
                ++constantCalls;
                auto y = zeros<T>(outSpace);
                auto const place = block<Place>(inSpace, x);
                block<Place>(outSpace, y) = place + T(0.05) * place.cwiseProduct(place);
                return y;
            },
            reads(path<Place>),
            writes(path<Place>),
            affine(on<Drift>(driftColumns)),
            Emrys::continuousNoise(on<Place>(0.2))
        ),
        Constant<Lean>{},
        Constant<Drift>{}
    );
    auto const whole = Emrys::blockwise(
        processModel(
            [&]<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double) {
                ++wholeCalls;
                auto y = zeros<T>(outSpace);
                auto const place = block<Place>(inSpace, x);
                block<Place>(outSpace, y) =
                    place + T(0.05) * place.cwiseProduct(place) + driftColumns.cast<T>() * block<Drift>(inSpace, x);
                return y;
            },
            reads(path<Place>, path<Drift>),
            writes(path<Place>),
            affine(path<Drift>),
            Emrys::continuousNoise(on<Place>(0.2))
        ),
        Constant<Lean>{},
        Constant<Drift>{}
    );
    static_assert(Emrys::internal::holdsOneStep<std::remove_cvref_t<decltype(constant)>>);
    static_assert(!Emrys::internal::holdsOneStep<std::remove_cvref_t<decltype(whole)>>);
    auto const prior = surveyed();
    auto const p = Emrys::propagate(prior, Emrys::fixedStep(constant, dt, TypeParam{}));
    auto const q = Emrys::propagate(prior, Emrys::fixedStep(whole, dt, TypeParam{}));
    EXPECT_LT((p.mean() - q.mean()).norm(), 1e-10);
    EXPECT_LT((p.covarianceLower() - q.covarianceLower()).norm(), 1e-10);
    EXPECT_EQ(constantCalls, wholeCalls);
    EXPECT_GT((p.mean() - prior.mean()).norm(), 1e-3);
}

// transform() with on<Lean>(H) and offset(c) in affine() gives the output's moments as the function
// written whole, under Linearized and Unscented, with the lean an input of the call.
TYPED_TEST(ConstantItemsTest, TransformGivesTheMomentsOfTheWholeFunction)
{
    auto const place = GaussianParams<Place>{Eigen::Vector2d{0.8, -0.3}, Eigen::Matrix2d{{0.2, 0.03}, {0.03, 0.1}}};
    auto const lean = GaussianParams<Lean>{Eigen::Vector2d{0.4, 0.6}, Eigen::Matrix2d{{0.3, -0.05}, {-0.05, 0.2}}};
    Eigen::Vector3d const c{seenOffset(0), seenOffset(1), levelOffset(0)};
    auto const constant = Emrys::transform(
        TypeParam{},
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return reading<T>(block<Place>(inSpace, x));
        },
        reads(path<Place>),
        affine(on<Lean>(leanColumns()), offset(c)),
        outputSpace(Reading{}),
        place,
        lean
    );
    auto const whole = Emrys::transform(
        TypeParam{},
        [c]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Vector<T, 3>{
                reading<T>(block<Place>(inSpace, x)) + leanColumns().cast<T>() * block<Lean>(inSpace, x) + c.cast<T>()
            };
        },
        reads(path<Place>, path<Lean>),
        affine(path<Lean>),
        outputSpace(Reading{}),
        place,
        lean
    );
    EXPECT_LT((constant.mean() - whole.mean()).norm(), 1e-10);
    EXPECT_LT((constant.covarianceLower() - whole.covarianceLower()).norm(), 1e-10);
}

namespace
{

// The place's columns of a reading without a function.
Eigen::Matrix<double, 3, 2>
placeColumns()
{
    return Eigen::Matrix<double, 3, 2>{{1.0, 0.2}, {-0.4, 0.8}, {0.3, 0.3}};
}

}  // namespace

// A measurement model without a function, affine() of on<Place>(Hp), on<Lean>(Hl), and offset(c),
// updates as the function that returns Hp place + Hl lean + c with its Jacobian, under Linearized and Unscented,
// and observe() without a method takes its exact update.
TYPED_TEST(ConstantItemsTest, AModelWithoutAFunctionIsItsAffineMap)
{
    auto const prior = surveyed();
    Eigen::Vector3d const z{0.9, -0.4, 1.3};
    auto const map = measurementModel(
        affine(
            on<Place>(placeColumns()),
            on<Lean>(leanColumns()),
            offset(on<Seen>(seenOffset), on<Level>(levelOffset))
        ),
        outputSpace(Reading{}),
        additiveNoise(readingNoise())
    );
    auto const function = measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x, auto & output) {
            Eigen::Vector<T, 3> y =
                placeColumns().cast<T>() * block<Place>(inSpace, x) + leanColumns().cast<T>() * block<Lean>(inSpace, x);
            y.template head<2>() += seenOffset.cast<T>();
            y.template tail<1>() += levelOffset.cast<T>();
            Eigen::Matrix<double, 3, 4> jacobian;
            jacobian << placeColumns(), leanColumns();
            Emrys::value(output) = y;
            if (Emrys::wantsJacobians(output))
            {
                Emrys::jacobian(output) = jacobian;
            }
        },
        Emrys::writesJacobians(),
        reads(path<Place>, path<Lean>),
        outputSpace(Reading{}),
        additiveNoise(readingNoise())
    );
    auto const x = update(prior, observe(TypeParam{}, map, z));
    auto const y = update(prior, observe(methods::linearized(), function, z));
    auto const w = update(prior, observe(map, z));
    ASSERT_TRUE(x && y && w);
    EXPECT_LT((x->branches.front().posterior.mean() - y->branches.front().posterior.mean()).norm(), 1e-10);
    EXPECT_LT(
        (x->branches.front().posterior.covarianceLower() - y->branches.front().posterior.covarianceLower()).norm(),
        1e-10
    );
    EXPECT_LT((w->branches.front().posterior.mean() - y->branches.front().posterior.mean()).norm(), 1e-12);
}

// A process model without a function, affine() of on<Place>(I) and on<Drift>(dt I) writing the
// place, holds one step; over fixedStep() it caches its transition, and propagates F P F' + Q.
TEST(ConstantItems, AProcessModelWithoutAFunctionCachesItsTransition)
{
    constexpr double dt = 0.5;
    Eigen::Matrix2d const i2 = Eigen::Matrix2d::Identity();
    auto const model = Emrys::blockwise(
        processModel(
            affine(on<Place>(i2), on<Drift>(Eigen::Matrix2d{dt * i2})),
            writes(path<Place>),
            Emrys::continuousNoise(on<Place>(0.2))
        ),
        Constant<Lean>{},
        Constant<Drift>{}
    );
    static_assert(Emrys::internal::holdsOneStep<std::remove_cvref_t<decltype(model)>>);
    auto const fixed = Emrys::FixedStepModel{model, Surveyed{}, dt, Emrys::stepCaches<Emrys::StepCaches::Transition>};
    static_assert(decltype(fixed)::CachesTransition);
    Eigen::Matrix<double, 6, 6> f = Eigen::Matrix<double, 6, 6>::Identity();
    f.block<2, 2>(0, 4) = dt * i2;
    EXPECT_LT((fixed.transition() - f).norm(), 1e-15);
    auto const prior = surveyed();
    auto const propagated = Emrys::propagate(prior, fixed);
    Eigen::Matrix<double, 6, 6> q = Eigen::Matrix<double, 6, 6>::Zero();
    q.block<2, 2>(0, 0) = 0.2 * dt * i2;
    Eigen::Matrix<double, 6, 6> const p = prior.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::Matrix<double, 6, 6> const cov = propagated.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((propagated.mean() - f * prior.mean()).norm(), 1e-12);
    EXPECT_LT((cov - (f * p * f.transpose() + q)).norm(), 1e-12);
}

// affine() of one matrix is the whole state's map without a function, as the matrix forms are:
// processModel(affine(F), additiveNoise(Q)) over its step, and measurementModel(affine(H), noise).
TEST(ConstantItems, AMatrixIsTheWholeStatesMap)
{
    Eigen::Matrix<double, 6, 6> f = Eigen::Matrix<double, 6, 6>::Identity();
    f.block<2, 2>(0, 4) = 0.5 * Eigen::Matrix2d::Identity();
    Eigen::Matrix<double, 6, 6> const q = 0.01 * Eigen::Matrix<double, 6, 6>::Identity();
    Eigen::Matrix<double, 3, 6> h = Eigen::Matrix<double, 3, 6>::Zero();
    h.leftCols<2>() = placeColumns();
    h.middleCols<2>(2) = leanColumns();
    auto const prior = surveyed();
    auto const noise = GaussianParams<Linear<6>>{Eigen::Matrix<double, 6, 1>::Zero(), q};
    auto const p = Emrys::propagate(prior, Emrys::fixedStep(processModel(affine(f), additiveNoise(noise)), 0.5));
    auto const r = Emrys::propagate(prior, Emrys::fixedStep(processModel(affine(f), additiveNoise(noise)), 0.5));
    EXPECT_LT((p.mean() - r.mean()).norm(), 1e-14);
    EXPECT_LT((p.covarianceLower() - r.covarianceLower()).norm(), 1e-14);
    auto const fixNoise =
        GaussianParams<Linear<3>>{Eigen::Vector3d::Zero(), Eigen::Matrix3d{0.05 * Eigen::Matrix3d::Identity()}};
    auto const z = Eigen::Vector3d{0.9, -0.4, 1.3};
    auto const x = update(prior, observe(measurementModel(affine(h), additiveNoise(fixNoise)), z));
    auto const y = update(prior, observe(measurementModel(affine(h), additiveNoise(fixNoise)), z));
    ASSERT_TRUE(x && y);
    EXPECT_LT((x->branches.front().posterior.mean() - y->branches.front().posterior.mean()).norm(), 1e-14);
}

// transform() of affine() alone gives the affine map's moments, Hp mu + c and Hp P Hp', under Linearized and Unscented.
TYPED_TEST(ConstantItemsTest, TransformOfAMapWithoutAFunction)
{
    auto const place = GaussianParams<Place>{Eigen::Vector2d{0.8, -0.3}, Eigen::Matrix2d{{0.2, 0.03}, {0.03, 0.1}}};
    Eigen::Vector3d const c{seenOffset(0), seenOffset(1), levelOffset(0)};
    auto const y =
        Emrys::transform(TypeParam{}, affine(on<Place>(placeColumns()), offset(c)), outputSpace(Reading{}), place);
    Eigen::Matrix2d const p = place.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::Matrix3d const cov = y.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((y.mean() - (placeColumns() * place.mean() + c)).norm(), 1e-12);
    EXPECT_LT((cov - placeColumns() * p * placeColumns().transpose()).norm(), 1e-12);
}
