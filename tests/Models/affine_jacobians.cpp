// The Jacobians a method asks a function marked writesJacobians() for ([affine-coordinates],
// [returned-jacobians]): a function is asked for those the method reads, an update given a block for the blocks
// conditioned on, transform() for those it reads, a shared Jacobian once per call, a constant item beside a function
// is read in closed form, and a composition asks its parts for the factored blocks.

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
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::Constant;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::on;
using Emrys::outputSpace;
using Emrys::path;
using Emrys::processModel;
using Emrys::reads;
using Emrys::ScalarOf;
using Emrys::update;
using Emrys::writes;

namespace methods = Emrys::methods;

namespace
{

struct Scale : Linear<1>
{};

struct Value : Linear<1>
{};

struct Product : Linear<1>
{};

using Bilinear = Composite<Scale, Value, Product>;

[[nodiscard]] GaussianParams<Bilinear>
bilinearPrior()
{
    Eigen::Vector3d const mean{2.0, -1.0, 0.0};
    Eigen::Vector3d const variances{0.5, 0.3, 1.0};
    return {Bilinear{}, mean, Eigen::Matrix3d{variances.asDiagonal()}};
}

// The moments of s v for independent Gaussian s and v (Isserlis): mean mu_s mu_v, variance
// mu_s^2 s_v + mu_v^2 s_s + s_s s_v, and covariance mu_v s_s with s and mu_s s_v with v.
void
expectIsserlis(GaussianParams<Bilinear> const & propagated, double tolerance)
{
    double const ms = 2.0, mv = -1.0, ss = 0.5, sv = 0.3;
    Eigen::Matrix3d const cov = propagated.covarianceLower();
    EXPECT_NEAR(propagated.mean()(2), ms * mv, tolerance);
    EXPECT_NEAR(cov(2, 2), ms * ms * sv + mv * mv * ss + ss * sv, tolerance);
    EXPECT_NEAR(cov(2, 0), mv * ss, tolerance);
    EXPECT_NEAR(cov(2, 1), ms * sv, tolerance);
}

}  // namespace

namespace
{

// What a measurement of s v, marked writesJacobians(), was asked for: calls, and calls that wanted the
// Jacobian of the scale and of the value.
struct Asked
{
    int calls = 0;
    int scale = 0;
    int value = 0;
};

// An input that a constant item on<Tilt>(h) adds h t to a measurement of s v for.
struct Tilt : Linear<1>
{};

template <typename... NamedArguments>
auto
productMeasurement(Asked & asked, NamedArguments const &... namedArguments)
{
    return measurementModel(
        [&asked](auto const & inSpace, auto const &, auto const & x, auto & y) {
            ++asked.calls;
            double const s = block<Scale>(inSpace, x)(0);
            double const v = block<Value>(inSpace, x)(0);
            Emrys::value(y) = Eigen::Matrix<double, 1, 1>{s * v};
            if (Emrys::wantsJacobian<Scale>(y))
            {
                ++asked.scale;
                Emrys::jacobian<Scale>(y) = Eigen::Matrix<double, 1, 1>{v};
            }
            if (Emrys::wantsJacobian<Value>(y))
            {
                ++asked.value;
                Emrys::jacobian<Value>(y) = Eigen::Matrix<double, 1, 1>{s};
            }
        },
        Emrys::writesJacobians(),
        reads(path<Scale>, path<Value>),
        outputSpace(Linear<1>{}),
        additiveNoise(GaussianParams<Linear<1>>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.1}}),
        namedArguments...
    );
}

}  // namespace

// A function marked writesJacobians() is asked for the Jacobians the method reads alone
// ([returned-jacobians]): a factored sigma-point transform the affine block's at each point, an
// unfactored one none, and Linearized every block's; the updates agree with the same model unmarked.
TEST(AffineCoordinates, AFunctionIsAskedForTheJacobiansTheMethodReads)
{
    using Pair = Composite<Scale, Value>;
    auto const prior =
        GaussianParams<Pair>{Pair{}, Eigen::Vector2d{2.0, 0.5}, Eigen::Matrix2d{{0.3, 0.05}, {0.05, 0.2}}};
    Eigen::Matrix<double, 1, 1> const z{1.4};

    Asked factored;
    auto const x = update(prior, observe(methods::unscented(), productMeasurement(factored, affine(path<Value>)), z));
    ASSERT_TRUE(x);
    EXPECT_GT(factored.calls, 0);
    EXPECT_EQ(factored.value, factored.calls);
    EXPECT_EQ(factored.scale, 0);

    Asked unfactored;
    auto const y = update(prior, observe(methods::unscented(), productMeasurement(unfactored), z));
    ASSERT_TRUE(y);
    EXPECT_GT(unfactored.calls, 0);
    EXPECT_EQ(unfactored.value, 0);
    EXPECT_EQ(unfactored.scale, 0);

    Asked linearized;
    auto const w = update(prior, observe(methods::linearized(), productMeasurement(linearized), z));
    ASSERT_TRUE(w);
    EXPECT_EQ(linearized.calls, 1);
    EXPECT_EQ(linearized.scale, 1);
    EXPECT_EQ(linearized.value, 1);

    // The factored update is the exact one for a model affine in the value given the scale, and agrees
    // with the same function unmarked, differentiated in the value.
    auto const unmarked = measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & state) {
            return Eigen::Matrix<T, 1, 1>{block<Scale>(inSpace, state)(0) * block<Value>(inSpace, state)(0)};
        },
        reads(path<Scale>, path<Value>),
        affine(path<Value>),
        outputSpace(Linear<1>{}),
        additiveNoise(GaussianParams<Linear<1>>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.1}})
    );
    auto const u = update(prior, observe(methods::unscented(), unmarked, z));
    ASSERT_TRUE(u);
    EXPECT_LT((x->branches.front().posterior.mean() - u->branches.front().posterior.mean()).norm(), 1e-12);
    EXPECT_LT(
        (x->branches.front().posterior.covarianceLower() - u->branches.front().posterior.covarianceLower()).norm(),
        1e-12
    );
}

// An update given a block asks a function marked writesJacobians() under Linearized for the blocks
// conditioned on alone, and for the given block's too where it is given as a Gaussian; a sigma-point method
// asks for none. Each update agrees with the same function unmarked.
TEST(AffineCoordinates, AnUpdateGivenABlockAsksForTheBlocksConditionedOn)
{
    using Pair = Composite<Scale, Value>;
    using Rest = Emrys::ParticleGaussianParams<Pair, Scale>::RestSpace;
    auto const prior = GaussianParams<Rest>{Rest{}, Eigen::Matrix<double, 1, 1>{0.5}, Eigen::Matrix<double, 1, 1>{0.2}};
    Eigen::Matrix<double, 1, 1> const z{1.4};
    Eigen::Matrix<double, 1, 1> const known{2.0};
    auto const scale = GaussianParams<Scale>{known, Eigen::Matrix<double, 1, 1>{0.3}};
    auto const unmarked = measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & state) {
            return Eigen::Matrix<T, 1, 1>{block<Scale>(inSpace, state)(0) * block<Value>(inSpace, state)(0)};
        },
        reads(path<Scale>, path<Value>),
        outputSpace(Linear<1>{}),
        additiveNoise(GaussianParams<Linear<1>>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.1}})
    );
    auto const expectSame = [](auto const & a, auto const & b) {
        ASSERT_TRUE(a && b);
        EXPECT_LT((a->branches.front().posterior.mean() - b->branches.front().posterior.mean()).norm(), 1e-12);
        EXPECT_LT(
            (a->branches.front().posterior.covarianceLower() - b->branches.front().posterior.covarianceLower()).norm(),
            1e-12
        );
    };

    Asked point;
    auto const atPoint = Emrys::given<Scale>(Pair{}, known);
    auto const x = update(prior, observe(methods::linearized(), productMeasurement(point), z), atPoint);
    EXPECT_GT(point.calls, 0);
    EXPECT_EQ(point.value, point.calls);
    EXPECT_EQ(point.scale, 0);
    expectSame(x, update(prior, observe(methods::linearized(), unmarked, z), atPoint));

    Asked spread;
    auto const overGaussian = Emrys::given<Scale>(Pair{}, scale);
    auto const y = update(prior, observe(methods::linearized(), productMeasurement(spread), z), overGaussian);
    EXPECT_GT(spread.calls, 0);
    EXPECT_EQ(spread.value, spread.calls);
    EXPECT_EQ(spread.scale, spread.calls);
    expectSame(y, update(prior, observe(methods::linearized(), unmarked, z), overGaussian));

    Asked sigma;
    auto const w = update(prior, observe(methods::unscented(), productMeasurement(sigma), z), atPoint);
    EXPECT_GT(sigma.calls, 0);
    EXPECT_EQ(sigma.value, 0);
    EXPECT_EQ(sigma.scale, 0);
    expectSame(w, update(prior, observe(methods::unscented(), unmarked, z), atPoint));
}

// transform() asks a function marked writesJacobians() for the Jacobians the method reads alone, as an
// update does: a factored sigma-point transform the affine block's at each point, an unfactored one none;
// the factored one agrees with the same model unmarked.
TEST(AffineCoordinates, TransformAsksForTheJacobiansTheMethodReads)
{
    auto const scale = GaussianParams<Scale>{Eigen::Matrix<double, 1, 1>{2.0}, Eigen::Matrix<double, 1, 1>{0.3}};
    auto const value = GaussianParams<Value>{Eigen::Matrix<double, 1, 1>{0.5}, Eigen::Matrix<double, 1, 1>{0.2}};

    Asked factored;
    auto const x =
        Emrys::transform(methods::unscented(), productMeasurement(factored, affine(path<Value>)), scale, value);
    EXPECT_GT(factored.calls, 0);
    EXPECT_EQ(factored.value, factored.calls);
    EXPECT_EQ(factored.scale, 0);

    Asked unfactored;
    [[maybe_unused]] auto const y =
        Emrys::transform(methods::unscented(), productMeasurement(unfactored), scale, value);
    EXPECT_GT(unfactored.calls, 0);
    EXPECT_EQ(unfactored.value, 0);
    EXPECT_EQ(unfactored.scale, 0);

    auto const unmarked = measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & state) {
            return Eigen::Matrix<T, 1, 1>{block<Scale>(inSpace, state)(0) * block<Value>(inSpace, state)(0)};
        },
        reads(path<Scale>, path<Value>),
        affine(path<Value>),
        outputSpace(Linear<1>{}),
        additiveNoise(GaussianParams<Linear<1>>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.1}})
    );
    auto const u = Emrys::transform(methods::unscented(), unmarked, scale, value);
    EXPECT_LT((x.mean() - u.mean()).norm(), 1e-12);
    EXPECT_LT((x.covarianceLower() - u.covarianceLower()).norm(), 1e-12);
}

// A block whose Jacobian is the same at every point of a call, shared(path<Name>) in affine(), is asked
// for at the first point of a factored transform alone ([affine-coordinates]): s + v^3 is affine in the
// scale with coefficient one, and the update agrees with the model that asks for it at every point.
TEST(AffineCoordinates, ASharedJacobianIsAskedForOncePerCall)
{
    using Pair = Composite<Scale, Value>;
    auto const prior =
        GaussianParams<Pair>{Pair{}, Eigen::Vector2d{2.0, 0.5}, Eigen::Matrix2d{{0.3, 0.05}, {0.05, 0.2}}};
    Eigen::Matrix<double, 1, 1> const z{1.4};
    auto const model = [](Asked & asked, auto const & affine) {
        return measurementModel(
            [&asked](auto const & inSpace, auto const &, auto const & x, auto & y) {
                ++asked.calls;
                double const s = block<Scale>(inSpace, x)(0);
                double const v = block<Value>(inSpace, x)(0);
                Emrys::value(y) = Eigen::Matrix<double, 1, 1>{s + v * v * v};
                if (Emrys::wantsJacobian<Scale>(y))
                {
                    ++asked.scale;
                    Emrys::jacobian<Scale>(y) = Eigen::Matrix<double, 1, 1>{1.0};
                }
                if (Emrys::wantsJacobian<Value>(y))
                {
                    ++asked.value;
                    Emrys::jacobian<Value>(y) = Eigen::Matrix<double, 1, 1>{3.0 * v * v};
                }
            },
            Emrys::writesJacobians(),
            reads(path<Scale>, path<Value>),
            affine,
            outputSpace(Linear<1>{}),
            additiveNoise(
                GaussianParams<Linear<1>>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.1}}
            )
        );
    };

    Asked shared;
    auto const x = update(prior, observe(methods::unscented(), model(shared, affine(Emrys::shared(path<Scale>))), z));
    ASSERT_TRUE(x);
    EXPECT_GT(shared.calls, 1);
    EXPECT_EQ(shared.scale, 1);
    EXPECT_EQ(shared.value, 0);

    Asked each;
    auto const y = update(prior, observe(methods::unscented(), model(each, affine(path<Scale>)), z));
    ASSERT_TRUE(y);
    EXPECT_EQ(each.scale, each.calls);
    EXPECT_EQ(each.calls, shared.calls);
    EXPECT_LT((x->branches.front().posterior.mean() - y->branches.front().posterior.mean()).norm(), 1e-12);
    EXPECT_LT(
        (x->branches.front().posterior.covarianceLower() - y->branches.front().posterior.covarianceLower()).norm(),
        1e-12
    );

    // transform() asks for it at the first point alone too.
    auto const scale = GaussianParams<Scale>{Eigen::Matrix<double, 1, 1>{2.0}, Eigen::Matrix<double, 1, 1>{0.3}};
    auto const value = GaussianParams<Value>{Eigen::Matrix<double, 1, 1>{0.5}, Eigen::Matrix<double, 1, 1>{0.2}};
    Asked sharedTransform;
    auto const p = Emrys::transform(
        methods::unscented(),
        model(sharedTransform, affine(Emrys::shared(path<Scale>))),
        scale,
        value
    );
    EXPECT_GT(sharedTransform.calls, 1);
    EXPECT_EQ(sharedTransform.scale, 1);
    EXPECT_EQ(sharedTransform.value, 0);
    Asked eachTransform;
    auto const q = Emrys::transform(methods::unscented(), model(eachTransform, affine(path<Scale>)), scale, value);
    EXPECT_EQ(eachTransform.scale, eachTransform.calls);
    EXPECT_EQ(eachTransform.calls, sharedTransform.calls);
    EXPECT_LT((p.mean() - q.mean()).norm(), 1e-12);
    EXPECT_LT((p.covarianceLower() - q.covarianceLower()).norm(), 1e-12);
}

// A constant item beside a function is read in closed form ([affine-coordinates]): its columns are the
// same at every point, so the factored transform reads them at the first point alone, and the function
// given, marked writesJacobians(), is asked for its own factored block alone, never for the scale's. The
// moments are those of the same model written as one function, differentiated in the tilt at each point.
TEST(AffineCoordinates, AConstantItemBesideAFunctionIsReadInClosedForm)
{
    auto const scale = GaussianParams<Scale>{Eigen::Matrix<double, 1, 1>{2.0}, Eigen::Matrix<double, 1, 1>{0.3}};
    auto const value = GaussianParams<Value>{Eigen::Matrix<double, 1, 1>{0.5}, Eigen::Matrix<double, 1, 1>{0.2}};
    auto const tilt = GaussianParams<Tilt>{Eigen::Matrix<double, 1, 1>{0.3}, Eigen::Matrix<double, 1, 1>{0.4}};
    Eigen::Matrix<double, 1, 1> const h{1.5};

    Asked asked;
    auto const constant = Emrys::transform(
        methods::unscented(),
        productMeasurement(asked, affine(path<Value>, on<Tilt>(h))),
        scale,
        value,
        tilt
    );
    EXPECT_GT(asked.calls, 0);
    EXPECT_EQ(asked.value, asked.calls);
    EXPECT_EQ(asked.scale, 0);

    auto const whole = Emrys::transform(
        methods::unscented(),
        measurementModel(
            [h]<typename T>(auto const & inSpace, auto const &, auto const & x) {
                return Eigen::Matrix<T, 1, 1>{
                    block<Scale>(inSpace, x)(0) * block<Value>(inSpace, x)(0) + h(0) * block<Tilt>(inSpace, x)(0)
                };
            },
            reads(path<Scale>, path<Value>, path<Tilt>),
            affine(path<Value>, path<Tilt>),
            outputSpace(Linear<1>{}),
            additiveNoise(
                GaussianParams<Linear<1>>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.1}}
            )
        ),
        scale,
        value,
        tilt
    );
    EXPECT_LT((constant.mean() - whole.mean()).norm(), 1e-12);
    EXPECT_LT((constant.covarianceLower() - whole.covarianceLower()).norm(), 1e-12);
}

// A blockwise model at a point asks a part marked writesJacobians() for the blocks the factored transform
// reads alone, as a batch does: the product's part is asked for the value's Jacobian at each point and
// never for the scale's, and the propagation keeps Isserlis' moments.
TEST(AffineCoordinates, ACompositionAsksItsPartsForTheFactoredBlocks)
{
    Asked asked;
    auto const model = blockwise(
        processModel(
            [&asked](auto const & inSpace, auto const &, auto const & x, double, auto & y) {
                ++asked.calls;
                double const s = block<Scale>(inSpace, x)(0);
                double const v = block<Value>(inSpace, x)(0);
                Emrys::value(y) = Eigen::Matrix<double, 1, 1>{s * v};
                if (Emrys::wantsJacobian<Scale>(y))
                {
                    ++asked.scale;
                    Emrys::jacobian<Scale>(y) = Eigen::Matrix<double, 1, 1>{v};
                }
                if (Emrys::wantsJacobian<Value>(y))
                {
                    ++asked.value;
                    Emrys::jacobian<Value>(y) = Eigen::Matrix<double, 1, 1>{s};
                }
            },
            Emrys::writesJacobians(),
            reads(path<Scale>, path<Value>),
            writes(path<Product>),
            affine(path<Value>)
        ),
        Constant<Scale>{},
        Constant<Value>{}
    );
    expectIsserlis(Emrys::propagate(methods::unscented(), bilinearPrior(), model, 1.0), 1e-12);
    EXPECT_GT(asked.calls, 0);
    EXPECT_GT(asked.value, 0);
    EXPECT_EQ(asked.scale, 0);
}
