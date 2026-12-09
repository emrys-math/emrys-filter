// Function forms and whole-state models (roadmap steps 17zb and 17zc; decisions.md [model-policies],
// [function-scalars], [whole-state-models], [sensors]), in Models/Methods.h (internal::callForm()),
// Models/ProcessModel.h, Models/MeasurementModel.h, and Models/Batched.h: a model's function written as h(x),
// h(inSpace, x), or h(inSpace, outSpace, x), and a process model's with dt after, with or without its scalar as a
// template parameter, propagates and updates bitwise alike, per point and batched; a model without reads() and writes()
// reads and writes the whole state, with its noise over it, and a constant-velocity filter on Linear<4> written so
// equals the tagged one on Composite<Position, Velocity>; a whole-state measurement's output space is its noise's; and
// the matrix process model processModel(F, noise) is the textbook Kalman filter's propagation. Expected values come
// from the tagged models, which the other tests check, and from the textbook equations written out in plain Eigen.

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include <type_traits>

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;

namespace jacobians = Emrys::jacobians;
namespace methods = Emrys::methods;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Fix : Linear<2>
{};

using Tagged = Composite<Position, Velocity>;
using PlainState = Linear<4>;

constexpr double timeStep = 0.5;
constexpr double density = 0.3;  // the velocity's white-noise spectral density

Eigen::Matrix4d
transitionMatrix()
{
    Eigen::Matrix4d f = Eigen::Matrix4d::Identity();
    f.topRightCorner<2, 2>() = timeStep * Eigen::Matrix2d::Identity();
    return f;
}

// Q_c over the whole state: the velocity's density, and none on the position.
Eigen::Matrix4d
spectralDensity()
{
    Eigen::Matrix4d qc = Eigen::Matrix4d::Zero();
    qc.bottomRightCorner<2, 2>() = density * Eigen::Matrix2d::Identity();
    return qc;
}

Eigen::Matrix2d
fixCovariance()
{
    return Eigen::Vector2d{0.8, 1.3}.asDiagonal();
}

Eigen::Matrix<double, 2, 4>
fixMatrix()
{
    Eigen::Matrix<double, 2, 4> h = Eigen::Matrix<double, 2, 4>::Zero();
    h.leftCols<2>().setIdentity();
    return h;
}

Eigen::Vector4d
priorMean()
{
    return {3.0, 2.0, 0.5, -0.2};
}

Eigen::Matrix4d
priorCovariance()
{
    Eigen::Matrix4d cov = Eigen::Vector4d{4.0, 3.0, 1.0, 0.5}.asDiagonal();
    cov(0, 1) = cov(1, 0) = 0.8;
    cov(0, 2) = cov(2, 0) = 0.3;
    return cov;
}

template <typename S>
GaussianParams<S>
prior()
{
    return GaussianParams<S>{S{}, priorMean(), priorCovariance()};
}

// Constant velocity on the tagged state, in the full form.
auto
taggedProcess()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Position>(outSpace, y) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, y) = Emrys::block<Velocity>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(density))
    );
}

// The same model with its one space, f(inSpace, x, dt): reads() and writes() define one space.
auto
taggedProcessInOneSpace()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(inSpace);
            Emrys::block<Position>(inSpace, y) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(inSpace, y) = Emrys::block<Velocity>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(density))
    );
}

// The same model without spaces, f(x, dt).
auto
taggedProcessWithoutSpaces()
{
    return Emrys::processModel(
        []<typename T>(auto const & x, double dt) {
            auto y = x.eval();
            y.template head<2>() += T(dt) * x.template tail<2>();
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(density))
    );
}

// A position fix on the tagged state in each form: h(inSpace, outSpace, x), h(inSpace, x), and h(x).
auto
fixNoise()
{
    return Emrys::additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), fixCovariance()});
}

auto
fixInFullForm()
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x) {
            return Emrys::block<Position>(inSpace, x).eval();
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        fixNoise()
    );
}

auto
fixInOneSpace()
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const & x) {
            return Emrys::block<Position>(inSpace, x).eval();
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        fixNoise()
    );
}

auto
fixWithoutSpaces()
{
    return Emrys::measurementModel(
        [](auto const & x) {
            return x.template head<2>().eval();
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        fixNoise()
    );
}

// Expects two Gaussians to be equal bit for bit.
template <typename A, typename B>
void
expectBitwise(A const & a, B const & b)
{
    EXPECT_EQ(a.mean(), b.mean());
    EXPECT_EQ(a.covarianceLower(), b.covarianceLower());
}

// Expects two Gaussians to agree to 1e-12, as one computation in two orders of operations does.
template <typename A, typename B>
void
expectSame(A const & a, B const & b)
{
    EXPECT_LT((a.mean() - b.mean()).norm(), 1e-12);
    EXPECT_LT((a.covarianceLower() - b.covarianceLower()).norm(), 1e-12);
}

}  // namespace

// The form a function takes is told by the count of its arguments, before any body is instantiated.
static_assert(
    Emrys::internal::functionForm<
        decltype([](auto const &, auto const &, auto const &) {
            return 0;
        }),
        int,
        int,
        Eigen::Vector2d>
    == 3
);
static_assert(
    Emrys::internal::functionForm<
        decltype([](auto const &, auto const &) {
            return 0;
        }),
        int,
        int,
        Eigen::Vector2d>
    == 2
);
static_assert(
    Emrys::internal::functionForm<
        decltype([](auto const &) {
            return 0;
        }),
        int,
        int,
        Eigen::Vector2d>
    == 1
);
static_assert(
    Emrys::internal::functionForm<
        decltype([](auto const &, double) {
            return 0;
        }),
        int,
        int,
        Eigen::Vector2d,
        double>
    == 1
);
static_assert(
    Emrys::internal::functionForm<
        decltype([] {
            return 0;
        }),
        int,
        int,
        Eigen::Vector2d>
    == 0
);

// A function may take the scalar of x as its one template parameter in each form, which the call
// supplies (decisions.md [function-scalars]); a generic function without one takes the call as it is.
static_assert(
    Emrys::internal::functionForm<
        decltype([]<typename T>(auto const &, auto const &, auto const &) {
            return T(0);
        }),
        int,
        int,
        Eigen::Vector2d>
    == 3
);
static_assert(
    Emrys::internal::functionForm<
        decltype([]<typename T>(auto const &, auto const &, double) {
            return T(0);
        }),
        int,
        int,
        Eigen::Vector2d,
        double>
    == 2
);
static_assert(
    Emrys::internal::functionForm<
        decltype([]<typename T>(auto const &) {
            return T(0);
        }),
        int,
        int,
        Eigen::Vector2d>
    == 1
);
static_assert(std::is_same_v<
              decltype(Emrys::internal::callForm(
                  []<typename T>(auto const &) {
                      return T(0);
                  },
                  0,
                  0,
                  Eigen::Vector2f{}
              )),
              float>);
static_assert(std::is_same_v<
              decltype(Emrys::internal::callForm(
                  [](auto const & x) {
                      return x(0);
                  },
                  0,
                  0,
                  Eigen::Vector2f{}
              )),
              float>);

// A process model and a measurement model written in each of the three forms propagate and update bit
// for bit alike, under a linear and a sigma-point method.
TEST(FunctionForms, ThreeFormsPropagateAndUpdateAlike)
{
    auto const x = prior<Tagged>();
    auto const z = Eigen::Vector2d{3.4, 1.7};
    auto const check = [&](auto const & method) {
        auto const full = Emrys::propagate(method, x, taggedProcess(), timeStep);
        expectBitwise(Emrys::propagate(method, x, taggedProcessInOneSpace(), timeStep), full);
        expectBitwise(Emrys::propagate(method, x, taggedProcessWithoutSpaces(), timeStep), full);
        auto const expected = Emrys::update(full, Emrys::observe(method, fixInFullForm(), z));
        ASSERT_TRUE(expected);
        auto const compare = [&](auto const & model) {
            auto const updated = Emrys::update(full, Emrys::observe(method, model, z));
            ASSERT_TRUE(updated);
            expectBitwise(updated->branches.front().posterior, expected->branches.front().posterior);
            EXPECT_EQ(updated->logLikelihood(), expected->logLikelihood());
        };
        compare(fixInOneSpace());
        compare(fixWithoutSpaces());
    };
    check(methods::linearized());
    check(methods::unscented());
}

// A batched function in each of its forms propagates and updates bit for bit alike, and as the
// per-point form does to rounding.
TEST(FunctionForms, BatchedFormsPropagateAndUpdateAlike)
{
    auto const x = prior<Tagged>();
    auto const process = [](auto f) {
        return Emrys::processModel(
            Emrys::batched(f),
            Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
            Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
            Emrys::continuousNoise(Emrys::on<Velocity>(density))
        );
    };
    auto const step = [](auto const & inSpace, auto const & state, double dt, auto & y) {
        using T = typename std::remove_cvref_t<decltype(state)>::Scalar;
        Emrys::values(y) = state;
        Emrys::block<Position>(inSpace, Emrys::values(y)) += T(dt) * Emrys::block<Velocity>(inSpace, state);
    };
    auto const full = process([step](auto const & inSpace, auto const &, auto const & state, double dt, auto & y) {
        step(inSpace, state, dt, y);
    });
    auto const oneSpace = process([step](auto const & inSpace, auto const & state, double dt, auto & y) {
        step(inSpace, state, dt, y);
    });
    auto const withoutSpaces = process([](auto const & state, double dt, auto & y) {
        using T = typename std::remove_cvref_t<decltype(state)>::Scalar;
        Emrys::values(y) = state;
        Emrys::values(y).template topRows<2>() += T(dt) * state.template bottomRows<2>();
    });
    auto const measurement = [](auto h) {
        return Emrys::measurementModel(
            Emrys::batched(h),
            Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
            Emrys::writes(Emrys::path<Fix>),
            fixNoise()
        );
    };
    auto const fullFix = measurement([](auto const & inSpace, auto const &, auto const & state, auto & y) {
        Emrys::values(y) = Emrys::block<Position>(inSpace, state);
    });
    auto const oneSpaceFix = measurement([](auto const & inSpace, auto const & state, auto & y) {
        Emrys::values(y) = Emrys::block<Position>(inSpace, state);
    });
    auto const fixWithoutSpace = measurement([](auto const & state, auto & y) {
        Emrys::values(y) = state.template topRows<2>();
    });
    auto const z = Eigen::Vector2d{3.4, 1.7};
    auto const check = [&](auto const & method) {
        auto const propagated = Emrys::propagate(method, x, full, timeStep);
        expectBitwise(Emrys::propagate(method, x, oneSpace, timeStep), propagated);
        expectBitwise(Emrys::propagate(method, x, withoutSpaces, timeStep), propagated);
        expectSame(Emrys::propagate(method, x, taggedProcess(), timeStep), propagated);
        auto const expected = Emrys::update(propagated, Emrys::observe(method, fullFix, z));
        ASSERT_TRUE(expected);
        auto const compare = [&](auto const & model) {
            auto const updated = Emrys::update(propagated, Emrys::observe(method, model, z));
            ASSERT_TRUE(updated);
            expectBitwise(updated->branches.front().posterior, expected->branches.front().posterior);
        };
        compare(oneSpaceFix);
        compare(fixWithoutSpace);
        auto const perPoint = Emrys::update(propagated, Emrys::observe(method, fixInFullForm(), z));
        ASSERT_TRUE(perPoint);
        expectSame(expected->branches.front().posterior, perPoint->branches.front().posterior);
    };
    check(methods::linearized());
    check(methods::unscented());
}

// A whole-state constant-velocity model on Linear<4>, f(x, dt) with continuousNoise() of a matrix,
// propagates as the tagged model does on Composite<Position, Velocity>, and so does the same model with
// additiveNoise() of the discretized Gaussian over its fixed step.
TEST(WholeStateModels, ConstantVelocityOnLinearMatchesTheTaggedModel)
{
    auto const step = []<typename T>(auto const & x, double dt) {
        auto y = x.eval();
        y.template head<2>() += T(dt) * x.template tail<2>();
        return y;
    };
    auto const continuous = Emrys::processModel(step, Emrys::continuousNoise(spectralDensity()));
    auto const additive = Emrys::processModel(
        step,
        Emrys::additiveNoise(
            GaussianParams<PlainState>{Eigen::Vector4d::Zero(), Eigen::Matrix4d{timeStep * spectralDensity()}}
        )
    );
    static_assert(Emrys::ProcessModel<decltype(continuous)>);
    EXPECT_TRUE(continuous.partitions(PlainState{}));
    static_assert(decltype(continuous)::staticPartition<PlainState>() == Emrys::internal::StaticPartition::holds);
    auto const check = [&](auto const & method) {
        auto const expected = Emrys::propagate(method, prior<Tagged>(), taggedProcess(), timeStep);
        auto const propagated = Emrys::propagate(method, prior<PlainState>(), continuous, timeStep);
        static_assert(std::is_same_v<decltype(propagated), GaussianParams<PlainState> const>);
        expectSame(propagated, expected);
        expectSame(Emrys::propagate(prior<PlainState>(), Emrys::fixedStep(additive, timeStep, method)), expected);
    };
    check(methods::linearized());
    check(methods::unscented());
    check(methods::cubature());
}

// A whole-state position fix on Linear<4>, by function and by matrix, updates as the tagged fix on
// the position block does; its output space is its noise's, Linear<2> here and the tag Fix for a
// noise over it, and the function's, Linear<2>, for zero-mean noise given by its covariance alone.
TEST(WholeStateModels, PositionFixOnLinearMatchesTheTaggedFix)
{
    auto const z = Eigen::Vector2d{3.4, 1.7};
    auto const tagged =
        Emrys::measurementModel(Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())), fixNoise());
    auto const byFunction = Emrys::measurementModel(
        [](auto const & x) {
            return x.template head<2>().eval();
        },
        fixNoise()
    );
    auto const byMatrix = Emrys::measurementModel(Emrys::affine(fixMatrix()), fixNoise());
    auto const zeroMean = Emrys::measurementModel(Emrys::affine(fixMatrix()), Emrys::additiveNoise(fixCovariance()));
    auto const taggedZeroMean = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(fixCovariance())
    );
    auto const intoFix = Emrys::measurementModel(
        Emrys::affine(fixMatrix()),
        Emrys::additiveNoise(GaussianParams<Fix>{Eigen::Vector2d::Zero(), fixCovariance()})
    );
    auto const check = [&](auto const & method) {
        auto const expected = Emrys::update(prior<Tagged>(), Emrys::observe(method, tagged, z));
        ASSERT_TRUE(expected);
        auto const compare = [&](auto const & model) {
            auto const updated = Emrys::update(prior<PlainState>(), Emrys::observe(method, model, z));
            ASSERT_TRUE(updated);
            expectSame(updated->branches.front().posterior, expected->branches.front().posterior);
            EXPECT_NEAR(updated->logLikelihood(), expected->logLikelihood(), 1e-12);
            EXPECT_NEAR(updated->branches.front().nis(), expected->branches.front().nis(), 1e-12);
        };
        compare(byFunction);
        compare(byMatrix);
        compare(intoFix);
        compare(zeroMean);
        auto const zeroMeanTagged = Emrys::update(prior<Tagged>(), Emrys::observe(method, taggedZeroMean, z));
        ASSERT_TRUE(zeroMeanTagged);
        expectSame(zeroMeanTagged->branches.front().posterior, expected->branches.front().posterior);
        static_assert(
            std::is_same_v<
                std::remove_cvref_t<decltype(Emrys::update(prior<PlainState>(), Emrys::observe(method, zeroMean, z))
                                                 ->branches.front())>,
                Emrys::UpdateBranch<PlainState, Linear<2>>>
        );
        auto const updated = Emrys::update(prior<PlainState>(), Emrys::observe(method, intoFix, z));
        static_assert(std::is_same_v<
                      std::remove_cvref_t<decltype(updated->branches.front())>,
                      Emrys::UpdateBranch<PlainState, Fix>>);
    };
    check(methods::linearized());
    check(methods::unscented());
}

// The matrix process model processModel(F, noise) and the matrix fix are the textbook Kalman
// filter: x = F x, P = F P F' + Q, then the update with K = P H' S^-1, written out in plain Eigen,
// under a linear and a sigma-point method over its fixed step, which its additiveNoise() holds, and
// as a KalmanFilter with no lambda written. It propagates
// as the whole-state function does, and its fixed step caches F as its transition. Its noises are
// given by their covariances alone, Q and R, and are zero-mean.
TEST(WholeStateModels, MatrixModelsAreTheTextbookKalmanFilter)
{
    Eigen::Matrix4d const f = transitionMatrix();
    Eigen::Matrix4d const q = timeStep * spectralDensity() + 0.01 * Eigen::Matrix4d::Identity();
    auto const model = Emrys::processModel(Emrys::affine(f), Emrys::additiveNoise(q));
    auto const fix = Emrys::measurementModel(Emrys::affine(fixMatrix()), Emrys::additiveNoise(fixCovariance()));
    auto const z = Eigen::Vector2d{3.4, 1.7};

    Eigen::Vector4d const propagatedMean = f * priorMean();
    Eigen::Matrix4d const propagatedCov = f * priorCovariance() * f.transpose() + q;
    Eigen::Matrix<double, 2, 4> const h = fixMatrix();
    Eigen::Matrix2d const s = h * propagatedCov * h.transpose() + fixCovariance();
    Eigen::Matrix<double, 4, 2> const gain = propagatedCov * h.transpose() * s.inverse();
    Eigen::Vector4d const mean = propagatedMean + gain * (z - h * propagatedMean);
    Eigen::Matrix4d const cov = (Eigen::Matrix4d::Identity() - gain * h) * propagatedCov;

    auto const check = [&](auto const & method) {
        auto const propagated = Emrys::propagate(prior<PlainState>(), Emrys::fixedStep(model, timeStep, method));
        EXPECT_LT((propagated.mean() - propagatedMean).norm(), 1e-12);
        EXPECT_LT(
            (propagated.covarianceLower() - propagatedCov)
                .template triangularView<Eigen::Lower>()
                .toDenseMatrix()
                .norm(),
            1e-12
        );
        auto const updated = Emrys::update(propagated, Emrys::observe(method, fix, z));
        ASSERT_TRUE(updated);
        auto const & posterior = updated->branches.front().posterior;
        EXPECT_LT((posterior.mean() - mean).norm(), 1e-12);
        EXPECT_LT(
            (posterior.covarianceLower() - cov).template triangularView<Eigen::Lower>().toDenseMatrix().norm(),
            1e-12
        );
    };
    check(methods::linearized());
    check(methods::unscented());

    auto filter = Emrys::KalmanFilter{Emrys::fixedStep(model, timeStep), prior<PlainState>()};
    EXPECT_LT((filter.model().transition() - f).norm(), 1e-15);
    filter.propagate();
    ASSERT_TRUE(filter.update(Emrys::observe(fix, z)));
    EXPECT_LT((filter.state().mean() - mean).norm(), 1e-12);
}

// A whole-state batched process model writes the whole Jacobian per column, jacobian(Y, j) under
// jacobians::perColumn(), and propagates as the matrix model does over its step, which only fixedStep() takes.
TEST(WholeStateModels, BatchedWholeStateModelWritesTheWholeJacobian)
{
    Eigen::Matrix4d const f = transitionMatrix();
    auto const noise = Emrys::continuousNoise(spectralDensity());
    auto const batched = Emrys::processModel(
        Emrys::batched(
            [f](auto const & x, double, auto & y) {
                using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
                Emrys::values(y) = f.cast<T>() * x;
                if (Emrys::wantsJacobians(y))
                {
                    for (Eigen::Index j = 0; j < x.cols(); ++j)
                    {
                        Emrys::jacobian(y, j) = f.cast<T>();
                    }
                }
            },
            jacobians::perColumn()
        ),
        noise
    );
    auto const matrix = Emrys::processModel(Emrys::affine(f), noise);
    auto const check = [&](auto const & method) {
        expectSame(
            Emrys::propagate(method, prior<PlainState>(), batched, timeStep),
            Emrys::propagate(prior<PlainState>(), Emrys::fixedStep(matrix, timeStep, method))
        );
    };
    check(methods::linearized());
    check(methods::unscented());
}
