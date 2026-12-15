// Allocation control [allocation] for the square-root, information, and U-D forms of the Gaussian (decisions.md
// [gaussian-forms]): on a bounded space the accessors, the conversions between forms, the density, multiply(), the
// marginals and conditionals, and moving the reference, on a unit quaternion too, allocate nothing, and neither do the
// steps of the square-root, information, square-root information, and U-D filters under Linearized and Unscented and
// with a fixed-step model. Part of the allocation test target, built with EIGEN_RUNTIME_NO_MALLOC; allocation.cpp
// replaces the global operator new.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>

#include <gtest/gtest.h>

#include "Spaces/unit_quaternion.h"
#include "allocation.h"

using namespace EmrysTest::Allocation;

using Emrys::FixedStepModel;
using Emrys::InfoFilter;
using Emrys::InfoGaussianParams;
using Emrys::SqrtInfoFilter;
using Emrys::SqrtInfoGaussianParams;
using Emrys::SqrtKalmanFilter;
using Emrys::UdKalmanFilter;

namespace methods = Emrys::methods;

namespace
{

// Reads a result so that nothing is optimized away, without allocating.
template <typename T>
void
use(T const & value)
{
    static double volatile sink = 0;
    sink = double(value) + sink;
}

}  // namespace

// The four accessors of every form, the conversions between them, and the densities on the
// bounded four-dimensional state allocate nothing.
TEST(Allocation, GaussianFormsAccessorsAndConversionsAllocateNothing)
{
    GaussianParams<State> const g = makeInitial();
    auto x = Vector4{0.5, -0.5, 1.5, 0.0};
    expectStepsAllocateNothing([&](int k) {
        x(0) = 0.01 * k;
        use(g.covariance().value()(0, 0) + g.precision().value()(0, 0) + g.covarianceRoot().value()(0, 0));
        use(g.precisionRoot().value()(0, 0));
        auto const root = Emrys::toSqrt(g);
        auto const info = Emrys::toInfo(g);
        auto const rootInfo = Emrys::toSqrtInfo(g);
        use(root->precision().value()(0, 0) + info->covariance().value()(0, 0) + rootInfo->covariance().value()(0, 0));
        use(root->precisionRoot().value()(0, 0) + info->covarianceRoot().value()(0, 0));
        use(rootInfo->covarianceRoot().value()(0, 0) + rootInfo->mean().value()(0));
        use(Emrys::toGaussian(*root).value().mean()(0) + Emrys::toGaussian(*info).value().mean()(0));
        use(Emrys::toSqrt(*rootInfo).value().mean()(0) + Emrys::toInfo(*root).value().reference()(0));
        use(Emrys::toSqrtInfo(*info).value().reference()(0));
        use(root->toDensity()->logDensity(x) + info->toDensity()->logDensity(x));
        use(rootInfo->toDensity()->logDensity(x) + root->toDensity()->squaredMahalanobisDistance(x));
        auto const ud = Emrys::toUd(g);
        use(ud->covariance().value()(0, 0) + ud->precision().value()(0, 0) + ud->covarianceRoot().value()(0, 0));
        use(ud->precisionRoot().value()(0, 0) + ud->toDensity()->logDensity(x));
        use(Emrys::toUd(*root).value().diagonal()(0) + Emrys::toUd(*info).value().diagonal()(0));
        use(Emrys::toUd(*rootInfo).value().diagonal()(0) + Emrys::toGaussian(*ud).value().mean()(0));
        use(Emrys::toSqrt(*ud).value().mean()(0) + Emrys::toInfo(*ud).value().reference()(0));
        use(Emrys::toSqrtInfo(*ud).value().reference()(0));
    });
}

// The factor operations on the bounded state allocate nothing: adding information, multiplying
// in both information forms, the marginals and conditionals by tag path, and moving the
// reference.
TEST(Allocation, GaussianFormsFactorOperationsAllocateNothing)
{
    GaussianParams<State> const g = makeInitial();
    auto const info = Emrys::toInfo(g);
    auto const rootInfo = Emrys::toSqrtInfo(g);
    auto const root = Emrys::toSqrt(g);
    auto const ud = Emrys::toUd(g);
    ASSERT_TRUE(info && rootInfo && root && ud);
    Matrix4 const added = 0.1 * Matrix4::Identity();
    auto const vector = Vector4{0.1, 0.2, 0.3, 0.4};
    auto const values = Eigen::Vector2d{0.3, 0.9};
    expectStepsAllocateNothing([&](int k) {
        Vector4 reference = Vector4::Constant(0.01 * k);
        InfoGaussianParams<State> moved = *info;
        moved.addInfo(added, vector);
        moved.setReference(reference);
        SqrtInfoGaussianParams<State> rootMoved = *rootInfo;
        rootMoved.setReference(reference);
        use(moved.mean().value()(0) + rootMoved.mean().value()(0));
        use(Emrys::multiply(*info, moved).mean().value()(0));
        use(Emrys::multiply(*rootInfo, rootMoved).mean().value()(0));
        use(info->marginal<Position>().value().mean().value()(0)
            + rootInfo->marginal<Velocity>().value().mean().value()(0));
        use(root->marginal<Position>().mean()(0) + root->marginal<Velocity>().root()(0, 0));
        use(ud->marginal<Position>().mean()(0) + ud->marginal<Velocity>().diagonal()(0));
        use(info->conditional<Velocity>(values).mean().value()(0));
        use(rootInfo->conditional<Position>(values).mean().value()(0));
    });
}

// The four filters over the forms propagate and update without allocating, under Linearized,
// Iterated over Linearized and over Cubature, Unscented, and the sigma-point sets, and
// with a fixed-step model under Linearized and Unscented, as the Kalman filter does.
TEST(Allocation, FormFiltersStepWithoutAllocating)
{
    auto const check = [](auto & filter, auto const & method) {
        using Model = typename std::remove_cvref_t<decltype(filter)>::ModelType;
        expectStepsAllocateNothing([&](int k) {
            auto const propagated = [&] {
                if constexpr (Emrys::isFixedStep<Model>)
                {
                    return filter.propagate();
                }
                else
                {
                    return filter.propagate(timeStep);
                }
            }();
            use(propagated.has_value());
            auto const updated = filter.update(makeFix(fixAt(k), method));
            if constexpr (requires { updated.has_value(); })
            {
                use(updated.has_value());
            }
            else
            {
                use(updated.accepted);
            }
        });
    };
    auto const checkAll = [&](auto const & model, auto const & method, auto const &... methodArgument) {
        auto root = SqrtKalmanFilter{model, Emrys::toSqrt(makeInitial()).value(), methodArgument...};
        check(root, method);
        auto info = InfoFilter{model, Emrys::toInfo(makeInitial()).value(), methodArgument...};
        check(info, method);
        auto rootInfo = SqrtInfoFilter{model, Emrys::toSqrtInfo(makeInitial()).value(), methodArgument...};
        check(rootInfo, method);
        auto ud = UdKalmanFilter{model, Emrys::toUd(makeInitial()).value(), methodArgument...};
        check(ud, method);
    };
    checkAll(makeModel(), methods::linearized(), methods::linearized());
    checkAll(
        makeModel(),
        Emrys::methods::iterated(methods::linearized(), {.tolerance = 0.0, .maxIterations = 4}),
        methods::linearized()
    );
    checkAll(makeModel(), methods::unscented(), methods::unscented());
    checkAll(makeModel(), Emrys::methods::cubature(), Emrys::methods::cubature());
    checkAll(makeModel(), Emrys::methods::sphericalSimplex<0.2>(), Emrys::methods::sphericalSimplex<0.2>());
    checkAll(makeModel(), Emrys::methods::gaussHermite<3>(), Emrys::methods::gaussHermite<3>());
    checkAll(
        makeModel(),
        Emrys::methods::iterated(Emrys::methods::cubature(), {.tolerance = 0.0, .maxIterations = 4}),
        methods::linearized()
    );
    checkAll(FixedStepModel{makeModel(), State{}, timeStep}, methods::linearized());
    checkAll(FixedStepModel{makeModel(), State{}, timeStep, methods::unscented()}, methods::unscented());
}

// The four filters over the forms step without allocating on a bounded state too, with a user's
// process model and a user's measurement that reads the bounded block, linearized and iterated over
// Cubature (issue #42): the iterated update moves the blocks read by a selection of the step.
TEST(Allocation, FormFiltersStepOverABoundedBlockWithoutAllocating)
{
    auto const check = [](auto & filter, auto const & method) {
        expectStepsAllocateNothing([&](int k) {
            use(filter.propagate(timeStep).has_value());
            auto const updated = filter.update(makeOffsetFix(fixAt(k), method));
            use(updated.has_value());
        });
    };
    auto const checkAll = [&](auto const & method) {
        auto root = SqrtKalmanFilter{makeDriftModel(), Emrys::toSqrt(makeBoundedInitial()).value()};
        check(root, method);
        auto info = InfoFilter{makeDriftModel(), Emrys::toInfo(makeBoundedInitial()).value()};
        check(info, method);
        auto rootInfo = SqrtInfoFilter{makeDriftModel(), Emrys::toSqrtInfo(makeBoundedInitial()).value()};
        check(rootInfo, method);
        auto ud = UdKalmanFilter{makeDriftModel(), Emrys::toUd(makeBoundedInitial()).value()};
        check(ud, method);
    };
    checkAll(methods::linearized());
    checkAll(Emrys::methods::iterated(Emrys::methods::cubature(), {.tolerance = 0.0, .maxIterations = 4}));
}

namespace
{

struct Attitude : EmrysTest::AutoDiffQuaternion
{};

struct ClosedFormAttitude : EmrysTest::UnitQuaternion<>
{};

template <typename Q>
GaussianParams<Emrys::Composite<Q, Position>>
makeRigid()
{
    auto mean = Eigen::Matrix<double, 6, 1>{};
    mean << EmrysTest::exponential(Eigen::Vector3d{0.3, -0.2, 0.1}), 1.0, 2.0;
    Eigen::Matrix<double, 5, 5> cov = Eigen::Matrix<double, 5, 5>::Identity();
    cov(0, 3) = cov(3, 0) = 0.3;
    return GaussianParams<Emrys::Composite<Q, Position>>{mean, cov};
}

}  // namespace

// Moving the reference on a unit quaternion, whose reset Jacobian comes from automatic
// differentiation or from the closed form, allocates nothing in either information form.
TEST(Allocation, GaussianFormsMoveTheReferenceOnAQuaternionWithoutAllocating)
{
    auto const check = [](auto const & g) {
        using Space = typename std::remove_cvref_t<decltype(g)>::SpaceType;
        auto const info = Emrys::toInfo(g);
        auto const rootInfo = Emrys::toSqrtInfo(g);
        ASSERT_TRUE(info && rootInfo);
        expectStepsAllocateNothing([&](int k) {
            Eigen::Matrix<double, 5, 1> const d = 0.002 * k * Eigen::Matrix<double, 5, 1>::Ones();
            Eigen::Matrix<double, 6, 1> const reference = plus(Space{}, g.mean(), d);
            InfoGaussianParams<Space> moved = *info;
            moved.setReference(reference);
            SqrtInfoGaussianParams<Space> rootMoved = *rootInfo;
            rootMoved.setReference(reference);
            use(moved.mean().value()(0) + rootMoved.mean().value()(0));
        });
    };
    check(makeRigid<Attitude>());
    check(makeRigid<ClosedFormAttitude>());
}
