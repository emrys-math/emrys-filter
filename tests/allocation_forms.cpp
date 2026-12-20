// Allocation control [allocation] for the square-root, information, and U-D forms of the Gaussian (decisions.md
// [gaussian-forms]): on a bounded space the accessors, the conversions between forms, the density, multiply(), the
// marginals and conditionals, and moving the reference, on a unit quaternion too, allocate nothing. The filters are
// in allocation_form_filters.cpp, allocation_info_filters.cpp, and allocation_form_blocks.cpp. Part of the allocation
// test target, built with EIGEN_RUNTIME_NO_MALLOC; allocation.cpp replaces the global operator new.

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
#include "allocation_forms_problem.h"

using namespace EmrysTest::Allocation;
using Emrys::InfoGaussianParams;
using Emrys::SqrtInfoGaussianParams;
using namespace EmrysTest::AllocationForms;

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
