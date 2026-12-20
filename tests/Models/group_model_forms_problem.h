#pragma once

// What the tests of noise turned in the other frame share (tests/Models/group_model_forms.cpp,
// tests/Models/group_model_info_forms.cpp, [group-models]): a pose that a twist turns, with noise given in the other
// frame than the pose's, and the check that a filter turns it as the covariance form does.

#include "Models/group_problem.h"

#include <type_traits>

namespace EmrysTest::GroupModelForms
{

using namespace EmrysTest::GroupModels;

// A pose that a twist turns, with noise given in the other frame than the pose's.
inline auto
makeWorld()
{
    return Emrys::blockwise(
        Emrys::localVelocity<WorldBody, Twist>(Emrys::continuousNoise(
            Emrys::on<WorldAttitude>(
                Emrys::localFrame(Eigen::Matrix3d{Eigen::Vector3d{0.02, 0.03, 0.01}.asDiagonal()})
            ),
            Emrys::on<Velocity>(Emrys::localFrame(Eigen::Matrix3d{Eigen::Vector3d{0.2, 0.1, 0.3}.asDiagonal()}))
        )),
        Emrys::RandomWalk<Bias>{0.001}
    );
}

inline GaussianParams<Twist>
makeTwist()
{
    Eigen::Matrix<double, 9, 1> twist;
    twist << 0.3, -0.2, 0.5, 1.0, 0.5, -0.4, 0.2, 0.1, -0.3;
    return {twist, 0.01 * Eigen::Matrix<double, 9, 9>::Identity()};
}

inline double const worldStep = 0.5;

// The Kalman filter's propagation of makeWorld() from the prior by worldStep and makeTwist(). It is defined once, in
// group_model_forms.cpp, so that the file of each other form compiles that filter's propagation alone.
GaussianParams<WorldState>
covarianceFormPropagation();

// Calls run(world, prior, dt, expectSame), where world is makeWorld(), and expectSame(filter, step...) propagates the
// filter by step... and the twist and checks that it gives covarianceFormPropagation().
template <typename Run>
void
expectAsTheCovarianceForm(Run const & run)
{
    auto const input = makeTwist();
    auto const world = makeWorld();
    double const dt = worldStep;
    auto const prior = GaussianParams<WorldState>{priorMean(), priorCovariance()};
    auto const expected = covarianceFormPropagation();
    auto const expectSame = [&](auto filter, auto const &... step) {
        if constexpr (std::is_void_v<decltype(filter.propagate(step..., input))>)
        {
            filter.propagate(step..., input);
        }
        else
        {
            ASSERT_TRUE(filter.propagate(step..., input));
        }
        auto const moments = [&] {
            if constexpr (requires { Emrys::toGaussian(filter.state()).value(); })
            {
                return Emrys::toGaussian(filter.state()).value();
            }
            else
            {
                return Emrys::toGaussian(filter.state());
            }
        }();
        EXPECT_LT(Emrys::minus<WorldState>(moments.mean(), expected.mean()).norm(), 1e-10);
        EXPECT_LT((full(moments) - full(expected)).norm(), 1e-10 * full(expected).norm());
    };
    run(world, prior, dt, expectSame);
}

}  // namespace EmrysTest::GroupModelForms
