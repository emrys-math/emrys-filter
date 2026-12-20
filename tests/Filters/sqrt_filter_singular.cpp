// A propagation through a transition with no inverse fails in each form that needs the inverse or the covariance it
// leaves, and an IMM and a mixture filter over the square-root form fail with it ([gaussian-forms]). Headers under
// test: Models/FormSteps.h, Filters/ImmFilter.h, Filters/MixtureFilter.h.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Discrete.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "Filters/sqrt_filters.h"
#include "user_policies.h"
#include "Filters/sqrt_filters_problem.h"

#include <Eigen/LU>

#include <cmath>
#include <type_traits>

using namespace EmrysTest::FormFilters;

using Emrys::FixedStepModel;
using Emrys::GaussianError;
using Emrys::InfoFilter;
using Emrys::SqrtInfoFilter;
using Emrys::SqrtInfoGaussianParams;
using Emrys::SqrtKalmanFilter;
using Emrys::toInfo;
using Emrys::toSqrt;
using Emrys::toSqrtInfo;

namespace methods = Emrys::methods;
using namespace EmrysTest::SqrtFilterCases;

namespace
{

// A model that forgets its value at every step, x' = 0, with noise of spectral density
// `density`: affine in its block and returning its Jacobian, zero, so that a fixed step caches a
// transition that has no inverse.
auto
forget(double density)
{
    return Emrys::processModel(
        []<typename T>(auto const &, auto const &, auto const &, auto, auto & output) {
            Emrys::value(output) = Eigen::Matrix<T, 1, 1>{T(0)};
            if (Emrys::wantsJacobians(output))
            {
                Emrys::jacobian(output) = Vector1{0.0};
            }
        },
        Emrys::writesJacobians(),
        reads(path<Level>),
        Emrys::writes(path<Level>),
        Emrys::affine(path<Level>),
        Emrys::continuousNoise(Emrys::on<Level>(density))
    );
}

}  // namespace

// A propagation through a transition with no inverse fails where a form needs one or needs the
// covariance it leaves: the square-root information form inverts the transition, and a fixed step
// caches no inverse; without noise the propagation has no covariance, which the information forms
// cannot hold and the square-root form cannot factor under sigma points with a negative center
// weight, which form it, nor can an IMM or a mixture filter over it; and an information form
// with no information has no Gaussian for sigma points to move.
TEST(SqrtFilters, PropagationsThroughASingularTransitionFail)
{
    auto const prior = Emrys::GaussianParams<Held>{Held{}, Vector1{1.0}, Vector1{2.0}};
    auto const noisy = forget(0.5);
    auto const exact = forget(0.0);

    auto rootInfo = SqrtInfoFilter{noisy, toSqrtInfo(prior).value()};
    EXPECT_EQ(rootInfo.propagate(1.0).error(), GaussianError::Singular);
    auto fixedRootInfo = SqrtInfoFilter{FixedStepModel{noisy, Held{}, 1.0}, toSqrtInfo(prior).value()};
    EXPECT_FALSE(fixedRootInfo.model().transitionInverse());
    EXPECT_EQ(fixedRootInfo.propagate().error(), GaussianError::Singular);

    auto info = InfoFilter{exact, toInfo(prior).value(), methods::unscented()};
    EXPECT_FALSE(info.propagate(1.0));
    auto fixedInfo = InfoFilter{FixedStepModel{exact, Held{}, 1.0, methods::unscented()}, toInfo(prior).value()};
    EXPECT_FALSE(fixedInfo.propagate());
    auto unscentedRootInfo = SqrtInfoFilter{exact, toSqrtInfo(prior).value(), methods::unscented()};
    EXPECT_FALSE(unscentedRootInfo.propagate(1.0));
    auto root = SqrtKalmanFilter{exact, toSqrt(prior).value(), methods::unscented<0.5, 0.0>()};
    EXPECT_EQ(root.propagate(1.0).error(), GaussianError::NotPositiveDefinite);
    auto imm = Emrys::ImmFilter{
        Emrys::ContinuousTimeMarkovChain<Single>{},
        exact,
        Emrys::HybridParams<Emrys::SqrtGaussian<Held>, Single>{
            Emrys::CategoricalParams<Single>{},
            toSqrt(prior).value()
        },
        methods::unscented<0.5, 0.0>()
    };
    EXPECT_EQ(imm.propagate(1.0).error(), GaussianError::NotPositiveDefinite);
    auto roots = Emrys::MixtureParams<Emrys::SqrtGaussian<Held>>{Held{}};
    roots.add(0.0, toSqrt(prior).value());
    auto mixture = Emrys::MixtureFilter{exact, roots, methods::unscented<0.5, 0.0>()};
    EXPECT_EQ(mixture.propagate(1.0).error(), GaussianError::NotPositiveDefinite);

    auto const noInfo = Emrys::InfoGaussianParams<Held>{Vector1::Zero(), Vector1::Zero(), Vector1::Zero()};
    auto blind = InfoFilter{FixedStepModel{noisy, Held{}, 1.0, methods::unscented()}, noInfo};
    EXPECT_EQ(blind.propagate().error(), GaussianError::Singular);
    auto rootBlind = SqrtInfoFilter{
        noisy,
        SqrtInfoGaussianParams<Held>{Vector1::Zero(), Vector1::Zero(), Vector1::Zero()},
        methods::unscented()
    };
    EXPECT_EQ(rootBlind.propagate(1.0).error(), GaussianError::Singular);
}
