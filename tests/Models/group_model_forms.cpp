// Noise placed in the other frame than a pose's ([group-models]; Models/GroupModels.h) is turned by the square-root
// and U-D forms, each with a propagation of its own, and by a fixed step, as by the covariance form. The square-root
// information form is in group_model_info_forms.cpp, and the sigma-point method in
// group_model_sigma_points.cpp.

#include "Models/group_model_forms_problem.h"

using namespace EmrysTest::GroupModelForms;

GaussianParams<WorldState>
EmrysTest::GroupModelForms::covarianceFormPropagation()
{
    auto filter = Emrys::KalmanFilter{makeWorld(), GaussianParams<WorldState>{priorMean(), priorCovariance()}};
    filter.propagate(worldStep, makeTwist());
    return filter.state();
}

// The square-root and U-D forms turn noise given in the other frame than the pose's as the covariance form does, with
// the model and with a fixed step of it, and so does the Kalman filter over the fixed step. The information form
// propagates through the covariance form, so it is not run (#139).
TEST(GroupModels, TheCovarianceSideFormsTurnNoiseInTheOtherFrame)
{
    expectAsTheCovarianceForm([](auto const & world, auto const & prior, double dt, auto const & expectSame) {
        expectSame(Emrys::SqrtKalmanFilter{world, *Emrys::toSqrt(prior)}, dt);
        expectSame(Emrys::UdKalmanFilter{world, *Emrys::toUd(prior)}, dt);
        auto const step = Emrys::fixedStep(world, dt);
        expectSame(Emrys::KalmanFilter{step, prior});
        expectSame(Emrys::SqrtKalmanFilter{step, *Emrys::toSqrt(prior)});
        expectSame(Emrys::UdKalmanFilter{step, *Emrys::toUd(prior)});
    });
}
