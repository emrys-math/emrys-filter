// Noise placed in the other frame than a pose's ([group-models]; Models/GroupModels.h) is turned by the square-root
// information form, with a propagation of its own, as by the covariance form. The other forms, and the covariance
// form's propagation this file compares with, are in group_model_forms.cpp.

#include "Models/group_model_forms_problem.h"

using namespace EmrysTest::GroupModelForms;

// The square-root information form turns noise given in the other frame than the pose's as the covariance form does,
// with the model and with a fixed step of it.
TEST(GroupModels, TheSquareRootInformationFormTurnsNoiseInTheOtherFrame)
{
    expectAsTheCovarianceForm([](auto const & world, auto const & prior, double dt, auto const & expectSame) {
        expectSame(Emrys::SqrtInfoFilter{world, *Emrys::toSqrtInfo(prior), methods::linearized()}, dt);
        expectSame(Emrys::SqrtInfoFilter{Emrys::fixedStep(world, dt), *Emrys::toSqrtInfo(prior)});
    });
}
