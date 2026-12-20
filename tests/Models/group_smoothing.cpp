// The smoother's step on a Lie group ([group-models], [smoothing]): with carries::local() and carries::parent() it is
// the invariant RTS smoother of van der Laan et al. (2020), written out from the paper's equations, the right-invariant
// one over differences in the parent frame.

#include "Models/group_problem.h"

using namespace EmrysTest::GroupModels;

// The Rauch-Tung-Striebel step on a group under each carry, against van der Laan et al. (2020) written out by hand:
// the left-invariant smoother over differences in the local frame, eqs. (10), (12), (33), (34), and the right-invariant
// one over differences in the parent frame, P^R = Ad P Ad^T at each estimate, eqs. (10), (12), (38), (39), taken back
// to the local ones at the smoothed mean.
TEST(GroupModels, TheSmootherUnderACarryIsTheInvariantRtsSmoother)
{
    auto const space = State{};
    StateMatrix a = StateMatrix::Identity();
    for (int i = 0; i < 12; ++i)
    {
        for (int j = 0; j < 12; ++j)
        {
            a(i, j) += 0.1 * std::cos(2.0 + 5.0 * i + 3.0 * j);
        }
    }
    StateMatrix const filteredCov = priorCovariance();
    StateMatrix const propagatedCov = a * filteredCov * a.transpose() + 0.01 * StateMatrix::Identity();
    StateMatrix const cross = filteredCov * a.transpose();
    StateMatrix const nextCov = 0.8 * propagatedCov;
    StateVector const filtered = priorMean(1.0);
    StateVector const propagated = priorMean(1.3);
    StateVector const next = priorMean(1.35);
    auto const joint = Emrys::PropagatedJoint<State>{
        GaussianParams<State>{space, filtered, filteredCov},
        GaussianParams<State>{space, propagated, propagatedCov},
        cross
    };
    auto const smoothedNext = GaussianParams<State>{space, next, nextCov};
    auto const covarianceOf = [](GaussianParams<State> const & g) {
        return StateMatrix{g.covarianceLower().selfadjointView<Eigen::Lower>()};
    };

    // L-IRTS: the gain, the correction in the local differences, and no move of either covariance.
    StateMatrix const gain = cross * propagatedCov.inverse();
    Emrys::DifferenceVector<State> const correction = Emrys::minus(space, next, propagated);
    StateVector const leftMean = Emrys::plus(space, filtered, gain * correction);
    StateMatrix const leftCov = filteredCov + gain * (nextCov - propagatedCov) * gain.transpose();
    auto const local = Emrys::smoothStep(joint, smoothedNext, carries::local());
    EXPECT_LT((local.mean() - leftMean).norm(), 1e-12);
    EXPECT_LT((covarianceOf(local) - leftCov).norm(), 1e-12);

    // R-IRTS: every covariance over differences in the parent frame, the correction log(X_s X^-1), and the step on the
    // left.
    StateMatrix const adFiltered = Emrys::adjoint(space, filtered);
    StateMatrix const adPropagated = Emrys::adjoint(space, propagated);
    StateMatrix const adNext = Emrys::adjoint(space, next);
    StateMatrix const filteredR = adFiltered * filteredCov * adFiltered.transpose();
    StateMatrix const propagatedR = adPropagated * propagatedCov * adPropagated.transpose();
    StateMatrix const crossR = adFiltered * cross * adPropagated.transpose();
    StateMatrix const nextR = adNext * nextCov * adNext.transpose();
    StateMatrix const gainR = crossR * propagatedR.inverse();
    Emrys::DifferenceVector<State> const correctionR = adPropagated * correction;
    // Exp(v) X = X Exp(Ad_X^-1 v).
    StateVector const rightMean = Emrys::plus(space, filtered, adFiltered.inverse() * gainR * correctionR);
    StateMatrix const smoothedR = filteredR + gainR * (nextR - propagatedR) * gainR.transpose();
    StateMatrix const adSmoothed = Emrys::adjoint(space, rightMean);
    StateMatrix const rightCov = adSmoothed.inverse() * smoothedR * adSmoothed.inverse().transpose();
    auto const parent = Emrys::smoothStep(joint, smoothedNext, carries::parent());
    EXPECT_LT((parent.mean() - rightMean).norm(), 1e-12);
    EXPECT_LT((covarianceOf(parent) - rightCov).norm(), 1e-10);

    // The two invariant smoothers' means are one, their covariances not, and the reset is neither.
    EXPECT_LT((leftMean - rightMean).norm(), 1e-12);
    EXPECT_GT((leftCov - rightCov).norm(), 1e-4);
    auto const reset = Emrys::smoothStep(joint, smoothedNext);
    EXPECT_GT((covarianceOf(reset) - leftCov).norm(), 1e-4);
    EXPECT_GT((covarianceOf(reset) - rightCov).norm(), 1e-4);

    // A history passes the carry to every step.
    Emrys::GaussianHistory<State> history;
    history.push(joint);
    history.smooth(smoothedNext, carries::parent());
    EXPECT_LT((covarianceOf(history.front().smoothed) - rightCov).norm(), 1e-10);
}
