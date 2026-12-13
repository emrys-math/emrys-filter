// A target moving in the plane at nearly constant velocity, tracked by a fixed-gain filter from noisy
// position fixes: the Kalman filter's steady-state gain, computed once, applied to the estimate alone,
// with no covariance carried from step to step. The program simulates the target and the fixes from
// the models the gain was computed for, runs the filter, and checks that its estimates are consistent
// with the steady state's covariances: the NEES against the true state, and the NIS of the fixes. It
// returns nonzero if either check fails.
//
// constant_velocity.cpp is the same system tracked by a KalmanFilter, which carries the covariance.

#include <EmrysFilter/EmrysFilter.h>

#include <cmath>
#include <functional>
#include <print>
#include <random>
#include <tuple>

struct Position : Emrys::Linear<2>
{};

struct Velocity : Emrys::Linear<2>
{};

using State = Emrys::Composite<Position, Velocity>;

int
main()
{
    double const dt = 0.5;  // seconds between fixes
    int const runs = 50;
    int const steps = 100;
    int const settling = 30;  // steps before the filter's error has the steady state's covariance

    // The models the gain is computed for: a white-noise acceleration of spectral density 0.1 m^2/s^3,
    // over the fixed step, and a fix of the position with noise of 1 m^2 variance on each axis.
    auto const motion = Emrys::fixedStep(Emrys::ConstantVelocity<Position, Velocity>{0.1}, dt);
    auto const gps = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Emrys::DifferenceMatrix<Position>::Identity())),
        Emrys::additiveNoise(Emrys::DifferenceMatrix<Position>::Identity())
    );

    // The steady state is computed once: the gain K, the innovation covariance S with its
    // factorization, and the covariances before and after each update. It fails if the covariance
    // does not settle, a noise is not positive definite, or the filter with the gain is unstable.
    auto const steady = Emrys::steadyState<State>(motion, gps);
    if (!steady)
    {
        std::println("no steady state");
        return 1;
    }

    // The filter starts from a guess at the state. The steady state's covariance describes its
    // error only once the error of that guess has decayed, after the first steps.
    auto const prior = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.5},
        Emrys::DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()
    };

    auto nees = Emrys::NeesMonitor{runs};
    auto nis = Emrys::NisMonitor{runs * (steps - settling)};
    auto rng = std::mt19937_64{2};
    int refused = 0;
    for (int run = 0; run < runs; ++run)
    {
        auto filter = Emrys::FixedGainFilter{State{}, motion, prior.mean()};
        Emrys::ValueVector<State> truth = Emrys::drawSamples(prior.toDensity().value(), 1, rng);
        for (int k = 0; k < steps; ++k)
        {
            truth = Emrys::simulate<State>(truth, motion, rng);
            Emrys::ValueVector<Position> const z = Emrys::simulate<State>(truth, gps, rng);

            filter.propagate();
            // The gain and the factorization are held by reference, std::cref(), rather than copied
            // into each measurement. With the factorization the update gives the NIS.
            auto const fix = Emrys::observe(std::cref(steady->gain()), std::cref(steady->innovationCholesky()), gps, z);
            if (k < settling)
            {
                // Before the error of the starting guess has decayed, S understates the innovations, so
                // a gate would refuse the fixes that bring the estimate in, and the filter would diverge.
                std::ignore = filter.update(fix);
                continue;
            }
            // Once settled, a gate refuses a fix whose NIS is beyond its 99.99% bound, leaving the
            // estimate as it was.
            auto const updated = filter.update(fix, Emrys::reductions::gate(0.9999));
            refused += updated.accepted ? 0 : 1;
            nis.add(updated.nis, updated.residual.size());
        }
        nees.add(truth, Emrys::GaussianParams<State>{filter.state(), steady->updatedCovariance()});
    }

    std::println("{} fixes refused by the gate", refused);
    std::println(
        "average NEES {:.2f}, average NIS {:.2f} per degree of freedom",
        nees.average().value(),
        nis.average().value()
    );
    bool const consistent =
        nees.verdict(0.999) == Emrys::Consistency::Consistent && nis.verdict(0.999) == Emrys::Consistency::Consistent;
    std::println("{}", consistent ? "consistent" : "NOT consistent");
    return consistent ? 0 : 1;
}
