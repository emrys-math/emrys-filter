// A receiver at an unknown, fixed position in a 100 m square, with a drifting clock bias, located by its ranges to
// four beacons, each range offset by the bias. The program simulates the receiver and the ranges from the same models
// the filter assumes, runs the filter, and checks that its estimates' errors agree with their covariances: the
// normalized estimation error squared (NEES) against the true state. It returns nonzero if the check fails.
//
// The ranges are a nonlinear function of the position, so particles sample it, and given the position the bias and
// its drift are linear and Gaussian, so each particle carries a Kalman filter over them: a Rao-Blackwellized particle
// filter. The position never moves, and the process model writes only the clock, so the sampled block is static: the
// propagation draws nothing, and each particle stays where it is. The particles start as a lattice of boxes, each a
// particle at its center with the box's covariance as its kernel, and wherever few boxes are left after pruning, each
// box splits into four of half its width. The lattice refines where the probability has gathered, as a grid that
// subdivides would, with a resampler that offspring() counts and a function per child writes (decisions.md
// [resampler-shape]).

#include <EmrysFilter/EmrysFilter.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <iostream>
#include <random>
#include <span>

// The state is the position, sampled, and the clock's bias and drift, which each particle's Kalman filter carries.
struct Position : Emrys::Linear<2>
{};

struct Bias : Emrys::Linear<1>
{};

struct Drift : Emrys::Linear<1>
{};

using State = Emrys::Composite<Position, Bias, Drift>;

// The four ranges to the beacons, the space of the measurement.
using Ranges = Emrys::Linear<4>;

int
main()
{
    using Index = Eigen::Index;
    double const dt = 1.0;  // seconds between measurements
    int const runs = 50;
    int const steps = 20;

    // The bias integrates the drift, which a white noise of spectral density 0.01 drives. The model writes the Bias
    // and Drift blocks and leaves the Position block, which makes the position the static block.
    auto const clock = Emrys::ConstantVelocity<Bias, Drift>{0.01};
    // The truth moves by the whole state's model: the receiver stays where it is and the clock moves as above.
    auto const motion = Emrys::blockwise(Emrys::Constant<Position>{}, clock);

    // A measurement is the four ranges to the beacons plus the bias, each with noise of standard deviation 2 m. A
    // particle's update reads the range at its center, so the noise is wide against the boxes it starts with.
    double const rangeVariance = 4.0;
    auto const beacons = std::array{
        Emrys::ValueVector<Position>{-80, -60},
        Emrys::ValueVector<Position>{90, -40},
        Emrys::ValueVector<Position>{20, 100},
        Emrys::ValueVector<Position>{-90, 70}
    };
    auto const ranges = Emrys::measurementModel(
        [beacons]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const position = Emrys::block<Position>(inSpace, x);
            T const bias = Emrys::block<Bias>(inSpace, x)(0);
            auto result = Emrys::ValueVector<Ranges, T>{};
            for (int b = 0; b < 4; ++b)
            {
                result(b) = Emrys::minus<Position>(position, beacons[std::size_t(b)].template cast<T>()).norm() + bias;
            }
            return result;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Bias>),
        Emrys::additiveNoise(rangeVariance * Emrys::DifferenceMatrix<Ranges>::Identity())
    );

    // The lattice: 11 by 11 boxes 10 m wide covering the square, each a particle at its center whose kernel is the
    // covariance of a uniform box, its variances w^2 / 12 on each axis, and a prior over the clock shared by all.
    double const spacing = 10;
    Index const perAxis = 11;
    Eigen::Matrix2Xd centers(2, perAxis * perAxis);
    for (Index i = 0; i < perAxis; ++i)
    {
        for (Index j = 0; j < perAxis; ++j)
        {
            centers.col(i * perAxis + j) = Eigen::Vector2d{-50 + spacing * double(i), -50 + spacing * double(j)};
        }
    }
    using Rest = Emrys::Composite<Bias, Drift>;
    auto const clockPrior =
        Emrys::GaussianParams<Rest>{Eigen::Vector2d{0, 0}, Eigen::Vector2d{4, 0.01}.asDiagonal().toDenseMatrix()};
    auto const clockDensity = clockPrior.toDensity().value();

    // The split: four children of every box, each at its parent's center plus or minus a quarter of its width on each
    // axis, with half its width, so a quarter of its variances, and a quarter of its weight. Each child keeps its
    // parent's Kalman filter over the clock.
    auto const fourEach = [](auto const &, std::span<Index> counts) {
        for (auto & count : counts)
        {
            count = 4;
        }
    };
    auto const quarter = [](auto const & parent, Index rank, Index, auto & child) {
        Eigen::Vector2d const variances = Emrys::kernel(parent);
        Eigen::Vector2d const offset = (12 * variances.array()).sqrt().matrix() / 4;
        Eigen::Vector2d const side{rank % 2 == 0 ? -1.0 : 1.0, rank / 2 == 0 ? -1.0 : 1.0};
        Emrys::value(child) = Emrys::value(parent) + side.cwiseProduct(offset);
        Emrys::kernel(child) = variances / 4;
        Emrys::logWeight(child) = Emrys::logWeight(parent) - std::log(4.0);
    };
    auto const split =
        Emrys::resampler(Emrys::offspring(fourEach), quarter, Emrys::writesWeights(), Emrys::writesKernels());
    auto const prune = Emrys::upkeep::pruneBelow(1e-9);

    // The Monte Carlo test, as in the other examples: one final estimate from each of many independent runs.
    auto rng = std::mt19937_64{1};
    auto uniform = std::uniform_real_distribution<double>{-50, 50};
    auto nees = Emrys::NeesMonitor{runs};
    double positionError = 0.0;
    double finestWidth = spacing;
    for (int run = 0; run < runs; ++run)
    {
        auto boxes = Emrys::ParticleSet<Position, Emrys::DiagonalKernels>{
            Position{},
            centers,
            Eigen::ArrayXd::Zero(centers.cols()),
            Eigen::Matrix2Xd::Constant(2, centers.cols(), spacing * spacing / 12)
        };
        auto filter =
            Emrys::RbParticleFilter{clock, Emrys::particleGaussian<Position>(State{}, std::move(boxes), clockPrior)};

        // The true receiver: anywhere in the square, with a clock drawn from the prior.
        Emrys::ValueVector<State> truth;
        truth << uniform(rng), uniform(rng), Emrys::drawSamples(clockDensity, 1, rng);
        for (int k = 0; k < steps; ++k)
        {
            truth = Emrys::simulate<State>(truth, motion, dt, rng);
            Emrys::ValueVector<Ranges> const z = Emrys::simulate<State>(truth, ranges, rng);

            // Over a static block the propagation draws nothing, but takes the generator as every particle filter's
            // does.
            filter.propagate(dt, rng);
            auto const updated = filter.update(Emrys::observe(Emrys::methods::linearized(), ranges, z));
            if (!updated || !updated->accepted)
            {
                std::cout << std::format("run {}, step {}: the update failed", run, k) << '\n';
                return 1;
            }

            // Drop the boxes the ranges have ruled out, then split the rest while few are left and they are wider
            // than half a meter. A split keeps every box's share of the probability.
            if (!prune(filter.state()))
            {
                std::cout << std::format("run {}, step {}: pruning failed", run, k) << '\n';
                return 1;
            }
            double const width = std::sqrt(12 * filter.state().particles().kernel(0)(0));
            if (filter.state().size() < 64 && width > 0.5 && !filter.state().resample(rng, split))
            {
                std::cout << std::format("run {}, step {}: the split failed", run, k) << '\n';
                return 1;
            }
        }

        // The estimate is the particles collapsed to one Gaussian over the whole state, its position's covariance
        // widened by the boxes' own: the covariance of the mixture of the boxes.
        auto const & state = filter.state();
        auto estimate = state.toDensity()->collapsed();
        auto const & particles = state.particles();
        double const total = particles.logTotalWeight().value();
        Eigen::Vector2d boxVariances = Eigen::Vector2d::Zero();
        for (Index i = 0; i < particles.size(); ++i)
        {
            boxVariances += std::exp(particles.logWeight(i) - total) * particles.kernel(i);
        }
        Emrys::DifferenceMatrix<State> covariance = estimate.covarianceLower();
        covariance.topLeftCorner<2, 2>().diagonal() += boxVariances;
        estimate.setCovariance(covariance);
        Emrys::DifferenceVector<State> const error = Emrys::minus<State>(truth, estimate.mean());
        positionError += Emrys::diffBlock<State, Position>(error).squaredNorm();
        finestWidth = std::min(finestWidth, std::sqrt(12 * particles.kernel(0)(0)));
        nees.add(truth, estimate);
    }

    std::cout << std::format(
        "RMS position error after {} steps: {:.2f} m, on boxes as fine as {:.2f} m",
        steps,
        std::sqrt(positionError / runs),
        finestWidth
    ) << '\n';
    std::cout << std::format(
        "average NEES of the final estimates of {} runs {:.2f} per degree of freedom",
        runs,
        nees.average().value()
    ) << '\n';

    // A consistent filter's NEES sum falls within the two-sided chi-squared bounds.
    bool const consistent = nees.verdict(0.999) == Emrys::Consistency::Consistent;
    std::cout << (consistent ? "consistent" : "NOT consistent") << '\n';
    return consistent ? 0 : 1;
}
