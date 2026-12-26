#pragma once

// The ranging problem with a clock solved from scratch in plain Eigen: a particle filter over the receiver's position
// and velocity in which each particle carries a Kalman filter over the clock's offset and drift [benchmarks].
//
// It is three programs in one class. Two are the best cases that the library's overhead is measured against, with one
// covariance for all particles and with one for each, and the factorization of the innovation covariance and the
// substitutions written out as the library computes them (Ranging::Factorization::WrittenOut). The third is hand-coded
// Eigen, what a careful user of Eigen writes (Ranging::Factorization::EigenLlt); it has one covariance for all
// particles alone, since nobody who writes a filter for this one problem would compute the same covariance once per
// particle.
//
// All three use what the problem gives a program written for it. The clock and the receiver move independently, so a
// particle's draw says nothing about its clock, and the clock is predicted on its own. The innovation covariance is the
// offset's variance in every entry with the ranges' variance added on the diagonal, and is written down as that. It
// also has an inverse in closed form, which would replace the factorization by a sum over the ranges; that is another
// algorithm, for this one measurement, so none of the three uses it.
//
// As in ../particles/eigen_particles.h, the factor of the process noise is the library's default root, and the normals
// and the resampling offset are drawn in the library's order from the same kinds of generators, so that the filters,
// seeded alike, hold the same particles. They resample at every step, as pf does. Compare emrys_clock.h.

#include "../particles/eigen_particles.h"
#include "scenario.h"

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <random>
#include <type_traits>
#include <vector>

namespace RaoBlackwellized
{

/// The Cholesky factorization without square roots of a symmetric positive definite matrix of \a Size rows,
/// S = L D L^T with L unit lower triangular, and the substitutions against it, written out as the library's
/// CholeskyFactorization computes them, which ../ranging/eigen_ranging.h explains: a column at a time, in columns
/// padded with zeros to a multiple of 16 bytes, with what is left above the diagonal never read.
template <int Size>
class WrittenOutFactorization
{
public:

    using Vector = Eigen::Matrix<double, Size, 1>;
    using Matrix = Eigen::Matrix<double, Size, Size>;

    /// Factorizes \a s, reading its lower triangle.
    explicit WrittenOutFactorization(Matrix const & s)
    {
        // Every member is written whole before it is read, so none is initialized.
        Columns unscaled;
        unscaled.template topRows<Size>() = s;
        if constexpr (Padded != Size)
        {
            unscaled.template bottomRows<Padded - Size>().setZero();
        }
        for (int k = 0; k < Size; ++k)
        {
            Column column = unscaled.col(k);
            for (int j = 0; j < k; ++j)
            {
                column -= (unscaled(k, j) * m_reciprocal(j)) * unscaled.col(j);
            }
            m_pivot(k) = column(k);
            m_reciprocal(k) = 1 / column(k);
            unscaled.col(k) = column;
            m_unit.col(k) = column * m_reciprocal(k);
        }
    }

    /// log |S|, the sum of the logarithms of the pivots.
    [[nodiscard]] double
    logDeterminant() const
    {
        return m_pivot.array().log().sum();
    }

    /// r^T S^-1 r by one forward substitution: with y = L^-1 r, the sum of y² over the pivots.
    [[nodiscard]] double
    inverseQuadraticForm(Vector const & r) const
    {
        Vector y = r;
        double result = 0.0;
        for (int k = 0; k < Size; ++k)
        {
            double const unknown = y(k);
            result += unknown * unknown * m_reciprocal(k);
            for (int i = k + 1; i < Size; ++i)
            {
                y(i) -= m_unit(i, k) * unknown;
            }
        }
        return result;
    }

    /// B S^-1 for a \a cross, B, of two rows, the shape of the clock's gain: forward through L, a multiplication by the
    /// reciprocals of the pivots, and backward through L^T, each step one operation on a column of the result.
    [[nodiscard]] Eigen::Matrix<double, 2, Size>
    gain(Eigen::Matrix<double, 2, Size> const & cross) const
    {
        Eigen::Matrix<double, 2, Size> work;
        for (int r = 0; r < Size; ++r)
        {
            Eigen::Vector2d unknown = cross.col(r);
            for (int c = 0; c < r; ++c)
            {
                unknown -= m_unit(r, c) * work.col(c);
            }
            work.col(r) = unknown;
        }
        for (int r = Size - 1; r >= 0; --r)
        {
            Eigen::Vector2d unknown = work.col(r) * m_reciprocal(r);
            for (int c = r + 1; c < Size; ++c)
            {
                unknown -= m_unit(c, r) * work.col(c);
            }
            work.col(r) = unknown;
        }
        return work;
    }

private:

    static constexpr int Lanes = int(16 / sizeof(double));
    static constexpr int Padded = (Size + Lanes - 1) / Lanes * Lanes;
    using Column = Eigen::Matrix<double, Padded, 1>;
    using Columns = Eigen::Matrix<double, Padded, Size>;

    Columns m_unit;       ///< L, unit lower triangular, padded
    Vector m_pivot;       ///< the diagonal of D
    Vector m_reciprocal;  ///< its reciprocals
};

/// The same operations by Eigen's LLT, as a user of Eigen writes them.
template <int Size>
class LltFactorization
{
public:

    using Vector = Eigen::Matrix<double, Size, 1>;
    using Matrix = Eigen::Matrix<double, Size, Size>;

    /// Factorizes \a s.
    explicit LltFactorization(Matrix const & s)
        : m_llt{s}
    {}

    /// log |S|, twice the sum of the logarithms of L's diagonal.
    [[nodiscard]] double
    logDeterminant() const
    {
        return 2.0 * m_llt.matrixLLT().diagonal().array().log().sum();
    }

    /// r^T S^-1 r, the squared norm of L^-1 r.
    [[nodiscard]] double
    inverseQuadraticForm(Vector const & r) const
    {
        return m_llt.matrixL().solve(r).squaredNorm();
    }

    /// B S^-1 for a \a cross, B: the transpose of S^-1 B^T.
    [[nodiscard]] Eigen::Matrix<double, 2, Size>
    gain(Eigen::Matrix<double, 2, Size> const & cross) const
    {
        return m_llt.solve(cross.transpose()).transpose();
    }

private:

    Eigen::LLT<Matrix> m_llt;  ///< Eigen's factorization
};

/// The Rao-Blackwellized filter in plain Eigen at the size \a Problem, with the clocks' covariance as \a C says and the
/// innovation covariance factorized as \a F says.
template <typename Problem, Covariance C, Ranging::Factorization F>
class EigenClockFilter
{
    static_assert(
        C == Covariance::Shared || F == Ranging::Factorization::WrittenOut,
        "a filter written by hand for this problem shares the covariance; one per particle is a best case alone"
    );

public:

    static constexpr int Dimension = Problem::Dimension;
    static constexpr int AnchorCount = Problem::AnchorCount;
    using ScenarioType = ScenarioOf<Problem>;
    using StateVector = typename ScenarioType::StateVector;
    using StateMatrix = typename ScenarioType::StateMatrix;
    using Ranges = typename ScenarioType::Ranges;
    using States = Eigen::Matrix<double, ScenarioType::StateSize, Eigen::Dynamic>;
    using Clocks = Eigen::Matrix<double, 2, Eigen::Dynamic>;
    using Weights = Eigen::Array<double, Eigen::Dynamic, 1>;

    /// A filter on \a scenario and \a receiverClock starting from the particles \a initial, one per column, each with
    /// the clock's initial estimate, drawing the noise from a generator seeded with \a noiseSeed and the resampling
    /// offsets from one seeded with \a resamplingSeed.
    EigenClockFilter(
        ScenarioType const & scenario,
        Clock const & receiverClock,
        States const & initial,
        unsigned noiseSeed,
        unsigned resamplingSeed
    )
        : m_anchors{scenario.anchors}
        , m_rangeVariance{scenario.rangeStdDev * scenario.rangeStdDev}
        , m_timeStep{scenario.timeStep}
        , m_noiseRoot{Particles::EigenParticles<Problem>::noiseRoot(Ranging::processNoiseOf<double>(scenario))}
        , m_clockTransition{clockTransition(scenario.timeStep)}
        , m_clockNoise{clockNoise(receiverClock, scenario.timeStep)}
        , m_states{initial}
        , m_clocks{receiverClock.initialMean.replicate(1, initial.cols())}
        , m_clockCovs(C == Covariance::Shared ? 1 : std::size_t(initial.cols()), receiverClock.initialCov)
        , m_logWeights{Weights::Constant(initial.cols(), -std::log(double(initial.cols())))}
        , m_nextStates{ScenarioType::StateSize, initial.cols()}
        , m_nextClocks{2, initial.cols()}
        , m_nextClockCovs(C == Covariance::Shared ? 0 : std::size_t(initial.cols()))
        , m_weights{initial.cols()}
        , m_ancestors(std::size_t(initial.cols()))
        , m_rng{noiseSeed}
        , m_resamplingRng{resamplingSeed}
    {}

    /// Moves every particle by the scenario's time step and a draw of its noise, and predicts every clock.
    void
    propagate()
    {
        auto normal = std::normal_distribution<double>{};
        StateVector z;
        for (Eigen::Index i = 0; i < m_states.cols(); ++i)
        {
            for (double & coefficient : z)
            {
                coefficient = normal(m_rng);
            }
            // The position integrates the velocity, and each block gains its noise.
            auto particle = m_states.col(i);
            particle.template head<Dimension>() += m_timeStep * particle.template tail<Dimension>();
            particle.noalias() += m_noiseRoot * z;
            // The offset integrates the drift.
            m_clocks(0, i) += m_timeStep * m_clocks(1, i);
        }
        for (Clock::Matrix & cov : m_clockCovs)
        {
            Clock::Matrix const moved = m_clockTransition * cov;
            cov.noalias() = moved * m_clockTransition.transpose();
            cov += m_clockNoise;
        }
    }

    /// Weights every particle by the likelihood of the ranges \a z, one per anchor, over its clock, conditions its
    /// clock on them, and normalizes the weights.
    void
    update(Ranges const & z)
    {
        if constexpr (C == Covariance::Shared)
        {
            auto const correction = Correction{m_clockCovs.front(), m_rangeVariance};
            for (Eigen::Index i = 0; i < m_states.cols(); ++i)
            {
                correct(i, z, correction);
            }
            m_clockCovs.front() = correction.posterior;
        }
        else
        {
            for (Eigen::Index i = 0; i < m_states.cols(); ++i)
            {
                Clock::Matrix & cov = m_clockCovs[std::size_t(i)];
                auto const correction = Correction{cov, m_rangeVariance};
                correct(i, z, correction);
                cov = correction.posterior;
            }
        }
        double const peak = m_logWeights.maxCoeff();
        m_logLikelihood = peak + std::log((m_logWeights - peak).exp().sum());
        m_logWeights -= m_logLikelihood;
    }

    /// Resamples systematically, whatever the effective sample size: the positions (j + u) / N for one uniform u,
    /// walked through the cumulative weights, and the chosen particles gathered, each with its clock, into the scratch,
    /// which then becomes the set.
    void
    resample()
    {
        Eigen::Index const n = m_states.cols();
        m_weights = m_logWeights.exp();
        // The total and the last positive weight in one pass, so that the walk never runs onto a particle whose weight
        // underflowed to zero.
        double total = 0.0;
        Eigen::Index lastPositive = 0;
        for (Eigen::Index i = 0; i < n; ++i)
        {
            total += m_weights(i);
            if (m_weights(i) > 0.0)
            {
                lastPositive = i;
            }
        }
        double const offset =
            std::min(std::uniform_real_distribution<double>{}(m_resamplingRng), std::nextafter(1.0, 0.0));
        Eigen::Index i = 0;
        double cumulative = m_weights(0);
        for (Eigen::Index j = 0; j < n; ++j)
        {
            double const position = (double(j) + offset) / double(n) * total;
            while (i < lastPositive && position >= cumulative)
            {
                cumulative += m_weights(++i);
            }
            m_ancestors[std::size_t(j)] = i;
        }
        for (Eigen::Index j = 0; j < n; ++j)
        {
            Eigen::Index const ancestor = m_ancestors[std::size_t(j)];
            m_nextStates.col(j) = m_states.col(ancestor);
            m_nextClocks.col(j) = m_clocks.col(ancestor);
            if constexpr (C == Covariance::PerParticle)
            {
                m_nextClockCovs[std::size_t(j)] = m_clockCovs[std::size_t(ancestor)];
            }
        }
        m_states.swap(m_nextStates);
        m_clocks.swap(m_nextClocks);
        if constexpr (C == Covariance::PerParticle)
        {
            m_clockCovs.swap(m_nextClockCovs);
        }
        m_logWeights.setConstant(-std::log(double(n)));
    }

    /// One step: propagate(), update() by the ranges \a z, and resample().
    void
    step(Ranges const & z)
    {
        propagate();
        update(z);
        resample();
    }

    /// Particle \a i's position and velocity.
    [[nodiscard]] StateVector
    particle(Eigen::Index i) const
    {
        return m_states.col(i);
    }

    /// The mean of particle \a i's clock.
    [[nodiscard]] Clock::Vector
    clock(Eigen::Index i) const
    {
        return m_clocks.col(i);
    }

    /// The covariance of particle \a i's clock.
    [[nodiscard]] Clock::Matrix
    clockCovariance(Eigen::Index i) const
    {
        return m_clockCovs[C == Covariance::Shared ? 0 : std::size_t(i)];
    }

    /// Particle \a i's log weight.
    [[nodiscard]] double
    logWeight(Eigen::Index i) const
    {
        return m_logWeights(i);
    }

    /// The log-likelihood of the last ranges given those before them.
    [[nodiscard]] double
    logLikelihood() const
    {
        return m_logLikelihood;
    }

private:

    using PositionVector = Eigen::Matrix<double, Dimension, 1>;
    using RangeMatrix = Eigen::Matrix<double, AnchorCount, AnchorCount>;
    using Factor = std::conditional_t<
        F == Ranging::Factorization::EigenLlt,
        LltFactorization<AnchorCount>,
        WrittenOutFactorization<AnchorCount>>;

    /// What an update by the ranges takes from a clock's predicted covariance: everything but the residual.
    struct Correction
    {
        /// The correction of a clock with the covariance \a cov by ranges of variance \a rangeVariance.
        Correction(Clock::Matrix const & cov, double rangeVariance)
            : factor{innovationCov(cov, rangeVariance)}
            , logNormalizer{-0.5 * (AnchorCount * std::log(2 * std::numbers::pi) + factor.logDeterminant())}
        {
            // Every range reads the offset alone, with a derivative of 1, so Pxy = P H^T repeats P's first column.
            Eigen::Matrix<double, 2, AnchorCount> cross;
            cross.colwise() = cov.col(0);
            gain = factor.gain(cross);
            posterior = cov;
            posterior.noalias() -= gain.lazyProduct(cross.transpose());
        }

        /// S = H P H^T + R: the offset's variance in every entry, and the ranges' on the diagonal.
        [[nodiscard]] static RangeMatrix
        innovationCov(Clock::Matrix const & cov, double rangeVariance)
        {
            // Assigned and not constructed from the expression, which would write zeros to it first.
            RangeMatrix s;
            s.setConstant(cov(0, 0));
            s.diagonal().array() += rangeVariance;
            return s;
        }

        Factor factor;                               ///< S's factorization
        double logNormalizer;                        ///< the log of the ranges' density's normalizer
        Eigen::Matrix<double, 2, AnchorCount> gain;  ///< Pxy S^-1
        Clock::Matrix posterior;                     ///< the clock's covariance given the ranges
    };

    /// Weights particle \a i by the ranges \a z and moves its clock's mean, by \a correction.
    void
    correct(Eigen::Index i, Ranges const & z, Correction const & correction)
    {
        PositionVector const p = m_states.col(i).template head<Dimension>();
        Ranges residual = z - (m_anchors.colwise() - p).colwise().norm().transpose();
        residual.array() -= m_clocks(0, i);
        m_logWeights(i) += correction.logNormalizer - 0.5 * correction.factor.inverseQuadraticForm(residual);
        m_clocks.col(i).noalias() += correction.gain.lazyProduct(residual);
    }

    typename ScenarioType::Anchors m_anchors;    ///< one anchor per column
    double m_rangeVariance;                      ///< the variance of each range
    double m_timeStep;                           ///< the time step
    StateMatrix m_noiseRoot;                     ///< L with L L^T the motion's noise over the step
    Clock::Matrix m_clockTransition;             ///< the clock's transition over the step
    Clock::Matrix m_clockNoise;                  ///< the clock's noise over the step
    States m_states;                             ///< the particles, one per column
    Clocks m_clocks;                             ///< the means of their clocks, one per column
    std::vector<Clock::Matrix> m_clockCovs;      ///< the covariance of their clocks: one, or one each
    Weights m_logWeights;                        ///< their log weights
    States m_nextStates;                         ///< the resampled particles, swapped in
    Clocks m_nextClocks;                         ///< their clocks' means, swapped in
    std::vector<Clock::Matrix> m_nextClockCovs;  ///< their clocks' covariances, swapped in, where each has one
    Weights m_weights;                           ///< the linear weights, for the walk
    std::vector<Eigen::Index> m_ancestors;       ///< the ancestor of each resampled particle
    std::mt19937_64 m_rng;                       ///< draws the noise
    std::mt19937 m_resamplingRng;                ///< draws the resampling offsets
    double m_logLikelihood = 0.0;                ///< the last ranges' log-likelihood
};

}  // namespace RaoBlackwellized
