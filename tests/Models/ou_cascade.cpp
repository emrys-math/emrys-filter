// ouCascade() ([continuous-time-noise]): a cascade of Ornstein-Uhlenbeck blocks, each reverting to the next,
// discretized exactly as one process, over each bottom (zero, a block read, a RandomWalk, a Constant), one layer and
// several, short steps and steps long beside a time constant, equal time constants and nearly equal ones, in double
// and float, under every method, and over a fixed step. Expected values come from the closed forms of the integrals
// over the step, worked by hand for one and two layers, and from the stationary covariance solved from the Lyapunov
// equation in plain Eigen. Headers under test: Models/ProcessModel.h.

#include <EmrysFilter/Models/ProcessModel.h>

#include <Eigen/LU>

#include <gtest/gtest.h>

#include <cmath>
#include <type_traits>

using Emrys::blockwise;
using Emrys::Composite;
using Emrys::Constant;
using Emrys::FixedStepModel;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::OuProcess;
using Emrys::path;
using Emrys::RandomWalk;
using Emrys::StationaryVariance;
using Emrys::TimeConstant;

namespace methods = Emrys::methods;

namespace
{

// Three layers of a bias and the block at the bottom, two coordinates each.
struct Fast : Linear<2>
{};

struct Slow : Linear<2>
{};

struct Slower : Linear<2>
{};

struct Floor : Linear<2>
{};

constexpr double fastTau = 60.0;
constexpr double fastVariance = 0.25;
constexpr double slowTau = 600.0;
constexpr double slowVariance = 0.04;
constexpr double slowerTau = 3000.0;
constexpr double slowerVariance = 0.01;
constexpr double timeStep = 5.0;

using Matrix2 = Eigen::Matrix2d;
using Matrix4 = Eigen::Matrix4d;
using Matrix6 = Eigen::Matrix<double, 6, 6>;
using Vector4 = Eigen::Vector4d;
using Vector6 = Eigen::Matrix<double, 6, 1>;

// The spectral density of the random walk at the bottom, not a multiple of the identity, so that the noise it adds
// must be the scalar Gramian times it.
Matrix2
floorDensity()
{
    return Matrix2{{1e-3, 4e-4}, {4e-4, 2e-3}};
}

auto
fastLayer()
{
    return OuProcess<Fast>{TimeConstant{fastTau}, StationaryVariance{fastVariance}};
}

auto
slowLayer()
{
    return OuProcess<Slow>{TimeConstant{slowTau}, StationaryVariance{slowVariance}};
}

auto
slowerLayer()
{
    return OuProcess<Slower>{TimeConstant{slowerTau}, StationaryVariance{slowerVariance}};
}

// A positive definite covariance over n coordinates, correlated between them.
template <int N>
Eigen::Matrix<double, N, N>
priorCovariance()
{
    Eigen::Matrix<double, N, N> a;
    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            a(i, j) = 0.2 * std::sin(1.0 + 2.0 * i + 3.0 * j);
        }
    }
    return a * a.transpose() + 0.1 * Eigen::Matrix<double, N, N>::Identity();
}

// The covariance of a propagation, both triangles.
template <typename G>
auto
covarianceOf(G const & gaussian)
{
    return gaussian.covarianceLower().template selfadjointView<Eigen::Lower>().toDenseMatrix();
}

}  // namespace

// One layer over a random walk is the closed form of the issue (#157): F = [phi, 1 - phi; 0, 1], and the noise adds,
// to the layer's own sigma^2 (1 - phi^2), the random walk's carried through the layer, q [dt - 2 (1 - phi) / theta +
// (1 - phi^2) / (2 theta)] on the layer and q [dt - (1 - phi) / theta] between it and the walk, each times the walk's
// density matrix. A path to the walk's block, beside the walk in a blockwise(), misses exactly those two terms. The
// closed forms subtract terms near ten times their result, so they hold about 14 digits; the tolerance is above that.
TEST(OuCascade, OneLayerOverARandomWalkIsTheClosedForm)
{
    using State = Composite<Fast, Floor>;
    auto const cascade = Emrys::ouCascade(fastLayer(), RandomWalk<Floor>{floorDensity()});
    auto const prior = GaussianParams<State>{State{}, Vector4{0.3, -0.2, 1.0, 0.5}, priorCovariance<4>()};
    auto const propagated = Emrys::propagate(methods::linearized(), prior, cascade, timeStep);

    double const theta = 1 / fastTau;
    double const phi = std::exp(-timeStep / fastTau);
    double const onLayer = timeStep - 2 * (1 - phi) / theta + (1 - phi * phi) / (2 * theta);
    double const between = timeStep - (1 - phi) / theta;
    Matrix2 const i2 = Matrix2::Identity();
    Matrix4 f = Matrix4::Identity();
    f.topLeftCorner<2, 2>() = phi * i2;
    f.topRightCorner<2, 2>() = (1 - phi) * i2;
    Matrix4 q = Matrix4::Zero();
    q.topLeftCorner<2, 2>() = fastVariance * (1 - phi * phi) * i2 + onLayer * floorDensity();
    q.topRightCorner<2, 2>() = between * floorDensity();
    q.bottomLeftCorner<2, 2>() = between * floorDensity();
    q.bottomRightCorner<2, 2>() = timeStep * floorDensity();
    Matrix4 const expected = f * prior.covarianceLower().selfadjointView<Eigen::Lower>() * f.transpose() + q;

    EXPECT_LT((propagated.mean() - f * prior.mean()).norm(), 1e-14);
    EXPECT_LT((covarianceOf(propagated) - expected).norm(), 1e-13);

    auto const beside = blockwise(Emrys::ouCascade(fastLayer(), path<Floor>), RandomWalk<Floor>{floorDensity()});
    auto const firstOrder = Emrys::propagate(methods::linearized(), prior, beside, timeStep);
    Matrix4 missed = Matrix4::Zero();
    missed.topLeftCorner<2, 2>() = onLayer * floorDensity();
    missed.topRightCorner<2, 2>() = between * floorDensity();
    missed.bottomLeftCorner<2, 2>() = between * floorDensity();
    EXPECT_LT((propagated.mean() - firstOrder.mean()).norm(), 1e-14);
    EXPECT_LT((covarianceOf(propagated) - covarianceOf(firstOrder) - missed).norm(), 1e-13);
}

// Two layers over a block read, a sure input: the fast layer reverts to the slow one, which moves over the step, so
// its transition is F_fs = theta1 (e^{-theta2 dt} - e^{-theta1 dt}) / (theta1 - theta2) and F_ff' = 1 - phi1 - F_fs
// on the input, and its noise adds the slow layer's carried through it, 2 sigma2^2 theta2 times the integral of
// F_fs(s)^2, and 2 sigma2^2 theta2 times that of F_fs(s) e^{-theta2 s} between the two, each integral of
// exponentials worked by hand. The time constants are far apart, so the closed forms hold their digits.
TEST(OuCascade, TwoLayersOverABlockReadAreTheClosedForm)
{
    using State = Composite<Fast, Slow>;
    auto const cascade = Emrys::ouCascade(fastLayer(), slowLayer(), path<Floor>);
    auto const prior = GaussianParams<State>{State{}, Vector4{0.3, -0.2, 1.0, 0.5}, priorCovariance<4>()};
    Eigen::Vector2d const floor{2.0, -1.0};
    auto const propagated =
        Emrys::propagate(methods::linearized(), prior, cascade, timeStep, Emrys::sure<Floor>(floor));

    double const theta1 = 1 / fastTau;
    double const theta2 = 1 / slowTau;
    double const phi1 = std::exp(-theta1 * timeStep);
    double const phi2 = std::exp(-theta2 * timeStep);
    double const k = theta1 / (theta1 - theta2);
    double const fastOnSlow = k * (phi2 - phi1);
    auto const integral = [](double rate) {
        return (1 - std::exp(-rate * timeStep)) / rate;
    };
    double const slowDiffusion = 2 * slowVariance * theta2;
    double const onFast =
        slowDiffusion * k * k * (integral(2 * theta2) - 2 * integral(theta1 + theta2) + integral(2 * theta1));
    double const between = slowDiffusion * k * (integral(2 * theta2) - integral(theta1 + theta2));

    Matrix2 const i2 = Matrix2::Identity();
    Eigen::Matrix<double, 4, 6> f = Eigen::Matrix<double, 4, 6>::Zero();
    f.block<2, 2>(0, 0) = phi1 * i2;
    f.block<2, 2>(0, 2) = fastOnSlow * i2;
    f.block<2, 2>(0, 4) = (1 - phi1 - fastOnSlow) * i2;
    f.block<2, 2>(2, 2) = phi2 * i2;
    f.block<2, 2>(2, 4) = (1 - phi2) * i2;
    Vector6 joint;
    joint << prior.mean(), floor;
    Matrix4 q = Matrix4::Zero();
    q.topLeftCorner<2, 2>() = (fastVariance * (1 - phi1 * phi1) + onFast) * i2;
    q.topRightCorner<2, 2>() = between * i2;
    q.bottomLeftCorner<2, 2>() = between * i2;
    q.bottomRightCorner<2, 2>() = slowVariance * (1 - phi2 * phi2) * i2;
    Matrix4 const f4 = f.leftCols<4>();
    Matrix4 const expected = f4 * prior.covarianceLower().selfadjointView<Eigen::Lower>() * f4.transpose() + q;

    EXPECT_LT((propagated.mean() - f * joint).norm(), 1e-13);
    EXPECT_LT((covarianceOf(propagated) - expected).norm(), 1e-13);
}

// With equal time constants the transition's divided difference is its limit, F_fs = theta dt e^{-theta dt}, and the
// noise is the closed form of the integrals of s^2 e^{-2 theta s} and s e^{-2 theta s}; time constants a part in a
// million apart give the same to about that part, where a closed form in 1 / (theta1 - theta2) would lose its digits.
TEST(OuCascade, EqualTimeConstantsAreTheLimit)
{
    using State = Composite<Fast, Slow>;
    auto const prior = GaussianParams<State>{State{}, Vector4{0.3, -0.2, 1.0, 0.5}, priorCovariance<4>()};
    auto const equal = Emrys::ouCascade(
        fastLayer(),
        OuProcess<Slow>{TimeConstant{fastTau}, StationaryVariance{slowVariance}},
        path<Floor>
    );
    auto const near = Emrys::ouCascade(
        fastLayer(),
        OuProcess<Slow>{TimeConstant{fastTau * (1 + 1e-6)}, StationaryVariance{slowVariance}},
        path<Floor>
    );
    Eigen::Vector2d const floor{2.0, -1.0};
    auto const propagated = Emrys::propagate(methods::linearized(), prior, equal, timeStep, Emrys::sure<Floor>(floor));
    auto const nearby = Emrys::propagate(methods::linearized(), prior, near, timeStep, Emrys::sure<Floor>(floor));

    double const theta = 1 / fastTau;
    double const phi = std::exp(-theta * timeStep);
    double const decay = std::exp(-2 * theta * timeStep);
    double const fastOnSlow = theta * timeStep * phi;
    double const onFast = 2 * slowVariance * theta
                        * (2 - decay * (4 * theta * theta * timeStep * timeStep + 4 * theta * timeStep + 2))
                        / (8 * theta);
    double const between = slowVariance * (1 - decay * (1 + 2 * theta * timeStep)) / 2;

    Matrix2 const i2 = Matrix2::Identity();
    Eigen::Matrix<double, 4, 6> f = Eigen::Matrix<double, 4, 6>::Zero();
    f.block<2, 2>(0, 0) = phi * i2;
    f.block<2, 2>(0, 2) = fastOnSlow * i2;
    f.block<2, 2>(0, 4) = (1 - phi - fastOnSlow) * i2;
    f.block<2, 2>(2, 2) = phi * i2;
    f.block<2, 2>(2, 4) = (1 - phi) * i2;
    Vector6 joint;
    joint << prior.mean(), floor;
    Matrix4 q = Matrix4::Zero();
    q.topLeftCorner<2, 2>() = (fastVariance * (1 - phi * phi) + onFast) * i2;
    q.topRightCorner<2, 2>() = between * i2;
    q.bottomLeftCorner<2, 2>() = between * i2;
    q.bottomRightCorner<2, 2>() = slowVariance * (1 - phi * phi) * i2;
    Matrix4 const f4 = f.leftCols<4>();
    Matrix4 const expected = f4 * prior.covarianceLower().selfadjointView<Eigen::Lower>() * f4.transpose() + q;

    EXPECT_LT((propagated.mean() - f * joint).norm(), 1e-13);
    EXPECT_LT((covarianceOf(propagated) - expected).norm(), 1e-13);
    EXPECT_LT((nearby.mean() - propagated.mean()).norm(), 1e-6 * propagated.mean().norm());
    EXPECT_LT((covarianceOf(nearby) - expected).norm(), 1e-6 * expected.norm());
}

// Three layers reverting to zero hold their stationary covariance, the solution of A P + P A' + D = 0 solved here as
// a linear system in plain Eigen, over a short step and over steps long beside every time constant, where the noise
// is the stationary covariance less what the transition keeps of it. The longest steps halve the step many times.
TEST(OuCascade, ThreeLayersHoldTheirStationaryCovariance)
{
    using State = Composite<Fast, Slow, Slower>;
    auto const cascade = Emrys::ouCascade(fastLayer(), slowLayer(), slowerLayer());

    Eigen::Matrix3d a = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d d = Eigen::Matrix3d::Zero();
    double const taus[] = {fastTau, slowTau, slowerTau};
    double const sigmas[] = {fastVariance, slowVariance, slowerVariance};
    for (int k = 0; k < 3; ++k)
    {
        a(k, k) = -1 / taus[k];
        if (k < 2)
        {
            a(k, k + 1) = 1 / taus[k];
        }
        d(k, k) = 2 * sigmas[k] / taus[k];
    }
    Eigen::Matrix<double, 9, 9> lyapunov = Eigen::Matrix<double, 9, 9>::Zero();
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            for (int k = 0; k < 3; ++k)
            {
                lyapunov(i + 3 * j, k + 3 * j) += a(i, k);
                lyapunov(i + 3 * j, i + 3 * k) += a(j, k);
            }
        }
    }
    Eigen::Matrix<double, 9, 1> const vectorized =
        lyapunov.partialPivLu().solve(-Eigen::Map<Eigen::Matrix<double, 9, 1> const>(d.data()));
    Eigen::Matrix3d const stationary = Eigen::Map<Eigen::Matrix3d const>(vectorized.data());
    Matrix6 p = Matrix6::Zero();
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            p.block<2, 2>(2 * i, 2 * j) = stationary(i, j) * Matrix2::Identity();
        }
    }

    auto const prior = GaussianParams<State>{State{}, Vector6::Zero(), p};
    for (double const step : {0.1, timeStep, 1000.0, 1e5, 1e8})
    {
        auto const propagated = Emrys::propagate(methods::linearized(), prior, cascade, step);
        EXPECT_LT((covarianceOf(propagated) - p).norm(), 1e-12 * p.norm()) << step;
    }
}

// Two steps of a cascade compose into one of twice the step, over a short step and a long one, which halves it, for
// two layers over a random walk; the mean exactly to rounding, and the covariance to rounding of its norm.
TEST(OuCascade, TwoStepsComposeIntoOne)
{
    using State = Composite<Fast, Slow, Floor>;
    auto const cascade = Emrys::ouCascade(fastLayer(), slowLayer(), RandomWalk<Floor>{floorDensity()});
    auto const prior = GaussianParams<State>{State{}, Vector6{0.3, -0.2, 1.0, 0.5, -1.0, 2.0}, priorCovariance<6>()};
    for (double const step : {timeStep, 500.0})
    {
        auto const once = Emrys::propagate(methods::linearized(), prior, cascade, 2 * step);
        auto const half = Emrys::propagate(methods::linearized(), prior, cascade, step);
        auto const twice = Emrys::propagate(methods::linearized(), half, cascade, step);
        EXPECT_LT((twice.mean() - once.mean()).norm(), 1e-12 * once.mean().norm()) << step;
        EXPECT_LT((covarianceOf(twice) - covarianceOf(once)).norm(), 1e-12 * covarianceOf(once).norm()) << step;
    }
}

// A Constant at the bottom is the cascade over a path to its block beside the Constant in a blockwise(), for one layer,
// in the closed forms, and for two, through Van Loan's exponential; and an affine cascade propagates alike under every
// method and over a fixed step.
TEST(OuCascade, AConstantAtTheBottomIsAPathBesideIt)
{
    using One = Composite<Fast, Floor>;
    auto const oneLayer = GaussianParams<One>{One{}, Vector4{0.3, -0.2, 1.0, 0.5}, priorCovariance<4>()};
    auto const written =
        Emrys::propagate(methods::linearized(), oneLayer, Emrys::ouCascade(fastLayer(), Constant<Floor>{}), timeStep);
    auto const read = Emrys::propagate(
        methods::linearized(),
        oneLayer,
        blockwise(Emrys::ouCascade(fastLayer(), path<Floor>), Constant<Floor>{}),
        timeStep
    );
    EXPECT_LT((written.mean() - read.mean()).norm(), 1e-15);
    EXPECT_LT((covarianceOf(written) - covarianceOf(read)).norm(), 1e-15);

    using Two = Composite<Fast, Slow, Floor>;
    auto const twoLayers = GaussianParams<Two>{Two{}, Vector6{0.3, -0.2, 1.0, 0.5, -1.0, 2.0}, priorCovariance<6>()};
    auto const cascade = Emrys::ouCascade(fastLayer(), slowLayer(), Constant<Floor>{});
    auto const writtenTwo = Emrys::propagate(methods::linearized(), twoLayers, cascade, timeStep);
    auto const readTwo = Emrys::propagate(
        methods::linearized(),
        twoLayers,
        blockwise(Emrys::ouCascade(fastLayer(), slowLayer(), path<Floor>), Constant<Floor>{}),
        timeStep
    );
    EXPECT_LT((writtenTwo.mean() - readTwo.mean()).norm(), 1e-14);
    EXPECT_LT((covarianceOf(writtenTwo) - covarianceOf(readTwo)).norm(), 1e-14);

    auto const check = [&](auto const & method) {
        auto const propagated = Emrys::propagate(method, twoLayers, cascade, timeStep);
        EXPECT_LT((propagated.mean() - writtenTwo.mean()).norm(), 1e-12);
        EXPECT_LT((covarianceOf(propagated) - covarianceOf(writtenTwo)).norm(), 1e-12);
    };
    check(methods::unscented());
    check(methods::cubature());

    auto const fixedStep = FixedStepModel{cascade, Two{}, timeStep};
    auto const fixed = Emrys::propagate(twoLayers, fixedStep);
    EXPECT_LT((fixed.mean() - writtenTwo.mean()).norm(), 1e-14);
    EXPECT_LT((covarianceOf(fixed) - covarianceOf(writtenTwo)).norm(), 1e-14);
}

// The cascade keeps the parameters of its models, in order, and the random walk's density.
TEST(OuCascade, KeepsItsParameters)
{
    auto const cascade = Emrys::ouCascade(fastLayer(), slowLayer(), RandomWalk<Floor>{floorDensity()});
    static_assert(decltype(cascade)::Layers == 2);
    static_assert(std::is_same_v<decltype(cascade)::Scalar, double>);
    EXPECT_EQ(cascade.timeConstants()[0], fastTau);
    EXPECT_EQ(cascade.timeConstants()[1], slowTau);
    EXPECT_EQ(cascade.variances()[0], fastVariance);
    EXPECT_EQ(cascade.variances()[1], slowVariance);
    EXPECT_EQ(cascade.spectralDensity(), floorDensity());
}

// A cascade in float computes in float and agrees with the same cascade in double, relative to the size of the mean and
// of the covariance. The worst differences seen are 3.4e-8 of the mean and 2.6e-7 of the covariance, over the long
// step, which halves it; the bounds are ten times those, and a layer's noise left out moves the covariance by a few
// percent of its size.
TEST(OuCascade, FloatAgreesWithDouble)
{
    using State = Composite<Fast, Slow, Floor>;
    auto const cascade = Emrys::ouCascade(
        OuProcess<Fast, float>{TimeConstant{float(fastTau)}, StationaryVariance{float(fastVariance)}},
        OuProcess<Slow, float>{TimeConstant{float(slowTau)}, StationaryVariance{float(slowVariance)}},
        RandomWalk<Floor, float>{Eigen::Matrix2f{floorDensity().cast<float>()}}
    );
    static_assert(std::is_same_v<decltype(cascade)::Scalar, float>);
    auto const reference = Emrys::ouCascade(fastLayer(), slowLayer(), RandomWalk<Floor>{floorDensity()});
    Matrix6 const p = priorCovariance<6>();
    auto const prior = GaussianParams<State, float>{
        State{},
        Eigen::Matrix<float, 6, 1>{0.3f, -0.2f, 1.0f, 0.5f, -1.0f, 2.0f},
        Eigen::Matrix<float, 6, 6>{p.cast<float>()}
    };
    auto const priorDouble = GaussianParams<State>{State{}, Vector6{0.3, -0.2, 1.0, 0.5, -1.0, 2.0}, p};
    for (float const step : {float(timeStep), 500.0f})
    {
        auto const single = Emrys::propagate(methods::linearized(), prior, cascade, step);
        auto const full = Emrys::propagate(methods::linearized(), priorDouble, reference, double(step));
        Matrix6 const singleCovariance = covarianceOf(single).cast<double>();
        Vector6 const singleMean = single.mean().cast<double>();
        EXPECT_LT((singleMean - full.mean()).norm(), 4e-7 * full.mean().norm()) << step;
        EXPECT_LT((singleCovariance - covarianceOf(full)).norm(), 3e-6 * covarianceOf(full).norm()) << step;
    }
}
