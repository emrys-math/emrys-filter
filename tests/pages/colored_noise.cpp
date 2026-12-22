// The colored noise section of docs/process-models.md: tools/page_snippets.py
// copies each region into the page. A file of its own beside
// process_models.cpp, which the compile-memory limit keeps from growing.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <type_traits>

namespace {

namespace colored {

// snippet: colored-noise-tags
struct Rate : Emrys::Linear<1> {};
// A gyroscope's error: a slow wander and a vibration near 1 Hz.
using Wander = Emrys::OuProcess<>;
using Vibration = Emrys::DampedOscillator<>;
struct GyroError : Emrys::ColoredNoiseStates<1, Wander, Vibration> {};
using State = Emrys::Composite<Rate, GyroError>;
// end snippet: colored-noise-tags

TEST(PagesProcessModels, ColoredNoiseIsOneBlock) {
    double const dt = 0.01;
    Eigen::Matrix<double, 1, 1> const readingNoise{{1e-4}};
    Eigen::Matrix<double, 1, 1> const z{{0.02}};

    // snippet: colored-noise
    auto const gyroError = Emrys::ColoredNoise<GyroError>{
        Wander{Emrys::TimeConstant{100.0}, Emrys::StationaryVariance{1e-4}},
        Vibration{
            Emrys::NaturalFrequency{6.3},
            Emrys::DampingRatio{0.05},
            Emrys::StationaryVariance{4e-6}}};
    auto const motion =
        Emrys::blockwise(Emrys::RandomWalk<Rate>{1e-3}, gyroError);
    // The rate's prior beside the error's stationary one.
    auto const prior = Emrys::independent(
        Emrys::GaussianParams<Rate>{
            Emrys::ValueVector<Rate>{0.0},
            Emrys::DifferenceMatrix<Rate>{{1.0}}},
        gyroError.stationary());
    auto filter = Emrys::KalmanFilter{motion, prior};

    // The gyroscope reads the rate plus the error's output.
    auto const gyroscope = Emrys::measurementModel(
        Emrys::affine(
            Emrys::on<Rate>(Eigen::Matrix<double, 1, 1>::Identity()),
            gyroError.output()),
        Emrys::additiveNoise(readingNoise));
    filter.propagate(dt);
    auto const updated = filter.update(Emrys::observe(gyroscope, z));
    // end snippet: colored-noise

    ASSERT_TRUE(updated);
    static_assert(
        std::is_same_v<std::remove_cvref_t<decltype(prior.space())>, State>);
    // The output is each piece's value: the wander's and the vibration's.
    auto const output =
        gyroError.output(Emrys::ValueVector<GyroError>{1.0, 2.0, 5.0});
    EXPECT_DOUBLE_EQ(output(0), 3.0);
    // The reading moves the rate toward it.
    EXPECT_GT(filter.state().mean()(0), 0.0);
}

}  // namespace colored

}  // namespace
