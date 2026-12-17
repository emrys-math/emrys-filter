// The programs that README.md shows: tools/page_snippets.py copies each region
// into it. The test readme runs this program and checks what it prints against
// the output the README shows under the first.

// snippet: readme-filter
#include <EmrysFilter/EmrysFilter.h>

#include <format>
#include <iostream>

using namespace Emrys;

// The state is named blocks: a position and a velocity in the plane.
struct Position : Linear<2> {};
struct Velocity : Linear<2> {};
using State = Composite<Position, Velocity>;
int addRadar(auto & filter);  // hide

int main() {
    // The target moves at nearly constant velocity.
    auto const motion = ConstantVelocity<Position, Velocity>{0.1};

    // A GPS fix measures the position, with 1 m^2 of noise on each axis.
    auto const gps = measurementModel(
        affine(on<Position>(Eigen::Matrix2d::Identity())),
        additiveNoise(Eigen::Matrix2d::Identity()));

    // Before the first fix: near the origin, moving slowly.
    auto const prior = GaussianParams<State>{
        ValueVector<State>{0.0, 0.0, 1.0, 0.5},
        DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()};
    auto filter = KalmanFilter{motion, prior};

    // A fix arrives every half second.
    Eigen::Vector2d const fixes[] = {{0.6, 0.2}, {1.1, 0.4}, {1.4, 0.8}};
    for (auto const & fix : fixes) {
        filter.propagate(0.5);
        if (!filter.update(observe(gps, fix))) {
            return 1;  // the innovation covariance was not positive definite
        }
    }
    auto const velocity = filter.state().marginal<Velocity>().copy();
    std::cout << std::format("{:.3}\n", velocity);
    return addRadar(filter);  // hide
}
// end snippet: readme-filter

// The README's second block: the filter of the first, updated by a radar.
int addRadar(auto & filter) {
    Eigen::Vector2d const z{1.7, 0.5};
    // snippet: readme-radar
    struct Range : Linear<1> {};
    struct Bearing : RadiansPi<1> {};

    Eigen::Matrix2d const radarNoise = Eigen::Vector2d{1.0, 1e-4}.asDiagonal();
    auto const radar = measurementModel(
        []<typename T>(auto const & inSpace, auto const & x) {
            auto const p = block<Position>(inSpace, x);
            return Eigen::Matrix<T, 2, 1>{p.norm(), atan2(p(1), p(0))};
        },
        reads(path<Position>),
        writes(path<Range>, path<Bearing>),
        additiveNoise(radarNoise));

    // z is the measured range and bearing.
    auto const updated =
        filter.update(observe(methods::linearized(), radar, z));
    // end snippet: readme-radar
    if (!updated) {
        std::cout << "the radar update failed\n";
        return 1;
    }
    return 0;
}
