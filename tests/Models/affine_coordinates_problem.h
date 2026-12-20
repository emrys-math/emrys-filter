#pragma once

// What the tests of affine coordinates share (tests/Models/affine_coordinate*.cpp, [affine-coordinates]).

#include <cmath>
#include <tuple>

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <EmrysFilter/Distributions.h>
#include <EmrysFilter/Models.h>
#include <EmrysFilter/Spaces.h>

using Emrys::Composite;
using Emrys::Linear;

namespace EmrysTest::AffineCoordinates
{

struct Scale : Linear<1>
{};

struct Noise : Linear<1>
{};

struct Position : Linear<1>
{};

using Scaled = Composite<Position, Scale>;

struct Planar : Linear<2>
{};

struct Velocity : Linear<2>
{};

}  // namespace EmrysTest::AffineCoordinates
