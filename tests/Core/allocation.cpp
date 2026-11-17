// internal::Buffer of Core/Allocation.h, the storage behind every container with a run-time count
// (decisions.md [allocation]): a copy keeps the source's allocator and reserves its capacity, where
// a std::vector's copy would take a polymorphic allocator's default resource and only the size,
// and a copy into another allocator reserves the same capacity there.

#include <EmrysFilter/Core/Allocation.h>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <memory_resource>
#include <vector>

namespace
{

using Pmr = std::pmr::polymorphic_allocator<std::byte>;
using Buffer = Emrys::internal::Buffer<double, Pmr>;

TEST(Buffer, CopyKeepsTheAllocatorAndTheCapacity)
{
    auto storage = std::array<std::byte, 4096>{};
    auto arena = std::pmr::monotonic_buffer_resource{storage.data(), storage.size(), std::pmr::null_memory_resource()};
    auto source = Emrys::internal::bufferOf<double>(Pmr{&arena});
    source.reserve(32);
    source.assign({1.0, 2.0, 3.0});

    auto const copy = source;
    EXPECT_EQ(copy.get_allocator().resource(), &arena);
    EXPECT_GE(copy.capacity(), 32u);
    EXPECT_EQ(copy, source);

    // What a std::vector's copy would have done instead.
    auto const vectorCopy = Buffer::Base{static_cast<Buffer::Base const &>(source)};
    EXPECT_NE(vectorCopy.get_allocator().resource(), &arena);

    auto other = std::pmr::monotonic_buffer_resource{};
    auto const moved = Buffer{source, Buffer::allocator_type{&other}};
    EXPECT_EQ(moved.get_allocator().resource(), &other);
    EXPECT_GE(moved.capacity(), 32u);
    EXPECT_EQ(moved, source);
}

}  // namespace
