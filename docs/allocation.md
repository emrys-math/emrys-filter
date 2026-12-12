# Where memory comes from

Storage sized by a space never touches the heap when the space is fixed or bounded ([space-sizes.md](space-sizes.md)), and an unbounded space allocates through Eigen's ordinary heap path. Storage sized by a run-time count of elements, such as a mixture's components or a particle set's particles, belongs on the heap under the caller's control, through four conventions that every such type follows.

## The allocator parameter

Every type with a run-time count takes an `Allocator` template parameter after its scalar, `DefaultAllocator` unless given, with `allocator_type`, `get_allocator()`, and an allocator-extended overload of every constructor. A `std::pmr::polymorphic_allocator<>` is such an allocator, so memory resources need nothing more.

## The allocator a copy takes

A type made from an existing one (a copy, a view's `copy()`, a filter's state, the result of a merge or a resample) takes the source's allocator. A copy constructor keeps the source's capacity too, and its scratch's, rather than taking what `std::allocator_traits::select_on_container_copy_construction()` gives, which for a `std::pmr::polymorphic_allocator` is the default resource. A copy therefore lives on its source's resource and must not outlive it; the allocator-extended copy constructor puts it elsewhere. Copy assignment keeps the destination's allocator.

## Capacities

A type given a `Capacity` reserves it once, and growing past it is a precondition violation.

## Scratch

Scratch sized by a count comes from the same allocator and is reused across calls, so a filter's steps allocate nothing once it has run one. That holds under `Emrys::execution::sequential`; [execution.md](execution.md) says what a step allocates under another policy, and [upkeep.md](upkeep.md) which upkeep actions allocate.
