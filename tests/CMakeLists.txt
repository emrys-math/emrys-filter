# Use a system GoogleTest if available, otherwise fetch it.
set(INSTALL_GTEST OFF)
# Match the default MSVC runtime (/MD) used by the rest of the build.
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

FetchContent_Declare(googletest
  URL https://github.com/google/googletest/releases/download/v1.18.0/googletest-1.18.0.tar.gz
  URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
  SYSTEM
  EXCLUDE_FROM_ALL
  FIND_PACKAGE_ARGS NAMES GTest
)
FetchContent_MakeAvailable(googletest)

include(GoogleTest)

# libstdc++ runs the parallel algorithms on TBB whenever its headers are found, and then the program
# must link it; without TBB it runs them on one thread. MSVC's are built in.
find_package(TBB QUIET)

# The unit tests, as four programs: those of tests/Models/, the heaviest to compile, in two halves; those
# of tests/Filters/ and tests/Smoothers/; and the rest, so that a test shard builds one or two
# (EMRYS_FILTER_TEST_SHARD). Test support shared between files, such as the unit quaternion space in
# Spaces/, is in headers beside the tests. Each file is also a program of its own, outside `all`, named
# test.<directory>.<file> (test.Filters.kalman_filter, test.smoke), which links the same object as the
# program it is in: while working on a header, build and run the files that test it, one compile each
# and no relink of the others.
function(emrys_filter_unit_tests target)
  add_executable(${target})
  foreach(source IN LISTS ARGN)
    cmake_path(REMOVE_EXTENSION source OUTPUT_VARIABLE name)
    string(REPLACE "/" "." name "${name}")
    add_library(test_objects.${name} OBJECT ${source})
    target_link_libraries(test_objects.${name} PUBLIC
      EmrysFilter::EmrysFilter
      GTest::gtest_main
    )
    target_include_directories(test_objects.${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(test_objects.${name} PRIVATE
      ${EMRYS_FILTER_WARNINGS}
    )
    if(TBB_FOUND)
      target_link_libraries(test_objects.${name} PUBLIC TBB::tbb)
    endif()
    target_link_libraries(${target} PRIVATE test_objects.${name})
    add_executable(test.${name} EXCLUDE_FROM_ALL)
    target_link_libraries(test.${name} PRIVATE test_objects.${name})
  endforeach()
  gtest_discover_tests(${target})
endfunction()

if(EMRYS_FILTER_TEST_SHARD_distributions)
  emrys_filter_unit_tests(emrys_filter_tests
    smoke.cpp
    unequal_dimensions_distributions.cpp
    unequal_dimensions_filters.cpp
    unequal_dimensions_transforms.cpp
    parallel_distributions.cpp
    parallel_particles.cpp
    parallel_rao_blackwell.cpp
    parallel_mixtures.cpp
    printing.cpp
    no_io.cpp
    policies.cpp
    Core/resampling.cpp
    Core/math.cpp
    Core/execution.cpp
    Core/triangularization.cpp
    Core/carlson_update.cpp
    Core/ud_factorization.cpp
    Core/cholesky.cpp
    Core/cholesky_solves.cpp
    Core/cholesky_solves_float.cpp
    Core/cholesky_scalars.cpp
    Core/cholesky_fixed_sizes.cpp
    Core/solve.cpp
    Core/multiply.cpp
    Core/chi_squared.cpp
    Core/allocation.cpp
    Core/time.cpp
    Core/variance.cpp
    Spaces/space.cpp
    Spaces/blocks.cpp
    Spaces/reset.cpp
    Spaces/unit_quaternion.cpp
    Spaces/rotation_charts.cpp
    Spaces/discrete.cpp
    Spaces/indexing.cpp
    Spaces/group.cpp
    Distributions/moments.cpp
    Distributions/gaussian.cpp
    Distributions/gaussian_mixture.cpp
    Distributions/mixture_edit.cpp
    Distributions/particle_set.cpp
    Distributions/particle_resampling.cpp
    Distributions/mardia.cpp
    Distributions/sampling.cpp
    Distributions/draws.cpp
    Distributions/roots.cpp
    Distributions/kernel_density.cpp
    Distributions/gaussian_subspace.cpp
    Distributions/mixture_subspace.cpp
    Distributions/particle_subspace.cpp
    Distributions/point_forms.cpp
    Distributions/rb_marginals.cpp
    Distributions/fitting.cpp
    Distributions/gaussian_space.cpp
    Distributions/space_distributions.cpp
    Distributions/resizable.cpp
    Distributions/densities.cpp
    Distributions/uniform_mixture.cpp
    Distributions/product.cpp
    Distributions/zero_mean.cpp
    Distributions/noise_priors.cpp
    Distributions/categorical.cpp
    Distributions/continuous_time_markov_chain.cpp
    Distributions/divergence.cpp
    Distributions/autodiff_scalars.cpp
    Distributions/upkeep.cpp
    Distributions/component.cpp
    Distributions/gaussian_forms.cpp
    Distributions/info_gaussian.cpp
    Distributions/splitting.cpp
    Distributions/ud_gaussian.cpp
    Distributions/form_insertion.cpp
  )
endif()

if(EMRYS_FILTER_TEST_SHARD_filters)
  emrys_filter_unit_tests(emrys_filter_filter_tests
    Filters/kalman_filter.cpp
    Filters/sage_husa.cpp
    Filters/adaptive_noise_consistency.cpp
    Filters/consider_consistency.cpp
    Filters/info_filter.cpp
    Filters/info_filter_sigma_points.cpp
    Filters/sqrt_filters.cpp
    Filters/sqrt_filter_conditioning.cpp
    Filters/sqrt_filter_carlson.cpp
    Filters/sqrt_filter_carlson_blocks.cpp
    Filters/sqrt_filter_carlson_rounding.cpp
    Filters/carlson_other_forms.cpp
    Filters/sqrt_filter_singular.cpp
    Filters/sqrt_filter_mixtures.cpp
    Filters/sqrt_filter_linearized.cpp
    Filters/sqrt_filter_unscented.cpp
    Filters/sqrt_filter_cubature.cpp
    Filters/sqrt_filter_attitude.cpp
    Filters/sqrt_info_filter_attitude.cpp
    Filters/sqrt_filter_returned_jacobian.cpp
    Filters/sqrt_info_filter_returned_jacobian.cpp
    Filters/sqrt_filter_fixed_step.cpp
    Filters/sqrt_filter_fixed_step_models.cpp
    Filters/ud_filter.cpp
    Filters/ud_filter_methods.cpp
    Filters/ud_filter_attitude.cpp
    Filters/ud_filter_returned_jacobian.cpp
    Filters/second_order_forms.cpp
    Filters/divided_difference_forms.cpp
    Filters/filter_axes.cpp
    Filters/filter_axes_mixtures.cpp
    Filters/filter_axes_imm.cpp
    Filters/filter_axes_amm.cpp
    Filters/precise_input_noise.cpp
    Filters/correlated_inputs.cpp
    Filters/correlated_inputs_continuous.cpp
    Filters/correlated_input_sqrt.cpp
    Filters/correlated_input_ud.cpp
    Filters/correlated_input_info.cpp
    Filters/correlated_input_sqrt_info.cpp
    Filters/correlated_particles.cpp
    Filters/correlated_rb_particles.cpp
    Filters/gaussian_mixture_filter.cpp
    Filters/imm_filter.cpp
    Filters/amm_filter.cpp
    Filters/particle_filter.cpp
    Filters/particle_axes.cpp
    Filters/particle_proposals.cpp
    Filters/rb_point_mass_filter.cpp
    Filters/rb_independent_blocks.cpp
    Filters/one_branch_updates.cpp
    Filters/rb_static_block.cpp
    Filters/point_mass_filter.cpp
    Filters/grid_propagation.cpp
    Filters/rb_point_mass_hybrid.cpp
    Filters/rb_hybrid_updates.cpp
    Filters/rb_propagation.cpp
    Filters/rb_axes.cpp
    Filters/rb_forms_grid.cpp
    Filters/rb_forms_hybrid.cpp
    Filters/rb_forms_inputs.cpp
    Filters/rb_forms_order.cpp
    Filters/rb_forms_order_points.cpp
    Filters/rb_forms_order_second.cpp
    Filters/rb_forms_order_ud_points.cpp
    Filters/rb_forms_particles.cpp
    Filters/rb_forms_static.cpp
    Filters/rb_forms_steps.cpp
    Filters/rb_particle_filter.cpp
    Filters/rb_particle_hybrid.cpp
    Filters/rb_particle_steps.cpp
    Filters/second_order_particles.cpp
    Filters/divided_difference_particles.cpp
    Filters/hidden_markov_filter.cpp
    Filters/mixture_filter.cpp
    Filters/time_steps.cpp
    Filters/fixed_step_binding.cpp
    Filters/filter_upkeep.cpp
    Filters/update_failure.cpp
    Filters/update_outcomes.cpp
    Filters/large_fixed.cpp
    Filters/large_fixed_iterated.cpp
    Filters/large_fixed_forms.cpp
    Filters/large_fixed_unscented.cpp
    Filters/large_fixed_sqrt_info.cpp
    Filters/large_fixed_info.cpp
    Filters/selected_filters.cpp
    Filters/selected_rb_filter.cpp
    Filters/selected_particle_filters.cpp
    Filters/selected_imm_filter.cpp
    Filters/model_moves.cpp
    Smoothers/gaussian_smoothers.cpp
    Smoothers/kalman_smoothing.cpp
    Smoothers/gaussian_history.cpp
    Smoothers/particle_smoothing.cpp
    Smoothers/imm_smoothing.cpp
    Smoothers/hybrid_history.cpp
    Smoothers/hidden_markov_smoothing.cpp
    Smoothers/mixture_smoothing.cpp
    Smoothers/mixture_history.cpp
  )
endif()

# tests/Models/ in two halves of about equal compile time (EMRYS_FILTER_TEST_SHARD, in CMakeLists.txt): the
# linearizations, the affine coordinates, consider and constraint updates, the iterated updates, the
# model methods, and the batched models; then the noise, increments and time derivatives, placement and
# selections, fixed steps and the bound, carries, and the group models.
if(EMRYS_FILTER_TEST_SHARD_models_1)
  emrys_filter_unit_tests(emrys_filter_model_tests
    Models/spread.cpp
    Models/spread_updates.cpp
    Models/second_differences.cpp
    Models/hessians.cpp
    Models/second_order.cpp
    Models/divided_difference.cpp
    Models/nonlinear_split.cpp
    Models/transform.cpp
    Models/affine_coordinates.cpp
    Models/affine_coordinate_routes.cpp
    Models/affine_jacobians.cpp
    Models/constant_items.cpp
    Models/constant_items_unscented.cpp
    Models/covariance_updates.cpp
    Models/consider.cpp
    Models/consider_mixtures.cpp
    Models/consider_root_forms.cpp
    Models/consider_ud_form.cpp
    Models/consider_selections.cpp
    Models/constraints.cpp
    Models/constraints_particles.cpp
    Models/linearization_forms.cpp
    Models/iterated.cpp
    Models/iterated_posterior_linearization.cpp
    Models/iterated_forms.cpp
    Models/iterated_forms_attitude.cpp
    Models/iterated_info_attitude.cpp
    Models/iterated_sqrt_info_attitude.cpp
    Models/iterated_posterior_attitude.cpp
    Models/iterated_posterior_info_attitude.cpp
    Models/linearized_about.cpp
    Models/linearized_about_forms.cpp
    Models/linearized_about_quaternion.cpp
    Models/linearized_about_cubature.cpp
    Models/linearized_about_filters.cpp
    Models/sigma_points.cpp
    Models/models.cpp
    Models/model_measurements.cpp
    Models/model_methods.cpp
    Models/model_methods_unscented.cpp
    Models/ou_unscented.cpp
    Models/ou_cascade.cpp
    Models/damped_oscillator.cpp
    Models/colored_noise.cpp
    Models/colored_noise_stationary.cpp
    Models/colored_noise_steps.cpp
    Models/model_arguments.cpp
    Models/batched.cpp
    Models/batched_updates.cpp
    Models/batched_placement.cpp
    Models/batched_particles.cpp
    Models/batched_contract.cpp
    Models/batched_contract_particles.cpp
    Models/batched_across_mixtures.cpp
    Models/batched_across_mixture_propagation.cpp
    Models/batched_across_mixture_updates.cpp
    Models/batched_across_rb.cpp
    Models/batched_across_rb_particles.cpp
    Models/batched_forms.cpp
    Models/batched_form_updates.cpp
  )
endif()

if(EMRYS_FILTER_TEST_SHARD_models_2)
  emrys_filter_unit_tests(emrys_filter_model_tests_2
    Models/measurement_model.cpp
    Models/diagonal_noise.cpp
    Models/equal_noise.cpp
    Models/zero_mean_noise.cpp
    Models/adaptive_noise.cpp
    Models/diagonal_noise_filters.cpp
    Models/whole_state_models.cpp
    Models/increment_models.cpp
    Models/increment_affine.cpp
    Models/increment_batched.cpp
    Models/time_derivative_models.cpp
    Models/time_derivative_noise.cpp
    Models/placement.cpp
    Models/placement_jacobians.cpp
    Models/transform_models.cpp
    Models/likelihood_mixture.cpp
    Models/batched_given.cpp
    Models/float_scalar.cpp
    Models/computed_space.cpp
    Models/linear_measurement.cpp
    Models/linear_measurement_forms.cpp
    Models/linear_measurement_form_repeats.cpp
    Models/linear_measurement_repeats.cpp
    Models/per_measurement.cpp
    Models/selected_reads.cpp
    Models/selected_read_jacobians.cpp
    Models/placed_repetitions.cpp
    Models/placed_repetition_reads.cpp
    Models/selected_placement.cpp
    Models/selected_placed_models.cpp
    Models/selected_writes.cpp
    Models/selected_write_jacobians.cpp
    Models/fixed_step_model.cpp
    Models/consistency.cpp
    Models/cramer_rao.cpp
    Models/simulation.cpp
    Models/transition_density.cpp
    Models/emission.cpp
    Models/carries.cpp
    Models/carries_forms.cpp
    Models/carries_sigma_points.cpp
    Models/carries_iterated.cpp
    Models/carries_iterated_ud.cpp
    Models/group_parts.cpp
    Models/group_part_marginals.cpp
    Models/group_part_trees.cpp
    Models/group_run_time.cpp
    Models/form_insertion.cpp
    Models/group_models.cpp
    Models/group_model_noise.cpp
    Models/group_model_forms.cpp
    Models/group_model_info_forms.cpp
    Models/group_model_sigma_points.cpp
    Models/group_measurements.cpp
    Models/group_steps.cpp
    Models/group_smoothing.cpp
  )
  # group_model_info_forms.cpp compares with the covariance form's propagation that group_model_forms.cpp defines, so
  # that each file compiles the propagation of its own forms alone; its program of its own links that object too.
  target_link_libraries(test.Models.group_model_info_forms PRIVATE test_objects.Models.group_model_forms)
endif()

# The code that the user's pages show (docs/usage.md lists the pages): each C++ block of a page is a
# region of one of these files, which tools/page_snippets.py copies into the page, so that what a
# page shows compiles with every compiler and runs. tests/pages/.clang-format formats them for a page.
if(EMRYS_FILTER_TEST_SHARD_programs_2)
  emrys_filter_unit_tests(emrys_filter_page_tests
    pages/spaces.cpp
    pages/manifolds.cpp
    pages/distributions.cpp
    pages/process_models.cpp
    pages/colored_noise.cpp
    pages/measurement_models.cpp
    pages/filters.cpp
    pages/kalman_forms.cpp
    pages/mixture_filters.cpp
    pages/multiple_models.cpp
    pages/particle_filters.cpp
    pages/grid_filters.cpp
    pages/smoothers.cpp
    pages/upkeep.cpp
    pages/checking.cpp
    pages/extending.cpp
    pages/quick_reference.cpp
    pages/lookup.cpp
  )

  # The programs that README.md shows, run, with what the first prints checked against the output
  # the README shows under it, so the README's output block and this expression change together.
  # A pass needs that output, and the radar update of the second program says when it fails.
  add_executable(emrys_filter_readme pages/readme.cpp)
  target_link_libraries(emrys_filter_readme PRIVATE EmrysFilter::EmrysFilter)
  target_compile_options(emrys_filter_readme PRIVATE ${EMRYS_FILTER_WARNINGS})
  add_test(NAME readme COMMAND emrys_filter_readme)
  set_tests_properties(readme PROPERTIES PASS_REGULAR_EXPRESSION
    "Gaussian of dimension 2[\r\n]+  mean: 0\\.934 0\\.532[\r\n]+  covariance:[\r\n]+    0\\.715     0[\r\n]+        0 0\\.715"
    FAIL_REGULAR_EXPRESSION "failed")
endif()

# The allocation tests forbid Eigen's heap at run time, which needs EIGEN_RUNTIME_NO_MALLOC in
# every translation unit of the target, and replace the global operator new, so they have their own.
# The replacement allocates by std::malloc and its operator delete frees by std::free; GCC 14 at -O2
# inlines the delete where it sees the pointer come from operator new, not from the replacement, and
# warns -Wmismatched-new-delete of the pair, so GCC builds this target without that warning.
if(EMRYS_FILTER_TEST_SHARD_distributions)
  add_executable(emrys_filter_allocation_tests
    allocation.cpp
    allocation_point_sets.cpp
    allocation_smoothers.cpp
    allocation_iterated.cpp
    allocation_adaptive.cpp
    allocation_numerics.cpp
    allocation_forms.cpp
    allocation_form_filters.cpp
    allocation_info_filters.cpp
    allocation_form_blocks.cpp
    allocation_mixtures.cpp
    allocation_particles.cpp
  )
  target_link_libraries(emrys_filter_allocation_tests PRIVATE
    EmrysFilter::EmrysFilter
    GTest::gtest_main
  )
  target_include_directories(emrys_filter_allocation_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_definitions(emrys_filter_allocation_tests PRIVATE EIGEN_RUNTIME_NO_MALLOC)
  target_compile_options(emrys_filter_allocation_tests PRIVATE
    ${EMRYS_FILTER_WARNINGS}
    $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>
  )

  gtest_discover_tests(emrys_filter_allocation_tests)
endif()

# An EMRYS_FILTER_ASSERT override changes the body of every inline function that asserts, which a
# program's translation units must agree on, so the test that defines one is a program of its own.
if(EMRYS_FILTER_TEST_SHARD_distributions)
  add_executable(emrys_filter_assert_override_tests
    assert_override.cpp
  )
  target_link_libraries(emrys_filter_assert_override_tests PRIVATE
    EmrysFilter::EmrysFilter
    GTest::gtest_main
  )
  target_compile_options(emrys_filter_assert_override_tests PRIVATE
    ${EMRYS_FILTER_WARNINGS}
  )

  gtest_discover_tests(emrys_filter_assert_override_tests)
endif()

# The negative compile tests [coverage]. Each `#if defined(CASE)` block of these files is a misuse
# that must fail to compile with the static_assert or deleted function its comment names. With
# Clang, each file is one test, compile_errors.<area>, run by compile_errors_verify.cmake: one compile
# of every case with -verify, and alone only a case whose diagnostic that compile did not show. With
# GCC and MSVC, which have no -verify, each case is a test of its own, run by compile_errors.cmake
# with the file's compile command and CASE defined. Without a case each file compiles, as the target
# emrys_filter_compile_errors, which checks what its cases share, and a test compiles again only when
# that object has been rebuilt since it last passed [check-stages]. tools/check_compile_errors.py
# checks that every compile error the headers claim has a case. They are opt-in, with
# EMRYS_FILTER_TEST_COMPILE_ERRORS, which the clang, gcc, and msvc presets set. The target is not part
# of the default build, and those presets' test runs leave the cases out (label compile_error): the
# <compiler>-compile-errors workflows build the target and run them, since a case checks a compiler's
# result, which no sanitizer or coverage flag changes.
if(EMRYS_FILTER_TEST_COMPILE_ERRORS)
  set(EMRYS_FILTER_COMPILE_ERRORS_VERIFY OFF)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "GNU")
    find_package(Python3 3.10 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      set(EMRYS_FILTER_COMPILE_ERRORS_VERIFY ON)
    else()
      message(STATUS "No Python 3.10 or newer: Clang runs each negative compile test alone")
    endif()
  endif()
  set(EMRYS_FILTER_COMPILE_ERROR_SOURCES
    Spaces/compile_errors.cpp
    Distributions/compile_errors.cpp
    Models/compile_errors.cpp
    Filters/compile_errors.cpp
  )
  add_library(emrys_filter_compile_errors OBJECT EXCLUDE_FROM_ALL ${EMRYS_FILTER_COMPILE_ERROR_SOURCES})
  target_link_libraries(emrys_filter_compile_errors PRIVATE EmrysFilter::EmrysFilter)
  target_compile_options(emrys_filter_compile_errors PRIVATE
    ${EMRYS_FILTER_WARNINGS}
  )
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${EMRYS_FILTER_COMPILE_ERROR_SOURCES})
  foreach(source IN LISTS EMRYS_FILTER_COMPILE_ERROR_SOURCES)
    cmake_path(REMOVE_EXTENSION source OUTPUT_VARIABLE prefix)
    string(REPLACE "/" "." prefix "${prefix}")
    string(REPLACE "." "\\." pattern "/${source}.")
    set(object "$<FILTER:$<TARGET_OBJECTS:emrys_filter_compile_errors>,INCLUDE,${pattern}>")
    if(EMRYS_FILTER_COMPILE_ERRORS_VERIFY)
      cmake_path(GET source PARENT_PATH area)
      add_test(NAME compile_errors.${area}
        COMMAND ${CMAKE_COMMAND}
          -DCOMMANDS=${CMAKE_BINARY_DIR}/compile_commands.json
          -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/${source}
          -DPYTHON=${Python3_EXECUTABLE}
          -DINCLUDE=${PROJECT_SOURCE_DIR}/include
          -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/compile_errors/${prefix}.verify.cpp
          "-DOBJECT=${object}"
          -DSTAMP=${CMAKE_CURRENT_BINARY_DIR}/compile_errors/${prefix}.passed
          -P ${CMAKE_CURRENT_SOURCE_DIR}/compile_errors_verify.cmake
      )
      # The compile of every case of a file takes up to three test translation units' memory, so
      # it counts as four of the test presets' eight jobs: two compile at once.
      set_tests_properties(compile_errors.${area} PROPERTIES LABELS compile_error PROCESSORS 4)
      continue()
    endif()
    # Only the openings are kept, since a bracket in a comment would join list elements.
    file(READ ${source} text)
    string(REGEX MATCHALL "\n#if defined\\([A-Za-z_0-9]+\\)" openings "${text}")
    foreach(opening IN LISTS openings)
      string(REGEX MATCH "defined\\(([A-Za-z_0-9]+)\\)" _ "${opening}")
      add_test(NAME ${prefix}.${CMAKE_MATCH_1}
        COMMAND ${CMAKE_COMMAND}
          -DCOMMANDS=${CMAKE_BINARY_DIR}/compile_commands.json
          -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/${source}
          -DCASE=${CMAKE_MATCH_1}
          "-DSYNTAX_ONLY=$<IF:$<STREQUAL:${CMAKE_CXX_COMPILER_FRONTEND_VARIANT},MSVC>,/Zs,-fsyntax-only>"
          "-DOBJECT=${object}"
          -DSTAMP=${CMAKE_CURRENT_BINARY_DIR}/compile_errors/${prefix}.${CMAKE_MATCH_1}.passed
          -P ${CMAKE_CURRENT_SOURCE_DIR}/compile_errors.cmake
      )
      # A case is a compile and takes a test translation unit's memory, so it counts as two of the
      # test presets' eight jobs: four compile at once.
      set_tests_properties(${prefix}.${CMAKE_MATCH_1} PROPERTIES LABELS compile_error PROCESSORS 2)
    endforeach()
  endforeach()
endif()
