# Runs every negative compile test [coverage] of one file in one compile, with Clang's -verify
# [check-stages].
#
#   cmake -DCOMMANDS=<compile_commands.json> -DSOURCE=<compile_errors.cpp> -DPYTHON=<interpreter>
#         -DINCLUDE=<the library's include directory> -DOUTPUT=<generated .cpp>
#         -DOBJECT=<SOURCE's object file> -DSTAMP=<file> -P compile_errors_verify.cmake
#
# compile_errors_verify.py writes OUTPUT: every case of SOURCE, each in a namespace of its own, with
# the -verify directive its claim makes. OUTPUT compiles with SOURCE's compile command and -verify,
# which ignores every diagnostic but those the directives name and fails when one is not seen, so a
# case passes as it does alone: when its claim's diagnostic appears. A failed instantiation is
# diagnosed once, so a case that fails where another already failed shows no diagnostic of its own;
# each case whose directive was not seen runs alone, by compile_errors.cmake, and the test passes when
# each of those passes there.
#
# The test writes STAMP when it passes, and passes again without compiling while STAMP is newer than
# OBJECT, SOURCE, and the scripts, as a case of compile_errors.cmake does.

set(scripts
  "${CMAKE_CURRENT_LIST_FILE}"
  "${CMAKE_CURRENT_LIST_DIR}/compile_errors_verify.py"
  "${CMAKE_CURRENT_LIST_DIR}/compile_errors.cmake"
  "${CMAKE_CURRENT_LIST_DIR}/compile_errors_command.cmake"
)
if(EXISTS "${STAMP}" AND NOT "${OBJECT}" IS_NEWER_THAN "${STAMP}" AND NOT "${SOURCE}" IS_NEWER_THAN "${STAMP}")
  set(fresh ON)
  foreach(script IN LISTS scripts)
    if("${script}" IS_NEWER_THAN "${STAMP}")
      set(fresh OFF)
    endif()
  endforeach()
  if(fresh)
    message(STATUS "${SOURCE} passed when last compiled, and nothing it depends on has changed")
    return()
  endif()
endif()
file(REMOVE "${STAMP}")

execute_process(
  COMMAND "${PYTHON}" "${CMAKE_CURRENT_LIST_DIR}/compile_errors_verify.py" "${SOURCE}" "${INCLUDE}" "${OUTPUT}"
  RESULT_VARIABLE result
)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "compile_errors_verify.py could not write ${OUTPUT}")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/compile_errors_command.cmake")
compile_errors_command("${COMMANDS}" "${SOURCE}" compile directory)
execute_process(
  COMMAND ${compile} -fsyntax-only -ferror-limit=0 -Xclang -verify
          -Xclang -verify-ignore-unexpected=error,note,warning "${OUTPUT}"
  WORKING_DIRECTORY "${directory}"
  RESULT_VARIABLE result
  OUTPUT_VARIABLE output
  ERROR_VARIABLE output
)
if(result EQUAL 0)
  file(WRITE "${STAMP}" "")
  return()
endif()

# -verify reports each directive not seen as `(directive at <OUTPUT>:<line>)`; any other error is
# the compile's own, such as a directive -verify cannot read.
string(REGEX REPLACE "\n$" "" lines "${output}")
string(REPLACE ";" "," lines "${lines}")
string(REPLACE "\n" ";" lines "${lines}")
set(unseen "")
foreach(line IN LISTS lines)
  if(line MATCHES "\\(directive at .*:([0-9]+)\\)")
    list(APPEND unseen ${CMAKE_MATCH_1})
  elseif(line MATCHES "error:" AND NOT line MATCHES "diagnostics expected but not seen")
    message(FATAL_ERROR "${OUTPUT} did not compile as a -verify test:\n${output}")
  endif()
endforeach()
if(unseen STREQUAL "")
  message(FATAL_ERROR "${OUTPUT} failed without naming a directive:\n${output}")
endif()

cmake_path(REPLACE_EXTENSION OUTPUT LAST_ONLY .cases OUTPUT_VARIABLE map_file)
file(STRINGS "${map_file}" map)
set(cases "")
foreach(line IN LISTS unseen)
  set(case "")
  foreach(entry IN LISTS map)
    if(entry MATCHES "^${line} (.+)$")
      set(case "${CMAKE_MATCH_1}")
    endif()
  endforeach()
  if(case STREQUAL "")
    message(FATAL_ERROR "${OUTPUT}:${line} is the directive of no case:\n${output}")
  endif()
  list(APPEND cases "${case}")
endforeach()
list(REMOVE_DUPLICATES cases)

cmake_path(GET OUTPUT PARENT_PATH stamps)
set(failed "")
foreach(case IN LISTS cases)
  execute_process(
    COMMAND "${CMAKE_COMMAND}" "-DCOMMANDS=${COMMANDS}" "-DSOURCE=${SOURCE}" "-DCASE=${case}"
            -DSYNTAX_ONLY=-fsyntax-only "-DOBJECT=${OBJECT}" "-DSTAMP=${stamps}/${case}.passed"
            -P "${CMAKE_CURRENT_LIST_DIR}/compile_errors.cmake"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE alone
    ERROR_VARIABLE alone
  )
  if(result EQUAL 0)
    message(STATUS "${case} shows no diagnostic of its own among the others, and passes alone")
  else()
    list(APPEND failed "${case}")
    message(STATUS "${alone}")
  endif()
endforeach()
if(failed)
  string(REPLACE ";" ", " failed "${failed}")
  message(FATAL_ERROR "cases that fail: ${failed}")
endif()
file(WRITE "${STAMP}" "")
