# The compile command of a negative compile test [coverage], included by compile_errors.cmake and
# compile_errors_verify.cmake.
#
# compile_errors_command(<compile_commands.json> <source> <arguments variable> <directory variable>)
#
# Sets the arguments variable to the build's compile command for <source>, from compile_commands.json,
# without <source> itself and without what writes a file: the object, its dependency file, and its
# PDB. The flags, definitions, and include directories are a test's. Sets the directory variable to
# the directory the command runs in.

function(compile_errors_command commands_file source arguments_variable directory_variable)
  file(READ "${commands_file}" commands)
  string(JSON count LENGTH "${commands}")
  math(EXPR last "${count} - 1")
  file(REAL_PATH "${source}" source)
  set(command "")
  foreach(index RANGE ${last})
    string(JSON file GET "${commands}" ${index} file)
    file(REAL_PATH "${file}" file)
    if(file STREQUAL source)
      string(JSON command GET "${commands}" ${index} command)
      string(JSON directory GET "${commands}" ${index} directory)
      break()
    endif()
  endforeach()
  if(command STREQUAL "")
    message(FATAL_ERROR "${source} is not in ${commands_file}")
  endif()

  separate_arguments(arguments NATIVE_COMMAND "${command}")
  set(compile "")
  set(skip OFF)
  foreach(argument IN LISTS arguments)
    if(skip)
      set(skip OFF)
    elseif(argument MATCHES "^-(o|MF|MT|MQ)$")
      set(skip ON)
    elseif(argument MATCHES "^(-c|-MD|-MMD|/showIncludes)$" OR argument MATCHES "^[-/](Fo|Fd)")
    elseif(NOT argument MATCHES "^[-@]")
      # The source itself, which the caller places; an MSVC flag such as /W4, or another operand, is kept.
      cmake_path(ABSOLUTE_PATH argument BASE_DIRECTORY "${directory}" OUTPUT_VARIABLE operand)
      if(EXISTS "${operand}")
        file(REAL_PATH "${operand}" operand)
      endif()
      if(NOT operand STREQUAL source)
        list(APPEND compile "${argument}")
      endif()
    else()
      list(APPEND compile "${argument}")
    endif()
  endforeach()
  set(${arguments_variable} "${compile}" PARENT_SCOPE)
  set(${directory_variable} "${directory}" PARENT_SCOPE)
endfunction()
