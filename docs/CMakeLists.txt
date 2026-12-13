# The reference documentation: Doxygen over every header. `cmake --build <dir>
# --target docs` writes HTML to <dir>/docs/html and the warnings to <dir>/docs/warnings.txt.
#
# With EMRYS_FILTER_DOCS_INTERNALS on, the default, it is the maintainer's reference: private
# members, anonymous namespaces, and the `internal` namespace are included, since it is for reading
# the library, not only using it, and its XML is what tools/check_policies.py and tools/coverage.py
# read. Off, it is the published reference on GitHub Pages (.github/workflows/pages.yml): the
# public API alone.

find_package(Doxygen REQUIRED)

# The comments use their first sentence as the brief and describe parameters in prose, so the
# brief is automatic and a missing \param is not a warning.
set(DOXYGEN_PROJECT_NAME "${PROJECT_NAME}")
# The version is the checkout's `git describe --tags`: v0.2.0 at that release's tag, and
# v0.2.0-<commits since>-g<hash> on dev after it, so a reference built from dev does not carry the
# number of the release before it. A checkout without the tags, such as a shallow clone, or no git
# at all, as in a release's archive, gives the project's version. It is read when the build is
# configured, so a build directory reconfigured after a commit shows the new one.
set(emrysFilterDocsVersion "${PROJECT_VERSION}")
find_package(Git QUIET)
if(Git_FOUND)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" describe --tags --match "v[0-9]*"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    OUTPUT_VARIABLE emrysFilterDescribe
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE emrysFilterDescribeResult
    ERROR_QUIET)
  if(emrysFilterDescribeResult EQUAL 0 AND NOT emrysFilterDescribe STREQUAL "")
    set(emrysFilterDocsVersion "${emrysFilterDescribe}")
  endif()
endif()
set(DOXYGEN_PROJECT_NUMBER "${emrysFilterDocsVersion}")
# No subtitle under the name: the logo and the version are beside it. Left unset, FindDoxygen
# would make the DESCRIPTION of project() the subtitle.
set(DOXYGEN_PROJECT_BRIEF "")
# The logo of Emrys Applied Mathematics on the dark theme's page color, beside the name, and the
# browser's icon for the site.
set(DOXYGEN_PROJECT_LOGO "${CMAKE_CURRENT_SOURCE_DIR}/reference/logo.png")
set(DOXYGEN_PROJECT_ICON "${CMAKE_CURRENT_SOURCE_DIR}/reference/icon.png")
# A header is named from include/, as it is included, and a page of docs/ from the repository's
# root, which also names the page's HTML file, so that file's name does not hold the path of the
# machine that built it.
set(DOXYGEN_STRIP_FROM_PATH "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}")
set(DOXYGEN_STRIP_FROM_INC_PATH "${PROJECT_SOURCE_DIR}/include")
set(DOXYGEN_FILE_PATTERNS *.h *.md)
set(DOXYGEN_RECURSIVE YES)
set(DOXYGEN_EXTRACT_ALL NO)
set(DOXYGEN_EXTRACT_STATIC YES)
if(EMRYS_FILTER_DOCS_INTERNALS)
  set(DOXYGEN_EXTRACT_PRIVATE YES)
  set(DOXYGEN_EXTRACT_ANON_NSPACES YES)
  set(DOXYGEN_INTERNAL_DOCS YES)
  # The \if maintainer text of docs/reference/about.md.
  set(DOXYGEN_ENABLED_SECTIONS maintainer)
else()
  set(DOXYGEN_EXTRACT_PRIVATE NO)
  set(DOXYGEN_EXTRACT_ANON_NSPACES NO)
  set(DOXYGEN_INTERNAL_DOCS NO)
  set(DOXYGEN_EXCLUDE_SYMBOLS internal Emrys::internal)
endif()
set(DOXYGEN_HIDE_UNDOC_MEMBERS NO)
set(DOXYGEN_JAVADOC_AUTOBRIEF YES)
set(DOXYGEN_BUILTIN_STL_SUPPORT YES)
set(DOXYGEN_MACRO_EXPANSION YES)
set(DOXYGEN_EXPAND_ONLY_PREDEF NO)
set(DOXYGEN_PREDEFINED "EMRYS_FILTER_NO_UNIQUE_ADDRESS=" "EMRYS_FILTER_ASSERT(x)=")
set(DOXYGEN_WARN_IF_UNDOCUMENTED YES)
set(DOXYGEN_WARN_IF_DOC_ERROR YES)
set(DOXYGEN_WARN_IF_INCOMPLETE_DOC YES)
set(DOXYGEN_WARN_NO_PARAMDOC NO)
set(DOXYGEN_WARN_LOGFILE "${CMAKE_CURRENT_BINARY_DIR}/warnings.txt")
# Every entity is documented, so a warning is a regression: the build fails after writing them all.
set(DOXYGEN_WARN_AS_ERROR FAIL_ON_WARNINGS)
set(DOXYGEN_QUIET YES)
set(DOXYGEN_GENERATE_HTML YES)
set(DOXYGEN_GENERATE_LATEX NO)
# The XML lists the entities that tools/coverage.py checks the tests instantiate [coverage].
set(DOXYGEN_GENERATE_XML YES)
set(DOXYGEN_HAVE_DOT NO)
set(DOXYGEN_USE_MATHJAX YES)
# The formulas use the AMS macros (\boxplus, \operatorname, \text, \tfrac, bmatrix), which MathJax
# typesets only with its ams package loaded; without it each shows "Undefined control sequence".
set(DOXYGEN_MATHJAX_VERSION MathJax_3)
set(DOXYGEN_MATHJAX_EXTENSIONS ams)
set(DOXYGEN_SOURCE_BROWSER NO)

# The pages' look is doxygen-awesome-css (MIT), fetched at a release and not copied into the
# repository. Each of its releases supports a range of Doxygen's, named in its release notes, so
# raise it together with the Doxygen that tools/install_doxygen.sh installs. This is its
# sidebar-only layout: the navigation tree at the left and no title bar above the page. The theme
# needs the tree, the index left on, the sidebar not full height, and Doxygen's light colors, over
# which it follows the reader's light or dark setting by itself.
FetchContent_Declare(doxygen_awesome_css
  URL https://github.com/jothepro/doxygen-awesome-css/archive/refs/tags/v2.5.0.tar.gz
  URL_HASH SHA256=959b6e9369a0f5c7c0a9beba34b18a02bc5e788e68f6733975908f133a784dd5
)
FetchContent_MakeAvailable(doxygen_awesome_css)
set(DOXYGEN_HTML_EXTRA_STYLESHEET
  "${doxygen_awesome_css_SOURCE_DIR}/doxygen-awesome.css"
  "${doxygen_awesome_css_SOURCE_DIR}/doxygen-awesome-sidebar-only.css"
  "${CMAKE_CURRENT_SOURCE_DIR}/reference/site.css")
set(DOXYGEN_GENERATE_TREEVIEW YES)
set(DOXYGEN_DISABLE_INDEX NO)
set(DOXYGEN_FULL_SIDEBAR NO)
set(DOXYGEN_HTML_COLORSTYLE LIGHT)
# The site opens with the README, the project's front page on GitHub too, so that a visitor from
# either reads the same first paragraph. docs/reference/about.md says what the reference holds.
set(DOXYGEN_USE_MDFILE_AS_MAINPAGE "${PROJECT_SOURCE_DIR}/README.md")

# The user's pages, which docs/usage.md lists by chapter, are pages of the reference too. They are
# written in the Markdown GitHub renders (docs/design/style.md, Documentation), and
# tools/doxygen_markdown_filter.py turns what Doxygen would read otherwise into what it reads:
# GitHub's math, the ids of pages and headings, the links that leave the reference, and the map's
# chapters, which become pages with the pages they list under them. A header names a page by its
# path, which tools/doxygen_header_filter.py turns into a reference to the page.
include("${PROJECT_SOURCE_DIR}/cmake/EmrysFilterUserPages.cmake")
list(TRANSFORM EMRYS_FILTER_USER_PAGES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/"
  OUTPUT_VARIABLE EMRYS_FILTER_USER_PAGE_FILES)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
# Doxygen runs the filter through the shell, with the file's name after it, once or more for every
# file, so Python starts without its site packages, which the filters don't import. On Windows the
# shell is cmd, which takes the first and last quotation marks off a command that begins with one,
# so there the command begins with `call`.
set(DOXYGEN_FILTER_PATTERNS)
foreach(filter IN ITEMS md=doxygen_markdown_filter h=doxygen_header_filter)
  string(REGEX MATCH "^[^=]+" extension "${filter}")
  string(REGEX REPLACE "^[^=]+=" "" script "${filter}")
  set(command "\\\"${Python3_EXECUTABLE}\\\" -S -E \\\"${PROJECT_SOURCE_DIR}/tools/${script}.py\\\"")
  if(CMAKE_HOST_WIN32)
    string(PREPEND command "call ")
  endif()
  list(APPEND DOXYGEN_FILTER_PATTERNS "*.${extension}=${command}")
endforeach()

doxygen_add_docs(docs
  "${PROJECT_SOURCE_DIR}/include/EmrysFilter"
  "${PROJECT_SOURCE_DIR}/README.md"
  "${CMAKE_CURRENT_SOURCE_DIR}/reference"
  ${EMRYS_FILTER_USER_PAGE_FILES}
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  COMMENT "Generating the reference documentation with Doxygen"
)

# A page names the library's types and functions without `Emrys::`, and Doxygen links a name in a
# Markdown page only when it is qualified, so tools/link_page_names.py links them in the HTML, from
# the XML's index of the same run.
add_custom_command(TARGET docs POST_BUILD
  COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/link_page_names.py"
    "${CMAKE_CURRENT_BINARY_DIR}/html" "${CMAKE_CURRENT_BINARY_DIR}/xml"
  COMMENT "Linking the names in the user's pages to the reference"
  VERBATIM
)

# The same pages as the Markdown they are written in, beside the HTML Doxygen wrote from them, with
# the example programs and llms.txt, the index of them an agent asks a site for: what an agent
# reads that has the published reference and neither the repository nor the installed skill.
add_custom_command(TARGET docs POST_BUILD
  COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/publish_markdown.py"
    "${CMAKE_CURRENT_BINARY_DIR}/html"
  COMMENT "Copying the user's pages as Markdown, and writing llms.txt"
  VERBATIM
)
