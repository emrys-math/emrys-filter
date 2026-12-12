# The user's pages in docs/, which docs/usage.md lists: what the install puts in
# share/EmrysFilter/docs and what tools/install_skills.cmake copies into each skill's references/.
# The top-level CMakeLists.txt and tools/install_skills.cmake include this file, which an install
# holds in share/EmrysFilter/cmake, so that a page added to docs/usage.md is added here once.
set(EMRYS_FILTER_USER_PAGES
  usage.md
  install.md
  choosing.md
  patterns.md
  spaces.md
  process-models.md
  measurement-models.md
  filters.md
  checking.md
  trust.md
  linearizing-about.md
  considering.md
  recursions.md
  sigma-points.md
)
