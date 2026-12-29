cmake_minimum_required(VERSION 3.13)
project(fcitx5-dll VERSION 2.2.0 LANGUAGES C CXX)

set(REQUIRED_FCITX_VERSION 5.1.12)
option(ENABLE_TEST "Build Test" On)
option(ENABLE_ZENZ "Build with llama.cpp, to order candidates with a zenz model too" On)
option(ENABLE_WINDOW_TEXT "Build with libatspi, to read the text the active window shows" On)

include(FeatureSummary)
include(GNUInstallDirs)

find_package(PkgConfig REQUIRED)
find_package(Gettext REQUIRED)
find_package(Fcitx5Core ${REQUIRED_FCITX_VERSION} REQUIRED)
# The C++ side never includes libskk headers; only link flags are needed.
pkg_check_modules(LIBSKK REQUIRED libskk gobject-2.0 glib-2.0)
find_program(CARGO cargo REQUIRED)
if (ENABLE_TEST)
  find_package(Fcitx5Module REQUIRED COMPONENTS TestFrontend)
endif()

include("${FCITX_INSTALL_CMAKECONFIG_DIR}/Fcitx5Utils/Fcitx5CompilerSettings.cmake")

set(SKK_PATH "/usr/share/skk" CACHE STRING "Directory that contains SKK-JISYO.L")

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_definitions(-DFCITX_GETTEXT_DOMAIN=\"fcitx5-dll\" -D_GNU_SOURCE)
fcitx5_add_i18n_definition()

# Rust core: rust/ builds libdll.a and dll-train.
if (CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(CARGO_PROFILE_DIR debug)
  set(CARGO_PROFILE_FLAG "")
else()
  set(CARGO_PROFILE_DIR release)
  set(CARGO_PROFILE_FLAG --release)
endif()
set(CARGO_TARGET_DIR "${CMAKE_BINARY_DIR}/cargo")
set(DLL_FEATURES "")
if (ENABLE_ZENZ)
  list(APPEND DLL_FEATURES zenz)
endif()
if (ENABLE_WINDOW_TEXT)
  pkg_check_modules(ATSPI REQUIRED atspi-2)
  list(APPEND DLL_FEATURES window)
endif()
if (DLL_FEATURES)
  string(REPLACE ";" "," DLL_FEATURES_ARG "${DLL_FEATURES}")
  set(CARGO_FEATURES --features ${DLL_FEATURES_ARG})
else()
  set(CARGO_FEATURES "")
endif()
set(DLL_CORE_LIB "${CARGO_TARGET_DIR}/${CARGO_PROFILE_DIR}/libdll.a")
set(DLL_TRAIN_BIN "${CARGO_TARGET_DIR}/${CARGO_PROFILE_DIR}/dll-train")
set(DLL_CORPUS_BIN "${CARGO_TARGET_DIR}/${CARGO_PROFILE_DIR}/dll-corpus")
set(DLL_WORDS_BIN "${CARGO_TARGET_DIR}/${CARGO_PROFILE_DIR}/dll-words")
file(GLOB_RECURSE DLL_CORE_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_SOURCE_DIR}/rust/src/*.rs")
add_custom_command(
  OUTPUT "${DLL_CORE_LIB}" "${DLL_TRAIN_BIN}" "${DLL_CORPUS_BIN}" "${DLL_WORDS_BIN}"
  COMMAND ${CMAKE_COMMAND} -E env CARGO_TARGET_DIR=${CARGO_TARGET_DIR}
          ${CARGO} build ${CARGO_PROFILE_FLAG} --locked ${CARGO_FEATURES}
          --manifest-path "${CMAKE_SOURCE_DIR}/rust/Cargo.toml"
  DEPENDS ${DLL_CORE_SOURCES} "${CMAKE_SOURCE_DIR}/rust/Cargo.toml"
          "${CMAKE_SOURCE_DIR}/rust/build.rs"
  COMMENT "Building the Rust core with cargo"
  VERBATIM)
add_custom_target(dll-core DEPENDS "${DLL_CORE_LIB}" "${DLL_TRAIN_BIN}" "${DLL_CORPUS_BIN}" "${DLL_WORDS_BIN}")
add_library(DllCore STATIC IMPORTED GLOBAL)
set_target_properties(DllCore PROPERTIES IMPORTED_LOCATION "${DLL_CORE_LIB}")
add_dependencies(DllCore dll-core)
set_target_properties(DllCore PROPERTIES INTERFACE_LINK_LIBRARIES "${LIBSKK_LINK_LIBRARIES};${ATSPI_LINK_LIBRARIES};${CMAKE_DL_LIBS};pthread;m")

add_subdirectory(po)
add_subdirectory(src)

install(PROGRAMS "${DLL_TRAIN_BIN}" "${DLL_CORPUS_BIN}" "${DLL_WORDS_BIN}" DESTINATION "${CMAKE_INSTALL_BINDIR}")

if (ENABLE_TEST)
  enable_testing()
  add_subdirectory(test)
  add_test(NAME rust-core
    COMMAND ${CMAKE_COMMAND} -E env CARGO_TARGET_DIR=${CARGO_TARGET_DIR}
            ${CARGO} test --locked ${CARGO_FEATURES}
            --manifest-path "${CMAKE_SOURCE_DIR}/rust/Cargo.toml"
            -- --test-threads=1)
endif()

feature_summary(WHAT ALL FATAL_ON_MISSING_REQUIRED_PACKAGES)
