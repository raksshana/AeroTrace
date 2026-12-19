cmake_minimum_required(VERSION 3.20)
project(aerotrace VERSION 0.1.0 LANGUAGES CXX)

# C++ implementation of the AeroTrace 2D estimators (dead reckoning, plain
# Kalman filter, bias-estimating Kalman filter). It is an independent port of
# the Python reference in python/aerotrace/estimation, which is used to verify
# it (see tests/python/test_cpp_crosscheck.py).

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(AEROTRACE_BUILD_TESTS "Build the GoogleTest unit tests" ON)

include(FetchContent)

# --- Eigen 3.4.0 (header-only). Pinned by SHA-256. Its own CMake project is
# --- not configured (SOURCE_SUBDIR points nowhere); we only need the headers.
FetchContent_Declare(
  eigen
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
  URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
  SOURCE_SUBDIR do-not-configure
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(eigen)
add_library(eigen_headers INTERFACE)
target_include_directories(eigen_headers SYSTEM INTERFACE ${eigen_SOURCE_DIR})

# --- Core library ----------------------------------------------------------
add_library(aerotrace_core
  src/models.cpp
  src/io.cpp
)
target_include_directories(aerotrace_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aerotrace_core PUBLIC eigen_headers)

set(AEROTRACE_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)
target_compile_options(aerotrace_core PRIVATE ${AEROTRACE_WARNINGS})

# --- Replay executable -----------------------------------------------------
add_executable(aerotrace_replay src/replay_main.cpp)
target_link_libraries(aerotrace_replay PRIVATE aerotrace_core)
target_compile_options(aerotrace_replay PRIVATE ${AEROTRACE_WARNINGS})

# --- Unit tests ------------------------------------------------------------
if(AEROTRACE_BUILD_TESTS)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  add_executable(aerotrace_tests
    tests/cpp/test_models.cpp
    tests/cpp/test_linear_kf.cpp
    tests/cpp/test_replay.cpp
    tests/cpp/test_io.cpp
  )
  target_link_libraries(aerotrace_tests PRIVATE aerotrace_core GTest::gtest_main)
  target_compile_options(aerotrace_tests PRIVATE ${AEROTRACE_WARNINGS})
  include(GoogleTest)
  gtest_discover_tests(aerotrace_tests)
endif()
