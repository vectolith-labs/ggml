cmake_minimum_required(VERSION 3.16)
project(blud LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(blud STATIC src/blud.cpp)
target_include_directories(blud PUBLIC include)
target_compile_options(blud PRIVATE -Wall -Wextra -Wpedantic)

add_executable(test_blud tests/test_blud.cpp)
target_link_libraries(test_blud PRIVATE blud)

add_executable(train_mlp examples/train_mlp.cpp)
target_link_libraries(train_mlp PRIVATE blud)

enable_testing()
add_test(NAME blud_unit_tests COMMAND test_blud)
