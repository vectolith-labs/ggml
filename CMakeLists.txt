cmake_minimum_required(VERSION 3.16)
project(tensor LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(tensor STATIC src/tensor.cpp)
target_include_directories(tensor PUBLIC include)
target_link_libraries(tensor PUBLIC m)
target_compile_options(tensor PRIVATE -Wall -Wextra -Wpedantic)

add_executable(test_tensor tests/test_tensor.cpp)
target_link_libraries(test_tensor PRIVATE tensor m)

add_executable(train_mlp examples/train_mlp.cpp)
target_link_libraries(train_mlp PRIVATE tensor m)

enable_testing()
add_test(NAME tensor_unit_tests COMMAND test_tensor)
