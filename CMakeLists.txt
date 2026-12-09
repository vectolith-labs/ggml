cmake_minimum_required(VERSION 3.16)
project(tensor C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_library(tensor STATIC src/tensor.c)
target_include_directories(tensor PUBLIC include)
target_link_libraries(tensor PUBLIC m)
target_compile_options(tensor PRIVATE -Wall -Wextra -Wpedantic)

add_executable(test_tensor tests/test_tensor.c)
target_link_libraries(test_tensor PRIVATE tensor m)

add_executable(train_mlp examples/train_mlp.c)
target_link_libraries(train_mlp PRIVATE tensor m)

enable_testing()
add_test(NAME tensor_unit_tests COMMAND test_tensor)
