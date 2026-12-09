CXX     ?= c++
CXXFLAGS ?= -O2 -std=c++20 -Wall -Wextra -Wpedantic
INCLUDES = -Iinclude
LDLIBS   = -lm

SRC   = src/tensor.cpp
TESTS = tests/test_tensor.cpp
EXAMPLES = examples/train_mlp.cpp

all: libtensor.a test train

libtensor.a: $(SRC) include/tensor.hpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $(SRC) -o tensor.o
	ar rcs $@ tensor.o

test: libtensor.a $(TESTS)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(TESTS) libtensor.a $(LDLIBS) -o test_tensor
	./test_tensor

train: libtensor.a $(EXAMPLES)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(EXAMPLES) libtensor.a $(LDLIBS) -o train_mlp

clean:
	rm -f libtensor.a tensor.o test_tensor train_mlp

.PHONY: all test train clean
