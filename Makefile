CXX     ?= c++
CXXFLAGS ?= -O2 -std=c++20 -Wall -Wextra -Wpedantic
INCLUDES = -Iinclude

SRC   = src/blud.cpp
TESTS = tests/test_blud.cpp
EXAMPLES = examples/train_mlp.cpp

all: libblud.a test train

libblud.a: $(SRC) include/blud.hpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $(SRC) -o blud.o
	ar rcs $@ blud.o

test: libblud.a $(TESTS)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(TESTS) libblud.a -o test_blud
	./test_blud

train: libblud.a $(EXAMPLES)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(EXAMPLES) libblud.a -o train_mlp

clean:
	rm -f libblud.a blud.o test_blud train_mlp

.PHONY: all test train clean
