CC      ?= cc
CFLAGS  ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
INCLUDES = -Iinclude
LDLIBS   = -lm

SRC   = src/tensor.c
TESTS = tests/test_tensor.c
EXAMPLES = examples/train_mlp.c

all: libtensor.a test train

libtensor.a: $(SRC) include/tensor.h
	$(CC) $(CFLAGS) $(INCLUDES) -c $(SRC) -o tensor.o
	ar rcs $@ tensor.o

test: libtensor.a $(TESTS)
	$(CC) $(CFLAGS) $(INCLUDES) $(TESTS) libtensor.a $(LDLIBS) -o test_tensor
	./test_tensor

train: libtensor.a $(EXAMPLES)
	$(CC) $(CFLAGS) $(INCLUDES) $(EXAMPLES) libtensor.a $(LDLIBS) -o train_mlp

clean:
	rm -f libtensor.a tensor.o test_tensor train_mlp

.PHONY: all test train clean
