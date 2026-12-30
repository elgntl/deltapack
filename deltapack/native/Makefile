CXX ?= g++
# -fopenmp is optional: fall back cleanly if the toolchain lacks it.
CXXFLAGS ?= -O3 -march=native -std=c++17 -fPIC -Wall -Wextra -Wno-unused-function
OPENMP_FLAG := $(shell echo | $(CXX) -fopenmp -E - >/dev/null 2>&1 && echo -fopenmp)
CXXFLAGS += $(OPENMP_FLAG)
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    TARGET = libdeltapack_v4.dylib
    LDFLAGS = -dynamiclib
else
    TARGET = libdeltapack_v4.so
    LDFLAGS = -shared
endif
LDFLAGS += $(OPENMP_FLAG)

all: $(TARGET)

$(TARGET): v4core.cpp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $<

clean:
	rm -f libdeltapack_v4.so libdeltapack_v4.dylib

.PHONY: all clean
