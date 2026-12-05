CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra

sim: main.cpp cache.h policy.h trace.h
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

.PHONY: run
run: sim
	./sim ../traces/*.trace
