CXX = g++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra -Werror -pedantic
CPPFLAGS = -Iinclude $(shell pkg-config --cflags opencv4)
LDLIBS = $(shell pkg-config --libs opencv4)

SRC = $(filter-out src/verify.cpp,$(wildcard src/*.cpp))
OBJ = $(patsubst src/%.cpp,build/%.o,$(SRC))
DEP = $(OBJ:.o=.d) build/verify.d

all: build/search

build/search: $(OBJ)
	$(CXX) $(OBJ) -o $@ $(LDLIBS)

build/verify: $(filter-out build/main.o,$(OBJ)) build/verify.o
	$(CXX) $^ -o $@ $(LDLIBS)

build/%.o: src/%.cpp
	mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

clean:
	rm -rf build

-include $(DEP)

.PHONY: all clean
