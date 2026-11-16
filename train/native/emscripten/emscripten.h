// Native stand-in for emscripten.h so core/deadweight.cc builds as a shared library for training.
#pragma once
#define EMSCRIPTEN_KEEPALIVE __attribute__((visibility("default")))
