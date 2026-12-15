#!/bin/bash
# Build qsa_churn against the llama-inkling2 build tree (same flags/libs as llama-eval-callback).
L=${LLAMA:-/home/server/llama-inkling2}; B=$L/build; D=$(dirname "$0")
mkdir -p $D/build
c++ -O2 -std=c++17 -DGGML_USE_CPU -DGGML_USE_VULKAN -I$L/common -I$L/vendor -I$L/include -I$L/ggml/include \
  $D/qsa_churn.cpp -o $D/build/qsa_churn \
  $B/common/libllama-common.a $B/src/libllama.a $B/ggml/src/libggml.a -ldl $B/ggml/src/libggml-cpu.a \
  $B/ggml/src/ggml-vulkan/libggml-vulkan.a $B/ggml/src/libggml-base.a /usr/lib/libgomp.so -lpthread -lm \
  /usr/lib/libvulkan.so $B/common/libllama-common-base.a $B/vendor/cpp-httplib/libcpp-httplib.a -lssl -lcrypto
