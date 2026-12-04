Public headers of the qwen4_moe kernels and host helpers (docs/qwen4moe-plan.md). Layout contract in
src/model/qwen4moe/CMakeLists.txt: `kernels/*.hip`, `host/*.cpp`, and the headers in this directory are
picked up by glob; do not edit the CMake files to add one.
