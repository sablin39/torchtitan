# Third-party dependencies

## CUTLASS

[NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass) is available for future
CUDA C++ kernels. The submodule is pinned to the official stable `v4.6.2`
release, commit `6c65a175668952f09bcbf66cb97a8de1b734b4a0`.
No current TorchTitan training component requires it.

Clone or initialize it after checkout:

```bash
git clone --recurse-submodules https://github.com/pytorch/torchtitan.git
# Or, in an existing checkout:
git submodule update --init --depth 1 third_party/cutlass
```

For CUDA C++ code, add these include paths relative to the repository root:

- `third_party/cutlass/include`
- `third_party/cutlass/tools/util/include`

The library is header-only for this use; do not add its examples, profiler,
or test suite to the default TorchTitan build. Verify a host-side include with:

```bash
printf '#include <cutlass/version.h>\nint main() { return cutlass::getVersionMajor() == 4 ? 0 : 1; }\n' \
  | g++ -std=c++17 -I third_party/cutlass/include -x c++ - -o /tmp/cutlass_version
/tmp/cutlass_version
```

The upstream [README](cutlass/README.md) covers CUDA architecture selection and
the optional CuTe DSL. The C++ headers use the BSD-3-Clause license in
`cutlass/LICENSE.txt`; the Python `CuTeDSL` directory has the separate NVIDIA
EULA in `cutlass/python/CuTeDSL/EULA.txt`. Check the applicable terms when using
or distributing that Python package.
