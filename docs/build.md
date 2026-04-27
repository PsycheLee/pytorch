# torch_npu build

## Common commands

Build a wheel:

```bash
python setup.py build bdist_wheel
```

Editable development install:

```bash
python -m pip install --no-build-isolation -v -e .
```

Install without editable mode:

```bash
python -m pip install --no-build-isolation -v .
```

Run CMake configure only:

```bash
CMAKE_ONLY=1 python -m pip install --no-build-isolation -v -e .
```

Force CMake to configure again:

```bash
CMAKE_FRESH=1 python -m pip install --no-build-isolation -v -e .
```

The default build reuses `build/CMakeCache.txt` and `build/build.ninja` when they
exist. Code generation is a CMake build target and reruns when its scripts,
templates, or yaml inputs change.

## Environment variables

`_GLIBCXX_USE_CXX11_ABI`
: Sets the libstdc++ ABI used by C++ compilation. `1` enables the new ABI. `0`
  uses the old ABI.

`_ABI_VERSION`
: Passes `-fabi-version=<value>` to CMake builds when set.

`DEBUG`
: When set to `ON`, `1`, `YES`, `TRUE`, or `Y`, builds with
  `CMAKE_BUILD_TYPE=Debug`.

`REL_WITH_DEB_INFO`
: When set to `ON`, `1`, `YES`, `TRUE`, or `Y`, builds with
  `CMAKE_BUILD_TYPE=RelWithDebInfo`.

`CMAKE_BUILD_TYPE`
: Overrides `DEBUG` and `REL_WITH_DEB_INFO`. Defaults to `Release`.

`CMAKE_FRESH`
: When truthy, removes stale CMake configuration files before configure.

`CMAKE_ONLY`
: When truthy, runs configure and exits before compilation.

`CMAKE_GENERATOR`
: Selects the CMake generator. `Ninja` is used automatically when available.

`USE_NINJA`
: Set to `0`, `OFF`, `NO`, `FALSE`, or `N` to disable automatic Ninja use.

`MAX_JOBS`
: Controls build parallelism. Ninja chooses parallelism itself when this is not
  set.

`DISABLE_INSTALL_TORCHAIR`
: Set to `TRUE` to skip building and packaging `third_party/torchair`.

`DISABLE_RPC_FRAMEWORK`
: Set to `TRUE` to skip Tensorpipe/RPC support.

`ENABLE_LTO`
: Set to `TRUE` to enable LTO. The current CMake logic supports this only with
  Clang.

`PGO_MODE`
: `1` enables profile generation. `2` enables profile use from
  `default.profdata`. The current CMake logic supports this only with Clang.

`AUDITWHEEL_PLAT`
: Enables manylinux wheel repair when it matches a supported manylinux tag.

`BUILD_WITHOUT_SHA`
: When set, omits the git sha suffix from `torch_npu.__version__`.

`TORCH_NPU_PACKAGE_NAME`
: Overrides the Python package distribution name. Defaults to `torch_npu`.

`ACLNN_EXTENSION_SWITCH`
: Enables ACLNN extension codegen paths.

`ACLNN_EXTENSION_PATH`
: Root path used with `ACLNN_EXTENSION_SWITCH`.

`TORCH_DEVICE_BACKEND_AUTOLOAD`
: `setup.py` forces this to `0` while building to avoid circular imports.
