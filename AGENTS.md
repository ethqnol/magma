# Agent Guidelines for Magma

Instructions for AI coding agents contributing to Magma. Also read [`README.md`](./README.md) and [`pixi.toml`](./pixi.toml) before making changes.

---

## 1. Recommended Skills

Before writing or editing Mojo code, pull Modular's official Mojo agent skills from [`modular/skills`](https://github.com/modular/skills) so syntax, ownership patterns, and standard library imports match Mojo 1.x:

- **`mojo-syntax`** *(strongly recommended for all code edits)*: Modern Mojo syntax, lifetimes/ownership conventions, and anti-pattern fixes.
- **`mojo-python-interop`**: When working on `magma/utils/tensor_creation_utils.mojo`, `magma/utils/onnx_utils.mojo`, or PyTorch/NumPy parity tests under `tests/python/`.
- **`mojo-gpu-fundamentals`**: When writing or optimizing GPU kernels.

Install or update via the Skills CLI (`.agents/` and `skills-lock.json` are already in `.gitignore`):

```bash
npx skills add modular/skills --skill mojo-syntax
npx skills add modular/skills        # Install the full Modular skill set
npx skills update                    # Keep installed skills up to date
```

---

## 2. Implementation & Edit Workflow

Follow this workflow when implementing features or non-trivial changes:

1. **Understand the feature first**: Study the mathematical specification, PyTorch/NumPy numerical parity requirements, compile-time graph constraints, and existing patterns in sibling `magma/` modules before writing code.
2. **Implement incrementally**: Work one function or logical chunk at a time, stopping at clean, self-contained commit boundaries (e.g., core tensor/utils → autograd ops → `nn` layers/model/optimizer → tests/examples).
3. **Write high-signal tests**: Add pure-Mojo unit tests in `tests/mojo/test_<name>.mojo` and PyTorch/NumPy parity tests in `tests/python/test_<name>.mojo` following **Section 5 (Testing Standards)**.
4. **Aggressively self-audit**: Review every line of your diff for bugs, numerical instability, overflow/underflow, `NaN`/`Inf` edge cases, ownership/aliasing mistakes, compiler warnings, and formatting consistency.
5. **Commit cadence & contributor preference**: Follow the contributor's preferred review cadence—if they want to review each chunk before committing, pause and present the diff, test results, and self-audit notes first; otherwise commit clean logical chunks following **Section 7 (Git & Commit Style)**. Never push or rewrite history unless explicitly asked.
6. **Finalize once the entire feature is complete**:
   - Update [`README.md`](./README.md) and [`pixi.toml`](./pixi.toml) if new examples, tasks, or dependencies are added.
   - Run `pixi run format`, `pixi run format-check`, `pixi run test`, and relevant `pixi run example-*` targets, verifying 100% pass with zero compiler errors/warnings.

### PRs

Keep PRs small, focused, and easy to review. Each pull request should address a single issue or feature (e.g., one bug or one operator/layer). If a change touches unrelated parts of the codebase, split it into separate PRs.

Before opening a PR:
* **Link the issue:** Reference the relevant issue number (e.g., `Fixes #123`) in the description.
* **Include tests:** Add or update tests covering your changes, and verify the full test suite passes locally.
* **Keep the diff clean:** Run the formatter and format check, and avoid unrelated whitespace or styling changes.
* **Write a clear description:** Explain *what* changed and *why*, including relevant command outputs or logs.

Draft PRs are welcome early if you want feedback on your approach before finishing implementation.

---

## 3. Codebase Architecture & Conventions

- **Module layout**:
  - Top-level package: `magma/__init__.mojo` (defines global `dtype = DType.float32`, `nelts`, and core re-exports).
  - Autograd engine: `magma/autograd/` (`symbol.mojo`, `attributes.mojo`, `node.mojo`, `params.mojo`, `graph.mojo`, and `ops/{basics,matmul,mlops,conv,pool,dynamics,ops}.mojo`).
  - Neural network API: `magma/nn/` (`tensor.mojo`, `model.mojo`, `optim.mojo`, `activations.mojo`, `loss.mojo`, `initializers.mojo`, and `layers/{linear,conv,pool}.mojo`).
  - Utilities & interop: `magma/utils/` (`collection.mojo`, `tensorutils.mojo`, `math_util.mojo`, `bytes.mojo`, `rand_utils.mojo`, `datasets.mojo`, `dataloader.mojo`, `perf_utils.mojo`, `tensor_creation_utils.mojo`, `onnx_utils.mojo`, `graph_render.py`).
- **Exports**: Re-export public structs and functions in `magma/<subpackage>/__init__.mojo` and top-level `magma/__init__.mojo`. Note that `import magma.nn as nn` in examples/caller files does not expose subpackages like `optim` automatically—import `from magma.nn import optim` explicitly when needed.
- **Static compile-time computation graphs (`Model[graph]`)**: Graphs are constructed and evaluated at `comptime` and unrolled in `Model.execute` and `Model.backward`. Inside compile-time parameter slots and `comptime for` ranges, expressions on `Self.g` are already compile-time; outside them, extract POD values with `comptime(...)` or bring runtime values into local scope with `materialize[...]()`.
- **Pure Mojo core vs. Python interop**: Keep `magma/autograd/` and `magma/nn/` pure Mojo (Mojo stdlib plus `max.algorithm.parallelize`) with zero Python runtime dependency. Isolate Python interop (`numpy`, `torch`, `onnx`, `matplotlib`) to `magma/utils/tensor_creation_utils.mojo`, `magma/utils/onnx_utils.mojo`, `magma/utils/graph_render.py`, `tests/python/`, and optional visualization helpers.

---

## 4. Coding Standards

### Modern Mojo 1.x Syntax
- Use `def` for functions/methods, `comptime` for compile-time constants/aliases, `mut`/`var`/`deinit` parameter conventions, and `std.*` stdlib imports (`from std.testing import ...`, `from std.memory import ...`, etc.).
- Use `from max.algorithm import parallelize` and `from std.algorithm.functional import vectorize` (`vectorize[nelts](size, closure)` and `parallelize(closure, count)`).
- Always provide explicit capture lists (`{imm ptr, mut acc}`) on nested closures that capture runtime variables. Note that `raises` is incompatible with `{...}` capture lists on nested helpers—pass captured Python/context objects as explicit arguments instead.

### Memory, Ownership, & Copy Semantics
- **Explicit moves & copies**: Use `^` when transferring ownership into struct fields or returns, and call `.copy()` explicitly when duplicating tensors or collections.
- **Value & move traits**: Public value structs should conform to `Copyable, Movable` (via `@fieldwise_init` or explicit `__init__(out self, *, copy: Self)` and `__init__(out self, *, deinit move: Self)`).
- **Pointer operations**: Use modern pointer methods (`unsafe_load`, `unsafe_store`, `unsafe_offset`, `unsafe_memcpy`, `unsafe_memset_zero`, `alloc(Layout[T](count=n))`, and `unsafe_take_pointee()`).
- **Disjoint slot borrows in `Collection`**: Use `Collection.mut_ptr` / `Collection.imm_ptr` only when accessing provably distinct symbols concurrently (such as node inputs/outputs in `Model` or `CONCAT`/`SPLIT`), and pair each use with a brief `# SAFETY:` comment.
- **Spatial parameters**: Construct 2D spatial arguments (`kernel_size`, `padding`, `stride`, `dilation`) with explicit `IndexList[2](...)` values rather than relying on implicit `IntLiteral` conversions.

### Data Types & Numerical Precision
- **Default compute dtype**: Tensor operations and `Model[graph]` parameterize over `dtype` (default `DType.float32` in `magma/__init__.mojo`) and `nelts`.
- **Explicit numeric casts**: Cast integer dimensions explicitly with `Float64(...)` before floating-point division, and construct typed scalars via `Scalar[dtype](...)`.
- **Floating-point stability**: Account for `float32` precision limits—avoid large uncentered pre-softmax logits that cause catastrophic cancellation in `LogSoftmax`/`CrossEntropyLoss`, and watch symmetric constant initializations where `~1e-7` rounding noise around zero analytical gradients can be magnified by Adam (`eps=1e-8`).

### Autograd Operator Contract (`magma.autograd.ops`)
- Each operator struct under `magma/autograd/ops/` defines:
  - `result_shape(...) -> TensorShape` (or `List[TensorShape]` for multi-output ops)
  - `forward[...](mut res: Tensor[dtype], ...)`
  - `backward[...](ug: Tensor[dtype], ...) -> Tensor[dtype]` (with `tensor_id: Int` / `input_id: Int` for multi-input ops)
- Register new operators in `OP` (`magma/autograd/node.mojo`) and dispatch them in `forward_op` / `backward_op` (`magma/autograd/ops/ops.mojo`).

### Strings, Optionals, & Error Handling
- **Optionals**: Guard `Optional` values with `if opt:` before `.value()`, or use `.or_else(...)` / `.copy().or_else(...)`.
- **Strings**: Use `s.byte_length()` rather than `len(s)` (`len(String/StringSlice)` is unsupported in Mojo 1.x). Convert `t"..."` template strings (`TString`) via `String(t"...")` before passing to `String` parameters or `PythonObject` calls.
- **Error propagation**: Let errors propagate cleanly with `raises` in helpers and tests instead of catching exceptions and returning dummy tensors or printing without failing.

---

## 5. Testing Standards

Write tests that actively try to break the implementation rather than repeating trivial variations of the same happy path.

### Principles
- **Quality over quantity**: Every test function should cover a distinct code path, mathematical invariant, or failure mode. Do not pad test files with near-duplicate tests that only swap dataset numbers while exercising the exact same branches.
- **Assert real values and invariants**: Verify exact numerical values and structural invariants (e.g., `assert_tensors_equal` / `assert_almost_equal`) rather than merely checking shapes or non-crashing execution.
- **Never loosen tolerances to hide bugs**: Only relax an assertion tolerance when justified by independently verified `float32` accumulation limits, and diagnose the underlying math first.

### What Feature Test Suites Should Cover
1. **Operator forward & backward parity**: Compare forward outputs and analytical/autograde gradients against closed-form expectations (`tests/mojo/`) and PyTorch/NumPy reference outputs (`tests/python/`).
2. **Shapes, broadcasting, & strides**: Cover unaligned/non-SIMD-multiple dimensions, multi-axis reductions (`SUM`, `MAX`, `MEAN`), broadcasting across leading/trailing/singleton axes, multi-axis `SLICE` (including negative steps), `SQUEEZE`/`UNSQUEEZE`, `CONV2D`/`MAXPOOL2D` padding/stride/dilation combinations, and dynamic ops (`CONCAT`, `SPLIT`).
3. **Numerical & boundary cases**: Test extreme logits in `Softmax`/`LogSoftmax`/`CrossEntropyLoss`, tie-breaking in `MAX`/`MAXPOOL2D`, clamping bounds in `CLIP`, and well-conditioned random weights (`MersenneTwister`) across multi-epoch `Model[graph]` + `Adam` parity runs.
4. **Memory & persistence**: Verify `Collection` append/resize/clear/reference isolation and ONNX weight loading/exporting round-trips (`examples/mnist_load_model.mojo`).

### Runner & Registration
- Use `std.testing.TestSuite` with `def main() raises: TestSuite.discover_tests[__functions_in_module()]().run()`.
- Do **not** prefix parameterized or helper functions in test modules with `test_` (use `check_*` instead), because `TestSuite.discover_tests` fails at runtime if any `test_*` function takes arguments.
- Place pure-Mojo tests in `tests/mojo/test_<name>.mojo` and PyTorch/NumPy parity tests in `tests/python/test_<name>.mojo`. Both `pixi run test-mojo` (which skips data-only `tests/mojo/test_tensorutils_data.mojo`) and `pixi run test-python` auto-discover `test_*.mojo` files via [`pixi.toml`](./pixi.toml).

---

## 6. Docstring & Documentation Standards

1. **Summary line**: Start public structs, functions, and methods with a concise imperative docstring on line 1 (max 79 chars so single-line docstrings stay consistent between `mojo format` and `mblack -l 80 --check`).
2. **Google-style sections** (when details are needed): Include `Parameters:`, `Args:`, `Returns:`, and `Raises:` separated cleanly by blank lines.
3. **Keep repo docs in sync**: Update [`README.md`](./README.md) and [`pixi.toml`](./pixi.toml) when adding new runnable examples, dependencies, or test commands. Preserve existing `LICENSE` attribution intact.

---

## 7. Git & Commit Style

- **Topic branches**: Work on a descriptive branch (`feat/<name>`, `fix/<name>`, `refactor/<name>`, `docs/<name>`) rather than committing directly to `main`.
- **Conventional Commits**: Format subjects as `<type>(<scope>): <imperative summary>`:
  - **Types**: `feat` (new feature), `fix` (bug fix), `perf` (optimization), `refactor` (restructure without behavior change), `test` (tests only), `docs` (documentation), `chore` (tooling, examples, build config), `ci` (CI workflows).
  - **Scopes**: Use the affected area (`core`, `autograd`, `ops`, `nn`, `utils`, `python`, `examples`, `build`, `docs`).
  - **Summary**: Lowercase imperative mood, concise (<= 72 chars), no trailing period (e.g., `feat(ops): modernize autograd operators and kernels`).
- **Atomic chunks**: Each commit should represent one cohesive logical unit that compiles and passes its tests independently.
- **Explicit staging**: Stage specific files (`git add <paths>`) instead of blind `git add -A` so unrelated edits, scratch files, or generated `.onnx` outputs are never swept in. Never push or rewrite history unless explicitly asked.

---

## 8. Verification & Pre-PR Commands

```bash
pixi run format            # Auto-format Mojo and Python files under magma/, tests/, examples/, scripts/
pixi run format-check      # Verify Mojo & Python formatting with diffs (mblack -l 80 --check --diff)
pixi run install-hooks     # Enable local Git pre-commit formatting hook (.githooks/pre-commit)
pixi run test-mojo         # Run all pure-Mojo test suites under tests/mojo/
pixi run test-python       # Run all PyTorch/NumPy parity test suites under tests/python/
pixi run test              # Run full test suite (test-mojo + test-python)
pixi run check             # Run format-check + full test suite
pixi run example-housing   # Run Boston Housing linear regression example
pixi run example-sin       # Run sine function approximation example
pixi run example-mnist     # Run MNIST CNN training example on mnist_test_small.csv
pixi run example-mnist-load # Run ONNX load/inference/export example (remove output_model.onnx afterward)
```

Verify 100% of test suites pass with zero compiler warnings or errors before considering work complete.
