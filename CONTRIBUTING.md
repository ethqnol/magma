# Contributing to Magma

Thank you for your interest in contributing to **Magma**! Whether you're
fixing a bug, adding a layer or autograd operator, improving documentation, or
tackling a milestone from [`ROADMAP.md`](./ROADMAP.md), this guide covers
everything you need to get started.

---

## 1. Local Setup

Magma uses [Pixi](https://pixi.sh) to manage Mojo `1.2.x`, MAX, Python, and
documentation tooling across `linux-64` and `osx-arm64`.

```bash
git clone https://github.com/ethqnol/magma.git
cd magma
pixi install
pixi run install-hooks   # Enables the local formatting pre-commit hook
pixi run check           # Verifies formatting + full Mojo & Python test suite
```

---

## 2. Formatting & Code Style

Magma enforces a single, deterministic formatting standard across all Mojo and
Python source files:

- **Max line length:** `80` characters (enforced by `.editorconfig`,
  `mojo format -l 80`, and `mblack -l 80`).
- **Auto-format everything before committing:**
  ```bash
  pixi run format
  ```
- **Verify formatting (same command CI runs):**
  ```bash
  pixi run format-check
  ```
  `format-check` runs `mblack -l 80 --check --diff` across all `.mojo` and
  `.py` files in `magma/`, `tests/`, `examples/`, and `scripts/`.
- **Pre-commit hook:** Running `pixi run install-hooks` points Git at
  `.githooks/pre-commit`, which checks staged `.mojo`/`.py` files before every
  commit so formatting issues are caught locally.
- **Docstrings:** Start every public struct, trait, function, and method with a
  concise imperative summary line (≤ 79 chars), followed by Google-style
  sections (`Parameters:`, `Args:`, `Returns:`, `Raises:`) and KaTeX-compatible
  LaTeX math (`$...$` / `$$...$$`) where helpful. Field docstrings in Mojo go
  immediately *after* the `var` declaration so `mojo doc` picks them up.

For detailed Mojo 1.x syntax, ownership, and architecture conventions, see
[`AGENTS.md`](./AGENTS.md).

---

## 3. Where Things Live (Contributor Checklists)

### Adding a New Autograd Operator (`magma.autograd.ops`)
1. Implement `result_shape`, `forward`, and `backward` in the appropriate file
   under `magma/autograd/ops/` (pure Mojo only — no Python imports).
2. Register the enum variant in `OP` (`magma/autograd/node.mojo`).
3. Wire up dispatch in `forward_op` and `backward_op`
   (`magma/autograd/ops/ops.mojo`).
4. Add pure-Mojo unit tests in `tests/mojo/` and PyTorch/NumPy numerical parity
   tests in `tests/python/`.

### Adding a New `nn.Module` Layer or Functional Op
1. Add the stateless graph helper to `magma/nn/functional.mojo`.
2. Implement the `Copyable, Module, Movable` struct under `magma/nn/layers/`
   (or `magma/nn/activations.mojo` / `magma/nn/loss.mojo`) with cached `Symbol`
   parameters and `weight_decay=False` on biases/norms.
3. Re-export it from `magma/nn/layers/__init__.mojo`, `magma/nn/__init__.mojo`,
   and (if top-level) `magma/__init__.mojo`.
4. Add field docstrings + LaTeX math, unit tests (`tests/mojo/`), and PyTorch
   parity tests (`tests/python/`).

### Updating Documentation
```bash
pixi run docs-gen     # Regenerate API markdown from mojo doc
pixi run docs-build   # Verify Docusaurus production build
pixi run docs-serve   # Preview locally at http://localhost:3000
```

---

## 4. Testing Standards

- **Pure-Mojo tests** (`tests/mojo/test_*.mojo`): Test closed-form math,
  edge shapes (non-SIMD-multiple sizes, broadcasting, strides), boundary
  conditions (`NaN`/`Inf`, extreme logits, ties), and memory/ownership
  invariants.
- **PyTorch / NumPy parity tests** (`tests/python/test_*.mojo`): Verify forward
  outputs, analytical backward gradients, and multi-step optimizer updates
  against PyTorch. Never loosen tolerances to mask a numerical bug.
- **Test discovery:** Every test file uses `std.testing.TestSuite`:
  ```mojo
  def main() raises:
      TestSuite.discover_tests[__functions_in_module()]().run()
  ```
  Name parameterized helpers `check_*` (not `test_*`) so `discover_tests` does
  not try to invoke them without arguments.
- **Running targeted suites:**
  ```bash
  pixi run test-mojo
  pixi run test-python
  mojo run -I . tests/mojo/test_ops.mojo
  ```

---

## 5. Git Workflow & Pull Requests

1. **Branch off `main`:** Use a descriptive topic branch (`feat/<name>`,
   `fix/<name>`, `perf/<name>`, `refactor/<name>`, `docs/<name>`,
   `chore/<name>`).
2. **Keep PRs focused:** One feature, operator, or bug fix per PR.
3. **Conventional Commits:** Format commit titles as
   `<type>(<scope>): <imperative summary>` (≤ 72 chars, no trailing period),
   e.g. `feat(ops): add BatchNorm2d forward and backward kernels`.
4. **Pre-PR checklist:**
   - [ ] `pixi run format` & `pixi run format-check` pass cleanly
   - [ ] `pixi run test` passes 100% with zero compiler warnings
   - [ ] New public APIs include docstrings (and `pixi run docs-build` passes if
         docs were touched)
   - [ ] Relevant issue / [`ROADMAP.md`](./ROADMAP.md) item is linked in the PR
         description
