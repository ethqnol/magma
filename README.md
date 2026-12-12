<p align="center">
  <h1 align="center">Magma</h1>

  <p align="center">
    A Machine Learning framework from scratch in pure Mojo 🔥
  </p>
</p>

## About The Project

Magma is a stand-alone machine learning framework built in modern Mojo (1.x), evolved from the [Basalt](https://github.com/Basalt-Org/Basalt) project.

Built on top of MLIR technology, Mojo combines Python-like ergonomics with systems-level performance. Parametric functions and compile-time parameters allow the static computation graph (`Model[graph]`) to be unrolled and optimized at compile time.

## Quick Start

Install dependencies with [Pixi](https://pixi.sh):

```bash
pixi install
```

Run the examples:

```bash
pixi run example-housing
pixi run example-sin
pixi run example-mnist
pixi run example-mnist-load
```

Compare with the PyTorch reference scripts:

```bash
pixi run python examples/housing.py
pixi run python examples/sin_estimate.py
pixi run python examples/mnist.py
```

Run the test suite:

```bash
pixi run test-mojo
pixi run test-python
```

## License

Distributed under the Apache 2.0 License with LLVM Exceptions. See [LICENSE](./LICENSE) and the LLVM [License](https://llvm.org/LICENSE.txt) for more information.

## Acknowledgements

* Built with [Mojo](https://github.com/modular/modular) created by [Modular](https://github.com/modular)
* Originally forked/evolved from [Basalt](https://github.com/Basalt-Org/Basalt)
