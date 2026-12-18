import argparse
import os
import platform
import subprocess
import sys
import tempfile

import torch


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _parse_bench_lines(stdout: str) -> dict[tuple[str, str], dict[str, float]]:
    results = {}
    for line in stdout.splitlines():
        if not line.startswith("BENCH|"):
            continue
        parts = line.strip().split("|")
        if len(parts) != 10:
            continue
        _, name, variant, med, p95, tbytes, gbytes, nodes, fused, reused = parts
        results[(name, variant)] = {
            "med": float(med),
            "p95": float(p95),
            "tbytes": int(tbytes),
            "gbytes": int(gbytes),
            "nodes": int(nodes),
            "fused": int(fused),
            "reused": int(reused),
        }
    return results


def _fmt_bytes(nbytes: int) -> str:
    if nbytes >= 1024 * 1024:
        return f"{nbytes / (1024 * 1024):.2f} MB"
    if nbytes >= 1024:
        return f"{nbytes / 1024:.1f} KB"
    return f"{nbytes} B"


def _mojo_version() -> str:
    res = subprocess.run(
        ["mojo", "--version"], capture_output=True, text=True, check=True
    )
    return res.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description="Run Magma microbenchmarks.")
    parser.add_argument(
        "--blas",
        action="store_true",
        help="Build with optional compile-time CBLAS backend (-D MAGMA_BLAS=1).",
    )
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bench_bin = os.path.join(tempfile.gettempdir(), "magma_bench_runner")
    build_cmd = [
        "mojo",
        "build",
        "-I",
        repo_root,
    ]
    if args.blas:
        build_cmd.extend(["-D", "MAGMA_BLAS=1"])
        if platform.system() == "Darwin":
            build_cmd.extend(
                ["-Xlinker", "-framework", "-Xlinker", "Accelerate"]
            )
        else:
            conda_prefix = os.environ.get("CONDA_PREFIX")
            conda_cblas = os.path.join(
                conda_prefix, "lib", "libcblas.so"
            ) if conda_prefix else ""
            if conda_cblas and os.path.exists(conda_cblas):
                build_cmd.extend(
                    [
                        "-Xlinker",
                        conda_cblas,
                        "-Xlinker",
                        "-rpath",
                        "-Xlinker",
                        os.path.join(conda_prefix, "lib"),
                    ]
                )
            else:
                build_cmd.extend(["-Xlinker", "-lcblas"])
    build_cmd.extend(
        [
            os.path.join(repo_root, "benchmarks", "bench_magma.mojo"),
            "-o",
            bench_bin,
        ]
    )

    try:
        subprocess.run(
            build_cmd,
            cwd=repo_root,
            check=True,
        )
        run_env = os.environ.copy()
        if args.blas:
            run_env.setdefault("OPENBLAS_NUM_THREADS", "1")
        mojo_proc = subprocess.run(
            [bench_bin],
            cwd=repo_root,
            env=run_env,
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        if os.path.exists(bench_bin):
            os.remove(bench_bin)

    torch_proc = subprocess.run(
        [
            sys.executable,
            os.path.join(repo_root, "benchmarks", "bench_torch.py"),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )

    data = _parse_bench_lines(mojo_proc.stdout + "\n" + torch_proc.stdout)
    workloads = [
        "gemm_32x256x256_fwd",
        "gemm_64x768x768_fwd",
        "gemm_128x768x3072_fwd",
        "conv2d_4x16x28x28_fwdbwd",
        "res_rmsnorm_4x64x256_fwdbwd",
        "res_layernorm_4x64x256_fwdbwd",
        "causal_mha_2x4x32x128_fwdbwd",
        "tiny_gpt_train_step",
        "gpt2_infer_step",
    ]

    print("## Magma Microbenchmark Report\n")
    print(f"- **CPU:** {_cpu_model()} ({os.cpu_count()} logical cores)")
    print(
        f"- **OS:** {platform.system()} {platform.release()} ({platform.machine()})"
    )
    print(f"- **Mojo:** {_mojo_version()}")
    backend = "CBLAS (-D MAGMA_BLAS=1)" if args.blas else "Pure Mojo"
    print(f"- **Backend:** {backend}")
    print(
        f"- **PyTorch:** {torch.__version__} (CPU threads: {torch.get_num_threads()})\n"
    )

    print(
        "| Workload | Uncompiled (med / p95 ms) | Compiled (med / p95 ms) |"
        " Compile Speedup | Memory (Before -> After) | PyTorch CPU (med / p95 ms) |"
    )
    print("| --- | ---: | ---: | ---: | --- | ---: |")

    for w in workloads:
        u = data[(w, "uncompiled")]
        c = data[(w, "compiled")]
        p = data[(w, "pytorch")]
        speedup = u["med"] / c["med"] if c["med"] > 0.0 else 0.0
        u_mem = u["tbytes"] + u["gbytes"]
        c_mem = c["tbytes"] + c["gbytes"]
        mem_str = (
            f"{_fmt_bytes(u_mem)} -> {_fmt_bytes(c_mem)}" if u_mem
            != c_mem else f"{_fmt_bytes(c_mem)} (unchanged)"
        )
        print(
            f"| `{w}` | {u['med']:.2f} / {u['p95']:.2f} | "
            f"{c['med']:.2f} / {c['p95']:.2f} | {speedup:.2f}x | {mem_str} | "
            f"{p['med']:.2f} / {p['p95']:.2f} |"
        )


if __name__ == "__main__":
    main()
