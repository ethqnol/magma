from std.python import Python, PythonObject
from std.sys import argv


def print_usage():
    """Print CLI usage information for the Magma parallel test runner."""
    print(
        "Usage: mojo run scripts/run_tests.mojo [OPTIONS]\n\nOptions:\n "
        " --suite <mojo|python|all>   Select test suite to run (default: all)\n"
        "  -j, --jobs <N>              Number of parallel worker processes\n "
        " --single-threaded           Run tests sequentially (alias for -j1)\n "
        " --sequential                Run tests sequentially (alias for -j1)\n "
        " -h, --help                  Show this help message and exit"
    )


def parse_positive_int(raw: String, flag_name: String) raises -> Int:
    """Parse a strictly positive worker count from a CLI option string."""
    var py_sys = Python.import_module("sys")
    try:
        var val = Int(raw)
        if val >= 1:
            return val
    except:
        pass
    print(
        "Error: invalid value '" + raw + "' for " + flag_name + " (need >= 1)"
    )
    py_sys.exit(1)
    return 1


def discover_tests(suite: String) raises -> PythonObject:
    """Return sorted test file paths for the selected suite."""
    var glob = Python.import_module("glob")
    var py_builtins = Python.import_module("builtins")
    var files = Python.list()

    if suite == "mojo" or suite == "all":
        var mojo_files = py_builtins.sorted(glob.glob("tests/mojo/test_*.mojo"))
        for f in mojo_files:
            var path = String(f)
            if path != "tests/mojo/test_tensorutils_data.mojo":
                files.append(f)

    if suite == "python" or suite == "all":
        var py_files = py_builtins.sorted(glob.glob("tests/python/test_*.mojo"))
        for f in py_files:
            files.append(f)

    return files


def main() raises:
    """Run selected Magma test suites in parallel and summarize results."""
    var os = Python.import_module("os")
    var re = Python.import_module("re")
    var subprocess = Python.import_module("subprocess")
    var py_sys = Python.import_module("sys")
    var tempfile = Python.import_module("tempfile")
    var time = Python.import_module("time")
    var py_builtins = Python.import_module("builtins")
    var py_str = py_builtins.str

    var suite = String("all")
    var is_single_thread = False
    var custom_jobs = 0

    var args = argv()
    var argc = len(args)
    var idx = 1
    while idx < argc:
        var arg = String(args[idx])
        if arg == "-h" or arg == "--help":
            print_usage()
            return
        elif (
            arg == "--single-threaded" or arg == "--sequential" or arg == "-j1"
        ):
            is_single_thread = True
        elif arg == "-j" or arg == "--jobs":
            if idx + 1 >= argc:
                print("Error: missing value for " + arg)
                py_sys.exit(1)
            idx += 1
            custom_jobs = parse_positive_int(String(args[idx]), arg)
        elif arg.startswith("--jobs="):
            var val = String(arg.removeprefix("--jobs="))
            custom_jobs = parse_positive_int(val, "--jobs")
        elif arg.startswith("-j") and arg.byte_length() > 2:
            var val = String(arg.removeprefix("-j"))
            custom_jobs = parse_positive_int(val, "-j")
        elif arg == "--suite":
            if idx + 1 >= argc:
                print("Error: missing value for --suite")
                py_sys.exit(1)
            idx += 1
            suite = String(args[idx])
        elif arg.startswith("--suite="):
            suite = String(arg.removeprefix("--suite="))
        else:
            print("Error: unknown argument '" + arg + "'")
            print_usage()
            py_sys.exit(1)
        idx += 1

    if suite != "mojo" and suite != "python" and suite != "all":
        print(
            "Error: invalid --suite '"
            + suite
            + "' (expected mojo, python, or all)"
        )
        py_sys.exit(1)

    var test_files = discover_tests(suite)
    var total_files = Int(String(len(test_files)))
    if total_files == 0:
        print("No test files found for suite '" + suite + "'")
        return

    var raw_cpu = os.cpu_count()
    var cpu_cnt = Int(String(raw_cpu)) if raw_cpu is not None else 1
    var default_workers = cpu_cnt if cpu_cnt <= 8 else 8
    if default_workers < 1:
        default_workers = 1
    var max_workers = 1 if is_single_thread else (
        custom_jobs if custom_jobs > 0 else default_workers
    )
    if max_workers > total_files:
        max_workers = total_files

    var start_time = time.time()
    var summary_pattern = re.compile(
        r"Summary\s+\[\s*[\d.]+\s*\]\s+(\d+)\s+tests"
        r"\s+run:\s+(\d+)\s+passed\s*,\s*(\d+)\s+failed\s*,\s*(\d+)\s+skipped"
    )
    var ansi_pattern = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")

    var active_jobs = Python.list()
    var file_idx = 0
    var total_tests = 0
    var total_passed = 0
    var total_failed = 0
    var total_skipped = 0
    var failed_files = Python.list()

    while file_idx < total_files or len(active_jobs) > 0:
        while file_idx < total_files and len(active_jobs) < max_workers:
            var test_file = test_files[file_idx]
            file_idx += 1

            var cmd = Python.list()
            cmd.append("mojo")
            cmd.append("run")
            cmd.append("-I")
            cmd.append(".")
            cmd.append(test_file)

            var tmp_file = tempfile.TemporaryFile(
                mode="w+", encoding="utf-8", errors="replace"
            )
            var proc = subprocess.Popen(
                cmd,
                stdout=tmp_file,
                stderr=subprocess.STDOUT,
                close_fds=True,
            )

            var job = Python.dict()
            job["file"] = test_file
            job["proc"] = proc
            job["tmp_file"] = tmp_file
            active_jobs.append(job)

        var remaining_jobs = Python.list()
        var finished_any = False
        for j in range(len(active_jobs)):
            var job = active_jobs[j]
            var proc = job["proc"]
            var tmp_file = job["tmp_file"]
            var test_file = job["file"]

            if proc.poll() is not None:
                finished_any = True
                _ = tmp_file.seek(0)
                var output = String(tmp_file.read())
                tmp_file.close()

                var returncode = Int(String(proc.returncode))
                py_sys.stdout.write("=== " + String(test_file) + " ===\n")
                if output.byte_length() > 0:
                    py_sys.stdout.write(output)
                    if not output.endswith("\n"):
                        py_sys.stdout.write("\n")
                py_sys.stdout.flush()

                var clean_output = String(ansi_pattern.sub("", output))
                var res = summary_pattern.search(clean_output)
                var f_tests = 0
                var f_passed = 0
                var f_failed = 0
                var f_skipped = 0
                if res:
                    f_tests = Int(String(res.group(1)))
                    f_passed = Int(String(res.group(2)))
                    f_failed = Int(String(res.group(3)))
                    f_skipped = Int(String(res.group(4)))

                total_tests += f_tests
                total_passed += f_passed
                total_failed += f_failed
                total_skipped += f_skipped

                if returncode != 0 or f_failed > 0 or not res:
                    failed_files.append(test_file)
            else:
                remaining_jobs.append(job)

        active_jobs = remaining_jobs
        if len(active_jobs) > 0 and not finished_any:
            time.sleep(0.02)

    var elapsed_val = Float64(String(time.time() - start_time))
    var failed_files_count = Int(String(len(failed_files)))
    var passed_files = total_files - failed_files_count
    var is_success = failed_files_count == 0 and total_failed == 0

    var RESET = "\033[0m"
    var BOLD = "\033[1m"
    var FG_GREEN = "\033[38;5;48m"
    var FG_RED = "\033[38;5;203m"
    var FG_YELLOW = "\033[38;5;221m"
    var FG_CYAN = "\033[38;5;75m"
    var FG_WHITE = "\033[38;5;255m"
    var FG_MUTED = "\033[38;5;242m"
    var BG_GREEN = "\033[48;5;40;38;5;232;1m"
    var BG_RED = "\033[48;5;196;38;15;1m"

    var hr = String(py_str("─") * 48)

    print("\n" + FG_MUTED + hr + RESET)
    if is_success:
        print(
            BG_GREEN
            + " [PASS] "
            + RESET
            + " "
            + FG_GREEN
            + BOLD
            + "All test suites passed successfully"
            + RESET
        )
    else:
        print(
            BG_RED
            + " [FAIL] "
            + RESET
            + " "
            + FG_RED
            + BOLD
            + "Test suite execution failed"
            + RESET
        )
    print()

    var bar_width = 24
    var pass_ratio = 1.0
    if total_tests > 0:
        pass_ratio = Float64(total_passed) / Float64(total_tests)
    var filled = Int(pass_ratio * Float64(bar_width))
    var empty = bar_width - filled

    var filled_bar = String(py_str("━") * filled)
    var empty_bar = String(py_str("━") * empty)
    var pct_str = String(Int(pass_ratio * 100))

    print(
        "  "
        + FG_MUTED
        + "Progress:  "
        + RESET
        + FG_GREEN
        + filled_bar
        + FG_RED
        + empty_bar
        + RESET
        + " "
        + FG_MUTED
        + pct_str
        + "%"
        + RESET
    )

    print("  " + FG_WHITE + BOLD + "Suites:    " + RESET, end="")
    if passed_files > 0:
        print(
            FG_GREEN + BOLD + String(passed_files) + " passed" + RESET, end=""
        )
        if failed_files_count > 0:
            print(FG_MUTED + ", " + RESET, end="")
    if failed_files_count > 0:
        print(
            FG_RED + BOLD + String(failed_files_count) + " failed" + RESET,
            end="",
        )
    print(FG_MUTED + " (" + String(total_files) + " total)" + RESET)

    print("  " + FG_WHITE + BOLD + "Tests:     " + RESET, end="")
    if total_passed > 0:
        print(
            FG_GREEN + BOLD + String(total_passed) + " passed" + RESET, end=""
        )
        if total_failed > 0 or total_skipped > 0:
            print(FG_MUTED + ", " + RESET, end="")
    if total_failed > 0:
        print(FG_RED + BOLD + String(total_failed) + " failed" + RESET, end="")
        if total_skipped > 0:
            print(FG_MUTED + ", " + RESET, end="")
    if total_skipped > 0:
        print(
            FG_YELLOW + BOLD + String(total_skipped) + " skipped" + RESET,
            end="",
        )
    print(FG_MUTED + " (" + String(total_tests) + " total)" + RESET)

    print(
        "  "
        + FG_WHITE
        + BOLD
        + "Workers:   "
        + RESET
        + FG_WHITE
        + String(max_workers)
        + RESET
    )

    var time_str = String(py_str("{:.2f}").format(elapsed_val))
    print(
        "  "
        + FG_WHITE
        + BOLD
        + "Duration:  "
        + RESET
        + FG_CYAN
        + time_str
        + "s"
        + RESET
    )
    print(FG_MUTED + hr + RESET)

    if not is_success:
        print("\n" + FG_RED + BOLD + "FAILED SUITES" + RESET)
        for i in range(failed_files_count):
            print(
                "  "
                + FG_RED
                + "│"
                + RESET
                + "  "
                + FG_RED
                + "✖"
                + RESET
                + " "
                + FG_WHITE
                + String(failed_files[i])
                + RESET
            )
        print(FG_RED + "└" + String(py_str("─") * 44) + RESET + "\n")
        py_sys.exit(1)
