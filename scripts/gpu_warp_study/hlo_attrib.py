"""Attribute an nsys kernel summary to source files (study code for
docs/proposals/gpu-warp-study.md).

XLA names a fusion's GPU kernel after the fusion instruction, and the
optimized HLO dump (``--xla_dump_to``, ``--xla_dump_hlo_as_text``) carries each
instruction's ``source_file``. Joining the two splits GPU time by the file that
wrote the work: the plant, the solver, the problem builder. Library kernels
(cuBLAS, cuSOLVER) carry no fusion name; their custom calls are counted by
source file from the HLO instead.

    python hlo_attrib.py DUMP_DIR MODULE_SUBSTRING KERN_SUM_CSV ITERATIONS
"""

import collections
import csv
import pathlib
import re
import sys

LINE = re.compile(r"%([\w.\-]+) = .*?\b(fusion|custom-call)\(.*")
FRAME = re.compile(r"stack_frame_id=(\d+)")
DEDUP = re.compile(r'deduplicated_name="([^"]+)"')
TARGET = re.compile(r'custom_call_target="([^"]+)"')
ENTRY = re.compile(r"^(\d+) (.*)$")


def tables(text):
    """``frame id -> (file, function)`` from the dump's stack-frame tables."""
    section, t = (
        None,
        {"FileNames": {}, "FunctionNames": {}, "FileLocations": {}, "StackFrames": {}},
    )
    for line in text.splitlines():
        if line in t:
            section = line
            continue
        if section is None:
            continue
        m = ENTRY.match(line)
        if not m:
            if line.startswith(("HloModule", "%", "ENTRY")):
                section = None
            continue
        t[section][m.group(1)] = m.group(2)
    loc = {
        k: (
            re.search(r"file_name_id=(\d+)", v).group(1),
            re.search(r"function_name_id=(\d+)", v).group(1),
        )
        for k, v in t["FileLocations"].items()
    }
    frames = {}
    for k, v in t["StackFrames"].items():
        f, fn = loc[re.search(r"file_location_id=(\d+)", v).group(1)]
        frames[k] = (
            t["FileNames"].get(f, "").strip('"'),
            t["FunctionNames"].get(fn, "").strip('"'),
        )
    return frames


def group(path, function=""):
    if not path:
        return "(no source)"
    for key in ("wind_turbine", "integration.py", "base.py", "utils.py"):
        if key in path:
            return "plant model"
    if "ipm.py" in path:
        if "kkt" in function or "stage_" in function:
            return "ipm.py: " + function.split(".")[0]
        return "ipm.py: IPM loop"
    for key in ("shooting.py", "controller.py", "horizon.py"):
        if key in path:
            return pathlib.Path(path).name
    if "/jax/" in path:
        return "jax internals"
    return pathlib.Path(path).name


def main():
    dump, module, kern_csv, iters = (
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        int(sys.argv[4]),
    )
    files = [
        f
        for f in pathlib.Path(dump).glob("*after_optimizations.txt")
        if module in f.name
    ]
    owner, calls = {}, collections.Counter()
    for f in files:
        text = f.read_text()
        frames = tables(text)
        for line in text.splitlines():
            m = LINE.search(line)
            if not m:
                continue
            fr = FRAME.search(line)
            where = group(*frames.get(fr.group(1), ("", ""))) if fr else "(no source)"
            if m.group(2) == "fusion":
                owner[m.group(1).replace(".", "_").replace("-", "_")] = where
                dd = DEDUP.search(line)
                if dd:
                    owner.setdefault(
                        dd.group(1).replace(".", "_").replace("-", "_"), where
                    )
            else:
                t = TARGET.search(line)
                calls[(where, t.group(1) if t else "?")] += 1
    time_by, count_by = collections.Counter(), collections.Counter()
    total_t = total_n = 0
    for r in csv.DictReader(open(kern_csv)):
        name, t, n = r["Name"], float(r["Total Time (ns)"]), int(r["Instances"])
        where = owner.get(name, "library or unnamed kernel")
        time_by[where] += t
        count_by[where] += n
        total_t += t
        total_n += n
    print(f"modules {[f.name[:60] for f in files]}")
    print(
        f"GPU busy per iteration {total_t / iters / 1e3:.0f} us, kernels per iteration {total_n / iters:.0f}"
    )
    for where, t in time_by.most_common():
        print(
            f"  {where:28s} {100 * t / total_t:5.1f} %  {t / iters / 1e3:7.1f} us/iter  {count_by[where] / iters:6.1f} kernels/iter"
        )
    print("custom calls in the HLO (static count) by source:")
    for (where, target), n in calls.most_common(12):
        print(f"  {where:28s} {target:40s} {n}")


if __name__ == "__main__":
    main()
