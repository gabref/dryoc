"""Run matched alignment variants on one ARM64 machine; benchmark branch only."""
import ctypes
import csv
import os
from pathlib import Path
import random
import re
import shutil
from statistics import median
import struct
import subprocess
import sys
import tempfile

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
TARGET = os.environ.get("BENCH_TARGET", "aarch64-pc-windows-msvc" if os.name == "nt" else "aarch64-unknown-linux-gnu")
WINDOWS = TARGET.endswith("windows-msvc")
OUT = Path(tempfile.mkdtemp(prefix="align-bench-"))
TOOLCHAIN = "1.94.0"
WORK = OUT / "source"
BUILD = OUT / "build"
DEPS = BUILD / TARGET / "release" / "deps"
MARKER = "// dryoc_bench_align"
FLAGS = ["--lib", "--release", "--target", TARGET, "--no-default-features", "--features", "std", "--target-dir", BUILD]
KERNELS = ["src/chacha20/chacha20_neon.rs", "src/edwards25519/mod.rs"]

def run(args, **kwargs):
    return subprocess.run(args, check=True, text=True, **kwargs)

def read(args):
    return run(args, stdout=subprocess.PIPE).stdout.strip()

def cargo(*extra):
    run(["cargo", "+" + TOOLCHAIN, "rustc", *FLAGS, "--", "-Ccodegen-units=1", *extra], cwd=WORK)

def install_program(name, lib):
    exe = OUT / (name + (".exe" if WINDOWS else ""))
    run(["rustc", "+" + TOOLCHAIN, HERE / "workload.rs", "--edition=2024", "--target", TARGET, "-Copt-level=3", "--extern", f"dryoc={lib}", "-L", f"dependency={DEPS}", "-L", f"dependency={BUILD / 'release' / 'deps'}", "-o", exe])
    return exe

def site_offsets(obj):
    # Ordinary ARM64 COFF: each symbol has a section-relative value. Keep
    # labels local, so they do not enter the library's public interface.
    buf = obj.read_bytes()
    machine, nsects, _, ptr, count, opt, _ = struct.unpack_from("<HHIIIHH", buf)
    assert machine == 0xaa64
    strings = ptr + 18 * count
    result = {}
    i = 0
    while i < count:
        pos = ptr + 18 * i
        field, value, section, _, _, aux = struct.unpack_from("<8sIhHBB", buf, pos)
        i += 1 + aux
        if field[:4] != bytes(4):
            continue
        start = strings + int.from_bytes(field[4:], "little")
        name = buf[start:buf.index(0, start)].decode("ascii")
        if name.startswith("bench_site_"):
            assert 1 <= section <= nsects
            flags = struct.unpack_from("<I", buf, 20 + opt + 40 * (section - 1) + 36)[0]
            result[name] = (value, 1 << (((flags >> 20) & 15) - 1))
    return result

def windows_pair(asm, original):
    # The Windows unwinder needs fixed instruction counts. First measure the
    # site offsets. Then align their COFF sections and emit that exact count
    # of A64 NOPs at each site; the normal SEH directives stay in both files.
    clang = shutil.which("clang") or r"C:\Program Files\LLVM\bin\clang.exe"
    sysroot = Path(read(["rustc", "+" + TOOLCHAIN, "--print", "sysroot"]))
    host = re.search(r"^host: (.+)$", read(["rustc", "+" + TOOLCHAIN, "-vV"]), re.M)[1]
    llvm_ar = sysroot / "lib" / "rustlib" / host / "bin" / ("llvm-ar.exe" if os.name == "nt" else "llvm-ar")
    members = [m for m in read([llvm_ar, "t", original]).splitlines() if m.endswith((".o", ".obj"))]
    assert len(members) == 1, members
    sections = re.split(r"(?=^\s*\.section\s)", asm.read_text(), flags=re.M)
    matched = [(i, s) for i, s in enumerate(sections) if MARKER in s]
    assert len(matched) >= 5
    # Each affected function has its own COMDAT. A second site in the same
    # section would need its offset adjusted for padding at the first site.
    assert all(s.count(MARKER) == 1 and '.text,' in s[:36] for _, s in matched)
    probe = {}
    programs = {}
    for name in ("natural", "aligned"):
        parts = list(sections)
        for number, (index, section) in enumerate(matched):
            label = f"bench_site_{number}"
            pad = ""
            if name == "aligned":
                offset, _ = probe[label]
                assert offset % 4 == 0
                pad = "\tnop\n" * ((-offset % 64) // 4)
                section, hits = re.subn(r"(?m)^(\s*\.section[^\n]+\n)", r"\g<1>\t.p2align 6\n", section, count=1)
                assert hits == 1
            parts[index] = section.replace(MARKER, pad + label + ":")
        variant = OUT / name
        variant.mkdir()
        source = variant / "kernels.s"
        source.write_text("".join(parts))
        obj = variant / members[0]
        run([clang, "--target=aarch64-pc-windows-msvc", "-march=armv9-a+sha3+crypto", "-c", source, "-o", obj])
        offsets = site_offsets(obj)
        assert len(offsets) == len(matched)
        if name == "aligned":
            assert all(v % 64 == 0 and alignment >= 64 for v, alignment in offsets.values())
        else:
            probe = offsets
        print(name, "COFF sites (offset, section alignment)", offsets, flush=True)
        lib = variant / "libdryoc.rlib"
        shutil.copyfile(original, lib)
        run([llvm_ar, "rs", lib, obj])
        if "--objects-only" not in sys.argv:
            programs[name] = install_program(name + "-bench", lib)
    return programs

def compare(programs):
    # Pin the controller once; children inherit the same CPU affinity.
    if os.name == "nt":
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        mask = ctypes.c_size_t()
        system = ctypes.c_size_t()
        assert k.GetProcessAffinityMask(-1, ctypes.byref(mask), ctypes.byref(system))
        assert k.SetProcessAffinityMask(-1, ctypes.c_size_t(mask.value & -mask.value))
    else:
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    rows = []
    reference = None
    rounds = 18
    rng = random.Random(20261130)
    order = list(programs)
    from itertools import permutations
    orders = list(permutations(order))
    assert rounds % len(orders) == 0
    schedule = orders * (rounds // len(orders))
    rng.shuffle(schedule)
    for index, order in enumerate(schedule):
        for name in order:
            output = read([programs[name]])
            checks = [s for s in output.splitlines() if s.startswith(("check ", "cpu "))]
            if reference is None:
                reference = checks
                print(*checks, sep="\n", flush=True)
            assert checks == reference
            for line in output.splitlines():
                if line not in checks:
                    workload, value = line.split()
                    rows.append((index, name, workload, float(value)))
    with open(ROOT / "alignment-samples.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["round","variant","workload","ns_per_operation"])
        writer.writerows(rows)
    for workload in dict.fromkeys(row[2] for row in rows):
        by = {name:{i:v for i,n,w,v in rows if n==name and w==workload} for name in programs}
        print(workload, "median ns/op", {name:round(median(x.values()),2) for name,x in by.items()})
        for name in by.keys() - {"aligned"}:
            pct = [(by[name][i]/by["aligned"][i]-1)*100 for i in range(rounds)]
            # Descriptive paired spread; CI is for repeated blocks on this VM.
            boot = sorted(median(rng.choices(pct,k=rounds)) for _ in range(5000))
            print(f"{workload} {name}/aligned: {median(pct):+.2f}% [paired bootstrap 95% {boot[125]:+.2f}%, {boot[4874]:+.2f}%]")

def main():
    run(["git","worktree","add","--detach",WORK,"HEAD"],cwd=ROOT)
    if (ROOT / "Cargo.lock").exists():
        shutil.copyfile(ROOT/"Cargo.lock",WORK/"Cargo.lock")
    cargo()
    lib = BUILD / TARGET / "release" / "libdryoc.rlib"
    programs = {}
    if "--objects-only" not in sys.argv:
        programs["stock" if WINDOWS else "aligned"] = install_program("stock",lib)
    if WINDOWS:
        for file in KERNELS:
            # Use the upstream inline-asm sites to identify where fixed NOPs go.
            src = read(["git","show","5372ead:"+file])
            (WORK / file).write_text(src.replace(".p2align 6",MARKER)+"\n")
        cargo("--emit=asm,link")
        asm, = DEPS.glob("dryoc-*.s")
        programs.update(windows_pair(asm,lib))
    else:
        for file in KERNELS:
            p=WORK/file
            p.write_text(p.read_text().replace(".p2align 6",""))
        cargo()
        programs["natural"] = install_program("natural",lib)
    if "--objects-only" not in sys.argv:
        compare(programs)

if __name__ == "__main__":
    main()
