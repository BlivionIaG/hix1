#!/usr/bin/env python3
"""ISA and metadata audit gate for offline-compiled gfx900 (Vega 56) Wave64 .hsaco objects."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_RDNA_OPS = (
    "v_dot4c_i32_i8",
    "v_dot2_f32_f16",
    "v_dot2c_f32_f16",
    "v_permlane16_b32",
    "v_permlanex16_b32",
)


def run_tool(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")
    return proc.stdout


def parse_note_kernels(notes_text: str) -> dict[str, dict[str, int]]:
    kernels: dict[str, dict[str, int]] = {}
    cur: dict[str, int | str] = {}

    def _flush() -> None:
        if ".name" in cur:
            name = str(cur.pop(".name"))
            kernels[name] = {k: int(v) for k, v in cur.items()}

    for line in notes_text.splitlines():
        s = line.strip()
        if s.startswith("- .args:") or s.startswith("---"):
            _flush()
            cur = {}
            continue
        m_name = re.match(r"^\.name:\s+(.+)$", s)
        if m_name:
            cur[".name"] = m_name.group(1).strip()
            continue
        m_int = re.match(r"^\.(wavefront_size|vgpr_count|sgpr_count|private_segment_fixed_size|group_segment_fixed_size|max_flat_workgroup_size):\s+(\d+)$", s)
        if m_int:
            cur[m_int.group(1)] = int(m_int.group(2))
    _flush()
    return kernels


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hsaco", required=True)
    ap.add_argument("--llvm-objdump", required=True)
    ap.add_argument("--llvm-readobj", required=True)
    ap.add_argument("--mcpu", default="gfx900")
    ap.add_argument("--max-vgprs", type=int, default=64)
    ap.add_argument("--require-kernel", action="append", default=[])
    ap.add_argument("--forbid-insn", action="append", default=[])
    args = ap.parse_args()

    hsaco = Path(args.hsaco)
    raw = hsaco.read_bytes()
    if raw[:4] != b"\x7fELF" or raw[4] != 2:
        raise SystemExit(f"{hsaco}: not 64-bit ELF")

    notes = run_tool([args.llvm_readobj, "--notes", str(hsaco)])
    kernels = parse_note_kernels(notes)
    if not kernels:
        raise SystemExit(f"{hsaco}: no AMDGPU kernels found in .note")

    for req in args.require_kernel:
        if req not in kernels:
            raise SystemExit(f"{hsaco}: missing required kernel {req!r}")

    for name, info in sorted(kernels.items()):
        wf = info.get("wavefront_size", 0)
        scratch = info.get("private_segment_fixed_size", -1)
        vgpr = info.get("vgpr_count", -1)
        if wf != 64:
            raise SystemExit(f"{name}: wavefront_size={wf} != 64 (Vega 56 requires Wave64)")
        if scratch != 0:
            raise SystemExit(f"{name}: scratch private_segment_fixed_size={scratch} != 0")
        if vgpr < 0 or vgpr > args.max_vgprs:
            raise SystemExit(f"{name}: vgpr_count={vgpr} > max_vgprs={args.max_vgprs}")

    disasm = run_tool([args.llvm_objdump, "-d", f"--mcpu={args.mcpu}", str(hsaco)])
    if f'"{ "amdgpu-amd-amdhsa-unknown-" + args.mcpu }"' not in disasm and args.mcpu not in disasm:
        raise SystemExit(f"{hsaco}: disassembly missing target {args.mcpu}")
    for op in list(FORBIDDEN_RDNA_OPS) + list(args.forbid_insn):
        if op in disasm:
            raise SystemExit(f"{hsaco}: forbidden instruction {op!r} found in {args.mcpu} code object")

    summary = ", ".join(f"{k}(v={v['vgpr_count']},s={v['sgpr_count']})" for k, v in sorted(kernels.items()))
    print(f"ISA audit PASS [{args.mcpu} wave64 0B-scratch]: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
