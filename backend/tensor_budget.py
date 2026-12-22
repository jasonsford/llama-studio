"""GPU weight-budget accounting for llama.cpp --override-tensor offloads.

llama.cpp can move tensors matching a regex out of GPU memory with
``-ot/--override-tensor <pattern>=<buffer>`` (buffers ``CPU`` and ``SSD``
both free VRAM), and ``-otd/--override-tensor-draft`` for ``--model-draft``
weights. A model's file size then overstates what a load needs on the GPU,
so the fit checks reject models that would actually run. Qwen4-35B-A3B is
the poster child: its shard 2 is a single ``per_layer_token_embd.weight``
(128 x 160,003,584, IQ4_NL — ~10.7 GiB of pure per-layer n-gram lookup
table) that normal operation keeps on the CPU.

This module measures, per weight file, how many bytes the patterns move off
the GPU using exact GGUF tensor geometry (element count x per-type block
size). Types whose size is not in :data:`GGML_TYPE_SIZES` degrade safely:
their tensors are excluded from the offload total and reported, so the
budget never subtracts more than it can prove.

Type sizes are the canonical GGML block geometry (QK_K=256, QK8_0=32,
QK4_NL=32), cross-checked against the local llama.cpp source and, where
the models on disk exercise them, against real shard file sizes.
"""

import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

GIB = 1024 ** 3

# GGML type id -> (blck_size, type_size bytes). ids per ggml.h; geometry per
# the ggml_type_traits table in llama.cpp's ggml.c. Entries marked [v] were
# verified byte-exact against real GGUF shards on disk (per-tensor
# offset-diff == table size); the rest are the canonical block geometry.
# Types absent from this table (Q8_K, MXFP4, NVFP4, TQ1_0, TQ2_0, Q1_0,
# Q2_0, ...) report unknown size and are conservatively kept out of any
# offload total — under-subtracting only over-estimates GPU need.
GGML_TYPE_SIZES: Dict[int, Tuple[int, int]] = {
    0: (1, 4),       # F32 [v]
    1: (1, 2),       # F16 [v]
    2: (32, 18),     # Q4_0
    3: (32, 20),     # Q4_1
    6: (32, 22),     # Q5_0
    7: (32, 24),     # Q5_1
    8: (32, 34),     # Q8_0 [v]
    9: (32, 40),     # Q8_1 (half + float + 32 x i8, C alignment)
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K [v]
    12: (256, 144),  # Q4_K [v]
    13: (256, 176),  # Q5_K [v]
    14: (256, 210),  # Q6_K (ql 128 + qh 64 + scales 16 + d 2) [v]
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS [v]
    18: (256, 98),   # IQ3_XXS [v]
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL (QK4_NL = 32) [v]
    21: (256, 110),  # IQ3_S [v]
    22: (256, 82),   # IQ2_S (d 2 + qs 64 + qh 8 + scales 8) [v]
    23: (256, 136),  # IQ4_XS (d 2 + scales_h 2 + scales_l 4 + qs 128) [v]
    24: (1, 1),      # I8
    25: (1, 2),      # I16
    26: (1, 4),      # I32
    27: (1, 8),      # I64
    28: (1, 8),      # F64
    29: (256, 56),   # IQ1_M (qs 32 + qh 16 + scales 8; mirror-derived)
    30: (1, 2),      # BF16 [v]
    43: (1, 1),      # F8_E4M3
}

# Buffers that move a tensor off the GPU. Anything else (e.g. an explicit
# device name) is parsed but does not reduce the budget.
OFFLOAD_BUFFERS = {"CPU", "SSD"}

# Mirrors config_manager._SPLIT_RE (kept local to avoid an import cycle:
# config_manager imports this module).
_SPLIT_RE = re.compile(
    r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE
)


def tensor_bytes(dimensions, type_id: int) -> Optional[int]:
    """Exact byte size of one GGUF tensor, or None when the type is unknown.

    Quantized types round the element count up to whole blocks, matching
    llama.cpp's buffer allocation.
    """
    spec = GGML_TYPE_SIZES.get(type_id)
    if spec is None:
        return None
    blck, size = spec
    n = 1
    for d in dimensions:
        n *= int(d)
    if n == 0:
        return 0
    return math.ceil(n / blck) * size


def shard_paths(path) -> List[Path]:
    """Every shard of a possibly-multipart GGUF, in order; [path] when single."""
    path = Path(path)
    m = _SPLIT_RE.match(path.name)
    if not m:
        return [path]
    base, total = m.group("base"), int(m.group("total"))
    return [
        path.with_name(f"{base}-{i:05d}-of-{total:05d}.gguf")
        for i in range(1, total + 1)
    ]


# (path, mtime, size) -> [(tensor name, bytes|None)] | None (parse failure).
# Same pattern as gguf_metadata_parser._GGUF_FIELDS_CACHE: header-only parse
# is ~0.2s for a 20 GiB shard, but rescans should not repeat it.
_TENSOR_CACHE: Dict[Tuple[str, int, int], Optional[List[Tuple[str, Optional[int]]]]] = {}


def tensor_sizes(path) -> Optional[List[Tuple[str, Optional[int]]]]:
    """(name, bytes|None) for every tensor in one GGUF shard, cached by mtime.

    ``bytes`` is None for tensor types this module cannot size (see
    GGML_TYPE_SIZES). Returns [] for a missing/empty file and None when the
    file exists but fails to parse — callers must not treat those alike.
    """
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return []
    key = (str(path), int(st.st_mtime), st.st_size)
    if key in _TENSOR_CACHE:
        return _TENSOR_CACHE[key]
    result: Optional[List[Tuple[str, Optional[int]]]] = []
    try:
        from gguf_parser import GGUFParser
        parser = GGUFParser(str(path))
        parser.parse()
        result = [
            (t["name"], tensor_bytes(t.get("dimensions") or (), t.get("type")))
            for t in parser.tensors_info
        ]
    except Exception as e:
        logger.warning(f"⚠ GGUF tensor enumeration failed for {path}: {type(e).__name__}: {e}")
        result = None
    _TENSOR_CACHE[key] = result
    return result


def parse_override_specs(
    value: Optional[str],
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Parse an --override-tensor value into ([(pattern, BUFFER)], warnings).

    llama.cpp accepts a comma-separated ``pattern=buffer`` list; buffers are
    upper-cased for comparison against OFFLOAD_BUFFERS. Malformed entries are
    reported, never fatal — the script still launches, llama.cpp just ignores
    (or rejects) what we cannot read.
    """
    specs: List[Tuple[str, str]] = []
    warnings: List[str] = []
    if not value:
        return specs, warnings
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            warnings.append(f"--override-tensor entry {part!r} has no '=BUFFER' and was ignored")
            continue
        # Split on the FIRST '=': the pattern is a regex and may itself
        # contain '=' inside character classes; the buffer never does.
        pattern, _, buffer = part.partition("=")
        pattern, buffer = pattern.strip(), buffer.strip()
        if not pattern or not buffer:
            warnings.append(f"--override-tensor entry {part!r} is missing a pattern or buffer and was ignored")
            continue
        specs.append((pattern, buffer.upper()))
    return specs, warnings


@dataclass
class OffloadBudget:
    """How many GB of the weight files --override-tensor moves off the GPU."""
    offloaded_gb: float = 0.0
    applied_specs: List[Tuple[str, str]] = field(default_factory=list)
    matched_bytes: int = 0
    warnings: List[str] = field(default_factory=list)


def _compile(specs: List[Tuple[str, str]], warnings: List[str]):
    compiled = []
    for pattern, buffer in specs:
        if buffer not in OFFLOAD_BUFFERS:
            logger.debug(f"   [offload] {pattern}={buffer}: not an offload buffer, ignored")
            continue
        try:
            compiled.append((re.compile(pattern), pattern, buffer))
        except re.error as e:
            warnings.append(f"--override-tensor pattern {pattern!r} is not a valid regex ({e}); ignored")
    return compiled


def offload_budget(
    main_files: List[Path],
    draft_files: List[Path],
    main_specs: List[Tuple[str, str]],
    draft_specs: List[Tuple[str, str]],
) -> OffloadBudget:
    """Measure the GPU-weight bytes freed by the given override-tensor specs.

    ``main_specs`` apply to the model (and its --mmproj), ``draft_specs`` to
    --model-draft weights only, mirroring llama.cpp's -ot / -otd scoping.
    Matching is ``re.search`` (substring-style), like llama.cpp's own
    pattern matching against tensor names.
    """
    budget = OffloadBudget()
    groups = (
        (main_files, _compile(main_specs, budget.warnings), main_specs),
        (draft_files, _compile(draft_specs, budget.warnings), draft_specs),
    )
    matched_patterns = set()
    unknown_matched = 0
    for files, compiled, raw_specs in groups:
        if not compiled or not files:
            continue
        for file_path in files:
            for shard in shard_paths(file_path):
                tensors = tensor_sizes(shard)
                if tensors is None:
                    budget.warnings.append(
                        f"could not read tensor sizes from {shard.name}; "
                        "offloaded GB may be under-counted"
                    )
                    continue
                for name, size in tensors:
                    hits = [(pattern) for rx, pattern, _ in compiled if rx.search(name)]
                    if not hits:
                        continue
                    if size is None:
                        unknown_matched += 1
                        continue
                    budget.matched_bytes += size
                    matched_patterns.update(hits)
    if unknown_matched:
        budget.warnings.append(
            f"{unknown_matched} tensor(s) matched an offload pattern but their GGUF "
            "type is newer than this build's size table; they were NOT subtracted "
            "(the GPU need stays conservative)"
        )
    for raw_specs in (main_specs, draft_specs):
        for pattern, buffer in raw_specs:
            if buffer in OFFLOAD_BUFFERS and pattern not in matched_patterns:
                budget.warnings.append(
                    f"--override-tensor {pattern}={buffer} matched no tensors in the "
                    "weight files; check the pattern (it is a regex matched against "
                    "tensor names) or that the model actually contains it"
                )
    budget.applied_specs = [
        (p, b) for p, b in main_specs + draft_specs if b in OFFLOAD_BUFFERS
    ]
    budget.offloaded_gb = round(budget.matched_bytes / GIB, 2)
    return budget
