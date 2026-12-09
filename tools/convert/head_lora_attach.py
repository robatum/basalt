"""--head-lora ADAPTER --into PACK.basalt: a LoRA adapter of the output head, merged into the pack's head.

ADAPTER is a llama.cpp LoRA GGUF (adapter.type lora: output.weight.lora_a [in, r] and output.weight.lora_b [r, vocab],
the scale adapter.lora.alpha / r, or 1 without an alpha) or a PEFT adapter (a directory with adapter_config.json and
adapter_model.safetensors, or the safetensors file with adapter_config.json beside it: lm_head's lora_A [r, in] and
lora_B [vocab, r], the scale lora_alpha / r, lora_alpha / sqrt(r) with use_rslora). An adapter that changes any other
tensor is refused, and so is one whose width or vocabulary is not the pack's.

Every form of the head the pack holds becomes W + scale * B A: the values as the pack stores them plus the low-rank
term in float64, rounded once more in the same form (the int8 rows of head_i8: amax / 127 per row, ties to even; the
GGUF type of output.weight: Q8_0 or Q6_K, the converter's own rounding). The merged forms are the `head_lora` section
(the int8 rows first, then the GGUF rows at the next kTensorAlign); meta.head_i8.section and
meta.tensors['output.weight'].section point at it and meta.head_lora records the adapter. No other section moves,
--roll-back restores the pack bit for bit, and the engine reads the head as before: the same bytes in the same form,
so decoding costs what it did.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import ggufq  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import TENSOR_ALIGN, ModelFile, append_section  # noqa: E402

SECTION = "head_lora"
I8_ALIGN = 256            # checkpoint.I8_ALIGN: the int8 head's codes, then its scales, each I8_ALIGN-aligned
ROWS_PER_STEP = 4096
GGUF_FORMS = {"Q8_0": S.q8_0, "Q6_K": S.q6_k}
PEFT_KEYS = ("lora_A", "lora_B")
SAFETENSORS_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}


class AdapterError(Exception):
    """An adapter this tool does not merge, or one that does not fit the pack; the message says why."""


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(64 << 20):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ the adapter
class Adapter:
    """A [r, in] and B [vocab, r] as float32, and the scale the term takes: delta = scale * B A."""

    def __init__(self, a: np.ndarray, b: np.ndarray, scale: float, record: dict, arch: str | None = None):
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1] or a.shape[0] < 1:
            raise AdapterError(f"lora_a is {list(a.shape)} and lora_b {list(b.shape)}: "
                               "not [r, in] and [vocab, r] of one rank")
        if not (np.isfinite(a).all() and np.isfinite(b).all()) or not math.isfinite(scale):
            raise AdapterError("the adapter holds a non-finite value")
        self.a = np.ascontiguousarray(a, dtype=np.float32)
        self.b = np.ascontiguousarray(b, dtype=np.float32)
        self.scale = float(scale)
        self.rank, self.n_in = self.a.shape
        self.n_out = self.b.shape[0]
        self.arch = arch
        self.record = record

    def rows(self, r0: int, r1: int) -> np.ndarray:
        """scale * B[r0:r1] A in float64, [r1 - r0, in]."""
        return self.scale * (self.b[r0:r1].astype(np.float64) @ self.a.astype(np.float64))


def read_adapter(path: Path) -> Adapter:
    path = Path(path)
    if path.is_dir():
        return _read_peft(path / "adapter_model.safetensors", path / "adapter_config.json")
    if not path.is_file():
        raise AdapterError(f"missing adapter: {path}")
    with path.open("rb") as f:
        magic = f.read(4)
    if magic == b"GGUF":
        return _read_gguf(path)
    return _read_peft(path, path.parent / "adapter_config.json")


def _gguf_matrix(g: GGUFFile, t, path: Path) -> np.ndarray:
    """A 2-D adapter tensor as float32 [ne1, ne0]."""
    if len(t.shape) != 2:
        raise AdapterError(f"{path.name}: {t.name} is {t.shape}, not a matrix")
    nbytes = t.expected_bytes()
    try:
        qtype = ggufq.GGMLQuantizationType(t.type_id)
    except ValueError:
        qtype = None
    if nbytes is None or qtype is None:
        raise AdapterError(f"{path.name}: {t.name} is {t.type_name}, a type this tool does not read")
    raw = np.fromfile(path, dtype=np.uint8, count=nbytes, offset=g.data_start + t.offset)
    if raw.size != nbytes:
        raise AdapterError(f"{path.name}: {t.name} is truncated")
    ne0, ne1 = int(t.shape[0]), int(t.shape[1])
    return ggufq.dequantize(raw.reshape(ne1, nbytes // ne1), qtype).reshape(ne1, ne0).astype(np.float32)


def _read_gguf(path: Path) -> Adapter:
    try:
        g = GGUFFile(path)
    except (ValueError, KeyError, struct.error) as e:
        raise AdapterError(f"{path.name}: {e}") from None
    md = g.metadata
    if md.get("general.type") != "adapter" or md.get("adapter.type") != "lora":
        raise AdapterError(f"{path.name} is not a LoRA adapter GGUF (general.type {md.get('general.type')!r}, "
                           f"adapter.type {md.get('adapter.type')!r})")
    by = {t.name: t for t in g.tensors}
    want = {"output.weight.lora_a", "output.weight.lora_b"}
    other = sorted(set(by) - want)
    if other:
        raise AdapterError(f"{path.name} also adapts {', '.join(other[:4])}{' ...' if len(other) > 4 else ''}: "
                           "only an adapter of the output head alone is merged")
    if set(by) != want:
        raise AdapterError(f"{path.name} has no output.weight.lora_a / lora_b pair")
    a = _gguf_matrix(g, by["output.weight.lora_a"], path)     # [r, in]
    b = _gguf_matrix(g, by["output.weight.lora_b"], path)     # [vocab, r]
    rank = a.shape[0]
    alpha = md.get("adapter.lora.alpha")
    alpha = float(alpha) if isinstance(alpha, (int, float)) and alpha else None
    scale = alpha / rank if alpha else 1.0                    # llama.cpp: alpha / r, or 1 without an alpha
    rec = {"format": "gguf", "file": path.name, "sha256": sha256_file(path), "rank": rank, "alpha": alpha,
           "scale": scale}
    return Adapter(a, b, scale, rec, md.get("general.architecture"))


def _safetensors(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise AdapterError(f"{path.name} is not a safetensors file")
        (n,) = struct.unpack("<Q", head)
        if n > (64 << 20):
            raise AdapterError(f"{path.name}: a {n}-byte header is not a safetensors header")
        try:
            hdr = json.loads(f.read(n))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise AdapterError(f"{path.name} is not a safetensors file") from None
    base, size = 8 + n, path.stat().st_size
    out = {}
    for name, t in hdr.items():
        if name == "__metadata__":
            continue
        dt = SAFETENSORS_DTYPES.get(t.get("dtype"))
        shape, (o0, o1) = t.get("shape"), t.get("data_offsets", (0, -1))
        if dt is None:
            raise AdapterError(f"{path.name}: {name} is {t.get('dtype')}, not F32, F16 or BF16")
        count = int(np.prod(shape)) if shape else 1
        if o1 - o0 != count * np.dtype(dt).itemsize or base + o1 > size:
            raise AdapterError(f"{path.name}: {name}'s bytes do not match its shape {shape}")
        v = np.fromfile(path, dtype=dt, count=count, offset=base + o0)
        if dt is np.uint16:                                   # BF16 words
            v = (v.astype(np.uint32) << 16).view(np.float32)
        out[name] = v.astype(np.float32).reshape(shape)
    return out


def _read_peft(path: Path, cfg_path: Path) -> Adapter:
    if not path.is_file():
        raise AdapterError(f"missing adapter weights: {path}")
    if not cfg_path.is_file():
        raise AdapterError(f"missing {cfg_path.name} beside {path.name}: it holds the adapter's rank and alpha")
    try:
        cfg = json.loads(cfg_path.read_text())
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise AdapterError(f"{cfg_path}: {e}") from None
    if cfg.get("peft_type", "LORA") != "LORA":
        raise AdapterError(f"{cfg_path.name}: peft_type {cfg.get('peft_type')!r}, not LORA")
    if cfg.get("fan_in_fan_out"):
        raise AdapterError(f"{cfg_path.name}: fan_in_fan_out adapters are not merged")
    if cfg.get("modules_to_save"):
        raise AdapterError(f"{cfg_path.name}: modules_to_save {cfg['modules_to_save']} replaces whole modules; "
                           "only a LoRA of the output head is merged")
    tensors = _safetensors(path)
    found: dict[str, np.ndarray] = {}
    for name, v in tensors.items():
        parts = name.split(".")
        key = next((k for k in PEFT_KEYS if k in parts), None)
        if key is None or "lm_head" not in parts:
            raise AdapterError(f"{path.name} also adapts {name}: "
                               "only an adapter of the output head (lm_head) is merged")
        if key in found:
            raise AdapterError(f"{path.name} holds two lm_head {key} tensors")
        found[key] = v
    if set(found) != set(PEFT_KEYS):
        raise AdapterError(f"{path.name} has no lm_head lora_A / lora_B pair")
    a, b = found["lora_A"], found["lora_B"]
    if a.ndim != 2:
        raise AdapterError(f"{path.name}: lora_A is {list(a.shape)}, not [r, in]")
    rank = a.shape[0]
    r_cfg = cfg.get("rank_pattern", {}).get("lm_head", cfg.get("r"))
    if r_cfg is not None and int(r_cfg) != rank:
        raise AdapterError(f"{cfg_path.name} says rank {r_cfg}, lora_A has {rank} rows")
    alpha = cfg.get("alpha_pattern", {}).get("lm_head", cfg.get("lora_alpha"))
    alpha = float(alpha) if alpha is not None else float(rank)
    rslora = bool(cfg.get("use_rslora"))
    scale = alpha / math.sqrt(rank) if rslora else alpha / rank
    rec = {"format": "peft", "file": path.name, "sha256": sha256_file(path), "config_sha256": sha256_file(cfg_path),
           "rank": rank, "alpha": alpha, "rslora": rslora, "scale": scale,
           "base_model": cfg.get("base_model_name_or_path")}
    return Adapter(a, b, scale, rec)


# ------------------------------------------------------------------ the head's forms, merged
def merge_i8_rows(codes: np.ndarray, scales: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """int8 rows [rows, in] with FP32 row scales, plus delta [rows, in] -> the same form, rounded as
    checkpoint.i8_quantize (amax / 127 per row, ties to even, clamped to +-127)."""
    w = codes.astype(np.float64) * scales.astype(np.float32).astype(np.float64)[:, None]   # exact
    x = (w + delta).astype(np.float32)
    if not np.isfinite(x).all():
        raise AdapterError("the merged head holds a non-finite value")
    s = (np.abs(x).max(1) / np.float32(127)).astype(np.float32)
    q = np.clip(np.rint(x / np.where(s > 0, s, 1)[:, None]), -127, 127) * (s > 0)[:, None]
    return q.astype(np.int8), s


def merge_gguf_rows(raw: np.ndarray, type_name: str, n_in: int, delta: np.ndarray) -> bytes:
    """GGUF rows of `type_name` (raw bytes [rows, row_bytes]) plus delta [rows, in] -> the same type's bytes."""
    w = ggufq.dequantize(raw, ggufq.GGMLQuantizationType[type_name]).reshape(-1, n_in)
    x = (w.astype(np.float64) + delta).astype(np.float32)
    if not np.isfinite(x).all():
        raise AdapterError("the merged head holds a non-finite value")
    return GGUF_FORMS[type_name](x)


def head_forms(m: ModelFile, meta: dict) -> list[dict]:
    """The forms of the output head the pack holds, each {kind, in, out, file offset of its bytes, ...}."""
    forms = []
    rec = meta.get("head_i8")
    if rec:
        if rec.get("scale", "fp32") != "fp32":
            raise AdapterError(f"meta.head_i8 has {rec.get('scale')} scales; the int8 head reads FP32")
        sec = rec.get("section", "head_i8")
        if sec not in m.sections:
            raise AdapterError(f"meta.head_i8 names the section {sec}, which the pack does not have")
        off, size = m.section(sec)
        n_in, n_out, so = int(rec["in"]), int(rec["out"]), int(rec["scales_offset"])
        if so < n_in * n_out or so + 4 * n_out > size:
            raise AdapterError("meta.head_i8 does not fit its section")
        forms.append({"kind": "head_i8", "in": n_in, "out": n_out, "codes": off, "scales": off + so})
    t = (meta.get("tensors") or {}).get("output.weight")
    if t:
        if t.get("section", "gguf") != "gguf":
            raise AdapterError(f"meta.tensors['output.weight'] is in the {t['section']} section already")
        if t.get("type") not in GGUF_FORMS:
            raise AdapterError(f"output.weight is {t.get('type')}; the merge rounds {', '.join(GGUF_FORMS)} heads")
        n_in, n_out = (int(d) for d in t["shape"])
        block, bb = {"Q8_0": (32, 34), "Q6_K": (256, 210)}[t["type"]]
        if n_in % block or int(t["bytes"]) != n_out * (n_in // block) * bb:
            raise AdapterError(f"output.weight's size does not match {t['type']} {t['shape']}")
        forms.append({"kind": t["type"], "in": n_in, "out": n_out, "row_bytes": n_in // block * bb,
                      "rows": m.section("gguf")[0] + int(t["offset"])})
    if not forms:
        raise AdapterError("the pack holds no output head of its own (no head_i8, no output.weight)")
    if len({(f["in"], f["out"]) for f in forms}) != 1:
        raise AdapterError("the pack's forms of the head disagree on its shape")
    return forms


def check_fit(ad: Adapter, meta: dict, forms: list[dict]) -> None:
    kv = meta.get("gguf_kv") or {}
    arch = kv.get("general.architecture")
    n_in, n_out = forms[0]["in"], forms[0]["out"]
    width = kv.get(f"{arch}.embedding_length")
    if ad.arch is not None and arch is not None and ad.arch != arch:
        raise AdapterError(f"the adapter is for {ad.arch}, the pack is {arch}")
    if width is not None and int(width) != n_in:
        raise AdapterError(f"the pack's head reads {n_in} values, its embedding_length is {width}")
    if ad.n_in != n_in:
        raise AdapterError(f"the adapter's lora_a reads {ad.n_in} values, the pack's head {n_in} (another model)")
    if ad.n_out != n_out:
        raise AdapterError(f"the adapter's lora_b has {ad.n_out} rows, the pack's head {n_out} (another vocabulary)")


def section_plan(forms: list[dict]) -> tuple[list[dict], int]:
    """Where each merged form lies in the section: the int8 rows (codes, then scales at scales_offset) first, the GGUF
    rows at the next kTensorAlign. Returns the forms with `at` (and `scales_offset`) set, and the section's size."""
    pos = 0
    for f in sorted(forms, key=lambda f: f["kind"] != "head_i8"):
        if f["kind"] == "head_i8":
            codes = f["in"] * f["out"]
            f["at"], f["scales_offset"] = 0, codes + (-codes) % I8_ALIGN
            end = f["scales_offset"] + 4 * f["out"]
            pos = end + (-end) % I8_ALIGN
        else:
            pos += (-pos) % TENSOR_ALIGN
            f["at"] = pos
            pos += f["out"] * f["row_bytes"]
    return forms, pos


def write_section(pack: Path, forms: list[dict], ad: Adapter, out, log=print) -> int:
    """The merged forms into `out` (a file opened for writing), step by step over the rows; returns its size."""
    forms, total = section_plan(forms)
    n_out, n_in = forms[0]["out"], forms[0]["in"]
    for f in forms:
        out.seek(f["at"])
        scales = []
        for r0 in range(0, n_out, ROWS_PER_STEP):
            r1 = min(n_out, r0 + ROWS_PER_STEP)
            delta = ad.rows(r0, r1)
            if f["kind"] == "head_i8":
                codes = np.fromfile(pack, dtype=np.int8, count=(r1 - r0) * n_in,
                                    offset=f["codes"] + r0 * n_in).reshape(r1 - r0, n_in)
                sc = np.fromfile(pack, dtype="<f4", count=r1 - r0, offset=f["scales"] + 4 * r0)
                q, s = merge_i8_rows(codes, sc, delta)
                out.write(q.tobytes())
                scales.append(s)
            else:
                raw = np.fromfile(pack, dtype=np.uint8, count=(r1 - r0) * f["row_bytes"],
                                  offset=f["rows"] + r0 * f["row_bytes"]).reshape(r1 - r0, f["row_bytes"])
                out.write(merge_gguf_rows(raw, f["kind"], n_in, delta))
            if r1 == n_out or (r0 // ROWS_PER_STEP) % 16 == 15:
                log(f"  {f['kind']}: {r1}/{n_out} rows", flush=True)
        if f["kind"] == "head_i8":
            out.seek(f["scales_offset"])
            out.write(np.concatenate(scales).astype("<f4").tobytes())
    out.seek(total)
    out.truncate(total)
    return total


def merged_meta(meta: dict, forms: list[dict], ad: Adapter, total: int) -> dict:
    meta = json.loads(json.dumps(meta))
    kinds = []
    for f in forms:
        if f["kind"] == "head_i8":
            rec = meta["head_i8"]
            end = f["scales_offset"] + 4 * f["out"]
            rec.update({"section": SECTION, "bytes": end + (-end) % I8_ALIGN, "scales_offset": f["scales_offset"]})
            rec["from"] = f"{rec.get('from', 'the pack')}; then meta.head_lora's LoRA merged and rounded again"
        else:
            meta["tensors"]["output.weight"].update({"section": SECTION, "offset": f["at"]})
        kinds.append(f["kind"])
    meta["head_lora"] = {"section": SECTION, "bytes": total, "forms": kinds, "adapter": ad.record,
                         "merge": "W + scale * B A: the head's values as the pack stored them plus the term in "
                                  "float64, rounded once more in each form; the pack's own head is kept where it was"}
    return meta


def add_head_lora(a, source_record=None) -> None:
    """--head-lora with --into: the merged head joins the pack as the head_lora section; no other section moves."""
    pack = Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if SECTION in m.sections or meta.get("head_lora"):
        die(f"{pack} has a merged head LoRA already (--roll-back with its --undo-dir first)")
    try:
        ad = read_adapter(Path(a.head_lora))
        forms = head_forms(m, meta)
        check_fit(ad, meta, forms)
    except AdapterError as e:
        die(str(e))
    base = ad.record.get("base_model")
    name = meta.get("name") or (meta.get("gguf_kv") or {}).get("general.name")
    if base and name and base.split("/")[-1].lower() not in str(name).lower():
        print(f"note: the adapter names {base} as its base model, the pack is {name}", flush=True)
    print(f"merging a rank-{ad.rank} head LoRA (scale {ad.scale:g}) into {', '.join(f['kind'] for f in forms)} "
          f"[{forms[0]['out']} x {forms[0]['in']}]", flush=True)
    with tempfile.TemporaryDirectory(dir=pack.parent) as tmp:
        sec = Path(tmp) / "head_lora.bin"
        try:
            with open(sec, "w+b") as f:
                total = write_section(pack, forms, ad, f)
        except AdapterError as e:
            die(str(e))
        meta = merged_meta(meta, forms, ad, total)
        if source_record is not None:
            meta.setdefault("sources", []).append(source_record(Path(a.head_lora) if Path(a.head_lora).is_file()
                                                                else Path(a.head_lora) / "adapter_model.safetensors"))
        try:
            append_section(str(pack), SECTION, str(sec),
                           json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), a.undo_dir)
        except (ValueError, FileExistsError) as e:
            die(str(e))
    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")
