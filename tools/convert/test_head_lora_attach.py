"""The head LoRA merge (head_lora_attach.py): the adapter readers, the merged head against a double-precision reference
of W + scale * B A, the refusals, and the attach / roll-back on a small pack.

With BASALT_HEAD_LORA_ADAPTER (a LoRA GGUF of a real head) the adapter's term is checked too; BASALT_HEAD_LORA_PEFT (its
PEFT directory) compares the two releases of it; BASALT_HEAD_LORA_PACK (a pack of its model) merges the pack's real head
into a copy of that head alone and checks its logits."""
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ggufq  # noqa: E402
import head_lora_attach as H  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile, ModelWriter, undo_append  # noqa: E402


def rng(seed):
    return np.random.default_rng(seed)


def i8_head(w):
    s = (np.abs(w).max(1) / np.float32(127)).astype(np.float32)
    q = np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8)
    return q, s


def deq(form, blob, n_out, n_in):
    """The head's values as the engine reads them, float64 [n_out, n_in]."""
    if form == "head_i8":
        q, s = blob
        return q.astype(np.float64) * s.astype(np.float32).astype(np.float64)[:, None]
    raw = np.frombuffer(blob, dtype=np.uint8).reshape(n_out, -1)
    return ggufq.dequantize(raw, ggufq.GGMLQuantizationType[form]).reshape(n_out, n_in).astype(np.float64)


def merge(form, blob, n_in, ad):
    n_out = ad.n_out
    if form == "head_i8":
        return H.merge_i8_rows(blob[0], blob[1], ad.rows(0, n_out))
    raw = np.frombuffer(blob, dtype=np.uint8).reshape(n_out, -1)
    return H.merge_gguf_rows(raw, form, n_in, ad.rows(0, n_out))


def base_head(form, w):
    return i8_head(w) if form == "head_i8" else {"Q8_0": S.q8_0, "Q6_K": S.q6_k}[form](w)


def write_gguf_adapter(path, a, b, alpha=None, arch="qwen4exp", extra=None, dtype="F16"):
    g = GGUFWriter()
    g.add("general.architecture", arch)
    g.add("general.type", "adapter")
    g.add("adapter.type", "lora")
    if alpha is not None:
        g.add("adapter.lora.alpha", float(alpha), "f32")
    np_dt = {"F16": "<f2", "F32": "<f4"}[dtype]
    g.add_raw("output.weight.lora_a", [a.shape[1], a.shape[0]], dtype, a.astype(np_dt).tobytes())
    g.add_raw("output.weight.lora_b", [b.shape[1], b.shape[0]], dtype, b.astype(np_dt).tobytes())
    for name, arr in (extra or {}).items():
        g.add_f32(name, arr)
    return g.write(path)


def write_peft_adapter(d, a, b, cfg=None, extra=None):
    d.mkdir(parents=True, exist_ok=True)
    tensors = {"base_model.model.lm_head.lora_A.weight": a, "base_model.model.lm_head.lora_B.weight": b} | (extra or {})
    hdr, blobs, off = {}, [], 0
    for name, v in tensors.items():
        bf = (np.ascontiguousarray(v, dtype=np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
        hdr[name] = {"dtype": "BF16", "shape": list(v.shape), "data_offsets": [off, off + len(bf)]}
        blobs.append(bf)
        off += len(bf)
    h = json.dumps(hdr).encode()
    (d / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    c = {"peft_type": "LORA", "r": a.shape[0], "lora_alpha": a.shape[0], "target_modules": ["lm_head"],
         "fan_in_fan_out": False, "modules_to_save": None}
    (d / "adapter_config.json").write_text(json.dumps(c | (cfg or {})))
    return d


def bf16(x):
    return ((np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) >> 16) << 16).view(np.float32)


class Term(unittest.TestCase):
    def test_rows_are_the_float64_product(self):
        r = rng(1)
        a, b = r.standard_normal((5, 256)).astype(np.float32), r.standard_normal((300, 5)).astype(np.float32)
        ad = H.Adapter(a, b, 1.75, {})
        ref = np.zeros((300, 256))
        for k in range(5):                                    # the term rank by rank, in float64
            ref += 1.75 * np.outer(b[:, k].astype(np.float64), a[k].astype(np.float64))
        got = np.concatenate([ad.rows(0, 128), ad.rows(128, 300)])
        self.assertLess(np.abs(got - ref).max(), 1e-12 * np.abs(ref).max())


class Merge(unittest.TestCase):
    N_IN, N_OUT, RANK = 512, 768, 7

    def case(self, form, seed, gain):
        r = rng(seed)
        w = (r.standard_normal((self.N_OUT, self.N_IN)) * 0.02).astype(np.float32)
        a = (r.standard_normal((self.RANK, self.N_IN)) * 0.05).astype(np.float32)
        b = (r.standard_normal((self.N_OUT, self.RANK)) * gain).astype(np.float32)
        ad = H.Adapter(a, b, 37 / self.RANK, {})
        blob = base_head(form, w)
        return blob, ad, merge(form, blob, self.N_IN, ad)

    def check(self, form, seed, gain):
        blob, ad, out = self.case(form, seed, gain)
        target = deq(form, blob, self.N_OUT, self.N_IN) + ad.rows(0, self.N_OUT)      # W + scale B A, float64
        # the merged bytes are the form's own rounding of the float64 target
        if form == "head_i8":
            q, s = i8_head(target.astype(np.float32))
            self.assertTrue(np.array_equal(out[0], q) and np.array_equal(out[1], s))
        else:
            self.assertEqual(out, base_head(form, target.astype(np.float32)))
        got = deq(form, out, self.N_OUT, self.N_IN)
        h = rng(seed + 100).standard_normal((self.N_IN, 16))
        y, y_ref = got @ h, target @ h
        base = deq(form, blob, self.N_OUT, self.N_IN) @ h
        term = (ad.b.astype(np.float64) @ (ad.a.astype(np.float64) @ h)) * ad.scale
        err = np.abs(y - y_ref)
        # the logits move by the term up to one rounding of the merged head, bounded per row by its steps
        if form == "head_i8":
            bound = (out[1].astype(np.float64)[:, None] / 2) * np.abs(h).sum(0)[None, :]
        else:
            step = np.abs(got - target).max(1, keepdims=True) if form == "Q6_K" else None
            if form == "Q8_0":
                d16 = np.frombuffer(out, dtype=np.uint8).reshape(-1, 34)[:, :2].copy().view(np.float16)
                step = d16.astype(np.float64).reshape(self.N_OUT, -1) * 0.5 * (1 + 2.0 ** -9) + 127 * 2.0 ** -11 * \
                    d16.astype(np.float64).reshape(self.N_OUT, -1)
                bound = np.einsum("rb,bc->rc", step, np.abs(h).reshape(-1, 32, 16).sum(1))
            else:
                bound = step * np.abs(h).sum(0)[None, :]
        self.assertTrue((err <= bound * (1 + 1e-6) + 1e-9).all(), f"{form}: error past the rounding bound")
        moved = np.abs((y - base) - term)
        print(f"\n{form} [{self.N_OUT} x {self.N_IN}] rank {self.RANK}: merged logits vs float64 reference max abs "
              f"{err.max():.3g} (rel to |max| {err.max() / np.abs(y_ref).max():.3g}); max of error / bound "
              f"{(err / np.maximum(bound, 1e-30)).max():.3f}; term recovered within rms "
              f"{np.sqrt((moved ** 2).mean() / (term ** 2).mean()):.3g} of its own rms")
        return err.max() / np.abs(y_ref).max(), np.sqrt((moved ** 2).mean() / (term ** 2).mean())

    def test_int8_rows(self):
        e, m = self.check("head_i8", 3, 0.3)
        self.assertLess(e, 0.02)
        self.assertLess(m, 0.05)

    def test_q8_0(self):
        e, m = self.check("Q8_0", 4, 0.3)
        self.assertLess(e, 0.01)
        self.assertLess(m, 0.02)

    def test_q6_k(self):
        e, m = self.check("Q6_K", 5, 0.3)
        self.assertLess(e, 0.03)
        self.assertLess(m, 0.1)

    def test_a_zero_adapter_keeps_the_head(self):
        r = rng(6)
        w = (r.standard_normal((64, 256)) * 0.02).astype(np.float32)
        ad = H.Adapter(np.zeros((3, 256), np.float32), np.zeros((64, 3), np.float32), 1.0, {})
        self.assertEqual(merge("Q8_0", S.q8_0(w), 256, ad), S.q8_0(w))
        q, s = i8_head(w)
        mq, ms = merge("head_i8", (q, s), 256, ad)
        self.assertTrue(np.array_equal(mq, q))
        self.assertLessEqual(np.abs(ms.view(np.int32) - s.view(np.int32)).max(), 1)

    def test_a_large_term_wins_the_argmax(self):
        """A term that pushes one row up by far more than the rounding moves the top logit there in the merged head."""
        r = rng(7)
        w = (r.standard_normal((256, 256)) * 0.02).astype(np.float32)
        h = r.standard_normal(256).astype(np.float32)
        a = h[None, :] / np.float32(np.dot(h, h))             # A h = 1
        b = np.zeros((256, 1), np.float32)
        b[200, 0] = 50.0
        ad = H.Adapter(a, b, 1.0, {})
        for form in ("head_i8", "Q8_0", "Q6_K"):
            blob = base_head(form, w)
            y = deq(form, merge(form, blob, 256, ad), 256, 256) @ h.astype(np.float64)
            self.assertEqual(int(np.argmax(y)), 200, form)


class Readers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        r = rng(8)
        self.a = bf16(r.standard_normal((4, 256)) * 0.1)
        self.b = bf16(r.standard_normal((96, 4)) * 0.1)

    def tearDown(self):
        self.tmp.cleanup()

    def test_gguf_and_peft_read_the_same_adapter(self):
        g = H.read_adapter(write_gguf_adapter(self.t / "a.gguf", self.a, self.b, alpha=8, dtype="F32"))
        p = H.read_adapter(write_peft_adapter(self.t / "peft", self.a, self.b, {"lora_alpha": 8}))
        for x in (g, p):
            self.assertTrue(np.array_equal(x.a, self.a) and np.array_equal(x.b, self.b))
            self.assertEqual((x.rank, x.n_in, x.n_out, x.scale), (4, 256, 96, 2.0))
        self.assertEqual(g.arch, "qwen4exp")
        self.assertEqual(g.record["format"], "gguf")
        st = (self.t / "peft/adapter_model.safetensors").read_bytes()
        self.assertEqual(p.record["sha256"], hashlib.sha256(st).hexdigest())
        # the safetensors file names its directory's config too
        self.assertEqual(H.read_adapter(self.t / "peft/adapter_model.safetensors").scale, 2.0)

    def test_scales(self):
        self.assertEqual(H.read_adapter(write_gguf_adapter(self.t / "n.gguf", self.a, self.b)).scale, 1.0)
        rs = H.read_adapter(write_peft_adapter(self.t / "rs", self.a, self.b, {"lora_alpha": 8, "use_rslora": True}))
        self.assertEqual(rs.scale, 4.0)

    def test_refusals(self):
        cases = {
            "also adapts": lambda: H.read_adapter(write_gguf_adapter(
                self.t / "x.gguf", self.a, self.b, extra={"blk.0.attn_q.weight.lora_a": np.zeros((4, 256))})),
            "also adapts base_model": lambda: H.read_adapter(write_peft_adapter(
                self.t / "x", self.a, self.b, extra={"base_model.model.model.layers.0.q.lora_A.weight": self.a})),
            "says rank 5": lambda: H.read_adapter(write_peft_adapter(self.t / "r", self.a, self.b, {"r": 5})),
            "fan_in_fan_out": lambda: H.read_adapter(write_peft_adapter(self.t / "f", self.a, self.b,
                                                                        {"fan_in_fan_out": True})),
            "not [r, in]": lambda: H.Adapter(self.a, self.b[:, :3], 1.0, {}),
            "non-finite": lambda: H.Adapter(np.full((4, 256), np.nan, np.float32), self.b, 1.0, {}),
            "missing adapter_config": lambda: H.read_adapter(self._lonely_safetensors()),
        }
        for what, fn in cases.items():
            with self.assertRaises(H.AdapterError) as c:
                fn()
            self.assertIn(what.split(" base_model")[0], str(c.exception), what)

    def _lonely_safetensors(self):
        d = write_peft_adapter(self.t / "lonely", self.a, self.b)
        (d / "adapter_config.json").unlink()
        return d / "adapter_model.safetensors"


def tiny_pack(path, w, forms, arch="qwen4exp"):
    """A pack holding just the head in `forms` (head_i8 and/or a GGUF type), with the meta the merge reads."""
    n_out, n_in = w.shape
    wr = ModelWriter(str(path))
    meta = {"name": "Tiny", "gguf_kv": {"general.architecture": arch, f"{arch}.embedding_length": n_in}, "tensors": {}}
    for f in forms:
        if f == "head_i8":
            q, s = i8_head(w)
            so = n_in * n_out + (-(n_in * n_out)) % 256
            body = q.tobytes() + b"\0" * (so - n_in * n_out) + s.astype("<f4").tobytes()
            body += b"\0" * ((-len(body)) % 256)
            wr.add_bytes("head_i8", body)
            meta["head_i8"] = {"section": "head_i8", "bytes": len(body), "in": n_in, "out": n_out, "align": 256,
                               "scales_offset": so, "scale": "fp32"}
        else:
            blob = base_head(f, w)
            wr.add_bytes("gguf", b"\xee" * 4096 + blob)           # another tensor first
            meta["tensors"]["output.weight"] = {"type": f, "type_id": int(ggufq.GGMLQuantizationType[f]),
                                                "shape": [n_in, n_out], "bytes": len(blob), "offset": 4096}
    wr.add_bytes("meta", json.dumps(meta).encode())
    wr.close()
    return path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Attach(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        r = rng(9)
        self.w = (r.standard_normal((320, 512)) * 0.02).astype(np.float32)
        self.a = bf16(r.standard_normal((3, 512)) * 0.05)
        self.b = bf16(r.standard_normal((320, 3)) * 0.5)

    def tearDown(self):
        self.tmp.cleanup()

    def args(self, pack, adapter, undo="undo"):
        return SimpleNamespace(into=str(pack), head_lora=str(adapter), undo_dir=str(self.t / undo))

    def test_attach_then_roll_back(self):
        adapter = write_gguf_adapter(self.t / "a.gguf", self.a, self.b, alpha=6, dtype="F32")
        ad = H.read_adapter(adapter)
        target = None
        for forms in (["head_i8"], ["Q8_0"], ["head_i8", "Q6_K"]):
            with self.subTest(forms=forms):
                pack = tiny_pack(self.t / f"{'-'.join(forms)}.basalt", self.w, forms)
                before = sha(pack)
                H.add_head_lora(self.args(pack, adapter, f"undo-{'-'.join(forms)}"))
                m = ModelFile(str(pack))
                meta = json.loads(m.read("meta"))
                self.assertEqual(meta["head_lora"]["forms"], forms)
                self.assertEqual(meta["head_lora"]["adapter"]["scale"], 2.0)
                off, size = m.section("head_lora")
                data = Path(pack).read_bytes()[off:off + size]
                for f in forms:
                    target = deq(f, base_head(f, self.w), 320, 512) + ad.rows(0, 320)
                    if f == "head_i8":
                        rec = meta["head_i8"]
                        self.assertEqual(rec["section"], "head_lora")
                        q = np.frombuffer(data, np.int8, 320 * 512).reshape(320, 512)
                        s = np.frombuffer(data, "<f4", 320, rec["scales_offset"])
                        want = i8_head(target.astype(np.float32))
                        self.assertTrue(np.array_equal(q, want[0]) and np.array_equal(s, want[1]))
                    else:
                        t = meta["tensors"]["output.weight"]
                        self.assertEqual((t["section"], t["offset"] % 4096), ("head_lora", 0))
                        want = base_head(f, target.astype(np.float32))
                        self.assertEqual(data[t["offset"]:t["offset"] + t["bytes"]], want)
                with self.assertRaises(SystemExit):                   # one merged head per pack
                    H.add_head_lora(self.args(pack, adapter, f"undo2-{'-'.join(forms)}"))
                undo_append(str(pack), str(self.t / f"undo-{'-'.join(forms)}"))
                self.assertEqual(sha(pack), before)

    def test_refuses_another_model(self):
        cases = {"another model": (np.zeros((3, 256), np.float32), self.b, "qwen4exp"),
                 "another vocabulary": (self.a, np.zeros((321, 3), np.float32), "qwen4exp"),
                 "the adapter is for qwen35moe": (self.a, self.b, "qwen35moe")}
        for what, (a, b, arch) in cases.items():
            pack = tiny_pack(self.t / "p.basalt", self.w, ["Q8_0"])
            before = sha(pack)
            adapter = write_gguf_adapter(self.t / "x.gguf", a, b, arch=arch, dtype="F32")
            with self.assertRaises(SystemExit) as c:
                H.add_head_lora(self.args(pack, adapter, "u-" + what.replace(" ", "-")))
            self.assertIn(what, str(c.exception))
            self.assertEqual(sha(pack), before)

    def test_refuses_a_head_type_it_does_not_round(self):
        pack = tiny_pack(self.t / "q.basalt", self.w, ["Q8_0"])
        m = ModelFile(str(pack))
        meta = json.loads(m.read("meta"))
        meta["tensors"]["output.weight"]["type"] = "IQ4_XS"
        with self.assertRaises(H.AdapterError) as c:
            H.head_forms(m, meta)
        self.assertIn("IQ4_XS", str(c.exception))


@unittest.skipUnless(os.environ.get("BASALT_HEAD_LORA_ADAPTER"),
                     "set BASALT_HEAD_LORA_ADAPTER to a LoRA GGUF of a real head")
class RealAdapter(unittest.TestCase):
    """The released adapter: its term against the float64 reference for random final hidden states, the PEFT release
    against the GGUF one, and (with a pack) the merged real head's logits."""

    @classmethod
    def setUpClass(cls):
        cls.ad = H.read_adapter(Path(os.environ["BASALT_HEAD_LORA_ADAPTER"]))
        cls.h = rng(10).standard_normal((cls.ad.n_in, 8))

    def test_term(self):
        ad, h = self.ad, self.h
        ref = ad.scale * (ad.b.astype(np.float64) @ (ad.a.astype(np.float64) @ h))
        got = np.concatenate([ad.rows(r0, min(ad.n_out, r0 + 8192)) @ h for r0 in range(0, ad.n_out, 8192)])
        err = np.abs(got - ref)
        print(f"\nreal adapter {ad.record['file']}: rank {ad.rank}, scale {ad.scale:g}, [{ad.n_out} x {ad.n_in}]; "
              f"term |max| {np.abs(ref).max():.4g}, rms {np.sqrt((ref ** 2).mean()):.4g}; "
              f"merge rows vs reference: max abs {err.max():.3g}, "
              f"max rel {(err / np.maximum(np.abs(ref), 1e-30)).max():.3g}")
        self.assertLess(err.max(), 1e-9 * np.abs(ref).max())

    @unittest.skipUnless(os.environ.get("BASALT_HEAD_LORA_PEFT"), "set BASALT_HEAD_LORA_PEFT to the PEFT release")
    def test_peft_release_matches(self):
        p = H.read_adapter(Path(os.environ["BASALT_HEAD_LORA_PEFT"]))
        self.assertEqual((p.rank, p.n_in, p.n_out, p.scale), (self.ad.rank, self.ad.n_in, self.ad.n_out, self.ad.scale))
        t_g = self.ad.b.astype(np.float64) @ (self.ad.a.astype(np.float64) @ self.h)
        t_p = p.b.astype(np.float64) @ (p.a.astype(np.float64) @ self.h)
        rel = np.abs(t_g - t_p).max() / np.abs(t_g).max()
        print(f"\nPEFT (BF16) vs GGUF (F16) release: term max abs diff {np.abs(t_g - t_p).max():.3g}, "
              f"relative to |max| {rel:.3g}")
        self.assertLess(rel, 0.02)

    @unittest.skipUnless(os.environ.get("BASALT_HEAD_LORA_PACK"),
                         "set BASALT_HEAD_LORA_PACK to a pack of the adapter's model")
    def test_real_head(self):
        pack = Path(os.environ["BASALT_HEAD_LORA_PACK"])
        m = ModelFile(str(pack))
        meta = json.loads(m.read("meta"))
        forms = H.head_forms(m, meta)
        H.check_fit(self.ad, meta, forms)
        ad, h = self.ad, self.h
        for f in forms:
            errs, moved, ref_max = [], [], 0.0
            y_ref_all, y_all = [], []
            for r0 in range(0, ad.n_out, 8192):
                r1 = min(ad.n_out, r0 + 8192)
                n = r1 - r0
                if f["kind"] == "head_i8":
                    q = np.fromfile(pack, np.int8, n * ad.n_in, offset=f["codes"] + r0 * ad.n_in).reshape(n, ad.n_in)
                    s = np.fromfile(pack, "<f4", n, offset=f["scales"] + 4 * r0)
                    base = deq("head_i8", (q, s), n, ad.n_in)
                    got = deq("head_i8", H.merge_i8_rows(q, s, ad.rows(r0, r1)), n, ad.n_in)
                else:
                    raw = np.fromfile(pack, np.uint8, n * f["row_bytes"], offset=f["rows"] + r0 * f["row_bytes"])
                    base = deq(f["kind"], raw.tobytes(), n, ad.n_in)
                    got = deq(f["kind"], H.merge_gguf_rows(raw.reshape(n, -1), f["kind"], ad.n_in, ad.rows(r0, r1)),
                              n, ad.n_in)
                term = ad.rows(r0, r1) @ h
                y_ref = base @ h + term
                y = got @ h
                errs.append(np.abs(y - y_ref).max())
                moved.append(((y - base @ h - term) ** 2).sum())
                ref_max = max(ref_max, np.abs(y_ref).max())
                y_ref_all.append(y_ref)
                y_all.append(y)
            y_ref_all, y_all = np.concatenate(y_ref_all), np.concatenate(y_all)
            top = int((y_ref_all.argmax(0) == y_all.argmax(0)).sum())
            print(f"\nreal head {f['kind']} of {pack.name}: merged logits vs float64 reference: max abs "
                  f"{max(errs):.4g} ({max(errs) / ref_max:.3g} of |max logit| {ref_max:.4g}); rms of the rounding "
                  f"{np.sqrt(sum(moved) / y_all.size):.4g}; top-1 kept {top}/{h.shape[1]}")
            self.assertEqual(top, h.shape[1])
            self.assertLess(max(errs) / ref_max, 0.05)


if __name__ == "__main__":
    unittest.main()
