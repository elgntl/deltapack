"""Changed tokenizer files are stored as a patch against the parent's copy (SPEC §4.4)."""
import json
import os
import struct

import numpy as np
import pytest

import deltapack as dp
from deltapack import files as F
from deltapack import lora
from deltapack import pack as P
from deltapack import st

from conftest import finetune_of, make_base, save
from test_lora import _adapter

WORDS = [f"w{i:x}" for i in range(3000)]


def tokenizer(pairs=False, special="</s>", words=WORDS):
    """A tokenizer.json as the tokenizers library writes it: `pairs` is the newer layout
    of the merge list, ["a", "b"] in place of "a b"."""
    merges = [(words[i], words[(i * 7) % len(words)]) for i in range(len(words))]
    merges += [('\\"', "\\\\"), ("Ġ", "é")]
    j = {"version": "1.0", "added_tokens": [{"id": 0, "content": special}],
         "model": {"type": "BPE", "vocab": {w: i for i, w in enumerate(words)},
                   "merges": [list(m) if pairs else " ".join(m) for m in merges]}}
    return json.dumps(j, indent=2, ensure_ascii=False)


def folder(path, tensors, files):
    os.makedirs(path)
    save(path / "model.safetensors", tensors)
    for name, x in files.items():
        (path / name).write_bytes(x if isinstance(x, bytes) else x.encode())
    return str(path)


@pytest.fixture
def base(tmp_path):
    B = make_base(np.random.default_rng(3))
    d = folder(tmp_path / "B", B, {"config.json": '{"a": 1}', "tokenizer.json": tokenizer()})
    P.pack_base(d, str(tmp_path / "b.mbp"))
    return tmp_path, B, d, str(tmp_path / "b.mbp")


def tune(base, files, name="I", seed=5, **kw):
    t, B, d, b = base
    ft = folder(t / name, finetune_of(B, np.random.default_rng(seed), lr=.2, vocab_grow=0), files)
    out = str(t / f"{name}.mdp")
    dp.make(b, ft, out, base_weights=d, quiet=True, **kw)
    return ft, out


def kinds(delta):
    return {n: m["kind"] for n, m in json.loads(st.SafeFile(delta).metadata["files"]).items()}


def stored(delta, name):
    return len(st.SafeFile(delta).get_bytes(F.PREFIX + name))


def restored(b, *deltas):
    v = P.open_chain(b, *deltas)
    v.verify()
    return {n: v.file_bytes(n) for n in v.files}


# ------------------------------------------------------------ what a delta stores

@pytest.mark.parametrize("pairs", [False, True], ids=["same layout", "newer merge layout"])
@pytest.mark.parametrize("method", ["auto", "auto-v2", "grid4"])
def test_a_resaved_tokenizer_costs_almost_nothing(base, pairs, method):
    new = tokenizer(pairs, special="<|end|>")
    ft, d = tune(base, {"config.json": '{"a": 2}', "tokenizer.json": new}, method=method)
    assert kinds(d)["tokenizer.json"] == "patch"
    assert stored(d, "tokenizer.json") < 400 < 60_000 < len(new)
    P.verify_delta(d)
    assert restored(base[3], d) == {"config.json": b'{"a": 2}', "tokenizer.json": new.encode()}


def test_a_lora_with_its_own_tokenizer(base):
    t, _, _, b = base
    r = np.random.default_rng(1)
    a = _adapter(t / "A", {"layers.0.mlp.up.weight": (r.normal(size=(4, 128)), r.normal(size=(256, 4)))})
    new = tokenizer(True, special="<|end|>").encode()
    (t / "A" / "tokenizer.json").write_bytes(new)
    lora.pack_lora(b, a, str(t / "a.mdp"), parent_id="B")
    assert kinds(str(t / "a.mdp"))["tokenizer.json"] == "patch"
    assert stored(str(t / "a.mdp"), "tokenizer.json") < 400
    P.verify_delta(str(t / "a.mdp"))
    assert restored(b, str(t / "a.mdp"))["tokenizer.json"] == new


def test_merged_deltas(base):
    t, _, _, b = base
    new = tokenizer(True)
    _, one = tune(base, {"config.json": '{"a": 1}', "tokenizer.json": new}, "one")
    _, two = tune(base, {"config.json": '{"a": 1}', "tokenizer.json": tokenizer()}, "two", 6)
    dp.merge(b, one, two, out=str(t / "m.mdp"), quiet=True)
    assert kinds(str(t / "m.mdp"))["tokenizer.json"] == "patch"
    assert stored(str(t / "m.mdp"), "tokenizer.json") < 400
    assert restored(b, str(t / "m.mdp"))["tokenizer.json"] == new.encode()


def test_a_chain_and_the_model_it_makes(base):
    t, _, _, b = base
    ft, one = tune(base, {"tokenizer.json": tokenizer(True)}, "one")
    last = tokenizer(True, special="<|im_end|>")
    ft2 = folder(t / "two", finetune_of(base[1], np.random.default_rng(8), lr=.1, vocab_grow=0),
                 {"tokenizer.json": last})
    two = str(t / "two.mdp")
    P.pack_delta(P.open_chain(b, one), ft2, two, method="auto", base_weights=ft)
    assert kinds(two)["tokenizer.json"] == "patch" and stored(two, "tokenizer.json") < 400
    assert restored(b, one, two) == {"tokenizer.json": last.encode()}
    P.write_view(P.open_chain(b, one, two), str(t / "whole.mbp"))
    whole = P.Pack(str(t / "whole.mbp"))
    whole.verify()
    assert whole.file_bytes("tokenizer.json") == last.encode()


def test_a_large_file_the_parent_does_not_have(base):
    vocab = "\n".join(WORDS * 3)
    _, d = tune(base, {"config.json": '{"a": 1}', "tokenizer.json": tokenizer(), "vocab.txt": vocab})
    assert kinds(d) == {"config.json": "same", "tokenizer.json": "same", "vocab.txt": "patch"}
    assert stored(d, "vocab.txt") < len(vocab) / 2
    P.verify_delta(d)
    assert restored(base[3], d)["vocab.txt"] == vocab.encode()


def test_small_changes_still_open_in_older_versions(base):
    """A patch needs a newer reader, so it must save something worth that."""
    _, d = tune(base, {"config.json": '{"a": 2}' + " " * 5000, "tokenizer.json": tokenizer()})
    assert kinds(d) == {"config.json": "new", "tokenizer.json": "same"}


def test_a_file_that_does_not_compress_is_stored_as_it_is(base):
    raw = np.random.default_rng(0).bytes(80_000)
    _, d = tune(base, {"config.json": '{"a": 1}', "tokenizer.json": tokenizer(), "sp.model": raw})
    assert kinds(d)["sp.model"] == "new" and stored(d, "sp.model") == len(raw)
    assert restored(base[3], d)["sp.model"] == raw


def test_a_size_limit_counts_the_patched_size(base):
    new = tokenizer(True)
    _, free = tune(base, {"tokenizer.json": new}, "free", method="auto-v2")
    limit = os.path.getsize(free) + 500
    assert limit < len(new)
    _, d = tune(base, {"tokenizer.json": new}, "capped", target_size=limit)
    assert os.path.getsize(d) <= limit and restored(base[3], d) == {"tokenizer.json": new.encode()}


# ------------------------------------------------------------ the patch itself

def cases():
    r = np.random.default_rng(4)
    old, new = tokenizer().encode(), tokenizer(True).encode()
    compact = json.dumps({w: i for i, w in enumerate(WORDS)}).encode()
    yield "same", old, old
    yield "empty source", b"", new
    yield "empty result", old, b""
    yield "both empty", b"", b""
    yield "newer layout", old, new
    yield "older layout", new, old
    yield "one line", compact, compact.replace(b'"w5": ', b'"changed": ')
    yield "windows line ends", old, old.replace(b"\n", b"\r\n")
    yield "no final newline", old + b"\n", old
    yield "reversed", old, b"\n".join(reversed(old.split(b"\n")))
    yield "one repeated line", b"a,\n" * 5000, b"a,\n" * 7001 + b"b"
    yield "binary", r.bytes(50_000), r.bytes(50_000)
    for i in range(20):
        lines = old.split(b"\n")
        for _ in range(int(r.integers(1, 40))):
            a, n = int(r.integers(len(lines))), int(r.integers(1, 50))
            what = int(r.integers(3))
            if what == 0:
                del lines[a:a + n]
            elif what == 1:
                lines[a:a] = [r.bytes(int(r.integers(1, 30))) for _ in range(n)]
            else:
                lines[a:a + n] = lines[int(r.integers(len(lines))):][:n]
        yield f"random edits {i}", old, b"\n".join(lines)


@pytest.mark.parametrize("name,old,new", list(cases()), ids=[c[0] for c in cases()])
def test_round_trip(name, old, new):
    meta, data = F.make_patch(old, new)
    assert F.apply_patch(old, data, {**meta, "size": len(new)}) == new


def test_merge_layout_rewrite_is_the_one_in_the_spec():
    old = b'  "merges": [\n    "a b",\n    "\\" \\\\",\n    "\xc4\xa0 c"\n  ]'
    assert F.merge_pairs(old) == (b'  "merges": [\n    [\n      "a",\n      "b"\n    ],\n    [\n'
                                  b'      "\\"",\n      "\\\\"\n    ],\n    [\n      "\xc4\xa0",\n'
                                  b'      "c"\n    ]\n  ]')
    for same in (b'"a": "b c",\n', b'"a b c",\n', b'"ab",\n', b'"a b",\n', b' "a  b"', b""):
        assert F.merge_pairs(same) == same


# ------------------------------------------------------------ damaged and hostile packs

def patch(ops, text=b"", count=None):
    from deltapack.quant import z
    return z(struct.pack("<I", len(ops) if count is None else count)
             + b"".join(struct.pack("<3I", *o) for o in ops) + text)


SRC = bytes(range(256)) * 4


@pytest.mark.parametrize("data,size", [
    (patch([(0, 1000, 64)]), 64),                      # copies past the end
    (patch([(0, 2 ** 32 - 1, 40)]), 40),
    (patch([(0, 0, 64)]), 65),                         # another size than promised
    (patch([(0, 0, 64)]), 63),
    (patch([(5, 0, 64)], b"abc"), 69),                 # too little text
    (patch([(3, 0, 64)], b"abcd"), 67),                # text left over
    (patch([(0, 0, 8)] * 8), 64),                      # copies that are too short
    (patch([(0, 0, 0)] * 9), 0),                       # steps that do nothing
    (patch([(0, 0, 64)], count=9), 64),                # fewer steps than promised
    (patch([(0, 0, 64)], count=2 ** 32 - 1), 64),
    (patch([(1 << 20, 0, 0)], bytes(1 << 20)), 100),   # unpacks to far more than promised
    (patch([(0, 0, 64)])[:-9], 64),
    (b"", 0), (b"junk", 4),
    (patch([(0, 0, 64)]), -1), (patch([(0, 0, 64)]), F.MAX_FILE + 1), (patch([(0, 0, 64)]), "64"),
], ids=lambda x: "" if isinstance(x, bytes) else str(x))
def test_malformed_patches_are_refused(data, size):
    with pytest.raises(st.FormatError):
        F.apply_patch(SRC, data, {"size": size})


def test_unknown_rewrite_is_refused():
    with pytest.raises(st.FormatError):
        F.apply_patch(SRC, patch([(0, 0, 64)]), {"size": 64, "rewrite": "rot13"})


def test_damage_is_found_with_and_without_the_base(base):
    _, d = tune(base, {"tokenizer.json": tokenizer(True, special="<|end|>")})
    f = st.SafeFile(d)
    data = bytearray(open(d, "rb").read())
    data[data.find(f.get_bytes(F.PREFIX + "tokenizer.json")) + 40] ^= 1
    bad = str(base[0] / "bad.mdp")
    open(bad, "wb").write(bytes(data))
    with pytest.raises(P.IntegrityError):
        P.verify_delta(bad)
    with pytest.raises((P.IntegrityError, st.FormatError)):
        P.Applied(base[3], bad).verify()


def test_a_base_with_another_tokenizer_is_refused(base):
    t, B, _, b = base
    _, d = tune(base, {"tokenizer.json": tokenizer(True)})
    for name, files in (("other", {"tokenizer.json": tokenizer(special="x")}), ("none", {})):
        P.pack_base(folder(t / name, B, files), str(t / f"{name}.mbp"))
        with pytest.raises(P.IntegrityError, match="tokenizer.json"):
            P.Applied(str(t / f"{name}.mbp"), d)


def test_a_patch_without_a_source_fits_any_base_with_the_same_weights(base):
    t, B, _, b = base
    vocab = "\n".join(WORDS * 3)
    _, d = tune(base, {"config.json": '{"a": 1}', "tokenizer.json": tokenizer(), "vocab.txt": vocab})
    other = str(t / "other.mbp")
    P.pack_base(folder(t / "other", B, {"config.json": '{"a": 1}', "tokenizer.json": tokenizer(),
                                        "vocab.txt": "old"}), other)
    assert restored(other, d)["vocab.txt"] == vocab.encode()


def test_mutated_patches_fail_cleanly(base):
    """Any damage is either refused with a clean error or changes nothing."""
    from test_fuzz import CLEAN, _mutate
    t, _, _, b = base
    new = tokenizer(True, special="<|end|>").encode()
    _, d = tune(base, {"tokenizer.json": new})
    good, rng = open(d, "rb").read(), np.random.default_rng(11)
    f = st.SafeFile(d)
    n = int.from_bytes(good[:8], "little")
    at = good.index(f.get_bytes(F.PREFIX + "tokenizer.json"), n)
    about = good.index(b'\\"payload_sha256\\"', good.index(b'"files": "' if b'"files": "' in good
                                                               else b'"files":"'))
    survived = 0
    for i in range(int(os.environ.get("FUZZ_ITERS", "60")) * 3):
        data = bytearray(_mutate(good, rng) if i % 3 == 0 else good)
        if i % 3 == 1:                                   # the patch's own metadata
            data[about + int(rng.integers(-60, 260))] = int(rng.integers(32, 127))
        elif i % 3 == 2:                                 # the patch itself
            data[at + int(rng.integers(stored(d, "tokenizer.json")))] ^= 1 << int(rng.integers(8))
        bad = str(t / f"bad{i}.mdp")                     # Windows can't rewrite an open pack
        with open(bad, "wb") as out:
            out.write(bytes(data))
        try:
            v = P.Applied(b, bad)
            v.verify()
        except CLEAN:
            continue
        survived += 1
        assert v.files.get("tokenizer.json") in (F.sha(new), None)
    assert survived < i
