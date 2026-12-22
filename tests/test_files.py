"""Model files (config, tokenizer, chat template) travel inside packs (SPEC §4.4)."""
import json
import os

import numpy as np
import pytest

from deltapack import pack as P
from deltapack import st

from conftest import finetune_of, make_base, save


def _model_dir(path, tensors, files):
    os.makedirs(path)
    save(path / "model.safetensors", tensors)
    for name, text in files.items():
        (path / name).write_text(text)
    return str(path)


@pytest.fixture
def dirs(tmp_path):
    rng = np.random.default_rng(3)
    B = make_base(rng)
    I = finetune_of(B, rng, lr=0.2, vocab_grow=0)
    A = finetune_of(I, rng, lr=0.05, rank=1, vocab_grow=0)
    common = {"config.json": '{"model_type": "x"}', "tokenizer.json": '{"v": 1}',
              "modeling_evil.py": "import os"}
    b = _model_dir(tmp_path / "B", B, common)
    i = _model_dir(tmp_path / "I", I, {**common, "tokenizer_config.json": '{"chat_template": "t"}',
                                       "generation_config.json": "{}"})
    a = _model_dir(tmp_path / "A", A, {**common, "tokenizer_config.json": '{"chat_template": "t2"}',
                                       "generation_config.json": "{}"})
    return tmp_path, b, i, a


def test_files_travel_through_a_chain(dirs):
    t, b, i, a = dirs
    P.pack_base(b, str(t / "b.mbp"))
    base = P.Pack(str(t / "b.mbp"))
    assert set(base.files) == {"config.json", "tokenizer.json"}  # never code
    assert base.meta["weights_name"] == "model" and base.meta["source_dtype"] == "BF16"
    P.pack_delta(str(t / "b.mbp"), i, str(t / "d1.mdp"), method="auto", base_weights=b)
    d1 = json.loads(st.SafeFile(str(t / "d1.mdp")).metadata["files"])
    assert d1["config.json"]["kind"] == "same" and d1["tokenizer_config.json"]["kind"] == "new"
    P.pack_delta(P.open_chain(str(t / "b.mbp"), str(t / "d1.mdp")), a, str(t / "d2.mdp"),
                 method="auto", base_weights=i)
    d2 = json.loads(st.SafeFile(str(t / "d2.mdp")).metadata["files"])
    assert d2["generation_config.json"]["kind"] == "same"
    assert d2["tokenizer_config.json"]["kind"] == "new"
    P.verify_delta(str(t / "d2.mdp"))
    v = P.open_chain(str(t / "b.mbp"), str(t / "d1.mdp"), str(t / "d2.mdp"))
    v.verify()
    P.write_view(v, str(t / "A.mbp"))
    out = P.Pack(str(t / "A.mbp"))
    out.verify()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        assert out.file_bytes(name) == open(os.path.join(a, name), "rb").read()


def test_tampered_file_is_rejected(dirs):
    t, b, i, _ = dirs
    P.pack_base(b, str(t / "b.mbp"))
    P.pack_delta(str(t / "b.mbp"), i, str(t / "d1.mdp"), method="auto", base_weights=b)
    data = bytearray(open(t / "d1.mdp", "rb").read())
    k = data.find(b'"chat_template": "t"')
    data[k + 18] = ord("X")
    open(t / "bad.mdp", "wb").write(bytes(data))
    with pytest.raises(P.IntegrityError):
        P.verify_delta(str(t / "bad.mdp"))
    with pytest.raises(P.IntegrityError):
        P.Applied(str(t / "b.mbp"), str(t / "bad.mdp")).verify()


def test_unsafe_names_refused():
    from deltapack.files import check_name
    for bad in ("../x.json", "a/b.json", ".hidden", ""):
        with pytest.raises(ValueError):
            check_name(bad)
