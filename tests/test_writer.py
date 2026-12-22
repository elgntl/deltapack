"""Streaming writer finishes in place (no 2x disk) and stays byte-exact."""
import os

import numpy as np
import pytest

from modeldelta import st


@pytest.mark.parametrize("chunk", [1, 7, 64, 1000, 1 << 24])
def test_writer_in_place_shift(tmp_path, monkeypatch, chunk):
    monkeypatch.setattr(st.Writer, "CHUNK", chunk)
    rng = np.random.default_rng(chunk)
    arrs = {f"t{i}": rng.standard_normal((int(rng.integers(1, 40)), 3)).astype(np.float32)
            for i in range(30)}
    path = str(tmp_path / "x.safetensors")
    w = st.Writer(path)
    for k, v in arrs.items():
        w[k] = v
    w.close({"note": "x" * 333})
    assert os.listdir(tmp_path) == ["x.safetensors"]
    m = st.open_model(path)
    for k, v in arrs.items():
        assert np.array_equal(st.to_f32(m[k].get(k)), v)
    assert st.SafeFile(path).metadata["note"] == "x" * 333
