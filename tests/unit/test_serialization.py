import io
import pickle
import pytest
from fintorch.utils.serialization import load_trusted_pickle


def test_pickle_requires_explicit_trust(monkeypatch):
    data = pickle.dumps({"value": 3})
    monkeypatch.delenv("FINTORCH_TRUST_LEGACY_PICKLE", raising=False)
    with pytest.raises(PermissionError):
        load_trusted_pickle(io.BytesIO(data))
    monkeypatch.setenv("FINTORCH_TRUST_LEGACY_PICKLE", "1")
    assert load_trusted_pickle(io.BytesIO(data)) == {"value": 3}
