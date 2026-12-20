"""Legacy persistence is opt-in because Pickle can execute arbitrary code."""

import os
import pickle
from typing import BinaryIO, Any


def load_trusted_pickle(file: BinaryIO) -> Any:
    if os.environ.get("FINTORCH_TRUST_LEGACY_PICKLE") != "1":
        raise PermissionError(
            "Legacy Pickle loading requires FINTORCH_TRUST_LEGACY_PICKLE=1 and a trusted local file"
        )
    return pickle.load(file)
