# Repository audit

Initial inspection at commit `799f469`.

| Priority | Finding | Location |
| --- | --- | --- |
| Critical | WebSocket certificate verification disabled | `utils/websocket.py` |
| High | HTTP requests have no timeout | `api/_api/network/_https.py` |
| High | Cross-validation mixes sample counts with seconds and exposes folds beyond requested end | `deep/cross_validation.py` |
| High | Pickle-based persisted objects require trusted inputs | `deep/module.py`, `deep/transform`, `exchange`, `engine`, `strategy` |
| High | No dependency lock, tests or CI | repository root |
| Medium | Position equity excludes fees whereas sizing includes fees | `engine/_measures.py` |
| Medium | Local-time interpretation of naive dates and timestamp division by 1000 | `utils/timestamp.py`, `deep/cross_validation.py` |
| Medium | Direct filelock imports without direct dependency declaration | `pyproject.toml` |
| Low | Empty README, numeric example naming | repository root and examples |

## Architecture inventory

- `api`: protocol abstractions and Binance futures HTTP/WebSocket implementation.
- `exchange`: online and local exchange wrappers, market storage and retrieval.
- `dtype`, `enum`: financial records and interval/order/position enums.
- `deep`: feature and label transformations, datasets, batches, chronological folds, models, criteria, optimization and metrics.
- `engine`, `strategy`: clock, simulation, strategy state transitions and research performance measures.
- `app`: scheduling and application lifecycle; `search`: parameter search; `utils`: storage, plotting and preprocessing helpers.

Implementation existence is established from source. End-to-end operational behavior is pending verification. Existing training selects epochs using test scores as well as train/validation scores; research conclusions require independent evaluation. Forward labels may overlap temporal boundaries. These methodological choices require review before changing experimental semantics.

No license file is tracked. Package metadata attributes the project to Finbright and names Sahand Nazarzadeh as author. Distribution rights need confirmation.
