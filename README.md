# FinTorch

Financial machine learning and quantitative research framework developed with PyTorch and pandas. The package metadata identifies FinTorch as a Finbright deep learning package and names Sahand Nazarzadeh as author.

## Architecture

```mermaid
flowchart LR
    API[Binance futures API] --> Exchange[Exchange and market data]
    Exchange --> Data[DataCollection]
    Data --> Features[Feature and label transforms]
    Features --> Dataset[Sequence datasets]
    Dataset --> Training[Walk-forward training]
    Training --> Predictions[Model predictions]
    Predictions --> Strategy[Strategy and simulation]
    Strategy --> Metrics[Position measures]
```

The `api`, `exchange`, `dtype` and `enum` packages provide market integrations and financial records. `deep` contains sequence features, labels, datasets, models, training and evaluation. `engine` and `strategy` contain simulation and position management. `search` contains grid search, and `app` contains scheduling.

## Installation and quick start

Python 3.11.6 on Intel macOS has been tested with PyTorch 2.2.2, NumPy 1.26.0 and pandas 2.1.1. Other platforms retain the original PyTorch 2.3.1 constraint and require validation.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m examples.getting_started.cpu_training
```

The example trains a small CPU feed-forward model on synthetic price returns, uses chronological splits with separation gaps, and evaluates held-out predictions. Its output is a demonstration of execution, with no investment performance interpretation.

## Development

```sh
python -m pip install pytest pytest-cov ruff build
python -m pytest --cov=fintorch --cov-branch
ruff check fintorch tests examples/getting_started
python -m build
```

The historical numbered examples and notebooks are research material. Some require external data or account configuration and are unsuitable for automated execution. Use the synthetic example for an offline smoke test.

## Financial assumptions and limitations

Timestamps are Unix seconds. Naive date inputs are interpreted in UTC. Feature samples use historical candle windows. Walk-forward training uses validation loss for checkpoint selection, with purging derived from label horizons in the module workflow. Earlier research results require revalidation. Backtesting uses simplified position accounting and estimates fees from entry and exit notional. Intrabar ordering, slippage, and realistic exchange execution remain unvalidated.

Existing Pickle caches must be trusted local files and require `FINTORCH_TRUST_LEGACY_PICKLE=1`. Loading attacker-controlled serialized objects can execute code. See [security policy](SECURITY.md) and [architecture notes](docs/architecture/overview.md).

## Attribution and licensing

Finbright attribution is preserved. No license file is currently present. Ownership and redistribution authorization remain unresolved; publication and distribution require confirmation.
