# Changelog

## Unreleased

- Verified Intel macOS Python 3.11 compatibility environment and platform-specific PyTorch constraint.
- Hardened HTTP and WebSocket transport, including bounded retries and shutdown.
- Corrected walk-forward boundaries, label horizon separation, funding rate alignment and training-only class weights.
- Evaluated validation-selected checkpoints on held-out observations.
- Corrected transaction notional fees, net equity and conservative stop ordering for ambiguous candles.
- Added explicit trust requirement for legacy Pickle caches.
- Added regression tests, synthetic CPU example, Ruff checks and CI workflow.
- Added architecture, security and portfolio documentation. Historical experiments remain research material.
