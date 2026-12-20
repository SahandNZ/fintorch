# Security

Use only trusted locally generated Pickle artifacts. Existing caches require `FINTORCH_TRUST_LEGACY_PICKLE=1` to load. Legacy state files in the model, transform, exchange, strategy and clock subsystems deserialize arbitrary Python objects. Do not import externally supplied caches or checkpoints. Keep data directories private and segregated from downloads.

HTTP connection and read timeout defaults are 5 and 30 seconds; override through `FINTORCH_CONNECT_TIMEOUT` and `FINTORCH_READ_TIMEOUT`. Unsigned GET requests retry transient connection failures and HTTP 502/503/504 at most twice. TLS and hostname verification are enabled. Signed operations are attempted once.

Dependency and history review remains incomplete. Report security issues privately to the authorized repository maintainer. Do not include credentials in reports.

Historical review of 2,460 text blobs identified a potential Coinalyze credential in `examples/04-api/04-coinalyze/test.py`, introduced in commit `79c3d99`. The current example reads `COINALYZE_API_KEY` from the environment. The credential owner should revoke or rotate the historical key. History remains intact. The latest local pip-audit scan found 24 vulnerabilities in PyTorch 2.2.2; a compatible patched Intel macOS wheel is unavailable.
