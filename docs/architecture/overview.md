# Architecture and research contracts

Market data is represented by candles and other records in `dtype`, retrieved through `api` and `exchange`, and assembled into `DataCollection`. Transformers convert timestamp-indexed frames into feature and label sequences. Dataset classes combine sequences into tensors. CrossValidation yields rolling train, validation and test windows, and Trainer maintains checkpoints. Module provides persistence and prediction orchestration. Strategy and engine classes drive simulated positions and Measures aggregates results.

## Temporal integrity

Sample timestamps use seconds. Feature inputs exclude candles at or after the prediction timestamp. Normalization uses the historical sample window independently, including constant-column handling. Label sequences are reindexed to their expected timestamps; missing labels produce NaNs. Module calculates a conservative separation gap from the declared label horizon and sequence length. Cross-validation retains the historical month-alignment policy and caps the last fold at the requested exclusive endpoint. Test evaluation runs once after validation checkpoint selection. Historical results may differ due to corrected alignment, selection and fee calculations. Individual label horizon declarations and all specialized transforms still require review.

## Accounting

Position gross P&L uses directional price return, leverage and margin. Fees use quantity multiplied by entry and exit (or current mark) price and a per-side percentage. Equity series subtracts estimated round-trip fees. Open positions therefore include estimated exit fees. When a protective stop and take-profit both trigger within a candle, the simulator prioritizes the stop. Other intrabar ordering and portfolio-level simultaneous positions are not validated; simulated returns must not be treated as execution results.
