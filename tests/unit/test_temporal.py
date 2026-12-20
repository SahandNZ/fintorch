from datetime import datetime, timezone

from fintorch.deep.cross_validation import CrossValidation
from fintorch.enum import TimeFrame


def test_fold_boundaries_and_purge():
    start = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp())
    end = int(datetime(2024, 2, 3, tzinfo=timezone.utc).timestamp()) + 3600
    cv = CrossValidation(
        TimeFrame.HOUR1,
        TimeFrame.DAY3,
        TimeFrame.DAY1,
        TimeFrame.DAY1,
        purge_seconds=7200,
    )
    folds = list(cv(start, end))
    assert folds
    for fold in folds:
        assert min(fold.train_timestamps) >= start
        assert max(fold.train_timestamps) + 7200 < min(fold.val_timestamps)
        assert max(fold.val_timestamps) + 7200 < min(fold.test_timestamps)
        assert max(fold.test_timestamps) < end
    assert folds[-1].test_timestamps[-1] == end - 3600
