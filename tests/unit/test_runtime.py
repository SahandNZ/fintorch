from unittest.mock import Mock
from apscheduler.executors.pool import ThreadPoolExecutor
from fintorch.app._job_queue import JobQueue
from fintorch.enum import TimeFrame


def test_schedule_defaults_and_callback():
    context = Mock()
    queue = JobQueue(context, ThreadPoolExecutor(1))

    def callback(ctx, value):
        ctx.record(value)

    once = queue.run_once(callback, args=[3])
    once.run(context, [3], {})
    context.refresh.assert_called_once()
    context.record.assert_called_once_with(3)
    repeating = queue.run_repeating(callback, TimeFrame.MIN1, args=[4])
    assert repeating.aps_job is not None
    queue.shutdown()
