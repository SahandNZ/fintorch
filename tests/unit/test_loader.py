from unittest.mock import Mock

import torch

from fintorch.deep.data_loader import DataLoader


def test_batches_recomputed_for_each_split_and_weights_reused():
    dataset = Mock()
    dataset.load_y.side_effect = lambda timestamps: torch.tensor(
        [[1.0, 0.0]] * len(timestamps)
    )
    dataset.load.side_effect = lambda timestamps: (
        torch.ones(len(timestamps), 2),
        dataset.load_y(timestamps),
    )
    loader = DataLoader(batch_size=2)
    assert len(list(loader(dataset, [1, 2, 3, 4, 5], False, False))) == 3
    weight = loader.weight.clone()
    dataset.load_y.reset_mock()
    iterator = loader(dataset, [6], True, False, weight=weight)
    assert dataset.load_y.call_count == 0
    assert len(list(iterator)) == 1
    assert torch.equal(loader.weight, weight)
    assert list(loader(dataset, [], True, False, weight=weight)) == []
