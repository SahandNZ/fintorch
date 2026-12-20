import torch
from fintorch.deep.criterion import CE
from fintorch.deep.data_loader import DataLoader
from fintorch.deep.lr_scheduler import LrScheduler
from fintorch.deep.model.sf import SFFeedForward
from fintorch.deep.optimizer import Optimizer
from fintorch.deep.status import Fold
from fintorch.deep.trainer import Trainer


class SyntheticDataset:
    def __init__(self):
        self.calls = []

    def load_y(self, timestamps):
        return (
            torch.nn.functional.one_hot(torch.tensor(timestamps) % 2, 2)
            .float()
            .unsqueeze(1)
        )

    def load(self, timestamps):
        self.calls.append(tuple(timestamps))
        x = torch.tensor(timestamps).float().reshape(-1, 1, 1).repeat(1, 4, 1) / 20
        return x, self.load_y(timestamps)


def test_trainer_held_out_once_and_cpu():
    torch.manual_seed(8)
    dataset = SyntheticDataset()
    fold = Fold(0, list(range(8)), list(range(8, 12)), list(range(12, 16)))
    model = SFFeedForward(0, False, None, 4, 1, 1, 2, 1)
    trainer = Trainer(
        DataLoader(batch_size=4),
        CE(0),
        Optimizer(torch.optim.SGD, lr=0.01),
        LrScheduler(torch.optim.lr_scheduler.StepLR, step_size=1),
        2,
        False,
        False,
        False,
        None,
    )
    list(trainer.optimize_fold(dataset, model, fold))
    assert dataset.calls.count(tuple(fold.test_timestamps)) == 1
    assert dataset.calls[-1] == tuple(fold.test_timestamps)
    assert len(fold.best_val_epoch.test_batch_losses) == 1
    assert model.device.type == "cpu"
