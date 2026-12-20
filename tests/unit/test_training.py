import torch
from fintorch.deep.model.sf import SFFeedForward
from fintorch.deep.criterion._mse import MSE


def test_cpu_forward_backward():
    torch.manual_seed(7)
    model = SFFeedForward(0, False, None, 4, 1, 1, 2, 1)
    x = torch.randn(8, 4, 1)
    y = torch.zeros(8, 1, 2)
    pred = model(x)
    assert pred.shape == y.shape
    loss = MSE()(pred, y, torch.ones(2))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
    model.eval()
    with torch.inference_mode():
        assert not model(x).requires_grad


def test_cross_entropy_sequence_shape():
    from fintorch.deep.criterion import CE, FocalCE

    logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]])
    target = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    expected = torch.log1p(torch.exp(torch.tensor(-2.0)))
    assert torch.allclose(CE(0)(logits, target, torch.ones(2)), expected)
    assert FocalCE(0)(logits, target, torch.ones(2)) < expected


def test_checkpoint_selection_excludes_test_and_incomplete_epochs():
    from fintorch.deep.status import Epoch, Fold

    fold = Fold(0, [1], [2], [3])
    for loss, test_loss, complete in [
        (2.0, 0.1, True),
        (1.0, 9.0, True),
        (0.01, 0.01, False),
    ]:
        epoch = Epoch(len(fold.epochs), MSE())
        epoch.val_batch_losses = [loss]
        epoch.test_batch_losses = [test_loss]
        epoch.completed = complete
        fold.epochs.append(epoch)
    assert fold.best_val_epoch is fold.epochs[1]
    assert fold.best_test_epoch is fold.epochs[1]
