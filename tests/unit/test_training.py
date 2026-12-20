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
