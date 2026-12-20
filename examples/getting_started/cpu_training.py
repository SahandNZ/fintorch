"""Train a FinTorch feed-forward model on a synthetic price series."""

import torch
from torch import nn

from fintorch.deep.model.sf import SFFeedForward


def run():
    torch.manual_seed(7)
    prices = (
        100 + torch.arange(100).float() * 0.01 + torch.sin(torch.arange(100).float())
    )
    returns = prices.diff() / prices[:-1]
    windows = returns.unfold(0, 5, 1)
    x = windows[:, :4].unsqueeze(-1)
    y = (windows[:, 4] > 0).long()
    # Leave a window of separation at each boundary.
    train_x, train_y = x[:50], y[:50]
    val_x, val_y = x[55:70], y[55:70]
    test_x, test_y = x[75:], y[75:]
    model = SFFeedForward(0.0, False, None, 4, 1, 1, 2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(3):
        model.train()
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(train_x).squeeze(1), train_y)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        validation_loss = nn.functional.cross_entropy(model(val_x).squeeze(1), val_y)
        predictions = model(test_x).squeeze(1).argmax(dim=-1)
        accuracy = (predictions == test_y).float().mean()
    return validation_loss.item(), accuracy.item(), predictions.shape


if __name__ == "__main__":
    print(run())
