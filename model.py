import torch
from torch import nn


class CancerModel(nn.Module):
    def __init__(self, hidden_size, dropout=0.2):
        super().__init__()
        self.fc1 = nn.Linear(30, hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        return self.fc2(x)  # Raw logits, not probabilities.


def show_shapes(model, batch):
    """Trace a real batch so the tensor shapes can be explained in viva."""
    model.eval()
    x, y = batch
    with torch.no_grad():
        hidden = model.fc1(x)
        activated = model.relu(hidden)
        dropped = model.dropout(activated)
        output = model.fc2(dropped)
    print("Batch inputs: ", tuple(x.shape))
    print("Linear layer: ", tuple(hidden.shape))
    print("ReLU:         ", tuple(activated.shape))
    print("Dropout:      ", tuple(dropped.shape))
    print("Output logits:", tuple(output.shape))
    print("Target labels:", tuple(y.shape))
