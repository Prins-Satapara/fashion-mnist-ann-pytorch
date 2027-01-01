import torch.nn as nn

class ANN(nn.Module):
    """
    Architecture of ANN
    """
    def __init__(self, num_features):
        super(ANN, self).__init__()
        
        self.net = nn.Sequential(
            nn.Linear(num_features, 128), 
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(), 
            nn.Linear(64, 10)
        )

    def forward(self, x):

        return self.net(x)