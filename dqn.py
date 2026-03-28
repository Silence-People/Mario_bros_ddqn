import torch
import torch.nn as nn

class MARIO_DQN(nn.Module):
    def __init__(self, action_dim=4, hidden_dim=512):
        super(MARIO_DQN, self).__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride =2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        
        self.value = nn.Sequential(
            nn.Linear(3136, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
            
        )
        self.advantage = nn.Sequential(
            nn.Linear(3136, hidden_dim), 
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1) #flatten
        v =  self.value(x)
        a = self.advantage(x)
        
        return v + (a -a.mean(dim=1, keepdim=True))