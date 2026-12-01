import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self, input_dim=28 * 28, hidden_dim=250, latent_dim=32):   
        super(Encoder, self).__init__() 
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)                        
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)                    

    def forward(self, x):
        x = x.flatten(start_dim=1)                 
        h = F.relu(self.fc1(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar                          

if __name__ == '__main__':
    encoder = Encoder()
    x = torch.rand(16, 1, 28, 28)
    mu, logvar = encoder(x)
    print('mu:', mu.shape, ' logvar:', logvar.shape)