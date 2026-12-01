import torch
from encoder import Encoder

def sample(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std

def kl_divergence(mu, logvar):
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)   


if __name__ == '__main__':                                                   
    mu, logvar = torch.zeros(2, 32), torch.zeros(2, 32)
    print('KL (mu=0, var=1):', kl_divergence(mu, logvar))

    encoder = Encoder()
    x = torch.rand(16, 1, 28, 28)
    mu, logvar = encoder(x)
    z = sample(mu, logvar)
    kl = kl_divergence(mu, logvar)
    print('z:', z.shape, ' kl:', kl.shape)                                   