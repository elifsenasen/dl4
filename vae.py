import torch
import torch.nn as nn
import torch.nn.functional as F
from encoder import Encoder
from decoder import Decoder
from functions import sample as reparameterize, kl_divergence

class VAE(nn.Module):
    def __init__(self, latent_dim=32, hidden_dim=250, output="bernoulli"):
        super(VAE, self).__init__()
        self.latent_dim = latent_dim                                          
        self.output = output
        self.encoder = Encoder(latent_dim=latent_dim, hidden_dim=hidden_dim)
        self.decoder = Decoder(output, latent_dim=latent_dim)                 

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

    def kl(self, mu, logvar):
        return kl_divergence(mu, logvar)
    def loss_function(self, logits, x, mu, logvar):
        # Reconstruction
        if self.output == 'bernoulli':
            rec = F.binary_cross_entropy_with_logits(logits, x, reduction='none')   
            rec = rec.sum(dim=(1, 2, 3))                                            
        else:
            target = (x * 255).round().long().squeeze(1)                            
            rec = F.cross_entropy(logits, target, reduction='none')                
            rec = rec.sum(dim=(1, 2))                                               
        kl = self.kl(mu, logvar)                                              
        return (rec + kl).mean()                                                    

    @torch.no_grad()
    def sample(self, n):
        device = next(self.parameters()).device
        z = torch.randn(n, self.latent_dim, device=device)                    
        return self.decoder.generate(z)                                       

    @torch.no_grad()
    def reconstruct(self, x):
        mu, logvar = self.encoder(x)
        z = reparameterize(mu, logvar)
        return self.decoder.generate(z)


if __name__ == '__main__':
    listing = ['bernoulli', 'categorical']
    x = torch.rand(16, 1, 28, 28)                                             
    for i in listing:
        vae = VAE(output=i)
        logits, mu, logvar = vae(x)
        loss = vae.loss_function(logits, x, mu, logvar)
        print(i)
        print('  forward  -> logits:', logits.shape, ' mu:', mu.shape, ' logvar:', logvar.shape)
        print('  kl       ->', kl_divergence(mu, logvar).shape)
        print('  loss     ->', loss.item())
        print('  sample   ->', vae.sample(8).shape)
        print('  reconstr ->', vae.reconstruct(x).shape)