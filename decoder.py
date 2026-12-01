import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

class Decoder(nn.Module):
    def __init__(self, output, latent_dim=32):
        super(Decoder, self).__init__()
        self.fc = nn.Linear(latent_dim, 256 * 7 * 7)             

        assert output in ('bernoulli', 'categorical')
        self.output = output
        self.C = 1 if output == 'bernoulli' else 256
        self.deconv1 = nn.ConvTranspose2d(256, 128, 4, 2, 1)       # 7  -> 14
        self.deconv2 = nn.ConvTranspose2d(128, 64, 4, 2, 1)        # 14 -> 28
        self.deconv3 = nn.ConvTranspose2d(64, self.C, 3, 1, 1)     

    def forward(self, z):
        z = F.relu(self.fc(z))
        z = z.view(-1, 256, 7, 7)                                 
        z = F.relu(self.deconv1(z))
        z = F.relu(self.deconv2(z))
        z = self.deconv3(z)                                        
        return z

    def probs(self, z):                                           
        logits = self(z)
        if self.output == 'bernoulli':
            return torch.sigmoid(logits)                           
        return F.softmax(logits, dim=1)                            

    @torch.no_grad()
    def generate(self, z):
        prob = self.probs(z)
        if self.output == 'bernoulli':
            return torch.bernoulli(prob)
        else:
            prob = prob.permute(0, 2, 3, 1)                        #(B,28,28,256)
            x = torch.distributions.Categorical(probs=prob).sample()   
            return x.unsqueeze(1).float() / 255.                   

def show_images(images, nrow=8):
    grid = make_grid(images, nrow=nrow)
    plt.imshow(grid.permute(1, 2, 0).detach().cpu().numpy())
    plt.axis('off')
    plt.show()

if __name__ == '__main__':
    torch.manual_seed(0)
    latent_dim = 32
    listed_types = ['bernoulli', 'categorical']                       
    z = torch.randn(16, latent_dim)
    for out in listed_types:
        decoder = Decoder(out, latent_dim=latent_dim)                  
        print(out, decoder(z).shape)
        images = decoder.generate(z)
        show_images(images)