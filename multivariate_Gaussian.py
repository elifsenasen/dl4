import torch
import torch.nn as nn
from torch.distributions import MultivariateNormal
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

from vae import VAE
from functions import kl_divergence
from train import get_loader, train_vae, evaluate_vae
from latent_dim import encode_test_data, plot_latent_space, plot_latent_images


def kl_mvn(mu, logvar, m, L):
    d = mu.size(1)
    Sigma_inv = torch.cholesky_inverse(L)                       # (d, d)
    trace = (logvar.exp() * torch.diagonal(Sigma_inv)).sum(1)   # tr(Σ⁻¹ diag σ²)
    diff = m - mu                                               # (B, d)
    mahalanobis = ((diff @ Sigma_inv) * diff).sum(1)            # (m − μ)ᵀ Σ⁻¹ (m − μ)
    logdet_Sigma = 2 * torch.log(torch.diagonal(L)).sum()       # log det Σ
    return 0.5 * (trace + mahalanobis - d + logdet_Sigma - logvar.sum(1))


class MVNPriorVAE(VAE):
    def __init__(self, latent_dim=2, **kwargs):
        super().__init__(latent_dim=latent_dim, **kwargs)
        self.prior_mean = nn.Parameter(torch.zeros(latent_dim))                   # m
        self.prior_L_raw = nn.Parameter(torch.zeros(latent_dim, latent_dim))      

    def prior_L(self):
        L = torch.tril(self.prior_L_raw, diagonal=-1)                             
        return L + torch.diag(torch.exp(torch.diagonal(self.prior_L_raw)))        

    def kl(self, mu, logvar):
        return kl_mvn(mu, logvar, self.prior_mean, self.prior_L())

    @torch.no_grad()
    def sample(self, n):
        eps = torch.randn(n, self.latent_dim, device=self.prior_mean.device)
        z = self.prior_mean + eps @ self.prior_L().T                              # z = m + L ε
        return self.decoder.generate(z)


def check_kl_mvn():
    torch.manual_seed(0)
    mu, logvar = torch.randn(5, 2), torch.randn(5, 2)

    same = kl_mvn(mu, logvar, torch.zeros(2), torch.eye(2))
    print('test 1 (standard prior):', torch.allclose(same, kl_divergence(mu, logvar), atol=1e-5))

    m = torch.tensor([0.5, -1.0])
    L = torch.tensor([[1.5, 0.0], [0.7, 0.5]])
    q = MultivariateNormal(mu, covariance_matrix=torch.diag_embed(logvar.exp()))
    p = MultivariateNormal(m, scale_tril=L)
    ref = torch.distributions.kl_divergence(q, p)
    print('test 2 (genel prior):   ', torch.allclose(kl_mvn(mu, logvar, m, L), ref, atol=1e-4))


if __name__ == '__main__':
    check_kl_mvn()

    device = 'cpu'
    torch.manual_seed(42)
    train_loader, val_loader = get_loader()
    test_data = datasets.MNIST('data', train=False, download=True, transform=transforms.ToTensor())
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False)

    vae = MVNPriorVAE(latent_dim=2, output='bernoulli').to(device)
    optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)
    history = {'train_loss': [], 'val_loss': []}
    for epoch in range(1, 11):
        history['train_loss'].append(train_vae(vae, train_loader, optimizer, epoch, device))
        history['val_loss'].append(evaluate_vae(vae, val_loader, device))
    torch.save(vae.state_dict(), 'vae_q9.pt')
    torch.save(history, 'history_q9.pt')

    m = vae.prior_mean.detach()
    L = vae.prior_L().detach()
    Sigma = L @ L.T
    print('learned prior mean m:', m.numpy())
    print('learned prior covariance Σ:\n', Sigma.numpy())

    z, labels, images = encode_test_data(vae, test_loader)
    plot_latent_space(z, labels, 'q9', prior=(m.numpy(), Sigma.numpy()))
    plot_latent_images(z, images, 'q9')
    save_image(vae.sample(32), 'q9_samples.png', nrow=8)
