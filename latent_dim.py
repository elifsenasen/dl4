import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.patches import Ellipse
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from vae import VAE
from train import get_loader, train_vae, evaluate_vae


@torch.no_grad()
def encode_test_data(vae, data_loader):
    vae.eval()
    device = next(vae.parameters()).device                     
    latent_representations, labels, images_all = [], [], []
    for images, y in data_loader:
        images = images.to(device)
        mu, logvar = vae.encoder(images)                       
        latent_representations.append(mu.cpu())
        labels.append(y)                                       
        images_all.append(images.cpu())
    return torch.cat(latent_representations), torch.cat(labels), torch.cat(images_all)


def draw_prior(ax, m, Sigma):
    vals, vecs = np.linalg.eigh(Sigma)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    for k in (1, 2):
        ax.add_patch(Ellipse(m, 2 * k * np.sqrt(vals[1]), 2 * k * np.sqrt(vals[0]), angle=angle, fill=False, color='black', lw=1, ls='--'))


def plot_latent_space(latent_representations, labels, name, prior=None):
    z = latent_representations.numpy()
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(z[:, 0], z[:, 1], c=labels, cmap='tab10', s=3, alpha=0.7)   
    fig.colorbar(scatter, ax=ax, ticks=range(10), label='digit')
    if prior is not None:
        draw_prior(ax, *prior)
    ax.set_xlabel('Latent Dimension 1')
    ax.set_ylabel('Latent Dimension 2')
    ax.set_title('Latent Space Representation')
    ax.grid()
    fig.savefig(f'{name}_scatter.png', dpi=150, bbox_inches='tight')                  
    plt.close(fig)


def plot_latent_images(latent_representations, images, name, n_images=600):          
    z = latent_representations.numpy()
    fig, ax = plt.subplots(figsize=(10, 10))
    idx = torch.randperm(len(z))[:n_images]
    for i in idx:
        image = OffsetImage(images[i, 0].numpy(), cmap='gray_r', zoom=0.6)
        ax.add_artist(AnnotationBbox(image, z[i], frameon=False))
    ax.set_xlim(z[:, 0].min(), z[:, 0].max())
    ax.set_ylim(z[:, 1].min(), z[:, 1].max())
    ax.set_xlabel('Latent Dimension 1')
    ax.set_ylabel('Latent Dimension 2')
    fig.savefig(f'{name}_images.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == "__main__":
    if torch.backends.mps.is_available():
        device = 'mps'
    elif torch.cuda.is_available():
        device = 'cuda'
    else:
        device = 'cpu'

    torch.manual_seed(42)
    train_loader, val_loader = get_loader()                                         
    test_data = datasets.MNIST('data', train=False, download=True, transform=transforms.ToTensor())
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False)              

    vae = VAE(latent_dim=2, output='bernoulli').to(device)                           
    optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)
    history = {'train_loss': [], 'val_loss': []}
    for epoch in range(1, 11):                                                       
        history['train_loss'].append(train_vae(vae, train_loader, optimizer, epoch, device))
        history['val_loss'].append(evaluate_vae(vae, val_loader, device))
    torch.save(vae.state_dict(), 'vae_q8.pt')
    torch.save(history, 'history_q8.pt')

    latent_representations, labels, images = encode_test_data(vae, test_loader)
    plot_latent_space(latent_representations, labels, 'q8', prior=(np.zeros(2), np.eye(2)))
    plot_latent_images(latent_representations, images, 'q8')
    