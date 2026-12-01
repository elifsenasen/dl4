import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torchvision.utils import make_grid
from vae import VAE


def save_grid(images, path, nrow=8):
    grid = make_grid(images.cpu(), nrow=nrow, padding=2, pad_value=1)
    plt.figure(figsize=(nrow, nrow * grid.shape[1] / grid.shape[2]))
    plt.imshow(grid.permute(1, 2, 0), cmap='gray', vmin=0, vmax=1)
    plt.axis('off')
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()


#Loss graph
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, output in zip(axes, ['bernoulli', 'categorical']):
    history = torch.load(f'history_{output}.pt')
    epochs = range(1, len(history['train_loss']) + 1)
    ax.plot(epochs, history['train_loss'], marker='o', label='train')
    ax.plot(epochs, history['val_loss'], marker='o', label='validation')
    ax.set_title(output.capitalize())
    ax.set_xlabel('epoch')
    ax.set_ylabel('negative ELBO')
    ax.legend()
plt.tight_layout()
plt.savefig('q7_loss.png', dpi=150)
plt.close()

#8 sample from test 
test_data = datasets.MNIST('data', train=False, download=True, transform=transforms.ToTensor())
x = torch.stack([test_data[i][0] for i in range(8)])      # (8, 1, 28, 28)

torch.manual_seed(0)
for output in ['bernoulli', 'categorical']:
    model = VAE(latent_dim=32, output=output)
    model.load_state_dict(torch.load(f'vae_{output}.pt', map_location='cpu'))
    model.eval()

    rec = model.reconstruct(x)
    save_grid(torch.cat([x, rec]), f'q7_recon_{output}.png')

    samples = model.sample(32)
    save_grid(samples, f'q7_samples_{output}.png')

    if output == 'bernoulli':
        with torch.no_grad():
            z = torch.randn(32, model.latent_dim)
            means = model.decoder.probs(z)
        save_grid(means, 'q7_samples_bernoulli_mean.png')

print('Kaydedildi: q7_loss.png, q7_recon_*.png, q7_samples_*.png')