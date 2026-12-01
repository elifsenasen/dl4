import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from vae import VAE


def get_loader(batch_size=64):
    data = datasets.MNIST('data', train=True, download=True, transform=transforms.ToTensor())
    train_data, val_data = random_split(data, [50_000, 10_000], generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def train_vae(vae, train_loader, optimizer, epoch, device):
    vae.train()
    total, n = 0.0, 0
    for batch in train_loader:
        x = batch[0].to(device)
        optimizer.zero_grad()
        logits, mu, logvar = vae(x)
        loss = vae.loss_function(logits, x, mu, logvar)
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
        n += x.size(0)
    avg = total / n
    print(f"Epoch {epoch}: Train Loss = {avg:.2f}")
    return avg


def evaluate_vae(vae, val_loader, device):
    vae.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in val_loader:
            x = batch[0].to(device)
            logits, mu, logvar = vae(x)
            loss = vae.loss_function(logits, x, mu, logvar)
            total += loss.item() * x.size(0)
            n += x.size(0)
    avg = total / n
    print(f"Validation Loss = {avg:.2f}")
    return avg


if __name__ == '__main__':
    if torch.backends.mps.is_available():
        device = 'mps'
    elif torch.cuda.is_available():
        device = 'cuda'
    else:
        device = 'cpu'

    torch.manual_seed(42)
    train_loader, val_loader = get_loader()
    epochs = 10

    for i in ['bernoulli', 'categorical']:
        print(f'\n=== {i} ===')
        vae = VAE(latent_dim=32, output=i).to(device)
        optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)
        history = {'train_loss': [], 'val_loss': []}

        for epoch in range(1, epochs + 1):
            history['train_loss'].append(train_vae(vae, train_loader, optimizer, epoch, device))
            history['val_loss'].append(evaluate_vae(vae, val_loader, device))

        torch.save(vae.state_dict(), f'vae_{i}.pt')
        torch.save(history, f'history_{i}.pt')