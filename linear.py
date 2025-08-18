import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

#set up device for computation
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

#tranforming data to a tensor
transform = transforms.ToTensor()

#loading the data
mnist_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
data_loader = torch.utils.data.DataLoader(dataset=mnist_data, batch_size=64, shuffle=True)

dataiter = iter(data_loader)
images, label = next(dataiter)
print(torch.min(images), torch.max(images))


class Autoencoder(nn.Module):
    def __init__(self):
        
        super().__init__()
                            
        self.encoder = nn.Sequential(
            nn.Linear(28*28, 128), # N,784 -> N,128
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 12),
            nn.ReLU(),
            nn.Linear(12, 3)  # N -> 3
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(3, 12), # N,784 -> N,128
            nn.ReLU(),
            nn.Linear(12, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28*28),# N -> 3
            nn.Sigmoid()
        )
        
        # Image is not normalized between 0 to 1, so sigmoid which gives 
        # output between 0 to 1
        #if normalized between -1 to 1, then we use 
        # tanh which gives i range -1 to 1
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    

model = Autoencoder().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

num_epochs = 6
output = []

for epoch in range(num_epochs):
    for(img,_) in data_loader:
        img = img.reshape(-1, 28*28).to(device) #moving images to GPU  
        #reshape flattens image to batchsize, 28 x 28
        recon = model(img)
        loss = criterion(recon, img)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    print(f'Epoch:{epoch+1}, Loss: {loss.item():.4f}')
    output.append((epoch, img.detach().cpu(), recon.detach().cpu()))


for k in range(0, num_epochs, 3):
    plt.figure(figsize=(9,2))
    plt.gray()
    imgs = output[k][1].numpy() #picks up one image
    recons = output[k][2].numpy()
    
    for i, item in enumerate(imgs):
        if i >= 9: break
        plt.subplot(2, 9, i+1)
        item = item.reshape(28,28)
        plt.imshow(item)
    
    for i, item in enumerate(recons):
        if i >= 9: break
        plt.subplot(2, 9, 9+i+1)
        item = item.reshape(28,28)
        plt.imshow(item)


plt.show()
print("done")