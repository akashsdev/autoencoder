import torch
import torch.optim as optim
import torch.nn as nn
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

#device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'device used: {device}')

#data transform
transformed_data= transforms.ToTensor()

#data loading
mnist_data= datasets.MNIST('./data', train=True, download=True, transform=transformed_data)
data_loader = torch.utils.data.DataLoader(mnist_data, batch_size=64, shuffle=True)


#data check
dataiter = iter(data_loader)
img, labels = next(dataiter)
print(torch.min(img), torch.max(img))

#Model Class

class Autoencoder_conv(nn.Module):
    def __init__(self):
        
        super().__init__()
        
        # N, 1, 28, 28
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1 ), # N, 16, 14, 14
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1 ), # N, 32, 7, 7
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=7) # N, 64, 1, 1
        )    
        
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=7), # N, 64, 1, 1  => N, 32, 7, 7
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )      
    
    def forward(self, x):
        encoded_conv = self.encoder_conv(x)
        decoded_conv = self.decoder_conv(encoded_conv)
        return decoded_conv


model_conv = Autoencoder_conv().to(device)
criteria_conv = nn.MSELoss()
optimizer_conv=optim.Adam(model_conv.parameters(), lr=1e-3, weight_decay=1e-5)

num_epochs = 10
outputs_conv = []

for epoch in range(num_epochs):
    for img,_ in data_loader:
        img_device = img.to(device)
        recon_conv = model_conv(img_device)
        loss_conv=criteria_conv(recon_conv, img_device) 
        
        optimizer_conv.zero_grad()   
        loss_conv.backward()
        optimizer_conv.step()
    
    print(f'Epoch: {epoch}, Loss: {loss_conv.item():.4f}')
    outputs_conv.append((epoch, img_device.detach().cpu(), recon_conv.detach().cpu()))


#visualization

for k in range(0, num_epochs, 2):
    plt.figure(figsize=(9,2))
    plt.gray()
    
    img_c=outputs_conv[k][1].numpy()
    recon_c=outputs_conv[k][2].numpy()
    
    for i, img in enumerate(img_c):
        if i>=9: break
        img = img.squeeze()
        plt.subplot(2, 9, i+1)
        plt.imshow(img)
    
    for i, img in enumerate(recon_c):
        if i>=9: break
        img = img.squeeze()
        plt.subplot(2, 9, i+1+9)
        plt.imshow(img)

plt.show()
print('done')