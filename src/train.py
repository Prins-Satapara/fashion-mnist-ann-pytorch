import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from src.dataset import create_dataloaders
from src.model import ANN
from utils.config import LEARNING_RATE, EPOCHS, INPUT_FEATURES, MODEL_DIR

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

train_loader, val_loader, _ = create_dataloaders()

model = ANN(num_features=INPUT_FEATURES).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

train_losses = []
val_losses = []
val_accuracies = []

for epoch in range(EPOCHS):
    
    model.train()

    running_loss = 0.0
    
    for features, labels in train_loader:
        
        features = torch.flatten(features, start_dim=1).to(device)
        labels = labels.to(device)
        
        # zero grad
        optimizer.zero_grad()
        
        #forward
        outputs = model(features)
        
        # loss
        loss = criterion(outputs, labels)
        
        # back propogation
        loss.backward()
        
        # update 
        optimizer.step()
        
        running_loss += loss.item() * labels.size(0)
    
    epoch_loss = running_loss / len(train_loader.dataset)
    
    #------ validation -------#

    model.eval()
    
    val_loss = 0.0
    correct = 0
    total = 0
    
    with torch.inference_mode():
        
        for features, labels in val_loader:
            
            features = torch.flatten(features, start_dim=1).to(device)
            labels = labels.to(device)
            
            #forward propagation
            outputs = model(features)
            
            # loss
            loss = criterion(outputs, labels)
            val_loss += loss.item() * labels.size(0)
            
            # accuracy
            predictions = outputs.argmax(dim=1)
            
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
        
        # Average validation loss and accuracy
        avg_val_loss = val_loss / len(val_loader.dataset)

        val_accuracy = (correct / total) * 100

    train_losses.append(epoch_loss)
    val_losses.append(avg_val_loss)
    val_accuracies.append(val_accuracy)
    
    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Train Loss: {epoch_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )

# ------- plotting ------ #

# 1. loss curve

plt.figure(figsize=(8, 5))

plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")

all_losses = train_losses + val_losses
y_min = min(all_losses)
y_max = max(all_losses)
padding = (y_max - y_min) * 0.1
plt.ylim(y_min - padding, y_max + padding)

plt.legend()
plt.grid(True)

plt.savefig("results/loss_curve.png", dpi=300, bbox_inches="tight")
plt.show()


# 2. validation accuracy curve

plt.figure(figsize=(8, 5))

plt.plot(val_accuracies, label="Validation Accuracy")

plt.xlabel("Epochs")
plt.ylabel("Accuracy (%)")
plt.title("Validation Accuracy over Epochs")

plt.legend()
plt.grid(True)

plt.savefig("results/accuracy_curve.png", dpi=300, bbox_inches="tight")
plt.show()


# ---- save the model ---- #

torch.save(model.state_dict(), MODEL_DIR / "fashion_mnist_ann.pth")