import torch
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassPrecision,
    MulticlassRecall,
    MulticlassF1Score, 
    MulticlassConfusionMatrix
)
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from src.dataset import create_dataloaders
from utils.config import MODEL_DIR, INPUT_FEATURES, CLASSES
from src.model import ANN

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# device = torch.device('cpu')


model = ANN(num_features=784).to(device)
model.load_state_dict(
    torch.load(
        MODEL_DIR / "fashion_mnist_ann.pth",
        map_location=device
    )
)

model.eval()

train_loader, val_loader, test_loader = create_dataloaders()

accuracy_metric = MulticlassAccuracy(num_classes=10)
precision_metric = MulticlassPrecision(num_classes=10, average='macro')
recall_metric = MulticlassRecall(num_classes=10, average='macro')
f1_metric = MulticlassF1Score(num_classes=10, average='macro')
confusion_metric = MulticlassConfusionMatrix(num_classes=10)

with torch.inference_mode():
    
    for features, labels in test_loader:
        
        features = torch.flatten(features,start_dim=1).to(device)
        labels = labels.to(device)
        
        outputs = model(features)
        
        outputs = outputs.cpu()
        labels = labels.cpu()
        
        accuracy_metric.update(outputs, labels)
        precision_metric.update(outputs, labels)
        recall_metric.update(outputs, labels)
        f1_metric.update(outputs, labels)
        confusion_metric.update(outputs, labels)
    
accuracy = accuracy_metric.compute()
precision = precision_metric.compute()
recall = recall_metric.compute()
f1 = f1_metric.compute()
cf = confusion_metric.compute().numpy()

print("\n========== Test Evaluation Results ==========")
print(f"Accuracy  : {accuracy.item() * 100:.2f}%")
print(f"Precision : {precision.item():.4f}")
print(f"Recall    : {recall.item():.4f}")
print(f"F1 Score  : {f1.item():.4f}")
print("=============================================")




disp = ConfusionMatrixDisplay(
    confusion_matrix=cf,
    display_labels=CLASSES
)

disp.plot(cmap="Blues", xticks_rotation=45)

plt.title("Fashion MNIST Confusion Matrix")
plt.tight_layout()

plt.savefig("results/confusion_matrix.png", dpi=300)
plt.show()
