import torch
from PIL import Image
from torchvision import transforms

from src.model import ANN
from utils.config import MODEL_DIR, INPUT_FEATURES, CLASSES


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

model = ANN(num_features=INPUT_FEATURES).to(device)

model.load_state_dict(
    torch.load(
        MODEL_DIR / "fashion_mnist_ann.pth",
        map_location=device
    )
)

model.eval()

transform = transforms.Compose([
    transforms.Resize((28,28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5, ))
])


def predict_image(image_path):
    
    image = Image.open(image_path).convert("L")
    
    image = transform(image)
    
    image = image.unsqueeze(0).to(device)
    
    with torch.inference_mode():
        
        outputs = model(image.flatten(start_dim=1))
        
        predicted_class = outputs.argmax(dim=1).item()
        
        predicted_label = CLASSES[predicted_class]
        
    return predicted_label

if __name__ == "__main__":

    image_path = "test_image.png"

    prediction = predict_image(image_path)

    print(f"Predicted Class: {prediction}")

