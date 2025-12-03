import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
import pytorch_lightning as pl
from PIL import Image
import io


PLANT_CLASSES = [
    "Aloevera", "Banana", "Bilimbi", "Cantaloupe", "Cassava",
    "Coconut", "Corn", "Cucumber", "Curcuma", "Eggplant",
    "Galangal", "Ginger", "Guava", "Kale", "Longbeans",
    "Mango", "Melon", "Orange", "Paddy", "Papaya",
    "Peper Chili", "Pineapple", "Pomelo", "Shallot", "Soybeans",
    "Spinach", "Sweet Potatoes", "Tobacco", "Waterapple", "Watermelon"
]



class VGG11ClassificationModule(pl.LightningModule):
    def __init__(self, num_classes=30):
        super(VGG11ClassificationModule, self).__init__()
        self.model = models.vgg11(weights=None)  #we load from checkpoint
        num_features = self.model.classifier[6].in_features
        self.model.classifier[6] = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.model(x)



def get_inference_transforms():
    """
    For the API (Inference), we do NOT use random augmentation.
    We use deterministic resizing and normalization.
    """
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


def load_model(checkpoint_path):
    """Loads the trained model from the .ckpt file."""
    print(f"--- [Vision]: Loading model from {checkpoint_path} ---")
    model = VGG11ClassificationModule.load_from_checkpoint(
        checkpoint_path,
        num_classes=len(PLANT_CLASSES)
    )
    model.eval()
    return model


def predict_single_image(model, image_bytes):
    """
    Takes raw image bytes, transforms them, and returns the class name.
    """
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    transform = get_inference_transforms()
    image_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted_idx = torch.max(outputs, 1)
    class_name = PLANT_CLASSES[predicted_idx.item()]
    return class_name