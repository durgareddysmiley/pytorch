import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class TeacherModel(nn.Module):
    def __init__(self, num_classes=10):
        super(TeacherModel, self).__init__()
        # Use ResNet-18 as the teacher
        self.model = models.resnet18(weights=None)
        # Modify the first conv layer for CIFAR-10 (32x32 images)
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool = nn.Identity()
        # Modify the final fully connected layer
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)

class StudentModel(nn.Module):
    def __init__(self, num_classes=10):
        super(StudentModel, self).__init__()
        # Optimized to be 5-10x smaller than ResNet-18
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def get_model_params(model):
    return sum(p.numel() for p in model.parameters())

if __name__ == "__main__":
    teacher = TeacherModel()
    student = StudentModel()
    
    t_params = get_model_params(teacher)
    s_params = get_model_params(student)
    
    print(f"Teacher parameters: {t_params:,}")
    print(f"Student parameters: {s_params:,}")
    print(f"Compression ratio: {t_params / s_params:.2f}x")
