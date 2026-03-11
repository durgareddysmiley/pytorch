import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
from tqdm import tqdm
from models import TeacherModel

def precompute_logits():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("output/teacher", exist_ok=True)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = DataLoader(trainset, batch_size=128, shuffle=False, num_workers=2)

    model = TeacherModel().to(device)
    try:
        model.load_state_dict(torch.load("output/teacher/teacher_model.pth", map_location=device))
    except FileNotFoundError:
        print("Teacher model not found. Run train_teacher.py first.")
        return

    model.eval()
    all_logits = []
    
    print("Pre-computing teacher logits...")
    with torch.no_grad():
        for inputs, _ in tqdm(trainloader):
            inputs = inputs.to(device)
            outputs = model(inputs)
            all_logits.append(outputs.cpu())
            
    all_logits = torch.cat(all_logits, dim=0)
    torch.save(all_logits, "output/teacher/teacher_logits.pth")
    print("Logits saved to output/teacher/teacher_logits.pth")

if __name__ == "__main__":
    precompute_logits()
Line 1-40/40 (100%)
