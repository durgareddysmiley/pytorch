import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import json
import os
from tqdm import tqdm
from models import StudentModel, get_model_params

def distillation_loss(student_logits, teacher_logits, true_labels, temperature, alpha):
    """
    Knowledge Distillation Loss function.
    """
    # Soft target loss component (KL Divergence)
    # T^2 scaling is important to keep gradients at same scale as CE
    soft_targets = F.softmax(teacher_logits / temperature, dim=-1)
    soft_prob = F.log_softmax(student_logits / temperature, dim=-1)
    kl_div_loss = F.kl_div(soft_prob, soft_targets, reduction='batchmean') * (temperature**2)

    # Hard label loss component (Cross-Entropy)
    ce_loss = F.cross_entropy(student_logits, true_labels)

    # Weighted combination
    total_loss = alpha * ce_loss + (1 - alpha) * kl_div_loss
    return total_loss

def train_student(temperature, alpha, epochs=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Data
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    # We need to pair train images with precomputed logits
    # Since augmentation is applied, we can't easily pair them if we shuffle or transform differently.
    # Actually, the standard practice for precomputed logits is to NOT use augmentation or use the same indices.
    # To keep it simple and effective, I'll load images and targets, and zip them with logits.
    
    try:
        teacher_logits = torch.load("output/teacher/teacher_logits.pth")
    except FileNotFoundError:
        print("Logits not found.")
        return 0.0

    # Create a wrapper dataset that returns (image, label, teacher_logit)
    class DistillationDataset(torch.utils.data.Dataset):
        def __init__(self, cifar_dataset, logits):
            self.cifar = cifar_dataset
            self.logits = logits
        def __getitem__(self, index):
            img, label = self.cifar[index]
            logit = self.logits[index]
            return img, label, logit
        def __len__(self):
            return len(self.cifar)

    distill_dataset = DistillationDataset(trainset, teacher_logits)
    trainloader = DataLoader(distill_dataset, batch_size=128, shuffle=True, num_workers=2)

    testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)

    model = StudentModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        for inputs, targets, t_logits in trainloader:
            inputs, targets, t_logits = inputs.to(device), targets.to(device), t_logits.to(device)
            optimizer.zero_grad()
            s_logits = model(inputs)
            loss = distillation_loss(s_logits, t_logits, targets, temperature, alpha)
            loss.backward()
            optimizer.step()

        # Eval
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        test_acc = 100. * correct / total
        if test_acc > best_acc:
            best_acc = test_acc
            
    return best_acc / 100.0, model

if __name__ == "__main__":
    # Test run
    acc, _ = train_student(temperature=4, alpha=0.5, epochs=1)
    print(f"Test Student Accuracy: {acc:.4f}")
