import os
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from torchvision.models import resnet18, ResNet18_Weights
from tqdm import tqdm

class ResNet18_FeatureExtractor(nn.Module):
    def __init__(self, feature_dim: int = 512, pretrained: bool = True):
        super().__init__()
        base_model = resnet18(
            weights=ResNet18_Weights.DEFAULT if pretrained else None
        )

        self.backbone = nn.Sequential(
            base_model.conv1,
            base_model.bn1,
            base_model.relu,
            base_model.maxpool,
            base_model.layer1,
            base_model.layer2,
            base_model.layer3,
            base_model.layer4,
            base_model.avgpool,
        )

        self.feature_proj = nn.Linear(512, feature_dim)

    def forward(self, x: torch.Tensor, mode: str = "features") -> torch.Tensor:
        x = self.backbone(x)
        x = torch.flatten(x, 1)
        x = self.feature_proj(x)
        return x

def split_cifar10_tasks(
    num_tasks: int = 5, seed: int = 42, shuffle: bool = True
) -> List[List[int]]:
    np.random.seed(seed)
    classes = np.arange(10)
    if shuffle:
        np.random.shuffle(classes)
    classes_per_task = 10 // num_tasks
    return [
        classes[i * classes_per_task:(i + 1) * classes_per_task].tolist()
        for i in range(num_tasks)
    ]

def get_task_indices(dataset, task_classes: List[int]) -> List[int]:
    targets = np.array(dataset.targets)
    task_classes = set(task_classes)
    return [i for i, y in enumerate(targets) if y in task_classes]

def extract_current_task_features(
    model: nn.Module,
    dataset,
    task_classes: List[int],
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:

    model.eval()
    features_list = []
    labels_list = []

    task_subset = Subset(dataset, get_task_indices(dataset, task_classes))
    dataloader = DataLoader(
        task_subset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True
    )

    with torch.no_grad():
        for images, labels in tqdm(
            dataloader, desc=f"Extracting features for {task_classes}"
        ):
            images = images.to(device)
            feats = model(images)
            features_list.append(feats.cpu().numpy())
            labels_list.append(labels.numpy())

    return np.concatenate(features_list), np.concatenate(labels_list)

def main():
    seed = 21
    num_tasks = 5
    feature_dim = 512
    data_root = "./.data"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features_dir = f"././features/cifar10_{seed}"
    os.makedirs(features_dir, exist_ok=True)
    print("Saving extracted features to:", features_dir)

    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
        ),
    ])
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
        ),
    ])

    full_train = torchvision.datasets.CIFAR10(root=data_root, train=True,
                                              transform=train_transform, download=True)
    full_test = torchvision.datasets.CIFAR10(root=data_root, train=False,
                                             transform=test_transform, download=True)

    tasks = split_cifar10_tasks(num_tasks=num_tasks, seed=seed)
    print("Task sequence:", tasks)

    model = ResNet18_FeatureExtractor(feature_dim=feature_dim, pretrained=True).to(device)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    for task_id, task_classes in enumerate(tasks):
        print(f"\n--- Task {task_id + 1}/{num_tasks} Classes: {task_classes} ---")

        train_feats, train_labels = extract_current_task_features(
            model, full_train, task_classes, device
        )
        test_feats, test_labels = extract_current_task_features(
            model, full_test, task_classes, device
        )

        np.save(os.path.join(features_dir, f"task_{task_id}_train_feats.npy"), train_feats)
        np.save(os.path.join(features_dir, f"task_{task_id}_train_labels.npy"), train_labels)
        np.save(os.path.join(features_dir, f"task_{task_id}_test_feats.npy"), test_feats)
        np.save(os.path.join(features_dir, f"task_{task_id}_test_labels.npy"), test_labels)

        print(f"Saved features for task {task_id + 1}. Train {train_feats.shape}, Test {test_feats.shape}")

    print("\nAll tasks processed. Features saved to:", features_dir)


if __name__ == "__main__":
    main()
