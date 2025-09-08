import torch
from torchvision import transforms
from torch.utils.data import DataLoader, Subset  # subset加载数据子集
from medmnist import ChestMNIST
from args import args_parser

args = args_parser()

image_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Grayscale(num_output_channels=1),
    transforms.Normalize(mean=[0.5], std=[0.5]),
    transforms.Lambda(lambda x: x.view(-1))
])


# train_dataset = ChestMNIST(split="train", transform=image_transform, download=True)
# val_dataset = ChestMNIST(split='val', transform=image_transform, download=True)
# test_dataset = ChestMNIST(split='test', transform=image_transform, download=True)
train_dataset = ChestMNIST(root="C:/Users/coolboy/.medmnist", split="train", transform=image_transform, download=False)
val_dataset = ChestMNIST(root="C:/Users/coolboy/.medmnist", split='val', transform=image_transform, download=False)
test_dataset = ChestMNIST(root="C:/Users/coolboy/.medmnist", split='test', transform=image_transform, download=False)


class SingleLabelDataset(torch.utils.data.Dataset):
    """将one-hot标签转换为单标签索引的包装器"""
    def __init__(self, subset):
        self.subset = subset

    def __getitem__(self, idx):
        x, y = self.subset[idx]
        y_tensor = torch.from_numpy(y)
        label = torch.argmax(y_tensor).long()
        return x, label

    def __len__(self):
        return len(self.subset)


def load_data(client_id):
    total_samples = len(train_dataset)
    samples_per_client = total_samples // args.K
    indices = list(range(client_id * samples_per_client, (client_id + 1) * samples_per_client))

    train_subset = SingleLabelDataset(Subset(train_dataset, indices))
    val_subset = SingleLabelDataset(val_dataset)
    test_subset = SingleLabelDataset(test_dataset)

    train_loader = DataLoader(
        train_subset,
        batch_size=args.B,
        shuffle=True
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=args.B,
        shuffle=False
    )
    test_loader = DataLoader(
        test_subset,
        batch_size=args.B,
        shuffle=False
    )

    # print(inputs.shape in loader)  # [32, 1, 28, 28]
    # print(labels.shape)  # [B,1]数据加载器错误加载了维度，在后续标签处理时需要将标签压缩为一维

    return train_loader, val_loader, test_loader
