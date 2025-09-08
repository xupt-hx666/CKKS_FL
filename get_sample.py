import os
import torch
from torchvision.utils import save_image
from medmnist import ChestMNIST
from torchvision import transforms

os.makedirs('samples', exist_ok=True)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Grayscale(num_output_channels=1)
])

test_dataset = ChestMNIST(split='test', transform=transform, download=True)

DISEASE_NAMES = [
    "肺不张", "心脏肥大", "胸腔积液", "浸润", "肿块",
    "结节", "肺炎", "气胸", "实变", "水肿",
    "肺气肿", "纤维化", "胸膜增厚", "疝"
]

collected_labels = set()

for idx, (img, label) in enumerate(test_dataset):

    label_idx = torch.argmax(torch.from_numpy(label)).item()

    if label_idx not in collected_labels:
        save_image(img, f'samples/{label_idx}_{DISEASE_NAMES[label_idx]}.png')
        collected_labels.add(label_idx)

        if len(collected_labels) == 14:
            break

print("14个类别的样本图片已保存到 samples 目录")
