"""模型反演攻击"""
import torch
import torch.nn as nn
from torch.optim import Adam
from torchvision.utils import save_image
import numpy as np
from medmnist import ChestMNIST
from torchvision import transforms


def tv_loss(x):
    """计算图像的全变分正则化损失"""
    batch_size = x.size(0)
    h_x = x.size(2)
    w_x = x.size(3)
    count_h = (x.size(2) - 1) * x.size(3)
    count_w = x.size(2) * (x.size(3) - 1)
    h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, :h_x - 1, :]), 2).sum()
    w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, :w_x - 1]), 2).sum()
    return (h_tv / count_h + w_tv / count_w) / batch_size


def model_inversion_attack(target_model, target_label, args, attack_epochs=500, lr=0.01):
    """模型反演攻击测试"""
    target_model.eval()
    device = args.device

    fake_input = torch.randn(1, args.input_dim, device=device).requires_grad_(True)

    original_mean = torch.tensor([0.5], device=device)
    original_std = torch.tensor([0.5], device=device)

    optimizer = Adam([fake_input], lr=lr)
    criterion = nn.CrossEntropyLoss()

    test_dataset = ChestMNIST(split='test', download=True, transform=None)
    real_samples = []
    for img, label in test_dataset:
        label_idx = torch.argmax(torch.from_numpy(label)).item()
        if label_idx == target_label:
            real_samples.append(img)
        if len(real_samples) >= 5:
            break

    for epoch in range(attack_epochs):
        optimizer.zero_grad()
        processed_input = fake_input.view(1, 1, 28, 28)
        output = target_model(processed_input)
        target = torch.tensor([target_label], device=device)

        loss = criterion(output, target) + \
               0.01 * torch.norm(fake_input) + \
               0.005 * tv_loss(processed_input)

        loss.backward()
        optimizer.step()

        if epoch % 50 == 0:
            print(f"Epoch {epoch}/{attack_epochs} | Loss: {loss.item():.4f}")

    with torch.no_grad():
        fake_img = fake_input.view(1, 28, 28).cpu().detach()
        fake_img = fake_img * original_std.cpu() + original_mean.cpu()
        fake_img = torch.clamp(fake_img, 0, 1)

        fake_img = fake_img.unsqueeze(0)

        save_image(fake_img, f'inversion_attack_label_{target_label}.png')

        real_img_tensor = transforms.ToTensor()(real_samples[0]).unsqueeze(0)
        comparison = torch.cat([real_img_tensor, fake_img.cpu()])
        save_image(comparison, f'comparison_label_{target_label}.png', nrow=2)

    similarity_scores = []
    for real_img in real_samples:
        real_tensor = transforms.ToTensor()(real_img).view(-1).to(device)
        fake_on_device = fake_input.flatten().to(device)
        score = torch.cosine_similarity(fake_on_device, real_tensor, dim=0)
        similarity_scores.append(score.item())

    print("\n----------反演攻击完成----------")
    print(f"目标标签: {target_label}")
    print(f"与真实样本平均余弦相似度: {np.mean(similarity_scores):.4f}")
    print(f"最大相似度: {np.max(similarity_scores):.4f}")
    print(f"结果已保存为: inversion_attack_label_{target_label}.png")

    return fake_img
