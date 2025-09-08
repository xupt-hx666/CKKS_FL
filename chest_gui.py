import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QPushButton,
                             QLabel, QFileDialog, QVBoxLayout, QWidget,
                             QHBoxLayout, QMessageBox, QTextEdit)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
from model import MedModel
from args import args_parser
import torch
from torchvision import transforms

DISEASE_NAMES = [
    "肺不张", "心脏肥大", "胸腔积液", "浸润", "肿块",
    "结节", "肺炎", "气胸", "实变", "水肿",
    "肺气肿", "纤维化", "胸膜增厚", "疝"
]


class ChestDetectorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.args = args_parser()
        self.model = self.load_model()
        self.initUI()

    def load_model(self):
        """加载训练好的模型"""
        model = MedModel("chest_detector").to(self.args.device)
        try:
            model.load_state_dict(torch.load('chest_model.pth', map_location=self.args.device))
            print("成功加载训练好的模型")
        except FileNotFoundError:
            print("警告：未找到训练好的模型，使用初始化模型")
        model.eval()
        return model

    def initUI(self):
        """初始化用户界面"""
        self.setWindowTitle("基于联邦学习的胸部X光病症检测系统")
        self.setGeometry(100, 100, 1000, 800)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout()
        control_layout = QHBoxLayout()

        self.load_btn = QPushButton("加载图像")
        self.detect_btn = QPushButton("图像检测")
        self.clear_btn = QPushButton("清空结果")

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(512, 512)
        self.image_label.setStyleSheet("border: 1px solid black;")

        self.result_display = QTextEdit()
        self.result_display.setReadOnly(True)
        self.result_display.setStyleSheet("font-size: 14px;")
        self.result_display.setText("等待检测...")

        control_layout.addWidget(self.load_btn)
        control_layout.addWidget(self.detect_btn)
        control_layout.addWidget(self.clear_btn)

        main_layout.addLayout(control_layout)
        main_layout.addWidget(self.image_label)
        main_layout.addWidget(self.result_display, 1)  # 设置可伸缩比例

        central_widget.setLayout(main_layout)

        self.load_btn.clicked.connect(self.load_image)
        self.detect_btn.clicked.connect(self.detect_diseases)
        self.clear_btn.clicked.connect(self.clear_results)

    def load_image(self):
        """加载X光图像"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择X光影像", "",
            "图像文件 (*.png *.jpg *.jpeg *.bmp)"
        )

        if file_path:
            self.image_path = file_path
            pixmap = QPixmap(file_path)
            scaled_pixmap = pixmap.scaled(
                512, 512, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.image_label.setPixmap(scaled_pixmap)
            self.result_display.setText("图像已加载，点击检测按钮进行分析")

    def detect_diseases(self):
        """检测14种胸部疾病"""
        if not hasattr(self, 'image_path'):
            QMessageBox.warning(self, "警告", "请先加载图像")
            return

        try:
            image = cv2.imread(self.image_path, cv2.IMREAD_GRAYSCALE)
            image = cv2.resize(image, (self.args.img_size, self.args.img_size))

            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
                transforms.Lambda(lambda x: x.view(-1))
            ])

            tensor_image = transform(image).unsqueeze(0).to(self.args.device)

            with torch.no_grad():
                outputs = self.model(tensor_image)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidences = probabilities[0].cpu().numpy()

            report = "胸部疾病检测报告：\n\n"
            report += "最可能的诊断：\n"

            top3_indices = np.argsort(confidences)[::-1][:3]
            for i, idx in enumerate(top3_indices):
                report += f"{i + 1}. {DISEASE_NAMES[idx]}: {confidences[idx] * 100:.2f}%\n"

            report += "\n所有病症概率：\n"
            for idx, prob in enumerate(confidences):
                report += f"- {DISEASE_NAMES[idx]}: {prob * 100:.2f}%\n"

            report += "\n医疗建议：\n"
            top_disease = DISEASE_NAMES[top3_indices[0]]
            if top_disease == "肺炎":
                report += "检测到肺炎可能性较高，建议立即进行抗生素治疗和胸部CT检查。"
            elif top_disease == "气胸":
                report += "检测到气胸可能性较高，建议立即进行胸部X光复查和胸腔闭式引流术评估。"
            elif top_disease == "心脏肥大":
                report += "检测到心脏肥大可能性较高，建议进行心电图和心脏超声检查。"
            else:
                report += "请结合临床病史和其他检查结果进行综合诊断，建议3个月内复查。"

            self.result_display.setText(report)

        except Exception as e:
            QMessageBox.critical(self, "错误", f"检测失败: {str(e)}")
            self.result_display.setText(f"检测失败: {str(e)}")

    def clear_results(self):
        """清空结果"""
        self.image_label.clear()
        self.result_display.setText("等待检测...")
        if hasattr(self, 'image_path'):
            delattr(self, 'image_path')


def main():
    app = QApplication(sys.argv)
    window = ChestDetectorApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
