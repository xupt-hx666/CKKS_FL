import os
from server import FedPer


def main():
    model_exists = os.path.exists('chest_model.pth')
    if model_exists:
        print("=== 发现训练好的模型 ====")
        choice = input("请选择操作：[1]启动检测界面 [2] 继续训练")

        if choice == '1':
            from chest_gui import main as gui_main
            gui_main()
        elif choice == '2':
            print("==== 继续训练模型 ====")
            fed_system = FedPer()
            fed_system.load_model('chest_model.pth')
            fed_system.run()
            from chest_gui import main as gui_main
            gui_main()
    else:
        fed_system = FedPer()
        fed_system.run()
        from chest_gui import main as gui_main
        gui_main()


if __name__ == "__main__":
    main()

"python main.py"
