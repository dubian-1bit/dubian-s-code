import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch
import torchvision.transforms as transforms
import numpy as np
import threading
import os
import glob
from tqdm import tqdm
import warnings
from model.network import CDNet
from data_utils import TestDatasetFromFolder, calMetric_iou, compute_confusion_matrix_np
from torch.utils.data import DataLoader

# 忽略警告信息
warnings.filterwarnings("ignore")

# 颜色配置（主色调：浅蓝色系）
COLORS = {
    "bg_main": "#e6f2ff",  # 主背景色（浅蓝）
    "bg_panel": "#d1e7fe",  # 面板背景色（稍深的浅蓝）
    "bg_frame": "#b3d9ff",  # 框架背景色（蓝）
    "bg_selected": "#99ccff",  # 选中项背景色（中蓝）
    "fg_selected": "#0066cc",  # 选中项文字色（深蓝）
    "btn_normal": "#99ccff",  # 按钮常态色
    "btn_hover": "#66b3ff",  # 按钮悬停色
    "border": "#66b3ff"  # 边框色
}


class Args:
    def __init__(self):
        self.suffix = ['.png', '.jpg', '.jpeg', '.tif']  # 支持的图片格式


class WelcomeWindow:
    def __init__(self, root):
        self.root = root
        self.root.configure(background=COLORS["bg_main"])
        self.root.title("耕地变化检测系统-欢迎")
        self.root.geometry("1200x800")  # 与主界面大小一致
        self.root.resizable(False, False)

        # 创建欢迎界面内容（只显示使用说明）
        self._create_welcome_content()

    def _create_welcome_content(self):
        """创建欢迎界面内容（仅包含使用说明）"""
        # 主容器
        main_frame = tk.Frame(self.root, width=1180, height=780, bg=COLORS["bg_main"])
        main_frame.pack_propagate(False)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 标题
        title_label = tk.Label(
            main_frame,
            text="耕地变化检测系统",
            font=("SimHei", 24, "bold"),
            bg=COLORS["bg_main"],
            pady=20
        )
        title_label.pack(anchor=tk.CENTER)

        # 右侧使用说明区域
        guide_frame = tk.LabelFrame(
            main_frame,
            text="使用说明",
            bg=COLORS["bg_panel"],
            bd=2,
            relief=tk.SOLID,
            highlightbackground=COLORS["border"]
        )
        guide_frame.pack(fill=tk.BOTH, expand=True, padx=50, pady=20)

        # 创建一个中心容器用于居中显示说明内容
        center_container = tk.Frame(guide_frame, bg=COLORS["bg_panel"])
        center_container.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        # 使用说明内容
        guide_text = [
            "1.本耕地变化检测程序图片输入尺寸要求为512*512，共有尺寸转化、模型评估、单图检测和批量检测四个功能选项",
            "",
            "2.尺寸转化：若原图尺寸不符合输入要求，可通过该功能转化",
            "",
            "3.模型评估：对程序所使用的模型进行性能测试",
            "",
            "4.单图检测：对一对双时相耕地变化图进行检测",
            "",
            "5.批量检测：对所提供文件中所有图片进行检测",
            "",
            "6.更多详细信息请查看操作手册"
        ]

        # 显示使用说明文本
        for i, text in enumerate(guide_text):
            label = tk.Label(
                center_container,
                text=text,
                font=("SimHei", 16),
                bg=COLORS["bg_panel"],
                justify=tk.LEFT,
                wraplength=1000
            )
            label.pack(anchor=tk.W, pady=8)

        # 开始使用按钮
        start_btn = tk.Button(
            main_frame,
            text="开始使用",
            command=self._start_main_app,
            font=("SimHei", 14),
            bg=COLORS["btn_normal"],
            relief=tk.RAISED,
            padx=30,
            pady=15
        )
        start_btn.pack(side=tk.BOTTOM, pady=30)
        start_btn.bind("<Enter>", lambda e: start_btn.config(bg=COLORS["btn_hover"]))
        start_btn.bind("<Leave>", lambda e: start_btn.config(bg=COLORS["btn_normal"]))

    def _start_main_app(self):
        """启动主应用程序"""
        # 关闭欢迎窗口
        self.root.destroy()
        # 创建主应用窗口
        main_root = tk.Tk()
        app = RobustImageViewerApp(main_root)
        # 主窗口关闭时直接退出程序
        main_root.protocol("WM_DELETE_WINDOW", lambda: main_root.destroy())


class RobustImageViewerApp:
    def __init__(self, root):
        self.root = root
        self.root.configure(background=COLORS["bg_main"])
        self.root.title("耕地变化检测系统V1.0")
        self.root.geometry("1200x800")
        self.root.resizable(False, False)

        # 初始化模型和预处理
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._safe_load_model()
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        # 初始化变量
        self.time1_image_pil = None
        self.time2_image_pil = None
        self.result_image_pil = None
        self.change_image_tk = None
        self.batch_results = []  # 存储批量检测结果信息
        self.current_batch_index = -1  # 当前预览的结果索引
        self.eval_results = {}  # 存储模型评估结果

        # 图片裁剪相关变量
        self.original_image = None
        self.original_file_path = ""
        self.crop_images = []  # 存储裁剪后的图像
        self.crop_in_progress = False
        self.ui_elements = []  # 存储UI元素引用，防止被回收
        self.tk_image_references = {}  # 存储Tkinter图像引用

        # 当前选中的选项 - 默认选中"尺寸转化"
        self.selected_option = "尺寸转化"

        # 创建界面
        self._create_ui()

        # 界面渲染后强制刷新尺寸
        self.root.update_idletasks()

    def _safe_load_model(self):
        """安全加载模型，处理可能的错误"""
        try:
            model = CDNet().to(self.device)
            # 尝试加载预训练权重（如果有）
            if os.path.exists("epochs/CLCD/MSCANet2/netCD_epoch_43.pth"):
                model.load_state_dict(
                    torch.load("epochs/CLCD/MSCANet2/netCD_epoch_43.pth", map_location=self.device))
            model.eval()
            return model
        except Exception as e:
            messagebox.showerror("模型加载错误", f"无法加载模型: {str(e)}", parent=self.root)
            return None

    def _create_ui(self):
        """构建完整界面：功能选项区+内容区+结果区"""
        # 主容器
        main_frame = tk.Frame(self.root, width=1180, height=700, bg=COLORS["bg_main"])
        main_frame.pack_propagate(False)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 左侧总面板（功能选项 + 内容区域）
        left_total_panel = tk.Frame(main_frame, bg=COLORS["bg_main"], width=580, height=700)
        left_total_panel.pack_propagate(False)
        left_total_panel.pack(side=tk.LEFT, padx=5, pady=5)

        # 左侧功能选项区域（带标题）
        options_panel = tk.LabelFrame(
            left_total_panel,
            text="功能选项",
            bg=COLORS["bg_panel"],
            width=150,
            height=700,
            bd=2,
            relief=tk.SOLID,
            highlightbackground=COLORS["border"]
        )
        options_panel.pack_propagate(False)
        options_panel.pack(side=tk.LEFT, padx=0, pady=0, fill=tk.Y)

        # 功能选项（纵向排列）- 移除了"简要说明"
        self.option_labels = {}
        options = ["尺寸转化", "模型评估", "单图检测", "批量检测"]
        for option in options:
            label = tk.Label(
                options_panel,
                text=option,
                font=("SimHei", 16),
                bg=COLORS["bg_panel"],
                fg="black",
                anchor=tk.CENTER,
                padx=10,
                pady=20
            )
            label.pack(fill=tk.X, pady=2)
            label.bind("<Button-1>", lambda e, opt=option: self._select_option(opt))
            # 鼠标悬停效果
            label.bind("<Enter>", lambda e, l=label: l.config(bg=COLORS["bg_selected"]))
            label.bind("<Leave>", lambda e, l=label: l.config(bg=COLORS["bg_panel"]) if l[
                                                                                            "text"] != self.selected_option else None)
            self.option_labels[option] = label

        # 左侧内容区域（根据选项显示不同内容）
        self.content_panel = tk.Frame(left_total_panel, bg=COLORS["bg_main"], width=410, height=700)
        self.content_panel.pack_propagate(False)
        self.content_panel.pack(side=tk.RIGHT, padx=5, pady=5, fill=tk.BOTH, expand=True)

        # 右侧结果区域
        self.right_panel = tk.Frame(main_frame, bg=COLORS["bg_main"], width=580, height=700)
        self.right_panel.pack_propagate(False)
        self.right_panel.pack(side=tk.RIGHT, padx=5, pady=5, fill=tk.BOTH, expand=True)

        # 底部按钮区域
        self.btn_frame = tk.Frame(self.root, height=50, bg=COLORS["bg_main"])
        self.btn_frame.pack_propagate(False)
        self.btn_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=10)

        # 初始化默认显示"尺寸转化"界面
        self._create_image_crop_content()
        self._create_image_crop_result()
        self._create_image_crop_buttons()
        self._update_option_style()

    def _select_option(self, option):
        """选择功能选项并更新界面"""
        self.selected_option = option
        self._update_option_style()

        # 根据选择的选项创建相应的界面
        if option == "尺寸转化":
            self._create_image_crop_content()
            self._create_image_crop_result()
            self._create_image_crop_buttons()
        elif option == "模型评估":
            self._create_model_eval_content()
            self._create_model_eval_result()
            self._create_model_eval_buttons()
        elif option == "单图检测":
            self._create_single_detection_content()
            self._create_single_detection_result()
            self._create_single_detection_buttons()
        elif option == "批量检测":
            self._create_batch_detection_content()
            self._create_batch_detection_result()
            self._create_batch_detection_buttons()

    def _update_option_style(self):
        """更新选项的样式，突出显示当前选中的选项"""
        for option, label in self.option_labels.items():
            if option == self.selected_option:
                label.config(bg=COLORS["bg_selected"], fg=COLORS["fg_selected"])
            else:
                label.config(bg=COLORS["bg_panel"], fg="black")

    # ------------------------------ 图片裁剪功能实现 ------------------------------
    def _create_image_crop_content(self):
        """创建图片裁剪的左侧内容区域"""
        for widget in self.content_panel.winfo_children():
            widget.destroy()

        # 左侧内容区域（原始图像显示）
        content_frame = tk.Frame(self.content_panel, bg=COLORS["bg_main"])
        content_frame.pack(fill=tk.BOTH, expand=True)

        # 原始图像区域
        original_frame = tk.LabelFrame(
            content_frame,
            text="原始图像",
            bg=COLORS["bg_panel"],
            bd=2,
            relief=tk.SOLID,
            highlightbackground=COLORS["border"]
        )
        original_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 原始图像带滚动条
        original_scroll_frame = tk.Frame(original_frame, bg=COLORS["bg_panel"])
        original_scroll_frame.pack(fill=tk.BOTH, expand=True)

        self.original_canvas = tk.Canvas(original_scroll_frame, bg="white", bd=1, relief=tk.SUNKEN)
        self.original_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        original_vscroll = tk.Scrollbar(
            original_scroll_frame,
            orient=tk.VERTICAL,
            command=self.original_canvas.yview,
            bg=COLORS["bg_panel"]
        )
        original_vscroll.pack(side=tk.RIGHT, fill=tk.Y)

        original_hscroll = tk.Scrollbar(
            original_frame,
            orient=tk.HORIZONTAL,
            command=self.original_canvas.xview,
            bg=COLORS["bg_panel"]
        )
        original_hscroll.pack(side=tk.BOTTOM, fill=tk.X)

        self.original_canvas.config(yscrollcommand=original_vscroll.set, xscrollcommand=original_hscroll.set)
        self.original_placeholder = self.original_canvas.create_text(
            200,
            300,
            text="请选择图片",
            font=("SimHei", 16)
        )

        # 状态显示
        self.status_var = tk.StringVar(value="就绪")
        status_label = tk.Label(
            content_frame,
            textvariable=self.status_var,
            bd=1,
            relief=tk.SUNKEN,
            anchor=tk.W,
            bg=COLORS["bg_panel"],
            font=("SimHei", 10)
        )
        status_label.pack(fill=tk.X, padx=5, pady=5)

    def _create_image_crop_result(self):
        """创建图片裁剪的右侧结果区域"""
        for widget in self.right_panel.winfo_children():
            widget.destroy()

        # 右侧结果区域
        result_frame = tk.LabelFrame(
            self.right_panel,
            text="裁剪结果 (512×512)",
            bg=COLORS["bg_panel"],
            bd=2,
            relief=tk.SOLID,
            highlightbackground=COLORS["border"]
        )
        result_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 裁剪结果带滚动条
        result_scroll_frame = tk.Frame(result_frame, bg=COLORS["bg_panel"])
        result_scroll_frame.pack(fill=tk.BOTH, expand=True)

        self.result_canvas = tk.Canvas(result_scroll_frame, bg="#f0f0f0", bd=1, relief=tk.SUNKEN)
        self.result_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        result_vscroll = tk.Scrollbar(
            result_scroll_frame,
            orient=tk.VERTICAL,
            command=self.result_canvas.yview,
            bg=COLORS["bg_panel"]
        )
        result_vscroll.pack(side=tk.RIGHT, fill=tk.Y)

        result_hscroll = tk.Scrollbar(
            result_frame,
            orient=tk.HORIZONTAL,
            command=self.result_canvas.xview,
            bg=COLORS["bg_panel"]
        )
        result_hscroll.pack(side=tk.BOTTOM, fill=tk.X)

        self.result_canvas.config(yscrollcommand=result_vscroll.set, xscrollcommand=result_hscroll.set)

        # 裁剪结果内部框架
        self.result_inner_frame = tk.Frame(self.result_canvas, bg="#f0f0f0")
        self.result_window = self.result_canvas.create_window(0, 0, window=self.result_inner_frame, anchor="nw")

        # 结果区域初始文本
        self.result_placeholder = self.result_canvas.create_text(
            270,
            350,
            text="裁剪后图片将显示在这里",
            font=("SimHei", 16)
        )

        # 绑定滚动事件
        self.result_inner_frame.bind("<Configure>", self._on_result_configure)
        self.result_canvas.bind("<Configure>", self._on_canvas_configure)

    def _create_image_crop_buttons(self):
        """创建图片裁剪的底部按钮"""
        for widget in self.btn_frame.winfo_children():
            widget.destroy()

        btn_frame = tk.Frame(self.btn_frame, bg=COLORS["bg_main"])
        btn_frame.pack(expand=True)

        # 选择图片按钮
        self.select_btn = tk.Button(
            btn_frame,
            text="选择图片",
            command=self._select_image,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"],
            relief=tk.RAISED,
            padx=10
        )
        self.select_btn.pack(side=tk.LEFT, padx=10)
        self.select_btn.bind("<Enter>", lambda e: self.select_btn.config(bg=COLORS["btn_hover"]))
        self.select_btn.bind("<Leave>", lambda e: self.select_btn.config(bg=COLORS["btn_normal"]))

        # 开始裁剪按钮
        self.crop_btn = tk.Button(
            btn_frame,
            text="开始裁剪",
            state=tk.DISABLED,
            command=self._start_cropping,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"],
            relief=tk.RAISED,
            padx=10
        )
        self.crop_btn.pack(side=tk.LEFT, padx=10)
        self.crop_btn.bind("<Enter>", lambda e: self.crop_btn.config(bg=COLORS["btn_hover"]) if self.crop_btn[
                                                                                                    "state"] == tk.NORMAL else None)
        self.crop_btn.bind("<Leave>", lambda e: self.crop_btn.config(bg=COLORS["btn_normal"]) if self.crop_btn[
                                                                                                     "state"] == tk.NORMAL else None)

        # 全部保存按钮
        self.save_all_btn = tk.Button(
            btn_frame,
            text="全部保存",
            state=tk.DISABLED,
            command=self._save_all_crops,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"],
            relief=tk.RAISED,
            padx=10
        )
        self.save_all_btn.pack(side=tk.LEFT, padx=10)
        self.save_all_btn.bind("<Enter>",
                               lambda e: self.save_all_btn.config(bg=COLORS["btn_hover"]) if self.save_all_btn[
                                                                                                 "state"] == tk.NORMAL else None)
        self.save_all_btn.bind("<Leave>",
                               lambda e: self.save_all_btn.config(bg=COLORS["btn_normal"]) if self.save_all_btn[
                                                                                                  "state"] == tk.NORMAL else None)

    def _on_result_configure(self, event):
        """更新滚动区域"""
        self.result_canvas.configure(scrollregion=self.result_canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        """调整内部框架宽度以匹配画布"""
        self.result_canvas.itemconfig(self.result_window, width=event.width)

    def _select_image(self):
        """选择并显示原始图像"""
        file_path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图像文件", "*.png *.jpg *.jpeg *.tif")]
        )

        if file_path:
            try:
                with Image.open(file_path) as img:
                    self.original_image = img.copy()
                    self.original_file_path = file_path

                    # 显示原始图像
                    self.original_canvas.delete(self.original_placeholder)
                    display_img = self._resize_for_preview(img, 380, 600)
                    self.original_img_tk = ImageTk.PhotoImage(display_img)

                    self.original_canvas.delete("all")
                    self.original_canvas.create_image(0, 0, image=self.original_img_tk, anchor="nw")
                    self.original_canvas.image = self.original_img_tk  # 保存引用
                    self.original_canvas.config(scrollregion=self.original_canvas.bbox("all"))

                    # 更新状态并启用按钮
                    self.status_var.set(f"已加载: {os.path.basename(file_path)}")
                    self.crop_btn.config(state=tk.NORMAL)
                    self.save_all_btn.config(state=tk.DISABLED)

                    # 清除之前的裁剪结果
                    self._clear_crop_results()

            except Exception as e:
                messagebox.showerror("错误", f"无法加载图片: {str(e)}", parent=self.root)
                self.status_var.set("加载失败")

    def _start_cropping(self):
        """开始裁剪图片（在后台线程中执行）"""
        if not self.original_image:
            return

        if self.crop_in_progress:
            messagebox.showinfo("提示", "裁剪正在进行中...", parent=self.root)
            return

        # 准备裁剪
        self.crop_in_progress = True
        self.status_var.set("正在裁剪...")
        self.crop_btn.config(state=tk.DISABLED)
        self.select_btn.config(state=tk.DISABLED)

        # 清除之前的结果
        self._clear_crop_results()

        # 在后台执行裁剪 - 改为使用主线程调度，避免线程安全问题
        self.root.after(10, self._perform_cropping)

    def _perform_cropping(self):
        """执行裁剪操作 - 修改为在主线程执行"""
        try:
            self.crop_images = []
            target_size = 512
            width, height = self.original_image.size

            # 计算裁剪网格
            cols = (width + target_size - 1) // target_size
            rows = (height + target_size - 1) // target_size

            # 执行裁剪
            for i in range(rows):
                for j in range(cols):
                    # 计算裁剪区域
                    left = j * target_size
                    upper = i * target_size
                    right = min(left + target_size, width)
                    lower = min(upper + target_size, height)

                    # 裁剪图片
                    cropped_img = self.original_image.crop((left, upper, right, lower))

                    # 不足512x512的部分填充黑色
                    if cropped_img.size != (target_size, target_size):
                        padded = Image.new('RGB', (target_size, target_size), color='black')
                        padded.paste(cropped_img, (0, 0))
                        cropped_img = padded

                    self.crop_images.append({
                        'image': cropped_img,
                        'position': (i, j)
                    })
                    # 每裁剪完一张就更新一次UI，避免界面假死
                    self.root.update_idletasks()

            # 更新UI显示结果
            self._display_crop_results(rows, cols)
            self.status_var.set(f"裁剪完成，共{len(self.crop_images)}张")
            self.save_all_btn.config(state=tk.NORMAL)

        except Exception as e:
            error_msg = f"裁剪失败: {str(e)}"
            messagebox.showerror("错误", error_msg, parent=self.root)
            self.status_var.set(error_msg)

        finally:
            self.crop_btn.config(state=tk.NORMAL)
            self.select_btn.config(state=tk.NORMAL)
            self.crop_in_progress = False

    def _display_crop_results(self, rows, cols):
        """显示裁剪结果"""
        # 清除占位文本
        self.result_canvas.delete(self.result_placeholder)

        # 显示裁剪信息
        info_label = tk.Label(
            self.result_inner_frame,
            text=f"共裁剪出 {len(self.crop_images)} 张 512×512 图片",
            font=("SimHei", 10, "bold"),
            bg="#f0f0f0"
        )
        info_label.grid(row=0, column=0, columnspan=cols, pady=10)

        # 存储所有UI元素引用，防止被回收
        self.ui_elements = [info_label]

        # 显示预览图
        preview_size = 100
        for item in self.crop_images:
            i, j = item['position']
            row = i + 1  # +1 因为第0行是信息
            col = j

            # 调整预览图大小
            try:
                # 兼容不同Pillow版本
                if hasattr(Image, 'LANCZOS'):
                    preview_img = item['image'].resize((preview_size, preview_size), Image.LANCZOS)
                else:
                    preview_img = item['image'].resize((preview_size, preview_size), Image.ANTIALIAS)

                img_tk = ImageTk.PhotoImage(preview_img)

                # 使用Label显示图片
                img_label = tk.Label(
                    self.result_inner_frame,
                    image=img_tk,
                    borderwidth=1,
                    relief="solid",
                    bg="#f0f0f0"
                )
                img_label.image = img_tk  # 保存引用
                img_label.grid(row=row, column=col, padx=5, pady=5)

                # 显示位置信息
                pos_label = tk.Label(
                    self.result_inner_frame,
                    text=f"({i + 1},{j + 1})",
                    bg="#f0f0f0",
                    font=("SimHei", 8)
                )
                pos_label.grid(row=row + 1, column=col, pady=(0, 10))

                # 保存引用
                self.ui_elements.extend([img_label, pos_label])

            except Exception as e:
                err_label = tk.Label(
                    self.result_inner_frame,
                    text=f"显示错误",
                    bg="#f0f0f0",
                    fg="red",
                    font=("SimHei", 8)
                )
                err_label.grid(row=row, column=col, padx=5, pady=5)
                self.ui_elements.append(err_label)

        # 更新滚动区域
        self.result_inner_frame.update_idletasks()
        self.result_canvas.config(scrollregion=self.result_canvas.bbox("all"))

    def _clear_crop_results(self):
        """清除裁剪结果显示"""
        for widget in self.result_inner_frame.winfo_children():
            widget.destroy()
        self.crop_images = []
        if hasattr(self, 'ui_elements'):
            del self.ui_elements
        self.result_canvas.delete(self.result_placeholder)
        self.result_placeholder = self.result_canvas.create_text(
            200, 150, text="裁剪后图片将显示在这里", font=("SimHei", 12)
        )

    def _save_all_crops(self):
        """保存所有裁剪后的图片"""
        if not self.crop_images:
            messagebox.showinfo("提示", "没有裁剪后的图片可保存", parent=self.root)
            return

        # 选择保存目录
        save_dir = filedialog.askdirectory(title="选择保存目录")
        if not save_dir:
            return

        # 获取基础文件名
        base_name = "cropped_images"
        if self.original_file_path:
            base_name = os.path.splitext(os.path.basename(self.original_file_path))[0]

        # 创建保存目录
        save_path = os.path.join(save_dir, base_name)
        os.makedirs(save_path, exist_ok=True)

        # 保存所有图片
        try:
            for item in self.crop_images:
                i, j = item['position']
                filename = f"{base_name}_crop_{i + 1}_{j + 1}.png"
                item['image'].save(os.path.join(save_path, filename))

            messagebox.showinfo("成功", f"所有 {len(self.crop_images)} 张图片已保存至:\n{save_path}", parent=self.root)
            self.status_var.set(f"已保存所有图片至 {base_name} 目录")

        except Exception as e:
            messagebox.showerror("错误", f"保存失败: {str(e)}", parent=self.root)
            self.status_var.set("保存失败")

    def _resize_for_preview(self, img, max_width, max_height):
        """调整图片大小用于预览"""
        width, height = img.size
        scale = min(max_width / width, max_height / height)
        new_width = int(width * scale)
        new_height = int(height * scale)

        # 兼容不同Pillow版本
        if hasattr(Image, 'LANCZOS'):
            return img.resize((new_width, new_height), Image.LANCZOS)
        else:
            return img.resize((new_width, new_height), Image.ANTIALIAS)
    # ------------------------------ 模型评估功能实现 ------------------------------
    def _create_model_eval_content(self):
        """创建模型评估的左侧内容"""
        for widget in self.content_panel.winfo_children():
            widget.destroy()

        # 模型评估输入区域（带标题）
        eval_input_frame = tk.LabelFrame(
            self.content_panel,
            text="评估数据设置",
            bg=COLORS["bg_panel"],
            bd=2,
            relief=tk.SOLID,
            highlightbackground=COLORS["border"]
        )
        eval_input_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Time1 数据集位置区域
        time1_dataset_frame = tk.Frame(eval_input_frame, width=410, height=200, bg=COLORS["bg_panel"])
        time1_dataset_frame.pack_propagate(False)
        time1_dataset_frame.pack(side=tk.TOP, pady=15, fill=tk.BOTH, expand=True)

        tk.Label(
            time1_dataset_frame,
            text="Time1 数据集位置：",
            font=("SimHei", 13),
            bg=COLORS["bg_panel"]
        ).pack(anchor=tk.W, padx=10, pady=5)
        self.time1_eval_entry = tk.Entry(time1_dataset_frame, width=40, font=("SimHei", 10))
        self.time1_eval_entry.pack(fill=tk.X, padx=10, pady=5, side=tk.LEFT, expand=True)

        browse_btn1 = tk.Button(
            time1_dataset_frame,
            text="浏览",
            command=self._browse_time1_eval_dataset,
            width=8,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"]
        )
        browse_btn1.pack(side=tk.RIGHT, padx=10, pady=5)
        browse_btn1.bind("<Enter>", lambda e: browse_btn1.config(bg=COLORS["btn_hover"]))
        browse_btn1.bind("<Leave>", lambda e: browse_btn1.config(bg=COLORS["btn_normal"]))

        # Time2 数据集位置区域
        time2_dataset_frame = tk.Frame(eval_input_frame, width=410, height=200, bg=COLORS["bg_panel"])
        time2_dataset_frame.pack_propagate(False)
        time2_dataset_frame.pack(side=tk.TOP, pady=15, fill=tk.BOTH, expand=True)

        tk.Label(
            time2_dataset_frame,
            text="Time2 数据集位置：",
            font=("SimHei", 13),
            bg=COLORS["bg_panel"]
        ).pack(anchor=tk.W, padx=10, pady=5)
        self.time2_eval_entry = tk.Entry(time2_dataset_frame, width=40, font=("SimHei", 10))
        self.time2_eval_entry.pack(fill=tk.X, padx=10, pady=5, side=tk.LEFT, expand=True)

        browse_btn2 = tk.Button(
            time2_dataset_frame,
            text="浏览",
            command=self._browse_time2_eval_dataset,
            width=8,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"]
        )
        browse_btn2.pack(side=tk.RIGHT, padx=10, pady=5)
        browse_btn2.bind("<Enter>", lambda e: browse_btn2.config(bg=COLORS["btn_hover"]))
        browse_btn2.bind("<Leave>", lambda e: browse_btn2.config(bg=COLORS["btn_normal"]))

        # Label 文件位置区域
        label_dataset_frame = tk.Frame(eval_input_frame, width=410, height=200, bg=COLORS["bg_panel"])
        label_dataset_frame.pack_propagate(False)
        label_dataset_frame.pack(side=tk.TOP, pady=15, fill=tk.BOTH, expand=True)

        tk.Label(
            label_dataset_frame,
            text="Label 文件位置：",
            font=("SimHei", 13),
            bg=COLORS["bg_panel"]
        ).pack(anchor=tk.W, padx=10, pady=5)
        self.label_eval_entry = tk.Entry(label_dataset_frame, width=40, font=("SimHei", 10))
        self.label_eval_entry.pack(fill=tk.X, padx=10, pady=5, side=tk.LEFT, expand=True)

        browse_btn3 = tk.Button(
            label_dataset_frame,
            text="浏览",
            command=self._browse_label_eval_dataset,
            width=8,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"]
        )
        browse_btn3.pack(side=tk.RIGHT, padx=10, pady=5)
        browse_btn3.bind("<Enter>", lambda e: browse_btn3.config(bg=COLORS["btn_hover"]))
        browse_btn3.bind("<Leave>", lambda e: browse_btn3.config(bg=COLORS["btn_normal"]))

    def _create_model_eval_result(self):
        """创建模型评估的右侧结果区域"""
        for widget in self.right_panel.winfo_children():
            widget.destroy()

        result_frame = tk.LabelFrame(
            self.right_panel,
            text="模型评估结果",
            width=560,
            height=680,
            bg=COLORS["bg_panel"],
            bd=2,
            relief=tk.SOLID,
            highlightbackground=COLORS["border"]
        )
        result_frame.pack_propagate(False)
        result_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 顶部状态区域
        stats_frame = tk.Frame(result_frame, height=50, bg=COLORS["bg_panel"])
        stats_frame.pack(fill=tk.X, padx=10, pady=5)
        self.eval_status_label = tk.Label(
            stats_frame,
            text="请点击'开始评估'按钮",
            font=("SimHei", 10),
            bg=COLORS["bg_panel"]
        )
        self.eval_status_label.pack(side=tk.LEFT, padx=10)

        # 中间评估指标显示区域
        metric_frame = tk.Frame(result_frame, bg=COLORS["bg_panel"])
        metric_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=50)

        # 指标标题
        tk.Label(
            metric_frame,
            text="模型性能指标",
            font=("SimHei", 16, "bold"),
            bg=COLORS["bg_panel"]
        ).pack(anchor=tk.W, pady=20)

        # 指标值显示（大字体突出显示）
        self.recall_label = tk.Label(metric_frame, text="召回率: --", font=("SimHei", 14), bg=COLORS["bg_panel"])
        self.recall_label.pack(anchor=tk.W, pady=15)

        self.precision_label = tk.Label(metric_frame, text="精确率: --", font=("SimHei", 14), bg=COLORS["bg_panel"])
        self.precision_label.pack(anchor=tk.W, pady=15)

        self.f1_label = tk.Label(metric_frame, text="F1分数: --", font=("SimHei", 14), bg=COLORS["bg_panel"])
        self.f1_label.pack(anchor=tk.W, pady=15)

        self.iou_label = tk.Label(metric_frame, text="IoU: --", font=("SimHei", 14), bg=COLORS["bg_panel"])
        self.iou_label.pack(anchor=tk.W, pady=15)

    def _create_model_eval_buttons(self):
        """创建模型评估的底部按钮"""
        for widget in self.btn_frame.winfo_children():
            widget.destroy()

        center_frame = tk.Frame(self.btn_frame, bg=COLORS["bg_main"])
        center_frame.pack(expand=True)

        self.eval_btn = tk.Button(
            center_frame,
            text="开始评估",
            command=self._start_model_eval,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"],
            relief=tk.RAISED,
            padx=10
        )
        self.eval_btn.pack(side=tk.LEFT, padx=10)
        self.eval_btn.bind("<Enter>", lambda e: self.eval_btn.config(bg=COLORS["btn_hover"]))
        self.eval_btn.bind("<Leave>", lambda e: self.eval_btn.config(bg=COLORS["btn_normal"]))

    def _browse_time1_eval_dataset(self):
        """浏览选择模型评估用的Time1数据集目录"""
        dir_path = filedialog.askdirectory(title="选择Time1数据集所在目录")
        if dir_path:
            self.time1_eval_entry.delete(0, tk.END)
            self.time1_eval_entry.insert(0, dir_path)

    def _browse_time2_eval_dataset(self):
        """浏览选择模型评估用的Time2数据集目录"""
        dir_path = filedialog.askdirectory(title="选择Time2数据集所在目录")
        if dir_path:
            self.time2_eval_entry.delete(0, tk.END)
            self.time2_eval_entry.insert(0, dir_path)

    def _browse_label_eval_dataset(self):
        """浏览选择模型评估用的Label文件目录"""
        dir_path = filedialog.askdirectory(title="选择Label文件所在目录")
        if dir_path:
            self.label_eval_entry.delete(0, tk.END)
            self.label_eval_entry.insert(0, dir_path)

    def _start_model_eval(self):
        """模型评估逻辑"""
        time1_path = self.time1_eval_entry.get()
        time2_path = self.time2_eval_entry.get()
        label_path = self.label_eval_entry.get()

        if not time1_path or not time2_path or not label_path:
            messagebox.showwarning("输入错误", "请填写所有路径信息", parent=self.root)
            return
        if not os.path.isdir(time1_path) or not os.path.isdir(time2_path) or not os.path.isdir(label_path):
            messagebox.showwarning("路径错误", "数据集路径不存在", parent=self.root)
            return

        # 检查模型是否加载成功
        if self.model is None:
            self.model = self._safe_load_model()
            if self.model is None:
                return

        # 更新状态
        self.eval_status_label.config(text="评估中...")
        self.eval_btn.config(state=tk.DISABLED)

        # 重置指标显示
        self.recall_label.config(text="召回率: 计算中...")
        self.precision_label.config(text="精确率: 计算中...")
        self.f1_label.config(text="F1分数: 计算中...")
        self.iou_label.config(text="IoU: 计算中...")

        # 启动评估（使用主线程调度避免线程问题）
        self.root.after(10, lambda: self._perform_model_eval(time1_path, time2_path, label_path))

    def _perform_model_eval(self, time1_path, time2_path, label_path):
        """执行模型评估（在主线程执行）"""
        try:
            args = Args()
            # 创建测试数据集
            test_set = TestDatasetFromFolder(
                args=args,
                Time1_dir=time1_path,
                Time2_dir=time2_path,
                Label_dir=label_path
            )

            test_loader = DataLoader(
                dataset=test_set,
                num_workers=4,
                batch_size=1,
                shuffle=False
            )

            # 初始化评估指标
            inter = 0
            unin = 0
            tp = 0
            fp = 0
            fn = 0

            # 模型评估
            self.model.eval()
            with torch.no_grad():
                for image1, image2, label, image_name in tqdm(test_loader, desc="模型评估中"):
                    # 数据移至设备
                    image1 = image1.to(self.device, dtype=torch.float)
                    image2 = image2.to(self.device, dtype=torch.float)
                    label = label.to(self.device, dtype=torch.float)

                    # 模型推理
                    output = self.model(image1, image2)
                    label = torch.argmax(label, 1).unsqueeze(1)
                    output_tensor = output[0] if isinstance(output, (tuple, list)) else output
                    output = torch.argmax(output_tensor, 1).unsqueeze(1)

                    # 计算指标
                    for i in range(label.size()[0]):
                        gt_value = label[i]
                        prob = output[i]

                        # 二值化处理
                        gt_value = (gt_value > 0).float()
                        prob = (prob > 0).float()

                        # 转为numpy数组
                        prob = prob.cpu().detach().numpy()
                        gt_value = gt_value.cpu().detach().numpy()
                        gt_value = np.squeeze(gt_value)
                        result = np.squeeze(prob)

                        # 计算IoU
                        intr, unn = calMetric_iou(gt_value, result)
                        inter += intr
                        unin += unn

                        # 计算混淆矩阵
                        tp1, fp1, fn1 = compute_confusion_matrix_np(gt_value, result)
                        tp += tp1
                        fp += fp1
                        fn += fn1

                    # 每处理一批数据更新一次UI，保持界面响应
                    self.root.update_idletasks()

            # 计算最终指标（使用原始代码的计算逻辑）
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            iou = tp / (fp + fn + tp) if (fp + fn + tp) > 0 else 0

            # 保存评估结果
            self.eval_result = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "iou": iou
            }

            # 更新UI显示
            self._update_eval_results()

        except Exception as e:
            messagebox.showerror("评估错误", f"评估失败: {str(e)}", parent=self.root)
            self.eval_status_label.config(text="评估失败")
            self.eval_btn.config(state=tk.NORMAL)

    def _update_eval_results(self):
        """更新模型评估结果显示"""
        # 更新状态
        self.eval_status_label.config(text="评估完成")
        self.eval_btn.config(state=tk.NORMAL)

        # 更新指标值（保留4位小数）
        self.precision_label.config(text=f"精确率: {self.eval_result['precision']:.4f}")
        self.recall_label.config(text=f"召回率: {self.eval_result['recall']:.4f}")
        self.f1_label.config(text=f"F1分数: {self.eval_result['f1']:.4f}")
        self.iou_label.config(text=f"IoU: {self.eval_result['iou']:.4f}")

    # ------------------------------ 单图检测功能实现 ------------------------------

    def _create_single_detection_content(self):
        """创建单图检测的左侧内容（Time1和Time2）"""
        for widget in self.content_panel.winfo_children():
            widget.destroy()

        # 确保内容面板可以扩展
        self.content_panel.pack_propagate(False)

        # 单图检测输入区域（带标题）
        detection_input_frame = tk.LabelFrame(
            self.content_panel,
            text="检测图像设置",
            bg=COLORS["bg_panel"],
            bd=2,
            relief=tk.SOLID,
            highlightbackground=COLORS["border"]
        )
        detection_input_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        detection_input_frame.pack_propagate(False)
        # 设置最小高度确保能容纳两个区域
        detection_input_frame.configure(height=650)

        # Time1区域 - 增加权重确保分配足够空间
        time1_container = tk.Frame(detection_input_frame, bg=COLORS["bg_panel"])
        time1_container.pack(side=tk.TOP, pady=5, fill=tk.BOTH, expand=True, ipady=5)
        # 设置权重，让两个区域平均分配空间
        time1_container.grid_rowconfigure(0, weight=1)

        self.time1_frame = tk.LabelFrame(
            time1_container,
            text="Time1 图像",
            bg=COLORS["bg_main"],
            bd=1,
            relief=tk.SOLID
        )
        self.time1_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.time1_frame.configure(height=250)  # 明确设置高度
        self.time1_frame.pack_propagate(False)

        self.time1_canvas = tk.Canvas(self.time1_frame, bg='white', bd=1, relief=tk.SUNKEN)
        self.time1_canvas.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        self.time1_text = self.time1_canvas.create_text(
            200, 125, text="请选择 Time1 图像", font=("SimHei", 12)
        )

        self.time1_btn = tk.Button(
            time1_container,
            text="选择 Time1 图像",
            command=self._load_time1_image,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"]
        )
        self.time1_btn.pack(pady=10, fill=tk.X, padx=80)  # 调整边距使按钮居中
        self.time1_btn.bind("<Enter>", lambda e: self.time1_btn.config(bg=COLORS["btn_hover"]))
        self.time1_btn.bind("<Leave>", lambda e: self.time1_btn.config(bg=COLORS["btn_normal"]))

        # Time2区域 - 增加权重确保分配足够空间
        time2_container = tk.Frame(detection_input_frame, bg=COLORS["bg_panel"])
        time2_container.pack(side=tk.TOP, pady=5, fill=tk.BOTH, expand=True, ipady=5)
        time2_container.grid_rowconfigure(0, weight=1)

        self.time2_frame = tk.LabelFrame(
            time2_container,
            text="Time2 图像",
            bg=COLORS["bg_main"],
            bd=1,
            relief=tk.SOLID
        )
        self.time2_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.time2_frame.configure(height=250)  # 明确设置高度
        self.time2_frame.pack_propagate(False)

        self.time2_canvas = tk.Canvas(self.time2_frame, bg='white', bd=1, relief=tk.SUNKEN)
        self.time2_canvas.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        self.time2_text = self.time2_canvas.create_text(
            200, 125, text="请选择 Time2 图像", font=("SimHei", 12)
        )

        self.time2_btn = tk.Button(
            time2_container,
            text="选择 Time2 图像",
            command=self._load_time2_image,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"]
        )
        self.time2_btn.pack(pady=10, fill=tk.X, padx=80)  # 调整边距使按钮居中
        self.time2_btn.bind("<Enter>", lambda e: self.time2_btn.config(bg=COLORS["btn_hover"]))
        self.time2_btn.bind("<Leave>", lambda e: self.time2_btn.config(bg=COLORS["btn_normal"]))

    def _create_single_detection_result(self):
        """创建单图检测的右侧结果区域"""
        for widget in self.right_panel.winfo_children():
            widget.destroy()

        self.result_frame = tk.LabelFrame(
            self.right_panel,
            text="变化检测结果",
            width=560,
            height=680,
            bg=COLORS["bg_panel"],
            bd=2,
            relief=tk.SOLID,
            highlightbackground=COLORS["border"]
        )
        self.result_frame.pack_propagate(False)
        self.result_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.result_canvas = tk.Canvas(self.result_frame, bg='white', bd=1, relief=tk.SUNKEN)
        self.result_canvas.pack(fill=tk.BOTH, expand=True)
        self.result_text = self.result_canvas.create_text(
            280, 340, text="检测结果将显示在这里", font=("SimHei", 14)
        )

    def _create_single_detection_buttons(self):
        """创建单图检测的底部按钮"""
        for widget in self.btn_frame.winfo_children():
            widget.destroy()

        center_frame = tk.Frame(self.btn_frame, bg=COLORS["bg_main"])
        center_frame.pack(expand=True)

        self.detect_btn = tk.Button(
            center_frame,
            text="进行变化检测",
            command=self._start_detection,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"],
            relief=tk.RAISED,
            padx=10
        )
        self.detect_btn.pack(side=tk.LEFT, padx=10)
        self.detect_btn.bind("<Enter>", lambda e: self.detect_btn.config(bg=COLORS["btn_hover"]))
        self.detect_btn.bind("<Leave>", lambda e: self.detect_btn.config(bg=COLORS["btn_normal"]))

        self.save_btn = tk.Button(
            center_frame,
            text="保存图片",
            command=self._save_result_image,
            state=tk.DISABLED,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"],
            relief=tk.RAISED,
            padx=10
        )
        self.save_btn.pack(side=tk.LEFT, padx=10)
        self.save_btn.bind("<Enter>", lambda e: self.save_btn.config(bg=COLORS["btn_hover"]) if self.save_btn[
                                                                                                    "state"] == tk.NORMAL else None)
        self.save_btn.bind("<Leave>", lambda e: self.save_btn.config(bg=COLORS["btn_normal"]) if self.save_btn[
                                                                                                     "state"] == tk.NORMAL else None)

    def _load_time1_image(self):
        """加载Time1图像"""
        file_types = [("图像文件", "*.png *.jpg *.jpeg *.tif")]
        file_path = filedialog.askopenfilename(title="选择Time1图像", filetypes=file_types)

        if file_path:
            try:
                with Image.open(file_path) as img:
                    img = img.convert('RGB')
                    self.time1_image_pil = img.copy()
                    self.time1_canvas.delete(self.time1_text)
                    display_img = self._resize_image_to_fit(img, self.time1_canvas)
                    self.time1_image_tk = ImageTk.PhotoImage(display_img)
                    self.time1_canvas.create_image(
                        self.time1_canvas.winfo_width() // 2,
                        self.time1_canvas.winfo_height() // 2,
                        image=self.time1_image_tk,
                        anchor=tk.CENTER
                    )
                    self.time1_canvas.image = self.time1_image_tk
            except Exception as e:
                messagebox.showerror("图像加载错误", f"无法加载Time1图像: {str(e)}", parent=self.root)

    def _load_time2_image(self):
        """加载Time2图像"""
        file_types = [("图像文件", "*.png *.jpg *.jpeg *.tif")]
        file_path = filedialog.askopenfilename(title="选择Time2图像", filetypes=file_types)

        if file_path:
            try:
                with Image.open(file_path) as img:
                    img = img.convert('RGB')
                    self.time2_image_pil = img.copy()
                    self.time2_canvas.delete(self.time2_text)
                    display_img = self._resize_image_to_fit(img, self.time2_canvas)
                    self.time2_image_tk = ImageTk.PhotoImage(display_img)
                    self.time2_canvas.create_image(
                        self.time2_canvas.winfo_width() // 2,
                        self.time2_canvas.winfo_height() // 2,
                        image=self.time2_image_tk,
                        anchor=tk.CENTER
                    )
                    self.time2_canvas.image = self.time2_image_tk
            except Exception as e:
                messagebox.showerror("图像加载错误", f"无法加载Time2图像: {str(e)}", parent=self.root)

    def _start_detection(self):
        """单图检测逻辑"""
        if self.time1_image_pil is None or self.time2_image_pil is None:
            messagebox.showwarning("输入错误", "请先选择两张时相图像", parent=self.root)
            return
        if self.model is None:
            messagebox.showerror("模型错误", "模型未正确加载", parent=self.root)
            return

        self.result_canvas.delete("all")
        self.result_loading = self.result_canvas.create_text(
            280, 340, text="检测中...", font=("SimHei", 14), fill='gray'
        )
        self.save_btn.config(state=tk.DISABLED)
        # 使用主线程调度避免线程问题
        self.root.after(10, lambda: self._perform_detection())

    def _perform_detection(self):
        """执行单图检测（在主线程执行）"""
        try:
            img1 = self.transform(self.time1_image_pil).unsqueeze(0).to(self.device)
            img2 = self.transform(self.time2_image_pil).unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self.model(img1, img2)
                if isinstance(output, (tuple, list)):
                    output = output[0]
                pred = torch.argmax(output, dim=1).unsqueeze(1)
                prob = (pred > 0).float().squeeze().cpu().numpy()

            result = (prob * 255).astype(np.uint8)
            self.result_image_pil = Image.fromarray(result)
            result_img = self._resize_image_to_fit(self.result_image_pil, self.result_canvas)

            # 直接更新UI，无需使用after
            self._update_result(result_img)
            self.save_btn.config(state=tk.NORMAL)

        except Exception as e:
            messagebox.showerror("检测错误", f"处理失败: {str(e)}", parent=self.root)
            self._show_detection_error()
            self.save_btn.config(state=tk.DISABLED)

    def _update_result(self, result_img):
        """更新检测结果显示"""
        self.result_canvas.delete("all")
        self.result_image_tk = ImageTk.PhotoImage(result_img)
        self.result_canvas.create_image(
            self.result_canvas.winfo_width() // 2,
            self.result_canvas.winfo_height() // 2,
            image=self.result_image_tk,
            anchor=tk.CENTER
        )
        self.result_canvas.image = self.result_image_tk

    def _show_detection_error(self):
        """显示检测错误信息"""
        self.result_canvas.delete("all")
        self.result_canvas.create_text(
            280, 340, text="检测失败，请重试", font=("SimHei", 14), fill='red'
        )

    def _save_result_image(self):
        """保存检测结果图片"""
        if self.result_image_pil is None:
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG图像", "*.png"), ("JPEG图像", "*.jpg"), ("所有文件", "*.*")]
        )

        if file_path:
            try:
                self.result_image_pil.save(file_path)
                messagebox.showinfo("成功", f"结果已保存至:\n{file_path}", parent=self.root)
            except Exception as e:
                messagebox.showerror("保存错误", f"无法保存图片: {str(e)}", parent=self.root)

    def _resize_image_to_fit(self, img, canvas):
        """调整图片大小以适应画布"""
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()

        # 如果画布还没有正确初始化，使用默认尺寸
        if canvas_width <= 1 or canvas_height <= 1:
            canvas_width = 400
            canvas_height = 280

        img_width, img_height = img.size
        scale = min(canvas_width / img_width, canvas_height / img_height)

        new_width = int(img_width * scale)
        new_height = int(img_height * scale)

        # 兼容不同Pillow版本
        if hasattr(Image, 'LANCZOS'):
            return img.resize((new_width, new_height), Image.LANCZOS)
        else:
            return img.resize((new_width, new_height), Image.ANTIALIAS)
    # ------------------------------ 批量检测功能实现 ------------------------------
    def _create_batch_detection_content(self):
        """创建批量检测的左侧内容：数据集路径输入框"""
        for widget in self.content_panel.winfo_children():
            widget.destroy()

        # 批量检测输入区域（带标题）
        batch_input_frame = tk.LabelFrame(
            self.content_panel,
            text="批量检测设置",
            bg=COLORS["bg_panel"],
            bd=2,
            relief=tk.SOLID,
            highlightbackground=COLORS["border"]
        )
        batch_input_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Time1 数据集位置区域
        time1_dataset_frame = tk.Frame(batch_input_frame, width=410, height=200, bg=COLORS["bg_panel"])
        time1_dataset_frame.pack_propagate(False)
        time1_dataset_frame.pack(side=tk.TOP, pady=15, fill=tk.BOTH, expand=True)

        tk.Label(
            time1_dataset_frame,
            text="Time1 数据集位置：",
            font=("SimHei", 13),
            bg=COLORS["bg_panel"]
        ).pack(anchor=tk.W, padx=10, pady=5)
        self.time1_dataset_entry = tk.Entry(time1_dataset_frame, width=40, font=("SimHei", 10))
        self.time1_dataset_entry.pack(fill=tk.X, padx=10, pady=5, side=tk.LEFT, expand=True)

        browse_btn1 = tk.Button(
            time1_dataset_frame,
            text="浏览",
            command=self._browse_time1_dataset,
            width=8,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"]
        )
        browse_btn1.pack(side=tk.RIGHT, padx=10, pady=5)
        browse_btn1.bind("<Enter>", lambda e: browse_btn1.config(bg=COLORS["btn_hover"]))
        browse_btn1.bind("<Leave>", lambda e: browse_btn1.config(bg=COLORS["btn_normal"]))

        # Time2 数据集位置区域
        time2_dataset_frame = tk.Frame(batch_input_frame, width=410, height=200, bg=COLORS["bg_panel"])
        time2_dataset_frame.pack_propagate(False)
        time2_dataset_frame.pack(side=tk.TOP, pady=15, fill=tk.BOTH, expand=True)

        tk.Label(
            time2_dataset_frame,
            text="Time2 数据集位置：",
            font=("SimHei", 13),
            bg=COLORS["bg_panel"]
        ).pack(anchor=tk.W, padx=10, pady=5)
        self.time2_dataset_entry = tk.Entry(time2_dataset_frame, width=40, font=("SimHei", 10))
        self.time2_dataset_entry.pack(fill=tk.X, padx=10, pady=5, side=tk.LEFT, expand=True)

        browse_btn2 = tk.Button(
            time2_dataset_frame,
            text="浏览",
            command=self._browse_time2_dataset,
            width=8,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"]
        )
        browse_btn2.pack(side=tk.RIGHT, padx=10, pady=5)
        browse_btn2.bind("<Enter>", lambda e: browse_btn2.config(bg=COLORS["btn_hover"]))
        browse_btn2.bind("<Leave>", lambda e: browse_btn2.config(bg=COLORS["btn_normal"]))

        # 结果保存位置区域
        result_save_frame = tk.Frame(batch_input_frame, width=410, height=200, bg=COLORS["bg_panel"])
        result_save_frame.pack_propagate(False)
        result_save_frame.pack(side=tk.TOP, pady=15, fill=tk.BOTH, expand=True)

        tk.Label(
            result_save_frame,
            text="批量检测结果保存位置：",
            font=("SimHei", 13),
            bg=COLORS["bg_panel"]
        ).pack(anchor=tk.W, padx=10, pady=5)
        self.result_save_entry = tk.Entry(result_save_frame, width=40, font=("SimHei", 10))
        self.result_save_entry.pack(fill=tk.X, padx=10, pady=5, side=tk.LEFT, expand=True)

        browse_btn3 = tk.Button(
            result_save_frame,
            text="浏览",
            command=self._browse_result_save,
            width=8,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"]
        )
        browse_btn3.pack(side=tk.RIGHT, padx=10, pady=5)
        browse_btn3.bind("<Enter>", lambda e: browse_btn3.config(bg=COLORS["btn_hover"]))
        browse_btn3.bind("<Leave>", lambda e: browse_btn3.config(bg=COLORS["btn_normal"]))

    def _create_batch_detection_result(self):
        """创建批量检测的右侧结果区域（列表+预览）"""
        for widget in self.right_panel.winfo_children():
            widget.destroy()

        result_frame = tk.LabelFrame(
            self.right_panel,
            text="批量检测结果",
            width=560,
            height=680,
            bg=COLORS["bg_panel"],
            bd=2,
            relief=tk.SOLID,
            highlightbackground=COLORS["border"]
        )
        result_frame.pack_propagate(False)
        result_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 顶部统计信息
        stats_frame = tk.Frame(result_frame, height=50, bg=COLORS["bg_panel"])
        stats_frame.pack(fill=tk.X, padx=10, pady=5)
        self.total_count_label = tk.Label(
            stats_frame,
            text="总处理图像: 0张",
            font=("SimHei", 10),
            bg=COLORS["bg_panel"]
        )
        self.total_count_label.pack(side=tk.LEFT, padx=10)
        self.change_count_label = tk.Label(
            stats_frame,
            text="存在变化: 0张",
            font=("SimHei", 10),
            bg=COLORS["bg_panel"]
        )
        self.change_count_label.pack(side=tk.LEFT, padx=10)

        # 中间分割为列表和预览区
        middle_frame = tk.Frame(result_frame, bg=COLORS["bg_panel"])
        middle_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # 左侧结果列表
        list_frame = tk.Frame(middle_frame, width=180, bg=COLORS["bg_panel"])
        list_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(
            list_frame,
            text="检测结果列表",
            font=("SimHei", 10),
            bg=COLORS["bg_panel"]
        ).pack(anchor=tk.W, pady=5)

        # 添加滚动条
        scrollbar = tk.Scrollbar(list_frame, bg=COLORS["bg_panel"])
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # 结果列表
        self.results_listbox = tk.Listbox(
            list_frame,
            yscrollcommand=scrollbar.set,
            selectmode=tk.SINGLE,
            font=("SimHei", 10),
            bg="white",
            selectbackground=COLORS["bg_selected"]
        )
        self.results_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.results_listbox.bind('<<ListboxSelect>>', self._on_batch_result_select)
        scrollbar.config(command=self.results_listbox.yview)

        # 右侧预览区（三图对比）
        preview_frame = tk.Frame(middle_frame, width=360, bg=COLORS["bg_panel"])
        preview_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        tk.Label(
            preview_frame,
            text="结果预览",
            font=("SimHei", 10),
            bg=COLORS["bg_panel"]
        ).pack(anchor=tk.W, pady=5)

        # 创建加载状态画布（用于批量检测过程中显示进度）
        self.batch_loading_canvas = tk.Canvas(preview_frame, bg='white', height=546, bd=1, relief=tk.SUNKEN)
        self.batch_loading_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=2)
        self.batch_loading_canvas.create_text(
            180, 270, text="请点击'进行检测'开始批量处理", font=("SimHei", 14)
        )

        # 三图对比区域（初始隐藏，检测完成后显示）
        self.preview_canvases_frame = tk.Frame(preview_frame, bg=COLORS["bg_panel"])
        # 三图对比区域（Time1, Time2, 变化结果）
        self.time1_preview_canvas = tk.Canvas(self.preview_canvases_frame, bg='white', height=180, bd=1,
                                              relief=tk.SUNKEN)
        self.time1_preview_canvas.pack(fill=tk.X, padx=5, pady=2)
        self.time1_preview_text = self.time1_preview_canvas.create_text(
            180, 90, text="Time1 图像", font=("SimHei", 10)
        )

        self.time2_preview_canvas = tk.Canvas(self.preview_canvases_frame, bg='white', height=180, bd=1,
                                              relief=tk.SUNKEN)
        self.time2_preview_canvas.pack(fill=tk.X, padx=5, pady=2)
        self.time2_preview_text = self.time2_preview_canvas.create_text(
            180, 90, text="Time2 图像", font=("SimHei", 10)
        )

        self.change_preview_canvas = tk.Canvas(self.preview_canvases_frame, bg='white', height=180, bd=1,
                                               relief=tk.SUNKEN)
        self.change_preview_canvas.pack(fill=tk.X, padx=5, pady=2)
        self.change_preview_text = self.change_preview_canvas.create_text(
            180, 90, text="变化结果", font=("SimHei", 10)
        )

    def _create_batch_detection_buttons(self):
        """创建批量检测的底部按钮"""
        for widget in self.btn_frame.winfo_children():
            widget.destroy()

        center_frame = tk.Frame(self.btn_frame, bg=COLORS["bg_main"])
        center_frame.pack(expand=True)

        self.batch_detect_btn = tk.Button(
            center_frame,
            text="进行检测",
            command=self._start_batch_detection,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"],
            relief=tk.RAISED,
            padx=10
        )
        self.batch_detect_btn.pack(side=tk.LEFT, padx=10)
        self.batch_detect_btn.bind("<Enter>", lambda e: self.batch_detect_btn.config(bg=COLORS["btn_hover"]))
        self.batch_detect_btn.bind("<Leave>", lambda e: self.batch_detect_btn.config(bg=COLORS["btn_normal"]))

        # 添加批量导出按钮
        self.batch_save_btn = tk.Button(
            center_frame,
            text="导出所有结果",
            command=self._export_batch_results,
            state=tk.DISABLED,
            font=("SimHei", 10),
            bg=COLORS["btn_normal"],
            relief=tk.RAISED,
            padx=10
        )
        self.batch_save_btn.pack(side=tk.LEFT, padx=10)
        self.batch_save_btn.bind("<Enter>",
                                 lambda e: self.batch_save_btn.config(bg=COLORS["btn_hover"]) if self.batch_save_btn[
                                                                                                     "state"] == tk.NORMAL else None)
        self.batch_save_btn.bind("<Leave>",
                                 lambda e: self.batch_save_btn.config(bg=COLORS["btn_normal"]) if self.batch_save_btn[
                                                                                                      "state"] == tk.NORMAL else None)

    def _browse_time1_dataset(self):
        """浏览选择Time1数据集目录"""
        dir_path = filedialog.askdirectory(title="选择Time1数据集所在目录")
        if dir_path:
            self.time1_dataset_entry.delete(0, tk.END)
            self.time1_dataset_entry.insert(0, dir_path)

    def _browse_time2_dataset(self):
        """浏览选择Time2数据集目录"""
        dir_path = filedialog.askdirectory(title="选择Time2数据集所在目录")
        if dir_path:
            self.time2_dataset_entry.delete(0, tk.END)
            self.time2_dataset_entry.insert(0, dir_path)

    def _browse_result_save(self):
        """浏览选择结果保存目录"""
        dir_path = filedialog.askdirectory(title="选择批量检测结果保存目录")
        if dir_path:
            self.result_save_entry.delete(0, tk.END)
            self.result_save_entry.insert(0, dir_path)

    def _start_batch_detection(self):
        """批量检测逻辑 - 修复线程问题，使用主线程分步处理"""
        time1_path = self.time1_dataset_entry.get()
        time2_path = self.time2_dataset_entry.get()
        save_path = self.result_save_entry.get()

        if not time1_path or not time2_path or not save_path:
            messagebox.showwarning("输入错误", "请填写所有路径信息", parent=self.root)
            return
        if not os.path.isdir(time1_path) or not os.path.isdir(time2_path):
            messagebox.showwarning("路径错误", "数据集路径不存在", parent=self.root)
            return

        # 确保保存目录存在
        os.makedirs(save_path, exist_ok=True)

        # 清空之前的结果
        self.batch_results = []
        self.results_listbox.delete(0, tk.END)

        # 显示加载状态画布，隐藏预览画布
        self.preview_canvases_frame.pack_forget()
        self.batch_loading_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=2)

        # 在画布上显示加载状态
        self.batch_loading_canvas.delete("all")
        self.batch_loading_canvas.create_text(
            180, 270, text="正在准备批量检测...", font=("SimHei", 14)
        )

        # 检查模型是否加载成功
        if self.model is None:
            self.model = self._safe_load_model()
            if self.model is None:
                self.batch_loading_canvas.delete("all")
                self.batch_loading_canvas.create_text(
                    180, 270, text="模型加载失败，请检查模型文件", font=("SimHei", 14), fill="red"
                )
                return

        # 禁用按钮
        self.batch_detect_btn.config(state=tk.DISABLED)
        self.batch_save_btn.config(state=tk.DISABLED)

        # 初始化批量检测状态，使用主线程分步处理
        self._batch_state = {
            'time1_path': time1_path,
            'time2_path': time2_path,
            'save_path': save_path,
            'index': 0,
            'total': 0,
            'change_count': 0,
            'time1_files': [],
            'time2_files': []
        }

        # 开始准备文件列表（主线程中执行）
        self.root.after(10, self._prepare_batch_files)

    def _prepare_batch_files(self):
        """准备文件列表（主线程执行，避免线程安全问题）"""
        try:
            args = Args()
            time1_files = []
            for ext in args.suffix:
                time1_files.extend(glob.glob(os.path.join(self._batch_state['time1_path'], f'*{ext}')))

            time2_files = []
            for ext in args.suffix:
                time2_files.extend(glob.glob(os.path.join(self._batch_state['time2_path'], f'*{ext}')))

            if len(time1_files) != len(time2_files):
                messagebox.showerror(
                    "错误", f"Time1和Time2文件数量不一致: {len(time1_files)} vs {len(time2_files)}",
                    parent=self.root
                )
                self._reset_batch_ui()
                return

            if len(time1_files) == 0:
                messagebox.showinfo("提示", "未找到图像文件", parent=self.root)
                self._reset_batch_ui()
                return

            time1_files.sort()
            time2_files.sort()

            self._batch_state['time1_files'] = time1_files
            self._batch_state['time2_files'] = time2_files
            self._batch_state['total'] = len(time1_files)
            self.total_count_label.config(text=f"总处理图像: {len(time1_files)}张")

            # 开始处理第一个文件
            self.root.after(10, self._process_next_file)

        except Exception as e:
            messagebox.showerror("准备错误", f"文件准备失败: {str(e)}", parent=self.root)
            self._reset_batch_ui()

    def _process_next_file(self):
        """分步处理文件（主线程执行，避免线程安全问题）"""
        state = self._batch_state
        i = state['index']

        if i >= state['total']:
            # 所有文件处理完成
            self._batch_detection_complete(state['total'], state['change_count'], state['save_path'])
            return

        # 更新进度
        progress = f"处理中: {i + 1}/{state['total']}"
        self.batch_loading_canvas.delete("all")
        self.batch_loading_canvas.create_text(180, 270, text=progress, font=("SimHei", 14))

        try:
            file1 = state['time1_files'][i]
            file2 = state['time2_files'][i]

            with Image.open(file1) as img1, Image.open(file2) as img2:
                img1 = img1.convert('RGB')
                img2 = img2.convert('RGB')

                # 预处理
                input1 = self.transform(img1).unsqueeze(0).to(self.device)
                input2 = self.transform(img2).unsqueeze(0).to(self.device)

                # 模型推理
                self.model.eval()
                with torch.no_grad():
                    output = self.model(input1, input2)
                    if isinstance(output, (tuple, list)):
                        output = output[0]
                    pred = torch.argmax(output, dim=1).unsqueeze(1)
                    prob = (pred > 0).float().squeeze().cpu().numpy()

                # 处理结果
                result = (prob * 255).astype(np.uint8)
                result_img = Image.fromarray(result)

                # 保存结果图片
                filename = os.path.basename(file1)
                name, ext = os.path.splitext(filename)
                result_path = os.path.join(state['save_path'], f"{name}_change{ext}")
                result_img.save(result_path)

                # 检查是否有变化
                has_change = np.sum(prob) > 0
                if has_change:
                    state['change_count'] += 1

                # 保存结果信息
                self.batch_results.append({
                    'filename': name,
                    'time1_path': file1,
                    'time2_path': file2,
                    'result_path': result_path,
                    'has_change': has_change,
                    'time1_img': img1.copy(),
                    'time2_img': img2.copy(),
                    'result_img': result_img.copy()
                })

                # 更新UI列表
                display_text = f"{name} {'[有变化]' if has_change else ''}"
                self.results_listbox.insert(tk.END, display_text)

        except Exception as e:
            error_msg = f"处理 {os.path.basename(file1)} 时出错: {str(e)}"
            self.results_listbox.insert(tk.END, error_msg)

        # 处理下一个文件
        state['index'] += 1
        self.root.after(10, self._process_next_file)

    def _batch_detection_complete(self, total_files, change_count, save_path):
        """批量检测完成后更新UI"""
        # 隐藏加载画布，显示预览区域
        self.batch_loading_canvas.pack_forget()
        self.preview_canvases_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=2)

        # 更新统计信息
        self.total_count_label.config(text=f"总处理图像: {total_files}张")
        self.change_count_label.config(text=f"存在变化: {change_count}张")

        # 启用按钮
        self.batch_detect_btn.config(state=tk.NORMAL)
        self.batch_save_btn.config(state=tk.NORMAL)

        # 如果有结果，默认选中第一个
        if self.batch_results:
            self.results_listbox.selection_set(0)
            self.results_listbox.see(0)
            self._on_batch_result_select(None)

        # 显示完成信息
        messagebox.showinfo(
            "完成",
            f"批量检测已完成!\n共处理 {total_files} 张图像，其中 {change_count} 张存在变化\n结果已保存至: {save_path}",
            parent=self.root
        )

    def _on_batch_result_select(self, event):
        """处理批量检测结果列表的选择事件"""
        selection = self.results_listbox.curselection()
        if not selection:
            return

        index = selection[0]
        if index >= len(self.batch_results):
            return

        result = self.batch_results[index]

        # 显示Time1图像
        self.time1_preview_canvas.delete("all")
        img1 = self._resize_image_to_fit(result['time1_img'], self.time1_preview_canvas)
        img1_tk = ImageTk.PhotoImage(img1)
        self.time1_preview_canvas.create_image(
            self.time1_preview_canvas.winfo_width() // 2,
            self.time1_preview_canvas.winfo_height() // 2,
            image=img1_tk,
            anchor=tk.CENTER
        )
        self.time1_preview_canvas.image = img1_tk  # 保存引用

        # 显示Time2图像
        self.time2_preview_canvas.delete("all")
        img2 = self._resize_image_to_fit(result['time2_img'], self.time2_preview_canvas)
        img2_tk = ImageTk.PhotoImage(img2)
        self.time2_preview_canvas.create_image(
            self.time2_preview_canvas.winfo_width() // 2,
            self.time2_preview_canvas.winfo_height() // 2,
            image=img2_tk,
            anchor=tk.CENTER
        )
        self.time2_preview_canvas.image = img2_tk  # 保存引用

        # 显示变化结果
        self.change_preview_canvas.delete("all")
        result_img = self._resize_image_to_fit(result['result_img'], self.change_preview_canvas)
        result_img_tk = ImageTk.PhotoImage(result_img)
        self.change_preview_canvas.create_image(
            self.change_preview_canvas.winfo_width() // 2,
            self.change_preview_canvas.winfo_height() // 2,
            image=result_img_tk,
            anchor=tk.CENTER
        )
        self.change_preview_canvas.image = result_img_tk  # 保存引用

        self.current_batch_index = index

    def _export_batch_results(self):
        # """导出所有批量检测结果为CSV文件，同时保留原确认功能"""
        # if not self.batch_results:
        #     messagebox.showinfo("提示", "没有检测结果可导出", parent=self.root)
        #     return
        #
        # # 保留原功能：显示已保存路径的确认信息
        # auto_save_path = self.result_save_entry.get()
        # messagebox.showinfo(
        #     "保存确认",
        #     f"所有 {len(self.batch_results)} 个检测结果已自动保存至:\n{auto_save_path}\n\n即将导出CSV结果报告...",
        #     parent=self.root
        # )

        # 新增功能：导出CSV文件
        save_path = filedialog.asksaveasfilename(
            title="导出批量检测结果",
            defaultextension=".csv",
            filetypes=[("CSV文件", "*.csv")],
            parent=self.root
        )
        if not save_path:
            return

        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                # 写入表头
                f.write("文件名,Time1路径,Time2路径,结果路径,是否有变化\n")
                # 写入每条结果
                for result in self.batch_results:
                    f.write(
                        f"{result['filename']},{result['time1_path']},{result['time2_path']},{result['result_path']},{('是' if result['has_change'] else '否')}\n")

            messagebox.showinfo(
                "导出成功",
                f"已导出{len(self.batch_results)}条结果至:\n{save_path}",
                parent=self.root
            )
        except Exception as e:
            messagebox.showerror(
                "导出失败",
                f"导出CSV文件时出错:\n{str(e)}",
                parent=self.root
            )

    def _reset_batch_ui(self):
        """重置批量检测UI状态"""
        self.batch_detect_btn.config(state=tk.NORMAL)
        self.batch_loading_canvas.delete("all")
        self.batch_loading_canvas.create_text(
            180, 270, text="请点击'进行检测'开始批量处理", font=("SimHei", 14)
        )

if __name__ == "__main__":
    root = tk.Tk()
    app = WelcomeWindow(root)
    root.mainloop()
