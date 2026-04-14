import matplotlib.pyplot as plt
import numpy as np

# 数据
runs = [1, 2, 3]
f1_scores = [57.41, 67.01, 72.58]
iou_scores = [40.27, 50.39, 54.96]

# 合格标准
f1_threshold = 71
iou_threshold = 55

# 创建图表
plt.figure(figsize=(10, 6))

# 绘制F1曲线
plt.plot(runs, f1_scores, 'o-', linewidth=2, markersize=8, label='F1 Score')
# 绘制IoU曲线
plt.plot(runs, iou_scores, 's-', linewidth=2, markersize=8, label='IoU')

# 绘制合格标准线
plt.axhline(y=f1_threshold, color='r', linestyle='--', alpha=0.7, label='F1 Threshold (71%)')
plt.axhline(y=iou_threshold, color='g', linestyle='--', alpha=0.7, label='IoU Threshold (55%)')

# 添加数据点标签
for i, txt in enumerate(f1_scores):
    plt.annotate(f'{txt:.2f}%', (runs[i], f1_scores[i]), xytext=(5, 5),
                 textcoords='offset points')
for i, txt in enumerate(iou_scores):
    plt.annotate(f'{txt:.2f}%', (runs[i], iou_scores[i]), xytext=(5, -15),
                 textcoords='offset points')

# 添加标题和标签
plt.title('Model Performance Trend Over Three Runs', fontsize=14)
plt.xlabel('Run Number', fontsize=12)
plt.ylabel('Percentage (%)', fontsize=12)
plt.xticks(runs)
plt.grid(True, linestyle='--', alpha=0.7)

# 添加图例
plt.legend(loc='lower right')

# 设置y轴范围
plt.ylim(35, 80)

# 显示图表
plt.tight_layout()
plt.show()