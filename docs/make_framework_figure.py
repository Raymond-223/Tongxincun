"""生成 README 用的技术框架图（PNG + SVG）。"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties
import os

FONT = '/mnt/c/Windows/Fonts/msyh.ttc'
fp = FontProperties(fname=FONT) if os.path.exists(FONT) else None
def F(size, weight='normal', color='#1F2933'):
    kw = dict(size=size, color=color, weight=weight, va='center')
    if fp: kw['fontproperties'] = fp
    return kw

NAVY='#17365D'; GOLD='#C49B43'; GRAY='#9099A5'; TEAL='#4E8293'; BROWN='#96734B'
BG='#F4F6F9'; LINE='#D5DBE3'

plt.rcParams.update({'svg.fonttype':'path','figure.facecolor':'white',
                     'axes.unicode_minus':False})

fig = plt.figure(figsize=(14, 8.8), dpi=200)
ax = fig.add_axes([0,0,1,1]); ax.set_xlim(0,14); ax.set_ylim(0,8.8); ax.axis('off')

# 标题
ax.text(0.55, 8.42, '同心存 · 技术框架', **F(26,'bold',NAVY))
ax.text(0.57, 8.02, '五层管线：公开数据 → 产品机制 → 逐月仿真 → 财务核算 → 验证与交付', **F(12.5,'normal','#5B6773'))
ax.plot([0.57,13.45],[7.86,7.86], color=LINE, lw=1.2)

layers = [
    ('1','数据与假设','公开统计 data_sources.csv · 参数 parameters.json · 冻结方案 fixed_scheme.json · 来源/时点/适用范围逐条登记',
     '多源数据核对 + SHA256 冻结校验','参数与模型文件不可在跑分时改动',GRAY),
    ('2','产品机制','C 持续储蓄 / R 批次留存 / T 资金年龄 加权评分 · 四级门槛与加点 · 目标储蓄 · 自愿自动储蓄',
     '加权线性评分 + 月度等级状态机','最多升一级、可降级、无人数配额',NAVY),
    ('3','仿真层（36 个月逐客）','10,000 名虚拟客户 · Softmax 期限选择 · 支取优先级 · 资金批次台账 · 全行口径',
     '多项 Logit 离散选择（τ=0.65）+ FIFO 批次账','同客户同随机数，产品只改机制',TEAL),
    ('4','核算层','FTP 价值（外部新资金 / 原有留存 / 期限结构）− 基础利息 − 加点 − 五项运营成本',
     '会计恒等式 + 增量贡献桥（瀑布分解）','分解严格闭合，误差到 0.01 万元',GOLD),
    ('5','验证与交付','11 种情景 × 20 个种子 · 单/双因素敏感性网格 · 盈亏临界条件 · 34 组图表 + 实验报告',
     '共同随机数配对蒙特卡洛 + Student-t 区间','另有 NSGA-II 多目标搜索（本次冻结不调优）',BROWN),
]

top, h, gap = 7.35, 1.05, 0.24
for i,(num,title,body,algo,note,color) in enumerate(layers):
    y = top - i*(h+gap) - h
    # 主卡片
    ax.add_patch(FancyBboxPatch((0.55,y), 8.05, h, boxstyle='round,pad=0.02,rounding_size=0.10',
                                fc=BG, ec=LINE, lw=1.1, zorder=2))
    ax.add_patch(FancyBboxPatch((0.55,y), 0.13, h, boxstyle='round,pad=0.0,rounding_size=0.06',
                                fc=color, ec='none', zorder=3))
    ax.text(0.86, y+h-0.26, num, **F(15,'bold',color))
    ax.text(1.18, y+h-0.26, title, **F(14.5,'bold',NAVY))
    ax.text(1.18, y+0.34, body, **F(10,'normal','#3E4A57'))
    # 算法卡
    ax.add_patch(FancyBboxPatch((8.95,y), 4.5, h, boxstyle='round,pad=0.02,rounding_size=0.10',
                                fc='white', ec=color, lw=1.4, zorder=2))
    ax.text(9.18, y+h-0.30, '◆ '+algo, **F(10.6,'bold',color))
    ax.text(9.18, y+0.30, note, **F(9.6,'normal','#5B6773'))
    if i < len(layers)-1:
        ax.add_patch(FancyArrowPatch((4.55,y-0.02),(4.55,y-gap+0.02), arrowstyle='-|>',
                                     mutation_scale=13, color='#B7C0CB', lw=1.3, zorder=1))

ax.text(8.95, 7.55, '对应算法与实现要点', **F(12,'bold',NAVY))
ax.text(0.55, 7.55, '分层架构', **F(12,'bold',NAVY))

# 技术栈
ax.plot([0.57,13.45],[1.32,1.32], color=LINE, lw=1.2)
ax.text(0.57, 1.05, '技术栈', **F(11.5,'bold',NAVY))
chips = ['Python 3.10+','NumPy','pandas','SciPy','pymoo','matplotlib','openpyxl','unittest','hashlib']
fig.canvas.draw()
inv = ax.transData.inverted()
start_x, max_x = 2.05, 13.40
x = start_x
for c in chips:
    t = ax.text(0, 0, c, **F(9.6,'normal','#2F3B47'))
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    w = inv.transform((bb.width, 0))[0] - inv.transform((0, 0))[0] + 0.46
    t.remove()
    if x + w > max_x:
        x = start_x
    ax.add_patch(FancyBboxPatch((x,0.80), w, 0.40, boxstyle='round,pad=0.02,rounding_size=0.18',
                                fc='white', ec='#C9D1DB', lw=1.0))
    ax.text(x+w/2, 1.00, c, ha='center', **F(9.6,'normal','#2F3B47'))
    x += w + 0.18

ax.text(0.57, 0.42, '所有数字由同一次运行生成：run.py 先校验冻结文件，再仿真、出表、出图、出报告。',
        **F(9.8,'normal','#7A8794'))

fig.savefig('技术框架.png', dpi=300, facecolor='white')
fig.savefig('技术框架.svg', facecolor='white')
print('saved')
