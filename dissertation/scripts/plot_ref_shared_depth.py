"""Graph of published three-task dense-model results (table tab:c_x)."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
fig, ax = plt.subplots(figsize=(7.2, 3.5), layout='constrained')
x = list(range(1, 9))
y = [-4.7, -3.4, -1.4, -1.3, -2.1, -3, -3, -7]
ax.plot(x, y, color='#087e8b', marker='o', linewidth=1.8)
ax.set(xlabel='Число общих слоёв', ylabel='Accuracy Reduction, %', xticks=x, ylim=(-8, 0))
ax.grid(alpha=.25)
for a, b in zip(x, y):
    ax.annotate(str(b).replace('.', ','), (a, b), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=9)
fig.savefig(Path(__file__).resolve().parents[1] / 'images/ref_shared_depth.pdf')
