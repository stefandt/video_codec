# Графік QP - бітрейт для двох тестів і двох режимів: сталий QP і сталий бітрейт
# Запуск: python3 src/encoder/plot_qp.py results/qp_bitrate.csv      результат поруч, qp_bitrate.png
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

COLORS = {'image': '#257de0', 'test': '#f47230'}
NAMES = {'image': 'папуги (image)', 'test': 'шум (test)'}
INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
path = Path(sys.argv[1])
rows = list(csv.DictReader(open(path)))
pick = lambda video, fixed: sorted((float(r['qp']), float(r['kbps'])) for r in rows if (r['video'], r['fixed']) == (video, fixed))

plt.rcParams.update({'font.size': 11, 'text.color': INK, 'axes.edgecolor': GRID, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(10, 6.2), facecolor='white')
for v, color in COLORS.items():
    q = pick(v, 'qp'); b = pick(v, 'bitrate')
    ax.plot(*zip(*q), color=color, lw=2, marker='o', ms=4, label=f'{NAMES[v]}: сталий QP')
    ax.scatter(*zip(*b), s=110, facecolor='white', edgecolor=color, linewidths=2.2, zorder=3, label=f'{NAMES[v]}: сталий бітрейт')

ax.set_yscale('log'); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}' if v < 10000 else f'{v / 1000:g} тис.'))
ax.set_xticks(range(10, 51, 5)); ax.set_xlabel('QP (для сталого бітрейту: середній QP, який обрав кодер)')
ax.set_title('Бітрейт, кбіт/с (логарифмічна шкала), залежно від QP', loc='left', fontsize=12)
ax.grid(color=GRID, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0, which='both')
ax.legend(frameon=False, loc='upper right')
out = path.with_suffix('.png'); fig.savefig(out, dpi=110, bbox_inches='tight'); print('Збережено', out)
