# Графіки з frames.csv: якість від бітрейту і розмір кожного кадру
# Потрібно: sudo apt install python3-matplotlib
# Запуск:   python3 plot_frames.py frames.csv                  результат у frames.png поруч
#           python3 plot_frames.py image.csv test.csv out.png  до трьох запусків разом
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

STAGE_SEC = 6                                      # тривалість етапу, с, як у cam_h265.cpp
COLORS = ['#257de0', '#f47230', '#00b894']         # кольори запусків
INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.edgecolor': GRID, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})

def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ('frame', 'bytes'): r[k] = int(r[k])
        for k in ('qp', 'psnr_y', 'ssim'): r[k] = float(r[k])
    fps = sum(r['stage'] == rows[0]['stage'] for r in rows) / STAGE_SEC   # у відео з файлу буває не 30
    for r in rows: r['fps'] = fps
    return rows

def stages(rows):
    """Середні за весь етап: [(назва, кбіт/с, PSNR, SSIM, перший кадр)]"""
    groups = {}
    for r in rows: groups.setdefault(r['stage'], []).append(r)
    mean = lambda g, k: sum(r[k] for r in g) / len(g)
    return [(name, mean(g, 'bytes') * 8 * g[0]['fps'] / 1000, mean(g, 'psnr_y'), mean(g, 'ssim'), g[0]['frame'])
            for name, g in groups.items()]

num = FuncFormatter(lambda v, _: f'{v:g}' if v < 10000 else f'{v / 1000:g} тис.')
args = sys.argv[1:]
files = [a for a in args if a.endswith('.csv')]
pngs = [a for a in args if a.endswith('.png')]
if not 1 <= len(files) <= len(COLORS): sys.exit('Вкажіть від 1 до 3 файлів .csv')
out = pngs[0] if pngs else str(Path(files[0]).with_suffix('.png'))
runs = [(Path(f).stem, load(f)) for f in files]

fig = plt.figure(figsize=(12, 4.6 + 2.9 * len(runs)), facecolor='white')
grid = fig.add_gridspec(1 + len(runs), 2, height_ratios=[1.5] + [1] * len(runs), hspace=0.45, wspace=0.18)

# 1. Якість від бітрейту: точка = етап
for col, (idx, title) in enumerate(((2, 'PSNR яскравості, дБ'), (3, 'SSIM яскравості'))):
    ax = fig.add_subplot(grid[0, col])
    for (name, rows), color in zip(runs, COLORS):
        st = sorted(stages(rows), key=lambda s: s[1])
        x, y = [s[1] for s in st], [s[idx] for s in st]
        ax.plot(x, y, color=color, lw=2, zorder=2)
        for by_qp in (False, True):                # зафарбовані: заданий бітрейт, порожні: заданий QP
            sel = [s for s in st if s[0].startswith('QP') == by_qp]
            ax.scatter([s[1] for s in sel], [s[idx] for s in sel], s=52, zorder=3, linewidths=2,
                       facecolor='white' if by_qp else color, edgecolor=color)
        ax.plot([], [], color=color, lw=2, label=name)
    if col == 0:                                   # підписи етапів лише для першого запуску
        for s in stages(runs[0][1]):
            up = s[0].startswith('QP')
            ax.annotate(s[0].replace(' kbps', ''), (s[1], s[2]), xytext=(-7, 7) if up else (7, -13),
                        textcoords='offset points', ha='right' if up else 'left', fontsize=8, color=MUTED)
    ax.scatter([], [], s=52, color=MUTED, label='заданий бітрейт')
    ax.scatter([], [], s=52, facecolor='white', edgecolor=MUTED, linewidths=2, label='заданий QP')
    ax.set_xscale('log'); ax.xaxis.set_major_formatter(num)
    ax.set_title(title, loc='left', fontsize=11, color=INK)
    ax.set_xlabel('реальний бітрейт, кбіт/с (логарифмічна шкала)')
    ax.grid(color=GRID, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0, which='both')
    if col == 1: ax.legend(frameon=False, loc='lower right', fontsize=9)

# 2. Розмір кожного кадру: окрема панель на запуск, однакова шкала
top = max(r['bytes'] for _, rows in runs for r in rows) / 1000
low = min(r['bytes'] for _, rows in runs for r in rows) / 1000
for k, (name, rows) in enumerate(runs):
    FPS = rows[0]['fps']
    ax = fig.add_subplot(grid[1 + k, :])
    p = [r for r in rows if r['type'] == 'P']; i = [r for r in rows if r['type'] == 'I']
    ax.scatter([r['frame'] / FPS for r in p], [r['bytes'] / 1000 for r in p], s=5, color='#84b9f3', label='P-кадр')
    ax.scatter([r['frame'] / FPS for r in i], [r['bytes'] / 1000 for r in i], s=30, color='#0e3d7e',
               edgecolor='white', linewidths=1, zorder=3, label='ключовий кадр')
    ax.set_yscale('log'); ax.set_ylim(low / 1.6, top * 4)
    ax.yaxis.set_major_formatter(num); ax.yaxis.set_minor_formatter(NullFormatter())
    for s in stages(rows):
        ax.axvline(s[4] / FPS, color=GRID, lw=1, zorder=0)
        ax.text(s[4] / FPS + 0.15, top * 2.6, s[0], fontsize=8, color=MUTED, va='center')
    ax.set_xlim(0, (rows[-1]['frame'] + 1) / FPS)
    ax.set_title(f'Розмір кадру, КБ: {name} (логарифмічна шкала)', loc='left', fontsize=11, color=INK)
    ax.grid(axis='y', color=GRID, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0, which='both')
    if k == 0: ax.legend(frameon=False, fontsize=9, ncols=2, loc='lower right', bbox_to_anchor=(1, 1.0), markerscale=1.5)
ax.set_xlabel('час, с')
fig.savefig(out, dpi=110, bbox_inches='tight')
print('Збережено', out)

for name, rows in runs:
    print(f'\n{name:12}{"кбіт/с":>9}{"PSNR":>7}{"SSIM":>7}')
    for s in stages(rows): print(f'{s[0]:12}{s[1]:9.0f}{s[2]:7.1f}{s[3]:7.3f}')
