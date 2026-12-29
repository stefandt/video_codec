# Наскільки кожна метрика впорядковує спотворення так само, як SSIM.
# python3 src/quality/plot_corr.py [results/quality_corr.csv]  ->  .png поруч
import csv, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'results/quality_corr.csv'
rows = [r for r in csv.DictReader(open(path)) if r['set'] == 'all']      # CSV пише hdiff4.py corr

METRICS = [('H_diff4', 'H_diff, старші 4 біти'), ('H_diff5', 'H_diff, старші 5 бітів'),
           ('H_diff8', 'H_diff, усі 8 бітів'), ('I', 'Взаємна інформація I'), ('PSNR', 'PSNR')]
GROUPS = [('photo', '4 фото'), ('text', '4 тексти')]
INK, INK2, GRID, BLUE, GRAY = '#191919', '#666666', '#e7e7e7', '#257de0', '#b4b4b4'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharex=True, sharey=True)
fig.subplots_adjust(left=0.215, right=0.975, top=0.70, bottom=0.135, wspace=0.07)

for ax, (g, title) in zip(axes, GROUPS):
    for i, (m, _) in enumerate(METRICS):
        pts = {r['image']: float(r['spearman_ssim']) for r in rows if r['group'] == g and r['metric'] == m}
        v = list(pts.values()); mean = sum(v) / len(v)
        ax.plot([min(v), max(v)], [i, i], color=GRID, lw=2, zorder=1, solid_capstyle='round')
        ax.plot([mean, mean], [i - 0.2, i + 0.2], color=BLUE, lw=4, zorder=2, solid_capstyle='round')
        for name, x in pts.items():
            dark = name == 'dark'                  # текст на темному фоні: виділено, бо поводиться інакше
            ax.scatter([x], [i], s=60, color='white' if dark else GRAY, edgecolor=INK if dark else 'white',
                       lw=1.6, zorder=3)
        ax.annotate(f'{mean:.2f}'.replace('.', ','), (mean, i), (0, 13), textcoords='offset points',
                    ha='center', color=INK, fontweight='bold')
    ax.set_title(title, loc='left', color=INK, fontsize=12, fontweight='bold', pad=10)
    ax.set_xlim(0.35, 1.02); ax.set_ylim(len(METRICS) - 0.5, -0.6)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.xaxis.set_major_formatter(lambda x, _: f'{x:.1f}'.replace('.', ','))
    ax.set_yticks(range(len(METRICS)), [n for _, n in METRICS])
    ax.tick_params(length=0, labelcolor=INK2); ax.tick_params(axis='y', labelcolor=INK)
    ax.grid(axis='x', color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)

fig.text(0.02, 0.945, 'H_diff на старших 4-5 бітах у середньому найближча до SSIM, але не на темному тексті',
         color=INK, fontsize=13.5, fontweight='bold')
fig.text(0.02, 0.89, 'Рангова кореляція Спірмена із SSIM за 34 спотвореннями кожної картинки. 1 = той самий порядок якості.',
         color=INK2)
h = [plt.Line2D([], [], marker='|', ls='', ms=13, mew=4, color=BLUE),
     plt.Line2D([], [], marker='o', ls='', ms=7.5, color=GRAY, mec='white'),
     plt.Line2D([], [], marker='o', ls='', ms=7.5, color='white', mec=INK, mew=1.6)]
fig.legend(h, ['середнє з 4 картинок', 'одна картинка', 'текст на темному фоні'], loc='upper left', bbox_to_anchor=(0.01, 0.868), ncol=3,
           frameon=False, labelcolor=INK2, handletextpad=0.3, columnspacing=1.5)
fig.supxlabel('Кореляція із SSIM', x=0.595, y=0.02, color=INK2, fontsize=11)
fig.savefig(path.rsplit('.', 1)[0] + '.png', dpi=150, facecolor='white')
