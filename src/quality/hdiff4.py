# Метрика H_diff4: ентропія різниці старших 4 бітів. Виміри для розділу в README.
#   python3 src/quality/hdiff4.py corr        8 картинок x 34 спотворення проти SSIM -> results/quality_corr.csv
#   python3 src/quality/hdiff4.py bits        скільки кілобайтів займає справжня поправка
#   python3 src/quality/hdiff4.py tid ПАПКА   база TID2013 з оцінками людей -> results/quality_human.csv
#   python3 src/quality/hdiff4.py video       кадри двох роликів і текст, H.265 і JPEG -> results/quality_video.csv, таблиці
# ПАПКА: файли *.parquet з huggingface.co/datasets/Jorgvt/TID2013 (1,5 ГБ); потрібен pip install pyarrow
import csv, glob, lzma, os, sys, tempfile
from multiprocessing import Pool

here = os.path.dirname(os.path.abspath(__file__))
# функції, картинки й спотворення беремо з diff_topbits.py, без його розрахунків
exec(open(os.path.join(here, 'diff_topbits.py')).read().split('sp = lambda')[0])
sp = lambda a, b: float(spearmanr(a, b)[0])
RES = os.path.join(here, '../../results')
METRICS = [f'H_diff{n}' for n in range(8, 0, -1)] + ['I', 'PSNR', 'SSIM', 'SSIM_gauss']

def ssim_gauss(a, b):                     # як у статті Wang 2004: вікно Гауса, картинка зменшена вдвічі
    half = lambda x: cv2.blur(x.astype(float), (2, 2))[::2, ::2]
    return float(ssim(half(a), half(b), data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False))
def measure(a, b):                        # усі метрики зі знаком "більше = краще"
    return dict({f'H_diff{n}': -Hd(a, b, n) for n in range(8, 0, -1)}, I=MI(a, b), PSNR=float(psnr(a, b)),
                SSIM=float(ssim(a, b, data_range=255)), SSIM_gauss=ssim_gauss(a, b))

ORDER = [(grp, nm) for grp, ims in G.items() for nm in ims]
def corr_one(k):
    global rng
    rng = np.random.default_rng(0)        # ті самі випадкові числа, що й за послідовного проходу diff_topbits.py
    for grp, nm in ORDER[:k]:
        for s in (2, 5, 10, 20, 40): rng.normal(0, s, G[grp][nm].shape)
        rng.permutation(G[grp][nm].ravel())
    o = G[ORDER[k][0]][ORDER[k][1]]
    rows = [(lab, measure(o, y)) for _, lab, y in dist(o)]
    out = []
    for name, keep in (('all', lambda l: True), ('no_bright', lambda l: not l.startswith('bright'))):
        R = [m for lab, m in rows if keep(lab)]
        out += [[*ORDER[k], name, m, f"{sp([r[m] for r in R], [r['SSIM'] for r in R]):.4f}"] for m in METRICS[:10]]
    return out
def corr():
    with Pool(4) as p: rows = sum(p.map(corr_one, range(len(ORDER)), chunksize=1), [])
    with open(f'{RES}/quality_corr.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['group', 'image', 'set', 'metric', 'spearman_ssim']); w.writerows(rows)
    for st in ('all', 'no_bright'):
        for g_ in G: print(st, g_, ' '.join(f"{m}:{np.mean([float(r[4]) for r in rows if (r[0], r[2], r[3]) == (g_, st, m)]):.2f}" for m in METRICS[:10]))

def bits_one(t):
    grp, nm, q = t; o = G[grp][nm]; y, n = C['H.265'][0](o, q)
    D = (o >> 4).astype(int) - (y >> 4); assert ((y >> 4) + D == o >> 4).all()     # поправка точна
    d = (D + 16).astype(np.uint8)
    real = min(len(lzma.compress(d.tobytes(), preset=9 | lzma.PRESET_EXTREME)), len(cv2.imencode('.png', d, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1]))
    h = Hd(o, y, 4)
    return f'{nm:10} QP {q}  H_diff4 {h:.3f} біт/піксель = {h * o.size / 8192:5.1f} КБ, стиснуто {real / 1024:5.1f} КБ, потік H.265 {n / 1024:5.1f} КБ, змінено {(D != 0).mean() * 100:4.1f} % пікселів, SSIM {ssim(o, y, data_range=255):.3f}'
def bits():
    with Pool(3) as p: print(*p.map(bits_one, [(g_, nm, q) for g_, nm in (('photo', 'astronaut'), ('text', 'big'), ('text', 'dark')) for q in (22, 30, 38, 46, 51)]), sep='\n')

SETS = {'усі 24 типи': range(1, 25), 'стиснення': (10, 11), 'помилки передачі': (12, 13), 'розмиття': (8, 9), 'шум': (1, 2, 3, 4, 5, 6, 19), 'зсув яскравості': (16,)}
def tid_one(path):
    import pyarrow.parquet as pq
    cv2.setNumThreads(1); dec = lambda b: cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), 1), cv2.COLOR_BGR2GRAY)
    return [dict(measure(dec(r['reference']['bytes']), dec(r['distorted']['bytes'])), ref=r['reference_id'], d=r['distortion_id'], level=r['distortion_intensity'], mos=r['mos'])
            for b in pq.ParquetFile(path).iter_batches(batch_size=16) for r in b.to_pylist()]
def tid(folder):
    with Pool(8) as p: rows = sum(p.map(tid_one, sorted(glob.glob(f'{folder}/*.parquet')), chunksize=1), [])
    with open(f'{RES}/quality_human.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['ref', 'distortion', 'level', 'mos'] + METRICS)
        for r in rows: w.writerow([r['ref'], r['d'], r['level'], f"{r['mos']:.4f}"] + [f'{r[m]:.4f}' for m in METRICS])
    print(len(rows), 'картинок; усі разом:', ' '.join(f"{m}:{sp([r[m] for r in rows], [r['mos'] for r in rows]):.3f}" for m in METRICS))
    for name, types in SETS.items():      # середнє з 25 кореляцій, по одній на оригінал
        by = {}
        for r in rows:
            if r['d'] in types: by.setdefault(r['ref'], []).append(r)
        print(f'{name:17}', ' '.join(f"{m}:{np.mean([sp([r[m] for r in R], [r['mos'] for r in R]) for R in by.values()]):.2f}" for m in METRICS))

# Ролик кодується цілком, щоб кадри були справжніми P-кадрами. Номери кадрів не кратні 30, тобто не ключові.
VIDEO = {'drone': ('test_h265_1080p30.mp4', 1920, 1080, [15 + 37 * k for k in range(12)]),
         'film':  ('avatar_2905_25s.mkv', 1920, 1078, [15 + 49 * k for k in range(12)])}
QS = (10, 20, 30, 40, 50)                 # QP для H.265 і якість для JPEG
COLS = ['kb', 'H_X', 'H_diff4', 'H_diff5', 'I', 'PSNR', 'SSIM', 'SSIM_gauss']
def x265(q): return ['-c:v', 'libx265', '-preset', 'ultrafast', '-tune', 'zerolatency', '-x265-params',
                     f'qp={q}:keyint=30:min-keyint=30:scenecut=0:log-level=none:pools=4']
def run(*a): return subprocess.run([*a], capture_output=True, check=True).stdout
def video_encode(t):                      # q = None: лише дістати кадри оригіналу. Повертає середні КБ на кадр
    tmp, src, q = t; name, w, hh, idx = VIDEO[src]; path = os.path.join(here, '../../data', name)
    if q is not None:
        out = f'{tmp}/{src}_{q}.mkv'
        run('ffmpeg', '-v', 'error', '-i', path, '-an', '-fps_mode', 'passthrough', '-pix_fmt', 'yuv420p', *x265(q), out); path = out
    sel = '+'.join(f'eq(n\\,{i})' for i in idx)
    raw = run('ffmpeg', '-v', 'error', '-i', path, '-an', '-vf', f"select='{sel}'", '-fps_mode', 'passthrough', '-pix_fmt', 'yuv420p', '-f', 'rawvideo', '-')
    np.save(f'{tmp}/{src}_{q}.npy', np.frombuffer(raw, np.uint8).reshape(len(idx), hh * 3 // 2, w))
    if q is None: return None
    n = int(run('ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', path).split(b',')[0])
    return os.path.getsize(path) / n / 1024
def video_one(t):
    tmp, src, k, codec, q, kb = t; cv2.setNumThreads(1)
    if src == 'text':
        name = list(G['text'])[k]; o = G['text'][name]
        y, n = ff(o, x265(q), 'hevc') if codec == 'H.265' else jpeg(o, q); kb = n / 1024
    else:
        _, w, hh, idx = VIDEO[src]; name = idx[k]; full = np.array(np.load(f'{tmp}/{src}_None.npy', mmap_mode='r')[k]); o = full[:hh]   # Y
        if codec == 'H.265': y = np.array(np.load(f'{tmp}/{src}_{q}.npy', mmap_mode='r')[k][:hh])
        else:                             # метрики за Y, розмір за кольоровим JPEG
            y = jpeg(o, q)[0]; kb = jpeg(cv2.cvtColor(full, cv2.COLOR_YUV2BGR_I420), q)[1] / 1024
    m = measure(o, y)
    return dict(source=src, frame=name, codec=codec, q=q, kb=kb, H_X=H(o), H_diff4=-m['H_diff4'], H_diff5=-m['H_diff5'], **{c: m[c] for c in COLS[4:]})
def video():
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(tmp, src, q) for q in (*QS, None) for src in VIDEO]
        with Pool(6) as p: size = {j[1:]: kb for j, kb in zip(jobs, p.map(video_encode, jobs, chunksize=1))}
        jobs = [(tmp, src, k, c, q, size.get((src, q))) for src, n in (('drone', 12), ('film', 12), ('text', 4)) for k in range(n) for c in ('H.265', 'JPEG') for q in QS]
        with Pool(10) as p: rows = p.map(video_one, jobs, chunksize=2)
    with open(f'{RES}/quality_video.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['source', 'frame', 'codec', 'q'] + COLS)
        for r in rows: w.writerow([r[c] for c in ('source', 'frame', 'codec', 'q')] + [f'{r[c]:.4f}' for c in COLS])
    for src in ('drone', 'film', 'text'):
        S = [r for r in rows if r['source'] == src]; mean = lambda R, c: np.mean([r[c] for r in R])
        print(f"\n{src}, H(X) = {mean(S, 'H_X'):.2f}\n\n| Кодек | КБ | H_diff4 | H_diff5 | I | PSNR, дБ | SSIM |\n|---|---|---|---|---|---|---|")
        for c in ('H.265', 'JPEG'):
            for q in QS:
                R = [r for r in S if (r['codec'], r['q']) == (c, q)]; kb = mean(R, 'kb')
                print(f"| {c} {'QP ' if c == 'H.265' else ''}{q} | {kb:.{0 if kb >= 10 else 1}f} | {mean(R, 'H_diff4'):.2f} | {mean(R, 'H_diff5'):.2f} | {mean(R, 'I'):.2f} | {mean(R, 'PSNR'):.1f} | {mean(R, 'SSIM'):.3f} |")
        by = {}
        for r in S: by.setdefault(r['frame'], []).append(r)
        print('\nкореляція із SSIM:', ' '.join(f"{c}:{np.mean([sp([(-1 if c[0] == 'H' else 1) * r[c] for r in R], [r['SSIM'] for r in R]) for R in by.values()]):.3f}" for c in ('H_diff4', 'H_diff5', 'I', 'PSNR')))

if __name__ == '__main__': {'corr': corr, 'bits': bits, 'tid': tid, 'video': video}[sys.argv[1]](*sys.argv[2:])
