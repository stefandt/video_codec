# Ентропія різниці на старших n бітах проти PSNR, SSIM, VIF
import cv2, subprocess, numpy as np, difflib, shutil
from PIL import Image, ImageDraw, ImageFont
from skimage import data
from skimage.metrics import structural_similarity as ssim
from scipy.stats import spearmanr

def H(x):
    p = np.bincount(x.ravel(), minlength=256) / x.size; p = p[p > 0]
    return float(-(p * np.log2(p)).sum())
def Hdiff(a, b):
    d = (a.astype(int) - b).ravel() + 255
    p = np.bincount(d, minlength=511) / d.size; p = p[p > 0]
    return float(-(p * np.log2(p)).sum())
def MI(a, b):
    j = np.histogram2d(a.ravel(), b.ravel(), bins=256, range=[[0,256]]*2)[0]; j /= j.sum(); q = j[j > 0]
    return H(a) + H(b) + float((q * np.log2(q)).sum())
def psnr(a, b):
    m = ((a.astype(float) - b) ** 2).mean(); return 99.0 if m == 0 else 10 * np.log10(255**2 / m)
def h264(x, qp):
    h, w = x.shape
    e = subprocess.run(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','gray','-s',f'{w}x{h}','-i','-','-vf','format=yuvj420p',
        '-c:v','libx264','-qp',str(qp),'-f','h264','-'], input=x.tobytes(), capture_output=True, check=True).stdout
    r = subprocess.run(['ffmpeg','-v','error','-f','h264','-i','-','-vf','format=gray','-f','rawvideo','-'], input=e, capture_output=True, check=True).stdout
    return np.frombuffer(r, np.uint8)[:h*w].reshape(h, w), len(e)

photo = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2GRAY)
TXT = ["Video link over a lossy radio channel","Packet size 1200 bytes, FEC 8 + 4","Bitrate drops from 4 to 1 Mbit/s","Keyframe interval is one second",
       "Round trip time equals 20 ms","Loss rate reached 5 percent","Send the newest frame first","Measure latency with a stopwatch"]
im = Image.new('L', (512, 512), 255); d = ImageDraw.Draw(im)
import glob
f = ImageFont.truetype((glob.glob('/usr/share/fonts/**/DejaVuSans.ttf', recursive=True)+glob.glob('/usr/share/fonts/**/*Sans*Regular*.ttf', recursive=True))[0], 22)
for i, t in enumerate(TXT): d.text((24, 30 + i * 58), t, font=f, fill=0)
text = np.array(im)

def ff(x, enc, fmt):
    h, w = x.shape; c = np.full(h*w//2, 128, np.uint8).tobytes()          # Y = картинка, U = V = 128
    e = subprocess.run(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','yuv420p','-s',f'{w}x{h}','-i','-',*enc,'-f',fmt,'-'],
                       input=x.tobytes()+c, capture_output=True)
    if e.returncode or not e.stdout: raise RuntimeError(e.stderr.decode()[-400:])
    r = subprocess.run(['ffmpeg','-v','error','-f',fmt,'-i','-','-pix_fmt','yuv420p','-f','rawvideo','-'], input=e.stdout, capture_output=True, check=True).stdout
    return np.frombuffer(r, np.uint8)[:h*w].reshape(h, w), len(e.stdout)
def jpeg(x, q):
    b = cv2.imencode('.jpg', x, [1, q, cv2.IMWRITE_JPEG_OPTIMIZE, 1])[1]; return cv2.imdecode(b, 0), len(b)
C = {'JPEG':  (jpeg, range(1, 96)),
     'H.264': (lambda x,q: ff(x, ['-c:v','libx264','-preset','slow','-qp',str(q)], 'h264'), range(14, 52)),
     'H.265': (lambda x,q: ff(x, ['-c:v','libx265','-preset','slow','-x265-params',f'qp={q}:log-level=none'], 'hevc'), range(14, 52)),
     'AV1':   (lambda x,q: ff(x, ['-c:v','libaom-av1','-cpu-used','4','-still-picture','1','-crf',str(q),'-b:v','0'], 'ivf'), range(10, 64, 1))}

try: from sewar.full_ref import vifp
except Exception as e: print('no vif', e); vifp = None
def Hd(a, b, n):                      # ентропія різниці старших n бітів
    s = 8 - n; return Hdiff(a >> s, b >> s)
def mktext(lines, size, bg, fg):
    im = Image.new('L', (512, 512), bg); d = ImageDraw.Draw(im); ft = ImageFont.truetype(f.path, size)
    for i, t in enumerate(lines): d.text((16, 16 + i * int(size * 2)), t, font=ft, fill=fg)
    return np.array(im)
g = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) if im.ndim == 3 else im, (512, 512), interpolation=cv2.INTER_AREA)
G = {'photo': {'astronaut': photo, 'camera': g(data.camera()), 'coffee': g(data.coffee()), 'cat': g(data.chelsea())},
     'text':  {'big': text, 'small': mktext(TXT + TXT[::-1], 14, 255, 0), 'dark': mktext(TXT, 20, 30, 220), 'gray': mktext(TXT, 20, 200, 90)}}
rng = np.random.default_rng(0)
def dist(o):
    for q in (3, 10, 25, 50, 80): yield 'codec', f'JPEG {q}', jpeg(o, q)[0]
    for c, qs in (('H.264', (22, 30, 38, 46, 51)), ('H.265', (22, 30, 38, 46, 51)), ('AV1', (20, 32, 44, 54, 63))):
        for q in qs: yield 'codec', f'{c} {q}', C[c][0](o, q)[0]
    for s in (0.7, 1.2, 2, 4): yield 'other', f'blur {s}', cv2.GaussianBlur(o, (0, 0), s)
    for s in (2, 5, 10, 20, 40): yield 'other', f'noise {s}', np.clip(np.rint(o + rng.normal(0, s, o.shape)), 0, 255).astype(np.uint8)
    for s in (-40, -20, -8, 8): yield 'other', f'bright {s}', np.clip(o.astype(int) + s, 0, 255).astype(np.uint8)
    yield 'other', 'shuffled', rng.permutation(o.ravel()).reshape(o.shape)
sp = lambda a, b: spearmanr(a, b)[0]
for grp, ims in G.items():
    rows = {}
    for nm, o in ims.items():
        rows[nm] = [(kind, lab, psnr(o, y), ssim(o, y, data_range=255), vifp(o, y) if vifp else 0, *[Hd(o, y, n) for n in range(8, 0, -1)], MI(o, y)) for kind, lab, y in dist(o)]
    print(f'\n===== {grp}: середня рангова кореляція по {len(ims)} картинках (1 = повний збіг)')
    cols = [f'H{n}bit' for n in range(8, 0, -1)] + ['MI', 'PSNR']
    for kset, sel in (('codecs', ('codec',)), ('all', ('codec', 'other'))):
        for mi, m in ((3, 'SSIM'), (2, 'PSNR'), (4, 'VIF')):
            out = []
            for ci in list(range(5, 13)) + [13, 2]:
                sg = -1 if 5 <= ci <= 12 else 1
                out.append(np.mean([sp([sg * r[ci] for r in R if r[0] in kset_], [r[mi] for r in R if r[0] in kset_]) for R in rows.values() for kset_ in (sel,)]))
            print(f'{kset:7}{m:5}', ' '.join(f'{c}:{v:+.2f}' for c, v in zip(cols, out)))
    R = rows[list(ims)[0]]
    print(f'\n{list(ims)[0]:12}{"Hd8":>6}{"Hd5":>6}{"PSNR":>6}{"SSIM":>6}{"VIF":>6}')
    for r in R: print(f'{r[1]:12}{r[5]:6.2f}{r[8]:6.2f}{r[2]:6.1f}{r[3]:6.2f}{r[4]:6.2f}')
