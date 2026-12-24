# Ентропія проти PSNR/SSIM: фото та текст, H.264 і інші спотворення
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
def ocr(x):
    if not shutil.which('tesseract'): return None
    cv2.imwrite('o.png', cv2.resize(x, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    o = subprocess.run(['tesseract','o.png','-','--psm','6'], capture_output=True, text=True).stdout
    return difflib.SequenceMatcher(None, ' '.join(TXT), ' '.join(o.split()), autojunk=False).ratio()

rng = np.random.default_rng(0); res = {}; tiles = {}
for name, o in (('photo', photo), ('text', text)):
    v = {'original': (o, 0)}
    for q in (20, 28, 34, 40, 46, 51): v[f'H.264 QP{q}'] = h264(o, q)
    v['blur s=2'] = (cv2.GaussianBlur(o, (0,0), 2), 0)
    v['noise s=20'] = (np.clip(o + rng.normal(0,20,o.shape),0,255).astype(np.uint8), 0)
    v['brightness -20'] = (np.clip(o.astype(int)-20,0,255).astype(np.uint8), 0)
    v['shuffled'] = (rng.permutation(o.ravel()).reshape(o.shape), 0)
    print(f'\n{name:16}{"bytes":>7}{"H":>7}{"Hdiff":>7}{"MI":>6}{"PSNR":>6}{"SSIM":>6}{"OCR":>6}')
    R = []
    for k, (x, n) in v.items():
        r = (H(x), Hdiff(o, x), MI(o, x), psnr(o, x), ssim(o, x, data_range=255), ocr(x) if name == 'text' else None); R.append(r)
        print(f'{k:16}{n:7}{r[0]:7.2f}{r[1]:7.2f}{r[2]:6.2f}{r[3]:6.1f}{r[4]:6.2f}' + (f'{r[5]:6.2f}' if r[5] is not None else ''))
    A = np.array([r[:5] for r in R]); absdH = -np.abs(A[:,0]-A[0,0])
    for lab, s in (('H.264 only', slice(1,7)), ('all', slice(1,None))):
        g = lambda z: spearmanr(z[s], A[s,4])[0]
        print(f'  rank corr with SSIM, {lab}: H {g(A[:,0]):+.2f}  -|dH| {g(absdH):+.2f}  -Hdiff {g(-A[:,1]):+.2f}  MI {g(A[:,2]):+.2f}  PSNR {g(A[:,3]):+.2f}')
    res[name] = (list(v), R); tiles[name] = v
pick = ['original','H.264 QP34','H.264 QP46','blur s=2','noise s=20','shuffled']
rows = []
for name in ('photo','text'):
    row = []
    for k in pick:
        x = tiles[name][k][0]; r = res[name][1][res[name][0].index(k)]
        c = x[40:296, 100:356] if name == 'photo' else x[20:276, 20:276]
        c = np.vstack([np.full((44, 256), 255, np.uint8), c])
        cv2.putText(c, k, (4,17), 0, .5, 0, 1, cv2.LINE_AA); cv2.putText(c, f'H={r[0]:.2f}  SSIM={r[4]:.2f}', (4,37), 0, .5, 0, 1, cv2.LINE_AA)
        row.append(cv2.copyMakeBorder(c,0,8,4,4,cv2.BORDER_CONSTANT,value=255))
    rows.append(np.hstack(row))
cv2.imwrite('entropy_vs_ssim.png', np.vstack(rows))
