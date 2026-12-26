# Побітова втрата інформації: фото та текст, H.264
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

def Hc(*c):                                   # спільна ентропія кількох масивів
    k = np.zeros(c[0].size, np.int64)
    for v in c: k = k * 256 + v.ravel()
    n = np.unique(k, return_counts=True)[1] / k.size
    return float(-(n * np.log2(n)).sum())
for name, x in (('photo', photo), ('text', text)):
    for qp in (28, 40, 51):
        y, _ = h264(x, qp); N = x.size
        lost = Hc(x, y) - H(y)                # H(X|Y)
        print(f'\n{name} QP{qp}: H(X)={H(x):.3f}  I={H(x)-lost:.3f}  lost H(X|Y)={lost:.3f} bit/px = {lost*N/8/1000:.0f} KB')
        print('bit weight   BER  H(Xk)  I(Xk;Yk)  exact loss'); tb = ti = tl = 0
        for k in range(7, -1, -1):
            xk, yk = (x >> k) & 1, (y >> k) & 1
            ber = (xk != yk).mean(); h = Hc(xk); i = h + Hc(yk) - Hc(xk, yk)
            up = (x.astype(int) >> (k + 1)).astype(np.int64); inc = (x.astype(int) >> k).astype(np.int64)
            l = Hc(inc, y) - Hc(up, y)        # H(Xk | старші біти X, Y)
            tb += ber; ti += i; tl += l
            print(f'{k:3}{2**k:7}{ber*100:6.1f}%{h:7.3f}{i:10.3f}{l:11.3f}')
        print(f'sum: mean BER {tb/8*100:.1f}%  sum I(Xk;Yk)={ti:.3f}  sum exact loss={tl:.3f}')
