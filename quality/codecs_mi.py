# Взаємна інформація, PSNR, SSIM для кодеків за однакового розміру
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
for name, o in (('photo', photo), ('text', text)):
    hx = H(o); sw = {k: [(q, *f(o, q)) for q in qs] for k, (f, qs) in C.items()}
    print(f'\n{name}: H(X)={hx:.2f}')
    for T in ((4000, 8000, 16000) if name == 'photo' else (5000, 8000, 12000)):
        for k, L in sw.items():
            q, y, n = min(L, key=lambda t: abs(np.log(t[2] / T)))
            m = MI(o, y); print(f'~{T:6} {k:6} q={q:3} bytes={n:6} H={H(y):.2f} I={m:.2f} I/H={m/hx*100:3.0f}% PSNR={psnr(o,y):.1f} SSIM={ssim(o,y,data_range=255):.3f}')
    P = [(MI(o,y), psnr(o,y), ssim(o,y,data_range=255)) for L in sw.values() for _,y,_ in L]; P = np.array(P)
    print('rank corr over all points n=%d: I-SSIM %+.3f, I-PSNR %+.3f, PSNR-SSIM %+.3f' % (len(P), spearmanr(P[:,0],P[:,2])[0], spearmanr(P[:,0],P[:,1])[0], spearmanr(P[:,1],P[:,2])[0]))
