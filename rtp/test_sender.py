# Перевіряє відправник: запускає його, ловить пакети і звіряє час, позначки кінця кадру, темп і вміст
# Запуск: python3 test_sender.py ./sender ../images/kodim23.png
import socket, struct, subprocess, sys, tempfile, time
from pathlib import Path

FPS, SECONDS, PORT, REPLAY_PORT = 30, 5, 5004, 5104
FRAMES = FPS * SECONDS
sender, image = (str(Path(a).resolve()) for a in sys.argv[1:3])
failed = False

def check(ok, name, detail):
    global failed
    failed |= not ok
    print(('  OK   ' if ok else '  НІ   ') + name + ': ' + detail)
    return ok

def capture(folder):
    """Пакети: [(час приходу, байти)]"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
    s.bind(('127.0.0.1', PORT)); s.settimeout(0.2)
    p = subprocess.Popen([sender, image, str(SECONDS), str(PORT)], cwd=folder, stderr=subprocess.DEVNULL)
    got, limit = [], time.monotonic() + SECONDS * 4 + 5
    while time.monotonic() < limit:
        try: data = s.recv(65536)
        except socket.timeout:
            if p.poll() is not None: break
            continue
        got.append((time.monotonic(), data))       # час саме після приходу пакета
    if p.poll() is None: p.kill(); sys.exit('Відправник не завершився вчасно')
    if p.returncode: sys.exit(f'Відправник завершився з кодом {p.returncode}')
    s.close()
    return got

def decode(folder, args, name, **kw):
    cmd = ['ffmpeg', '-v', 'error', *args, '-frames:v', str(FRAMES), '-fps_mode', 'passthrough',
           '-pix_fmt', 'yuv420p', '-f', 'rawvideo', '-y', name]
    return subprocess.Popen(cmd, cwd=folder, stderr=subprocess.DEVNULL, **kw)

with tempfile.TemporaryDirectory() as folder:
    got = capture(folder)
    if not check(len(got) > 0, 'TODO 2, пакети', f'прийнято {len(got)}'): sys.exit(1)

    pk = []                                        # (прихід, номер, позначка, час RTP)
    for t, d in got:
        _, b1, seq, ts, _ = struct.unpack('!BBHII', d[:12])
        pk.append((t, seq, b1 >> 7, ts))
    lost = sum((b[1] - a[1]) % 65536 != 1 for a, b in zip(pk, pk[1:]))
    check(lost == 0, 'номери пакетів', f'розривів {lost}')

    frames = []                                    # пакети, згруповані за часом RTP
    for p in pk:
        if not frames or frames[-1][-1][3] != p[3]: frames.append([])
        frames[-1].append(p)

    # TODO 1
    check(len(frames) == FRAMES, 'TODO 1, кадрів із різним ts', f'{len(frames)}, треба {FRAMES}')
    steps = sorted({(b[0][3] - a[0][3]) % 2**32 for a, b in zip(frames, frames[1:])})
    check(steps == [90000 // FPS], 'TODO 1, крок ts між кадрами',
          f'{steps[:5]}, треба один крок: {1 / FPS:.4f} с в одиницях 1/90000 с')

    # TODO 2
    marks = sum(p[2] for p in pk)
    good = sum(fr[-1][2] == 1 and sum(p[2] for p in fr) == 1 for fr in frames)
    check(marks == FRAMES, 'TODO 2, позначок кінця кадру', f'{marks}, треба {FRAMES}')
    check(good == FRAMES, 'TODO 2, позначка лише на останньому пакеті', f'{good} кадрів із {FRAMES}')

    # TODO 3
    if len(frames) == FRAMES:
        start = [fr[0][0] for fr in frames]
        real, want = start[-1] - start[0], (FRAMES - 1) / FPS
        check(abs(real - want) < 0.05, 'TODO 3, похибка не накопичується',
              f'{FRAMES} кадрів за {real:.3f} с, треба {want:.3f} с')
        gaps = sorted(b - a for a, b in zip(start, start[1:]))
        mid, worst = gaps[len(gaps) // 2] * 1000, gaps[int(len(gaps) * 0.95)] * 1000
        check(abs(mid - 1000 / FPS) < 3, 'TODO 3, проміжок між кадрами',
              f'зазвичай {mid:.1f} мс, 95 % не більші за {worst:.1f} мс, треба {1000 / FPS:.1f} мс')
    else: check(False, 'TODO 3, темп', 'перевіримо, коли буде правильна кількість кадрів')

    # Вміст: програємо спіймані пакети в ffmpeg і порівнюємо кадри з sent.h265
    if not failed:
        Path(folder, 's.sdp').write_text('v=0\no=- 0 0 IN IP4 127.0.0.1\ns=t\nc=IN IP4 127.0.0.1\nt=0 0\n'
            f'm=video {REPLAY_PORT} RTP/AVP 96\na=rtpmap:96 H265/90000\n')
        rx = decode(folder, ['-protocol_whitelist', 'file,udp,rtp', '-i', 's.sdp'], 'rx.yuv')
        time.sleep(1.5)
        out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        begin = time.monotonic()
        for t, d in got:
            time.sleep(max(0, begin + t - got[0][0] - time.monotonic()))
            out.sendto(d, ('127.0.0.1', REPLAY_PORT))
        for _ in range(20):                        # кінець потоку: останній кадр ffmpeg віддає за новим часом
            if rx.poll() is not None: break
            time.sleep(0.25)
        else: rx.terminate(); rx.wait()
        decode(folder, ['-i', 'sent.h265'], 'tx.yuv').wait()
        size = 640 * 480 * 3 // 2
        a, b = Path(folder, 'tx.yuv').read_bytes(), Path(folder, 'rx.yuv').read_bytes()
        n = len(b) // size
        same = sum(a[k * size:(k + 1) * size] == b[k * size:(k + 1) * size] for k in range(n))
        check(n >= FRAMES - 1 and same == n, 'вміст, прийом у ffmpeg', f'збіглося {same} кадрів із {n} прийнятих, відправлено {FRAMES}')

print('\nЄ що виправити' if failed else '\nУсе правильно')
sys.exit(failed)
