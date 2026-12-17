# 코드 따기 스튜디오 - 로컬 분석 서버
# 유튜브/URL/파일 → 악기 분리(Demucs) → 박자·코드·드럼·베이스·멜로디 분석
import os, sys, re, json, time, queue, hashlib, threading, subprocess, traceback, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JOBS = ROOT / 'jobs'; JOBS.mkdir(exist_ok=True)
os.environ.setdefault('TORCH_HOME', str(ROOT / 'models'))          # 모델은 D드라이브에 저장
os.environ.setdefault('HF_HOME', str(ROOT / 'models' / 'hf'))
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')  # deno(유튜브용) 찾기

import numpy as np
import imageio_ffmpeg
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
MAX_SEC = 15 * 60

STATUS, Q, LOCK = {}, queue.Queue(), threading.Lock()


def set_st(jid, **kw):
    with LOCK:
        st = STATUS.setdefault(jid, {'id': jid})
        st.update(kw)
        (JOBS / jid).mkdir(exist_ok=True)
        (JOBS / jid / 'status.json').write_text(json.dumps(st, ensure_ascii=False), encoding='utf-8')


# ---------------------------------------------------------------- 음원 가져오기
def canon_url(u):
    u = u.strip()
    m = re.search(r'(?:youtu\.be/|v=|/shorts/|/embed/|/live/)([\w-]{11})', u)
    return f'https://www.youtube.com/watch?v={m.group(1)}' if m else u


def fetch(jid, url):
    import yt_dlp
    d = JOBS / jid

    def hook(h):
        if h.get('status') == 'downloading':
            tot = h.get('total_bytes') or h.get('total_bytes_estimate') or 0
            if tot:
                set_st(jid, progress=0.02 + 0.08 * h.get('downloaded_bytes', 0) / tot)

    opts = {'format': 'bestaudio/best', 'outtmpl': str(d / 'src.%(ext)s'), 'noplaylist': True,
            'quiet': True, 'no_warnings': True, 'noprogress': True, 'progress_hooks': [hook], 'ffmpeg_location': FFMPEG}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    src = next(p for p in d.glob('src.*') if not p.name.endswith('.part'))
    yt = info.get('id') if 'youtube' in (info.get('extractor_key') or '').lower() else None
    return src, {'title': info.get('title') or url, 'youtube': yt, 'url': url}


def to_wav(src, dst):
    subprocess.run([FFMPEG, '-y', '-v', 'error', '-i', str(src), '-t', str(MAX_SEC), '-vn',
                    '-ac', '2', '-ar', '44100', '-f', 'wav', str(dst)], check=True)


# ---------------------------------------------------------------- 악기 분리 (Demucs 6트랙)
_model = None


def separate(jid, wav_path):
    import torch, soundfile as sf
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    global _model
    if _model is None:
        set_st(jid, stage='악기 분리 모델 준비 중 (처음 한 번만 다운로드)')
        _model = get_model('htdemucs_6s')
        _model.eval()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    _model.to(dev)
    x, sr = sf.read(str(wav_path), dtype='float32', always_2d=True)
    dur = len(x) / sr
    wav = torch.from_numpy(x.T.copy())
    ref = wav.mean(0); m, s = ref.mean(), ref.std() + 1e-8

    # 진행률 추정 (Demucs는 진행 콜백이 없어서 예상 시간으로 표시)
    done = threading.Event(); est = dur * (0.12 if dev == 'cuda' else 1.5) + 3; t0 = time.time()
    def tick():
        while not done.wait(0.5):
            set_st(jid, progress=0.12 + 0.43 * min(0.97, (time.time() - t0) / est))
    threading.Thread(target=tick, daemon=True).start()
    set_st(jid, stage=f'악기 분리 중 ({"GPU" if dev == "cuda" else "CPU - 느릴 수 있어요"})')
    try:
        with torch.no_grad():
            out = apply_model(_model, ((wav - m) / s)[None], device=dev, split=True, overlap=0.25, progress=False)[0]
    finally:
        done.set()
    out = (out * s + m).cpu().numpy()
    if dev == 'cuda':
        torch.cuda.empty_cache()
    stems = {}
    for name, a in zip(_model.sources, out):
        sf.write(str(JOBS / jid / f'{name}.flac'), np.clip(a.T, -1, 1), sr, subtype='PCM_16')
        stems[name] = a.mean(0)
    return stems, sr, list(_model.sources)


# ---------------------------------------------------------------- 분석
TYPES = [('', [0, 4, 7], 0), ('m', [0, 3, 7], 0), ('7', [0, 4, 7, 10], .07), ('m7', [0, 3, 7, 10], .07),
         ('maj7', [0, 4, 7, 11], .09), ('dim', [0, 3, 6], .10), ('sus4', [0, 5, 7], .10)]
TW = [1, .85, .9, .6]
KMAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KMIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def to_notes(f0, voiced, gate, hop_t, onset_frames, min_d):
    import librosa
    n = min(len(f0), len(gate))
    m = np.full(n, np.nan)
    ok = voiced[:n] & np.isfinite(f0[:n]) & gate[:n]
    m[ok] = np.round(librosa.hz_to_midi(f0[:n][ok]))
    for i in range(1, n - 1):                      # 한 프레임짜리 튐 제거
        if m[i - 1] == m[i + 1] and m[i] != m[i - 1]:
            m[i] = m[i - 1]
    ons = set(int(x) for x in onset_frames)
    notes, cur = [], None
    for i in range(n + 1):
        v = m[i] if i < n else np.nan
        if cur is not None and (v != cur[1] or np.isnan(v) or i in ons):
            if (i - cur[0]) * hop_t >= min_d:
                notes.append({'t': round(cur[0] * hop_t, 3), 'd': round((i - cur[0]) * hop_t, 3), 'm': int(cur[1])})
            cur = None
        if cur is None and i < n and not np.isnan(v):
            cur = [i, v]
    return notes, m


def analyze(jid, stems, sr0):
    import librosa
    SR, HOP = 22050, 512
    set_st(jid, stage='박자 분석 중', progress=0.58)
    S = {k: librosa.resample(v.astype(np.float32), orig_sr=sr0, target_sr=SR) for k, v in stems.items()}
    mix = sum(S.values()); dur = len(mix) / SR
    drums = S['drums']; harm = S['bass'] + S.get('guitar', 0) + S.get('piano', 0) + S['other']
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)) + 1e-12)

    # ---- 박자
    oenv = librosa.onset.onset_strength(y=drums if rms(drums) > .15 * rms(mix) else mix, sr=SR, hop_length=HOP)
    tempo, bf = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP, units='frames')
    tempo = float(np.atleast_1d(tempo)[0]) or 120.0
    bt = librosa.frames_to_time(bf, sr=SR, hop_length=HOP)
    if len(bt) < 8:
        bt = np.arange(0, dur, 60 / tempo)
    per = float(np.median(np.diff(bt)))
    head = np.arange(bt[0] - per, -per * 0.5, -per)[::-1]; head = head[head >= 0]
    tail = np.arange(bt[-1] + per, dur, per)
    bt = np.concatenate([head, bt, tail])          # 곡 처음~끝까지 박 격자 채우기
    nb = len(bt)
    bounds = librosa.time_to_frames(np.append(bt, bt[-1] + per), sr=SR, hop_length=HOP)
    sync = lambda X, agg=np.median: librosa.util.sync(np.atleast_2d(X), bounds, aggregate=agg)[:, 1:nb + 1]

    # ---- 드럼 (킥/스네어/하이햇)
    set_st(jid, stage='드럼 분석 중', progress=0.64)
    DH = 256; Dd = np.abs(librosa.stft(drums, n_fft=2048, hop_length=DH)); fq = librosa.fft_frequencies(sr=SR, n_fft=2048)

    def band_env(lo, hi):
        e = Dd[(fq >= lo) & (fq < hi)].sum(0)
        le = np.log1p(100 * e / (np.percentile(e, 99) + 1e-9))
        on = np.maximum(0, np.diff(le, prepend=le[0]))
        return on / (np.percentile(on, 99.5) + 1e-9), e / (e.max() + 1e-9)

    hits, kick_env = [], None
    for k, (lo, hi, dl) in {'kick': (30, 120, .25), 'snare': (1500, 5000, .25), 'hat': (7000, 11000, .2)}.items():
        env, lev = band_env(lo, hi)
        if k == 'kick':
            kick_env = env
        pk = librosa.util.peak_pick(env, pre_max=3, post_max=3, pre_avg=10, post_avg=10, delta=dl, wait=6)
        for p in pk:
            if lev[p] < .04:
                continue
            t = p * DH / SR; i = int(np.searchsorted(bt, t, 'right') - 1)
            if i < 0:
                continue
            pl = (bt[i + 1] - bt[i]) if i + 1 < nb else per
            s = int(round((t - bt[i]) / pl * 4))
            if s >= 4:
                i, s = i + 1, 0
            if i >= nb:
                continue
            hits.append({'t': round(t, 3), 'k': k, 'i': i, 's': s, 'v': round(float(min(1, env[p])), 2)})
    uniq = {}
    for h in hits:                                   # 같은 칸 중복 제거
        key = (h['k'], h['i'], h['s'])
        if key not in uniq or uniq[key]['v'] < h['v']:
            uniq[key] = h
    hits = sorted(uniq.values(), key=lambda h: h['t'])

    # ---- 코드용 크로마 + 마디 첫 박(다운비트)
    set_st(jid, stage='코드 분석 중', progress=0.70)
    C = sync(librosa.feature.chroma_cqt(y=harm, sr=SR, hop_length=HOP, bins_per_octave=36))
    Cb = sync(librosa.feature.chroma_cqt(y=S['bass'], sr=SR, hop_length=HOP, fmin=librosa.note_to_hz('E1'), n_octaves=4))
    hr = sync(librosa.feature.rms(y=harm, hop_length=HOP)[0], np.mean)[0]
    br = sync(librosa.feature.rms(y=S['bass'], hop_length=HOP)[0], np.mean)[0]
    Cn = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
    nov = np.r_[0, 1 - (Cn[:, 1:] * Cn[:, :-1]).sum(0)]
    kb = np.array([kick_env[max(0, int(t * SR / DH) - 4):int(t * SR / DH) + 5].max(initial=0) for t in bt])
    z = lambda a: (a - a.mean()) / (a.std() + 1e-9)
    ph_score = [(z(kb) + z(nov))[p::4].mean() for p in range(4)]
    phase = int(np.argmax(ph_score))

    silent = hr < .1 * np.percentile(hr, 90)
    T = []
    for r in range(12):
        for s, iv, b in TYPES:
            v = np.zeros(12)
            for k, x in enumerate(iv):
                v[(r + x) % 12] = TW[k]
            T.append((r, s, v / np.linalg.norm(v), b))
    Tm = np.array([t[2] for t in T]); bias = np.array([t[3] for t in T]); roots = np.array([t[0] for t in T])
    E = (Tm @ Cn).T - bias
    bpc = Cb.argmax(0); bact = br > .15 * np.percentile(br, 90)
    for i in range(nb):
        if bact[i]:
            E[i, roots == bpc[i]] += .1               # 베이스 음 = 근음이면 가산점
        if silent[i]:
            E[i] = 0
    K = len(T); dp = E[0].copy(); back = np.zeros((nb, K), dtype=np.int16)
    for i in range(1, nb):
        q = (i - phase) % 4
        lam = .15 * (.4 if q == 0 else .75 if q == 2 else 1.3)   # 마디 첫 박에서 코드가 잘 바뀌도록
        b = int(dp.argmax()); sw = dp[b] - lam
        back[i] = np.where(dp >= sw, np.arange(K), b)
        dp = np.maximum(dp, sw) + E[i]
    path = np.zeros(nb, dtype=int); path[-1] = int(dp.argmax())
    for i in range(nb - 1, 0, -1):
        path[i - 1] = back[i][path[i]]
    chords = [None if silent[i] else [int(T[path[i]][0]), T[path[i]][1]] for i in range(nb)]

    # ---- 조성
    prof = (C * hr).sum(1)
    cands = [(np.corrcoef(np.roll(KMAJ, r), prof)[0, 1], r, 'major') for r in range(12)] + \
            [(np.corrcoef(np.roll(KMIN, r), prof)[0, 1], r, 'minor') for r in range(12)]
    _, kr, kmode = max(cands)

    # ---- 베이스 음
    set_st(jid, stage='베이스 음 추적 중', progress=0.76)
    BS, BH = 11025, 256
    yb = librosa.resample(S['bass'], orig_sr=SR, target_sr=BS)
    f0, vf, _ = librosa.pyin(yb, fmin=30, fmax=400, sr=BS, frame_length=2048, hop_length=BH)
    gr = librosa.feature.rms(y=yb, frame_length=2048, hop_length=BH)[0]
    on = librosa.onset.onset_detect(y=yb, sr=BS, hop_length=BH)
    bass_notes, _ = to_notes(f0, vf, gr > .12 * np.percentile(gr, 95), BH / BS, on, .06)

    # ---- 보컬 멜로디
    set_st(jid, stage='보컬 멜로디 추적 중', progress=0.84)
    VS, VH = 16000, 320
    vocal = {'notes': [], 'curve': {'hop': VH / VS, 'v': []}}
    if rms(S['vocals']) > .05 * rms(mix):
        yv = librosa.resample(S['vocals'], orig_sr=SR, target_sr=VS)
        f0, vf, _ = librosa.pyin(yv, fmin=80, fmax=1000, sr=VS, frame_length=1024, hop_length=VH)
        gr = librosa.feature.rms(y=yv, frame_length=1024, hop_length=VH)[0]
        on = librosa.onset.onset_detect(y=yv, sr=VS, hop_length=VH)
        gate = gr > .1 * np.percentile(gr, 95)
        vocal['notes'], _ = to_notes(f0, vf, gate, VH / VS, on, .08)
        n = min(len(f0), len(gate))
        cm = np.where(vf[:n] & gate[:n] & np.isfinite(f0[:n]), librosa.hz_to_midi(np.nan_to_num(f0[:n], nan=1.0)), np.nan)
        vocal['curve']['v'] = [None if np.isnan(x) else round(float(x), 2) for x in cm]

    # ---- 기타/피아노/그 외: 박마다 울리는 음
    set_st(jid, stage='악기별 음 정리 중', progress=0.92)
    parts = {}
    for k in ('guitar', 'piano', 'other'):
        if k not in S:
            continue
        pc = sync(librosa.feature.chroma_cqt(y=S[k], sr=SR, hop_length=HOP))
        pr = sync(librosa.feature.rms(y=S[k], hop_length=HOP)[0], np.mean)[0]
        act = (pr > .2 * np.percentile(pr, 95)) & (pr > .02 * np.percentile(hr, 95))
        parts[k] = [[int(j) for j in np.argsort(-pc[:, i])[:4] if pc[j, i] >= .6 * pc[:, i].max()] if act[i] else None
                    for i in range(nb)]

    # ---- 악기별 사용 구간
    AH = int(.25 * SR)
    R = {k: librosa.feature.rms(y=v, frame_length=AH, hop_length=AH, center=False)[0] for k, v in S.items()}
    ref = max(np.percentile(v, 98) for v in R.values()) + 1e-9
    activity = {k: [round(float(min(1, x / ref)), 2) for x in v] for k, v in R.items()}
    level = {k: round(float(np.percentile(v, 90) / ref), 3) for k, v in R.items()}

    return {'duration': round(dur, 2), 'tempo': round(tempo, 1), 'key': [int(kr), kmode], 'phase': phase,
            'beats': [round(float(t), 3) for t in bt], 'chords': chords, 'drums': hits,
            'bass': {'notes': bass_notes}, 'vocals': vocal, 'parts': parts,
            'activity': {'hop': .25, 'stems': activity}, 'level': level}


# ---------------------------------------------------------------- 작업 큐
def worker():
    while True:
        jid, kind, arg = Q.get()
        d = JOBS / jid
        try:
            set_st(jid, state='running', stage='음원 가져오는 중', progress=0.02, error=None)
            src, meta = fetch(jid, arg) if kind == 'url' else arg
            set_st(jid, stage='오디오 변환 중', progress=0.1, title=meta['title'])
            wav = d / 'mix.wav'; to_wav(src, wav)
            stems, sr, names = separate(jid, wav)
            res = analyze(jid, stems, sr)
            res.update(meta); res['id'] = jid; res['stems'] = names
            (d / 'result.json').write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
            for p in [wav, src]:
                p.unlink(missing_ok=True)
            set_st(jid, state='done', stage='완료', progress=1.0, title=meta['title'], time=time.time())
        except Exception as e:
            traceback.print_exc()
            set_st(jid, state='error', error=f'{type(e).__name__}: {e}')


for p in JOBS.glob('*/status.json'):          # 재시작 시 이전 작업 목록 복구
    try:
        st = json.loads(p.read_text(encoding='utf-8'))
        if st.get('state') in ('running', 'queued'):
            st.update(state='error', error='서버가 중간에 꺼졌어요. 다시 분석해 주세요.')
        STATUS[p.parent.name] = st
    except Exception:
        pass
threading.Thread(target=worker, daemon=True).start()

# ---------------------------------------------------------------- 웹 서버
from fastapi import FastAPI, Form, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI()
ID = re.compile(r'^[0-9a-f]{12}$')


@app.get('/')
def home():
    return FileResponse(ROOT / 'index.html')


@app.post('/api/jobs')
async def create(url: str = Form(None), file: UploadFile = File(None), force: bool = Form(False)):
    if file is not None and file.filename:
        data = await file.read()
        jid = hashlib.sha1(data).hexdigest()[:12]
    elif url and url.strip():
        url = canon_url(url)
        jid = hashlib.sha1(url.encode()).hexdigest()[:12]
    else:
        raise HTTPException(400, 'URL이나 파일을 넣어 주세요')
    st = STATUS.get(jid, {})
    if not force and st.get('state') in ('queued', 'running', 'done'):
        return {'id': jid}
    d = JOBS / jid; d.mkdir(exist_ok=True)
    set_st(jid, state='queued', stage=f'대기 중 (앞에 {Q.qsize()}개)', progress=0, error=None)
    if file is not None and file.filename:
        ext = Path(file.filename).suffix or '.bin'
        src = d / f'src{ext}'; src.write_bytes(data)
        Q.put((jid, 'file', (src, {'title': Path(file.filename).stem, 'youtube': None, 'url': None})))
    else:
        Q.put((jid, 'url', url))
    return {'id': jid}


@app.get('/api/jobs')
def list_jobs():
    done = [s for s in STATUS.values() if s.get('state') == 'done']
    return sorted(done, key=lambda s: -s.get('time', 0))


@app.get('/api/jobs/{jid}')
def job(jid: str):
    if not ID.match(jid) or jid not in STATUS:
        raise HTTPException(404, '없는 작업이에요')
    st = dict(STATUS[jid])
    if st.get('state') == 'done':
        st['result'] = json.loads((JOBS / jid / 'result.json').read_text(encoding='utf-8'))
    return JSONResponse(st)


@app.delete('/api/jobs/{jid}')
def delete(jid: str):
    if not ID.match(jid) or STATUS.get(jid, {}).get('state') in ('queued', 'running'):
        raise HTTPException(400, '지울 수 없어요')
    STATUS.pop(jid, None); shutil.rmtree(JOBS / jid, ignore_errors=True)
    return {'ok': True}


app.mount('/files', StaticFiles(directory=JOBS), name='files')

if __name__ == '__main__':
    import uvicorn
    print('\n  코드 따기 스튜디오: http://127.0.0.1:8765  (끄기: Ctrl+C)\n')
    uvicorn.run(app, host='127.0.0.1', port=8765, log_level='warning')
