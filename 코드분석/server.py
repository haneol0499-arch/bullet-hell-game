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


_BP = {}


def transcribe(y, sr, fmin, fmax, onset=.5, frame=.3, min_ms=80):
    """Basic Pitch(Spotify)로 음 하나하나 받아 적기 → [{t,d,m,v}] (여러 음 동시 가능)"""
    import logging, tempfile, soundfile as sf
    logging.getLogger().setLevel(logging.ERROR)
    from basic_pitch.inference import predict, Model
    from basic_pitch import ICASSP_2022_MODEL_PATH
    if 'm' not in _BP:
        _BP['m'] = Model(ICASSP_2022_MODEL_PATH)
    fd, tmp = tempfile.mkstemp(suffix='.wav'); os.close(fd)
    try:
        sf.write(tmp, y.astype(np.float32), sr)
        _, _, ev = predict(tmp, _BP['m'], onset_threshold=onset, frame_threshold=frame, minimum_note_length=min_ms,
                           minimum_frequency=fmin, maximum_frequency=fmax, melodia_trick=True)
    finally:
        os.remove(tmp)
    out = [{'t': round(float(s), 3), 'd': round(float(e - s), 3), 'm': int(p), 'v': round(float(a), 2)}
           for s, e, p, a, _ in ev if e - s > .03]
    return sorted(out, key=lambda n: (n['t'], n['m']))


def mono(notes, f0m=None, hop_t=None):
    """동시에 한 음만: 거의 같이 시작한 음은 가장 낮은(근음) 것 하나, 겹치면 앞 음을 자름"""
    if notes:                                        # 여린 잔향·배음 오검출 제거
        mv = float(np.median([n['v'] for n in notes]))
        notes = [n for n in notes if n['v'] >= .45 * mv and not (n['d'] < .11 and n['v'] < .65 * mv)]
    groups = []
    for n in sorted(notes, key=lambda n: n['t']):
        if groups and n['t'] - groups[-1][0]['t'] < .045:
            groups[-1].append(n)
        else:
            groups.append([n])
    out = []
    for g in groups:
        vmax = max(x['v'] for x in g)
        n = dict(min([x for x in g if x['v'] >= .45 * vmax], key=lambda x: x['m']))
        if f0m is not None:                          # pyin과 옥타브 비교 (배음을 근음으로 착각하는 것 방지)
            a, b = int(n['t'] / hop_t), int((n['t'] + n['d']) / hop_t) + 1
            seg = f0m[a:b]; seg = seg[np.isfinite(seg)]
            if len(seg) >= 3:
                pm = int(np.round(np.median(seg)))
                if abs(pm - n['m']) in (12, 24):
                    n['m'] = pm
        if out and out[-1]['t'] + out[-1]['d'] > n['t']:
            out[-1]['d'] = round(n['t'] - out[-1]['t'], 3)
        out.append(n)
    return [n for n in out if n['d'] >= .04]


def ghosts(y, sr, notes, tol, thr, flat=None):
    """음정 없이 '틱' 하는 소리(뮤트·고스트 노트): 어택은 있는데 음이 안 잡힌 곳"""
    import librosa
    hop = 256
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    ons = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop, units='frames', delta=.15)
    if not len(ons):
        return []
    rmsf = librosa.feature.rms(y=y, hop_length=hop)[0]; ref = np.percentile(rmsf, 95) + 1e-9
    fl = librosa.feature.spectral_flatness(y=y, hop_length=hop)[0] if flat else None
    starts = np.array(sorted(n['t'] for n in notes)) if notes else np.zeros(0)
    emax = np.percentile(env[ons], 90) + 1e-9
    out = []
    for f in ons:
        t = f * hop / sr
        if len(starts) and np.min(np.abs(starts - t)) < tol:
            continue
        if env[f] < thr * emax or rmsf[min(f + 2, len(rmsf) - 1)] < .08 * ref:
            continue
        if fl is not None and np.mean(fl[f:f + 4]) < flat:
            continue
        out.append(round(float(t), 3))
    return out


def bsync(X, bounds, agg=np.median):          # 구간 [b_i, b_i+1) 별로 모으기 (항상 len(bounds)-1 칸)
    X = np.atleast_2d(X); n = X.shape[1]; out = np.zeros((X.shape[0], len(bounds) - 1))
    for i in range(len(bounds) - 1):
        a = min(max(0, int(bounds[i])), n - 1); b = min(max(a + 1, int(bounds[i + 1])), n)
        out[:, i] = agg(X[:, a:b], axis=1)
    return out


METERS = {'2/4': (2, 4), '3/4': (3, 4), '4/4': (4, 4), '6/8': (2, 3), '9/8': (3, 3), '12/8': (4, 3)}
meter_name = lambda M, sub: f'{M}/4' if sub == 4 else f'{M * 3}/8'


def analyze(jid, stems, sr0, force=None):
    import librosa
    SR, HOP, DH = 22050, 512, 256
    set_st(jid, stage='박자 분석 중', progress=0.58)
    S = {k: librosa.resample(v.astype(np.float32), orig_sr=sr0, target_sr=SR) for k, v in stems.items()}
    mix = sum(S.values()); dur = len(mix) / SR
    drums = S['drums']; harm = S['bass'] + S.get('guitar', 0) + S.get('piano', 0) + S['other']
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)) + 1e-12)
    z = lambda a: (a - a.mean()) / (a.std() + 1e-9)

    # ---- 프레임 단위 특징 (한 번만 계산)
    oenv = librosa.onset.onset_strength(y=drums if rms(drums) > .15 * rms(mix) else mix, sr=SR, hop_length=HOP)
    omix = librosa.onset.onset_strength(y=mix, sr=SR, hop_length=DH); omix = omix / (np.median(omix) + 1e-9)
    Dd = np.abs(librosa.stft(drums, n_fft=2048, hop_length=DH)); fq = librosa.fft_frequencies(sr=SR, n_fft=2048)
    BANDS = {'kick': (30, 120, .25), 'snare': (1500, 5000, .25), 'hat': (7000, 11000, .2)}
    ENV = {}
    for k, (lo, hi, _) in BANDS.items():
        e = Dd[(fq >= lo) & (fq < hi)].sum(0)
        le = np.log1p(100 * e / (np.percentile(e, 99) + 1e-9))
        on = np.maximum(0, np.diff(le, prepend=le[0]))
        ENV[k] = (on / (np.percentile(on, 99.5) + 1e-9), e / (e.max() + 1e-9))
    Cfr = librosa.feature.chroma_cqt(y=harm, sr=SR, hop_length=HOP, bins_per_octave=36)
    Cbfr = librosa.feature.chroma_cqt(y=S['bass'], sr=SR, hop_length=HOP, fmin=librosa.note_to_hz('E1'), n_octaves=4)
    hrfr = librosa.feature.rms(y=harm, hop_length=HOP)[0]; brfr = librosa.feature.rms(y=S['bass'], hop_length=HOP)[0]

    def at(env, hop, t, w):
        i = int(round(t * SR / hop)); return float(env[max(0, i - w):i + w + 1].max(initial=0))

    def fill(bt):                                  # 곡 처음~끝까지 박 격자 채우기
        per = float(np.median(np.diff(bt)))
        head = np.arange(bt[0] - per, -per * .5, -per)[::-1]; head = head[head >= 0]
        return np.concatenate([head, bt, np.arange(bt[-1] + per, dur, per)]), per

    def feats(bt, sub):                            # 박마다 화음 + 드럼 패턴
        nb = len(bt); per = float(np.median(np.diff(bt)))
        bounds = librosa.time_to_frames(np.append(bt, bt[-1] + per), sr=SR, hop_length=HOP)
        C = bsync(Cfr, bounds)
        Cn = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
        kick = np.array([at(ENV['kick'][0], DH, t, 2) for t in bt])
        nov = np.r_[0, 1 - (Cn[:, 1:] * Cn[:, :-1]).sum(0)]
        return {'bounds': bounds, 'C': C, 'Cn': Cn, 'acc': z(kick) + z(nov)}

    def contrast(acc, L):                          # L칸마다 강세가 얼마나 뚜렷하게 반복되나
        sc = [acc[p::L].mean() for p in range(L)]; p = int(np.argmax(sc)); return p, sc[p] - acc.mean()

    # ---- 1) 가장 촘촘한 규칙 박(보통 8분음표) 찾기
    ac = librosa.autocorrelate(omix - omix.mean(), max_size=int(2.0 * SR / DH)); ac = ac / (ac[0] + 1e-9)
    lag = np.arange(len(ac)) * DH / SR
    pk = [i for i in range(2, len(ac) - 1) if ac[i] > ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0]
    best = lambda lo, hi: max([i for i in pk if lo <= lag[i] <= hi], key=lambda i: ac[i], default=None)
    top = max(pk, key=lambda i: ac[i], default=None); i8 = best(.15, .45)
    if i8 is None or (top is not None and ac[i8] < .3 * ac[top]):
        ib = best(.3, .9); tau = lag[ib] / 2 if ib else .25
    else:
        tau = lag[i8]
    _, tf = librosa.beat.beat_track(onset_envelope=omix, sr=SR, hop_length=DH, bpm=60 / tau, tightness=400, units='frames')
    Tt = librosa.frames_to_time(tf, sr=SR, hop_length=DH)
    if len(Tt) < 24:
        Tt = np.arange(0, dur, tau)
    tau = float(np.median(np.diff(Tt))); nT = len(Tt)

    # ---- 2) 8분음표마다 드럼·화음 특징
    has_dr = rms(drums) > .15 * rms(mix)
    Dv = np.array([[at(ENV[k][0], DH, t, 2) for k in BANDS] for t in Tt])
    Dn = Dv / (np.linalg.norm(Dv, axis=1, keepdims=True) + 1e-9)
    tb = librosa.time_to_frames(np.append(Tt, Tt[-1] + tau), sr=SR, hop_length=HOP)
    Ct = bsync(Cfr, tb, np.mean); Ct = Ct / (np.linalg.norm(Ct, axis=0, keepdims=True) + 1e-9)
    novT = np.r_[0, 1 - (Ct[:, 1:] * Ct[:, :-1]).sum(0)]
    dacc = Dv[:, 0] + Dv[:, 1] if has_dr else np.array([at(omix, DH, t, 2) for t in Tt])
    accT = z(Dv[:, 0] if has_dr else dacc) + z(novT)

    def score(L):                                  # L개(8분음표)마다 패턴이 반복되는 정도
        if L >= nT // 3:
            return -9.
        r = float(np.corrcoef(dacc[:-L], dacc[L:])[0, 1]) if dacc.std() > 0 else 0.
        d = float((Dn[:-L] * Dn[L:]).sum(1).mean()) if has_dr else 0.
        return d + r + contrast(accT, L)[1]

    # ---- 3) 마디 길이 + 박 묶음(2개씩 = x/4, 3개씩 = x/8)
    SC = {L: score(L) for L in (4, 6, 8, 9, 12)}
    if force in METERS:
        M, sub = METERS[force]; k = 2 if sub == 4 else 3; L = M * k
        info = {'forced': force}
    else:
        fam = {4: max(SC[4], SC[8]), 6: max(SC[6], SC[12]), 9: SC[9] - .15}
        f = max(fam, key=fam.get)
        if f == 4:
            L = 4 if SC[4] > SC[8] + .3 else 8
        elif f == 9:
            L = 9
        else:
            L = 12 if SC[12] > SC[6] + .6 else 6
        p, _ = contrast(accT, L)
        pr = np.array([dacc[(p + j)::L].mean() for j in range(L)])
        if L in (6, 12):
            two = pr[[j for j in (2, 4, 8, 10) if j < L]].mean(); three = pr[[j for j in (3, 9) if j < L]].mean()
            k = 3 if three > two else 2
            if k == 2 and L == 12:
                L = 6                                # 3/4 두 마디로 봄
        else:
            k = 3 if L == 9 else 2
        sub = 4 if k == 2 else 3; M = L // k
        info = {'scores': {str(a): round(b, 3) for a, b in SC.items()}}
    p, _ = contrast(accT, L)
    q = p % k
    bt = Tt[q::k]                                   # 박 = 8분음표 2개(x/4) 또는 3개(x/8)
    ph_b = ((p - q) // k) % M
    bt_full, per = fill(bt); nhead = int(np.searchsorted(bt_full, bt[0] - 1e-6))
    bt = bt_full; phase = (ph_b + nhead) % M
    tempo = 60 / per
    info['eighth_bpm'] = round(60 / tau, 1)
    nb = len(bt)
    F = feats(bt, sub)
    sync = lambda X, agg=np.median: bsync(X, F['bounds'], agg)

    # ---- 드럼 (킥/스네어/하이햇) → 박 + 세분 칸에 맞추기
    set_st(jid, stage='드럼 분석 중', progress=0.64)
    hits = []
    for k, (lo, hi, dl) in BANDS.items():
        env, lev = ENV[k]
        for p in librosa.util.peak_pick(env, pre_max=3, post_max=3, pre_avg=10, post_avg=10, delta=dl, wait=6):
            if lev[p] < .04:
                continue
            t = p * DH / SR; i = int(np.searchsorted(bt, t, 'right') - 1)
            if i < 0:
                continue
            pl = (bt[i + 1] - bt[i]) if i + 1 < nb else per
            s = int(round((t - bt[i]) / pl * sub))
            if s >= sub:
                i, s = i + 1, 0
            if i >= nb:
                continue
            hits.append({'t': round(t, 3), 'k': k, 'i': i, 's': s, 'v': round(float(min(1, env[p])), 2)})
    uniq = {}
    for h in hits:
        key = (h['k'], h['i'], h['s'])
        if key not in uniq or uniq[key]['v'] < h['v']:
            uniq[key] = h
    hits = sorted(uniq.values(), key=lambda h: h['t'])

    # ---- 기타를 친 위치 (TAB용) → 박 + 세분 칸
    def quant(t):
        i = int(np.searchsorted(bt, t, 'right') - 1)
        if i < 0:
            return None
        pl = (bt[i + 1] - bt[i]) if i + 1 < nb else per
        s = int(round((t - bt[i]) / pl * sub))
        if s >= sub:
            i, s = i + 1, 0
        return None if i >= nb else (i, s)
    strum = []
    if 'guitar' in S and rms(S['guitar']) > .05 * rms(mix):
        og = librosa.onset.onset_detect(y=S['guitar'], sr=SR, hop_length=DH, units='time', delta=.1)
        strum = [list(x) for x in sorted({quant(t) for t in og} - {None})]

    # ---- 코드
    set_st(jid, stage='코드 분석 중', progress=0.70)
    C, Cn = F['C'], F['Cn']
    Cb = sync(Cbfr); hr = sync(hrfr, np.mean)[0]; br = sync(brfr, np.mean)[0]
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
            E[i, roots == bpc[i]] += .1
        if silent[i]:
            E[i] = 0
    K = len(T); dp = E[0].copy(); back = np.zeros((nb, K), dtype=np.int16)
    for i in range(1, nb):
        q = (i - phase) % M
        lam = .15 * (.4 if q == 0 else .75 if (M % 2 == 0 and q == M // 2) else 1.3)
        b = int(dp.argmax()); sw = dp[b] - lam
        back[i] = np.where(dp >= sw, np.arange(K), b)
        dp = np.maximum(dp, sw) + E[i]
    path = np.zeros(nb, dtype=int); path[-1] = int(dp.argmax())
    for i in range(nb - 1, 0, -1):
        path[i - 1] = back[i][path[i]]
    chords = [None if silent[i] else [int(T[path[i]][0]), T[path[i]][1]] for i in range(nb)]
    meter = {'M': M, 'sub': sub, 'name': meter_name(M, sub), **info}
    acc = [round(float(x), 2) for x in F['acc']]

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
    bass_notes, f0m = to_notes(f0, vf, gr > .12 * np.percentile(gr, 95), BH / BS, on, .06)
    bass_ghost = []
    if rms(S['bass']) > .03 * rms(mix):
        set_st(jid, stage='베이스 음 받아 적는 중 (Basic Pitch)', progress=0.78)
        try:
            bp = transcribe(yb, BS, 28, 420, onset=.45, frame=.3, min_ms=60)
            bpm_ = mono(bp, f0m, BH / BS)
            if len(bpm_) >= .5 * len(bass_notes):
                bass_notes = bpm_
        except Exception:
            traceback.print_exc()
        bass_notes = mono([{**n, 'v': n.get('v', 1)} for n in bass_notes])   # 어떤 경우든 한 번에 한 음
        bass_ghost = ghosts(yb, BS, bass_notes, .08, .5)
    else:
        bass_notes = []

    # ---- 기타 음 (여러 음 동시) + 고스트 노트
    guitar = {'notes': [], 'ghost': []}
    if 'guitar' in S and rms(S['guitar']) > .05 * rms(mix):
        set_st(jid, stage='기타 음 받아 적는 중 (Basic Pitch)', progress=0.81)
        try:
            gn = transcribe(S['guitar'], SR, 75, 1400, onset=.5, frame=.3, min_ms=70)
            guitar['notes'] = [n for n in gn if 40 <= n['m'] <= 88]
        except Exception:
            traceback.print_exc()
        guitar['ghost'] = ghosts(S['guitar'], SR, guitar['notes'], .06, .45, flat=.12)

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
            'meter': meter, 'acc': acc, 'strum': strum,
            'beats': [round(float(t), 3) for t in bt], 'chords': chords, 'drums': hits,
            'bass': {'notes': bass_notes, 'ghost': bass_ghost}, 'guitar': guitar, 'vocals': vocal, 'parts': parts,
            'activity': {'hop': .25, 'stems': activity}, 'level': level}


# ---------------------------------------------------------------- 작업 큐
def load_stems(jid, names):
    import soundfile as sf
    stems, sr = {}, 44100
    for k in names:
        a, sr = sf.read(str(JOBS / jid / f'{k}.flac'), dtype='float32', always_2d=True)
        stems[k] = a.mean(1)
    return stems, sr


def worker():
    while True:
        jid, kind, arg = Q.get()
        d = JOBS / jid
        try:
            if kind == 'meter':                      # 박자만 다시 분석 (악기 분리는 재사용)
                old = json.loads((d / 'result.json').read_text(encoding='utf-8'))
                set_st(jid, state='running', stage='박자 다시 분석 중', progress=0.55, error=None)
                stems, sr = load_stems(jid, old['stems'])
                res = analyze(jid, stems, sr, force=arg)
                for k in ('title', 'youtube', 'url', 'id', 'stems'):
                    res[k] = old.get(k)
            else:
                set_st(jid, state='running', stage='음원 가져오는 중', progress=0.02, error=None)
                src, meta = fetch(jid, arg) if kind == 'url' else arg
                set_st(jid, stage='오디오 변환 중', progress=0.1, title=meta['title'])
                wav = d / 'mix.wav'; to_wav(src, wav)
                stems, sr, names = separate(jid, wav)
                res = analyze(jid, stems, sr)
                res.update(meta); res['id'] = jid; res['stems'] = names
                for p in [wav, src]:
                    p.unlink(missing_ok=True)
            (d / 'result.json').write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
            set_st(jid, state='done', stage='완료', progress=1.0, title=res['title'], time=time.time())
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

# ---- 인터넷 주소(Cloudflare 터널)로 들어온 사람만 비밀번호 확인. 이 PC에서 직접 열면 그대로 통과
import hmac, secrets
from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse
PWF = ROOT / 'password.txt'
if not PWF.exists():
    PWF.write_text(''.join(secrets.choice('abcdefghjkmnpqrstuvwxyz23456789') for _ in range(8)), encoding='utf-8')
PASSWORD = PWF.read_text(encoding='utf-8').strip()
TOKEN = hmac.new(PASSWORD.encode(), b'chord-studio-login', 'sha256').hexdigest()
FAILS = {}
LOGIN_HTML = '''<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>코드 따기 스튜디오 · 로그인</title><style>body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#0e1017;color:#eef0f6;font-family:"Malgun Gothic",system-ui,sans-serif}
form{background:#171b27;border:1px solid #262c3c;border-radius:14px;padding:26px;width:min(92vw,340px)}h1{font-size:1.2rem;margin:0 0 14px}
input{width:100%;box-sizing:border-box;background:#0b0d14;color:#eef0f6;border:1px solid #262c3c;border-radius:9px;padding:11px;font:inherit;margin-bottom:10px}
button{width:100%;font:inherit;font-weight:700;border:0;border-radius:9px;padding:11px;background:#ffb703;color:#111;cursor:pointer}p{color:#ff7b7b;font-size:.85rem;margin:0 0 10px}</style></head>
<body><form method="post" action="/login"><h1>🎸 코드 따기 스튜디오</h1>{MSG}<input type="password" name="password" placeholder="비밀번호" autofocus autocomplete="current-password"><button>들어가기</button></form></body></html>'''


def remote(req):
    return 'cf-connecting-ip' in req.headers or 'cf-ray' in req.headers


@app.middleware('http')
async def guard(req: Request, call_next):
    if not remote(req) or req.url.path == '/login' or hmac.compare_digest(req.cookies.get('cs', ''), TOKEN):
        return await call_next(req)
    if req.url.path.startswith(('/api', '/files')):
        return JSONResponse({'detail': '로그인이 필요해요'}, status_code=401)
    return HTMLResponse(LOGIN_HTML.replace("{MSG}", ""))


@app.post('/login')
async def login(req: Request, password: str = Form('')):
    ip = req.headers.get('cf-connecting-ip', 'local'); now = time.time()
    f = [t for t in FAILS.get(ip, []) if now - t < 600]
    if len(f) >= 8:
        return HTMLResponse(LOGIN_HTML.replace("{MSG}", '<p>여러 번 틀려서 10분 동안 막혔어요.</p>'), status_code=429)
    if not hmac.compare_digest(password.strip().encode(), PASSWORD.encode()):
        FAILS[ip] = f + [now]; time.sleep(1)
        return HTMLResponse(LOGIN_HTML.replace("{MSG}", '<p>비밀번호가 달라요.</p>'), status_code=401)
    FAILS.pop(ip, None)
    r = RedirectResponse('/', status_code=303)
    r.set_cookie('cs', TOKEN, max_age=60 * 60 * 24 * 30, httponly=True, samesite='lax', secure=remote(req))
    return r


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


@app.post('/api/jobs/{jid}/meter')
def remeter(jid: str, meter: str = Form('auto')):
    if not ID.match(jid) or STATUS.get(jid, {}).get('state') != 'done':
        raise HTTPException(400, '분석이 끝난 곡만 바꿀 수 있어요')
    set_st(jid, state='queued', stage='박자 다시 분석 대기 중', progress=0.5)
    Q.put((jid, 'meter', meter if meter in METERS else None))
    return {'id': jid}


@app.delete('/api/jobs/{jid}')
def delete(jid: str):
    if not ID.match(jid) or STATUS.get(jid, {}).get('state') in ('queued', 'running'):
        raise HTTPException(400, '지울 수 없어요')
    STATUS.pop(jid, None); shutil.rmtree(JOBS / jid, ignore_errors=True)
    return {'ok': True}


app.mount('/files', StaticFiles(directory=JOBS), name='files')
app.mount('/lib', StaticFiles(directory=ROOT / 'lib'), name='lib')

if __name__ == '__main__':
    import uvicorn
    print('\n  코드 따기 스튜디오: http://127.0.0.1:8765  (끄기: Ctrl+C)\n')
    uvicorn.run(app, host='127.0.0.1', port=8765, log_level='warning')
