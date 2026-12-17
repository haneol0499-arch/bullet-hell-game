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

    def subdiv(bt):                                # 한 박 안에서 소리가 나는 위치: 1/3·2/3 vs 1/2·1/4
        m = {}
        for f in (.25, 1 / 3, .5, 2 / 3, .75):
            m[f] = np.mean([at(omix, DH, bt[i] + f * (bt[i + 1] - bt[i]), 1) for i in range(len(bt) - 1)])
        return (m[1 / 3] + m[2 / 3]) / 2, m[.5], (m[.25] + m[.75]) / 2

    def feats(bt, sub):                            # 박마다 화음 + 드럼 패턴
        nb = len(bt); per = float(np.median(np.diff(bt)))
        bounds = librosa.time_to_frames(np.append(bt, bt[-1] + per), sr=SR, hop_length=HOP)
        C = librosa.util.sync(Cfr, bounds, aggregate=np.median)[:, 1:nb + 1]
        Cn = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
        P = np.zeros((nb, 3 * sub))
        for i in range(nb):
            d = (bt[i + 1] - bt[i]) if i + 1 < nb else per
            for j in range(sub):
                for b, k in enumerate(BANDS):
                    P[i, b * sub + j] = at(ENV[k][0], DH, bt[i] + j * d / sub, 2)
        Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
        nov = np.r_[0, 1 - (Cn[:, 1:] * Cn[:, :-1]).sum(0)]
        acc = z(P[:, 0]) + z(nov)                  # 킥 + 화음 바뀜 = 마디 첫 박 후보
        return {'bt': bt, 'bounds': bounds, 'C': C, 'Cn': Cn, 'Pn': Pn, 'acc': acc}

    def sim(F, L):                                 # L박 떨어진 박끼리 얼마나 닮았나
        n = F['Cn'].shape[1]
        if L >= n - 4:
            return 0.
        return float((F['Cn'][:, :-L] * F['Cn'][:, L:]).sum(0).mean() + (F['Pn'][:-L] * F['Pn'][L:]).sum(1).mean())

    def phase_of(acc, M):
        sc = [acc[p::M].mean() for p in range(M)]; p = int(np.argmax(sc)); return p, sc[p] - acc.mean()

    # ---- 박 찾기
    tempo0, bf = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP, units='frames')
    tempo0 = float(np.atleast_1d(tempo0)[0]) or 120.0
    bt0 = librosa.frames_to_time(bf, sr=SR, hop_length=HOP)
    if len(bt0) < 8:
        bt0 = np.arange(0, dur, 60 / tempo0)
    tri, half, quar = subdiv(bt0)
    compound = tri > 1.25 * max(half, quar)
    tp0 = 60 / float(np.median(np.diff(bt0)))
    bt, info = bt0, {}

    def regroup3():                                # 8분음표를 박으로 잡았을 때 → 3개씩 묶어 점4분음표 박으로
        F = feats(fill(bt0)[0], 4); p, _ = phase_of(F['acc'], 3)
        k = int(np.argmin(np.abs(bt0 - F['bt'][p])))
        return bt0[k % 3::3]

    if force in METERS:
        M, sub = METERS[force]
        if sub == 3 and not compound:
            bt = regroup3()
        info['forced'] = force
    elif compound:
        sub = 3; F = feats(fill(bt0)[0], 3)
        s2, s3, s4 = sim(F, 2) + sim(F, 4), sim(F, 3) + sim(F, 6), sim(F, 4) + sim(F, 8)
        if s3 > s2 + .15:
            M = 3
        else:
            M = 4 if (s4 - s2 > .08 or tp0 < 80) else 2
        info['scores'] = {'2': round(s2, 3), '3': round(s3, 3), '4': round(s4, 3)}
    else:
        sub = 4; F = feats(fill(bt0)[0], 4)
        s3 = sim(F, 3) + sim(F, 6) + phase_of(F['acc'], 3)[1]
        s4 = sim(F, 4) + sim(F, 8) + phase_of(F['acc'], 4)[1]
        info['scores'] = {'3': round(s3, 3), '4': round(s4, 3)}
        if s3 > s4 + .05:
            if sim(F, 6) > sim(F, 3) + .08 and tp0 >= 130:   # 빠른 3박 = 사실은 6/8을 8분음표로 센 것
                bt, M, sub = regroup3(), 2, 3
            else:
                M = 3
        else:
            M = 4
    info.update(tri=round(float(tri), 2), half=round(float(half), 2), quarter=round(float(quar), 2))

    bt, per = fill(bt)
    tempo = 60 / float(np.median(np.diff(bt)))
    nb = len(bt)
    F = feats(bt, sub)
    phase, _ = phase_of(F['acc'], M)
    sync = lambda X, agg=np.median: librosa.util.sync(np.atleast_2d(X), F['bounds'], aggregate=agg)[:, 1:nb + 1]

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
            'meter': meter, 'acc': acc,
            'beats': [round(float(t), 3) for t in bt], 'chords': chords, 'drums': hits,
            'bass': {'notes': bass_notes}, 'vocals': vocal, 'parts': parts,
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

if __name__ == '__main__':
    import uvicorn
    print('\n  코드 따기 스튜디오: http://127.0.0.1:8765  (끄기: Ctrl+C)\n')
    uvicorn.run(app, host='127.0.0.1', port=8765, log_level='warning')
