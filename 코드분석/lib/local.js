// 코드 따기 스튜디오 — 브라우저 전용 분석 (서버 없이 이 기기에서)
// 음악 파일 → 박(BPM)·박자·코드·조성·드럼·베이스 음.  결과 형식은 서버(server.py)와 같아서 화면을 그대로 씀
(function () {
  const SR = 22050, MAX_SEC = 600;
  const TYPES = [['', [0, 4, 7], 0], ['m', [0, 3, 7], 0], ['7', [0, 4, 7, 10], .07], ['m7', [0, 3, 7, 10], .07],
    ['maj7', [0, 4, 7, 11], .09], ['dim', [0, 3, 6], .10], ['sus4', [0, 5, 7], .10]];
  const TW = [1, .85, .9, .6];
  const KMAJ = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
  const KMIN = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
  const METERS = { '2/4': [2, 4], '3/4': [3, 4], '4/4': [4, 4], '6/8': [2, 3], '9/8': [3, 3], '12/8': [4, 3] };
  const tick = () => new Promise(r => setTimeout(r, 0));

  // ---- 작은 도구들
  function makeFFT(n) {
    const rev = new Uint32Array(n), cos = new Float32Array(n / 2), sin = new Float32Array(n / 2);
    for (let i = 0, j = 0; i < n; i++) { rev[i] = j; let b = n >> 1; while (j & b) { j ^= b; b >>= 1 } j |= b }
    for (let k = 0; k < n / 2; k++) { cos[k] = Math.cos(-2 * Math.PI * k / n); sin[k] = Math.sin(-2 * Math.PI * k / n) }
    return (re, im) => {
      for (let i = 0; i < n; i++) { const j = rev[i]; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t } }
      for (let len = 2; len <= n; len <<= 1) {
        const h = len >> 1, st = n / len;
        for (let i = 0; i < n; i += len) for (let k = 0; k < h; k++) {
          const p = i + k, q = p + h, c = cos[k * st], s = sin[k * st], tr = re[q] * c - im[q] * s, ti = re[q] * s + im[q] * c;
          re[q] = re[p] - tr; im[q] = im[p] - ti; re[p] += tr; im[p] += ti
        }
      }
    }
  }
  const hann = n => Float32Array.from({ length: n }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / n));
  const mean = a => { let s = 0; for (const x of a) s += x; return a.length ? s / a.length : 0 };
  const pct = (a, p) => { const b = Float32Array.from(a).sort(); return b.length ? b[Math.min(b.length - 1, Math.floor(p / 100 * b.length))] : 0 };
  const zs = a => { const m = mean(a); let v = 0; for (const x of a) v += (x - m) ** 2; v = Math.sqrt(v / Math.max(1, a.length)) + 1e-9; return a.map(x => (x - m) / v) };
  const corr = (a, b) => { const ma = mean(a), mb = mean(b); let n = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { n += (a[i] - ma) * (b[i] - mb); x += (a[i] - ma) ** 2; y += (b[i] - mb) ** 2 } return x && y ? n / Math.sqrt(x * y) : 0 };

  // ---- 1) 소리 읽기 (22050Hz 모노)
  async function decode(file) {
    const ab = await file.arrayBuffer(), keep = ab.slice(0);
    const buf = await new OfflineAudioContext(1, 1, SR).decodeAudioData(ab);
    const n = Math.min(buf.length, MAX_SEC * SR), y = new Float32Array(n);
    for (let c = 0; c < buf.numberOfChannels; c++) { const d = buf.getChannelData(c); for (let i = 0; i < n; i++) y[i] += d[i] / buf.numberOfChannels }
    return { y, ab: keep, title: file.name.replace(/\.[^.]+$/, '') }
  }

  // ---- 2) 프레임 특징: 어택(onset) · 드럼 대역 · 화음(chroma) · 베이스 chroma · 음량
  async function features(y, prog) {
    const N = 1024, H = 512, nF = Math.max(1, Math.floor((y.length - N) / H) + 1), fft = makeFFT(N), w = hann(N);
    const re = new Float32Array(N), im = new Float32Array(N), K = N / 2 + 1;
    let prev = new Float32Array(K), cur = new Float32Array(K);
    const flux = new Float32Array(nF), hflux = new Float32Array(nF), rms = new Float32Array(nF);
    const BANDS = { kick: [30, 120], snare: [1500, 5000], hat: [7000, 11000] }, bandE = {};
    for (const k in BANDS) bandE[k] = new Float32Array(nF);
    const bin = f => Math.round(f * N / SR);
    for (let f = 0; f < nF; f++) {
      const o = f * H; let e = 0;
      for (let i = 0; i < N; i++) { const v = y[o + i] || 0; re[i] = v * w[i]; im[i] = 0; e += v * v }
      rms[f] = Math.sqrt(e / N); fft(re, im);
      let fl = 0, hf = 0;
      for (let k = 0; k < K; k++) { const m = Math.hypot(re[k], im[k]); cur[k] = Math.log1p(50 * m); const d = cur[k] - prev[k]; if (d > 0) { fl += d; if (k >= 7 && k <= 140) hf += d } }
      flux[f] = fl; hflux[f] = hf;
      for (const k in BANDS) { let s = 0; for (let b = bin(BANDS[k][0]); b <= bin(BANDS[k][1]); b++) s += re[b] * re[b] + im[b] * im[b]; bandE[k][f] = s }
      [prev, cur] = [cur, prev];
      if (f % 800 == 0) { prog(.05 + .25 * f / nF); await tick() }
    }
    // 화음용: 긴 창(4096)으로 음 높이 구분
    const N2 = 4096, H2 = 2048, nC = Math.max(1, Math.floor((y.length - N2) / H2) + 1), fft2 = makeFFT(N2), w2 = hann(N2);
    const r2 = new Float32Array(N2), i2 = new Float32Array(N2), K2 = N2 / 2;
    const pcw = [], bpcw = [];
    for (let k = 1; k < K2; k++) {
      const fq = k * SR / N2, m = 69 + 12 * Math.log2(fq / 440), d = m - Math.round(m), g = Math.exp(-d * d / (2 * .16 * .16)), pc = ((Math.round(m) % 12) + 12) % 12;
      if (fq >= 80 && fq <= 2000) pcw.push([k, pc, g]);
      if (fq >= 30 && fq <= 250) bpcw.push([k, pc, g]);
    }
    const chroma = new Float32Array(nC * 12), bchroma = new Float32Array(nC * 12), crms = new Float32Array(nC), brms = new Float32Array(nC);
    for (let f = 0; f < nC; f++) {
      const o = f * H2;
      for (let i = 0; i < N2; i++) { r2[i] = (y[o + i] || 0) * w2[i]; i2[i] = 0 }
      fft2(r2, i2);
      let hs = 0, bs = 0;
      for (const [k, pc, g] of pcw) { const m = Math.sqrt(Math.hypot(r2[k], i2[k])); chroma[f * 12 + pc] += g * m; hs += m * m }
      for (const [k, pc, g] of bpcw) { const m = Math.hypot(r2[k], i2[k]); bchroma[f * 12 + pc] += g * m; bs += m * m }
      crms[f] = Math.sqrt(hs); brms[f] = Math.sqrt(bs);
      if (f % 200 == 0) { prog(.3 + .15 * f / nC); await tick() }
    }
    const ENV = {};
    for (const k in BANDS) {
      const e = bandE[k], p99 = pct(e, 99) + 1e-12, le = e.map(x => Math.log1p(100 * x / p99)), on = new Float32Array(nF);
      for (let f = 1; f < nF; f++) on[f] = Math.max(0, le[f] - le[f - 1]);
      const p = pct(on, 99.5) + 1e-9, emax = Math.max(...e) + 1e-12;
      ENV[k] = [on.map(x => x / p), e.map(x => x / emax)]
    }
    return { nF, H, flux, hflux, rms, ENV, nC, H2, chroma, bchroma, crms, brms, dur: y.length / SR }
  }

  // ---- 3) 박 추적 (Ellis 동적계획법)
  function beats(F) {
    const fps = SR / F.H, o = Float32Array.from(F.flux), n = o.length;
    // 지역 평균 빼서 어택만
    const sm = new Float32Array(n); let acc = 0; const W = 8;
    for (let i = 0; i < n; i++) { acc += o[i]; if (i > 2 * W) acc -= o[i - 2 * W - 1]; sm[i] = acc / Math.min(i + 1, 2 * W + 1) }
    for (let i = 0; i < n; i++) o[i] = Math.max(0, o[i] - sm[Math.min(n - 1, i + W)]);
    const sd = Math.sqrt(mean(o.map(x => x * x))) + 1e-9; for (let i = 0; i < n; i++) o[i] /= sd;
    // 템포: 자기상관 × 사람이 느끼는 템포 가중(120BPM 근처)
    let best = 0, P = Math.round(.5 * fps);
    for (let L = Math.round(.25 * fps); L <= Math.round(1.5 * fps); L++) {
      let s = 0; for (let i = L; i < n; i++) s += o[i] * o[i - L]; s /= (n - L);
      const wgt = Math.exp(-.5 * (Math.log2(L / fps / .5) / 1.0) ** 2), v = s * wgt;
      if (v > best) { best = v; P = L }
    }
    // 동적계획법
    const score = new Float32Array(n), back = new Int32Array(n).fill(-1), a = 100;
    for (let t = 0; t < n; t++) {
      let bv = -1e9, bi = -1;
      for (let d = Math.round(P / 2); d <= 2 * P; d++) { const p = t - d; if (p < 0) break; const v = score[p] - a * Math.log(d / P) ** 2; if (v > bv) { bv = v; bi = p } }
      score[t] = o[t] + (bi >= 0 ? Math.max(0, bv) : 0); back[t] = bv > 0 ? bi : -1
    }
    let t = n - 1, mx = -1e9; for (let i = Math.max(0, n - P); i < n; i++) if (score[i] > mx) { mx = score[i]; t = i }
    const bt = []; while (t >= 0) { bt.push(t / fps); t = back[t] } bt.reverse();
    if (bt.length < 8) { const per = P / fps; bt.length = 0; for (let x = 0; x < F.dur; x += per) bt.push(x) }
    // 곡 처음~끝까지 채우기
    const d = bt.slice(1).map((x, i) => x - bt[i]).sort((a, b) => a - b), per = d[d.length >> 1] || P / fps;
    const head = []; for (let x = bt[0] - per; x > -per * .5; x -= per) if (x >= 0) head.unshift(x);
    const tail = []; for (let x = bt[bt.length - 1] + per; x < F.dur; x += per) tail.push(x);
    return { bt: head.concat(bt, tail), per, o, fps }
  }

  function at(env, fps, t, w) { const i = Math.round(t * fps); let m = 0; for (let k = Math.max(0, i - w); k <= Math.min(env.length - 1, i + w); k++) m = Math.max(m, env[k]); return m }

  // ---- 4) 분석 본체
  function analyze(F, force, bassNotes, title) {
    const B = beats(F), fps = B.fps; let bt = B.bt, per = B.per; const nb0 = bt.length;
    // 박 하나를 2로 나누나(x/4) 3으로 나누나(x/8)
    let s2 = 0, s3 = 0, s4 = 0;
    for (let i = 0; i + 1 < nb0; i++) {
      const L = bt[i + 1] - bt[i], g = f => at(B.o, fps, bt[i] + f * L, 1);
      s2 += g(1 / 2); s3 += (g(1 / 3) + g(2 / 3)) / 2; s4 += (g(1 / 4) + g(3 / 4)) / 2
    }
    let sub = s3 > 1.15 * s2 && s3 > 1.15 * s4 ? 3 : 4;
    // 박마다 화음
    const fpsC = SR / F.H2, nb = bt.length;
    const C = [], Cb = [], hr = [], br = [];
    for (let i = 0; i < nb; i++) {
      const a = Math.floor(bt[i] * fpsC), b = Math.max(a + 1, Math.floor((i + 1 < nb ? bt[i + 1] : bt[i] + per) * fpsC));
      const c = new Float32Array(12), cb = new Float32Array(12); let h = 0, bb = 0, n = 0;
      for (let f = a; f < Math.min(b, F.nC); f++) { for (let p = 0; p < 12; p++) { c[p] += F.chroma[f * 12 + p]; cb[p] += F.bchroma[f * 12 + p] } h += F.crms[f]; bb += F.brms[f]; n++ }
      C.push(c); Cb.push(cb); hr.push(n ? h / n : 0); br.push(n ? bb / n : 0)
    }
    const Cn = C.map(c => { const s = Math.hypot(...c) + 1e-9; return c.map(x => x / s) });
    const nov = Cn.map((c, i) => i ? 1 - c.reduce((s, x, p) => s + x * Cn[i - 1][p], 0) : 0);
    const kick = bt.map(t => at(F.ENV.kick[0], fps, t, 2));
    const acc = (() => { const a = zs(kick), b = zs(nov); return a.map((x, i) => x + b[i]) })();
    const contrast = (L) => { const sc = []; for (let p = 0; p < L; p++) { let s = 0, n = 0; for (let i = p; i < acc.length; i += L) { s += acc[i]; n++ } sc.push(s / n) } const p = sc.indexOf(Math.max(...sc)); return [p, sc[p] - mean(acc)] };
    let M, info;
    if (METERS[force]) { [M, sub] = METERS[force]; info = { forced: force } }
    else {
      if (sub == 4) { const c3 = contrast(3)[1], c4 = contrast(4)[1]; const k3 = corr(kick.slice(0, -3), kick.slice(3)), k4 = corr(kick.slice(0, -4), kick.slice(4)); M = c3 + k3 > c4 + k4 + .25 ? 3 : 4 }
      else M = 2;
      info = { scores: { sub2: +s2.toFixed(1), sub3: +s3.toFixed(1), sub4: +s4.toFixed(1) } }
    }
    const phase = contrast(M)[0];
    // 코드 (Viterbi)
    const T = [];
    for (let r = 0; r < 12; r++) for (const [s, iv, b] of TYPES) { const v = new Float32Array(12); iv.forEach((x, k) => v[(r + x) % 12] = TW[k]); const nv = Math.hypot(...v); T.push([r, s, v.map(x => x / nv), b]) }
    const hp = pct(hr, 90), bp = pct(br, 90), K = T.length;
    const E = Cn.map((c, i) => {
      const silent = hr[i] < .1 * hp, bpc = Cb[i].indexOf(Math.max(...Cb[i])), bact = br[i] > .15 * bp;
      return T.map(([r, s, v, b]) => silent ? 0 : v.reduce((a, x, p) => a + x * c[p], 0) - b + (bact && r == bpc ? .1 : 0))
    });
    let dp = E[0].slice(); const back = [];
    for (let i = 1; i < nb; i++) {
      const q = ((i - phase) % M + M) % M, lam = .15 * (q == 0 ? .4 : (M % 2 == 0 && q == M / 2) ? .75 : 1.3);
      let b = 0; for (let k = 1; k < K; k++) if (dp[k] > dp[b]) b = k;
      const sw = dp[b] - lam, bk = new Int16Array(K), nd = new Float32Array(K);
      for (let k = 0; k < K; k++) { if (dp[k] >= sw) { bk[k] = k; nd[k] = dp[k] + E[i][k] } else { bk[k] = b; nd[k] = sw + E[i][k] } }
      back.push(bk); dp = nd
    }
    const path = new Array(nb); let k = 0; for (let j = 1; j < K; j++) if (dp[j] > dp[k]) k = j; path[nb - 1] = k;
    for (let i = nb - 1; i > 0; i--) path[i - 1] = back[i - 1][path[i]];
    const chords = path.map((k, i) => hr[i] < .1 * hp ? null : [T[k][0], T[k][1]]);
    // 조성
    const prof = new Array(12).fill(0); C.forEach((c, i) => c.forEach((x, p) => prof[p] += x * hr[i]));
    // 조성 = 코드들이 그 조의 기본 화음에 얼마나 들어맞나 + 으뜸화음 비중 + 음 분포
    const simp = c => [c[0], c[1].startsWith('m') && c[1] != 'maj7' ? 'm' : c[1] == 'dim' ? 'dim' : ''];
    const DIA = { major: [[0, ''], [2, 'm'], [4, 'm'], [5, ''], [7, ''], [9, 'm'], [11, 'dim']], minor: [[0, 'm'], [2, 'dim'], [3, ''], [5, 'm'], [7, 'm'], [7, ''], [8, ''], [10, '']] };
    const cs = chords.filter(Boolean).map(simp), first = cs[0], last = cs[cs.length - 1];
    let kb = [-9, 0, 'major'];
    for (let r = 0; r < 12; r++) for (const [pf, md] of [[KMAJ, 'major'], [KMIN, 'minor']]) {
      const dia = DIA[md].map(([x, t]) => ((x + r) % 12) + t), ton = r + (md == 'minor' ? 'm' : ''), is = c => c && c[0] + c[1] == ton;
      const fit = cs.length ? cs.filter(c => dia.includes(c[0] + c[1])).length / cs.length : 0;
      const tshare = cs.length ? cs.filter(is).length / cs.length : 0;
      const sc = fit + .5 * tshare + .15 * is(first) + .15 * is(last) + .2 * corr(pf.map((_, p) => pf[(p - r + 12) % 12]), prof);
      if (sc > kb[0]) kb = [sc, r, md]
    }
    // 드럼 → 박 + 세분 칸
    const quant = t => { let lo = 0, hi = nb - 1; if (t < bt[0] - .1) return null; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (bt[m] <= t) lo = m; else hi = m - 1 } let i = lo; const pl = i + 1 < nb ? bt[i + 1] - bt[i] : per; let s = Math.round((t - bt[i]) / pl * sub); if (s >= sub) { i++; s = 0 } return i < nb ? [i, s] : null };
    const peaks = (env, delta, wait, lev) => { const out = []; let last = -99; for (let f = 3; f < env.length - 3; f++) { let ok = true; for (let d = -3; d <= 3; d++) if (env[f + d] > env[f]) { ok = false; break } if (!ok || f - last < wait) continue; let m = 0, n = 0; for (let d = -10; d <= 10; d++) { const g = f + d; if (g >= 0 && g < env.length) { m += env[g]; n++ } } if (env[f] >= m / n + delta && (!lev || lev[f] >= .04)) { out.push(f); last = f } } return out };
    const uniq = {};
    for (const [kname, dl] of [['kick', .25], ['snare', .25], ['hat', .2]]) {
      const [env, lev] = F.ENV[kname];
      for (const f of peaks(env, dl, 5, lev)) { const t = f / fps, q = quant(t); if (!q) continue; const key = kname + q; const v = Math.min(1, env[f]); if (!uniq[key] || uniq[key].v < v) uniq[key] = { t: +t.toFixed(3), k: kname, i: q[0], s: q[1], v: +v.toFixed(2) } }
    }
    const drums = Object.values(uniq).sort((a, b) => a.t - b.t);
    // 기타를 친 위치(화음 대역 어택)
    const hf = Float32Array.from(F.hflux), hm = pct(hf, 99) + 1e-9; for (let i = 0; i < hf.length; i++) hf[i] /= hm;
    const st = new Set(); for (const f of peaks(hf, .12, 4)) { const q = quant(f / fps); if (q) st.add(q[0] * 100 + q[1]) }
    const strum = [...st].sort((a, b) => a - b).map(x => [Math.floor(x / 100), x % 100]);
    // 베이스: 받아 적은 음, 없으면 코드 근음
    let bass = bassNotes && bassNotes.length ? bassNotes : [];
    // 그때 코드에 없는 짧은 음은 잘못 들은 것으로 보고 뺌
    const tones = c => { const t = TYPES.find(x => x[0] == c[1]); return (t ? t[1] : [0, 4, 7]).map(x => (x + c[0]) % 12) };
    bass = bass.filter(n => { const q = quant(n.t), c = q && chords[q[0]]; return !c || n.d >= .35 || tones(c).includes(n.m % 12) });
    if (!bass.length) chords.forEach((c, i) => { if (!c) return; const p = chords[i - 1]; if (p && p[0] == c[0] && p[1] == c[1] && bass.length) { bass[bass.length - 1].d = +(bt[i] + per - bass[bass.length - 1].t).toFixed(3); return } bass.push({ t: +bt[i].toFixed(3), d: +per.toFixed(3), m: 28 + ((c[0] - 4 + 12) % 12), v: 1 }) });
    // 음량 흐름
    const step = Math.round(.25 * fps), act = []; for (let f = 0; f < F.nF; f += step) { let m = 0; for (let g = f; g < Math.min(F.nF, f + step); g++) m = Math.max(m, F.rms[g]); act.push(m) }
    const ref = pct(act, 98) + 1e-9;
    return {
      local: 1, id: 'local', title, youtube: null, url: null, stems: ['mix'],
      duration: +F.dur.toFixed(2), tempo: +(60 / per).toFixed(1), key: [kb[1], kb[2]], phase,
      meter: { M, sub, name: Object.keys(METERS).find(n => METERS[n][0] == M && METERS[n][1] == sub) || `${M}/${sub}`, ...info },
      acc: acc.map(x => +x.toFixed(2)), strum, beats: bt.map(x => +x.toFixed(3)), chords, drums,
      bass: { notes: bass, ghost: [] }, guitar: { notes: [], ghost: [] }, vocals: { notes: [], curve: { hop: .02, v: [] } }, parts: {},
      activity: { hop: .25, stems: { mix: act.map(x => +Math.min(1, x / ref).toFixed(2)) } }, level: { mix: .9, guitar: .3 }
    }
  }

  // ---- 5) 베이스 음 받아 적기 (Spotify Basic Pitch, 브라우저에서 실행)
  async function bassTranscribe(y, prog) {
    const mod = await import('https://esm.sh/@spotify/basic-pitch@1.0.1');
    const bp = new mod.BasicPitch(new URL('lib/bp/model.json', location.href).href);
    const fr = [], on = [], ct = [];
    await bp.evaluateModel(y, (f, o, c) => { for (const x of f) fr.push(x); for (const x of o) on.push(x); for (const x of c) ct.push(x) }, p => prog(p));
    const ev = mod.noteFramesToTime(mod.addPitchBendsToNoteEvents(ct, mod.outputToNotesPoly(fr, on, .45, .3, 7, true, 330, 30, true)));
    let notes = ev.map(n => ({ t: n.startTimeSeconds, d: n.durationSeconds, m: n.pitchMidi, v: n.amplitude })).filter(n => n.m <= 64 && n.d > .04).sort((a, b) => a.t - b.t);
    if (!notes.length) return [];
    const mv = notes.map(n => n.v).sort((a, b) => a - b)[notes.length >> 1];
    notes = notes.filter(n => n.v >= .45 * mv && !(n.d < .11 && n.v < .65 * mv));
    const out = [];                       // 한 번에 한 음: 같이 시작한 음 중 가장 낮은 것, 겹치면 앞 음을 자름
    for (let i = 0; i < notes.length;) {
      let j = i; while (j < notes.length && notes[j].t - notes[i].t < .045) j++;
      const g = notes.slice(i, j), vmax = Math.max(...g.map(x => x.v)), n = { ...g.filter(x => x.v >= .45 * vmax).sort((a, b) => a.m - b.m)[0] };
      const L = out[out.length - 1]; if (L && L.t + L.d > n.t) L.d = n.t - L.t;
      out.push(n); i = j
    }
    // 전체 음역에서 너무 벗어난 음은 옥타브를 옮겨 맞춤 (배음·저음 착각)
    const med = out.map(n => n.m).sort((a, b) => a - b)[out.length >> 1];
    for (const n of out) while (Math.abs(n.m - med) >= 9 && Math.abs(n.m + (n.m > med ? -12 : 12) - med) < Math.abs(n.m - med)) n.m += n.m > med ? -12 : 12;
    // 옥타브 튐 바로잡기 (앞뒤 음과 정확히 한 옥타브 차이면 앞뒤에 맞춤)
    for (let i = 0; i < out.length;) {     // 같은 음이 이어지는 구간은 가장 많이 나온 옥타브로 통일
      let j = i + 1; while (j < out.length && out[j].m % 12 == out[i].m % 12 && out[j].t - (out[j - 1].t + out[j - 1].d) < .5) j++;
      const cnt = {}; for (let k = i; k < j; k++) cnt[out[k].m] = (cnt[out[k].m] || 0) + 1;
      const best = +Object.keys(cnt).sort((a, b) => cnt[b] - cnt[a] || Math.abs(a - med) - Math.abs(b - med))[0];
      for (let k = i; k < j; k++) out[k].m = best; i = j
    }
    for (let i = 0; i < out.length; i++) {
      const p = out[i - 1], q = out[i + 1], n = out[i];
      if (p && q && p.m == q.m && Math.abs(n.m - p.m) == 12) n.m = p.m;
      else if (!p && q && Math.abs(n.m - q.m) == 12) n.m = q.m;
      else if (p && !q && Math.abs(n.m - p.m) == 12) n.m = p.m;
    }
    return out.filter(n => n.d >= .04).map(n => ({ t: +n.t.toFixed(3), d: +n.d.toFixed(3), m: n.m, v: +n.v.toFixed(2) }))
  }

  // ---- 바깥에서 부르는 함수
  let CACHE = null;
  window.LocalAnalyze = async function (file, { force, onProgress = () => { } } = {}) {
    if (file) {
      onProgress('음악 파일 읽는 중...', .02);
      const D = await decode(file);
      if (!D.y.length) throw new Error('소리를 읽지 못했어요');
      const F = await features(D.y, p => onProgress('소리 특징 계산 중...', p));
      let bass = [];
      try { bass = await bassTranscribe(D.y, p => onProgress('베이스 음 받아 적는 중 (Basic Pitch)...', .45 + .5 * p)) }
      catch (e) { console.warn('Basic Pitch 실패 → 코드 근음으로 베이스 대신', e) }
      CACHE = { D, F, bass }
    }
    if (!CACHE) throw new Error('먼저 음악 파일을 올려 주세요');
    onProgress('박·코드 정리 중...', .97); await tick();
    const R = analyze(CACHE.F, force, CACHE.bass.map(n => ({ ...n })), CACHE.D.title);
    R._ab = CACHE.D.ab;
    return R
  };
})();
