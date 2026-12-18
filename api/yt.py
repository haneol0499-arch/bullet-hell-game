# 유튜브 주소 -> 오디오 바이트 (브라우저 분석 모드용). 응답 한도(4.5MB) 안에 들어오는 저음질 오디오를 골라서 그대로 넘겨준다.
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import json, os, re, urllib.request

LIMIT = 4_300_000
PREF = ['139', '249', '250', '599', '600', '140', '251']   # 작은 오디오 itag 우선
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'


def vid_of(u):
    m = re.search(r'(?:v=|youtu\.be/|shorts/|embed/|live/)([\w-]{11})', u) or re.fullmatch(r'([\w-]{11})', u.strip())
    return m.group(1) if m else None


def pick(fmts):
    au = [f for f in fmts if f.get('url') and f.get('vcodec') in (None, 'none') and f.get('acodec') not in (None, 'none')
          and f.get('protocol', 'https').startswith('http') and not f.get('format_note', '').lower().startswith('dub')]
    def size(f):
        return f.get('filesize') or f.get('filesize_approx') or 0
    au.sort(key=lambda f: (PREF.index(str(f.get('format_id', '')).split('-')[0]) if str(f.get('format_id', '')).split('-')[0] in PREF else 99,
                           f.get('abr') or 999))
    for f in au:
        if size(f) and size(f) <= LIMIT:
            return f
    return au[0] if au else None


def fetch(url, headers):
    out = bytearray()
    step = 1_000_000
    while len(out) <= LIMIT:            # googlevideo 는 큰 범위 요청을 끊어서 받는 게 안정적
        h = dict(headers); h['Range'] = f'bytes={len(out)}-{len(out) + step - 1}'
        with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as r:
            b = r.read()
            total = r.headers.get('Content-Range', '').split('/')[-1]
        out += b
        if not b or (total.isdigit() and len(out) >= int(total)) or len(b) < step:
            return bytes(out)
    raise ValueError('곡이 너무 길어요 (약 10분 이하만 가능)')


CLIENTS = [None, ['tv_simply'], ['tv'], ['web_embedded'], ['android_vr'], ['mweb'], ['web_safari'], ['ios']]


def extract(vid, client):
    import yt_dlp
    js = {}
    try:
        import deno
        js = {'deno': {'path': deno.find_deno_bin()}}
    except Exception:
        pass
    opts = {'js_runtimes': js, 'remote_components': ['ejs:github'],
            'quiet': True, 'no_warnings': True, 'skip_download': True, 'noplaylist': True, 'cachedir': False}
    ck = os.environ.get('YT_COOKIES')   # 선택: Vercel 환경변수에 넣은 유튜브 쿠키(Netscape 형식)
    if ck:
        with open('/tmp/yt_cookies.txt', 'w', encoding='utf-8') as fp:
            fp.write(ck.replace('\\n', '\n'))
        opts['cookiefile'] = '/tmp/yt_cookies.txt'
    if client:
        opts['extractor_args'] = {'youtube': {'player_client': client}}
    with yt_dlp.YoutubeDL(opts) as y:
        info = y.extract_info('https://www.youtube.com/watch?v=' + vid, download=False)
    f = pick(info.get('formats') or [])
    if not f:
        raise ValueError('오디오 형식을 찾지 못했어요')
    return info, f


def via_ytdlp(vid, log=None):
    err = None
    for c in CLIENTS:              # 유튜브가 서버 IP를 막으면 접속 방식(client)을 바꿔 가며 다시 시도
        try:
            info, f = extract(vid, c)
            hd = dict(f.get('http_headers') or {}); hd.setdefault('User-Agent', UA)
            ext = f.get('ext') or 'm4a'
            data = fetch(f['url'], hd)
            if log is not None: log.append([c, 'ok', f.get('format_id')])
            return data, ('audio/mp4' if ext in ('m4a', 'mp4') else 'audio/webm'), info.get('title') or vid, info.get('duration') or 0
        except Exception as e:
            err = e
            if log is not None: log.append([c, str(e).split('\n')[0][:160]])
            if '너무 길' in str(e): raise
    raise err


class handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype, extra=None):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Cache-Control', 'no-store')
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        q = parse_qs(urlparse(self.path).query)
        vid = vid_of((q.get('url') or [''])[0])
        if not vid:
            return self._send(400, json.dumps({'error': '유튜브 주소가 아니에요'}, ensure_ascii=False).encode(), 'application/json; charset=utf-8')
        if q.get('debug'):
            log = []
            try: via_ytdlp(vid, log)
            except Exception: pass
            return self._send(200, json.dumps(log, ensure_ascii=False).encode(), 'application/json; charset=utf-8')
        try:
            data, ctype, title, dur = via_ytdlp(vid)
        except Exception as e:
            msg = str(e).split('\n')[0][:300]
            if 'not a bot' in msg or 'Sign in' in msg:
                msg = '유튜브가 이 사이트 서버의 접속을 막았어요(로봇 확인). 음악 파일을 직접 올리거나 PC판을 써 주세요.'
            elif 'unavailable' in msg.lower() or 'private' in msg.lower():
                msg = '볼 수 없는 영상이에요(비공개·삭제·지역 제한).'
            return self._send(502, json.dumps({'error': msg}, ensure_ascii=False).encode(), 'application/json; charset=utf-8')
        from urllib.parse import quote
        self._send(200, data, ctype, {'X-Title': quote(title), 'X-Video-Id': vid, 'X-Duration': str(dur)})
