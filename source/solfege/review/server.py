"""Loopback-only review server with atomic CSV saves and per-row revisions."""
import csv
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import unquote, urlsplit

EDITABLE = ('accepted', 'rhythm_rating', 'phrase_rating', 'reviewer', 'comments')
STATIC = Path(__file__).parent / 'static'


class ReviewError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def require(condition, message, status=400):
    if not condition:
        raise ReviewError(message, status)


def revision(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class ReviewStore:
    def __init__(self, batch):
        self.batch = Path(batch).resolve()
        self.csv_path = self.batch / 'review.csv'
        self.entries = [json.loads(line) for line in (self.batch / 'candidates.jsonl').read_text().splitlines()]
        self.by_id = {entry['id']: entry for entry in self.entries}
        require(bool(self.entries) and len(self.entries) == len(self.by_id), '候选编号为空或重复。')
        self.assets = {}
        for entry in self.entries:
            self.verify_music(entry)
            for ext in ('png', 'wav', 'mid', 'pdf', 'musicxml'):
                name = entry['id'] + '.' + ext
                self.assets[name] = self.path(name)
            self.assets[entry['abc']] = self.path(entry['abc'])
        self.assets['all-scores.pdf'] = self.path('all-scores.pdf')
        self.read_rows()

    def path(self, name):
        path = (self.batch / name).resolve()
        require(path.is_relative_to(self.batch) and path != self.batch, '文件路径越界。')
        return path

    def verify_music(self, entry):
        actual = hashlib.sha256(self.path(entry['abc']).read_bytes()).hexdigest()
        require(actual == entry['sha256'], f"{entry['id']} 乐谱已改变，请重新生成并审核。", 409)

    def read_rows(self):
        with self.csv_path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        require(fields is not None and set(('id', 'sha256', 'P', 'R', *EDITABLE)) <= set(fields), '审核表缺少必要列。', 409)
        require(len(rows) == len(self.entries) and {r['id'] for r in rows} == set(self.by_id), '审核表候选编号缺失或重复。', 409)
        for row in rows:
            entry = self.by_id[row['id']]
            require(all(row[k] == str(entry[k]) for k in ('sha256', 'P', 'R')), '审核表与候选版本不一致。', 409)
            require(all(type(row.get(k)) is str for k in EDITABLE), '审核表存在损坏的行。', 409)
        return fields, rows

    def snapshot(self):
        _, rows = self.read_rows()
        reviews = {row['id']: dict(row, revision=revision(row)) for row in rows}
        items = []
        for e in self.entries:
            p = e['provenance']
            items.append(dict(id=e['id'], P=e['P'], R=e['R'], pitch_peak=e.get('pitch_peak'),
                tonic=e['tonic'], mode=e['mode'], group_id=e['group_id'],
                edits=p['rhythm_edits'], cadence_rewritten=p['cadence_rewritten'],
                review=reviews[e['id']],
                media={ext: '/media/' + e['id'] + '.' + ext for ext in ('png','wav','mid','pdf','musicxml')},
                abc='/media/' + e['abc']))
        return dict(items=items, batch=self.batch.name)

    def save(self, sid, payload):
        require(sid in self.by_id, '候选不存在。', 404)
        require(type(payload) is dict and set(payload) == {'revision', *EDITABLE}, '保存字段不正确。')
        require(type(payload['revision']) is str, '缺少审核版本。')
        values = {k: payload[k] for k in EDITABLE}
        require(all(type(v) is str for v in values.values()), '评分、姓名与备注必须为文本。')
        require(values['accepted'] in ('', 'true', 'false'), '审核状态不正确。')
        require(all(values[k] in ('', '1', '2', '3', '4', '5') for k in ('rhythm_rating', 'phrase_rating')), '评分必须为 1—5 或留空。')
        values['reviewer'] = values['reviewer'].strip()
        require(len(values['reviewer']) <= 80 and len(values['comments']) <= 4000, '姓名或备注过长。')
        if values['accepted'] == 'true':
            require(values['rhythm_rating'] in ('4', '5') and values['phrase_rating'] in ('4', '5'), '标记通过时，两项评分均须至少 4 分。')
            require(bool(values['reviewer']), '标记通过前请填写审核人。')
        # Each request opens its own descriptor, serializing threads and other server instances.
        with (self.batch / '.review.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.verify_music(self.by_id[sid])
            fields, rows = self.read_rows()
            row = next(r for r in rows if r['id'] == sid)
            require(payload['revision'] == revision(row), '这首已被其他页面修改。请刷新后核对，当前填写内容尚未覆盖。', 409)
            row.update(values)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8-sig', newline='', dir=self.batch,
                                                 prefix='.review-', suffix='.tmp', delete=False) as stream:
                    temporary = Path(stream.name)
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self.csv_path)
            finally:
                if temporary and temporary.exists():
                    temporary.unlink()
        return dict(row, revision=revision(row))


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, batch, port=8766):
        self.store = ReviewStore(batch)
        super().__init__(('127.0.0.1', port), ReviewHandler)


class ReviewHandler(BaseHTTPRequestHandler):
    def check_local(self):
        port = self.server.server_address[1]
        allowed = {f'localhost:{port}', f'127.0.0.1:{port}'}
        require(self.headers.get('Host') in allowed, '仅允许本机访问。', 403)
        origin = self.headers.get('Origin')
        if origin:
            require(origin in {'http://' + host for host in allowed}, '拒绝跨站请求。', 403)

    def json_response(self, value, status=200):
        raw = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(raw)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(raw)

    def file_response(self, path, *, download=False, head=False):
        require(path.is_file(), '文件不存在。', 404)
        # Re-resolve media paths in case a file was replaced by an external symlink.
        if path.parent != STATIC:
            require(path.resolve().is_relative_to(self.server.store.batch), '文件路径越界。', 403)
        with path.open('rb') as stream:
            size = os.fstat(stream.fileno()).st_size
            start, end, status = 0, size-1, 200
            byte_range = self.headers.get('Range')
            if byte_range:
                match = re.fullmatch(r'bytes=(\d*)-(\d*)', byte_range)
                if not match or not any(match.groups()):
                    return self.range_error(size)
                left, right = match.groups()
                if left:
                    start, end = int(left), min(int(right), size-1) if right else size-1
                else:
                    start, end = max(0, size-int(right)), size-1
                if start > end or start >= size:
                    return self.range_error(size)
                status = 206
            self.send_response(status)
            kind = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
            self.send_header('Content-Type', kind + ('; charset=utf-8' if kind.startswith('text/') else ''))
            self.send_header('Content-Length', str(end-start+1))
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self'; media-src 'self'; style-src 'self'; script-src 'self'; frame-ancestors 'none'")
            if status == 206:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            if download:
                self.send_header('Content-Disposition', 'attachment; filename="review.csv"')
            self.end_headers()
            if not head:
                stream.seek(start)
                remaining = end-start+1
                while remaining:
                    data = stream.read(min(65536, remaining))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)

    def range_error(self, size):
        self.send_response(416)
        self.send_header('Content-Range', f'bytes */{size}')
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_GET(self, head=False):
        try:
            self.check_local()
            path = unquote(urlsplit(self.path).path)
            if path == '/api/candidates' and not head:
                self.json_response(self.server.store.snapshot())
            elif path == '/review.csv':
                self.file_response(self.server.store.csv_path, download=True, head=head)
            elif path == '/favicon.ico':
                self.send_response(204)
                self.send_header('Content-Length', '0')
                self.end_headers()
            elif path in ('/', '/app.js', '/style.css'):
                self.file_response(STATIC / ('index.html' if path == '/' else path[1:]), head=head)
            elif path.startswith('/media/') and path[7:] in self.server.store.assets:
                self.file_response(self.server.store.assets[path[7:]], head=head)
            else:
                raise ReviewError('页面不存在。', 404)
        except ReviewError as error:
            self.json_response(dict(error=str(error)), error.status)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Browser cancelled a media request after seeking or switching candidates.

    def do_HEAD(self):
        self.do_GET(head=True)

    def do_POST(self):
        try:
            self.check_local()
            path = unquote(urlsplit(self.path).path)
            require(path.startswith('/api/reviews/'), '接口不存在。', 404)
            require(self.headers.get('Content-Type', '').split(';')[0] == 'application/json', '请使用 JSON 保存。', 415)
            length = int(self.headers.get('Content-Length', '0'))
            require(0 < length <= 65536, '请求大小不正确。', 413)
            payload = json.loads(self.rfile.read(length))
            result = self.server.store.save(path[len('/api/reviews/'):], payload)
            self.json_response(dict(review=result))
        except ReviewError as error:
            self.json_response(dict(error=str(error)), error.status)
        except (ValueError, UnicodeDecodeError):
            self.json_response(dict(error='请求不是有效 JSON。'), 400)
