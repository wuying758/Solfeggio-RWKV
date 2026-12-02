"""Persistence, review admission and browser media behavior on a temporary batch."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest

from solfege.review.server import EDITABLE, ReviewError, ReviewServer, ReviewStore


def batch_fixture(root):
    entries, rows = [], []
    for i in range(2):
        sid = f'R5-{i+1:02d}'
        abc = f'X:{i+1}\nM:4/4\nL:1/16\nK:C\nC16|]\n'
        (root / (sid+'.abc')).write_text(abc)
        (root / (sid+'.wav')).write_bytes(bytes(range(256))*8)
        entry = dict(id=sid, P=1, R=5, pitch_peak=2, tonic='C', mode='major', group_id=f'group-{i}',
                     abc=sid+'.abc', sha256=hashlib.sha256(abc.encode()).hexdigest(),
                     provenance=dict(rhythm_edits=[dict(bar=1,beat=1)],cadence_rewritten=False))
        entries.append(entry)
        rows.append(dict(id=sid,sha256=entry['sha256'],P='1',R='5',pitch_peak='2', **{k:'' for k in EDITABLE}))
    (root/'candidates.jsonl').write_text('\n'.join(json.dumps(e) for e in entries)+'\n')
    with (root/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return ReviewStore(root)


def change(store, index=0, **values):
    row=store.snapshot()['items'][index]['review']
    return dict(revision=row['revision'], **{k:values.get(k,row[k]) for k in EDITABLE})


class ReviewServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.store=batch_fixture(self.root)

    def tearDown(self):self.tmp.cleanup()

    def test_restart_preserves_unicode_and_other_rows(self):
        original=self.store.snapshot()['items'][1]['review']
        result=self.store.save('R5-01',change(self.store,reviewer='测试审核人',comments='第 7 小节，需修改\n末音自然',
            accepted='true',rhythm_rating='4',phrase_rating='5'))
        new=ReviewStore(self.root).snapshot()['items']
        self.assertEqual(new[0]['review'],result)
        self.assertEqual(new[1]['review'],original)
        self.assertTrue((self.root/'review.csv').read_bytes().startswith(b'\xef\xbb\xbf'))
        self.assertFalse(list(self.root.glob('.review-*.tmp')))

    def test_reject_invalid_pass_and_changed_candidate(self):
        before=(self.root/'review.csv').read_bytes()
        with self.assertRaisesRegex(ReviewError,'至少 4'):
            self.store.save('R5-01',change(self.store,accepted='true',reviewer='test',rhythm_rating='3',phrase_rating='5'))
        with self.assertRaisesRegex(ReviewError,'审核人'):
            self.store.save('R5-01',change(self.store,accepted='true',rhythm_rating='4',phrase_rating='5'))
        (self.root/'R5-01.abc').write_text('changed')
        with self.assertRaisesRegex(ReviewError,'乐谱已改变'):
            self.store.save('R5-01',change(self.store,comments='draft'))
        self.assertEqual((self.root/'review.csv').read_bytes(),before)

    def test_simultaneous_rows_preserved_and_stale_revision_rejected(self):
        first,second=change(self.store,comments='one'),change(self.store,1,comments='two')
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(self.store.save,'R5-01',first),pool.submit(self.store.save,'R5-02',second)]
            for job in jobs:job.result()
        self.assertEqual([e['review']['comments'] for e in self.store.snapshot()['items']],['one','two'])
        with self.assertRaises(ReviewError) as caught:self.store.save('R5-01',first)
        self.assertEqual(caught.exception.status,409)

    def test_http_range_save_conflict_and_local_boundary(self):
        server=ReviewServer(self.root,0)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        port=server.server_address[1]
        def request(method,path,body=None,headers=None):
            connection=http.client.HTTPConnection('127.0.0.1',port,timeout=5)
            connection.request(method,path,body=body,headers=headers or {})
            response=connection.getresponse();data=response.read()
            result=(response.status,dict(response.getheaders()),data);connection.close();return result
        try:
            self.assertEqual(request('GET','/')[0],200)
            status,headers,data=request('GET','/media/R5-01.wav',headers={'Range':'bytes=20-79'})
            self.assertEqual((status,len(data),data),(206,60,(self.root/'R5-01.wav').read_bytes()[20:80]))
            self.assertEqual(headers['Content-Range'],'bytes 20-79/2048')
            self.assertEqual(request('GET','/media/R5-01.wav',headers={'Range':'bytes=-10'})[2],bytes(range(246,256)))
            self.assertEqual(request('GET','/media/R5-01.wav',headers={'Range':'bytes=9999-'})[0],416)
            self.assertEqual(request('HEAD','/media/R5-01.wav')[2],b'')
            self.assertEqual(request('GET','/media/../review.csv')[0],404)
            self.assertEqual(request('GET','/api/candidates',headers={'Host':'evil.example'})[0],403)
            payload=json.dumps(change(self.store,comments='HTTP draft'))
            headers={'Content-Type':'application/json','Origin':f'http://localhost:{port}'}
            status,_,data=request('POST','/api/reviews/R5-01',payload,headers)
            self.assertEqual(status,200)
            self.assertEqual(json.loads(data)['review']['comments'],'HTTP draft')
            self.assertEqual(request('POST','/api/reviews/R5-01',payload,headers)[0],409)
            self.assertEqual(request('POST','/api/reviews/R5-01',payload,dict(headers,Origin='https://evil.example'))[0],403)
            self.assertEqual(request('POST','/api/reviews/R5-01',payload,{'Content-Type':'text/plain'})[0],415)
            status,headers,data=request('GET','/review.csv')
            self.assertEqual(status,200);self.assertIn('attachment',headers['Content-Disposition'])
            self.assertEqual(data,(self.root/'review.csv').read_bytes())
        finally:
            server.shutdown();server.server_close();thread.join(timeout=5)


if __name__=='__main__':unittest.main()
