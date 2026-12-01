import csv
from fractions import Fraction
from pathlib import Path
import shutil
import tempfile
import unittest

import motion_capture_compare as m


def ppm(path, value, depth=8):
    maximum=255 if depth==8 else 65535
    sample=bytes([value]) if depth==8 else value.to_bytes(2,'big')
    path.write_bytes(f'P6\n2 2\n{maximum}\n'.encode()+sample*12)


def arm(root, rows, color='sdr-srgb', depth=8, marker=True):
    root.mkdir()
    lines=['[app] [info] HDR10 output (PQ BT.2020)' if color=='pq-bt2020' else '[app] [info] SDR output']
    if marker: lines.append('[app] [info] instantané vidéo seule : sans interface ni incrustations')
    for i,(pts,left,right,num,den,value,*file) in enumerate(rows):
        name=file[0] if file else f'capture {i:03d}'+('.pq.ppm' if color=='pq-bt2020' else '.ppm')
        ppm(root/name,value,depth)
        lines.extend([f'[app] [info] instantané écrit : {name}',
                      f'[app] [info] instantané {name} : pts {pts} us, paire {left}→{right}, instant {num}/{den}'])
    path=root/'kirari.log';path.write_text('\n'.join(lines)+'\n')
    return path


def rows():
    return [(100000,10,10,0,1,3),(120000,10,11,1,2,4),(140000,11,11,0,1,5)]


class MotionCompare(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.grid=m.Grid(Fraction(100000),Fraction(140000),Fraction(50),Fraction(100000),1000)

    def tearDown(self):self.temp.cleanup()

    def load(self,name,values,**kwargs):
        directory=self.root/name
        log=arm(directory,values,**kwargs)
        return m.load_arm(log,directory,self.grid,kwargs.get('color','sdr-srgb'))

    def test_identical_pts_and_bit_identical_duplicate(self):
        a=self.load('a',[rows()[0],rows()[0],*rows()[1:]])
        b=self.load('b',rows())
        self.assertEqual(a.errors,[])
        self.assertEqual(a.duplicate_count,1)
        self.assertEqual(m.compare_timelines(a,b,self.grid)['errors'],[])

    def test_same_intersection_still_refuses_shared_hole(self):
        a=self.load('a',[rows()[0],rows()[2]])
        b=self.load('b',[rows()[0],rows()[2]])
        proof=m.compare_timelines(a,b,self.grid)
        self.assertFalse(proof['timeline_qualified'])
        self.assertEqual(a.missing_ticks,[1])
        self.assertEqual(b.missing_ticks,[1])

    def test_tolerance_does_not_replace_exact_sets(self):
        r=[(100000,10,10,0,1,3),(120000,11,11,0,1,4),(140000,12,12,0,1,5)]
        a=self.load('a',r)
        r[1]=(120500,*r[1][1:])
        b=self.load('b',r)
        self.assertEqual(b.errors,[])
        proof=m.compare_timelines(a,b,self.grid)
        self.assertFalse(proof['timeline_qualified'])
        self.assertEqual(proof['only_a_pts_us'],[120000])

    def test_tick_collision_refuses_even_if_both_sets_agree(self):
        r=rows();r.insert(2,(120300,10,11,1,2,4))
        a=self.load('a',r);b=self.load('b',r)
        self.assertIn('tick_collision', {e['code'] for e in a.errors})
        self.assertFalse(m.compare_timelines(a,b,self.grid)['timeline_qualified'])

    def test_duplicate_mismatch(self):
        r=rows();r.insert(1,(100000,10,10,0,1,99))
        a=self.load('a',r)
        self.assertIn('duplicate_pixels',{e['code'] for e in a.errors})

    def test_duplicate_metadata_mismatch_even_if_pixels_equal(self):
        r=rows();r.insert(2,(120000,10,11,1,3,4))
        a=self.load('a',r)
        self.assertIn('duplicate_identity',{e['code'] for e in a.errors})

    def test_reused_filename_and_nonmonotonic(self):
        r=rows();r[0]=(*r[0],'same.ppm');r[1]=(*r[1],'same.ppm')
        a=self.load('a',r)
        self.assertIn('filename_collision',{e['code'] for e in a.errors})
        b=self.load('b',[rows()[1],rows()[0],rows()[2]])
        self.assertIn('nonmonotonic_pts',{e['code'] for e in b.errors})

    def test_mismatched_source_fraction(self):
        a=self.load('a',rows());r=rows();r[1]=(120000,10,11,1,3,4)
        b=self.load('b',r)
        self.assertIn('fraction_pts_mismatch',{e['code'] for e in b.errors})
        self.assertFalse(m.compare_timelines(a,b,self.grid)['timeline_qualified'])

    def test_missing_begin_or_end_rejected(self):
        a=self.load('a',rows()[1:]);b=self.load('b',rows()[:-1])
        self.assertEqual(a.missing_ticks,[0]);self.assertEqual(b.missing_ticks,[2])

    def test_video_only_and_pq_depth_must_be_proven(self):
        a=self.load('a',rows(),marker=False)
        self.assertIn('video_only_not_attested',{e['code'] for e in a.errors})
        b=self.load('b',rows(),color='pq-bt2020',depth=8)
        self.assertIn('invalid_ppm',{e['code'] for e in b.errors})

    def test_binary_ppm_does_not_consume_first_whitespace_pixel(self):
        path=self.root/'raster.ppm'
        path.write_bytes(b'P6\n# commentaire\n2 2\n255\n'+bytes([10,32,13])*4)
        info=m.ppm_info(path,'sdr-srgb')
        self.assertEqual(path.read_bytes()[info.offset],10)

    def test_rational_grid_is_exact_not_float(self):
        grid=m.Grid(Fraction(1000000),Fraction(1042000),Fraction(48000,1001),Fraction(1000000),1000)
        self.assertEqual(list(grid.ticks),[0,1,2])
        self.assertEqual(grid.target(1),Fraction(24500500,24))
        self.assertEqual(grid.nearest(1020854)[0],1)

    def test_cli_shared_hole_writes_refusal_and_no_clip(self):
        a,b=self.root/'a',self.root/'b'
        loga,logb=arm(a,[rows()[0],rows()[2]]),arm(b,[rows()[0],rows()[2]])
        output=self.root/'refusal'
        rc=m.main(['--log-a',str(loga),'--capture-a',str(a),'--log-b',str(logb),'--capture-b',str(b),
                   '--start','0.1','--end','0.14','--fps','50/1','--tol-us','1000','--color','sdr-srgb','--out',str(output)])
        self.assertEqual(rc,1)
        self.assertTrue((output/'report.json').is_file())
        self.assertFalse((output/'comparison.mkv').exists())

    def test_cli_missing_feedback_never_encodes_clip(self):
        a,b=self.root/'a',self.root/'b'
        loga,logb=arm(a,rows()),arm(b,rows());output=self.root/'refusal'
        rc=m.main(['--log-a',str(loga),'--capture-a',str(a),'--log-b',str(logb),'--capture-b',str(b),
                   '--start','0.1','--end','0.14','--fps','50/1','--tol-us','1000','--color','sdr-srgb','--out',str(output),
                   '--stats-a',str(self.root/'missing-a'),'--stats-b',str(self.root/'missing-b')])
        self.assertEqual(rc,1)
        self.assertFalse((output/'comparison.mkv').exists())

    def test_every_requested_pts_must_be_confirmed(self):
        from nvidia_ablation_e2e import STATS_COLUMNS,SCREEN_COLUMNS
        base=self.root/'stats'
        def tsv(path,fields,values):
            with path.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=fields,delimiter='\t');writer.writeheader();writer.writerows(values)
        pts=[100000+20000*i for i in range(10)]
        stats=[];screen=[]
        for i,pt in enumerate(pts,1):
            row={key:'0' for key in STATS_COLUMNS}
            row.update(seq=str(i),host_us=str(i*20000),pts_us=str(pt),fresh='1',present_id=str(i),level='wayland')
            stats.append(row)
            if i!=5:
                screen.append(dict(seq=str(i),presented_us=str(i*20000),refresh_ns='20000000',msc=str(i),flags='0'))
        tsv(Path(str(base)+'.tsv'),STATS_COLUMNS,stats)
        screen_path=Path(str(base)+'.screen.tsv')
        tsv(screen_path,SCREEN_COLUMNS,screen)
        missing=m.playback_evidence(base,pts)
        self.assertEqual(missing['missing_pts_us'],[pts[4]])
        self.assertFalse(missing['qualified'])
        screen.append(dict(seq='5',presented_us='100000',refresh_ns='20000000',msc='5',flags='0'))
        tsv(screen_path,SCREEN_COLUMNS,screen)
        self.assertTrue(m.playback_evidence(base,pts)['qualified'])

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg absent')
    def test_tiny_ffv1_preserves_rgb_and_pq_codes(self):
        for depth,color in ((8,'sdr-srgb'),(16,'pq-bt2020')):
            a=self.load(f'a{depth}',rows(),color=color,depth=depth)
            changed=rows();changed[1]=(*changed[1][:-1],15)
            b=self.load(f'b{depth}',changed,color=color,depth=depth)
            output=self.root/f'out{depth}';output.mkdir()
            proof=m.compare_timelines(a,b,self.grid)
            self.assertTrue(proof['timeline_qualified'])
            result=m.encode_clip(a,b,self.grid,color,output,False)
            self.assertTrue(result['lossless_verified'])
            self.assertEqual(result['frame_count'],3)
            self.assertTrue((output/'comparison.mkv').is_file())
            self.assertTrue((output/'frames.json').is_file())

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg absent')
    def test_tiny_fractional_rate_is_not_rounded_to_integer(self):
        self.grid=m.Grid(Fraction(1000000),Fraction(1042000),Fraction(48000,1001),Fraction(1000000),1000)
        values=[(1000000,10,10,0,1,1),(1020850,10,11,1,2,2),(1041700,11,11,0,1,3)]
        a=self.load('a',values);b=self.load('b',values)
        output=self.root/'out';output.mkdir()
        result=m.encode_clip(a,b,self.grid,'sdr-srgb',output,False)
        self.assertEqual(result['nominal_fps'],'48000/1001')
        self.assertTrue(result['packet_pts_verified'])
        self.assertNotEqual(result['observed_fps'],'48/1')


if __name__=='__main__':unittest.main()
