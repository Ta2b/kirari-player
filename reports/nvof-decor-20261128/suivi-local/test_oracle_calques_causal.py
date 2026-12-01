"""Contre-exemples minuscules pour l'oracle causal/occupation (CPU seul)."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

spec=importlib.util.spec_from_file_location('oracle_calques',Path(__file__).with_name('oracle-calques-causal.py'))
oracle=importlib.util.module_from_spec(spec);sys.modules[spec.name]=oracle;spec.loader.exec_module(oracle)


def translate(dx,dy=0.):return (np.eye(2),np.array([dx,dy],float))


class OracleChecks(unittest.TestCase):
    def test_endpoint_fit_recovers_affine_without_mid(self):
        rng=np.random.default_rng(116)
        a=rng.uniform(0,255,(56,64,3));b=np.roll(a,(2,3),axis=(0,1))
        mask=np.ones(a.shape[:2],np.int8)
        fit=oracle.fit_endpoints(a,b,mask,mask,1,translate(2.7,1.8),stride=6)
        self.assertTrue(fit['pass'],fit)
        m=fit['matrix'];self.assertLess(np.linalg.norm(m[1]-[3,2]),.35)
        self.assertLess(np.max(abs(m[0]-np.eye(2))),.02)
        self.assertGreater(fit['forward']['heldout'],8)

    def test_exact_pts_not_approximate_midpoint(self):
        t=oracle.exact_fraction(1266474000,1266515000,1266557000)
        self.assertEqual(t.numerator,41);self.assertEqual(t.denominator,83)
        with self.assertRaises(ValueError):oracle.exact_fraction(3,3,5)

    def test_periodic_alias_inside_search_is_not_unique(self):
        y,x=np.mgrid[:48,:60];v=np.where((x+y)%3==0,220.,20.);a=np.repeat(v[:,:,None],3,axis=2)
        lab=np.ones(v.shape,np.int8);fit=oracle.fit_endpoints(a,a,lab,lab,1,translate(0),stride=6)
        self.assertFalse(fit['pass']);self.assertIsNone(fit['matrix'])

    def test_protected_actor_and_unknown_never_changed(self):
        h,w=30,48;lab=np.ones((h,w),np.int8);lab[:,24:]=2;lab[8:22,20:28]=0;lab[:3]=-1
        a=np.zeros((h,w,3));a[lab==1]=[150,60,40];a[lab==2]=[10,160,80];a[lab==0]=[0,0,255]
        b=a.copy();base=np.full_like(a,31.);sweep=(lab<=0);sweep[:,18:30]=True
        models={1:(translate(0),translate(0)),2:(translate(0),translate(0))}
        result=oracle.compose_oracle(a,b,base,a,lab,lab,lab,sweep,models,.5)
        self.assertTrue(np.array_equal(result['image'][sweep],base[sweep]))
        self.assertGreater(int(result['support'].sum()),100)
        self.assertFalse(np.any(result['support']&(lab<=0)))
        self.assertTrue(np.array_equal(result['image'][result['support']],a[result['support']]))

    def test_phase_interior_permission_cut_is_not_physical(self):
        h,w=24,32;lab=np.ones((h,w),np.int8);a=np.full((h,w,3),180.);r=np.full_like(a,20.)
        p=np.zeros((h,w),bool);p[:,:16]=True
        got=oracle.compose_oracle(a,a,r,a,lab,lab,lab,np.zeros_like(p),{1:(translate(0),translate(0))},.5,{1:p})
        self.assertGreater(got['report']['unproved_high_seams'],0)
        self.assertFalse(got['report']['seam_pass'])

    def test_positive_region_with_safe_margin_and_real_hidden_gain(self):
        h,w=36,60;y,x=np.mgrid[:h,:w];lab=np.where(x<40,1,2)
        values=100+40*np.sin(x*.7+y*.13);truth=np.repeat(values[...,None],3,axis=2)
        rife=truth.copy();rife[8:28,10:30]=np.roll(truth,3,axis=1)[8:28,10:30]
        sweep=np.zeros_like(lab,bool);got=oracle.compose_oracle(truth,truth,rife,truth,lab,lab,lab,sweep,
                                                {1:(translate(0),translate(0))},.5)
        self.assertTrue(got['report']['seam_pass']);self.assertTrue(got['report']['boundary_nondegradation'])
        roi=oracle.roi_measure(got,rife,truth,lab,sweep,np.ones_like(sweep),
                        {'grid':{'box_work':[8,6,32,30],'plane':1,'target':True,'min_known_work_area':100}},(0,0,w,h),1)
        self.assertTrue(roi['grid']['pass']);self.assertGreater(roi['grid']['coverage_eligible'],.99)

    def test_source_cubic_footprint_or_disocclusion_never_imports_actor(self):
        h,w=24,40;la=np.ones((h,w),np.int8);lb=la.copy();lm=la.copy()
        la[8:16,18]=0;lb[6:18,29:34]=-1
        a=np.full((h,w,3),160.);a[la==0]=[255,0,0];b=np.full_like(a,160.);r=np.zeros_like(a)
        sweep=(la==0);got=oracle.compose_oracle(a,b,r,b,la,lb,lm,sweep,{1:(translate(0),translate(0))},.5)
        # Même au pixel x20 qui n'appartient pas au sweep, le tap x18 de la politique cubique voisine
        # ne peut pas importer un acteur. Une matière nouvellement visible à B n'est pas autorisée non plus.
        self.assertFalse(got['support'][12,19]);self.assertFalse(got['support'][12,31]);self.assertTrue(got['support'][12,10])
        self.assertTrue(np.array_equal(got['image'][12,19],r[12,19]))

    def test_two_distinct_planes_with_actor_crossing_both(self):
        h,w=36,72;y,x=np.mgrid[:h,:w];rng=np.random.default_rng(91)
        textures=[rng.uniform(20,230,(h,w,3)) for _ in range(2)];labels=np.where(y<18,1,2)
        def frame(t,actor):
            first=np.roll(textures[0],2*t,axis=1);second=np.roll(textures[1],-t,axis=1)
            rgb=np.where((labels==1)[...,None],first,second);mask=labels.copy()
            mask[4:32,actor-2:actor+3]=0;rgb[mask==0]=[240,30,60]
            return rgb,mask
        a,la=frame(0,12);truth,lm=frame(1,36);b,lb=frame(2,60)
        sweep=np.zeros((h,w),bool);sweep[2:34,9:64]=True;rife=np.full_like(a,17.)
        got=oracle.compose_oracle(a,b,rife,truth,la,lb,lm,sweep,
                                 {1:(translate(2),translate(2)),2:(translate(-1),translate(-1))},.5)
        self.assertTrue(np.array_equal(got['image'][sweep],rife[sweep]));self.assertTrue((got['owners']==1).any());self.assertTrue((got['owners']==2).any())
        self.assertLess(abs(got['image'][got['support']]-truth[got['support']]).max(),1e-9)

    def test_oracle_geometry_vs_endpoint_interpolation_acceleration(self):
        h,w=24,40;x=np.arange(w);a=np.broadcast_to((100+60*np.sin(x*.47))[None,:,None],(h,w,3)).copy()
        b=np.roll(a,8,axis=1);truth=np.roll(a,2,axis=1);lab=np.ones((h,w),np.int8);base=np.zeros_like(a);sweep=np.zeros((h,w),bool)
        causal=oracle.compose_oracle(a,b,base,truth,lab,lab,lab,sweep,{1:oracle.split(translate(8),.5)},.5)
        perfect=oracle.compose_oracle(a,b,base,truth,lab,lab,lab,sweep,{1:(translate(2),translate(6))},.5)
        both=causal['support']&perfect['support']
        self.assertGreater(int(both.sum()),0)
        self.assertGreater(np.abs(causal['image'][both]-truth[both]).mean(),10.)
        self.assertLess(np.abs(perfect['image'][both]-truth[both]).max(),1e-9)
        # Le RGB caché ne participe pas aux pixels du rendu, même si les métriques changent.
        tampered=oracle.compose_oracle(a,b,base,255-truth,lab,lab,lab,sweep,{1:oracle.split(translate(8),.5)},.5)
        self.assertTrue(np.array_equal(causal['image'],tampered['image']))

    def test_transport_mask_at_shared_source(self):
        p=np.zeros((24,32),bool);p[5:17,5:15]=True;q=np.roll(p,3,axis=1)
        self.assertEqual(oracle.transported_flip(p,q,translate(3)),0.)
        self.assertGreater(oracle.transported_flip(p,q,translate(0)),0.)

    def test_heldout_streak_needs_three_nonempty_stable_trials(self):
        routes=('causal_full','geometry_oracle_full','causal_permission','geometry_oracle_permission')
        reports=[]
        for i in range(4):
            reports.append({'split':'calibration' if i==0 else 'heldout-1','target_planes':[1],
                            'routes':{k:{'quality_pass':True} for k in routes},
                            'temporal_from_previous':{k:{'1':{'both_nonempty':True,'flip_union':.01}} for k in routes}})
        self.assertTrue(oracle.summarize_routes(reports)['causal_full']['heldout_gate'])
        reports[2]['temporal_from_previous']['causal_full']['1']['both_nonempty']=False
        self.assertFalse(oracle.summarize_routes(reports)['causal_full']['heldout_gate'])
        reports[2]['temporal_from_previous']['causal_full']['1']['both_nonempty']=True;reports[3]['split']='heldout-2'
        self.assertFalse(oracle.summarize_routes(reports)['causal_full']['heldout_gate'])

    def test_manifest_contract_exact_rife_and_no_prior_from_mid(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);rng=np.random.default_rng(35);a=rng.uniform(0,255,(56,64,3)).astype(np.float32)
            arrays=[a,np.roll(a,2,axis=1),np.roll(a,4,axis=1)]
            lab=np.ones(a.shape[:2],np.int16);sweep=np.zeros_like(lab)
            np.save(root/'labels.npy',lab);np.save(root/'sweep.npy',sweep);np.save(root/'rife.npy',np.zeros_like(a))
            frames=[]
            for i,array in enumerate(arrays):
                np.save(root/f'{i}.npy',array)
                frames.append({'id':i,'pts_us':(0,41000,83000)[i],'work_rgb':f'{i}.npy','render_rgb':f'{i}.npy','labels':'labels.npy'})
            trial={'name':'mini','split':'calibration','left':frames[0],'middle':frames[1],'right':frames[2],
                   'render_scale':1,'render_crop_work':[0,0,64,56],'analysis_rect_work':[6,6,58,50],'fit_stride':6,
                   'sweep':'sweep.npy','planes':[{'id':1,'causal_seed':{'matrix':oracle.json_affine(translate(4)),
                   'through_pts_us':0},'oracle_a_to_mid':oracle.json_affine(translate(2)),
                   'oracle_mid_to_b':oracle.json_affine(translate(2)),'permission':None}],
                   'rife':{'npy':'rife.npy','t_num':41,'t_den':83,'left_id':0,'right_id':2,'pts_us':[0,41000,83000]},
                   'rois':{'grid':{'box_work':[10,10,50,46],'plane':1,'target':True,'min_known_work_area':10}}}
            out,_=oracle.trial_run(trial,root)
            self.assertEqual(out['fraction'],[41,83]);self.assertTrue(out['fit_endpoint_only']['1']['pass'],out['fit_endpoint_only']['1'])
            self.assertTrue(out['routes']['geometry_oracle_full']['available']);self.assertFalse(out['routes']['causal_permission']['available'])
            trial['rife']['t_num']=1
            with self.assertRaisesRegex(ValueError,'fraction/identités'):oracle.trial_run(trial,root)
            trial['rife']['t_num']=41;trial['planes'][0]['causal_seed']['through_pts_us']=41000
            trial['middle']['render_rgb']='does-not-exist.npy'
            with self.assertRaisesRegex(ValueError,'seed utilise'):oracle.trial_run(trial,root)


if __name__=='__main__':unittest.main()
