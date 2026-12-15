"""Synthetic raw reports/native buffers; no SDK execution or physical evidence."""
import copy
from dataclasses import asdict, replace
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[1];PKG='_native_telemetry_test'
p=types.ModuleType(PKG);p.__path__=[str(ROOT/'harvest_rl/harvest_rl')];sys.modules[PKG]=p
s=importlib.util.spec_from_file_location(PKG+'.mounted_native_telemetry',ROOT/'harvest_rl/harvest_rl/mounted_native_telemetry.py')
M=importlib.util.module_from_spec(s);sys.modules[s.name]=M;s.loader.exec_module(M)
R=sys.modules[PKG+'.mounted_contact_reports'];V=sys.modules[PKG+'.mounted_basket_verifier']
NS=types.SimpleNamespace
BASE='/World/envs/env_0';APPLE=BASE+'/Apple_00';ROBOT=BASE+'/Robot';BASKET=BASE+'/MountedBasket'
AC=APPLE+'/Collider';FLOOR=BASKET+'/Floor';WALL=BASKET+'/WallXPos';HAND=ROBOT+'/thumb';PALM=ROBOT+'/palm'
OWNERS={AC:APPLE,FLOOR:BASKET,WALL:BASKET,HAND+'/Collider':HAND,PALM+'/Collider':PALM}


def raw(step=1,actor0=APPLE,actor1=BASKET,collider0=AC,collider1=FLOOR,impulse=(0.,0.,.01308)):
    return R.RawContact(step,actor0,actor1,collider0,collider1,impulse,(0.,0.,0.),0.)


def window(rows=None):
    return R.ContactWindow(1,1/30,1/30,4,tuple(rows if rows is not None else [raw(i) for i in range(1,5)]))


class PureReadingTests(unittest.TestCase):
    def decode(self,w,sign=1,owners=OWNERS):
        return M.contacts_from_window(w,fruit_actor=APPLE,basket_actor=BASKET,
            basket_colliders={FLOOR,WALL},collider_owners=owners,impulse_on_actor0_sign=sign)

    def test_real_collider_ids_distinguish_floor_wall_on_same_body(self):
        rows=[raw(i) for i in range(1,5)]+[raw(2,BASKET,APPLE,WALL,AC,(-.002,0.,0.))]
        contacts,_=self.decode(window(rows));result={c.body_b:c.force_on_a_w_n for c in contacts}
        self.assertAlmostEqual(result[FLOOR][2],.16*9.81)
        self.assertAlmostEqual(result[WALL][0],.06)
        self.assertNotIn(BASKET,result)

    def test_sign_is_explicit_not_flipped_to_make_support_positive(self):
        contacts,_=self.decode(window(),sign=-1)
        self.assertLess(contacts[0].force_on_a_w_n[2],0.)
        with self.assertRaises(ValueError):self.decode(window(),sign=None)

    def test_substep_release_veto_sums_multiple_contact_points(self):
        rows=[raw(actor1=HAND,collider1=HAND+'/Collider',impulse=(.00006,0.,0.)) for _ in range(3)]
        _,peaks=self.decode(window(rows))
        self.assertGreater(peaks[HAND],.01)

    def test_incomplete_bad_owner_or_unclassified_shape_rejected(self):
        for bad in (replace(window(),complete=False),replace(window(),physics_steps=0)):
            with self.assertRaises(ValueError):self.decode(bad)
        with self.assertRaises(ValueError):self.decode(window(),owners={})
        owners=dict(OWNERS);owners[BASKET+'/Unknown']=BASKET
        with self.assertRaisesRegex(ValueError,'Unclassified'):
            self.decode(window([raw(collider1=BASKET+'/Unknown')]),owners=owners)

    def test_bounds_transform_and_clearance_are_conservative(self):
        q=(0.,0.,math.sqrt(.5),math.sqrt(.5))
        a=M.world_bounds((-.01,-.04,-.02),(.01,.04,.02),(1.,2.,3.),q)
        self.assertAlmostEqual(a[0][0],.96)
        self.assertAlmostEqual(a[1][1],2.01)
        b=((-1.,-1.,-1.),(1.,1.,1.));self.assertEqual(M.separation_lower_bound(b,b),0.)
        self.assertAlmostEqual(M.separation_lower_bound(b,((2.,-1.,-1.),(3.,1.,1.))),1.)

    def test_measured_safety_never_assumes_all_robot_contacts_safe(self):
        foot=ROBOT+'/foot';ground='/World/Ground'
        w=window([raw(actor0=foot,actor1=ground,collider0=foot+'/Collider',collider1=ground+'/Plane')])
        kwargs=dict(robot_actors=(foot,HAND),hand_actors=(HAND,),fruit_actor=APPLE,basket_actor=BASKET,
                    root_position_w_m=(0.,0.,.8),root_orientation_xyzw=(0.,0.,0.,1.),expected_root_height_m=.8)
        self.assertTrue(M.measured_safety(w,policy=M.SafetyPolicy(),**kwargs)['unsafe_collision'])
        policy=M.SafetyPolicy(allowed_actor_pairs=((foot,ground),))
        self.assertFalse(M.measured_safety(w,policy=policy,**kwargs)['unsafe_collision'])
        kwargs['root_position_w_m']=(0.,0.,.6)
        self.assertTrue(M.measured_safety(w,policy=policy,**kwargs)['fallen'])


    def test_raw_report_direction_requires_nonzero_same_last_substep(self):
        kwargs=dict(fruit_actor=APPLE,sensor_forces={HAND:(1.,0.,0.)},last_physics_step=4,
                    impulse_on_actor0_sign=1)
        self.assertEqual(M.compare_raw_contact_direction(window([]),**kwargs),())
        earlier=window([raw(3,actor1=HAND,collider1=HAND+'/Collider',impulse=(.01,0.,0.))])
        self.assertEqual(M.compare_raw_contact_direction(earlier,**kwargs),())
        positive=window([raw(4,actor1=HAND,collider1=HAND+'/Collider',impulse=(.01,0.,0.))])
        checks=M.compare_raw_contact_direction(positive,**kwargs)
        self.assertEqual(len(checks),1);self.assertAlmostEqual(checks[0]['direction_cosine'],1.)
        kwargs['impulse_on_actor0_sign']=-1
        with self.assertRaisesRegex(ValueError,'sign/pairing disagrees'):
            M.compare_raw_contact_direction(positive,**kwargs)

    def test_safety_allows_retained_fruit_basket_but_not_neighbor_hand(self):
        other=BASE+'/Apple_01'
        kwargs=dict(robot_actors=(HAND,),hand_actors=(HAND,),fruit_actor=APPLE,fruit_actors=(APPLE,other),
            basket_actor=BASKET,root_position_w_m=(0.,0.,.8),root_orientation_xyzw=(0.,0.,0.,1.),
            expected_root_height_m=.8,policy=M.SafetyPolicy())
        deposited=window([raw(actor0=other,actor1=BASKET,collider0=other+'/Collider')])
        self.assertFalse(M.measured_safety(deposited,**kwargs)['unsafe_collision'])
        neighbor=window([raw(actor0=other,actor1=HAND,collider0=other+'/Collider',collider1=HAND+'/Collider')])
        self.assertTrue(M.measured_safety(neighbor,**kwargs)['unsafe_collision'])


class Tensor:
    def __init__(self,v):self.v=copy.deepcopy(v)
    def __getitem__(self,key):
        if isinstance(key,tuple):
            i,ids=key;return Tensor([self.v[i][j] for j in ids])
        value=self.v[key];return Tensor(value) if isinstance(value,list) else value
    def detach(self):return self
    def cpu(self):return self
    def tolist(self):return copy.deepcopy(self.v)


def canonical(t):
    def convert(v):
        if len(v)==4 and not isinstance(v[0],list):return [v[1],v[2],v[3],v[0]]
        return [convert(x) for x in v]
    return Tensor(convert(t.v))


class NativeReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.geometry=dict(collider_owners=OWNERS,actor_bounds={
            APPLE:((-.02,-.02,-.02),(.02,.02,.02)),BASKET:((-.17,-.15,-.01),(.17,.15,.12)),
            HAND:((-.01,-.01,-.01),(.01,.01,.01)),PALM:((-.02,-.02,-.02),(.02,.02,.02))},
            rigid_actor_paths=[APPLE,BASKET,HAND,PALM])
        policy=M.SafetyPolicy()
        proof=dict(report_impulse_on_actor0_sign=1,report_impulse_frame='world',
            raw_reader_contract='mounted_native_window_v1',
            native_identity_map_sha256=M.digest(self.geometry),safety_policy_sha256=M.digest(asdict(policy)),synthetic=True)
        self.proof=Path(self.tmp.name)/'synthetic_proof.json';self.proof.write_text(json.dumps(proof))
        proofref=dict(path=str(self.proof),sha256=M.hashlib.sha256(self.proof.read_bytes()).hexdigest())
        data=NS(root_pos_w=Tensor([[0.,0.,.02]]),root_quat_w=Tensor([[1.,0.,0.,0.]]),
                root_lin_vel_w=Tensor([[0.,0.,0.]]),root_ang_vel_w=Tensor([[0.,0.,0.]]),com_pos_b=Tensor([[[0.,0.,0.]]]))
        robot=NS(data=NS(root_pos_w=Tensor([[0.,0.,.8]]),root_quat_w=Tensor([[1.,0.,0.,0.]]),
            body_pos_w=Tensor([[[.3,0.,.02],[.4,0.,.02]]]),body_quat_w=Tensor([[[1.,0.,0.,0.],[1.,0.,0.,0.]]])),
            find_bodies=lambda names,**kw:([0,1],names))
        self.env=NS(cfg=NS(scene=NS(apple=NS(prim_path=APPLE),robot=NS(init_state=NS(pos=(0.,0.,.8)))),
            robot=NS(contact_bodies=['thumb'],grasp_palm_body='palm'),fruit=NS(half_extents=(.02,.02,.02)),mounted_target=NS(target_id='A'),
            mounted_spec=NS(robot_prim_path=ROBOT),decimation=4),physics_dt=1/120,step_dt=1/30,
            episode_length_buf=[0],_sim_step_counter=0,_mounted_plan=dict(body_path=BASKET,shapes=[dict(path=FLOOR),dict(path=WALL)]),
            _mounted_admission=dict(proofs=dict(shape_contacts=proofref)),_apple=NS(data=data),_robot=robot,
            scene=NS(env_origins=Tensor([[0.,0.,0.]])),get_state=lambda:{'hand_open':[True],'apple_attached':[False]})
        self.reader=M.NativeMountedTelemetryReader(safety_policy=policy)
        native=types.ModuleType('omni.usd');native.get_context=lambda:NS(get_stage_id=lambda:99)
        self.native_modules={'omni':types.ModuleType('omni'),'omni.usd':native}
        compat=types.ModuleType(PKG+'.compat');compat.as_torch=lambda x:x;compat.canonical_quat=canonical
        self.native_modules[PKG+'.compat']=compat

    def attach(self):
        source=Mock()
        with patch.dict(sys.modules,self.native_modules),patch.object(M,'inspect_collision_geometry',return_value=copy.deepcopy(self.geometry)), \
             patch.object(M,'NativePhysxReportSource',return_value=source):
            self.reader.attach(self.env,object())
        return source

    def complete(self,rows=None):
        self.reader.begin_interval(self.env)
        rows=[raw(i) for i in range(1,5)] if rows is None else rows
        for step in range(1,5):self.reader.buffer.add_contacts(step,[r for r in rows if r.physics_step==step])
        self.env._sim_step_counter=4;self.env.episode_length_buf=[1]
        self.reader.finish_interval(self.env)

    def test_no_zero_force_startup_claim_before_completed_native_interval(self):
        self.attach()
        with self.assertRaisesRegex(ValueError,'prime'):
            self.reader._fresh(self.env,0,0.)

    def test_native_buffer_reads_create_actual_frame_and_measured_safety(self):
        source=self.attach();self.complete()
        motion=V.PoseTwist(1/30,(0.,0.,0.),(0.,0.,0.,1.))
        with patch.dict(sys.modules,self.native_modules):
            f=self.reader(self.env,1,1/30,motion);safety=self.reader.safety(self.env,1,1/30)
        self.assertEqual(f.contacts[0].body_b,FLOOR)
        self.assertAlmostEqual(f.contacts[0].force_on_a_w_n[2],1.5696)
        self.assertAlmostEqual(f.releases[0].minimum_hand_separation_m,.27)
        self.assertFalse(f.releases[0].held)
        self.assertFalse(safety['fallen']);self.assertFalse(safety['unsafe_collision'])
        self.assertEqual(safety['source_reference'],f.calibration_reference)
        self.reader.close();source.close.assert_called_once()
        with self.assertRaises(ValueError):self.reader._fresh(self.env,1,1/30)
        with self.assertRaises(ValueError):self.reader.attach(self.env,object())

    def test_palm_envelope_overlap_never_fabricates_hand_separation(self):
        self.attach();self.complete()
        self.env._robot.data.body_pos_w=Tensor([[[.3,0.,.02],[0.,0.,.02]]])
        with patch.dict(sys.modules,self.native_modules):
            f=self.reader(self.env,1,1/30,V.PoseTwist(1/30,(0.,0.,0.),(0.,0.,0.,1.)))
        self.assertEqual(f.releases[0].minimum_hand_separation_m,0.)

    def test_source_attached_fruit_cannot_be_reported_as_released(self):
        self.attach();self.complete()
        self.env.get_state=lambda:{'hand_open':[True],'apple_attached':[True]}
        with patch.dict(sys.modules,self.native_modules):
            f=self.reader(self.env,1,1/30,V.PoseTwist(1/30,(0.,0.,0.),(0.,0.,0.,1.)))
        self.assertTrue(f.releases[0].held)

    def test_unproven_native_sign_cannot_attach_or_subscribe(self):
        value=json.loads(self.proof.read_text());value.pop('report_impulse_on_actor0_sign')
        self.proof.write_text(json.dumps(value))
        self.env._mounted_admission['proofs']['shape_contacts']['sha256']=M.hashlib.sha256(self.proof.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError,'sign/frame/identity'):
            self.attach()


    def test_full_inventory_all_native_bodies_and_pair_contacts_persist(self):
        other=BASE+'/Apple_01';oc=other+'/Collider'
        self.geometry['collider_owners'][oc]=other
        self.geometry['actor_bounds'][other]=((-.02,-.02,-.02),(.02,.02,.02))
        self.geometry['rigid_actor_paths'].append(other)
        proof=json.loads(self.proof.read_text());proof['native_identity_map_sha256']=M.digest(self.geometry)
        self.proof.write_text(json.dumps(proof))
        self.env._mounted_admission['proofs']['shape_contacts']['sha256']=M.hashlib.sha256(self.proof.read_bytes()).hexdigest()
        obj=copy.deepcopy(self.env._apple);obj.data.root_pos_w=Tensor([[.045,0.,.02]])
        self.env.active_target_id='A'
        self.env.dense_fruit_inventory=lambda: (
            dict(target_id='A',body_id=APPLE,object=self.env._apple,half_extents_m=(.02,.02,.02),mass_kg=.16,attached=False),
            dict(target_id='B',body_id=other,object=obj,half_extents_m=(.02,.02,.02),mass_kg=.16,attached=False))
        source=self.attach()
        self.assertIn(other,source.attach.call_args.args[1])
        self.complete([raw(i) for i in range(1,5)]+[raw(4,actor1=other,collider1=oc,impulse=(.001,0.,0.))])
        self.env.active_target_id='B'
        with patch.dict(sys.modules,self.native_modules):
            frame=self.reader(self.env,1,1/30,V.PoseTwist(1/30,(0.,0.,0.),(0.,0.,0.,1.)))
        self.assertEqual([r.target_id for r in frame.fruits],['A','B'])
        pairs=[frozenset((c.body_a,c.body_b)) for c in frame.contacts]
        self.assertEqual(pairs.count(frozenset((APPLE,other))),1)
        self.assertEqual(len(frame.releases),2)


if __name__=='__main__':unittest.main()
