"""Opt-in config/proof/lifecycle tests with recording runtime substitutes only."""
import copy
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
PKG = '_mounted_env_test'
package = types.ModuleType(PKG); package.__path__ = [str(ROOT/'harvest_rl/harvest_rl')]
sys.modules[PKG] = package
spec = importlib.util.spec_from_file_location(PKG+'.orchard_mounted_env', ROOT/'harvest_rl/harvest_rl/orchard_mounted_env.py')
M = importlib.util.module_from_spec(spec);sys.modules[spec.name] = M;spec.loader.exec_module(M)
B = sys.modules[PKG+'.orchard_mounted_basket']
C = sys.modules[PKG+'.harvest_cycle']
NS = types.SimpleNamespace


def cfg():
    def robot(position):
        return NS(prim_path='{ENV_REGEX_NS}/Robot', init_state=NS(pos=position, rot=(1, 0, 0, 0)),
            spawn=NS(articulation_props=NS(enabled_self_collisions=False)))
    scene = NS(num_envs=1, robot=robot((7., -3., .8)),
        cam_left_high=NS(synthetic_camera=True),
        apple_contact=NS(filter_prim_paths_expr=['{ENV_REGEX_NS}/BasketFloor']+
            [f'{{ENV_REGEX_NS}}/Robot/hand{i}' for i in range(14)]+['{ENV_REGEX_NS}/Tree/Wood/B0']),
        apple=NS(prim_path='{ENV_REGEX_NS}/Apple_00'))
    for name in M.LEGACY_BASKET_ENTITIES:
        setattr(scene, name, NS(legacy=name))
    return NS(scene=scene, robot=NS(articulation=robot((0., 0., .8))),
        sim=NS(device='cpu'),
        fruit=NS(id=28, mass=.16, half_extents=(.02, .02, .02), center=(7.,-2.,1.),anchor=(7.,-2.,1.06)), action_mode='delta', cameras=True,
        terminate_on_success=True, terminate_on_failure=True, episode_length_s=15.,
        apple_offset_xy=.08, apple_offset_z=.05, basket_offset_xy=.0, stem_break_force_range=(12, 25))


TARGET = C.FruitTarget('A', 'tree1', 28, .16, 119, 'a'*64)


def mount():
    return B.MountedBasketSpec(enabled=True, parent_link_path='/World/envs/env_0/Robot/pelvis',
                               mount_position_m=(.2, 0., -.1))  # Synthetic request, not selected mount.


def preview(**kwargs):
    return M.configure_parked_mounted_case(cfg(), mount(), TARGET, **kwargs)


def admitted_fixture(root,reader=None):
    """All artifacts are synthetic unit fixtures; never emitted as real admission."""
    c = preview(contact_reader=reader or Mock(), safety_reader=Mock(), prior_failures=0,
                runtime_review_reference='synthetic-unit-test-only')
    binding = dict(task_name=M.TASK_NAME, basket_plan_sha256=M._digest(c.mounted_plan), target=asdict(TARGET),
                   scene_binding_sha256=M._digest(M.parked_scene_binding(c)))
    def artifact(name, value):
        path = root/name;path.write_text(json.dumps(value))
        return dict(path=str(path), sha256=M.hashlib.sha256(path.read_bytes()).hexdigest())
    trace = artifact('synthetic_trace.json', {'synthetic': True})
    proofs = {}
    for category, predicates in (
        ('native_geometry', ('reset_collision_free','placement_withdrawal_clear','self_collision_enabled','fixed_base_stable')),
        ('shape_contacts', ('physical_initialization_valid','positive_contact_and_separation','floor_wall_identity_distinguished'))):
        value = dict(binding, category=category, passed=True, trace=trace)
        value.update({key: True for key in predicates})
        proofs[category] = artifact(category+'.json', value)
    parents = {key: artifact(key+'.json', value) for key,value in (
        ('smoke', {'synthetic':True, 'smoke_failures':3, 'historical_1002_failures':3}),
        ('historical_1002', {'synthetic':True, 'failures':3}),
        ('calibration_failed', {'synthetic':True, 'failures':1, 'status':'failed_stop_no_retry'}))}
    admission = dict(binding, schema='parked_mounted_admission_v1', runtime_review_reference=c.mounted_runtime_review_reference,
        prior_task_failures=0, preserved_stops=dict(smoke=3,historical_1002=3,calibration_failed=1),
        proofs=proofs,parent_ledgers=parents)
    ref = artifact('admission.json', admission)
    c.mounted_admission_reference, c.mounted_admission_sha256 = ref['path'], ref['sha256']
    return c


class ConfigTests(unittest.TestCase):
    def test_native_com_vector_shapes_are_validated_not_guessed(self):
        class Buffer:
            def __init__(self,value):self.value=value
            def __getitem__(self,index):return NS(tolist=lambda:self.value[index])
        for values in ([[0.,0.,.03]], [[[0.,0.,.03]]]):
            self.assertEqual(M.native_com_offset(NS(com_pos_b=Buffer(values))),(0.,0.,.03))
        for values in ([[0.,0.]], [[[0.,0.,float('nan')]]], [[[0.,0.,0.],[0.,0.,0.]]]):
            with self.assertRaises(ValueError):M.native_com_offset(NS(com_pos_b=Buffer(values)))

    def test_disabled_is_identity_and_no_change_to_scene(self):
        original=cfg(); before=copy.deepcopy(vars(original))
        result=M.configure_parked_mounted_case(original,B.MountedBasketSpec(),TARGET)
        self.assertIs(result,original)
        self.assertEqual(vars(original),before)

    def test_opt_in_removes_old_parts_preserves_stance_and_contact_columns(self):
        original=cfg();before=copy.deepcopy(original)
        result=M.configure_parked_mounted_case(original,mount(),TARGET)
        self.assertIsNot(result,original)
        self.assertTrue(all(getattr(result.scene,n) is None for n in M.LEGACY_BASKET_ENTITIES))
        self.assertTrue(all(getattr(original.scene,n) is not None for n in M.LEGACY_BASKET_ENTITIES))
        self.assertEqual(result.scene.robot.init_state.pos,(7.,-3.,.8))
        self.assertEqual(result.scene.apple_contact.filter_prim_paths_expr[1:],before.scene.apple_contact.filter_prim_paths_expr[1:])
        self.assertEqual(result.scene.apple_contact.filter_prim_paths_expr[0],mount().basket_prim_path)
        self.assertFalse(result.terminate_on_success);self.assertFalse(result.terminate_on_failure)
        self.assertIsNone(result.scene.cam_left_high)
        self.assertIsNotNone(original.scene.cam_left_high)
        self.assertFalse(original.scene.robot.spawn.articulation_props.enabled_self_collisions)
        self.assertTrue(result.scene.robot.spawn.articulation_props.enabled_self_collisions)
        self.assertEqual(result.mounted_plan['payload_mass_added_kg'],0.)

    def test_exact_target_robot_and_one_env_required(self):
        for change in ('fruit','robot','batch'):
            c=cfg()
            if change=='fruit':c.fruit.id=3
            if change=='robot':c.scene.robot.prim_path='/DifferentRobot'
            if change=='batch':c.scene.num_envs=2
            with self.assertRaises(ValueError):M.configure_parked_mounted_case(c,mount(),TARGET)

    def test_preview_is_not_runtime_admission_and_stops_preserve_counts(self):
        with self.assertRaisesRegex(ValueError,'real classified-contact'):
            M.validate_parked_runtime_inputs(preview())
        c=preview(contact_reader=Mock(),safety_reader=Mock(),prior_failures=3,
                  runtime_review_reference='synthetic',admission_reference='/not-created')
        with self.assertRaisesRegex(ValueError,'stopped reproduction'):
            M.validate_parked_runtime_inputs(c)
        with self.assertRaises(ValueError):preview(prior_failures=-1)

    def test_proof_binds_exact_geometry_and_retained_trace_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=admitted_fixture(Path(tmp));d=M.validate_parked_runtime_inputs(c)
            self.assertEqual(d['task_name'],M.TASK_NAME)
            Path(tmp,'synthetic_trace.json').write_text('changed')
            with self.assertRaisesRegex(ValueError,'physical admission trace'):
                M.validate_parked_runtime_inputs(c)

    def test_changed_plan_or_missing_floor_mapping_proof_never_admitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=admitted_fixture(Path(tmp))
            c.mounted_plan['dry_mass_kg']=999
            with self.assertRaisesRegex(ValueError,'plan/contact'):
                M.validate_parked_runtime_inputs(c)
        with tempfile.TemporaryDirectory() as tmp:
            c=admitted_fixture(Path(tmp));Path(tmp,'shape_contacts.json').unlink()
            with self.assertRaises(OSError):M.validate_parked_runtime_inputs(c)

    def test_different_stance_cannot_reuse_native_admission(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=admitted_fixture(Path(tmp));c.scene.robot.init_state.pos=(0.,0.,.8)
            with self.assertRaisesRegex(ValueError,'scene/target/review/history'):
                M.validate_parked_runtime_inputs(c)


    def test_dense_mount_preserves_all_physical_fruit_and_sizes_feasible_capacity(self):
        c=cfg();c.dense_setup_callback=None
        c.dense_inventory=tuple(dict(target_id=str(i),fruit_id=i,
            fruit=dict(id=i,mass=.16,half_extents=(.037,.037,.036))) for i in range(8))
        c.scene.dense_contact_7=copy.deepcopy(c.scene.apple_contact)
        reader=Mock();ref='reviewed-dense-unit-fixture'
        review=dict(scope='runtime_test_unvalidated',runtime_review_reference=ref,
            raw_reader_contract='mounted_native_window_v1',report_impulse_frame='world',
            report_impulse_on_actor0_sign=1,calibration_reference='a'*64)
        result=M.configure_dense_mounted_case(c,replace(mount(),inner_size_m=(.36,.32,.15)),feasible_target_ids=('0','1','2'),
            contact_reader=reader,safety_reader=reader.safety,prior_failures=0,
            runtime_review_reference=ref,contact_review=review,max_task_seconds=180)
        self.assertEqual(len(result.dense_inventory),8)
        self.assertEqual(result.dense_feasible_target_ids,('0','1','2'))
        self.assertEqual(result.dense_capacity_plan['feasible_count'],3)
        self.assertAlmostEqual(result.dense_capacity_plan['payload_limit_kg'],.48)
        self.assertIsNone(result.scene.pedestal)
        self.assertIsNotNone(c.scene.pedestal)
        self.assertEqual(result.scene.dense_contact_7.filter_prim_paths_expr[0],mount().basket_prim_path)
        self.assertFalse(result.dense_mount_validated)
        self.assertEqual(result.dense_integration_scope,'runtime_test_unvalidated')
        self.assertTrue(result.scene.robot.spawn.articulation_props.enabled_self_collisions)
        self.assertIs(result.dense_setup_callback,M._dense_spawn_mounted_basket)
        self.assertEqual(result.episode_length_s,180.)
        self.assertFalse(result.dense_camera_joint_filters)
        enabled=M.configure_dense_mounted_case(c,replace(mount(),inner_size_m=(.36,.32,.15)),feasible_target_ids=('0','1','2'),
            contact_reader=reader,safety_reader=reader.safety,prior_failures=0,
            runtime_review_reference=ref,contact_review=review,max_task_seconds=180,camera_joint_filters=True)
        self.assertTrue(enabled.dense_camera_joint_filters)
        self.assertTrue(enabled.scene.robot.spawn.articulation_props.enabled_self_collisions)
        self.assertEqual(enabled.dense_inventory,result.dense_inventory)
        self.assertEqual(enabled.scene.apple_contact.filter_prim_paths_expr,result.scene.apple_contact.filter_prim_paths_expr)
        self.assertFalse(hasattr(c,'dense_camera_joint_filters'))

    def test_dense_diagnostic_requires_sign_scope_history_and_full_capacity(self):
        c=cfg();c.dense_setup_callback=None
        c.dense_inventory=tuple(dict(target_id=str(i),fruit_id=i,
            fruit=dict(id=i,mass=.16,half_extents=(.037,.037,.036))) for i in range(8))
        reader=Mock();ref='reviewed-dense-unit-fixture'
        review=dict(scope='runtime_test_unvalidated',runtime_review_reference=ref,
            raw_reader_contract='mounted_native_window_v1',report_impulse_frame='world',
            report_impulse_on_actor0_sign=1,calibration_reference='a'*64)
        kwargs=dict(feasible_target_ids=('0','1','2'),contact_reader=reader,safety_reader=reader.safety,
            prior_failures=0,runtime_review_reference=ref,contact_review=review,max_task_seconds=180)
        with self.assertRaisesRegex(ValueError,'geometric capacity'):
            M.configure_dense_mounted_case(c,replace(mount(),inner_size_m=(.36,.32,.15)),**dict(kwargs,feasible_target_ids=tuple(str(i) for i in range(8))))
        with self.assertRaisesRegex(ValueError,'human review'):
            M.configure_dense_mounted_case(c,replace(mount(),inner_size_m=(.36,.32,.15)),**dict(kwargs,prior_failures=3))
        with self.assertRaisesRegex(ValueError,'convention'):
            M.configure_dense_mounted_case(c,replace(mount(),inner_size_m=(.36,.32,.15)),**dict(kwargs,contact_review=dict(review,report_impulse_on_actor0_sign=None)))
        with self.assertRaisesRegex(ValueError,'members'):
            M.configure_dense_mounted_case(c,replace(mount(),inner_size_m=(.36,.32,.15)),**dict(kwargs,feasible_target_ids=('100',)))


def runtime_stubs():
    """Only hooks/ownership are exercised; not native object APIs/dynamics."""
    modules={}
    def module(name,**values):
        obj=types.ModuleType(name);obj.__dict__.update(values);modules[name]=obj;return obj
    class Zeros(list):
        def clone(self):return Zeros(self)
    class Base:
        def __init__(self,cfg,*args,**kwargs):
            self.cfg=cfg;self.num_envs=1;self.device='cpu';self.max_episode_length=900
            self.episode_length_buf=[0];self.updated=0;self.reset_calls=0;self.applied=0;self._sim_step_counter=0
        def _update_task(self):self.updated+=1
        def _reset_idx(self,ids):self.reset_calls+=1
        def _pre_physics_step(self,actions):self.applied+=1
        def step(self,actions):
            self._pre_physics_step(actions);self._sim_step_counter+=4;self.episode_length_buf[0]+=1
            return 'synthetic-result'
        def close(self):pass
    class Actions:
        def __ne__(self,value):return NS(any=lambda:False)
    module('torch',zeros=lambda n,**kw:Actions() if isinstance(n,tuple) else Zeros([False]*n),bool=bool)
    module('isaaclab');module('isaaclab.assets',RigidObject=Mock(),RigidObjectCfg=Mock())
    for name in ('isaacsim','isaacsim.core','isaacsim.core.utils'):module(name)
    module('isaacsim.core.utils.stage',get_current_stage=Mock())
    module(PKG+'.baseline');module(PKG+'.baseline.pick_place_env',PickPlaceEnv=Base)
    module(PKG+'.compat',as_torch=lambda x:x,canonical_quat=lambda x:x)
    module(PKG+'.orchard_env',OrchardEnv=Base)
    module(PKG+'.pluck');module(PKG+'.pluck.env',PluckEnv=Base)
    return modules


class LifecycleTests(unittest.TestCase):
    def native_reader(self):
        return NS(native_interval_contract='mounted_native_window_v1',
                  buffer=NS(fail=Mock()),begin_interval=Mock(),finish_interval=Mock(),close=Mock(),
                  __call__=lambda *args:None)

    def test_missing_review_fails_before_parent_constructor(self):
        with patch.dict(sys.modules,runtime_stubs()):
            klass=M.make_parked_mounted_env_class()
            with self.assertRaisesRegex(ValueError,'real classified-contact'):
                klass(preview())

    def test_timeout_and_native_success_never_trigger_world_autoreset(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,runtime_stubs()):
            env=M.make_parked_mounted_env_class()(admitted_fixture(Path(tmp)))
            env.episode_length_buf=[899]
            terminated,truncated=env._get_dones()
            self.assertEqual(terminated,[False]);self.assertEqual(truncated,[False])
            self.assertTrue(env.mounted_timeout_reached)
            self.assertEqual(env.updated,1)

    def test_reset_and_stale_or_post_stop_actions_are_blocked(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,runtime_stubs()):
            env=M.make_parked_mounted_env_class()(admitted_fixture(Path(tmp)))
            env._reset_idx([0]);self.assertEqual(env.reset_calls,1)
            env._mounted_started=True
            with self.assertRaisesRegex(RuntimeError,'No world reset'):env._reset_idx([0])
            env._mounted_adapter=NS(stopped=False,last_sample=0)
            env._pre_physics_step('synthetic-action');self.assertEqual(env.applied,1)
            env.episode_length_buf=[1]
            with self.assertRaisesRegex(RuntimeError,'fresh mounted skill'):env._pre_physics_step('stale')
            env._mounted_adapter=NS(stopped=True,last_sample=1)
            with self.assertRaises(RuntimeError):env._pre_physics_step('after-stop')
            self.assertEqual(env.applied,1)

    def test_native_telemetry_prime_is_declared_one_shot_and_not_a_reset(self):
        class Reader:
            native_interval_contract='mounted_native_window_v1'
            def __init__(self):self.buffer=NS(fail=Mock());self.calls=[]
            def __call__(self,*args):raise AssertionError('not needed by this lifecycle fixture')
            def begin_interval(self,env):self.calls.append(('begin',env._sim_step_counter))
            def finish_interval(self,env):self.calls.append(('end',env._sim_step_counter))
            def close(self):self.calls.append(('close',))
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,runtime_stubs()):
            reader=Reader();env=M.make_parked_mounted_env_class()(admitted_fixture(Path(tmp),reader=reader))
            with self.assertRaisesRegex(RuntimeError,'Start the learned skill'):env.step('unapproved-pregrasp')
            env.prime_native_telemetry()
            self.assertEqual(reader.calls,[('begin',0),('end',4)])
            self.assertEqual(env.reset_calls,0)
            self.assertEqual(env.episode_length_buf,[1])
            with self.assertRaises(RuntimeError):env.prime_native_telemetry()
            with self.assertRaises(RuntimeError):env._reset_idx([0])
            env.close();self.assertEqual(reader.calls[-1],('close',))

    def test_incomplete_native_prime_latches_failure_without_another_step(self):
        class Reader:
            native_interval_contract='mounted_native_window_v1'
            def __init__(self):self.buffer=NS(fail=Mock())
            def __call__(self,*args):pass
            def begin_interval(self,env):pass
            def finish_interval(self,env):raise ValueError('lost native interval')
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,runtime_stubs()):
            reader=Reader();env=M.make_parked_mounted_env_class()(admitted_fixture(Path(tmp),reader=reader))
            with self.assertRaisesRegex(ValueError,'lost native interval'):env.prime_native_telemetry()
            reader.buffer.fail.assert_called_once()
            with self.assertRaises(RuntimeError):env.prime_native_telemetry()
            self.assertEqual(env._sim_step_counter,4)


if __name__=='__main__':unittest.main()
