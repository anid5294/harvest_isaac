"""Pure geometry and mocked USD authoring; never launches Isaac/physics."""
from dataclasses import replace
import builtins
import importlib.util
import math
from pathlib import Path, PurePosixPath
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("mounted_basket_spawn_test", ROOT / "harvest_rl/harvest_rl/orchard_mounted_basket.py")
M = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = M
SPEC.loader.exec_module(M)


def request(**kwargs):
    return M.MountedBasketSpec(enabled=True, parent_link_path="/World/envs/env_0/Robot/pelvis",
                               mount_position_m=(.2, 0., .1), **kwargs)


class PlanTests(unittest.TestCase):
    def test_disabled_has_no_stage_reads_or_imports(self):
        original = builtins.__import__
        def guarded(name, *a, **kw):
            if name.startswith(("pxr", "isaac", "omni")):
                raise AssertionError("disabled imported runtime dependency")
            return original(name, *a, **kw)
        with patch("builtins.__import__", side_effect=guarded):
            self.assertIsNone(M.build_basket_plan(M.MountedBasketSpec()))
            self.assertIsNone(M.spawn_mounted_basket(None, M.MountedBasketSpec()))

    def test_explicit_mount_paths_and_units_are_required(self):
        bad = [replace(request(), parent_link_path=None), replace(request(), mount_position_m=None),
               replace(request(), parent_link_path="/World/envs/env_0/Apple_00"),
               replace(request(), parent_link_path="{ENV_REGEX_NS}/Robot/pelvis"),
               replace(request(), basket_prim_path="/World/envs/env_0/Robot/pelvis/Basket"),
               replace(request(), joint_path=request().basket_prim_path),
               replace(request(), mount_position_m=(0., 0., float('nan'))),
               replace(request(), mount_orientation_xyzw=(0., 0., 0., 2.)),
               replace(request(), inner_size_m=(.3, -.2, .1)), replace(request(), dry_mass_kg=0.),
               replace(request(), wall_thickness_m=float('inf'))]
        for spec in bad:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                M.build_basket_plan(spec)

    def test_five_compound_boxes_open_top_without_overlapping_volume(self):
        p = M.build_basket_plan(request())
        self.assertEqual(len(p['shapes']), 5)
        self.assertEqual(p['frame'], 'inner_floor_surface_center_z_up')
        floor = p['shapes'][0]
        self.assertEqual(floor['position_b_m'][2]+floor['size_m'][2]/2, 0.)
        for i, a in enumerate(p['shapes']):
            for b in p['shapes'][i+1:]:
                overlaps = [min(a['position_b_m'][k]+a['size_m'][k]/2,
                                b['position_b_m'][k]+b['size_m'][k]/2)-
                            max(a['position_b_m'][k]-a['size_m'][k]/2,
                                b['position_b_m'][k]-b['size_m'][k]/2) for k in range(3)]
                self.assertTrue(any(x <= 1e-12 for x in overlaps))
        # No roof collider spans the mouth.
        self.assertFalse(any(s['position_b_m'][2] >= p['inner_size_m'][2]
                             for s in p['shapes']))

    def test_mass_inertia_are_dry_only_and_positive_about_com(self):
        p = M.build_basket_plan(request())
        self.assertAlmostEqual(sum(s['dry_mass_contribution_kg'] for s in p['shapes']), .5)
        self.assertEqual(p['payload_mass_added_kg'], 0.)
        self.assertEqual(p['center_of_mass_b_m'][:2], [0., 0.])
        self.assertTrue(all(x > 0 for x in p['diagonal_inertia_kg_m2']))
        doubled = M.build_basket_plan(replace(request(), dry_mass_kg=1.))
        for a, b in zip(p['diagonal_inertia_kg_m2'], doubled['diagonal_inertia_kg_m2']):
            self.assertAlmostEqual(2*a, b)
        self.assertFalse(p['physics_validated'])
        self.assertFalse(p['mount_selected'])

    def test_fixed_joint_and_exact_contact_paths_no_virtual_floor_body(self):
        p = M.build_basket_plan(request())
        self.assertFalse(p['fixed_joint']['breakable'])
        self.assertTrue(p['fixed_joint']['exclude_from_articulation'])
        self.assertTrue(p['fixed_joint']['collision_enabled'])
        self.assertEqual(p['fixed_joint']['body0'], request().parent_link_path)
        self.assertEqual(p['contact_ids']['basket_body_id'], p['body_path'])
        self.assertEqual(p['contact_ids']['floor_contact_id'], p['shapes'][0]['path'])
        self.assertEqual(len(p['contact_ids']['wall_contact_ids']), 4)


    def test_capacity_covers_full_frozen_inventory_and_actual_payload(self):
        fruits=[dict(target_id=str(i),half_extents_m=(.037,.037,.036),mass_kg=.16) for i in range(3)]
        plan=M.inventory_capacity_plan(request(inner_size_m=(.36,.32,.15)),fruits)
        self.assertTrue(plan['fits']);self.assertEqual(plan['feasible_count'],3)
        self.assertAlmostEqual(plan['payload_limit_kg'],.48)
        self.assertEqual(plan['payload_mass_added_to_body_kg'],0.)
        self.assertFalse(plan['structural_load_validated'])
        first=M.choose_empty_deposit_slot(plan,[],fruits[0]['half_extents_m'])
        second=M.choose_empty_deposit_slot(plan,[first],fruits[1]['half_extents_m'])
        self.assertNotEqual(first,second)
        self.assertIsNone(M.choose_empty_deposit_slot(plan,plan['slots_b_m'],fruits[0]['half_extents_m']))
        crowded=M.inventory_capacity_plan(request(inner_size_m=(.36,.32,.15)),fruits*1+[dict(target_id=str(i),half_extents_m=(.037,.037,.036),mass_kg=.16) for i in range(3,9)])
        self.assertFalse(crowded['fits'])
        with self.assertRaises(ValueError):M.inventory_capacity_plan(request(),fruits+[fruits[0]])

    def test_capacity_encloses_out_of_plane_rotation_not_just_xy(self):
        fruit=dict(target_id='tall',half_extents_m=(.01,.01,.10),mass_kg=.16)
        plan=M.inventory_capacity_plan(request(inner_size_m=(.36,.32,.15)),[fruit])
        self.assertFalse(plan['fits'])
        self.assertGreater(plan['slot_radius_m'],.10)

    def test_one_mount_home_enclosure_does_not_claim_path_or_balance(self):
        model=dict(stage_meters_per_unit=1,unsupported_shapes=[],asset_sha256='a'*64,
            bodies=[dict(name='pelvis',local_collision_aabb=None),
                    dict(name='camera',local_collision_aabb=dict(min=[-.04,-.04,-.04],max=[.04,.04,.04]))],
            joints=[dict(name='camera_fixed',parent='pelvis',child='camera',axis=None,
                frame0=dict(position=[.3,0.,0.],quaternion_xyzw=[0.,0.,0.,1.]),
                frame1=dict(position=[0.,0.,0.],quaternion_xyzw=[0.,0.,0.,1.]))])
        original=M.screen_mount_against_robot_model(replace(request(),mount_position_m=(.35,0.,.02)),model,{})
        self.assertFalse(original['home_collision_enclosure_clear'])
        lower=M.screen_mount_against_robot_model(replace(request(),mount_position_m=(.35,0.,-.22)),model,{})
        self.assertTrue(lower['home_collision_enclosure_clear'])
        self.assertEqual(len(lower['pairs']),5)
        self.assertFalse(lower['native_validated']);self.assertFalse(lower['placement_path_validated'])
        self.assertFalse(lower['balance_validated'])


# Deliberately limited USD recording double: it checks API authoring/ownership,
# not real USD composition, articulation constraint compatibility or dynamics.
class Matrix:
    def __init__(self, translation=(0., 0., 0.), scale=1.):
        self.translation, self.scale = tuple(translation), scale

    def TransformDir(self, v):
        return tuple(self.scale*x for x in v)

    def GetInverse(self):
        return Matrix(tuple(-x for x in self.translation))

    def __mul__(self, other):
        return Matrix(tuple(a+b for a, b in zip(self.translation, other.translation)))

    def __getitem__(self, i):
        return ([self.scale if i == j else 0. for j in range(3)]+[0.]) if i < 3 else [*self.translation, 1.]


class Prim:
    def __init__(self, stage, path, kind='', valid=True, rigid=False):
        self.stage, self.path, self.kind, self.valid = stage, path, kind, valid
        self.rigid, self.attrs, self.matrix = rigid, {}, Matrix()

    def IsValid(self): return self.valid
    def IsPseudoRoot(self): return self.path == '/'
    def HasAPI(self, api): return self.rigid and api is RigidAPI
    def GetParent(self): return self.stage.GetPrimAtPath(str(PurePosixPath(self.path).parent))
    def __bool__(self): return self.valid


class Stage:
    def __init__(self):
        self.prims = {}
        self.fail_path = None
        for path in ('/', '/World', '/World/envs', '/World/envs/env_0',
                     '/World/envs/env_0/Robot', '/World/envs/env_0/Robot/pelvis'):
            self.prims[path] = Prim(self, path, rigid=path.endswith('pelvis'))
        self.prims['/World/envs/env_0'].matrix = Matrix((5., 0., 0.))
        self.prims['/World/envs/env_0/Robot/pelvis'].matrix = Matrix((5., 2., 1.))
        self.meters, self.up = 1., 'Z'

    def GetPrimAtPath(self, path): return self.prims.get(str(path), Prim(self, str(path), valid=False))
    def RemovePrim(self, path):
        for p in list(self.prims):
            if p == path or p.startswith(path+'/'):
                del self.prims[p]


class Value:
    def __init__(self, prim, name): self.prim, self.name = prim, name
    def Set(self, value): self.prim.attrs[self.name] = value
    def SetTargets(self, value): self.Set(value)
    def Get(self): return self.prim.attrs.get(self.name, True)


class API:
    def __init__(self, prim): self.prim = prim
    @classmethod
    def Apply(cls, prim):
        if cls is RigidAPI: prim.rigid = True
        return cls(prim)
    def __getattr__(self, name):
        if name.startswith('Create'):
            key = name[6:]
            def attr(*args):
                result = Value(self.prim, key)
                if args: result.Set(args[0])
                return result
            return attr
        if name.startswith('Get'):
            return lambda: Value(self.prim, name[3:])
        raise AttributeError(name)


class RigidAPI(API): pass
class CollisionAPI(API): pass
class MassAPI(API): pass


class Geometry(API):
    @classmethod
    def Define(cls, stage, path):
        if stage.fail_path == path: raise RuntimeError('synthetic authoring failure')
        p = Prim(stage, path, cls.__name__)
        stage.prims[path] = p
        return cls(p)
    def GetPrim(self): return self.prim
    def MakeMatrixXform(self): return Value(self.prim, 'matrix')
    def AddTranslateOp(self): return Value(self.prim, 'translate')
    def AddScaleOp(self): return Value(self.prim, 'scale')


class Cube(Geometry): pass
class Xform(Geometry): pass
class FixedJoint(Geometry): pass


def pxr_double():
    class Transform:
        def __init__(self): self.translation = (0., 0., 0.)
        def SetTranslation(self, value): self.translation = value
        def SetRotation(self, value): self.rotation = value
        def GetMatrix(self): return Matrix(self.translation)
    class Cache:
        def __init__(self, *args): pass
        def GetLocalToWorldTransform(self, prim): return prim.matrix
    pxr = ModuleType('pxr')
    pxr.Gf = SimpleNamespace(Vec3d=lambda *x: tuple(x), Vec3f=lambda *x: tuple(x),
        Quatd=lambda *x: tuple(x), Quatf=lambda *x: tuple(x), Rotation=lambda x:x, Transform=Transform)
    pxr.Sdf = SimpleNamespace(Path=lambda x:x)
    pxr.Usd = SimpleNamespace(TimeCode=SimpleNamespace(Default=lambda:None))
    pxr.UsdGeom = SimpleNamespace(GetStageUpAxis=lambda s:s.up, Tokens=SimpleNamespace(z='Z'),
        GetStageMetersPerUnit=lambda s:s.meters, XformCache=Cache, Xform=Xform, Cube=Cube)
    pxr.UsdPhysics = SimpleNamespace(RigidBodyAPI=RigidAPI, CollisionAPI=CollisionAPI,
                                     MassAPI=MassAPI, FixedJoint=FixedJoint)
    return pxr


class AuthoringTests(unittest.TestCase):
    def run_spawn(self, stage, spec=None):
        with patch.dict(sys.modules, {'pxr': pxr_double()}):
            return M.spawn_mounted_basket(stage, spec or request())

    def test_one_dynamic_body_five_colliders_and_physical_fixed_joint(self):
        stage = Stage(); before = set(stage.prims)
        result = self.run_spawn(stage)
        created = [stage.prims[p] for p in set(stage.prims)-before]
        self.assertEqual(sum(p.rigid for p in created), 1)
        self.assertEqual(sum(p.kind == 'Cube' for p in created), 5)
        body = stage.prims[result['body_path']]
        self.assertFalse(body.attrs['KinematicEnabledAttr'])
        self.assertEqual(body.attrs['MassAttr'], .5)
        joint = stage.prims[result['joint_path']]
        self.assertEqual(joint.attrs['Body0Rel'], [request().parent_link_path])
        self.assertEqual(joint.attrs['Body1Rel'], [result['body_path']])
        self.assertEqual(joint.attrs['LocalPos0Attr'], (.2, 0., .1))
        self.assertTrue(joint.attrs['ExcludeFromArticulationAttr'])
        self.assertTrue(math.isinf(joint.attrs['BreakForceAttr']))
        self.assertTrue(all(stage.prims[s['path']].attrs['CollisionEnabledAttr'] for s in result['shapes']))
        self.assertTrue(result['usd_authored'])
        self.assertFalse(result['physics_validated'])

    def test_container_transform_is_removed_from_initial_body_pose(self):
        stage = Stage(); result = self.run_spawn(stage)
        position = stage.prims[result['body_path']].attrs['matrix'].translation
        for actual, expected in zip(position, (.2, 2., 1.1)):
            self.assertAlmostEqual(actual, expected)

    def test_invalid_parent_stage_units_scale_and_existing_paths_fail_before_writes(self):
        for kind in ('missing', 'notrigid', 'disabled', 'scale', 'units', 'axis', 'existing'):
            stage = Stage(); parent = stage.prims[request().parent_link_path]
            if kind == 'missing': del stage.prims[parent.path]
            elif kind == 'notrigid': parent.rigid = False
            elif kind == 'disabled': parent.attrs['RigidBodyEnabledAttr'] = False
            elif kind == 'scale': parent.matrix = Matrix(scale=2.)
            elif kind == 'units': stage.meters = .01
            elif kind == 'axis': stage.up = 'Y'
            elif kind == 'existing': stage.prims[request().basket_prim_path] = Prim(stage, request().basket_prim_path)
            before = set(stage.prims)
            with self.subTest(kind=kind), self.assertRaises((ValueError, FileExistsError)):
                self.run_spawn(stage)
            self.assertEqual(before, set(stage.prims))

    def test_authoring_failure_removes_only_new_owned_paths(self):
        stage = Stage(); before = set(stage.prims)
        stage.fail_path = request().basket_prim_path+'/WallXPos'
        with self.assertRaisesRegex(RuntimeError, 'synthetic'):
            self.run_spawn(stage)
        self.assertEqual(before, set(stage.prims))

    def test_no_implicit_joint_container_or_nested_rigid_body_authoring(self):
        for spec, nested in ((replace(request(), joint_path="/World/envs/env_0/Uncreated/Joint"), False),
                             (request(), True)):
            stage = Stage()
            if nested:
                stage.prims['/World/envs/env_0'].rigid = True
            before = set(stage.prims)
            with self.assertRaises(ValueError):
                self.run_spawn(stage, spec)
            self.assertEqual(before, set(stage.prims))


if __name__ == '__main__': unittest.main()
