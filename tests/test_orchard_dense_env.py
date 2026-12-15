"""Simulator-free physical-inventory view and configuration isolation tests."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

ROOT=Path(__file__).resolve().parents[1]
def load(name):
    spec=importlib.util.spec_from_file_location(name, ROOT/'harvest_rl/harvest_rl'/f'{name}.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
M=load('orchard_dense_env'); C=load('orchard_dense_env_cfg')

def fruit(i):
    return dict(id=i,center=[i*.1,0.,1.],anchor=[i*.1,0.,1.07],half_extents=[.03]*3,
                radius=.03,mass=.16,stem_length=.04,stem_break_force=14.+i)
def rows():
    return [dict(target_id=str(i),fruit_id=i,fruit=fruit(i),feasibility={'status':'unresolved'}) for i in range(4)]
def cfg():
    return NS(scene=NS(num_envs=1,tree=NS(spawn=NS(usd_path='old.usda')),
        apple=NS(prim_path='old',init_state=NS(pos=(0.,0.,0.)),spawn=NS(mass_props=NS(mass=.1),collision_props=NS(collision_enabled=False),rigid_props=NS(kinematic_enabled=True))),
        apple_contact=NS(prim_path='old',filter_prim_paths_expr=['basket','hand','wood']),
        stem=NS(prim_path='old',spawn=NS(height=.02),init_state=NS(pos=(0,0,0)))),
        action_mode='delta',terminate_on_success=True,terminate_on_failure=True)
def view():
    x=M.DenseInventoryMixin();x.cfg=NS();x._dense_records={}
    x._dense_started=False;x._dense_in_interval=False;x.actions=[.1,.2];x._prev_actions=[.05,.15];x.episode_length_buf=[500];x._joint_targets=[1.,2.]
    for row in rows():
        f=NS(**row['fruit']); buffers={k:[row['fruit_id']] for k in M.FRUIT_BUFFERS}
        buffers['apple_attached']=[True]
        x._dense_records[row['target_id']]=dict(fruit=f,object=object(),contact=object(),body_id=f'/Apple_{f.id}',buffers=buffers)
    x._bind_dense_view('0');return x

class DenseTests(unittest.TestCase):
    def test_all_source_fruit_remain_independent_collidable(self):
        original=cfg();before=copy.deepcopy(original)
        c=C.configure_dense_inventory(original,rows(),'dense.usda',2)
        self.assertEqual(vars(original.scene.apple.spawn.rigid_props),vars(before.scene.apple.spawn.rigid_props))
        for i in range(4):
            a=getattr(c.scene,'apple' if i==0 else f'dense_apple_{i}')
            contact=getattr(c.scene,'apple_contact' if i==0 else f'dense_contact_{i}')
            self.assertEqual(a.prim_path,f'{{ENV_REGEX_NS}}/Apple_{i}')
            self.assertEqual(a.init_state.pos,tuple(fruit(i)['center']))
            self.assertEqual(a.spawn.mass_props.mass,.16)
            self.assertFalse(a.spawn.rigid_props.kinematic_enabled)
            self.assertTrue(a.spawn.collision_props.collision_enabled)
            self.assertEqual(contact.prim_path,a.prim_path)
            self.assertEqual(contact.filter_prim_paths_expr,['basket','hand','wood'])
        self.assertEqual(c.dense_initial_target_id,'2')
        self.assertEqual(len(c.dense_inventory),4)
        self.assertTrue(all(r['feasibility']['status']=='unresolved' for r in c.dense_inventory))

    def test_source_identity_validation(self):
        r=rows();r[1]['fruit_id']=0
        with self.assertRaises(ValueError): C.configure_dense_inventory(cfg(),r,'dense.usda')
        with self.assertRaises(ValueError): C.configure_dense_inventory(cfg(),rows(),'dense.usda',99)

    def test_target_switch_preserves_physical_history_and_all_stems(self):
        x=view();old=(x.actions,x._prev_actions,x.episode_length_buf,x._joint_targets)
        first=x._dense_records['0']['buffers']['apple_attached'];first[0]=False
        x.select_target('1')
        self.assertIs(x.actions,old[0]);self.assertIs(x._prev_actions,old[1]);self.assertIs(x.episode_length_buf,old[2]);self.assertIs(x._joint_targets,old[3])
        self.assertTrue(x.apple_attached[0]);x.select_target('0');self.assertFalse(x.apple_attached[0])
        self.assertEqual(len(x.dense_fruit_inventory()),4)

    def test_rebound_stem_buffers_are_isolated_and_active_view_restored(self):
        x=view();x.select_target('2')
        x._for_each_dense_fruit(lambda: setattr(x,'stem_tension',[100+int(x.active_target_id)]))
        self.assertEqual(x.active_target_id,'2');self.assertEqual(x.stem_tension,[102])
        self.assertEqual([r['buffers']['stem_tension'] for r in x._dense_records.values()],[[100],[101],[102],[103]])

    def test_switch_forbidden_inside_native_interval_no_implicit_reset(self):
        x=view();x._dense_in_interval=True
        with self.assertRaises(RuntimeError):x.select_target('1')
        self.assertEqual(x.active_target_id,'0')
        x.begin_dense_episode()
        with self.assertRaises(RuntimeError):x.begin_dense_episode()

    def test_fruit_state_reads_do_not_change_selected_id(self):
        x=view();x.get_state=lambda:{'attached':x.apple_attached,'id':x.active_target_id}
        x._dense_records['1']['buffers']['apple_attached'][0]=False
        states=x.inventory_states()
        self.assertFalse(states['1']['attached'][0]);self.assertTrue(states['0']['attached'][0])
        self.assertEqual(x.active_target_id,'0')

if __name__=='__main__':unittest.main()
