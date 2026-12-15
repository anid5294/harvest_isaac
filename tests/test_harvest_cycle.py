"""Pure contracts; synthetic telemetry here is not simulator evidence."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
import unittest

PATH = Path(__file__).resolve().parents[1] / "harvest_rl/harvest_rl/harvest_cycle.py"
SPEC = importlib.util.spec_from_file_location("harvest_cycle_tested", PATH)
M = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = M
SPEC.loader.exec_module(M)


def targets():
    return [M.FruitTarget("A", "tree1", 28, .16, 4, "a"*64),
            M.FruitTarget("B", "tree1", 29, .16, 5, "a"*64),
            M.FruitTarget("C", "tree2", 3, .16, 6, "b"*64)]


def harvest(cycle, target, tick):
    cycle.select(target, admitted=True, stance_stable=True)
    cycle.observe(M.PhysicalEvidence(tick, target, True, opposing_grasp=True))
    cycle.observe(M.PhysicalEvidence(tick+1, target, True, opposing_grasp=True,
                                    physical_detachment_verified=True))
    cycle.observe(M.PhysicalEvidence(tick+2, target, True, released=True,
        inside_basket=True, support_chain_verified=True, settled_relative_samples=30,
        named_task_success=True))


class CycleTests(unittest.TestCase):
    def test_two_fruit_keep_identity_and_do_not_reset_inventory(self):
        c = M.HarvestCycle(targets())
        harvest(c, "A", 1)
        self.assertFalse(c.tree_complete("tree1"))
        c.stow_complete(arm_stowed=True, no_held_apple=True, retained_ids={"A"})
        harvest(c, "B", 4)
        self.assertTrue(c.tree_complete("tree1"))
        self.assertEqual(c.deposited, {"A", "B"})
        self.assertAlmostEqual(c.payload_kg, .32)
        self.assertFalse(c.snapshot()["runtime_validated"])

    def test_arm_owner_preserves_learned_reach(self):
        c = M.HarvestCycle(targets())
        c.select("A", admitted=True, stance_stable=True)
        self.assertEqual(c.command().skill, "legacy_hybrid")
        self.assertEqual(c.command().base_mode, "stand")

    def test_wrong_or_stale_target_evidence_rejected(self):
        c = M.HarvestCycle(targets())
        c.select("A", admitted=True, stance_stable=True)
        c.observe(M.PhysicalEvidence(5, "A", True, opposing_grasp=True))
        for sample, target in [(5, "A"), (6, "B")]:
            with self.assertRaises(ValueError):
                c.observe(M.PhysicalEvidence(sample, target, True))

    def test_detachment_requires_grasp_at_handoff(self):
        c = M.HarvestCycle(targets())
        c.select("A", admitted=True, stance_stable=True)
        c.observe(M.PhysicalEvidence(1, "A", True, opposing_grasp=True))
        c.observe(M.PhysicalEvidence(2, "A", True, physical_detachment_verified=True))
        self.assertEqual(c.phase, M.Phase.REVIEW)
        self.assertEqual(c.failures, 1)
        self.assertFalse(c.deposited)

    def test_no_success_from_reward_or_named_flag_without_support(self):
        c = M.HarvestCycle(targets())
        c.select("A", admitted=True, stance_stable=True)
        c.observe(M.PhysicalEvidence(1, "A", True, named_task_success=True))
        self.assertFalse(c.deposited)
        self.assertEqual(c.phase, M.Phase.REVIEW)

    def test_unsafe_or_uncalibrated_input_never_credits_fruit(self):
        for kwargs in [dict(calibrated_contacts=False), dict(extra_apple_assistance=True),
                       dict(dropped=True), dict(fallen=True), dict(unsafe_collision=True)]:
            c = M.HarvestCycle(targets())
            c.select("A", admitted=True, stance_stable=True)
            evidence = replace(M.PhysicalEvidence(1, "A", True), **kwargs)
            c.observe(evidence)
            self.assertEqual(c.phase, M.Phase.REVIEW)
            self.assertFalse(c.deposited)

    def test_capacity_blocks_next_pick_before_overfilling(self):
        c = M.HarvestCycle(targets(), basket=replace(M.BasketProposal(), payload_limit_kg=.16))
        harvest(c, "A", 1)
        c.stow_complete(arm_stowed=True, no_held_apple=True, retained_ids={"A"})
        c.select("B", admitted=True, stance_stable=True)
        self.assertEqual(c.phase, M.Phase.FULL)
        self.assertEqual(c.status["B"], M.FruitStatus.AVAILABLE)

    def test_skipped_or_failed_fruit_is_not_tree_completion(self):
        c = M.HarvestCycle(targets())
        c.exclude("A", evidence_reference="synthetic structural fixture")
        self.assertFalse(c.tree_complete("tree1"))

    def test_navigation_requires_all_four_mount_gates_and_retention(self):
        basket = M.BasketProposal(mount_position_m=(.2, 0, .1), balance_validated=True,
            workspace_validated=True, self_collision_validated=True, loaded_walking_validated=True)
        c = M.HarvestCycle([targets()[0], targets()[2]], basket=basket)
        harvest(c, "A", 1)
        c.stow_complete(arm_stowed=True, no_held_apple=True, retained_ids={"A"})
        with self.assertRaises(ValueError):
            c.navigate("tree2", free_base_policy_validated=False, arm_stowed=True,
                       no_held_apple=True, retained_ids={"A"})
        c.navigate("tree2", free_base_policy_validated=True, arm_stowed=True,
                   no_held_apple=True, retained_ids={"A"})
        self.assertEqual(c.command().base_mode, "walk")
        c.navigation_sample(arrived=True, settled=True, retained_ids=set())
        self.assertEqual(c.phase, M.Phase.REVIEW)  # a spill is never hidden by old deposit success
        self.assertEqual(c.events[-1]["event"], "navigation_failure")
        self.assertEqual(c.status["A"], M.FruitStatus.LOST)
        self.assertEqual(c.payload_kg, 0)
        self.assertFalse(c.tree_complete("tree1"))

    def test_prior_three_failures_cannot_be_reset_by_new_task(self):
        c = M.HarvestCycle(targets(), prior_failures=3)
        with self.assertRaises(ValueError):
            c.select("A", admitted=True, stance_stable=True)
        self.assertEqual(c.failures, 3)

    def test_duplicate_physical_identity_and_split_leak_rejected(self):
        with self.assertRaises(ValueError):
            M.HarvestCycle([targets()[0], replace(targets()[0], target_id="alias")])
        with self.assertRaises(ValueError):
            M.OrchardLayoutRequest(train_geometry_families=("42",), test_geometry_families=("42",))
        self.assertEqual(M.OrchardLayoutRequest(trees_per_row=10).trees_per_row, 10)

    def test_joint_commands_cannot_have_two_writers(self):
        self.assertEqual(M.joint_ownership({"walk": ("knee",), "arm": ("wrist",)})["wrist"], "arm")
        with self.assertRaises(ValueError):
            M.joint_ownership({"walk": ("waist",), "arm": ("waist",)})

    def test_payload_com_is_mass_weighted_but_not_mount_certification(self):
        self.assertEqual(M.combined_center_of_mass([(2., (0., 0., 0.)), (1., (.3, 0., 0.))]),
                         (.09999999999999999, 0., 0.))
        self.assertFalse(M.BasketProposal().ready_for_walking)
        with self.assertRaises(ValueError):
            M.BasketProposal(mount_orientation_xyzw=(0., 0., 0., 0.))


if __name__ == "__main__":
    unittest.main()
