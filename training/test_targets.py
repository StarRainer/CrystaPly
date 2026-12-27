"""Search evidence and labels must remain distinct across shard versions."""

import unittest

from training.targets import Proof, Target


class TargetTests(unittest.TestCase):
    def test_extended_policy_keeps_the_visit_leader_or_exact_gumbel_mass(self):
        def target(visits, label):
            return Target.from_search(
                (4, 5), visits, 1, 4, (0.5, 8, Proof.UNKNOWN, 4), label
            )

        for good in ((6, 0), (6, 2), (1, 2**24 - 1)):
            self.assertEqual(target((6, 2), good).policy_counts, good)
        self.assertEqual(target((4, 4), (1, 4)).policy_counts, (1, 4))
        for bad in ((0, 1), (5, 2), (0, 2**24 - 1), (1, 2**24), (1,)):
            with self.assertRaisesRegex(ValueError, "policy target"):
                target((6, 2), bad)
        with self.assertRaisesRegex(ValueError, "policy target"):
            target((4, 4), (4, 1))

    def test_consecutive_proofs_follow_control_of_the_turn(self):
        def decision(proof):
            value = 0 if proof == Proof.UNKNOWN else float(proof)
            return Target.from_search((4,), (1,), 0.5, 4, (value, 1, proof, 4))

        win, loss = decision(Proof.WIN), decision(Proof.LOSS)
        win.check_after(win, same_player=True)
        loss.check_after(win, same_player=False)
        draw = decision(Proof.DRAW)
        draw.check_after(draw, same_player=False)
        win.check_after(decision(Proof.UNKNOWN), same_player=False)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            win.check_after(win, same_player=False)

    def test_terminal_non_wins_can_leave_alternatives_unresolved(self):
        for outcome in (0, 0.5):
            unknown = Target.from_search(
                (4, 5), (1, 0), outcome, 4, (0, 1, Proof.UNKNOWN, 5)
            )
            unknown.check_terminal(require_win_proof=True)
            win = Target.from_search((4, 5), (1, 0), outcome, 4, (1, 1, Proof.WIN, 4))
            with self.assertRaisesRegex(ValueError, "terminal result"):
                win.check_terminal(require_win_proof=True)

    def test_only_a_proven_win_or_draw_overrides_the_policy(self):
        for proof, value, policy in [
            (Proof.WIN, 1, (0, 1)),
            (Proof.DRAW, 0, (0, 1)),
            (Proof.LOSS, -1, (7, 1)),
            (Proof.UNKNOWN, 0, (7, 1)),
        ]:
            with self.subTest(proof=proof):
                target = Target.from_search(
                    (4, 5), (7, 1), 0.5, 5, (value, 12, proof, 5)
                )
                self.assertEqual(target.proof, proof)
                self.assertEqual(target.policy_counts, policy)
                self.assertEqual(target.visits, (7, 1))
                self.assertEqual(target.outcome, 0.5)

    def test_recommendation_does_not_override_a_sampled_action(self):
        # A limited search may prefer an unvisited action to a known loss.
        target = Target.from_search((4, 5), (1, 0), 0, 4, (-0.5, 1, 2, 5))
        self.assertEqual(target.best_action, 5)
        self.assertEqual(target.played_action, 4)
        self.assertEqual(target.policy_counts, (1, 0))

    def test_draw_and_loss_proofs_require_visiting_every_action(self):
        for proof in (Proof.DRAW, Proof.LOSS):
            with (
                self.subTest(proof=proof),
                self.assertRaisesRegex(ValueError, "unvisited"),
            ):
                Target.from_search((4, 5), (1, 0), 0, 4, (float(proof), 1, proof, 4))
        # A single winning continuation is sufficient.
        win = Target.from_search((4, 5), (1, 0), 1, 4, (1, 1, Proof.WIN, 4))
        self.assertEqual(win.policy_counts, (1, 0))

    def test_amazons_can_sample_an_alternative_in_a_proven_loss(self):
        loss = Target.from_search((4, 5), (2, 1), 0, 5, (-1, 3, Proof.LOSS, 4))
        self.assertEqual(loss.played_action, 5)
        self.assertEqual(loss.policy_counts, loss.visits)

    def test_reject_inconsistent_search_metadata(self):
        for metadata in [
            (float("nan"), 8, 2, 5),
            (1.1, 8, 2, 5),
            (0, 8, 1, 5),  # win with a zero root value
            (0, 7, 2, 5),  # more visits than requested
            (0, 8, 3, 5),  # unknown proof code
            (0, 8, 2, 6),  # illegal recommendation
            (1, 8, 1, 4),  # forced action was not played
        ]:
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                Target.from_search((4, 5), (7, 1), 1, 5, metadata)
