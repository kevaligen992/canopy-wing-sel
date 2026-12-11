"""Pipeline-level consistency tests: rule-version isolation and batch invariance."""

from __future__ import annotations

import random
import threading
import unittest

from canopy_wing_sel.dropzone_feed.contracts import CanopySortieRecord
from canopy_wing_sel.flare_replay.service import BASE_WINDOW_END, BASE_WINDOW_START, generate_synthetic_sorties
from canopy_wing_sel.pipeline import DropzoneSelectionPipeline
from canopy_wing_sel.rigging_store.contracts import OptimisticLockConflict


def _records(count: int = 24, seed: int = 7) -> list:
    return generate_synthetic_sorties(count=count, seed=seed, include_anomalies=True)


def _record(idx: int, shard: str) -> CanopySortieRecord:
    return CanopySortieRecord(
        f"R-{idx}", "DZ-NORTH", shard, idx, BASE_WINDOW_START + 100 + idx,
        "SAB-150", "LICENSE_B", 220, 196.0, 150.0, 2.48, 7.0, 11.0, 4.0,
    )


def _signature(result: dict) -> list:
    return [
        (c["rank"], c["canopy_sku"], c["score"], c["mean_wing_loading_psf"], c["clearance_status"])
        for c in result["ranked_candidates"]
    ]


class TestPipelineConsistency(unittest.TestCase):
    def test_split_and_shuffle_batches_match_single_whole_batch(self) -> None:
        records = _records(count=40)
        baselines = []
        for mb in (1, 3, 8):
            pipeline = DropzoneSelectionPipeline(":memory:")
            try:
                shuffled = list(records)
                random.Random(mb).shuffle(shuffled)
                result = pipeline.rank_batch(
                    shuffled, f"whole-{mb}", BASE_WINDOW_START, BASE_WINDOW_END, microbatch_size=mb,
                )
                baselines.append((_signature(result), result["fence_summary"]["counts_by_clearance"]))
            finally:
                pipeline.close()
        for other in baselines[1:]:
            self.assertEqual(other, baselines[0])

    def test_stale_rule_generation_is_rejected_not_mislabeled(self) -> None:
        pipeline = DropzoneSelectionPipeline(":memory:")
        try:
            pipeline.upgrade_safety_rule("dz-safety-2026-r2", 12.0, 22.0, 26.0, expected_version=1)
            with self.assertRaises(OptimisticLockConflict):
                pipeline.rank_batch(
                    _records(count=6, seed=11), "pinned-r1", BASE_WINDOW_START, BASE_WINDOW_END,
                    rule_gen="dz-safety-2026-r1",
                )
            result = pipeline.rank_batch(_records(count=6, seed=11), "current", BASE_WINDOW_START, BASE_WINDOW_END)
            self.assertEqual(result["rule_gen"], "dz-safety-2026-r2")
            self.assertTrue(all(c["rule_gen"] == result["rule_gen"] for c in result["ranked_candidates"]))
        finally:
            pipeline.close()

    def test_concurrent_rule_upgrade_and_ranking_never_mix_rule_versions(self) -> None:
        pipeline = DropzoneSelectionPipeline(":memory:")
        errors: list[str] = []

        def upgrade() -> None:
            try:
                pipeline.upgrade_safety_rule("dz-safety-2026-r2", 9.0, 20.0, 24.0, expected_version=1)
            except OptimisticLockConflict:
                pass

        def rank(idx: int) -> None:
            try:
                result = pipeline.rank_batch(
                    _records(count=8, seed=idx), f"concurrent-{idx}",
                    BASE_WINDOW_START, BASE_WINDOW_END, apply_training_step=True,
                )
                if any(c["rule_gen"] != result["rule_gen"] for c in result["ranked_candidates"]):
                    errors.append(f"candidates cite a different rule than the batch for {idx}")
                if result["profile_rev"] != f"profile-{result['rule_gen']}":
                    errors.append(f"scaling profile does not match rule for {idx}")
            except OptimisticLockConflict:
                # Legitimately lost the rule-generation race; never a mixed response.
                pass

        workers = [threading.Thread(target=upgrade)]
        workers += [threading.Thread(target=rank, args=(i,)) for i in range(8)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=10)
        pipeline.close()
        self.assertEqual(errors, [])


    def test_retraction_revokes_only_affected_receipts(self) -> None:
        pipeline = DropzoneSelectionPipeline(":memory:")
        try:
            kept = [_record(1, "SHARD-SHARED"), _record(2, "SHARD-SHARED")]
            dropped = [_record(3, "SHARD-ONLY-B")]
            pipeline.rank_batch(kept, "batch-kept", BASE_WINDOW_START, BASE_WINDOW_END)
            pipeline.rank_batch(dropped, "batch-dropped", BASE_WINDOW_START, BASE_WINDOW_END)

            pipeline.retract_shard("SHARD-ONLY-B")

            self.assertTrue(
                pipeline.rank_batch(kept, "batch-kept", BASE_WINDOW_START, BASE_WINDOW_END)["idempotent_replay"]
            )
            self.assertFalse(
                pipeline.rank_batch(dropped, "batch-dropped", BASE_WINDOW_START, BASE_WINDOW_END)["idempotent_replay"]
            )
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
