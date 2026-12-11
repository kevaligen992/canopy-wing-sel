"""Unit tests for rigging_store SQLite WAL persistence, idempotency, locking, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from canopy_wing_sel.rigging_store.contracts import OptimisticLockConflict
from canopy_wing_sel.rigging_store.service import RiggingLedgerStore


class TestRiggingStore(unittest.TestCase):
    def test_wal_journal_mode_and_initial_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "rigging.sqlite3"
            store = RiggingLedgerStore(db_file)
            try:
                overview = store.get_overview()
                self.assertEqual(overview.journal_mode, "wal")
                self.assertEqual(overview.active_rule.rule_gen, "dz-safety-2026-r1")
                self.assertEqual(overview.active_rule.lock_version, 1)
                self.assertEqual(overview.latest_checkpoint.lock_version, 1)
            finally:
                store.close()

    def test_rule_upgrade_optimistic_lock_conflict(self) -> None:
        store = RiggingLedgerStore(":memory:")
        try:
            updated = store.register_or_upgrade_rule(
                rule_gen="dz-safety-2026-r2",
                student_max_gust_kt=12.0,
                licensed_max_gust_kt=22.0,
                pro_swoop_max_gust_kt=26.0,
                expected_version=1,
            )
            self.assertEqual(updated.lock_version, 2)
            self.assertEqual(updated.rule_gen, "dz-safety-2026-r2")

            with self.assertRaises(OptimisticLockConflict):
                store.register_or_upgrade_rule(
                    rule_gen="dz-safety-2026-r3",
                    student_max_gust_kt=11.0,
                    licensed_max_gust_kt=20.0,
                    pro_swoop_max_gust_kt=25.0,
                    expected_version=1,
                )
        finally:
            store.close()

    def test_checkpoint_optimistic_lock_conflict(self) -> None:
        store = RiggingLedgerStore(":memory:")
        try:
            c2 = store.save_checkpoint(
                rule_gen="dz-safety-2026-r1",
                weights=(0.45, -0.35, -0.25, 0.28),
                bias=0.52,
                step_count=1,
                expected_version=1,
                source_tag="step-1",
            )
            self.assertEqual(c2.lock_version, 2)
            with self.assertRaises(OptimisticLockConflict):
                store.save_checkpoint(
                    rule_gen="dz-safety-2026-r1",
                    weights=(0.9, -0.1, -0.1, 0.1),
                    bias=0.9,
                    step_count=2,
                    expected_version=1,
                    source_tag="stale-writer",
                )
        finally:
            store.close()

    def test_batch_receipt_idempotency_and_digest_guard(self) -> None:
        store = RiggingLedgerStore(":memory:")
        try:
            ckpt = store.get_latest_checkpoint()
            resp1, replayed1 = store.commit_batch_receipt(
                batch_id="batch-idemp-1",
                payload_digest="sha-aaa",
                rule_gen="dz-safety-2026-r1",
                response_payload={"batch_id": "batch-idemp-1", "score": 0.91},
                shard_ids=["SHARD-A"],
                pre_checkpoint_id=ckpt.checkpoint_id,
                post_checkpoint_id=ckpt.checkpoint_id,
            )
            self.assertFalse(replayed1)
            self.assertFalse(resp1["idempotent_replay"])

            resp2, replayed2 = store.commit_batch_receipt(
                batch_id="batch-idemp-1",
                payload_digest="sha-aaa",
                rule_gen="dz-safety-2026-r1",
                response_payload={"batch_id": "batch-idemp-1", "score": 0.91},
                shard_ids=["SHARD-A"],
                pre_checkpoint_id=ckpt.checkpoint_id,
                post_checkpoint_id=ckpt.checkpoint_id,
            )
            self.assertTrue(replayed2)
            self.assertTrue(resp2["idempotent_replay"])

            with self.assertRaises(OptimisticLockConflict):
                store.commit_batch_receipt(
                    batch_id="batch-idemp-1",
                    payload_digest="sha-DIFFERENT",
                    rule_gen="dz-safety-2026-r1",
                    response_payload={"batch_id": "batch-idemp-1", "score": 0.1},
                    shard_ids=["SHARD-A"],
                    pre_checkpoint_id=ckpt.checkpoint_id,
                    post_checkpoint_id=ckpt.checkpoint_id,
                )
        finally:
            store.close()

    def test_late_airspace_shard_retraction_restores_checkpoint(self) -> None:
        store = RiggingLedgerStore(":memory:")
        try:
            c1 = store.get_latest_checkpoint()
            c2 = store.save_checkpoint(
                rule_gen=c1.rule_gen,
                weights=(0.77, -0.11, -0.22, 0.33),
                bias=0.88,
                step_count=1,
                expected_version=c1.lock_version,
                source_tag="shard-coast",
            )
            store.commit_batch_receipt(
                batch_id="batch-late-1",
                payload_digest="dig-late",
                rule_gen=c1.rule_gen,
                response_payload={"ok": True},
                shard_ids=["SHARD-COAST-LATE"],
                pre_checkpoint_id=c1.checkpoint_id,
                post_checkpoint_id=c2.checkpoint_id,
            )

            res = store.retract_airspace_shard("SHARD-COAST-LATE", reason="late_mast_drift")
            self.assertFalse(res.already_retracted)
            self.assertEqual(res.retracted_entries, 1)
            self.assertEqual(res.restored_from_checkpoint_id, c1.checkpoint_id)

            restored = store.get_latest_checkpoint()
            self.assertEqual(restored.weights, c1.weights)
            self.assertEqual(restored.bias, c1.bias)
            self.assertEqual(restored.lock_version, c2.lock_version + 1)

            # Second retraction is idempotent and does not bump checkpoint version again.
            res2 = store.retract_airspace_shard("SHARD-COAST-LATE", reason="duplicate_call")
            self.assertTrue(res2.already_retracted)
            self.assertEqual(res2.retracted_entries, 0)
            self.assertEqual(res2.new_checkpoint_version, restored.lock_version)
        finally:
            store.close()

    def test_overview_tracks_active_and_retracted_shards(self) -> None:
        store = RiggingLedgerStore(":memory:")
        try:
            c1 = store.get_latest_checkpoint()
            store.commit_batch_receipt(
                batch_id="b-1",
                payload_digest="d-1",
                rule_gen=c1.rule_gen,
                response_payload={"ok": True},
                shard_ids=["SHARD-KEEP", "SHARD-DROP"],
                pre_checkpoint_id=c1.checkpoint_id,
                post_checkpoint_id=c1.checkpoint_id,
            )
            store.retract_airspace_shard("SHARD-DROP", reason="drift")
            ov = store.get_overview()
            self.assertEqual(ov.total_receipts, 1)
            self.assertEqual(ov.active_shards, ("SHARD-KEEP",))
            self.assertEqual(ov.retracted_shards, ("SHARD-DROP",))
        finally:
            store.close()


    def test_retraction_invalidates_prior_batch_receipt(self) -> None:
        store = RiggingLedgerStore(":memory:")
        try:
            c1 = store.get_latest_checkpoint()
            c2 = store.save_checkpoint(
                rule_gen=c1.rule_gen, weights=(0.7, -0.2, -0.2, 0.3), bias=0.7,
                step_count=1, expected_version=c1.lock_version, source_tag="late-shard",
            )
            kwargs = dict(
                batch_id="batch-overturned", payload_digest="dig-1", rule_gen=c1.rule_gen,
                response_payload={"verdict": "cleared"}, shard_ids=["SHARD-LATE-WIND"],
                pre_checkpoint_id=c1.checkpoint_id, post_checkpoint_id=c2.checkpoint_id,
            )
            store.commit_batch_receipt(**kwargs)
            self.assertIsNotNone(store.lookup_receipt("batch-overturned"))

            store.retract_airspace_shard("SHARD-LATE-WIND", reason="late_wind_record")
            # Overturned verdict must never be replayed as a valid clearance...
            self.assertIsNone(store.lookup_receipt("batch-overturned"))
            # ...while the audit receipt itself is retained.
            self.assertEqual(store.get_overview().total_receipts, 1)

            # A fresh submission with the same key is evaluated, not replayed.
            resp, replayed = store.commit_batch_receipt(**{**kwargs, "response_payload": {"verdict": "recleared"}})
            self.assertFalse(replayed)
            self.assertEqual(resp["verdict"], "recleared")
            self.assertEqual(store.get_overview().active_shards, ("SHARD-LATE-WIND",))
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
