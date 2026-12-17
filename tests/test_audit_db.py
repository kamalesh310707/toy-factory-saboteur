"""Unit tests for SQLite audit database initialization, inserts, filtering, stats, and CSV export."""

import csv
import io
from pathlib import Path
import sqlite3

import pytest

from audit_db import (
    AuditDatabase,
    AuditDatabaseError,
    create_calibration_record,
    create_inspection_record,
    export_history_csv,
    fetch_dashboard_stats,
    fetch_inspection_history,
    init_database,
)


class TestDatabaseInitializationAndMigration:
    """Verify safe SQLite creation, missing file handling, and schema migration."""

    def test_initializes_missing_database_and_tables(self, tmp_path: Path) -> None:
        db_file = tmp_path / "nested" / "dir" / "audit.db"
        assert not db_file.exists()

        db = init_database(db_file)
        assert db_file.exists()

        with sqlite3.connect(str(db_file)) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
        assert {"products", "inspections", "calibrations"}.issubset(tables)
        assert db.get_stats() == {"total": 0, "pass": 0, "reject": 0, "ood": 0}
        assert db.get_latest_calibration() is None

    def test_migrates_older_database_missing_newer_columns(self, tmp_path: Path) -> None:
        db_file = tmp_path / "legacy.db"
        with sqlite3.connect(str(db_file)) as conn:
            conn.executescript(
                """
                CREATE TABLE inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    product_name TEXT NOT NULL,
                    generation_id TEXT,
                    verdict TEXT NOT NULL,
                    anomaly_score REAL NOT NULL,
                    severity TEXT NOT NULL,
                    glare_percentage REAL NOT NULL,
                    glare_warning INTEGER NOT NULL,
                    preprocess_ms REAL NOT NULL,
                    inference_ms REAL NOT NULL,
                    scoring_ms REAL NOT NULL,
                    total_ms REAL NOT NULL,
                    box_count INTEGER NOT NULL,
                    bounding_boxes_json TEXT NOT NULL
                );
                CREATE TABLE calibrations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    product_name TEXT NOT NULL,
                    generation_id TEXT NOT NULL,
                    bank_path TEXT NOT NULL,
                    num_frames_received INTEGER NOT NULL,
                    num_training_frames INTEGER NOT NULL,
                    num_holdout_frames INTEGER NOT NULL,
                    vectors_per_layer_json TEXT NOT NULL,
                    memory_megabytes REAL NOT NULL,
                    normal_reference_score REAL NOT NULL,
                    reject_threshold REAL NOT NULL,
                    ood_threshold REAL NOT NULL,
                    device TEXT NOT NULL
                );
                """
            )

        db = AuditDatabase(db_file)
        row_id, _ = db.record_inspection(
            product_name="toy_legacy",
            generation_id="gen_1",
            verdict="PASS",
            anomaly_score=0.1,
            severity="NONE",
            glare_percentage=0.0,
            glare_warning=False,
            preprocess_ms=2.0,
            inference_ms=20.0,
            scoring_ms=3.0,
            total_ms=25.0,
            bounding_boxes=[],
            image_ref="frame_001.png",
        )
        assert row_id == 1
        items, total = db.list_inspections()
        assert total == 1
        assert items[0]["image_ref"] == "frame_001.png"
        assert items[0]["inspection_uid"].startswith("insp_")


class TestRecordsFilteringStatsAndCSV:
    """Verify calibration/inspection inserts, SKU tracking, SQL filtering, stats, and CSV."""

    def test_calibration_inspection_and_product_sku_tracking(self, tmp_path: Path) -> None:
        db = init_database(tmp_path / "audit.db")

        cal_id = create_calibration_record(
            db,
            product_name="toy_gear_v1",
            generation_id="gen_20261217_abc",
            bank_path=str(tmp_path / "banks" / "toy_gear_v1"),
            num_frames_received=10,
            num_training_frames=8,
            num_holdout_frames=2,
            vectors_per_layer={8: 2048, 11: 2048},
            memory_megabytes=12.0,
            normal_reference_score=0.12,
            reject_threshold=0.162,
            ood_threshold=0.27,
            device="cpu",
            calibration_status="CONFIRMED",
        )
        assert cal_id == 1

        latest_cal = db.get_latest_calibration()
        assert latest_cal is not None
        assert latest_cal["calibration_uid"].startswith("cal_")
        assert latest_cal["calibration_status"] == "CONFIRMED"
        assert latest_cal["num_training_frames"] == 8
        assert latest_cal["num_holdout_frames"] == 2

        create_inspection_record(
            db,
            product_name="toy_gear_v1",
            generation_id="gen_20261217_abc",
            verdict="PASS",
            anomaly_score=0.09,
            severity="NONE",
            glare_percentage=1.2,
            glare_warning=False,
            preprocess_ms=5.0,
            inference_ms=90.0,
            scoring_ms=10.0,
            total_ms=105.0,
            bounding_boxes=[],
            image_ref="pass_01.png",
        )
        create_inspection_record(
            db,
            product_name="toy_gear_v1",
            generation_id="gen_20261217_abc",
            verdict="REJECT",
            anomaly_score=0.21,
            severity="MEDIUM",
            glare_percentage=6.5,
            glare_warning=True,
            preprocess_ms=6.0,
            inference_ms=95.0,
            scoring_ms=12.0,
            total_ms=113.0,
            bounding_boxes=[{"x": 10, "y": 20, "w": 40, "h": 35, "score": 0.21, "area_px": 1400}],
            image_ref="defect_02.png",
        )
        create_inspection_record(
            db,
            product_name="toy_gear_v1",
            generation_id="gen_20261217_abc",
            verdict="OOD",
            anomaly_score=0.55,
            severity="CRITICAL",
            glare_percentage=0.5,
            glare_warning=False,
            preprocess_ms=5.0,
            inference_ms=100.0,
            scoring_ms=15.0,
            total_ms=120.0,
            bounding_boxes=[{"x": 0, "y": 0, "w": 300, "h": 300, "score": 0.55, "area_px": 90000}],
            image_ref="ood_03.png",
        )

        stats = fetch_dashboard_stats(db)
        assert stats["total"] == 3
        assert stats["pass"] == 1
        assert stats["reject"] == 1
        assert stats["ood"] == 1
        assert len(stats["products"]) == 1
        assert stats["products"][0]["product_name"] == "toy_gear_v1"
        assert stats["products"][0]["calibration_status"] == "CONFIRMED"
        assert stats["products"][0]["total_inspections"] == 3

        # Verdict filtering & search (parameterized SQL)
        reject_rows, reject_total = fetch_inspection_history(db, verdict="REJECT")
        assert reject_total == 1
        assert reject_rows[0]["image_ref"] == "defect_02.png"
        assert reject_rows[0]["glare_warning"] is True

        # SQL injection-like search string safely handled via parameterization
        inj_rows, inj_total = fetch_inspection_history(db, search="'; DROP TABLE inspections; --")
        assert inj_total == 0
        assert inj_rows == []
        assert db.get_stats()["total"] == 3

        # CSV export
        csv_text = export_history_csv(db, verdict="OOD")
        parsed = list(csv.reader(io.StringIO(csv_text)))
        assert len(parsed) == 2
        header = parsed[0]
        assert header[0] == "id"
        assert parsed[1][header.index("verdict")] == "OOD"
        assert parsed[1][header.index("image_ref")] == "ood_03.png"

    def test_rejects_invalid_verdict_and_empty_product_on_calibration(self, tmp_path: Path) -> None:
        db = init_database(tmp_path / "validation.db")

        with pytest.raises(AuditDatabaseError, match="Invalid verdict"):
            db.record_inspection(
                product_name="sku_a",
                generation_id=None,
                verdict="MAYBE",
                anomaly_score=0.1,
                severity="NONE",
                glare_percentage=0.0,
                glare_warning=False,
                preprocess_ms=1.0,
                inference_ms=1.0,
                scoring_ms=1.0,
                total_ms=3.0,
                bounding_boxes=[],
            )

        with pytest.raises(AuditDatabaseError, match="product_name"):
            db.record_calibration(
                product_name="   ",
                generation_id="gen_1",
                bank_path="path",
                num_frames_received=2,
                num_training_frames=1,
                num_holdout_frames=1,
                vectors_per_layer={8: 10, 11: 10},
                memory_megabytes=0.1,
                normal_reference_score=0.1,
                reject_threshold=0.15,
                ood_threshold=0.25,
                device="cpu",
            )
