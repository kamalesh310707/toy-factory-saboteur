"""SQLite audit trail, product SKU registry, and calibration persistence."""

from __future__ import annotations

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple
import uuid

import cv2
import numpy as np

from config import CONFIG


VALID_VERDICTS = frozenset({"PASS", "REJECT", "OOD"})


class AuditDatabaseError(RuntimeError):
    """Raised when SQLite audit storage or query operations fail."""


class AuditDatabase:
    """Thread-safe SQLite repository for products, calibrations, inspections, and telemetry."""

    def __init__(self, db_path: Path = CONFIG.db_path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _ensure_column(
        conn: sqlite3.Connection,
        table: str,
        column: str,
        definition: str,
    ) -> None:
        existing = {
            row["name"]
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def init_db(self) -> None:
        """Create tables and indexes safely, migrating missing columns on older DB files."""
        try:
            with self._lock, self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS products (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        product_name TEXT NOT NULL UNIQUE,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        active_generation_id TEXT,
                        active_bank_path TEXT,
                        calibration_status TEXT NOT NULL DEFAULT 'UNCALIBRATED',
                        total_inspections INTEGER NOT NULL DEFAULT 0,
                        last_inspected_at TEXT
                    );

                    CREATE TABLE IF NOT EXISTS inspections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        inspection_uid TEXT,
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
                        bounding_boxes_json TEXT NOT NULL,
                        image_ref TEXT
                    );

                    CREATE INDEX IF NOT EXISTS idx_inspections_timestamp
                        ON inspections (id DESC);
                    CREATE INDEX IF NOT EXISTS idx_inspections_verdict
                        ON inspections (verdict);
                    CREATE INDEX IF NOT EXISTS idx_inspections_product
                        ON inspections (product_name);

                    CREATE TABLE IF NOT EXISTS calibrations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        calibration_uid TEXT,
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
                        device TEXT NOT NULL,
                        calibration_status TEXT NOT NULL DEFAULT 'CONFIRMED'
                    );
                    """
                )
                self._ensure_column(conn, "inspections", "inspection_uid", "TEXT")
                self._ensure_column(conn, "inspections", "image_ref", "TEXT")
                self._ensure_column(conn, "calibrations", "calibration_uid", "TEXT")
                self._ensure_column(
                    conn,
                    "calibrations",
                    "calibration_status",
                    "TEXT NOT NULL DEFAULT 'CONFIRMED'",
                )
        except sqlite3.Error as exc:
            raise AuditDatabaseError(f"Failed to initialize SQLite database '{self.db_path}': {exc}") from exc

    def _upsert_product_calibration(
        self,
        conn: sqlite3.Connection,
        *,
        product_name: str,
        generation_id: str,
        bank_path: str,
        calibration_status: str,
        timestamp: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO products (
                product_name, created_at, updated_at,
                active_generation_id, active_bank_path, calibration_status
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(product_name) DO UPDATE SET
                updated_at = excluded.updated_at,
                active_generation_id = CASE
                    WHEN excluded.calibration_status = 'CONFIRMED' THEN excluded.active_generation_id
                    ELSE products.active_generation_id
                END,
                active_bank_path = CASE
                    WHEN excluded.calibration_status = 'CONFIRMED' THEN excluded.active_bank_path
                    ELSE products.active_bank_path
                END,
                calibration_status = excluded.calibration_status
            """,
            (
                product_name,
                timestamp,
                timestamp,
                generation_id,
                bank_path,
                calibration_status,
            ),
        )

    def _upsert_product_inspection(
        self,
        conn: sqlite3.Connection,
        *,
        product_name: str,
        timestamp: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO products (
                product_name, created_at, updated_at,
                calibration_status, total_inspections, last_inspected_at
            ) VALUES (?, ?, ?, 'UNCALIBRATED', 1, ?)
            ON CONFLICT(product_name) DO UPDATE SET
                updated_at = excluded.updated_at,
                total_inspections = products.total_inspections + 1,
                last_inspected_at = excluded.last_inspected_at
            """,
            (product_name, timestamp, timestamp, timestamp),
        )

    def record_calibration(
        self,
        *,
        product_name: str,
        generation_id: str,
        bank_path: str,
        num_frames_received: int,
        num_training_frames: int,
        num_holdout_frames: int,
        vectors_per_layer: Dict[int, int],
        memory_megabytes: float,
        normal_reference_score: float,
        reject_threshold: float,
        ood_threshold: float,
        device: str,
        calibration_status: str = "CONFIRMED",
        created_at: Optional[str] = None,
        calibration_uid: Optional[str] = None,
    ) -> int:
        """Persist a calibration session and update the Product/SKU registry."""
        sku = product_name.strip()
        if not sku:
            raise AuditDatabaseError("product_name cannot be empty when recording calibration.")
        ts = created_at or datetime.now(timezone.utc).isoformat()
        cal_uid = calibration_uid or f"cal_{uuid.uuid4().hex[:12]}"
        status_norm = calibration_status.strip().upper() or "CONFIRMED"

        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO calibrations (
                    calibration_uid, created_at, product_name, generation_id, bank_path,
                    num_frames_received, num_training_frames, num_holdout_frames,
                    vectors_per_layer_json, memory_megabytes,
                    normal_reference_score, reject_threshold, ood_threshold,
                    device, calibration_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cal_uid,
                    ts,
                    sku,
                    generation_id,
                    bank_path,
                    int(num_frames_received),
                    int(num_training_frames),
                    int(num_holdout_frames),
                    json.dumps({str(k): int(v) for k, v in vectors_per_layer.items()}),
                    float(memory_megabytes),
                    float(normal_reference_score),
                    float(reject_threshold),
                    float(ood_threshold),
                    device,
                    status_norm,
                ),
            )
            self._upsert_product_calibration(
                conn,
                product_name=sku,
                generation_id=generation_id,
                bank_path=bank_path,
                calibration_status=status_norm,
                timestamp=ts,
            )
            return int(cursor.lastrowid)

    def get_latest_calibration(self, only_confirmed: bool = True) -> Optional[Dict[str, Any]]:
        """Return the most recent calibration record (confirmed by default), if any."""
        where_sql = "WHERE calibration_status = 'CONFIRMED'" if only_confirmed else ""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                f"SELECT * FROM calibrations {where_sql} ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None

        return {
            "id": int(row["id"]),
            "calibration_uid": row["calibration_uid"],
            "created_at": row["created_at"],
            "product_name": row["product_name"],
            "generation_id": row["generation_id"],
            "bank_path": row["bank_path"],
            "num_frames_received": int(row["num_frames_received"]),
            "num_training_frames": int(row["num_training_frames"]),
            "num_holdout_frames": int(row["num_holdout_frames"]),
            "vectors_per_layer": json.loads(row["vectors_per_layer_json"]),
            "memory_megabytes": float(row["memory_megabytes"]),
            "thresholds": {
                "normal_reference": float(row["normal_reference_score"]),
                "pass": float(row["reject_threshold"]),
                "reject": float(row["reject_threshold"]),
                "ood": float(row["ood_threshold"]),
            },
            "device": row["device"],
            "calibration_status": row["calibration_status"],
        }

    def record_inspection(
        self,
        *,
        product_name: str,
        generation_id: Optional[str],
        verdict: str,
        anomaly_score: float,
        severity: str,
        glare_percentage: float,
        glare_warning: bool,
        preprocess_ms: float,
        inference_ms: float,
        scoring_ms: float,
        total_ms: float,
        bounding_boxes: List[Dict[str, Any]],
        image_ref: Optional[str] = None,
        timestamp: Optional[str] = None,
        inspection_uid: Optional[str] = None,
    ) -> Tuple[int, str]:
        """Insert an inspection event (without raw image binaries) and update SKU stats."""
        verdict_norm = verdict.strip().upper()
        if verdict_norm not in VALID_VERDICTS:
            raise AuditDatabaseError(
                f"Invalid verdict '{verdict}'; expected one of {sorted(VALID_VERDICTS)}."
            )
        sku = product_name.strip() or "default"
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        uid = inspection_uid or f"insp_{uuid.uuid4().hex[:12]}"

        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO inspections (
                    inspection_uid, timestamp, product_name, generation_id, verdict,
                    anomaly_score, severity, glare_percentage, glare_warning,
                    preprocess_ms, inference_ms, scoring_ms, total_ms,
                    box_count, bounding_boxes_json, image_ref
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uid,
                    ts,
                    sku,
                    generation_id,
                    verdict_norm,
                    float(anomaly_score),
                    severity,
                    float(glare_percentage),
                    1 if glare_warning else 0,
                    float(preprocess_ms),
                    float(inference_ms),
                    float(scoring_ms),
                    float(total_ms),
                    len(bounding_boxes),
                    json.dumps(bounding_boxes),
                    image_ref,
                ),
            )
            self._upsert_product_inspection(conn, product_name=sku, timestamp=ts)
            return int(cursor.lastrowid), ts

    def list_products(self) -> List[Dict[str, Any]]:
        """Return registered Product/SKU records ordered by most recently updated."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM products ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "product_name": r["product_name"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "active_generation_id": r["active_generation_id"],
                "active_bank_path": r["active_bank_path"],
                "calibration_status": r["calibration_status"],
                "total_inspections": int(r["total_inspections"]),
                "last_inspected_at": r["last_inspected_at"],
            }
            for r in rows
        ]

    @staticmethod
    def _build_where_clause(
        verdict: Optional[str],
        search: Optional[str],
    ) -> Tuple[str, List[Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if verdict and verdict.strip().upper() in VALID_VERDICTS:
            clauses.append("verdict = ?")
            params.append(verdict.strip().upper())
        if search and search.strip():
            pattern = f"%{search.strip()}%"
            clauses.append(
                "(product_name LIKE ? OR verdict LIKE ? OR severity LIKE ? OR timestamp LIKE ? "
                "OR COALESCE(inspection_uid, '') LIKE ? OR COALESCE(image_ref, '') LIKE ?)"
            )
            params.extend([pattern, pattern, pattern, pattern, pattern, pattern])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, params

    @staticmethod
    def _row_to_inspection_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": int(row["id"]),
            "inspection_uid": row["inspection_uid"],
            "timestamp": row["timestamp"],
            "product_name": row["product_name"],
            "generation_id": row["generation_id"],
            "verdict": row["verdict"],
            "anomaly_score": float(row["anomaly_score"]),
            "severity": row["severity"],
            "glare_percentage": float(row["glare_percentage"]),
            "glare_warning": bool(row["glare_warning"]),
            "latency_ms": {
                "preprocess": float(row["preprocess_ms"]),
                "inference": float(row["inference_ms"]),
                "scoring": float(row["scoring_ms"]),
                "total": float(row["total_ms"]),
            },
            "box_count": int(row["box_count"]),
            "bounding_boxes": json.loads(row["bounding_boxes_json"]),
            "image_ref": row["image_ref"],
        }

    def list_inspections(
        self,
        verdict: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Query inspection history rows with optional verdict filter, search, and pagination."""
        where_sql, params = self._build_where_clause(verdict, search)
        with self._lock, self._connect() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM inspections {where_sql}",
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0

            rows = conn.execute(
                f"""
                SELECT * FROM inspections
                {where_sql}
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, int(limit), int(offset)],
            ).fetchall()

        return [self._row_to_inspection_dict(r) for r in rows], total

    def get_stats(self) -> Dict[str, int]:
        """Return actual total, PASS, REJECT, and OOD counts stored in SQLite."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT verdict, COUNT(*) AS cnt FROM inspections GROUP BY verdict"
            ).fetchall()

        counts = {"PASS": 0, "REJECT": 0, "OOD": 0}
        total = 0
        for row in rows:
            v = str(row["verdict"]).upper()
            cnt = int(row["cnt"])
            total += cnt
            if v in counts:
                counts[v] = cnt

        return {
            "total": total,
            "pass": counts["PASS"],
            "reject": counts["REJECT"],
            "ood": counts["OOD"],
        }

    def get_benchmark_summary(self) -> Dict[str, Any]:
        """Compute actual observed average latencies and score trend from recorded inspections."""
        with self._lock, self._connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS sample_count,
                    AVG(preprocess_ms) AS avg_pre,
                    AVG(inference_ms) AS avg_inf,
                    AVG(scoring_ms) AS avg_score,
                    AVG(total_ms) AS avg_total
                FROM inspections
                """
            ).fetchone()
            trend_rows = conn.execute(
                """
                SELECT id, timestamp, verdict, anomaly_score
                FROM inspections
                ORDER BY id DESC
                LIMIT 30
                """
            ).fetchall()

        sample_count = int(agg["sample_count"]) if agg else 0
        if sample_count == 0 or agg["avg_total"] is None:
            return {
                "sample_count": 0,
                "avg_preprocess_latency_ms": None,
                "avg_inference_latency_ms": None,
                "avg_scoring_latency_ms": None,
                "avg_total_latency_ms": None,
                "throughput_fps": None,
                "score_trend": [],
            }

        avg_total = float(agg["avg_total"])
        throughput = (1000.0 / avg_total) if avg_total > 0.0 else None
        trend = [
            {
                "id": int(r["id"]),
                "timestamp": r["timestamp"],
                "verdict": r["verdict"],
                "anomaly_score": float(r["anomaly_score"]),
            }
            for r in reversed(trend_rows)
        ]

        return {
            "sample_count": sample_count,
            "avg_preprocess_latency_ms": float(agg["avg_pre"]),
            "avg_inference_latency_ms": float(agg["avg_inf"]),
            "avg_scoring_latency_ms": float(agg["avg_score"]),
            "avg_total_latency_ms": avg_total,
            "throughput_fps": throughput,
            "score_trend": trend,
        }

    def export_inspections_csv(
        self,
        verdict: Optional[str] = None,
        search: Optional[str] = None,
    ) -> str:
        """Render filtered inspection records as RFC-4180 CSV text."""
        items, _ = self.list_inspections(verdict=verdict, search=search, limit=10000, offset=0)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "inspection_uid",
                "timestamp",
                "product_name",
                "generation_id",
                "verdict",
                "anomaly_score",
                "severity",
                "glare_percentage",
                "glare_warning",
                "preprocess_ms",
                "inference_ms",
                "scoring_ms",
                "total_ms",
                "box_count",
                "image_ref",
            ]
        )
        for row in items:
            lat = row["latency_ms"]
            writer.writerow(
                [
                    row["id"],
                    row["inspection_uid"] or "",
                    row["timestamp"],
                    row["product_name"],
                    row["generation_id"] or "",
                    row["verdict"],
                    f"{row['anomaly_score']:.6f}",
                    row["severity"],
                    f"{row['glare_percentage']:.4f}",
                    str(row["glare_warning"]).lower(),
                    f"{lat['preprocess']:.3f}",
                    f"{lat['inference']:.3f}",
                    f"{lat['scoring']:.3f}",
                    f"{lat['total']:.3f}",
                    row["box_count"],
                    row["image_ref"] or "",
                ]
            )
        return buf.getvalue()


# =============================================================================
# Reusable Functional Helpers
# =============================================================================


def init_database(db_path: Path = CONFIG.db_path) -> AuditDatabase:
    """Initialize and return an AuditDatabase instance at db_path."""
    return AuditDatabase(db_path=db_path)


def create_inspection_record(
    db: AuditDatabase,
    *,
    product_name: str,
    generation_id: Optional[str],
    verdict: str,
    anomaly_score: float,
    severity: str,
    glare_percentage: float,
    glare_warning: bool,
    preprocess_ms: float,
    inference_ms: float,
    scoring_ms: float,
    total_ms: float,
    bounding_boxes: List[Dict[str, Any]],
    image_ref: Optional[str] = None,
) -> Tuple[int, str]:
    """Create an inspection record in SQLite and return (row_id, timestamp)."""
    return db.record_inspection(
        product_name=product_name,
        generation_id=generation_id,
        verdict=verdict,
        anomaly_score=anomaly_score,
        severity=severity,
        glare_percentage=glare_percentage,
        glare_warning=glare_warning,
        preprocess_ms=preprocess_ms,
        inference_ms=inference_ms,
        scoring_ms=scoring_ms,
        total_ms=total_ms,
        bounding_boxes=bounding_boxes,
        image_ref=image_ref,
    )


def create_calibration_record(
    db: AuditDatabase,
    *,
    product_name: str,
    generation_id: str,
    bank_path: str,
    num_frames_received: int,
    num_training_frames: int,
    num_holdout_frames: int,
    vectors_per_layer: Dict[int, int],
    memory_megabytes: float,
    normal_reference_score: float,
    reject_threshold: float,
    ood_threshold: float,
    device: str,
    calibration_status: str = "CONFIRMED",
) -> int:
    """Create a calibration record in SQLite and return its row ID."""
    return db.record_calibration(
        product_name=product_name,
        generation_id=generation_id,
        bank_path=bank_path,
        num_frames_received=num_frames_received,
        num_training_frames=num_training_frames,
        num_holdout_frames=num_holdout_frames,
        vectors_per_layer=vectors_per_layer,
        memory_megabytes=memory_megabytes,
        normal_reference_score=normal_reference_score,
        reject_threshold=reject_threshold,
        ood_threshold=ood_threshold,
        device=device,
        calibration_status=calibration_status,
    )


def fetch_inspection_history(
    db: AuditDatabase,
    verdict: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> Tuple[List[Dict[str, Any]], int]:
    """Fetch paginated inspection history filtered optionally by verdict and search."""
    return db.list_inspections(verdict=verdict, search=search, limit=limit, offset=offset)


def fetch_dashboard_stats(db: AuditDatabase) -> Dict[str, Any]:
    """Fetch inspection counts and latest calibration summary."""
    counts = db.get_stats()
    return {
        **counts,
        "latest_calibration": db.get_latest_calibration(),
        "products": db.list_products(),
    }


def export_history_csv(
    db: AuditDatabase,
    verdict: Optional[str] = None,
    search: Optional[str] = None,
) -> str:
    """Export filtered inspection history as CSV text."""
    return db.export_inspections_csv(verdict=verdict, search=search)


def save_reject_snapshot(
    image_bgr: np.ndarray,
    product_name: str,
    verdict: str,
    snapshot_dir: Optional[Path] = None,
    inspection_id: Optional[int] = None,
) -> Path:
    """Save a reject/OOD inspection snapshot PNG to disk, creating directories if needed."""
    out_dir = Path(snapshot_dir) if snapshot_dir is not None else (CONFIG.db_path.parent / "reject_snapshots")
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_prod = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in product_name.strip()) or "sku"
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    id_part = f"_{inspection_id}" if inspection_id is not None else f"_{uuid.uuid4().hex[:6]}"
    out_path = out_dir / f"{ts}_{safe_prod}_{verdict}{id_part}.png"
    ok = cv2.imwrite(str(out_path), image_bgr)
    if not ok:
        raise AuditDatabaseError(f"Failed to write reject snapshot to '{out_path}'.")
    return out_path


def export_inspections_csv_to_file(
    db: AuditDatabase,
    output_path: Path,
    verdict: Optional[str] = None,
    search: Optional[str] = None,
) -> Path:
    """Write inspection audit CSV to disk, creating parent directories if needed."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    csv_text = db.export_inspections_csv(verdict=verdict, search=search)
    target.write_text(csv_text, encoding="utf-8")
    return target
