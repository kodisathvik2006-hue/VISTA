from __future__ import annotations

import time
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.schemas import (
    AccidentDetectionConfig,
    InvestigationCreateRequest,
    InvestigationMode,
    SpecificTargetConfig,
    SuspiciousActivityConfig,
    TargetSelectionCriteria,
    TrackedDetection,
    ZonePolygon,
)
from app.services import detector
from app.services.investigations.base import point_in_polygon
from app.services.investigations.color_extractor import extract_dominant_color
from app.services.investigations.investigation_manager import get_investigation_manager
from app.services.investigations.mode_suspicious import SuspiciousActivityDetector
from tests.conftest import write_sample_video


class MockInvestigationDetector:
    """Mock detector for predictable testing of investigation modes."""

    def __init__(self) -> None:
        self.call_count = 0

    def get_supported_classes(self) -> dict[int, str]:
        return {0: "person", 1: "bicycle", 2: "car", 7: "truck"}

    def resolve_class_indices(self, class_names: list[str] | None) -> list[int] | None:
        if not class_names:
            return None
        mapping = {"person": 0, "bicycle": 1, "car": 2, "truck": 7}
        return [mapping[c.lower()] for c in class_names if c.lower() in mapping]

    def reset_tracker(self) -> None:
        self.call_count = 0

    def track_frame(
        self,
        frame_bgr: np.ndarray,
        persist: bool = True,
        conf: float = 0.25,
        classes: list[int] | None = None,
    ) -> list[TrackedDetection]:
        self.call_count += 1
        # Target car moving across frames
        return [
            TrackedDetection(
                track_id=10,
                class_id=2,
                class_name="car",
                confidence=0.92,
                bbox=[20.0 + self.call_count * 5.0, 30.0, 80.0 + self.call_count * 5.0, 70.0],
            ),
            TrackedDetection(
                track_id=20,
                class_id=0,
                class_name="person",
                confidence=0.81,
                bbox=[150.0, 150.0, 180.0, 210.0],
            ),
        ]


@pytest.fixture(autouse=True)
def inject_mock_detector():
    mock = MockInvestigationDetector()
    detector.set_detector(mock)
    yield mock
    detector.set_detector(None)


def test_color_extractor():
    # Create pure red crop (BGR: 0, 0, 255)
    red_crop = np.zeros((60, 60, 3), dtype=np.uint8)
    red_crop[:, :] = [0, 0, 255]
    assert extract_dominant_color(red_crop) == "red"

    # Create pure blue crop (BGR: 255, 0, 0)
    blue_crop = np.zeros((60, 60, 3), dtype=np.uint8)
    blue_crop[:, :] = [255, 0, 0]
    assert extract_dominant_color(blue_crop) == "blue"


def test_specific_target_investigation(client: TestClient, tmp_path):
    video_path = tmp_path / "target_test.mp4"
    write_sample_video(video_path, frames=15, width=320, height=240, fps=10)

    with video_path.open("rb") as f:
        res = client.post("/api/videos/analyze", files={"file": ("target_test.mp4", f, "video/mp4")})
    assert res.status_code == 200
    video_id = res.json()["id"]

    # 1. Test Candidate Extraction
    cand_res = client.get(f"/api/videos/{video_id}/candidates?frame_index=0")
    assert cand_res.status_code == 200
    candidates = cand_res.json()["candidates"]
    assert len(candidates) >= 1
    assert any(c["class_name"] == "car" for c in candidates)

    # 2. Launch Specific Target Investigation (Target: Car)
    req = InvestigationCreateRequest(
        video_id=video_id,
        mode=InvestigationMode.SPECIFIC_TARGET,
        target_config=SpecificTargetConfig(
            target_criteria=TargetSelectionCriteria(
                target_class="car",
                seed_bbox=[20.0, 30.0, 80.0, 70.0],
            ),
            camera_zone_label="Main Gate Area",
        ),
        max_frames=10,
    )
    inv_res = client.post("/api/investigations", json=req.model_dump())
    assert inv_res.status_code == 200
    job_id = inv_res.json()["job_id"]
    assert inv_res.json()["mode"] == "specific_target"

    # Wait for completion
    import time
    for _ in range(30):
        detail_res = client.get(f"/api/investigations/{job_id}/results")
        if detail_res.json()["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)

    assert detail_res.status_code == 200
    data = detail_res.json()
    assert data["status"] == "completed"
    assert data["summary"]["target_telemetry"] is not None
    telemetry = data["summary"]["target_telemetry"]
    assert telemetry["target_class"] == "car"
    assert telemetry["assigned_track_id"] == 10
    assert telemetry["total_visible_duration_seconds"] > 0


def test_suspicious_activity_investigation(client: TestClient, tmp_path):
    video_path = tmp_path / "suspicious_test.mp4"
    write_sample_video(video_path, frames=12, width=320, height=240, fps=10)

    with video_path.open("rb") as f:
        res = client.post("/api/videos/analyze", files={"file": ("suspicious_test.mp4", f, "video/mp4")})
    assert res.status_code == 200
    video_id = res.json()["id"]

    req = InvestigationCreateRequest(
        video_id=video_id,
        mode=InvestigationMode.SUSPICIOUS_ACTIVITY,
        suspicious_config=SuspiciousActivityConfig(
            restricted_zones=[
                ZonePolygon(
                    zone_id="restricted_dock",
                    name="Restricted Loading Dock",
                    points=[[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]],
                    is_restricted=True,
                )
            ],
            stop_duration_threshold_seconds=1.0,
        ),
        max_frames=10,
    )
    inv_res = client.post("/api/investigations", json=req.model_dump())
    assert inv_res.status_code == 200
    job_id = inv_res.json()["job_id"]

    import time
    for _ in range(30):
        detail_res = client.get(f"/api/investigations/{job_id}/results")
        if detail_res.json()["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)

    assert detail_res.status_code == 200
    data = detail_res.json()
    assert data["status"] == "completed"

    # Test updating event review status
    if len(data["events"]) > 0:
        event_id = data["events"][0]["event_id"]
        patch_res = client.patch(
            f"/api/investigations/{job_id}/events/{event_id}",
            json={"review_status": "Verified Incident", "notes": "Investigator confirmed entry."},
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["review_status"] == "Verified Incident"


def test_zone_polygon_schema_validation():
    """Verify polygon coordinate validation and normalization contract."""
    # 1. Valid polygon with normalized coords
    valid_zone = ZonePolygon(
        zone_id="zone_1",
        name="Valid Perimeter",
        points=[[0.1, 0.1], [0.8, 0.1], [0.8, 0.8], [0.1, 0.8]],
        is_restricted=True,
    )
    assert len(valid_zone.points) == 4
    assert valid_zone.points[0] == [0.1, 0.1]

    # 2. Clamps micro float drift
    drift_zone = ZonePolygon(
        zone_id="zone_drift",
        name="Micro Drift",
        points=[[-0.01, 0.0], [1.02, 0.0], [1.0, 1.0], [0.0, 1.0]],
    )
    assert drift_zone.points[0] == [0.0, 0.0]
    assert drift_zone.points[1] == [1.0, 0.0]

    # 3. Rejects fewer than 3 vertices
    with pytest.raises(ValidationError):
        ZonePolygon(
            zone_id="invalid_too_few",
            name="Two Points Only",
            points=[[0.1, 0.1], [0.5, 0.5]],
        )

    # 4. Rejects out-of-range coordinates (> 1.05 or < -0.05)
    with pytest.raises(ValidationError):
        ZonePolygon(
            zone_id="invalid_screen_px",
            name="Raw Screen Pixels",
            points=[[100.0, 200.0], [300.0, 200.0], [300.0, 400.0]],
        )

    # 5. Rejects non-2D points
    with pytest.raises(ValidationError):
        ZonePolygon(
            zone_id="invalid_3d",
            name="3D Point",
            points=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
        )


def test_point_in_polygon_geometry():
    """Verify ray-casting point containment for surveillance polygons."""
    # Unit box from [0.2, 0.2] to [0.6, 0.6]
    poly = [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]]

    assert point_in_polygon(0.4, 0.4, poly) is True  # Center
    assert point_in_polygon(0.1, 0.1, poly) is False  # Outside top-left
    assert point_in_polygon(0.8, 0.8, poly) is False  # Outside bottom-right
    assert point_in_polygon(0.4, 0.1, poly) is False  # Outside above
    assert point_in_polygon(0.4, 0.9, poly) is False  # Outside below
    # Non-convex / triangle
    tri = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]
    assert point_in_polygon(0.5, 0.3, tri) is True
    assert point_in_polygon(0.1, 0.8, tri) is False


def test_suspicious_activity_multiple_custom_zones(client: TestClient, tmp_path):
    """Verify backend accepts and correctly evaluates multiple user-defined zones."""
    video_path = tmp_path / "multi_zone_test.mp4"
    write_sample_video(video_path, frames=10, width=320, height=240, fps=10)

    with video_path.open("rb") as f:
        res = client.post("/api/videos/analyze", files={"file": ("multi_zone_test.mp4", f, "video/mp4")})
    assert res.status_code == 200
    video_id = res.json()["id"]

    # In MockInvestigationDetector:
    # Car centroid is around (0.156, 0.208) in [0..1]
    # Person centroid is around (0.515, 0.750) in [0..1]
    req = InvestigationCreateRequest(
        video_id=video_id,
        mode=InvestigationMode.SUSPICIOUS_ACTIVITY,
        suspicious_config=SuspiciousActivityConfig(
            restricted_zones=[
                ZonePolygon(
                    zone_id="custom_car_zone",
                    name="North Gate Restricted Perimeter",
                    points=[[0.05, 0.05], [0.40, 0.05], [0.40, 0.40], [0.05, 0.40]],
                    is_restricted=True,
                ),
                ZonePolygon(
                    zone_id="custom_pedestrian_zone",
                    name="Pedestrian Observation Walkway",
                    points=[[0.45, 0.60], [0.70, 0.60], [0.70, 0.90], [0.45, 0.90]],
                    is_restricted=False,
                ),
            ],
            stop_duration_threshold_seconds=1.0,
        ),
        max_frames=8,
    )
    inv_res = client.post("/api/investigations", json=req.model_dump())
    assert inv_res.status_code == 200
    job_id = inv_res.json()["job_id"]

    for _ in range(30):
        detail_res = client.get(f"/api/investigations/{job_id}/results")
        if detail_res.json()["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)

    assert detail_res.status_code == 200
    data = detail_res.json()
    assert data["status"] == "completed"

    # Verify that the restricted zone entry event specifically cites the custom zone name
    restricted_events = [e for e in data["events"] if e["event_type"] == "restricted_zone_entry"]
    assert len(restricted_events) >= 1
    assert any("North Gate Restricted Perimeter" in e["label"] for e in restricted_events)


def test_suspicious_activity_fallback_default_zone(client: TestClient, tmp_path):
    """Verify graceful fallback to default zone when user submits no custom zones."""
    video_path = tmp_path / "fallback_zone_test.mp4"
    write_sample_video(video_path, frames=8, width=320, height=240, fps=10)

    with video_path.open("rb") as f:
        res = client.post("/api/videos/analyze", files={"file": ("fallback_zone_test.mp4", f, "video/mp4")})
    assert res.status_code == 200
    video_id = res.json()["id"]

    req = InvestigationCreateRequest(
        video_id=video_id,
        mode=InvestigationMode.SUSPICIOUS_ACTIVITY,
        suspicious_config=SuspiciousActivityConfig(
            restricted_zones=[],  # No zones provided
            stop_duration_threshold_seconds=1.0,
        ),
        max_frames=6,
    )
    inv_res = client.post("/api/investigations", json=req.model_dump())
    assert inv_res.status_code == 200
    job_id = inv_res.json()["job_id"]

    for _ in range(30):
        detail_res = client.get(f"/api/investigations/{job_id}/results")
        if detail_res.json()["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)

    assert detail_res.status_code == 200
    assert detail_res.json()["status"] == "completed"


def test_repeated_zone_crossings_logic():
    """Verify repeated crossing rule engine with custom zones."""
    zone_a = ZonePolygon(
        zone_id="zone_a",
        name="Zone Alpha",
        points=[[0.0, 0.0], [0.4, 0.0], [0.4, 0.4], [0.0, 0.4]],
        is_restricted=False,
    )
    zone_b = ZonePolygon(
        zone_id="zone_b",
        name="Zone Beta",
        points=[[0.6, 0.0], [1.0, 0.0], [1.0, 0.4], [0.6, 0.4]],
        is_restricted=False,
    )

    cfg = SuspiciousActivityConfig(
        restricted_zones=[zone_a, zone_b],
        repeated_crossing_threshold=3,
        stop_duration_threshold_seconds=10.0,
    )
    detector_inst = SuspiciousActivityDetector(cfg, fps=10.0, width=100, height=100)
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)

    # Frame 0: object in Zone A (cx=20, cy=20 -> norm 0.2, 0.2)
    det_a = [TrackedDetection(track_id=1, class_id=0, class_name="person", confidence=0.9, bbox=[10.0, 10.0, 30.0, 30.0])]
    detector_inst.process_frame(0, 0.0, dummy_frame, det_a)

    # Frame 1: object moves to Zone B (cx=80, cy=20 -> norm 0.8, 0.2) -> 1st transition
    det_b = [TrackedDetection(track_id=1, class_id=0, class_name="person", confidence=0.9, bbox=[70.0, 10.0, 90.0, 30.0])]
    detector_inst.process_frame(1, 1.0, dummy_frame, det_b)

    # Frame 2: object moves back to Zone A -> 2nd transition
    detector_inst.process_frame(2, 2.0, dummy_frame, det_a)

    # Frame 3: object moves back to Zone B -> 3rd transition (threshold=3 reached!)
    detector_inst.process_frame(3, 3.0, dummy_frame, det_b)

    # Verify event generated
    crossing_events = [e for e in detector_inst.events if e.event_type == "repeated_zone_crossing"]
    assert len(crossing_events) == 1
    assert "Repeated Zone Crossing Indicator" in crossing_events[0].label


def test_list_investigations_endpoint(client: TestClient, tmp_path):
    """Verify GET /api/investigations returns list of investigations including newly created ones."""
    video_path = tmp_path / "list_inv_test.mp4"
    write_sample_video(video_path, frames=5, width=320, height=240, fps=10)

    with video_path.open("rb") as f:
        res = client.post("/api/videos/analyze", files={"file": ("list_inv_test.mp4", f, "video/mp4")})
    assert res.status_code == 200
    video_id = res.json()["id"]

    req = InvestigationCreateRequest(
        video_id=video_id,
        mode=InvestigationMode.ACCIDENT_DETECTION,
        accident_config=AccidentDetectionConfig(ttc_threshold_seconds=2.0),
        max_frames=5,
    )
    inv_res = client.post("/api/investigations", json=req.model_dump())
    assert inv_res.status_code == 200
    created_id = inv_res.json()["job_id"]

    # Call list investigations
    list_res = client.get("/api/investigations")
    assert list_res.status_code == 200
    items = list_res.json()
    assert isinstance(items, list)
    assert any(item["job_id"] == created_id for item in items)


