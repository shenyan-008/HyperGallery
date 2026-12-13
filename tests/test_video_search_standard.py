from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from routes import update as update_routes
from services.video_search import (
    VideoIndexTaskState,
    aggregate_video_matches,
    merge_match_segments,
)


def test_merge_match_segments_merges_nearby_hits_and_keeps_best_point():
    matches = [
        {"timestamp_sec": 1.0, "similarity": 87.0},
        {"timestamp_sec": 2.0, "similarity": 90.0},
        {"timestamp_sec": 4.1, "similarity": 81.0},
        {"timestamp_sec": 9.5, "similarity": 78.0},
    ]

    segments = merge_match_segments(matches, gap_sec=2.0)

    assert segments == [
        {
            "start_sec": 1.0,
            "end_sec": 2.0,
            "best_time_sec": 2.0,
            "best_similarity": 90.0,
        },
        {
            "start_sec": 4.1,
            "end_sec": 4.1,
            "best_time_sec": 4.1,
            "best_similarity": 81.0,
        },
        {
            "start_sec": 9.5,
            "end_sec": 9.5,
            "best_time_sec": 9.5,
            "best_similarity": 78.0,
        },
    ]


def test_aggregate_video_matches_returns_video_level_results_sorted_by_best_similarity():
    frame_matches = [
        {"video_path": "b.mp4", "timestamp_sec": 6.0, "similarity": 82.0},
        {"video_path": "a.mp4", "timestamp_sec": 1.0, "similarity": 93.5},
        {"video_path": "a.mp4", "timestamp_sec": 2.0, "similarity": 91.0},
        {"video_path": "b.mp4", "timestamp_sec": 8.5, "similarity": 79.0},
    ]

    aggregated = aggregate_video_matches(frame_matches, gap_sec=2.0)

    assert [item["video_path"] for item in aggregated] == ["a.mp4", "b.mp4"]
    assert aggregated[0]["best_similarity"] == 93.5
    assert aggregated[0]["best_match_time_sec"] == 1.0
    assert aggregated[0]["match_segments"][0]["start_sec"] == 1.0
    assert aggregated[1]["match_segments"][0]["start_sec"] == 6.0


def test_frontend_wires_video_search_mode_update_action_and_seek_support():
    search_js = Path("static/js/search.js").read_text(encoding="utf-8")
    app_js = Path("static/js/app.js").read_text(encoding="utf-8")
    viewer_js = Path("static/js/viewer.js").read_text(encoding="utf-8")
    gallery_js = Path("static/js/gallery.js").read_text(encoding="utf-8")

    assert 'option.value = \'video-image\'' in search_js
    assert "/api/search/video-image" in search_js
    assert "video_itoi" in app_js
    assert "/api/cli/tasks/video_itoi/status" in app_js
    assert "_pollTaskStatus" in app_js  # generic polling (renamed from _pollVideoItoiStatus); video_itoi uses it via statusApi
    assert "pendingSeekSec" in viewer_js
    assert "seekSec: segment.start_sec" in gallery_js


def test_video_index_task_state_tracks_progress_and_finish():
    state = VideoIndexTaskState()
    assert state.start() is True
    state.update(
        stage="collecting_candidates",
        video_total=1,
        video_index=1,
        candidate_done=50,
        candidate_total=100,
    )
    mid = state.snapshot()
    assert mid["running"] is True
    assert mid["percent"] > 0
    assert mid["percent"] < 100

    state.update(stage="encoding_frames", encoded_done=80, encoded_total=100)
    encoding = state.snapshot()
    assert encoding["percent"] > mid["percent"]

    state.finish({"mode": "rebuild", "new": 1})
    done = state.snapshot()
    assert done["running"] is False
    assert done["status"] == "done"
    assert done["stage"] == "done"
    assert done["percent"] == 100.0
    assert done["result"]["mode"] == "rebuild"


def test_video_status_has_progress_without_allowing_anonymous_cancel(monkeypatch):
    import asyncio
    from fastapi import HTTPException
    state = VideoIndexTaskState()
    state.start(owner_task_id='cli-test')
    state.update(stage='encoding_frames', encoded_done=12, encoded_total=40)
    monkeypatch.setattr('services.video_search.get_video_index_task_state', lambda:state)
    data = asyncio.run(update_routes.get_video_itoi_status())
    assert data['running'] and data['owner_task_id'] == 'cli-test' and data['encoded_done'] == 12
    with pytest.raises(HTTPException) as exc:
        asyncio.run(update_routes.cancel_video_itoi())
    assert exc.value.status_code == 422 and not state.is_cancel_requested()


def test_legacy_video_start_uses_identifiable_command_center(monkeypatch):
    import asyncio
    from services import cli_command_center
    monkeypatch.setattr(cli_command_center, 'start_task', lambda key, argv: {
        'status':'already_running','running':True,'key':key,'argv':argv,'task_id':'cli-x','execution_generation':2})
    data = asyncio.run(update_routes.trigger_video_itoi(force=1))
    assert data['key'] == 'video_itoi' and data['argv'] == ['task','video_itoi','--force']
    assert data['status'] == 'already_running' and data['execution_generation'] == 2
