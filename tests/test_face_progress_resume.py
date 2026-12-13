# PURPOSE: Regression tests for face resume markers.
# WHEN: Run after changing services/face_recognition.py or services/face_progress.py.
# MAINTAIN: Use fake sessions only; never load InsightFace or touch production faces.db.
# DO NOT: Read source photo libraries, load GPU models, or write production databases.

from types import SimpleNamespace


def test_scan_single_file_marks_zero_face_results_as_scanned(monkeypatch):
    import models.database as database
    import services.face_progress as face_progress
    import services.signatures as signatures
    from services.face_recognition import FaceRecognitionService

    marked = {}

    class FileSession:
        def query(self, _model):
            return self

        def filter_by(self, **_kwargs):
            return self

        def first(self):
            return SimpleNamespace(file_type="image", relative_path="folder/1.jpg")

        def close(self):
            pass

    class FaceSession:
        def __init__(self):
            self.deleted = False
            self.committed = False
            self.added = []

        def query(self, _model):
            return self

        def filter_by(self, **_kwargs):
            return self

        def delete(self):
            self.deleted = True

        def get(self, _model, _file_id):
            return None

        def add(self, value):
            self.added.append(value)

        def commit(self):
            self.committed = True

        def rollback(self):
            raise AssertionError("zero-face scan should not rollback")

        def close(self):
            pass

    face_session = FaceSession()
    monkeypatch.setattr(database, "get_session", lambda: FileSession())
    monkeypatch.setattr(database, "get_faces_session", lambda: face_session)
    monkeypatch.setattr("services.security.source_relative_path", lambda rel: f"X:/{rel}")
    monkeypatch.setattr(signatures, "face_signature", lambda: "face-sig")
    monkeypatch.setattr(face_progress, "mark_scanned",
                        lambda file_id, signature, face_count=0:
                        marked.update(file_id=file_id, signature=signature, face_count=face_count))

    service = FaceRecognitionService()
    monkeypatch.setattr(service, "detect_faces", lambda _path: [])

    assert service.scan_single_file(7) == 0
    assert face_session.deleted is True
    assert face_session.committed is True
    assert marked == {}
    assert len(face_session.added) == 1
    assert face_session.added[0].file_id == 7
    assert face_session.added[0].signature == "face-sig"
    assert face_session.added[0].face_count == 0
