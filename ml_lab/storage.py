"""Penyimpanan lokal berbasis JSON + CSV, tanpa SQLite ataupun database server.

Satu manifest video JSON dan satu CSV anotasi per video; penulisan memakai
atomic replace untuk mencegah file parsial saat aplikasi ditutup. Dirancang
untuk workflow single-user lokal di VS Code.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIDEOS = ROOT / 'videos'
LABELS_DIR = ROOT / 'labels'
CACHE = ROOT / 'cache'
MODELS = ROOT / 'models'
REPORTS = ROOT / 'reports'
REGISTRY = ROOT / 'videos.json'
SINGLE_LABELS_DIR = ROOT / 'labels_single'

LABELS = {
    '1': 'NORMAL',
    '2': 'YAWN',
    '3': 'DROWSY',
    '4': 'DISTRACTION_PHONE',
    '5': 'DISTRACTION_LOOKING_AWAY',
}
LABEL_NAMES = tuple(LABELS.values())

MULTI_LABEL_ANNOTATION_COLUMNS = [
    'id', 'video_id', 'driver_id', 'session_id', 'start_frame', 'end_frame',
    'start_sec', 'end_sec', 'labels', 'included', 'status', 'edit_of', 'updated_at',
]
ANNOTATION_COLUMNS = [
    'id', 'video_id', 'driver_id', 'session_id', 'start_frame', 'end_frame',
    'start_sec', 'end_sec', 'label', 'included', 'status', 'edit_of', 'updated_at',
]
LEGACY_ANNOTATION_COLUMNS = ['id', 'video_id', 'start_sec', 'end_sec', 'label', 'updated_at']
_UNSET = object()


def initialize():
    for p in (VIDEOS, LABELS_DIR, SINGLE_LABELS_DIR, CACHE, MODELS, REPORTS):
        p.mkdir(parents=True, exist_ok=True)
    if not REGISTRY.exists():
        _write_json(REGISTRY, {'format_version': 1, 'videos': []})


def _atomic_write(path: Path, writer):
    """Write temporary file beside target, fsync then replace (safe per file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json(path: Path, data):
    _atomic_write(path, lambda f: json.dump(data, f, ensure_ascii=False, indent=2))


def _load_registry():
    initialize()
    try:
        data = json.loads(REGISTRY.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f'Manifest video tidak valid: {REGISTRY}. Periksa backup; tidak akan ditimpa.') from exc
    if not isinstance(data, dict) or data.get('format_version') != 1 or not isinstance(data.get('videos'), list):
        raise ValueError(f'Skema manifest video tidak dikenali: {REGISTRY}')
    return data


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def register_video(path: str, driver_id: str, session_id: str):
    import cv2
    initialize()
    source = Path(path).expanduser().resolve()
    if not source.is_file() or source.stat().st_size == 0:
        raise ValueError(f'Video tidak ditemukan atau kosong: {source}')
    driver_id = driver_id.strip()
    session_id = session_id.strip()
    if not driver_id or not session_id:
        raise ValueError('driver-id dan session-id wajib diisi')
    digest = sha256_file(source)
    registry = _load_registry()
    existing = next((v for v in registry['videos'] if v['sha256'] == digest), None)
    if existing:
        # Identical video bytes are one dataset item. Let a re-upload update
        # only its display name, retaining the video_id used by annotations,
        # feature caches, and model reports.
        name_updated = existing.get('filename') != source.name
        metadata_preserved = (
            existing['driver_id'] != driver_id or existing['session_id'] != session_id
        )
        if metadata_preserved and not name_updated:
            raise ValueError(
                f'Video sudah terdaftar sebagai {existing["video_id"]} dengan '
                f'metadata {existing["driver_id"]}/{existing["session_id"]}; '
                f'input {driver_id}/{session_id} berbeda. Untuk mengganti nama saja, '
                'unggah dengan nama file baru; metadata yang tersimpan akan dipertahankan.'
            )
        if name_updated:
            existing['filename'] = source.name

        # A stale manifest can outlive a manually removed source file. If the
        # same video is uploaded again, restore the canonical copy under the
        # existing video_id instead of leaving the record unavailable.
        existing_path = Path(str(existing.get('path') or ''))
        restored = not existing_path.is_file()
        if restored:
            target = VIDEOS / (existing['video_id'] + source.suffix.lower())
            if not (target.is_file() and sha256_file(target) == digest):
                fd, temp_name = tempfile.mkstemp(prefix='.restore-', suffix=target.suffix, dir=VIDEOS)
                os.close(fd)
                tmp = Path(temp_name)
                try:
                    shutil.copy2(source, tmp)
                    if sha256_file(tmp) != digest:
                        raise OSError('Checksum video berubah selama pemulihan; impor dibatalkan.')
                    tmp.replace(target)
                finally:
                    tmp.unlink(missing_ok=True)
            existing['path'] = str(target)

        if name_updated or restored:
            _write_json(REGISTRY, registry)
        result = dict(existing)
        # These transient flags are only for the CLI result; they are not
        # written into videos.json.
        result['_filename_updated'] = name_updated
        result['_source_restored'] = restored
        result['_metadata_preserved'] = metadata_preserved
        result['_requested_driver_id'] = driver_id
        result['_requested_session_id'] = session_id
        return result, False

    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise ValueError(f'OpenCV gagal membaca video: {source}')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not (fps > 0 and fps < 250 and count > 0):
            raise ValueError('FPS/durasi video tidak valid; perlu file video lain atau diperbaiki.')
        duration = count / fps
    finally:
        cap.release()

    video_id = digest[:16]
    target = VIDEOS / (video_id + source.suffix.lower())
    if source != target:
        # Pakai file sementara agar video belum lengkap tidak terlihat sebagai import berhasil.
        fd, temp_name = tempfile.mkstemp(prefix='.import-', suffix=target.suffix, dir=VIDEOS)
        os.close(fd)
        tmp = Path(temp_name)
        try:
            shutil.copy2(source, tmp)
            if sha256_file(tmp) != digest:
                raise OSError('Checksum video berubah selama penyalinan; impor dibatalkan.')
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    record = {
        'video_id': video_id, 'filename': source.name,
        'driver_id': driver_id, 'session_id': session_id,
        'sha256': digest, 'path': str(target),
        'fps': fps, 'duration_s': duration, 'frame_count': count,
        'created_at': datetime.now(timezone.utc).isoformat(),
    }
    registry['videos'].append(record)
    _write_json(REGISTRY, registry)
    return dict(record), True


def list_videos():
    return [dict(r) for r in sorted(_load_registry()['videos'], key=lambda v: v['created_at'])]


def get_video(video_id: str):
    found = next((v for v in _load_registry()['videos'] if v['video_id'] == video_id), None)
    if found is None:
        raise ValueError(f'Video ID tidak ditemukan: {video_id}')
    return dict(found)


def _label_path(video_id: str):
    # Jangan membolehkan user memasukkan arbitrary relative path ke dalam filesystem.
    if not video_id or not all(c in '0123456789abcdef' for c in video_id) or len(video_id) != 16:
        raise ValueError('Format video ID tidak valid')
    return LABELS_DIR / f'{video_id}.csv'


def _active_label_path(video_id: str):
    """Use reviewed single-label copies when present; keep source annotations intact."""
    reviewed = SINGLE_LABELS_DIR / f'{video_id}.csv'
    return reviewed if reviewed.is_file() else _label_path(video_id)


def _included_value(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {'1', 'true', 'yes'}


def _parse_labels(value):
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            # Compatibility for callers that still pass one label as a string.
            parsed = [value] if value else []
    else:
        parsed = value
    if not isinstance(parsed, (list, tuple, set)):
        raise ValueError('labels harus berupa daftar label')
    labels = list(dict.fromkeys(str(item).strip() for item in parsed if str(item).strip()))
    if 'NORMAL' in labels and len(labels) > 1:
        raise ValueError('NORMAL tidak boleh digabung dengan label lain')
    return labels


def _validate_record(row, video):
    labels = _parse_labels(row.get('labels', row.get('label', [])))
    status = str(row.get('status') or ('included' if _included_value(row.get('included')) else 'excluded'))
    included = _included_value(row.get('included'))
    if status not in {'draft', 'included', 'excluded'}:
        raise ValueError(f'Status anotasi tidak dikenal: {status}')
    if status == 'included' and not included:
        status = 'excluded'
    if status != 'included':
        included = False
    if included:
        if not labels:
            raise ValueError('Interval INCLUDE harus memiliki minimal satu label')
        invalid = [label for label in labels if label not in LABEL_NAMES]
        if invalid:
            raise ValueError(f'Label INCLUDE tidak dikenal: {", ".join(invalid)}')

    fps = float(video['fps'])
    start_frame = int(row['start_frame']) if row.get('start_frame') not in (None, '') else round(float(row['start_sec']) * fps)
    start_frame = max(0, min(int(video['frame_count']) - 1, start_frame))
    end_value = row.get('end_frame')
    if end_value in (None, ''):
        end_sec_value = row.get('end_sec')
        end_frame = None if end_sec_value in (None, '') else round(float(end_sec_value) * fps)
    else:
        end_frame = int(end_value)
    if end_frame is not None and not (start_frame < end_frame <= int(video['frame_count'])):
        raise ValueError('END harus berada setelah START dan masih di dalam video')
    if status != 'draft' and end_frame is None:
        raise ValueError('Anotasi yang selesai harus memiliki END')
    start_sec = start_frame / fps
    end_sec = end_frame / fps if end_frame is not None else None
    edit_of = row.get('edit_of')
    return {
        'id': int(row['id']), 'video_id': video['video_id'],
        'driver_id': video['driver_id'], 'session_id': video['session_id'],
        'start_frame': start_frame, 'end_frame': end_frame,
        'start_sec': start_sec, 'end_sec': end_sec, 'labels': labels,
        'label': labels[0] if len(labels) == 1 else None,
        'included': included, 'status': status,
        'edit_of': int(edit_of) if edit_of not in (None, '') else None,
        'updated_at': row.get('updated_at') or datetime.now(timezone.utc).isoformat(),
    }


def _backup_legacy(path: Path, video_id: str):
    backup_dir = LABELS_DIR / 'backups'
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    target = backup_dir / f'{video_id}.legacy-{stamp}.csv'
    shutil.copy2(path, target)
    return target


def _read_annotations(video_id: str):
    path = _active_label_path(video_id)
    if not path.exists():
        return []
    with path.open('r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        try:
            raw_rows = list(reader)
        except (ValueError, TypeError) as exc:
            raise ValueError(f'CSV anotasi tidak valid: {path}') from exc
    video = get_video(video_id)
    if fields == LEGACY_ANNOTATION_COLUMNS:
        # Read old single-label files without rewriting them. Their lack of INCLUDE
        # metadata means they remain excluded until explicitly reviewed.
        legacy_rows = []
        for raw in raw_rows:
            legacy_label = str(raw.get('label') or '').strip()
            legacy_rows.append(_validate_record({
                'id': raw['id'], 'start_sec': raw['start_sec'], 'end_sec': raw['end_sec'],
                'labels': [legacy_label] if legacy_label else [],
                'included': False, 'status': 'excluded', 'updated_at': raw.get('updated_at'),
            }, video))
        return legacy_rows
    if fields not in (ANNOTATION_COLUMNS, MULTI_LABEL_ANNOTATION_COLUMNS):
        raise ValueError(f'Skema file anotasi tidak sesuai: {path}')
    try:
        records = []
        for raw in raw_rows:
            labels = (_parse_labels(raw.get('labels') or '[]') if 'labels' in raw
                      else _parse_labels(raw.get('label') or ''))
            records.append(_validate_record({
                **raw, 'labels': labels,
                'included': _included_value(raw.get('included')),
            }, video))
        return records
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f'CSV anotasi tidak valid: {path}') from exc


def _write_annotations(video_id: str, records):
    path = SINGLE_LABELS_DIR / f'{video_id}.csv'
    ordered = sorted(records, key=lambda r: (r['start_sec'], r['id']))
    def writer(f):
        out = csv.DictWriter(f, fieldnames=ANNOTATION_COLUMNS)
        out.writeheader()
        for row in ordered:
            labels = _parse_labels(row.get('labels', row.get('label', [])))
            if len(labels) > 1:
                raise ValueError(
                    'Anotasi lama memiliki beberapa label. Jalankan export-label-review, '
                    'tinjau satu label per interval, lalu apply-label-review.'
                )
            serialized = {name: row.get(name, '') for name in ANNOTATION_COLUMNS}
            serialized['label'] = labels[0] if labels else ''
            serialized['included'] = 'true' if row['included'] else 'false'
            out.writerow(serialized)
    _atomic_write(path, writer)


def get_annotations(video_id: str):
    get_video(video_id)
    return sorted(_read_annotations(video_id), key=lambda r: (r['start_sec'], r['id']))


def _assert_included_interval_is_disjoint(candidate, peers):
    if not candidate.get('included') or candidate.get('status') != 'included' or candidate.get('end_frame') is None:
        return
    start, end = int(candidate['start_frame']), int(candidate['end_frame'])
    for other in peers:
        if (other['id'] == candidate['id'] or not other.get('included')
                or other.get('status') != 'included' or other.get('end_frame') is None):
            continue
        other_start, other_end = int(other['start_frame']), int(other['end_frame'])
        conflict_start, conflict_end = max(start, other_start), min(end, other_end)
        if conflict_start < conflict_end:
            raise ValueError(
                f"Anotasi INCLUDE #{candidate['id']} overlap dengan #{other['id']} "
                f"pada frame [{conflict_start}, {conflict_end})."
            )


def add_annotation(video_id: str, start: float, end: float | None, labels, included: bool = True,
                   status: str | None = None, start_frame: int | None = None,
                   end_frame: int | None = None, edit_of: int | None = None) -> int:
    video = get_video(video_id)
    rows = get_annotations(video_id)
    new_id = max((r['id'] for r in rows), default=0) + 1
    if status is None:
        status = 'included' if included else ('draft' if end is None else 'excluded')
    labels = _parse_labels(labels)
    if included and len(labels) != 1:
        raise ValueError('INCLUDE harus memiliki tepat satu label utama')
    if len(labels) > 1:
        raise ValueError('Pilih satu label utama per interval')
    row = _validate_record({
        'id': new_id, 'start_sec': float(start), 'end_sec': end,
        'start_frame': start_frame, 'end_frame': end_frame,
        'labels': _parse_labels(labels), 'included': included,
        'status': status, 'edit_of': edit_of,
        'updated_at': datetime.now(timezone.utc).isoformat(),
    }, video)
    _assert_included_interval_is_disjoint(row, rows)
    rows.append(row)
    _write_annotations(video_id, rows)
    return new_id


def update_annotation(annotation_id: int, video_id: str, *, start_frame: int | None = None,
                      end_frame=_UNSET, labels=_UNSET, included: bool | None = None,
                      status: str | None = None, edit_of=_UNSET):
    if video_id is None:
        raise ValueError('video_id harus diberikan saat mengubah anotasi')
    rows = get_annotations(video_id)
    row = next((r for r in rows if r['id'] == annotation_id), None)
    if row is None:
        raise ValueError('Annotation ID tidak ditemukan')
    video = get_video(video_id)
    candidate = dict(row)
    if start_frame is not None:
        candidate['start_frame'] = int(start_frame)
    if end_frame is not _UNSET:
        candidate['end_frame'] = end_frame
    if labels is not _UNSET:
        parsed = _parse_labels(labels)
        if len(parsed) > 1:
            raise ValueError('Pilih satu label utama per interval')
        candidate['labels'] = parsed
    if included is not None:
        candidate['included'] = included
    if status is not None:
        candidate['status'] = status
    if edit_of is not _UNSET:
        candidate['edit_of'] = edit_of
    candidate['updated_at'] = datetime.now(timezone.utc).isoformat()
    updated = _validate_record(candidate, video)
    _assert_included_interval_is_disjoint(updated, [item for item in rows if item['id'] != annotation_id])
    rows[rows.index(row)] = updated
    _write_annotations(video_id, rows)
    return updated


def extend_annotation(annotation_id: int, end: float, video_id: str | None = None):
    """Compatibility wrapper for callers from the original seconds-based API."""
    if video_id is None:
        raise ValueError('video_id harus diberikan saat memperpanjang anotasi')
    video = get_video(video_id)
    end_frame = round(float(end) * float(video['fps']))
    return update_annotation(annotation_id, video_id, end_frame=end_frame)


def commit_draft(annotation_id: int, video_id: str, included: bool):
    """Commit a draft. Editing replaces its original row in one atomic CSV rewrite."""
    rows = get_annotations(video_id)
    draft = next((r for r in rows if r['id'] == annotation_id), None)
    if draft is None or draft['status'] != 'draft':
        raise ValueError('Draft anotasi tidak ditemukan')
    committed_status = 'included' if included else 'excluded'
    committed = _validate_record({**draft, 'included': included, 'status': committed_status}, get_video(video_id))
    if draft['edit_of'] is not None:
        original = next((r for r in rows if r['id'] == draft['edit_of']), None)
        if original is None:
            raise ValueError('Anotasi asal untuk edit tidak ditemukan')
        committed['id'] = original['id']
        committed['edit_of'] = None
        rows = [r for r in rows if r['id'] not in {draft['id'], original['id']}]
    else:
        rows = [r for r in rows if r['id'] != draft['id']]
    rows.append(committed)
    _write_annotations(video_id, rows)
    return committed


def delete_annotation(annotation_id: int, video_id: str | None = None):
    if video_id is None:
        raise ValueError('video_id harus diberikan saat menghapus anotasi')
    rows = get_annotations(video_id)
    updated = [r for r in rows if r['id'] != annotation_id]
    if len(updated) == len(rows):
        raise ValueError('Annotation ID tidak ditemukan')
    _write_annotations(video_id, updated)


def export_clip(video_id: str, annotation_id: int, output_path: str | None = None,
                padding_sec: float = 1.0):
    """Export selected interval to a new MP4; never overwrites the source video."""
    import cv2

    video = get_video(video_id)
    row = next((r for r in get_annotations(video_id) if r['id'] == int(annotation_id)), None)
    if row is None or row['end_frame'] is None:
        raise ValueError('Anotasi lengkap tidak ditemukan')
    if padding_sec < 0:
        raise ValueError('padding-sec tidak boleh negatif')
    source = Path(video['path']).resolve()
    output = (Path(output_path).expanduser().resolve() if output_path else
              REPORTS / 'clips' / f'{video_id}_{annotation_id}.mp4')
    if output == source:
        raise ValueError('File ekspor tidak boleh menimpa video sumber')
    if output.exists():
        raise ValueError(f'File ekspor sudah ada, pilih nama lain: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    fps = float(video['fps'])
    first = max(0, row['start_frame'] - round(padding_sec * fps))
    last_exclusive = min(int(video['frame_count']), row['end_frame'] + round(padding_sec * fps))
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f'Gagal membuka video: {source}')
    writer = None
    written = 0
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError('Tidak dapat membaca frame interval untuk ekspor')
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f'OpenCV gagal membuat MP4: {output}')
        index = first
        while ok and index < last_exclusive:
            writer.write(frame)
            written += 1
            index += 1
            if index >= last_exclusive:
                break
            ok, frame = cap.read()
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if written == 0:
        output.unlink(missing_ok=True)
        raise RuntimeError('Tidak ada frame yang diekspor')
    return output
