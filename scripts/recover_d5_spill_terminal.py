"""Publish a verified D5 terminal state after a sampler-only spill race.

The original failed output remains immutable. This recovery makes no model calls.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n', encoding='utf-8')


def recover(source: Path, target: Path, inventory: dict[str, str], *,
            original_receipt_sha256: str, verification_sha256: str,
            source_bundle: bytes | None = None) -> dict:
    source = Path(source)
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    journal_path = source / 'goal04_d5/journal.json'
    receipt_path = source / 'goal04_d5/receipt.json'
    if sha256(receipt_path) != original_receipt_sha256:
        raise ValueError('Original receipt hash mismatch')
    journal = json.loads(journal_path.read_text(encoding='utf-8'))
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    error = journal.get('error') or ''
    if not (journal.get('status') == receipt.get('status') == 'INCOMPLETE' and
            error.startswith('FileNotFoundError:') and
            '/spill/duckdb_temp_storage_' in error and
            journal.get('job_id') == receipt.get('job_id') == 'd5-r2-j4' and
            journal.get('forward_attempts') == journal.get('actual_model_calls') == 6 and
            journal.get('optimizer_updates') == 0 and
            len(journal.get('completed_windows', [])) == len(journal.get('slots', [])) == 6 and
            all(slot['status'] == 'COMPLETE' for slot in journal['slots']) and
            journal.get('terminal_replay') == receipt.get('terminal_replay') and
            receipt.get('last_end') == 1672531200 and
            receipt.get('journal_sha256') == sha256(journal_path)):
        raise ValueError('Not a complete six-window sampler-only failure')
    resources = json.loads((source / 'goal04_d5/resources.json').read_text(encoding='utf-8'))
    if (resources.get('spill_unavailable_reason') != error or
            receipt.get('resources_sha256') != sha256(source / 'goal04_d5/resources.json')):
        raise ValueError('Resource record does not explain the incomplete status')
    names = {str(path.relative_to(source)).replace('\\', '/')
             for path in (source / 'goal04_d5').rglob('*') if path.is_file()}
    if source_bundle is None:
        names.add('goal04_d5_source.zip')
    elif hashlib.sha256(source_bundle).hexdigest() != inventory['goal04_d5_source.zip']:
        raise ValueError('Embedded original source bundle hash mismatch')
    if names != set(inventory) - ({'goal04_d5_source.zip'} if source_bundle is not None else set()):
        raise ValueError('Mounted artifact inventory differs from verified v2')
    needed = sum((source / name).stat().st_size for name in names)
    needed += len(source_bundle) if source_bundle is not None else 0
    if shutil.disk_usage(target.parent).free < needed + 10 * 1024**3:
        raise OSError('Insufficient disk headroom for verified recovery')
    shutil.copytree(source / 'goal04_d5', target / 'goal04_d5')
    if source_bundle is None:
        shutil.copy2(source / 'goal04_d5_source.zip', target / 'goal04_d5_source.zip')
    else:
        (target / 'goal04_d5_source.zip').write_bytes(source_bundle)
    for name, expected in inventory.items():
        if sha256(target / name) != expected:
            raise ValueError(f'Copied artifact hash mismatch: {name}')
    attestation = dict(schema='goal04_d5_sampler_terminal_recovery_v1',
        job_id='d5-r2-j4', source_kernel_version=2,
        original_status='INCOMPLETE', original_error=error,
        original_receipt_sha256=original_receipt_sha256,
        original_journal_sha256=sha256(journal_path),
        original_resources_sha256=sha256(source / 'goal04_d5/resources.json'),
        original_source_bundle_sha256=inventory['goal04_d5_source.zip'],
        independent_verification_sha256=verification_sha256,
        copied_file_count=len(inventory), copied_file_sha256=inventory,
        recovery_model_calls=0, recovery_optimizer_updates=0,
        acceptance_basis='all six original strategy-window artifacts independently verified')
    write_json(target / 'goal04_d5/recovery-attestation.json', attestation)
    journal['status'] = 'COMPLETE'
    journal['error'] = None
    journal['technical_recovery'] = dict(
        attestation_sha256=sha256(target / 'goal04_d5/recovery-attestation.json'),
        original_receipt_sha256=original_receipt_sha256,
        new_model_calls=0)
    write_json(target / 'goal04_d5/journal.json', journal)
    receipt['status'] = 'COMPLETE'
    receipt['journal_sha256'] = sha256(target / 'goal04_d5/journal.json')
    receipt['technical_recovery'] = journal['technical_recovery']
    write_json(target / 'goal04_d5/receipt.json', receipt)
    return dict(status='COMPLETE_RECOVERED', receipt_sha256=sha256(target / 'goal04_d5/receipt.json'),
                source_receipt_sha256=original_receipt_sha256, recovery_model_calls=0)
