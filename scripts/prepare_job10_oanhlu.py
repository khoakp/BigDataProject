"""Prepare the owner-approved Job 10 submission for the oanhlu account."""
import ast
import base64
import hashlib
import io
import json
import os
import re
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/processed/goal04_d5_next_wave_staging_v1/d5-r3-j2'
APPROVAL = ROOT / 'data/processed/goal04_d5_d5-r3-j2_approval_v1'
TRANSFER = ROOT / 'data/processed/goal04_d5_job10_transfer_v1'
TARGET = ROOT / 'data/processed/goal04_d5_job10_oanhlu_v1'
KERNEL = 'oanhlu/moviegraph-v2-d5-r3-j2'
TRANSFER_ID = 'oanhlu/moviegraph-v2-d5-job9-continuation'
APPROVAL_ID = 'oanhlu/moviegraph-d5-d5-r3-j2-approval'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def prepare():
    assert not TARGET.exists(), 'target already exists'
    wrapper = (SOURCE / 'runner.py').read_text(encoding='utf-8')
    tree = ast.parse(wrapper)
    encoded = tree.body[3].value.args[0].value
    bundle = base64.b64decode(encoded)
    assert sha(bundle) == '1c5c1b4b862a3ed64c157cb24b567377a414b1f6bb2d02138ffe3f5f3d2882b0'
    updated = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(bundle)) as original, zipfile.ZipFile(updated, 'w') as output:
        for entry in original.infolist():
            raw = original.read(entry.filename)
            if entry.filename == 'scripts/kaggle_d5_runner.py':
                source = raw.decode('utf-8')
                source = source.replace(
                    "JOB10_TRANSFER_SOURCE = 'khoakp/moviegraph-v2-d5-job9-continuation'",
                    f"JOB10_TRANSFER_SOURCE = '{TRANSFER_ID}'")
                source = source.replace(
                    "expected_kernel = JOB9_KERNEL if job_id == JOB9 else f'khoakp/moviegraph-v2-{job_id}'",
                    f"expected_kernel = (JOB9_KERNEL if job_id == JOB9 else '{KERNEL}' if job_id == JOB10 else f'khoakp/moviegraph-v2-{{job_id}}')")
                source = source.replace(
                    "expected_sources = ([JOB9_INPUT_SOURCE] if job_id == JOB9 else",
                    "expected_sources = ([JOB9_INPUT_SOURCE] if job_id == JOB9 else\n        [JOB9_INPUT_SOURCE, JOB10_TRANSFER_SOURCE] if job_id == JOB10 else")
                source = source.replace(
                    "expected_versions = (JOB9_INPUT_VERSIONS if job_id == JOB9 else {",
                    "expected_versions = (JOB9_INPUT_VERSIONS if job_id == JOB9 else\n        {'job9_dataset': 1, 'job9_transfer_dataset': 1} if job_id == JOB10 else {")
                assert source.count(TRANSFER_ID) == 1
                assert source.count(f"'{KERNEL}'") == 1
                raw = source.encode('utf-8')
            output.writestr(entry, raw)
    new_bundle = updated.getvalue()
    new_sha = sha(new_bundle)
    wrapper, count = re.subn(r"(?m)^payload = base64\.b64decode\('.*'\)$",
        lambda _: f"payload = base64.b64decode('{base64.b64encode(new_bundle).decode()}')", wrapper)
    assert count == 1
    wrapper = wrapper.replace(sha(bundle), new_sha)
    assert sha(bundle) not in wrapper

    approval = json.loads((APPROVAL / 'd5-owner-approval.json').read_text(encoding='utf-8'))
    assert approval['approved_kernel_id'] == 'khoakp/moviegraph-v2-d5-r3-j2'
    approval['approved_kernel_id'] = KERNEL
    approval['approved_source_bundle_sha256'] = new_sha
    approval['approved_input_sources'] = [
        'oanhlu/moviegraph-v2-d5-job9-inputs', TRANSFER_ID]
    approval['approved_input_versions'] = {'job9_dataset': 1, 'job9_transfer_dataset': 1}
    approval['owner_decision_reference'] += '; Owner approved oanhlu Job 10 submission 2026-11-28'

    metadata = json.loads((SOURCE / 'kernel-metadata.json').read_text(encoding='utf-8'))
    metadata['id'] = KERNEL
    metadata['dataset_sources'] = [*approval['approved_input_sources'], APPROVAL_ID]
    metadata['kernel_sources'] = []

    TARGET.mkdir(parents=True)
    stage = TARGET / 'kernel'
    stage.mkdir()
    (stage / 'runner.py').write_text(wrapper, encoding='utf-8')
    (stage / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    approval_dir = TARGET / 'approval'
    approval_dir.mkdir()
    (approval_dir / 'd5-owner-approval.json').write_text(json.dumps(approval, indent=2) + '\n', encoding='utf-8')
    approval_meta = json.loads((APPROVAL / 'dataset-metadata.json').read_text(encoding='utf-8'))
    approval_meta['id'] = APPROVAL_ID
    (approval_dir / 'dataset-metadata.json').write_text(json.dumps(approval_meta, indent=2) + '\n', encoding='utf-8')
    transfer_dir = TARGET / 'transfer'
    transfer_dir.mkdir()
    for file in TRANSFER.rglob('*'):
        if file.is_file() and file.name != 'dataset-metadata.json':
            destination = transfer_dir / file.relative_to(TRANSFER)
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(file, destination)
    transfer_meta = json.loads((TRANSFER / 'dataset-metadata.json').read_text(encoding='utf-8'))
    transfer_meta['id'] = TRANSFER_ID
    (transfer_dir / 'dataset-metadata.json').write_text(json.dumps(transfer_meta, indent=2) + '\n', encoding='utf-8')
    assert len(list(transfer_dir.rglob('*'))) >= 53
    print(json.dumps({'kernel': KERNEL, 'bundle_sha256': new_sha,
                      'approval_sha256': sha((approval_dir / 'd5-owner-approval.json').read_bytes()),
                      'transfer_files': len([p for p in transfer_dir.rglob('*') if p.is_file()])}))


if __name__ == '__main__':
    prepare()
