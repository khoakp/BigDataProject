"""Static D5 package check; no Kaggle submission or GPU execution."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

from src.artifacts import file_sha256
from src.benchmarking.goal04_development import segments
from scripts.kaggle_d5_runner import (JOB9, JOB9_INPUT_SOURCE,
    JOB10, JOB10_TRANSFER_SOURCE, JOB11_PRIOR_KERNEL)


def verify(package: Path) -> dict:
    package = Path(package)
    manifest = json.loads((package / 'package-manifest.json').read_text(encoding='utf-8'))
    plan = json.loads((package / 'execution-plan.json').read_text(encoding='utf-8'))
    expected = [dict(s, windows=[list(w) for w in s['windows']]) for s in segments()]
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True,
                              separators=(',', ':')).encode()).hexdigest()
    if (manifest['status'] != 'BLOCKED_OWNER_APPROVAL' or
            manifest['owner_decision_reference'] is not None or
            plan != expected or plan_sha != manifest['plan_sha256'] or
            sum(j['max_new_forwards'] for j in plan) != 71 or
            manifest['d4_consumed_forwards'] != 2 or
            manifest['phase_e_reserved_forwards'] != 27 or
            manifest['quality_evaluation_authorized'] is not False or
            manifest['holdout_access'] is not False):
        raise ValueError('D5 package plan/budget/approval gate mismatch')
    bundle_sha = manifest['source_bundle_sha256']
    for job in plan:
        folder = package / job['job_id']
        record = json.loads((folder / 'package-manifest.json').read_text(encoding='utf-8'))
        metadata = json.loads((folder / 'kernel-metadata.json').read_text(encoding='utf-8'))
        runner = (folder / 'runner.py').read_text(encoding='utf-8')
        if (record['package'] != manifest or record['job'] != job or
                record['runner_sha256'] != file_sha256(folder / 'runner.py') or
                record['metadata_sha256'] != file_sha256(folder / 'kernel-metadata.json') or
                metadata['id'] != record['kernel_id'] or
                metadata['is_private'] is not True or
                metadata['enable_internet'] is not False or
                metadata['enable_gpu'] is not True or
                metadata['machine_shape'] != 'NvidiaTeslaT4' or
                metadata['code_file'] != 'runner.py'):
            raise ValueError(f'D5 job metadata changed: {job["job_id"]}')
        expected_sources = ([] if job['job_id'] == JOB9 else
            ['khoakp/moviegraph-v2-c3-real-5m-preflight',
             'khoakp/moviegraph-v2-c4-single-t4-training',
             'khoakp/moviegraph-v2-d4-resource-preflight'])
        if not job['job_id'].endswith('-j1') and job['job_id'] != JOB10:
            previous = job['job_id'][:-1] + str(int(job['job_id'][-1]) - 1)
            expected_sources.append(JOB11_PRIOR_KERNEL if job['job_id'] == 'd5-r3-j3'
                                    else f'khoakp/moviegraph-v2-{previous}')
        expected_datasets = ([JOB9_INPUT_SOURCE] if job['job_id'] == JOB9 else
            ['khoakp/moviegraph-v2-feasibility-input',
             'khoakp/moviegraph-v2-c3-canonical'] +
            ([JOB10_TRANSFER_SOURCE] if job['job_id'] == JOB10 else []))
        if (metadata['kernel_sources'] != expected_sources or
                metadata['dataset_sources'] != expected_datasets):
            raise ValueError('D5 private input chain differs')
        env = dict(GOAL04_D5_BUNDLE_SHA256=bundle_sha,
            GOAL04_D5_GIT_HEAD=manifest['git_head'],
            GOAL04_D5_JOB_ID=job['job_id'],
            GOAL04_D5_PLAN_SHA256=manifest['plan_sha256'],
            GOAL04_D5_D4_REPORT_SHA256=manifest['input_sha256']['d4_report'])
        if any(f"os.environ[{key!r}] = {value!r}" not in runner
               for key, value in env.items()):
            raise ValueError('D5 runner identity differs from manifest')
        match = re.search(r"payload = base64\.b64decode\('([A-Za-z0-9+/=]+)'\)", runner)
        if not match:
            raise ValueError('D5 source bundle missing')
        bundle = base64.b64decode(match.group(1), validate=True)
        if hashlib.sha256(bundle).hexdigest() != bundle_sha:
            raise ValueError('D5 source bundle SHA mismatch')
        with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
            if set(archive.namelist()) != set(manifest['source_sha256']):
                raise ValueError('D5 source inventory changed')
            for name, sha in manifest['source_sha256'].items():
                if hashlib.sha256(archive.read(name)).hexdigest() != sha:
                    raise ValueError(f'D5 source changed: {name}')
            counts = list(csv.DictReader(io.StringIO(archive.read(
                'results/goal04_protocol/development-only.csv').decode('utf-8'))))
            if (len(counts) != 24 or
                    any(not '2021-01' <= row['window'] <= '2022-12' for row in counts)):
                raise ValueError('D5 package includes non-development count rows')
            entry = archive.read('scripts/kaggle_d5_runner.py').decode('utf-8')
            if 'approval_gate(' not in entry or "if __name__ == '__main__':" not in entry:
                raise ValueError('D5 approval gate absent')
    return dict(status='PASS_BLOCKED_PENDING_OWNER', jobs=len(plan),
                source_bundle_sha256=bundle_sha, source_files=len(manifest['source_sha256']))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', type=Path, required=True)
    print(json.dumps(verify(parser.parse_args().package), indent=2))
