"""Extend the frozen wave ledger with the independently verified final jobs."""
import json
from datetime import datetime, timezone
from pathlib import Path

from src.artifacts import file_sha256
from src.benchmarking.goal04_development import _atomic_json, segments


ROOT = Path(__file__).resolve().parents[3]
meta = ROOT / 'results/goal04_d5/meta'
prior_path = meta / 'forward-ledger-wave.json'
prior = json.loads(prior_path.read_text(encoding='utf-8'))
inputs = {key: ROOT / value for key, value in json.loads(
    (meta / 'development-finalize-inputs.json').read_text(encoding='utf-8')).items()}
accepted = ['d4-p0', 'r1-b1']
new_slots = []
for plan in segments():
    job = plan['job_id']
    root = inputs[job]
    journal = json.loads((root / 'journal.json').read_text(encoding='utf-8'))
    receipt = json.loads((root / 'receipt.json').read_text(encoding='utf-8'))
    assert journal['status'] == receipt['status'] == 'COMPLETE'
    assert file_sha256(root / 'journal.json') == receipt['journal_sha256']
    assert len(journal['slots']) == 6 and journal['optimizer_updates'] == 0
    for slot in journal['slots']:
        if slot['status'] == 'COMPLETE':
            accepted.append(slot['slot_id'])
            if job in {'d5-r2-j4', 'd5-r3-j3', 'd5-r3-j4'}:
                new_slots.append(dict(slot_id=slot['slot_id'], job_id=job,
                    boundary=slot['b'], cache_manifest_sha256=slot['cache_manifest_sha256'],
                    receipt_sha256=file_sha256(root / 'receipt.json')))
prior_ids = {entry['slot_id'] for entry in prior['consumed']}
assert len(accepted) == len(set(accepted)) == 73
assert len(prior_ids) == 55 and prior_ids <= set(accepted)
assert len(new_slots) == 18 and {x['slot_id'] for x in new_slots} == set(accepted) - prior_ids
uncertain = list(prior['uncertain_attempts'])
for job in ('d5-r2-j4', 'd5-r3-j3'):
    uncertain.append(dict(job_id=job, version=1, status='CANCEL_ACKNOWLEDGED',
        forward_attempts='UNVERIFIED_0_TO_6', accepted_experimental_result=False,
        observed_output_files=0, kernel_generation='final_wave_2026_11_28',
        evidence=f'results/goal04_d5/raw/rep-{job[4]}/job-{job[-1]}-v1-cancelled-evidence/status-evidence.json'))
assert len(uncertain) == 13
attempts = [dict(kernel=f'khoakp/moviegraph-v2-d5-r2-j4-telemetry-recovery/{v}',
    version=v, status='COMPLETE' if v == 3 else 'ERROR',
    model_calls=0, optimizer_updates=0,
    reason=('mounted input unavailable' if v == 1 else
            'literal receipt SHA typo' if v == 2 else 'verified telemetry-only repair'))
    for v in (1, 2, 3)]
result = dict(schema='goal04_d5_development_forward_ledger_v1',
    recorded_utc=datetime.now(timezone.utc).isoformat(),
    status='DEVELOPMENT_SCHEDULED_SLOTS_VERIFIED',
    prior_ledger_sha256=file_sha256(prior_path),
    accepted_scheduled_forwards=73, scheduled_development_s1=72,
    scheduled_p0=1, phase_e_reserved_scheduled_forwards=27,
    d5_new_s1_forwards=71, optimizer_updates=0,
    accepted_slots=accepted, new_final_wave_slots=new_slots,
    uncertain_attempts=uncertain, technical_recovery_attempts=attempts,
    uncertain_physical_attempts_not_assumed_zero=True)
output = meta / 'forward-ledger-development-final.json'
_atomic_json(output, result)
assert json.loads(output.read_text(encoding='utf-8')) == result
print(json.dumps(dict(status=result['status'], accepted=len(accepted),
                      new=len(new_slots), uncertain=len(uncertain))))
