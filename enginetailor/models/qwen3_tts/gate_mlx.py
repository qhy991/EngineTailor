"""Unqualified offline numerical comparison; never an acceptance authority."""
import json
from pathlib import Path
import hashlib


def compare(reference_dir, candidate_dir):
    import numpy as np
    reference_dir, candidate_dir = Path(reference_dir), Path(candidate_dir)
    report = {'status':'diagnostic_only','audio_semantics':'unreviewed','metrics':{},'corruption_sensitivity':{},'artifact_hashes':{}}
    for name in ('talker_logits','predictor_logits','waveform'):
        left_path, right_path = reference_dir/(name+'.npy'), candidate_dir/(name+'.npy')
        a,b=np.load(left_path,allow_pickle=False),np.load(right_path,allow_pickle=False)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Missing, non-finite or shape-drifted '+name)
        delta=a.astype(np.float64)-b.astype(np.float64)
        values={'shape':list(a.shape),'exact':bool(np.array_equal(a,b)),'max_abs':float(np.abs(delta).max()),'rmse':float(np.sqrt(np.mean(delta*delta))),'relative_l2':float(np.linalg.norm(delta)/(np.linalg.norm(a)+1e-30))}
        if name.endswith('logits'):
            if a.ndim!=2 or a.shape[1]<2:raise ValueError('Expected [steps,vocabulary] logits')
            matches=int(np.count_nonzero(a.argmax(-1)==b.argmax(-1)))
            values.update(matches=matches,steps=len(a),top1_agreement=matches/len(a))
            bad=np.roll(a,1,axis=-1)
            report['corruption_sensitivity'][name]={'perturbation':'class-axis cyclic shift of reference logits','top1_agreement':float(np.mean(a.argmax(-1)==bad.argmax(-1)))}
        else:
            report['corruption_sensitivity'][name]={'perturbation':'polarity inversion of reference waveform','relative_l2':float(np.linalg.norm(a-(-a))/(np.linalg.norm(a)+1e-30))}
        report['metrics'][name]=values
        report['artifact_hashes'][name]={'reference_sha256':hashlib.sha256(left_path.read_bytes()).hexdigest(),'candidate_sha256':hashlib.sha256(right_path.read_bytes()).hexdigest()}
    report['remaining_admission']='Complete source-bound original corpus, independently reviewed thresholds and control gate, full observed audio pairs, independent performance verification. Sensitivity numbers do not constitute CONTROL PASS.'
    return report

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = compare(args.reference, args.candidate)
    with open(args.output, 'x') as stream:
        json.dump(report, stream, indent=2)
    print('DIAGNOSTIC ONLY: no registered numerical or audio admission; see ' + args.output)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())

