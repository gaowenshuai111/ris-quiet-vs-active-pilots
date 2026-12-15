"""Recount full-walk versus sparse R3, without regenerating or retiming inputs."""
import argparse
import csv
import io
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles
from zipfile import ZipFile

ARCHIVE_HASH = '3791ff4a0f282dc66071e77cdf791c38ccb6e45fe9032c50ff5c512e31874c7a'
ORDERS = (361547, 361548)
ARMS = {1, 2, 3, 4, 5, 6, 13}

def recount(path):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != ARCHIVE_HASH:
            raise ValueError('Frozen_R3_Confirmation.zip digest mismatch')
    results = []
    with ZipFile(path) as z:
        for run in ORDERS:
            member = f'confirmation/recorded/{run}/index24/tripletime{run}.csv'
            raw = z.read(member)
            data = {}
            for row in csv.DictReader(io.StringIO(raw.decode('ascii'))):
                case, rep, arm = map(int, (row['case'], row['rep'], row['arm']))
                t = float(row['ns'])
                if not (t > 0 and t < float('inf')) or arm in data.setdefault((case, rep), {}):
                    raise ValueError('invalid measurement or duplicate')
                data[case, rep][arm] = t
            if set(data) != {(c, i) for c in range(2) for i in range(31)} or any(set(d) != ARMS for d in data.values()):
                raise ValueError('incomplete archived paired design')
            for i, cohort in enumerate(('Rapid', 'Mixed')):
                ds = [data[i, j] for j in range(31)]
                pct = [100 * (1 - x[3] / x[13]) for x in ds]
                q1, _, q3 = quantiles(pct, n=4, method='inclusive')
                results.append(dict(process_order_seed=run, cohort=cohort,
                                    timing_csv_sha256=hashlib.sha256(raw).hexdigest(),
                                    paired_sweeps=len(ds), sparse_faster=sum(x > 0 for x in pct),
                                    median_saving_pct=round(median(pct),6),
                                    quartile_saving_pct=[round(q1,6),round(q3,6)],
                                    sparse_median_us=round(median(x[3] for x in ds)/1000,6),
                                    full_walk_median_us=round(median(x[13] for x in ds)/1000,6)))
    return dict(archive_sha256=ARCHIVE_HASH, design='retrospective secondary comparison of archived timing sweeps', rows=results)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    print(json.dumps(recount(args.archive), indent=2))
