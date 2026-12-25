"""Week-4 day 3-4 analysis (runs in the molcluster env; RDKit only, no torch).

For each molecule with saved MolCluster groups:
  - per-bead atom composition (indices + elements + ring membership)
  - predefined SMARTS vocab (martini2_vocab-2.txt) coverage
  - departure count: how many matched predefined groups are split across beads
  - extra non-vocab functional groups per molecule (pteridine ring for Folate,
    glycosidic bond / ring oxygen for alpha-CD) recorded as "not covered by vocab"

Outputs:
  benchmarks/MolCluster_groups_summary.csv
  benchmarks/week4_molcluster/<name>_group_detail.json

Usage:
    conda run -n molcluster python pipeline/week4_summary.py
"""
import csv
import json
import os

from rdkit import Chem

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, 'benchmarks')
W4 = os.path.join(BENCH, 'week4_molcluster')
VOCAB = os.path.join(ROOT, 'MolCluster', 'MolCluster', 'data', 'martini2_vocab-2.txt')

def read_vocab():
    entries = []
    with open(VOCAB) as f:
        next(f)
        for line in f:
            line = line.strip()
            if line:
                smarts, name = line.split(None, 1)
                entries.append((name, smarts))
    return entries


def matches(mol, smarts):
    patt = Chem.MolFromSmarts(smarts)
    if patt is None:
        return []
    return [set(m) for m in mol.GetSubstructMatches(patt)]


def analyze(name, smiles, gamma, groups):
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.RemoveHs(mol)
    n = mol.GetNumAtoms()
    assert len(groups) == n, f'{name}: {len(groups)} labels vs {n} heavy atoms'

    beads = {}
    for i, g in enumerate(groups):
        beads.setdefault(g, []).append(i)

    bead_detail = []
    for g in sorted(beads):
        idx = beads[g]
        elems = ''.join(sorted({mol.GetAtomWithIdx(i).GetSymbol() for i in idx}))
        in_ring = sum(1 for i in idx if mol.GetAtomWithIdx(i).IsInRing())
        bead_detail.append({'bead': g, 'atoms': idx, 'size': len(idx),
                            'elems': elems, 'ring_atoms': in_ring})

    vocab = read_vocab()
    vocab_hits = {}
    departures = []
    for gname, smarts in vocab:
        ms = matches(mol, smarts)
        if not ms:
            continue
        kept, split = 0, 0
        for m in ms:
            nbeads = len({groups[i] for i in m})
            if nbeads == 1:
                kept += 1
            else:
                split += 1
                departures.append({'group': gname, 'atoms': sorted(m),
                                   'beads': sorted({groups[i] for i in m})})
        vocab_hits[gname] = {'matches': len(ms), 'kept': kept, 'split': split}

    return {
        'name': name, 'gamma': gamma, 'n_atoms': n, 'n_groups': len(beads),
        'beads': bead_detail, 'vocab_hits': vocab_hits,
        'departures': departures,
        'n_departure': len(departures),
        'n_matched': sum(v['matches'] for v in vocab_hits.values()),
    }


def load_groups(name):
    path = os.path.join(W4, f'{name}_groups.json')
    with open(path) as f:
        d = json.load(f)
    return d['gamma'], d['groups']


def load_folate_groups(gamma_pick='1.0'):
    with open(os.path.join(W4, 'Folate_gamma_sweep.csv')) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r['gamma'] == gamma_pick:
            return float(gamma_pick), [int(x) for x in r['groups(逐原子标签,按RDKit原子序)'].split()]
    raise KeyError(gamma_pick)


def main():
    mols = {}
    with open(os.path.join(BENCH, 'molecule_set_SMILES.csv')) as f:
        for r in csv.DictReader(f):
            if r['SMILES'].startswith('N/A'):
                continue
            mols[r['分子名']] = r['SMILES']

    results = []
    for name in ('BPDC', 'alpha-CD'):
        gamma, groups = load_groups(name)
        res = analyze(name, mols[name], gamma, groups)
        results.append(res)
    gamma, groups = load_folate_groups()
    results.append(analyze('Folate', mols['Folate'], gamma, groups))

    out_csv = os.path.join(BENCH, 'MolCluster_groups_summary.csv')
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['分子名', 'gamma', '重原子数', '珠子数', '珠子大小分布',
                    '预定义基团命中数', '被拆分基团数', '预定义基团命中明细'])
        for r in results:
            sizes = '-'.join(str(b['size']) for b in r['beads'])
            hits = '; '.join(f"{k}:{v['matches']}(拆{v['split']})"
                             for k, v in r['vocab_hits'].items()) or '无'
            w.writerow([r['name'], r['gamma'], r['n_atoms'], r['n_groups'],
                        sizes, r['n_matched'], r['n_departure'], hits])

    for r in results:
        with open(os.path.join(W4, f"{r['name']}_group_detail.json"), 'w') as f:
            json.dump(r, f, ensure_ascii=False, indent=1)
        print(json.dumps({'name': r['name'], 'gamma': r['gamma'],
                          'n_groups': r['n_groups'], 'n_matched': r['n_matched'],
                          'n_departure': r['n_departure'],
                          'departures': r['departures']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
