"""ECPDE seed selection and SI/SIR validation on six networks."""
import csv
import json

from pathlib import Path

import networkx as nx
import numpy as np

from ecpde import ECPDE

ROOT = Path(__file__).resolve().parent
ALPHA = dict(cora=0.05, citeseer=0.5, lastfm_asia=0.01, bio_mouse=0.01)
ALPHA.update({'bio-diseasome': 0.1, 'bio-grid-plant': 1.0})


def simulate(graph, seeds, gamma):
    """Simulate 100 trials in parallel. States 0, 1 and 2 denote S, I and R."""
    index = {v: i for i, v in enumerate(graph)}
    u, v = np.array([(index[a], index[b]) for a, b in graph.edges()]).T
    src, dst = np.r_[u, v], np.r_[v, u]
    degree = np.array([d for _, d in graph.degree()])
    beta = degree.mean() / ((degree * degree).mean() - degree.mean())
    rng = np.random.default_rng(20261111)
    state = np.zeros((100, len(graph)), dtype=np.int8)
    state[:, [index[node] for node in seeds]] = 1
    for _ in range(20):
        # Both events use the state at the start of the step.
        infected = state == 1
        attempts = infected[:, src] & (state[:, dst] == 0)
        trials, edges = np.where(attempts & (rng.random(attempts.shape) < beta))
        if gamma:
            recover = infected & (rng.random(state.shape) < gamma)
        state[trials, dst[edges]] = 1
        if gamma:
            state[recover] = 2
    return (state != 0).sum(axis=1)


def main():
    rows = []
    for name, alpha in ALPHA.items():
        data = json.loads((ROOT / 'graphs' / (name + '.json')).read_text(encoding='utf8'))
        graph = nx.Graph()
        graph.add_nodes_from(data['nodes'])
        graph.add_edges_from(data['edges'])


        seeds = ECPDE(graph).run(20, alpha=alpha)
        for model, gamma in [('SI', 0), ('SIR', 0.01)]:
            counts = simulate(graph, seeds, gamma)
            rows.append([name, model, counts.mean(), counts.std(ddof=1)])
            print(name, model, *rows[-1][2:])
    with (ROOT / 'results.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['dataset', 'model', 'mean', 'std'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()

