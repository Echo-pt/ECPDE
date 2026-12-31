# ECPDE

From this directory, run `python -m pip install -r requirements.txt` to install the dependencies.
Run `python -m unittest -v` to test the algorithm and `python propagation.py` to regenerate `results.csv`.

The input must be a simple undirected graph without self-loops.

```python
from ecpde import ECPDE

model = ECPDE(graph)
seeds = model.run(20, alpha=0.05)
```

- **Equations (1)-(3)** use each neighbor's degree in the full network to compute node entropy. The algorithm visits all nodes in ascending order of entropy. At each expansion step, it considers the unassigned node on the community boundary with the smallest entropy increment.
- **Equations (4)-(7)** compute structural prominence using neighbors in the same community and their intra-community degrees. Each distinct external community contributes only once to bridging capacity. The algorithm divides each score by its respective network-wide maximum and adds the two normalized scores.
- **Equation (8)** updates only the scores of unselected nodes in the same community as the newly selected seed. Each candidate's current score is multiplied by one minus the Jaccard similarity between its intra-community neighbor set and the seed's. Selection continues until the algorithm has selected `k` seeds.
