import unittest
import networkx as nx
from ecpde import ECPDE, entropy


class TestECPDE(unittest.TestCase):
    def test_frontier(self):
        f = ECPDE(nx.Graph([(0,1),(0,2)]))
        f.node_H = {0:0, 1:0.35, 2:0.15}
        f._initialize(0.1*4/3)
        self.assertEqual(f.communities, {0:{0,1,2}})

    def test_internal(self):
        g = nx.Graph([(0,1),(0,2),(3,1),(3,2),(0,4),(0,5),(1,4),(4,5)])
        f = ECPDE(g)
        f.communities = {0:{0,1,2,3}, 1:{4,5}}
        f.community_of = {v:int(v>=4) for v in g}
        f.calculate_importance()
        self.assertAlmostEqual(f.node_H[3], entropy([3,2]))
        self.assertEqual(f.structural_prominence[0], 2)
        self.assertAlmostEqual(f.bridging_capacity[0], 1/1.584962500721156)
        self.assertEqual(f.select_seeds(1), [0])
        self.assertEqual(f.remaining_scores[3], 0)
        for v in (1,4,5):
            self.assertEqual(f.remaining_scores[v], f.importance[v])

    def test_zero(self):
        for n in range(4):
            self.assertEqual(ECPDE(nx.empty_graph(n)).run(n), list(range(n)))

    def test_partition(self):
        for i in range(10):
            g = nx.gnp_random_graph(35, .12, seed=i)
            f = ECPDE(g)
            self.assertEqual(len(set(f.run(20,.1))), 20)
            groups = list(f.communities.values())
            self.assertTrue(nx.community.is_partition(g, groups))
            q = nx.community.modularity(g, groups)
            for j, a in enumerate(groups):
                for b in groups[:j]:
                    merged = [s for s in groups if s != a and s != b] + [a|b]
                    self.assertLessEqual(nx.community.modularity(g, merged), q+1e-12)
