"""Check that the fast retrieval path preserves NaviRAG rankings and scores."""

import unittest
from types import SimpleNamespace

import igraph
import numpy as np
import torch
from torch.distributions import Categorical

from navirag.NaviRAG import NaviRAG, PolicyNetwork
from navirag.utils.config_utils import BaseConfig
from navirag.utils.misc_utils import compute_mdhash_id


def make_rag(device="cpu"):
    rag = NaviRAG.__new__(NaviRAG)
    entities = [compute_mdhash_id(name, prefix="entity-") for name in ("alpha", "beta")]
    passages = ["chunk-one", "chunk-two", "chunk-three"]
    names = entities + passages
    rag.graph = igraph.Graph(n=5, edges=[(0, 1), (0, 2), (1, 3), (2, 4), (3, 4)])
    rag.graph.vs["name"] = names
    rag.graph.es["weight"] = 1.0
    rag.node_name_to_vertex_idx = dict(zip(names, range(len(names))))
    rag.entity_node_keys = entities
    rag.passage_node_keys = passages
    rag.entity_key_to_idx = dict(zip(entities, range(len(entities))))
    rag.passage_key_to_idx = dict(zip(passages, range(len(passages))))
    rag.device = torch.device(device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        rag.entity_embeddings_tensor = torch.randn(2, 4).to(device)
        rag.passage_embeddings_tensor = torch.randn(3, 4).to(device)
        rag.rl_policy_network = PolicyNetwork(4, 3).eval().to(device)
    rag._search_graph_signature = None
    rag._search_neighbor_cache = {}
    rag.query_to_embedding = {
        "passage": {"question": np.array([.1, .2, .3, .4], dtype=np.float32)},
    }
    rag.beam_width = 4
    rag.rl_max_episode_steps = 3
    rag.w_policy, rag.w_sim, rag.w_ppr = .2, .6, .2
    rag.rl_agent = object()
    rag.ready_to_retrieve = True
    rag.global_config = BaseConfig()
    rag.precompute_embeddings = lambda queries: None
    rag.get_fact_scores = lambda query: np.array([.8])
    rag.fact_node_keys = ["fact-one"]
    rag.fact_embedding_store = SimpleNamespace(
        get_rows=lambda keys: {keys[0]: {"content": "('alpha', 'rel', 'beta')"}},
    )
    rag.ent_node_to_chunk_ids = {}
    rag.dense_passage_retrieval = lambda query: (np.array([2, 0, 1]), np.array([.8, .6, .3]))
    rag.chunk_embedding_store = SimpleNamespace(get_row=lambda key: {"content": key})
    return rag


class RetrievalEfficiencyTests(unittest.TestCase):
    def assert_equivalent(self, device):
        rag = make_rag(device)
        distribution = Categorical(torch.tensor([0., .2, .3, .5], device=device))
        facts = [("alpha", "rel", "beta")]

        rag.optimize_retrieval = False
        old_scores = rag._policy_log_scores(distribution, 4)
        old_paths, _ = rag.run_rl_graph_search_rerank("question", facts)
        old_ranked = rag.retrieve(["question"], num_to_retrieve=3)[0]

        rag.optimize_retrieval = True
        self.assertEqual(old_scores, rag._policy_log_scores(distribution, 4))
        new_paths, _ = rag.run_rl_graph_search_rerank("question", facts)
        new_ranked = rag.retrieve(["question"], num_to_retrieve=3)[0]

        self.assertEqual(len(old_paths), 3)
        self.assertTrue(all(info["path"] for info in old_paths.values()))
        self.assertEqual(list(old_paths.items()), list(new_paths.items()))
        self.assertEqual(old_ranked.docs, new_ranked.docs)
        np.testing.assert_array_equal(old_ranked.doc_scores, new_ranked.doc_scores)

    def test_cpu_search_paths_and_ranking_are_exact(self):
        self.assert_equivalent("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_search_paths_and_ranking_are_exact(self):
        self.assert_equivalent("cuda")

    def test_neighbor_cache_preserves_order_and_detects_new_edges(self):
        rag = make_rag()
        node = rag.entity_node_keys[0]
        rag.optimize_retrieval = False
        before = rag._search_neighbors(node)
        rag.optimize_retrieval = True
        cached = rag._search_neighbors(node)
        self.assertEqual(before, cached)
        self.assertIs(cached, rag._search_neighbors(node))
        rag.graph.add_edge(0, 4)
        self.assertIn("chunk-three", rag._search_neighbors(node))

    def test_equal_scores_keep_candidate_order(self):
        rag = make_rag()
        rag.optimize_retrieval = True
        rag.passage_embeddings_tensor.fill_(1.)
        rag.w_policy = rag.w_ppr = 0.
        candidate_order = list(reversed(rag.passage_node_keys))
        rag.run_rl_graph_search_rerank = lambda query, facts: (
            dict.fromkeys(candidate_order, {"score": 0.}),
            rag.query_to_embedding["passage"][query],
        )
        result = rag.retrieve(["question"], num_to_retrieve=3)[0]
        self.assertEqual(result.docs, candidate_order)
        np.testing.assert_array_equal(result.doc_scores, np.repeat(result.doc_scores[0], 3))

    def test_empty_facts_fall_back_to_dense_retrieval(self):
        rag = make_rag()
        rag.fact_node_keys = []
        rag.get_fact_scores = lambda query: np.array([])
        for optimized in (False, True):
            with self.subTest(optimized=optimized):
                rag.optimize_retrieval = optimized
                result = rag.retrieve(["question"], num_to_retrieve=2)[0]
                self.assertEqual(result.docs, ["chunk-three", "chunk-one"])
                np.testing.assert_array_equal(result.doc_scores, [.8, .6])
