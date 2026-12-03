"""Offline checks for the paper-described NaviRAG protocol."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from navirag.NaviRAG import PolicyNetwork, RLAgent
from scripts import main as evaluate
from scripts import train
from scripts.train import load_splits, train_rl_agent_epoch
from test_retrieval_efficiency import make_rag


class PaperProtocolTests(unittest.TestCase):
    def test_two_layer_policy_and_empty_history(self):
        policy = PolicyNetwork(4, 3)
        self.assertEqual(policy.history_rnn.num_layers, 2)
        for steps in (0, 2):
            scores = policy(torch.ones(1, 4), torch.ones(1, 4),
                            torch.zeros(1, steps, 4), torch.eye(4))
            self.assertEqual(scores.probs.shape, (4,))
            torch.testing.assert_close(scores.probs.sum(), torch.ones(()))

    def test_adamw_updates_after_eight_trajectories_and_flushes_remainder(self):
        policy = PolicyNetwork(4, 3)
        agent = RLAgent(policy, 1e-2, .99)
        self.assertIsInstance(agent.optimizer, torch.optim.AdamW)
        agent.optimizer.step = Mock(wraps=agent.optimizer.step)
        param = policy.action_scorer[-1].bias
        original = param.detach().clone()
        for n in range(1, 9):
            agent.saved_log_probs = [param.sum()]
            agent.rewards = [1.]
            agent.update_policy()
            self.assertEqual(agent.optimizer.step.call_count, int(n == 8))
        self.assertFalse(torch.equal(param.detach(), original))
        agent.saved_log_probs = [param.sum()]
        agent.rewards = [1.]
        agent.update_policy()
        agent.flush_policy_updates()
        self.assertEqual(agent.optimizer.step.call_count, 2)
        self.assertFalse(agent._pending_losses)

    def test_paper_only_adds_soft_reward_at_horizon(self):
        rag = make_rag()
        rag.graph.delete_edges(list(range(rag.graph.ecount())))
        rag.graph.add_edge(0, 1)
        seed = rag.entity_node_keys[0]
        gold = rag.get_embedding_for_node(seed).view(1, -1)
        for max_steps, expected in [(1, .98), (2, -.02)]:
            with self.subTest(max_steps=max_steps):
                agent = RLAgent(rag.rl_policy_network, 1e-4, .99)
                agent.device = torch.device("cpu")
                agent.run_episode(rag, seed, "question", [], gold, max_steps, 1., -.02)
                self.assertEqual(len(agent.rewards), 1)
                self.assertAlmostEqual(agent.rewards[0], expected, places=6)

    def test_fact_matching_uses_raw_cosine(self):
        rag = make_rag()
        rag.fact_embeddings = np.eye(2)
        rag.query_to_embedding["triple"] = {
            "question": np.array([[1., 0.]]),
            "facts": np.array([[-.6, .8]]),
        }
        rag.extract_query_triplets = lambda query: "facts"
        rag.w_query = .5
        match = type(rag).get_fact_scores
        np.testing.assert_allclose(match(rag, "question"), [.2, .4])
        rag.fact_embeddings = rag.fact_embeddings[:1]
        np.testing.assert_allclose(match(rag, "question"), [.2])

    def test_paper_fallback_skips_hybrid_reranking(self):
        for case in ("no valid seed", "no reachable passages"):
            with self.subTest(case=case):
                rag = make_rag()
                rag.optimize_retrieval = True
                if case == "no valid seed":
                    rag.entity_node_keys = []
                else:
                    rag.graph.delete_edges(list(range(rag.graph.ecount())))
                    rag.graph.add_edge(0, 1)
                rag._get_ppr_inputs_and_scores = Mock(side_effect=AssertionError("No reranking"))
                result = rag.retrieve(["question"], num_to_retrieve=2)[0]
                self.assertEqual(result.docs, ["chunk-three", "chunk-one"])
                np.testing.assert_array_equal(result.doc_scores, [.8, .6])

    def test_paper_epoch_then_retrieval(self):
        rag = make_rag()
        rag.optimize_retrieval = True
        rag.rl_agent = RLAgent(rag.rl_policy_network, 1e-4, .99)
        rag.rl_agent.device = torch.device("cpu")
        rag.rl_agent.optimizer.step = Mock(wraps=rag.rl_agent.optimizer.step)
        rag.rl_reward_step, rag.rl_reward_gold = -.02, 1.
        gold = rag.passage_node_keys[0]
        example = {"query": "question", "gold_docs": [gold]}
        train_rl_agent_epoch(rag, [example] * 9, 1, {gold: rag.get_embedding_for_node(gold)})
        self.assertEqual(rag.rl_agent.optimizer.step.call_count, 2)
        rag.rl_policy_network.eval()
        solution = rag.retrieve(["question"], num_to_retrieve=3)[0]
        self.assertEqual(set(solution.docs), set(rag.passage_node_keys))
        self.assertTrue(np.isfinite(solution.doc_scores).all())

    def test_split_checks_nonempty_and_disjoint(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            rows = [{"question": "train question"}]
            test = [{"question": "test question"}]
            (root / "val.json").write_text(json.dumps([{"question": "validation"}]))
            (root / "test.json").write_text(json.dumps(test))
            with self.assertRaisesRegex(ValueError, "Missing dataset splits"):
                load_splits(work)
            (root / "train.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "nonempty"):
                load_splits(work)
            (root / "train.json").write_text(json.dumps(rows))
            self.assertEqual(load_splits(work)[0], rows)
            test[0]["question"] = " TRAIN QUESTION  "
            (root / "test.json").write_text(json.dumps(test))
            with self.assertRaisesRegex(ValueError, "overlapping questions"):
                load_splits(work)

    def test_readme_sample_cli_train_then_evaluate(self):
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(Path(__file__).resolve().parents[1])
        with tempfile.TemporaryDirectory() as work:
            checkpoint = Path(work) / "best_policy_paper.pth"
            rag = Mock(rl_policy_network=PolicyNetwork(4, 3), policy_network_path=checkpoint)
            rag.retrieve.return_value = ([], {"Recall@10": 1.0})
            options = ["--dataset", "sample", "--save_dir", work]
            with patch.object(train, "NaviRAG", return_value=rag) as make_train_rag, \
                    patch.object(train, "train_rl_agent_epoch"), \
                    patch.object(train, "precompute_gold_embeddings", return_value={}), \
                    patch.object(sys, "argv", ["train.py", *options, "--epochs", "1"]):
                train.main()
            policy = torch.load(checkpoint, weights_only=True)
            self.assertIn("history_rnn.weight_ih_l1", policy)
            with patch.object(evaluate, "NaviRAG", return_value=rag) as make_eval_rag, \
                    patch.object(sys, "argv", ["main.py", *options]):
                evaluate.main()
            self.assertEqual(make_train_rag.call_args.kwargs["global_config"].save_dir,
                             make_eval_rag.call_args.kwargs["global_config"].save_dir)
            self.assertEqual(rag.index.call_args_list[0], rag.index.call_args_list[1])
            self.assertEqual(rag.rag_qa.call_args.kwargs["gold_answers"], [{"Cedar Bay"}])
