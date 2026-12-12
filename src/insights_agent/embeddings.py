"""Embedding and reranking models, run in-process with onnxruntime.

The same code (and so exactly the same vectors) is used when the index is built and
when a question is asked, on a laptop or on a small free server: no model server needed.

- Embeddings: nomic-embed-text v1.5 (int8 ONNX, 768 dims, task prefixes).
- Reranker: ms-marco MiniLM-L6 cross-encoder (int8 ONNX).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

log = logging.getLogger(__name__)


def _cpu_budget() -> float:
    """CPUs this process may really use (a container quota can be a fraction of one core)."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            return int(quota) / int(period)
    except (OSError, ValueError):
        pass
    return float(os.cpu_count() or 2)


def _session(model_path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    threads = int(os.environ.get("ORT_THREADS", "0")) or max(1, min(8, int(_cpu_budget())))
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = threads > 1  # keep memory low on small servers
    opts.log_severity_level = 3
    return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


def _download(repo: str, filename: str, cache_dir: Path) -> str:
    return hf_hub_download(repo_id=repo, filename=filename, cache_dir=str(cache_dir))


class Embedder:
    DOC_PREFIX = "search_document: "
    QUERY_PREFIX = "search_query: "

    def __init__(self, repo: str, onnx_file: str, cache_dir: Path, max_len: int = 512):
        self.name = f"{repo}/{onnx_file}"
        self.tok = Tokenizer.from_file(_download(repo, "tokenizer.json", cache_dir))
        self.tok.enable_truncation(max_length=max_len)
        self.tok.enable_padding()
        self.sess = _session(_download(repo, onnx_file, cache_dir))
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def _run(self, texts: list[str]) -> np.ndarray:
        enc = self.tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self.sess.run(None, feed)[0]  # (batch, seq, dim)
        m = mask[..., None].astype(np.float32)
        pooled = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)

    def embed_documents(self, texts: list[str], batch: int = 16) -> np.ndarray:
        out = []
        # sort by length so padding is small, then restore order
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for s in range(0, len(order), batch):
            idx = order[s : s + batch]
            out.append((idx, self._run([self.DOC_PREFIX + texts[i] for i in idx])))
        vecs = np.zeros((len(texts), out[0][1].shape[1]), dtype=np.float32) if out else np.zeros((0, 768), np.float32)
        for idx, v in out:
            vecs[idx] = v
        return vecs

    def embed_query(self, text: str) -> np.ndarray:
        return self._run([self.QUERY_PREFIX + text])[0]


class Reranker:
    def __init__(self, repo: str, onnx_file: str, cache_dir: Path, max_len: int = 512):
        self.name = f"{repo}/{onnx_file}"
        self.tok = Tokenizer.from_file(_download(repo, "tokenizer.json", cache_dir))
        self.tok.enable_truncation(max_length=max_len)
        self.tok.enable_padding()
        self.sess = _session(_download(repo, onnx_file, cache_dir))
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def score(self, query: str, docs: list[str], batch: int = 16) -> np.ndarray:
        scores = []
        for s in range(0, len(docs), batch):
            enc = self.tok.encode_batch([(query, d) for d in docs[s : s + batch]])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            scores.append(self.sess.run(None, feed)[0][:, 0])
        return np.concatenate(scores) if scores else np.zeros(0, dtype=np.float32)
