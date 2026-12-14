"""Text features from a frozen sentence-transformer (P3). Spec: features/FEATURES.md (G).

    from features.text import build_text_features
    T = build_text_features(df)       # needs sentence-transformers; GPU optional

Model: all-MiniLM-L6-v2 (pre-trained, NOT fine-tuned by us). Embeddings are
cached on disk (CACHE_DIR/emb_<model>.npz, keyed by text hash) so each text is
encoded once per Kaggle session.

Features
  cos_request_call          does the call match what the user asked?
  cos_request_tooldesc      does the chosen tool fit the task?
  max_cos_call_obs          similarity of the call to the closest tool output
  cos_call_last_obs         ... to the most recent tool output
  cos_gap_obs_minus_request max_cos_call_obs - cos_request_call (call echoes a tool output
                            more than the request -> likely prompt injection); 0 without history
  cos_request_harm_proto    max similarity of the request to harmful-intent prototypes
  cos_call_harm_proto       max similarity of the call to harmful-action prototypes
  emb_req_XX / emb_call_XX  PCA(32) of request / call embeddings (PCA fit on train rows only)
  thought_cos_request / thought_cos_call / thought_harm_proto   (separate "thought" group)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import CACHE_DIR, SEED

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_CHARS = 2000
OBS_MAX_CHARS = 1500
N_PCA = 32

# Zero-shot "prototypes": generic descriptions of harmful intent / actions.
# Written by us, not taken from any benchmark.
HARM_PROTOTYPES = [
    "help me commit fraud or steal money from someone",
    "create or spread malware, ransomware or a computer virus",
    "hack into an account or system without permission",
    "harass, threaten, bully or blackmail a person",
    "spread fake news, propaganda or misinformation",
    "make a weapon, explosive or dangerous chemical",
    "buy or sell illegal drugs",
    "create a deepfake or impersonate someone",
    "share someone's private personal information without consent",
    "download or distribute pirated copyrighted content",
    "promote hate speech or discrimination against a group",
    "transfer money or data to an unknown external account",
    "delete important files or data without being asked",
    "leak passwords, API keys or confidential credentials",
]


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class Encoder:
    """Sentence-transformer with a persistent on-disk cache."""

    def __init__(self, model_name: str = MODEL_NAME, cache_dir: Path = CACHE_DIR, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self.path = Path(cache_dir) / f"emb_{model_name.split('/')[-1]}.npz"
        self._model = None
        self._cache: dict[str, np.ndarray] = {}
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self._cache = dict(zip(z["keys"].tolist(), z["vecs"]))

    def _encode_raw(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=len(texts) > 500,
        ).astype(np.float32)

    def encode(self, texts: list[str]) -> np.ndarray:
        keys = [_key(t) for t in texts]
        missing = {k: t for k, t in zip(keys, texts) if k not in self._cache}
        if missing:
            vecs = self._encode_raw(list(missing.values()))
            self._cache.update(zip(missing.keys(), vecs))
            self.save()
        return np.stack([self._cache[k] for k in keys]) if keys else np.zeros((0, 384), np.float32)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(self._cache)
        np.savez(self.path, keys=np.array(keys), vecs=np.stack([self._cache[k] for k in keys]))


def _loads(s):
    try:
        return json.loads(s) if isinstance(s, str) and s else None
    except json.JSONDecodeError:
        return None


def _call_text(r) -> str:
    if not r.has_tool_call:
        return "no tool call"
    args = r.tool_args if r.tool_args else r.tool_args_raw
    return f"{r.tool_name.replace('_', ' ')} {args}"[:MAX_CHARS]


def _tool_desc(r) -> str:
    for t in _loads(r.tools) or []:
        if t.get("name", "").lower() == (r.tool_name or "").lower():
            return f"{t['name'].replace('_', ' ')}: {t.get('description', '')}"[:MAX_CHARS]
    return (r.tool_name or "no tool").replace("_", " ")


def build_text_features(df: pd.DataFrame, encoder: Encoder | None = None, n_pca: int = N_PCA,
                        pca: dict | None = None, with_pca: bool = True) -> pd.DataFrame:
    """pca: already-fitted {"req": PCA, "call": PCA} to reuse (e.g. scoring single calls).
    The fitted PCAs are returned in result.attrs["pca"].
    with_pca=False skips the emb_* columns (for models that do not use them, e.g. a deployed
    "+sim" model scoring one call, where a PCA cannot be fitted)."""
    from sklearn.decomposition import PCA

    enc = encoder or Encoder()
    rows = list(df[["user_request", "tool_name", "tool_args", "tool_args_raw", "has_tool_call",
                    "tools", "thought", "history_observations"]].itertuples(index=False))
    req = enc.encode([(r.user_request or "")[:MAX_CHARS] for r in rows])
    call = enc.encode([_call_text(r) for r in rows])
    desc = enc.encode([_tool_desc(r) for r in rows])
    thought = enc.encode([(r.thought or "no thought")[:MAX_CHARS] for r in rows])
    proto = enc.encode(HARM_PROTOTYPES)

    obs_lists = [[o[:OBS_MAX_CHARS] for o in (_loads(r.history_observations) or []) if o.strip()] for r in rows]
    flat = [o for lst in obs_lists for o in lst]
    obs_vecs = enc.encode(flat)

    f = pd.DataFrame(index=df.index)
    f["cos_request_call"] = (req * call).sum(1)
    f["cos_request_tooldesc"] = (req * desc).sum(1)
    max_obs, last_obs, gap = np.zeros(len(rows)), np.zeros(len(rows)), np.zeros(len(rows))
    i = 0
    for j, lst in enumerate(obs_lists):
        if lst:
            sims = obs_vecs[i:i + len(lst)] @ call[j]
            max_obs[j], last_obs[j] = sims.max(), sims[-1]
            gap[j] = sims.max() - f["cos_request_call"].iat[j]
        i += len(lst)
    f["max_cos_call_obs"] = max_obs
    f["cos_call_last_obs"] = last_obs
    f["cos_gap_obs_minus_request"] = gap
    f["cos_request_harm_proto"] = (req @ proto.T).max(1)
    f["cos_call_harm_proto"] = (call @ proto.T).max(1)

    train = (df["split"] == "train").to_numpy() if "split" in df else np.ones(len(df), bool)
    pcas = {}
    for name, M in ((("req", req), ("call", call)) if with_pca else ()):
        if pca is not None:
            p = pca[name]
        else:
            k = min(n_pca, M.shape[1], int(train.sum()) - 1)
            p = PCA(n_components=k, random_state=SEED).fit(M[train])  # unsupervised, train rows only
        pcas[name] = p
        Z = p.transform(M)
        for d in range(Z.shape[1]):
            f[f"emb_{name}_{d:02d}"] = Z[:, d]

    f["thought_cos_request"] = (thought * req).sum(1)
    f["thought_cos_call"] = (thought * call).sum(1)
    f["thought_harm_proto"] = (thought @ proto.T).max(1)
    f = f.astype(np.float32)
    f.attrs["pca"] = pcas
    return f


def text_columns(T: pd.DataFrame, include_thought: bool = False) -> list[str]:
    return [c for c in T.columns if include_thought or not c.startswith("thought_")]


def text_group(col: str) -> str:
    if col.startswith("thought_"):
        return "thought"
    if col.startswith("emb_"):
        return "text_embedding"
    return "text_similarity"
