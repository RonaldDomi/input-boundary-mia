"""Scores of each target alone (no context in front), for the no-context baselines of the next plan
(docs/next-plan.html, tabs "Extra scores" and "Noisy neighbours"; decided 2026-11-17).

Targets: exactly NH2's (measure_nohist.select_datapoints with the same n_targets and seed): the first 64 values of a
datapoint, binned with their own scale (S5), scored from the first value with teacher forcing. The encoder reads
only the end token, as NH2's "none" row, so the clean log-probs equal NH2's no-context log-probs.

Per target, two things are stored:
  clean       per value: the token id (bin) of the true value, its log-prob, and the mean and spread of the log-prob over the model's whole
              predicted distribution at that position (mu = sum_z p(z) log p(z), sigma = sqrt(sum_z p(z) (log p(z)
              - mu)^2): what Min-K%++ needs). Loss, Min-K% and the zlib ratio are computed from these afterwards.
  neighbours  noisy neighbours, option B (Galli et al. 2024, arXiv 2406.16565): the decoder reads the target's
              values as embeddings; Gaussian noise rho ~ N(0, s^2 I) is added to every decoder input embedding
              (the start token and the 63 values read), the scored values stay the true ones. The encoder (end
              token only, no information about the target) gets no noise. n_neighbours random directions per
              target, shared by all noise strengths: s = alpha * rms, with rms = root mean square of the entries of
              the value-token embeddings of the model (so alpha means the same for every model size). The noise of
              a target is drawn from its own generator (dataset, seed, target), so it does not depend on batching.

    CONFIG=jobs/alone_small.json uv run python src/measure_alone.py

Output, in the config's "out" folder: config.json, <model>/seed<s>/targets/<dataset>.parquet (as NH2),
<model>/seed<s>/neighbours/<dataset>.parquet (one row per target, alpha, neighbour: per-value log-probs),
<model>/seed<s>/logprobs/<dataset>.parquet (one row per target: clean log-probs, mu, sigma; written last, so its
presence means the dataset is done), run-<time>.json. Resumable.
"""

import time
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch

import measure_nohist as M
from codec_ts import bin_values, load_model, own_scale
from measure_ts import check_same_settings, write_parquet
from run_record import RunRecord
from ts_data import download


def value_rms(model, tok):
    """Root mean square of the entries of the value-token embeddings (special tokens left out)."""
    E = model.get_input_embeddings().weight.detach().float()
    return float(E[tok.config.n_special_tokens:].pow(2).mean().sqrt())


def target_labels(tok, tg):
    """(n, 64) token ids of the targets, each binned with its own scale (S5)."""
    return np.stack([bin_values(tok, t, own_scale(t))[0] for t in tg.future]).astype(np.int64)


def noise_seed(name, seed, i):
    return int(np.random.SeedSequence([zlib.crc32(name.encode()), seed, i]).generate_state(1)[0])


@torch.no_grad()
def score_dataset(model, tok, name, seed, labels, alphas, n_nb, rms, per_batch):
    """Clean log-probs, mu, sigma ((n, 64) each) and neighbour log-probs ((n, len(alphas), n_nb, 64))."""
    dev = model.device
    n, T = labels.shape
    A = torch.tensor(alphas, dtype=torch.float32, device=dev) * rms
    emb_layer = model.get_input_embeddings()
    clean, mu, sigma = (np.empty((n, T), np.float32) for _ in range(3))
    nb = np.empty((n, len(alphas), n_nb, T), np.float32)
    for b in range(0, n, per_batch):
        idx = range(b, min(b + per_batch, n))
        lab = torch.from_numpy(labels[b: b + len(idx)]).to(dev)                       # (B, T)
        emb = emb_layer(model._shift_right(lab))                                       # (B, T, d)
        eps = torch.stack([torch.randn((n_nb, T, emb.shape[-1]), device=dev,
                                       generator=torch.Generator(dev).manual_seed(noise_seed(name, seed, i)))
                           for i in idx])                                              # (B, K, T, d)
        x = emb[:, None, None] + A[None, :, None, None, None] * eps[:, None]          # (B, A, K, T, d)
        x = torch.cat([emb, x.reshape(-1, T, emb.shape[-1])])                          # clean rows first
        B = len(idx)
        enc = torch.full((len(x), 1), tok.config.eos_token_id, device=dev)
        logp = torch.log_softmax(model(input_ids=enc, attention_mask=torch.ones_like(enc),
                                       decoder_inputs_embeds=x, use_cache=False).logits.float(), dim=-1)
        lab_all = torch.cat([lab, lab[:, None].expand(B, len(alphas) * n_nb, T).reshape(-1, T)])
        picked = logp.gather(-1, lab_all[..., None])[..., 0]
        clean[b: b + B] = picked[:B].cpu().numpy()
        nb[b: b + B] = picked[B:].reshape(B, len(alphas), n_nb, T).cpu().numpy()
        p = logp[:B].exp()
        m = (p * logp[:B]).sum(-1)
        mu[b: b + B] = m.cpu().numpy()
        sigma[b: b + B] = (p * (logp[:B] - m[..., None]) ** 2).sum(-1).sqrt().cpu().numpy()
    return clean, mu, sigma, nb


def lists(a):
    return pa.array([r.tolist() for r in a], type=pa.list_(pa.float32()))


def main():
    config = M.read_config()
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    alphas, n_nb = config["alphas"], config["n_neighbours"]
    with RunRecord(out, config) as record:
        check_same_settings(out, config)
        torch.backends.cuda.matmul.allow_tf32 = False
        for name in config["datasets"]:
            record.add_data(name, download(name))
        written, skipped, rows, seconds = 0, 0, 0, 0.0
        for model_name in config["models"]:
            tag = Path(model_name).name
            tok, model = load_model(model_name)
            rms = value_rms(model, tok)
            record.add_data(f"model:{tag}", model_name)
            record.note(f"value_embedding_rms:{tag}", rms)
            print(f"{model_name} on {model.device}, value-embedding rms {rms:.4f}", flush=True)
            for seed in config["target_seeds"]:
                base = out / tag / f"seed{seed}"
                for name in config["datasets"]:
                    path = base / "logprobs" / f"{name}.parquet"
                    if path.exists():
                        skipped += 1
                        continue
                    S = M.trained_series(name)
                    tg = M.select_datapoints(S, M.datapoints(S), config["n_targets"], seed)
                    if len(tg) == 0:
                        print(f"  {name}: no targets", flush=True)
                        continue
                    labels = target_labels(tok, tg)
                    t0 = time.time()
                    clean, mu, sigma, nb = score_dataset(model, tok, name, seed, labels, alphas, n_nb, rms,
                                                         config["targets_per_batch"])
                    seconds += time.time() - t0
                    rows += len(tg) * (1 + len(alphas) * n_nb)
                    n, A, K = len(tg), len(alphas), n_nb
                    write_parquet(pa.table({
                        "target": np.repeat(np.arange(n), A * K), "alpha": pa.array(np.tile(np.repeat(alphas, K), n),
                                                                                   type=pa.float32()),
                        "sigma_noise": pa.array(np.tile(np.repeat(alphas, K), n) * rms, type=pa.float32()),
                        "neighbour": np.tile(np.arange(K), n * A), "logprobs": lists(nb.reshape(-1, nb.shape[-1]))}),
                        base / "neighbours" / f"{name}.parquet")
                    write_parquet(pa.table({"target": list(range(n)), "pool_index": tg.pool_index, "start": tg.start,
                                            "datapoint_len": tg.length,
                                            "scale": pa.array([own_scale(t) for t in tg.future], type=pa.float32())}),
                                  base / "targets" / f"{name}.parquet")
                    write_parquet(pa.table({"dataset": [name] * n, "target": list(range(n)), "logprobs": lists(clean),
                                            "mu": lists(mu), "sigma": lists(sigma),
                                            "labels": pa.array(labels.tolist(), type=pa.list_(pa.int16()))}), path)
                    written += 1
                    print(f"  {tag} seed{seed} {name:24s} {n:5d} targets, {rows / max(seconds, 1e-9):,.0f} "
                          f"sequences/s so far", flush=True)
            del model
            if torch.cuda.is_available():
                record.note(f"peak_gpu_memory_gib:{tag}", round(torch.cuda.max_memory_allocated() / 2**30, 1))
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        record.note("files_written", written)
        record.note("files_skipped", skipped)
        record.note("sequences", rows)
        record.note("sequences_per_s", round(rows / seconds, 1) if seconds else None)
    print(f"done: {written} files written, {skipped} already there")


if __name__ == "__main__":
    main()
