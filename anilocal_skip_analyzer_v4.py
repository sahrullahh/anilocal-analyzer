"""
Anilocal Skip Analyzer v4 — Multi Seed Edition
================================================
Built on v3.5. Changes:

- schemaVersion 4, output files use .v4. prefix
- Multi-seed: --intro-seed / --outro-seed (repeatable), old --seed-episode compat
- Intro-only / outro-only mode (no unnecessary sampling)
- Per-seed per-episode debug breakdown: Seed #N sim=X → Selected / Rejected
- matchedSeed: {episode, type} in JSON export
- Candidate preservation: short-run high-sim saved with candidate=true
- Outro search window: --outro-search-window (default 70%)
- Outro position filter: hard reject < OUTRO_MIN_POSITION_PCT (60%)
- Similarity-based confidence (not hamming-bucket)
- Auto-accept: avgSim >= AUTO_ACCEPT_SIMILARITY → reviewRequired=False
- Scan Modes + Loaded Seeds displayed in report header
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VERSION = 4
APP_NAME = "Anilocal Skip Analyzer"
APP_VERSION_STR = "v4"

VIDEO_EXTS = [".mp4", ".mkv", ".avi", ".mov", ".webm"]

STEP_SECONDS = 2
HASH_SIZE = 16
MAX_SEGMENT_SECONDS = 115
HASH_DISTANCE_THRESHOLDS = [38, 46, 54]
CLUSTER_TOLERANCE_SECONDS = 28

RUN_GAP_TOLERANCE     = 4     # consecutive unmatched steps allowed inside a diagonal run
AUTO_ACCEPT_SIMILARITY = 0.95  # avgSim >= this → auto-accept, reviewRequired=False
CANDIDATE_SIMILARITY   = 0.80  # avgSim >= this but short run → save as candidate

HIGH_CONFIDENCE   = 0.85
MEDIUM_CONFIDENCE = 0.72

DEFAULT_SIMILARITY_THRESHOLD  = 0.85
DEFAULT_OUTRO_SEARCH_WINDOW   = 70   # search from this % of runtime to end
OUTRO_MIN_POSITION_PCT        = 60   # hard reject outro matches before this %

# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def format_time(seconds):
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

def format_timestamp(s): return format_time(s)

def format_interval_text(iv):
    if iv is None: return "-"
    return f"{format_timestamp(iv[0])}-{format_timestamp(iv[1])}"

def print_progress(current, total, start_time, label="Processing"):
    total = max(total, 1)
    current = min(current, total)
    elapsed = time.time() - start_time
    eta = (elapsed / current) * (total - current) if current > 0 else 0
    pct = current / total * 100
    bar = "█" * int(24 * current / total) + "░" * (24 - int(24 * current / total))
    print(f"\r{label}: [{bar}] {pct:5.1f}% ({current}/{total}) ETA {format_time(eta)}",
          end="", flush=True)
    if current == total:
        print()

def safe_slug(v):
    v = re.sub(r"[^a-z0-9._-]+", "_", v.strip().lower())
    return re.sub(r"_+", "_", v).strip("_") or "anilocal_pack"

def parse_timestamp(value):
    value = str(value).strip()
    if not value: raise ValueError("Empty timestamp")
    if ":" not in value: return int(float(value))
    parts = value.split(":")
    if len(parts) == 2: return int(parts[0]) * 60 + int(float(parts[1]))
    if len(parts) == 3: return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(float(parts[2]))
    raise ValueError(f"Invalid timestamp: {value}")

def parse_interval(value):
    if not value: return None
    value = str(value).strip()
    parts = value.rsplit("-", 1)
    if len(parts) != 2: raise ValueError(f"Expected start-end: {value}")
    s, e = parse_timestamp(parts[0]), parse_timestamp(parts[1])
    if e <= s: raise ValueError(f"end must be > start: {value}")
    return [s, e]

def parse_seed_arg(value):
    """'EP:START-END' → (int ep, [start, end])"""
    value = str(value).strip()
    idx = value.index(":")
    return int(value[:idx]), parse_interval(value[idx+1:])

def notify_done(title, message):
    try:
        from plyer import notification
        notification.notify(title=title, message=message, timeout=12)
        return
    except Exception: pass
    try:
        import winsound; winsound.MessageBeep()
    except Exception: pass

# ---------------------------------------------------------------------------
# Video hashing
# ---------------------------------------------------------------------------

def get_duration(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened(): cap.release(); return 0
    fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return frames / fps if fps > 0 and frames > 0 else 0

def frame_hash(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    r = cv2.resize(g, (HASH_SIZE, HASH_SIZE))
    return (r > r.mean()).astype(np.uint8).flatten()

def hamming_distance(a, b): return int(np.count_nonzero(a != b))
def hamming_similarity(a, b): return round(1.0 - hamming_distance(a, b) / (HASH_SIZE * HASH_SIZE), 4)

def sample_video_hashes(path, start, end):
    cap = cv2.VideoCapture(str(path))
    hashes = []
    if not cap.isOpened(): cap.release(); return hashes
    t = max(0.0, float(start))
    end = max(t, float(end))
    while t <= end:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok: hashes.append({"time": t, "hash": frame_hash(frame)})
        t += STEP_SECONDS
    cap.release()
    return hashes

# ---------------------------------------------------------------------------
# Core diagonal matching
# ---------------------------------------------------------------------------

def similarity_to_hamming_threshold(sim):
    return int((1.0 - sim) * HASH_SIZE * HASH_SIZE)

def build_segment(run, a_hashes, b_hashes, min_span=0):
    a0, b0 = run[0]; a1, b1 = run[-1]
    a_start = a_hashes[a0]["time"]; a_end = a_hashes[a1]["time"] + STEP_SECONDS
    b_start = b_hashes[b0]["time"]; b_end = b_hashes[b1]["time"] + STEP_SECONDS
    span = a_end - a_start
    if span < min_span: return None
    duration = min(span, MAX_SEGMENT_SECONDS)
    if duration < span:
        a_end = a_start + MAX_SEGMENT_SECONDS
        b_end = b_start + MAX_SEGMENT_SECONDS
    sims = [hamming_similarity(a_hashes[ai]["hash"], b_hashes[bi]["hash"]) for ai, bi in run]
    return {
        "a": [round(a_start), round(a_end)],
        "b": [round(b_start), round(b_end)],
        "duration": round(duration),
        "spanDuration": round(span),
        "runLength": len(run),
        "avgSimilarity": round(sum(sims) / len(sims), 4) if sims else 0.0,
    }

def choose_better(best, candidate):
    """Prefer longer span, then higher similarity."""
    if candidate is None: return best
    if best is None: return candidate
    cs = candidate.get("spanDuration", candidate["duration"])
    bs = best.get("spanDuration", best["duration"])
    if cs > bs: return candidate
    if cs == bs and candidate.get("avgSimilarity", 0) > best.get("avgSimilarity", 0):
        return candidate
    return best

def _diagonal_match(a_hashes, b_hashes, threshold, min_span, gap_tolerance):
    """
    Returns (best_accepted, best_any).
    best_accepted: longest run meeting min_span.
    best_any: longest run ignoring min_span (for debug/candidates).
    """
    matches = {
        (i, j)
        for i, ha in enumerate(a_hashes)
        for j, hb in enumerate(b_hashes)
        if hamming_distance(ha["hash"], hb["hash"]) <= threshold
    }
    if not matches: return None, None

    diagonals: dict = {}
    for i, j in matches:
        diagonals.setdefault(i - j, []).append((i, j))

    best_accepted = best_any = None
    for points in diagonals.values():
        points.sort()
        run = [points[0]]
        for p in points[1:]:
            prev = run[-1]
            di, dj = p[0] - prev[0], p[1] - prev[1]
            if di == dj and 1 <= di <= gap_tolerance + 1:
                run.append(p)
            else:
                best_accepted = choose_better(best_accepted, build_segment(run, a_hashes, b_hashes, min_span))
                best_any      = choose_better(best_any,      build_segment(run, a_hashes, b_hashes, 0))
                run = [p]
        best_accepted = choose_better(best_accepted, build_segment(run, a_hashes, b_hashes, min_span))
        best_any      = choose_better(best_any,      build_segment(run, a_hashes, b_hashes, 0))
    return best_accepted, best_any

# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------

def similarity_to_confidence(avg_sim):
    if avg_sim >= 0.97: return 0.95
    if avg_sim >= 0.93: return 0.90
    if avg_sim >= 0.88: return 0.82
    if avg_sim >= 0.80: return 0.72
    return 0.60

def confidence_label(c):
    if c >= HIGH_CONFIDENCE:   return "high"
    if c >= MEDIUM_CONFIDENCE: return "medium"
    if c > 0:                  return "low"
    return "none"

# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def cluster_intervals(items):
    clusters = []
    for item in items:
        s, e = item["interval"]
        placed = False
        for cl in clusters:
            if abs(s - cl["s"]) <= CLUSTER_TOLERANCE_SECONDS and \
               abs(e - cl["e"]) <= CLUSTER_TOLERANCE_SECONDS:
                cl["items"].append(item)
                cl["s"] = sum(x["interval"][0] for x in cl["items"]) / len(cl["items"])
                cl["e"] = sum(x["interval"][1] for x in cl["items"]) / len(cl["items"])
                placed = True; break
        if not placed:
            clusters.append({"s": s, "e": e, "items": [item]})
    clusters.sort(key=lambda c: (len(c["items"]), sum(x.get("duration",0) for x in c["items"])),
                  reverse=True)
    return clusters

def build_global_groups(results_by_key):
    items = []
    for r in results_by_key.values():
        if r is None: continue
        items.append({
            "episodeNumber": r["episodeNumber"],
            "interval": r["interval"],
            "duration": r["interval"][1] - r["interval"][0],
            "confidence": r.get("confidence", 0),
        })
    clusters = cluster_intervals(items)
    groups = []
    for idx, cl in enumerate(clusters, 1):
        eps   = sorted(x["episodeNumber"] for x in cl["items"])
        confs = [x.get("confidence", 0) for x in cl["items"]]
        groups.append({
            "group": idx,
            "episodes": eps,
            "start": round(cl["s"]), "end": round(cl["e"]),
            "count": len(eps),
            "confidence": round(sum(confs)/len(confs), 2),
        })
    return groups

# ---------------------------------------------------------------------------
# Per-seed matching (one seed vs one target episode)
# ---------------------------------------------------------------------------

def match_one_seed(seed_hashes, seed_duration, target_hashes, video_duration,
                   thresholds, min_span, gap_tolerance):
    """
    Match one seed against one episode's target_hashes.
    Returns (accepted_seg_or_None, best_any_seg_or_None, threshold_used_or_None).
    """
    best_accepted = best_any = thr_used = None
    for thr in thresholds:
        accepted, any_seg = _diagonal_match(seed_hashes, target_hashes, thr, min_span, gap_tolerance)
        best_any = choose_better(best_any, any_seg)
        if accepted:
            if best_accepted is None or \
               accepted.get("avgSimilarity", 0) > best_accepted.get("avgSimilarity", 0):
                best_accepted = accepted
                thr_used = thr
            break  # thresholds ordered strict→permissive; first hit is best quality
    return best_accepted, best_any, thr_used


# ---------------------------------------------------------------------------
# Result builder
# ---------------------------------------------------------------------------

def make_result(index, video_key, interval, avg_sim, raw_seg,
                seed_ep, seed_interval, seed_duration, thr_used,
                is_candidate=False, pos_pct=None):
    conf   = similarity_to_confidence(avg_sim)
    review = not (avg_sim >= AUTO_ACCEPT_SIMILARITY) and conf < MEDIUM_CONFIDENCE
    r = {
        "episodeNumber":     index,
        "videoKey":          video_key,
        "interval":          list(interval),
        "confidence":        conf,
        "confidenceLabel":   confidence_label(conf),
        "avgSimilarity":     avg_sim,
        "reviewRequired":    review,
        "method":            "seed-reference",
        "candidate":         is_candidate,
        "matchedSeed":       {"episode": seed_ep, "type": "seed"},
        "seedEpisode":       seed_ep,
        "seedInterval":      list(seed_interval),
        "rawMatchedInterval": raw_seg["b"] if raw_seg else None,
        "rawMatchedDuration": raw_seg.get("spanDuration", raw_seg.get("duration", 0)) if raw_seg else 0,
        "seedDurationApplied": True,
        "hammingThreshold":  thr_used,
    }
    if pos_pct is not None:
        r["positionPct"] = pos_pct
    return r

# ---------------------------------------------------------------------------
# Multi-seed analysis engine
# ---------------------------------------------------------------------------

def analyze_region(videos, region_type, seeds, similarity_threshold,
                   min_match_seconds, gap_tolerance,
                   outro_search_window=DEFAULT_OUTRO_SEARCH_WINDOW,
                   debug_mode=False):
    """
    Analyze one region (intro or outro) against all videos using multiple seeds.

    seeds: list of (ep_number, [start, end])
    region_type: "intro" or "outro"

    For each non-seed episode:
      - Evaluate every seed
      - Keep the seed with the highest avgSimilarity accepted match
      - If nothing accepted, keep best candidate (short-run high-sim)
      - If outro: filter matches at wrong position

    Returns:
      {episodes, groups, stats, debugEntries}
    """
    assert seeds

    # Build hamming threshold sets
    base_h = similarity_to_hamming_threshold(similarity_threshold)
    thresholds = sorted(set(
        [t for t in HASH_DISTANCE_THRESHOLDS if t <= base_h] + [base_h]
    ))
    if not thresholds:
        thresholds = [HASH_DISTANCE_THRESHOLDS[0]]

    cand_h = similarity_to_hamming_threshold(CANDIDATE_SIMILARITY)
    cand_thresholds = sorted(set(
        [t for t in HASH_DISTANCE_THRESHOLDS if t <= cand_h] + [cand_h]
    ))
    if not cand_thresholds:
        cand_thresholds = [HASH_DISTANCE_THRESHOLDS[-1]]

    # ── Print header ──
    print(f"\nAnalyzing {region_type}  [{len(seeds)} seed(s)]")
    print(f"  Threshold      : {similarity_threshold:.2f}  "
          f"hamming <= {base_h}/{HASH_SIZE*HASH_SIZE}")
    print(f"  Gap tolerance  : {gap_tolerance} steps ({gap_tolerance*STEP_SECONDS}s)")
    print(f"  Auto-accept    : sim >= {AUTO_ACCEPT_SIMILARITY}")
    print(f"  Candidate      : sim >= {CANDIDATE_SIMILARITY}")
    if region_type == "outro":
        print(f"  Search window  : {outro_search_window}%-100% of runtime")
        print(f"  Min position   : >= {OUTRO_MIN_POSITION_PCT}%")

    # ── Load seed hashes ──
    seed_data = []
    for seed_ep, seed_iv in seeds:
        dur = seed_iv[1] - seed_iv[0]
        min_span = int(min_match_seconds) if min_match_seconds else max(16, int(dur * 0.55))
        print(f"  Seed #{len(seed_data)+1} ep{seed_ep}: "
              f"{format_interval_text(seed_iv)} ({dur}s)  min_span={min_span}s")
        hashes = sample_video_hashes(videos[seed_ep - 1], seed_iv[0], seed_iv[1])
        if not hashes:
            print(f"    [WARN] Cannot sample seed ep{seed_ep}, skipping.")
            continue
        seed_data.append({
            "id":       len(seed_data) + 1,   # 1-based seed index for display
            "ep":       seed_ep,
            "interval": seed_iv,
            "duration": dur,
            "min_span": min_span,
            "hashes":   hashes,
        })

    if not seed_data:
        raise RuntimeError(f"No valid seeds loaded for {region_type}")

    seed_eps = {sd["ep"] for sd in seed_data}
    print(f"  Matching against {len(videos)} episodes...")

    results     = {}
    stats       = {}
    debug_entries = []
    t_start     = time.time()

    for index, video in enumerate(videos, 1):
        key = str(video)

        # ── Seed episode: use its own interval directly ──
        if index in seed_eps:
            sd = next(s for s in seed_data if s["ep"] == index)
            results[key] = {
                "episodeNumber":     index,
                "videoKey":          key,
                "interval":          list(sd["interval"]),
                "confidence":        0.99,
                "confidenceLabel":   "high",
                "avgSimilarity":     1.0,
                "reviewRequired":    False,
                "method":            "seed-reference",
                "candidate":         False,
                "matchedSeed":       {"episode": index, "type": "seed"},
                "seedEpisode":       index,
                "seedInterval":      list(sd["interval"]),
                "rawMatchedInterval": list(sd["interval"]),
                "rawMatchedDuration": sd["duration"],
                "seedDurationApplied": False,
                "hammingThreshold":  0,
            }
            stats[key] = {"isSeed": True}
            if debug_mode:
                debug_entries.append({
                    "episode": index, "fileName": video.name,
                    "isSeed": True, "decision": "SEED",
                    "seedId": sd["id"], "seedEp": index,
                    "acceptedInterval": format_interval_text(sd["interval"]),
                })
            print_progress(index, len(videos), t_start, label=f"  {region_type.capitalize()}")
            continue

        # ── Get video duration ──
        duration = get_duration(video)
        if duration <= 0:
            results[key] = None
            stats[key]   = {"isSeed": False, "candidateCount": 0}
            if debug_mode:
                debug_entries.append({
                    "episode": index, "fileName": video.name,
                    "isSeed": False, "decision": "REJECTED",
                    "note": "Cannot open video",
                    "seedResults": [],
                })
            print_progress(index, len(videos), t_start, label=f"  {region_type.capitalize()}")
            continue

        # ── Sample target frames (windowed for outro) ──
        if region_type == "outro" and outro_search_window > 0:
            search_start = duration * (outro_search_window / 100.0)
        else:
            search_start = 0.0
        target_hashes = sample_video_hashes(video, search_start, duration)

        # ── Evaluate every seed ──
        # accepted_by_seed[i] = (accepted_seg_or_None, best_any_or_None, thr, seed_data[i])
        seed_results = []
        for sd in seed_data:
            accepted, best_any, thr = match_one_seed(
                sd["hashes"], sd["duration"], target_hashes, duration,
                thresholds, sd["min_span"], gap_tolerance,
            )
            seed_results.append({
                "seed_id":    sd["id"],
                "seed_ep":    sd["ep"],
                "seed_data":  sd,
                "accepted":   accepted,
                "best_any":   best_any,
                "thr":        thr,
                "best_sim":   accepted.get("avgSimilarity", 0.0) if accepted else
                              (best_any.get("avgSimilarity", 0.0) if best_any else 0.0),
            })

        # ── Position check helper ──
        def pos_pct(raw_start):
            return round(raw_start / duration * 100.0, 1) if duration > 0 else 100.0

        def pos_ok(raw_start):
            if region_type != "outro": return True
            return pos_pct(raw_start) >= OUTRO_MIN_POSITION_PCT

        # ── Select best accepted match across seeds ──
        best_accepted_sr = None
        for sr in seed_results:
            if sr["accepted"] is None: continue
            raw_start = sr["accepted"]["b"][0]
            if not pos_ok(raw_start): continue
            if best_accepted_sr is None or sr["best_sim"] > best_accepted_sr["best_sim"]:
                best_accepted_sr = sr

        # ── If no accepted, find best candidate ──
        best_candidate_sr = None
        if best_accepted_sr is None:
            # Re-run with relaxed thresholds + min_span=0 to find short-run candidates
            for sd in seed_data:
                _, cand_any, _ = match_one_seed(
                    sd["hashes"], sd["duration"], target_hashes, duration,
                    cand_thresholds, 0, gap_tolerance,
                )
                if cand_any and cand_any.get("avgSimilarity", 0) >= CANDIDATE_SIMILARITY:
                    raw_start = cand_any["b"][0]
                    if not pos_ok(raw_start): continue
                    sim = cand_any.get("avgSimilarity", 0)
                    if best_candidate_sr is None or sim > best_candidate_sr["cand_sim"]:
                        best_candidate_sr = {
                            "seed_data": sd, "cand_any": cand_any,
                            "cand_sim": sim, "seed_id": sd["id"], "seed_ep": sd["ep"],
                        }

        # ── Build per-seed debug entries ──
        per_seed_debug = []
        for sr in seed_results:
            sd = sr["seed_data"]
            raw_start_any = sr["best_any"]["b"][0] if sr["best_any"] else None
            per_seed_debug.append({
                "seedId":        sr["seed_id"],
                "seedEp":        sr["seed_ep"],
                "similarity":    sr["best_sim"],
                "matchedDuration": sr["accepted"].get("spanDuration", 0) if sr["accepted"] else
                                   (sr["best_any"].get("spanDuration", 0) if sr["best_any"] else 0),
                "minRequired":   sd["min_span"],
                "positionPct":   pos_pct(raw_start_any) if raw_start_any else None,
                "accepted":      sr["accepted"] is not None and pos_ok(
                                     sr["accepted"]["b"][0]) if sr["accepted"] else False,
            })

        # ── Store result ──
        if best_accepted_sr is not None:
            sr     = best_accepted_sr
            sd     = sr["seed_data"]
            seg    = sr["accepted"]
            raw_s  = seg["b"][0]
            final_s = raw_s
            final_e = min(round(duration), raw_s + sd["duration"])
            pct    = pos_pct(raw_s)
            avg_sim = seg.get("avgSimilarity", 0.0)

            result = make_result(
                index, key, [final_s, final_e], avg_sim, seg,
                sd["ep"], sd["interval"], sd["duration"], sr["thr"],
                is_candidate=False, pos_pct=pct,
            )
            results[key] = result
            stats[key]   = {"isSeed": False, "candidateCount": 1}

            if debug_mode:
                debug_entries.append({
                    "episode":    index,
                    "fileName":   video.name,
                    "isSeed":     False,
                    "decision":   "ACCEPTED",
                    "selectedSeedId": sr["seed_id"],
                    "selectedSeedEp": sd["ep"],
                    "similarity": avg_sim,
                    "matchedDuration": seg.get("spanDuration", 0),
                    "minRequired":     sd["min_span"],
                    "rawRange":        format_interval_text(seg["b"]),
                    "acceptedInterval": format_interval_text([final_s, final_e]),
                    "positionPct":     pct,
                    "perSeed":         per_seed_debug,
                })

        elif best_candidate_sr is not None:
            sr  = best_candidate_sr
            sd  = sr["seed_data"]
            seg = sr["cand_any"]
            raw_s   = seg["b"][0]
            final_s = raw_s
            final_e = min(round(duration), raw_s + sd["duration"])
            pct     = pos_pct(raw_s)
            avg_sim = seg.get("avgSimilarity", 0.0)

            result = make_result(
                index, key, [final_s, final_e], avg_sim, seg,
                sd["ep"], sd["interval"], sd["duration"], None,
                is_candidate=True, pos_pct=pct,
            )
            result["reviewRequired"] = True
            result["candidateNote"] = (
                f"Short run {seg.get('spanDuration',0)}s < min {sd['min_span']}s, "
                f"sim={avg_sim:.4f}"
            )
            results[key] = result
            stats[key]   = {"isSeed": False, "candidateCount": 1, "isCandidate": True}

            if debug_mode:
                debug_entries.append({
                    "episode":    index,
                    "fileName":   video.name,
                    "isSeed":     False,
                    "decision":   "CANDIDATE",
                    "selectedSeedId": sr["seed_id"],
                    "selectedSeedEp": sd["ep"],
                    "similarity": avg_sim,
                    "matchedDuration": seg.get("spanDuration", 0),
                    "minRequired":     sd["min_span"],
                    "rawRange":        format_interval_text(seg["b"]),
                    "acceptedInterval": format_interval_text([final_s, final_e]),
                    "positionPct":     pct,
                    "note":            result["candidateNote"],
                    "perSeed":         per_seed_debug,
                })

        else:
            results[key] = None
            stats[key]   = {"isSeed": False, "candidateCount": 0}
            if debug_mode:
                best_sim_any = max((sr["best_sim"] for sr in seed_results), default=0.0)
                debug_entries.append({
                    "episode":  index,
                    "fileName": video.name,
                    "isSeed":   False,
                    "decision": "REJECTED",
                    "bestSimilarity": best_sim_any,
                    "note": f"No seed produced an accepted or candidate match",
                    "perSeed": per_seed_debug,
                })

        print_progress(index, len(videos), t_start, label=f"  {region_type.capitalize()}")

    return {
        "episodes":     results,
        "groups":       build_global_groups(results),
        "stats":        stats,
        "debugEntries": debug_entries,
    }

# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def find_videos(folder):
    p = Path(folder)
    if not p.exists(): raise FileNotFoundError(f"Not found: {folder}")
    return sorted([f for f in p.iterdir()
                   if f.is_file() and f.suffix.lower() in VIDEO_EXTS],
                  key=lambda x: x.name.lower())

# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def count_detected(results):
    return sum(1 for r in results.values() if r and not r.get("candidate"))

def count_candidates(results):
    return sum(1 for r in results.values() if r and r.get("candidate"))

def count_review(intro_res, outro_res):
    keys = set(intro_res) | set(outro_res)
    return sum(
        1 for k in keys
        if (intro_res.get(k) and intro_res[k].get("reviewRequired")) or
           (outro_res.get(k) and outro_res[k] and outro_res[k].get("reviewRequired"))
    )

def export_result(r):
    if r is None: return None
    out = {
        "start":           r["interval"][0],
        "end":             r["interval"][1],
        "confidence":      r.get("confidence", 0),
        "confidenceLabel": r.get("confidenceLabel", "none"),
        "similarity":      r.get("avgSimilarity", 0),
        "method":          r.get("method", "unknown"),
        "reviewRequired":  bool(r.get("reviewRequired", False)),
        "candidate":       bool(r.get("candidate", False)),
        "matchedSeed":     r.get("matchedSeed"),
    }
    if "positionPct" in r:
        out["positionPct"] = r["positionPct"]
    for k in ["seedEpisode", "seedInterval", "rawMatchedInterval", "rawMatchedDuration",
              "seedDurationApplied", "hammingThreshold", "candidateNote"]:
        if k in r: out[k] = r[k]
    return out

def fmt_result_line(r):
    if r is None: return "No data"
    s, e = r["interval"]
    sim  = r.get("avgSimilarity", 0)
    conf = r.get("confidence", 0)
    raw  = r.get("rawMatchedInterval")
    raw_d = r.get("rawMatchedDuration", 0)
    ms   = r.get("matchedSeed", {}) or {}
    seed_ep = ms.get("episode", r.get("seedEpisode", "?"))
    pct  = r.get("positionPct")
    cand = " [CANDIDATE]" if r.get("candidate") else ""
    rev  = " | REVIEW"   if r.get("reviewRequired") else ""
    raw_txt = f" raw={raw[0]}-{raw[1]}({raw_d}s)" if raw else ""
    pct_txt = f" pos={pct:.1f}%" if pct is not None else ""
    return (f"{format_timestamp(s)}-{format_timestamp(e)} "
            f"sim={sim:.4f} conf={conf:.2f} seed={seed_ep}"
            f"{raw_txt}{pct_txt}{cand}{rev}")

def print_groups(label, groups):
    if not groups: print(f"  {label} groups: none"); return
    print(f"  {label} groups: {len(groups)}")
    for g in groups[:8]:
        eps = g["episodes"]
        txt = str(eps[:10]) + "..." if len(eps) > 10 else str(eps)
        print(f"    Group {g['group']}: {g['start']}-{g['end']} "
              f"({g['count']} eps, conf {g['confidence']}) ep={txt}")

# ---------------------------------------------------------------------------
# Report builders
# ---------------------------------------------------------------------------

def build_report(folder, videos, scan_intro, scan_outro,
                 intro_an, outro_an, elapsed, out_path,
                 similarity_threshold, gap_tolerance, min_match_seconds,
                 intro_seeds, outro_seeds, outro_search_window):

    ir = intro_an["episodes"] if intro_an else {}
    or_ = outro_an["episodes"] if outro_an else {}
    i_det  = count_detected(ir)   if scan_intro else "-"
    o_det  = count_detected(or_)  if scan_outro else "-"
    i_cand = count_candidates(ir) if scan_intro else 0
    o_cand = count_candidates(or_) if scan_outro else 0
    rev    = count_review(ir, or_)

    L = []
    L += [f"Anilocal Skip Analyzer {APP_VERSION_STR} Report",
          "=" * 40,
          f"Folder              : {folder}",
          f"Episodes            : {len(videos)}",
          "Scan Modes:",
          f"  Intro             : {'Enabled' if scan_intro else 'Disabled'}",
          f"  Outro             : {'Enabled' if scan_outro else 'Disabled'}",
          "Loaded Seeds:",
          f"  Intro Seeds       : {len(intro_seeds)}",
          f"  Outro Seeds       : {len(outro_seeds)}",
          ]
    if scan_intro:
        c = f"  (+{i_cand} candidates)" if i_cand else ""
        L.append(f"Intro detected      : {i_det}/{len(videos)}{c}")
    if scan_outro:
        c = f"  (+{o_cand} candidates)" if o_cand else ""
        L.append(f"Outro detected      : {o_det}/{len(videos)}{c}")
    L += [f"Needs review        : {rev}",
          f"Similarity threshold: {similarity_threshold:.2f}",
          f"Auto-accept sim     : >= {AUTO_ACCEPT_SIMILARITY}",
          f"Gap tolerance       : {gap_tolerance} steps ({gap_tolerance*STEP_SECONDS}s)",
          f"Min match seconds   : {min_match_seconds or 'auto (55% of seed)'}",
          ]
    if scan_outro:
        L += [f"Outro search window : {outro_search_window}%-100%",
              f"Outro min position  : >= {OUTRO_MIN_POSITION_PCT}%"]
    if intro_seeds:
        for ep, iv in intro_seeds:
            L.append(f"  Intro seed ep{ep}   : {format_interval_text(iv)} ({iv[1]-iv[0]}s)")
    if outro_seeds:
        for ep, iv in outro_seeds:
            L.append(f"  Outro seed ep{ep}   : {format_interval_text(iv)} ({iv[1]-iv[0]}s)")
    L += [f"Total time          : {format_time(elapsed)}",
          f"Output              : {out_path}",
          ""]

    L += ["Episode Detail", "-" * 40]
    for idx, video in enumerate(videos, 1):
        k = str(video)
        L.append(f"Ep {idx:02d} | {video.name}")
        if scan_intro: L.append(f"  Intro : {fmt_result_line(ir.get(k))}")
        if scan_outro: L.append(f"  Outro : {fmt_result_line(or_.get(k))}")

    if scan_intro and intro_an:
        L += ["", "Intro Groups", "-" * 40]
        for g in intro_an.get("groups", []):
            L.append(f"Group {g['group']}: {g['start']}-{g['end']} "
                     f"({g['count']} eps, conf {g['confidence']}) ep={g['episodes']}")
    if scan_outro and outro_an:
        L += ["", "Outro Groups", "-" * 40]
        for g in outro_an.get("groups", []):
            L.append(f"Group {g['group']}: {g['start']}-{g['end']} "
                     f"({g['count']} eps, conf {g['confidence']}) ep={g['episodes']}")

    return "\n".join(L)


def build_debug_report(videos, scan_intro, scan_outro,
                       intro_dbg, outro_dbg,
                       similarity_threshold, gap_tolerance, min_match_seconds,
                       intro_seeds, outro_seeds, outro_search_window):

    L = [f"Anilocal Skip Analyzer {APP_VERSION_STR} - Debug Report",
         "=" * 54,
         f"Similarity threshold : {similarity_threshold:.2f}",
         f"Hamming threshold    : <= "
         f"{similarity_to_hamming_threshold(similarity_threshold)}/{HASH_SIZE*HASH_SIZE}",
         f"Gap tolerance        : {gap_tolerance} steps ({gap_tolerance*STEP_SECONDS}s)",
         f"Auto-accept sim      : >= {AUTO_ACCEPT_SIMILARITY}",
         f"Candidate sim        : >= {CANDIDATE_SIMILARITY}",
         f"Min match seconds    : {min_match_seconds or 'auto'}",
         ]
    if scan_outro:
        L += [f"Outro search window  : {outro_search_window}%-100%",
              f"Outro min position   : >= {OUTRO_MIN_POSITION_PCT}%"]
    if intro_seeds:
        for ep, iv in intro_seeds:
            dur = iv[1]-iv[0]; am = max(16, int(dur*.55))
            em = min_match_seconds or am
            L.append(f"Intro seed ep{ep}       : {format_interval_text(iv)} ({dur}s)  "
                     f"min_span={em}s")
    if outro_seeds:
        for ep, iv in outro_seeds:
            dur = iv[1]-iv[0]; am = max(16, int(dur*.55))
            em = min_match_seconds or am
            L.append(f"Outro seed ep{ep}       : {format_interval_text(iv)} ({dur}s)  "
                     f"min_span={em}s")
    L.append("")

    # ── Summary table ──
    all_entries: list = []
    if scan_intro:
        for e in intro_dbg: all_entries.append(("intro", e))
    if scan_outro:
        for e in outro_dbg: all_entries.append(("outro", e))

    by_ep: dict = {}
    for dtype, entry in all_entries:
        by_ep.setdefault(entry["episode"], {})[dtype] = entry

    col = f"{'Ep':>3}  {'Type':5}  {'BestSim':>8}  {'RunDur':>7}  " \
          f"{'Req':>5}  {'Pos%':>6}  {'SelSeed':>7}  Decision"
    L += ["Summary Table", "-" * 74, col, "-" * 74]

    for idx, video in enumerate(videos, 1):
        ep_data = by_ep.get(idx, {})
        for dtype in (["intro"] if scan_intro else []) + (["outro"] if scan_outro else []):
            e = ep_data.get(dtype)
            if not e: continue
            if e.get("isSeed"):
                L.append(f"{idx:>3}  {dtype:5}  {'1.0000':>8}  {'seed':>7}  "
                         f"{'':>5}  {'':>6}  {idx:>7}  SEED"); continue
            sim   = e.get("similarity", e.get("bestSimilarity", 0))
            rdur  = e.get("matchedDuration", 0)
            req   = e.get("minRequired", "?")
            pct   = e.get("positionPct")
            dec   = e.get("decision", "?")
            sel_s = e.get("selectedSeedId", "?")
            flag  = " ***" if (dec == "REJECTED" and isinstance(rdur,(int,float)) and
                               isinstance(req,(int,float)) and rdur < req) else ""
            L.append(f"{idx:>3}  {dtype:5}  {sim:>8.4f}  {rdur or '-':>7}  "
                     f"{str(req)+'s' if req!='?' else '?':>5}  "
                     f"{f'{pct:.1f}%' if pct else '-':>6}  "
                     f"#{sel_s!s:>6}  {dec}{flag}")

    # ── Per-episode detail with per-seed breakdown ──
    L += ["", "Per-Episode Details", "-" * 54]
    for idx, video in enumerate(videos, 1):
        ep_data = by_ep.get(idx, {})
        if not ep_data: continue
        L.append(f"\nEpisode {idx:02d} | {video.name}")
        for dtype in (["Intro"] if scan_intro else []) + (["Outro"] if scan_outro else []):
            e = ep_data.get(dtype.lower())
            if not e:
                L.append(f"  {dtype:5} | No debug data"); continue
            if e.get("isSeed"):
                L.append(f"  {dtype:5} | SEED  {e.get('acceptedInterval','-')}"); continue

            dec = e.get("decision", "?")
            sim = e.get("similarity", e.get("bestSimilarity", 0))
            sel_id = e.get("selectedSeedId")
            L.append(f"  {dtype:5} | Decision : {dec}"
                     + (f"  [Selected: Seed #{sel_id}]" if sel_id else ""))

            # Per-seed breakdown — the core v4 debug feature
            for ps in e.get("perSeed", []):
                s_id  = ps.get("seedId", "?")
                s_ep  = ps.get("seedEp", "?")
                s_sim = ps.get("similarity", 0.0)
                s_dur = ps.get("matchedDuration", 0)
                s_req = ps.get("minRequired", "?")
                s_pct = ps.get("positionPct")
                chosen = " ← selected" if s_id == sel_id else ""
                pct_txt = f" pos={s_pct:.1f}%" if s_pct is not None else ""
                L.append(f"         | Seed #{s_id} (ep{s_ep}): "
                         f"sim={s_sim:.4f}  dur={s_dur}s/req={s_req}s"
                         f"{pct_txt}{chosen}")

            pct = e.get("positionPct")
            if pct is not None:
                L.append(f"         | Position : {pct:.1f}%")
            if dec in ("ACCEPTED", "CANDIDATE"):
                L.append(f"         | Range    : {e.get('acceptedInterval','-')}")
                if e.get("rawRange"):
                    L.append(f"         | Raw      : {e.get('rawRange','-')}")
            if e.get("note"):
                L.append(f"         | Note     : {e['note']}")

    # ── Diagnosis ──
    L += ["", "Diagnosis", "-" * 54]
    for dtype, dbg_list in [("intro", intro_dbg), ("outro", outro_dbg)]:
        if (dtype == "intro" and not scan_intro) or (dtype == "outro" and not scan_outro):
            continue
        rej  = [e for e in dbg_list if e.get("decision") == "REJECTED" and not e.get("isSeed")]
        cand = [e for e in dbg_list if e.get("decision") == "CANDIDATE"]
        acc  = [e for e in dbg_list if e.get("decision") == "ACCEPTED"]
        L.append(f"{dtype.upper()}: accepted={len(acc)}  candidates={len(cand)}  "
                 f"rejected={len(rej)}")
        if rej:
            sims = sorted([e.get("bestSimilarity", e.get("similarity", 0)) for e in rej], reverse=True)
            L.append(f"  Rejected sims  : {sims}")
            near = [s for s in sims if s >= similarity_threshold - 0.05]
            if near:
                L.append(f"  {len(near)} near threshold → try "
                         f"--threshold {max(0.70, similarity_threshold-0.05):.2f}")

    return "\n".join(L)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=f"{APP_NAME} {APP_VERSION_STR} — Multi Seed Edition"
    )
    parser.add_argument("folder", help="Folder containing video files.")
    parser.add_argument("--output", default=None, help="Output folder. Default: ./packs")

    # ── New multi-seed args ──
    parser.add_argument("--intro-seed", action="append", dest="intro_seeds",
                        metavar="EP:START-END",
                        help="Intro seed (repeatable). Example: --intro-seed 3:01:42-03:10")
    parser.add_argument("--outro-seed", action="append", dest="outro_seeds",
                        metavar="EP:START-END",
                        help="Outro seed (repeatable). Example: --outro-seed 3:22:05-23:35")

    # ── Legacy compat ──
    parser.add_argument("--seed-episode", "--reference-episode",
                        dest="seed_episode", type=int, default=None,
                        help="Legacy: seed episode (use with --intro / --outro).")
    parser.add_argument("--intro", default=None,
                        help="Legacy: intro interval for --seed-episode.")
    parser.add_argument("--outro", default=None,
                        help="Legacy: outro interval for --seed-episode.")

    # ── Tuning ──
    parser.add_argument("--threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD,
                        dest="similarity_threshold",
                        help=f"Similarity threshold. Default: {DEFAULT_SIMILARITY_THRESHOLD}.")
    parser.add_argument("--min-match-seconds", type=int, default=None,
                        dest="min_match_seconds",
                        help="Min matched run duration (s). Default: auto.")
    parser.add_argument("--gap-tolerance", type=int, default=RUN_GAP_TOLERANCE,
                        dest="gap_tolerance",
                        help=f"Gap steps in diagonal run. Default: {RUN_GAP_TOLERANCE}.")
    parser.add_argument("--outro-search-window", type=int,
                        default=DEFAULT_OUTRO_SEARCH_WINDOW,
                        dest="outro_search_window",
                        help=(f"Outro search from this %% of runtime to end. "
                              f"Default: {DEFAULT_OUTRO_SEARCH_WINDOW}. "
                              "Set 0 to search full episode."))

    # ── Output control ──
    parser.add_argument("--debug-match", action="store_true", dest="debug_match",
                        help="Enable per-seed debug output and write debug_report.txt.")
    parser.add_argument("--no-notify", action="store_true",
                        help="Disable completion notification.")

    args = parser.parse_args()

    # ── Resolve seeds ──
    intro_seeds: list = []
    outro_seeds: list = []

    for raw in (args.intro_seeds or []):
        try:
            ep, iv = parse_seed_arg(raw)
            intro_seeds.append((ep, iv))
        except Exception as exc:
            print(f"Error --intro-seed {raw!r}: {exc}"); return 1

    for raw in (args.outro_seeds or []):
        try:
            ep, iv = parse_seed_arg(raw)
            outro_seeds.append((ep, iv))
        except Exception as exc:
            print(f"Error --outro-seed {raw!r}: {exc}"); return 1

    # Legacy conversion
    if args.seed_episode is not None:
        try:
            if args.intro:
                intro_seeds.append((args.seed_episode, parse_interval(args.intro)))
            if args.outro:
                outro_seeds.append((args.seed_episode, parse_interval(args.outro)))
        except ValueError as exc:
            print(f"Error: {exc}"); return 1

    if not intro_seeds and not outro_seeds:
        print("Error: supply at least one --intro-seed or --outro-seed "
              "(or legacy --seed-episode with --intro/--outro).")
        return 1

    scan_intro = bool(intro_seeds)
    scan_outro = bool(outro_seeds)

    # ── Setup ──
    folder     = args.folder
    folder_path = Path(folder)
    sim_thr    = max(0.50, min(1.0, args.similarity_threshold))
    min_match  = args.min_match_seconds
    gap_tol    = args.gap_tolerance
    outro_win  = max(0, min(99, args.outro_search_window))

    print(f"{APP_NAME} {APP_VERSION_STR}")
    print(f"Folder            : {folder}")
    print(f"Scan modes        : "
          f"{'intro' if scan_intro else ''}{'  +  ' if scan_intro and scan_outro else ''}"
          f"{'outro' if scan_outro else ''}")
    print(f"Loaded seeds      : intro={len(intro_seeds)}  outro={len(outro_seeds)}")
    print(f"Similarity thresh : {sim_thr:.2f}")
    print(f"Gap tolerance     : {gap_tol} steps ({gap_tol*STEP_SECONDS}s)")
    print(f"Auto-accept sim   : >= {AUTO_ACCEPT_SIMILARITY}")
    if scan_outro:
        print(f"Outro window      : {outro_win}%-100%  min pos >= {OUTRO_MIN_POSITION_PCT}%")
    if min_match: print(f"Min match seconds : {min_match}s (override)")
    if args.debug_match: print("Debug mode        : ON")

    try:
        videos = find_videos(folder)
    except Exception as exc:
        print(f"Error: {exc}"); return 1

    if len(videos) < 2:
        print("Need at least 2 videos."); return 1
    print(f"Found {len(videos)} videos")

    for ep, _ in intro_seeds + outro_seeds:
        if not (1 <= ep <= len(videos)):
            print(f"Error: seed episode {ep} out of range 1-{len(videos)}"); return 1

    t_start = time.time()

    # ── Run analysis ──
    intro_an = outro_an = None
    if scan_intro:
        intro_an = analyze_region(
            videos, "intro", intro_seeds, sim_thr, min_match, gap_tol,
            outro_search_window=outro_win, debug_mode=args.debug_match,
        )
    if scan_outro:
        outro_an = analyze_region(
            videos, "outro", outro_seeds, sim_thr, min_match, gap_tol,
            outro_search_window=outro_win, debug_mode=args.debug_match,
        )

    elapsed = time.time() - t_start

    # ── Summary ──
    ir  = intro_an["episodes"] if intro_an else {}
    or_ = outro_an["episodes"] if outro_an else {}
    i_det  = count_detected(ir)    if scan_intro else None
    o_det  = count_detected(or_)   if scan_outro else None
    i_cand = count_candidates(ir)  if scan_intro else 0
    o_cand = count_candidates(or_) if scan_outro else 0

    print(f"\n{'='*40}\nResults\n{'='*40}")
    if scan_intro:
        ct = f"  (+{i_cand} cand.)" if i_cand else ""
        print(f"Intro detected : {i_det}/{len(videos)}{ct}")
    if scan_outro:
        ct = f"  (+{o_cand} cand.)" if o_cand else ""
        print(f"Outro detected : {o_det}/{len(videos)}{ct}")
    print(f"Total time     : {format_time(elapsed)}")
    if scan_intro and intro_an: print_groups("Intro", intro_an["groups"])
    if scan_outro and outro_an: print_groups("Outro", outro_an["groups"])

    # ── Debug terminal output ──
    if args.debug_match:
        idbep = {e["episode"]: e for e in (intro_an or {}).get("debugEntries", [])}
        odbep = {e["episode"]: e for e in (outro_an or {}).get("debugEntries", [])}
        print(f"\n{'='*40}\nDebug Match Results\n{'='*40}")
        for idx, video in enumerate(videos, 1):
            print(f"\nEpisode {idx:02d} | {video.name}")
            for dtype, dbep in [("Intro", idbep), ("Outro", odbep)]:
                if (dtype == "Intro" and not scan_intro) or \
                   (dtype == "Outro" and not scan_outro): continue
                e = dbep.get(idx)
                if not e: continue
                if e.get("isSeed"):
                    print(f"  {dtype} | SEED  {e.get('acceptedInterval','-')}"); continue
                dec    = e.get("decision", "?")
                sel_id = e.get("selectedSeedId")
                print(f"  {dtype} | Decision: {dec}"
                      + (f"  [Selected: Seed #{sel_id}]" if sel_id else ""))
                for ps in e.get("perSeed", []):
                    chosen = " ← selected" if ps.get("seedId") == sel_id else ""
                    pct_t = f" pos={ps['positionPct']:.1f}%" if ps.get("positionPct") else ""
                    print(f"         Seed #{ps['seedId']} (ep{ps['seedEp']}): "
                          f"sim={ps.get('similarity',0):.4f}  "
                          f"dur={ps.get('matchedDuration',0)}s/req={ps.get('minRequired','?')}s"
                          f"{pct_t}{chosen}")
                if dec in ("ACCEPTED", "CANDIDATE"):
                    print(f"         → {e.get('acceptedInterval','-')}")
                elif e.get("note"):
                    print(f"         [{e['note']}]")

    # ── Output paths ──
    pack_dir = Path(args.output) if args.output else Path(__file__).parent / "packs"
    pack_dir.mkdir(parents=True, exist_ok=True)
    slug = safe_slug(folder_path.name)
    out_json   = pack_dir / f"{slug}.v4.skip.json"
    out_report = pack_dir / f"{slug}.v4.report.txt"
    out_debug  = pack_dir / f"{slug}.v4.debug_report.txt"

    # ── Build JSON ──
    analysis_meta = {
        "version":            APP_VERSION_STR,
        "mode":               "multi-seed",
        "stepSeconds":        STEP_SECONDS,
        "hashSize":           HASH_SIZE,
        "similarityThreshold": sim_thr,
        "hammingThreshold":   similarity_to_hamming_threshold(sim_thr),
        "runGapTolerance":    gap_tol,
        "minMatchSeconds":    min_match,
        "autoAcceptSimilarity": AUTO_ACCEPT_SIMILARITY,
        "candidateSimilarity":  CANDIDATE_SIMILARITY,
        "totalTime":          format_time(elapsed),
        "scanIntro":          scan_intro,
        "scanOutro":          scan_outro,
        "outroSearchWindow":  outro_win if scan_outro else None,
        "outroMinPositionPct": OUTRO_MIN_POSITION_PCT if scan_outro else None,
        "introSeeds": [{"episode": ep, "interval": iv,
                        "intervalText": format_interval_text(iv)}
                       for ep, iv in intro_seeds],
        "outroSeeds": [{"episode": ep, "interval": iv,
                        "intervalText": format_interval_text(iv)}
                       for ep, iv in outro_seeds],
    }

    episodes_out = []
    for idx, video in enumerate(videos, 1):
        k = str(video)
        intro_r = ir.get(k)  if scan_intro else None
        outro_r = or_.get(k) if scan_outro else None
        ep_rev = bool(
            (intro_r and intro_r.get("reviewRequired")) or
            (outro_r and outro_r.get("reviewRequired")) or
            (intro_r is None and scan_intro) or
            (outro_r is None and scan_outro)
        )
        entry = {
            "episodeNumber": idx,
            "fileName":      video.name,
            "videoPath":     k,
            "reviewRequired": ep_rev,
            "skip": {},
        }
        if scan_intro: entry["skip"]["intro"] = export_result(intro_r)
        if scan_outro: entry["skip"]["outro"] = export_result(outro_r)
        episodes_out.append(entry)

    export_data = {
        "schemaVersion": VERSION,
        "app":           APP_NAME,
        "type":          "skip-pack",
        "folderName":    folder_path.name,
        "folderPath":    str(folder_path),
        "generatedAt":   datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "analysis":      analysis_meta,
        "summary": {
            "totalEpisodes":   len(videos),
            "introDetected":   i_det,
            "outroDetected":   o_det,
            "introCandidates": i_cand,
            "outroCandidates": o_cand,
        },
        "groups": {
            "intro": intro_an["groups"] if intro_an else [],
            "outro": outro_an["groups"] if outro_an else [],
        },
        "episodes": episodes_out,
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)

    # ── Write reports ──
    rpt = build_report(
        folder, videos, scan_intro, scan_outro, intro_an, outro_an,
        elapsed, out_json, sim_thr, gap_tol, min_match,
        intro_seeds, outro_seeds, outro_win,
    )
    with open(out_report, "w", encoding="utf-8") as f:
        f.write(rpt)

    if args.debug_match:
        idbg = intro_an.get("debugEntries", []) if intro_an else []
        odbg = outro_an.get("debugEntries", []) if outro_an else []
        dbg = build_debug_report(
            videos, scan_intro, scan_outro, idbg, odbg,
            sim_thr, gap_tol, min_match,
            intro_seeds, outro_seeds, outro_win,
        )
        with open(out_debug, "w", encoding="utf-8") as f:
            f.write(dbg)
        print(f"\nDebug report : {out_debug}")

    print(f"\nOutput       : {out_json}")
    print(f"Report       : {out_report}")

    if not args.no_notify:
        parts = []
        if scan_intro: parts.append(f"Intro {i_det}/{len(videos)}")
        if scan_outro: parts.append(f"Outro {o_det}/{len(videos)}")
        notify_done(f"{APP_NAME} {APP_VERSION_STR}",
                    "  ".join(parts) + f"  {format_time(elapsed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
