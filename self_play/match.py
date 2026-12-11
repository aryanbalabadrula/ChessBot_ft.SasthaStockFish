"""
Engine vs engine match runner.

Usage:
    python match.py old_bot.py new_bot.py --games 100 --time 0.2 --workers 2

Each engine file must expose:  get_move(board: chess.Board, time_limit: float) -> chess.Move

Design notes:
  * Each engine is loaded from its own file under a unique module name, so
    their globals (TT, KILLERS, HISTORY, DEADLINE...) never mix.
  * Engines are deterministic, so games would repeat. To get variety, each
    "pair" starts from a random N-ply opening and is played twice with colors
    swapped. This removes opening luck and color bias from the result.
  * Results are reported from the NEW engine's point of view, with an Elo
    estimate and a rough confidence interval.
"""

import argparse
import importlib.util
import math
import multiprocessing as mp
import os
import random
import time

import chess
import chess.pgn

ENGINES = {}  # filled per process by _init_worker


# -----------------------------------------------------------------------------
# Engine loading
# -----------------------------------------------------------------------------

def load_engine(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "get_move"):
        raise AttributeError(f"{path} has no get_move()")
    return module


def _init_worker(old_path, new_path):
    ENGINES["old"] = load_engine(old_path, "engine_old")
    ENGINES["new"] = load_engine(new_path, "engine_new")


# -----------------------------------------------------------------------------
# Openings
# -----------------------------------------------------------------------------

def random_opening(seed: int, plies: int):
    """Return a list of UCI moves for a random, non-terminal opening."""
    rng = random.Random(seed)
    while True:
        board = chess.Board()
        moves = []
        for _ in range(plies):
            legal = list(board.legal_moves)
            if not legal:
                break
            m = rng.choice(legal)
            moves.append(m.uci())
            board.push(m)
        if not board.is_game_over():
            return moves


# -----------------------------------------------------------------------------
# One game
# -----------------------------------------------------------------------------

def play_game(task):
    """
    task = (game_id, opening_uci_list, new_is_white, time_limit,
            max_plies, strict_time, time_tolerance)
    Returns a dict with the result from the NEW engine's perspective.
    """
    (game_id, opening, new_is_white, time_limit,
     max_plies, strict_time, tolerance) = task

    board = chess.Board()
    for uci in opening:
        board.push(chess.Move.from_uci(uci))

    new_color = chess.WHITE if new_is_white else chess.BLACK
    stats = {"old": {"time": 0.0, "moves": 0, "max": 0.0, "over": 0},
             "new": {"time": 0.0, "moves": 0, "max": 0.0, "over": 0}}

    winner = None          # chess.WHITE / chess.BLACK / None (draw)
    reason = None

    while True:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            winner = outcome.winner
            reason = outcome.termination.name.lower()
            break
        if board.ply() >= max_plies:
            reason = "max_plies"
            break

        side = "new" if board.turn == new_color else "old"
        engine = ENGINES[side]

        t0 = time.perf_counter()
        try:
            move = engine.get_move(board.copy(), time_limit)
        except Exception as exc:  # engine crashed -> forfeits
            winner = not board.turn
            reason = f"{side}_crashed:{type(exc).__name__}"
            break
        elapsed = time.perf_counter() - t0

        s = stats[side]
        s["time"] += elapsed
        s["moves"] += 1
        s["max"] = max(s["max"], elapsed)
        if elapsed > time_limit:
            s["over"] += 1

        if strict_time and elapsed > time_limit + tolerance:
            winner = not board.turn
            reason = f"{side}_flagged"
            break

        if move is None or move not in board.legal_moves:
            winner = not board.turn
            reason = f"{side}_illegal_move"
            break

        board.push(move)

    if winner is None:
        new_score = 0.5
    else:
        new_score = 1.0 if winner == new_color else 0.0

    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = "Old vs New"
    game.headers["Round"] = str(game_id)
    game.headers["White"] = "new" if new_is_white else "old"
    game.headers["Black"] = "old" if new_is_white else "new"
    if winner == chess.WHITE:
        pgn_result = "1-0"
    elif winner == chess.BLACK:
        pgn_result = "0-1"
    else:
        pgn_result = "1/2-1/2"
    game.headers["Result"] = pgn_result
    game.headers["Termination"] = reason or ""

    return {
        "game_id": game_id,
        "new_is_white": new_is_white,
        "score": new_score,
        "reason": reason,
        "plies": board.ply(),
        "stats": stats,
        "pgn": str(game),
    }


# -----------------------------------------------------------------------------
# Statistics
# -----------------------------------------------------------------------------

def elo_from_score(s: float) -> float:
    s = min(max(s, 1e-6), 1 - 1e-6)
    return -400.0 * math.log10(1.0 / s - 1.0)


def summarize(results):
    n = len(results)
    wins = sum(1 for r in results if r["score"] == 1.0)
    draws = sum(1 for r in results if r["score"] == 0.5)
    losses = n - wins - draws
    if n == 0:
        return None

    score = (wins + 0.5 * draws) / n
    # Trinomial variance of the per-game score.
    var = (wins * (1 - score) ** 2 + draws * (0.5 - score) ** 2
           + losses * (0 - score) ** 2) / n
    se = math.sqrt(var / n)
    lo, hi = score - 1.96 * se, score + 1.96 * se

    # Likelihood of superiority (new better than old), normal approximation.
    decisive_se = se if se > 0 else 1e-9
    los = 0.5 * (1 + math.erf((score - 0.5) / (decisive_se * math.sqrt(2))))

    return {
        "n": n, "wins": wins, "draws": draws, "losses": losses,
        "score": score,
        "elo": elo_from_score(score),
        "elo_lo": elo_from_score(lo),
        "elo_hi": elo_from_score(hi),
        "los": los,
    }


def print_summary(results):
    s = summarize(results)
    if s is None:
        print("No games played.")
        return

    print("\n" + "=" * 60)
    print(f"Games: {s['n']}   NEW: +{s['wins']} ={s['draws']} -{s['losses']}")
    print(f"Score (new): {s['score'] * 100:.1f}%")
    print(f"Elo diff (new - old): {s['elo']:+.0f}  "
          f"[95% CI {s['elo_lo']:+.0f} .. {s['elo_hi']:+.0f}]")
    print(f"Likelihood of superiority: {s['los'] * 100:.1f}%")

    as_white = [r for r in results if r["new_is_white"]]
    as_black = [r for r in results if not r["new_is_white"]]
    for label, group in (("new as White", as_white), ("new as Black", as_black)):
        if group:
            pts = sum(r["score"] for r in group)
            print(f"  {label}: {pts:.1f}/{len(group)}")

    reasons = {}
    for r in results:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    print("Terminations:", ", ".join(f"{k}={v}" for k, v in sorted(reasons.items())))

    for side in ("old", "new"):
        total_t = sum(r["stats"][side]["time"] for r in results)
        total_m = sum(r["stats"][side]["moves"] for r in results)
        over = sum(r["stats"][side]["over"] for r in results)
        mx = max(r["stats"][side]["max"] for r in results)
        avg = total_t / total_m if total_m else 0.0
        print(f"  {side}: avg move {avg:.3f}s, max {mx:.3f}s, "
              f"over-limit moves {over}/{total_m}")
    print("=" * 60)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Old vs new chess engine match")
    ap.add_argument("old", help="path to the OLD engine file")
    ap.add_argument("new", help="path to the NEW engine file")
    ap.add_argument("--games", type=int, default=40,
                    help="total games (rounded up to an even number)")
    ap.add_argument("--time", type=float, default=0.2,
                    help="time_limit (seconds) passed to get_move")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel games; keep below your core count")
    ap.add_argument("--opening-plies", type=int, default=6,
                    help="random opening length in plies")
    ap.add_argument("--max-plies", type=int, default=300,
                    help="adjudicate a draw after this many plies")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--strict-time", action="store_true",
                    help="forfeit a move that exceeds time + tolerance")
    ap.add_argument("--tolerance", type=float, default=0.05,
                    help="seconds of grace for --strict-time")
    ap.add_argument("--pgn", default="match.pgn", help="output PGN file")
    args = ap.parse_args()

    pairs = (args.games + 1) // 2
    tasks = []
    gid = 1
    for p in range(pairs):
        opening = random_opening(args.seed + p, args.opening_plies)
        for new_is_white in (True, False):
            tasks.append((gid, opening, new_is_white, args.time,
                          args.max_plies, args.strict_time, args.tolerance))
            gid += 1

    print(f"Old: {args.old}\nNew: {args.new}")
    print(f"{len(tasks)} games, {args.time}s/move, {args.workers} worker(s)\n")

    results = []
    start = time.time()

    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init_worker,
                  initargs=(os.path.abspath(args.old),
                            os.path.abspath(args.new))) as pool:
        for r in pool.imap_unordered(play_game, tasks):
            results.append(r)
            color = "W" if r["new_is_white"] else "B"
            res = {1.0: "new wins", 0.5: "draw", 0.0: "old wins"}[r["score"]]
            s = summarize(results)
            print(f"[{len(results):>3}/{len(tasks)}] game {r['game_id']:>3} "
                  f"(new={color}) {res:<8} {r['reason']:<22} "
                  f"plies={r['plies']:<3} | running: "
                  f"+{s['wins']} ={s['draws']} -{s['losses']} "
                  f"({s['score'] * 100:.0f}%, {s['elo']:+.0f} Elo)")

    results.sort(key=lambda r: r["game_id"])
    with open(args.pgn, "w") as f:
        for r in results:
            f.write(r["pgn"] + "\n\n")

    print_summary(results)
    print(f"PGN saved to {args.pgn}  (total {time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
