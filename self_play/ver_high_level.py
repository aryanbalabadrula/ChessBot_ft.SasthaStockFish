"""
bot.py - Chess960 bot (pure Python + python-chess, single file, single thread).

Approach
  * Iterative-deepening negamax with PVS, transposition table, check
    extensions, null-move pruning, reverse futility, futility pruning and
    late-move reductions.
  * Move ordering: TT move > good captures (MVV-LVA + SEE) > queen promotions
    > killers > history (with gravity); losing captures go last.
  * Quiescence search with delta pruning, SEE filtering and queen promotions.
  * Hand-written evaluation (material + formula PSTs, tapered), pawn-structure
    cache, safe mobility, rook activity, king safety, passed-pawn activity,
    bishop pair, mop-up, tempo, and a lazy-eval shortcut.
  * All rules (legal moves, checks, draws, castling in Chess960) come from
    python-chess. Rule-sensitive heuristics sit behind the USE_* flags below,
    so they can be switched off in seconds if the finals change the rules.
"""

import math
import time
from itertools import islice
from operator import itemgetter

import chess

# =============================================================================
# CONFIG - rule-sensitive features. Switch off what a rule change invalidates.
# =============================================================================
USE_CHECK_EXT = True    # extend search when in check
USE_RFP = True          # reverse futility pruning
USE_NULL_MOVE = True    # null-move pruning (assumes passing is never good)
USE_LMR = True          # late move reductions
USE_FUTILITY = True     # futility pruning of quiet moves near the leaves
USE_SEE = True          # static exchange evaluation (capture ordering/pruning)
USE_DELTA = True        # delta pruning in quiescence
USE_LAZY_EVAL = True    # skip the expensive eval terms far outside the window

MAX_GAME_PLY = 200      # arena rule: game is drawn at 200 plies
TIME_FRACTION = 0.80    # share of time_limit we plan to use
TIME_RESERVE = 0.06     # seconds always left over (limit - reserve)
SOFT_STOP = 0.60        # do not START a new depth after this share of budget
DEBUG = False

# =============================================================================
# CONSTANTS
# =============================================================================
INF = 1_000_000
MATE = 100_000
MATE_BOUND = MATE - 1000
MAX_PLY = 64
MAX_DEPTH = 64

PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 1, 2, 3, 4, 5, 6
VAL = [0, 100, 320, 330, 500, 900, 0]
SEE_VAL = [0, 100, 320, 330, 500, 900, 20000]
PHASE_WEIGHT = [0, 0, 1, 1, 2, 4, 0]
FULL = chess.BB_ALL

EXACT, LOWER, UPPER = 0, 1, 2
NULL_MOVE = chess.Move.null()

perf_counter = time.perf_counter

try:
    chess.Board()._transposition_key()

    def tkey(board):
        return hash(board._transposition_key())
except Exception:  # pragma: no cover - fallback if the private API changes
    def tkey(board):
        return hash((board.pawns, board.knights, board.bishops, board.rooks,
                     board.queens, board.kings, board.occupied_co[True],
                     board.occupied_co[False], board.turn,
                     board.castling_rights, board.ep_square))


class SearchTimeout(Exception):
    pass


# =============================================================================
# PIECE-SQUARE TABLES (formula based, built once at import)
# =============================================================================
def positional_bonus(pt, file, rank, endgame):
    d = abs(file - 3.5) + abs(rank - 3.5)
    if pt == PAWN:
        if endgame:
            return rank * 12
        centre = 3.5 - abs(file - 3.5)
        return rank * 10 + int(centre * min(rank, 4) * 0.8)
    if pt == KNIGHT:
        return int((7 - d) * 5 * (0.7 if endgame else 1.0))
    if pt == BISHOP:
        return int((7 - d) * 8 * (0.7 if endgame else 1.0))
    if pt == KING:
        if endgame:
            return int((7 - d) * 12)
        return (7 - rank) * 5
    return 0


MG_T = {True: [None] * 7, False: [None] * 7}
EG_T = {True: [None] * 7, False: [None] * 7}
for _pt in range(1, 7):
    for _color in (True, False):
        _sign = 1 if _color else -1
        _mg, _eg = [], []
        for _sq in range(64):
            _o = _sq if _color else _sq ^ 56
            _f, _r = _o & 7, _o >> 3
            _mg.append(_sign * (VAL[_pt] + positional_bonus(_pt, _f, _r, False)))
            _eg.append(_sign * (VAL[_pt] + positional_bonus(_pt, _f, _r, True)))
        MG_T[_color][_pt] = _mg
        EG_T[_color][_pt] = _eg

# =============================================================================
# PRECOMPUTED MASKS
# =============================================================================
PASSED_MASK = {True: [0] * 64, False: [0] * 64}
ADJ_MASK = [0] * 64
KING_ZONE = [0] * 64
KING_FILES = [()] * 64
SHIELD = {True: [0] * 64, False: [0] * 64}

for _sq in range(64):
    _f, _r = _sq & 7, _sq >> 3
    _adj = 0
    for _af in (_f - 1, _f + 1):
        if 0 <= _af < 8:
            _adj |= chess.BB_FILES[_af]
    ADJ_MASK[_sq] = _adj
    for _color in (True, False):
        _m = 0
        for _tf in range(max(0, _f - 1), min(7, _f + 1) + 1):
            _ranks = range(_r + 1, 8) if _color else range(_r - 1, -1, -1)
            for _tr in _ranks:
                _m |= chess.BB_SQUARES[chess.square(_tf, _tr)]
        PASSED_MASK[_color][_sq] = _m
        _sr = _r + 1 if _color else _r - 1
        _s = 0
        if 0 <= _sr < 8:
            for _tf in range(max(0, _f - 1), min(7, _f + 1) + 1):
                _s |= chess.BB_SQUARES[chess.square(_tf, _sr)]
        SHIELD[_color][_sq] = _s
    KING_ZONE[_sq] = chess.BB_SQUARES[_sq] | chess.BB_KING_ATTACKS[_sq]
    KING_FILES[_sq] = tuple(chess.BB_FILES[x]
                            for x in range(max(0, _f - 1), min(7, _f + 1) + 1))

NOT_A = FULL & ~chess.BB_FILE_A
NOT_H = FULL & ~chess.BB_FILE_H
SEVENTH = {True: chess.BB_RANK_7, False: chess.BB_RANK_2}

KING_ATK = chess.BB_KING_ATTACKS
KNIGHT_ATK = chess.BB_KNIGHT_ATTACKS
RANK_ATK = chess.BB_RANK_ATTACKS
FILE_ATK = chess.BB_FILE_ATTACKS
DIAG_ATK = chess.BB_DIAG_ATTACKS
RANK_MASK = chess.BB_RANK_MASKS
FILE_MASK = chess.BB_FILE_MASKS
DIAG_MASK = chess.BB_DIAG_MASKS
PAWN_ATK = chess.BB_PAWN_ATTACKS

# =============================================================================
# EVALUATION
# =============================================================================
PASSED_MG = [0, 0, 5, 10, 20, 35, 60, 0]
PASSED_EG = [0, 0, 10, 20, 40, 70, 120, 0]
ISO_MG, ISO_EG = 12, 15
DOUBLED_MG, DOUBLED_EG = 12, 18
PROTECTED_PAWN = 6

BISHOP_PAIR = 40
TEMPO = 10
LAZY_MARGIN = 300

MOBILITY_WEIGHT = ((KNIGHT, 4), (BISHOP, 4), (ROOK, 2), (QUEEN, 1))
ROOK_OPEN, ROOK_SEMI, ROOK_SEVENTH = 20, 10, 20

BLOCKADE_PENALTY = 15
KING_DIST_WEIGHT = 3
KING_DIST_LIMIT = 12

SHIELD_BONUS = 10
SEMI_OPEN_PEN = 12
OPEN_PEN = 20
SAFETY_PEN = [0, 6, 14, 24, 36, 50, 64, 78, 90, 100, 108, 114, 120]

PAWN_CACHE = {}
EVAL_CACHE = {}
PAWN_CACHE_MAX = 40_000
EVAL_CACHE_MAX = 100_000


def pawn_eval(wp, bp):
    """Pawn structure from the two pawn bitboards only (cached)."""
    key = (wp << 64) | bp
    r = PAWN_CACHE.get(key)
    if r is not None:
        return r

    mg = eg = 0
    wpass = []
    bpass = []

    bb = wp
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        if not (bp & PASSED_MASK[True][sq]):
            rank = sq >> 3
            mg += PASSED_MG[rank]
            eg += PASSED_EG[rank]
            wpass.append(sq)
        if not (wp & ADJ_MASK[sq]):
            mg -= ISO_MG
            eg -= ISO_EG

    bb = bp
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        if not (wp & PASSED_MASK[False][sq]):
            adv = 7 - (sq >> 3)
            mg -= PASSED_MG[adv]
            eg -= PASSED_EG[adv]
            bpass.append(sq)
        if not (bp & ADJ_MASK[sq]):
            mg += ISO_MG
            eg += ISO_EG

    for f in range(8):
        fm = chess.BB_FILES[f]
        wc = (wp & fm).bit_count()
        bc = (bp & fm).bit_count()
        if wc > 1:
            mg -= (wc - 1) * DOUBLED_MG
            eg -= (wc - 1) * DOUBLED_EG
        if bc > 1:
            mg += (bc - 1) * DOUBLED_MG
            eg += (bc - 1) * DOUBLED_EG

    w_att = (((wp & NOT_A) << 7) | ((wp & NOT_H) << 9)) & FULL
    b_att = ((bp & NOT_A) >> 9) | ((bp & NOT_H) >> 7)
    prot = (wp & w_att).bit_count() - (bp & b_att).bit_count()
    mg += PROTECTED_PAWN * prot
    eg += PROTECTED_PAWN * prot

    if len(PAWN_CACHE) > PAWN_CACHE_MAX:
        PAWN_CACHE.clear()
    r = (mg, eg, tuple(wpass), tuple(bpass), w_att, b_att)
    PAWN_CACHE[key] = r
    return r


def king_safety(board, color, own_pawns, enemy_pawns):
    kbb = board.kings & board.occupied_co[color]
    if not kbb:
        return 0
    ksq = (kbb & -kbb).bit_length() - 1
    score = SHIELD_BONUS * (own_pawns & SHIELD[color][ksq]).bit_count()

    for fm in KING_FILES[ksq]:
        if not (own_pawns & fm):
            score -= SEMI_OPEN_PEN
            if not (enemy_pawns & fm):
                score -= OPEN_PEN - SEMI_OPEN_PEN

    enemy = board.occupied_co[not color] & KING_ZONE[ksq]
    if enemy:
        p = ((board.pawns & enemy).bit_count()
             + 2 * (board.knights & enemy).bit_count()
             + 2 * (board.bishops & enemy).bit_count()
             + 3 * (board.rooks & enemy).bit_count()
             + 5 * (board.queens & enemy).bit_count()
             + (board.kings & enemy).bit_count())
        score -= SAFETY_PEN[p if p < 12 else 12]
    return score


def mop_up(board, phase, material):
    winning = chess.WHITE if material > 0 else chess.BLACK
    wk = board.king(winning)
    lk = board.king(not winning)
    if wk is None or lk is None:
        return 0
    edge = max(chess.square_distance(lk, s)
               for s in (chess.D4, chess.E4, chess.D5, chess.E5))
    bonus = edge * 10 + (14 - chess.square_distance(wk, lk)) * 5
    bonus = int(bonus * (24 - min(phase, 24)) / 24)
    bonus = int(bonus * min(1.0, (abs(material) - 400) / 300))
    return bonus if winning == chess.WHITE else -bonus


def base_eval(board):
    """Material + tapered PST. Returns (white-positive score, phase, material)."""
    occ_w = board.occupied_co[True]
    occ_b = board.occupied_co[False]
    pieces = (board.pawns, board.knights, board.bishops,
              board.rooks, board.queens, board.kings)
    mg = eg = phase = material = 0
    for pt in (1, 2, 3, 4, 5, 6):
        bbp = pieces[pt - 1]
        for color, occ in ((True, occ_w), (False, occ_b)):
            bb = bbp & occ
            if not bb:
                continue
            mgt = MG_T[color][pt]
            egt = EG_T[color][pt]
            n = 0
            while bb:
                lsb = bb & -bb
                sq = lsb.bit_length() - 1
                bb ^= lsb
                mg += mgt[sq]
                eg += egt[sq]
                n += 1
            phase += n * PHASE_WEIGHT[pt]
            material += n * VAL[pt] if color else -n * VAL[pt]
    mgp = phase if phase < 24 else 24
    return (mg * mgp + eg * (24 - mgp)) // 24, phase, material


def extras(board, phase, material):
    """Everything beyond material+PST. White-positive."""
    mgp = phase if phase < 24 else 24
    egp = 24 - mgp
    occ_w = board.occupied_co[True]
    occ_b = board.occupied_co[False]
    wp = board.pawns & occ_w
    bp = board.pawns & occ_b

    pmg, peg, wpass, bpass, w_att, b_att = pawn_eval(wp, bp)
    score = (pmg * mgp + peg * egp) // 24

    bishops = board.bishops
    if (bishops & occ_w).bit_count() >= 2:
        score += BISHOP_PAIR
    if (bishops & occ_b).bit_count() >= 2:
        score -= BISHOP_PAIR

    # Safe mobility (not onto own pieces, not onto enemy-pawn-attacked squares).
    attacks = board.attacks_mask
    safe_w = ~(occ_w | b_att)
    safe_b = ~(occ_b | w_att)
    for pt, wgt in MOBILITY_WEIGHT:
        allp = (board.knights, board.bishops, board.rooks, board.queens)[pt - 2]
        bb = allp & occ_w
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            score += wgt * (attacks(sq) & safe_w).bit_count()
        bb = allp & occ_b
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            score -= wgt * (attacks(sq) & safe_b).bit_count()

    # Rook activity.
    rooks = board.rooks
    bb = rooks & occ_w
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        fm = chess.BB_FILES[sq & 7]
        if not (wp & fm):
            score += ROOK_OPEN if not (bp & fm) else ROOK_SEMI
        if (sq >> 3) == 6:
            score += ROOK_SEVENTH
    bb = rooks & occ_b
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        fm = chess.BB_FILES[sq & 7]
        if not (bp & fm):
            score -= ROOK_OPEN if not (wp & fm) else ROOK_SEMI
        if (sq >> 3) == 1:
            score -= ROOK_SEVENTH

    # Passed-pawn activity: blockade and king proximity (endgame weighted).
    if wpass or bpass:
        wkb = board.kings & occ_w
        bkb = board.kings & occ_b
        if wkb and bkb:
            wk = (wkb & -wkb).bit_length() - 1
            bk = (bkb & -bkb).bit_length() - 1
            occupied = board.occupied
            sd = chess.square_distance
            for sq in wpass:
                if (occupied >> (sq + 8)) & 1:
                    score -= BLOCKADE_PENALTY
                promo = 56 + (sq & 7)
                adv = sd(bk, promo) - sd(wk, promo)
                adv = max(-KING_DIST_LIMIT, min(KING_DIST_LIMIT, adv))
                score += adv * KING_DIST_WEIGHT * egp // 24
            for sq in bpass:
                if (occupied >> (sq - 8)) & 1:
                    score += BLOCKADE_PENALTY
                promo = sq & 7
                adv = sd(wk, promo) - sd(bk, promo)
                adv = max(-KING_DIST_LIMIT, min(KING_DIST_LIMIT, adv))
                score -= adv * KING_DIST_WEIGHT * egp // 24

    if mgp >= 8:
        ks = king_safety(board, True, wp, bp) - king_safety(board, False, bp, wp)
        score += ks * mgp // 24

    if (material > 400 or material < -400) and phase < 24:
        score += mop_up(board, phase, material)

    return score


def evaluate(board):
    """Full white-positive evaluation (no tempo)."""
    base, phase, material = base_eval(board)
    return base + extras(board, phase, material)


def side_eval(board, alpha=-INF, beta=INF, key=None):
    """Evaluation from the side to move's point of view, with caching and a
    lazy shortcut when material+PST alone is far outside the (alpha, beta)."""
    if key is None:
        key = tkey(board)
    turn = board.turn
    v = EVAL_CACHE.get(key)
    if v is None:
        base, phase, material = base_eval(board)
        if USE_LAZY_EVAL:
            b = base if turn else -base
            if b + LAZY_MARGIN <= alpha or b - LAZY_MARGIN >= beta:
                return b + TEMPO
        v = base + extras(board, phase, material)
        if len(EVAL_CACHE) > EVAL_CACHE_MAX:
            EVAL_CACHE.clear()
        EVAL_CACHE[key] = v
    return (v if turn else -v) + TEMPO


# =============================================================================
# SEARCH STATE
# =============================================================================
TT = {}
TT_MAX = 150_000
AGE = 0
KILLERS = [[-1, -1] for _ in range(MAX_PLY + 2)]
HISTORY = [0] * 8192
MAX_HIST = 16000
NODES = 0
DEADLINE = 0.0

LMR = [[0] * 64 for _ in range(64)]
for _d in range(1, 64):
    for _i in range(1, 64):
        LMR[_d][_i] = int(0.75 + math.log(_d) * math.log(_i) / 2.25)


def new_search_state():
    global NODES, AGE, KILLERS, HISTORY
    NODES = 0
    AGE = (AGE + 1) & 127
    KILLERS = [[-1, -1] for _ in range(MAX_PLY + 2)]
    HISTORY = [h // 2 for h in HISTORY]


def tt_store(key, depth, score, bound, code, ply):
    if score > MATE_BOUND:
        score += ply
    elif score < -MATE_BOUND:
        score -= ply
    old = TT.get(key)
    if old is not None:
        if code < 0:
            code = old[3]
        if old[4] == AGE and old[0] > depth:
            return
    elif len(TT) >= TT_MAX:
        for k in list(islice(TT, TT_MAX // 3)):
            del TT[k]
    TT[key] = (depth, score, bound, code, AGE)


# =============================================================================
# STATIC EXCHANGE EVALUATION
# =============================================================================
def _attackers(board, sq, occ):
    qr = board.queens | board.rooks
    qb = board.queens | board.bishops
    return ((KING_ATK[sq] & board.kings)
            | (KNIGHT_ATK[sq] & board.knights)
            | (RANK_ATK[sq][RANK_MASK[sq] & occ] & qr)
            | (FILE_ATK[sq][FILE_MASK[sq] & occ] & qr)
            | (DIAG_ATK[sq][DIAG_MASK[sq] & occ] & qb)
            | (PAWN_ATK[False][sq] & board.pawns & board.occupied_co[True])
            | (PAWN_ATK[True][sq] & board.pawns & board.occupied_co[False])) & occ


def see(board, move):
    """Static exchange evaluation of a capture (centipawns, mover's view)."""
    to = move.to_square
    frm = move.from_square
    a_piece = board.piece_type_at(frm)
    victim = board.piece_type_at(to)
    occ = board.occupied
    if victim is None:  # en passant
        victim = PAWN
        occ ^= chess.BB_SQUARES[to - 8 if board.turn else to + 8]
    gain = [0] * 32
    gain[0] = SEE_VAL[victim]
    from_set = chess.BB_SQUARES[frm]
    occ ^= from_set
    att = _attackers(board, to, occ)
    white = board.occupied_co[True]
    black = board.occupied_co[False]
    bbs = (0, board.pawns, board.knights, board.bishops,
           board.rooks, board.queens, board.kings)
    side = board.turn
    d = 0
    while True:
        d += 1
        gain[d] = SEE_VAL[a_piece] - gain[d - 1]
        if max(-gain[d - 1], gain[d]) < 0:
            break
        side = not side
        mine = att & (white if side else black)
        if not mine:
            break
        sel = 0
        pt = 1
        while pt <= 6:
            sel = mine & bbs[pt]
            if sel:
                break
            pt += 1
        if pt == KING and (att & (black if side else white)):
            break  # king cannot capture into a defended square
        from_set = sel & -sel
        occ ^= from_set
        att = _attackers(board, to, occ)
        a_piece = pt
    d -= 1
    while d:
        gain[d - 1] = -max(-gain[d - 1], gain[d])
        d -= 1
    return gain[0]


# =============================================================================
# MOVE ORDERING
# =============================================================================
def order_moves(board, moves, tt_code, ply):
    """Return [(score, move, is_quiet)] (unsorted)."""
    turn = board.turn
    opp_occ = board.occupied_co[not turn]
    ep = board.ep_square
    hbase = 0 if turn else 4096
    if ply < MAX_PLY:
        k0, k1 = KILLERS[ply]
    else:
        k0 = k1 = -1
    ptype = board.piece_type_at
    hist = HISTORY
    out = []
    for m in moves:
        frm = m.from_square
        to = m.to_square
        promo = m.promotion
        code = (frm << 6) | to
        if promo:
            code |= promo << 12
        cap = (opp_occ >> to) & 1
        victim = att = 0
        if cap:
            victim = ptype(to)
            att = ptype(frm)
        elif ep is not None and to == ep and ptype(frm) == PAWN:
            cap = 1
            victim = att = PAWN
        if cap or promo:
            q = False
            if promo:
                s = 3_000_000 if promo == QUEEN else -2_000_000
                if cap:
                    s += 16 * SEE_VAL[victim]
            else:
                vv = SEE_VAL[victim]
                av = SEE_VAL[att]
                s = 2_000_000 + 16 * vv - av
                if USE_SEE and av > vv and see(board, m) < 0:
                    s -= 3_000_000
        else:
            q = True
            if code == k0:
                s = 900_000
            elif code == k1:
                s = 800_000
            else:
                s = hist[hbase + (frm << 6) + to]
        if code == tt_code:
            s = 10_000_000
        out.append((s, m, q))
    return out


# =============================================================================
# QUIESCENCE
# =============================================================================
Q_CHECK_LIMIT = 10


def quiesce(board, alpha, beta, ply, qply, in_check=None):
    global NODES
    NODES += 1
    if not (NODES & 15) and perf_counter() > DEADLINE:
        raise SearchTimeout
    if in_check is None:
        in_check = board.is_check()

    if in_check:
        if qply >= Q_CHECK_LIMIT:
            return side_eval(board)
        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply
        scored = order_moves(board, moves, -1, ply)
        scored.sort(key=itemgetter(0), reverse=True)
        best = -INF
        for _s, move, _q in scored:
            board.push(move)
            score = -quiesce(board, -beta, -alpha, ply + 1, qply + 1)
            board.pop()
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if score >= beta:
                        break
        return best

    stand = side_eval(board, alpha, beta)
    best = stand
    if best >= beta:
        return best
    if best > alpha:
        alpha = best

    turn = board.turn
    opp_occ = board.occupied_co[not turn]
    ptype = board.piece_type_at
    cands = []
    for m in board.generate_legal_captures():
        promo = m.promotion
        if promo and promo != QUEEN:
            continue
        to = m.to_square
        att = ptype(m.from_square)
        victim = ptype(to) if (opp_occ >> to) & 1 else PAWN
        vv = SEE_VAL[victim]
        if USE_DELTA and not promo and stand + vv + 200 <= alpha:
            continue
        if USE_SEE and not promo and SEE_VAL[att] > vv and see(board, m) < 0:
            continue
        cands.append((16 * vv - SEE_VAL[att] + (5000 if promo else 0), m))

    if board.pawns & board.occupied_co[turn] & SEVENTH[turn]:
        for m in board.generate_legal_moves(
                from_mask=board.pawns & board.occupied_co[turn] & SEVENTH[turn]):
            if m.promotion == QUEEN and not (opp_occ >> m.to_square) & 1:
                cands.append((10_000, m))

    cands.sort(key=itemgetter(0), reverse=True)
    for _s, move in cands:
        board.push(move)
        score = -quiesce(board, -beta, -alpha, ply + 1, qply + 1)
        board.pop()
        if score > best:
            best = score
            if score > alpha:
                alpha = score
                if score >= beta:
                    break
    return best


# =============================================================================
# MAIN SEARCH
# =============================================================================
def negamax(board, depth, alpha, beta, ply, do_null=True, in_check=None):
    global NODES
    NODES += 1
    if not (NODES & 15) and perf_counter() > DEADLINE:
        raise SearchTimeout
    if in_check is None:
        in_check = board.is_check()

    # Draws (checkmate takes priority over the 50-move / 200-ply rules).
    if board.halfmove_clock >= 100 or board.ply() >= MAX_GAME_PLY:
        if in_check and not any(board.legal_moves):
            return -MATE + ply
        return 0
    if board.halfmove_clock >= 4 and board.is_repetition(2):
        return 0
    if board.occupied.bit_count() <= 4 and board.is_insufficient_material():
        return 0
    if ply >= MAX_PLY:
        return side_eval(board)

    if in_check and USE_CHECK_EXT:
        depth += 1
    if depth <= 0:
        return quiesce(board, alpha, beta, ply, 0, in_check)

    key = tkey(board)
    pv = beta - alpha > 1
    tt_code = -1
    entry = TT.get(key)
    if entry is not None:
        e_depth, e_score, e_bound, tt_code, _age = entry
        if e_depth >= depth and not pv:
            if e_score > MATE_BOUND:
                e_score -= ply
            elif e_score < -MATE_BOUND:
                e_score += ply
            if (e_bound == EXACT
                    or (e_bound == LOWER and e_score >= beta)
                    or (e_bound == UPPER and e_score <= alpha)):
                return e_score

    # Static-eval based pruning (never in check, never in PV nodes).
    static = None
    if not in_check and not pv:
        static = side_eval(board, alpha, beta, key)
        if USE_RFP and depth <= 3 and static - 100 * depth >= beta:
            return static - 100 * depth
        if (USE_NULL_MOVE and do_null and depth >= 3 and static >= beta
                and board.occupied_co[board.turn] & ~(board.pawns | board.kings)):
            r = 2 + (depth > 5)
            board.push(NULL_MOVE)
            s = -negamax(board, depth - 1 - r, -beta, -beta + 1, ply + 1,
                         False, False)
            board.pop()
            if s >= beta:
                return beta if s >= MATE_BOUND else s

    moves = list(board.legal_moves)
    if not moves:
        return -MATE + ply if in_check else 0
    scored = order_moves(board, moves, tt_code, ply)
    scored.sort(key=itemgetter(0), reverse=True)

    futile = (USE_FUTILITY and static is not None and depth <= 2
              and abs(alpha) < MATE_BOUND and static + 180 * depth <= alpha)

    alpha_og = alpha
    best = -INF
    best_code = -1
    hbase = 0 if board.turn else 4096
    tried = []

    for i in range(len(scored)):
        s, move, q = scored[i]
        reducible = q and s < 700_000
        board.push(move)
        gc = board.is_check()
        if futile and i and reducible and not gc:
            board.pop()
            continue
        nd = depth - 1
        if i == 0:
            score = -negamax(board, nd, -beta, -alpha, ply + 1, True, gc)
        else:
            r = 0
            if USE_LMR and depth >= 3 and i >= 3 and reducible and not in_check and not gc:
                r = LMR[depth if depth < 63 else 63][i if i < 63 else 63]
                if r > nd - 1:
                    r = nd - 1
            score = -negamax(board, nd - r, -alpha - 1, -alpha, ply + 1, True, gc)
            if r and score > alpha:
                score = -negamax(board, nd, -alpha - 1, -alpha, ply + 1, True, gc)
            if alpha < score < beta:
                score = -negamax(board, nd, -beta, -alpha, ply + 1, True, gc)
        board.pop()

        if score > best:
            best = score
            if score > alpha:
                alpha = score
                best_code = (move.from_square << 6) | move.to_square
                if move.promotion:
                    best_code |= move.promotion << 12
                if alpha >= beta:
                    if q:
                        code = (move.from_square << 6) | move.to_square
                        if ply < MAX_PLY:
                            kl = KILLERS[ply]
                            if kl[0] != code:
                                kl[1] = kl[0]
                                kl[0] = code
                        bonus = depth * depth
                        if bonus > 400:
                            bonus = 400
                        hi = hbase + code
                        h = HISTORY[hi]
                        HISTORY[hi] = h + bonus - h * bonus // MAX_HIST
                        for t in tried:
                            h = HISTORY[t]
                            HISTORY[t] = h - bonus - h * bonus // MAX_HIST
                    break
        if q:
            tried.append(hbase + (move.from_square << 6) + move.to_square)

    if best >= beta:
        bound = LOWER
    elif best > alpha_og:
        bound = EXACT
    else:
        bound = UPPER
    tt_store(key, depth, best, bound, best_code, ply)
    return best


# =============================================================================
# ROOT / ITERATIVE DEEPENING
# =============================================================================
def search_root(board, legal, start, budget):
    start_len = len(board.move_stack)
    entry = TT.get(tkey(board))
    tt_code = entry[3] if entry is not None else -1
    scored = order_moves(board, legal, tt_code, 0)
    scored.sort(key=itemgetter(0), reverse=True)
    moves = [m for _s, m, _q in scored]

    best_move = moves[0]
    best_score = 0
    try:
        for depth in range(1, MAX_DEPTH + 1):
            alpha = -INF
            beta = INF
            for idx, move in enumerate(moves):
                board.push(move)
                gc = board.is_check()
                if idx == 0:
                    score = -negamax(board, depth - 1, -beta, -alpha, 1, True, gc)
                else:
                    score = -negamax(board, depth - 1, -alpha - 1, -alpha, 1, True, gc)
                    if score > alpha:
                        # Already proven better than every earlier root move:
                        # safe to adopt even if the re-search times out.
                        best_move = move
                        score = -negamax(board, depth - 1, -beta, -alpha, 1, True, gc)
                board.pop()
                if idx == 0 or score > alpha:
                    alpha = score
                    best_move = move
                    best_score = score
            moves.remove(best_move)
            moves.insert(0, best_move)

            if DEBUG:
                print(depth, best_score, NODES, best_move,
                      round(perf_counter() - start, 3))
            if best_score > MATE_BOUND:
                break
            if perf_counter() - start > SOFT_STOP * budget:
                break
    except SearchTimeout:
        pass
    finally:
        while len(board.move_stack) > start_len:
            board.pop()
    return best_move


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    global DEADLINE
    start = perf_counter()
    legal = list(board.legal_moves)
    if not legal:
        return chess.Move.null()
    if len(legal) == 1:
        return legal[0]

    budget = max(0.02, min(time_limit * TIME_FRACTION, time_limit - TIME_RESERVE))
    DEADLINE = start + budget
    new_search_state()

    move = None
    try:
        move = search_root(board, legal, start, budget)
    except Exception:
        move = None
    if move is None or move not in legal:
        try:
            sc = order_moves(board, legal, -1, 0)
            move = max(sc, key=itemgetter(0))[1]
        except Exception:
            move = legal[0]
    return move
