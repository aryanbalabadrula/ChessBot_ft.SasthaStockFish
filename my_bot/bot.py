import random
import time
import math

import chess


# =============================================================================
# SECTION 0: SHARED CONSTANTS
# =============================================================================


PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

MATE_SCORE = 100000

PIECE_TYPES = [
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING
]

MG_VALUE = [PIECE_VALUES[p] for p in PIECE_TYPES]
EG_VALUE = [PIECE_VALUES[p] for p in PIECE_TYPES]

# Maximum phase = 24
PHASE_WEIGHT = [0, 0, 1, 1, 2, 4, 0]

# Feature switches. If the finals change the rules, turn off whatever
# assumes standard chess (all of these rest on "passing / quiet moves /
# small captures are not decisive").
USE_NULL_MOVE = True     # null-move pruning
USE_LMR = True           # late move reductions
USE_DELTA = True         # delta pruning in quiescence
USE_PAWN_CACHE = True    # pawn-structure cache (pure speed, rule independent)
# [ADDED] new switches for the latest changes
USE_RFP = True           # reverse futility pruning (assumes standard material)
USE_QPRUNE = True        # skip clearly losing captures in quiescence
USE_CHECK_EXT = True     # extend search by 1 ply when in check
TEMPO_BONUS = 10         # small bonus for the side to move (0 to disable)

# Arena rule: the game is drawn after 200 plies (half-moves).
MAX_GAME_PLY = 200


# =============================================================================
# SECTION 1: PIECE-SQUARE TABLES
# =============================================================================

def positional_bonus(piece_type, file, rank, endgame=False):

    center_distance = abs(file - 3.5) + abs(rank - 3.5)

    if piece_type == chess.PAWN:
        return rank * (12 if endgame else 10)

    elif piece_type == chess.KNIGHT:
        bonus = (7 - center_distance) * 5
        return int(bonus * (0.7 if endgame else 1.0))

    elif piece_type == chess.BISHOP:
        bonus = (7 - center_distance) * 8
        return int(bonus * (0.7 if endgame else 1.0))

    elif piece_type == chess.KING:
        if endgame:
            return int((7 - center_distance) * 12)

        return (7 - rank) * 5

    return 0


# Generate PSTs from White's perspective.
MG_PST = [
    [
        positional_bonus(
            piece,
            chess.square_file(sq),
            chess.square_rank(sq),
            False
        )
        for sq in range(64)
    ]
    for piece in PIECE_TYPES
]

EG_PST = [
    [
        positional_bonus(
            piece,
            chess.square_file(sq),
            chess.square_rank(sq),
            True
        )
        for sq in range(64)
    ]
    for piece in PIECE_TYPES
]


# Build signed tables once at import time.
def _build_tables():

    mg_table = {}
    eg_table = {}

    for i, piece in enumerate(PIECE_TYPES):

        for color in (chess.WHITE, chess.BLACK):

            sign = 1 if color == chess.WHITE else -1

            mg_values = []
            eg_values = []

            for sq in range(64):

                oriented_sq = sq if color == chess.WHITE else sq ^ 56

                mg_values.append(
                    sign * (MG_VALUE[i] + MG_PST[i][oriented_sq])
                )

                eg_values.append(
                    sign * (EG_VALUE[i] + EG_PST[i][oriented_sq])
                )

            mg_table[(color, piece)] = mg_values
            eg_table[(color, piece)] = eg_values

    return mg_table, eg_table


MG_TABLE, EG_TABLE = _build_tables()


# =============================================================================
# SECTION 2: PRECOMPUTED PAWN MASKS
# =============================================================================

# PASSED_PAWN_MASK[color][square]:
# All squares ahead of the pawn on its own file and adjacent files.
#
# A pawn is passed if there are no enemy pawns in this mask.

PASSED_PAWN_MASK = {
    chess.WHITE: [0] * 64,
    chess.BLACK: [0] * 64
}

# ADJACENT_FILE_MASK[square]:
# All squares on the files immediately to the left and right.
#
# A pawn is isolated if no friendly pawn exists in this mask.

ADJACENT_FILE_MASK = [0] * 64


def _build_pawn_masks():

    for sq in range(64):

        file = chess.square_file(sq)
        rank = chess.square_rank(sq)

        # Adjacent-file mask for isolated pawn detection.
        adjacent_mask = 0

        for adjacent_file in (file - 1, file + 1):

            if 0 <= adjacent_file < 8:
                adjacent_mask |= chess.BB_FILES[adjacent_file]

        ADJACENT_FILE_MASK[sq] = adjacent_mask

        # Passed-pawn masks for both colors.
        for color in (chess.WHITE, chess.BLACK):

            passed_mask = 0

            for target_file in range(max(0, file - 1),
                                     min(7, file + 1) + 1):

                if color == chess.WHITE:
                    target_ranks = range(rank + 1, 8)
                else:
                    target_ranks = range(rank - 1, -1, -1)

                for target_rank in target_ranks:
                    target_sq = chess.square(target_file, target_rank)
                    passed_mask |= chess.BB_SQUARES[target_sq]

            PASSED_PAWN_MASK[color][sq] = passed_mask


_build_pawn_masks()

# King square + all eight adjacent squares.
# Precomputed once instead of constructing SquareSets during evaluation.

KING_ZONE_MASK = [
    chess.BB_SQUARES[sq] | chess.BB_KING_ATTACKS[sq]
    for sq in range(64)
]


# =============================================================================
# SECTION 3: PAWN EVALUATION
# =============================================================================

# [CHANGED] stronger passed-pawn bonuses (was [0, 0, 5, 10, 20, 35, 60, 0])
PASSED_PAWN_BONUS = [0, 0, 10, 20, 40, 70, 120, 0]

ISOLATED_PAWN_PENALTY = 12
DOUBLED_PAWN_PENALTY = 12


def passed_pawn_bonus(board: chess.Board) -> int:

    score = 0

    white_pawns = board.pieces(chess.PAWN, chess.WHITE).mask
    black_pawns = board.pieces(chess.PAWN, chess.BLACK).mask

    # White passed pawns.
    pawns = white_pawns

    while pawns:
        lsb = pawns & -pawns
        sq = lsb.bit_length() - 1
        pawns ^= lsb

        # No enemy pawn ahead on the same or adjacent files.
        if (black_pawns & PASSED_PAWN_MASK[chess.WHITE][sq]) == 0:

            rank = chess.square_rank(sq)
            score += PASSED_PAWN_BONUS[rank]

    # Black passed pawns.
    pawns = black_pawns

    while pawns:

        lsb = pawns & -pawns
        sq = lsb.bit_length() - 1
        pawns ^= lsb

        if (white_pawns & PASSED_PAWN_MASK[chess.BLACK][sq]) == 0:

            advancement = 7 - chess.square_rank(sq)
            score -= PASSED_PAWN_BONUS[advancement]

    return score


def isolated_pawn_penalty(board: chess.Board) -> int:

    score = 0

    white_pawns = board.pieces(chess.PAWN, chess.WHITE).mask
    black_pawns = board.pieces(chess.PAWN, chess.BLACK).mask

    # White isolated pawns.
    pawns = white_pawns

    while pawns:

        lsb = pawns & -pawns
        sq = lsb.bit_length() - 1
        pawns ^= lsb

        if (white_pawns & ADJACENT_FILE_MASK[sq]) == 0:
            score -= ISOLATED_PAWN_PENALTY

    # Black isolated pawns.
    pawns = black_pawns

    while pawns:

        lsb = pawns & -pawns
        sq = lsb.bit_length() - 1
        pawns ^= lsb

        if (black_pawns & ADJACENT_FILE_MASK[sq]) == 0:
            score += ISOLATED_PAWN_PENALTY

    return score


def doubled_pawn_penalty(board: chess.Board) -> int:

    score = 0

    white_pawns = board.pieces(chess.PAWN, chess.WHITE).mask
    black_pawns = board.pieces(chess.PAWN, chess.BLACK).mask

    for file in range(8):

        file_mask = chess.BB_FILES[file]

        white_count = (white_pawns & file_mask).bit_count()
        black_count = (black_pawns & file_mask).bit_count()

        # Penalise every pawn beyond the first on a file.
        if white_count > 1:
            score -= (white_count - 1) * DOUBLED_PAWN_PENALTY

        if black_count > 1:
            score += (black_count - 1) * DOUBLED_PAWN_PENALTY

    return score


# Pawn-structure cache.
# passed_pawn_bonus, isolated_pawn_penalty and doubled_pawn_penalty depend ONLY
# on where the pawns are, so we remember the combined score for each
# (white pawns, black pawns) pair and skip recomputing it.
PAWN_CACHE = {}
PAWN_CACHE_MAX = 50000


def pawn_structure_score(board: chess.Board) -> int:

    if not USE_PAWN_CACHE:
        return (passed_pawn_bonus(board)
                + isolated_pawn_penalty(board)
                + doubled_pawn_penalty(board))

    key = (board.pieces(chess.PAWN, chess.WHITE).mask,
           board.pieces(chess.PAWN, chess.BLACK).mask)

    score = PAWN_CACHE.get(key)

    if score is None:
        score = (passed_pawn_bonus(board)
                 + isolated_pawn_penalty(board)
                 + doubled_pawn_penalty(board))

        if len(PAWN_CACHE) > PAWN_CACHE_MAX:
            PAWN_CACHE.clear()

        PAWN_CACHE[key] = score

    return score


# =============================================================================
# SECTION 3B: MOBILITY, ROOK ACTIVITY AND PASSED-PAWN ACTIVITY
# =============================================================================

MOBILITY_WEIGHT = {
    chess.KNIGHT: 4,
    chess.BISHOP: 4,
    chess.ROOK: 2,
    chess.QUEEN: 1,
}

ROOK_OPEN_FILE_BONUS = 20
ROOK_SEMI_OPEN_FILE_BONUS = 10
ROOK_SEVENTH_RANK_BONUS = 20

PASSED_PAWN_BLOCKADE_PENALTY = 15
PASSED_PAWN_KING_DISTANCE_WEIGHT = 3
PASSED_PAWN_KING_DISTANCE_LIMIT = 12


def mobility_bonus(board: chess.Board) -> int:
    """Reward pieces for the number of squares they can potentially reach.

    This counts attacked squares excluding friendly-occupied squares. It is
    intentionally pseudo-legal: pinned pieces may receive some extra credit.
    """
    score = 0

    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color == chess.WHITE else -1
        own_occupied = board.occupied_co[color]

        for piece_type, weight in MOBILITY_WEIGHT.items():
            for sq in board.pieces(piece_type, color):
                attacks = board.attacks_mask(sq)
                mobility = (attacks & ~own_occupied).bit_count()
                score += sign * mobility * weight

    return score


def rook_activity_bonus(board: chess.Board) -> int:
    """Reward rooks on open/semi-open files and on the seventh rank."""
    score = 0

    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color == chess.WHITE else -1
        own_pawns = board.pieces(chess.PAWN, color).mask
        enemy_pawns = board.pieces(chess.PAWN, not color).mask

        for sq in board.pieces(chess.ROOK, color):
            file_mask = chess.BB_FILES[chess.square_file(sq)]
            own_on_file = own_pawns & file_mask
            enemy_on_file = enemy_pawns & file_mask

            if not own_on_file and not enemy_on_file:
                score += sign * ROOK_OPEN_FILE_BONUS
            elif not own_on_file:
                score += sign * ROOK_SEMI_OPEN_FILE_BONUS

            rank = chess.square_rank(sq)
            if ((color == chess.WHITE and rank == 6) or
                    (color == chess.BLACK and rank == 1)):
                score += sign * ROOK_SEVENTH_RANK_BONUS

    return score


def passed_pawn_activity_bonus(board: chess.Board) -> int:
    """Refine passed-pawn value using blockade and king proximity."""
    score = 0

    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color == chess.WHITE else -1
        own_pawns = board.pieces(chess.PAWN, color).mask
        enemy_pawns = board.pieces(chess.PAWN, not color).mask

        own_king = board.king(color)
        enemy_king = board.king(not color)
        if own_king is None or enemy_king is None:
            continue

        pawns = own_pawns
        while pawns:
            lsb = pawns & -pawns
            sq = lsb.bit_length() - 1
            pawns ^= lsb

            # Only passed pawns receive these additional terms.
            if enemy_pawns & PASSED_PAWN_MASK[color][sq]:
                continue

            file_idx = chess.square_file(sq)
            rank = chess.square_rank(sq)
            front_rank = rank + 1 if color == chess.WHITE else rank - 1

            # A piece immediately in front makes the passer harder to advance.
            if 0 <= front_rank < 8:
                front_sq = chess.square(file_idx, front_rank)
                if board.piece_at(front_sq) is not None:
                    score -= sign * PASSED_PAWN_BLOCKADE_PENALTY

            promotion_rank = 7 if color == chess.WHITE else 0
            promotion_sq = chess.square(file_idx, promotion_rank)
            own_distance = chess.square_distance(own_king, promotion_sq)
            enemy_distance = chess.square_distance(enemy_king, promotion_sq)

            king_advantage = enemy_distance - own_distance
            king_bonus = max(
                -PASSED_PAWN_KING_DISTANCE_LIMIT,
                min(PASSED_PAWN_KING_DISTANCE_LIMIT, king_advantage)
            ) * PASSED_PAWN_KING_DISTANCE_WEIGHT

            score += sign * king_bonus

    return score


# =============================================================================
# SECTION 4: KING SAFETY
# =============================================================================

PAWN_SHIELD_BONUS = 10

SEMI_OPEN_FILE_PENALTY = 12
OPEN_FILE_PENALTY = 20

KING_ATTACK_WEIGHT = {
    chess.PAWN: 1,
    chess.KNIGHT: 2,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 5,
    chess.KING: 1,
}

KING_ATTACK_PENALTY = 8
MAX_KING_ATTACK_PENALTY = 100


def king_safety_for_color(board: chess.Board, color: chess.Color) -> int:

    king_sq = board.king(color)

    if king_sq is None:
        return 0

    enemy_color = not color

    king_file = chess.square_file(king_sq)
    king_rank = chess.square_rank(king_sq)

    own_pawns = board.pieces(chess.PAWN, color).mask
    enemy_pawns = board.pieces(chess.PAWN, enemy_color).mask

    score = 0

    # 1. Pawn shield
    shield_rank = king_rank + 1 if color == chess.WHITE else king_rank - 1

    if 0 <= shield_rank < 8:

        for file in range(max(0, king_file - 1),
                          min(7, king_file + 1) + 1):

            shield_sq = chess.square(file, shield_rank)

            if own_pawns & chess.BB_SQUARES[shield_sq]:
                score += PAWN_SHIELD_BONUS

    # 2. Open and semi-open files near the king
    for file in range(max(0, king_file - 1),
                      min(7, king_file + 1) + 1):

        file_mask = chess.BB_FILES[file]

        has_own_pawn = bool(own_pawns & file_mask)
        has_enemy_pawn = bool(enemy_pawns & file_mask)

        if not has_own_pawn:

            score -= SEMI_OPEN_FILE_PENALTY

            if not has_enemy_pawn:
                score -= (OPEN_FILE_PENALTY - SEMI_OPEN_FILE_PENALTY)

    # 3. Enemy pieces inside the king zone (cheap approximation)
    zone = KING_ZONE_MASK[king_sq]

    attack_pressure = 0

    for piece_type, weight in KING_ATTACK_WEIGHT.items():

        enemy_pieces = board.pieces(piece_type, enemy_color).mask

        count = (enemy_pieces & zone).bit_count()

        attack_pressure += count * weight

    attack_penalty = min(
        attack_pressure * KING_ATTACK_PENALTY,
        MAX_KING_ATTACK_PENALTY
    )

    score -= attack_penalty

    return score


BISHOP_PAIR_BONUS = 40


def bishop_pair_bonus(board: chess.Board) -> int:

    score = 0

    white_bishops = len(board.pieces(chess.BISHOP, chess.WHITE))
    black_bishops = len(board.pieces(chess.BISHOP, chess.BLACK))

    if white_bishops >= 2:
        score += BISHOP_PAIR_BONUS

    if black_bishops >= 2:
        score -= BISHOP_PAIR_BONUS

    return score


def king_safety_bonus(board: chess.Board, mg_phase: int) -> int:

    # King safety matters much less in the endgame.
    if mg_phase < 8:
        return 0

    white_safety = king_safety_for_color(board, chess.WHITE)
    black_safety = king_safety_for_color(board, chess.BLACK)

    phase_factor = mg_phase / 24

    return int((white_safety - black_safety) * phase_factor)


# =============================================================================
# SECTION 5: MOP-UP BONUS
# =============================================================================

def mop_up_bonus(board: chess.Board, phase: int, material: int) -> int:

    advantage = abs(material)

    # Start activating after a 400-point material advantage.
    if advantage <= 400:
        return 0

    winning_color = chess.WHITE if material > 0 else chess.BLACK
    losing_color = not winning_color

    winning_king = board.king(winning_color)
    losing_king = board.king(losing_color)

    if winning_king is None or losing_king is None:
        return 0

    center_squares = [
        chess.D4, chess.E4,
        chess.D5, chess.E5
    ]

    edge_distance = max(
        chess.square_distance(losing_king, sq)
        for sq in center_squares
    )

    king_distance = chess.square_distance(
        winning_king, losing_king
    )

    edge_bonus = edge_distance * 10
    king_bonus = (14 - king_distance) * 5

    bonus = edge_bonus + king_bonus

    # Fade in as the position enters the endgame.
    endgame_factor = (24 - min(phase, 24)) / 24
    bonus = int(bonus * endgame_factor)

    # Gradually activate between 400 and 700 material advantage.
    material_factor = min(1.0, (advantage - 400) / 300)
    bonus = int(bonus * material_factor)

    return bonus if winning_color == chess.WHITE else -bonus


# =============================================================================
# SECTION 6: EVALUATION FUNCTION
# =============================================================================

def evaluate(board: chess.Board) -> int:

    mg = 0
    eg = 0
    phase = 0
    material = 0

    # One board scan for material, PSTs and phase.
    for sq, piece in board.piece_map().items():

        key = (piece.color, piece.piece_type)

        mg += MG_TABLE[key][sq]
        eg += EG_TABLE[key][sq]

        phase += PHASE_WEIGHT[piece.piece_type]

        value = PIECE_VALUES[piece.piece_type]

        if piece.color == chess.WHITE:
            material += value
        else:
            material -= value

    mg_phase = min(phase, 24)
    eg_phase = 24 - mg_phase

    score = int(
        (mg * mg_phase + eg * eg_phase) / 24
    )

    # Mop-up bonus.
    score += mop_up_bonus(board, phase, material)

    # Bishop pair.
    score += bishop_pair_bonus(board)

    # Pawn structure (cached).
    score += pawn_structure_score(board)
    score += passed_pawn_activity_bonus(board)

    # Piece activity.
    score += mobility_bonus(board)
    score += rook_activity_bonus(board)

    # King safety.
    score += king_safety_bonus(board, mg_phase)

    return score


# =============================================================================
# SECTION 7: SEARCH
#
# CONTRACT with evaluation:
#   evaluate(board) is ALWAYS White-positive.
#   Search is negamax, so every leaf and every quiescence stand-pat uses
#   side_eval(): "good for the side to move = positive".
# Rules: take moves ONLY from board.legal_moves. Every push() needs a pop(),
# including on cutoffs and timeouts.
# =============================================================================

MAX_PLY = 64
INF = 1000000

TT_MAX_SIZE = 200000
TT = {}

KILLERS = {}
HISTORY = [0] * (2 * 64 * 64)

for ply in range(MAX_PLY + 10):
    KILLERS[ply] = [None, None]

NODE_COUNTER = 0
DEADLINE = 0
MAX_DEPTH = 64


class SearchTimeout(Exception):
    pass


EXACT = 0
LOWER = 1
UPPER = 2

# Late-move-reduction table.
LMR_TABLE = [[0] * 64 for _ in range(64)]
for _d in range(1, 64):
    for _i in range(1, 64):
        LMR_TABLE[_d][_i] = int(0.75 + math.log(_d) * math.log(_i) / 2.25)


# Null-move pruning is unsafe when the side to move has only pawns and
# a king (zugzwang is common there), so we require at least one real piece.
def has_non_pawn_material(board: chess.Board):
    return bool(board.occupied_co[board.turn] & ~(board.pawns | board.kings))


# --- Leaf score helper -------------------------------------------------------
def side_eval(board: chess.Board):
    flip = -1
    if board.turn == chess.WHITE:
        flip = 1
    # [CHANGED] tempo bonus for the side to move
    return evaluate(board) * flip + TEMPO_BONUS


# --- Negamax with PVS, LMR, null move, RFP, check extension -------------------
def negamax(board: chess.Board, depth, alpha, beta, ply, do_null=True):
    global NODE_COUNTER
    NODE_COUNTER += 1
    # [CHANGED] clock check every 32 nodes instead of 64
    if (NODE_COUNTER & 31) == 0 and time.perf_counter() > DEADLINE:
        raise SearchTimeout

    in_check = board.is_check()

    # [ADDED] Check extension: search one ply deeper when in check. The ply
    # cap prevents runaway extensions. Must come BEFORE the depth==0 test.
    if USE_CHECK_EXT and in_check and ply < MAX_PLY:
        depth += 1

    # Draw detection first.
    if (board.halfmove_clock >= 100 or board.ply() >= MAX_GAME_PLY
            or (board.halfmove_clock >= 4 and board.is_repetition(2))
            or board.is_insufficient_material()):
        return 0

    # Leaf test BEFORE generating moves.
    if depth == 0:
        return quiesce(board, alpha, beta, ply, True)

    moves = list(board.legal_moves)
    if not moves:
        if in_check:
            return -MATE_SCORE + ply
        else:
            return 0

    alpha_og = alpha
    tt_key = hash(board._transposition_key())
    tt_move = None
    entry = TT.get(tt_key)

    if entry is not None:
        e_depth, e_score, e_bound, e_move = entry
        tt_move = e_move

        if e_depth >= depth:
            e_score = from_tt_score(e_score, ply)     # mate-distance fix

            if e_bound == EXACT:
                if e_score >= beta:
                    return beta      # fail-hard clamp
                if e_score <= alpha:
                    return alpha
                return e_score
            if e_bound == LOWER and e_score >= beta:
                return beta
            if e_bound == UPPER and e_score <= alpha:
                return alpha

    # [ADDED] Reverse futility pruning (static null move pruning).
    # If the static eval is already far above beta at shallow depth, assume
    # the node fails high. Only in non-PV nodes, never in check, and never
    # near mate scores. The eval is kept in `static` and reused by null move.
    static = None
    if (not in_check and beta - alpha == 1
            and abs(beta) < MATE_SCORE - MAX_PLY):
        static = side_eval(board)
        if USE_RFP and depth <= 3 and static - 120 * depth >= beta:
            return beta

    # Null-move pruning.
    # [CHANGED] reuses `static` instead of calling side_eval() again.
    if (USE_NULL_MOVE and do_null and depth >= 3 and not in_check
            and beta - alpha == 1 and has_non_pawn_material(board)
            and static is not None and static >= beta):
        board.push(chess.Move.null())
        null_score = -negamax(board, depth - 3, -beta, -beta + 1, ply + 1, False)
        board.pop()
        if null_score >= beta:
            return beta

    scores = moves_scores(board, moves, tt_move, ply)
    best_move = None

    for i in range(len(moves)):
        best = i
        for j in range(i + 1, len(moves)):
            if scores[j] > scores[best]:
                best = j
        moves[i], moves[best] = moves[best], moves[i]
        scores[i], scores[best] = scores[best], scores[i]
        move = moves[i]

        # a "quiet" move is neither a capture nor a promotion
        quiet = not board.is_capture(move) and not move.promotion

        board.push(move)
        gives_check = board.is_check()

        # Principal Variation Search + Late Move Reductions.
        if i == 0:
            score = -negamax(board, depth - 1, -beta, -alpha, ply + 1)
        else:
            r = 0
            if (USE_LMR and depth >= 3 and i >= 3 and quiet
                    and not in_check and not gives_check):
                r = LMR_TABLE[min(depth, 63)][min(i, 63)]
                r = min(r, depth - 2)
            score = -negamax(board, depth - 1 - r, -alpha - 1, -alpha, ply + 1)
            if score > alpha and r > 0:
                score = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1)
            if alpha < score < beta:
                score = -negamax(board, depth - 1, -beta, -alpha, ply + 1)
        board.pop()

        if score >= beta:
            if not board.is_capture(move):
                store_killer(move, ply)
                if board.turn == chess.WHITE:
                    side_index = 0
                else:
                    side_index = 1
                HISTORY[side_index * 64 * 64 + move.from_square * 64 + move.to_square] += depth * depth
            tt_store(tt_key, depth, beta, LOWER, move, ply)
            return beta
        if score > alpha:
            alpha = score
            best_move = move

    if alpha > alpha_og:
        tt_store(tt_key, depth, alpha, EXACT, best_move, ply)
    else:
        tt_store(tt_key, depth, alpha_og, UPPER, None, ply)
    return alpha


# --- Move ordering -----------------------------------------------------------
def capture_score(board, move):
    if board.piece_type_at(move.to_square) is None:
        return 100000 + 10 * PIECE_VALUES[chess.PAWN] - PIECE_VALUES[chess.PAWN]
    else:
        return (100000 + 10 * PIECE_VALUES[board.piece_type_at(move.to_square)]
                - PIECE_VALUES[board.piece_type_at(move.from_square)])


def score_move(board, move, tt_move, ply):
    if move == tt_move:
        return 1000000
    if move.promotion:
        if move.promotion != chess.QUEEN:
            return -1
        score = 109000
        if board.is_capture(move):
            score += 10 * PIECE_VALUES[board.piece_type_at(move.to_square)]
        return score

    if board.is_capture(move):
        return capture_score(board, move)
    if ply < MAX_PLY and move == KILLERS[ply][0]:
        return 90000
    if ply < MAX_PLY and move == KILLERS[ply][1]:
        return 80000

    if board.turn == chess.WHITE:
        side_index = 0
    else:
        side_index = 1
    return HISTORY[side_index * 64 * 64 + move.from_square * 64 + move.to_square]


def moves_scores(board, moves, tt_move, ply):
    scores = []
    for i in range(len(moves)):
        scores.append(score_move(board, moves[i], tt_move, ply))
    return scores


def store_killer(move: chess.Move, ply):
    if ply < MAX_PLY and move != KILLERS[ply][0]:
        KILLERS[ply][1] = KILLERS[ply][0]
        KILLERS[ply][0] = move


def reset():
    global KILLERS
    global HISTORY
    global NODE_COUNTER
    NODE_COUNTER = 0
    KILLERS = {ply: [None, None] for ply in range(MAX_PLY + 10)}
    HISTORY = [entry // 2 for entry in HISTORY]


# --- Quiescence search -------------------------------------------------------
def quiesce(board, alpha, beta, ply, root_call: bool):
    global NODE_COUNTER
    if not root_call:
        NODE_COUNTER += 1
        # [CHANGED] clock check every 32 nodes instead of 64
        if (NODE_COUNTER & 31) == 0 and time.perf_counter() > DEADLINE:
            raise SearchTimeout
    check = board.is_check()
    if check:
        moves = list(board.legal_moves)
        if not moves:
            return -MATE_SCORE + ply

        scores = moves_scores(board, moves, None, ply)

        for i in range(len(moves)):
            best = i
            for j in range(i + 1, len(moves)):
                if scores[j] > scores[best]:
                    best = j
            moves[i], moves[best] = moves[best], moves[i]
            scores[i], scores[best] = scores[best], scores[i]
            move = moves[i]
            board.push(move)
            score = -quiesce(board, -beta, -alpha, ply + 1, False)
            board.pop()

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    else:
        standPat = side_eval(board)
        if standPat >= beta:
            return beta
        if standPat > alpha:
            alpha = standPat

        moves = list(board.generate_legal_captures())
        scores = moves_scores(board, moves, None, ply)

        for i in range(len(moves)):
            best = i
            for j in range(i + 1, len(moves)):
                if scores[j] > scores[best]:
                    best = j
            moves[i], moves[best] = moves[best], moves[i]
            scores[i], scores[best] = scores[best], scores[i]
            move = moves[i]

            # Delta pruning: even winning the victim for free (+200 margin)
            # cannot reach alpha. Promotions are never skipped. An en-passant
            # victim square is empty, hence "or chess.PAWN".
            if USE_DELTA and not move.promotion:
                victim = board.piece_type_at(move.to_square) or chess.PAWN
                if standPat + PIECE_VALUES[victim] + 200 < alpha:
                    continue

            # [ADDED] Skip clearly losing captures: a more valuable piece
            # taking a defended, less valuable one. The +50 margin keeps
            # bishop-for-knight style trades.
            if USE_QPRUNE and not move.promotion:
                victim = board.piece_type_at(move.to_square) or chess.PAWN
                attacker = board.piece_type_at(move.from_square)
                if (PIECE_VALUES[attacker] > PIECE_VALUES[victim] + 50
                        and board.is_attacked_by(not board.turn, move.to_square)):
                    continue

            board.push(move)
            score = -quiesce(board, -beta, -alpha, ply + 1, False)
            board.pop()

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha


# --- Iterative deepening driver ------------------------------------------------
def search_root(board, time_limit):
    moves = list(board.legal_moves)
    if len(moves) == 1:
        return moves[0]
    moves = sorted(moves, reverse=True, key=lambda move: score_move(board, move, None, 0))
    best_move = moves[0]              # fallback, always legal
    best_score = 0
    prev_best = None                  # for root ordering
    start_len = len(board.move_stack)
    start_time = time.perf_counter()
    try:
        for depth in range(1, MAX_DEPTH + 1):
            if prev_best is not None:
                for i in range(len(moves)):
                    if moves[i] == prev_best:
                        moves[0], moves[i] = moves[i], moves[0]
                        break

            iter_best = None
            iter_score = -INF
            alpha = -INF
            beta = +INF

            for move in moves:
                board.push(move)
                score = -negamax(board, depth - 1, -beta, -alpha, 1)
                board.pop()

                if score > iter_score:
                    iter_best = move
                    iter_score = score
                    # Adopt a better root move immediately so a timeout in
                    # the middle of this depth does not waste the work.
                    best_move = move

                if score > alpha:
                    alpha = score

            best_move = iter_best
            best_score = iter_score
            prev_best = iter_best

            if abs(best_score) > MATE_SCORE - MAX_PLY:
                break
            if time.perf_counter() - start_time > 0.6 * (DEADLINE - start_time):
                break
    except SearchTimeout:
        pass                     # keep the best move found so far
    finally:
        while len(board.move_stack) > start_len:
            board.pop()
    if best_move not in board.legal_moves:      # last-line safety
        best_move = moves[0]
    return best_move


# --- Transposition table helpers ------------------------------------------------
def tt_store(key, depth, score, bound, move, ply):
    global TT
    if len(TT) > TT_MAX_SIZE:
        TT.clear()
    TT[key] = (depth, to_tt_score(score, ply), bound, move)


def to_tt_score(score, ply):
    if score > MATE_SCORE - MAX_PLY:
        return score + ply
    if score < -(MATE_SCORE - MAX_PLY):
        return score - ply
    return score


def from_tt_score(score, ply):
    if score > MATE_SCORE - MAX_PLY:
        return score - ply
    if score < -(MATE_SCORE - MAX_PLY):
        return score + ply
    return score


# --- Entry point -----------------------------------------------------------------
def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    global DEADLINE
    start = time.perf_counter()
    # Time is per move (no game clock). Use 80% of the limit but always keep a
    # 60 ms reserve (the arena gives only +50 ms tolerance).
    DEADLINE = start + max(0.02, min(time_limit * 0.85, time_limit - 0.06))
    reset()
    moves = list(board.legal_moves)
    try:
        return search_root(board, time_limit)
    except Exception:
        return moves[0]
