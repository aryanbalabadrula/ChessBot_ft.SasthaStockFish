import random
import time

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

PASSED_PAWN_BONUS = [0, 0, 5, 10, 20, 35, 60, 0]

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


# =============================================================================
# SECTION 3B: MOBILITY, ROOK ACTIVITY AND PASSED-PAWN ACTIVITY
# =============================================================================

# Initial values: tune these through self-play rather than assuming they are
# optimal. Mobility is approximate (pseudo-legal attack squares), which keeps
# evaluation relatively cheap.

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
    Avoiding per-piece legal-move generation keeps this feature inexpensive.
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
    """Refine passed-pawn value using blockade and king proximity.

    The existing passed_pawn_bonus() already rewards advancement. This adds
    a modest penalty for a pawn blocked immediately ahead and a bounded bonus
    when its own king is closer to the promotion square than the enemy king.
    """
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

    # ---------------------------------------------------------
    # 1. Pawn shield
    # ---------------------------------------------------------

    shield_rank = king_rank + 1 if color == chess.WHITE else king_rank - 1

    if 0 <= shield_rank < 8:

        for file in range(max(0, king_file - 1),
                          min(7, king_file + 1) + 1):

            shield_sq = chess.square(file, shield_rank)

            if own_pawns & chess.BB_SQUARES[shield_sq]:
                score += PAWN_SHIELD_BONUS

    # ---------------------------------------------------------
    # 2. Open and semi-open files near the king
    # ---------------------------------------------------------

    for file in range(max(0, king_file - 1),
                      min(7, king_file + 1) + 1):

        file_mask = chess.BB_FILES[file]

        has_own_pawn = bool(own_pawns & file_mask)
        has_enemy_pawn = bool(enemy_pawns & file_mask)

        if not has_own_pawn:

            score -= SEMI_OPEN_FILE_PENALTY

            if not has_enemy_pawn:
                score -= (OPEN_FILE_PENALTY - SEMI_OPEN_FILE_PENALTY)

    # ---------------------------------------------------------
    # 3. Enemy pieces inside the king zone
    # ---------------------------------------------------------
    # This is a cheap approximation of attack pressure.
    # It counts enemy pieces near the king, not actual attackers.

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
    # Avoid all its calculations when the phase is very low.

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

    # Pawn structure.
    score += passed_pawn_bonus(board)
    score += isolated_pawn_penalty(board)
    score += doubled_pawn_penalty(board)
    score += passed_pawn_activity_bonus(board)

    # Piece activity.
    score += mobility_bonus(board)
    score += rook_activity_bonus(board)

    # King safety.
    score += king_safety_bonus(board, mg_phase)

    return score

# =============================================================================
# SECTION 2: SEARCH  (owner: you)
#
# CONTRACT with evaluation:
#   evaluate(board) is ALWAYS White-positive (see Section 1).
#   Search is negamax, so every leaf and every quiescence stand-pat must use:
#       score = evaluate(board) if board.turn == chess.WHITE else -evaluate(board)
#   Every score inside search is "good for the side to move = positive".
#
# Search handles: checkmate, stalemate, draws, timeouts.
# Rules: take moves ONLY from board.legal_moves. Every push() needs a pop(),
# including on cutoffs and timeouts.
# =============================================================================

<<<<<<< HEAD
# =============================================================================
# SECTION 7: SEARCH
#
# CONTRACT with evaluation:
#   evaluate(board) is ALWAYS White-positive (see Section 6).
#   Search is negamax, so every leaf and every quiescence stand-pat uses
#   side_score(), which flips the sign when Black is to move.
#   Every score inside search means "good for the side to move = positive".
#
# Search handles: checkmate, stalemate, draws, timeouts.
# Chess960 castling is delegated entirely to python-chess: moves come from
# board.legal_moves, and board.push()/pop() apply and undo castling correctly.
# No standard starting-square assumptions are made here. Every push() has a pop(); after a
# timeout, search_root() and get_move() pop back to the starting position.
# =============================================================================

# --- Constants and globals ---------------------------------------------------
MAX_PLY = 64
INF = 1000000
SAFETY = 0.6            # fraction of time_limit the search may use
TIME_CHECK_MASK = 63    # look at the clock every 64 nodes
DEBUG = False           # True prints depth / score / nodes / best move

# Transposition table: not implemented yet (see TODO at the bottom).
TT_MAX_SIZE = 200000
TT = {}

# Killer moves (indexed by ply) and history heuristic (side, from, to).
KILLERS = {}
HISTORY = [0] * (2 * 64 * 64)
for _ply in range(MAX_PLY + 10):
    KILLERS[_ply] = [None, None]

NODE_COUNTER = 0
DEADLINE = 0.0
ROOT_BEST = None        # best move found so far (used as a fallback)


class SearchTimeout(Exception):
    pass


# --- Leaf score helper -------------------------------------------------------
def side_score(board: chess.Board) -> int:
    # evaluate() is White-positive; negamax needs side-to-move-positive.
    flip = -1
    if board.turn == chess.WHITE:
        flip = 1
    return evaluate(board) * flip


# --- Move ordering -----------------------------------------------------------
def capture_score(board, move):
    # MVV-LVA: most valuable victim first, least valuable attacker first.
    if board.piece_type_at(move.to_square) is None:
        # en passant: the victim is a pawn and the target square is empty
        return 100000 + 10 * PIECE_VALUES[chess.PAWN] - PIECE_VALUES[chess.PAWN]
    return (100000
            + 10 * PIECE_VALUES[board.piece_type_at(move.to_square)]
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
    # Called once at the start of every get_move().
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
        if (NODE_COUNTER & TIME_CHECK_MASK) == 0 and time.perf_counter() > DEADLINE:
            raise SearchTimeout

    if board.is_check():
        # Stand-pat is not allowed when in check: try every evasion.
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
        stand_pat = side_score(board)
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat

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
            board.push(move)
            score = -quiesce(board, -beta, -alpha, ply + 1, False)
            board.pop()

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha


# --- Negamax with alpha-beta (fail-hard) -------------------------------------
def negamax(board, depth, alpha, beta, ply):
    global NODE_COUNTER
    NODE_COUNTER += 1
    if (NODE_COUNTER & TIME_CHECK_MASK) == 0 and time.perf_counter() > DEADLINE:
        raise SearchTimeout

    # Draws: 50-move rule, 200 plies, insufficient material, repetition.
    # Treating the first repetition as a draw makes the bot avoid repeating
    # when it is ahead and welcome it when it is behind.
    if (board.halfmove_clock >= 100 or board.ply() >= 200
            or board.is_insufficient_material() or board.is_repetition(2)):
        return 0

    if depth <= 0:
        return quiesce(board, alpha, beta, ply, True)

    moves = list(board.legal_moves)
    if not moves:
        if board.is_check():
            return -MATE_SCORE + ply
        return 0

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
        score = -negamax(board, depth - 1, -beta, -alpha, ply + 1)
        board.pop()

        if score >= beta:
            if not board.is_capture(move):
                store_killer(move, ply)
                if board.turn == chess.WHITE:
                    side_index = 0
                else:
                    side_index = 1
                idx = side_index * 64 * 64 + move.from_square * 64 + move.to_square
                # keep history below the killer scores
                HISTORY[idx] = min(HISTORY[idx] + depth * depth, 79000)
            return beta
        if score > alpha:
            alpha = score
    return alpha


# --- Iterative deepening driver ----------------------------------------------
def search_root(board, moves):
    global ROOT_BEST
    prev_best = ROOT_BEST
    best_move = ROOT_BEST

    for depth in range(1, MAX_PLY):
        # Previous best move first, then the usual move ordering.
        scores = moves_scores(board, moves, prev_best, 0)
        order = sorted(range(len(moves)), key=lambda k: -scores[k])
        ordered = [moves[k] for k in order]

        alpha, beta = -INF, INF
        iter_best, iter_score = None, -INF
        timed_out = False
        base = len(board.move_stack)

        try:
            for move in ordered:
                board.push(move)
                score = -negamax(board, depth - 1, -beta, -alpha, 1)
                board.pop()
                if iter_best is None or score > iter_score:
                    iter_best, iter_score = move, score
                if score > alpha:
                    alpha = score
        except SearchTimeout:
            timed_out = True
            while len(board.move_stack) > base:   # undo unfinished pushes
                board.pop()

        # Accept the result even if the iteration was cut short: the previous
        # best move is searched first, so a later move only replaces it when
        # it really scored higher.
        if iter_best is not None:
            best_move = iter_best
            ROOT_BEST = best_move
            prev_best = best_move

        if DEBUG:
            print("depth", depth, "score", iter_score, "nodes", NODE_COUNTER,
                  "best", best_move, "(timeout)" if timed_out else "")

        if timed_out:
            break
        if iter_score >= MATE_SCORE - MAX_PLY - 10:   # forced mate found
            break

    return best_move


# --- TODO (next steps) -------------------------------------------------------
# TODO: transposition table (exact / lower / upper bounds, mate-score ply
#       adjustment, size cap for the 256 MB limit)
# TODO: check extensions, delta pruning, late move reductions (test each one)


# --- Entry point called by the arena -----------------------------------------
def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    global DEADLINE, ROOT_BEST
    start = time.perf_counter()
    DEADLINE = start + time_limit * SAFETY

    moves = list(board.legal_moves)
    if not moves:
        return chess.Move.null()
    if len(moves) == 1:
        return moves[0]

    reset()
    # Fallback: the best-ordered move, in case anything goes wrong.
    ROOT_BEST = max(moves, key=lambda m: score_move(board, m, None, 0))
    base = len(board.move_stack)

    try:
        move = search_root(board, moves)
    except Exception:
        move = ROOT_BEST
    finally:
        while len(board.move_stack) > base:       # leave the board untouched
            board.pop()

    if move not in moves:
        move = moves[0]
    return move
=======
# --- Step 0: Constants and globals ------------------------------------------
# TODO: INF and a MATE score (see note below), MAX_PLY
MAX_PLY =64
INF=1000000
# TODO: ordering values per piece type (can reuse MG_VALUE or your own list)
# TODO: TT dict, TT size cap
TT_MAX_SIZE=200000
TT={}

# TODO: killers (indexed by ply), history (indexed by side/from/to)
KILLERS={}
HISTORY=[0]*(2*64*64)

for ply in range(MAX_PLY+10):
    KILLERS[ply]=[None,None]
# TODO: node counter, deadline, abort flag
NODE_COUNTER=0
DEADLINE=0
MAX_DEPTH=64
# TODO: a custom exception class for timeout
class SearchTimeout(Exception):
    pass

EXACT=0
LOWER=1
UPPER=2

# --- Step 1: Leaf score helper ----------------------------------------------
def side_eval(board : chess.Board): 
# TODO: wrap evaluate() with the sign flip from the contract above
  flip=-1
  if board.turn == chess.WHITE:
      flip=1
  return evaluate(board)*flip


# --- Step 2: Plain negamax, fixed depth -------------------------------------
def negamax(board : chess.Board, depth, alpha, beta, ply):
# TODO: depth 0 -> side_eval
   global NODE_COUNTER
   NODE_COUNTER+=1
   if (NODE_COUNTER & 63) == 0 and time.perf_counter() > DEADLINE:
      raise SearchTimeout
# TODO: list(board.legal_moves); no moves -> mate score (adjusted by ply) if
#       board.is_check(), else 0 (stalemate)
   moves=list(board.legal_moves)
   if not moves:
      if board.is_check():
         return -MATE_SCORE+ply
      else:
         return 0

   if (board.halfmove_clock >= 100 or board.ply()>=200 or (board.halfmove_clock >= 4 and board.is_repetition(2)) or board.is_insufficient_material() ):return 0

   if(depth==0):
      return quiesce(board,alpha,beta,ply,True)

   alpha_og=alpha
   tt_key=board._transposition_key()
   tt_move=None
   entry=TT.get(tt_key)

   if entry is not None:
       e_depth,e_score,e_bound,e_move=entry
       tt_move=e_move

       if e_depth >= depth:
        e_score = from_tt_score(e_score, ply)     # mate-distance fix

        if e_bound == EXACT:
            if e_score >= beta:  return beta      # fail-hard clamp
            if e_score <= alpha: return alpha
            return e_score
        if e_bound == LOWER and e_score >= beta:
            return beta
        if e_bound == UPPER and e_score <= alpha:
            return alpha


   scores=moves_scores(board,moves,tt_move,ply)
   best_move=None
# TODO: push, recurse with negated score, pop; track best score
   for i in range(len(moves)):
      best=i
      for j in range(i+1,len(moves)):
          if(scores[j]>scores[best]):
              best=j
      moves[i],moves[best]=moves[best],moves[i]
      scores[i],scores[best]=scores[best],scores[i]
      move=moves[i]
      board.push(move)
      score = -negamax(board,depth-1,-beta,-alpha,ply+1)
      board.pop()

      if(score>=beta):
          if(not board.is_capture(move)):
              store_killer(move,ply)
              if(board.turn==chess.WHITE):
                      side_index=0
              else:
                      side_index=1
              HISTORY[side_index*64*64+move.from_square*64+move.to_square]+=depth*depth
          tt_store(tt_key, depth, beta, LOWER, move, ply)
          return beta
      if(score>alpha):
          alpha=score
          best_move=move


   if alpha > alpha_og:
    tt_store(tt_key, depth, alpha, EXACT, best_move, ply)
   else:
    tt_store(tt_key, depth, alpha_og, UPPER, None, ply)
   return alpha
# TEST: finds mate in 1, never returns an illegal move

# --- Step 3: Alpha-beta -----------------------------------------------------
# TODO: add alpha, beta parameters; negate and swap them in the recursive call
# TODO: cutoff when alpha >= beta
# TODO: choose fail-hard or fail-soft and stay consistent
# TEST: same best move as Step 2 at the same depth, fewer nodes

# --- Step 4: Draw detection -------------------------------------------------
# TODO: repetition, insufficient material, 50-move rule, using cheap checks
# TODO: decide where in negamax they go (after the no-moves check? before?)
# TEST: bot avoids repeating when winning and welcomes it when losing

# --- Step 5: Move ordering --------------------------------------------------
def capture_score(board,move):
     if(board.piece_type_at(move.to_square)==None):
        return 100000+10*PIECE_VALUES[chess.PAWN]-PIECE_VALUES[chess.PAWN]
     else:
        return 100000+10*PIECE_VALUES[board.piece_type_at(move.to_square)]-PIECE_VALUES[board.piece_type_at(move.from_square)]
     
def score_move(board, move, tt_move, ply):
    if(move==tt_move):return 1000000      
    if(move.promotion):
        if move.promotion != chess.QUEEN:
          return -1
        score = 109000
        if board.is_capture(move):
            score += 10 * PIECE_VALUES[board.piece_type_at(move.to_square)]
        return score
     
    if(board.is_capture(move)):
      return capture_score(board,move)
    if (ply <MAX_PLY and move == KILLERS[ply][0]):  return 90000
    if (ply <MAX_PLY and move == KILLERS[ply][1]): return 80000

    if(board.turn==chess.WHITE):
        side_index=0
    else:
        side_index=1
    return HISTORY[side_index*64*64+move.from_square*64+move.to_square]

def moves_scores(board,moves,tt_move,ply):
    scores=[]
    for i in range(len(moves)):
        scores.append(score_move(board,moves[i],tt_move,ply))
    return scores

def store_killer(move : chess.Move, ply):
    if(ply<MAX_PLY and move!=KILLERS[ply][0]):
        KILLERS[ply][1]=KILLERS[ply][0]
        KILLERS[ply][0]=move

def reset():
    global KILLERS
    global HISTORY
    global NODE_COUNTER
    NODE_COUNTER=0
    KILLERS={ply:[None,None] for ply in range(MAX_PLY+10)}
    HISTORY=[entry//2 for entry in HISTORY]

# TODO: score each move in tiers: TT move > captures (MVV-LVA) > killers > history
# TODO: handle en passant (victim square is empty) and promotions
# TODO: pick the best remaining move lazily instead of fully sorting
# TODO: on a quiet-move cutoff, update killers and history
# TEST: print the fraction of cutoffs that happen on the first move

# --- Step 6: Quiescence search ----------------------------------------------
#add quiet queen promotions if time permits
def quiesce(board, alpha, beta, ply, root_call : bool):
# TODO: stand-pat score, beta cutoff, alpha raise
# TODO: loop over board.generate_legal_captures(), ordered by MVV-LVA
# TODO: decide what to do when in check (stand-pat is invalid)
# TODO: call it from negamax at depth 0 instead of side_eval
   global NODE_COUNTER
   if not root_call:
    NODE_COUNTER+=1
    if (NODE_COUNTER & 63) == 0 and time.perf_counter() > DEADLINE:
      raise SearchTimeout
   check=board.is_check()
   if check:
    moves=list(board.legal_moves)
    if not moves:
        return -MATE_SCORE+ply

    scores=moves_scores(board,moves,None,ply)

    for i in range(len(moves)):
      best=i
      for j in range(i+1,len(moves)):
          if(scores[j]>scores[best]):
              best=j
      moves[i],moves[best]=moves[best],moves[i]
      scores[i],scores[best]=scores[best],scores[i]
      move=moves[i]
      board.push(move)
      score = -quiesce(board,-beta,-alpha,ply+1,False)
      board.pop()

      if(score>=beta):
          return beta
      if(score>alpha): alpha=score
    return alpha
    
   else:
    standPat=side_eval(board)
    if(standPat>=beta): return beta
    if(standPat>alpha): alpha=standPat

    moves=list(board.generate_legal_captures())
    scores=moves_scores(board,moves,None,ply)

    for i in range(len(moves)):
      best=i
      for j in range(i+1,len(moves)):
          if(scores[j]>scores[best]):
              best=j
      moves[i],moves[best]=moves[best],moves[i]
      scores[i],scores[best]=scores[best],scores[i]
      move=moves[i]
      board.push(move)
      score = -quiesce(board,-beta,-alpha,ply+1,False)
      board.pop()

      if(score>=beta):
          return beta
      if(score>alpha): alpha=score
    return alpha
# TEST: does not blunder a queen on a defended pawn at depth 1

# --- Step 7: Time control ---------------------------------------------------
# TODO: count nodes; check the clock every N nodes
# TODO: on timeout, raise your exception and unwind safely
# TODO: make sure the board is back to its starting state afterwards
# TEST: never exceeds time_limit, even in positions with huge branching

# --- Step 8: Iterative deepening driver -------------------------------------
def search_root(board, time_limit):
# TODO: fallback move set before any searching
# TODO: only one legal move -> return it immediately
# TODO: loop depth 1, 2, 3...; keep the best move from the last COMPLETED depth
# TODO: order root moves using the previous iteration's best move
# TODO: stop on timeout, on a found forced mate, or when the next depth won't fit
# TODO: print depth, score, nodes, best move for debugging
    moves = list(board.legal_moves)
    if len(moves) == 1: return moves[0]
    moves=sorted(moves,reverse=True,key=lambda move:score_move(board,move,None,0))
    best_move  = moves[0]              # fallback, always legal
    best_score = 0
    prev_best  = None                  # for root ordering
    start_len  = len(board.move_stack)
    start_time = time.perf_counter()
    try:# your depth loop / root search
     for depth in range(1,MAX_DEPTH+1):
        if prev_best!=  None:
            for i in range(len(moves)):
                if(moves[i]==prev_best):
                    moves[0],moves[i]=moves[i],moves[0]
                    break

        iter_best  = None
        iter_score = -INF
        alpha = -INF
        beta  = +INF

        for move in moves:
            board.push(move)
            score=-negamax(board,depth-1,-beta,-alpha,1)
            board.pop()

            if(score>iter_score):
                iter_best=move
                iter_score=score

            if(score>alpha):
                alpha=score

        best_move  = iter_best              # only line that changes best_move
        best_score = iter_score
        prev_best  = iter_best
        #print(depth, best_score, NODE_COUNTER, best_move)

        if(abs(best_score)>MATE_SCORE-MAX_PLY):break
        if(time.perf_counter()-start_time>0.4*(DEADLINE-start_time)):break
    except SearchTimeout:
      pass                     # keep the best move from the last COMPLETED depth
    finally:
      while len(board.move_stack) > start_len:
        board.pop()
    if best_move not in board.legal_moves:      # last-line safety
        best_move = moves[0]
    return best_move

# --- Step 9: Transposition table --------------------------------------------
# TODO: pick a key (board._transposition_key() vs chess.polyglot.zobrist_hash)
#       and benchmark both for speed
# TODO: entry fields: depth, score, bound type (EXACT/LOWER/UPPER), best move
# TODO: probe at node entry: use the score only if depth is enough AND the bound
#       proves a cutoff for the current window; always grab the move for ordering
# TODO: save the original alpha before the loop to classify the bound on store
# TODO: store mate scores relative to the node (ply adjustment) on store and probe
# TODO: replacement policy and size cap (256 MB limit!)
# TODO: check the stored move is in legal moves before using it
# TODO: don't return TT scores at the root
# TEST: same best move at fixed depth with and without the TT

#helpers
def tt_store(key, depth, score, bound, move, ply):
    global TT
    if(len(TT)>TT_MAX_SIZE): TT.clear()
    TT[key]=(depth,to_tt_score(score,ply),bound,move)

def to_tt_score(score,ply):
    if(score > MATE_SCORE-MAX_PLY) : return score + ply
    if(score < -(MATE_SCORE-MAX_PLY)) : return score - ply
    return score

def from_tt_score(score,ply):
    if(score > MATE_SCORE-MAX_PLY) : return score - ply
    if(score < -(MATE_SCORE-MAX_PLY)) : return score + ply
    return score


# --- Step 10: Hook into get_move (do this last) ------------------------------
# TODO: in get_move, replace the random.choice with a call to your root driver
# TODO: wrap it so any exception still returns the fallback legal move
# TODO: tune the safety margin (0.8 of time_limit may be too much or too little
#       once Python overhead is measured)

# --- Later / optional --------------------------------------------------------
# TODO: aspiration windows
# TODO: check extensions, delta pruning, SEE for bad captures
# TODO: null-move pruning and LMR (risky if the finals change the rules)

def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    global DEADLINE
    start = time.perf_counter()
    DEADLINE = start + time_limit * 0.6 # keep a safety margin
    reset()
    moves=list(board.legal_moves)
    # Search implementation will be added here.
    try:
      return search_root(board,time_limit)
    except Exception:
      return moves[0]
>>>>>>> search_dev
