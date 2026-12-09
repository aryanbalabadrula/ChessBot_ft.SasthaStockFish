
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

    # King safety.
    score += king_safety_bonus(board, mg_phase)

    return score


# =============================================================================
# SECTION 7: SEARCH
# =============================================================================

def get_move(board: chess.Board, time_limit: float) -> chess.Move:

    start = time.perf_counter()
    deadline = start + time_limit * 0.8

    moves = list(board.legal_moves)

    # Search implementation will be added here.
    return random.choice(moves)
