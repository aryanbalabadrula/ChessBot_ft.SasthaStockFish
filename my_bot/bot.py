"""
Chessbot League: your bot.

The arena imports this file and calls get_move() every time it is your turn.
Right now it plays a random legal move. Make it smarter!

Rules of the interface:
  * get_move(board, time_limit) must return a chess.Move from board.legal_moves.
  * You have `time_limit` seconds (0.25 s in Round 1, 0.5 s in Round 2, 1 s in the finals).
    Going over loses the game.
  * Submit ONE file, bot.py (at most 100 KB), using python-chess, numpy and the
    standard library. Only bot.py is used: no helper modules or data files.
    Memory: 256 MB, so keep big caches (transposition tables) bounded.
  * Global variables survive between moves of the same game, not between games.
  * Use python-chess for the rules (board.legal_moves, board.push(), board.pop(),
    board.is_game_over() ...). Never hard-code the rules of chess: later rounds
    may change them.

Docs: https://python-chess.readthedocs.io
"""

import random
import time

import chess

# =============================================================================
# SECTION 0: SHARED CONSTANTS
# Both of you use these (evaluation for scoring, search for MVV-LVA ordering).
# Change them only after agreeing with each other.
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


# =============================================================================
# SECTION 1: EVALUATION
# =============================================================================

PIECE_TYPES = [
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING
]

# Own material values
MG_VALUE = [PIECE_VALUES[p] for p in PIECE_TYPES]
EG_VALUE = [PIECE_VALUES[p] for p in PIECE_TYPES]

# Maximum phase = 24
PHASE_WEIGHT = [0, 0, 1, 1, 2, 4, 0]


def positional_bonus(piece_type, file, rank, endgame=False):

    # Manhattan distance from the centre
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

        # Prefer back rank, without favouring particular files.
        return (7 - rank) * 5

    return 0


# Generate PSTs from White's perspective (a1 = 0).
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


# Precompute signed tables.
# MG_TABLE[(color, piece_type)][square]
# White values are positive; Black values are negative.

def _build_tables():

    mg_table = {}
    eg_table = {}

    for i, piece in enumerate(PIECE_TYPES):

        for color in (chess.WHITE, chess.BLACK):

            sign = 1 if color == chess.WHITE else -1

            mg_values = []
            eg_values = []

            for sq in range(64):

                # Mirror Black's square vertically.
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


def evaluate(board: chess.Board) -> int:

    mg = 0
    eg = 0
    phase = 0

    for sq, piece in board.piece_map().items():

        key = (piece.color, piece.piece_type)

        mg += MG_TABLE[key][sq]
        eg += EG_TABLE[key][sq]

        phase += PHASE_WEIGHT[piece.piece_type]

    mg_phase = min(phase, 24)
    eg_phase = 24 - mg_phase

    return int((mg * mg_phase + eg * eg_phase) / 24)
    # TODO (Step 5): mop-up endgame term.

    # TODO (Step 6): bishop pair, passed pawns.

def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    start = time.perf_counter()
    deadline = start + time_limit * 0.8       # keep a safety margin

    moves = list(board.legal_moves)

    # TODO: replace this with your own evaluation + search.
    # Tip: always keep a "best move so far", and return it if time runs out:
    #
    #     best = moves[0]
    #     for move in moves:
    #         if time.perf_counter() > deadline:
    #             break
    #         ... score the move, update best ...
    #     return best

    return random.choice(moves)
