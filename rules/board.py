from __future__ import annotations
import random
EMPTY, BLACK, WHITE = (0, 1, 2)

def opponent(color: int) -> int:
    return 3 - color

class IllegalMove(ValueError):
    pass
_NBRS: dict[int, tuple] = {}
_ZOBRIST: dict[int, tuple] = {}

def neighbor_table(n: int) -> tuple:
    tbl = _NBRS.get(n)
    if tbl is None:
        out = []
        for p in range(n * n):
            x, y = (p % n, p // n)
            nb = []
            if y > 0:
                nb.append(p - n)
            if y < n - 1:
                nb.append(p + n)
            if x < n - 1:
                nb.append(p + 1)
            if x > 0:
                nb.append(p - 1)
            out.append(tuple(nb))
        tbl = _NBRS[n] = tuple(out)
    return tbl

def zobrist_table(n: int) -> tuple:
    tbl = _ZOBRIST.get(n)
    if tbl is None:
        rng = random.Random(6303296 + n)
        z = [[0] * (n * n)] + [[rng.getrandbits(64) for _ in range(n * n)] for _ in (BLACK, WHITE)]
        tbl = _ZOBRIST[n] = (tuple((tuple(r) for r in z)), rng.getrandbits(64))
    return tbl

class Position:
    __slots__ = ('n', 'komi', 'board', 'to_play', 'passes', 'hash', 'history', 'move_count', 'last_move', '_nbrs', '_z', '_zside', '_groups', '_mask')
    PASS = -1

    def __init__(self, size: int=9, komi: float=7.5):
        if size < 2 or size > 19:
            raise ValueError('size must be in 2..19')
        if float(komi).is_integer():
            raise ValueError(f'komi must be a half-integer so games cannot be drawn (got {komi})')
        self.n = size
        self.komi = float(komi)
        self.board = bytearray(size * size)
        self.to_play = BLACK
        self.passes = 0
        self.move_count = 0
        self.last_move = None
        self._nbrs = neighbor_table(size)
        self._z, self._zside = zobrist_table(size)
        self.hash = 0
        self.history = {self.hash}
        self._groups = None
        self._mask = None

    def _child(self) -> 'Position':
        c = object.__new__(Position)
        c.n, c.komi = (self.n, self.komi)
        c.board = bytearray(self.board)
        c.to_play, c.passes, c.hash = (self.to_play, self.passes, self.hash)
        c.history = set(self.history)
        c.move_count, c.last_move = (self.move_count, self.last_move)
        c._nbrs, c._z, c._zside = (self._nbrs, self._z, self._zside)
        c._groups = None
        c._mask = None
        return c

    def groups(self):
        if self._groups is None:
            n2 = self.n * self.n
            board, nbrs = (self.board, self._nbrs)
            label = [-1] * n2
            groups = []
            for p in range(n2):
                c = board[p]
                if c == EMPTY or label[p] != -1:
                    continue
                gid = len(groups)
                stones, libs, stack = ([p], set(), [p])
                label[p] = gid
                while stack:
                    a = stack.pop()
                    for b in nbrs[a]:
                        cb = board[b]
                        if cb == EMPTY:
                            libs.add(b)
                        elif cb == c and label[b] == -1:
                            label[b] = gid
                            stones.append(b)
                            stack.append(b)
                groups.append((c, stones, libs))
            self._groups = (label, groups)
        return self._groups

    def _probe(self, p: int):
        me = self.to_play
        opp = 3 - me
        label, groups = self.groups()
        board = self.board
        captured = []
        seen = set()
        has_lib = False
        for q in self._nbrs[p]:
            c = board[q]
            if c == EMPTY:
                has_lib = True
                continue
            gid = label[q]
            if gid in seen:
                continue
            seen.add(gid)
            libs = groups[gid][2]
            if c == opp:
                if len(libs) == 1:
                    captured.extend(groups[gid][1])
            elif len(libs) > 1:
                has_lib = True
        if not has_lib and (not captured):
            return None
        z = self._z
        h = self.hash ^ z[me][p] ^ self._zside
        for s in captured:
            h ^= z[opp][s]
        if h in self.history:
            return None
        return (captured, h)

    def is_legal(self, point: int) -> bool:
        if point == Position.PASS:
            return True
        if not 0 <= point < self.n * self.n or self.board[point] != EMPTY:
            return False
        return self._probe(point) is not None

    def legal_mask(self) -> list[int]:
        if self._mask is None:
            n2 = self.n * self.n
            board = self.board
            mask = [0] * (n2 + 1)
            for p in range(n2):
                if board[p] == EMPTY and self._probe(p) is not None:
                    mask[p] = 1
            mask[n2] = 1
            self._mask = mask
        return self._mask

    def play(self, point: int) -> 'Position':
        c = self._child()
        if point == Position.PASS:
            c.passes += 1
            c.to_play = 3 - self.to_play
            c.hash ^= self._zside
            c.history.add(c.hash)
            c.move_count += 1
            c.last_move = Position.PASS
            return c
        if not 0 <= point < self.n * self.n:
            raise IllegalMove(f'point {point} is off the board')
        if self.board[point] != EMPTY:
            raise IllegalMove('point is occupied')
        res = self._probe(point)
        if res is None:
            raise IllegalMove('suicide or superko')
        captured, h = res
        c.board[point] = self.to_play
        for s in captured:
            c.board[s] = EMPTY
        c.to_play = 3 - self.to_play
        c.passes = 0
        c.hash = h
        c.history.add(h)
        c.move_count += 1
        c.last_move = point
        return c

    @property
    def is_over(self) -> bool:
        return self.passes >= 2

    def compute_hash(self) -> int:
        h = 0
        for p, c in enumerate(self.board):
            if c != EMPTY:
                h ^= self._z[c][p]
        if self.to_play == WHITE:
            h ^= self._zside
        return h

    def ownership(self) -> list[int]:
        n2 = self.n * self.n
        board, nbrs = (self.board, self._nbrs)
        own = [0] * n2
        done = [False] * n2
        for p in range(n2):
            c = board[p]
            if c != EMPTY:
                own[p] = 1 if c == BLACK else -1
                continue
            if done[p]:
                continue
            region, borders, stack = ([p], 0, [p])
            done[p] = True
            while stack:
                a = stack.pop()
                for b in nbrs[a]:
                    cb = board[b]
                    if cb == EMPTY:
                        if not done[b]:
                            done[b] = True
                            region.append(b)
                            stack.append(b)
                    else:
                        borders |= cb
            v = 1 if borders == BLACK else -1 if borders == WHITE else 0
            for q in region:
                own[q] = v
        return own

    def score(self) -> float:
        return sum(self.ownership()) - self.komi

    def winner(self) -> int:
        return BLACK if self.score() > 0 else WHITE

    def __str__(self) -> str:
        return render(self)
COLS = 'ABCDEFGHJKLMNOPQRST'

def point_to_gtp(point: int, n: int) -> str:
    if point == Position.PASS:
        return 'pass'
    x, y = (point % n, point // n)
    return f'{COLS[x]}{n - y}'

def gtp_to_point(s: str, n: int) -> int:
    s = s.strip().upper()
    if s == 'PASS':
        return Position.PASS
    if len(s) < 2 or s[0] not in COLS[:n]:
        raise ValueError(f'bad coordinate {s!r}')
    x = COLS.index(s[0])
    row = int(s[1:])
    if not 1 <= row <= n:
        raise ValueError(f'bad coordinate {s!r}')
    return (n - row) * n + x

def render(pos: Position) -> str:
    n = pos.n
    sym = {EMPTY: '.', BLACK: 'X', WHITE: 'O'}
    lines = ['   ' + ' '.join(COLS[:n])]
    for y in range(n):
        row = []
        for x in range(n):
            p = y * n + x
            ch = sym[pos.board[p]]
            row.append(ch)
        lines.append(f'{n - y:2d} ' + ' '.join(row))
    who = 'Black (X)' if pos.to_play == BLACK else 'White (O)'
    lines.append(f'to play: {who}   move {pos.move_count}   komi {pos.komi}')
    return '\n'.join(lines)
