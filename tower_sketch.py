import hashlib
import random
from collections import Counter


class TowerSketch:
    """Tower Sketch: un Count-Min Sketch con contadores de distinto tamaño por fila.

    Idea clave: todas las filas usan la MISMA memoria, pero reparten esa memoria
    de forma distinta:
      - Filas bajas: muchos contadores pequeños (p. ej. 8 bits).
      - Filas altas: pocos contadores grandes (p. ej. 32 bits).
    Forma una "torre": ancha y de contadores chicos abajo, angosta y de
    contadores grandes arriba.

    - Los contadores pequeños se saturan (llegan a 2^bits - 1) y dejan de crecer.
    - Un contador saturado ya no es confiable, así que se ignora al estimar.
    - Si todas las celdas de una clave están saturadas, se devuelve el máximo
      de la fila más grande (cota inferior).
    - Por defecto usa actualización conservativa (CU), como en TowerSketch-CU.

    Memoria por fila (en bits) = buckets_per_row * base_bits. Con los valores por
    defecto, la última fila (32 bits) tiene `buckets_per_row` contadores, igual
    que una grilla clásica de contadores de 32 bits, y las filas inferiores
    tienen 4x y 2x más contadores.
    """

    def __init__(
        self,
        buckets_per_row: int,
        row_bits: tuple[int, ...] = (8, 16, 32),
        base_bits: int = 32,
        seed: int = 42,
        conservative: bool = True,
        max_tracked: int | None = None,
    ):
        self.row_bits = tuple(row_bits)
        self.rows = len(self.row_bits)
        self.base_bits = base_bits
        self.buckets_per_row = buckets_per_row
        self.seed = seed
        self.conservative = conservative

        memory_per_row = buckets_per_row * base_bits
        self.widths = [memory_per_row // b for b in self.row_bits]
        self.caps = [(1 << b) - 1 for b in self.row_bits]
        self.grid = [[0] * w for w in self.widths]

        self.max_tracked = max_tracked if max_tracked is not None else sum(self.widths)
        self.tracked: dict[object, int] = {}

    def memory_bits(self) -> int:
        return sum(w * b for w, b in zip(self.widths, self.row_bits))

    def _hash(self, row_idx: int, key: object) -> int:
        payload = f"{self.seed}:{row_idx}:{key}".encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.widths[row_idx]

    def _estimate_from(self, positions: list[int]) -> int:
        """Mínimo entre celdas NO saturadas; si todas están saturadas, el tope mayor."""
        vals = [
            self.grid[r][q]
            for r, q in enumerate(positions)
            if self.grid[r][q] < self.caps[r]
        ]
        return min(vals) if vals else max(self.caps)

    def update(self, key: object, count: int = 1) -> None:
        if count < 0:
            raise ValueError("Tower Sketch no admite incrementos negativos")

        positions = [self._hash(r, key) for r in range(self.rows)]

        if self.conservative:
            target = self._estimate_from(positions) + count
            for r, q in enumerate(positions):
                cell = self.grid[r][q]
                if cell < self.caps[r] and cell < target:
                    self.grid[r][q] = min(target, self.caps[r])
        else:
            for r, q in enumerate(positions):
                self.grid[r][q] = min(self.grid[r][q] + count, self.caps[r])

        est = self._estimate_from(positions)

        if key in self.tracked:
            self.tracked[key] = est
        elif len(self.tracked) < self.max_tracked:
            self.tracked[key] = est
        else:
            min_key = min(self.tracked, key=self.tracked.get)
            if est > self.tracked[min_key]:
                del self.tracked[min_key]
                self.tracked[key] = est

    def estimate(self, key: object) -> int:
        positions = [self._hash(r, key) for r in range(self.rows)]
        return self._estimate_from(positions)

    def query(self, threshold: float) -> list[tuple[object, int]]:
        """Devuelve candidatos cuya estimación ACTUAL (reconsultada) supera el umbral."""
        result = []
        for k in list(self.tracked.keys()):
            est = self.estimate(k)
            self.tracked[k] = est
            if est > threshold:
                result.append((k, est))
        return result
