import hashlib
import struct


class CountSketch:
    """CountSketch (Charikar et al.) con estimador por mediana.

    Usa d filas (hash de bucket) y d funciones de signo g_r en {-1, +1}.
    La estimación por fila es g_r(k) * C[r, h_r(k)], y la estimación final
    es la mediana de las d filas (insesgada, robusta a colisiones).
    """

    def __init__(self, rows: int, buckets_per_row: int, seed: int = 42):
        self.rows = rows
        self.buckets_per_row = buckets_per_row
        self.seed = seed
        self.grid = [[0] * buckets_per_row for _ in range(rows)]
        self.max_tracked = rows * buckets_per_row
        self.tracked: dict[object, int] = {}

    def _digest(self, row_idx: int, key: object) -> bytes:
        payload = f"{self.seed}:{row_idx}:{key}".encode("utf-8")
        return hashlib.blake2b(payload, digest_size=16).digest()

    def _hash(self, row_idx: int, key: object) -> int:
        d = self._digest(row_idx, key)
        return int.from_bytes(d[:8], "big") % self.buckets_per_row

    def _sign(self, row_idx: int, key: object) -> int:
        d = self._digest(row_idx, key)
        # bit menos significativo del segundo bloque -> signo determinista
        return 1 if (d[8] & 1) == 0 else -1

    def update(self, key: object, count: int = 1) -> None:
        for r in range(self.rows):
            q = self._hash(r, key)
            g = self._sign(r, key)
            self.grid[r][q] += g * count

        est = self.estimate(key)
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
        vals = []
        for r in range(self.rows):
            q = self._hash(r, key)
            g = self._sign(r, key)
            vals.append(g * self.grid[r][q])
        vals.sort()
        m = len(vals) // 2
        if len(vals) % 2 == 1:
            med = vals[m]
        else:
            med = (vals[m - 1] + vals[m]) / 2
        # la frecuencia real no es negativa
        return int(max(0, round(med)))

    def query(self, threshold: float) -> list[tuple[object, int]]:
        """Devuelve candidatos cuya estimación ACTUAL (reconsultada) supera el umbral."""
        result = []
        for k in list(self.tracked.keys()):
            est = self.estimate(k)
            self.tracked[k] = est
            if est > threshold:
                result.append((k, est))
        return result
