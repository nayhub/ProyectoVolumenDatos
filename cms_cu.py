import hashlib

class CountMinSketchCU:
    """Count-Min Sketch con actualización conservativa (CMS-CU).

    Diferencia con el CMS clásico:
      - CMS clásico: en cada update se incrementa en +1 las `rows` celdas de la clave.
      - CMS-CU: se calcula primero la estimación actual (mínimo de las celdas)
        y solo se suben las celdas que quedarían por debajo de (mínimo + 1).
        Así se evita inflar contadores que ya estaban sobreestimados por colisiones.

    Sigue garantizando que estimate(k) >= frecuencia real de k (nunca subestima),
    pero el error de sobreestimación es menor o igual que en el CMS clásico.
    Nota: con actualización conservativa no se soportan decrementos/borrados.
    """

    def __init__(self, rows: int, buckets_per_row: int, seed: int = 42,
                 max_tracked: int | None = None):
        self.rows = rows
        self.buckets_per_row = buckets_per_row
        self.seed = seed
        self.grid = [[0] * buckets_per_row for _ in range(rows)]
        # Capacidad del diccionario de candidatos a heavy hitters.
        self.max_tracked = max_tracked if max_tracked is not None else rows * buckets_per_row
        self.tracked: dict[object, int] = {}

    def _hash(self, row_idx: int, key: object) -> int:
        payload = f"{self.seed}:{row_idx}:{key}".encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.buckets_per_row

    def update(self, key: object, count: int = 1) -> None:
        if count < 0:
            raise ValueError("CMS-CU no admite incrementos negativos")

        # 1) Posiciones de la clave en cada fila y estimación actual.
        positions = [self._hash(r, key) for r in range(self.rows)]
        current_min = min(self.grid[r][q] for r, q in enumerate(positions))

        # 2) Actualización conservativa: subir solo hasta (mínimo + count).
        target = current_min + count
        for r, q in enumerate(positions):
            if self.grid[r][q] < target:
                self.grid[r][q] = target

        # 3) Mantener el conjunto de candidatos a heavy hitters.
        est = target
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
        return min(self.grid[r][self._hash(r, key)] for r in range(self.rows))

    def query(self, threshold: float) -> list[tuple[object, int]]:
        """Devuelve candidatos cuya estimación ACTUAL (reconsultada) supera el umbral."""
        result = []
        for k in list(self.tracked.keys()):
            est = self.estimate(k)
            self.tracked[k] = est
            if est > threshold:
                result.append((k, est))
        return result

