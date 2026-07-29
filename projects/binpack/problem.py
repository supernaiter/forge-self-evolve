"""binpack: FunSearch型の実戦テンプレート。
LLMはPython関数 priority(item, bins) を変異させ、V0が実データシミュレーションで採点する。
このパターン（コード＝解表現、実行＝検証）が発明ハーネスの本命。
実行: FORGE_CHEAP_* を設定して python cli.py projects/binpack"""
import random

_rng = random.Random(42)
DATASETS = [[_rng.randint(20, 100) for _ in range(120)] for _ in range(5)]
CAPACITY = 150

TEMPLATE = '''def priority(item, bins):
    """itemを入れるbinを選ぶ。binsは各binの残容量リスト。入るbinのindexを返す。"""
    best, best_i = -1, -1
    for i, cap in enumerate(bins):
        if cap >= item and cap - item > best:
            best, best_i = cap - item, i
    return best_i
'''


class Problem:
    DESCRIPTION = (
        "Invent an online bin-packing heuristic priority(item, bins). "
        "bins is the list of remaining capacities. Return the index of the bin to use "
        "(-1 for a new bin). Goal: minimize the number of bins used. "
        "Pure standard Python only. No imports allowed."
    )

    def seed(self):
        return [TEMPLATE]

    def score(self, cand: str):
        if "import" in cand or "__" in cand or "open(" in cand or "exec" in cand:
            return float("-inf"), False
        ns = {}
        exec(compile(cand, "<cand>", "exec"), {"__builtins__": {"len": len, "range": range,
             "enumerate": enumerate, "min": min, "max": max, "abs": abs, "sorted": sorted}}, ns)
        fn = ns.get("priority")
        if not callable(fn):
            return float("-inf"), False
        import signal

        def _timeout(signum, frame):
            raise TimeoutError()
        old = signal.signal(signal.SIGALRM, _timeout)
        signal.alarm(10)  # while True等の暴走候補で探索全体が止まるのを防ぐ
        try:
            return self._simulate(fn)
        except TimeoutError:
            return float("-inf"), False
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)

    def _simulate(self, fn):
        total_bins = 0
        for items in DATASETS:
            bins = []
            for it in items:
                try:
                    i = fn(it, bins)
                except Exception:
                    return float("-inf"), False
                if isinstance(i, int) and 0 <= i < len(bins) and bins[i] >= it:
                    bins[i] -= it
                else:
                    bins.append(CAPACITY - it)
            total_bins += len(bins)
        return -total_bins / len(DATASETS), True  # bin数最小化 → 負値最大化
