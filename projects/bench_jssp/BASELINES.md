# bench_jssp 基準値

LLM4ADの `jssp_construct` タスクと同一の数学的手続きから独立実装したディスパッチ問題。

**注意: この手続きにはジョブ内の工程順序制約が無い。** 全ジョブが全機械への操作を1つずつ
持ち、機械/ジョブの空き時刻さえ揃えばどの操作も選べる。これは古典的なジョブショップ
スケジューリング問題(JSSP)ではない。Taillard等の標準JSSPベンチマーク値とは比較できない。

スコア = **-(全インスタンスの平均makespan)**（大きいほど良い、既存2パックと同じ負値化）。

## 手続き（ハーネス側、信頼済みコード）

1. `np.random.seed(2024)` を生成器の冒頭で一度だけ設定する。
2. n_instance個のインスタンスを順に生成する。各インスタンスの
   `processing_times[j][m] = randint(10, 100)`（numpyのrandint、上限排他）。
3. 全操作 O = {(job_id, machine_id, proc_time)} をジョブ外側×機械内側の順で列挙する
   （n_jobs×n_machines個）。
4. ループ: feasible = machine/jobとも空いている操作の集合。空なら残りOの先頭を強制選択。
   非空なら候補の `determine_next_operation` が選ぶ。
5. 選ばれた操作について start=max(job_status[j], machine_status[m])、end=start+p、
   job_status[j]とmachine_status[m]を両方endに更新し、Oから除去する。
6. 全操作を処理し終えたら makespan = max(job_status)。全インスタンスの平均を取り符号を
   反転してスコアとする。

## データ

| スケール | インスタンス数 | ジョブ数 | 機械数 | 用途 |
|---|---|---|---|---|
| full | 16 | 50 | 10 | 実走行 |
| mock | 16 | 10 | 5 | `--mock` 配管確認。インスタンス数は縮めていない |

## ローカル実測値（`baselines.json` と同値。tests/test_bench_packs.py が毎回再計算して照合）

### full スケール（16×50×10, seed 2024）

| 手法 | 平均makespan | score |
|---|---|---|
| **SPT**（最短加工時間優先、シード） | 5872.6875 | -5872.6875 |

### mock スケール（16×10×5, seed 2024）

| 手法 | 平均makespan | score |
|---|---|---|
| SPT | 1081.125 | -1081.125 |

## 参照値（未検証・シードには入れていない）

ECT（最早完了時刻優先: feasibleの中でstart+pが最小の操作を選ぶ）は一般的なディスパッチ
ルールの比較対象だが、探索の余地を残すため**シードには入れていない**。ローカルで
この手続きに沿って実測した値のみを記載する。

| 手法 | スケール | score |
|---|---|---|
| ECT | full | -3017.4375 |
| ECT | mock | -669.9375 |

## 出典

Fei Liu, Rui Zhang, Zhuoliang Xie, Rui Sun, Kai Li, Xi Lin, Zhenkun Wang, Zhichao Lu,
and Qingfu Zhang, "LLM4AD: A Platform for Algorithm Design with Large Language Model,"
arXiv preprint arXiv:2412.17287 (2024). https://github.com/Optima-CityU/llm4ad

問題設定の系譜は Romera-Paredes et al., "Mathematical discoveries from program search with
large language models," Nature 625 (2024)（FunSearch）に連なる。

本パックのコードはLLM4ADから移植していない。上記の数学的仕様のみを根拠に独立実装した。
LLM4ADは研究目的での利用が許諾されている。本パックを用いた成果物には上記を引用すること。
