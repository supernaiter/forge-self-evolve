# bench_capset 基準値

Cap set構成問題。空間 Z_3^n（各座標が0,1,2の長さnタプル）の部分集合で、相異なる3点
x, y, z が (x+y+z) mod 3 == 0（成分ごと）を満たす組（コンビナトリアル直線）を1つも
含まないものを cap set と呼ぶ。目的は cap set のサイズ最大化。

スコア = **float(len(capset))**（大きいほど良い）。既存2パック(bench_obp/bench_tsp)は
コストを負値化した指標だが、本パックはそのまま正の値をスコアにする。

## 構築手順（ハーネス側、信頼済みコード）

1. Z_3^n の全 3^n 点を辞書順に生成する。
2. 候補の `priority(el, n)` を全点について一度だけ計算する（状態非依存）。NaNは-infに潰す。
   floatでない返り値は候補死。
3. 未ブロックの点のうちpriority最大の点を採用する（同点は辞書順で最小インデックス）。
4. 採用点 v と、これまでに採用済みの各点 c について、第3の点 b = (-c-v) mod 3 の
   priorityを-infにブロックする（v自身も-infにブロックする）。
5. 全点が-infになるまで2〜4を繰り返す。

全ペア検査によるcap set性の実行時検証はしない（構築手順自体がcap set性を保証する設計）。
代わりに `tests/test_bench_capset.py` に、既知の直線を含む集合を検出できる自前の
`is_cap_set` 検査を回帰テストとして置いている。

## データ

乱数は使わない。決定論的な全数列挙。

| スケール | n | 用途 |
|---|---|---|
| full | 8 | 実走行。FunSearchの記録(512)と同じ次元 |
| mock | 6 | `--mock` 配管確認。厳密最大値(112)が既知の次元 |

## ローカル実測値（`baselines.json` と同値。tests/test_bench_packs.py が毎回再計算して照合）

### full スケール（n=8）

| 手法 | score |
|---|---|
| trivial（`return 0.0`、シード） | 256.0 |
| quadratic（`sum(x*x for x in el) % 3`、シード） | 293.0 |

### mock スケール（n=6）

| 手法 | score |
|---|---|
| trivial | 64.0 |
| quadratic | 71.0 |

## 参照値（未検証・シードには入れていない）

FunSearch（Nature 625, 2024）がn=8で発見した優先度関数のcap setサイズは **512**。
これは本パックのシードには**意図的に入れていない**（探索に答えを渡してしまうため）。
参照値として記載のみで、本パックの構築手順で再現したものではない。

trivial構築（n=8で256）は「素朴な下界」の代表例として文献でもよく引用される値であり、
ローカル実測の256と一致している。

## n<=6 の既知の厳密最大値（cap setサイズの数学的に確立した値。OEIS A090245）

| n | 厳密最大値 |
|---|---|
| 1 | 2 |
| 2 | 4 |
| 3 | 9 |
| 4 | 20 |
| 5 | 45 |
| 6 | 112 |

n=8の厳密最大値は未解決。FunSearchの512は現在知られている下界の記録の一つ。

## 出典

Romera-Paredes et al., "Mathematical discoveries from program search with large language
models," Nature 625 (2024)（FunSearch）。cap set構成問題はこの論文が扱った代表例の一つ。

Fei Liu, Rui Zhang, Zhuoliang Xie, Rui Sun, Kai Li, Xi Lin, Zhenkun Wang, Zhichao Lu,
and Qingfu Zhang, "LLM4AD: A Platform for Algorithm Design with Large Language Model,"
arXiv preprint arXiv:2412.17287 (2024). https://github.com/Optima-CityU/llm4ad

本パックのコードはFunSearch/LLM4ADのいずれからも移植していない。上記の数学的仕様のみを
根拠に独立実装した。LLM4ADは研究目的での利用が許諾されている。本パックを用いた成果物には
上記を引用すること。
