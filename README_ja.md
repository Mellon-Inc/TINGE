# TINGE

[![PyPI](https://img.shields.io/pypi/v/tingescan)](https://pypi.org/project/tingescan/)
[![Python](https://img.shields.io/pypi/pyversions/tingescan)](https://pypi.org/project/tingescan/)
[![Downloads](https://img.shields.io/pepy/dt/tingescan?label=downloads&color=red)](https://pepy.tech/projects/tingescan)
[![CI](https://github.com/Mellon-Inc/TINGE/actions/workflows/ci.yml/badge.svg)](https://github.com/Mellon-Inc/TINGE/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/Mellon-Inc/TINGE)](https://github.com/Mellon-Inc/TINGE/blob/main/LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mellon-Inc/TINGE/blob/main/examples/quickstart.ipynb)

[English](README.md)

**Time-series Inspection for Nascent and Gradual Excursions**: センサーデータの「いつもと違う」を、どこで、いつから、どう変わったかまで見せるライブラリ

呼び出しは1回。ラベル不要。CPU のみ。

![6個のセンサーの波形を時間の順に描いた動画。まず motor の波形が灰色から赤に変わり、続いて gearbox、bearing が変わる](docs/images/quick_look.gif)

- **どこで、いつから、どう変わったか。** 1回の呼び出しで、センサーを変わった順に並べ、変わり始めた時刻と変わり方（ばらつきが増えた、鋭い山が増えた、40 Hz で脈打つ、など）を示します
- **1つのセンサーを最大9つの角度から見る。** 平均、ばらつき、周波数、脈動、ほかのセンサーとの関係などを、同じ目盛りで比べます。`1x` がいつもの範囲の端です
- **振動データにもプロセスデータにも使える。** 20 kHz の短い記録も、温度や圧力が並ぶ長い表も、そのまま渡せます
- **速い。** 7センサー、190,454行の表を、2.1 GHz の CPU 1コアで0.6秒で処理します
- **NumPy、SciPy、Matplotlib だけで実装。** 深層学習なし、GPU 不要

## 目次

- [クイックスタート](#クイックスタート)
- [インストール](#インストール)
- [自分のデータで使う](#自分のデータで使う)
- [仕組み](#仕組み)
- [角度の一覧](#角度の一覧)
- [実機の例](#実機の例)
- [評価](#評価)
- [API リファレンス](#api-リファレンス)
- [制約事項](#制約事項)
- [開発状況](#開発状況)
- [引用](#引用)
- [ライセンス](#ライセンス)

## クイックスタート

```bash
pip install tingescan
```

ブラウザでも試せます:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mellon-Inc/TINGE/blob/main/examples/quickstart.ipynb)

```python
import numpy as np
import tingescan as tg

# ── Six vibration sensors: 300 records of 2,048 samples ──────
rng = np.random.default_rng(0)
X = rng.normal(size=(300, 2048, 6))

# ── A 40 Hz pulse grows in the motor, then spreads ───────────
names = ["pump", "motor", "gearbox", "bearing", "fan", "casing"]
onset = np.array([np.inf, 160, 200, 240, np.inf, np.inf])
pulse = 1 + np.sin(2 * np.pi * 40 * np.arange(2048) / 1000)
for i in range(300):
    X[i] *= 1 + np.outer(pulse, np.maximum(i - onset, 0) / 100)

# ── Learn the first 100 records, measure the rest ────────────
scan = tg.scan(X, usual=100, names=names, fs=1000)
print(scan)
```

```text
Scan: 6 sensors x 9 angles, 300 records (first 100 learned as usual)

sensor     now            began  what changed
motor      59x  138 records ago  spread: wilder
gearbox    31x   97 records ago  spread: wilder
bearing    22x   56 records ago  spread: wilder
fan      usual                -  -
casing   usual                -  -
pump     usual                -  -

Changed, first to change first: motor, gearbox, bearing
Figures: .plot(), .plot('motor')   All changes: .changes()
```

モーター、ギアボックス、軸受の順に変わったことが分かります。ここから4つの図で、機械全体から1つの周波数まで順に見ていけます。波形は、いつもどおりの間は灰色で、離れるほど濃い色になります。縦の線が変化の始まりです。

```python
scan.plot()  # every signal, and where it changed
scan.plot("motor")  # one signal, seen from every angle
scan.compare("motor", "rhythm")  # one angle, usual against now
scan.replay("motor")  # is it rare? now against forgotten pieces of usual
```

![6個のセンサー、300記録の波形。motor の変化は記録161で始まり、gearbox と bearing が続く](docs/images/quick_look.png)

![motor の波形と、9つの角度の距離。spread、spikes、rhythm、relation がいつもの状態から外れた](docs/images/quick_look_motor.png)

| `scan.compare("motor", "rhythm")` | `scan.replay("motor")` |
|---|---|
| ![motor は40 Hz で脈打つようになり、その強さはいつもの23倍](docs/images/quick_look_rhythm.png) | ![motor の spread は最大70倍まで外れた。いつもの記録を忘れて見直した場合は最大1.1倍](docs/images/quick_look_replay.png) |

## インストール

```bash
pip install tingescan
```

Python 3.11 以上が必要です。パッケージ名は `tingescan` です。PyPI の `tinge` は別のプロジェクトです。ソースから入れる場合:

```bash
git clone https://github.com/Mellon-Inc/TINGE.git
cd TINGE
pip install .
```

## 自分のデータで使う

```python
from pathlib import Path

import pandas as pd

# ── One long table: temperatures, pressures, currents ────────
df = pd.read_csv("sensors.csv", index_col="time", parse_dates=True)
scan = tg.scan(df, usual=20_000, window=180, step=90)

# ── One file per record: vibration ───────────────────────────
files = sorted(Path("records").glob("*.npy"))  # each (n_samples, n_sensors)
scan = tg.scan((np.load(f) for f in files), usual=240, fs=20_000)

# ── A batch process: learn whole normal runs as well ─────────
scan = tg.scan(run, usual=600, earlier_runs=[monday, tuesday])
```

結果をいちばん左右するのは `usual` です。先頭から何記録（表なら何行）を「いつも」として学ぶかを決めます。その機械がふだんする動きをすべて含み、50記録以上ある区間を選んでください。停止中のデータ、設定値、季節の扱いと、どれだけ学べばよいかは、[ガイド（英語）](docs/guide.md)にあります。

## 仕組み

あるセンサーの1つの記録を、1つの角度から測った値を `v` とします。TINGE は、`v` が「いつも」の値からどれだけ離れたかを、正常に動いていた間のずれの大きさを単位にして測ります。

```
distance = |v − median| / (spread × edge)
```

![motor の記録から、1つの角度の値、9つの角度の距離、変わり始めた時刻までの流れ](docs/images/how_it_works.png)

1. **要約する。** 各記録を、最大9つの[角度](#角度の一覧)で要約します。直近の記録の移動中央値を取り、値を安定させます
2. **「いつも」を学ぶ。** `usual` の前半から、角度ごとの中央値とばらつき（正規分布に合わせた MAD）を求めます。後半から、いつもの範囲の端を決めます。端は、正常な記録がいちばん離れた距離に余裕を足した値で、最低でもばらつき2つ分（`spectrum` は1つ分）です。プロセスデータでは、学んだ量が少ないほど余裕を大きく取ります
3. **測る。** その後の記録すべてについて、角度ごとの距離を求めます。`1x` がいつもの範囲の端です
4. **変化かどうかを決める。** 変化とみなすのは、いつもの範囲の端を越え、かついつもの変動の3倍以上になった状態が、続く `hold` 記録の80%以上で保たれたときです。振動データでは、センサーごとに、いちばん変わった2つの角度を対数で平均して判断します。`level` と `relation` は、表示するだけで判断には使いません。プロセスデータでは、各センサーをほかの全センサーから予測し、おもに予測から外れた分で判断します。負荷が少し上がって全センサーが一緒に動いただけなら、「いつも」のままです
5. **始まりを決める。** 変化の始まりは、判断に使う角度のどれかが最初にいつもの範囲の端を越えた時点から、移動中央値と記録の長さによる遅れを引いて求めます。プロセスデータでは、その後にいつもの範囲を外れたか、それまでより遠くへ外れ、今もその状態にあるほかのセンサーも、同じ変化の一部として一覧の後ろに加えます。センサーは変わった順に並びます
6. **見直す。** 「いつも」を一部分ずつ順に忘れ、その部分を初めて見る記録として測り直します。正常な機械でも、同じ測り方でどこまで離れるかが分かります

## 角度の一覧

| 角度 | 見ているもの |
|---|---|
| `level` | 平均 |
| `spread` | ばらつきの大きさ |
| `trend` | 記録の中での上がり下がり |
| `skew` | 分布の偏り |
| `spikes` | 鋭い山 |
| `smoothness` | 隣り合う値の近さ |
| `spectrum` | どの周波数が強いか（256サンプル以上の記録） |
| `rhythm` | 振幅の規則的な脈動（2,048サンプル以上の記録） |
| `relation` | ほかのセンサーからの予測とのずれ（2センサー以上） |
| `moves` | 自分の直前の動きからも、ほかのセンサーからも説明できない急な動き（ゆっくりした信号が2つ以上ある長い表） |

角度は自分でも足せます。1つの記録を受け取り、センサーごとに1つの数値を返す関数か、[変換（英語）](docs/parts.md)を渡してください。組み込みの角度と同じように、表と図に出ます。

```python
scan = tg.scan(
    X,
    usual=100,
    angles={
        "peak": lambda record: np.abs(record).max(axis=0),
        "slope": tg.Slope(window=31),
    },
)
```

## 実機の例

地下鉄車両の空気圧縮機の4週間分のデータです（[MetroPT-3](https://doi.org/10.24432/C5VW3R)、CC BY 4.0）。最初の3週間を「いつも」として学びました。

![空気圧縮機の7センサーの4週間分の波形と、最後の14時間の拡大図。最終日に7本のうち6本が変わる](docs/images/air_compressor.png)

最終日の14:30から19:00まで、空気漏れがあったと報告されています。圧縮機は数分おきに圧縮と空転を切り替えていましたが、14:25からは休みなく圧縮を続けています。TINGE は、`H1`、`TP2`、`Motor_current`、`Oil_temperature` の変化の始まりを14:27、圧力の `TP3` と `Reservoirs` の始まりを15:42としました。始まりの時刻は、変化が続いた後にさかのぼって求めたものです。15:50までのデータで調べると、まだどのセンサーも変化として出ません。波形が途切れているところは、記録の抜けです。記録の全期間は7か月で、設定はこのデータで調整しました。全期間では、報告された漏れ4件のうち2件に、どちらも漏れが始まった後で印が付き、正常な21週のうち1週にも印が付きました。[`examples/air_compressor.py`](examples/air_compressor.py) を実行すると、データをダウンロードして同じ図を作れます。

手順を1つずつ追うノートブックもあります:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mellon-Inc/TINGE/blob/main/examples/air_compressor.ipynb)

## 評価

公開データで、TINGE が印を付けた割合です。規則を決めるときに、ここに挙げた事例は使っていません。ただし、油井は同じデータ集の別の井戸を使いました。

| データ | 印が付いた異常 | 印が付いた正常な区間 |
|---|:---:|:---:|
| [油井](https://doi.org/10.6084/m9.figshare.29205836)、海上の14本。ゆっくり進む変化は別に集計 | 32件中18件（56%） | 60区間中6区間（10%） |
| [回分蒸留](https://doi.org/10.5281/zenodo.22250958)、実験室の蒸留塔 | 37件中30件（81%） | 72区間中34区間（47%） |

事前に決めた目標は、異常の70%以上に印が付き、正常な区間の印が10%以下に収まることでした。両方を満たしたデータはありません。回分運転は、始めと終わりで状態が違います。正常な運転をもう1回分学ぶと（`earlier_runs`）、蒸留塔の結果は37件中27件と72区間中4区間になりました。この設定は、最初の結果を見た後に試したものです。

別の手法と並べた比較もあります。およそ半分を故障のある件から選んだデータです。[地域熱供給](https://doi.org/10.5281/zenodo.19496480)では、故障の報告で終わる54件中8件と、それ以外の65件中0件に印が付きました。[ハードディスク](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data)では、故障した348台中104台と、動き続けた389台中25台に印が付きました。故障がまれな現場では、印の多くが正常な機械に付くことになります。手順、すべての判定、比べた手法は [docs/evidence.md（英語）](docs/evidence.md) にあります。

## API リファレンス

### `tg.scan(X, usual=0.25, *, names, time, unit, fs, window, step, smooth, hold, common, angles, earlier_runs)`

| 引数 | 説明 |
|---|---|
| `X` | 記録の配列 `(n_records, n_samples, n_sensors)`、記録を順に返すイテラブル、または表 `(n_times, n_sensors)` |
| `usual` | 「いつも」として学ぶ記録（表なら行）の数、または `X` に占める割合 |
| `names`, `time`, `unit` | センサー名と時刻。DataFrame ならそこから読み取る |
| `fs` | 記録の中の1秒あたりのサンプル数。周波数を Hz で示すために使う |
| `window`, `step` | 表を区切るときの、1記録の行数と、次の記録までの行数 |
| `smooth`, `hold` | 移動中央値に使う記録の数と、変化とみなすまでに続く記録の数 |
| `common` | 大半のセンサーに共通する動きを取り除く。似たセンサーが5つ以上あるとき用 |
| `angles` | 自分で足す角度（名前と関数） |
| `earlier_runs` | `X` より前に学んでおく、正常な運転のデータ |

**戻り値**は `Scan` です。

| メンバー | 説明 |
|---|---|
| `print(scan)`, `.to_frame()` | 結果の表。テキストまたは pandas の DataFrame |
| `.changed` | 変わったセンサーの名前。変わった順 |
| `.changes()` | センサーと角度ごとの、長く続いた変化のうちいちばん新しいもの |
| `.plot()`, `.plot(sensor)` | 全センサーの波形、または1つのセンサーの波形と全角度の距離。どちらにも変化の始まりが付く |
| `.compare(sensor, angle)` | 「いつも」と今の比較 |
| `.replay(sensor, angle=None)` | 今の状態と、「いつも」の一部を忘れて見直した結果の比較 |

図は Matplotlib の Figure です。ノートブックではそのまま表示され、`.savefig("name.png")` で保存できます。

ほかに、時刻ごとに1つの異常スコアを出す[変換と検知器（英語）](docs/parts.md)と、過去の故障から[残り時間（英語）](docs/time-left.md)を推定する試験的な機能があります。残り時間は、シミュレーションのエンジンでしか試していません。

## 制約事項

- **見せるのは変化で、故障の予測はしません。** 新しい製品、負荷、季節も変化として出ます。印が付かない故障も多くあります。印は、確認する場所の目安として読んでください
- **ゆっくり進む変化。** 油井で何日もかけて塩がたまる変化は、28件中4件にしか印が付きませんでした
- **一緒に変わるセンサー。** プロセスデータでは、同じ部品に付いたセンサーが互いに連動したまま変わると、印が付かないことがあります。`scan.changes()` の一覧には出ます
- **振動データの平均。** 速い信号の `level` は、図には出ますが変化の大きさには数えません。`scan.changes()` の一覧には出ます
- **設定値。** プロセスデータで、「いつも」の間に一度も動かなかったセンサーは、最初に動いた時刻だけを示し、変化かどうかは判定しません

## 開発状況

公開したばかりの版です。バージョン 1.0 までは API が変わることがあります。変更点は [CHANGELOG.md（英語）](CHANGELOG.md) にあります。

## 引用

研究で TINGE を使うときは、次のように引用してください。

```bibtex
@software{tinge2026,
  title  = {{TINGE}: Time-series Inspection for Nascent and Gradual Excursions},
  author = {{Mellon Inc.}},
  year   = {2026},
  url    = {https://github.com/Mellon-Inc/TINGE}
}
```

## ライセンス

Apache License 2.0（[LICENSE](LICENSE)）
