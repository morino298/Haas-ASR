<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/haas-asr-logo-dark.png">
    <img src="assets/haas-asr-logo-light.png" alt="Haas-ASR" width="400">
  </picture>
</p>

<!-- TODO(release): update the blog post link to the v1.5 post at release. -->
<p align="center">
  🤗 <a href="https://huggingface.co/third-intelligence/Haas-ja-v1.5">Model</a>&nbsp;&nbsp;|&nbsp;&nbsp;🖥️ <a href="https://huggingface.co/spaces/third-intelligence/Haas-ja-v1.5">Demo</a>&nbsp;&nbsp;|&nbsp;&nbsp;📑 <a href="https://third-intelligence.com/ja/posts/haas-ja-v1-release">Blog</a>&nbsp;&nbsp;|&nbsp;&nbsp;📊 <a href="https://huggingface.co/datasets/third-intelligence/asr-ja-bench">Benchmark</a>&nbsp;&nbsp;|&nbsp;&nbsp;📏 <a href="https://github.com/third-intelligence/jacer">jacer</a>
</p>

<p align="center">
  <a href="README.md">English</a>&nbsp;&nbsp;|&nbsp;&nbsp;<b>日本語</b>
</p>

音声認識モデル **Haas**（Hear Anything At Speed）の推論コードです。

## アップデート

- **2026-12-18**: **Haas-ja-v1.5**
  （[モデルカード](https://huggingface.co/third-intelligence/Haas-ja-v1.5)）を公開しました。[出力スタイル（逐語表記／意図表記）](#出力スタイル)、[リアルタイム書き起こし](#リアルタイム書き起こし)、[フォーカスモード](#フォーカスモード)、[高速推論エンジン](#高速推論エンジン)、[オンデバイス推論](#オンデバイス推論)を追加しました。また、[カスタム語彙](#カスタム語彙)を更新し、登録した語が実際には話されていない箇所に誤って出力されにくくなりました。
- **2026-10-22**: **Haas-ja-v1.0**
  （[モデルカード](https://huggingface.co/third-intelligence/Haas-ja-v1.0)）を初公開しました。評価結果は [docs/Haas-ja-v1.0.md](docs/Haas-ja-v1.0.md) にまとめています。

## 概要

最新リリースの **Haas-ja-v1.5** は、FastConformer エンコーダと Kimi Delta Attention（KDA）を予測ネットワークに用いた Token-and-Duration Transducer（TDT）デコーダによる日本語音声認識モデルです。1 つの重みでオフライン認識とストリーミング認識の両方に対応し、出力スタイル（逐語表記 `verbatim`／意図表記 `intended`）の切り替えや、雑音やほかの人の声が重なる場面でも登録した話者の発話に絞って認識できるフォーカスモードを備えています。

![Haas-ja-v1.5 アーキテクチャ](assets/ja/architecture.png)

## 対応モデル

本パッケージはすべての Haas モデルを実行できます。モデルが対応していない機能（Haas-ja-v1.0 で `mode=` や話者埋め込み、ストリーミングを指定した場合など）は、エラー（`ValueError`）になります。

| 機能 | [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) | [Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) |
|---|:-:|:-:|
| オフライン・長時間音声の書き起こし | ✓ | ✓ |
| [カスタム語彙](#カスタム語彙)、[話者ラベル](#話者ラベルnemotron-3-diarization) | ✓ | ✓ |
| [高速推論エンジン](#高速推論エンジン)、[オンデバイス推論](#オンデバイス推論) | ✓ | ✓ |
| [リアルタイム書き起こし](#リアルタイム書き起こし)：下書きと確定 | ✓ | ✓ |
| [出力スタイル](#出力スタイル) | ✓ | |
| [リアルタイム書き起こし](#リアルタイム書き起こし)：ストリーミング認識 | ✓ | |
| [フォーカスモード](#フォーカスモード) | ✓ | |
| 評価結果 | [下記](#評価結果) | [docs/Haas-ja-v1.0.md](docs/Haas-ja-v1.0.md) |

## 評価結果

6 つの公開データセット（JVS の通常・ささやき声・裏声を含む 8 サブセット、合計 19,817 発話／25.58 時間）からなる [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) v2.0 で、**Haas-ja-v1.5** の CER strict（音声長による加重平均）は **5.11%**（flex **2.97%**／kana **2.13%**）となりました。Haas-ja-v1.0（6.00%）から相対で 15% 改善し、評価したオープンモデルの中で最も高い精度を達成しています。

![asr-ja-bench v2.0 における各モデルの CER strict（音声長による加重平均）](assets/ja/v1.5_cer_bars.png)

次の表は、各モデルの CER をサブセットごとに示したものです（加重平均と RTFx も併記）。各セルの上段は strict、下段は flex / kana です（単位は %、低いほど性能が良い）。

![asr-ja-bench v2.0 における各モデルの CER と RTFx](assets/ja/v1.5_cer_table.png)

推論速度については、高速推論エンジン（`haas_asr.fast`）を NVIDIA H200 1 枚・バッチサイズ 512 で動かした場合の Haas-ja-v1.5 の RTFx が **23,217**（1 時間の音声を約 0.16 秒で書き起こせる速度）となり、Haas-ja-v1.0 の公開時の推論コード（同じ GPU・バッチサイズ・ベンチマークで 3,162 RTFx）の約 **7.3 倍** に高速化しました。

![NVIDIA H200 1 枚でのオープンモデルの推論速度（RTFx）](assets/ja/v1.5_rtfx_bars.png)

推論コストに換算すると、Haas-ja-v1.5 は **1 ドルあたり 1,752〜2,348 時間**（音声 1 時間あたり約 US\$0.0004〜0.0006）の音声を書き起こすことができます。これは MAI-Transcribe 2・2.5（音声 1 時間あたり US\$0.10）と比べても約 **175 分の 1** のコストです。

![認識精度（100 - CER strict）と 1 ドルあたりの書き起こし時間数](assets/ja/v1.5_accuracy_vs_cost.png)

<!-- TODO(release): confirm v1.5 blog post URL. -->
ストリーミング認識、ノイズ頑健性（`asr-ja-noise-bench`）、フォーカスモード、句読点の評価、オンデバイスモデルなどの詳細な結果については、[リリースブログ](https://third-intelligence.com/ja/posts/haas-ja-v1-5-release)をご覧ください。過去のリリース結果は [Haas-ja-v1.0](docs/Haas-ja-v1.0.md) にまとめています。

## はじめに

### 動作要件

- **Python:** Python 3.11 以上、NeMo 2.7（`uv sync` または `pip` で自動的にインストールされます）。NVIDIA GPU（CUDA）、Apple Silicon（MPS）、CPU で動作します。オプションの Nemotron-3-Diarization 連携（`examples/speakers/`、`demos/diarizer/`）を使う場合のみ Python 3.12 が必要です。
- **オンデバイス（任意）:** Core ML（macOS 15+ / iOS 18+）、GGUF（CMake 3.18+ および C++17）、ONNX Runtime — 推論時に PyTorch は不要です。

### インストール

リポジトリをクローンし、[uv](https://docs.astral.sh/uv/) でインストールします（`uv.lock` に固定された検証済みバージョンを使用します）。

```bash
git clone https://github.com/third-intelligence/Haas-ASR.git
cd Haas-ASR
uv sync
uv run python examples/quickstart.py --model third-intelligence/Haas-ja-v1.5 example.wav
```

既存の環境へパッケージとしてインストールする場合は `pip` を使用できます。

```bash
pip install "haas-asr @ git+https://github.com/third-intelligence/Haas-ASR.git"
```

### クイックスタート

```python
import haas_asr
import haas_asr.fast

model = haas_asr.load_model(
    "third-intelligence/Haas-ja-v1.5", device="auto"
)  # "cuda" / "mps" / "cpu" も指定可
fast = haas_asr.fast.accelerate(model)

audio = haas_asr.load_audio("example.wav")  # WAV / FLAC / MP3 / OGG -> 16 kHz モノラル float32
texts = fast([audio])  # 短い音声（30 秒以下）
print(texts[0])

# 長時間音声（30 秒超）：無音区間で分割しバッチ処理で書き起こし
long_text = haas_asr.transcribe_longform(model, haas_asr.load_audio("recording.flac"))
```

`haas_asr.fast.accelerate(model)` は CUDA・MPS・CPU 向けの高速推論エンジンをモデルに適用します（`transcribe_longform`、`LiveSession`、`StreamSession`、`transcribe_streaming` も自動的に高速化されます）。NeMo 標準の推論経路を使いたい場合は `haas_asr.transcribe(model, [audio])` を直接呼び出してください。`load_model` は通常の NeMo `ASRModel` を返します。`ASRModel.from_pretrained` を直接呼ぶ場合は、カスタムモデルクラスを登録するため先に `import haas_asr` を実行してください。実行可能なスクリプト例は [`examples/`](examples/) にあります。

## 主な機能

### 出力スタイル

Haas-ja-v1.5 では、次の 2 つの出力スタイルを切り替えられます。

- `verbatim`（デフォルト・逐語表記）：フィラーや言い直しも含めて発話の通りに書き起こします。
- `intended`（意図表記）：フィラーや言い直しを除いた自然な文章として書き起こします。

```python
model.modes  # ['verbatim', 'intended']
texts = fast([audio], mode="intended")
model.set_mode("intended")  # 以降の呼び出しのデフォルトに設定
```

`transcribe`、`transcribe_longform`、`LiveSession`、`StreamSession` など、いずれの API も `mode=` に対応しています。

### リアルタイム書き起こし

`LiveSession` は、マイクや通話のように途切れなく届く音声を受け取りながら書き起こします。音声は任意の長さに分けて渡すことができ、その時点までの書き起こし結果をいつでも取得できます。

```python
live = haas_asr.LiveSession(model)  # ストリーミング認識
# 引数の例（下書きと確定、意図表記、フォーカスモード、カスタム語彙）:
# live = haas_asr.LiveSession(model, method="draft", mode="intended", speaker=voiceprint, vocabulary=vocabulary)
for samples in microphone():  # 16 kHz モノラル float32、任意のブロック長
    live.push(samples)
    while live.step():
        pass
    print(live.text + live.draft)  # 確定した文字と、それに続く下書き（下書きは "draft" のみ）
text = live.flush()
```

音声を無音区間でフレーズに区切り、各フレーズを次のどちらかの方式で書き起こします（仕組みは下の図を参照してください）。

- **ストリーミング認識**（`method="stream"`、デフォルト）：出力した文字はその場で確定します。
- **下書きと確定**（`method="draft"`、Haas-ja-v1.0 でも利用可能）：フレーズの途中は下書きを表示して随時更新し、フレーズが終わった時点で確定します。ストリーミング認識より精度が高いため、すぐに書き起こし結果を確定することより精度を優先したい場面に向いています。

![「下書きと確定」（a）とストリーミング認識（b）で、受け取った音声が文字になるまでの流れ](assets/ja/v1.5_streaming_methods.png)

確定したフレーズとその時刻は `live.phrases` で取得でき、区切り方は `phrases=haas_asr.PhraseConfig(...)` で変更できます。リアルタイムデモでは両方の方式を選べます。詳しくは [`demos/README.md`](demos/README.md) を参照してください。

#### ストリーミング認識の遅延

ストリーミング認識では、音声を 80 ms のフレーム単位で処理し、チャンクとその先の音声（右コンテキスト）が届いた時点で文字を出力します。アルゴリズム遅延は `(chunk + right) × 80 ms` です（実際の遅延には計算時間も加わります）。チャンクと右コンテキストは `LiveSession(model, chunk=..., right=...)` で指定でき、`chunk` には 1 または 2 を指定してください。

- `chunk=2`、`right=7〜12`（**0.72〜1.12 秒**。デフォルトは `right=8` の 0.80 秒）
- `chunk=1`、`right=6〜7`（**0.56〜0.64 秒**）：遅延をより短くしたい場合（処理速度は `chunk=2` の約半分）

遅延を 0.56 秒未満にすると、CER が大きく悪化します。

![asr-ja-bench v2.0 でのストリーミング CER strict とアルゴリズム遅延・スループット](assets/ja/v1.5_stream_cer_vs_latency.png)

#### 1 発話ずつのストリーミング認識

独自の音声区間検出を使う場合や、通話システムで話者の交代ごとに音声が分かれている場合など、音声があらかじめ発話ごとに分かれているときは、区切りを行わない `StreamSession` で 1 発話ずつストリーミング認識できます。

```python
session = haas_asr.StreamSession(model)  # デフォルト: chunk=2, right=8 (0.80 s)
for samples in utterance_audio():
    session.push(samples)
    while session.ready():
        session.step()
    print(session.text)  # 出力した文字はその場で確定
text = session.flush()
```

複数の音声をまとめてストリーミング認識で評価したい場合は、バッチ対応の `haas_asr.transcribe_streaming(model, audios, chunk=2, right=8)` を利用できます。

### フォーカスモード

対象の話者だけが話している音声（0.5〜60 秒のエンロール音声）から内蔵の話者エンコーダ（[ReDimNet2](https://github.com/PalabraAI/redimnet2)）で話者埋め込みを抽出し、雑音がある場面やほかの人の声が重なる場面でもその話者の発話に絞って書き起こします。ただし、ほかの人の声が完全に除外されるとは限りません。

```python
enrollment = haas_asr.load_audio("speaker.wav")
voiceprint = haas_asr.embed_speaker(model, enrollment)

texts = fast([audio], speaker=voiceprint)
live = haas_asr.LiveSession(model, speaker=voiceprint)

# 1 バッチ内で複数話者と条件付けなし（None）を混在させることも可能
texts = fast([a, b, c], speaker=[vp_a, None, vp_c])
```

話者埋め込みを渡さない場合（または `None` の要素）は、通常の認識と同じ動作になります。

![フォーカスモード：2 話者の重なり発話での CER strict と SIR](assets/ja/v1.5_focus_cer_vs_sir.png)

JVS と SpeechBSD から作成した 2 話者の重なり発話（SIR 5 dB）では、フォーカスモードにより CER strict が 21.54% から 5.84% に下がります。重なりのない音声では、エンロールなしとほぼ同じ精度です（4.14% と 4.25%）。

### カスタム語彙

固有名詞や専門用語を、任意の読み（主にかな表記）とあわせて登録すると、デコード時にブーストされ、指定した表記で出力されます。

```python
vocabulary = haas_asr.Vocabulary(
    {"Haas": ["ハース"], "Third Intelligence": ["サードインテリジェンス"]}
)
texts = fast([audio], vocabulary=vocabulary)
long_text = haas_asr.transcribe_longform(model, audio, vocabulary=vocabulary)
live = haas_asr.LiveSession(model, vocabulary=vocabulary)
```

- **ブーストとガード：** 登録した読みを NeMo の [GPU phrase boosting](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/asr_customization/word_boosting.html) でブーストします。ブースト強度（`alpha`）は登録語数に応じて自動調整されます（20 語以下は `2.0`、500 語以上は `1.25` まで低下。`alpha=` で手動指定も可能）。誤変換を防ぐため、音声が含まれない区間はブーストせず、1 回のエンコーダ計算から通常デコードとブーストありデコードの両方を実行して（処理時間は約 1.3 倍）、登録語全体が一致した変更だけを採用します。ストリーミングでも同様に処理され、一度出力された文字はあとから変わりません。
- **表記の一致条件：** 英字の大文字・小文字、全角・半角、空白の有無は区別しません。ひらがなで登録した読みはひらがな・カタカナの両方に一致しますが、カタカナで登録した読みはカタカナ語として独立して現れた場合のみ一致します（別のカタカナ語の一部には一致しません。複合語を対象にしたい場合は複合語ごと登録してください）。

```bash
uv run python examples/transcribe_longform.py --model third-intelligence/Haas-ja-v1.5 \
    example.flac --words "Haas=ハース,ハウス" "Third Intelligence=サードインテリジェンス"
```

### 話者ラベル（Nemotron-3-Diarization）

NVIDIA の話者分離モデル [Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) と組み合わせることで、話者ラベル付きの文字起こしを行えます。

```bash
uv run --project examples/speakers python examples/speakers/transcribe_with_speakers.py \
    example.wav --fast
```

```
[00:00:00.8] Speaker 1: 本日はよろしくお願いします
[00:00:03.1] Speaker 2: こちらこそ、よろしくお願いします
```

Nemotron-3-Diarization は `haas-asr` が指定しているバージョンより新しい NeMo を必要とするため、[`examples/speakers/`](examples/speakers/) が専用の `uv` 環境を使用します（本体の環境には影響しません）。`--words` でカスタム語彙も併用できます。

## 高速推論エンジン

`haas_asr.fast` は、`haas_asr.transcribe` と同じ推論処理を **CUDA**・**CPU**・**Apple Silicon（MPS）** 向けに高速化しています。

- **CUDA:** Blackwell の動的 MXFP8、Hopper の動的 FP8 + AOTInductor、Ampere 以降の BF16、独自 Triton カーネル、CUDA Graph による TDT デコーダ
- **CPU:** 純 PyTorch の KDA バックエンド（CUDA・Triton 不要、`HAAS_KDA_BACKEND=torch` でも指定可能）、ハードウェア BF16（AMX / AVX-512）または FP32、最適化 Conformer スタック、高速 CPU TDT デコーダ（古い x86 CPU 向けの `precision="int8"` や `torch.set_num_threads(...)` に対応）
- **Apple Silicon（MPS）:** Metal 上の最適化 BF16 エンコーダと float32 高速 CPU TDT デコーダ

```python
fast = haas_asr.fast.accelerate(model)
for texts in fast.pipelined(batches):  # バッチ間でエンコードとデコードを並列実行
    ...
```

初回の呼び出しはエンコーダのコンパイルに時間がかかるため、速度を計測する前に数件の音声でウォームアップしてください。一部の最適化カーネルでは数値の丸め方が異なるため、NeMo 標準の推論と比べてわずかに出力が異なる場合があります。詳細は [docs/fast-inference.md](docs/fast-inference.md) および [`examples/transcribe_fast.py`](examples/transcribe_fast.py) を参照してください。

## オンデバイス推論

NVIDIA GPU や PyTorch なしでローカル端末上でも動作します。`Haas-ja-v1.5` のオフライン・長時間音声・ストリーミング・出力スタイル・フォーカスモード・カスタム語彙（および `Haas-ja-v1.0` のオフライン・カスタム語彙）に対応しています。

- **Core ML**（[`ondevice/coreml/README.md`](ondevice/coreml/README.md)）：macOS 15+ / iOS 18+ 向け（Apple GPU・Neural Engine・CPU で動作する Swift パッケージ `HaasCoreML`、CLI、SwiftUI 音声入力アプリ）。
- **GGUF**（[`ondevice/gguf/README.md`](ondevice/gguf/README.md)）：macOS / Linux / Windows / Android NDK 向け（[ggml](https://github.com/ggml-org/ggml) ベースの単一 C++17 バイナリ `haas-gguf`、Metal・CPU および任意の BLAS / Vulkan / CUDA）。
- **ONNX Runtime**（[`ondevice/onnx/README.md`](ondevice/onnx/README.md)）：Windows / Linux / macOS / Android 向け（PyTorch 不要のランナー `ondevice.onnx`、オンデバイスでの話者登録にも対応）。

機能比較表、ベンチマーク、変換・ビルド手順の詳細は [`ondevice/README.md`](ondevice/README.md) をご覧ください。

## デモ

お使いのマシン（CUDA GPU、Apple Silicon MPS、または CPU；デフォルトで `haas_asr.fast` を使用）で動かせるローカルブラウザデモを用意しています。ファイルアップロード・マイク録音によるバッチ推論と、マイク・ファイル再生によるリアルタイム推論（ストリーミング認識または「下書きと確定」）の両方に対応し、出力スタイル、カスタム語彙、フォーカスモード、TXT/SRT ダウンロード、さらにオプションで Nemotron-3-Diarization による話者ラベルも利用できます。

```bash
uv sync --group demo
uv run python -m demos.app      # http://localhost:7860 を開く
```

オプションや話者ラベルの有効化手順は [`demos/README.md`](demos/README.md) を参照してください。

## 評価の再現

上記の評価結果は [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) v2.0 で計測しています。データセットリポジトリにはサンプル一覧と `rebuild.py` のみが含まれるため、データセットカードの案内に従って手元でデータセット（`asr-ja-bench-v2.0/`）を構築したうえで、`--bench` にそのディレクトリを指定して実行します。

```bash
uv sync --group eval

# 高速推論エンジン（デフォルトの精度・バックエンド；bfloat16 は --precision bf16 を指定）
uv run python examples/evaluate_asr_ja_bench.py \
    --model third-intelligence/Haas-ja-v1.5 --bench path/to/asr-ja-bench-v2.0 --fast

# NeMo 標準推論（bfloat16）
uv run python examples/evaluate_asr_ja_bench.py \
    --model third-intelligence/Haas-ja-v1.5 --bench path/to/asr-ja-bench-v2.0
```

いずれのコマンドもベンチマークディレクトリ内のすべてのサブセットを評価し（`--subset` で一部のみ指定可能）、計測前に音声をメモリへ読み込み、サブセット別および全体の CER strict / flex / kana（[jacer](https://github.com/third-intelligence/jacer)）と RTFx を出力します。意図表記の評価には `--mode intended`、認識結果と `summary.json` の保存には `--out <dir>` を指定してください。[asr-ja-noise-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-noise-bench) でのノイズ頑健性の評価は [`examples/evaluate_asr_ja_noise_bench.py`](examples/evaluate_asr_ja_noise_bench.py) を使用してください。

## 謝辞

Haas は多くの方々の成果の上に成り立っており、深く感謝いたします。モデル構成は [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) と [Parakeet-TDT](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)（[FastConformer](https://arxiv.org/abs/2305.05084) エンコーダ + [Token-and-Duration Transducer](https://arxiv.org/abs/2304.06795) デコーダ）をベースとし、予測ネットワークには [Kimi Linear](https://arxiv.org/abs/2510.26692) の Kimi Delta Attention（カーネルは [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)）を、学習パイプラインには [Lhotse](https://github.com/lhotse-speech/lhotse) を使用しています。話者エンコーダには [ReDimNet2](https://github.com/PalabraAI/redimnet2)（Yakovlev & Okhotnikov, [arXiv 2603.11841](https://arxiv.org/abs/2603.11841); MIT）、オンデバイスランタイムには [ggml](https://github.com/ggml-org/ggml)・[Core ML Tools](https://github.com/apple/coremltools)・[ONNX Runtime](https://onnxruntime.ai/)、話者ラベルの例とデモには NVIDIA の [Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)（OpenMDW-1.1）を使用しています。

また、学習データの基盤となった [ReazonSpeech](https://huggingface.co/datasets/reazon-research/reazonspeech)・[Common Voice](https://commonvoice.mozilla.org)・[YODAS](https://huggingface.co/datasets/espnet/yodas)、[asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) を構成する JSUT・JVNV・TEDxJP-10K・FLEURS・SpeechBSD・JVS、および [asr-ja-noise-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-noise-bench) のノイズ音源である WHAM!・ESC-50・UrbanSound8K・FMA の作成者の皆さまに感謝申し上げます。

## ライセンス

本リポジトリのコードおよび Haas-ja-v1.0・Haas-ja-v1.5 のモデル重みは [Apache 2.0 License](LICENSE) で公開しています。サードパーティ製コンポーネントは各ライセンスに従います（同梱の ReDimNet2 コードは MIT ライセンス、[`src/haas_asr/_redimnet2/LICENSE`](src/haas_asr/_redimnet2/LICENSE)）。
