# Haas-ja-v1.0 results

These are the results published with the first release, **Haas-ja-v1.0**
([model](https://huggingface.co/third-intelligence/Haas-ja-v1.0),
[blog post](https://third-intelligence.com/ja/posts/haas-ja-v1-release)). Haas-ja-v1.0 is
a Japanese model: a FastConformer encoder with a TDT decoder whose prediction network
uses Kimi Delta Attention.

On [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v1.1, five public Japanese test sets, Haas-ja-v1.0 reaches a weighted CER strict of
6.12%, the best of the open models we evaluated. It is competitive with commercial
APIs: on par with GPT-Transcribe (6.07%), while MAI-Transcribe 2, Scribe v2 and
Gemini 3.1 Pro remain more accurate.

In each cell, the top value is CER strict and the bottom values are CER flex / kana
(%, lower is better):

![CER of each model on the five datasets and RTFx](../assets/cer_table.png)

Among open models, Haas-ja-v1.0 is on the Pareto frontier of speed and accuracy. It
runs at almost the same speed as Parakeet (RTFx 3,236 vs. 3,407) while cutting CER
strict by about 1.1 points, and is about 15–17 times faster than Nemotron 3.5
Transcribe and Whisper large-v3, the next most accurate open models.

![CER strict against RTFx / Speed Factor for all models](../assets/cer_vs_rtfx.png)

It transcribes an hour of audio for about $0.003–0.004, roughly 1/70–1/100 of
GPT-Transcribe, which has similar accuracy.

![CER strict against inference cost per hour of audio](../assets/cer_vs_cost.png)

For the evaluation details, including the benchmark design, the CER metrics and the
full results, see the [blog post](https://third-intelligence.com/ja/posts/haas-ja-v1-release).
[Evaluation](../README.md#evaluation) in the README shows how to reproduce these results
(`--model third-intelligence/Haas-ja-v1.0` on asr-ja-bench v1.1).

The current code runs Haas-ja-v1.0 as well (see [Models](../README.md#models)).
