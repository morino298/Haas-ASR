"""Expected answers for the Swift custom vocabulary, from SentencePiece, NeMo and haas_asr.

    uv run --group ondevice python -m ondevice.coreml.vocabulary_check \\
        --model-dir outputs/coreml/Haas-ja-v1.5-fp16 --nemo Haas-ja-v1.5.nemo \\
        --out outputs/vocabulary-check.json
    HAAS_VOCABULARY_CHECK=$PWD/outputs/vocabulary-check.json swift test   # an absolute path;
                                                              # in ondevice/coreml/swift

For each text: the token ids (SentencePiece through NeMo's tokenizer) and haas_asr's
token forms of it as a word. For a vocabulary: the boosting tree NeMo builds from those
forms (as haas_asr does), advanced along each form and along made-up token paths, with
the bonus of every token at each step. The Swift tests (`TokenizerCheckTests.swift`)
read this file and must give the same answers. It needs NeMo (haas_asr's dependencies).
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

import torch

from ondevice.reference.nemo_file import read_nemo

TEXTS = [
    "ハース",
    "haas",
    "Haas",
    "サードインテリジェンス",
    "third intelligence",
    "有難う",
    "ありがとう",
    "アリガトウ",
    "aiモデル",
    "ＡＩモデル",
    "東京スカイツリー",
    "ｶﾀｶﾅ",
    "①②③",
    "Ｈａａｓ　ＡＳＲ",
    "ハースjaバージョン1.0",
    "haas-ja-v1.0",
    "openapi",
    "コアエムエル",
    "神戸",
    "ヴィンテージ",
    "πσ",
    "😀絵文字",
    "Ⅻ",
    "ｈｔｔｐ：／／ｅｘａｍｐｌｅ",
    "  空白  ",
    "ㇰ",
    "〜",
    "ﾊﾟｰｽ",
]
WORDS = {
    "Haas": ["ハース"],
    "Third Intelligence": ["サードインテリジェンス"],
    "有難う": ["ありがとう"],
    "AIモデル": [],
    "東京スカイツリー": ["とうきょうすかいつりー"],
    "Haas-ja-v1.0": ["ハースjaバージョン1.0"],
}
ALPHA = 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--nemo", required=True, help="the .nemo file the model was converted from")
    parser.add_argument("--model-dir", required=True, help="a converted model directory")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    from nemo.collections.asr.parts.context_biasing.boosting_graph_batched import (
        BoostingTreeModelConfig,
        GPUBoostingTreeModel,
    )
    from nemo.collections.asr.parts.context_biasing.context_graph_universal import ContextGraph
    from nemo.collections.common.tokenizers.sentencepiece_tokenizer import SentencePieceTokenizer

    from haas_asr.boosting import CONTEXT_SCORE, DEPTH_SCALING, word_forms
    from haas_asr.vocabulary import Vocabulary

    with tempfile.NamedTemporaryFile(suffix=".model") as f:
        f.write(read_nemo(args.nemo).tokenizer_model)
        f.flush()
        tokenizer = SentencePieceTokenizer(model_path=f.name)

    vocabulary = Vocabulary(WORDS, alpha=ALPHA)
    texts = list(dict.fromkeys(TEXTS + list(vocabulary.spellings)))
    encoded = [
        {"text": t, "ids": tokenizer.text_to_ids(t), "forms": word_forms(tokenizer, t)}
        for t in texts
    ]

    contexts = [tokens for s in vocabulary.spellings for tokens in word_forms(tokenizer, s)]
    graph = ContextGraph(context_score=CONTEXT_SCORE, depth_scaling=DEPTH_SCALING)
    graph.build(token_ids=contexts, phrases=["x"] * len(contexts), scores=[0.0] * len(contexts))
    defaults = BoostingTreeModelConfig()
    tree = GPUBoostingTreeModel.from_context_graph(
        context_graph=graph,
        vocab_size=tokenizer.vocab_size,
        unk_score=defaults.unk_score,
        final_eos_score=defaults.final_eos_score,
        use_triton=False,
        uniform_weights=defaults.uniform_weights,
    )
    rng = random.Random(0)
    in_tree = sorted({t for c in contexts for t in c})
    paths = [*contexts, *([rng.choice(in_tree) for _ in range(6)] for _ in range(8))]
    paths.append([contexts[0][0], 7, *contexts[0]])  # a word left after its first token
    walks = []
    for path in paths:
        state = torch.tensor([GPUBoostingTreeModel.START_STATE])
        steps = []
        for token in path:
            scores, next_states = tree.advance(state)
            steps.append([round(float(x) * ALPHA, 6) for x in scores[0]])
            state = next_states[:, token]
        walks.append({"path": path, "scores": steps})

    check = {
        "tokenizer": str(Path(args.model_dir).resolve() / "tokenizer.json"),
        "words": WORDS,
        "alpha": ALPHA,
        "encoded": encoded,
        "walks": walks,
    }
    args.out.write_text(json.dumps(check, ensure_ascii=False))
    print(f"wrote {args.out}: {len(encoded)} texts, {len(walks)} paths")


if __name__ == "__main__":
    main()
