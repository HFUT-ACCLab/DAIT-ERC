# DAIT for Emotion Recognition in Conversations

Code and experiment configurations for **Rethinking In-Context Learning for Emotion Recognition in Conversations: From Prompting to Demonstration-Augmented Instruction Tuning** by Hui Ma, Kunjie Qian, Jinpeng Hu, and Zenglin Shi.

DAIT applies demonstration-augmented instruction tuning to utterance-level emotion recognition. It retrieves labeled conversation examples from a training pool and supplies them alongside the target utterance, its speaker, and the available dialogue history. The LLM is tuned in a single stage to generate the target emotion label. The workflow documented here uses Llama-3.1-8B-Instruct and five precomputed Contriever demonstrations per record on IEMOCAP, MELD, and EmoryNLP.

## Repository layout

```text
LLaMA-Factory/  Modified LlamaFactory 0.9.4.dev0 source
my_sft/         Training and generation YAML files, plus checkpoint evaluation scripts
datasets/       Local location for processed dataset files and dataset registrations
```

Install the copy under `LLaMA-Factory/` to use the ERC scoring and export code. The release workflow starts from processed prompts. Reconstructing those prompts from source corpora, running online retrieval, and reproducing the paper's additional baselines and ablations require separate scripts or configurations.

## Environment

| Component | Experiment record |
| --- | --- |
| Platform | Linux |
| GPU | NVIDIA GeForce RTX 5090, 32 GB class (32,607 MiB shown per GPU) |
| NVIDIA driver | 580.159.04 |
| CUDA shown by `nvidia-smi` | 13.0 (driver capability) |
| CUDA runtime in the Python package list | `nvidia-cuda-runtime-cu12` 12.8.90 |
| PyTorch / torchvision | 2.9.1 / 0.24.1 |
| LlamaFactory | 0.9.4.dev0, editable installation from the bundled source |
| Transformers / Datasets | 4.52.4 / 3.6.0 |
| Accelerate / PEFT / TRL | 1.7.0 / 0.15.2 / 0.9.6 |
| NumPy / scikit-learn | 1.26.4 / 1.8.0 |
| PyYAML / natsort | 6.0.3 / 8.4.0 |

The environment snapshot does not report the exact Python version or the number of GPUs used per run. The commands below use Python 3.11 as a setup choice and the PyTorch CUDA 12.8 wheel to match the recorded runtime family. See the [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/#v291).

Run the commands below from the repository root in Bash.

```bash
conda create -n dait-erc python=3.11 pip -y
conda activate dait-erc

python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e './LLaMA-Factory[metrics]' \
  transformers==4.52.4 datasets==3.6.0 accelerate==1.7.0 \
  peft==0.15.2 trl==0.9.6 tokenizers==0.21.1 numpy==1.26.4 \
  scikit-learn==1.8.0 PyYAML==6.0.3 natsort==8.4.0 \
  nltk==3.9.2 jieba==0.42.1 rouge-chinese==1.0.3
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

Obtain [Meta Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct) under the model's access and license terms. Set `MODEL` to the local directory containing its model and tokenizer files.

## Data preparation

Obtain the source data from [IEMOCAP](https://sail.usc.edu/iemocap/iemocap_release.htm), [MELD](https://github.com/declare-lab/MELD), and [EmoryNLP](https://github.com/emorynlp/emotion-detection). Use an authorized copy of the preprocessed splits or generate matching files locally. In particular, USC's IEMOCAP agreement requires the licensor's permission to pass the data or its derivatives to others. Keep transcript-bearing IEMOCAP files and prediction exports containing those transcripts local unless you have that permission. Check the applicable terms for each dataset and source asset before sharing derivatives. See the [IEMOCAP release agreement](https://sail.usc.edu/iemocap/Data_Release_Form_IEMOCAP.pdf).

Place each dataset's files under `datasets/<dataset>/sft_retrieve_contriever_nodialog_top5_relast_1018/`, where `<dataset>` is `iemocap`, `meld`, or `emorynlp`. Keep the `dataset_info.json` for that dataset in the same directory:

| File | Registered dataset | IEMOCAP | MELD | EmoryNLP |
| --- | --- | ---: | ---: | ---: |
| `full_content_train.json` | `<dataset>_train` | 4,778 | 9,989 | 9,934 |
| `full_content_dev.json` | `<dataset>_eval` | 980 | 1,109 | 1,344 |
| `full_content_test.json` | `<dataset>_test` | 1,622 | 2,610 | 1,328 |

Each file is a JSON array with string fields `instruction`, `input`, and `output`. In the inspected splits, `input` contains the target dialogue block with an empty target `[Label]` field, followed by `Here are some examples:` and five labeled demonstrations. The target gold label is stored separately in `output`. LlamaFactory combines `instruction` and `input` into the user message and uses `output` as the assistant response. The directory name is preserved for compatibility with the configs. To reconstruct retrieval, use the preprocessing record to verify the rank order and same-dialogue exclusion.

## Train with LoRA

In `my_sft/meld_sft_contriever_nodialog.yaml`, ensure the output setting is written as `output_dir: path/to/result_save/meld/contriever_instance_top5_prompt/`, with a space after the colon. The original archived line needs this correction before the YAML can load.

The provided settings use the `llama3` template, BF16 training, three epochs, a learning rate of `1e-4`, cosine decay, a warmup ratio of `0.1`, a per-device batch size of `1`, and eight gradient accumulation steps. On one GPU this gives an effective batch size of eight. The bundled code defaults to LoRA rank 8 and alpha 16, and the YAML targets all supported linear layers. The example below sets those defaults explicitly.

```bash
DATASET=meld                  # iemocap, meld, or emorynlp
MODEL=/absolute/path/to/Meta-Llama-3.1-8B-Instruct
DATA_DIR="$PWD/datasets/$DATASET/sft_retrieve_contriever_nodialog_top5_relast_1018"
RUN_DIR="$PWD/result_save/$DATASET/contriever_instance_top5_prompt"

CUDA_VISIBLE_DEVICES=0 llamafactory-cli train \
  "my_sft/${DATASET}_sft_contriever_nodialog.yaml" \
  "model_name_or_path=$MODEL" "dataset_dir=$DATA_DIR" \
  "output_dir=$RUN_DIR" lora_rank=8 lora_alpha=16 \
  overwrite_output_dir=false
```

The training cutoff in the supplied YAML files is 2,048 tokens for IEMOCAP and 1,024 for MELD and EmoryNLP. Use a fresh output directory for each seed and record which checkpoint is chosen using validation results. The archived configuration contains a single-run recipe. The five-run seed list, run logs, and aggregation inputs are needed to regenerate paper averages.

## Predict and score

The prediction YAML files in the archive point to a top-3 data directory, whereas the included processed splits are top-5. The command below explicitly selects the top-5 data, the trained adapter, and the cutoff used by the bundle's top-5 checkpoint scripts. It uses greedy generation. Set `ADAPTER` to the adapter directory selected on the validation split for the run you want to score.

```bash
ADAPTER="$RUN_DIR"            # or "$RUN_DIR/checkpoint-<step>"
PRED_DIR="$PWD/result_save/predict/${DATASET}_top5"
CUTOFF=1024
if [ "$DATASET" = iemocap ]; then CUTOFF=2048; fi

CUDA_VISIBLE_DEVICES=0 llamafactory-cli train \
  "my_sft/${DATASET}_sft_predict.yaml" \
  "model_name_or_path=$MODEL" "adapter_name_or_path=$ADAPTER" \
  "dataset_dir=$DATA_DIR" "eval_dataset=${DATASET}_test" \
  "cutoff_len=$CUTOFF" "output_dir=$PRED_DIR" \
  do_sample=false predict_with_generate=true overwrite_output_dir=false
```

The `my_sft/run_multi_predict_*_addlabel.py` scripts score multiple checkpoint directories. Update `root_dir` and `base_config_path` before using them. These scripts evaluate each checkpoint against the test split. Use an independently chosen checkpoint for a held-out test score.

| Output under `PRED_DIR` | Contents |
| --- | --- |
| `generated_predictions.jsonl` | One record per example with the decoded `prompt`, generated `predict`, and gold `label` |
| `generated_predictions_f1.jsonl` | A JSON object on the first line, followed by a plain-text classification report |

Read **`F1_SA`** for support-weighted F1 on the 0–100 scale and **`Acc_SA`** for accuracy on the same scale. The ERC scoring path applies dataset-specific, ordered regex rules to normalize generated labels, then computes the metrics from the normalized predictions and gold labels. Unmatched predictions are retained. The standalone `F1` in the trainer's generation metrics uses a macro average and follows a different scoring path. Keep the normalization rules fixed when comparing numbers, including their handling of extra text and synonyms. The implementation is in [`trainer_utils.py`](LLaMA-Factory/src/llamafactory/train/trainer_utils.py) and [`train/sft/trainer.py`](LLaMA-Factory/src/llamafactory/train/sft/trainer.py).

```bash
python - "$PRED_DIR/generated_predictions_f1.jsonl" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as score_file:
    scores = json.loads(score_file.readline())
print(f"w-F1: {scores['F1_SA']:.4f}, accuracy: {scores['Acc_SA']:.4f}")
PY
```

## Citation

```bibtex
@unpublished{ma-dait-erc,
  title = {Rethinking In-Context Learning for Emotion Recognition in Conversations:
           From Prompting to Demonstration-Augmented Instruction Tuning},
  author = {Ma, Hui and Qian, Kunjie and Hu, Jinpeng and Shi, Zenglin},
  note = {Manuscript}
}
```

## Acknowledgments and license

The implementation builds on [LlamaFactory](https://github.com/hiyouga/LlamaFactory) (Zheng et al., ACL 2024) and uses examples retrieved with [Contriever](https://github.com/facebookresearch/contriever). The bundled LlamaFactory source carries the [Apache 2.0 license](LLaMA-Factory/LICENSE). Source dataset and model terms apply separately.
