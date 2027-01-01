# DepthMind

**DepthMind: Seeing and Thinking in 3D World from UAVs**

DepthMind emphasizes on spatial reasoning in UAV imagery. **DRoPE** encodes predicted depth in the visual rotary embeddings. **TCoT** lets the model use spatial cues to verify relative positions or calibrate metric measurements with familiar objects in the scene.

## Datasets and weights

| Dataset | Questions | Required data |
|---|---|---|
| [Open3DVQA](https://github.com/EmbodiedCity/Open3D-VQA.code) | 10,780 Relation · 1,450 [Metric](benchmarks/open3dvqa_metric_rank_random.json) | RGB images and `test_qa_non_t3ab.json` for Relation; train/validation QA for training |
| [UAVScenes](https://github.com/sijieaaa/UAVScenes) | 2,000 [UAVScenes-Metric](benchmarks/uavscenes_metric.json) | RGB images in the original `interval5_*` layout |
| [Drone-PUR](https://huggingface.co/datasets/Henard224/Drone-PUR-Benchmark) | 6,498 across MIG, CJ, VG, MMR-VG and MVR-R | `images/`, `annotations/` and `metadata/` |



- **Backbone:** [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct). Train the DRoPE adapter below or provide a matching PEFT adapter with the processor, `uav_depth_rope_config.json` and `uav_depth_rope.pt`.
- **DRoPE:** install [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) and download `DA3NESTED-GIANT-LARGE-1.1`.
- **TCoT:** install [MoGe-2](https://github.com/microsoft/MoGe) or [UniDepthV2](https://github.com/lpiccinelli-eth/UniDepth) for depth and intrinsics. Use [SAM 3.1](https://github.com/facebookresearch/sam3) for Open3DVQA masks and online metric anchors, and [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base) for UAVScenes targets. Online anchors require SAM in the inference environment.

```bash
python -m pip install -e '.[qwen3vl]'
MODEL=/path/to/Qwen3-VL-8B-Instruct
DA3=/path/to/DA3NESTED-GIANT-LARGE-1.1
OPEN3D=/path/to/Open3DVQA
UAV=/path/to/UAVScenes
OUT="$PWD/outputs"
ADAPTER="$OUT/drope-adapter"
mkdir -p "$OUT"
```

## Training

Skip this step if you have a trained adapter. Set `--estimated_depth_root` to the DA3 predictions for both splits, mirroring the RGB tree as `<dataset>/<scene>/rgb/<image-stem>.npz` with a `depth` array.

```bash
python -m pip install -e '.[qwen3vl,train]'
CUDA_VISIBLE_DEVICES=0 python train_depth_rope_qwen3vl.py \
  --model_path "$MODEL" --data_dir "$OPEN3D" --output_dir "$ADAPTER" \
  --train_qa_file "$OPEN3D/train_qa.json" --val_qa_file "$OPEN3D/val_qa.json" \
  --estimated_depth_root /path/to/train-and-val-depth \
  --depth_norm_mode inverse --depth_num_bins 128 --depth_rope_dim 16 \
  --num_train_epochs 1 --gradient_accumulation_steps 16 --learning_rate 2e-4
```

## Inference

### Open3DVQA and UAVScenes

Choose a split and run the preparation steps once. The manifests live beside the RGB data so that asset paths stay relative. Use a fresh output prefix when rerunning. Only questions, choices and predicted assets go to inference.

<details>
<summary>1. Prepare inputs for relation, metric-ff, metric-mcq or uav-mcq</summary>

```bash
SPLIT=metric-mcq
BACKEND=moge2                  # or unidepth with the matching weights
GEOMETRY=/path/to/MoGe-2/model.pt
SAM=/path/to/sam3.1.pt
DINO=/path/to/grounding-dino-base

DATASET=open3dvqa; ROOT="$OPEN3D"; QA=benchmarks/open3dvqa_metric_rank_random.json
case "$SPLIT" in
  relation)   ENTRY=relation; MODE=freeform; QA="$OPEN3D/test_qa_non_t3ab.json" ;;
  metric-ff)  ENTRY=metric; MODE=freeform ;;
  metric-mcq) ENTRY=metric; MODE=mcq ;;
  uav-mcq)    ENTRY=metric; MODE=mcq; DATASET=uavscenes; ROOT="$UAV"; QA=benchmarks/uavscenes_metric.json ;;
esac
P="$ROOT/$SPLIT-$BACKEND"
depthmind-questions --dataset "$DATASET" --qa "$QA" --mode "$MODE" --output "$P.questions.jsonl"
depthmind-prepare da3 --weights "$DA3" --input "$P.questions.jsonl" --output "$P.depth.jsonl"
depthmind-prepare "$BACKEND" --weights "$GEOMETRY" --input "$P.depth.jsonl" --output "$P.geometry.jsonl"
if [ "$DATASET" = open3dvqa ]; then
  depthmind-prepare phrases --weights "$MODEL" --input "$P.geometry.jsonl" --output "$P.phrases.jsonl"
  depthmind-prepare masks --weights "$SAM" --input "$P.phrases.jsonl" --output "$P.targets.jsonl"
else
  depthmind-prepare boxes --weights "$DINO" --input "$P.geometry.jsonl" --output "$P.targets.jsonl"
fi
depthmind-prepare finalize --input "$P.targets.jsonl" --output "$P.ready.jsonl"
```

</details>

**2. Run DRoPE + TCoT** in the same shell. `--entry` restricts the available tools without forcing the router's choice. Open3DVQA prompts and generation budgets were refined after inspecting test results.

```bash
depthmind --model "$MODEL" --adapter "$ADAPTER" --entry "$ENTRY" \
  --input "$P.ready.jsonl" --sam-checkpoint "$SAM" --output "$OUT/$SPLIT-$BACKEND.jsonl"
```

For **DRoPE only**, stop after the DA3 step and use `--entry drope --input "$P.depth.jsonl"` without `--sam-checkpoint`.

### Drone-PUR (DRoPE only)

Install the [official runner](https://github.com/drone-pur/Drone-PUR). MIG uses a boxed first frame for vision and the original frame for depth.

```bash
python -m pip install -e /path/to/Drone-PUR
DRONE=/path/to/Drone-PUR-Benchmark
drone-pur-templates --data-root "$DRONE" --tasks MIG
depthmind-prepare-dronepur --data-root "$DRONE" --depth-root "$OUT/dronepur-da3" --da3-model "$DA3"
depthmind-dronepur --data-root "$DRONE" --depth-root "$OUT/dronepur-da3" \
  --base-model "$MODEL" --model "$ADAPTER" --output "$OUT/dronepur" \
  --mode choice --tasks MIG CJ VG MMR-VG MVR-R
```

## Metric benchmark construction

The [provided QA files](benchmarks/) are ready to use. Rebuild them only if needed. Keep the original input order to reproduce the sampled questions.

**Open3DVQA-Metric.** Select T3a distance and T3b size questions from the test set. Sample three numeric distractors, vary the rank of the correct value within each question type and unit, then shuffle the four options.

```bash
python scripts/build_open3dvqa_metric_rank_random.py --input "$OPEN3D/test_qa.json" \
  --seed 20261101 --output "$OUT/open3dvqa_metric_rank_random.json"
```

**UAVScenes-Metric.** Project LiDAR onto semantic labels using the official calibration, extract instances, then sample 800 camera-distance, 500 object-pair distance and 700 horizontal-size questions with fixed interval choices. LiDAR, labels and calibration are used only for construction. Point `--calibration-dir` to the folder containing `calibration_results.py`.

```bash
python -m pip install -e '.[benchmark]'
python scripts/build_uavscenes_frame_index.py --data-root "$UAV" \
  --calibration-dir /path/to/UAVScenes-repository --output "$OUT/frames.jsonl"
python scripts/extract_uavscenes_instances.py --data-root "$UAV" \
  --frame-index "$OUT/frames.jsonl" --output "$OUT/instances.jsonl"
python scripts/build_uavscenes_benchmark.py --instances "$OUT/instances.jsonl" \
  --frame-index "$OUT/frames.jsonl" --seed 42 --output "$OUT/uavscenes_metric.json"
```
