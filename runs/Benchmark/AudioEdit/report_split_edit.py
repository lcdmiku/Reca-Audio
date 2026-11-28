"""Reuse the locked edit scorer and report source-group paired comparisons."""

import numpy as np

from evaluate_split_edit import ACTIVE, BASELINE_RESULTS_SHA, WEIGHTS, baseline_results, deployment, read_json
from evaluate_split_edit import read_manifest, write
from score_transfer import bootstrap, log_mel_distance, paired, read_audio, score_run, waveform_part


NAMES = dict(a0="A0 原生 Edit", a1="A1 联合 Qwen", l0="λ=0", l025="λ=0.25", l05="λ=0.5", l1="λ=1")
METRICS = (
    ("native", "edit_success", "编辑达标"),
    ("native", "preserve_success", "保留达标"),
    ("native", "joint_success", "联合达标"),
    ("add", "edit_success", "Add 达标"),
    ("remove", "edit_success", "Remove 达标"),
    ("swap_instruction", "instruction_switch_success", "换指令达标"),
    ("swap_instruction", "instruction_switch_margin", "换指令连续分差"),
    ("swap_source", "source_switch_success", "换源达标"),
    ("swap_source", "source_switch_margin", "换源连续分差"),
)


def copy_diagnostic(out, rows, result, archive, contrasts, *, active=ACTIVE, aliases=None):
    sources = {row["id"]: (row["span"], waveform_part(read_audio(row["source"])[0], row["span"], "event"))
               for row in rows if row["kind"] in ("add", "remove")}
    controls = dict(archive["source_copy_check"]["rows"])
    if aliases is None:
        aliases = {"l0": "a0"}
    for name, original in aliases.items():
        controls[name] = controls[original]
    for arm in active:
        controls[arm] = []
        for item in result["detail"][arm]:
            if item["id"] not in sources:
                continue
            span, source = sources[item["id"]]
            wave, _ = read_audio(out / "audio" / arm / f"{item['id']}.wav", generated=True)
            distance = log_mel_distance(waveform_part(wave, span, "event"), source)
            margin = item["edit_region_logmel"] - distance
            missed = float(margin > 0 and item["edit_success"] == 0) if item["edit_success"] is not None else None
            controls[arm].append(dict(id=item["id"], kind=item["kind"], group=item["group"],
                                      source_preference=margin, source_preference_on_edit_miss=missed))
    return dict(rows=controls, paired={
        f"{a}__minus__{b}": {key: paired(controls[a], controls[b], key, by_task=True)
                               for key in ("source_preference", "source_preference_on_edit_miss")}
        for a, b in contrasts
    })


def exposure_stats(out, rows):
    values = {}
    for arm in ACTIVE:
        cases = [read_json(out / "audio" / arm / f"{row['id']}.json") for row in rows]
        fields = dict(
            text_tokens=[c["thinker"][0]["valid_tokens"] for c in cases],
            audio_tokens=[c["thinker"][1]["audio_tokens"] for c in cases],
            projected_text_rms=[c["projected_text"]["rms"] for c in cases],
            projected_audio_rms=[c["projected_audio"]["rms"] for c in cases],
            scaled_audio_rms=[c["scaled_audio"]["rms"] for c in cases],
            scaled_audio_to_text_rms=[c["scaled_audio"]["rms"] / c["projected_text"]["rms"] for c in cases],
            pooled_projected_cosine=[c["pooled_projected_cosine"] for c in cases],
        )
        values[arm] = {key: dict(zip(("min", "median", "max"), np.quantile(field, (0, .5, 1)).tolist()))
                       for key, field in fields.items()}
    return values


def render(out, result):
    summary = [
        "# Audio Edit 双条件推理消融", "",
        "复用同一 Base、120 条音频编辑清单和逐样本 seed。全部使用原始 Mel、CFG=7、"
        "fp16 和 100 步 RF Euler。A0/A1 音频与分数沿用归档。λ=0 在 Add、Remove、换指令、换源"
        "四条检查样本上与 A0 的解码波形逐点相等，正式结果复用 A0。", "",
        "## 编辑、内容保留和输入干预", "",
        "| 条件 | 编辑达标 | 保留达标 | 联合达标 | Add | Remove | 换指令达标 | 换指令分差 | 换源达标 | 换源分差 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, name in NAMES.items():
        groups = result["metrics"][arm]["groups"]
        cells = [f"{groups[k][key]['mean']:.1%}" if key.endswith("_success") else f"{groups[k][key]['mean']:.4f}"
                 for k, key, _ in METRICS]
        summary.append("| " + " | ".join([name, *cells]) + " |")
    summary += [
        "", "编辑、保留和联合指标对 Add、Remove 等权。各项适用样本不同，逐条结果保存适用性与参考阈值。"
        "换源和换指令各有 12 个源组。", "",
        "## 配对差值与 95% Bootstrap 区间", "",
        "| 对比 | 指标 | 样本／源组 | 差值 | 95% 区间 |", "|---|---|---:|---:|---:|",
    ]
    for contrast, stats in result["paired"].items():
        arm, ref = contrast.split("__minus__")
        fields = [(label, key, stats[kind][key]) for kind, key, label in METRICS]
        fields.extend((label, key, result["source_copy_check"]["paired"][contrast][key]) for key, label in [
            ("source_preference", "编辑区更接近源的 Log-Mel 分差"),
            ("source_preference_on_edit_miss", "编辑未达标且更接近源"),
        ])
        for label, key, item in fields:
            if not item:
                continue
            rate = key.endswith("_success") or key.endswith("_miss")
            scale = 100 if rate else 1
            lo, hi = (v * scale for v in item["ci95"])
            units = " pp" if rate else ""
            summary.append(f"| {NAMES[arm]} − {NAMES[ref]} | {label} | {item['n']}／{item['groups']} | "
                           f"{item['delta'] * scale:+.4f}{units} | [{lo:+.4f}, {hi:+.4f}]{units} |")
    summary += [
        "", "区间以同一源组进行 10,000 次配对重采样，辅助指标未做多重比较修正。"
        "编辑区源偏好越大，表示该区域在频谱上越像源输入。", "",
        "## 条件强度和位置兼容性", "",
        "| 条件 | 文本 token 中位数 | 音频 token 中位数 | 文本投影 RMS | 音频投影 RMS | 缩放后音频／文本 RMS | 投影池化 cosine |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, distributions in result["conditioning_distribution"].items():
        values = [v["median"] for k, v in distributions.items() if k != "scaled_audio_rms"]
        summary.append("| " + " | ".join([NAMES[arm], *(f"{v:.4g}" for v in values)]) + " |")
    smoke_trace = read_json(out / "condition_checks.json")["rows"]["add"]["arms"]["l05"]["thinker"]
    text, audio = (call["thinker_hidden"] for call in smoke_trace)
    summary += [
        "", f"Add 检查样本在 Thinker 倒数第二层的文本和音频 payload 分别为 "
        f"{text['shape']} 与 {audio['shape']}，RMS 分别为 {text['rms']:.4g}、{audio['rms']:.4g}。"
        "两路先使用各自的 Qwen 位置索引，再经同一个冻结 RMSNorm 和线性投影。"
        "非零 λ 条件保留文本 prefix，把音频 payload 写入原右侧 padding，并标记对应位置有效。"
        "DiT Cross-Attention 使用 context mask，不再对 context 加 RoPE。"
        "缩放发生在 DiT 的非线性条件投影之前，会同时改变 key 和 value。"
        "池化 cosine 仅描述同一样本的聚合方向。", "",
        "## 强度与指令响应", "",
    ]
    response = [result["metrics"][a]["groups"]["swap_instruction"]["instruction_switch_margin"]["mean"] for a in WEIGHTS]
    background = [result["metrics"][a]["groups"]["swap_source"]["source_switch_margin"]["mean"] for a in WEIGHTS]
    joint = [result["metrics"][a]["groups"]["native"]["joint_success"]["mean"] for a in WEIGHTS]
    summary.append("按 λ=0、0.25、0.5、1 排列，换指令分差为 "
                   + "、".join(f"{v:.4f}" for v in response) + "，换源分差为 "
                   + "、".join(f"{v:.4f}" for v in background) + "，联合达标率为 "
                   + "、".join(f"{v:.1%}" for v in joint) + "。")
    for arm in ACTIVE:
        base = result["paired"][f"{arm}__minus__a0"]
        joined = result["paired"][f"{arm}__minus__a1"]
        if (base["native"]["joint_success"]["ci95"][0] > 0
                and joined["swap_instruction"]["instruction_switch_margin"]["ci95"][0] > 0):
            summary.append(f"{NAMES[arm]} 的联合达标率相对 A0 提高，换指令分差相对 A1 增大，"
                           "可作为后续独立样本复验的候选。")
    summary += ["", "结论适用于这组受控编辑和机器代理。完整音质评分、复制对照及逐样本差值可由结果文件复核。", "",
                "[逐样本与配对统计](results.json) · [条件检查](condition_checks.json) · [推理协议](inference_protocol.json)"]
    (out / "analysis.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def score(out):
    rows = read_manifest(out)
    archive = baseline_results()
    for arm in ACTIVE:
        marker = read_json(out / f"GENERATION_{arm}")
        if (marker["arm"], marker["rows"], marker["deployment"]) != (arm, len(rows), deployment()):
            raise ValueError(f"Invalid generation completion for {arm}")
    write(out / "GENERATION_COMPLETE", dict(rows=len(rows), arms=list(ACTIVE), aliases={"l0": "a0"}))
    result = score_run(out, "cuda:0", arms=ACTIVE, contrasts=())
    if result["thresholds"] != archive["thresholds"]:
        raise ValueError("Thresholds for new and archived results differ")
    for key in ("metrics", "detail", "quality"):
        for baseline in ("a0", "a1"):
            result[key][baseline] = archive[key][baseline]
        result[key]["l0"] = result[key]["a0"]
    ids = {row["id"] for row in rows}
    for arm, detail in result["detail"].items():
        if len(detail) != len(ids) or {row["id"] for row in detail} != ids:
            raise ValueError(f"Incomplete scored sample IDs in {arm}")
    levels = tuple(WEIGHTS)
    contrasts = tuple((arm, ref) for arm in levels for ref in ("a0", "a1")) + tuple(
        zip(levels[1:], levels[:-1], strict=True))
    result["paired"] = bootstrap(result["detail"], contrasts)
    result["source_copy_check"] = copy_diagnostic(out, rows, result, archive, contrasts)
    result["conditioning_distribution"] = exposure_stats(out, rows)
    result["baseline_results_sha"] = BASELINE_RESULTS_SHA
    result["scoring_deployment"] = deployment()
    write(out / "results.json", result)
    render(out, result)
