"""Score the common A1 protocol and compare against each arm's verified A0."""


def within_model_delta(a1, a0):
    output = []
    identity = ("id", "group", "kind")
    for after, before in zip(a1, a0, strict=True):
        row = {key: after[key] for key in identity}
        if any(row[key] != before[key] for key in identity):
            raise ValueError("A1 and A0 do not share the same ordered sample identity")
        row.update({key: val - before[key] for key, val in after.items()
                    if isinstance(val, (float, int)) and isinstance(before.get(key), (float, int))})
        output.append(row)
    return output


def score(out, rows, smoke, protocol, a0, joint, score_arms):
    from evaluate_transfer import write
    from report_split_edit import METRICS, copy_diagnostic
    from score_transfer import CONTRASTS, bootstrap, score_run

    result = score_run(out, "cuda:0", arms=score_arms, contrasts=())
    if not result["thresholds"] == a0["thresholds"] == joint["thresholds"]:
        raise ValueError("Score thresholds do not match the verified archives")
    available = tuple(smoke["available"])
    if smoke["reuse_base_a1"]:
        for key in ("metrics", "quality", "detail"):
            result[key]["base"] = joint[key]["a1"]
    contrasts = tuple((a, b) for a, b in CONTRASTS if a in available and b in available)
    result["paired"] = bootstrap(result["detail"], contrasts)
    result["source_copy_check"] = copy_diagnostic(
        out, rows, result, joint, contrasts, active=score_arms, aliases={"base": "a1"})
    a0_arms = tuple(a for a in available if protocol["a0_verified"][a]["ok"])
    a0_detail = {a: a0["detail"][a] for a in a0_arms}
    common = {f"{a}_a0": a0_detail[a] for a in a0_arms} | {f"{a}_a1": result["detail"][a] for a in a0_arms}
    result["within_model_a1_minus_a0"] = bootstrap(common, [(f"{a}_a1", f"{a}_a0") for a in a0_arms])
    shifts = {a: within_model_delta(result["detail"][a], a0_detail[a]) for a in a0_arms}
    result["difference_in_differences"] = bootstrap(shifts, [(a, b) for a, b in contrasts if a in shifts and b in shifts])
    result["a0_metrics"] = {a: a0["metrics"][a] for a in a0_arms}
    result["a0_quality"] = {a: a0["quality"][a] for a in a0_arms}
    result["a0_detail"] = a0_detail
    result["inference_protocol"] = protocol
    result["smoke"] = smoke
    write(out / "results.json", result)

    fields = (*METRICS, ("native", "preserve_embeddings", "背景相似度"))
    lines = ["# 六组权重的 Audio Edit A1 评测", "",
             "| 模型 | 条件 | " + " | ".join(label for _, _, label in fields) + " |",
             "|---|---|" + "---:|" * len(fields)]
    for arm in available:
        for name, values in (("A0", result["a0_metrics"]), ("A1", result["metrics"])):
            if arm not in values:
                continue
            groups = values[arm]["groups"]
            cells = []
            for task, key, _ in fields:
                value = groups[task][key]["mean"]
                cells.append(f"{value:.1%}" if key.endswith("_success") else f"{value:.4f}")
            lines.append(f"| {arm} | {name} | " + " | ".join(cells) + " |")
    lines.extend(["", "所有差值使用同源组作 10,000 次配对 Bootstrap。", "",
                  "[逐样本、配对区间及交互效应](results.json) · [推理协议](inference_protocol.json)"])
    (out / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
