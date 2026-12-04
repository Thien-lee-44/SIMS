"""Export measured results, readable tables and scientific figures."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from .common import json_hash
from .scoring import score_run

# Exported logs are heterogeneous JSON; every field is copied through the
# redactor and only the named run files below are included in an archive.
Json = dict[str, Any]

METHOD_NAMES = {
    "dt_off": "Không dùng ngữ cảnh DT",
    "flat_json": "Flat JSON",
    "text_rag": "Hybrid RAG",
    "sql": "SQL",
    "sparql": "SPARQL",
    "typed_dt": "DT",
}
GROUP_NAMES = {
    "complete_evidence": "Đủ thông tin",
    "dependency_impact": "Phụ thuộc nhiều bước",
    "measurement_selection": "Chọn quan sát tiếp",
    "unclear_context": "Dữ liệu cũ / mơ hồ",
    "normal_or_unrelated": "Bình thường / khác nhánh",
    "changed_or_missing": "Quan hệ đổi / bị thiếu",
}
COLORS = {
    "dt_off": "#888888",
    "flat_json": "#E69F00",
    "text_rag": "#009E73",
    "sql": "#CC79A7",
    "sparql": "#D55E00",
    "typed_dt": "#0072B2",
}
RUN_FILES = (
    "run.json",
    "schedule.jsonl",
    "records.jsonl",
    "attempts.jsonl",
    "decisions.jsonl",
    "events.jsonl",
    "protocol.json",
    "config.json",
)
ANALYSIS_FILES = (
    "per_case.json",
    "per_case.csv",
    "summary.json",
    "summary.csv",
    "by_group.csv",
    "by_layout.csv",
    "by_scale.csv",
    "paired_comparisons.json",
    "paired_comparisons.csv",
    "decision_stages.json",
    "decision_stages.csv",
)
SECRET_FIELDS = {
    "api_key",
    "apikey",
    "authorization",
    "proxy_authorization",
    "password",
    "secret",
    "client_secret",
    "access_token",
    "refresh_token",
    "bearer_token",
    "token",
    "headers",
    "request_headers",
    "response_headers",
}


def _save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _known_keys(root: Path) -> set[str]:
    """Read only the supported key setting for export redaction; never log it."""
    keys = {value for name in ("API_KEY",) if (value := os.environ.get(name))}
    path = root / ".env"
    if path.is_file() and not path.is_symlink():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            match = re.match(r"^\s*(?:export\s+)?API_KEY\s*=\s*(.*?)\s*$", line)
            if not match:
                continue
            value = match.group(1)
            if len(value) >= 2 and value[0] in {"'", '"'} and value[-1] == value[0]:
                value = value[1:-1]
            else:
                value = value.split(" #", 1)[0].strip()
            if value:
                keys.add(value)
    return keys


def redact_export(value: Any, keys: set[str]) -> Any:
    """Remove credentials and machine paths while keeping evidence and usage."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            normal = re.sub(r"[^a-z0-9]+", "_", str(key).lower()).strip("_")
            result[str(key)] = (
                "[redacted]" if normal in SECRET_FIELDS else redact_export(item, keys)
            )
        return result
    if isinstance(value, list):
        return [redact_export(item, keys) for item in value]
    if not isinstance(value, str):
        return value
    text = value
    for key in sorted(keys, key=len, reverse=True):
        text = text.replace(key, "[redacted]")
    text = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [redacted]", text)
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{12,}\b", "[redacted]", text)
    text = re.sub(
        r"(?i)(api[_ -]?key|password|client_secret)\s*[:=]\s*[^\s,;]+", r"\1=[redacted]", text
    )
    text = re.sub(
        r"(?<![\w])(?:[A-Za-z]:\\|/home/|/Users/|/workspace/)[^\s\"']+", "[private path]", text
    )
    return text


def _rewrite_message_refs(value: Any, payloads: dict[str, tuple[str, str]]) -> Any:
    if isinstance(value, list):
        return [_rewrite_message_refs(item, payloads) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: _rewrite_message_refs(item, payloads) for key, item in value.items()}
    if "messages_file" in result:
        relative = result["messages_file"]
        if relative not in payloads:
            raise ValueError(
                "A decision event refers to a payload that was not verified for export"
            )
        new_relative, digest = payloads[relative]
        old_digest = result.get("messages_hash")
        result["messages_file"] = new_relative
        result["messages_hash"] = digest
        if old_digest != digest:
            result["export_original_messages_hash"] = old_digest
    return result


def _export_payloads(run_dir: Path, stage: Path, keys: set[str]) -> dict[str, tuple[str, str]]:
    """Copy only named prompt payloads after validating their references and hash."""
    references: dict[str, str] = {}

    def collect(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, dict):
            if "messages_file" in value:
                relative = value["messages_file"]
                digest = value.get("messages_hash")
                if not isinstance(relative, str) or not re.fullmatch(
                    r"messages/[0-9a-f]{64}\.json\.gz", relative
                ):
                    raise ValueError(
                        "A prompt payload path is outside the permitted messages directory"
                    )
                if not isinstance(digest, str) or relative != f"messages/{digest}.json.gz":
                    raise ValueError("A prompt payload filename and recorded checksum differ")
                references[relative] = digest
            for item in value.values():
                collect(item)

    for filename in RUN_FILES:
        source = run_dir / filename
        if not source.is_file():
            continue
        if source.is_symlink():
            raise ValueError("An export input must not be a symbolic link")
        if source.suffix == ".jsonl":
            with source.open("r", encoding="utf-8-sig") as stream:
                for line in stream:
                    if line.strip():
                        collect(json.loads(line))
        elif source.suffix == ".json":
            collect(json.loads(source.read_text(encoding="utf-8-sig")))

    rewritten: dict[str, tuple[str, str]] = {}
    for relative, recorded_digest in sorted(references.items()):
        source = run_dir / relative
        if source.is_symlink() or source.parent.is_symlink() or not source.is_file():
            raise ValueError("A referenced prompt payload is missing or uses a symbolic link")
        with gzip.open(source, "rt", encoding="utf-8") as stream:
            original = json.load(stream)
        if json_hash(original) != recorded_digest:
            raise ValueError("A referenced prompt payload has changed after it was recorded")
        sanitized = redact_export(original, keys)
        digest = json_hash(sanitized)
        output_relative = f"messages/{digest}.json.gz"
        destination = stage / "run" / output_relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(sanitized, ensure_ascii=False, allow_nan=False).encode("utf-8")
        destination.write_bytes(gzip.compress(encoded, mtime=0))
        rewritten[relative] = (output_relative, digest)
    return rewritten


def _copy_record_file(
    source: Path,
    destination: Path,
    keys: set[str],
    payloads: dict[str, tuple[str, str]] | None = None,
) -> None:
    if source.is_symlink():
        raise ValueError(f"An export input must not be a symbolic link: {source.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".jsonl":
        with (
            source.open("r", encoding="utf-8-sig") as src,
            destination.open("w", encoding="utf-8") as dst,
        ):
            for line in src:
                if line.strip():
                    item = redact_export(json.loads(line), keys)
                    if payloads is not None:
                        item = _rewrite_message_refs(item, payloads)
                    dst.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    elif source.suffix == ".json":
        item = redact_export(json.loads(source.read_text(encoding="utf-8-sig")), keys)
        if payloads is not None:
            item = _rewrite_message_refs(item, payloads)
        _save_json(destination, item)
    else:
        text = redact_export(source.read_text(encoding="utf-8-sig"), keys)
        destination.write_text(text, encoding="utf-8-sig" if source.suffix == ".csv" else "utf-8")


def _number(value: Any, digits: int = 2) -> str:
    return "chưa có" if value is None else f"{value:.{digits}f}"


def _percent(value: Any) -> str:
    return "chưa có" if value is None else f"{100 * value:.2f}%"


def _boolean_count(row: Json, name: str) -> str:
    denominator = row.get(f"{name}_available", 0)
    average = row.get(f"{name}_mean")
    return "chưa có" if average is None else f"{round(average * denominator)}/{denominator}"


def _write_report(summary: Json, directory: Path, figures: list[Path]) -> None:
    is_check = summary["analysis_kind"] == "integration_check"
    title = "Kiểm tra luồng chương trình" if is_check else "Kết quả benchmark ngữ cảnh Digital Twin"
    lines = [f"# {title}", ""]
    if is_check:
        lines += [
            "Các bản ghi trong gói này dùng phản hồi kiểm thử chương trình. Chúng kiểm tra luồng chạy, lưu kết quả và chấm điểm; không phải số liệu hiệu quả của model hoặc bằng chứng so sánh phương pháp.",
            "",
            f"Số ô trong lịch kiểm tra: {summary['planned_records']}. Số ô đã kết thúc: {summary['saved_finished_records']}.",
            "",
            "Không xuất biểu đồ hiệu quả hoặc khoảng tin cậy nghiên cứu cho loại lượt chạy này.",
        ]
    else:
        lines += [
            f"Bộ dữ liệu được chấm gồm {summary['case_count']} ca, {summary['building_count']} cấu trúc tòa nhà và {len(summary['repetitions'])} lần lặp cho mỗi ca/phương pháp theo lịch đã lưu.",
            f"Đã kết thúc {summary['saved_finished_records']}/{summary['planned_records']} lượt xử lý. Trạng thái tổng hợp: **{'đầy đủ' if summary['status'] == 'complete' else 'chưa đầy đủ'}**.",
            "",
            "## Kết quả theo phương pháp",
            "",
            "Tỷ lệ hoàn thành đúng tính trên toàn bộ lịch chạy. Ca không có quyết định vẫn nằm trong số ca cần hoàn thành; các chỉ số thời gian/token chỉ dùng phép đo thực sự có và giữ số lượng đo được.",
            "",
            "| Phương pháp | Đúng / đã lên lịch | Tỷ lệ đúng | Đầu ra hợp lệ | Lỗi API | Chưa bắt đầu |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in summary["summary"]:
            valid = (
                round(row["valid_decision_mean"] * row["valid_decision_available"])
                if row["valid_decision_mean"] is not None
                else 0
            )
            lines.append(
                f"| {METHOD_NAMES[row['method']]} | {row['task_success_count']}/{row['planned_records']} | {_percent(row['task_success_rate'])} | {valid} | {row['api_error_records']} | {row['not_started_records']} |"
            )
        lines += ["", "## Chênh lệch theo cặp", ""]
        if summary["inference_eligible"]:
            lines += [
                "Chênh lệch là Typed DT trừ đối chứng, sau khi lấy trung bình các lần lặp trong từng ca. Khoảng tin cậy 95% lấy mẫu lại theo cấu trúc tòa nhà rồi theo ca. Kiểm định McNemar dùng lần lặp đã chỉ định trước; p được điều chỉnh Holm trong nhóm so sánh. McNemar là phân tích bổ sung theo cặp ca; các ca dùng chung cấu trúc nên phần diễn giải độ bất định ưu tiên khoảng bootstrap theo cụm.",
                "",
                "| Đối chứng | Chênh lệch (điểm %) | KTC 95% | p McNemar đã chỉnh Holm |",
                "|---|---:|---:|---:|",
            ]
            for row in summary["paired_comparisons"]:
                ci = (
                    f"[{100 * row['ci95_low']:.2f}; {100 * row['ci95_high']:.2f}]"
                    if row["ci95_low"] is not None
                    else "chưa đủ cụm"
                )
                lines.append(
                    f"| {METHOD_NAMES[row['compared_method']]} | {100 * row['paired_delta']:.2f} | {ci} | {_number(row['mcnemar_p_holm'], 4)} |"
                )
        else:
            lines.append(
                "Chưa xuất kết luận suy luận thống kê cho lượt chạy này. Các lý do được ghi trong trường `inference_reasons` của `analysis/summary.json`; kết quả hiện tại chỉ được đọc như tổng hợp mô tả."
            )
        lines += [
            "",
            "## Quyết định và phạm vi theo dõi",
            "",
            "Hai cột đầu chỉ chấm trường trạng thái đã khai báo theo các đáp án được chấp nhận; chúng không thay thế việc kiểm tra mọi nhận định trong văn bản. Xin xác minh hoặc chuyển giao có thể phù hợp khi chưa có đủ ngữ cảnh nhưng không được tự tính là hoàn thành một nhiệm vụ có đáp án xác định. Lỗi API được thống kê riêng ở bảng trên.",
            "",
            "| Phương pháp | Chốt lỗi không được nhãn hỗ trợ | Chốt bình thường sai | Chuyển giao phù hợp | Xin xác minh phù hợp | Chuyển giao thừa | Phòng thiếu / quyết định | Phòng thừa / quyết định |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in summary["summary"]:
            lines.append(
                f"| {METHOD_NAMES[row['method']]} | {_boolean_count(row, 'unsupported_fault_status')} | {_boolean_count(row, 'false_normal_status')} | {_boolean_count(row, 'appropriate_handoff')} | {_boolean_count(row, 'appropriate_information_request')} | {_boolean_count(row, 'excessive_handoff')} | {_number(row['mean_missed_rooms'])} | {_number(row['mean_extra_rooms'])} |"
            )
        lines += [
            "",
            "Các tỷ lệ trạng thái dùng số quyết định thực sự được tạo; các tỷ lệ chuyển giao dùng toàn bộ lịch chạy. Số phòng thiếu/thừa mô tả sai lệch của tập cần theo dõi, không phải số phòng đã đo được hỏng. Bảng chi tiết còn giữ `unreported_required_rooms` cho cả lượt không có quyết định, số hành động bị cấm và số mục tiêu hành động sai.",
        ]
        lines += [
            "",
            "## Tài nguyên và độ trễ",
            "",
            "| Phương pháp | Token/lượt đủ usage | Số lượt đủ usage | Thời gian p50 (s) | Thời gian p95 (s) | Số lần đọc thêm/lượt |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in summary["summary"]:
            lines.append(
                f"| {METHOD_NAMES[row['method']]} | {_number(row['mean_total_tokens'], 1)} | {row['usage_complete_records']}/{row['planned_records']} | {_number(row['p50_wall_seconds'])} | {_number(row['p95_wall_seconds'])} | {_number(row['mean_sensor_reads'])} |"
            )
        lines += [
            "",
            "Thời gian thực gồm chuẩn bị ngữ cảnh, chương trình và API; thời gian chờ tín hiệu trong phát lại được ghi riêng. Đây không phải phép đo riêng CPU. Tiền phí chỉ có khi lượt chạy cung cấp số đo hoặc bảng giá hợp lệ. Các tổng token đã biết nhưng chưa đủ usage được giữ riêng và có thể thấp hơn lượng thực sự được tính phí sau một lỗi truyền tải.",
            "",
            "## Phạm vi diễn giải",
            "",
            "Phép thử đo mô-đun cung cấp ngữ cảnh và quyết định trên tập tình huống được tạo theo giao thức. Các cấu trúc tòa nhà trong bộ thử không phải số công trình thực đã triển khai. Đầu vào đã có bằng chứng/cảnh báo; kết quả không tự đo hiệu quả detector giám sát liên tục hoặc toàn bộ workflow B3.",
            "",
            "Bảng `by_group.csv`, `by_layout.csv` và `by_scale.csv` cho biết kết quả theo nhóm ca, cấu trúc quen/giữ riêng và quy mô. Kiểm định chưa có ý nghĩa không chứng minh hai phương pháp tương đương.",
            "",
            "Bảng đối chiếu đề xuất đầu tiên và quyết định cuối được tách ở `DECISION_STAGES_VI.md`. Bảng này dùng chung mẫu số đã lên lịch và giữ riêng trường hợp thiếu nhật ký đầu tiên; kết quả không được diễn giải thành tác dụng riêng của bộ kiểm tra vì các lượt sửa còn có thể gọi thêm công cụ.",
        ]
        pngs = [p for p in figures if p.suffix == ".png"]
        if pngs:
            lines += ["", "## Hình", ""]
            for path in pngs:
                lines.append(f"![{path.stem}](figures/{path.name})")
                lines.append("")
    lines += [
        "",
        "## Tệp kèm theo",
        "",
        "- `analysis/per_case.csv` và JSON: từng ca/phương pháp/lần lặp, kể cả lỗi và lượt chưa bắt đầu.",
        "- `analysis/summary.json`: định nghĩa chỉ số, mức đầy đủ và các bảng tổng hợp.",
        "- `run/`: cấu hình và lịch sử quyết định đã bỏ thông tin bí mật.",
        "- `manifest.json`: danh sách tệp và checksum của gói kết quả.",
    ]
    (directory / "REPORT_VI.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not is_check:
        stage_lines = [
            "# Đề xuất đầu tiên và quyết định cuối",
            "",
            "Cả hai giai đoạn được chấm theo cùng đáp án và quy tắc. Đề xuất đầu tiên chỉ được dùng các lượt đọc xảy ra trước lúc đề xuất đó được ghi. Tỷ lệ hoàn thành đúng dùng toàn bộ lịch chạy; nếu thiếu dấu vết đề xuất đầu tiên, tỷ lệ giai đoạn này được để chưa có. Các tỷ lệ ID và hành động chỉ dùng đầu ra quan sát được.",
            "",
            "| Phương pháp | Giai đoạn | Số lượt quan sát / lịch | Hoàn thành đúng | Đầu ra hợp lệ | Có ID không tồn tại | Hành động bị cấm / đầu ra |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for row in summary["decision_stages"]:
            stage = "Đề xuất đầu" if row["stage"] == "first_proposal" else "Quyết định cuối"
            stage_lines.append(
                f"| {METHOD_NAMES[row['method']]} | {stage} | {row['stage_observable_records']}/{row['planned_records']} | {_percent(row['task_success_rate'])} | {_percent(row['valid_decision_rate'])} | {_percent(row['nonexistent_entity_decision_rate'])} | {_number(row['mean_forbidden_action_count'])} |"
            )
        stage_lines += [
            "",
            "ID được kiểm tra trong các trường cấu trúc của quyết định, đối chiếu với đăng ký của ca và mã đã có trong báo cáo hiện trường hoặc tín hiệu tự động được nhận. Một ID tồn tại nhưng phương pháp chưa truy xuất vẫn khác một ID không tồn tại. Nhận định quan hệ trong văn bản tự do chưa được chấm tự động và được giữ là chưa có số đo.",
            "",
            "CPU, RSS, thời gian chuẩn bị và dựng lại ngữ cảnh có cột riêng trong bảng tổng hợp. RSS được lấy mẫu và cộng theo tiến trình, có thể đếm trùng trang dùng chung hoặc bỏ qua đỉnh rất ngắn; khi không thu đủ CPU của tiến trình con bị timeout, tổng CPU giữ là chưa có. Dung lượng cache và phép đo lập chỉ mục toàn bộ được lưu ở metadata của lượt chạy, không gán lặp cho từng ca. Thời gian cập nhật tăng dần chưa được đo.",
        ]
        (directory / "DECISION_STAGES_VI.md").write_text(
            "\n".join(stage_lines) + "\n", encoding="utf-8"
        )


def _save_figure(fig: Any, directory: Path, name: str) -> list[Path]:
    files = []
    for extension in ("pdf", "svg", "png"):
        path = directory / f"{name}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        files.append(path)
    return files


def _create_figures(summary: Json, directory: Path) -> list[Path]:
    if summary["analysis_kind"] != "benchmark_results":
        return []
    if not any(row["decision_produced_mean"] for row in summary["summary"]):
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    directory.mkdir(parents=True, exist_ok=True)
    methods = summary["methods"]
    legend = [Patch(facecolor=COLORS[m], label=METHOD_NAMES[m]) for m in methods]
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
    files: list[Path] = []
    with plt.rc_context(style):
        groups_found = {row["group"] for row in summary["by_group"]}
        groups = [g for g in GROUP_NAMES if g in groups_found] + sorted(
            groups_found - set(GROUP_NAMES)
        )
        lookup = {(row["group"], row["method"]): row for row in summary["by_group"]}
        fig, ax = plt.subplots(figsize=(7.4, 4.8))
        height = 0.82 / max(1, len(methods))
        center = np.arange(len(groups))
        for index, method in enumerate(methods):
            values = [
                100 * lookup[(group, method)]["task_success_rate"]
                if (group, method) in lookup
                else np.nan
                for group in groups
            ]
            ax.barh(
                center - 0.41 + height * (index + 0.5),
                values,
                height=height * 0.92,
                color=COLORS[method],
            )
        ax.set_yticks(center, [GROUP_NAMES.get(group, group.replace("_", " ")) for group in groups])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Hoàn thành đúng trên lịch chạy (%)")
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        fig.legend(handles=legend, loc="upper center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.87))
        files.extend(_save_figure(fig, directory, "quality_by_group"))
        plt.close(fig)

        paired = [
            row
            for row in summary["paired_comparisons"]
            if row["ci95_low"] is not None and row["ci95_high"] is not None
        ]
        if paired:
            fig, ax = plt.subplots(figsize=(6.5, 2.9))
            for index, row in enumerate(paired):
                delta = 100 * row["paired_delta"]
                low, high = 100 * row["ci95_low"], 100 * row["ci95_high"]
                ax.plot(
                    [low, high], [index, index], color=COLORS[row["compared_method"]], linewidth=1.8
                )
                ax.scatter([delta], [index], color=COLORS[row["compared_method"]], s=37, zorder=3)
            ax.axvline(0, color="#555555", linestyle="--", linewidth=0.9)
            ax.set_yticks(
                range(len(paired)), [METHOD_NAMES[row["compared_method"]] for row in paired]
            )
            ax.invert_yaxis()
            ax.set_xlabel("Chênh lệch Typed DT − đối chứng (điểm %)")
            ax.grid(axis="x", alpha=0.25)
            ax.set_axisbelow(True)
            ax.legend(
                handles=[
                    Line2D([0], [0], color="#555555", marker="o", label="Ước lượng và KTC 95%")
                ],
                loc="best",
                frameon=False,
            )
            fig.tight_layout()
            files.extend(_save_figure(fig, directory, "paired_task_success"))
            plt.close(fig)

        scales = sorted(
            {
                row["room_count"]
                for row in summary["by_scale"]
                if isinstance(row["room_count"], (int, float))
            }
        )
        scale_rows = {(row["room_count"], row["method"]): row for row in summary["by_scale"]}
        if scales and any(row.get("mean_total_tokens") for row in summary["by_scale"]):
            marks = ["o", "s", "^", "D", "v", "P"]
            scale_mark = {scale: marks[index % len(marks)] for index, scale in enumerate(scales)}
            fig, (left, right) = plt.subplots(1, 2, figsize=(8.0, 3.9))
            for method in methods:
                time_x, time_y = [], []
                for scale in scales:
                    row = scale_rows.get((scale, method))
                    if row is None:
                        continue
                    if row["mean_total_tokens"] is not None and row["mean_total_tokens"] > 0:
                        left.scatter(
                            row["mean_total_tokens"],
                            100 * row["task_success_rate"],
                            color=COLORS[method],
                            marker=scale_mark[scale],
                            s=36,
                        )
                    if row["p50_wall_seconds"] is not None:
                        time_x.append(scale)
                        time_y.append(row["p50_wall_seconds"])
                if time_x:
                    right.plot(
                        time_x,
                        time_y,
                        color=COLORS[method],
                        marker="o",
                        linewidth=1.1,
                        markersize=3.5,
                    )
            left.set_xscale("log")
            left.set_xlabel("Token / lượt đủ usage")
            left.set_ylabel("Hoàn thành đúng (%)")
            left.set_ylim(-2, 102)
            right.set_xscale("log")
            right.set_xticks(scales, [str(int(scale)) for scale in scales])
            right.set_xlabel("Quy mô (phòng)")
            right.set_ylabel("Thời gian p50 (s)")
            for ax in (left, right):
                ax.grid(axis="y", alpha=0.25)
                ax.set_axisbelow(True)
            fig.legend(handles=legend, loc="upper center", ncol=3, frameon=False)
            scale_legend = [
                Line2D(
                    [0],
                    [0],
                    color="#555555",
                    marker=scale_mark[scale],
                    linestyle="",
                    label=f"{int(scale)} phòng",
                )
                for scale in scales
            ]
            fig.legend(
                handles=scale_legend, loc="lower center", ncol=min(4, len(scales)), frameon=False
            )
            fig.tight_layout(rect=(0, 0.12, 1, 0.84))
            files.extend(_save_figure(fig, directory, "quality_and_cost_by_scale"))
            plt.close(fig)
    return files


def export_run(root: Path, run_dir: Path) -> Json:
    """Build a result ZIP from an allowlist; never include .env or credentials."""
    root, run_dir = Path(root), Path(run_dir)
    analysis_result = score_run(root, run_dir)
    analysis_dir = Path(analysis_result["analysis_dir"])
    summary = json.loads((analysis_dir / "summary.json").read_text(encoding="utf-8"))
    keys = _known_keys(root)
    archive = run_dir / "sims-dt-benchmark-results.zip"
    with tempfile.TemporaryDirectory(prefix="result-export-", dir=run_dir) as temporary:
        stage = Path(temporary)
        payloads = _export_payloads(run_dir, stage, keys)
        for filename in RUN_FILES:
            source = run_dir / filename
            if source.is_file():
                _copy_record_file(source, stage / "run" / filename, keys, payloads)
        for filename in ANALYSIS_FILES:
            source = analysis_dir / filename
            if source.is_file():
                _copy_record_file(source, stage / "analysis" / filename, keys)
        figures = _create_figures(summary, stage / "figures")
        _write_report(summary, stage, figures)
        for report in stage.glob("*.md"):
            report.write_text(
                redact_export(report.read_text(encoding="utf-8"), keys), encoding="utf-8"
            )
        files = []
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                content = path.read_bytes()
                inspected = gzip.decompress(content) if path.suffix == ".gz" else content
                if any(key.encode("utf-8") in inspected for key in keys):
                    raise ValueError("A secret was still present after export redaction")
                files.append(
                    {
                        "path": path.relative_to(stage).as_posix(),
                        "bytes": len(content),
                        "sha256": hashlib.sha256(content).hexdigest(),
                    }
                )
        _save_json(
            stage / "manifest.json",
            {
                "analysis_kind": summary["analysis_kind"],
                "run_id": redact_export(summary["run_id"], keys),
                "inference_eligible": summary["inference_eligible"],
                "files": files,
                "secret_policy": "Only listed run files and referenced, hash-checked message payloads; authentication fields, configured key values and machine paths removed. Redacted payload references are rehashed. No .env included.",
            },
        )
        next_archive = run_dir / "results-building.zip"
        with zipfile.ZipFile(
            next_archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as bundle:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    bundle.write(path, path.relative_to(stage).as_posix())
        with zipfile.ZipFile(next_archive) as bundle:
            if bundle.testzip() is not None:
                raise ValueError("The result archive failed its integrity check")
        next_archive.replace(archive)
        for report in stage.glob("*.md"):
            shutil.copyfile(report, run_dir / report.name)
        figures_out = run_dir / "figures"
        if figures:
            figures_out.mkdir(exist_ok=True)
            for path in figures:
                shutil.copyfile(path, figures_out / path.name)
        figure_names = [path.name for path in figures]
    return {
        "archive_path": str(archive),
        "report_path": str(run_dir / "REPORT_VI.md"),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "analysis_kind": summary["analysis_kind"],
        "status": summary["status"],
        "inference_eligible": summary["inference_eligible"],
        "figure_files": figure_names,
    }
