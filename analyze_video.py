#!/usr/bin/env python3
"""
Screen Recording Analysis Pipeline
===================================
Analyzes screen recording videos using Qwen3-VL-8B-Instruct via vLLM.

Extracts frames from the video at configurable intervals, sends them to the
vLLM server for visual analysis, and produces a comprehensive text report
describing what happened on screen.

Usage:
    python analyze_video.py <video_file> [options]

Examples:
    python analyze_video.py recording.mp4
    python analyze_video.py recording.mp4 --fps 0.5 --output report.txt
    python analyze_video.py recording.mp4 --fps 2 --api-url http://localhost:8000/v1
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import psutil
from openai import OpenAI
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------
DEFAULT_API_URL = "http://localhost:8000/v1"
DEFAULT_MODEL_NAME = "qwen3-vl-8b"
DEFAULT_FPS = 1.0  # Extract 1 frame per second
DEFAULT_MAX_FRAMES = None  # No limit by default; use --max-frames to cap
DEFAULT_MAX_TOKENS = 1024
DEFAULT_PIPELINES = 3  # Number of parallel analysis pipelines

FRAME_ANALYSIS_PROMPT = (
    "This is a frame captured from a screen recording video. "
    "Describe in detail what is visible on the screen. Include:\n"
    "- Which application(s) or window(s) are open\n"
    "- Any visible text, menus, dialogs, or UI elements\n"
    "- What action the user appears to be performing\n"
    "- Any notable changes or state of the screen\n"
    "Be concise but thorough."
)

SUMMARY_PROMPT_TEMPLATE = (
    "You are analyzing a screen recording video. Below are chronological descriptions "
    "of frames extracted from the video at regular intervals.\n\n"
    "{frame_descriptions}\n\n"
    "Based on these frame-by-frame descriptions, provide a comprehensive analysis of "
    "the entire screen recording. Include:\n"
    "1. **Overview**: A brief summary of what the recording shows\n"
    "2. **Timeline of Actions**: A chronological list of the key actions and events\n"
    "3. **Applications Used**: Which applications or tools were used\n"
    "4. **Key Observations**: Any notable patterns, workflows, or interesting details\n"
    "5. **Conclusion**: What the user was trying to accomplish\n\n"
    "Provide a clear, well-structured analysis."
)

CHUNK_SUMMARY_PROMPT_TEMPLATE = (
    "You are analyzing a segment of a screen recording video. Below are chronological "
    "descriptions of frames extracted from this segment of the video.\n\n"
    "{frame_descriptions}\n\n"
    "Provide a detailed summary of what happens in this segment of the recording. "
    "Include the key actions, applications used, and any notable events. "
    "Preserve important details and timestamps. Be thorough but concise."
)

CONSOLIDATION_PROMPT_TEMPLATE = (
    "You are analyzing a screen recording video. The video was analyzed in segments, "
    "and below are the summaries of each segment in chronological order.\n\n"
    "{chunk_summaries}\n\n"
    "Based on these segment summaries, provide a comprehensive analysis of "
    "the entire screen recording. Include:\n"
    "1. **Overview**: A brief summary of what the recording shows\n"
    "2. **Timeline of Actions**: A chronological list of the key actions and events\n"
    "3. **Applications Used**: Which applications or tools were used\n"
    "4. **Key Observations**: Any notable patterns, workflows, or interesting details\n"
    "5. **Conclusion**: What the user was trying to accomplish\n\n"
    "Provide a clear, well-structured analysis."
)

DEFAULT_CONTEXT_SIZE = 32768  # Model's maximum context length in tokens
PROMPT_OVERHEAD_TOKENS = 500  # Reserved tokens for prompt template text


# ---------------------------------------------------------------------------
# Resource monitoring
# ---------------------------------------------------------------------------
class ResourceMonitor:
    """Background thread that samples CPU, RAM, GPU utilization, and GPU memory."""

    def __init__(self, sample_interval: float = 1.0):
        self.sample_interval = sample_interval
        self._stop_event = threading.Event()
        self._thread = None
        self.cpu_samples: list[float] = []
        self.ram_samples: list[float] = []       # percent
        self.ram_used_mb: list[float] = []        # MB
        self.gpu_util_samples: list[float] = []   # percent
        self.gpu_mem_used_mb: list[float] = []    # MB
        self.gpu_mem_total_mb: float = 0.0

    def _query_gpu(self):
        """Query nvidia-smi for GPU utilization and memory."""
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                # Take first GPU line
                line = result.stdout.strip().split("\n")[0]
                parts = [p.strip() for p in line.split(",")]
                gpu_util = float(parts[0])
                mem_used = float(parts[1])
                mem_total = float(parts[2])
                return gpu_util, mem_used, mem_total
        except Exception:
            pass
        return None, None, None

    def _sample_loop(self):
        while not self._stop_event.is_set():
            # CPU
            cpu = psutil.cpu_percent(interval=0)
            self.cpu_samples.append(cpu)

            # RAM
            mem = psutil.virtual_memory()
            self.ram_samples.append(mem.percent)
            self.ram_used_mb.append(mem.used / (1024 * 1024))

            # GPU
            gpu_util, gpu_mem_used, gpu_mem_total = self._query_gpu()
            if gpu_util is not None:
                self.gpu_util_samples.append(gpu_util)
                self.gpu_mem_used_mb.append(gpu_mem_used)
                self.gpu_mem_total_mb = gpu_mem_total

            self._stop_event.wait(self.sample_interval)

    def start(self):
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)

    def summary(self) -> dict:
        """Return a summary dict of resource usage."""
        def _avg(lst):
            return sum(lst) / len(lst) if lst else 0.0

        def _peak(lst):
            return max(lst) if lst else 0.0

        ram_total_mb = psutil.virtual_memory().total / (1024 * 1024)

        return {
            "cpu_avg_percent": round(_avg(self.cpu_samples), 1),
            "cpu_peak_percent": round(_peak(self.cpu_samples), 1),
            "ram_avg_percent": round(_avg(self.ram_samples), 1),
            "ram_peak_percent": round(_peak(self.ram_samples), 1),
            "ram_avg_used_mb": round(_avg(self.ram_used_mb), 0),
            "ram_peak_used_mb": round(_peak(self.ram_used_mb), 0),
            "ram_total_mb": round(ram_total_mb, 0),
            "gpu_avg_percent": round(_avg(self.gpu_util_samples), 1),
            "gpu_peak_percent": round(_peak(self.gpu_util_samples), 1),
            "gpu_mem_avg_used_mb": round(_avg(self.gpu_mem_used_mb), 0),
            "gpu_mem_peak_used_mb": round(_peak(self.gpu_mem_used_mb), 0),
            "gpu_mem_total_mb": round(self.gpu_mem_total_mb, 0),
            "num_samples": len(self.cpu_samples),
        }


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------
def extract_frames(video_path: str, fps: float, max_frames: int) -> list[dict]:
    """
    Extract frames from a video file at the specified rate.

    Args:
        video_path: Path to the video file.
        fps: Frames per second to extract (e.g., 0.5 = one frame every 2 seconds).
        max_frames: Maximum number of frames to extract.

    Returns:
        List of dicts with keys: 'index', 'timestamp', 'image_base64'
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video file: {video_path}", file=sys.stderr)
        sys.exit(1)

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / video_fps if video_fps > 0 else 0

    print(f"[INFO] Video: {video_path}")
    print(f"[INFO] Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"[INFO] FPS: {video_fps:.2f}, Total frames: {total_frames}, Duration: {duration:.1f}s")
    print(f"[INFO] Extracting at {fps} fps (1 frame every {1/fps:.1f}s)")

    # Calculate which frames to extract
    frame_interval = video_fps / fps  # interval in video frame numbers
    frames_to_extract = []
    frame_num = 0
    while frame_num < total_frames:
        if max_frames is not None and len(frames_to_extract) >= max_frames:
            break
        frames_to_extract.append(int(frame_num))
        frame_num += frame_interval

    print(f"[INFO] Will extract {len(frames_to_extract)} frames")

    extracted = []
    for i, target_frame in enumerate(frames_to_extract):
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        if not ret:
            print(f"[WARN] Could not read frame {target_frame}, skipping.")
            continue

        timestamp = target_frame / video_fps

        # Resize if frame is very large (to reduce API payload; keep it readable)
        h, w = frame.shape[:2]
        max_dim = 1280
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

        # Encode to JPEG and then base64
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_base64 = base64.b64encode(buffer).decode("utf-8")

        extracted.append({
            "index": i,
            "timestamp": timestamp,
            "image_base64": img_base64,
        })

    cap.release()
    print(f"[OK] Extracted {len(extracted)} frames")
    return extracted


# ---------------------------------------------------------------------------
# Frame analysis
# ---------------------------------------------------------------------------
def analyze_frame(client: OpenAI, model: str, frame: dict, max_tokens: int,
                  pipeline_id: int | None = None) -> str:
    """
    Send a single frame to the VLM for analysis.

    Args:
        client: OpenAI client instance.
        model: Model name.
        frame: Dict with 'index', 'timestamp', 'image_base64'.
        max_tokens: Max tokens for the response.

    Returns:
        The model's text description of the frame.
    """
    timestamp_str = f"{frame['timestamp']:.1f}s"

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{frame['image_base64']}"
                    },
                },
                {
                    "type": "text",
                    "text": f"[Timestamp: {timestamp_str}] {FRAME_ANALYSIS_PROMPT}",
                },
            ],
        }
    ]

    tag = f"[Pipeline {pipeline_id}] " if pipeline_id is not None else ""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"[ERROR {tag}analyzing frame at {timestamp_str}: {e}]"


def analyze_frames_parallel(
    client: OpenAI,
    model: str,
    frames: list[dict],
    max_tokens: int,
    num_pipelines: int,
) -> tuple[list[dict], dict]:
    """
    Analyze frames in parallel using multiple pipelines with progress bars.

    Frames are distributed round-robin across pipelines. Each pipeline
    processes its assigned frames sequentially, but all pipelines run
    concurrently — vLLM batches the simultaneous requests for GPU efficiency.

    Displays a tqdm progress bar per pipeline plus an overall progress bar.

    Args:
        client: OpenAI client instance.
        model: Model name.
        frames: List of frame dicts with 'index', 'timestamp', 'image_base64'.
        max_tokens: Max tokens per frame analysis.
        num_pipelines: Number of parallel pipelines.

    Returns:
        Tuple of (sorted frame_analyses list, pipeline_stats dict).
    """
    # Distribute frames round-robin across pipelines
    pipeline_frames: dict[int, list[dict]] = defaultdict(list)
    for i, frame in enumerate(frames):
        pipeline_id = i % num_pipelines
        pipeline_frames[pipeline_id].append(frame)

    active_pipelines = len(pipeline_frames)
    print(f"[INFO] Distributing {len(frames)} frames across {active_pipelines} pipelines")
    for pid in range(active_pipelines):
        count = len(pipeline_frames[pid])
        print(f"  Pipeline {pid}: {count} frames")
    print()  # blank line before progress bars

    total_frames = len(frames)
    pipeline_stats: dict[int, dict] = {}

    # Create tqdm progress bars: one per pipeline + one overall
    # Use position parameter to stack them vertically
    bar_format = "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"

    pipeline_bars: dict[int, tqdm] = {}
    for pid in range(active_pipelines):
        pipeline_bars[pid] = tqdm(
            total=len(pipeline_frames[pid]),
            desc=f"  Pipeline {pid}",
            position=pid,
            leave=True,
            bar_format=bar_format,
            unit="frame",
        )

    overall_bar = tqdm(
        total=total_frames,
        desc="  Overall  ",
        position=active_pipelines,
        leave=True,
        bar_format=bar_format,
        unit="frame",
        colour="green",
    )

    # Lock for thread-safe progress bar updates
    progress_lock = threading.Lock()

    def run_pipeline(pipeline_id: int, assigned_frames: list[dict]) -> list[dict]:
        """Worker function: analyze all frames assigned to this pipeline."""
        results = []
        pipe_start = time.time()
        pbar = pipeline_bars[pipeline_id]

        for frame in assigned_frames:
            ts = frame["timestamp"]
            frame_start = time.time()

            description = analyze_frame(
                client, model, frame, max_tokens, pipeline_id=pipeline_id
            )

            frame_elapsed = time.time() - frame_start

            results.append({
                "index": frame["index"],
                "timestamp": ts,
                "description": description,
                "pipeline_id": pipeline_id,
                "frame_time": frame_elapsed,
            })

            with progress_lock:
                pbar.update(1)
                overall_bar.update(1)

        pipe_elapsed = time.time() - pipe_start
        pipeline_stats[pipeline_id] = {
            "frames": len(assigned_frames),
            "elapsed": pipe_elapsed,
        }
        return results

    # Launch pipelines using ThreadPoolExecutor
    all_results: list[dict] = []
    with ThreadPoolExecutor(max_workers=active_pipelines) as executor:
        futures = {
            executor.submit(run_pipeline, pid, pipeline_frames[pid]): pid
            for pid in range(active_pipelines)
        }
        for future in as_completed(futures):
            pid = futures[future]
            try:
                results = future.result()
                all_results.extend(results)
            except Exception as e:
                tqdm.write(f"[ERROR] Pipeline {pid} failed: {e}")

    # Close all progress bars
    for pbar in pipeline_bars.values():
        pbar.close()
    overall_bar.close()

    # Add some newlines to clear past the progress bar area
    print("\n" * active_pipelines)

    # Sort by original frame index to restore chronological order
    all_results.sort(key=lambda x: x["index"])

    return all_results, pipeline_stats



def estimate_tokens(text: str) -> int:
    """Estimate the number of tokens in a text string.

    Uses a simple heuristic of ~4 characters per token, which is a
    conservative approximation for English text and avoids requiring
    a tokenizer dependency.
    """
    return len(text) // 4


def _build_frame_descriptions(frame_analyses: list[dict]) -> str:
    """Join frame analyses into a single chronological text block."""
    return "\n\n".join(
        f"**Frame at {fa['timestamp']:.1f}s:**\n{fa['description']}"
        for fa in frame_analyses
    )


def _call_llm(client: OpenAI, model: str, prompt: str, max_tokens: int) -> str:
    """Send a text prompt to the LLM and return the response text."""
    messages = [{"role": "user", "content": prompt}]
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()


def _chunk_frame_analyses(
    frame_analyses: list[dict],
    max_input_tokens: int,
    prompt_template: str,
) -> list[list[dict]]:
    """Split frame analyses into chunks that fit within *max_input_tokens*.

    Each chunk, when formatted with *prompt_template*, will stay within
    the token budget.  Frames are kept in chronological order.
    """
    # Estimate the overhead of the template itself (without frame text)
    template_overhead = estimate_tokens(
        prompt_template.replace("{frame_descriptions}", "")
    )
    budget = max_input_tokens - template_overhead

    chunks: list[list[dict]] = []
    current_chunk: list[dict] = []
    current_tokens = 0

    for fa in frame_analyses:
        entry = f"**Frame at {fa['timestamp']:.1f}s:**\n{fa['description']}\n\n"
        entry_tokens = estimate_tokens(entry)

        if current_chunk and (current_tokens + entry_tokens) > budget:
            chunks.append(current_chunk)
            current_chunk = []
            current_tokens = 0

        current_chunk.append(fa)
        current_tokens += entry_tokens

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def generate_summary(
    client: OpenAI,
    model: str,
    frame_analyses: list[dict],
    max_tokens: int,
    context_size: int = DEFAULT_CONTEXT_SIZE,
) -> str:
    """
    Generate a comprehensive summary from all frame analyses.

    If the combined frame descriptions exceed the model's context window,
    the function automatically splits them into smaller chunks, summarises
    each chunk independently, and then consolidates the chunk summaries
    into a final comprehensive summary.  This process is applied
    recursively if the consolidated chunk summaries are themselves too
    large.

    Args:
        client: OpenAI client instance.
        model: Model name.
        frame_analyses: List of dicts with 'timestamp' and 'description'.
        max_tokens: Max tokens for the summary output.
        context_size: The model's maximum context length in tokens.

    Returns:
        The comprehensive analysis text.
    """
    max_input_tokens = context_size - max_tokens - PROMPT_OVERHEAD_TOKENS

    # --- Attempt a single-shot summary first ---
    frame_descriptions = _build_frame_descriptions(frame_analyses)
    prompt = SUMMARY_PROMPT_TEMPLATE.format(frame_descriptions=frame_descriptions)
    estimated = estimate_tokens(prompt)

    if estimated <= max_input_tokens:
        # Everything fits in one call
        try:
            return _call_llm(client, model, prompt, max_tokens)
        except Exception as e:
            return f"[ERROR generating summary: {e}]"

    # --- Hierarchical chunked summarisation ---
    print(
        f"[INFO] Prompt too large (est. ~{estimated} tokens, "
        f"budget ~{max_input_tokens} input tokens). "
        f"Splitting into chunks for hierarchical summarisation."
    )

    chunks = _chunk_frame_analyses(
        frame_analyses, max_input_tokens, CHUNK_SUMMARY_PROMPT_TEMPLATE
    )
    print(f"[INFO] Split {len(frame_analyses)} frame descriptions into {len(chunks)} chunks")

    # Level 1: summarise each chunk
    chunk_summaries: list[str] = []
    for i, chunk in enumerate(chunks):
        ts_start = chunk[0]["timestamp"]
        ts_end = chunk[-1]["timestamp"]
        print(
            f"[INFO]   Summarising chunk {i + 1}/{len(chunks)} "
            f"({len(chunk)} frames, {ts_start:.1f}s – {ts_end:.1f}s)..."
        )
        chunk_desc = _build_frame_descriptions(chunk)
        chunk_prompt = CHUNK_SUMMARY_PROMPT_TEMPLATE.format(
            frame_descriptions=chunk_desc
        )
        try:
            chunk_summary = _call_llm(client, model, chunk_prompt, max_tokens)
            chunk_summaries.append(
                f"**Segment {i + 1} ({ts_start:.1f}s – {ts_end:.1f}s):**\n{chunk_summary}"
            )
        except Exception as e:
            chunk_summaries.append(
                f"**Segment {i + 1} ({ts_start:.1f}s – {ts_end:.1f}s):**\n"
                f"[ERROR summarising chunk: {e}]"
            )

    # Level 2: consolidate chunk summaries
    combined_summaries = "\n\n".join(chunk_summaries)
    consolidation_prompt = CONSOLIDATION_PROMPT_TEMPLATE.format(
        chunk_summaries=combined_summaries
    )
    consolidation_tokens = estimate_tokens(consolidation_prompt)

    if consolidation_tokens <= max_input_tokens:
        print("[INFO] Consolidating chunk summaries into final summary...")
        try:
            return _call_llm(client, model, consolidation_prompt, max_tokens)
        except Exception as e:
            return f"[ERROR generating consolidated summary: {e}]"
    else:
        # Recursive case: chunk summaries are still too large
        print(
            f"[INFO] Consolidated prompt still too large "
            f"(est. ~{consolidation_tokens} tokens). "
            f"Applying recursive summarisation..."
        )
        # Convert chunk summaries into pseudo-frame-analyses for recursion
        pseudo_analyses = []
        for i, cs in enumerate(chunk_summaries):
            pseudo_analyses.append({
                "timestamp": chunks[i][0]["timestamp"],
                "description": cs,
            })
        return generate_summary(
            client, model, pseudo_analyses, max_tokens, context_size
        )


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def format_duration(seconds: float) -> str:
    """Format seconds into human-readable string."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}m {secs:.2f}s"


def build_performance_section(
    frame_extraction_time: float,
    inference_time: float,
    summary_time: float,
    total_time: float,
    num_frames: int,
    resource_stats: dict,
) -> str:
    """Build the performance & resource utilization section of the report."""
    lines = []
    lines.append("-" * 40)
    lines.append("PERFORMANCE & RESOURCE UTILIZATION")
    lines.append("-" * 40)

    # Timing
    lines.append("")
    lines.append("Timing:")
    lines.append(f"  Frame extraction time:      {format_duration(frame_extraction_time)}")
    lines.append(f"  GPU inference time (frames): {format_duration(inference_time)}")
    if summary_time > 0:
        lines.append(f"  GPU inference time (summary):{format_duration(summary_time)}")
    lines.append(f"  Total analysis time:         {format_duration(total_time)}")
    if num_frames > 0 and inference_time > 0:
        avg_per_frame = inference_time / num_frames
        lines.append(f"  Avg time per frame:          {format_duration(avg_per_frame)}")

    # CPU
    lines.append("")
    lines.append("CPU Utilization:")
    lines.append(f"  Average: {resource_stats['cpu_avg_percent']:.1f}%")
    lines.append(f"  Peak:    {resource_stats['cpu_peak_percent']:.1f}%")

    # RAM
    lines.append("")
    lines.append("RAM Utilization:")
    lines.append(f"  Average: {resource_stats['ram_avg_percent']:.1f}%  ({resource_stats['ram_avg_used_mb']:.0f} MB / {resource_stats['ram_total_mb']:.0f} MB)")
    lines.append(f"  Peak:    {resource_stats['ram_peak_percent']:.1f}%  ({resource_stats['ram_peak_used_mb']:.0f} MB / {resource_stats['ram_total_mb']:.0f} MB)")

    # GPU
    if resource_stats["gpu_mem_total_mb"] > 0:
        lines.append("")
        lines.append("GPU Utilization:")
        lines.append(f"  Average: {resource_stats['gpu_avg_percent']:.1f}%")
        lines.append(f"  Peak:    {resource_stats['gpu_peak_percent']:.1f}%")
        lines.append("")
        lines.append("GPU Memory (VRAM):")
        lines.append(f"  Average: {resource_stats['gpu_mem_avg_used_mb']:.0f} MB / {resource_stats['gpu_mem_total_mb']:.0f} MB")
        lines.append(f"  Peak:    {resource_stats['gpu_mem_peak_used_mb']:.0f} MB / {resource_stats['gpu_mem_total_mb']:.0f} MB")

    lines.append("")
    lines.append(f"  (Sampled {resource_stats['num_samples']} times during analysis)")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Analyze a screen recording video using Qwen3-VL-8B-Instruct via vLLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python analyze_video.py recording.mp4\n"
            "  python analyze_video.py recording.mp4 --fps 0.5 --output report.txt\n"
            "  python analyze_video.py recording.mp4 --fps 2 --max-frames 30\n"
        ),
    )
    parser.add_argument("video", help="Path to the screen recording video file")
    parser.add_argument(
        "--fps", type=float, default=DEFAULT_FPS,
        help=f"Frames per second to extract (default: {DEFAULT_FPS})"
    )
    parser.add_argument(
        "--max-frames", type=int, default=DEFAULT_MAX_FRAMES,
        help="Maximum number of frames to extract (default: no limit)"
    )
    parser.add_argument(
        "--api-url", default=DEFAULT_API_URL,
        help=f"vLLM API base URL (default: {DEFAULT_API_URL})"
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL_NAME,
        help=f"Model name as served by vLLM (default: {DEFAULT_MODEL_NAME})"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
        help=f"Max tokens per frame analysis (default: {DEFAULT_MAX_TOKENS})"
    )
    parser.add_argument(
        "--summary-max-tokens", type=int, default=2048,
        help="Max tokens for the final summary (default: 2048)"
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Output file path for the analysis report (default: print to stdout)"
    )
    parser.add_argument(
        "--no-summary", action="store_true",
        help="Skip the final summary generation (only output per-frame analysis)"
    )
    parser.add_argument(
        "--context-size", type=int, default=DEFAULT_CONTEXT_SIZE,
        help=f"Model's maximum context length in tokens (default: {DEFAULT_CONTEXT_SIZE})"
    )
    parser.add_argument(
        "--pipelines", type=int, default=DEFAULT_PIPELINES,
        help=f"Number of parallel analysis pipelines (default: {DEFAULT_PIPELINES})"
    )

    args = parser.parse_args()

    # Validate video file
    if not os.path.isfile(args.video):
        print(f"[ERROR] Video file not found: {args.video}", file=sys.stderr)
        sys.exit(1)

    # Initialize OpenAI client (pointed at vLLM)
    client = OpenAI(
        api_key="EMPTY",  # vLLM doesn't require a real key
        base_url=args.api_url,
    )

    # Test server connectivity
    print(f"[INFO] Connecting to vLLM server at {args.api_url}...")
    try:
        models = client.models.list()
        available_models = [m.id for m in models.data]
        print(f"[OK] Connected. Available models: {available_models}")
        if args.model not in available_models:
            print(
                f"[WARN] Model '{args.model}' not found in available models. "
                f"Available: {available_models}",
                file=sys.stderr,
            )
    except Exception as e:
        print(f"[ERROR] Cannot connect to vLLM server at {args.api_url}: {e}", file=sys.stderr)
        print("        Make sure the server is running (./start.sh)", file=sys.stderr)
        sys.exit(1)

    # Start resource monitor
    monitor = ResourceMonitor(sample_interval=2.0)
    monitor.start()

    overall_start = time.time()

    # -----------------------------------------------------------------------
    # Step 1: Extract frames
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  STEP 1: Extracting frames from video")
    print("=" * 60)

    t0 = time.time()
    frames = extract_frames(args.video, args.fps, args.max_frames)
    frame_extraction_time = time.time() - t0
    print(f"[TIMING] Frame extraction took {format_duration(frame_extraction_time)}")

    if not frames:
        print("[ERROR] No frames extracted from video.", file=sys.stderr)
        monitor.stop()
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Step 2: Analyze each frame (parallel pipelines)
    # -----------------------------------------------------------------------
    num_pipelines = min(args.pipelines, len(frames))  # don't exceed frame count
    print("\n" + "=" * 60)
    print(f"  STEP 2: Analyzing frames with VLM ({num_pipelines} parallel pipelines)")
    print("=" * 60)

    t0 = time.time()
    frame_analyses, pipeline_stats = analyze_frames_parallel(
        client, args.model, frames, args.max_tokens, num_pipelines
    )
    inference_time = time.time() - t0

    # Print per-pipeline timing
    print(f"\n[TIMING] Frame inference took {format_duration(inference_time)} "
          f"({num_pipelines} pipelines)")
    for pid in sorted(pipeline_stats.keys()):
        ps = pipeline_stats[pid]
        print(f"  Pipeline {pid}: {ps['frames']} frames in "
              f"{format_duration(ps['elapsed'])}")
    if len(frames) > 0 and inference_time > 0:
        seq_estimate = sum(
            fa.get("frame_time", 0) for fa in frame_analyses
        )
        speedup = seq_estimate / inference_time if inference_time > 0 else 1.0
        print(f"  Estimated sequential time: {format_duration(seq_estimate)}")
        print(f"  Speedup factor: {speedup:.2f}x")

    # -----------------------------------------------------------------------
    # Step 3: Generate summary
    # -----------------------------------------------------------------------
    summary = None
    summary_time = 0.0
    if not args.no_summary and len(frame_analyses) > 1:
        print("\n" + "=" * 60)
        print("  STEP 3: Generating comprehensive summary")
        print("=" * 60)
        t0 = time.time()
        summary = generate_summary(
            client, args.model, frame_analyses, args.summary_max_tokens,
            context_size=args.context_size,
        )
        summary_time = time.time() - t0
        print(f"[TIMING] Summary generation took {format_duration(summary_time)}")

    total_time = time.time() - overall_start

    # Stop resource monitor
    monitor.stop()
    resource_stats = monitor.summary()

    # -----------------------------------------------------------------------
    # Step 4: Output report
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  ANALYSIS REPORT")
    print("=" * 60)

    report_lines = []
    report_lines.append("SCREEN RECORDING ANALYSIS REPORT")
    report_lines.append("=" * 40)
    report_lines.append(f"Video: {args.video}")
    report_lines.append(f"Frames analyzed: {len(frame_analyses)}")
    report_lines.append(f"Model: {args.model}")
    report_lines.append(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")

    report_lines.append("-" * 40)
    report_lines.append("FRAME-BY-FRAME ANALYSIS")
    report_lines.append(f"(Processed with {num_pipelines} parallel pipelines)")
    report_lines.append("-" * 40)
    for fa in frame_analyses:
        report_lines.append(f"\n[{fa['timestamp']:.1f}s]")
        report_lines.append(fa["description"])

    if summary:
        report_lines.append("")
        report_lines.append("-" * 40)
        report_lines.append("COMPREHENSIVE SUMMARY")
        report_lines.append("-" * 40)
        report_lines.append(summary)

    # Performance section
    report_lines.append("")
    perf_section = build_performance_section(
        frame_extraction_time=frame_extraction_time,
        inference_time=inference_time,
        summary_time=summary_time,
        total_time=total_time,
        num_frames=len(frame_analyses),
        resource_stats=resource_stats,
    )
    report_lines.append(perf_section)

    # Pipeline details in report
    report_lines.append("")
    report_lines.append("Pipeline Parallelism:")
    report_lines.append(f"  Pipelines used: {num_pipelines}")
    for pid in sorted(pipeline_stats.keys()):
        ps = pipeline_stats[pid]
        report_lines.append(
            f"  Pipeline {pid}: {ps['frames']} frames in "
            f"{format_duration(ps['elapsed'])}"
        )
    seq_estimate = sum(fa.get("frame_time", 0) for fa in frame_analyses)
    if inference_time > 0:
        speedup = seq_estimate / inference_time
        report_lines.append(f"  Estimated sequential time: {format_duration(seq_estimate)}")
        report_lines.append(f"  Actual wall-clock time:    {format_duration(inference_time)}")
        report_lines.append(f"  Speedup factor:            {speedup:.2f}x")

    report = "\n".join(report_lines)

    print(report)

    if args.output:
        output_path = Path(args.output)
        output_path.write_text(report, encoding="utf-8")
        print(f"\n[OK] Report saved to: {output_path}")

    print("\n[DONE] Analysis complete.")


if __name__ == "__main__":
    main()