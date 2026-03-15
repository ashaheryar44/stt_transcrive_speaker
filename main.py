import argparse
import io
import os
import platform
import subprocess
import time

import numpy as np
import sounddevice as sd
import soundfile as sf
from openai import OpenAI

from constants import (
    DEFAULT_API_BASE_URL,
    DEFAULT_API_MODEL,
    DEFAULT_API_TIMEOUT,
    DEFAULT_CHANNELS,
    DEFAULT_FRAME_DURATION,
    DEFAULT_LANGUAGE,
    DEFAULT_MAX_SEGMENT,
    DEFAULT_MIN_RMS,
    DEFAULT_OVERLAP,
    DEFAULT_PROMPT_MAX_CHARS,
    DEFAULT_PULSE_MONITOR_AUTO,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SILENCE_DURATION,
    DEFAULT_TARGET_RMS,
    DEFAULT_TEMPERATURE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record system audio output and transcribe it with Together AI."
    )
    parser.add_argument(
        "--frame-duration",
        type=float,
        default=DEFAULT_FRAME_DURATION,
        help="Seconds per audio frame used for detection and buffering.",
    )
    parser.add_argument(
        "--max-segment",
        type=float,
        default=DEFAULT_MAX_SEGMENT,
        help="Maximum seconds of audio to send for a single transcription.",
    )
    parser.add_argument(
        "--silence-duration",
        type=float,
        default=DEFAULT_SILENCE_DURATION,
        help="Seconds of silence to wait before sending buffered audio.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help="Sample rate for system audio recording.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional capture device name or index for system audio output.",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=DEFAULT_CHANNELS,
        help="Number of output channels to capture (will be mixed to mono).",
    )
    parser.add_argument(
        "--api-model",
        type=str,
        default=DEFAULT_API_MODEL,
        help="Transcription model to use (Together AI compatible).",
    )
    parser.add_argument(
        "--api-base-url",
        type=str,
        default=DEFAULT_API_BASE_URL,
        help="Base URL for Together AI OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="",
        help="Together AI API key (or set TOGETHER_API_KEY).",
    )
    parser.add_argument(
        "--api-timeout",
        type=float,
        default=DEFAULT_API_TIMEOUT,
        help="Timeout in seconds for OpenAI API calls.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=DEFAULT_LANGUAGE,
        help="Transcription language (use 'en' for English).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Sampling temperature; use 0 for most accurate results.",
    )
    parser.add_argument(
        "--initial-prompt",
        type=str,
        default="",
        help="Optional prompt to guide transcription.",
    )
    parser.add_argument(
        "--carry-prompt",
        action="store_true",
        help="Append the previous transcript to the initial prompt.",
    )
    parser.add_argument(
        "--prompt-max-chars",
        type=int,
        default=DEFAULT_PROMPT_MAX_CHARS,
        help="Max characters of prior text to carry in the prompt.",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="",
        help="Optional path to append transcripts to.",
    )
    parser.add_argument(
        "--min-rms",
        type=float,
        default=DEFAULT_MIN_RMS,
        help="Treat frames below this RMS as silence.",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize audio RMS to improve transcription on quiet mics.",
    )
    parser.add_argument(
        "--target-rms",
        type=float,
        default=DEFAULT_TARGET_RMS,
        help="Target RMS for normalization when enabled.",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=DEFAULT_OVERLAP,
        help="Seconds of audio overlap between segments.",
    )
    parser.add_argument(
        "--pulse-monitor-auto",
        action="store_true",
        default=DEFAULT_PULSE_MONITOR_AUTO,
        help="Auto-select PulseAudio monitor source on Linux.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Print available audio devices and exit.",
    )
    return parser.parse_args()


def resolve_capture_device(
    device: str | None, pulse_monitor: str | None
) -> tuple[int | str | None, str]:
    """Resolve the capture device for system audio output and return a label."""
    if device is not None:
        if device.isdigit():
            resolved = int(device)
        else:
            resolved = device  # sounddevice can resolve device names directly
        return resolved, f"device override: {device}"

    system = platform.system()
    if system == "Windows":
        # Default to the system output device; WASAPI loopback captures from it.
        default_output = sd.default.device[1]
        resolved = None if default_output is None else int(default_output)
        return resolved, "default output device"

    # Linux/macOS: try to auto-select a monitor/loopback input device.
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    preferred_hostapi = None
    for idx, api in enumerate(hostapis):
        name = str(api.get("name", "")).lower()
        if system == "Linux" and "pulse" in name:
            preferred_hostapi = idx
            break
    for idx, dev in enumerate(devices):
        name = str(dev.get("name", "")).lower()
        if dev.get("max_input_channels", 0) > 0 and "monitor" in name:
            if preferred_hostapi is None or dev.get("hostapi") == preferred_hostapi:
                return idx, f"monitor device: {dev.get('name')}"

    if pulse_monitor:
        # Prefer the PulseAudio device and route capture via PULSE_SOURCE.
        for idx, dev in enumerate(devices):
            name = str(dev.get("name", "")).lower()
            if name == "pulse" and dev.get("max_input_channels", 0) > 0:
                return idx, f"pulse device (monitor via PULSE_SOURCE={pulse_monitor})"

    # If PulseAudio is present, prefer the generic pulse device.
    for idx, dev in enumerate(devices):
        name = str(dev.get("name", "")).lower()
        if name == "pulse":
            return idx, "pulse device (default source)"

    # Fall back to the default input device if no monitor was detected.
    default_input = sd.default.device[0]
    resolved = None if default_input is None else int(default_input)
    return resolved, "default input device"


def build_loopback_settings(device_index: int | str | None) -> sd.WasapiSettings | None:
    """Return WASAPI loopback settings when available for the selected device."""
    if platform.system() != "Windows":
        return None
    try:
        if device_index is None:
            return None
        device_info = sd.query_devices(device_index)
        hostapi = sd.query_hostapis(device_info["hostapi"])  # type: ignore[index]
        if "WASAPI" in str(hostapi.get("name", "")):
            return sd.WasapiSettings(loopback=True)
    except Exception:
        return None
    return None


def configure_pulse_monitor(auto_enabled: bool) -> str | None:
    """Discover a PulseAudio monitor source without changing system defaults."""
    if platform.system() != "Linux" or not auto_enabled:
        return None
    try:
        result = subprocess.run(
            ["pactl", "list", "short", "sources"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    for line in result.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[1].endswith(".monitor"):
            return parts[1]
    return None




def record_frame(
    duration: float,
    sample_rate: int,
    channels: int,
    device: int | str | None,
    loopback: sd.WasapiSettings | None,
) -> np.ndarray:
    """Record a short frame of system audio output."""
    frames = int(sample_rate * duration)
    audio = sd.rec(
        frames,
        samplerate=sample_rate,
        channels=channels,
        dtype="float32",
        device=device,
        extra_settings=loopback,
    )
    sd.wait()
    return np.asarray(audio)


def rms_level(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio))))


def normalize_audio(audio: np.ndarray, target_rms: float) -> np.ndarray:
    if audio.size == 0:
        return audio
    current_rms = rms_level(audio)
    if current_rms == 0:
        return audio
    gain = target_rms / current_rms
    return np.clip(audio * gain, -1.0, 1.0)


def mix_to_mono(audio: np.ndarray) -> np.ndarray:
    """Mix multi-channel audio down to mono for transcription."""
    if audio.ndim == 1:
        return audio
    if audio.shape[1] == 1:
        return audio[:, 0]
    return np.mean(audio, axis=1)


def build_prompt(
    base_prompt: str, carry_prompt: bool, last_text: str, max_chars: int
) -> str:
    base_prompt = base_prompt.strip()
    if not carry_prompt or not last_text:
        return base_prompt
    trimmed = last_text.strip()[-max_chars:]
    if base_prompt:
        return f"{base_prompt} {trimmed}"
    return trimmed


def dedupe_text(text: str, last_text: str) -> str:
    if not last_text:
        return text
    if text.startswith(last_text):
        return text[len(last_text) :].lstrip()
    max_overlap = min(len(text), len(last_text), 50)
    for size in range(max_overlap, 10, -1):
        if last_text.endswith(text[:size]):
            return text[size:].lstrip()
    return text


def transcribe_segment(
    client: OpenAI,
    segment: np.ndarray,
    sample_rate: int,
    language: str,
    prompt: str,
    api_model: str,
    temperature: float,
) -> str:
    """Send a buffered audio segment for transcription."""
    buffer = io.BytesIO()
    sf.write(buffer, segment, sample_rate, format="WAV", subtype="PCM_16")
    buffer.seek(0)
    buffer.name = "audio.wav"
    return client.audio.transcriptions.create(
        model=api_model,
        file=buffer,
        language=language,
        prompt=prompt or None,
        temperature=temperature,
        response_format="text",
    ).strip()


def main() -> None:
    args = parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    pulse_monitor = configure_pulse_monitor(args.pulse_monitor_auto)
    if pulse_monitor:
        # Route capture to the monitor source for this process only.
        os.environ["PULSE_SOURCE"] = pulse_monitor
    device, device_label = resolve_capture_device(args.device, pulse_monitor)
    loopback = build_loopback_settings(device)
    if platform.system() == "Windows" and loopback is None:
        raise SystemExit(
            "System audio capture requires a WASAPI loopback device. "
            "On Windows, select a WASAPI output device; on other OSes, "
            "install a virtual loopback device and pass --device."
        )

    api_key = (
        args.api_key.strip()
        or os.getenv("TOGETHER_API_KEY", "")
        or os.getenv("OPENAI_API_KEY", "")
    )
    if not api_key:
        raise SystemExit("Set --api-key or TOGETHER_API_KEY before running.")
    # Together AI is OpenAI-compatible; use its base URL with the OpenAI SDK.
    client = OpenAI(
        api_key=api_key,
        base_url=args.api_base_url,
        timeout=args.api_timeout,
    )
    # Keep stdout clean for transcript-only output.

    output_file = args.output_file.strip()
    language = args.language
    last_text = ""
    overlap_frames = max(0, int(args.sample_rate * args.overlap))
    carryover = np.array([], dtype=np.float32)
    segment_parts: list[np.ndarray] = []
    segment_duration = 0.0
    silence_duration = 0.0
    capturing = False
    while True:
        try:
            frame = record_frame(
                args.frame_duration,
                args.sample_rate,
                args.channels,
                device,
                loopback,
            )
            mono = mix_to_mono(frame)
            level = rms_level(mono)

            if level < args.min_rms:
                # No system audio output detected; keep waiting.
                if capturing:
                    silence_duration += args.frame_duration
                    if silence_duration >= args.silence_duration:
                        # Enough silence: finalize the buffered segment.
                        segment = np.concatenate(segment_parts) if segment_parts else None
                        if segment is not None and segment.size:
                            if overlap_frames > 0 and carryover.size:
                                segment = np.concatenate([carryover, segment])
                            if args.normalize:
                                segment = normalize_audio(segment, args.target_rms)
                            prompt = build_prompt(
                                args.initial_prompt,
                                args.carry_prompt,
                                last_text,
                                args.prompt_max_chars,
                            )
                            text = transcribe_segment(
                                client,
                                segment,
                                args.sample_rate,
                                language,
                                prompt,
                                args.api_model,
                                args.temperature,
                            )
                            if text:
                                if overlap_frames > 0:
                                    text = dedupe_text(text, last_text)
                                if text:
                                    print(text, flush=True)
                                    if output_file:
                                        with open(output_file, "a", encoding="utf-8") as handle:
                                            handle.write(f"{text}\n")
                                    last_text = text
                            if overlap_frames > 0:
                                # Save tail audio to reduce segment boundary cuts.
                                carryover = segment[-overlap_frames:]
                        # Reset state after sending.
                        capturing = False
                        segment_parts = []
                        segment_duration = 0.0
                        silence_duration = 0.0
                continue

            # Audio detected: start or continue a segment.
            if not capturing:
                capturing = True
                segment_parts = []
                segment_duration = 0.0
                silence_duration = 0.0

            segment_parts.append(mono)
            segment_duration += args.frame_duration
            silence_duration = 0.0

            if segment_duration >= args.max_segment:
                segment = np.concatenate(segment_parts) if segment_parts else None
                if segment is not None and segment.size:
                    if overlap_frames > 0 and carryover.size:
                        segment = np.concatenate([carryover, segment])
                    if args.normalize:
                        segment = normalize_audio(segment, args.target_rms)
                    prompt = build_prompt(
                        args.initial_prompt,
                        args.carry_prompt,
                        last_text,
                        args.prompt_max_chars,
                    )
                    text = transcribe_segment(
                        client,
                        segment,
                        args.sample_rate,
                        language,
                        prompt,
                        args.api_model,
                        args.temperature,
                    )
                    if text:
                        if overlap_frames > 0:
                            text = dedupe_text(text, last_text)
                        if text:
                            print(text, flush=True)
                            if output_file:
                                with open(output_file, "a", encoding="utf-8") as handle:
                                    handle.write(f"{text}\n")
                            last_text = text
                    if overlap_frames > 0:
                        # Save tail audio to reduce segment boundary cuts.
                        carryover = segment[-overlap_frames:]
                # Reset for the next segment; ongoing audio will start a new one.
                capturing = False
                segment_parts = []
                segment_duration = 0.0
                silence_duration = 0.0
        except KeyboardInterrupt:
            print("\nStopped.")
            break


if __name__ == "__main__":
    main()
