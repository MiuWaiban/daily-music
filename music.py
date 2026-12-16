#!/usr/bin/env python3
"""每日程序作曲：以日期为种子生成旋律，手写 MIDI + numpy 合成 WAV。

风格轮换：五声音阶民谣 / 爵士走句 / 环境氛围。MIDI 为 format 0 单轨，
自己拼字节（VLQ delta、tempo meta、program change、note on/off），不依赖第三方库。
"""
import hashlib
import os
import re
import struct
import wave
from datetime import datetime, timedelta, timezone

import numpy as np

CST = timezone(timedelta(hours=8))
TPQ = 480  # ticks per quarter note
SR = 44100

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def seed_of(date):
    return int(hashlib.sha256(date.isoformat().encode()).hexdigest()[:12], 16)


class Rng:
    def __init__(self, seed):
        self.state = seed or 1

    def next(self):
        # xorshift64
        x = self.state & 0xFFFFFFFFFFFFFFFF
        x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
        x ^= x >> 7
        x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
        self.state = x
        return x

    def randint(self, lo, hi):
        return lo + self.next() % (hi - lo + 1)

    def choice(self, seq):
        return seq[self.next() % len(seq)]

    def random(self):
        return self.next() / 2**64


# ---------- 作曲 ----------
def compose_folk(rng, root):
    """五声音阶民谣：旋律 + 根音低音，16 小节。"""
    scale = [0, 2, 4, 7, 9]
    tempo = rng.randint(92, 108)
    notes = []  # (start_beat, dur_beat, midi, vel, prog)
    deg = rng.randint(2, 4)
    for bar in range(16):
        base = bar * 4
        # 低音：每小节根音（偶数小节换五度）
        bass = root - 12 + (7 if bar % 4 == 2 else 0)
        notes.append((base, 3.5, bass, 70, 32))
        beat = 0.0
        while beat < 4.0:
            dur = rng.choice([0.5, 0.5, 1.0, 1.0, 1.5])
            if beat + dur > 4.0:
                dur = 4.0 - beat
            deg = max(0, min(9, deg + rng.randint(-2, 2)))
            midi = root + 12 + scale[deg % 5] + 12 * (deg // 5)
            notes.append((base + beat, dur * 0.92, midi, rng.randint(80, 105), 0))
            beat += dur
    return notes, tempo, "五声音阶民谣", f"{NOTE_NAMES[root % 12]} 大调五声音阶"


def compose_jazz(rng, root):
    """爵士走句：Dorian 音阶旋律 + walking bass，16 小节。"""
    scale = [0, 2, 3, 5, 7, 9, 10]
    tempo = rng.randint(116, 132)
    notes = []
    chords = [0, 0, 5, 7, 0, 0, 9, 7]  # 以半音偏移表示的根音走向
    deg = rng.randint(3, 6)
    for bar in range(16):
        base = bar * 4
        croot = root + chords[bar % 8]
        # walking bass：四分音符根-五-根-半音趋近
        for i, off in enumerate([0, 7, 0, 11]):
            notes.append((base + i, 0.95, croot - 12 + off, 78, 32))
        beat = 0.0
        while beat < 4.0:
            dur = rng.choice([0.5, 0.5, 0.5, 1.0, 0.25])
            if beat + dur > 4.0:
                dur = 4.0 - beat
            if rng.random() < 0.12:
                beat += dur
                continue  # 休止
            deg = max(0, min(13, deg + rng.randint(-3, 3)))
            midi = croot + 12 + scale[deg % 7] + 12 * (deg // 7)
            notes.append((base + beat, dur * 0.9, midi, rng.randint(75, 100), 0))
            beat += dur
    return notes, tempo, "爵士走句", f"{NOTE_NAMES[root % 12]} Dorian 调式"


def compose_ambient(rng, root):
    """环境氛围：长音和弦垫 + 稀疏旋律，8 小节慢速。"""
    tempo = rng.randint(56, 66)
    notes = []
    prog = [[0, 4, 7, 11], [9, 0, 4, 7], [5, 9, 0, 4], [7, 11, 2, 5]]
    scale = [0, 2, 4, 7, 9]
    for bar in range(8):
        base = bar * 4
        chord = prog[bar % 4]
        for off in chord:
            notes.append((base, 4.2, root + off, 52, 48))
        # 每小节 1-2 个稀疏高音
        for _ in range(rng.randint(1, 2)):
            start = base + rng.choice([0.0, 1.0, 2.0, 2.5])
            midi = root + 24 + rng.choice(scale)
            notes.append((start, rng.choice([1.5, 2.0, 3.0]), midi, 60, 0))
    return notes, tempo, "环境氛围", f"{NOTE_NAMES[root % 12]} 大调长音垫"


STYLES = [compose_folk, compose_jazz, compose_ambient]


# ---------- MIDI ----------
def vlq(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def write_midi(path, notes, tempo):
    events = []  # (tick, order, bytes_without_delta)
    mpq = int(60_000_000 / tempo)
    events.append((0, 0, b"\xff\x51\x03" + mpq.to_bytes(3, "big")))
    progs = sorted({p for *_, p in notes})
    for i, prog in enumerate(progs):
        events.append((0, 1 + i, bytes([0xC0 | i, prog])))
    chan_of = {prog: i for i, prog in enumerate(progs)}
    for start, dur, midi, vel, prog in notes:
        ch = chan_of[prog]
        t_on = int(round(start * TPQ))
        t_off = int(round((start + dur) * TPQ))
        events.append((t_on, 10, bytes([0x90 | ch, midi, vel])))
        events.append((t_off, 5, bytes([0x80 | ch, midi, 0])))
    events.sort(key=lambda e: (e[0], e[1]))
    track = bytearray()
    last = 0
    for tick, _, data in events:
        track += vlq(tick - last) + data
        last = tick
    track += vlq(0) + b"\xff\x2f\x00"
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, TPQ)
    with open(path, "wb") as f:
        f.write(header + b"MTrk" + struct.pack(">I", len(track)) + bytes(track))


# ---------- WAV ----------
def write_wav(path, notes, tempo, ambient=False):
    spb = 60.0 / tempo  # seconds per beat
    total_beats = max(s + d for s, d, *_ in notes) + 2.0
    n = int(total_beats * spb * SR)
    buf = np.zeros(n, dtype=np.float64)
    for start, dur, midi, vel, prog in notes:
        freq = 440.0 * 2 ** ((midi - 69) / 12)
        s0 = int(start * spb * SR)
        length = int(dur * spb * SR)
        if s0 >= n:
            continue
        length = min(length, n - s0)
        t = np.arange(length) / SR
        tone = (np.sin(2 * np.pi * freq * t)
                + 0.5 * np.sin(2 * np.pi * freq * 2 * t)
                + 0.25 * np.sin(2 * np.pi * freq * 3 * t))
        if ambient:
            attack = np.minimum(1.0, t / 0.4)
            env = attack * np.exp(-t / max(dur * spb, 0.5))
        else:
            env = np.exp(-t * 3.0) * np.minimum(1.0, t / 0.01)
        buf[s0:s0 + length] += tone * env * (vel / 127.0) * 0.35
    peak = np.max(np.abs(buf)) or 1.0
    buf = buf / peak * 0.89
    pcm = (buf * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return len(pcm) / SR, float(peak)


def main():
    date = datetime.now(CST).date()
    seed = seed_of(date)
    rng = Rng(seed)
    style_fn = STYLES[seed % 3]
    root = 60 + rng.randint(0, 11)  # C4 起随机调
    notes, tempo, style_name, mode_name = style_fn(rng, root)

    out_dir = f"music/{date:%Y}/{date:%m}"
    os.makedirs(out_dir, exist_ok=True)
    mid_path = f"{out_dir}/{date.isoformat()}.mid"
    wav_path = f"{out_dir}/{date.isoformat()}.wav"
    write_midi(mid_path, notes, tempo)
    dur_s, peak = write_wav(wav_path, notes, tempo, ambient=(style_fn is compose_ambient))

    readme = open("README.md", encoding="utf-8").read()
    today_block = (
        f"## 今日曲目 · {date.isoformat()}\n\n"
        f"- 风格：{style_name}\n- 调式：{mode_name}\n- 速度：{tempo} BPM\n- 时长：约 {dur_s:.0f} 秒\n\n"
        f"[试听 WAV]({wav_path}) · [MIDI 文件]({mid_path})"
    )
    readme = re.sub(r"<!-- TODAY:START -->.*?<!-- TODAY:END -->",
                    f"<!-- TODAY:START -->\n{today_block}\n<!-- TODAY:END -->", readme, flags=re.S)
    tracks = []
    for root_dir, _, files in os.walk("music"):
        for fn in files:
            if fn.endswith(".wav"):
                tracks.append(os.path.join(root_dir, fn).replace(os.sep, "/"))
    tracks.sort(reverse=True)
    arch = "\n".join(
        f"- [{p.split('/')[-1][:-4]}]({p}) · [MIDI]({p[:-4]}.mid)" for p in tracks)
    readme = re.sub(r"<!-- ARCHIVE:START -->.*?<!-- ARCHIVE:END -->",
                    f"<!-- ARCHIVE:START -->\n{arch}\n<!-- ARCHIVE:END -->", readme, flags=re.S)
    open("README.md", "w", encoding="utf-8").write(readme)
    print(f"{date}: {style_name} {mode_name} {tempo}BPM dur={dur_s:.1f}s peak={peak:.2f} notes={len(notes)}")


if __name__ == "__main__":
    main()
