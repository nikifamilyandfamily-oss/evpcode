"""
Voice / EVP Recorder & Enhancer — версия для запуска прямо в PyCharm (без CLI)
================================================================================
Просто отредактируйте блок "НАСТРОЙКИ" внизу файла и нажмите Run (Shift+F10).

pip install numpy scipy sounddevice soundfile
опционально (Windows, для максимума громкости входа):
pip install pycaw comtypes
"""

import os
import sys
import time
from datetime import datetime

import numpy as np
import soundfile as sf
import sounddevice as sd
from scipy import ndimage, signal


# =============================================================================
# 1. БАЗОВЫЕ УТИЛИТЫ ДИНАМИКИ / ФИЛЬТРОВ
# =============================================================================

def soft_limiter(x, ceiling=0.97, knee=0.85):
    peak = np.max(np.abs(x)) + 1e-12
    xn = x / peak
    y = np.tanh(xn / knee) * knee
    y = y / (np.max(np.abs(y)) + 1e-12) * ceiling
    return y.astype(np.float64)


def normalize_rms(x, target_db):
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 1e-12:
        return x
    return x * (10 ** (target_db / 20.0) / rms)


def normalize_peak(x, ceiling_db):
    peak = float(np.max(np.abs(x)))
    if peak < 1e-12:
        return x
    g = min(1.0, 10 ** (ceiling_db / 20.0) / peak)
    return x * g


def highpass(x, sr, cutoff=60.0, order=4):
    sos = signal.butter(order, cutoff, btype="highpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x)


def envelope_db(x, sr, attack_s, release_s):
    peak = np.abs(x)
    atk = max(1, int(round(attack_s * sr)))
    env = ndimage.maximum_filter1d(peak, size=atk, mode="nearest")
    rel = np.exp(-1.0 / max(release_s * sr, 1.0))
    env = signal.lfilter([1.0 - rel], [1.0, -rel], env)
    return 20.0 * np.log10(env + 1e-12)


def de_ess(x, sr, f_lo=5200.0, f_hi=9000.0, ratio=3.0, max_cut_db=6.0):
    f_hi = min(f_hi, 0.98 * sr / 2.0)
    if f_lo >= f_hi or x.size < 32:
        return x
    sos = signal.butter(2, [f_lo, f_hi], btype="bandpass", fs=sr, output="sos")
    hf = signal.sosfilt(sos, x)
    env = envelope_db(hf, sr, 0.002, 0.08)
    thr = np.median(env) + 6.0
    over = np.clip(env - thr, 0, None)
    cut_db = np.clip(over * (1.0 - 1.0 / ratio), 0, max_cut_db)
    a = np.exp(-1.0 / max(0.01 * sr, 1.0))
    cut_db = signal.lfilter([1.0 - a], [1.0, -a], cut_db)
    return x * 10.0 ** (-cut_db / 20.0)


def upward_compress(x, sr, thresh_db=-32.0, ratio=2.2,
                    attack_s=0.01, release_s=0.25, max_boost_db=14.0):
    env = envelope_db(x, sr, attack_s, release_s)
    under = np.clip(thresh_db - env, 0, None)
    boost_db = np.clip(under * (1.0 - 1.0 / ratio), 0, max_boost_db)
    a = np.exp(-1.0 / max(0.03 * sr, 1.0))
    boost_db = signal.lfilter([1.0 - a], [1.0, -a], boost_db)
    return x * 10.0 ** (boost_db / 20.0)


def normalize01(a):
    a = np.asarray(a, dtype=np.float64)
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    if hi - lo < 1e-9:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0, 1)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


# =============================================================================
# 2. ПРИЗНАКИ РЕЧЕПОДОБНОСТИ
# =============================================================================

def spectral_flatness(mag):
    band = mag[1:, :] + 1e-12
    gmean = np.exp(np.mean(np.log(band), axis=0))
    amean = np.mean(band, axis=0)
    return 1.0 - gmean / amean


def harmonicity_map(mag, sr, n_fft, hop, t_win_s=0.20, f_win_hz=480.0):
    t_win = max(1, int(round(t_win_s * sr / hop))) | 1
    f_win = max(1, int(round(f_win_hz / (sr / n_fft)))) | 1
    harm = ndimage.median_filter(mag, size=(1, t_win), mode="nearest")
    perc = ndimage.median_filter(mag, size=(f_win, 1), mode="nearest")
    return harm / (harm + perc + 1e-12)


def modulation_score(mag, sr, hop, mod_low=2.5, mod_high=9.0, win=64):
    env = np.sum(mag, axis=0)
    env = env / (np.max(env) + 1e-12)
    n = len(env)
    if n < win:
        return np.full(n, 0.5)
    frame_rate = sr / hop
    mod_freqs = np.fft.rfftfreq(win, d=1.0 / frame_rate)
    band_idx = np.where((mod_freqs >= mod_low) & (mod_freqs <= mod_high))[0]
    ex_idx = np.where(mod_freqs > 0.3)[0]
    step = max(1, win // 4)
    n_frames = 1 + (n - win) // step
    idx = np.arange(win)[None, :] + step * np.arange(n_frames)[:, None]
    frames = env[idx] * np.hanning(win)[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1))
    total = np.sum(spec[:, ex_idx], axis=1) + 1e-12
    band_e = np.sum(spec[:, band_idx], axis=1)
    score = band_e / total
    x_old = np.linspace(0, 1, n_frames)
    x_new = np.linspace(0, 1, n)
    return np.interp(x_new, x_old, score)


def f0_periodicity(x, sr, n_fft, hop, fmin=65, fmax=400):
    frame_len = n_fft
    n_frames = 1 + max(0, (len(x) - frame_len) // hop)
    if n_frames <= 0:
        return np.zeros(1)
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n_frames)[:, None]
    idx = np.clip(idx, 0, len(x) - 1)
    frames = x[idx] * np.hanning(frame_len)[None, :]
    frames = frames - frames.mean(axis=1, keepdims=True)
    nfft2 = 2 * frame_len
    F = np.fft.rfft(frames, n=nfft2, axis=1)
    ac = np.fft.irfft(F * np.conj(F), axis=1)[:, :frame_len]
    ac0 = np.maximum(ac[:, :1], 1e-9)
    ac_norm = ac / ac0
    min_lag = max(1, int(sr / fmax))
    max_lag = min(frame_len - 1, int(sr / fmin))
    if max_lag <= min_lag:
        return np.zeros(n_frames)
    seg = ac_norm[:, min_lag:max_lag]
    return np.clip(np.max(seg, axis=1), 0, 1)


def voice_freq_emphasis(freqs):
    f = np.maximum(freqs, 1.0)
    fx = np.array([20, 50, 70, 120, 180, 250, 400, 650,
                   1000, 2000, 3500, 5000, 8000, 11000, 15000, 22050], dtype=float)
    db = np.array([0, 1.5, 2.5, 2.5, 2.5, 3.0, 3.5, 3.0,
                   2.5, 2.5, 3.0, 2.5, 2.0, 1.5, 0.5, 0.0], dtype=float)
    return 10.0 ** (np.interp(np.log2(f), np.log2(fx), db) / 20.0)


# =============================================================================
# 3. ГЛАВНОЕ ЯДРО: КАРТА УСИЛЕНИЯ ГОЛОСОВ / EVP
# =============================================================================

def build_gain_map(x, sr, n_fft=2048, hop=None,
                   max_boost_db=24.0, max_expand=25.0,
                   snr_thresh_db=6.0, snr_softness=2.0):
    hop = hop or n_fft // 4
    freqs, _, Z = signal.stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop,
                              window="hann", boundary="zeros", padded=True)
    mag = np.abs(Z)

    noise = np.percentile(mag, 15.0, axis=1, keepdims=True)
    snr_db = 20 * np.log10(mag + 1e-12) - 20 * np.log10(noise + 1e-12)
    snr_db = ndimage.uniform_filter1d(snr_db, 3, axis=0, mode="nearest")
    prob_tf = sigmoid((snr_db - snr_thresh_db) / snr_softness)

    hr = harmonicity_map(mag, sr, n_fft, hop)
    hband = ((freqs >= 55) & (freqs <= 8000)).astype(float)[:, None]

    flat_n = normalize01(spectral_flatness(mag))
    mod_n = normalize01(modulation_score(mag, sr, hop))

    f0_raw = f0_periodicity(x, sr, n_fft, hop)
    if len(f0_raw) != mag.shape[1]:
        xo = np.linspace(0, 1, len(f0_raw))
        xn = np.linspace(0, 1, mag.shape[1])
        f0_raw = np.interp(xn, xo, f0_raw)
    f0_n = normalize01(f0_raw)

    time_score = 0.35 * f0_n + 0.35 * mod_n + 0.30 * flat_n
    smooth_win = max(3, int(0.10 * sr / hop)) | 1
    time_score = ndimage.uniform_filter1d(time_score, size=smooth_win)
    time_score = time_score[None, :]

    gmax_db = np.interp(freqs, [40, 90, 7000, 11000, 16000],
                        [4, max_boost_db, max_boost_db, 6, 3])[:, None]
    snr_gain = 1.0 + (10 ** (gmax_db / 20.0) - 1.0) * prob_tf

    harm_gain = 1.0 + (10 ** (3.5 / 20.0) - 1.0) * hr * hband * prob_tf

    rel_level = np.clip(mag / (noise + 1e-9), 1e-6, None)
    expand = np.power(1.0 / rel_level, 0.20)
    expand = np.clip(expand, 1.0, max_expand)
    expand_applied = 1.0 + (expand - 1.0) * time_score

    g = snr_gain * harm_gain * expand_applied
    g = np.minimum(g, 10 ** (max_boost_db / 20.0) * max_expand)
    g = g * voice_freq_emphasis(freqs)[:, None]

    g = ndimage.uniform_filter1d(g, 5, axis=0, mode="nearest")
    g = ndimage.uniform_filter1d(g, 3, axis=1, mode="nearest")

    S_out = Z * g
    _, y = signal.istft(S_out, fs=sr, nperseg=n_fft, noverlap=n_fft - hop,
                        window="hann", boundary=True)
    if y.size < len(x):
        y = np.pad(y, (0, len(x) - y.size))
    return y[:len(x)], time_score.ravel()


def enhance_channel(x, sr):
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    x = x - np.mean(x)
    x = highpass(x, sr, 60.0)
    y, score = build_gain_map(x, sr)
    y = de_ess(y, sr)
    y = upward_compress(y, sr)
    y = soft_limiter(y, ceiling=0.97)
    y = normalize_peak(y, -1.0)
    return y, score


def enhance_voices(audio, sr):
    if audio.ndim == 1:
        return enhance_channel(audio, sr)
    results = [enhance_channel(audio[:, c], sr) for c in range(audio.shape[1])]
    y = np.column_stack([r[0] for r in results])
    score = np.mean([r[1] for r in results], axis=0)
    return y, score


# =============================================================================
# 4. ЗАПИСЬ С МИКРОФОНА
# =============================================================================

def list_devices():
    print("\n=== Устройства ввода ===")
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            mark = "  <-- default" if i == sd.default.device[0] else ""
            print(f"  [{i:2d}] {d['name']}  |  ch={d['max_input_channels']}  "
                  f"sr={int(d['default_samplerate'])}{mark}")
    print()


def max_out_windows_mic():
    try:
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume, EDataFlow, ERole
        enumerator = AudioUtilities.GetDeviceEnumerator()
        dev = enumerator.GetDefaultAudioEndpoint(EDataFlow.eCapture.value, ERole.eMultimedia.value)
        interface = dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = interface.QueryInterface(IAudioEndpointVolume)
        volume.SetMute(0, None)
        volume.SetMasterVolumeLevelScalar(1.0, None)
        print("Windows: громкость микрофона -> 100%, mute снят")
    except Exception as e:
        print(f"Windows mic boost пропущен ({e})")


class Recorder:
    def __init__(self, device, sr, channels, blocksize=1024):
        self.device = device
        self.sr = int(sr)
        self.channels = channels
        self.blocksize = blocksize
        self.blocks = []
        self.peak = 0.0

    def _callback(self, indata, frames, time_info, status):
        if status:
            print(f"  [status] {status}", flush=True)
        block = indata.copy().astype(np.float64)
        self.peak = max(self.peak, float(np.max(np.abs(block))))
        self.blocks.append(block)

    def record(self, seconds):
        print(f"device     : {self.device}")
        print(f"samplerate : {self.sr}")
        print(f"channels   : {self.channels}")
        print(f"запись {seconds} сек... (Ctrl+C для досрочной остановки)\n")

        with sd.InputStream(device=self.device, samplerate=self.sr,
                            channels=self.channels, dtype="float32",
                            blocksize=self.blocksize, latency="low",
                            callback=self._callback):
            t0 = time.time()
            try:
                while time.time() - t0 < seconds:
                    el = time.time() - t0
                    bar = int(40 * el / seconds)
                    dbfs = 20 * np.log10(self.peak + 1e-12)
                    print(f"\r  {el:6.1f}s / {seconds}s  |{'#'*bar}{'.'*(40-bar)}|  "
                          f"peak={self.peak:.5f} ({dbfs:5.1f} dBFS)", end="", flush=True)
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print("\nОстановлено пользователем.")
        print("\n")

    def result(self):
        if not self.blocks:
            raise RuntimeError("Ничего не записалось — проверьте устройство.")
        audio = np.concatenate(self.blocks, axis=0)
        if audio.shape[1] == 1:
            audio = audio[:, 0]
        return audio


# =============================================================================
# 5. ФАЙЛОВЫЙ ВВОД-ВЫВОД
# =============================================================================

def save_wav_float(path, audio, sr):
    sf.write(path, audio.astype(np.float32), sr, subtype="FLOAT")


def load_wav_float(path):
    audio, sr = sf.read(path, dtype="float64", always_2d=False)
    return audio, sr


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# =============================================================================
# 6. ФУНКЦИИ ВЫСОКОГО УРОВНЯ (вызываются из блока настроек внизу)
# =============================================================================

def run_record(device, sr, channels, seconds, out_dir, do_enhance=True, boost_mic=True):
    os.makedirs(out_dir, exist_ok=True)
    if sys.platform == "win32" and boost_mic:
        max_out_windows_mic()

    rec = Recorder(device, sr, channels)
    rec.record(seconds)
    audio = rec.result()

    raw_path = os.path.join(out_dir, f"raw_{timestamp()}.wav")
    save_wav_float(raw_path, audio, rec.sr)
    print(f"сырая запись : {raw_path}  (peak={rec.peak:.5f})")

    if do_enhance:
        print("\n=== выделение голосов / EVP-анализ ===")
        y, score = enhance_voices(audio, rec.sr)
        out_path = os.path.join(out_dir, f"voices_enhanced_{timestamp()}.wav")
        save_wav_float(out_path, y, rec.sr)
        print(f"результат    : {out_path}  (peak={np.max(np.abs(y)):.3f})")
        print(f"средний score речеподобности: {np.mean(score):.3f}")


def run_enhance(input_path, output_path=None):
    audio, sr = load_wav_float(input_path)
    print(f"источник   : {input_path}")
    print(f"samplerate : {sr}   shape={audio.shape}")
    y, score = enhance_voices(audio, sr)

    if output_path is None:
        base, _ = os.path.splitext(input_path)
        output_path = f"{base}_voices_enhanced.wav"
    save_wav_float(output_path, y, sr)
    print(f"результат  : {output_path}  (peak={np.max(np.abs(y)):.3f})")
    print(f"средний score речеподобности: {np.mean(score):.3f}")


# =============================================================================
# 7. НАСТРОЙКИ — РЕДАКТИРУЙТЕ ЗДЕСЬ И ЖМИТЕ RUN В PYCHARM
# =============================================================================

if __name__ == "__main__":

    # -------------------------------------------------------------------
    # ШАГ 0: если не знаете номер микрофона — поставьте True, запустите,
    # посмотрите список в консоли, потом впишите нужный номер в MIC_DEVICE
    # -------------------------------------------------------------------
    SHOW_DEVICES_ONLY = False

    # -------------------------------------------------------------------
    # Что делать: "record"  — записать с микрофона (и сразу усилить)
    #             "enhance" — усилить голоса в уже готовом wav-файле
    # -------------------------------------------------------------------
    MODE = "record"

    # --- настройки для MODE = "record" ---
    MIC_DEVICE = None          # None = устройство по умолчанию, либо номер, напр. 1
    SAMPLE_RATE = 48000
    CHANNELS = 1
    RECORD_SECONDS = 60.0
    OUTPUT_DIR = "recordings"
    DO_ENHANCE_AFTER_RECORD = True
    BOOST_WINDOWS_MIC = True   # выставить громкость входа Windows на 100%

    # --- настройки для MODE = "enhance" ---
    INPUT_WAV = "recordings/voices_enhanced_20260827_140819.wav"
    OUTPUT_WAV = None          # None = автоматическое имя рядом с исходником

    # =====================================================================
    # Дальше ничего менять не нужно
    # =====================================================================

    if SHOW_DEVICES_ONLY:
        list_devices()

    elif MODE == "record":
        run_record(
            device=MIC_DEVICE,
            sr=SAMPLE_RATE,
            channels=CHANNELS,
            seconds=RECORD_SECONDS,
            out_dir=OUTPUT_DIR,
            do_enhance=DO_ENHANCE_AFTER_RECORD,
            boost_mic=BOOST_WINDOWS_MIC,
        )

    elif MODE == "enhance":
        run_enhance(INPUT_WAV, OUTPUT_WAV)

    else:
        print(f"Неизвестный MODE: {MODE!r}. Используйте 'record' или 'enhance'.")
