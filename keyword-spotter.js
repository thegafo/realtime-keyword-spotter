const ort = require('onnxruntime-node');
const mic = require('mic');
const EventEmitter = require('events');

class KeywordSpotter extends EventEmitter {
  constructor(options) {
    super();
    // Required
    this.modelPath = options.modelPath;

    // Optional
    this.standardize = !!options.standardize;
    this.threshold = typeof options.threshold === 'undefined' ? 0.5 : parseFloat(options.threshold);
    this.hopSeconds = typeof options.hopSeconds === 'undefined' ? 0.10 : parseFloat(options.hopSeconds);
    this.device = options.device;
    // Optional cooldown
    this.detectCooldownMs = typeof options.cooldown === 'undefined' ? 500 : parseInt(options.cooldown);

    // Model/DSP config - constants similar to the original index.js
    this.SAMPLE_RATE = 16000;
    this.CLIP_SECONDS = 1.0;
    this.CLIP_SAMPLES = Math.round(this.SAMPLE_RATE * this.CLIP_SECONDS);
    this.N_MFCC = 64;
    this.N_MELS = 64;
    this.WIN_LENGTH = Math.round(0.025 * this.SAMPLE_RATE);
    this.HOP_LENGTH = Math.round(0.01 * this.SAMPLE_RATE);
    this.TARGET_T = 128;
    this.F_MIN = 0.0;
    this.F_MAX = 8000.0;
    this.TOP_DB = 80.0;
    this.AMIN = 1e-10;
    this.POWER_MULTIPLIER = 10.0;
    this.NFFT = this.WIN_LENGTH;
    this.NBINS = Math.floor(this.NFFT / 2) + 1;

    this.inputSampleRate = options.inputSampleRate ? parseFloat(options.inputSampleRate) : this.SAMPLE_RATE;

    // Streaming buffers/state
    this.ring = new Float32Array(this.CLIP_SAMPLES);
    this.ringLen = 0;
    this.samplesSinceInfer = 0;
    this.inBuf = new Float32Array(0);
    this.inBufOffset = 0;
    this.resamplePos = 0.0;
    this.resampleStep = 1.0;

    this.running = false;
    this.inferTimer = null;
    this.inferPending = false;

    // Detection state
    this.lastDetectAt = 0;

    // Audio & Model
    this.session = null;
    this.INPUT_NAME = null;
    this.OUTPUT_NAME = null;
    this.micInst = null;
    this.micStream = null;

    // Precompute window, dft params, filter banks, and dct
    this._prepareDsp();
  }

  _prepareDsp() {
    // Periodic Hann window (matches torchaudio default)
    this.hannWin = new Float32Array(this.WIN_LENGTH);
    for (let n = 0; n < this.WIN_LENGTH; n++)
      this.hannWin[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / this.WIN_LENGTH);
    // FFT Basis
    this.COS = Array.from({ length: this.NBINS }, (_, k) => {
      let row = new Float32Array(this.NFFT);
      for (let n = 0; n < this.NFFT; n++)
        row[n] = Math.cos((2 * Math.PI * k * n) / this.NFFT);
      return row;
    });
    this.SIN = Array.from({ length: this.NBINS }, (_, k) => {
      let row = new Float32Array(this.NFFT);
      for (let n = 0; n < this.NFFT; n++)
        row[n] = Math.sin((2 * Math.PI * k * n) / this.NFFT);
      return row;
    });
    // Mel filterbank
    const hz2mel_htk = f => 2595.0 * Math.log10(1.0 + f / 700.0);
    const mel2hz_htk = m => 700.0 * (Math.pow(10.0, m / 2595.0) - 1.0);
    this.fftFreqs = new Float32Array(this.NBINS);
    for (let k = 0; k < this.NBINS; k++)
      this.fftFreqs[k] = (k * this.SAMPLE_RATE) / this.NFFT;
    const melMin = hz2mel_htk(this.F_MIN),
      melMax = hz2mel_htk(this.F_MAX);
    const melPoints = new Float32Array(this.N_MELS + 2);
    for (let i = 0; i < this.N_MELS + 2; i++)
      melPoints[i] = melMin + ((melMax - melMin) * i) / (this.N_MELS + 1);
    const hzPoints = new Float32Array(this.N_MELS + 2);
    for (let i = 0; i < this.N_MELS + 2; i++)
      hzPoints[i] = mel2hz_htk(melPoints[i]);
    this.fbanks = Array.from({ length: this.N_MELS }, () => new Float32Array(this.NBINS));
    for (let m = 0; m < this.N_MELS; m++) {
      const f0 = hzPoints[m],
        f1 = hzPoints[m + 1],
        f2 = hzPoints[m + 2];
      for (let k = 0; k < this.NBINS; k++) {
        const f = this.fftFreqs[k];
        let w = 0.0;
        if (f >= f0 && f <= f1) w = (f - f0) / Math.max(1e-9, f1 - f0);
        else if (f >= f1 && f <= f2) w = (f2 - f) / Math.max(1e-9, f2 - f1);
        this.fbanks[m][k] = w;
      }
    }
    // DCT-II (ortho)
    this.DCT = Array.from({ length: this.N_MFCC }, (_, i) => {
      let row = new Float32Array(this.N_MELS);
      const scale0 = Math.sqrt(1.0 / this.N_MELS);
      const scale = Math.sqrt(2.0 / this.N_MELS);
      for (let j = 0; j < this.N_MELS; j++) {
        const v = Math.cos((Math.PI * i * (j + 0.5)) / this.N_MELS);
        row[j] = (i === 0 ? scale0 : scale) * v;
      }
      return row;
    });
  }

  _powerToDbInPlace(frames) {
    let maxDb = -Infinity;
    for (const frame of frames) {
      for (let i = 0; i < frame.length; i++) {
        const db = this.POWER_MULTIPLIER * Math.log10(Math.max(this.AMIN, frame[i]));
        frame[i] = db;
        if (db > maxDb) maxDb = db;
      }
    }
    if (!Number.isFinite(maxDb)) maxDb = this.POWER_MULTIPLIER * Math.log10(this.AMIN);
    const minDb = maxDb - this.TOP_DB;
    for (const frame of frames) {
      for (let i = 0; i < frame.length; i++) {
        if (frame[i] < minDb) frame[i] = minDb;
      }
    }
  }

  _mfcc64xT(wav, standardize) {
    const melFrames = [];
    for (let start = 0; start + this.WIN_LENGTH <= wav.length; start += this.HOP_LENGTH) {
      const windowed = new Float32Array(this.WIN_LENGTH);
      for (let n = 0; n < this.WIN_LENGTH; n++) windowed[n] = wav[start + n] * this.hannWin[n];

      const pow = new Float32Array(this.NBINS);
      for (let k = 0; k < this.NBINS; k++) {
        let re = 0.0, im = 0.0;
        const cosRow = this.COS[k], sinRow = this.SIN[k];
        for (let n = 0; n < this.NFFT; n++) {
          const v = windowed[n];
          re += v * cosRow[n];
          im -= v * sinRow[n];
        }
        pow[k] = re * re + im * im;
      }

      const mel = new Float32Array(this.N_MELS);
      for (let m = 0; m < this.N_MELS; m++) {
        let e = 0.0;
        const w = this.fbanks[m];
        for (let k = 0; k < this.NBINS; k++) e += w[k] * pow[k];
        mel[m] = e;
      }
      melFrames.push(mel);
    }

    this._powerToDbInPlace(melFrames);

    const frames = melFrames.map((mel) => {
      const cep = new Float32Array(this.N_MFCC);
      for (let i = 0; i < this.N_MFCC; i++) {
        const row = this.DCT[i];
        let s = 0.0;
        for (let j = 0; j < this.N_MELS; j++) s += row[j] * mel[j];
        cep[i] = s;
      }
      return cep;
    });

    let T = frames.length;
    let feat = Array.from({ length: this.N_MFCC }, () => new Float32Array(T));
    for (let t = 0; t < T; t++) {
      const frame = frames[t];
      for (let c = 0; c < this.N_MFCC; c++) feat[c][t] = frame[c];
    }
    // optional standardization
    if (standardize) {
      let sum = 0.0, cnt = this.N_MFCC * T;
      for (let c = 0; c < this.N_MFCC; c++) for (let t = 0; t < T; t++) sum += feat[c][t];
      const mean = sum / Math.max(1, cnt);
      let varsum = 0.0;
      for (let c = 0; c < this.N_MFCC; c++) for (let t = 0; t < T; t++) { const d = feat[c][t] - mean; varsum += d * d; }
      const std = Math.sqrt(varsum / Math.max(1, cnt)) + 1e-5;
      for (let c = 0; c < this.N_MFCC; c++) for (let t = 0; t < T; t++) feat[c][t] = (feat[c][t] - mean) / std;
    }
    // pad/crop to 128
    if (T < this.TARGET_T) {
      const pad = this.TARGET_T - T, left = Math.floor(pad / 2);
      feat = feat.map(row => { const out = new Float32Array(this.TARGET_T); out.set(row, left); return out; });
      T = this.TARGET_T;
    } else if (T > this.TARGET_T) {
      const extra = T - this.TARGET_T, start = Math.floor(extra / 2);
      feat = feat.map(row => row.slice(start, start + this.TARGET_T));
      T = this.TARGET_T;
    }
    const flat = new Float32Array(1 * this.N_MFCC * this.TARGET_T);
    for (let c = 0; c < this.N_MFCC; c++) flat.set(feat[c], c * this.TARGET_T);
    return flat;
  }

  _sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

  _pcmInt16ToFloat32(buf) {
    const out = new Float32Array(buf.length / 2);
    for (let i = 0; i < out.length; i++) {
      let s = buf.readInt16LE(i * 2);
      out[i] = Math.max(-1, Math.min(1, s / 32768));
    }
    return out;
  }

  _pushInputChunk(input, srIn) {
    const merged = new Float32Array(this.inBuf.length + input.length);
    merged.set(this.inBuf, 0);
    merged.set(input, this.inBuf.length);
    this.inBuf = merged;

    if (srIn && srIn > 0) this.resampleStep = srIn / this.SAMPLE_RATE;
    if (!Number.isFinite(this.resampleStep) || this.resampleStep <= 0) this.resampleStep = 1.0;

    let emitted = 0;
    while (this.resamplePos + 1 < this.inBuf.length) {
      const i0 = Math.floor(this.resamplePos);
      const i1 = i0 + 1;
      const frac = this.resamplePos - i0;
      const s = this.inBuf[i0] * (1 - frac) + this.inBuf[i1] * frac;
      if (this.ringLen < this.CLIP_SAMPLES) {
        this.ring[this.ringLen++] = s;
      } else {
        this.ring.copyWithin(0, 1);
        this.ring[this.CLIP_SAMPLES - 1] = s;
      }
      emitted++;
      this.resamplePos += this.resampleStep;
    }

    const drop = Math.max(0, Math.floor(this.resamplePos) - 1);
    if (drop > 0) {
      this.inBuf = this.inBuf.slice(drop);
      this.resamplePos -= drop;
      this.inBufOffset += drop;
    }
    return emitted;
  }

  async start() {
    if (this.running) return;

    console.log(`Loading ONNX model from ${this.modelPath} ...`);
    this.session = await ort.InferenceSession.create(this.modelPath);
    const inNames = this.session.inputNames || Object.keys(this.session.inputMetadata || {});
    const outNames = this.session.outputNames || Object.keys(this.session.outputMetadata || {});
    this.INPUT_NAME = inNames[0];
    this.OUTPUT_NAME = outNames[0];
    const inShape = this.session.inputMetadata?.[this.INPUT_NAME]?.dimensions;
    const outShape = this.session.outputMetadata?.[this.OUTPUT_NAME]?.dimensions;
    console.log(`Model I/O: in=${this.INPUT_NAME}${inShape ? ` [${inShape.join(",")}]` : ''}, out=${this.OUTPUT_NAME}${outShape ? ` [${outShape.join(",")}]` : ''}`);

    this.ring.fill(0);
    this.ringLen = 0;
    this.samplesSinceInfer = 0;
    this.inBuf = new Float32Array(0);
    this.inBufOffset = 0;
    this.resamplePos = 0.0;
    this.resampleStep = this.inputSampleRate / this.SAMPLE_RATE;

    this.micInst = mic({
      rate: String(this.inputSampleRate),
      channels: '1',
      debug: false,
      endian: 'little',
      bitwidth: 16,
      encoding: 'signed-integer',
      device: this.device
    });
    this.micStream = this.micInst.getAudioStream();

    this.micStream.on('data', chunk => {
      const floatChunk = this._pcmInt16ToFloat32(chunk);
      const emitted = this._pushInputChunk(floatChunk, this.inputSampleRate);
      this.samplesSinceInfer += emitted;
    });
    this.micStream.on('error', err => {
      console.error('Mic error:', err);
    });
    this.micStream.on('startComplete', () => {
      console.log('Mic recording started. Speak into your mic...');
    });
    this.micInst.start();

    this.running = true;

    const intervalMs = Math.max(10, Math.round((this.hopSeconds * 1000) / 2));
    const hopSamples = () => Math.max(1, Math.round(this.SAMPLE_RATE * this.hopSeconds));
    this.inferTimer = setInterval(async () => {
      if (!this.running) return;
      if (this.ringLen < this.CLIP_SAMPLES) return;
      if (this.samplesSinceInfer < hopSamples()) return;
      if (this.inferPending) return;
      this.inferPending = true;
      try {
        const mfcc = this._mfcc64xT(this.ring, this.standardize);
        const input = new ort.Tensor('float32', mfcc, [1, this.N_MFCC, this.TARGET_T]);
        const outMap = await this.session.run({ [this.INPUT_NAME]: input });
        const logit = outMap[this.OUTPUT_NAME].data[0];
        const prob = this._sigmoid(logit);
        const now = Date.now();
        if (prob >= this.threshold && now - this.lastDetectAt > this.detectCooldownMs) {
          this.lastDetectAt = now;
          this.emit('detection', { prob, logit, timestamp: now });
        }
      } catch (e) {
        console.error('INFERENCE ERROR:', e);
      } finally {
        this.samplesSinceInfer = 0;
        this.inferPending = false;
      }
    }, intervalMs);
  }
}

module.exports = KeywordSpotter;
module.exports.KeywordSpotter = KeywordSpotter;
