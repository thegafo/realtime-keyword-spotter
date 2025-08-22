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
    this.USE_DB = true;
    this.NFFT = this.WIN_LENGTH;
    this.NBINS = Math.floor(this.NFFT / 2) + 1;

    // Buffer for stream
    this.ring = Buffer.alloc(this.CLIP_SAMPLES * 4);
    this.ringLen = 0;
    this.samplesSinceInfer = 0;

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
    // Hanning Window
    this.hannWin = new Float32Array(this.WIN_LENGTH);
    for (let n = 0; n < this.WIN_LENGTH; n++)
      this.hannWin[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / (this.WIN_LENGTH - 1));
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

  _mfcc64xT(wav, standardize) {
    const frames = [];
    for (let start = 0; start + this.WIN_LENGTH <= wav.length; start += this.HOP_LENGTH) {
      const x = new Float32Array(this.WIN_LENGTH);
      for (let n = 0; n < this.WIN_LENGTH; n++) x[n] = wav[start + n] * this.hannWin[n];
      const pow = new Float32Array(this.NBINS);
      for (let k = 0; k < this.NBINS; k++) {
        let re = 0.0, im = 0.0, cosRow = this.COS[k], sinRow = this.SIN[k];
        for (let n = 0; n < this.NFFT; n++) {
          const v = x[n];
          re += v * cosRow[n];
          im -= v * sinRow[n];
        }
        pow[k] = re * re + im * im;
      }
      const mel = new Float32Array(this.N_MELS);
      for (let m = 0; m < this.N_MELS; m++) {
        let e = 0.0, w = this.fbanks[m];
        for (let k = 0; k < this.NBINS; k++) e += w[k] * pow[k];
        const eclamped = Math.max(e, 1e-10);
        mel[m] = this.USE_DB ? 10.0 * Math.log10(eclamped) : Math.log(eclamped);
      }
      const cep = new Float32Array(this.N_MFCC);
      for (let i = 0; i < this.N_MFCC; i++) {
        const row = this.DCT[i];
        let s = 0.0;
        for (let j = 0; j < this.N_MELS; j++) s += row[j] * mel[j];
        cep[i] = s;
      }
      frames.push(cep);
    }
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
    let emitted = 0;
    let inBuf = input;
    let resampleStep = srIn / this.SAMPLE_RATE;
    let resamplePos = 0.0;
    let ringView = new Float32Array(this.ring.buffer, this.ring.byteOffset, this.CLIP_SAMPLES);
    while (resamplePos + 1 < inBuf.length) {
      const i0 = Math.floor(resamplePos), i1 = i0 + 1;
      const frac = resamplePos - i0;
      const s = inBuf[i0] * (1 - frac) + inBuf[i1] * frac;
      if (this.ringLen < this.CLIP_SAMPLES) {
        ringView[this.ringLen++] = s;
      } else {
        for (let j = 0; j < this.CLIP_SAMPLES - 1; ++j) ringView[j] = ringView[j + 1];
        ringView[this.CLIP_SAMPLES - 1] = s;
      }
      emitted++;
      resamplePos += resampleStep;
    }
    return emitted;
  }

  async start() {
    console.log(`Loading ONNX model from ${this.modelPath} ...`);
    this.session = await ort.InferenceSession.create(this.modelPath);
    const inNames = this.session.inputNames || Object.keys(this.session.inputMetadata || {});
    const outNames = this.session.outputNames || Object.keys(this.session.outputMetadata || {});
    this.INPUT_NAME = inNames[0];
    this.OUTPUT_NAME = outNames[0];
    let inShape = this.session.inputMetadata?.[this.INPUT_NAME]?.dimensions;
    let outShape = this.session.outputMetadata?.[this.OUTPUT_NAME]?.dimensions;
    console.log(`Model I/O: in=${this.INPUT_NAME}${inShape ? ` [${inShape.join(",")}]` : ''}, out=${this.OUTPUT_NAME}${outShape ? ` [${outShape.join(",")}]` : ''}`);

    this.micInst = mic({
      rate: String(this.SAMPLE_RATE),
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
      this._pushInputChunk(floatChunk, this.SAMPLE_RATE);
      this.samplesSinceInfer += floatChunk.length;
    });
    this.micStream.on('error', err => {
      console.error('Mic error:', err);
    });
    this.micStream.on('startComplete', () => {
      console.log('Mic recording started. Speak into your mic...');
    });
    this.micInst.start();

    setInterval(async () => {
      if (this.ringLen < this.CLIP_SAMPLES) return;
      try {
        const mfcc = this._mfcc64xT(
          new Float32Array(this.ring.buffer, this.ring.byteOffset, this.CLIP_SAMPLES),
          this.standardize
        );
        const input = new ort.Tensor('float32', mfcc, [1, this.N_MFCC, this.TARGET_T]);
        const outMap = await this.session.run({ [this.INPUT_NAME]: input });
        const logit = outMap[this.OUTPUT_NAME].data[0];
        const prob = this._sigmoid(logit);
        const now = Date.now();
        if (prob >= this.threshold && now - this.lastDetectAt > this.detectCooldownMs) {
          this.lastDetectAt = now;
          // Emit detection event instead of only console.log
          this.emit('detection', {
            prob,
            logit,
            timestamp: now
          });
        }
      } catch (e) {
        console.error('INFERENCE ERROR:', e);
      }
    }, Math.max(10, Math.round((this.hopSeconds * 1000) / 2)));
  }
}

module.exports = KeywordSpotter;
module.exports.KeywordSpotter = KeywordSpotter;
