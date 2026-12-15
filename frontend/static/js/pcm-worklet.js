// AudioWorklet: turn the microphone into 16 kHz mono PCM16 and post 40 ms blocks to the page.
//
// Best case the AudioContext already runs at 16 kHz: the browser has resampled properly and samples pass straight
// through. Otherwise (Firefox cannot connect a microphone to a context with another rate) we resample here:
// a windowed-sinc low-pass at 7.2 kHz first removes what a 16 kHz signal cannot hold, so high frequencies do not
// fold back as noise (aliasing), then linear interpolation picks the samples at 16 kHz.
const OUT_RATE = 16000;
const BLOCK = 640; // 40 ms: small blocks so the server sees speech (and its end) sooner

function lowpass(rate) {
  const taps = Math.round((rate / OUT_RATE) * 40) | 1; // odd length, ~2 kHz transition band
  const fc = 7200 / rate; // cutoff in cycles per input sample
  const h = new Float32Array(taps);
  const mid = (taps - 1) / 2;
  let sum = 0;
  for (let i = 0; i < taps; i++) {
    const x = i - mid;
    const sinc = x === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * x) / (Math.PI * x);
    const w = 0.42 - 0.5 * Math.cos((2 * Math.PI * i) / (taps - 1)) + 0.08 * Math.cos((4 * Math.PI * i) / (taps - 1)); // Blackman
    h[i] = sinc * w;
    sum += h[i];
  }
  for (let i = 0; i < taps; i++) h[i] /= sum; // unity gain at 0 Hz
  return h;
}

class PcmProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.pass = sampleRate === OUT_RATE;
    if (!this.pass) {
      this.h = lowpass(sampleRate);
      this.hist = new Float32Array(this.h.length); // ring buffer of the latest input samples
      this.head = 0;
      this.step = sampleRate / OUT_RATE; // input samples per output sample
      this.t = 1; // next output position, in input samples after the previous one
      this.prev = 0; // previous filtered input sample
    }
    this.out = new Int16Array(BLOCK);
    this.n = 0;
    this.sumSq = 0;
  }

  emit(v) {
    v = Math.max(-1, Math.min(1, v));
    this.out[this.n++] = v < 0 ? v * 32768 : v * 32767;
    this.sumSq += v * v;
    if (this.n === BLOCK) {
      const level = Math.sqrt(this.sumSq / BLOCK);
      this.port.postMessage({ pcm: this.out.buffer, level }, [this.out.buffer]);
      this.out = new Int16Array(BLOCK);
      this.n = 0;
      this.sumSq = 0;
    }
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    if (this.pass) {
      for (let i = 0; i < ch.length; i++) this.emit(ch[i]);
      return true;
    }
    const h = this.h, hist = this.hist, L = h.length;
    for (let i = 0; i < ch.length; i++) {
      hist[this.head] = ch[i];
      this.head = this.head + 1 === L ? 0 : this.head + 1;
      let y = 0;
      for (let j = 0, k = this.head; j < L; j++, k = k + 1 === L ? 0 : k + 1) y += h[j] * hist[k];
      // every 16 kHz sample that falls between the previous input sample and this one
      while (this.t <= 1) {
        this.emit(this.prev + (y - this.prev) * this.t);
        this.t += this.step;
      }
      this.t -= 1;
      this.prev = y;
    }
    return true;
  }
}
registerProcessor("pcm-processor", PcmProcessor);
